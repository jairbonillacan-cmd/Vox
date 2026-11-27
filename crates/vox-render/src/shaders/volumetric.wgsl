// Half-resolution Volumetric God-Rays pass (Vox Engine v4, skipped on Low / disabled toggle).
// Imports unified vox::atmosphere and vox::brickmap_dda (compiled with BRICKMAP_GROUP_1).

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    hg_phase,
    DIM_OVERWORLD,
    DIM_UMBRA,
}
#import vox::brickmap_dda::{
    trace_brickmap_shadow,
    sample_air_sky_visibility,
    probe_grid,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(2) @binding(0) var scene_depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn ign(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let clip = vec4<f32>(ndc, depth, 1.0);
    let world = frame.inv_view_proj * clip;
    let safe_w = select(world.w, 1e-6, abs(world.w) < 1e-6);
    return world.xyz / safe_w;
}

fn eval_cloud_shaft(world_pos: vec3<f32>, sun: vec3<f32>, cloud_y: f32) -> f32 {
    if world_pos.y >= cloud_y {
        return 0.0;
    }
    let t_cloud = (cloud_y - world_pos.y) / max(sun.y, 0.16);
    let drift = frame.camera_pos.w * 1.4 * clamp(frame.env_params.y, 0.25, 2.0);
    let p = world_pos.xz + sun.xz * t_cloud - vec2<f32>(drift, drift * 0.35);
    let q = p * 0.0135;
    let c1 = sin(q.x * 1.3 + cos(q.y * 1.1)) * cos(q.y * 1.2 - sin(q.x * 0.8));
    let c2 = sin(q.x * 2.7 - q.y * 2.1) * 0.45;
    let cloud_density = smoothstep(0.05, 0.65, c1 + c2);
    let opening = 1.0 - cloud_density;
    let ribbon = smoothstep(0.42, 0.90, opening);
    // Preserve crisp sunlit forest canopy shafts in open clearings while sculpting dramatic cloud-gap beams
    return 0.36 + ribbon * ribbon * 1.18;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let strength = frame.volumetric_params.x;
    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);

    if strength <= 0.001 || atm.dim_id == DIM_UMBRA || frame.underwater_params.x > 0.5 {
        return vec4<f32>(0.0);
    }

    let underground_fade = select(1.0, smoothstep(-24.0, 6.0, frame.camera_pos.y), atm.dim_id == DIM_OVERWORLD);
    let beam_energy = atm.direct_sun_energy;
    if underground_fade <= 0.005 || beam_energy <= 0.01 {
        return vec4<f32>(0.0);
    }

    let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.14), sun.z));
    let is_iso = frame.sun_dir.w > 0.5;
    let sea_level = frame.volumetric_params.z;
    let cloud_y = frame.volumetric_params.w;

    let depth_dims = vec2<f32>(textureDimensions(scene_depth_tex));
    let depth_px = vec2<i32>(clamp(in.uv * depth_dims, vec2<f32>(0.0), depth_dims - vec2<f32>(1.0)));
    let scene_d = textureLoad(scene_depth_tex, depth_px, 0);

    var ray_origin: vec3<f32>;
    var ray_dir: vec3<f32>;
    var t_start: f32;
    var t_end: f32;

    if is_iso {
        let near_w = reconstruct_world(in.uv, 1.0);
        let far_w = reconstruct_world(in.uv, 0.0);
        let full_v = far_w - near_w;
        let full_len = length(full_v);
        ray_origin = near_w;
        ray_dir = full_v / max(full_len, 0.001);
        let hit_dist = select(full_len * 0.5, length(reconstruct_world(in.uv, scene_d) - near_w), scene_d > 1e-5);
        t_end = hit_dist;
        t_start = max(0.0, hit_dist - 190.0);
    } else {
        ray_origin = frame.camera_pos.xyz;
        if scene_d > 1e-5 {
            let hit_w = reconstruct_world(in.uv, scene_d);
            let to_hit = hit_w - ray_origin;
            let hit_dist = length(to_hit);
            ray_dir = to_hit / max(hit_dist, 0.001);
            t_start = 4.0;
            t_end = min(hit_dist, 210.0);
        } else {
            let mid_w = reconstruct_world(in.uv, 0.5);
            ray_dir = normalize(mid_w - ray_origin);
            t_start = 8.0;
            t_end = 210.0;
        }
    }

    let span = t_end - t_start;
    if span <= 2.0 {
        return vec4<f32>(0.0);
    }

    let steps = clamp(i32(frame.volumetric_params.y), 6, 12);
    let step_len = span / f32(steps);
    let jitter = ign(in.clip_pos.xy + vec2<f32>(fract(frame.camera_pos.w * 0.25) * 13.0));
    let use_clouds = frame.render_flags.z > 0.5;
    let use_probes = probe_grid.origin_probes.w != 0 && frame.render_flags.w > 0.5;

    var accum = 0.0;
    for (var s = 0; s < steps; s++) {
        let t = t_start + (f32(s) + jitter) * step_len;
        let p = ray_origin + ray_dir * t;
        if p.y < 2.0 || p.y > cloud_y + 12.0 {
            continue;
        }

        var air_open = 1.0;
        if use_probes {
            air_open = sample_air_sky_visibility(p);
            if air_open < 0.12 {
                continue;
            }
            air_open = smoothstep(0.12, 0.68, air_open);
        }

        let cloud_shaft = select(1.0, eval_cloud_shaft(p, eff_sun, cloud_y), use_clouds);
        if cloud_shaft <= 0.005 {
            continue;
        }
        let hit_res = trace_brickmap_shadow(p, eff_sun, 30, 190.0);
        if hit_res.x < 0.5 {
            continue;
        }
        let h_above = max(p.y - (sea_level + 2.0), 0.0);
        let mist_density = 0.32 + 0.68 * exp(-h_above * 0.015);
        accum += cloud_shaft * mist_density * air_open * (step_len / 180.0);
    }

    let sun_cos = clamp(dot(ray_dir, eff_sun), -1.0, 1.0);
    // Tighter forward Mie cone: radiant golden-honey shafts toward sun, zero milky haze looking away!
    let phase_fp = 0.075 + hg_phase(sun_cos, 0.74) * 1.32 + hg_phase(sun_cos, 0.34) * 0.32;
    let phase_iso = 0.48;
    let phase = select(phase_fp, phase_iso, is_iso);

    let golden_lift = 1.0 + atm.golden * 0.28;
    let intensity = select(0.138, 0.085, is_iso) * strength * beam_energy * underground_fade * golden_lift;
    let radiance = min(atm.beam_tint * accum * phase * intensity, vec3<f32>(0.32));
    return vec4<f32>(radiance, 1.0);
}
