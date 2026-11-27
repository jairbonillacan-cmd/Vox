// Articulated 3D Voxel Mobs, First-Person Held-Block Viewmodel & Block-Break Crack Overlay (Vox Engine v4).
// Imports unified vox::atmosphere and vox::brickmap_dda (compiled with BRICKMAP_GROUP_1).

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    eval_sky_hdr,
    eval_cloud_shadow_factor,
    apply_unified_fog,
    DIM_OVERWORLD,
    DIM_UMBRA,
    WEATHER_SANDSTORM,
}
#import vox::brickmap_dda::{
    trace_brickmap_shadow,
    sample_rtgi_probes,
    probe_grid,
}

struct ViewmodelUniforms {
    model_view_proj: mat4x4<f32>,
    camera_right: vec4<f32>,      // xyz = world right, w = opacity
    camera_up: vec4<f32>,         // xyz = world up, w = is_portal_or_glass (0=solid, 1=glass, 2=portal)
    camera_fwd: vec4<f32>,        // xyz = world fwd, w = swing
    face_tiles_0: vec4<u32>,      // +X, -X, +Y, -Y
    face_tiles_1: vec4<u32>,      // +Z, -Z, is_emissive, pad
    emissive_rgb: vec4<f32>,      // xyz = HDR emissive tint, w = roughness_hint
}

struct BreakUniforms {
    block_pos_stage: vec4<f32>,   // xyz = targeted voxel integer origin, w = break_progress (0..1)
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(2) @binding(0) var voxel_albedo: texture_2d_array<f32>;
@group(2) @binding(1) var voxel_pbr: texture_2d_array<f32>;
@group(2) @binding(2) var voxel_sampler: sampler;

@group(3) @binding(0) var<uniform> viewmodel: ViewmodelUniforms;
@group(3) @binding(1) var<uniform> break_ov: BreakUniforms;

struct CubeVertIn {
    @location(0) local_pos: vec3<f32>, // [-1..1]^3
    @location(1) normal: vec3<f32>,
    @location(2) uv_face: vec3<f32>,   // xy = face UV [0..1], z = face_dir (0..5)
}

struct MobInstIn {
    @location(3) center: vec3<f32>,
    @location(4) yaw: f32,
    @location(5) half_extents: vec3<f32>,
    @location(6) pitch: f32,
    @location(7) color_rgb: vec3<f32>,
    @location(8) emissive: f32,
}

struct MobVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color_rgb: vec3<f32>,
    @location(4) emissive: f32,
}

// Locked contract (#111): matches PlayerController (`yaw=0` faces `+X`, `right=+Z`, `up=+Y`):
// 1. Pitch around local `+Z`
// 2. Yaw around world `+Y`
fn rotate_pitch_yaw(v: vec3<f32>, pitch: f32, yaw: f32) -> vec3<f32> {
    let cp = cos(pitch);
    let sp = sin(pitch);
    let x1 = v.x * cp - v.y * sp;
    let y1 = v.x * sp + v.y * cp;
    let z1 = v.z;
    let cy = cos(yaw);
    let sy = sin(yaw);
    let wx = x1 * cy - z1 * sy;
    let wy = y1;
    let wz = x1 * sy + z1 * cy;
    return vec3<f32>(wx, wy, wz);
}

// =========================================================================
// 1. ARTICULATED 3D VOXEL MOBS (`vs_mob` / `fs_mob`)
// =========================================================================

@vertex
fn vs_mob(v: CubeVertIn, inst: MobInstIn) -> MobVsOut {
    let scaled = v.local_pos * inst.half_extents;
    let world_pos = inst.center + rotate_pitch_yaw(scaled, inst.pitch, inst.yaw);
    let world_n = normalize(rotate_pitch_yaw(v.normal, inst.pitch, inst.yaw));

    var out: MobVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = world_n;
    out.uv = v.uv_face.xy;
    out.color_rgb = inst.color_rgb;
    out.emissive = inst.emissive;
    return out;
}

@fragment
fn fs_mob(in: MobVsOut) -> @location(0) vec4<f32> {
    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);
    let n = normalize(in.normal);
    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let v_to_cam = -view_dir;
    let is_iso = frame.sun_dir.w > 0.5;

    // Crisp handcrafted bevel micro-AO along voxel box seams
    let edge_d = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    let edge_ao = mix(0.68, 1.0, smoothstep(0.0, 0.16, edge_d));

    var albedo = in.color_rgb;
    var roughness = 0.72;
    let surface_sun_mask = select(1.0, smoothstep(-28.0, 4.0, in.world_pos.y), atm.dim_id == DIM_OVERWORLD);

    // Weather wetness on mobs
    if atm.wetness > 0.001 && atm.dim_id != DIM_UMBRA && atm.weather_kind != WEATHER_SANDSTORM && surface_sun_mask > 0.01 {
        let up_w = smoothstep(-0.1, 0.7, n.y) * atm.wetness * surface_sun_mask;
        albedo *= mix(1.0, 0.78, up_w);
        roughness = mix(roughness, 0.14, up_w * 0.85);
    }

    let eff_sun = atm.eff_sun;
    let ndl = max(dot(n, eff_sun), 0.0);
    let sun_color = atm.sun_color * surface_sun_mask;

    var shadow = 1.0;
    if ndl > 0.005 && atm.direct_sun_energy > 0.01 && surface_sun_mask > 0.005 {
        if frame.render_flags.z > 0.5 {
            shadow *= eval_cloud_shadow_factor(
                in.world_pos,
                eff_sun,
                frame.camera_pos.w,
                frame.volumetric_params.w,
                frame.weather_params,
                frame.env_params,
            );
        }
        // DDA shadow on Medium+ (0 cost on Low!)
        if frame.render_flags.x > 0.5 && dist < 160.0 {
            let max_steps = min(clamp(i32(frame.render_flags.y), 24, 128), 96);
            let hit_res = trace_brickmap_shadow(in.world_pos + n * 0.08 + eff_sun * 0.04, eff_sun, max_steps, 140.0);
            if hit_res.x < 0.5 {
                shadow *= smoothstep(10.0, 52.0, hit_res.y) * 0.16;
            }
        }
    } else {
        shadow = 0.0;
    }

    let hemi_t = n.y * 0.5 + 0.5;
    var indirect = mix(atm.ground_bounce, atm.sky_hemi, hemi_t) * 0.52;
    var mob_sky_vis = 0.75 * surface_sun_mask;
    if frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0 {
        let rtgi = sample_rtgi_probes(in.world_pos, n, frame.render_flags.w);
        let rtgi_indirect = rtgi.irradiance * 0.72 + atm.sky_hemi * rtgi.sky_vis * 0.16 + vec3<f32>(0.008, 0.011, 0.016) * max(atm.light_energy, 0.22);
        indirect = mix(indirect, rtgi_indirect, rtgi.confidence);
        mob_sky_vis = mix(mob_sky_vis, rtgi.sky_vis, rtgi.confidence);
    } else {
        let half_lambert = dot(n, eff_sun) * 0.5 + 0.5;
        indirect = mix(atm.ground_bounce * 0.76, atm.sky_hemi * 0.80, hemi_t) + sun_color * (0.065 * half_lambert);
    }

    let h_raw = eff_sun + v_to_cam;
    let h_len = length(h_raw);
    let h_vec = select(vec3<f32>(0.0, 1.0, 0.0), h_raw / h_len, h_len > 1e-4);
    let spec_pow = mix(96.0, 12.0, roughness * roughness);
    let spec = pow(max(dot(n, h_vec), 0.0), spec_pow) * mix(0.04, 0.14, 1.0 - roughness) * shadow * ndl;

    // Subtle directional moonlight on mobs at night
    var moon_diffuse = vec3<f32>(0.0);
    if atm.moon_energy > 0.01 && surface_sun_mask > 0.005 {
        let mndl = max(dot(n, atm.moon_dir), 0.0);
        moon_diffuse = albedo * atm.moon_color * (0.16 + 0.84 * mndl) * mix(0.32, 1.0, mob_sky_vis) * surface_sun_mask;
    }

    // Crisp 3D voxel face contrast (+Y brightest, +X/-X/+Z/-Z sculpted distinctly, -Y shadowed)
    let up_shade = mix(0.62, 1.08, clamp(hemi_t, 0.0, 1.0));
    let side_contrast = 1.0 + 0.11 * n.x - 0.08 * abs(n.z) + 0.04 * n.z;
    let dir_shade = clamp(up_shade * mix(side_contrast, 1.0, abs(n.y)), 0.58, 1.10);
    var lit = (albedo * sun_color * ndl * shadow * 1.24 + moon_diffuse + albedo * indirect * dir_shade) * edge_ao + sun_color * spec;

    // HDR Emissive glow (Stone Golem runes, Fireflies, AbyssDrifter cores!)
    if in.emissive > 0.001 {
        let pulse = 0.90 + 0.10 * sin(frame.camera_pos.w * 3.2 + in.world_pos.x * 0.8);
        lit += in.color_rgb * in.emissive * 2.85 * pulse;
    }

    let final_hdr = apply_unified_fog(
        lit,
        in.world_pos,
        frame.camera_pos.xyz,
        view_dir,
        dist,
        sun,
        frame.fog_params,
        frame.volumetric_params,
        frame.weather_params,
        frame.env_params,
        frame.underwater_params,
        frame.camera_pos.w,
        smoothstep(0.18, 0.72, max(n.y, 0.0)),
        1.0,
        is_iso,
    );
    return vec4<f32>(final_hdr, 1.0);
}

// =========================================================================
// 2. FIRST-PERSON HELD-BLOCK VIEWMODEL (`vs_viewmodel` / `fs_viewmodel`)
// =========================================================================

struct VmVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) tex_layer: u32,
}

fn select_vm_tile(face_dir: u32) -> u32 {
    switch face_dir {
        case 0u: { return viewmodel.face_tiles_0.x; }
        case 1u: { return viewmodel.face_tiles_0.y; }
        case 2u: { return viewmodel.face_tiles_0.z; }
        case 3u: { return viewmodel.face_tiles_0.w; }
        case 4u: { return viewmodel.face_tiles_1.x; }
        default: { return viewmodel.face_tiles_1.y; }
    }
}

@vertex
fn vs_viewmodel(v: CubeVertIn) -> VmVsOut {
    let face_dir = u32(round(v.uv_face.z));
    // Transform local cube normal into camera-aligned world space for accurate sun/sky shading
    let wn = normalize(
        viewmodel.camera_right.xyz * v.normal.x
        + viewmodel.camera_up.xyz * v.normal.y
        - viewmodel.camera_fwd.xyz * v.normal.z
    );

    var out: VmVsOut;
    out.clip_pos = viewmodel.model_view_proj * vec4<f32>(v.local_pos, 1.0);
    out.world_normal = wn;
    out.uv = v.uv_face.xy;
    out.tex_layer = select_vm_tile(face_dir);
    return out;
}

@fragment
fn fs_viewmodel(in: VmVsOut) -> @location(0) vec4<f32> {
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    let tex_size = 16.0;
    let p = in.uv * tex_size;
    let fw = max(abs(duv_dx) + abs(duv_dy), vec2<f32>(1e-4)) * tex_size;
    let nearest_edge = floor(p + vec2<f32>(0.5));
    let p_aa = nearest_edge + clamp((p - nearest_edge) / min(fw, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
    let sample_uv = clamp(p_aa / tex_size, vec2<f32>(0.5 / tex_size), vec2<f32>(1.0 - 0.5 / tex_size));

    let albedo_rgba = textureSampleGrad(voxel_albedo, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    let pbr = textureSampleGrad(voxel_pbr, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    let albedo = albedo_rgba.rgb;
    let roughness = clamp(pbr.r, 0.08, 1.0);
    let micro_ao = mix(0.70, 1.0, pbr.g);
    let emissive_mask = pbr.b;

    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);
    let n = normalize(in.world_normal);
    let fwd_len = length(viewmodel.camera_fwd.xyz);
    let v_to_cam = select(vec3<f32>(0.0, 0.0, 1.0), -viewmodel.camera_fwd.xyz / fwd_len, fwd_len > 1e-4);

    let eye_pos = frame.camera_pos.xyz;
    let surface_mask = select(1.0, smoothstep(-28.0, 4.0, eye_pos.y), atm.dim_id == DIM_OVERWORLD);
    let vm_sun_color = atm.sun_color * surface_mask;
    let ndl = max(dot(n, atm.eff_sun), 0.0);
    let hemi_t = n.y * 0.5 + 0.5;

    // Sample local shadow + RTGI environment at eye position so held block blends cleanly in forests, caves & night!
    var vm_shadow = 1.0;
    if frame.render_flags.x > 0.5 && atm.direct_sun_energy > 0.01 && surface_mask > 0.01 {
        let hit_res = trace_brickmap_shadow(eye_pos + vec3<f32>(0.0, 0.12, 0.0), atm.eff_sun, 32, 72.0);
        if hit_res.x < 0.5 {
            vm_shadow = 0.24;
        }
    }

    let cave_amb = mix(vec3<f32>(0.016, 0.024, 0.042), vec3<f32>(0.036, 0.018, 0.016), smoothstep(-145.0, -205.0, eye_pos.y));
    let surface_amb = mix(atm.ground_bounce * 0.92, atm.sky_hemi * 0.96, hemi_t);
    var amb = mix(cave_amb, surface_amb, surface_mask);
    var vm_sky_vis = surface_mask;
    if frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0 {
        let rtgi = sample_rtgi_probes(eye_pos, n, frame.render_flags.w);
        let rtgi_amb = rtgi.irradiance * 0.85 + atm.sky_hemi * rtgi.sky_vis * surface_mask * 0.18;
        amb = mix(amb, rtgi_amb, rtgi.confidence * 0.72);
        vm_sky_vis = mix(surface_mask, rtgi.sky_vis, rtgi.confidence);
    }
    amb += vec3<f32>(0.012, 0.016, 0.024) * max(atm.light_energy * surface_mask, 0.18 + atm.moon_energy * 0.30);

    let moon_lit = atm.moon_color * (0.20 + 0.80 * max(dot(n, atm.moon_dir), 0.0)) * mix(0.30, 1.0, vm_sky_vis) * surface_mask;

    let h_raw = atm.eff_sun + v_to_cam;
    let h_len = length(h_raw);
    let h_vec = select(vec3<f32>(0.0, 1.0, 0.0), h_raw / h_len, h_len > 1e-4);
    let spec_pow = mix(128.0, 12.0, roughness * roughness);
    let spec = pow(max(dot(n, h_vec), 0.0), spec_pow) * mix(0.04, 0.14, 1.0 - roughness) * ndl * vm_shadow;

    // Distinct 3-face shading + subtle bevel so all 3 visible faces of the held block read crisply in 3D
    let vm_edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    let vm_bevel = mix(0.82, 1.0, smoothstep(0.0, 0.10, vm_edge));
    let up_shade = mix(0.64, 1.08, clamp(hemi_t, 0.0, 1.0));
    let side_contrast = 1.0 + 0.10 * n.x - 0.07 * abs(n.z) + 0.04 * n.z;
    let dir_shade = clamp(up_shade * mix(side_contrast, 1.0, abs(n.y)), 0.60, 1.10);
    var lit = (albedo * vm_sun_color * (0.14 + 0.86 * ndl) * vm_shadow * 0.92 + albedo * (amb + moon_lit))
        * dir_shade * micro_ao * vm_bevel
        + vm_sun_color * spec;

    if frame.underwater_params.x > 0.5 {
        let is_swamp = frame.underwater_params.x > 1.5;
        let uw_vm_tint = select(vec3<f32>(0.54, 0.90, 1.02), vec3<f32>(0.50, 0.78, 0.52), is_swamp);
        lit *= uw_vm_tint;
    }

    // Glass / Portal held-block sheen
    let mode = viewmodel.camera_up.w;
    var alpha = 1.0;
    if mode > 0.5 {
        let ndv = max(dot(n, v_to_cam), 0.0);
        let fres = 0.08 + 0.92 * pow(1.0 - ndv, 3.6);
        let refl_d = reflect(-v_to_cam, n);
        let sky_r = eval_sky_hdr(
            vec3<f32>(refl_d.x, max(refl_d.y, 0.05), refl_d.z),
            sun,
            frame.camera_pos.w,
            frame.weather_params,
            frame.env_params,
            false,
        );
        lit += sky_r * fres * 0.45;
        alpha = clamp(max(albedo_rgba.a, viewmodel.camera_right.w) + fres * 0.32, 0.38, 0.96);
    }

    if viewmodel.face_tiles_1.z != 0u || emissive_mask > 0.05 {
        let em_strength = max(emissive_mask, select(0.0, 0.65, viewmodel.face_tiles_1.z != 0u));
        lit += max(viewmodel.emissive_rgb.rgb, albedo * 1.6) * em_strength * 0.85;
    }

    return vec4<f32>(lit, alpha);
}

// =========================================================================
// 3. BLOCK-BREAKING CRACK OVERLAY (`vs_crack` / `fs_crack`)
// =========================================================================

struct CrackVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) stage: f32,
}

@vertex
fn vs_crack(v: CubeVertIn) -> CrackVsOut {
    // Slightly expanded outside unit voxel [bx..bx+1] to prevent Z-fighting
    let center = break_ov.block_pos_stage.xyz + vec3<f32>(0.5, 0.5, 0.5);
    let world_pos = center + v.local_pos * 0.504;
    var clip = frame.view_proj * vec4<f32>(world_pos, 1.0);
    clip.z += 0.00014 * clip.w;

    var out: CrackVsOut;
    out.clip_pos = clip;
    out.uv = v.uv_face.xy;
    out.stage = clamp(break_ov.block_pos_stage.w, 0.0, 1.0);
    return out;
}

fn crack_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

@fragment
fn fs_crack(in: CrackVsOut) -> @location(0) vec4<f32> {
    if in.stage <= 0.01 {
        discard;
    }
    // Quantize to crisp 16x16 pixel-art grid
    let px = floor(clamp(in.uv, vec2<f32>(0.0), vec2<f32>(0.999)) * 16.0);
    let centered = (px - vec2<f32>(7.5, 7.5)) / 7.5;
    let r = length(centered);
    let angle = atan2(centered.y, centered.x);

    // Quantize break progress into 10 tactile crack stages (0..9)
    let stage_step = floor(in.stage * 9.99) / 9.0;
    let reach = 0.22 + stage_step * 0.98;

    // 5 radiating jagged fracture branches + secondary pixel forks
    let jitter = (crack_hash(floor(px * 0.5)) - 0.5) * 0.55;
    let branch_wave = abs(sin((angle + jitter * 0.75) * 2.5 + r * 3.2));
    let sub_wave = abs(cos((angle - jitter * 0.90) * 4.5 - r * 5.0));

    let width_main = 0.14 + stage_step * 0.16;
    let width_sub = 0.08 + stage_step * 0.11;
    let on_main = branch_wave < width_main && r < reach;
    let on_sub = sub_wave < width_sub && r < reach * 0.78 && stage_step > 0.22;
    let center_chip = r < (0.14 + stage_step * 0.18);

    if !(on_main || on_sub || center_chip) {
        discard;
    }

    // Pixelated fracture edge shading (deep dark fissure + subtle chipped rim highlight)
    let deep_core = (branch_wave < width_main * 0.55 && r < reach * 0.90) || r < (0.10 + stage_step * 0.12);
    let col = select(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.015, 0.015, 0.018), deep_core);
    let alpha = select(0.58, 0.86, deep_core) * (0.55 + 0.45 * stage_step);
    return vec4<f32>(col, alpha);
}
