// World-Space Cached Light Probes RTGI Multi-Bounce Compute Shader (Vox Engine v4).
// Imports unified vox::atmosphere and vox::brickmap_dda (compiled with BRICKMAP_COMPUTE).

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    eval_sky_hdr,
    DIM_OVERWORLD,
}
#import vox::brickmap_dda::{
    LightProbe,
    is_voxel_solid_local,
    trace_brickmap_gi,
    probe_slot,
    brickmap,
    materials_lut,
    probe_grid,
    probes,
    dispatch_indices,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

const GOLDEN_ANGLE: f32 = 2.39996323;

fn slot_to_world_probe_coord(slot: u32) -> vec3<i32> {
    let gx_dim = probe_grid.dims_and_dispatch.x;
    let gy_dim = probe_grid.dims_and_dispatch.y;
    let gz_dim = probe_grid.dims_and_dispatch.z;

    let sx = i32(slot % gx_dim);
    let sz = i32((slot / gx_dim) % gz_dim);
    let sy = i32(slot / (gx_dim * gz_dim));

    let ox = probe_grid.origin_probes.x;
    let oy = probe_grid.origin_probes.y;
    let oz = probe_grid.origin_probes.z;

    let gx = ox + ((sx - ox) % i32(gx_dim) + i32(gx_dim)) % i32(gx_dim);
    let gy = oy + ((sy - oy) % i32(gy_dim) + i32(gy_dim)) % i32(gy_dim);
    let gz = oz + ((sz - oz) % i32(gz_dim) + i32(gz_dim)) % i32(gz_dim);
    return vec3<i32>(gx, gy, gz);
}

fn eval_probe_dir_rgb(p: LightProbe, n: vec3<f32>) -> vec3<f32> {
    let n2 = n * n;
    let cx = select(p.faces[1].rgb, p.faces[0].rgb, n.x >= 0.0);
    let cy = select(p.faces[3].rgb, p.faces[2].rgb, n.y >= 0.0);
    let cz = select(p.faces[5].rgb, p.faces[4].rgb, n.z >= 0.0);
    return cx * n2.x + cy * n2.y + cz * n2.z;
}

fn sample_cached_probe_bounce(
    hit_pos: vec3<f32>,
    hit_normal: vec3<f32>,
    self_slot: u32,
    prev_self: LightProbe,
) -> vec3<f32> {
    let spacing = probe_grid.params.x;
    let sample_pos = hit_pos + hit_normal * 0.75;
    let rel = (sample_pos - vec3<f32>(spacing * 0.5)) / spacing;
    let base_g = vec3<i32>(floor(rel));
    let frac_g = fract(rel);

    let origin = probe_grid.origin_probes.xyz;
    let dims = vec3<i32>(probe_grid.dims_and_dispatch.xyz);

    if base_g.x < origin.x - 1 || base_g.y < origin.y - 1 || base_g.z < origin.z - 1
        || base_g.x >= origin.x + dims.x || base_g.y >= origin.y + dims.y || base_g.z >= origin.z + dims.z
    {
        return vec3<f32>(0.0);
    }

    var irr_sum = vec3<f32>(0.0);
    var w_sum = 0.0;

    for (var dz = 0; dz <= 1; dz++) {
        let wz = select(1.0 - frac_g.z, frac_g.z, dz == 1);
        for (var dy = 0; dy <= 1; dy++) {
            let wy = select(1.0 - frac_g.y, frac_g.y, dy == 1);
            for (var dx = 0; dx <= 1; dx++) {
                let wx = select(1.0 - frac_g.x, frac_g.x, dx == 1);
                let g = base_g + vec3<i32>(dx, dy, dz);
                if g.x < origin.x || g.y < origin.y || g.z < origin.z
                    || g.x >= origin.x + dims.x || g.y >= origin.y + dims.y || g.z >= origin.z + dims.z
                {
                    continue;
                }
                let p_slot = probe_slot(g);
                var p: LightProbe;
                if p_slot == self_slot {
                    p = prev_self;
                } else {
                    p = probes[p_slot];
                }
                if p.pos_valid.w < 0.5 {
                    continue;
                }
                let to_p = p.pos_valid.xyz - hit_pos;
                let dir_w = clamp(dot(normalize(to_p + vec3<f32>(1e-4)), hit_normal) * 0.5 + 0.5, 0.05, 1.0);
                let w = wx * wy * wz * dir_w;
                irr_sum += eval_probe_dir_rgb(p, hit_normal) * w;
                w_sum += w;
            }
        }
    }

    if w_sum <= 1e-4 {
        return vec3<f32>(0.0);
    }
    return min(irr_sum / w_sum, vec3<f32>(3.5));
}

@compute @workgroup_size(64)
fn cs_update_probes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= probe_grid.dims_and_dispatch.w || brickmap.origin_bricks.w == 0 {
        return;
    }

    let packed = dispatch_indices[idx];
    let slot = packed & 0xFFFFu;
    let is_stale = (packed & (1u << 16u)) != 0u;

    let spacing = probe_grid.params.x;
    let gcoord = slot_to_world_probe_coord(slot);
    var world_pos = vec3<f32>(gcoord) * spacing + vec3<f32>(spacing * 0.5);

    let origin_vox = brickmap.origin_bricks.xyz * 8;
    let center_local = vec3<i32>(floor(world_pos)) - origin_vox;

    var valid = !is_voxel_solid_local(center_local);
    if !valid {
        let offsets = array<vec3<f32>, 14>(
            vec3<f32>(0.0, 2.5, 0.0),
            vec3<f32>(0.0, -2.5, 0.0),
            vec3<f32>(2.5, 0.0, 0.0),
            vec3<f32>(-2.5, 0.0, 0.0),
            vec3<f32>(0.0, 0.0, 2.5),
            vec3<f32>(0.0, 0.0, -2.5),
            vec3<f32>(0.0, 4.0, 0.0),
            vec3<f32>(3.5, 2.0, 0.0),
            vec3<f32>(-3.5, 2.0, 0.0),
            vec3<f32>(0.0, 2.0, 3.5),
            vec3<f32>(0.0, 2.0, -3.5),
            vec3<f32>(0.0, -4.0, 0.0),
            vec3<f32>(3.5, 0.0, 3.5),
            vec3<f32>(-3.5, 0.0, -3.5),
        );
        for (var o = 0; o < 14; o++) {
            let cand = world_pos + offsets[o];
            let cand_local = vec3<i32>(floor(cand)) - origin_vox;
            if !is_voxel_solid_local(cand_local) {
                world_pos = cand;
                valid = true;
                break;
            }
        }
    }

    if !valid {
        var empty_probe: LightProbe;
        for (var f = 0; f < 6; f++) {
            empty_probe.faces[f] = vec4<f32>(0.0);
        }
        empty_probe.pos_valid = vec4<f32>(world_pos, 0.0);
        probes[slot] = empty_probe;
        return;
    }

    let prev = probes[slot];
    let was_valid = prev.pos_valid.w > 0.5;

    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);
    let eff_sun = atm.eff_sun;
    let light_energy = atm.light_energy;
    let sun_color = atm.sun_color * 0.82;
    let sky_bounce_col = atm.sky_hemi * 0.48;

    var accum_rgb = array<vec3<f32>, 6>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    var accum_sky = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var accum_w = array<f32, 6>(0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001);

    let ray_count = clamp(u32(probe_grid.params.y), 24u, 48u);
    let hash_rot = fract(sin(dot(vec3<f32>(gcoord), vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453) * 6.283185;
    let underground_sky = select(1.0, smoothstep(-28.0, 4.0, world_pos.y), atm.dim_id == DIM_OVERWORLD);
    let deep_mantle = smoothstep(-145.0, -205.0, world_pos.y);
    let cavern_miss_col = mix(vec3<f32>(0.004, 0.008, 0.016), vec3<f32>(0.014, 0.005, 0.006), deep_mantle);

    for (var i = 0u; i < ray_count; i++) {
        let fi = f32(i) + 0.5;
        let y_dir = 1.0 - (2.0 * fi) / f32(ray_count);
        let r_xy = sqrt(max(1.0 - y_dir * y_dir, 0.0));
        let theta = GOLDEN_ANGLE * fi + hash_rot;
        let ray_dir = normalize(vec3<f32>(cos(theta) * r_xy, y_dir, sin(theta) * r_xy));

        let hit = trace_brickmap_gi(world_pos, ray_dir, 64, 68.0);
        var rad = vec3<f32>(0.0);
        var sky_vis = 0.0;

        if !hit.hit {
            let sky_rad = eval_sky_hdr(ray_dir, sun, frame.camera_pos.w, frame.weather_params, frame.env_params, false) * 0.42;
            rad = mix(cavern_miss_col, sky_rad, underground_sky);
            sky_vis = underground_sky;
        } else {
            let mat = materials_lut[hit.mat_id];
            let base_albedo = mat.albedo_roughness.xyz;
            let alb_luma = dot(base_albedo, vec3<f32>(0.299, 0.587, 0.114));
            let bounce_albedo = max(mix(vec3<f32>(alb_luma), base_albedo, 1.24), vec3<f32>(0.0));
            let is_foliage_mat = mat.emissive_flags.w > 0.5 && mat.emissive_flags.w < 1.5;

            let em = mat.emissive_flags.xyz;
            if (em.x + em.y + em.z) > 0.001 {
                let em_att = 1.0 / (1.0 + 0.0095 * hit.dist * hit.dist + 0.025 * hit.dist);
                rad += em * em_att * 1.92;
            }

            let hit_pos = world_pos + ray_dir * hit.dist + hit.normal * 0.08;
            let hit_sky = select(1.0, smoothstep(-28.0, 4.0, hit_pos.y), atm.dim_id == DIM_OVERWORLD);
            let raw_ndl = dot(hit.normal, eff_sun);
            let ndl = max(raw_ndl, 0.0);
            if atm.direct_sun_energy > 0.01 && hit_sky > 0.005 {
                if ndl > 0.01 {
                    let shadow_hit = trace_brickmap_gi(hit_pos, eff_sun, 42, 60.0);
                    if !shadow_hit.hit {
                        rad += bounce_albedo * sun_color * ndl * 1.12 * hit_sky;
                    }
                } else if is_foliage_mat {
                    let canopy_pos = world_pos + ray_dir * hit.dist + eff_sun * 0.85;
                    let canopy_shadow = trace_brickmap_gi(canopy_pos, eff_sun, 24, 36.0);
                    if !canopy_shadow.hit {
                        let trans = max(-raw_ndl, 0.0) * 0.45 + 0.15;
                        rad += bounce_albedo * sun_color * trans * 0.72 * hit_sky;
                    }
                }
            }
            if (light_energy > 0.01 || atm.moon_energy > 0.02) && hit_sky > 0.005 {
                if atm.moon_energy > 0.02 {
                    let moon_ndl = max(dot(hit.normal, atm.moon_dir), 0.0);
                    if moon_ndl > 0.01 {
                        rad += bounce_albedo * atm.moon_color * moon_ndl * 0.65 * hit_sky;
                    }
                }
                if hit.normal.y > 0.25 {
                    let up_hit = trace_brickmap_gi(hit_pos, vec3<f32>(0.0, 1.0, 0.0), 20, 26.0);
                    if !up_hit.hit {
                        rad += base_albedo * sky_bounce_col * max(light_energy, atm.moon_energy * 0.5) * 0.36 * hit_sky;
                    }
                }
            }

            let prev_bounce = sample_cached_probe_bounce(hit_pos, hit.normal, slot, prev);
            rad += bounce_albedo * prev_bounce * 0.55;
        }

        let wx_p = max(ray_dir.x, 0.0);
        let wx_n = max(-ray_dir.x, 0.0);
        let wy_p = max(ray_dir.y, 0.0);
        let wy_n = max(-ray_dir.y, 0.0);
        let wz_p = max(ray_dir.z, 0.0);
        let wz_n = max(-ray_dir.z, 0.0);

        accum_rgb[0] += rad * wx_p; accum_sky[0] += sky_vis * wx_p; accum_w[0] += wx_p;
        accum_rgb[1] += rad * wx_n; accum_sky[1] += sky_vis * wx_n; accum_w[1] += wx_n;
        accum_rgb[2] += rad * wy_p; accum_sky[2] += sky_vis * wy_p; accum_w[2] += wy_p;
        accum_rgb[3] += rad * wy_n; accum_sky[3] += sky_vis * wy_n; accum_w[3] += wy_n;
        accum_rgb[4] += rad * wz_p; accum_sky[4] += sky_vis * wz_p; accum_w[4] += wz_p;
        accum_rgb[5] += rad * wz_n; accum_sky[5] += sky_vis * wz_n; accum_w[5] += wz_n;
    }

    let blend = select(0.35, 1.0, is_stale || !was_valid);

    var out_probe: LightProbe;
    for (var f = 0; f < 6; f++) {
        let inv_w = 1.0 / accum_w[f];
        let fresh = vec4<f32>(accum_rgb[f] * inv_w, accum_sky[f] * inv_w);
        out_probe.faces[f] = mix(prev.faces[f], fresh, blend);
    }
    out_probe.pos_valid = vec4<f32>(world_pos, 1.0);
    probes[slot] = out_probe;
}
