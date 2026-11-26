// Compute Shader de World-Space Cached Light Probes RTGI Multi-Rebote (Vox v3):
// - Sincronizado con GPU Brickmap `48 × 24 × 48` (192 m verticales) y grilla `32 × 24 × 32` (`spacing = 8.0` = 192 m).
// - Cada probe trazada dispara 40 rayos DDA en espiral dorada de Fibonacci con caché de brick 8³.
// - 2.º+ rebote real leyendo la irradiancia en caché + sangrado HDR de emisivos + atardecer rosa-ámbar (18:45).
// - Filtrado temporal EMA suave (`0.35` en rotación continua para cero parpadeo, `1.0` snap en `stale`).

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,        // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,           // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,        // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>,      // x = rt_sun_shadows (0/1), y = rt_shadow_steps, z = cloud_shadows (0/1), w = probe_gi_enabled (0/1)
    volumetric_params: vec4<f32>, // x = vol_strength, y = vol_steps, z = sea_level, w = cloud_height
}

struct BrickmapHeader {
    origin_bricks: vec4<i32>, // xyz = bx0, by0, bz0; w = valid_flag
    dims_bricks: vec4<u32>,   // xyz = 48, 24, 48; w = detailed_brick_count
}

struct MaterialEntry {
    albedo_roughness: vec4<f32>, // xyz = linear albedo, w = roughness
    emissive_flags: vec4<f32>,   // xyz = linear HDR emissive, w = 0 opaque / 1 foliage / 2 water
}

struct ProbeGridUniforms {
    origin_probes: vec4<i32>,     // xyz = origin in probe coords, w = enabled
    dims_and_dispatch: vec4<u32>, // xyz = 32, 24, 32; w = dispatch_count
    params: vec4<f32>,            // x = spacing (8.0), y = rays_per_probe, z = frame_idx, w = brickmap_valid
}

struct LightProbe {
    faces: array<vec4<f32>, 6>, // +X, -X, +Y, -Y, +Z, -Z (rgb = irradiance, w = sky visibility)
    pos_valid: vec4<f32>,       // xyz = world pos, w = validity (> 0.5 valid)
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(1) @binding(0) var<uniform> brickmap: BrickmapHeader;
@group(1) @binding(1) var<storage, read> brick_grid: array<u32>;
@group(1) @binding(2) var<storage, read> brick_occupancy: array<u32>;
@group(1) @binding(3) var<storage, read> brick_materials: array<u32>;
@group(1) @binding(4) var<storage, read> materials_lut: array<MaterialEntry>;
@group(1) @binding(5) var<uniform> probe_grid: ProbeGridUniforms;
@group(1) @binding(6) var<storage, read_write> probes: array<LightProbe>;
@group(1) @binding(7) var<storage, read> dispatch_indices: array<u32>;

const UNIFORM_BRICK_FLAG: u32 = 0x80000000u;
const GOLDEN_ANGLE: f32 = 2.39996323;

fn eval_sky_radiance(dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);

    let zenith_day = vec3<f32>(0.036, 0.21, 0.80);
    let zenith_golden = mix(vec3<f32>(0.034, 0.19, 0.72), vec3<f32>(0.085, 0.11, 0.48), is_evening * 0.65);
    let zenith_sunset = vec3<f32>(0.42, 0.10, 0.34);
    let zenith_night = vec3<f32>(0.010, 0.020, 0.056);
    var zenith = mix(mix(zenith_night, zenith_day, day), zenith_golden, golden * 0.58);
    zenith = mix(zenith, zenith_sunset, deep_sunset * 0.80);

    let horizon_day = vec3<f32>(0.42, 0.68, 0.96);
    let horizon_cool_golden = mix(vec3<f32>(0.32, 0.52, 0.84), vec3<f32>(0.44, 0.32, 0.66), is_evening * 0.60);
    let horizon_sunset = vec3<f32>(1.12, 0.26, 0.44);
    let horizon_night = vec3<f32>(0.022, 0.038, 0.082);
    var horizon = mix(mix(horizon_night, horizon_day, day), horizon_cool_golden, golden * 0.56);
    horizon = mix(horizon, horizon_sunset, deep_sunset * 0.84);

    let sun_side = smoothstep(-0.20, 0.85, dot(dir, sun));
    horizon = mix(horizon, vec3<f32>(1.78, 0.78, 0.32), golden * sun_side * 0.76);
    horizon = mix(horizon, vec3<f32>(2.05, 0.60, 0.28), deep_sunset * sun_side * 0.72);

    let up = clamp(dir.y, 0.0, 1.0);
    var col = mix(horizon, zenith, pow(up, 0.48));
    let sun_cos = max(dot(dir, sun), 0.0);
    let sun_tint = mix(
        mix(vec3<f32>(1.06, 0.96, 0.84), vec3<f32>(1.56, 0.74, 0.30), golden),
        vec3<f32>(1.88, 0.52, 0.34),
        deep_sunset * 0.72
    );
    col += sun_tint * pow(sun_cos, 8.0) * (0.22 + golden * 0.46 + deep_sunset * 0.45) * max(day, deep_sunset * 0.65);
    return col;
}

fn is_voxel_solid_local(v: vec3<i32>) -> bool {
    let dims = vec3<i32>(brickmap.dims_bricks.xyz);
    let max_v = dims * 8;
    if v.x < 0 || v.y < 0 || v.z < 0 || v.x >= max_v.x || v.y >= max_v.y || v.z >= max_v.z {
        return false;
    }
    let b = v >> vec3<u32>(3u);
    let b_idx = u32(b.x) + u32(b.z) * brickmap.dims_bricks.x
        + u32(b.y) * brickmap.dims_bricks.x * brickmap.dims_bricks.z;
    let cell = brick_grid[b_idx];
    if cell == 0u {
        return false;
    }
    if (cell & UNIFORM_BRICK_FLAG) != 0u {
        let mat = cell & 0xFFFFu;
        return mat != 0u && mat != 6u && mat != 56u;
    }
    let slot = cell - 1u;
    let lx = u32(v.x & 7);
    let ly = u32(v.y & 7);
    let lz = u32(v.z & 7);
    let bit_idx = lx + (lz << 3u) + (ly << 6u);
    let word = brick_occupancy[slot * 16u + (bit_idx >> 5u)];
    return (word & (1u << (bit_idx & 31u))) != 0u;
}

struct TraceHit {
    hit: bool,
    dist: f32,
    normal: vec3<f32>,
    mat_id: u32,
}

fn trace_brickmap(ro_world: vec3<f32>, rd_in: vec3<f32>, max_steps: i32, max_dist: f32) -> TraceHit {
    var result: TraceHit;
    result.hit = false;
    result.dist = max_dist;
    result.normal = vec3<f32>(0.0, 1.0, 0.0);
    result.mat_id = 0u;

    let origin_vox = vec3<f32>(brickmap.origin_bricks.xyz * 8);
    let size_vox = vec3<f32>(brickmap.dims_bricks.xyz * 8u);
    let dims = vec3<i32>(brickmap.dims_bricks.xyz);
    let dims_x = brickmap.dims_bricks.x;
    let dims_xz = dims_x * brickmap.dims_bricks.z;
    let max_v = dims * 8;

    let ro = ro_world - origin_vox;
    let rd = rd_in;
    let inv_rd = vec3<f32>(
        select(1.0 / rd.x, select(-1e30, 1e30, rd.x >= 0.0), abs(rd.x) < 1e-6),
        select(1.0 / rd.y, select(-1e30, 1e30, rd.y >= 0.0), abs(rd.y) < 1e-6),
        select(1.0 / rd.z, select(-1e30, 1e30, rd.z >= 0.0), abs(rd.z) < 1e-6),
    );

    let t0 = (vec3<f32>(0.0) - ro) * inv_rd;
    let t1 = (size_vox - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let t_leave = min(min(tmax.x, tmax.y), min(tmax.z, max_dist));
    if t_enter >= t_leave {
        return result;
    }

    let step_i = vec3<i32>(
        select(-1, 1, rd.x >= 0.0),
        select(-1, 1, rd.y >= 0.0),
        select(-1, 1, rd.z >= 0.0),
    );
    let step_off = vec3<i32>(
        select(0, 1, step_i.x > 0),
        select(0, 1, step_i.y > 0),
        select(0, 1, step_i.z > 0),
    );
    let t_delta = abs(inv_rd);

    var t = t_enter + 0.0005;
    var p = ro + rd * t;
    var v = vec3<i32>(floor(p));
    var last_normal = -sign(rd);

    var next_bound = vec3<f32>(v + step_off);
    var t_max = (next_bound - ro) * inv_rd;

    var cached_b = vec3<i32>(-1, -1, -1);
    var cached_cell = 0u;

    for (var s = 0; s < max_steps; s++) {
        if t > t_leave || v.x < 0 || v.y < 0 || v.z < 0 || v.x >= max_v.x || v.y >= max_v.y || v.z >= max_v.z {
            break;
        }

        let b = v >> vec3<u32>(3u);
        if b.x != cached_b.x || b.y != cached_b.y || b.z != cached_b.z {
            cached_b = b;
            let b_idx = u32(b.x) + u32(b.z) * dims_x + u32(b.y) * dims_xz;
            cached_cell = brick_grid[b_idx];
        }
        let cell = cached_cell;

        if cell == 0u {
            let b_next = vec3<f32>((b + step_off) * 8);
            let tb = (b_next - ro) * inv_rd;
            let t_exit = min(tb.x, min(tb.y, tb.z));
            if tb.x <= tb.y && tb.x <= tb.z {
                last_normal = vec3<f32>(-f32(step_i.x), 0.0, 0.0);
            } else if tb.y <= tb.z {
                last_normal = vec3<f32>(0.0, -f32(step_i.y), 0.0);
            } else {
                last_normal = vec3<f32>(0.0, 0.0, -f32(step_i.z));
            }
            t = max(t + 0.002, t_exit + 0.0008);
            p = ro + rd * t;
            v = vec3<i32>(floor(p));
            next_bound = vec3<f32>(v + step_off);
            t_max = (next_bound - ro) * inv_rd;
            continue;
        }

        if (cell & UNIFORM_BRICK_FLAG) != 0u {
            let mat = cell & 0xFFFFu;
            if mat != 0u && mat != 6u && mat != 56u {
                result.hit = true;
                result.dist = t;
                result.normal = last_normal;
                result.mat_id = min(mat, 127u);
                return result;
            }
            let b_next = vec3<f32>((b + step_off) * 8);
            let tb = (b_next - ro) * inv_rd;
            t = max(t + 0.002, min(tb.x, min(tb.y, tb.z)) + 0.0008);
            p = ro + rd * t;
            v = vec3<i32>(floor(p));
            next_bound = vec3<f32>(v + step_off);
            t_max = (next_bound - ro) * inv_rd;
            continue;
        }

        let slot = cell - 1u;
        let lx = u32(v.x & 7);
        let ly = u32(v.y & 7);
        let lz = u32(v.z & 7);
        let bit_idx = lx + (lz << 3u) + (ly << 6u);
        let occ_word = brick_occupancy[slot * 16u + (bit_idx >> 5u)];
        if (occ_word & (1u << (bit_idx & 31u))) != 0u {
            let mat_word = brick_materials[slot * 128u + (bit_idx >> 2u)];
            let mat_id = (mat_word >> ((bit_idx & 3u) * 8u)) & 0xFFu;
            result.hit = true;
            result.dist = t;
            result.normal = last_normal;
            result.mat_id = min(mat_id, 127u);
            return result;
        }

        if t_max.x < t_max.y {
            if t_max.x < t_max.z {
                t = t_max.x;
                v.x += step_i.x;
                t_max.x += t_delta.x;
                last_normal = vec3<f32>(-f32(step_i.x), 0.0, 0.0);
            } else {
                t = t_max.z;
                v.z += step_i.z;
                t_max.z += t_delta.z;
                last_normal = vec3<f32>(0.0, 0.0, -f32(step_i.z));
            }
        } else {
            if t_max.y < t_max.z {
                t = t_max.y;
                v.y += step_i.y;
                t_max.y += t_delta.y;
                last_normal = vec3<f32>(0.0, -f32(step_i.y), 0.0);
            } else {
                t = t_max.z;
                v.z += step_i.z;
                t_max.z += t_delta.z;
                last_normal = vec3<f32>(0.0, 0.0, -f32(step_i.z));
            }
        }
    }

    return result;
}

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

fn world_coord_to_probe_slot(g: vec3<i32>) -> u32 {
    let gx = i32(probe_grid.dims_and_dispatch.x);
    let gy = i32(probe_grid.dims_and_dispatch.y);
    let gz = i32(probe_grid.dims_and_dispatch.z);
    let sx = ((g.x % gx) + gx) % gx;
    let sy = ((g.y % gy) + gy) % gy;
    let sz = ((g.z % gz) + gz) % gz;
    return u32(sx) + u32(sz) * probe_grid.dims_and_dispatch.x
        + u32(sy) * probe_grid.dims_and_dispatch.x * probe_grid.dims_and_dispatch.z;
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
                let p_slot = world_coord_to_probe_slot(g);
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
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.80);
    let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));

    var sun_color = mix(vec3<f32>(2.35, 2.12, 1.78), vec3<f32>(3.15, 1.42, 0.62), golden);
    sun_color = mix(sun_color, vec3<f32>(3.25, 1.04, 0.52), deep_sunset * 0.85) * light_energy;

    var sky_bounce_col = mix(vec3<f32>(0.09, 0.17, 0.34), vec3<f32>(0.13, 0.14, 0.32), golden);
    sky_bounce_col = mix(sky_bounce_col, vec3<f32>(0.24, 0.08, 0.22), deep_sunset * 0.80);

    var accum_rgb = array<vec3<f32>, 6>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    var accum_sky = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var accum_w = array<f32, 6>(0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001);

    let ray_count = clamp(u32(probe_grid.params.y), 24u, 48u);
    let hash_rot = fract(sin(dot(vec3<f32>(gcoord), vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453) * 6.283185;
    // Bloquear filtración de cielo/sol diurno en cavernas abisales profundas (`y = -64..-256`):
    // las cavernas subterráneas reciben únicamente luz de hongos bioluminiscentes, cristales y magma!
    let underground_sky = smoothstep(-28.0, 4.0, world_pos.y);
    let deep_mantle = smoothstep(-145.0, -205.0, world_pos.y);
    let cavern_miss_col = mix(vec3<f32>(0.004, 0.008, 0.016), vec3<f32>(0.014, 0.005, 0.006), deep_mantle);

    for (var i = 0u; i < ray_count; i++) {
        let fi = f32(i) + 0.5;
        let y_dir = 1.0 - (2.0 * fi) / f32(ray_count);
        let r_xy = sqrt(max(1.0 - y_dir * y_dir, 0.0));
        let theta = GOLDEN_ANGLE * fi + hash_rot;
        let ray_dir = normalize(vec3<f32>(cos(theta) * r_xy, y_dir, sin(theta) * r_xy));

        let hit = trace_brickmap(world_pos, ray_dir, 64, 68.0);
        var rad = vec3<f32>(0.0);
        var sky_vis = 0.0;

        if !hit.hit {
            rad = mix(cavern_miss_col, eval_sky_radiance(ray_dir, sun) * 0.42, underground_sky);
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
            let hit_sky = smoothstep(-28.0, 4.0, hit_pos.y);
            let raw_ndl = dot(hit.normal, eff_sun);
            let ndl = max(raw_ndl, 0.0);
            if light_energy > 0.01 && hit_sky > 0.005 {
                if ndl > 0.01 {
                    let shadow_hit = trace_brickmap(hit_pos, eff_sun, 42, 60.0);
                    if !shadow_hit.hit {
                        rad += bounce_albedo * sun_color * ndl * 1.12 * hit_sky;
                    }
                } else if is_foliage_mat {
                    let canopy_pos = world_pos + ray_dir * hit.dist + eff_sun * 0.85;
                    let canopy_shadow = trace_brickmap(canopy_pos, eff_sun, 24, 36.0);
                    if !canopy_shadow.hit {
                        let trans = max(-raw_ndl, 0.0) * 0.45 + 0.15;
                        rad += bounce_albedo * sun_color * trans * 0.72 * hit_sky;
                    }
                }

                if hit.normal.y > 0.25 {
                    let up_hit = trace_brickmap(hit_pos, vec3<f32>(0.0, 1.0, 0.0), 20, 26.0);
                    if !up_hit.hit {
                        rad += base_albedo * sky_bounce_col * light_energy * 0.36 * hit_sky;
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
