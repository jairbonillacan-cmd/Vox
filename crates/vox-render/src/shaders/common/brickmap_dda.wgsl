#define_import_path vox::brickmap_dda

// Unified GPU Brickmap DDA shadow & GI raycaster + World-Space Cached Light Probes RTGI.
// Shared across voxel.wgsl, translucent.wgsl, water.wgsl, rtgi_probes.wgsl, volumetric.wgsl, and mobs.wgsl.
// Uses exact safe signed inv_rd and BRICKMAP_H = 24 (`48 x 24 x 48` bricks of `8^3`).

const UNIFORM_BRICK_FLAG: u32 = 0x80000000u;
const BRICKMAP_H: u32 = 24u;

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

struct RtgiSample {
    irradiance: vec3<f32>,
    sky_vis: f32,
    confidence: f32,
}

struct TraceHit {
    hit: bool,
    dist: f32,
    normal: vec3<f32>,
    mat_id: u32,
}

#ifdef BRICKMAP_COMPUTE
@group(1) @binding(0) var<uniform> brickmap: BrickmapHeader;
@group(1) @binding(1) var<storage, read> brick_grid: array<u32>;
@group(1) @binding(2) var<storage, read> brick_occupancy: array<u32>;
@group(1) @binding(3) var<storage, read> brick_materials: array<u32>;
@group(1) @binding(4) var<storage, read> materials_lut: array<MaterialEntry>;
@group(1) @binding(5) var<uniform> probe_grid: ProbeGridUniforms;
@group(1) @binding(6) var<storage, read_write> probes: array<LightProbe>;
@group(1) @binding(7) var<storage, read> dispatch_indices: array<u32>;
#else
#ifdef BRICKMAP_GROUP_1
@group(1) @binding(0) var<uniform> brickmap: BrickmapHeader;
@group(1) @binding(1) var<storage, read> brick_grid: array<u32>;
@group(1) @binding(2) var<storage, read> brick_occupancy: array<u32>;
@group(1) @binding(3) var<uniform> probe_grid: ProbeGridUniforms;
@group(1) @binding(4) var<storage, read> probes: array<LightProbe>;
#else
@group(3) @binding(0) var<uniform> brickmap: BrickmapHeader;
@group(3) @binding(1) var<storage, read> brick_grid: array<u32>;
@group(3) @binding(2) var<storage, read> brick_occupancy: array<u32>;
@group(3) @binding(3) var<uniform> probe_grid: ProbeGridUniforms;
@group(3) @binding(4) var<storage, read> probes: array<LightProbe>;
#endif
#endif

// Exact safe signed reciprocal direction (never divides by zero, preserves sign for negative axis-aligned rays).
fn safe_inv_rd(rd: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        select(1.0 / rd.x, select(-1e30, 1e30, rd.x >= 0.0), abs(rd.x) < 1e-6),
        select(1.0 / rd.y, select(-1e30, 1e30, rd.y >= 0.0), abs(rd.y) < 1e-6),
        select(1.0 / rd.z, select(-1e30, 1e30, rd.z >= 0.0), abs(rd.z) < 1e-6),
    );
}

// Returns true when a uniform brick's material ID should cast opaque shadows / block GI rays.
// Excludes air (0), water (6, 56), translucent glass (84..=87), and portal cores (103, 105).
fn is_uniform_mat_occluding(mat: u32) -> bool {
    return mat != 0u
        && mat != 6u
        && mat != 56u
        && !(mat >= 84u && mat <= 87u)
        && mat != 103u
        && mat != 105u;
}

// Unified hierarchical 8^3 brickmap shadow raycaster (returns vec2(vis_0_or_1, hit_dist)).
fn trace_brickmap_shadow(ro_world: vec3<f32>, rd: vec3<f32>, max_steps: i32, max_ray_dist: f32) -> vec2<f32> {
    if brickmap.origin_bricks.w == 0 {
        return vec2<f32>(1.0, max_ray_dist);
    }

    let dims_u = vec3<u32>(brickmap.dims_bricks.x, min(brickmap.dims_bricks.y, BRICKMAP_H), brickmap.dims_bricks.z);
    let origin_vox = vec3<f32>(brickmap.origin_bricks.xyz * 8);
    let size_vox = vec3<f32>(dims_u * 8u);
    let dims = vec3<i32>(dims_u);
    let dims_x = dims_u.x;
    let dims_xz = dims_x * dims_u.z;
    let max_v = dims * 8;

    let ro = ro_world - origin_vox;
    if ro.x < 0.0 || ro.y < 0.0 || ro.z < 0.0 || ro.x >= size_vox.x || ro.y >= size_vox.y || ro.z >= size_vox.z {
        return vec2<f32>(1.0, max_ray_dist);
    }

    let inv_rd = safe_inv_rd(rd);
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

    var t = 0.0;
    var v = vec3<i32>(floor(ro));
    var next_bound = vec3<f32>(v + step_off);
    var t_max = (next_bound - ro) * inv_rd;

    var cached_b = vec3<i32>(-1, -1, -1);
    var cached_cell = 0u;

    for (var s = 0; s < max_steps; s++) {
        if t > max_ray_dist || v.x < 0 || v.y < 0 || v.z < 0 || v.x >= max_v.x || v.y >= max_v.y || v.z >= max_v.z {
            return vec2<f32>(1.0, max_ray_dist);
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
            t = max(t + 0.002, t_exit + 0.0008);
            v = vec3<i32>(floor(ro + rd * t));
            next_bound = vec3<f32>(v + step_off);
            t_max = (next_bound - ro) * inv_rd;
            continue;
        }

        if (cell & UNIFORM_BRICK_FLAG) != 0u {
            let mat = cell & 0xFFFFu;
            if is_uniform_mat_occluding(mat) {
                return vec2<f32>(0.0, t);
            }
            let b_next = vec3<f32>((b + step_off) * 8);
            let tb = (b_next - ro) * inv_rd;
            t = max(t + 0.002, min(tb.x, min(tb.y, tb.z)) + 0.0008);
            v = vec3<i32>(floor(ro + rd * t));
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
            return vec2<f32>(0.0, t);
        }

        if t_max.x < t_max.y {
            if t_max.x < t_max.z {
                t = t_max.x;
                v.x += step_i.x;
                t_max.x += t_delta.x;
            } else {
                t = t_max.z;
                v.z += step_i.z;
                t_max.z += t_delta.z;
            }
        } else {
            if t_max.y < t_max.z {
                t = t_max.y;
                v.y += step_i.y;
                t_max.y += t_delta.y;
            } else {
                t = t_max.z;
                v.z += step_i.z;
                t_max.z += t_delta.z;
            }
        }
    }

    return vec2<f32>(1.0, max_ray_dist);
}

fn probe_slot(g: vec3<i32>) -> u32 {
    let gx = i32(probe_grid.dims_and_dispatch.x);
    let gy = i32(probe_grid.dims_and_dispatch.y);
    let gz = i32(probe_grid.dims_and_dispatch.z);
    let sx = ((g.x % gx) + gx) % gx;
    let sy = ((g.y % gy) + gy) % gy;
    let sz = ((g.z % gz) + gz) % gz;
    return u32(sx) + u32(sz) * probe_grid.dims_and_dispatch.x
        + u32(sy) * probe_grid.dims_and_dispatch.x * probe_grid.dims_and_dispatch.z;
}

fn eval_probe_directional_rgba(probe: LightProbe, n: vec3<f32>) -> vec4<f32> {
    let n2 = n * n;
    let cx = select(probe.faces[1], probe.faces[0], n.x >= 0.0);
    let cy = select(probe.faces[3], probe.faces[2], n.y >= 0.0);
    let cz = select(probe.faces[5], probe.faces[4], n.z >= 0.0);
    return cx * n2.x + cy * n2.y + cz * n2.z;
}

fn sample_air_sky_visibility(world_pos: vec3<f32>) -> f32 {
    let spacing = probe_grid.params.x;
    let g = vec3<i32>(floor(world_pos / spacing));
    let origin = probe_grid.origin_probes.xyz;
    let dims = vec3<i32>(probe_grid.dims_and_dispatch.xyz);
    if g.x < origin.x || g.y < origin.y || g.z < origin.z
        || g.x >= origin.x + dims.x || g.y >= origin.y + dims.y || g.z >= origin.z + dims.z
    {
        return 1.0;
    }
    let p = probes[probe_slot(g)];
    if p.pos_valid.w < 0.5 {
        return 0.0;
    }
    return clamp(p.faces[2].w * 0.55 + (p.faces[0].w + p.faces[1].w + p.faces[4].w + p.faces[5].w) * 0.1125, 0.0, 1.0);
}

fn sample_rtgi_probes(world_pos: vec3<f32>, n: vec3<f32>, probe_gi_flag: f32) -> RtgiSample {
    var out: RtgiSample;
    out.irradiance = vec3<f32>(0.0);
    out.sky_vis = 0.72;
    out.confidence = 0.0;

    if probe_grid.origin_probes.w == 0 || probe_gi_flag < 0.5 {
        return out;
    }

    let spacing = probe_grid.params.x;
    let sample_pos = world_pos + n * 0.95;
    let rel = (sample_pos - vec3<f32>(spacing * 0.5)) / spacing;
    let base_g = vec3<i32>(floor(rel));
    let frac_g = fract(rel);

    let origin = probe_grid.origin_probes.xyz;
    let dims = vec3<i32>(probe_grid.dims_and_dispatch.xyz);

    let local_f = rel - vec3<f32>(origin);
    let margin = vec3<f32>(2.5);
    let fade_lo = smoothstep(vec3<f32>(0.0), margin, local_f);
    let fade_hi = smoothstep(vec3<f32>(0.0), margin, vec3<f32>(dims - vec3<i32>(1)) - local_f);
    let vol_fade = min(min(fade_lo.x * fade_hi.x, fade_lo.y * fade_hi.y), fade_lo.z * fade_hi.z);
    if vol_fade <= 0.001 {
        return out;
    }

    var irr_sum = vec3<f32>(0.0);
    var sky_sum = 0.0;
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
                let p = probes[probe_slot(g)];
                if p.pos_valid.w < 0.5 {
                    continue;
                }
                let to_probe = p.pos_valid.xyz - world_pos;
                let dir_w = clamp(dot(normalize(to_probe + vec3<f32>(1e-4)), n) * 0.5 + 0.55, 0.12, 1.0);
                let w = wx * wy * wz * dir_w;
                let p_val = eval_probe_directional_rgba(p, n);
                irr_sum += p_val.rgb * w;
                sky_sum += p_val.w * w;
                w_sum += w;
            }
        }
    }

    if w_sum <= 1e-4 {
        return out;
    }
    let inv_w = 1.0 / w_sum;
    out.irradiance = irr_sum * inv_w;
    out.sky_vis = clamp(sky_sum * inv_w, 0.0, 1.0);
    out.confidence = vol_fade;
    return out;
}

#ifdef BRICKMAP_COMPUTE
fn is_voxel_solid_local(v: vec3<i32>) -> bool {
    let dims_u = vec3<u32>(brickmap.dims_bricks.x, min(brickmap.dims_bricks.y, BRICKMAP_H), brickmap.dims_bricks.z);
    let dims = vec3<i32>(dims_u);
    let max_v = dims * 8;
    if v.x < 0 || v.y < 0 || v.z < 0 || v.x >= max_v.x || v.y >= max_v.y || v.z >= max_v.z {
        return false;
    }
    let b = v >> vec3<u32>(3u);
    let b_idx = u32(b.x) + u32(b.z) * dims_u.x + u32(b.y) * dims_u.x * dims_u.z;
    let cell = brick_grid[b_idx];
    if cell == 0u {
        return false;
    }
    if (cell & UNIFORM_BRICK_FLAG) != 0u {
        return is_uniform_mat_occluding(cell & 0xFFFFu);
    }
    let slot = cell - 1u;
    let lx = u32(v.x & 7);
    let ly = u32(v.y & 7);
    let lz = u32(v.z & 7);
    let bit_idx = lx + (lz << 3u) + (ly << 6u);
    let word = brick_occupancy[slot * 16u + (bit_idx >> 5u)];
    return (word & (1u << (bit_idx & 31u))) != 0u;
}

fn trace_brickmap_gi(ro_world: vec3<f32>, rd_in: vec3<f32>, max_steps: i32, max_dist: f32) -> TraceHit {
    var result: TraceHit;
    result.hit = false;
    result.dist = max_dist;
    result.normal = vec3<f32>(0.0, 1.0, 0.0);
    result.mat_id = 0u;

    let dims_u = vec3<u32>(brickmap.dims_bricks.x, min(brickmap.dims_bricks.y, BRICKMAP_H), brickmap.dims_bricks.z);
    let origin_vox = vec3<f32>(brickmap.origin_bricks.xyz * 8);
    let size_vox = vec3<f32>(dims_u * 8u);
    let dims = vec3<i32>(dims_u);
    let dims_x = dims_u.x;
    let dims_xz = dims_x * dims_u.z;
    let max_v = dims * 8;

    let ro = ro_world - origin_vox;
    let rd = rd_in;
    let inv_rd = safe_inv_rd(rd);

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
            if is_uniform_mat_occluding(mat) {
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
#endif
