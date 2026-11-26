// Compute Shader de World-Space Cached Light Probes RTGI (arquitectura @jj3maj).
// Cada probe actualizada traza 40 rayos DDA en espiral dorada de Fibonacci contra el GPU Brickmap:
// - Saltando bricks vacíos 8³ en 1 paso y consultando bitmasks de ocupación 512 bits.
// - Acumulando luz del cielo físico, rebote solar coloreado sobre materiales y emisión HDR
//   (hongos bioluminiscentes cian/magenta, lava, cristales de amatista y linternas cálidas).

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>, // x = rt_sun_shadows (0/1), y = rt_shadow_steps, z = cloud_shadows (0/1), w = probe_gi_enabled (0/1)
}

struct BrickmapHeader {
    origin_bricks: vec4<i32>, // xyz = bx0, by0, bz0; w = valid_flag
    dims_bricks: vec4<u32>,   // xyz = 48, 16, 48; w = detailed_brick_count
}

struct MaterialEntry {
    albedo_roughness: vec4<f32>, // xyz = linear albedo, w = roughness
    emissive_flags: vec4<f32>,   // xyz = linear HDR emissive, w = 0 opaque / 1 foliage / 2 water
}

struct ProbeGridUniforms {
    origin_probes: vec4<i32>,     // xyz = origin in probe coords, w = enabled
    dims_and_dispatch: vec4<u32>, // xyz = 32, 16, 32; w = dispatch_count
    params: vec4<f32>,            // x = spacing (6.0), y = rays_per_probe, z = frame_idx, w = brickmap_valid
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
const PI: f32 = 3.14159265;
const GOLDEN_ANGLE: f32 = 2.39996323;

fn eval_sky_radiance(dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.25, 1.0);
    let day = smoothstep(-0.08, 0.30, sun_elev);
    let golden = exp(-abs(sun_elev - 0.15) * 5.2);

    let zenith_day = vec3<f32>(0.06, 0.24, 0.78);
    let zenith_golden = vec3<f32>(0.06, 0.16, 0.48);
    let zenith_night = vec3<f32>(0.012, 0.022, 0.058);
    let zenith = mix(mix(zenith_night, zenith_day, day), zenith_golden, golden * 0.65);

    let horizon_day = vec3<f32>(0.36, 0.66, 0.96);
    let horizon_cool_golden = vec3<f32>(0.34, 0.42, 0.66);
    let horizon_night = vec3<f32>(0.025, 0.042, 0.085);
    var horizon = mix(mix(horizon_night, horizon_day, day), horizon_cool_golden, golden * 0.65);

    let sun_side = smoothstep(-0.2, 0.85, dot(dir, sun));
    horizon = mix(horizon, vec3<f32>(1.25, 0.52, 0.18), golden * sun_side * 0.65);

    let up = clamp(dir.y, 0.0, 1.0);
    var col = mix(horizon, zenith, pow(up, 0.46));
    let sun_cos = max(dot(dir, sun), 0.0);
    let sun_tint = mix(vec3<f32>(1.0, 0.94, 0.82), vec3<f32>(1.20, 0.56, 0.22), golden);
    col += sun_tint * pow(sun_cos, 10.0) * (0.20 + golden * 0.38) * day;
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
        // Agua (6, 56) no bloquea luz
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

// Trazador DDA jerárquico de 2 niveles (bricks 8³ vacíos + bitmask 512 bits).
fn trace_brickmap(ro_world: vec3<f32>, rd_in: vec3<f32>, max_steps: i32, max_dist: f32) -> TraceHit {
    var result: TraceHit;
    result.hit = false;
    result.dist = max_dist;
    result.normal = vec3<f32>(0.0, 1.0, 0.0);
    result.mat_id = 0u;

    let origin_vox = vec3<f32>(brickmap.origin_bricks.xyz * 8);
    let size_vox = vec3<f32>(brickmap.dims_bricks.xyz * 8u);
    let dims = vec3<i32>(brickmap.dims_bricks.xyz);
    let max_v = dims * 8;

    let ro = ro_world - origin_vox;
    let rd = rd_in;
    let inv_rd = vec3<f32>(
        select(1.0 / rd.x, select(-1e30, 1e30, rd.x >= 0.0), abs(rd.x) < 1e-6),
        select(1.0 / rd.y, select(-1e30, 1e30, rd.y >= 0.0), abs(rd.y) < 1e-6),
        select(1.0 / rd.z, select(-1e30, 1e30, rd.z >= 0.0), abs(rd.z) < 1e-6),
    );

    // Intersección AABB con el volumen del brickmap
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
    let t_delta = abs(inv_rd);

    var t = t_enter + 0.0005;
    var p = ro + rd * t;
    var v = vec3<i32>(floor(p));
    var last_normal = -sign(rd);

    var next_bound = vec3<f32>(
        f32(v.x + select(0, 1, step_i.x > 0)),
        f32(v.y + select(0, 1, step_i.y > 0)),
        f32(v.z + select(0, 1, step_i.z > 0)),
    );
    var t_max = (next_bound - ro) * inv_rd;

    for (var s = 0; s < max_steps; s++) {
        if t > t_leave || v.x < 0 || v.y < 0 || v.z < 0 || v.x >= max_v.x || v.y >= max_v.y || v.z >= max_v.z {
            break;
        }

        let b = v >> vec3<u32>(3u);
        let b_idx = u32(b.x) + u32(b.z) * brickmap.dims_bricks.x
            + u32(b.y) * brickmap.dims_bricks.x * brickmap.dims_bricks.z;
        let cell = brick_grid[b_idx];

        if cell == 0u {
            // Saltar brick vacío 8×8×8 completo en 1 iteración
            let b_next = vec3<f32>(
                f32((b.x + select(0, 1, step_i.x > 0)) * 8),
                f32((b.y + select(0, 1, step_i.y > 0)) * 8),
                f32((b.z + select(0, 1, step_i.z > 0)) * 8),
            );
            let tb = (b_next - ro) * inv_rd;
            var t_exit = min(tb.x, min(tb.y, tb.z));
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
            next_bound = vec3<f32>(
                f32(v.x + select(0, 1, step_i.x > 0)),
                f32(v.y + select(0, 1, step_i.y > 0)),
                f32(v.z + select(0, 1, step_i.z > 0)),
            );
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
            // Brick uniforme de agua: saltar completo
            let b_next = vec3<f32>(
                f32((b.x + select(0, 1, step_i.x > 0)) * 8),
                f32((b.y + select(0, 1, step_i.y > 0)) * 8),
                f32((b.z + select(0, 1, step_i.z > 0)) * 8),
            );
            let tb = (b_next - ro) * inv_rd;
            t = max(t + 0.002, min(tb.x, min(tb.y, tb.z)) + 0.0008);
            p = ro + rd * t;
            v = vec3<i32>(floor(p));
            next_bound = vec3<f32>(
                f32(v.x + select(0, 1, step_i.x > 0)),
                f32(v.y + select(0, 1, step_i.y > 0)),
                f32(v.z + select(0, 1, step_i.z > 0)),
            );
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

        // Paso DDA de 1 voxel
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

// Reconstruye la coordenada mundial de celda (gx, gy, gz) para un índice de slot toroidal.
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

    // Si la probe cae dentro de roca sólida, intentar desplazarla ligeramente al aire cercano.
    var valid = !is_voxel_solid_local(center_local);
    if !valid {
        let offsets = array<vec3<f32>, 12>(
            vec3<f32>(0.0, 2.0, 0.0),
            vec3<f32>(0.0, -2.0, 0.0),
            vec3<f32>(2.0, 0.0, 0.0),
            vec3<f32>(-2.0, 0.0, 0.0),
            vec3<f32>(0.0, 0.0, 2.0),
            vec3<f32>(0.0, 0.0, -2.0),
            vec3<f32>(0.0, 3.0, 0.0),
            vec3<f32>(2.0, 2.0, 0.0),
            vec3<f32>(-2.0, 2.0, 0.0),
            vec3<f32>(0.0, 2.0, 2.0),
            vec3<f32>(0.0, 2.0, -2.0),
            vec3<f32>(0.0, -3.0, 0.0),
        );
        for (var o = 0; o < 12; o++) {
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
        // Completamente enterrada bajo tierra: marcar inválida para que la interpolación trilineal la omita.
        var empty_probe: LightProbe;
        for (var f = 0; f < 6; f++) {
            empty_probe.faces[f] = vec4<f32>(0.0);
        }
        empty_probe.pos_valid = vec4<f32>(world_pos, 0.0);
        probes[slot] = empty_probe;
        return;
    }

    let sun = normalize(frame.sun_dir.xyz);
    let sun_elev = clamp(sun.y, -0.25, 1.0);
    let day = smoothstep(-0.08, 0.25, sun_elev);
    let golden = exp(-abs(sun_elev - 0.15) * 5.2);
    let sun_color = mix(vec3<f32>(2.15, 1.98, 1.72), vec3<f32>(2.85, 1.38, 0.54), golden) * day;

    var accum_rgb = array<vec3<f32>, 6>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    var accum_sky = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var accum_w = array<f32, 6>(0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001);

    let ray_count = clamp(u32(probe_grid.params.y), 24u, 48u);
    // Pequeña rotación estable por probe para evitar artefactos de aliasing direccional
    let hash_rot = fract(sin(dot(vec3<f32>(gcoord), vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453) * 6.283185;

    for (var i = 0u; i < ray_count; i++) {
        let fi = f32(i) + 0.5;
        let y_dir = 1.0 - (2.0 * fi) / f32(ray_count);
        let r_xy = sqrt(max(1.0 - y_dir * y_dir, 0.0));
        let theta = GOLDEN_ANGLE * fi + hash_rot;
        let ray_dir = normalize(vec3<f32>(cos(theta) * r_xy, y_dir, sin(theta) * r_xy));

        let hit = trace_brickmap(world_pos, ray_dir, 56, 54.0);
        var rad = vec3<f32>(0.0);
        var sky_vis = 0.0;

        if !hit.hit {
            // Rayo escapa al cielo físico: relleno aéreo equilibrado para que las sombras DDA conserven alto contraste
            rad = eval_sky_radiance(ray_dir, sun) * 0.40;
            sky_vis = 1.0;
        } else {
            let mat = materials_lut[hit.mat_id];
            // 1. Luz emisiva directa (hongos cian/magenta, lava, amatista, linternas)
            let em = mat.emissive_flags.xyz;
            let em_att = 1.0 / (1.0 + 0.013 * hit.dist * hit.dist);
            rad += em * em_att * 1.58;

            // 2. Rebote solar difuso sobre la superficie golpeada (1 rayo de sombra secundaria)
            let hit_pos = world_pos + ray_dir * hit.dist + hit.normal * 0.08;
            let ndl = max(dot(hit.normal, sun), 0.0);
            if ndl > 0.01 && day > 0.01 {
                let shadow_hit = trace_brickmap(hit_pos, sun, 36, 48.0);
                if !shadow_hit.hit {
                    rad += mat.albedo_roughness.xyz * sun_color * ndl * 0.98;
                }
            }

            // 3. Rebote tenue de cielo si el golpe mira hacia arriba y está cerca de superficie
            if hit.normal.y > 0.25 && day > 0.01 {
                let up_hit = trace_brickmap(hit_pos, vec3<f32>(0.0, 1.0, 0.0), 18, 22.0);
                if !up_hit.hit {
                    rad += mat.albedo_roughness.xyz * vec3<f32>(0.10, 0.16, 0.28) * day * 0.34;
                }
            }
        }

        // Proyectar radiancia sobre los 6 lóbulos cardinales (+X, -X, +Y, -Y, +Z, -Z)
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

    let prev = probes[slot];
    let was_valid = prev.pos_valid.w > 0.5;
    let blend = select(0.32, 1.0, is_stale || !was_valid);

    var out_probe: LightProbe;
    for (var f = 0; f < 6; f++) {
        let inv_w = 1.0 / accum_w[f];
        let fresh = vec4<f32>(accum_rgb[f] * inv_w, accum_sky[f] * inv_w);
        out_probe.faces[f] = mix(prev.faces[f], fresh, blend);
    }
    out_probe.pos_valid = vec4<f32>(world_pos, 1.0);
    probes[slot] = out_probe;
}
