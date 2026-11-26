// Pasada volumétrica de rayos crepusculares / God-Rays a media resolución (Vox v3, solo High/Ultra/Extreme!):
// - 0 coste en Low y Medium (pasada completamente omitida por `renderer.rs`).
// - Traza 8..10 pasos jittered (IGN) a lo largo del rayo de vista consultando:
//   1. GPU Brickmap (`48 × 24 × 48`, 192 m) para recortar sombras volumétricas de la Torre Gótica, arcos marinos y dosel.
//   2. Capa de nubes macro (`y ≈ 230`) para rayos diagonales dramáticos estilo Imagen 1 (`@jj3maj`).
//   3. Densidad exponencial de niebla de valle + enmascaramiento O(1) de cuevas por `probes`.
// - Funciona tanto en Primera Persona como en cámara ortográfica Isométrica!

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,        // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,           // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,        // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>,      // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
    volumetric_params: vec4<f32>, // x = vol_strength, y = vol_steps, z = sea_level, w = cloud_height
}

struct BrickmapHeader {
    origin_bricks: vec4<i32>,
    dims_bricks: vec4<u32>,
}

struct ProbeGridUniforms {
    origin_probes: vec4<i32>,
    dims_and_dispatch: vec4<u32>,
    params: vec4<f32>,
}

struct LightProbe {
    faces: array<vec4<f32>, 6>,
    pos_valid: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(1) @binding(0) var<uniform> brickmap: BrickmapHeader;
@group(1) @binding(1) var<storage, read> brick_grid: array<u32>;
@group(1) @binding(2) var<storage, read> brick_occupancy: array<u32>;
@group(1) @binding(3) var<uniform> probe_grid: ProbeGridUniforms;
@group(1) @binding(4) var<storage, read> probes: array<LightProbe>;

@group(2) @binding(0) var scene_depth_tex: texture_depth_2d;

const UNIFORM_BRICK_FLAG: u32 = 0x80000000u;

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

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.08);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let clip = vec4<f32>(ndc, depth, 1.0);
    let world = frame.inv_view_proj * clip;
    let safe_w = select(world.w, 1e-6, abs(world.w) < 1e-6);
    return world.xyz / safe_w;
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

// Apertura volumétrica de claros de nubes: 0.0 estricto en zonas sombreadas (cero velo lechoso!)
// y haces diagonales limpios (~1.45) únicamente dentro de los claros soleados!
fn eval_cloud_shaft(world_pos: vec3<f32>, sun: vec3<f32>, cloud_y: f32) -> f32 {
    if world_pos.y >= cloud_y {
        return 0.0;
    }
    let t_cloud = (cloud_y - world_pos.y) / max(sun.y, 0.16);
    let drift = frame.camera_pos.w * 1.4;
    let p = world_pos.xz + sun.xz * t_cloud - vec2<f32>(drift, drift * 0.35);
    let q = p * 0.0135;
    let c1 = sin(q.x * 1.3 + cos(q.y * 1.1)) * cos(q.y * 1.2 - sin(q.x * 0.8));
    let c2 = sin(q.x * 2.7 - q.y * 2.1) * 0.45;
    let cloud_density = smoothstep(0.05, 0.65, c1 + c2);
    let opening = 1.0 - cloud_density;
    let ribbon = smoothstep(0.46, 0.92, opening);
    return ribbon * ribbon * 1.45;
}

// Rayo DDA rápido contra el GPU Brickmap (salto de bricks 8³ vacíos en 1 paso) para recortar rayos de luz
fn trace_volumetric_sun(ro_world: vec3<f32>, sun: vec3<f32>, max_steps: i32, max_ray_dist: f32) -> f32 {
    if brickmap.origin_bricks.w == 0 {
        return 1.0;
    }
    let origin_vox = vec3<f32>(brickmap.origin_bricks.xyz * 8);
    let size_vox = vec3<f32>(brickmap.dims_bricks.xyz * 8u);
    let dims = vec3<i32>(brickmap.dims_bricks.xyz);
    let dims_x = brickmap.dims_bricks.x;
    let dims_xz = dims_x * brickmap.dims_bricks.z;
    let max_v = dims * 8;

    let ro = ro_world - origin_vox;
    if ro.x < 0.0 || ro.y < 0.0 || ro.z < 0.0 || ro.x >= size_vox.x || ro.y >= size_vox.y || ro.z >= size_vox.z {
        return 1.0;
    }

    let inv_rd = vec3<f32>(
        select(1.0 / sun.x, select(-1e30, 1e30, sun.x >= 0.0), abs(sun.x) < 1e-6),
        select(1.0 / sun.y, select(-1e30, 1e30, sun.y >= 0.0), abs(sun.y) < 1e-6),
        select(1.0 / sun.z, select(-1e30, 1e30, sun.z >= 0.0), abs(sun.z) < 1e-6),
    );
    let step_i = vec3<i32>(
        select(-1, 1, sun.x >= 0.0),
        select(-1, 1, sun.y >= 0.0),
        select(-1, 1, sun.z >= 0.0),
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
            return 1.0;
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
            t = max(t + 0.002, min(tb.x, min(tb.y, tb.z)) + 0.0008);
            v = vec3<i32>(floor(ro + sun * t));
            next_bound = vec3<f32>(v + step_off);
            t_max = (next_bound - ro) * inv_rd;
            continue;
        }

        if (cell & UNIFORM_BRICK_FLAG) != 0u {
            let mat = cell & 0xFFFFu;
            if mat != 0u && mat != 6u && mat != 56u {
                return 0.0;
            }
            let b_next = vec3<f32>((b + step_off) * 8);
            let tb = (b_next - ro) * inv_rd;
            t = max(t + 0.002, min(tb.x, min(tb.y, tb.z)) + 0.0008);
            v = vec3<i32>(floor(ro + sun * t));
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
            return 0.0;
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
    return 1.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let strength = frame.volumetric_params.x;
    let underground_fade = smoothstep(-24.0, 6.0, frame.camera_pos.y);
    if strength <= 0.001 || underground_fade <= 0.005 {
        return vec4<f32>(0.0);
    }

    let sun = normalize(frame.sun_dir.xyz);
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let beam_energy = max(day, deep_sunset * 0.80);
    if beam_energy <= 0.01 {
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

        // Enmascaramiento instantáneo O(1) de cavernas para que los rayos solares jamás atraviesen techos cerrados
        var air_open = 1.0;
        if use_probes {
            air_open = sample_air_sky_visibility(p);
            if air_open < 0.08 {
                continue;
            }
        }

        let cloud_shaft = select(1.0, eval_cloud_shaft(p, eff_sun, cloud_y), use_clouds);
        if cloud_shaft <= 0.005 {
            continue;
        }
        let sun_vis = trace_volumetric_sun(p, eff_sun, 30, 190.0);
        if sun_vis <= 0.01 {
            continue;
        }
        let h_above = max(p.y - (sea_level + 2.0), 0.0);
        let mist_density = 0.34 + 0.66 * exp(-h_above * 0.014);
        accum += sun_vis * cloud_shaft * mist_density * air_open * (step_len / 180.0);
    }

    // Dispersión Mie direccional limpia + presencia crepuscular sutil sin lavar las sombras oscuras del bosque!
    let sun_cos = clamp(dot(ray_dir, eff_sun), -1.0, 1.0);
    let phase_fp = 0.14 + hg_phase(sun_cos, 0.68) * 1.08 + hg_phase(sun_cos, 0.28) * 0.30;
    let phase_iso = 0.48;
    let phase = select(phase_fp, phase_iso, is_iso);

    var beam_tint = mix(vec3<f32>(0.84, 0.94, 1.02), vec3<f32>(1.48, 0.94, 0.46), golden);
    beam_tint = mix(beam_tint, vec3<f32>(1.56, 0.56, 0.46), deep_sunset * 0.82);

    let intensity = select(0.115, 0.085, is_iso) * strength * beam_energy * underground_fade;
    let radiance = min(beam_tint * accum * phase * intensity, vec3<f32>(0.24));
    return vec4<f32>(radiance, 1.0);
}
