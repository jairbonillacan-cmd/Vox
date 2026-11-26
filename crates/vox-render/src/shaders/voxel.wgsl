// Shader principal PBR de terreno, arquitectura, flora y emisivos en HDR lineal (Vox v2.1):
// - `@invariant` en `clip_pos` para igualdad exacta bit-a-bit con `depth_prepass.wgsl` (`depth_compare = Equal`).
// - Muestreo `textureSampleGrad` con sharp-pixel box AA de cerca + mipmaps 5 niveles anisotrópicos 8× a distancia.
// - Sombras solares Ray-Traced DDA adaptativas con caché de brick 8³ + salto temprano en caras traseras/niebla/Low.
// - World-Space Cached Light Probes RTGI Multi-Rebote (irradiancia direccional + sky_visibility sin light-leaking).
// - Translucidez solar dorada en follaje (SSS retroiluminado con paso por dosel fino) + perspectiva aérea Mie volumétrica.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>, // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
}

struct ChunkUniform {
    origin: vec4<f32>,
}

struct BrickmapHeader {
    origin_bricks: vec4<i32>, // xyz = bx0, by0, bz0; w = valid_flag
    dims_bricks: vec4<u32>,   // xyz = 48, 16, 48; w = detailed_brick_count
}

struct ProbeGridUniforms {
    origin_probes: vec4<i32>,     // xyz = origin in probe coords, w = enabled
    dims_and_dispatch: vec4<u32>, // xyz = 32, 16, 32; w = dispatch_count
    params: vec4<f32>,            // x = spacing (6.0), y = rays_per_probe, z = frame_idx, w = brickmap_valid
}

struct LightProbe {
    faces: array<vec4<f32>, 6>, // +X, -X, +Y, -Y, +Z, -Z (rgb = irradiance, w = sky_visibility)
    pos_valid: vec4<f32>,       // xyz = world_pos, w = validity (> 0.5)
}

struct RtgiSample {
    irradiance: vec3<f32>,
    sky_vis: f32,
    confidence: f32,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(1) @binding(0) var voxel_albedo: texture_2d_array<f32>;
@group(1) @binding(1) var voxel_pbr: texture_2d_array<f32>;
@group(1) @binding(2) var voxel_sampler: sampler;

@group(2) @binding(0) var<uniform> chunk: ChunkUniform;

@group(3) @binding(0) var<uniform> brickmap: BrickmapHeader;
@group(3) @binding(1) var<storage, read> brick_grid: array<u32>;
@group(3) @binding(2) var<storage, read> brick_occupancy: array<u32>;
@group(3) @binding(3) var<uniform> probe_grid: ProbeGridUniforms;
@group(3) @binding(4) var<storage, read> probes: array<LightProbe>;

const UNIFORM_BRICK_FLAG: u32 = 0x80000000u;

struct VsIn {
    @location(0) packed_pos: u32,
    @location(1) packed_tex: u32,
}

struct VsOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) ao: f32,
    @location(4) @interpolate(flat) tex_layer: u32,
    @location(5) @interpolate(flat) flags: u32,
}

fn decode_normal(dir: u32) -> vec3<f32> {
    switch dir {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
}

fn is_foliage_layer(layer: u32) -> bool {
    return layer == 6u
        || layer == 7u
        || (layer >= 61u && layer <= 68u)
        || (layer >= 80u && layer <= 82u);
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let lx = f32(v.packed_pos & 0x7Fu);
    let ly = f32((v.packed_pos >> 7u) & 0x7Fu);
    let lz = f32((v.packed_pos >> 14u) & 0x7Fu);
    let face_dir = (v.packed_pos >> 21u) & 0x7u;
    let ao_q = (v.packed_pos >> 24u) & 0x3u;
    let flags = (v.packed_pos >> 26u) & 0x3Fu;

    let tex_layer = v.packed_tex & 0xFFFFu;
    let tile_u = f32((v.packed_tex >> 16u) & 0xFFu);
    let tile_v = f32((v.packed_tex >> 24u) & 0xFFu);

    var world_pos = chunk.origin.xyz + vec3<f32>(lx, ly, lz);

    // Fórmula de viento bit-idéntica a `depth_prepass.wgsl`
    if (flags & 1u) != 0u {
        let cam_dist = length(world_pos - frame.camera_pos.xyz);
        let dist_fade = 1.0 - smoothstep(65.0, 145.0, cam_dist);
        let t = frame.camera_pos.w;
        let phase1 = world_pos.x * 0.28 + world_pos.z * 0.20 + world_pos.y * 0.16 + t * 1.65;
        let phase2 = world_pos.x * 0.61 - world_pos.z * 0.48 + t * 2.75;
        let sway = (sin(phase1) * 0.026 + sin(phase2) * 0.012) * dist_fade;
        world_pos.x += sway;
        world_pos.z += sway * 0.6;
        world_pos.y += cos(phase1 * 0.8) * 0.008 * dist_fade;
    }

    var ao_curve = array<f32, 4>(0.42, 0.65, 0.85, 1.0);

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = decode_normal(face_dir);
    out.uv = vec2<f32>(tile_u, tile_v);
    out.ao = ao_curve[ao_q];
    out.tex_layer = tex_layer;
    out.flags = flags;
    return out;
}

// Traza 1 rayo de sombra solar jerárquico con caché de brick 8³ (evita releer `brick_grid` dentro del mismo brick).
// Devuelve `vec2(visibility, hit_dist)`: `visibility = 1.0` si recibe sol directo, `0.0` si bloqueado a `hit_dist`.
fn trace_sun_shadow(ro_world: vec3<f32>, sun: vec3<f32>, max_steps: i32, max_ray_dist: f32) -> vec2<f32> {
    if brickmap.origin_bricks.w == 0 {
        return vec2<f32>(1.0, max_ray_dist);
    }

    let origin_vox = vec3<f32>(brickmap.origin_bricks.xyz * 8);
    let size_vox = vec3<f32>(brickmap.dims_bricks.xyz * 8u);
    let dims = vec3<i32>(brickmap.dims_bricks.xyz);
    let dims_x = brickmap.dims_bricks.x;
    let dims_xz = dims_x * brickmap.dims_bricks.z;
    let max_v = dims * 8;

    let ro = ro_world - origin_vox;
    if ro.x < 0.0 || ro.y < 0.0 || ro.z < 0.0 || ro.x >= size_vox.x || ro.y >= size_vox.y || ro.z >= size_vox.z {
        return vec2<f32>(1.0, max_ray_dist);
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
            v = vec3<i32>(floor(ro + sun * t));
            next_bound = vec3<f32>(v + step_off);
            t_max = (next_bound - ro) * inv_rd;
            continue;
        }

        if (cell & UNIFORM_BRICK_FLAG) != 0u {
            let mat = cell & 0xFFFFu;
            if mat != 0u && mat != 6u && mat != 56u {
                return vec2<f32>(0.0, t);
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

// Sombra suave proyectada por la capa de nubes macro 16×16 (y ≈ 134) sincronizada con la deriva.
fn eval_cloud_shadow(world_pos: vec3<f32>, sun: vec3<f32>) -> f32 {
    if sun.y <= 0.06 || world_pos.y > 132.0 {
        return 1.0;
    }
    let t_cloud = (134.0 - world_pos.y) / max(sun.y, 0.12);
    let drift = frame.camera_pos.w * 1.4;
    let p = world_pos.xz + sun.xz * t_cloud - vec2<f32>(drift, drift * 0.35);
    let q = p * 0.011;
    let c1 = sin(q.x * 1.3 + cos(q.y * 1.1)) * cos(q.y * 1.2 - sin(q.x * 0.8));
    let c2 = sin(q.x * 2.7 - q.y * 2.1) * 0.45;
    let density = smoothstep(0.22, 0.82, c1 + c2);
    return mix(1.0, 0.68, density);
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

// Muestreo rápido de 1 sola probe (nearest-cell) para enmascarar neblina solar dentro de cavernas (coste ~0).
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
    return clamp((p.faces[2].w * 0.55 + (p.faces[0].w + p.faces[1].w + p.faces[4].w + p.faces[5].w) * 0.1125), 0.0, 1.0);
}

// Muestrea trilinealmente la grilla toroidal de Light Probes RTGI evitando light-leaking.
fn sample_rtgi_probes(world_pos: vec3<f32>, n: vec3<f32>) -> RtgiSample {
    var out: RtgiSample;
    out.irradiance = vec3<f32>(0.0);
    out.sky_vis = 0.72;
    out.confidence = 0.0;

    if probe_grid.origin_probes.w == 0 || frame.render_flags.w < 0.5 {
        return out;
    }

    let spacing = probe_grid.params.x;
    let sample_pos = world_pos + n * 0.85;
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

// Función de fase Henyey-Greenstein normalizada para dispersión Mie hacia el sol
fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.08);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn eval_horizon_fog_hdr(dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.35, 1.0);
    let day = smoothstep(-0.10, 0.26, sun_elev);
    let golden = exp(-abs(sun_elev - 0.14) * 5.2);
    let twilight = exp(-abs(sun_elev + 0.02) * 8.0);

    let horizon_day = vec3<f32>(0.38, 0.72, 1.02);
    let horizon_golden_cool = vec3<f32>(0.28, 0.54, 0.90);
    let horizon_twilight = vec3<f32>(0.42, 0.20, 0.36);
    let horizon_night = vec3<f32>(0.018, 0.032, 0.072);

    var fog = mix(horizon_night, horizon_day, day);
    fog = mix(fog, horizon_golden_cool, golden * 0.56);
    fog = mix(fog, horizon_twilight, twilight * 0.46);

    let dir_xz = normalize(vec2<f32>(dir.x, dir.z) + vec2<f32>(1e-5, 0.0));
    let sun_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let sun_hemi = smoothstep(-0.22, 0.86, dot(dir_xz, sun_xz));
    fog = mix(fog, vec3<f32>(1.84, 0.84, 0.28), golden * sun_hemi * 0.86);

    let sun_cos = clamp(dot(dir, sun), -1.0, 1.0);
    let mie_scatter = hg_phase(sun_cos, 0.68) * 0.62 + hg_phase(sun_cos, 0.30) * 0.38;
    let sun_tint = mix(vec3<f32>(1.08, 0.96, 0.82), vec3<f32>(1.56, 0.76, 0.26), golden);
    fog += sun_tint * mie_scatter * (0.24 + golden * 0.78) * day;
    return fog;
}

fn hash21_vox(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(127.1, 311.7));
    let d = dot(q, q + vec2<f32>(34.5));
    return fract(d * (q.x + q.y));
}

fn world_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    return mix(
        mix(hash21_vox(i), hash21_vox(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21_vox(i + vec2<f32>(0.0, 1.0)), hash21_vox(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

fn eval_emissive_hdr(
    tex_layer: u32,
    emissive_mask: f32,
    albedo: vec3<f32>,
    world_pos: vec3<f32>,
    flags: u32,
    shade_mod: f32,
) -> vec3<f32> {
    let pulse = 0.92 + 0.08 * sin(frame.camera_pos.w * 2.2 + world_pos.x * 0.4 + world_pos.z * 0.35);
    switch tex_layer {
        case 10u: { // GLOW_MUSHROOM_CYAN
            let is_spot = smoothstep(0.68, 0.92, emissive_mask);
            let form = mix(0.62 + 0.38 * shade_mod, 1.0, is_spot);
            let tint = mix(vec3<f32>(0.06, 1.72, 2.08), vec3<f32>(0.38, 2.68, 2.80), is_spot);
            return tint * emissive_mask * form * pulse;
        }
        case 70u: { // LAVA_MAGMA
            let drift = vec2<f32>(frame.camera_pos.w * 0.08, -frame.camera_pos.w * 0.05);
            let macro1 = world_noise_2d(world_pos.xz * 0.22 + drift);
            let macro2 = world_noise_2d(world_pos.xz * 0.55 - drift * 1.4);
            let crust_plate = smoothstep(0.32, 0.68, macro1 * 0.65 + macro2 * 0.35);
            let river_fissure = smoothstep(0.18, 0.03, abs(macro1 - 0.50));
            let local_crack = smoothstep(0.28, 0.88, emissive_mask);
            let molten = clamp(local_crack * (0.28 + 0.72 * (1.0 - crust_plate)) + river_fissure * 0.85, 0.0, 1.0);
            let lava_pulse = 0.88 + 0.12 * sin(frame.camera_pos.w * 2.8 + macro1 * 9.0);
            let magma_col = mix(vec3<f32>(2.48, 0.20, 0.015), vec3<f32>(4.25, 0.84, 0.08), molten * molten);
            return magma_col * molten * lava_pulse;
        }
        case 71u: { // GLOW_MUSHROOM_MAGENTA
            let is_spot = smoothstep(0.68, 0.92, emissive_mask);
            let form = mix(0.62 + 0.38 * shade_mod, 1.0, is_spot);
            let tint = mix(vec3<f32>(2.04, 0.16, 1.78), vec3<f32>(2.85, 0.56, 2.52), is_spot);
            return tint * emissive_mask * form * pulse;
        }
        case 73u: { // AMETHYST_CRYSTAL
            return vec3<f32>(1.52, 0.48, 2.58) * emissive_mask * pulse;
        }
        case 77u: { // LANTERN_WARM
            let flicker = 0.95 + 0.05 * sin(frame.camera_pos.w * 5.2 + world_pos.x * 1.9);
            return vec3<f32>(3.25, 1.82, 0.58) * emissive_mask * flicker;
        }
        default: {
            if (flags & 2u) != 0u {
                return albedo * 2.0 * max(emissive_mask, 0.60);
            }
            return vec3<f32>(0.0);
        }
    }
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // 1. Muestreo libre de costuras y parpadeo (`textureSampleGrad` + sharp-pixel box AA)
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    let tex_size = 16.0;
    let p = in.uv * tex_size;
    let fw = max(abs(duv_dx) + abs(duv_dy), vec2<f32>(1e-4)) * tex_size;
    let nearest_edge = floor(p + vec2<f32>(0.5));
    let p_aa = nearest_edge + clamp((p - nearest_edge) / min(fw, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
    let sample_uv = fract(p_aa / tex_size);

    let albedo = textureSampleGrad(voxel_albedo, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy).rgb;
    let pbr = textureSampleGrad(voxel_pbr, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    let roughness = clamp(pbr.r, 0.08, 1.0);
    let micro_ao = mix(0.64, 1.0, pbr.g);
    let emissive_mask = pbr.b;
    let height_val = pbr.a;

    let sun = normalize(frame.sun_dir.xyz);
    let geom_n = normalize(in.normal);
    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let v_to_cam = -view_dir;
    let is_iso = frame.sun_dir.w > 0.5;

    // Calcular distancia de niebla temprano para omitir sombras DDA costosas en el horizonte >95% cubierto
    let fog_start = frame.fog_params.x;
    let fog_end = frame.fog_params.y;
    let fog_t = smoothstep(fog_start, fog_end, dist);
    let fog_strength = select(fog_t * fog_t * 0.985, fog_t * 0.16, is_iso);

    let is_foliage = ((in.flags & 1u) != 0u) || is_foliage_layer(in.tex_layer);

    // Micro-relieve táctil sutil desde `height` (limitado en gradiente y omitido en follaje para cero bordes de 1px en siluetas)
    let bump_fade = (1.0 - smoothstep(14.0, 44.0, dist)) * select(1.0, 0.0, is_foliage);
    let dh_dx = dpdx(height_val);
    let dh_dy = dpdy(height_val);
    let dp_dx = dpdx(in.world_pos);
    let dp_dy = dpdy(in.world_pos);
    let raw_bump = dp_dx * dh_dx + dp_dy * dh_dy;
    let bump_len = length(raw_bump);
    let safe_bump = raw_bump * min(1.0, 0.75 / max(bump_len, 1e-4));
    let n = normalize(geom_n - safe_bump * (0.26 * bump_fade));

    let sun_elev = clamp(sun.y, -0.35, 1.0);
    let day = smoothstep(-0.08, 0.25, sun_elev);
    let golden = exp(-abs(sun_elev - 0.14) * 5.2);
    // Sol directo cálido dorado con alto contraste cinematográfico sobre sombras atmosféricas azules
    let sun_color = mix(vec3<f32>(2.85, 2.54, 2.12), vec3<f32>(3.85, 1.88, 0.70), golden) * day;

    // 2. Luz directa solar + DDA Shadow Ray adaptativo (bypass total en `rt_sun_shadows=0`, `ndl<=0.005`, o niebla >95%)
    let ndl_geom = dot(geom_n, sun);
    let ndl = max(dot(n, sun), 0.0);
    let terminator = smoothstep(0.0, 0.11, ndl_geom);
    var shadow = 1.0;
    var cloud_vis = 1.0;

    if ndl_geom > 0.005 && day > 0.01 {
        if frame.render_flags.z > 0.5 && fog_strength < 0.96 {
            cloud_vis = eval_cloud_shadow(in.world_pos, sun);
        }
        if frame.render_flags.x > 0.5 && fog_strength < 0.95 {
            let base_steps = clamp(i32(frame.render_flags.y), 16, 384);
            let dist_scale = mix(1.0, 0.36, smoothstep(85.0, 215.0, dist));
            let max_steps = max(i32(f32(base_steps) * dist_scale), 20);
            let max_ray_dist = mix(185.0, 96.0, smoothstep(85.0, 215.0, dist));

            // Sesgo adaptativo por pendiente y distancia: elimina auto-sombreado escalonado en aristas voxel
            let slope_bias = mix(0.085, 0.032, clamp(ndl_geom, 0.0, 1.0));
            let dist_bias = clamp(dist * 0.00042, 0.0, 0.075);
            let ray_origin = in.world_pos + geom_n * (slope_bias + dist_bias) + sun * 0.032;

            let hit_res = trace_sun_shadow(ray_origin, sun, max_steps, max_ray_dist);
            if hit_res.x < 0.5 {
                // Contacto nítido de cerca + penumbra suave atmosférica para bloqueadores lejanos (cero ruido)
                shadow = smoothstep(10.0, 54.0, hit_res.y) * 0.13;
            }
        }
        shadow *= cloud_vis;
    } else {
        shadow = 0.0;
    }

    // Especular PBR sutil (hielo glaciar, obsidiana, amatista, barro húmedo brillan bajo el sol)
    let h_vec = normalize(sun + v_to_cam);
    let spec_pow = mix(128.0, 10.0, roughness * roughness);
    let spec_f0 = mix(0.04, 0.09, 1.0 - roughness);
    let ndh = max(dot(n, h_vec), 0.0);
    let spec = pow(ndh, spec_pow) * spec_f0 * (1.0 - roughness * 0.78) * shadow * ndl * terminator;

    // 3. Iluminación indirecta: Probe RTGI Multi-Rebote (High+) o hemisferio escultórico + wrap cálido en `Low`
    let sky_hemi_day = mix(vec3<f32>(0.22, 0.40, 0.74), vec3<f32>(0.24, 0.38, 0.72), golden);
    let sky_hemi = mix(vec3<f32>(0.018, 0.034, 0.076), sky_hemi_day, day);
    let ground_bounce_day = mix(vec3<f32>(0.16, 0.15, 0.11), vec3<f32>(0.24, 0.15, 0.09), golden);
    let ground_bounce = mix(vec3<f32>(0.010, 0.016, 0.030), ground_bounce_day, day);
    let hemi_t = geom_n.y * 0.5 + 0.5;
    let fallback_ambient = mix(ground_bounce, sky_hemi, hemi_t) * 0.62;

    var indirect = fallback_ambient;
    var canopy_sky_vis = 0.72;
    let rtgi_enabled = frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0;
    if rtgi_enabled {
        let rtgi = sample_rtgi_probes(in.world_pos, geom_n);
        // En cuevas cubiertas, las probes devuelven irradiancia y `sky_vis` casi nulos salvo junto a emisivos!
        let cool_sky_tint = sky_hemi * rtgi.sky_vis * (0.10 + 0.08 * max(geom_n.y, 0.0));
        let rtgi_indirect = rtgi.irradiance * 0.76 + cool_sky_tint + vec3<f32>(0.003, 0.005, 0.010);
        indirect = mix(fallback_ambient, rtgi_indirect, rtgi.confidence);
        canopy_sky_vis = mix(0.72, rtgi.sky_vis, rtgi.confidence);
    } else {
        // Modo Low (sin RTGI): hemisferio enriquecido (~1.2x día) + half-Lambert cálido + piso nocturno legible (~0.032)
        // para que acantilados, basalto volcánico y colinas sombreadas jamás se aplasten a negro puro!
        let low_sky = mix(vec3<f32>(0.036, 0.052, 0.096), sky_hemi_day * 1.22, day);
        let low_ground = mix(vec3<f32>(0.026, 0.030, 0.044), ground_bounce_day * 1.38, day);
        let half_lambert = ndl_geom * 0.5 + 0.5;
        let warm_wrap = sun_color * (0.14 * half_lambert) * (0.55 + 0.45 * cloud_vis);
        indirect = mix(low_ground, low_sky, hemi_t) + warm_wrap;
    }

    // Contraste direccional para legibilidad arquitectónica de caras voxel
    let dir_shade = 0.85 + 0.15 * abs(geom_n.y) + 0.05 * max(geom_n.x, 0.0);
    let combined_ao = in.ao * micro_ao;

    let direct_diffuse = albedo * sun_color * ndl * terminator * shadow * 1.14;
    let direct_spec = sun_color * spec * 1.20;

    // 4. Translucidez solar dorada en follaje retroiluminado (SSS @jj3maj en abedul, otoño y cerezo!)
    var foliage_sss = vec3<f32>(0.0);
    if is_foliage && day > 0.01 {
        let v_dot_sun = max(dot(view_dir, sun), 0.0);
        let is_conifer = in.tex_layer == 63u || in.tex_layer == 64u;
        let conifer_scale = select(1.0, 0.40, is_conifer);
        let forward_glow = pow(v_dot_sun, 4.5) * 0.86 + pow(v_dot_sun, 1.8) * 0.26;
        let back_wrap = max(-ndl_geom, 0.0) * 0.36 + (1.0 - abs(ndl_geom)) * 0.14;
        // Paso por dosel fino: hojas iluminadas o bajo cielo abierto brillan; en cuevas oscuras (`canopy_sky_vis≈0`) se apagan
        let canopy_pass = max(shadow * 0.90, canopy_sky_vis * (0.28 + 0.50 * cloud_vis) * 0.80);
        let sss_tint = mix(
            albedo * vec3<f32>(1.24, 1.16, 0.68),
            albedo * vec3<f32>(1.48, 0.96, 0.40),
            golden * 0.62
        );
        foliage_sss = sss_tint * sun_color * (forward_glow * 0.42 + back_wrap * 0.22) * canopy_pass * conifer_scale;
    }

    var lit = (direct_diffuse + albedo * indirect * dir_shade + foliage_sss) * combined_ao + direct_spec;

    // Agua `Low` (sin copia de escena): tinte Beer-Lambert submarino directo (0 pasadas extra) para que la arena
    // sumergida (y < SEA_LEVEL 26.0) no atraviese el alpha del agua como cuadros blancos deslumbrantes!
    if frame.fog_params.w < 0.5 && in.world_pos.y < 26.0 {
        let sub_depth = clamp(26.0 - in.world_pos.y, 0.0, 22.0);
        let low_beer = exp(-sub_depth * vec3<f32>(0.38, 0.12, 0.06));
        let shallow_mask = smoothstep(8.0, 25.5, in.world_pos.y);
        let low_scatter = vec3<f32>(0.022, 0.19, 0.29) * (0.14 + 0.86 * day) * shallow_mask;
        lit = lit * low_beer + low_scatter * (vec3<f32>(1.0) - low_beer) * 0.42;
    }

    // 5. Emisivos HDR multicolor (alimentan el Bloom físico conservando volumen voxel)
    lit += eval_emissive_hdr(
        in.tex_layer,
        emissive_mask,
        albedo,
        in.world_pos,
        in.flags,
        combined_ao * dir_shade,
    );

    // 6. Perspectiva aérea volumétrica + neblina solar direccional Mie (techo contenido a 0.28 para bosques vívidos!)
    let fog_color = eval_horizon_fog_hdr(view_dir, sun);
    var final_hdr = lit;

    if !is_iso && dist > 18.0 {
        let avg_y = (frame.camera_pos.y + in.world_pos.y) * 0.5;
        let valley_height = exp(-max(avg_y - 24.0, 0.0) * 0.022);
        let base_density = mix(0.0012, 0.0020, golden) * (0.36 + 0.64 * valley_height);
        var aerial_t = (1.0 - exp(-max(dist - 18.0, 0.0) * base_density)) * 0.27;

        // Enmascarar neblina solar dentro de cavernas mediante 2 lecturas O(1) de visibilidad celeste en `probes`
        var air_open = 1.0;
        if rtgi_enabled {
            let p1 = frame.camera_pos.xyz + view_dir * min(dist * 0.35, 28.0);
            let p2 = frame.camera_pos.xyz + view_dir * min(dist * 0.72, 68.0);
            air_open = (sample_air_sky_visibility(p1) + sample_air_sky_visibility(p2)) * 0.5;
        }

        // Haz solar dorado cálido modulado por claros de nubes cuando miramos hacia el sol
        let sun_cos = clamp(dot(view_dir, sun), -1.0, 1.0);
        let mie_shaft = (hg_phase(sun_cos, 0.72) * 0.56 + hg_phase(sun_cos, 0.32) * 0.30) * day;
        var shaft_cloud = 1.0;
        if frame.render_flags.z > 0.5 && sun_cos > 0.15 && day > 0.04 {
            let mid_ray = frame.camera_pos.xyz + view_dir * min(dist * 0.55, 72.0);
            shaft_cloud = 0.45 + 0.55 * eval_cloud_shadow(mid_ray, sun);
        }

        let cool_haze = mix(
            vec3<f32>(0.016, 0.028, 0.062),
            mix(vec3<f32>(0.28, 0.56, 0.94), vec3<f32>(0.28, 0.52, 0.88), golden * 0.65),
            day
        );
        let golden_shaft_col = mix(vec3<f32>(1.18, 0.98, 0.76), vec3<f32>(1.92, 0.96, 0.34), golden);
        let aerial_col = cool_haze + golden_shaft_col * mie_shaft * (0.26 + golden * 0.88) * shaft_cloud;

        aerial_t *= air_open;
        final_hdr = mix(final_hdr, aerial_col, clamp(aerial_t, 0.0, 0.28));
    }

    // Neblina de horizonte suave y continua con `sky.wgsl`
    final_hdr = mix(final_hdr, fog_color, fog_strength);

    return vec4<f32>(final_hdr, 1.0);
}
