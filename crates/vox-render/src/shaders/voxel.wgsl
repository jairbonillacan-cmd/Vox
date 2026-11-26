// Shader principal PBR de terreno, arquitectura, flora y emisivos en HDR lineal:
// - Decodifica PackedVoxelVertex (8 bytes) con viento anti-grietas en follaje.
// - Muestreo `textureSampleGrad` con sharp-pixel box AA de cerca + mipmaps 5 niveles anisotrópicos 8× a distancia.
// - Sombras solares Ray-Traced DDA contra el GPU Brickmap (salto 8³ + bitmask 512 bits) + sombras de nubes 16×16.
// - World-Space Cached Light Probes RTGI (interpolación trilineal direccional 6 caras sin light-leaking).
// - Micro-bump PBR, especular GGX sutil, emisión HDR multicolor y perspectiva aérea física.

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
    faces: array<vec4<f32>, 6>, // +X, -X, +Y, -Y, +Z, -Z
    pos_valid: vec4<f32>,       // xyz = world_pos, w = validity (> 0.5)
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
    @builtin(position) clip_pos: vec4<f32>,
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

    // Viento anti-grietas en follaje: `mesher` desactiva WIND_SWAY en vértices pegados a troncos rígidos,
    // y el desplazamiento suave (doble onda senoidal) se atenúa a distancia para evitar parpadeo lejano.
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

    var ao_curve = array<f32, 4>(0.44, 0.66, 0.85, 1.0);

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

// Traza 1 rayo de sombra solar jerárquico (salto de bricks 8³ + bitmask 512 bits) en el GPU Brickmap.
// Devuelve 1.0 si recibe sol directo, 0.0 si está en sombra.
fn trace_sun_shadow(ro_world: vec3<f32>, sun: vec3<f32>, max_steps: i32) -> f32 {
    if brickmap.origin_bricks.w == 0 {
        return 1.0;
    }

    let origin_vox = vec3<f32>(brickmap.origin_bricks.xyz * 8);
    let size_vox = vec3<f32>(brickmap.dims_bricks.xyz * 8u);
    let dims = vec3<i32>(brickmap.dims_bricks.xyz);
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
    let t_delta = abs(inv_rd);

    var t = 0.0;
    var v = vec3<i32>(floor(ro));
    var next_bound = vec3<f32>(
        f32(v.x + select(0, 1, step_i.x > 0)),
        f32(v.y + select(0, 1, step_i.y > 0)),
        f32(v.z + select(0, 1, step_i.z > 0)),
    );
    var t_max = (next_bound - ro) * inv_rd;

    for (var s = 0; s < max_steps; s++) {
        if v.x < 0 || v.y < 0 || v.z < 0 || v.x >= max_v.x || v.y >= max_v.y || v.z >= max_v.z {
            return 1.0;
        }

        let b = v >> vec3<u32>(3u);
        let b_idx = u32(b.x) + u32(b.z) * brickmap.dims_bricks.x
            + u32(b.y) * brickmap.dims_bricks.x * brickmap.dims_bricks.z;
        let cell = brick_grid[b_idx];

        if cell == 0u {
            // Salto instantáneo de brick 8³ de aire
            let b_next = vec3<f32>(
                f32((b.x + select(0, 1, step_i.x > 0)) * 8),
                f32((b.y + select(0, 1, step_i.y > 0)) * 8),
                f32((b.z + select(0, 1, step_i.z > 0)) * 8),
            );
            let tb = (b_next - ro) * inv_rd;
            let t_exit = min(tb.x, min(tb.y, tb.z));
            t = max(t + 0.002, t_exit + 0.0008);
            v = vec3<i32>(floor(ro + sun * t));
            next_bound = vec3<f32>(
                f32(v.x + select(0, 1, step_i.x > 0)),
                f32(v.y + select(0, 1, step_i.y > 0)),
                f32(v.z + select(0, 1, step_i.z > 0)),
            );
            t_max = (next_bound - ro) * inv_rd;
            continue;
        }

        if (cell & UNIFORM_BRICK_FLAG) != 0u {
            return 0.0;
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

// Sombra suave proyectada por la capa de nubes macro 16×16 (y ≈ 134) sincronizada con la deriva.
fn eval_cloud_shadow(world_pos: vec3<f32>, sun: vec3<f32>) -> f32 {
    if sun.y <= 0.06 || world_pos.y > 132.0 {
        return 1.0;
    }
    let t_cloud = (134.0 - world_pos.y) / max(sun.y, 0.12);
    let drift = frame.camera_pos.w * 1.4;
    let p = world_pos.xz + sun.xz * t_cloud - vec2<f32>(drift, drift * 0.35);
    // Ruido suave de dos octavas alineado a la macro-escala de las nubes 16×16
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

fn eval_probe_directional(probe: LightProbe, n: vec3<f32>) -> vec3<f32> {
    let n2 = n * n;
    let cx = select(probe.faces[1].rgb, probe.faces[0].rgb, n.x >= 0.0);
    let cy = select(probe.faces[3].rgb, probe.faces[2].rgb, n.y >= 0.0);
    let cz = select(probe.faces[5].rgb, probe.faces[4].rgb, n.z >= 0.0);
    return cx * n2.x + cy * n2.y + cz * n2.z;
}

// Muestrea trilinealmente la grilla toroidal de Light Probes RTGI evitando light-leaking.
// Devuelve `.rgb = irradiancia indirecta`, `.a = confianza (0..1)` para mezcla suave con ambiente fuera del volumen.
fn sample_rtgi_probes(world_pos: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    if probe_grid.origin_probes.w == 0 || frame.render_flags.w < 0.5 {
        return vec4<f32>(0.0);
    }

    let spacing = probe_grid.params.x;
    // Sesgo a lo largo de la normal para muestrear del lado de aire de la superficie (cero light-leaking)
    let sample_pos = world_pos + n * 0.85;
    let rel = (sample_pos - vec3<f32>(spacing * 0.5)) / spacing;
    let base_g = vec3<i32>(floor(rel));
    let frac_g = fract(rel);

    let origin = probe_grid.origin_probes.xyz;
    let dims = vec3<i32>(probe_grid.dims_and_dispatch.xyz);

    // Fundido suave en los últimos 2 espaciados del borde del volumen de probes
    let local_f = rel - vec3<f32>(origin);
    let margin = vec3<f32>(2.5);
    let fade_lo = smoothstep(vec3<f32>(0.0), margin, local_f);
    let fade_hi = smoothstep(vec3<f32>(0.0), margin, vec3<f32>(dims - vec3<i32>(1)) - local_f);
    let vol_fade = min(min(fade_lo.x * fade_hi.x, fade_lo.y * fade_hi.y), fade_lo.z * fade_hi.z);
    if vol_fade <= 0.001 {
        return vec4<f32>(0.0);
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
                let p = probes[probe_slot(g)];
                if p.pos_valid.w < 0.5 {
                    continue;
                }
                // Ponderación direccional suave: favorecer probes en el hemisferio de la normal de superficie
                let to_probe = p.pos_valid.xyz - world_pos;
                let dir_w = clamp(dot(normalize(to_probe + vec3<f32>(1e-4)), n) * 0.5 + 0.55, 0.12, 1.0);
                let w = wx * wy * wz * dir_w;
                irr_sum += eval_probe_directional(p, n) * w;
                w_sum += w;
            }
        }
    }

    if w_sum <= 1e-4 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(irr_sum / w_sum, vol_fade);
}

fn eval_horizon_fog_hdr(dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.35, 1.0);
    let day = smoothstep(-0.10, 0.26, sun_elev);
    let golden = exp(-abs(sun_elev - 0.15) * 5.2);
    let twilight = exp(-abs(sun_elev + 0.02) * 8.0);

    let horizon_day = vec3<f32>(0.36, 0.68, 0.98);
    let horizon_golden_cool = vec3<f32>(0.36, 0.46, 0.72);
    let horizon_twilight = vec3<f32>(0.38, 0.18, 0.34);
    let horizon_night = vec3<f32>(0.020, 0.034, 0.076);

    var fog = mix(horizon_night, horizon_day, day);
    fog = mix(fog, horizon_golden_cool, golden * 0.70);
    fog = mix(fog, horizon_twilight, twilight * 0.45);

    let dir_xz = normalize(vec2<f32>(dir.x, dir.z) + vec2<f32>(1e-5, 0.0));
    let sun_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let sun_hemi = smoothstep(-0.25, 0.88, dot(dir_xz, sun_xz));
    fog = mix(fog, vec3<f32>(1.42, 0.56, 0.16), golden * sun_hemi * 0.82);

    let sun_cos = max(dot(dir, sun), 0.0);
    let sun_tint = mix(vec3<f32>(1.0, 0.95, 0.84), vec3<f32>(1.30, 0.58, 0.20), golden);
    fog += sun_tint * pow(sun_cos, 6.0) * (0.20 + golden * 0.68) * day;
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
        case 10u: { // GLOW_MUSHROOM_CYAN — cuerpo escultórico sombreado + manchas bioluminiscentes vibrantes
            let is_spot = smoothstep(0.68, 0.92, emissive_mask);
            let form = mix(0.62 + 0.38 * shade_mod, 1.0, is_spot);
            let tint = mix(vec3<f32>(0.05, 1.65, 1.98), vec3<f32>(0.36, 2.55, 2.65), is_spot);
            return tint * emissive_mask * form * pulse;
        }
        case 70u: { // LAVA_MAGMA — placas oscuras de basalto fracturadas por ríos de magma rojo-naranja ígneo
            let drift = vec2<f32>(frame.camera_pos.w * 0.08, -frame.camera_pos.w * 0.05);
            let macro1 = world_noise_2d(world_pos.xz * 0.22 + drift);
            let macro2 = world_noise_2d(world_pos.xz * 0.55 - drift * 1.4);
            // Quebrado macro orgánico para romper toda repetición de textura en lagos de lava
            let crust_plate = smoothstep(0.32, 0.68, macro1 * 0.65 + macro2 * 0.35);
            let river_fissure = smoothstep(0.18, 0.03, abs(macro1 - 0.50));
            let local_crack = smoothstep(0.28, 0.88, emissive_mask);
            let molten = clamp(local_crack * (0.28 + 0.72 * (1.0 - crust_plate)) + river_fissure * 0.85, 0.0, 1.0);
            let lava_pulse = 0.88 + 0.12 * sin(frame.camera_pos.w * 2.8 + macro1 * 9.0);
            let magma_col = mix(vec3<f32>(2.40, 0.18, 0.015), vec3<f32>(4.10, 0.78, 0.07), molten * molten);
            return magma_col * molten * lava_pulse;
        }
        case 71u: { // GLOW_MUSHROOM_MAGENTA — sombrero púrpura-fucsia texturizado + puntos luminosos
            let is_spot = smoothstep(0.68, 0.92, emissive_mask);
            let form = mix(0.62 + 0.38 * shade_mod, 1.0, is_spot);
            let tint = mix(vec3<f32>(1.95, 0.14, 1.68), vec3<f32>(2.75, 0.52, 2.40), is_spot);
            return tint * emissive_mask * form * pulse;
        }
        case 73u: { // AMETHYST_CRYSTAL
            return vec3<f32>(1.45, 0.44, 2.45) * emissive_mask * pulse;
        }
        case 77u: { // LANTERN_WARM
            let flicker = 0.95 + 0.05 * sin(frame.camera_pos.w * 5.2 + world_pos.x * 1.9);
            return vec3<f32>(3.05, 1.72, 0.56) * emissive_mask * flicker;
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
    // 1. Muestreo libre de costuras y parpadeo:
    //    - Derivadas continuas `dpdx/dpdy` antes de `fract` -> mipmapping trilineal anisotrópico 8× impecable.
    //    - Sharp-pixel box AA cuando estamos cerca (fw < 1 texel) -> píxeles 16×16 nítidos sin titileo diagonal.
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
    let micro_ao = mix(0.65, 1.0, pbr.g);
    let emissive_mask = pbr.b;
    let height_val = pbr.a;

    let sun = normalize(frame.sun_dir.xyz);
    let geom_n = normalize(in.normal);
    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let v_to_cam = -view_dir;

    // Micro-relieve táctil sutil desde el canal `height` (se desvanece en la distancia para cero shimmering)
    let bump_fade = 1.0 - smoothstep(14.0, 46.0, dist);
    let dh_dx = dpdx(height_val);
    let dh_dy = dpdy(height_val);
    let dp_dx = dpdx(in.world_pos);
    let dp_dy = dpdy(in.world_pos);
    let bump_grad = (dp_dx * dh_dx + dp_dy * dh_dy);
    let n = normalize(geom_n - bump_grad * (0.28 * bump_fade));

    let sun_elev = clamp(sun.y, -0.35, 1.0);
    let day = smoothstep(-0.08, 0.25, sun_elev);
    let golden = exp(-abs(sun_elev - 0.15) * 5.2);
    // Sol directo potente para 2.5-3 stops de contraste cinematográfico sobre sombras ray-traced DDA
    let sun_color = mix(vec3<f32>(2.65, 2.45, 2.15), vec3<f32>(3.55, 1.62, 0.60), golden) * day;

    // 2. Luz directa solar + sombras ray-traced DDA + sombras de nubes 16×16
    let ndl_geom = dot(geom_n, sun);
    let ndl = max(dot(n, sun), 0.0);
    var shadow = 1.0;
    if ndl_geom > 0.0 && day > 0.01 {
        if frame.render_flags.x > 0.5 {
            let max_steps = clamp(i32(frame.render_flags.y), 16, 384);
            let ray_origin = in.world_pos + geom_n * 0.06 + sun * 0.04;
            shadow = trace_sun_shadow(ray_origin, sun, max_steps);
        }
        if shadow > 0.01 && frame.render_flags.z > 0.5 {
            shadow *= eval_cloud_shadow(in.world_pos, sun);
        }
    } else if ndl_geom <= 0.0 {
        shadow = 0.0;
    }

    // Especular PBR sutil (hielo glaciar, obsidiana, amatista, barro húmedo brillan bajo el sol)
    let h_vec = normalize(sun + v_to_cam);
    let spec_pow = mix(128.0, 10.0, roughness * roughness);
    let spec_f0 = mix(0.04, 0.09, 1.0 - roughness);
    let ndh = max(dot(n, h_vec), 0.0);
    let spec = pow(ndh, spec_pow) * spec_f0 * (1.0 - roughness * 0.78) * shadow * ndl;

    // 3. Iluminación indirecta: World-Space Cached Light Probes RTGI + ambiente frío balanceado
    let sky_hemi = mix(vec3<f32>(0.018, 0.032, 0.075), vec3<f32>(0.22, 0.36, 0.64), day);
    let ground_bounce = mix(vec3<f32>(0.010, 0.016, 0.030), vec3<f32>(0.11, 0.10, 0.09), day);
    let fallback_ambient = mix(ground_bounce, sky_hemi, geom_n.y * 0.5 + 0.5) * 0.48;

    let rtgi = sample_rtgi_probes(in.world_pos, geom_n);
    // En cuevas cubiertas, las probes devuelven irradiancia casi nula salvo donde haya emisivos -> cuevas auténticas!
    let indirect = mix(fallback_ambient, rtgi.rgb * 0.70 + vec3<f32>(0.004, 0.006, 0.012), rtgi.a);

    // Contraste direccional para legibilidad arquitectónica de caras voxel
    let dir_shade = 0.86 + 0.14 * abs(geom_n.y) + 0.05 * max(geom_n.x, 0.0);
    let combined_ao = in.ao * micro_ao;

    let direct_diffuse = albedo * sun_color * ndl * shadow * 1.12;
    let direct_spec = sun_color * spec * 1.15;
    // Translucidez solar sutil en follaje retroiluminado (hojas de abedul/cerezo/otoño brillan al contraluz!)
    let is_foliage = (in.flags & 1u) != 0u;
    var foliage_sss = vec3<f32>(0.0);
    if is_foliage && day > 0.01 {
        let back_lit = pow(max(dot(view_dir, sun), 0.0), 3.0) * 0.28 + max(-ndl_geom, 0.0) * 0.14;
        foliage_sss = albedo * sun_color * back_lit * (0.20 + 0.80 * shadow) * 0.32;
    }

    var lit = (direct_diffuse + albedo * indirect * dir_shade + foliage_sss) * combined_ao + direct_spec;

    // 4. Emisivos HDR multicolor (alimentan el Bloom físico conservando volumen voxel)
    lit += eval_emissive_hdr(
        in.tex_layer,
        emissive_mask,
        albedo,
        in.world_pos,
        in.flags,
        combined_ao * dir_shade,
    );

    // 5. Perspectiva aérea direccional (neblina atmosférica HDR coherente con sky.wgsl)
    let fog_start = frame.fog_params.x;
    let fog_end = frame.fog_params.y;
    let fog_t = smoothstep(fog_start, fog_end, dist);
    let fog_strength = select(fog_t * fog_t * 0.92, fog_t * 0.18, frame.sun_dir.w > 0.5);
    let fog_color = eval_horizon_fog_hdr(view_dir, sun);
    let final_hdr = mix(lit, fog_color, fog_strength);

    return vec4<f32>(final_hdr, 1.0);
}
