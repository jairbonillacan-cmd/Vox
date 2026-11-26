// Shader principal PBR de terreno, arquitectura, follaje, flora 3D alpha-cutout y emisivos en HDR lineal (Vox v3):
// - `@invariant` en `clip_pos` para igualdad exacta bit-a-bit con `depth_prepass.wgsl` (`depth_compare = Equal`).
// - `fs_main`: terreno opaco + núcleos interiores de follaje (cero `discard` -> Hardware Early-Z al 100%).
// - `fs_flora`: flora cruzada 3D (`TALL_GRASS`, margaritas, flores azules, helechos, lavanda, nenúfares, corales)
//   y penachos plumosos exteriores de hojas (`LEAVES_*`) con `cull_mode: None`, recorte `alpha < 0.45`,
//   viento orgánico con raíces ancladas y translucidez solar cálida (SSS).
// - Niebla de valle exponencial analítica consciente de altura + perspectiva aérea suave hasta 2.2 km (LOD4).
// - Atardeceres cinematográficos: hora dorada ámbar-rosa / sombras índigo (17:00) y ocaso rosa-magenta (18:45).

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,        // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,           // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,        // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>,      // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
    volumetric_params: vec4<f32>, // x = vol_strength, y = vol_steps, z = sea_level, w = cloud_height
}

struct ChunkUniform {
    origin: vec4<f32>,
}

struct BrickmapHeader {
    origin_bricks: vec4<i32>, // xyz = bx0, by0, bz0; w = valid_flag
    dims_bricks: vec4<u32>,   // xyz = 48, 24, 48; w = detailed_brick_count
}

struct ProbeGridUniforms {
    origin_probes: vec4<i32>,     // xyz = origin in probe coords, w = enabled
    dims_and_dispatch: vec4<u32>, // xyz = 32, 24, 32; w = dispatch_count
    params: vec4<f32>,            // x = spacing (8.0), y = rays_per_probe, z = frame_idx, w = brickmap_valid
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
        || layer == 15u
        || (layer >= 61u && layer <= 68u)
        || (layer >= 78u && layer <= 82u);
}

fn is_ground_plant_layer(layer: u32) -> bool {
    return layer == 15u || (layer >= 78u && layer <= 81u);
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
    let is_alpha_cutout = (flags & 8u) != 0u;

    if is_alpha_cutout && tex_layer == 82u {
        // Nenúfar flotante (`LILYPAD`): sesgo +0.04m anti Z-fighting sobre el agua + flotación sutil
        let t = frame.camera_pos.w;
        let bob = sin(t * 1.4 + world_pos.x * 0.55 + world_pos.z * 0.45) * 0.010;
        world_pos.y += 0.04 + bob;
    } else if (flags & 1u) != 0u {
        let cam_dist = length(world_pos - frame.camera_pos.xyz);
        let dist_fade = 1.0 - smoothstep(65.0, 145.0, cam_dist);
        let t = frame.camera_pos.w;
        let phase1 = world_pos.x * 0.28 + world_pos.z * 0.20 + world_pos.y * 0.16 + t * 1.65;
        let phase2 = world_pos.x * 0.61 - world_pos.z * 0.48 + t * 2.75;
        // Para `foliage` interior (`!is_alpha_cutout`), fórmula bit-idéntica a `depth_prepass.wgsl`!
        let sway_scale = select(1.0, 1.55, is_alpha_cutout);
        let sway = (sin(phase1) * 0.026 + sin(phase2) * 0.012) * dist_fade * sway_scale;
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

// Traza 1 rayo de sombra solar jerárquico con caché de brick 8³ (48 × 24 × 48 = 192 m verticales).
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

// Sombra suave proyectada por la capa de nubes macro 16×16 (y ≈ 230 en mundos de 256 m).
fn eval_cloud_shadow(world_pos: vec3<f32>, sun: vec3<f32>) -> f32 {
    let cloud_y = frame.volumetric_params.w;
    if sun.y <= 0.06 || world_pos.y > cloud_y - 2.0 {
        return 1.0;
    }
    let t_cloud = (cloud_y - world_pos.y) / max(sun.y, 0.14);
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

fn sample_rtgi_probes(world_pos: vec3<f32>, n: vec3<f32>) -> RtgiSample {
    var out: RtgiSample;
    out.irradiance = vec3<f32>(0.0);
    out.sky_vis = 0.72;
    out.confidence = 0.0;

    if probe_grid.origin_probes.w == 0 || frame.render_flags.w < 0.5 {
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

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.08);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn eval_horizon_fog_hdr(dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);

    let horizon_day = vec3<f32>(0.42, 0.68, 0.96);
    let horizon_golden_cool = mix(vec3<f32>(0.32, 0.52, 0.84), vec3<f32>(0.44, 0.32, 0.66), is_evening * 0.62);
    let horizon_sunset_rose = vec3<f32>(1.18, 0.24, 0.44);
    let horizon_night = vec3<f32>(0.018, 0.032, 0.072);

    var fog = mix(horizon_night, horizon_day, day);
    fog = mix(fog, horizon_golden_cool, golden * 0.58);
    fog = mix(fog, horizon_sunset_rose, deep_sunset * 0.88);

    let dir_xz = normalize(vec2<f32>(dir.x, dir.z) + vec2<f32>(1e-5, 0.0));
    let sun_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let sun_hemi = smoothstep(-0.22, 0.86, dot(dir_xz, sun_xz));
    let warm_golden = mix(vec3<f32>(1.78, 0.86, 0.34), vec3<f32>(1.88, 0.68, 0.36), is_evening);
    fog = mix(fog, warm_golden, golden * sun_hemi * 0.84);
    fog = mix(fog, vec3<f32>(2.15, 0.62, 0.28), deep_sunset * sun_hemi * 0.78);

    let sun_cos = clamp(dot(dir, sun), -1.0, 1.0);
    let mie_scatter = hg_phase(sun_cos, 0.68) * 0.62 + hg_phase(sun_cos, 0.30) * 0.38;
    let sun_tint = mix(
        mix(vec3<f32>(1.08, 0.96, 0.84), vec3<f32>(1.62, 0.74, 0.32), golden),
        vec3<f32>(1.92, 0.52, 0.34),
        deep_sunset * 0.75
    );
    fog += sun_tint * mie_scatter * (0.22 + golden * 0.72 + deep_sunset * 0.62) * max(day, deep_sunset * 0.62);
    return fog;
}

// Niebla exponencial analítica de valle + perspectiva aérea soñadora hasta horizontes LOD4 de 2.2 km (Imágenes 1, 5, 7!)
fn apply_valley_mist_and_horizon(
    lit_in: vec3<f32>,
    world_pos: vec3<f32>,
    view_dir: vec3<f32>,
    dist: f32,
    sun: vec3<f32>,
    rtgi_enabled: bool,
    is_iso: bool,
) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.78);

    let fog_start = frame.fog_params.x;
    let fog_end = frame.fog_params.y;
    let fog_t = smoothstep(fog_start, fog_end, dist);
    // En Primera Persona: horizonte suave hasta 2.2 km (LOD4).
    // En Isométrico: eliminar el velo gris sobre la maqueta para conservar sombras esmeralda ricas y caliza nítida (Imagen 1!).
    let iso_edge_fog = smoothstep(fog_start * 1.15, fog_end * 1.30, dist) * 0.06;
    let fog_strength = select(pow(fog_t, 1.75) * 0.985, iso_edge_fog, is_iso);
    let underground = smoothstep(4.0, -24.0, frame.camera_pos.y);
    let deep_mantle = smoothstep(-145.0, -205.0, frame.camera_pos.y);
    let cavern_haze_col = mix(vec3<f32>(0.012, 0.020, 0.036), vec3<f32>(0.038, 0.014, 0.016), deep_mantle);
    let fog_color = mix(eval_horizon_fog_hdr(view_dir, sun), cavern_haze_col, underground);

    var final_hdr = lit_in;

    // Integral analítica de niebla de valle en superficie + bruma cavernosa bajo tierra (`y < 0`)
    if is_iso {
        // Profundidad atmosférica ultra-limpia solo en hondonadas lejanas del diorama isométrico (cero lavado gris en primer plano!)
        let sea_level = frame.volumetric_params.z;
        let iso_depth = smoothstep(320.0, 560.0, dist);
        let iso_low = exp(-max(world_pos.y - sea_level, 0.0) * 0.045);
        let iso_mist = iso_depth * (0.025 + 0.055 * iso_low);
        let iso_tint = mix(
            vec3<f32>(0.016, 0.028, 0.056),
            mix(vec3<f32>(0.16, 0.28, 0.48), vec3<f32>(0.24, 0.20, 0.42), max(golden, deep_sunset) * 0.65),
            light_energy
        );
        final_hdr = mix(final_hdr, iso_tint, clamp(iso_mist, 0.0, 0.09));
    } else if dist > 22.0 {
        if underground > 0.5 {
            let cave_fog = (1.0 - exp(-max(dist - 16.0, 0.0) * 0.0085)) * 0.62 * underground;
            final_hdr = mix(final_hdr, cavern_haze_col, clamp(cave_fog, 0.0, 0.68));
        } else {
            let sea_level = frame.volumetric_params.z;
            let h_ref = sea_level + 4.0;
            let k_falloff = 0.019;
            let y0 = max(frame.camera_pos.y - h_ref, -10.0);
            let y1 = max(world_pos.y - h_ref, -10.0);
            let dy = y1 - y0;
            let h_integral = select(
                (exp(-k_falloff * y0) - exp(-k_falloff * y1)) / (k_falloff * dy),
                exp(-k_falloff * y0),
                abs(dy) < 0.05
            );
            let valley_pool = clamp(h_integral, 0.0, 1.35);
            let low_floor_boost = exp(-max(world_pos.y - (sea_level + 8.0), 0.0) * 0.025) * 0.35;
            let base_density = mix(0.00145, 0.00215, max(golden, deep_sunset * 0.8))
                * (0.28 + 0.72 * valley_pool + low_floor_boost);
            let mist_cap = 0.56;
            var aerial_t = (1.0 - exp(-max(dist - 22.0, 0.0) * base_density)) * mist_cap;

            var air_open = 1.0;
            if rtgi_enabled {
                let p1 = frame.camera_pos.xyz + view_dir * min(dist * 0.35, 32.0);
                let p2 = frame.camera_pos.xyz + view_dir * min(dist * 0.72, 74.0);
                air_open = (sample_air_sky_visibility(p1) + sample_air_sky_visibility(p2)) * 0.5;
            }

            let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));
            let sun_cos = clamp(dot(view_dir, eff_sun), -1.0, 1.0);
            let mie_shaft = (hg_phase(sun_cos, 0.70) * 0.54 + hg_phase(sun_cos, 0.30) * 0.30) * light_energy;

            let cool_mist_day = vec3<f32>(0.34, 0.52, 0.80);
            let cool_mist_golden = mix(vec3<f32>(0.30, 0.46, 0.76), vec3<f32>(0.40, 0.32, 0.62), is_evening * 0.65);
            let mist_sunset = vec3<f32>(0.82, 0.24, 0.46);
            var valley_mist_col = mix(vec3<f32>(0.015, 0.026, 0.058), cool_mist_day, day);
            valley_mist_col = mix(valley_mist_col, cool_mist_golden, golden * 0.55);
            valley_mist_col = mix(valley_mist_col, mist_sunset, deep_sunset * 0.84);

            let golden_shaft_col = mix(
                mix(vec3<f32>(1.16, 0.98, 0.80), vec3<f32>(1.88, 0.90, 0.36), golden),
                vec3<f32>(2.04, 0.58, 0.38),
                deep_sunset * 0.78
            );
            let aerial_col = mix(
                valley_mist_col + golden_shaft_col * mie_shaft * (0.20 + golden * 0.72 + deep_sunset * 0.62),
                cavern_haze_col,
                underground
            );

            aerial_t *= air_open;
            final_hdr = mix(final_hdr, aerial_col, clamp(aerial_t, 0.0, mist_cap));
        }
    }

    return mix(final_hdr, fog_color, fog_strength);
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
        case 10u: { // GLOW_MUSHROOM_CYAN + branquias inferiores cian de hongos violeta gigantes (Imagen 7!)
            let is_spot = smoothstep(0.68, 0.92, emissive_mask);
            let form = mix(0.62 + 0.38 * shade_mod, 1.0, is_spot);
            let tint = mix(vec3<f32>(0.06, 1.68, 2.04), vec3<f32>(0.42, 2.60, 2.78), is_spot);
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
        case 71u: { // GLOW_MUSHROOM_MAGENTA -> sombrero aterciopelado violeta real oscuro (emisión muy sutil, cero blowout Bloom; branquias `-Y` son cian!)
            let is_spot = smoothstep(0.18, 0.32, emissive_mask);
            let form = mix(0.45 + 0.55 * shade_mod, 0.95, is_spot);
            let tint = mix(vec3<f32>(0.24, 0.08, 0.48), vec3<f32>(0.58, 0.44, 1.12), is_spot);
            return tint * emissive_mask * form * pulse;
        }
        case 73u: { // AMETHYST_CRYSTAL
            return vec3<f32>(1.42, 0.46, 2.48) * emissive_mask * pulse;
        }
        case 77u: { // LANTERN_WARM
            let flicker = 0.95 + 0.05 * sin(frame.camera_pos.w * 5.2 + world_pos.x * 1.9);
            return vec3<f32>(3.15, 1.78, 0.56) * emissive_mask * flicker;
        }
        default: {
            if (flags & 2u) != 0u {
                return albedo * 1.9 * max(emissive_mask, 0.55);
            }
            return vec3<f32>(0.0);
        }
    }
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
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

    let fog_start = frame.fog_params.x;
    let fog_end = frame.fog_params.y;
    let fog_t = smoothstep(fog_start, fog_end, dist);
    let fog_strength = select(pow(fog_t, 1.75) * 0.985, fog_t * 0.16, is_iso);

    let is_foliage = ((in.flags & 1u) != 0u) || is_foliage_layer(in.tex_layer);

    let bump_fade = (1.0 - smoothstep(14.0, 44.0, dist)) * select(1.0, 0.0, is_foliage);
    let dh_dx = dpdx(height_val);
    let dh_dy = dpdy(height_val);
    let dp_dx = dpdx(in.world_pos);
    let dp_dy = dpdy(in.world_pos);
    let raw_bump = dp_dx * dh_dx + dp_dy * dh_dy;
    let bump_len = length(raw_bump);
    let safe_bump = raw_bump * min(1.0, 0.75 / max(bump_len, 1e-4));
    let n = normalize(geom_n - safe_bump * (0.26 * bump_fade));

    // Regímenes atmosféricos: mañana dorada (07:30), hora dorada ámbar-rosa / sombras índigo (17:00), atardecer magenta-naranja (18:45!)
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.84);
    let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));

    let golden_sun_col = mix(vec3<f32>(3.65, 1.98, 0.78), vec3<f32>(3.92, 1.66, 0.86), is_evening);
    let surface_sun_mask = smoothstep(-28.0, 4.0, in.world_pos.y);
    var sun_color = mix(vec3<f32>(2.78, 2.52, 2.16), golden_sun_col, golden);
    sun_color = mix(sun_color, vec3<f32>(4.15, 1.38, 0.62), deep_sunset * 0.88) * light_energy * surface_sun_mask;

    let ndl_geom = dot(geom_n, eff_sun);
    let ndl = max(dot(n, eff_sun), 0.0);
    let terminator = smoothstep(0.0, 0.11, ndl_geom);
    var shadow = 1.0;
    var cloud_vis = 1.0;

    if ndl_geom > 0.005 && light_energy > 0.01 && surface_sun_mask > 0.005 {
        if frame.render_flags.z > 0.5 && fog_strength < 0.96 {
            cloud_vis = eval_cloud_shadow(in.world_pos, eff_sun);
        }
        if frame.render_flags.x > 0.5 && fog_strength < 0.95 {
            let base_steps = clamp(i32(frame.render_flags.y), 16, 384);
            let dist_scale = mix(1.0, 0.42, smoothstep(105.0, 260.0, dist));
            let max_steps = max(i32(f32(base_steps) * dist_scale), 24);
            // Alcance extendido para sombras diagonales largas de torres góticas de 150 m (Imagen 1!)
            let max_ray_dist = mix(245.0, 128.0, smoothstep(110.0, 260.0, dist));

            let slope_bias = mix(0.085, 0.032, clamp(ndl_geom, 0.0, 1.0));
            let dist_bias = clamp(dist * 0.00042, 0.0, 0.075);
            let ray_origin = in.world_pos + geom_n * (slope_bias + dist_bias) + eff_sun * 0.032;

            let hit_res = trace_sun_shadow(ray_origin, eff_sun, max_steps, max_ray_dist);
            if hit_res.x < 0.5 {
                shadow = smoothstep(12.0, 62.0, hit_res.y) * 0.12;
            }
        }
        shadow *= cloud_vis;
    } else {
        shadow = 0.0;
    }

    let h_vec = normalize(eff_sun + v_to_cam);
    let spec_pow = mix(128.0, 10.0, roughness * roughness);
    let spec_f0 = mix(0.04, 0.09, 1.0 - roughness);
    let ndh = max(dot(n, h_vec), 0.0);
    let spec = pow(ndh, spec_pow) * spec_f0 * (1.0 - roughness * 0.78) * shadow * ndl * terminator;

    // Sombras atmosféricas: azul frío de día -> índigo en 17:00 -> ciruela-violeta en 18:45 (Imagen 2!)
    let sky_hemi_golden = mix(vec3<f32>(0.22, 0.36, 0.70), vec3<f32>(0.22, 0.24, 0.64), is_evening);
    var sky_hemi_lit = mix(vec3<f32>(0.22, 0.38, 0.72), sky_hemi_golden, golden);
    sky_hemi_lit = mix(sky_hemi_lit, vec3<f32>(0.42, 0.13, 0.38), deep_sunset * 0.88);
    let sky_hemi = mix(vec3<f32>(0.018, 0.034, 0.076), sky_hemi_lit, light_energy);

    var ground_bounce_lit = mix(vec3<f32>(0.15, 0.14, 0.11), vec3<f32>(0.22, 0.14, 0.11), golden);
    ground_bounce_lit = mix(ground_bounce_lit, vec3<f32>(0.24, 0.09, 0.16), deep_sunset * 0.85);
    let ground_bounce = mix(vec3<f32>(0.010, 0.016, 0.030), ground_bounce_lit, light_energy);

    let hemi_t = geom_n.y * 0.5 + 0.5;
    let frag_mantle = smoothstep(-145.0, -205.0, in.world_pos.y);
    let cavern_amb = mix(vec3<f32>(0.014, 0.022, 0.040), vec3<f32>(0.036, 0.016, 0.014), frag_mantle);
    let fallback_ambient = mix(cavern_amb, mix(ground_bounce, sky_hemi, hemi_t) * 0.62, surface_sun_mask);

    var indirect = fallback_ambient;
    var canopy_sky_vis = 0.72 * surface_sun_mask;
    let rtgi_enabled = frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0;
    if rtgi_enabled {
        let rtgi = sample_rtgi_probes(in.world_pos, geom_n);
        let cool_sky_tint = sky_hemi * rtgi.sky_vis * surface_sun_mask * (0.10 + 0.08 * max(geom_n.y, 0.0));
        let rtgi_indirect = rtgi.irradiance * 0.76 + cool_sky_tint + vec3<f32>(0.003, 0.005, 0.010);
        indirect = mix(fallback_ambient, rtgi_indirect, rtgi.confidence);
        canopy_sky_vis = mix(0.72 * surface_sun_mask, rtgi.sky_vis, rtgi.confidence);
    } else {
        // Modo Low (0 RTGI, 0 DDA): hemisferio luminoso en superficie y bruma cavernosa legible bajo tierra
        let low_sky = mix(vec3<f32>(0.036, 0.052, 0.096), sky_hemi_lit * 1.22, light_energy);
        let low_ground = mix(vec3<f32>(0.026, 0.030, 0.044), ground_bounce_lit * 1.38, light_energy);
        let half_lambert = ndl_geom * 0.5 + 0.5;
        let warm_wrap = sun_color * (0.14 * half_lambert) * (0.55 + 0.45 * cloud_vis);
        let surface_low = mix(low_ground, low_sky, hemi_t) + warm_wrap;
        let cave_low = cavern_amb * (1.8 + 0.6 * hemi_t);
        indirect = mix(cave_low, surface_low, surface_sun_mask);
    }

    let dir_shade = 0.85 + 0.15 * abs(geom_n.y) + 0.05 * max(geom_n.x, 0.0);
    let combined_ao = in.ao * micro_ao;

    let direct_diffuse = albedo * sun_color * ndl * terminator * shadow * 1.14;
    let direct_spec = sun_color * spec * 1.20;

    var foliage_sss = vec3<f32>(0.0);
    if is_foliage && light_energy > 0.01 {
        let v_dot_sun = max(dot(view_dir, eff_sun), 0.0);
        let is_conifer = in.tex_layer == 63u || in.tex_layer == 64u;
        let conifer_scale = select(1.0, 0.40, is_conifer);
        let forward_glow = pow(v_dot_sun, 4.5) * 0.86 + pow(v_dot_sun, 1.8) * 0.26;
        let back_wrap = max(-ndl_geom, 0.0) * 0.36 + (1.0 - abs(ndl_geom)) * 0.14;
        let canopy_pass = max(shadow * 0.90, canopy_sky_vis * (0.28 + 0.50 * cloud_vis) * 0.80);
        let sss_tint = mix(
            albedo * vec3<f32>(1.24, 1.16, 0.68),
            albedo * vec3<f32>(1.52, 0.92, 0.42),
            max(golden, deep_sunset) * 0.65
        );
        foliage_sss = sss_tint * sun_color * (forward_glow * 0.42 + back_wrap * 0.22) * canopy_pass * conifer_scale;
    }

    var lit = (direct_diffuse + albedo * indirect * dir_shade + foliage_sss) * combined_ao + direct_spec;

    // Agua `Low` (sin copia de escena): tinte Beer-Lambert submarino solo en plataforma costera (nunca en cavernas secas y < 0!)
    let sea_level = frame.volumetric_params.z;
    let cam_surface = smoothstep(-8.0, 12.0, frame.camera_pos.y);
    if frame.fog_params.w < 0.5 && cam_surface > 0.01 && in.world_pos.y < sea_level && in.world_pos.y > sea_level - 26.0 {
        let sub_depth = clamp(sea_level - in.world_pos.y, 0.0, 22.0);
        let low_beer = exp(-sub_depth * vec3<f32>(0.38, 0.12, 0.06));
        let shallow_mask = smoothstep(sea_level - 22.0, sea_level - 0.5, in.world_pos.y) * cam_surface;
        let low_scatter = vec3<f32>(0.022, 0.19, 0.29) * (0.14 + 0.86 * light_energy);
        let tinted = lit * low_beer + low_scatter * (vec3<f32>(1.0) - low_beer) * 0.42;
        lit = mix(lit, tinted, shallow_mask);
    }

    lit += eval_emissive_hdr(
        in.tex_layer,
        emissive_mask,
        albedo,
        in.world_pos,
        in.flags,
        combined_ao * dir_shade,
    );

    let final_hdr = apply_valley_mist_and_horizon(
        lit,
        in.world_pos,
        view_dir,
        dist,
        sun,
        rtgi_enabled,
        is_iso,
    );
    return vec4<f32>(final_hdr, 1.0);
}

// Entry point dedicado para flora 3D cruzada (`TALL_GRASS`, margaritas, flores azules, helechos,
// lavanda, nenúfares, corales) y penachos plumosos exteriores de hojas (`LEAVES_*`):
// - Doble cara (`cull_mode: None`), recorte `alpha < 0.45`, UV con clamp anti-sangrado superior/inferior,
//   luz difusa envuelta + retroiluminación SSS cálida y sombra DDA moteada del dosel!
@fragment
fn fs_flora(in: VsOut) -> @location(0) vec4<f32> {
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    let tex_size = 16.0;
    let p = in.uv * tex_size;
    let fw = max(abs(duv_dx) + abs(duv_dy), vec2<f32>(1e-4)) * tex_size;
    let nearest_edge = floor(p + vec2<f32>(0.5));
    let p_aa = nearest_edge + clamp((p - nearest_edge) / min(fw, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
    // Clamping estricto dentro de `[0.5/16, 15.5/16]` para que la raíz (`v=1`) jamás sangre sobre la punta transparente (`v=0`)!
    let sample_uv = clamp(p_aa / tex_size, vec2<f32>(0.5 / tex_size), vec2<f32>(1.0 - 0.5 / tex_size));

    let albedo_rgba = textureSampleGrad(voxel_albedo, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    if albedo_rgba.a < 0.45 {
        discard;
    }

    let albedo = albedo_rgba.rgb;
    let pbr = textureSampleGrad(voxel_pbr, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    let micro_ao = mix(0.70, 1.0, pbr.g);

    let sun = normalize(frame.sun_dir.xyz);
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.84);
    let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));

    let golden_sun_col = mix(vec3<f32>(3.65, 1.98, 0.78), vec3<f32>(3.92, 1.66, 0.86), is_evening);
    let surface_sun_mask = smoothstep(-28.0, 4.0, in.world_pos.y);
    var sun_color = mix(vec3<f32>(2.78, 2.52, 2.16), golden_sun_col, golden);
    sun_color = mix(sun_color, vec3<f32>(4.15, 1.38, 0.62), deep_sunset * 0.88) * light_energy * surface_sun_mask;

    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let is_iso = frame.sun_dir.w > 0.5;
    let up_n = vec3<f32>(0.0, 1.0, 0.0);

    // Sombra DDA solar rápida sobre la flora cercana para recibir luz moteada bajo los árboles (Imagen 6!)
    var shadow = 1.0;
    var cloud_vis = 1.0;
    if light_energy > 0.01 && surface_sun_mask > 0.005 {
        if frame.render_flags.z > 0.5 {
            cloud_vis = eval_cloud_shadow(in.world_pos, eff_sun);
        }
        if frame.render_flags.x > 0.5 && dist < 115.0 {
            let max_steps = min(clamp(i32(frame.render_flags.y), 24, 96), 72);
            let ray_origin = in.world_pos + vec3<f32>(0.0, 0.18, 0.0) + eff_sun * 0.08;
            let hit_res = trace_sun_shadow(ray_origin, eff_sun, max_steps, 120.0);
            if hit_res.x < 0.5 {
                shadow = smoothstep(8.0, 44.0, hit_res.y) * 0.16;
            }
        }
        shadow *= cloud_vis;
    } else {
        shadow = 0.0;
    }

    // Luz indirecta (RTGI Probes en High+, hemisferio cálido en Low)
    let sky_hemi_golden = mix(vec3<f32>(0.22, 0.36, 0.70), vec3<f32>(0.22, 0.24, 0.64), is_evening);
    var sky_hemi_lit = mix(vec3<f32>(0.22, 0.38, 0.72), sky_hemi_golden, golden);
    sky_hemi_lit = mix(sky_hemi_lit, vec3<f32>(0.42, 0.13, 0.38), deep_sunset * 0.88);
    let sky_hemi = mix(vec3<f32>(0.018, 0.034, 0.076), sky_hemi_lit, light_energy);

    var ground_bounce_lit = mix(vec3<f32>(0.15, 0.14, 0.11), vec3<f32>(0.22, 0.14, 0.11), golden);
    ground_bounce_lit = mix(ground_bounce_lit, vec3<f32>(0.24, 0.09, 0.16), deep_sunset * 0.85);
    let ground_bounce = mix(vec3<f32>(0.010, 0.016, 0.030), ground_bounce_lit, light_energy);

    let fallback_ambient = mix(ground_bounce, sky_hemi, 0.75) * 0.66;
    var indirect = fallback_ambient;
    var canopy_sky_vis = 0.75;
    let rtgi_enabled = frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0;
    if rtgi_enabled {
        let rtgi = sample_rtgi_probes(in.world_pos + vec3<f32>(0.0, 0.25, 0.0), up_n);
        let cool_sky_tint = sky_hemi * rtgi.sky_vis * 0.18;
        let rtgi_indirect = rtgi.irradiance * 0.80 + cool_sky_tint + vec3<f32>(0.004, 0.006, 0.012);
        indirect = mix(fallback_ambient, rtgi_indirect, rtgi.confidence);
        canopy_sky_vis = mix(0.75, rtgi.sky_vis, rtgi.confidence);
    } else {
        let low_sky = mix(vec3<f32>(0.038, 0.054, 0.098), sky_hemi_lit * 1.24, light_energy);
        let low_ground = mix(vec3<f32>(0.028, 0.032, 0.046), ground_bounce_lit * 1.38, light_energy);
        let warm_wrap = sun_color * 0.13 * (0.55 + 0.45 * cloud_vis);
        indirect = mix(low_ground, low_sky, 0.74) + warm_wrap;
    }

    // Sombreado orgánico bilateral para hojas finas y briznas (sin costuras oscuras en X)
    let ndl_up = clamp(dot(up_n, eff_sun) * 0.72 + 0.28, 0.0, 1.0);
    let direct_diffuse = albedo * sun_color * ndl_up * shadow * 1.06;

    // Retroiluminación solar cálida (SSS) para que puntas de pasto, margaritas y hojas plumosas resplandezcan al sol!
    let v_dot_sun = max(dot(view_dir, eff_sun), 0.0);
    let forward_glow = pow(v_dot_sun, 4.0) * 0.92 + pow(v_dot_sun, 1.6) * 0.30;
    let canopy_pass = max(shadow * 0.94, canopy_sky_vis * (0.28 + 0.46 * cloud_vis) * 0.72);
    let sss_tint = mix(
        albedo * vec3<f32>(1.28, 1.20, 0.74),
        albedo * vec3<f32>(1.56, 0.94, 0.46),
        max(golden, deep_sunset) * 0.65
    );
    let is_conifer = in.tex_layer == 63u || in.tex_layer == 64u;
    let sss_scale = select(1.0, 0.45, is_conifer);
    let flora_sss = sss_tint * sun_color * (forward_glow * 0.46 + 0.14) * canopy_pass * sss_scale * light_energy;

    // Gradiente sutil raíz->punta en plantas de suelo (`v = 1` raíz ligeramente más sombreada, `v = 0` punta luminosa)
    let is_plant = is_ground_plant_layer(in.tex_layer);
    let root_grad = select(1.0, mix(1.04, 0.74, clamp(in.uv.y, 0.0, 1.0)), is_plant);
    let combined_ao = in.ao * micro_ao * root_grad;

    var lit = (direct_diffuse + albedo * indirect + flora_sss) * combined_ao;

    // Corales sumergidos bajo `SEA_LEVEL` en modo `WaterQuality::Low` (sin afectar cavernas subterráneas)
    let sea_level = frame.volumetric_params.z;
    let cam_surface = smoothstep(-8.0, 12.0, frame.camera_pos.y);
    if frame.fog_params.w < 0.5 && cam_surface > 0.01 && in.world_pos.y < sea_level && in.world_pos.y > sea_level - 26.0 {
        let sub_depth = clamp(sea_level - in.world_pos.y, 0.0, 22.0);
        let low_beer = exp(-sub_depth * vec3<f32>(0.38, 0.12, 0.06));
        let shallow_mask = smoothstep(sea_level - 22.0, sea_level - 0.5, in.world_pos.y) * cam_surface;
        let low_scatter = vec3<f32>(0.022, 0.19, 0.29) * (0.14 + 0.86 * light_energy);
        let tinted = lit * low_beer + low_scatter * (vec3<f32>(1.0) - low_beer) * 0.42;
        lit = mix(lit, tinted, shallow_mask);
    }

    let final_hdr = apply_valley_mist_and_horizon(
        lit,
        in.world_pos,
        view_dir,
        dist,
        sun,
        rtgi_enabled,
        is_iso,
    );
    return vec4<f32>(final_hdr, 1.0);
}
