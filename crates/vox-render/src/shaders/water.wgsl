// Shader de agua de Vox v3 en HDR lineal (Reversed-Z):
// - `fs_main` (Medium / High): refracción Beer-Lambert cristalina turquesa en bajos costeros,
//   **estelas blancas de viento oceánico** (Imágenes 4 & 5), **sombras DDA de acantilados y arcos marinos**
//   sobre la superficie del agua (Imágenes 4 & 6), reflejos cristalinos de arroyo y bruma exponencial.
// - `fs_low` (Low — coste cero de copias/resolve/DDA): agua cristalina estilizada directa en pasada principal HDR!

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,        // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,           // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,        // x = fog_start, y = fog_end, z = aspect, w = water_quality (0/1/2)
    render_flags: vec4<f32>,      // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
    volumetric_params: vec4<f32>, // x = vol_strength, y = vol_steps, z = sea_level, w = cloud_height
}

struct ChunkUniform {
    origin: vec4<f32>,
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
@group(1) @binding(0) var<uniform> chunk: ChunkUniform;
@group(2) @binding(0) var scene_color_tex: texture_2d<f32>;
@group(2) @binding(1) var scene_depth_tex: texture_depth_2d;
@group(2) @binding(2) var linear_sampler: sampler;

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
    @location(2) @interpolate(flat) tex_layer: u32,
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
    let tex_layer = v.packed_tex & 0xFFFFu;

    let wp = chunk.origin.xyz + vec3<f32>(lx, ly, lz);

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.normal = decode_normal(face_dir);
    out.tex_layer = tex_layer;
    return out;
}

fn reconstruct_world_from_depth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let clip = vec4<f32>(ndc, depth, 1.0);
    let world = frame.inv_view_proj * clip;
    let safe_w = select(world.w, 1e-6, abs(world.w) < 1e-6);
    return world.xyz / safe_w;
}

fn eval_sky_reflection(refl_dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);

    let zenith_day = vec3<f32>(0.036, 0.21, 0.80);
    let zenith_golden = mix(vec3<f32>(0.034, 0.19, 0.72), vec3<f32>(0.085, 0.11, 0.48), is_evening * 0.65);
    var zenith = mix(mix(vec3<f32>(0.006, 0.013, 0.040), zenith_day, day), zenith_golden, golden * 0.58);
    zenith = mix(zenith, vec3<f32>(0.44, 0.095, 0.32), deep_sunset * 0.82);

    let horizon_day = vec3<f32>(0.42, 0.68, 0.96);
    let horizon_golden_cool = mix(vec3<f32>(0.32, 0.52, 0.84), vec3<f32>(0.44, 0.32, 0.66), is_evening * 0.62);
    var horizon = mix(mix(vec3<f32>(0.018, 0.032, 0.072), horizon_day, day), horizon_golden_cool, golden * 0.58);
    horizon = mix(horizon, vec3<f32>(1.18, 0.24, 0.44), deep_sunset * 0.86);

    let dir_xz = normalize(vec2<f32>(refl_dir.x, refl_dir.z) + vec2<f32>(1e-5, 0.0));
    let sun_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let sun_hemi = smoothstep(-0.22, 0.86, dot(dir_xz, sun_xz));
    let warm_golden = mix(vec3<f32>(1.78, 0.86, 0.34), vec3<f32>(1.88, 0.68, 0.36), is_evening);
    horizon = mix(horizon, warm_golden, golden * sun_hemi * 0.84);
    horizon = mix(horizon, vec3<f32>(2.12, 0.62, 0.28), deep_sunset * sun_hemi * 0.76);

    let up = clamp(refl_dir.y, 0.0, 1.0);
    var col = mix(horizon, zenith, pow(up, 0.48));
    let sun_cos = max(dot(refl_dir, sun), 0.0);
    let sun_tint = mix(
        mix(vec3<f32>(1.08, 0.96, 0.84), vec3<f32>(1.60, 0.74, 0.32), golden),
        vec3<f32>(1.90, 0.52, 0.34),
        deep_sunset * 0.74
    );
    col += sun_tint * pow(sun_cos, 10.0) * (0.24 + golden * 0.68 + deep_sunset * 0.58) * max(day, deep_sunset * 0.65);
    return col;
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32));
    return fract(d * (q.x + q.y));
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn water_wave_height(p: vec2<f32>, t: f32, hi_detail: bool) -> f32 {
    let rot1 = mat2x2<f32>(vec2<f32>(0.80, 0.60), vec2<f32>(-0.60, 0.80));
    let rot2 = mat2x2<f32>(vec2<f32>(0.54, -0.84), vec2<f32>(0.84, 0.54));

    let p1 = rot1 * (p * 0.32) + vec2<f32>(t * 0.38, -t * 0.24);
    let p2 = rot2 * (p * 0.68) + vec2<f32>(-t * 0.48, t * 0.34);
    var h = value_noise_2d(p1) * 0.56 + value_noise_2d(p2) * 0.30;
    if hi_detail {
        let p3 = p * 1.42 + vec2<f32>(t * 0.72, t * 0.56);
        h += value_noise_2d(p3) * 0.14;
    }
    return h;
}

// Estelas blancas orgánicas de viento sobre mar abierto y estanques elevados (Imágenes 4 & 5!)
fn eval_ocean_wind_streaks(xz: vec2<f32>, t: f32) -> f32 {
    let rot_wind = mat2x2<f32>(vec2<f32>(0.866, 0.50), vec2<f32>(-0.50, 0.866));
    let w = rot_wind * xz;
    // Deformación orgánica suave para evitar líneas rectas sintéticas
    let warp_n = value_noise_2d(w * 0.095 + vec2<f32>(t * 0.08, -t * 0.05));
    let warp_b = value_noise_2d(w * 0.21 - vec2<f32>(t * 0.12, t * 0.09));
    // Estirar a lo largo de la brisa: crestas estrechas alargadas (~3-7 m de largo)
    let st = vec2<f32>(w.x * 0.115 + t * 0.16, w.y * 0.68 + (warp_n - 0.5) * 2.4);
    let n1 = value_noise_2d(st);
    let n2 = value_noise_2d(st * 2.05 + vec2<f32>(4.1, -2.7) + (warp_b - 0.5) * 1.1);
    let ridge = 1.0 - abs(n1 - 0.5) * 2.0;
    let fine_ridge = 1.0 - abs(n2 - 0.5) * 2.0;
    let streak_line = smoothstep(0.84, 0.965, ridge * (0.72 + 0.28 * fine_ridge));

    // Parches macro para que las estelas aparezcan en ráfagas dispersas naturales sobre el oleaje
    let patch_mask = smoothstep(0.38, 0.74, value_noise_2d(xz * 0.052 + vec2<f32>(t * 0.035, 0.0)));
    let wave_grain = smoothstep(0.68, 0.92, ridge) * 0.14;
    return clamp(streak_line * (0.45 + 0.55 * patch_mask) * 0.82 + wave_grain * patch_mask, 0.0, 0.86);
}

// Rayo solar DDA ultraligero sobre el agua para contrastar sombras de acantilados, arcos marinos y bosques!
fn trace_water_sun_shadow(ro_world: vec3<f32>, sun: vec3<f32>, max_steps: i32, max_ray_dist: f32) -> f32 {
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
                return smoothstep(14.0, 62.0, t) * 0.18;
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
            return smoothstep(14.0, 62.0, t) * 0.18;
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

// Entry point ultraligero para `WaterQuality::Low` (cero `depth_resolve`, cero copias, cero DDA).
@fragment
fn fs_low(in: VsOut) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.72);
    let is_swamp = in.tex_layer == 69u;

    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.001);
    let ripple_fade = 1.0 - smoothstep(28.0, 140.0, dist);

    let geom_n = normalize(in.normal);
    var n = geom_n;
    if abs(geom_n.y) > 0.5 {
        let p = in.world_pos.xz * 0.36;
        let w1 = sin(p.x * 2.1 + p.y * 1.3 + t * 1.8) * 0.5;
        let w2 = cos(p.x * 1.5 - p.y * 2.4 - t * 1.5) * 0.5;
        let amp = 0.065 * ripple_fade;
        n = normalize(vec3<f32>(w1 * amp, 1.0, w2 * amp));
    }

    let body_col = select(
        vec3<f32>(0.028, 0.25, 0.38),
        vec3<f32>(0.052, 0.118, 0.068),
        is_swamp
    ) * (0.14 + 0.86 * light_energy);

    let ndv = max(dot(n, v), 0.0);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 4.0);
    let refl_dir = reflect(-v, n);
    let underground = smoothstep(4.0, -24.0, frame.camera_pos.y);
    let cavern_col = mix(vec3<f32>(0.012, 0.020, 0.036), vec3<f32>(0.038, 0.014, 0.016), smoothstep(-145.0, -205.0, frame.camera_pos.y));
    let sky_refl = mix(
        eval_sky_reflection(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.03), refl_dir.z), sun),
        cavern_col * 1.4,
        underground
    );

    let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));
    let h = normalize(eff_sun + v);
    let spec = pow(max(dot(n, h), 0.0), 150.0) * 3.0 * light_energy * (1.0 - underground);
    let sun_tint = mix(
        mix(vec3<f32>(1.06, 0.96, 0.86), vec3<f32>(1.52, 0.74, 0.32), golden),
        vec3<f32>(1.88, 0.54, 0.34),
        deep_sunset * 0.75
    );

    let is_top = abs(geom_n.y) > 0.5;
    var color = mix(body_col, sky_refl, clamp(fresnel * 0.76, 0.12, 0.84)) + sun_tint * spec;

    // Estelas ligeras de viento sobre mar abierto en modo Low (coste mínimo, sin copias!)
    if is_top && !is_swamp && underground < 0.5 {
        let streak_fade = (1.0 - smoothstep(140.0, 320.0, dist)) * (1.0 - underground);
        let streak = eval_ocean_wind_streaks(in.world_pos.xz, t) * streak_fade * 0.42;
        let streak_col = mix(vec3<f32>(0.92, 0.98, 1.04), vec3<f32>(1.24, 0.82, 0.66), max(golden, deep_sunset) * 0.5)
            * (0.16 + 0.84 * light_energy);
        color = mix(color, streak_col, streak);
    }

    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let fog_strength = select(fog_t * fog_t * 0.985, fog_t * 0.14, frame.sun_dir.w > 0.5);
    let fog_color = mix(eval_sky_reflection(normalize(-to_cam), sun), cavern_col, underground);
    color = mix(color, fog_color, fog_strength);

    let base_alpha = select(select(0.58, 0.62, !is_top), 0.74, is_swamp);
    let alpha = clamp(mix(base_alpha, 0.88, fresnel * 0.82 + fog_strength * 0.45), 0.56, 0.90);
    return vec4<f32>(color, alpha);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.78);
    let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));

    let quality = frame.fog_params.w; // 0 = Low, 1 = Medium, 2 = High
    let is_swamp = in.tex_layer == 69u;

    let tex_dims = vec2<f32>(textureDimensions(scene_color_tex));
    let screen_uv = in.clip_pos.xy / tex_dims;
    let pixel = vec2<i32>(clamp(in.clip_pos.xy, vec2<f32>(0.0), tex_dims - vec2<f32>(1.0)));

    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.001);
    let ripple_fade = 1.0 - smoothstep(38.0, 220.0, dist);
    let hi_detail = quality >= 1.5;

    let geom_n = normalize(in.normal);
    let is_top = abs(geom_n.y) > 0.5;
    var n = geom_n;
    var wave_h = 0.5;
    if is_top {
        let p = in.world_pos.xz;
        let eps = 0.22;
        wave_h = water_wave_height(p, t, hi_detail);
        let hx = water_wave_height(p + vec2<f32>(eps, 0.0), t, hi_detail);
        let hz = water_wave_height(p + vec2<f32>(0.0, eps), t, hi_detail);
        let grad_x = (hx - wave_h) / eps;
        let grad_z = (hz - wave_h) / eps;
        let amp = select(0.062, 0.088, hi_detail) * ripple_fade;
        n = normalize(vec3<f32>(-grad_x * amp, 1.0, -grad_z * amp));
    } else {
        let flow = (value_noise_2d(vec2<f32>(in.world_pos.x + in.world_pos.z, in.world_pos.y * 0.9 + t * 2.2)) - 0.5) * 0.10 * ripple_fade;
        n = normalize(geom_n + vec3<f32>(flow, 0.06, flow));
    }

    let scene_d = textureLoad(scene_depth_tex, pixel, 0);
    var water_thickness = 14.0;
    var vertical_depth = 8.0;
    var bg_world = in.world_pos - vec3<f32>(0.0, 8.0, 0.0);
    if scene_d > 1e-5 {
        bg_world = reconstruct_world_from_depth(screen_uv, scene_d);
        water_thickness = max(length(bg_world - in.world_pos), 0.0);
        vertical_depth = max(in.world_pos.y - bg_world.y, 0.0);
    }

    // Sombra DDA solar sobre el agua: contrasta arcos marinos, acantilados y arroyos boscosos (Imágenes 4 & 6!)
    let surface_water_mask = smoothstep(-28.0, 4.0, in.world_pos.y);
    var water_sun_vis = surface_water_mask;
    if hi_detail && frame.render_flags.x > 0.5 && light_energy > 0.02 && surface_water_mask > 0.005 && dist < 240.0 {
        let ro_w = in.world_pos + vec3<f32>(0.0, 0.14, 0.0) + eff_sun * 0.05;
        water_sun_vis = trace_water_sun_shadow(ro_w, eff_sun, 52, 160.0) * surface_water_mask;
    }

    var refr_uv = screen_uv;
    if quality >= 0.5 {
        let refr_strength = clamp(water_thickness * 0.008, 0.0, 0.014) * ripple_fade;
        let cand_uv = clamp(screen_uv + n.xz * refr_strength, vec2<f32>(0.002), vec2<f32>(0.998));
        let cand_px = vec2<i32>(cand_uv * tex_dims);
        let cand_d = textureLoad(scene_depth_tex, cand_px, 0);
        if cand_d <= in.clip_pos.z + 0.0005 {
            refr_uv = cand_uv;
        }
    }
    var underwater_scene = textureSampleLevel(scene_color_tex, linear_sampler, refr_uv, 0.0).rgb;

    // Cáusticas solares nítidas solo donde entra el sol directo en bajos cristalinos
    if quality >= 0.5 && !is_swamp && light_energy > 0.1 && water_thickness < 6.4 && water_sun_vis > 0.15 {
        let c1 = value_noise_2d(bg_world.xz * 0.85 + vec2<f32>(t * 0.45, -t * 0.35));
        let c2 = value_noise_2d(bg_world.xz * 1.35 + vec2<f32>(-t * 0.38, t * 0.52));
        let caustic_ridge = 1.0 - abs(c1 - c2) * 3.4;
        let caustic = pow(clamp(caustic_ridge, 0.0, 1.0), 3.0) * exp(-water_thickness * 0.40) * light_energy * ripple_fade * water_sun_vis;
        let sun_caustic_tint = mix(vec3<f32>(0.88, 1.0, 0.96), vec3<f32>(1.20, 0.82, 0.52), max(golden, deep_sunset));
        underwater_scene += underwater_scene * sun_caustic_tint * caustic * 0.58;
    }

    // Absorción Beer-Lambert: bajos turquesa cristalino (Imágenes 4 & 7) -> océano azul pizarra profundo!
    let extinction = select(vec3<f32>(0.36, 0.115, 0.068), vec3<f32>(0.68, 0.36, 0.52), is_swamp);
    let transmittance = exp(-water_thickness * extinction);

    let shadow_body_mod = mix(0.36, 1.0, water_sun_vis);
    let deep_scatter = select(
        vec3<f32>(0.020, 0.115, 0.255),
        vec3<f32>(0.036, 0.086, 0.056),
        is_swamp
    ) * (0.12 + 0.88 * light_energy) * shadow_body_mod;
    let shallow_scatter = select(
        vec3<f32>(0.044, 0.44, 0.48),
        vec3<f32>(0.075, 0.155, 0.086),
        is_swamp
    ) * (0.12 + 0.88 * light_energy) * mix(0.45, 1.0, water_sun_vis);
    let body_scatter = mix(shallow_scatter, deep_scatter, clamp(water_thickness / 8.8, 0.0, 1.0));

    let refracted = underwater_scene * transmittance + body_scatter * (vec3<f32>(1.0) - transmittance);

    // Reflejo cristalino Schlick Fresnel (arroyos reflejan cielo; lagos subterráneos reflejan bruma cavernosa!)
    let underground = smoothstep(4.0, -24.0, frame.camera_pos.y);
    let cavern_col = mix(vec3<f32>(0.012, 0.020, 0.036), vec3<f32>(0.038, 0.014, 0.016), smoothstep(-145.0, -205.0, frame.camera_pos.y));
    let ndv = max(dot(n, v), 0.0);
    let fresnel = 0.035 + 0.965 * pow(1.0 - ndv, 4.4);
    let refl_dir = reflect(-v, n);
    let sky_refl = mix(
        eval_sky_reflection(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z), sun) * mix(0.42, 1.0, water_sun_vis),
        cavern_col * 1.4,
        underground
    );

    let h = normalize(eff_sun + v);
    let spec_pow = select(160.0, 260.0, hi_detail);
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * 4.4 * light_energy * water_sun_vis * (1.0 - underground);
    let sun_tint = mix(
        mix(vec3<f32>(1.06, 0.96, 0.86), vec3<f32>(1.52, 0.70, 0.30), golden),
        vec3<f32>(1.90, 0.52, 0.34),
        deep_sunset * 0.78
    );

    // Textura fina de oleaje azul profundo en mar abierto
    let wave_crevice = (wave_h - 0.5) * 0.10 * smoothstep(1.2, 5.0, vertical_depth) * ripple_fade;
    var color = mix(refracted * (1.0 + wave_crevice), sky_refl, clamp(fresnel * 0.84, 0.08, 0.88)) + sun_tint * spec;

    // Estelas blancas soleadas de viento en océano abierto y estanques altos (Imágenes 4 & 5!)
    if is_top && !is_swamp && underground < 0.5 {
        let open_water_mask = smoothstep(0.95, 2.6, vertical_depth) * (1.0 - underground);
        let streak_dist_fade = 1.0 - smoothstep(180.0, 540.0, dist);
        let wind_streak = eval_ocean_wind_streaks(in.world_pos.xz, t) * open_water_mask * streak_dist_fade;
        let streak_lit = mix(0.32, 1.0, water_sun_vis);
        let streak_col = mix(
            vec3<f32>(1.04, 1.12, 1.20),
            mix(vec3<f32>(1.38, 0.98, 0.74), vec3<f32>(1.42, 0.68, 0.66), deep_sunset),
            max(golden, deep_sunset) * 0.55
        ) * (0.14 + 0.86 * light_energy) * streak_lit;
        color = mix(color, streak_col, wind_streak * 0.72);
    }

    // Espuma costera encajada en arrecifes, acantilados y orillas de estanques
    if quality >= 0.5 && !is_swamp {
        let eff_depth = min(water_thickness, vertical_depth + 0.28);
        let shore_outer = 1.0 - smoothstep(0.06, 1.15, eff_depth);
        let shore_rim = 1.0 - smoothstep(0.0, 0.30, eff_depth);
        let foam_noise = value_noise_2d(in.world_pos.xz * 1.45 + vec2<f32>(t * 0.32, -t * 0.24));
        let lapping = sin(eff_depth * 7.5 - t * 2.4 + foam_noise * 3.5) * 0.5 + 0.5;
        let lacy_foam = shore_outer * smoothstep(0.42, 0.78, foam_noise * 0.65 + lapping * 0.35 + shore_outer * 0.32);
        let foam_mask = clamp(max(shore_rim * (0.64 + 0.36 * foam_noise), lacy_foam * 0.82), 0.0, 0.90);
        let foam_col = mix(
            vec3<f32>(1.04, 1.10, 1.16),
            mix(vec3<f32>(1.30, 0.92, 0.70), vec3<f32>(1.40, 0.66, 0.64), deep_sunset),
            max(golden, deep_sunset) * 0.55
        ) * (0.14 + 0.86 * light_energy) * mix(0.45, 1.0, water_sun_vis) * mix(1.0, 0.22, underground);
        color = mix(color, foam_col, foam_mask);
    }

    // Bruma de horizonte y perspectiva aérea sincronizadas con `voxel.wgsl` y `sky.wgsl`
    let is_iso = frame.sun_dir.w > 0.5;
    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let iso_edge_fog = smoothstep(frame.fog_params.x * 1.15, frame.fog_params.y * 1.30, dist) * 0.06;
    let fog_strength = select(pow(fog_t, 1.75) * 0.985, iso_edge_fog, is_iso);
    let fog_color = mix(eval_sky_reflection(normalize(-to_cam), sun), cavern_col, underground);
    color = mix(color, fog_color, fog_strength);

    let edge_alpha = smoothstep(0.0, 0.12, water_thickness);
    return vec4<f32>(color, clamp(edge_alpha, 0.12, 1.0));
}
