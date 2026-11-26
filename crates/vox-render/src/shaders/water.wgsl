// Shader de agua de Vox v2.1 en HDR lineal (Reversed-Z):
// - `fs_main` (Medium / High): refracción Beer-Lambert consciente de profundidad (`scene_color_tex` + `scene_depth_tex`),
//   cáusticas solares, espuma costera y reflejos Schlick Fresnel sincronizados con `sky.wgsl`.
// - `fs_low` (Low — coste cero de copias/resolve): agua cristalina estilizada directa en la pasada principal HDR
//   sin `depth_resolve` ni `copy_texture_to_texture` para máxima velocidad en laptops/GPUs integradas!

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = water_quality (0/1/2)
    render_flags: vec4<f32>,
}

struct ChunkUniform {
    origin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<uniform> chunk: ChunkUniform;
@group(2) @binding(0) var scene_color_tex: texture_2d<f32>;
@group(2) @binding(1) var scene_depth_tex: texture_depth_2d;
@group(2) @binding(2) var linear_sampler: sampler;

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
    let sun_elev = clamp(sun.y, -0.35, 1.0);
    let day = smoothstep(-0.10, 0.26, sun_elev);
    let golden = exp(-abs(sun_elev - 0.14) * 5.2);

    let zenith = mix(
        mix(vec3<f32>(0.006, 0.013, 0.040), vec3<f32>(0.034, 0.22, 0.84), day),
        vec3<f32>(0.032, 0.20, 0.76),
        golden * 0.58
    );
    var horizon = mix(
        mix(vec3<f32>(0.018, 0.032, 0.072), vec3<f32>(0.38, 0.72, 1.02), day),
        vec3<f32>(0.28, 0.54, 0.90),
        golden * 0.56
    );
    let dir_xz = normalize(vec2<f32>(refl_dir.x, refl_dir.z) + vec2<f32>(1e-5, 0.0));
    let sun_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let sun_hemi = smoothstep(-0.22, 0.86, dot(dir_xz, sun_xz));
    horizon = mix(horizon, vec3<f32>(1.84, 0.84, 0.28), golden * sun_hemi * 0.86);

    let up = clamp(refl_dir.y, 0.0, 1.0);
    var col = mix(horizon, zenith, pow(up, 0.50));
    let sun_cos = max(dot(refl_dir, sun), 0.0);
    let sun_tint = mix(vec3<f32>(1.08, 0.96, 0.82), vec3<f32>(1.56, 0.76, 0.26), golden);
    col += sun_tint * pow(sun_cos, 10.0) * (0.26 + golden * 0.72) * day;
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

    let p1 = rot1 * (p * 0.34) + vec2<f32>(t * 0.42, -t * 0.28);
    let p2 = rot2 * (p * 0.72) + vec2<f32>(-t * 0.55, t * 0.38);
    var h = value_noise_2d(p1) * 0.56 + value_noise_2d(p2) * 0.30;
    if hi_detail {
        let p3 = p * 1.45 + vec2<f32>(t * 0.78, t * 0.62);
        h += value_noise_2d(p3) * 0.14;
    }
    return h;
}

// Entry point ultraligero para `WaterQuality::Low` (cero `depth_resolve`, cero copias de render target).
@fragment
fn fs_low(in: VsOut) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let day = smoothstep(-0.08, 0.26, sun.y);
    let golden = exp(-abs(sun.y - 0.14) * 5.0);
    let is_swamp = in.tex_layer == 69u;

    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.001);
    let ripple_fade = 1.0 - smoothstep(28.0, 120.0, dist);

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
        vec3<f32>(0.036, 0.34, 0.44),
        vec3<f32>(0.060, 0.135, 0.078),
        is_swamp
    ) * (0.14 + 0.86 * day);

    let ndv = max(dot(n, v), 0.0);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 4.0);
    let refl_dir = reflect(-v, n);
    let sky_refl = eval_sky_reflection(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.03), refl_dir.z), sun);

    let h = normalize(sun + v);
    let spec = pow(max(dot(n, h), 0.0), 150.0) * 3.2 * day;
    let sun_tint = mix(vec3<f32>(1.06, 0.96, 0.86), vec3<f32>(1.52, 0.76, 0.28), golden);

    let is_top = abs(geom_n.y) > 0.5;
    var color = mix(body_col, sky_refl, clamp(fresnel * 0.78, 0.10, 0.84)) + sun_tint * spec;

    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let fog_strength = select(fog_t * fog_t * 0.985, fog_t * 0.16, frame.sun_dir.w > 0.5);
    let fog_color = eval_sky_reflection(normalize(-to_cam), sun);
    color = mix(color, fog_color, fog_strength);

    // Transparencia Fresnel limpia (~0.58..0.88): combina con el tinte Beer-Lambert submarino de `voxel.wgsl`
    // para ofrecer agua turquesa cristalina sin cuadros blancos ni paredes opacas, con 0 pasadas extra!
    let base_alpha = select(select(0.58, 0.62, !is_top), 0.74, is_swamp);
    let alpha = clamp(mix(base_alpha, 0.88, fresnel * 0.82 + fog_strength * 0.45), 0.56, 0.90);
    return vec4<f32>(color, alpha);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let day = smoothstep(-0.08, 0.26, sun.y);
    let golden = exp(-abs(sun.y - 0.14) * 5.0);
    let quality = frame.fog_params.w; // 0 = Low, 1 = Medium, 2 = High
    let is_swamp = in.tex_layer == 69u; // tile::SWAMP_WATER

    let tex_dims = vec2<f32>(textureDimensions(scene_color_tex));
    let screen_uv = in.clip_pos.xy / tex_dims;
    let pixel = vec2<i32>(clamp(in.clip_pos.xy, vec2<f32>(0.0), tex_dims - vec2<f32>(1.0)));

    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.001);
    let ripple_fade = 1.0 - smoothstep(32.0, 150.0, dist);
    let hi_detail = quality >= 1.5;

    let geom_n = normalize(in.normal);
    var n = geom_n;
    var wave_h = 0.5;
    if abs(geom_n.y) > 0.5 {
        let p = in.world_pos.xz;
        let eps = 0.22;
        wave_h = water_wave_height(p, t, hi_detail);
        let hx = water_wave_height(p + vec2<f32>(eps, 0.0), t, hi_detail);
        let hz = water_wave_height(p + vec2<f32>(0.0, eps), t, hi_detail);
        let grad_x = (hx - wave_h) / eps;
        let grad_z = (hz - wave_h) / eps;
        let amp = select(0.065, 0.095, hi_detail) * ripple_fade;
        n = normalize(vec3<f32>(-grad_x * amp, 1.0, -grad_z * amp));
    } else {
        let flow = (value_noise_2d(vec2<f32>(in.world_pos.x + in.world_pos.z, in.world_pos.y * 0.9 + t * 2.2)) - 0.5) * 0.10 * ripple_fade;
        n = normalize(geom_n + vec3<f32>(flow, 0.06, flow));
    }

    let scene_d = textureLoad(scene_depth_tex, pixel, 0);
    var water_thickness = 12.0;
    var vertical_depth = 6.0;
    var bg_world = in.world_pos - vec3<f32>(0.0, 6.0, 0.0);
    if scene_d > 1e-5 {
        bg_world = reconstruct_world_from_depth(screen_uv, scene_d);
        water_thickness = max(length(bg_world - in.world_pos), 0.0);
        vertical_depth = max(in.world_pos.y - bg_world.y, 0.0);
    }

    var refr_uv = screen_uv;
    if quality >= 0.5 {
        let refr_strength = clamp(water_thickness * 0.009, 0.0, 0.016) * ripple_fade;
        let cand_uv = clamp(screen_uv + n.xz * refr_strength, vec2<f32>(0.002), vec2<f32>(0.998));
        let cand_px = vec2<i32>(cand_uv * tex_dims);
        let cand_d = textureLoad(scene_depth_tex, cand_px, 0);
        if cand_d <= in.clip_pos.z + 0.0005 {
            refr_uv = cand_uv;
        }
    }
    var underwater_scene = textureSampleLevel(scene_color_tex, linear_sampler, refr_uv, 0.0).rgb;

    if quality >= 0.5 && !is_swamp && day > 0.1 && water_thickness < 5.8 {
        let c1 = value_noise_2d(bg_world.xz * 0.85 + vec2<f32>(t * 0.45, -t * 0.35));
        let c2 = value_noise_2d(bg_world.xz * 1.35 + vec2<f32>(-t * 0.38, t * 0.52));
        let caustic_ridge = 1.0 - abs(c1 - c2) * 3.4;
        let caustic = pow(clamp(caustic_ridge, 0.0, 1.0), 3.0) * exp(-water_thickness * 0.42) * day * ripple_fade;
        let sun_caustic_tint = mix(vec3<f32>(0.88, 1.0, 0.96), vec3<f32>(1.18, 0.84, 0.52), golden);
        underwater_scene += underwater_scene * sun_caustic_tint * caustic * 0.58;
    }

    let extinction = select(vec3<f32>(0.34, 0.10, 0.060), vec3<f32>(0.68, 0.36, 0.52), is_swamp);
    let transmittance = exp(-water_thickness * extinction);

    let deep_scatter = select(
        vec3<f32>(0.018, 0.145, 0.29),
        vec3<f32>(0.040, 0.095, 0.060),
        is_swamp
    ) * (0.10 + 0.90 * day);
    let shallow_scatter = select(
        vec3<f32>(0.05, 0.46, 0.52),
        vec3<f32>(0.085, 0.17, 0.095),
        is_swamp
    ) * (0.10 + 0.90 * day);
    let body_scatter = mix(shallow_scatter, deep_scatter, clamp(water_thickness / 9.5, 0.0, 1.0));

    let refracted = underwater_scene * transmittance + body_scatter * (vec3<f32>(1.0) - transmittance);

    let ndv = max(dot(n, v), 0.0);
    let fresnel = 0.03 + 0.97 * pow(1.0 - ndv, 4.5);
    let refl_dir = reflect(-v, n);
    let sky_refl = eval_sky_reflection(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z), sun);

    let h = normalize(sun + v);
    let spec_pow = select(160.0, 260.0, hi_detail);
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * 4.2 * day;
    let sun_tint = mix(vec3<f32>(1.06, 0.96, 0.86), vec3<f32>(1.45, 0.68, 0.26), golden);

    var color = mix(refracted, sky_refl, clamp(fresnel * 0.86, 0.06, 0.90)) + sun_tint * spec;

    if quality >= 0.5 && !is_swamp {
        let eff_depth = min(water_thickness, vertical_depth + 0.30);
        let shore_outer = 1.0 - smoothstep(0.06, 1.20, eff_depth);
        let shore_rim = 1.0 - smoothstep(0.0, 0.32, eff_depth);
        let foam_noise = value_noise_2d(in.world_pos.xz * 1.45 + vec2<f32>(t * 0.32, -t * 0.24));
        let lapping = sin(eff_depth * 7.5 - t * 2.4 + foam_noise * 3.5) * 0.5 + 0.5;
        let lacy_foam = shore_outer * smoothstep(0.42, 0.78, foam_noise * 0.65 + lapping * 0.35 + shore_outer * 0.32);
        let foam_mask = clamp(max(shore_rim * (0.68 + 0.32 * foam_noise), lacy_foam * 0.85), 0.0, 0.92);
        let foam_col = mix(vec3<f32>(1.06, 1.12, 1.16), vec3<f32>(1.32, 0.96, 0.74), golden * 0.55) * (0.14 + 0.86 * day);
        color = mix(color, foam_col, foam_mask);
    }

    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let fog_strength = select(fog_t * fog_t * 0.985, fog_t * 0.16, frame.sun_dir.w > 0.5);
    let fog_color = eval_sky_reflection(normalize(-to_cam), sun);
    color = mix(color, fog_color, fog_strength);

    let edge_alpha = smoothstep(0.0, 0.12, water_thickness);
    return vec4<f32>(color, clamp(edge_alpha, 0.12, 1.0));
}
