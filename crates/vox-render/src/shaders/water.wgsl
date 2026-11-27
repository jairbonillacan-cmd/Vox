// Next-Gen HDR Water Shader (Vox Engine v4, Reversed-Z):
// - Imports unified vox::atmosphere and vox::brickmap_dda (zero duplicated sky/fog/DDA!).
// - `fs_main` (Medium / High): dual-layer animated waves, concentric raindrop ripple rings
//   modulated by weather.wetness, shimmering animated underwater sun caustics, crisp Beer-Lambert
//   spectral depth color, DDA shadows, wind streaks & clean specular sky/sun glints.
// - `fs_low` (Low): zero-copy, zero-depth-resolve, zero-DDA fast Beer-Lambert water!

#import vox::atmosphere::{
    FrameUniforms,
    AtmosphereState,
    eval_atmosphere_state,
    eval_sky_hdr,
    eval_horizon_fog_hdr,
    eval_underwater_fog_color,
    DIM_OVERWORLD,
    DIM_AETHERIUM,
    DIM_UMBRA,
    WEATHER_RAIN,
    WEATHER_THUNDERSTORM,
}
#import vox::brickmap_dda::{trace_brickmap_shadow}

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

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32));
    return fract(d * (q.x + q.y));
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let a = hash21(p);
    let b = hash21(p + vec2<f32>(37.2, 17.9));
    return vec2<f32>(a, b);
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

// Dual-layer animated ocean/river wave heightfield
fn water_wave_height(p: vec2<f32>, t: f32, hi_detail: bool) -> f32 {
    let rot1 = mat2x2<f32>(vec2<f32>(0.80, 0.60), vec2<f32>(-0.60, 0.80));
    let rot2 = mat2x2<f32>(vec2<f32>(0.54, -0.84), vec2<f32>(0.84, 0.54));

    let p1 = rot1 * (p * 0.34) + vec2<f32>(t * 0.40, -t * 0.25);
    let p2 = rot2 * (p * 0.72) + vec2<f32>(-t * 0.52, t * 0.36);
    var h = value_noise_2d(p1) * 0.54 + value_noise_2d(p2) * 0.32;
    if hi_detail {
        let p3 = p * 1.48 + vec2<f32>(t * 0.76, t * 0.58);
        h += value_noise_2d(p3) * 0.14;
    }
    return h;
}

// Concentric raindrop ripple rings modulated by weather.wetness (2 staggered cellular layers)
fn eval_raindrop_ripple_grad(xz: vec2<f32>, t: f32, strength: f32) -> vec2<f32> {
    if strength <= 0.01 {
        return vec2<f32>(0.0);
    }
    var grad = vec2<f32>(0.0);
    for (var layer = 0; layer < 2; layer++) {
        let scale = select(1.15, 1.85, layer == 1);
        let speed = select(1.45, 1.95, layer == 1);
        let uv = xz * scale + vec2<f32>(f32(layer) * 19.3, f32(layer) * 7.1);
        let cell = floor(uv);
        let f = fract(uv);
        let rnd = hash22(cell);
        let center = vec2<f32>(0.22) + rnd * 0.56;
        let phase = fract(t * speed * (0.75 + 0.5 * rnd.x) + rnd.y * 5.7);
        let delta = f - center;
        let r = length(delta);
        let radius = phase * 0.48;
        let dist_to_ring = r - radius;
        let ring_env = exp(-dist_to_ring * dist_to_ring * 210.0) * (1.0 - phase) * smoothstep(0.01, 0.06, r);
        let wave_slope = sin(dist_to_ring * 42.0) * ring_env;
        let dir = delta / max(r, 1e-4);
        grad += dir * wave_slope;
    }
    return grad * strength * 0.38;
}

// Crisp 2D Worley/Voronoi cellular ridge helper (F2 - F1 produces sharp sunlit optical filaments)
fn voronoi_caustic_cell(p: vec2<f32>, t: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let o = vec2<f32>(f32(dx), f32(dy));
            let rnd = hash22(i + o);
            let pt = o + vec2<f32>(0.5) + 0.38 * sin(vec2<f32>(t * 1.35, t * 1.15) + rnd * 6.28318);
            let diff = pt - f;
            let d = length(diff);
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    let edge = d2 - d1;
    let filament = exp(-edge * 9.5);
    let crisp = smoothstep(0.24, 0.015, edge);
    return clamp(filament * 0.72 + crisp * 0.46, 0.0, 1.0);
}

// Shimmering animated underwater sun caustics projected along eff_sun onto submerged terrain
fn eval_underwater_caustics(bg_world: vec3<f32>, eff_sun: vec3<f32>, t: f32) -> f32 {
    let proj_xz = bg_world.xz - eff_sun.xz * (bg_world.y / max(eff_sun.y, 0.30)) * 0.35;
    let rot = mat2x2<f32>(vec2<f32>(0.80, 0.60), vec2<f32>(-0.60, 0.80));
    let c_major = voronoi_caustic_cell(proj_xz * 0.74 + vec2<f32>(t * 0.16, -t * 0.12), t);
    let c_minor = voronoi_caustic_cell((rot * proj_xz) * 1.26 + vec2<f32>(-t * 0.14, t * 0.18), t * 1.25 + 3.1);
    return clamp(max(c_major, c_minor * 0.78) + c_major * c_minor * 0.48, 0.0, 1.35);
}

// Wind streaks across open water
fn eval_ocean_wind_streaks(xz: vec2<f32>, t: f32) -> f32 {
    let rot_wind = mat2x2<f32>(vec2<f32>(0.866, 0.50), vec2<f32>(-0.50, 0.866));
    let w = rot_wind * xz;
    let warp_n = value_noise_2d(w * 0.095 + vec2<f32>(t * 0.08, -t * 0.05));
    let warp_b = value_noise_2d(w * 0.21 - vec2<f32>(t * 0.12, t * 0.09));
    let st = vec2<f32>(w.x * 0.115 + t * 0.16, w.y * 0.68 + (warp_n - 0.5) * 2.4);
    let n1 = value_noise_2d(st);
    let n2 = value_noise_2d(st * 2.05 + vec2<f32>(4.1, -2.7) + (warp_b - 0.5) * 1.1);
    let ridge = 1.0 - abs(n1 - 0.5) * 2.0;
    let fine_ridge = 1.0 - abs(n2 - 0.5) * 2.0;
    let streak_line = smoothstep(0.84, 0.965, ridge * (0.72 + 0.28 * fine_ridge));
    let patch_mask = smoothstep(0.38, 0.74, value_noise_2d(xz * 0.052 + vec2<f32>(t * 0.035, 0.0)));
    let wave_grain = smoothstep(0.68, 0.92, ridge) * 0.14;
    return clamp(streak_line * (0.45 + 0.55 * patch_mask) * 0.82 + wave_grain * patch_mask, 0.0, 0.86);
}

// Physical Snell's Window + Total Internal Reflection (TIR) when looking UP from beneath the water surface.
// `n_in` is already flipped to point into the water toward the submerged camera; `v` points from surface to camera.
fn eval_underwater_surface_underside(
    world_pos: vec3<f32>,
    n_in: vec3<f32>,
    v: vec3<f32>,
    dist: f32,
    sun: vec3<f32>,
    atm: AtmosphereState,
    is_swamp: bool,
    t: f32,
    has_above_scene: bool,
    above_scene_col: vec3<f32>,
) -> vec3<f32> {
    let cos_i = max(dot(n_in, v), 0.0);
    let eta = 1.333; // n_water / n_air -> critical angle sin(theta_c) = 1 / 1.333 (~48.6 deg)
    let sin_i_sq = max(1.0 - cos_i * cos_i, 0.0);
    let sin_t_sq = eta * eta * sin_i_sq;

    let eff_depth = max(frame.underwater_params.y, max(world_pos.y - frame.camera_pos.y, 0.4));
    let uw_params_eff = vec4<f32>(select(1.0, 2.0, is_swamp), eff_depth, 0.0, 0.0);

    var fresnel_under = 1.0;
    var transmitted = vec3<f32>(0.0);
    if sin_t_sq < 0.9995 {
        let cos_t = sqrt(max(1.0 - sin_t_sq, 0.0));
        let rs = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1e-4);
        let rp = (cos_t - eta * cos_i) / max(cos_t + eta * cos_i, 1e-4);
        fresnel_under = clamp(0.5 * (rs * rs + rp * rp), 0.02, 1.0);

        let inc = -v;
        let refr_air = normalize(eta * inc + (eta * cos_i - cos_t) * n_in);
        var sky_above = eval_sky_hdr(
            vec3<f32>(refr_air.x, max(refr_air.y, 0.015), refr_air.z),
            sun,
            t,
            frame.weather_params,
            frame.env_params,
            true,
        );
        if has_above_scene {
            sky_above = mix(sky_above, above_scene_col, 0.85);
        }
        let window_tint = select(vec3<f32>(0.84, 0.98, 1.02), vec3<f32>(0.48, 0.72, 0.44), is_swamp);
        transmitted = sky_above * window_tint;
    }

    // Deep teal / murky emerald total internal reflection outside Snell's cone
    let tir_dir = reflect(-v, n_in);
    let uw_refl = eval_underwater_fog_color(
        tir_dir,
        sun,
        frame.weather_params,
        frame.env_params,
        uw_params_eff,
    ) * (1.06 + 0.30 * abs(n_in.x - n_in.z));

    // Crisp wave-rippled Snell's window optical rim right along the critical angle cone
    let rim_energy = clamp(atm.light_energy + atm.moon_energy * 0.22, 0.02, 1.0);
    let rim_band = exp(-pow((sin_t_sq - 0.95) * 4.8, 2.0)) * select(0.45, 0.14, is_swamp) * rim_energy;
    let rim_col = mix(vec3<f32>(0.24, 0.84, 0.96), vec3<f32>(0.88, 0.98, 1.05), 0.45) * rim_band;

    let surface_col = mix(transmitted, uw_refl, fresnel_under) + rim_col;

    // Beer-Lambert absorption from underwater eye to the overhead water surface
    let sigma = select(vec3<f32>(0.155, 0.050, 0.032), vec3<f32>(0.320, 0.175, 0.260), is_swamp);
    let att = exp(-dist * sigma);
    let uw_fog = eval_underwater_fog_color(-v, sun, frame.weather_params, frame.env_params, uw_params_eff);
    let far_t = smoothstep(select(22.0, 9.0, is_swamp), select(66.0, 26.0, is_swamp), dist);
    return mix(surface_col * att + uw_fog * (vec3<f32>(1.0) - att), uw_fog, far_t * 0.94);
}

// Ultra-fast Low quality water (0 scene copies, 0 depth resolve, 0 DDA!)
@fragment
fn fs_low(in: VsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);
    let light_energy = atm.light_energy;
    let water_lit = clamp(light_energy + atm.moon_energy * 0.05, 0.0, 1.0);
    let is_swamp = in.tex_layer == 69u;

    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.001);
    let ripple_fade = 1.0 - smoothstep(28.0, 140.0, dist);

    let geom_n = normalize(in.normal);
    let is_top = abs(geom_n.y) > 0.5;
    var n = geom_n;
    if is_top {
        let p = in.world_pos.xz * 0.36;
        let w1 = sin(p.x * 2.1 + p.y * 1.3 + t * 1.8) * 0.5;
        let w2 = cos(p.x * 1.5 - p.y * 2.4 - t * 1.5) * 0.5;
        let amp = 0.065 * ripple_fade;
        n = normalize(vec3<f32>(w1 * amp, 1.0, w2 * amp));
    }

    if !front_facing {
        let n_under = -n;
        let under_col = eval_underwater_surface_underside(
            in.world_pos,
            n_under,
            v,
            dist,
            sun,
            atm,
            is_swamp,
            t,
            false,
            vec3<f32>(0.0),
        );
        return vec4<f32>(under_col, 1.0);
    }

    var body_col = select(
        vec3<f32>(0.028, 0.25, 0.38),
        vec3<f32>(0.052, 0.118, 0.068),
        is_swamp
    ) * (0.014 + 0.986 * water_lit);
    if atm.dim_id == DIM_AETHERIUM {
        body_col = vec3<f32>(0.12, 0.52, 0.68) * (0.35 + 0.65 * light_energy);
    } else if atm.dim_id == DIM_UMBRA {
        body_col = vec3<f32>(0.055, 0.028, 0.115);
    }

    let ndv = max(dot(n, v), 0.0);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 4.0);
    let refl_dir = reflect(-v, n);
    let underground = select(0.0, smoothstep(4.0, -24.0, frame.camera_pos.y), atm.dim_id == DIM_OVERWORLD);
    let cavern_col = mix(vec3<f32>(0.012, 0.020, 0.036), vec3<f32>(0.038, 0.014, 0.016), smoothstep(-145.0, -205.0, frame.camera_pos.y));
    let sky_refl = mix(
        eval_sky_hdr(
            vec3<f32>(refl_dir.x, max(refl_dir.y, 0.03), refl_dir.z),
            sun,
            t,
            frame.weather_params,
            frame.env_params,
            false,
        ),
        cavern_col * 1.4,
        underground
    );

    let eff_sun = atm.eff_sun;
    let h_raw = eff_sun + v;
    let h_len = length(h_raw);
    let h = select(vec3<f32>(0.0, 1.0, 0.0), h_raw / h_len, h_len > 1e-4);
    let spec = pow(max(dot(n, h), 0.0), 150.0) * 1.35 * (1.0 - underground);
    var color = mix(body_col, sky_refl, clamp(fresnel * 0.76, 0.12, 0.84)) + atm.sun_color * spec;

    // Silver moon specular reflection glint at night
    if atm.moon_energy > 0.01 && underground < 0.5 {
        let mh_raw = atm.moon_dir + v;
        let mh_len = length(mh_raw);
        let mh = select(vec3<f32>(0.0, 1.0, 0.0), mh_raw / mh_len, mh_len > 1e-4);
        let mspec = pow(max(dot(n, mh), 0.0), 115.0) * 1.95 * (1.0 - underground);
        color += atm.moon_color * vec3<f32>(1.15, 1.24, 1.38) * mspec;
    }

    if is_top && !is_swamp && underground < 0.5 && atm.dim_id != DIM_UMBRA {
        let streak_fade = (1.0 - smoothstep(140.0, 320.0, dist)) * (1.0 - underground);
        let streak = eval_ocean_wind_streaks(in.world_pos.xz, t) * streak_fade * 0.18;
        let streak_col = mix(vec3<f32>(0.92, 0.98, 1.04), vec3<f32>(1.24, 0.82, 0.66), max(atm.golden, atm.deep_sunset) * 0.5)
            * (0.018 + 0.982 * water_lit);
        color = mix(color, streak_col, streak);
    }

    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let fog_strength = select(fog_t * fog_t * 0.985, fog_t * 0.14, frame.sun_dir.w > 0.5);
    let fog_color = mix(eval_horizon_fog_hdr(-v, sun, frame.weather_params, frame.env_params), cavern_col, underground);
    color = mix(color, fog_color, fog_strength);

    let base_alpha = select(select(0.58, 0.62, !is_top), 0.74, is_swamp);
    let alpha = clamp(mix(base_alpha, 0.88, fresnel * 0.82 + fog_strength * 0.45), 0.56, 0.90);
    return vec4<f32>(color, alpha);
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);
    let light_energy = atm.light_energy;
    let water_lit = clamp(light_energy + atm.moon_energy * 0.05, 0.0, 1.0);
    let eff_sun = atm.eff_sun;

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
    let is_raining = (atm.weather_kind == WEATHER_RAIN || atm.weather_kind == WEATHER_THUNDERSTORM);
    let rain_ripple_strength = atm.wetness * select(0.28, 1.0, is_raining) * (1.0 - smoothstep(18.0, 72.0, dist));

    if is_top {
        let p = in.world_pos.xz;
        let eps = 0.22;
        wave_h = water_wave_height(p, t, hi_detail);
        let hx = water_wave_height(p + vec2<f32>(eps, 0.0), t, hi_detail);
        let hz = water_wave_height(p + vec2<f32>(0.0, eps), t, hi_detail);
        let grad_x = (hx - wave_h) / eps;
        let grad_z = (hz - wave_h) / eps;
        let amp = select(0.062, 0.088, hi_detail) * ripple_fade;
        let rain_grad = eval_raindrop_ripple_grad(p, t, rain_ripple_strength);
        n = normalize(vec3<f32>(-grad_x * amp - rain_grad.x, 1.0, -grad_z * amp - rain_grad.y));
    } else {
        let flow = (value_noise_2d(vec2<f32>(in.world_pos.x + in.world_pos.z, in.world_pos.y * 0.9 + t * 2.2)) - 0.5) * 0.10 * ripple_fade;
        n = normalize(geom_n + vec3<f32>(flow, 0.06, flow));
    }

    // Reconstruct seabed world pos & surface normal in uniform control flow (before any early return!)
    let scene_d = textureLoad(scene_depth_tex, pixel, 0);
    var water_thickness = 14.0;
    var vertical_depth = 8.0;
    var bg_world = in.world_pos - vec3<f32>(0.0, 8.0, 0.0);
    if scene_d > 1e-5 {
        bg_world = reconstruct_world_from_depth(screen_uv, scene_d);
        water_thickness = max(length(bg_world - in.world_pos), 0.0);
        vertical_depth = max(in.world_pos.y - bg_world.y, 0.0);
    }
    let dpx = dpdx(bg_world);
    let dpy = dpdy(bg_world);
    let raw_n = cross(dpx, dpy);
    let n_len = length(raw_n);
    let bg_n = select(vec3<f32>(0.0, 1.0, 0.0), raw_n / n_len, n_len > 1e-5);
    let bg_up_mask = smoothstep(0.18, 0.72, abs(bg_n.y));

    // Underwater camera looking UP through water underside -> Snell's window + TIR (zero mirror ceiling!)
    if !front_facing {
        let n_under = -n;
        let has_above_geom = scene_d > 1e-5 && bg_world.y > in.world_pos.y + 0.08;
        let refr_above_uv = clamp(screen_uv + n_under.xz * 0.016, vec2<f32>(0.002), vec2<f32>(0.998));
        let above_col = textureSampleLevel(scene_color_tex, linear_sampler, refr_above_uv, 0.0).rgb;
        let under_col = eval_underwater_surface_underside(
            in.world_pos,
            n_under,
            v,
            dist,
            sun,
            atm,
            is_swamp,
            t,
            has_above_geom,
            above_col,
        );
        return vec4<f32>(under_col, 1.0);
    }

    // Unified brickmap DDA sun shadow on water surface
    let surface_water_mask = select(1.0, smoothstep(-28.0, 4.0, in.world_pos.y), atm.dim_id == DIM_OVERWORLD);
    var water_sun_vis = surface_water_mask;
    if hi_detail && frame.render_flags.x > 0.5 && atm.direct_sun_energy > 0.02 && surface_water_mask > 0.005 && dist < 240.0 {
        let ro_w = in.world_pos + vec3<f32>(0.0, 0.14, 0.0) + eff_sun * 0.05;
        let hit_res = trace_brickmap_shadow(ro_w, eff_sun, 52, 160.0);
        if hit_res.x < 0.5 {
            water_sun_vis = smoothstep(14.0, 62.0, hit_res.y) * 0.18 * surface_water_mask;
        }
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

    // Shimmering animated underwater sun caustics (attenuated by reconstructed seabed normal Y to prevent vertical-wall smearing!)
    if quality >= 0.5 && !is_swamp && atm.direct_sun_energy > 0.06 && water_thickness < 12.5 && water_sun_vis > 0.12 {
        let caustic_net = eval_underwater_caustics(bg_world, eff_sun, t);
        let caustic_depth = exp(-water_thickness * 0.18) * smoothstep(0.03, 0.28, water_thickness);
        let caustic_dist = 1.0 - smoothstep(42.0, 180.0, dist);
        let caustic = caustic_net * caustic_depth * atm.direct_sun_energy * caustic_dist * water_sun_vis
            * mix(0.08, 1.0, bg_up_mask);
        let sun_caustic_tint = mix(
            vec3<f32>(0.92, 1.12, 1.08),
            vec3<f32>(1.36, 0.94, 0.56),
            max(atm.golden, atm.deep_sunset)
        );
        underwater_scene += (underwater_scene * 1.15 + vec3<f32>(0.16, 0.28, 0.30)) * sun_caustic_tint * caustic * 2.10;
    }

    // Crisp Beer-Lambert spectral depth color
    var extinction = select(vec3<f32>(0.36, 0.115, 0.068), vec3<f32>(0.68, 0.36, 0.52), is_swamp);
    var deep_scatter = select(
        vec3<f32>(0.020, 0.115, 0.255),
        vec3<f32>(0.036, 0.086, 0.056),
        is_swamp
    );
    var shallow_scatter = select(
        vec3<f32>(0.044, 0.44, 0.48),
        vec3<f32>(0.075, 0.155, 0.086),
        is_swamp
    );
    if atm.dim_id == DIM_AETHERIUM {
        extinction = vec3<f32>(0.26, 0.09, 0.055);
        shallow_scatter = vec3<f32>(0.10, 0.62, 0.72);
        deep_scatter = vec3<f32>(0.04, 0.26, 0.48);
    } else if atm.dim_id == DIM_UMBRA {
        extinction = vec3<f32>(0.42, 0.48, 0.22);
        shallow_scatter = vec3<f32>(0.10, 0.06, 0.20);
        deep_scatter = vec3<f32>(0.03, 0.015, 0.08);
    }

    let transmittance = exp(-water_thickness * extinction);
    let shadow_body_mod = mix(0.36, 1.0, water_sun_vis);
    let body_scatter = mix(
        shallow_scatter * mix(0.45, 1.0, water_sun_vis),
        deep_scatter * shadow_body_mod,
        clamp(water_thickness / 8.8, 0.0, 1.0)
    ) * (0.014 + 0.986 * water_lit);

    let refracted = underwater_scene * transmittance + body_scatter * (vec3<f32>(1.0) - transmittance);

    let underground = select(0.0, smoothstep(4.0, -24.0, frame.camera_pos.y), atm.dim_id == DIM_OVERWORLD);
    let cavern_col = mix(vec3<f32>(0.012, 0.020, 0.036), vec3<f32>(0.038, 0.014, 0.016), smoothstep(-145.0, -205.0, frame.camera_pos.y));
    let ndv = max(dot(n, v), 0.0);
    let fresnel = 0.035 + 0.965 * pow(1.0 - ndv, 4.4);
    let refl_dir = reflect(-v, n);
    let sky_refl = mix(
        eval_sky_hdr(
            vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z),
            sun,
            t,
            frame.weather_params,
            frame.env_params,
            false,
        ) * mix(0.42, 1.0, water_sun_vis),
        cavern_col * 1.4,
        underground
    );

    let h_raw = eff_sun + v;
    let h_len = length(h_raw);
    let h = select(vec3<f32>(0.0, 1.0, 0.0), h_raw / h_len, h_len > 1e-4);
    let spec_pow = select(160.0, 260.0, hi_detail);
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * 1.85 * water_sun_vis * (1.0 - underground);
    let wave_crevice = (wave_h - 0.5) * 0.10 * smoothstep(1.2, 5.0, vertical_depth) * ripple_fade;
    var color = mix(refracted * (1.0 + wave_crevice), sky_refl, clamp(fresnel * 0.84, 0.08, 0.88)) + atm.sun_color * spec;

    // Silver moonlight specular glint across nocturnal waves
    if atm.moon_energy > 0.01 && underground < 0.5 {
        let mh_raw = atm.moon_dir + v;
        let mh_len = length(mh_raw);
        let mh = select(vec3<f32>(0.0, 1.0, 0.0), mh_raw / mh_len, mh_len > 1e-4);
        let mspec_pow = select(120.0, 190.0, hi_detail);
        let mspec = pow(max(dot(n, mh), 0.0), mspec_pow) * 2.35 * (1.0 - underground);
        color += atm.moon_color * vec3<f32>(1.15, 1.24, 1.38) * mspec;
    }

    // Subtle bright raindrop ring specular highlights on water
    if rain_ripple_strength > 0.05 && is_top {
        let rain_spark = length(n.xz) * rain_ripple_strength * 0.55;
        color += (atm.sky_hemi + vec3<f32>(0.35, 0.42, 0.55) * atm.lightning_flash) * rain_spark;
    }

    // Wind streaks restricted strictly to genuine deep open water (shallow lagoons/creeks stay crystal-clear!)
    if is_top && !is_swamp && underground < 0.5 && atm.dim_id != DIM_UMBRA {
        let open_water_mask = smoothstep(4.5, 9.5, vertical_depth) * (1.0 - underground);
        let streak_dist_fade = 1.0 - smoothstep(180.0, 540.0, dist);
        let wind_streak = eval_ocean_wind_streaks(in.world_pos.xz, t) * open_water_mask * streak_dist_fade;
        let streak_lit = mix(0.32, 1.0, water_sun_vis);
        let streak_col = mix(
            vec3<f32>(1.04, 1.12, 1.20),
            mix(vec3<f32>(1.38, 0.98, 0.74), vec3<f32>(1.42, 0.68, 0.66), atm.deep_sunset),
            max(atm.golden, atm.deep_sunset) * 0.55
        ) * (0.018 + 0.982 * water_lit) * streak_lit;
        color = mix(color, streak_col, wind_streak * 0.22);
    }

    // Coastal reef & organic shoreline foam (broken up with noise, softened in rain & tapered along sheer vertical walls)
    if quality >= 0.5 && !is_swamp {
        let eff_depth = min(water_thickness, vertical_depth + 0.28);
        let slope_foam = mix(0.22, 1.0, bg_up_mask);
        let shore_outer = (1.0 - smoothstep(0.08, 1.05, eff_depth)) * slope_foam;
        let shore_rim = (1.0 - smoothstep(0.0, 0.24, eff_depth)) * mix(0.26, 1.0, bg_up_mask);
        let foam_noise = value_noise_2d(in.world_pos.xz * 1.45 + vec2<f32>(t * 0.32, -t * 0.24));
        let edge_breakup = value_noise_2d(in.world_pos.xz * 2.85 + vec2<f32>(-t * 0.28, t * 0.36));
        let lapping = sin(eff_depth * 7.5 - t * 2.4 + foam_noise * 3.5) * 0.5 + 0.5;
        let rain_calm = mix(1.0, 0.42, atm.wetness);
        let lacy_foam = shore_outer * smoothstep(0.46, 0.82, foam_noise * 0.62 + lapping * 0.38 + shore_outer * 0.24);
        let soft_rim = shore_rim * smoothstep(0.26, 0.82, foam_noise * 0.55 + edge_breakup * 0.45) * 0.52 * rain_calm;
        let foam_mask = clamp(max(soft_rim, lacy_foam * 0.64 * mix(1.0, 0.68, atm.wetness)), 0.0, 0.72);
        let foam_col = mix(
            vec3<f32>(1.04, 1.10, 1.16),
            mix(vec3<f32>(1.30, 0.92, 0.70), vec3<f32>(1.40, 0.66, 0.64), atm.deep_sunset),
            max(atm.golden, atm.deep_sunset) * 0.55
        ) * (0.018 + 0.982 * water_lit) * mix(0.45, 1.0, water_sun_vis) * mix(1.0, 0.22, underground);
        color = mix(color, foam_col, foam_mask);
    }

    // Unified horizon mist/fog
    let is_iso = frame.sun_dir.w > 0.5;
    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let iso_edge_fog = smoothstep(frame.fog_params.x * 1.15, frame.fog_params.y * 1.30, dist) * 0.06;
    let fog_strength = select(pow(fog_t, 1.75) * 0.985, iso_edge_fog, is_iso);
    let fog_color = mix(eval_horizon_fog_hdr(-v, sun, frame.weather_params, frame.env_params), cavern_col, underground);
    color = mix(color, fog_color, fog_strength);

    let edge_alpha = smoothstep(0.0, 0.12, water_thickness);
    return vec4<f32>(color, clamp(edge_alpha, 0.12, 1.0));
}
