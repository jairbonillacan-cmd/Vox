#define_import_path vox::atmosphere

// Shared atmosphere, sky scattering, 3-Dimension palettes (Overworld / Aetherium / Umbra),
// 6-Weather moods (Clear / Overcast / Rain / Thunderstorm / Snow / Sandstorm),
// and unified horizon/valley/abyssal fog for Vox Engine v4.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,        // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,           // xyz = normalized sun dir, w = is_isometric (0/1)
    fog_params: vec4<f32>,        // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>,      // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
    volumetric_params: vec4<f32>, // x = vol_strength, y = vol_steps, z = sea_level, w = cloud_height
    weather_params: vec4<f32>,    // x = weather_kind (0..5), y = intensity, z = wetness, w = lightning_flash
    env_params: vec4<f32>,        // x = dimension_id (0..2), y = wind_strength, z = fog_density, w = fov_y_rad
    underwater_params: vec4<f32>, // x = underwater_kind (0=dry, 1=clear, 2=swamp), y = eye_depth_m, z = 0, w = 0
}

struct AtmosphereState {
    dim_id: u32,
    weather_kind: u32,
    weather_intensity: f32,
    wetness: f32,
    lightning_flash: f32,
    wind_strength: f32,
    fog_density: f32,
    day: f32,
    golden: f32,
    deep_sunset: f32,
    night: f32,
    light_energy: f32,
    direct_sun_energy: f32,
    eff_sun: vec3<f32>,
    sun_color: vec3<f32>,
    moon_dir: vec3<f32>,
    moon_color: vec3<f32>,
    moon_energy: f32,
    sky_hemi: vec3<f32>,
    ground_bounce: vec3<f32>,
    beam_tint: vec3<f32>,
}

const DIM_OVERWORLD: u32 = 0u;
const DIM_AETHERIUM: u32 = 1u;
const DIM_UMBRA: u32 = 2u;

const WEATHER_CLEAR: u32 = 0u;
const WEATHER_OVERCAST: u32 = 1u;
const WEATHER_RAIN: u32 = 2u;
const WEATHER_THUNDERSTORM: u32 = 3u;
const WEATHER_SNOW: u32 = 4u;
const WEATHER_SANDSTORM: u32 = 5u;

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.06);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn hash31(p: vec3<f32>) -> f32 {
    let h = dot(p, vec3<f32>(127.1, 311.7, 74.7));
    return fract(sin(h) * 43758.5453123);
}

fn weather_dim_factor(weather_kind: u32, intensity: f32) -> f32 {
    let w = clamp(intensity, 0.0, 1.0);
    switch weather_kind {
        case 1u: { return 1.0 - w * 0.34; } // Overcast
        case 2u: { return 1.0 - w * 0.48; } // Rain
        case 3u: { return 1.0 - w * 0.64; } // Thunderstorm
        case 4u: { return 1.0 - w * 0.28; } // Snow
        case 5u: { return 1.0 - w * 0.42; } // Sandstorm
        default: { return 1.0; }
    }
}

fn eval_atmosphere_state(
    sun: vec3<f32>,
    weather_params: vec4<f32>,
    env_params: vec4<f32>,
) -> AtmosphereState {
    var st: AtmosphereState;
    let dim_id = u32(clamp(round(env_params.x), 0.0, 2.0));
    let weather_kind = u32(clamp(round(weather_params.x), 0.0, 5.0));
    let intensity = clamp(weather_params.y, 0.0, 1.0);
    let wetness = clamp(weather_params.z, 0.0, 1.0);
    let lightning = clamp(weather_params.w, 0.0, 1.0);
    let wind = clamp(env_params.y, 0.0, 2.0);
    let fog_dens = clamp(env_params.z, 0.0, 1.0);

    st.dim_id = dim_id;
    st.weather_kind = weather_kind;
    st.weather_intensity = intensity;
    st.wetness = wetness;
    st.lightning_flash = lightning;
    st.wind_strength = wind;
    st.fog_density = fog_dens;

    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let night = 1.0 - smoothstep(-0.28, -0.02, sun_elev);

    st.day = day;
    st.golden = golden;
    st.deep_sunset = deep_sunset;
    st.night = night;
    st.eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));

    let w_sun_att = weather_dim_factor(weather_kind, intensity);
    // Localized moody lightning ambient: crisp subtle electric kick without washing the whole world white!
    let lightning_amb = vec3<f32>(0.30, 0.38, 0.62) * lightning * 0.44;
    st.moon_dir = vec3<f32>(0.0, 1.0, 0.0);
    st.moon_color = vec3<f32>(0.0);
    st.moon_energy = 0.0;

    if dim_id == DIM_AETHERIUM {
        // Aetherium: eternal luminous sky sanctuary with crisp pearlescent sun & cerulean bounce
        let aether_day = max(day, 0.72);
        st.light_energy = aether_day;
        st.direct_sun_energy = aether_day;
        let aether_sun = mix(
            vec3<f32>(2.95, 2.86, 2.52),
            vec3<f32>(3.45, 2.32, 1.48),
            max(golden, deep_sunset) * 0.65
        );
        st.sun_color = aether_sun * aether_day * w_sun_att + lightning_amb * 0.35;
        st.sky_hemi = mix(
            vec3<f32>(0.34, 0.66, 0.94),
            vec3<f32>(0.42, 0.54, 0.72),
            intensity * 0.45
        ) * aether_day + lightning_amb * 0.25;
        st.ground_bounce = vec3<f32>(0.38, 0.52, 0.68) * aether_day; // Glowing cloud-sea under-bounce!
        st.beam_tint = mix(vec3<f32>(0.92, 1.12, 1.24), vec3<f32>(1.55, 1.24, 0.78), golden * 0.6);
        return st;
    }

    if dim_id == DIM_UMBRA {
        // Umbra: brooding obsidian-crimson vaulted underrealm with violet/cyan abyssal ambient
        st.light_energy = 0.28;
        st.direct_sun_energy = 0.28;
        st.eff_sun = normalize(vec3<f32>(0.32, 0.84, -0.44));
        st.sun_color = vec3<f32>(0.42, 0.15, 0.24) * (1.0 + lightning * 0.9) + vec3<f32>(0.28, 0.18, 0.44) * lightning;
        st.sky_hemi = vec3<f32>(0.082, 0.044, 0.118) + vec3<f32>(0.055, 0.014, 0.022) + vec3<f32>(0.24, 0.16, 0.42) * lightning * 0.45;
        st.ground_bounce = vec3<f32>(0.036, 0.072, 0.088) + vec3<f32>(0.095, 0.024, 0.018);
        st.beam_tint = vec3<f32>(0.78, 0.22, 0.36);
        return st;
    }

    // Overworld: separate twilight sky/horizon energy from direct solar elevation fade so
    // sunset (`18.5h`, `sun.y < 0`) fades hard sunlight/shadows smoothly while preserving warm twilight sky glow!
    let twilight_energy = max(day, deep_sunset * 0.84);
    let direct_sun_fade = smoothstep(-0.06, 0.06, sun.y);
    let light_energy = twilight_energy;
    let direct_sun_energy = twilight_energy * direct_sun_fade;
    st.light_energy = light_energy;
    st.direct_sun_energy = direct_sun_energy;

    // Subtle cool silver-blue directional moonlight when sun sets (`night > 0.05`)
    let moon_raw = normalize(-sun);
    let moon_dir = normalize(vec3<f32>(moon_raw.x, max(moon_raw.y, 0.14), moon_raw.z));
    let moon_vis = smoothstep(0.05, 0.42, night) * smoothstep(-0.04, 0.12, moon_raw.y);
    let moon_energy = moon_vis * w_sun_att;
    st.moon_dir = moon_dir;
    st.moon_energy = moon_energy;
    st.moon_color = vec3<f32>(0.24, 0.35, 0.58) * moon_energy;

    let golden_sun_col = mix(vec3<f32>(3.65, 1.98, 0.78), vec3<f32>(3.92, 1.66, 0.86), is_evening);
    var sun_col = mix(vec3<f32>(2.78, 2.52, 2.16), golden_sun_col, golden);
    sun_col = mix(sun_col, vec3<f32>(4.15, 1.38, 0.62), deep_sunset * 0.88) * direct_sun_energy;

    // Weather sun tint modulation
    if weather_kind == WEATHER_SANDSTORM {
        sun_col = mix(sun_col, vec3<f32>(2.45, 1.42, 0.68) * direct_sun_energy, intensity * 0.72);
    } else if weather_kind == WEATHER_SNOW {
        sun_col = mix(sun_col, vec3<f32>(2.10, 2.26, 2.48) * direct_sun_energy, intensity * 0.52);
    } else if weather_kind == WEATHER_RAIN || weather_kind == WEATHER_THUNDERSTORM {
        sun_col = mix(sun_col, vec3<f32>(1.45, 1.65, 2.02) * direct_sun_energy, intensity * 0.55);
    }
    st.sun_color = sun_col * w_sun_att + lightning_amb * 0.52;

    let sky_hemi_golden = mix(vec3<f32>(0.21, 0.40, 0.82), vec3<f32>(0.23, 0.26, 0.68), is_evening);
    var sky_hemi_lit = mix(vec3<f32>(0.20, 0.42, 0.86), sky_hemi_golden, golden);
    sky_hemi_lit = mix(sky_hemi_lit, vec3<f32>(0.42, 0.13, 0.38), deep_sunset * 0.88);
    if weather_kind == WEATHER_OVERCAST || weather_kind == WEATHER_RAIN {
        sky_hemi_lit = mix(sky_hemi_lit, vec3<f32>(0.26, 0.31, 0.38), intensity * 0.72);
    } else if weather_kind == WEATHER_THUNDERSTORM {
        sky_hemi_lit = mix(sky_hemi_lit, vec3<f32>(0.11, 0.14, 0.22), intensity * 0.86);
    } else if weather_kind == WEATHER_SNOW {
        sky_hemi_lit = mix(sky_hemi_lit, vec3<f32>(0.48, 0.56, 0.68), intensity * 0.68);
    } else if weather_kind == WEATHER_SANDSTORM {
        sky_hemi_lit = mix(sky_hemi_lit, vec3<f32>(0.58, 0.40, 0.22), intensity * 0.78);
    }
    // Readable moody silver-indigo night ambient (never pitch-black `#030303`!)
    let night_sky_hemi = vec3<f32>(0.028, 0.048, 0.098) * (0.65 + 0.55 * moon_energy);
    st.sky_hemi = mix(night_sky_hemi, sky_hemi_lit, light_energy) + lightning_amb * 0.28;

    var ground_bounce_lit = mix(vec3<f32>(0.15, 0.14, 0.11), vec3<f32>(0.22, 0.14, 0.11), golden);
    ground_bounce_lit = mix(ground_bounce_lit, vec3<f32>(0.24, 0.09, 0.16), deep_sunset * 0.85);
    if weather_kind == WEATHER_SANDSTORM {
        ground_bounce_lit = mix(ground_bounce_lit, vec3<f32>(0.36, 0.24, 0.13), intensity * 0.70);
    } else if weather_kind == WEATHER_SNOW {
        ground_bounce_lit = mix(ground_bounce_lit, vec3<f32>(0.28, 0.32, 0.38), intensity * 0.60);
    }
    let night_ground_bounce = vec3<f32>(0.016, 0.026, 0.048) * (0.65 + 0.55 * moon_energy);
    st.ground_bounce = mix(night_ground_bounce, ground_bounce_lit, light_energy) + lightning_amb * 0.12;

    var beam_tint = mix(vec3<f32>(1.18, 1.06, 0.76), vec3<f32>(1.72, 1.08, 0.46), golden);
    beam_tint = mix(beam_tint, vec3<f32>(1.76, 0.64, 0.44), deep_sunset * 0.82);
    if weather_kind == WEATHER_SANDSTORM {
        beam_tint = mix(beam_tint, vec3<f32>(1.42, 0.96, 0.48), intensity * 0.75);
    } else if weather_kind == WEATHER_SNOW {
        beam_tint = mix(beam_tint, vec3<f32>(0.92, 1.04, 1.22), intensity * 0.65);
    }
    st.beam_tint = beam_tint;
    return st;
}

fn sky_hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(127.1, 311.7));
    let d = dot(q, q + vec2<f32>(34.53));
    return fract(d * (q.x + q.y));
}

fn sky_hash22(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        sky_hash21(p),
        sky_hash21(p + vec2<f32>(41.3, 19.7)),
    );
}

fn sky_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = sky_hash21(i);
    let b = sky_hash21(i + vec2<f32>(1.0, 0.0));
    let c = sky_hash21(i + vec2<f32>(0.0, 1.0));
    let d = sky_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Analytical high-altitude Mackerel / Altocumulus + Wind-Sheared Cirrus Silk Tapestry (pure ALU, 0 loops, 0 textures).
fn eval_sky_mackerel_cirrus(
    dir: vec3<f32>,
    sun: vec3<f32>,
    time_sec: f32,
    wind_strength: f32,
    day: f32,
    sky_warm: f32,
    deep_sunset: f32,
    night: f32,
    sun_pos: f32,
    clear_vis: f32,
) -> vec4<f32> {
    if dir.y <= 0.035 || clear_vis <= 0.01 {
        return vec4<f32>(0.0);
    }

    // Wide spherical-dome perspective projection: sweeping ribbons converge gracefully toward horizon
    let inv_h = 1.0 / (dir.y + 0.13);
    let dome_p = dir.xz * inv_h;
    let drift = time_sec * 0.0055 * clamp(wind_strength, 0.35, 2.0);
    let u = dome_p.x * 0.848 + dome_p.y * 0.530 - drift;
    let v = -dome_p.x * 0.530 + dome_p.y * 0.848 - drift * 0.22;

    let w1 = sky_noise2(vec2<f32>(u * 0.36, v * 0.58) + vec2<f32>(2.4, 5.1)) - 0.5;
    let w2 = sky_noise2(vec2<f32>(u * 0.82, v * 1.28) + vec2<f32>(8.7, 1.9)) - 0.5;
    let warp = w1 * 0.88 + w2 * 0.28;

    // Layer A: bold sweeping diagonal wind-sheared cirrus silk ribbons radiating across the cobalt dome (Photos 1, 3, 4!)
    let c_base = sky_noise2(vec2<f32>(u * 0.30 + warp * 0.28, v * 3.10 + warp * 1.05));
    let c_fine = sky_noise2(vec2<f32>(u * 0.88 - warp * 0.20, v * 7.40 + warp * 1.65) + vec2<f32>(4.3, 9.1));
    let c_env = sky_noise2(vec2<f32>(u * 0.20, v * 0.72) + vec2<f32>(11.2, 3.7));
    let cirrus_horizon = smoothstep(0.035, 0.135, dir.y);
    let cirrus_field = (c_base * 0.62 + c_fine * 0.38) * (0.68 + 0.46 * c_env);
    let cirrus_soft = smoothstep(0.44, 0.80, cirrus_field) * 0.56 * cirrus_horizon;
    let silk_ridge = 1.0 - abs(c_base * 2.0 - 1.0);
    let silk_fine = 1.0 - abs(c_fine * 2.0 - 1.0);
    let silk_streak = (pow(clamp(silk_ridge, 0.0, 1.0), 2.4) * 0.65 + pow(clamp(silk_fine, 0.0, 1.0), 3.0) * 0.35)
        * smoothstep(0.28, 0.68, c_env) * 0.72 * cirrus_horizon;
    let layer_a = clamp(cirrus_soft + silk_streak, 0.0, 0.84);

    // Layer B: vivid dense bright-white speckled mackerel / altocumulus puff bands (3 zero-clip lattices, 0 loops!)
    let band_wave = sky_noise2(vec2<f32>(u * 0.36 + warp * 0.32, v * 1.45 + warp * 0.78) + vec2<f32>(17.4, 6.2));
    let band_break = sky_noise2(vec2<f32>(u * 0.78 - v * 0.25, v * 0.82 + u * 0.20) + vec2<f32>(3.8, 14.9));
    let mackerel_env = smoothstep(0.32, 0.68, band_wave * 0.64 + band_break * 0.36);

    // Lattice 1: bold elliptical mackerel cloudlets
    let g1 = vec2<f32>(u * 4.8 + warp * 0.95, v * 9.8 + warp * 1.95);
    let i1 = floor(g1);
    let f1 = fract(g1);
    let r1 = sky_hash22(i1);
    let occ1 = sky_hash21(i1 + vec2<f32>(31.7, 17.3));
    let c1 = vec2<f32>(0.30) + r1 * 0.40;
    let rad1 = (0.18 + 0.12 * fract(occ1 * 7.13)) * (0.62 + 0.38 * mackerel_env);
    let df1 = f1 - c1;
    let d1 = length(df1 * vec2<f32>(0.86, 1.16));
    let p1 = (1.0 - smoothstep(rad1 * 0.54, rad1, d1))
        * smoothstep(0.14, 0.42, occ1 * (0.50 + 0.82 * mackerel_env));

    // Lattice 2: staggered mid altocumulus flock
    let g2 = vec2<f32>(u * 6.9 - warp * 0.80, v * 13.6 + warp * 1.60) + vec2<f32>(5.43, 2.71);
    let i2 = floor(g2);
    let f2 = fract(g2);
    let r2 = sky_hash22(i2 + vec2<f32>(19.1, 43.7));
    let occ2 = sky_hash21(i2 + vec2<f32>(53.2, 11.9));
    let c2 = vec2<f32>(0.30) + r2 * 0.40;
    let rad2 = (0.17 + 0.13 * fract(occ2 * 5.71)) * (0.58 + 0.42 * mackerel_env);
    let df2 = f2 - c2;
    let d2 = length(df2 * vec2<f32>(0.88, 1.14));
    let p2 = (1.0 - smoothstep(rad2 * 0.52, rad2, d2))
        * smoothstep(0.16, 0.44, occ2 * (0.48 + 0.84 * mackerel_env));

    // Lattice 3: crisp fine speckled mackerel flecks (anti-aliased above horizon)
    let fine_aa = smoothstep(0.08, 0.24, dir.y);
    let g3 = vec2<f32>(u * 10.6 + warp * 1.25, v * 20.5 - warp * 1.45) + vec2<f32>(11.17, 7.63);
    let i3 = floor(g3);
    let f3 = fract(g3);
    let r3 = sky_hash22(i3 + vec2<f32>(7.3, 61.9));
    let occ3 = sky_hash21(i3 + vec2<f32>(29.4, 83.1));
    let c3 = vec2<f32>(0.30) + r3 * 0.40;
    let rad3 = (0.16 + 0.13 * fract(occ3 * 6.37)) * (0.54 + 0.46 * mackerel_env);
    let df3 = f3 - c3;
    let d3 = length(df3 * vec2<f32>(0.90, 1.12));
    let p3 = (1.0 - smoothstep(rad3 * 0.48, rad3, d3))
        * smoothstep(0.18, 0.46, occ3 * (0.45 + 0.85 * mackerel_env)) * fine_aa;

    let mack_aa = smoothstep(0.045, 0.17, dir.y);
    let p12 = max(p1, p2 * 0.96);
    let p_comb = max(p12, p3 * 0.90);
    let band_gate = smoothstep(0.08, 0.38, mackerel_env);
    let layer_b = clamp(p_comb * band_gate * mack_aa, 0.0, 0.97);

    let total_a = clamp(layer_a + layer_b * (1.0 - layer_a * 0.25), 0.0, 0.97) * clear_vis;
    if total_a <= 0.002 {
        return vec4<f32>(0.0);
    }

    // Per-cloudlet sun-facing highlight vs clean cerulean-sky underside
    let sun_w = vec2<f32>(sun.x * 0.848 + sun.z * 0.530, -sun.x * 0.530 + sun.z * 0.848);
    let sun_w_dir = sun_w / max(length(sun_w), 0.01);
    let puff_off12 = select(df2, df1, p1 >= p2 * 0.96);
    let puff_off = select(df3, puff_off12, p12 >= p3 * 0.90);
    let puff_shade = clamp(0.64 + dot(puff_off, sun_w_dir) * 1.45, 0.22, 1.0);

    let twilight_energy = max(day, deep_sunset * 0.80);
    let sun_silver = pow(sun_pos, 7.0) * 0.72 + pow(sun_pos, 2.2) * 0.26;

    // AgX-calibrated bright pure white overhead clouds popping vividly off deep cobalt sky
    let lit_day = vec3<f32>(3.35, 3.40, 3.55) + vec3<f32>(1.05, 0.82, 0.46) * sun_silver;
    let lit_golden = vec3<f32>(3.45, 2.28, 1.38) + vec3<f32>(1.15, 0.64, 0.28) * sun_silver;
    let lit_sunset = vec3<f32>(2.95, 1.08, 0.64) + vec3<f32>(0.85, 0.35, 0.22) * sun_silver;
    var cloud_lit = mix(lit_day, lit_golden, sky_warm * 0.82);
    cloud_lit = mix(cloud_lit, lit_sunset, deep_sunset * 0.85);

    let sh_day = vec3<f32>(1.08, 1.34, 1.98);
    let sh_golden = vec3<f32>(0.92, 0.86, 1.36);
    let sh_sunset = vec3<f32>(0.48, 0.24, 0.56);
    var cloud_sh = mix(sh_day, sh_golden, sky_warm * 0.78);
    cloud_sh = mix(cloud_sh, sh_sunset, deep_sunset * 0.85);

    // Strictly dark indigo silhouettes at midnight (ZERO glow leak!)
    let night_sil = vec3<f32>(0.008, 0.014, 0.034);
    let moon_dir = normalize(-sun);
    let moon_rim = pow(max(dot(dir, moon_dir), 0.0), 10.0) * 0.042 * night;
    cloud_lit = mix(night_sil + vec3<f32>(0.020, 0.028, 0.056) * moon_rim, cloud_lit, twilight_energy);
    cloud_sh = mix(night_sil * 0.65, cloud_sh, twilight_energy);

    let cirrus_col = mix(cloud_sh, cloud_lit, 0.82);
    let mackerel_col = mix(cloud_sh, cloud_lit * 1.06, puff_shade);
    let col = mix(cirrus_col, mackerel_col, clamp(layer_b / max(layer_a + layer_b, 1e-4), 0.0, 1.0));
    return vec4<f32>(col, total_a);
}

// Evaluates one seamless 360° sculpted multi-turret cumulus tier (pure ALU, crisp vertical/cauliflower silhouettes!).
// Returns vec4(alpha, lit_t, top_rim, h_rel).
fn eval_cumulus_tier(
    u_az: f32,
    dir_y: f32,
    az_v: vec2<f32>,
    sun_tang: f32,
    bank_env: f32,
    columns: f32,
    phase: f32,
    max_height: f32,
    min_occ: f32,
    base_mask: f32,
    salt: vec2<f32>,
) -> vec4<f32> {
    let sec_f = fract(u_az + phase) * columns;
    let s_idx = floor(sec_f);
    let s_f = fract(sec_f);
    let col_ang = (s_idx + 0.5) * (6.2831853 / columns);
    let col_v = vec2<f32>(cos(col_ang), sin(col_ang));

    let rnd_h = sky_hash21(col_v * 17.3 + salt);
    let rnd_s = sky_hash21(col_v * 31.1 + salt.yx + vec2<f32>(5.2, 9.7));
    let col_active = smoothstep(min_occ, min_occ + 0.16, rnd_h * 0.55 + bank_env * 0.65);
    if col_active <= 0.01 {
        return vec4<f32>(0.0);
    }

    // Steep sculpted vertical flanks + plump rounded cauliflower crown descending cleanly to 0 at column boundary (zero vertical cracks!)
    let dx = abs(s_f * 2.0 - 1.0);
    let wall_cap = sqrt(max(1.0 - pow(min(dx, 1.0), 3.6), 0.0));
    let tower_spike = pow(rnd_h, 1.35) * (0.45 + 0.55 * rnd_s);
    let puff_edge = sky_noise2(vec2<f32>(az_v.x * (columns * 0.72) + dir_y * 16.0, az_v.y * (columns * 0.72) - dir_y * 13.0) + salt);
    let cap_height = bank_env * col_active * max_height * (0.38 + 0.62 * tower_spike) * wall_cap;
    let eff_top = cap_height + (puff_edge - 0.5) * 0.016 * bank_env * col_active * wall_cap;
    if eff_top <= 0.006 {
        return vec4<f32>(0.0);
    }

    // Razor-crisp sculpted cloud silhouette (~0.006 rad AA edge, zero blurry fog smear!)
    let top_mask = 1.0 - smoothstep(eff_top - 0.0042, eff_top + 0.0022, dir_y);
    let alpha = top_mask * base_mask;
    if alpha <= 0.002 {
        return vec4<f32>(0.0);
    }

    let h_rel = clamp((dir_y - 0.010) / max(eff_top - 0.010, 0.025), 0.0, 1.0);
    let horiz_n = s_f * 2.0 - 1.0;
    let face_sun = clamp(0.46 + horiz_n * sun_tang * 0.78, 0.0, 1.0);
    let top_rim = smoothstep(0.56, 0.96, h_rel);
    let raw_lit = h_rel * 0.44 + face_sun * 0.42 + (puff_edge - 0.42) * 0.28 + top_rim * 0.22;
    // Crisp sculpted sun-vs-shadow contrast on towering lobes
    let lit_t = smoothstep(0.18, 0.84, clamp(raw_lit, 0.0, 1.0));
    return vec4<f32>(alpha, lit_t, top_rim, h_rel);
}

// Distant sculpted towering sun-lit horizon cumulus clusters with genuine open blue sky gaps (Photo 2 & Video 00:20-00:29!).
fn eval_horizon_cumulus(
    dir: vec3<f32>,
    sun: vec3<f32>,
    time_sec: f32,
    wind_strength: f32,
    day: f32,
    golden: f32,
    deep_sunset: f32,
    night: f32,
    sun_pos: f32,
    clear_vis: f32,
) -> vec4<f32> {
    if dir.y <= 0.004 || dir.y >= 0.27 || clear_vis <= 0.01 {
        return vec4<f32>(0.0);
    }

    let az = atan2(dir.x, dir.z) + time_sec * 0.0018 * clamp(wind_strength, 0.35, 2.0);
    let ca = cos(az);
    let sa = sin(az);
    let az_v = vec2<f32>(ca, sa);

    // Zero hard floor: distinct dramatic cumulus banks separated cleanly by pure open azure sky gaps!
    let cluster_macro = sky_noise2(az_v * 2.15 + vec2<f32>(2.3, 5.7));
    let cluster_sub = sky_noise2(az_v * 4.30 + vec2<f32>(9.1, 3.4));
    let bank_env = smoothstep(0.36, 0.72, cluster_macro * 0.74 + cluster_sub * 0.26);
    if bank_env <= 0.01 {
        return vec4<f32>(0.0);
    }

    let u_az = fract(az * 0.15915494 + 0.5);
    let sun_tang = dot(vec3<f32>(ca, 0.0, -sa), sun);
    let base_mask = smoothstep(0.004, 0.022, dir.y);

    // Tier 1: Tall towering sunlit thunderhead chimneys (up to dir.y ~ 0.23)
    let t_tall = eval_cumulus_tier(
        u_az,
        dir.y,
        az_v,
        sun_tang,
        bank_env,
        22.0,
        0.0,
        0.215,
        0.42,
        base_mask,
        vec2<f32>(3.7, 11.4),
    );
    // Tier 2: Broad mid billowing cumulus lobes flanking the tall towers
    let t_mid = eval_cumulus_tier(
        u_az,
        dir.y,
        az_v,
        sun_tang,
        bank_env,
        30.0,
        0.37,
        0.145,
        0.26,
        base_mask,
        vec2<f32>(14.2, 6.8),
    );
    // Tier 3: Foreground crisp lower cumulus shelves & sunlit cream puffs
    let t_low = eval_cumulus_tier(
        u_az,
        dir.y,
        az_v,
        sun_tang,
        bank_env,
        42.0,
        0.69,
        0.092,
        0.20,
        base_mask,
        vec2<f32>(23.9, 17.5),
    );

    let a_back = t_tall.x;
    let a_mid = t_mid.x;
    let a_front = t_low.x;
    let alpha = clamp(max(a_back, max(a_mid, a_front)), 0.0, 0.98) * clear_vis;
    if alpha <= 0.002 {
        return vec4<f32>(0.0);
    }

    let twilight_energy = max(day, deep_sunset * 0.80);
    let cum_warm = clamp(golden * 0.72 + pow(sun_pos, 1.8) * 0.35, 0.0, 1.0);

    // AgX-calibrated Photo 2 palette: glowing warm sunlit cream-and-peach tops vs crisp cool periwinkle-lavender shadows
    let top_day = vec3<f32>(2.95, 2.74, 2.38);
    let top_golden = vec3<f32>(3.65, 2.30, 1.32);
    let top_sunset = vec3<f32>(3.15, 1.22, 0.68);
    var cum_top = mix(top_day, top_golden, cum_warm * 0.80);
    cum_top = mix(cum_top, top_sunset, deep_sunset * 0.85);

    let base_day = vec3<f32>(0.42, 0.58, 1.18);
    let base_golden = vec3<f32>(0.50, 0.52, 1.06);
    let base_sunset = vec3<f32>(0.44, 0.22, 0.56);
    var cum_base = mix(base_day, base_golden, cum_warm * 0.75);
    cum_base = mix(cum_base, base_sunset, deep_sunset * 0.85);

    // Midnight darkening (zero bright horizon cloud leak at night!)
    let night_top = vec3<f32>(0.011, 0.018, 0.042);
    let night_base = vec3<f32>(0.006, 0.010, 0.025);
    let moon_dir = normalize(-sun);
    let moon_rim = pow(max(dot(dir, moon_dir), 0.0), 8.0) * 0.036 * night;
    cum_top = mix(night_top + vec3<f32>(0.022, 0.032, 0.062) * moon_rim, cum_top, twilight_energy);
    cum_base = mix(night_base, cum_base, twilight_energy);

    // Composite back -> mid -> front tiers with crisp sunlit crown rims against shaded rear towers
    var col = mix(cum_base, cum_top, t_tall.y);
    var top_rim = t_tall.z;
    if a_mid > 0.01 {
        let mid_col = mix(cum_base * 0.94, cum_top * 1.04, t_mid.y);
        col = mix(col, mid_col, a_mid);
        top_rim = mix(top_rim, t_mid.z, a_mid);
    }
    if a_front > 0.01 {
        let low_col = mix(cum_base * 0.88, cum_top * 1.08, t_low.y);
        col = mix(col, low_col, a_front);
        top_rim = mix(top_rim, t_low.z, a_front);
    }

    let rim_glow = (pow(sun_pos, 6.0) * 0.65 + pow(sun_pos, 2.2) * 0.24) * (0.30 + 0.70 * top_rim) * twilight_energy;
    let rim_col = mix(vec3<f32>(1.65, 1.32, 0.84), vec3<f32>(2.35, 1.24, 0.56), max(cum_warm, deep_sunset * 0.8));
    col += rim_col * rim_glow;
    return vec4<f32>(col, alpha);
}

fn eval_stars_and_aurora(dir: vec3<f32>, night_factor: f32, time_sec: f32) -> vec3<f32> {
    if night_factor <= 0.01 || dir.y <= 0.02 {
        return vec3<f32>(0.0);
    }
    let grid = floor(dir * 205.0);
    let cell_center = normalize(grid + vec3<f32>(0.5));
    let rnd = hash31(grid);
    var col = vec3<f32>(0.0);

    if rnd > 0.984 {
        let ang_dist = length(dir - cell_center) * 205.0;
        let star_core = smoothstep(0.42, 0.05, ang_dist);
        let twinkle = 0.68 + 0.32 * sin(time_sec * (1.8 + fract(rnd * 71.3) * 3.2) + rnd * 62.8);
        let tint_sel = fract(rnd * 137.0);
        let star_tint = mix(vec3<f32>(0.76, 0.88, 1.0), vec3<f32>(1.0, 0.88, 0.68), tint_sel);
        let brightness = (rnd - 0.984) / 0.016;
        col += star_tint * star_core * twinkle * (0.42 + brightness * brightness * 2.35) * smoothstep(0.03, 0.22, dir.y);
    }

    let mw_plane = abs(dot(dir, normalize(vec3<f32>(0.55, 0.36, -0.75))));
    let mw_band = exp(-mw_plane * 5.8) * smoothstep(0.06, 0.35, dir.y);
    let mw_dust = 0.55 + 0.45 * sin(dir.x * 11.0 + dir.z * 9.0) * cos(dir.y * 13.0 - dir.x * 7.0);
    col += vec3<f32>(0.026, 0.036, 0.068) * mw_band * mw_dust;

    let az = atan2(dir.x, dir.z);
    let ribbon_y = 0.27 + 0.08 * sin(az * 2.3 + time_sec * 0.14) + 0.04 * cos(az * 5.1 - time_sec * 0.21);
    let band = exp(-pow((dir.y - ribbon_y) * 7.2, 2.0));
    let curtain = 0.5 + 0.5 * sin(az * 14.0 + time_sec * 0.45 + sin(az * 4.0) * 2.0);
    let north_mask = smoothstep(-0.28, 0.65, -dir.z);
    let aurora_col = mix(
        vec3<f32>(0.08, 0.92, 0.68),
        vec3<f32>(0.48, 0.28, 0.96),
        clamp((dir.y - 0.20) * 3.0, 0.0, 1.0)
    );
    col += aurora_col * band * curtain * north_mask * 0.34;

    return col * night_factor;
}

fn eval_lightning_dir(time_sec: f32) -> vec3<f32> {
    let cell = floor(time_sec * 0.25);
    let az = -0.78 + (hash31(vec3<f32>(cell, 13.7, 4.1)) - 0.5) * 1.4;
    return normalize(vec3<f32>(cos(az) * 0.86, 0.38, sin(az) * 0.86));
}

fn apply_weather_sky_mood(
    sky_in: vec3<f32>,
    dir: vec3<f32>,
    day_energy: f32,
    weather_params: vec4<f32>,
    time_sec: f32,
) -> vec3<f32> {
    let weather_kind = u32(clamp(round(weather_params.x), 0.0, 5.0));
    let intensity = clamp(weather_params.y, 0.0, 1.0);
    let lightning = clamp(weather_params.w, 0.0, 1.0);
    if intensity <= 0.001 && lightning <= 0.001 {
        return sky_in;
    }

    let up = clamp(dir.y, 0.0, 1.0);
    var col = sky_in;
    let l_scale = 0.035 + 0.965 * day_energy;

    if weather_kind == WEATHER_OVERCAST {
        let deck = mix(vec3<f32>(0.44, 0.50, 0.58), vec3<f32>(0.24, 0.30, 0.38), pow(up, 0.6)) * l_scale;
        col = mix(col, deck, intensity * 0.72);
    } else if weather_kind == WEATHER_RAIN {
        let rain_sky = mix(vec3<f32>(0.28, 0.34, 0.42), vec3<f32>(0.11, 0.15, 0.22), pow(up, 0.55)) * l_scale;
        col = mix(col, rain_sky, intensity * 0.80);
    } else if weather_kind == WEATHER_THUNDERSTORM {
        // Brooding slate-indigo storm sky; localize lightning into a dramatic directional flash cell + bolt streak!
        let storm_deck = mix(vec3<f32>(0.064, 0.082, 0.142), vec3<f32>(0.016, 0.024, 0.054), pow(up, 0.52)) * l_scale;
        let flash_dir = eval_lightning_dir(time_sec);
        let flash_cos = max(dot(dir, flash_dir), 0.0);
        let cloud_billow = 0.5 + 0.5 * sin(dir.x * 8.5 + time_sec * 0.25) * cos(dir.z * 7.5 - time_sec * 0.18);
        let flash_cell = (pow(flash_cos, 7.0) * 0.88 + pow(flash_cos, 34.0) * 1.95) * (0.55 + 0.45 * cloud_billow);
        let bolt_x = (dir.x - flash_dir.x) + sin(dir.y * 34.0 + time_sec * 4.0) * 0.014;
        let bolt_z = (dir.z - flash_dir.z) + cos(dir.y * 29.0 - time_sec * 3.0) * 0.014;
        let bolt_dist = length(vec2<f32>(bolt_x, bolt_z));
        let bolt_streak = smoothstep(0.022, 0.003, bolt_dist) * smoothstep(0.02, 0.14, dir.y) * smoothstep(0.68, 0.28, dir.y) * 2.4;
        let sheet_lightning = vec3<f32>(1.15, 1.42, 2.35) * lightning * (flash_cell + bolt_streak + 0.04 * smoothstep(0.05, 0.55, dir.y));
        col = mix(col, storm_deck, intensity * 0.94) + sheet_lightning;
    } else if weather_kind == WEATHER_SNOW {
        let snow_sky = mix(vec3<f32>(0.72, 0.80, 0.90), vec3<f32>(0.46, 0.56, 0.72), pow(up, 0.62)) * l_scale;
        col = mix(col, snow_sky, intensity * 0.78);
    } else if weather_kind == WEATHER_SANDSTORM {
        let dust_swirl = 0.5 + 0.5 * sin(dir.x * 5.0 + time_sec * 0.7) * cos(dir.z * 4.5 + dir.y * 8.0);
        let sand_sky = mix(vec3<f32>(0.96, 0.66, 0.34), vec3<f32>(0.54, 0.34, 0.18), pow(up, 0.58))
            * (0.88 + 0.22 * dust_swirl) * l_scale;
        col = mix(col, sand_sky, intensity * 0.86);
    }

    if lightning > 0.001 && weather_kind != WEATHER_THUNDERSTORM {
        let flash_dir = eval_lightning_dir(time_sec);
        let flash_cos = max(dot(dir, flash_dir), 0.0);
        col += vec3<f32>(0.75, 0.92, 1.48) * lightning * (0.08 + pow(flash_cos, 6.0) * 0.75);
    }
    return col;
}

fn eval_sky_hdr(
    dir: vec3<f32>,
    sun: vec3<f32>,
    time_sec: f32,
    weather_params: vec4<f32>,
    env_params: vec4<f32>,
    include_stars_and_disc: bool,
) -> vec3<f32> {
    let dim_id = u32(clamp(round(env_params.x), 0.0, 2.0));
    let weather_kind = u32(clamp(round(weather_params.x), 0.0, 5.0));
    let weather_intensity = clamp(weather_params.y, 0.0, 1.0);
    let lightning = clamp(weather_params.w, 0.0, 1.0);

    // --- Dimension 1: AETHERIUM (Luminous cerulean-pearl celestial sky & glowing cloud sea below) ---
    if dim_id == DIM_AETHERIUM {
        let sun_elev = clamp(sun.y, -0.35, 1.0);
        let golden = exp(-abs(sun_elev - 0.18) * 3.8);
        let up = clamp(dir.y, 0.0, 1.0);

        let zenith_aether = mix(vec3<f32>(0.10, 0.42, 0.92), vec3<f32>(0.22, 0.46, 0.88), golden * 0.45);
        let horizon_aether = mix(vec3<f32>(0.68, 0.90, 1.06), vec3<f32>(1.18, 0.94, 0.72), golden * 0.55);
        var sky = mix(horizon_aether, zenith_aether, pow(up, 0.52));

        // Luminous lower cloud-sea depth gradient below horizon: warm-pearl mist transitioning into pale-azure abyss
        let below = smoothstep(0.06, -0.26, dir.y);
        let down_depth = clamp(-dir.y, 0.0, 1.0);
        let cloud_wave = 0.5 + 0.5 * sin(dir.x * 11.0 + time_sec * 0.16) * cos(dir.z * 9.5 - time_sec * 0.13);
        let upper_pearl = mix(
            vec3<f32>(0.88, 0.96, 1.06),
            vec3<f32>(1.16, 1.12, 1.04),
            cloud_wave * 0.45 + golden * 0.35
        );
        let deep_azure = mix(
            vec3<f32>(0.32, 0.58, 0.92),
            vec3<f32>(0.54, 0.74, 0.98),
            cloud_wave * 0.42
        );
        let cloud_sea = mix(upper_pearl, deep_azure, pow(down_depth, 0.62));
        sky = mix(sky, cloud_sea, below);

        // Radiant celestial sun corona & shimmering high-altitude starlight motes
        let sun_cos = clamp(dot(dir, sun), -1.0, 1.0);
        let sun_pos = max(sun_cos, 0.0);
        let mie = (hg_phase(sun_cos, 0.66) * 0.65 + hg_phase(sun_cos, 0.25) * 0.35) * (0.34 + golden * 0.48);
        let disc = select(0.0, smoothstep(0.9988, 0.99965, sun_pos) * 7.8, include_stars_and_disc);
        let sun_tint = mix(vec3<f32>(1.14, 1.08, 0.96), vec3<f32>(1.68, 1.14, 0.62), golden * 0.7);
        let sun_att = weather_dim_factor(weather_kind, weather_intensity);
        sky += sun_tint * (mie + pow(sun_pos, 110.0) * 1.1 + disc) * sun_att;

        if include_stars_and_disc && dir.y > 0.18 {
            let mote_grid = floor(dir * 165.0);
            let rnd = hash31(mote_grid);
            if rnd > 0.990 {
                let tw = 0.5 + 0.5 * sin(time_sec * 2.4 + rnd * 50.0);
                sky += vec3<f32>(0.85, 0.96, 1.15) * tw * 0.45 * smoothstep(0.18, 0.62, dir.y);
            }
        }
        return apply_weather_sky_mood(sky, dir, 0.95, weather_params, time_sec);
    }

    // --- Dimension 2: UMBRA (Brooding obsidian-crimson vaulted abyssal haze + violet/cyan ambient) ---
    if dim_id == DIM_UMBRA {
        let up = clamp(dir.y, 0.0, 1.0);
        let down = clamp(-dir.y, 0.0, 1.0);
        let vault_obsidian = vec3<f32>(0.020, 0.012, 0.038);
        let crimson_band = vec3<f32>(0.24, 0.042, 0.068);
        let abyss_violet = vec3<f32>(0.055, 0.024, 0.105);
        let cyan_biolum = vec3<f32>(0.018, 0.065, 0.082);

        let horizon_glow = exp(-abs(dir.y) * 5.2);
        let swirl = 0.5 + 0.5 * sin(dir.x * 6.0 + dir.z * 5.0 + time_sec * 0.22) * cos(dir.z * 7.0 - dir.y * 8.0);
        var sky = mix(abyss_violet, vault_obsidian, pow(up, 0.55));
        sky = mix(sky, vec3<f32>(0.014, 0.008, 0.022), pow(down, 0.6));
        sky += crimson_band * horizon_glow * (0.68 + 0.42 * swirl);
        sky += cyan_biolum * (1.0 - up) * (0.35 + 0.35 * sin(dir.x * 4.0 - dir.z * 6.0));

        // Drifting incandescent volcanic ash embers in the abyssal vault
        if include_stars_and_disc {
            let ember_dir = normalize(vec3<f32>(dir.x, dir.y - fract(time_sec * 0.03) * 0.08, dir.z));
            let grid = floor(ember_dir * 130.0);
            let rnd = hash31(grid);
            if rnd > 0.988 {
                let pulse = 0.55 + 0.45 * sin(time_sec * 3.8 + rnd * 91.0);
                let ember_col = mix(vec3<f32>(1.45, 0.32, 0.12), vec3<f32>(0.55, 0.22, 1.35), fract(rnd * 23.0));
                sky += ember_col * pulse * 0.55;
            }
        }
        sky += vec3<f32>(0.72, 0.32, 1.15) * lightning * (0.4 + 0.6 * swirl);
        return sky;
    }

    // --- Dimension 0: OVERWORLD ---
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    // Tighter low-horizon sunrise/sunset warmth so mid-morning & daylight stay pure vivid cobalt-cerulean (Photos 1-4!)
    let sky_warm = exp(-abs(sun_elev - 0.10) * 6.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let night = 1.0 - smoothstep(-0.28, -0.02, sun_elev);

    // AgX-calibrated vivid luminous cobalt-cerulean daytime sky (Photos 1-4!)
    let zenith_day = vec3<f32>(0.022, 0.22, 1.48);
    let zenith_golden = mix(vec3<f32>(0.026, 0.21, 1.34), vec3<f32>(0.075, 0.12, 0.62), is_evening * 0.68);
    let zenith_sunset = vec3<f32>(0.44, 0.095, 0.32);
    let zenith_night = vec3<f32>(0.005, 0.011, 0.034);
    var zenith = mix(zenith_night, zenith_day, day);
    zenith = mix(zenith, zenith_golden, sky_warm * 0.64);
    zenith = mix(zenith, zenith_sunset, deep_sunset * 0.84);

    let horizon_day = vec3<f32>(0.22, 0.56, 1.24);
    let horizon_golden_cool = mix(vec3<f32>(0.22, 0.52, 1.18), vec3<f32>(0.42, 0.28, 0.72), is_evening * 0.68);
    let horizon_sunset_rose = vec3<f32>(1.18, 0.24, 0.44);
    let horizon_night = vec3<f32>(0.018, 0.032, 0.072);
    var horizon = mix(horizon_night, horizon_day, day);
    horizon = mix(horizon, horizon_golden_cool, sky_warm * 0.60);
    horizon = mix(horizon, horizon_sunset_rose, deep_sunset * 0.88);

    let dir_xz = normalize(vec2<f32>(dir.x, dir.z) + vec2<f32>(1e-5, 0.0));
    let sun_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let sun_hemi = smoothstep(-0.22, 0.86, dot(dir_xz, sun_xz));

    let warm_golden = mix(vec3<f32>(1.68, 0.88, 0.36), vec3<f32>(1.88, 0.68, 0.34), is_evening);
    horizon = mix(horizon, warm_golden, sky_warm * sun_hemi * 0.76);
    horizon = mix(horizon, vec3<f32>(2.15, 0.62, 0.28), deep_sunset * sun_hemi * 0.78);

    let up = clamp(dir.y, 0.0, 1.0);
    var rayleigh = mix(horizon, zenith, pow(up, 0.36));

    let low_band = exp(-up * 6.2) * (sky_warm * 0.58 + deep_sunset * 0.90) * (0.18 + 0.82 * sun_hemi);
    let band_col = mix(vec3<f32>(1.24, 0.58, 0.22), vec3<f32>(1.52, 0.36, 0.44), deep_sunset);
    rayleigh += band_col * low_band * 0.46;

    let clear_disc_mask = 1.0 - clamp(weather_intensity * select(0.95, 0.0, weather_kind == WEATHER_CLEAR), 0.0, 0.95);
    let sun_cos = clamp(dot(dir, sun), -1.0, 1.0);
    let sun_pos = max(sun_cos, 0.0);
    let sun_vis_power = max(day, deep_sunset * 0.62) * weather_dim_factor(weather_kind, weather_intensity);
    // Keep wide Mie scatter crisp & directional so daytime sky never washes dusty beige
    let mie_wide = (hg_phase(sun_cos, 0.76) * 0.68 + hg_phase(sun_cos, 0.34) * 0.24)
        * (0.12 + sky_warm * 0.62 + deep_sunset * 0.65) * sun_vis_power;
    let mie_aureole = pow(sun_pos, 38.0) * (0.42 + sky_warm * 0.58) * day * clear_disc_mask;
    let mie_corona = pow(sun_pos, 260.0) * (2.40 + golden * 1.25) * day * clear_disc_mask;
    let sun_disc = select(
        0.0,
        smoothstep(0.99915, 0.99972, sun_pos) * 10.5 * smoothstep(-0.02, 0.08, sun_elev) * clear_disc_mask,
        include_stars_and_disc
    );
    let sun_tint = mix(
        mix(vec3<f32>(1.18, 1.06, 0.90), vec3<f32>(1.72, 0.84, 0.36), sky_warm),
        vec3<f32>(1.96, 0.54, 0.34),
        deep_sunset * 0.75
    );
    let core_white_gold = mix(vec3<f32>(1.40, 1.32, 1.16), vec3<f32>(1.82, 1.28, 0.74), max(sky_warm, deep_sunset * 0.75));

    var moon_col = vec3<f32>(0.0);
    if include_stars_and_disc {
        let moon_dir = normalize(-sun);
        let moon_cos = max(dot(dir, moon_dir), 0.0);
        let moon_glow = pow(moon_cos, 42.0) * 0.19 * night * clear_disc_mask;
        let moon_disc = smoothstep(0.9993, 0.99972, moon_cos) * 1.65 * night * clear_disc_mask;
        moon_col = vec3<f32>(0.78, 0.86, 1.0) * (moon_glow + moon_disc);
    }

    var color = rayleigh + sun_tint * (mie_wide + mie_aureole) + moon_col;
    var star_occl = 0.0;
    var sun_cloud_trans = 1.0;
    if include_stars_and_disc {
        // Blend out clear-sky mackerel/cirrus & towering cumulus cleanly during heavy overcast/storm/sandstorm
        var cloud_sky_vis = 1.0;
        if weather_kind == WEATHER_OVERCAST || weather_kind == WEATHER_RAIN
            || weather_kind == WEATHER_THUNDERSTORM || weather_kind == WEATHER_SANDSTORM
        {
            cloud_sky_vis = 1.0 - smoothstep(0.08, 0.78, weather_intensity);
        } else if weather_kind == WEATHER_SNOW {
            cloud_sky_vis = 1.0 - weather_intensity * 0.65;
        }

        let wind_str = clamp(env_params.y, 0.25, 2.0);
        let hor_cumulus = eval_horizon_cumulus(
            dir,
            sun,
            time_sec,
            wind_str,
            day,
            golden,
            deep_sunset,
            night,
            sun_pos,
            cloud_sky_vis,
        );

        // Skip upper dome mackerel/cirrus if completely occluded by dense horizon cumulus
        if hor_cumulus.a < 0.96 && dir.y > 0.035 && cloud_sky_vis > 0.01 {
            let tapestry = eval_sky_mackerel_cirrus(
                dir,
                sun,
                time_sec,
                wind_str,
                day,
                sky_warm,
                deep_sunset,
                night,
                sun_pos,
                cloud_sky_vis,
            );
            color = mix(color, tapestry.rgb, tapestry.a);
            star_occl = max(star_occl, tapestry.a * 0.85);
            // Sun core blazes vividly through thin high-altitude cirrus/mackerel wisps (Photos 1 & 3!)
            sun_cloud_trans *= 1.0 - tapestry.a * 0.35;
        }

        if hor_cumulus.a > 0.002 {
            // Subtle atmospheric aerial blend restricted to the very lowest horizon base (zero muddying!)
            let base_haze = (1.0 - smoothstep(0.008, 0.065, dir.y)) * 0.16;
            let cum_col = mix(hor_cumulus.rgb, horizon, base_haze);
            color = mix(color, cum_col, hor_cumulus.a);
            star_occl = max(star_occl, hor_cumulus.a * 0.95);
            sun_cloud_trans *= 1.0 - hor_cumulus.a * 0.92;
        }

        color += eval_stars_and_aurora(dir, night * clear_disc_mask, time_sec) * (1.0 - star_occl);
    }
    color += core_white_gold * (mie_corona + sun_disc) * sun_cloud_trans;

    let below_h = smoothstep(0.0, -0.24, dir.y);
    let ground_haze = mix(horizon * 0.62, vec3<f32>(0.016, 0.026, 0.050), night);
    color = mix(color, ground_haze, below_h);

    return apply_weather_sky_mood(color, dir, max(day, deep_sunset * 0.75), weather_params, time_sec);
}

fn eval_horizon_fog_hdr(
    dir: vec3<f32>,
    sun: vec3<f32>,
    weather_params: vec4<f32>,
    env_params: vec4<f32>,
) -> vec3<f32> {
    let flat_dir = normalize(vec3<f32>(dir.x, max(dir.y * 0.18, 0.01), dir.z));
    return eval_sky_hdr(flat_dir, sun, 0.0, weather_params, env_params, false);
}

fn eval_cloud_shadow_factor(
    world_pos: vec3<f32>,
    sun: vec3<f32>,
    time_sec: f32,
    cloud_y: f32,
    weather_params: vec4<f32>,
    env_params: vec4<f32>,
) -> f32 {
    let dim_id = u32(clamp(round(env_params.x), 0.0, 2.0));
    if dim_id == DIM_UMBRA {
        return 1.0;
    }
    if sun.y <= 0.06 || world_pos.y > cloud_y - 2.0 {
        return 1.0;
    }
    let t_cloud = (cloud_y - world_pos.y) / max(sun.y, 0.14);
    let wind_speed = 1.4 * clamp(env_params.y, 0.25, 2.0);
    let drift = time_sec * wind_speed;
    let p = world_pos.xz + sun.xz * t_cloud - vec2<f32>(drift, drift * 0.35);
    let q = p * 0.011;
    let c1 = sin(q.x * 1.3 + cos(q.y * 1.1)) * cos(q.y * 1.2 - sin(q.x * 0.8));
    let c2 = sin(q.x * 2.7 - q.y * 2.1) * 0.45;
    let weather_kind = u32(clamp(round(weather_params.x), 0.0, 5.0));
    let intensity = clamp(weather_params.y, 0.0, 1.0);
    let weather_cover = select(
        0.0,
        intensity * 0.55,
        weather_kind == WEATHER_OVERCAST || weather_kind == WEATHER_RAIN || weather_kind == WEATHER_THUNDERSTORM
    );
    let density = clamp(smoothstep(0.22, 0.82, c1 + c2) + weather_cover, 0.0, 1.0);
    return mix(1.0, 0.66, density);
}

fn eval_underwater_fog_color(
    view_dir: vec3<f32>,
    sun: vec3<f32>,
    weather_params: vec4<f32>,
    env_params: vec4<f32>,
    underwater_params: vec4<f32>,
) -> vec3<f32> {
    let atm = eval_atmosphere_state(sun, weather_params, env_params);
    let is_swamp = underwater_params.x > 1.5;
    let eye_depth = clamp(underwater_params.y, 0.0, 48.0);
    let up_t = clamp(view_dir.y * 0.5 + 0.5, 0.0, 1.0);
    let depth_att = exp(-eye_depth * select(0.052, 0.105, is_swamp));
    let light_scale = clamp(atm.light_energy + atm.moon_energy * 0.14, 0.0, 1.0);

    var shallow_col = select(
        vec3<f32>(0.048, 0.34, 0.44),
        vec3<f32>(0.040, 0.132, 0.068),
        is_swamp
    );
    var deep_col = select(
        vec3<f32>(0.008, 0.064, 0.140),
        vec3<f32>(0.012, 0.042, 0.022),
        is_swamp
    );
    if atm.dim_id == DIM_AETHERIUM {
        shallow_col = vec3<f32>(0.095, 0.48, 0.62);
        deep_col = vec3<f32>(0.020, 0.145, 0.295);
    } else if atm.dim_id == DIM_UMBRA {
        shallow_col = vec3<f32>(0.048, 0.026, 0.105);
        deep_col = vec3<f32>(0.014, 0.008, 0.036);
    }

    let base_col = mix(deep_col, shallow_col, pow(up_t, 0.85));
    let dim_lit = select(0.025 + 0.975 * light_scale, 0.85, atm.dim_id == DIM_UMBRA);
    return base_col * dim_lit * (0.26 + 0.74 * depth_att);
}

fn apply_underwater_medium(
    lit_in: vec3<f32>,
    world_pos: vec3<f32>,
    cam_pos: vec3<f32>,
    view_dir: vec3<f32>,
    dist: f32,
    sun: vec3<f32>,
    weather_params: vec4<f32>,
    env_params: vec4<f32>,
    underwater_params: vec4<f32>,
    time_sec: f32,
    caustic_up: f32,
) -> vec3<f32> {
    let atm = eval_atmosphere_state(sun, weather_params, env_params);
    let is_swamp = underwater_params.x > 1.5;
    let eye_depth = clamp(underwater_params.y, 0.0, 48.0);
    let surface_y = cam_pos.y + eye_depth;

    // If a surface sits above the waterline while camera is submerged, absorb only the underwater ray segment
    var water_dist = dist;
    if world_pos.y > surface_y + 0.05 && view_dir.y > 0.01 {
        water_dist = min(dist, max((surface_y - cam_pos.y) / max(view_dir.y, 0.02), 0.0));
    }

    var col = lit_in;
    // Subtle animated depth-attenuated seabed caustic tint on upward-facing submerged geometry
    if caustic_up > 0.01 && !is_swamp && world_pos.y <= surface_y + 0.25 {
        let sub_y = max(surface_y - world_pos.y, 0.0);
        let proj = world_pos.xz - atm.eff_sun.xz * (sub_y / max(atm.eff_sun.y, 0.30)) * 0.28;
        let c1 = sin(proj.x * 1.45 + proj.y * 0.95 + time_sec * 1.65)
            * cos(proj.x * 0.85 - proj.y * 1.55 - time_sec * 1.35);
        let c2 = sin(proj.x * 2.35 - proj.y * 1.95 - time_sec * 1.90)
            * cos(proj.x * 1.75 + proj.y * 2.25 + time_sec * 1.45);
        let ridge = pow(clamp(1.0 - abs(c1 + c2 * 0.65), 0.0, 1.0), 3.4);
        let c_depth_att = exp(-sub_y * 0.105) * (1.0 - smoothstep(14.0, 44.0, water_dist));
        let c_light = max(atm.direct_sun_energy, atm.moon_energy * 0.20);
        let c_tint = mix(
            vec3<f32>(0.38, 0.96, 1.06),
            vec3<f32>(1.18, 0.88, 0.56),
            max(atm.golden, atm.deep_sunset) * 0.65
        );
        col += (col * 0.62 + vec3<f32>(0.05, 0.14, 0.16)) * c_tint * ridge * c_depth_att * c_light * caustic_up * 0.92;
    }

    let sigma = select(
        vec3<f32>(0.155, 0.050, 0.032),
        vec3<f32>(0.320, 0.175, 0.260),
        is_swamp
    );
    let trans = exp(-water_dist * sigma);
    let uw_fog = eval_underwater_fog_color(view_dir, sun, weather_params, env_params, underwater_params);
    let absorbed = col * trans + uw_fog * (vec3<f32>(1.0) - trans);
    let far_t = smoothstep(select(22.0, 9.0, is_swamp), select(66.0, 26.0, is_swamp), water_dist);
    return mix(absorbed, uw_fog, far_t * 0.94);
}

fn apply_unified_fog(
    lit_in: vec3<f32>,
    world_pos: vec3<f32>,
    cam_pos: vec3<f32>,
    view_dir: vec3<f32>,
    dist: f32,
    sun: vec3<f32>,
    fog_params: vec4<f32>,
    volumetric_params: vec4<f32>,
    weather_params: vec4<f32>,
    env_params: vec4<f32>,
    underwater_params: vec4<f32>,
    time_sec: f32,
    caustic_up: f32,
    air_open: f32,
    is_iso: bool,
) -> vec3<f32> {
    if underwater_params.x > 0.5 && !is_iso {
        return apply_underwater_medium(
            lit_in,
            world_pos,
            cam_pos,
            view_dir,
            dist,
            sun,
            weather_params,
            env_params,
            underwater_params,
            time_sec,
            caustic_up,
        );
    }
    let dim_id = u32(clamp(round(env_params.x), 0.0, 2.0));
    let weather_kind = u32(clamp(round(weather_params.x), 0.0, 5.0));
    let weather_intensity = clamp(weather_params.y, 0.0, 1.0);
    let extra_fog = clamp(env_params.z, 0.0, 1.0);

    // Compress fog distance dynamically during thick weather (Rain/Thunder/Snow/Sandstorm)
    var weather_fog_scale = 1.0 - extra_fog * 0.46;
    if weather_kind == WEATHER_SANDSTORM {
        weather_fog_scale = min(weather_fog_scale, 1.0 - weather_intensity * 0.62);
    } else if weather_kind == WEATHER_SNOW || weather_kind == WEATHER_THUNDERSTORM {
        weather_fog_scale = min(weather_fog_scale, 1.0 - weather_intensity * 0.48);
    } else if weather_kind == WEATHER_RAIN {
        weather_fog_scale = min(weather_fog_scale, 1.0 - weather_intensity * 0.36);
    }
    weather_fog_scale = clamp(weather_fog_scale, 0.25, 1.0);

    let fog_start = fog_params.x * weather_fog_scale;
    let fog_end = max(fog_params.y * weather_fog_scale, fog_start + 36.0);
    let fog_t = smoothstep(fog_start, fog_end, dist);
    let iso_edge_fog = smoothstep(fog_start * 1.15, fog_end * 1.30, dist) * 0.06;
    let fog_strength = select(pow(fog_t, 1.75) * 0.985, iso_edge_fog, is_iso);

    // --- Dimension 2: UMBRA abyssal fog ---
    if dim_id == DIM_UMBRA {
        let umbra_fog_col = eval_horizon_fog_hdr(view_dir, sun, weather_params, env_params);
        let umbra_near = select((1.0 - exp(-max(dist - 12.0, 0.0) * (0.0075 + extra_fog * 0.006))) * 0.68, 0.04, is_iso);
        var out_col = mix(lit_in, umbra_fog_col, clamp(umbra_near, 0.0, 0.72));
        return mix(out_col, umbra_fog_col, fog_strength);
    }

    // --- Dimension 1: AETHERIUM cloud-sea mist & celestial perspective ---
    if dim_id == DIM_AETHERIUM {
        let aether_fog_col = eval_horizon_fog_hdr(view_dir, sun, weather_params, env_params);
        var out_col = lit_in;
        if !is_iso && dist > 18.0 {
            let cloud_sea_band = exp(-max(world_pos.y - 8.0, 0.0) * 0.032) * 0.48;
            let density = (0.0012 + extra_fog * 0.0045) * (0.35 + cloud_sea_band);
            let mist = clamp((1.0 - exp(-max(dist - 18.0, 0.0) * density)) * 0.58 * air_open, 0.0, 0.58);
            let pearl_mist = mix(vec3<f32>(0.62, 0.84, 1.02), vec3<f32>(1.04, 1.02, 0.98), cloud_sea_band);
            out_col = mix(out_col, pearl_mist, mist);
        }
        return mix(out_col, aether_fog_col, fog_strength);
    }

    // --- Dimension 0: OVERWORLD ---
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.78);

    let underground = smoothstep(4.0, -24.0, cam_pos.y);
    let deep_mantle = smoothstep(-145.0, -205.0, cam_pos.y);
    let cavern_haze_col = mix(vec3<f32>(0.012, 0.020, 0.036), vec3<f32>(0.038, 0.014, 0.016), deep_mantle);
    let fog_color = mix(eval_horizon_fog_hdr(view_dir, sun, weather_params, env_params), cavern_haze_col, underground);

    var final_hdr = lit_in;

    if is_iso {
        let sea_level = volumetric_params.z;
        let iso_depth = smoothstep(320.0, 560.0, dist);
        let iso_low = exp(-max(world_pos.y - sea_level, 0.0) * 0.045);
        let iso_mist = iso_depth * (0.025 + 0.055 * iso_low);
        let iso_tint = mix(
            vec3<f32>(0.016, 0.028, 0.056),
            mix(vec3<f32>(0.16, 0.28, 0.48), vec3<f32>(0.24, 0.20, 0.42), max(golden, deep_sunset) * 0.65),
            light_energy
        );
        final_hdr = mix(final_hdr, iso_tint, clamp(iso_mist, 0.0, 0.09));
    } else if dist > 16.0 {
        if underground > 0.5 {
            let cave_fog = (1.0 - exp(-max(dist - 16.0, 0.0) * 0.0085)) * 0.62 * underground;
            final_hdr = mix(final_hdr, cavern_haze_col, clamp(cave_fog, 0.0, 0.68));
        } else {
            let sea_level = volumetric_params.z;
            let h_ref = sea_level + 4.0;
            let k_falloff = 0.019;
            let y0 = max(cam_pos.y - h_ref, -10.0);
            let y1 = max(world_pos.y - h_ref, -10.0);
            let dy = y1 - y0;
            let h_integral = select(
                (exp(-k_falloff * y0) - exp(-k_falloff * y1)) / (k_falloff * dy),
                exp(-k_falloff * y0),
                abs(dy) < 0.05
            );
            let valley_pool = clamp(h_integral, 0.0, 1.35);
            let low_floor_boost = exp(-max(world_pos.y - (sea_level + 8.0), 0.0) * 0.025) * 0.35;
            let weather_density_add = extra_fog * 0.0068 + select(0.0, weather_intensity * 0.0082, weather_kind == WEATHER_SANDSTORM);
            let base_density = mix(0.00145, 0.00215, max(golden, deep_sunset * 0.8))
                * (0.28 + 0.72 * valley_pool + low_floor_boost)
                + weather_density_add;
            let mist_cap = mix(0.56, 0.86, clamp(extra_fog + weather_intensity * 0.65, 0.0, 1.0));
            var aerial_t = (1.0 - exp(-max(dist - 16.0, 0.0) * base_density)) * mist_cap;

            let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.11), sun.z));
            let sun_cos = clamp(dot(view_dir, eff_sun), -1.0, 1.0);
            let sun_forward = pow(max(sun_cos, 0.0), 2.2);
            let mie_shaft = (hg_phase(sun_cos, 0.74) * 0.68 + hg_phase(sun_cos, 0.34) * 0.34)
                * light_energy * weather_dim_factor(weather_kind, weather_intensity);

            let cool_mist_day = vec3<f32>(0.36, 0.56, 0.86);
            let cool_mist_golden = mix(vec3<f32>(0.34, 0.52, 0.82), vec3<f32>(0.42, 0.34, 0.66), is_evening * 0.62);
            let mist_sunset = vec3<f32>(0.82, 0.24, 0.46);
            var valley_mist_col = mix(vec3<f32>(0.015, 0.026, 0.058), cool_mist_day, day);
            valley_mist_col = mix(valley_mist_col, cool_mist_golden, golden * 0.52);
            valley_mist_col = mix(valley_mist_col, mist_sunset, deep_sunset * 0.84);
            // Warm sunlit honey-gold forest mist in sunward valleys while anti-sun stays crisp cobalt-blue
            let honey_valley = mix(vec3<f32>(0.96, 0.84, 0.58), vec3<f32>(1.48, 0.94, 0.46), golden) * day;
            valley_mist_col = mix(
                valley_mist_col,
                honey_valley,
                sun_forward * (0.28 + golden * 0.34) * weather_dim_factor(weather_kind, weather_intensity)
            );

            // Tint aerial mist by active weather (keep storm mist brooding slate-indigo with localized flash scatter)
            if weather_kind == WEATHER_SANDSTORM {
                valley_mist_col = mix(valley_mist_col, vec3<f32>(0.86, 0.58, 0.28) * (0.06 + 0.94 * light_energy), weather_intensity * 0.88);
            } else if weather_kind == WEATHER_SNOW {
                valley_mist_col = mix(valley_mist_col, vec3<f32>(0.68, 0.76, 0.88) * (0.06 + 0.94 * light_energy), weather_intensity * 0.82);
            } else if weather_kind == WEATHER_RAIN {
                let flash_dir = eval_lightning_dir(time_sec);
                let flash_scatter = pow(max(dot(view_dir, flash_dir), 0.0), 5.0);
                valley_mist_col = mix(valley_mist_col, vec3<f32>(0.22, 0.27, 0.36) * (0.06 + 0.94 * light_energy), weather_intensity * 0.78);
                valley_mist_col += vec3<f32>(0.42, 0.54, 0.86) * weather_params.w * (0.06 + 0.34 * flash_scatter);
            } else if weather_kind == WEATHER_THUNDERSTORM {
                let flash_dir = eval_lightning_dir(time_sec);
                let flash_scatter = pow(max(dot(view_dir, flash_dir), 0.0), 5.0);
                valley_mist_col = mix(valley_mist_col, vec3<f32>(0.082, 0.106, 0.175) * (0.06 + 0.94 * light_energy), weather_intensity * 0.88);
                valley_mist_col += vec3<f32>(0.48, 0.62, 1.05) * weather_params.w * (0.05 + 0.42 * flash_scatter);
            }

            let golden_shaft_col = mix(
                mix(vec3<f32>(1.42, 1.14, 0.66), vec3<f32>(2.05, 1.08, 0.42), golden),
                vec3<f32>(2.08, 0.62, 0.38),
                deep_sunset * 0.78
            );
            let aerial_col = mix(
                valley_mist_col + golden_shaft_col * mie_shaft * (0.28 + golden * 0.76 + deep_sunset * 0.62),
                cavern_haze_col,
                underground
            );

            // Crisp contrast guard: suppress milky veil inside shadowed interiors/canopy caves while keeping sunlit valleys airy
            let open_gate = smoothstep(0.14, 0.74, air_open);
            let near_ramp = smoothstep(16.0, 38.0, dist);
            aerial_t *= open_gate * near_ramp;
            final_hdr = mix(final_hdr, aerial_col, clamp(aerial_t, 0.0, mist_cap));
        }
    }

    return mix(final_hdr, fog_color, fog_strength);
}
