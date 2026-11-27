// Macro 16x16 voxel clouds shader in linear HDR (Reversed-Z, Vox Engine v4).
// Imports unified vox::atmosphere so clouds adapt seamlessly to Overworld, Aetherium, and Weather moods.

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    eval_horizon_fog_hdr,
    eval_lightning_dir,
    DIM_AETHERIUM,
    DIM_UMBRA,
    WEATHER_OVERCAST,
    WEATHER_RAIN,
    WEATHER_THUNDERSTORM,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let wind_speed = 1.4 * clamp(frame.env_params.y, 0.25, 2.0);
    let drift = frame.camera_pos.w * wind_speed;
    let wp = vec3<f32>(v.pos.x + drift, v.pos.y, v.pos.z + drift * 0.35);

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.normal = v.normal;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);

    if atm.dim_id == DIM_UMBRA || frame.underwater_params.x > 0.5 {
        discard;
    }

    let n = normalize(in.normal);
    let eff_sun = atm.eff_sun;
    let direct_ndl = max(dot(n, eff_sun), 0.0);
    let wrap_ndl = clamp(dot(n, eff_sun) * 0.55 + 0.45, 0.0, 1.0);
    let top_mask = smoothstep(-0.25, 0.85, n.y);
    let side_mask = 1.0 - abs(n.y);
    let lit_factor = clamp(direct_ndl * 0.58 + top_mask * 0.36 + wrap_ndl * side_mask * 0.28, 0.0, 1.0);
    let view_dir = normalize(in.world_pos - frame.camera_pos.xyz);

    // Modulate cloud brightness floor by day + moonlight so midnight clouds NEVER glow bright white!
    let cloud_energy = clamp(atm.light_energy + atm.moon_energy * 0.14, 0.0, 1.0);
    let night_cloud_top = vec3<f32>(0.016, 0.025, 0.052) * (0.45 + 0.85 * atm.moon_energy);
    let night_cloud_under = vec3<f32>(0.007, 0.012, 0.028) * (0.45 + 0.75 * atm.moon_energy);

    var top_color = mix(vec3<f32>(1.62, 1.56, 1.46), vec3<f32>(2.48, 1.48, 0.86), atm.golden);
    top_color = mix(top_color, vec3<f32>(2.28, 0.74, 0.50), atm.deep_sunset * 0.82);
    if atm.dim_id == DIM_AETHERIUM {
        top_color = vec3<f32>(1.78, 1.84, 1.94);
    }
    top_color = mix(night_cloud_top, top_color, atm.light_energy);

    var under_color = mix(vec3<f32>(0.50, 0.62, 0.90), vec3<f32>(0.58, 0.46, 0.76), atm.golden);
    under_color = mix(under_color, vec3<f32>(0.48, 0.18, 0.40), atm.deep_sunset * 0.85);
    if atm.dim_id == DIM_AETHERIUM {
        under_color = vec3<f32>(0.68, 0.86, 1.04);
    }
    under_color = mix(night_cloud_under, under_color, atm.light_energy);

    // Darken storm clouds & localize lightning flash into dramatic directional storm-cell rims
    let storm_luma = 0.012 + 0.988 * cloud_energy;
    if atm.weather_kind == WEATHER_OVERCAST || atm.weather_kind == WEATHER_RAIN {
        top_color = mix(top_color, top_color * 0.55, atm.weather_intensity);
        under_color = mix(under_color, vec3<f32>(0.15, 0.18, 0.24) * storm_luma, atm.weather_intensity * 0.82);
    } else if atm.weather_kind == WEATHER_THUNDERSTORM {
        let flash_dir = eval_lightning_dir(frame.camera_pos.w);
        let flash_zone = pow(max(dot(view_dir, flash_dir), 0.0), 4.5);
        top_color = mix(top_color, vec3<f32>(0.15, 0.18, 0.27) * storm_luma, atm.weather_intensity * 0.90);
        under_color = mix(under_color, vec3<f32>(0.042, 0.054, 0.095) * storm_luma, atm.weather_intensity * 0.94);
        under_color += vec3<f32>(0.95, 1.18, 1.85) * atm.lightning_flash * (0.04 + 0.82 * flash_zone) * (0.35 + 0.65 * max(-n.y, 0.0));
    }

    var col = mix(under_color, top_color, lit_factor);

    let v_dot_sun = max(dot(view_dir, eff_sun), 0.0);
    let silver_tight = pow(v_dot_sun, 8.0) * (0.52 + atm.golden * 1.08 + atm.deep_sunset * 0.88);
    let silver_wide = pow(v_dot_sun, 2.8) * (0.24 + atm.golden * 0.54 + atm.deep_sunset * 0.46);
    let rim_mask = 0.40 + 0.64 * side_mask + 0.34 * max(-n.y, 0.0);
    let warm_rim_tint = mix(vec3<f32>(1.04, 0.98, 0.90), vec3<f32>(1.28, 0.92, 0.62), max(atm.golden, atm.deep_sunset * 0.8));
    col += atm.sun_color * warm_rim_tint * 0.38 * (silver_tight + silver_wide) * rim_mask;
    if atm.moon_energy > 0.02 {
        let v_dot_moon = max(dot(view_dir, atm.moon_dir), 0.0);
        col += atm.moon_color * (pow(v_dot_moon, 9.0) * 0.26 + pow(v_dot_moon, 3.0) * 0.08) * rim_mask;
    }

    let dist = length(in.world_pos.xz - frame.camera_pos.xz);
    let fade = 1.0 - smoothstep(420.0, 1240.0, dist);
    if fade <= 0.01 {
        discard;
    }

    let horizon_tint = eval_horizon_fog_hdr(view_dir, sun, frame.weather_params, frame.env_params);
    let aerial_fade = smoothstep(320.0, 1140.0, dist) * 0.58;
    col = mix(col, horizon_tint, aerial_fade);

    return vec4<f32>(col, fade * 0.88);
}
