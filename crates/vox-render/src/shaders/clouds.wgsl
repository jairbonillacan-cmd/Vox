// Macro 16x16 voxel clouds shader in linear HDR (Reversed-Z, Vox Engine v4).
// Imports unified vox::atmosphere so clouds adapt seamlessly to Overworld, Aetherium, and Weather moods.

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    eval_horizon_fog_hdr,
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

    if atm.dim_id == DIM_UMBRA {
        discard;
    }

    let n = normalize(in.normal);
    let eff_sun = atm.eff_sun;
    let direct_ndl = max(dot(n, eff_sun), 0.0);
    let wrap_ndl = clamp(dot(n, eff_sun) * 0.55 + 0.45, 0.0, 1.0);
    let top_mask = smoothstep(-0.25, 0.85, n.y);
    let side_mask = 1.0 - abs(n.y);
    let lit_factor = clamp(direct_ndl * 0.58 + top_mask * 0.36 + wrap_ndl * side_mask * 0.28, 0.0, 1.0);

    var top_color = mix(vec3<f32>(1.56, 1.54, 1.48), vec3<f32>(2.36, 1.38, 0.80), atm.golden);
    top_color = mix(top_color, vec3<f32>(2.25, 0.68, 0.48), atm.deep_sunset * 0.82);
    if atm.dim_id == DIM_AETHERIUM {
        top_color = vec3<f32>(1.78, 1.84, 1.94);
    }
    top_color *= 0.04 + 0.96 * atm.light_energy;

    var under_color = mix(vec3<f32>(0.46, 0.58, 0.84), vec3<f32>(0.54, 0.42, 0.68), atm.golden);
    under_color = mix(under_color, vec3<f32>(0.48, 0.16, 0.36), atm.deep_sunset * 0.85);
    if atm.dim_id == DIM_AETHERIUM {
        under_color = vec3<f32>(0.68, 0.86, 1.04);
    }
    under_color *= 0.04 + 0.96 * atm.light_energy;

    // Darken storm clouds & illuminate underside with lightning flashes
    if atm.weather_kind == WEATHER_OVERCAST || atm.weather_kind == WEATHER_RAIN {
        top_color = mix(top_color, top_color * 0.55, atm.weather_intensity);
        under_color = mix(under_color, vec3<f32>(0.16, 0.19, 0.25) * (0.1 + 0.9 * atm.light_energy), atm.weather_intensity * 0.8);
    } else if atm.weather_kind == WEATHER_THUNDERSTORM {
        top_color = mix(top_color, vec3<f32>(0.22, 0.25, 0.34) * (0.1 + 0.9 * atm.light_energy), atm.weather_intensity * 0.88);
        under_color = mix(under_color, vec3<f32>(0.06, 0.075, 0.12) * (0.1 + 0.9 * atm.light_energy), atm.weather_intensity * 0.92);
        under_color += vec3<f32>(1.55, 1.75, 2.45) * atm.lightning_flash * (0.5 + 0.5 * max(-n.y, 0.0));
    }

    var col = mix(under_color, top_color, lit_factor);

    let view_dir = normalize(in.world_pos - frame.camera_pos.xyz);
    let v_dot_sun = max(dot(view_dir, eff_sun), 0.0);
    let silver_tight = pow(v_dot_sun, 8.0) * (0.48 + atm.golden * 0.90 + atm.deep_sunset * 0.80);
    let silver_wide = pow(v_dot_sun, 2.8) * (0.22 + atm.golden * 0.44 + atm.deep_sunset * 0.42);
    let rim_mask = 0.42 + 0.58 * side_mask + 0.34 * max(-n.y, 0.0);
    col += atm.sun_color * 0.36 * (silver_tight + silver_wide) * rim_mask;

    let dist = length(in.world_pos.xz - frame.camera_pos.xz);
    let fade = 1.0 - smoothstep(460.0, 1280.0, dist);
    if fade <= 0.01 {
        discard;
    }

    let horizon_tint = eval_horizon_fog_hdr(view_dir, sun, frame.weather_params, frame.env_params);
    let aerial_fade = smoothstep(340.0, 1180.0, dist) * 0.52;
    col = mix(col, horizon_tint, aerial_fade);

    return vec4<f32>(col, fade * 0.94);
}
