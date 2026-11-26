// Shader de nubes voxelizadas macro (16×16) en HDR lineal (Reversed-Z, y ≈ 228..232):
// - Volumen escultórico con cimas bañadas en sol cálido, bases frescas índigo-lavanda,
//   teñido dramático rosa-coral en atardecer 18:45 y borde luminoso Mie hacia el sol.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    fog_params: vec4<f32>,
    render_flags: vec4<f32>,
    volumetric_params: vec4<f32>,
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
    let drift = frame.camera_pos.w * 1.4;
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
    let sun_elev = clamp(sun.y, -0.45, 1.0);
    let is_evening = smoothstep(0.15, -0.25, sun.x);
    let day = smoothstep(-0.14, 0.24, sun_elev);
    let golden = exp(-abs(sun_elev - 0.18) * 4.4);
    let deep_sunset = exp(-pow((sun_elev + 0.08) / 0.17, 2.0)) * (0.45 + 0.55 * is_evening);
    let light_energy = max(day, deep_sunset * 0.78);

    let n = normalize(in.normal);
    let eff_sun = normalize(vec3<f32>(sun.x, max(sun.y, 0.10), sun.z));
    let direct_ndl = max(dot(n, eff_sun), 0.0);
    let wrap_ndl = clamp(dot(n, eff_sun) * 0.55 + 0.45, 0.0, 1.0);
    let top_mask = smoothstep(-0.25, 0.85, n.y);
    let side_mask = 1.0 - abs(n.y);
    let lit_factor = clamp(direct_ndl * 0.58 + top_mask * 0.36 + wrap_ndl * side_mask * 0.28, 0.0, 1.0);

    var top_color = mix(vec3<f32>(1.56, 1.54, 1.48), vec3<f32>(2.36, 1.38, 0.80), golden);
    top_color = mix(top_color, vec3<f32>(2.25, 0.68, 0.48), deep_sunset * 0.82);
    top_color *= 0.04 + 0.96 * light_energy;

    var under_color = mix(vec3<f32>(0.46, 0.58, 0.84), vec3<f32>(0.54, 0.42, 0.68), golden);
    under_color = mix(under_color, vec3<f32>(0.48, 0.16, 0.36), deep_sunset * 0.85);
    under_color *= 0.04 + 0.96 * light_energy;

    var col = mix(under_color, top_color, lit_factor);

    let view_dir = normalize(in.world_pos - frame.camera_pos.xyz);
    let v_dot_sun = max(dot(view_dir, eff_sun), 0.0);
    let silver_tight = pow(v_dot_sun, 8.0) * (0.48 + golden * 0.90 + deep_sunset * 0.80);
    let silver_wide = pow(v_dot_sun, 2.8) * (0.22 + golden * 0.44 + deep_sunset * 0.42);
    let rim_mask = 0.42 + 0.58 * side_mask + 0.34 * max(-n.y, 0.0);
    let sun_tint = mix(
        mix(vec3<f32>(1.12, 1.02, 0.88), vec3<f32>(1.88, 0.90, 0.40), golden),
        vec3<f32>(2.05, 0.58, 0.42),
        deep_sunset * 0.80
    );
    col += sun_tint * (silver_tight + silver_wide) * rim_mask * light_energy;

    // Fusión atmosférica extendida para mundos altos (y ≈ 230) y horizontes LOD4 de 1.5-2.2 km
    let dist = length(in.world_pos.xz - frame.camera_pos.xz);
    let fade = 1.0 - smoothstep(460.0, 1280.0, dist);
    if fade <= 0.01 {
        discard;
    }

    var horizon_tint = mix(
        vec3<f32>(0.02, 0.035, 0.075),
        mix(vec3<f32>(0.42, 0.68, 0.96), vec3<f32>(1.56, 0.78, 0.40), golden * smoothstep(0.05, 0.85, v_dot_sun)),
        day
    );
    horizon_tint = mix(horizon_tint, vec3<f32>(1.18, 0.28, 0.44), deep_sunset * 0.82);
    let aerial_fade = smoothstep(340.0, 1180.0, dist) * 0.52;
    col = mix(col, horizon_tint, aerial_fade);

    return vec4<f32>(col, fade * 0.94);
}
