// Shader de nubes voxelizadas macro (16×16) en HDR lineal (Reversed-Z):
// - Volumen escultórico con cimas bañadas en luz cálida, bases frescas azul-lavanda
//   y borde luminoso dorado/plateado (forward scattering Mie) mirando hacia el sol.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    fog_params: vec4<f32>,
    render_flags: vec4<f32>,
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
    let day = smoothstep(-0.10, 0.26, sun.y);
    let golden = exp(-abs(sun.y - 0.14) * 5.0);

    let n = normalize(in.normal);
    let direct_ndl = max(dot(n, sun), 0.0);
    let wrap_ndl = clamp(dot(n, sun) * 0.55 + 0.45, 0.0, 1.0);
    let top_mask = smoothstep(-0.25, 0.85, n.y);
    let side_mask = 1.0 - abs(n.y);
    let lit_factor = clamp(direct_ndl * 0.58 + top_mask * 0.36 + wrap_ndl * side_mask * 0.28, 0.0, 1.0);

    // Contraste escultórico luminoso y limpio: cimas marfil-albaricoque bañadas en sol vs bases cálidas azul-periwinkle (cero losas grises apagadas)
    let top_color = mix(vec3<f32>(1.62, 1.58, 1.50), vec3<f32>(2.48, 1.56, 0.86), golden) * (0.04 + 0.96 * day);
    let under_color = mix(vec3<f32>(0.48, 0.62, 0.88), vec3<f32>(0.68, 0.54, 0.72), golden) * (0.04 + 0.96 * day);
    var col = mix(under_color, top_color, lit_factor);

    // Borde solar dorado vibrante (sun-rim / silver-lining Mie) en aristas laterales e inferiores mirando hacia el sol
    let view_dir = normalize(in.world_pos - frame.camera_pos.xyz);
    let v_dot_sun = max(dot(view_dir, sun), 0.0);
    let silver_tight = pow(v_dot_sun, 8.0) * (0.52 + golden * 0.95);
    let silver_wide = pow(v_dot_sun, 2.8) * (0.24 + golden * 0.48);
    let rim_mask = 0.42 + 0.58 * side_mask + 0.34 * max(-n.y, 0.0);
    let sun_tint = mix(vec3<f32>(1.12, 1.02, 0.88), vec3<f32>(1.88, 0.96, 0.38), golden);
    col += sun_tint * (silver_tight + silver_wide) * rim_mask * day;

    // Fusión atmosférica suave hacia el horizonte para cero corte abrupto de nubes lejanas
    let dist = length(in.world_pos.xz - frame.camera_pos.xz);
    let fade = 1.0 - smoothstep(260.0, 560.0, dist);
    if fade <= 0.01 {
        discard;
    }

    let horizon_tint = mix(
        vec3<f32>(0.02, 0.035, 0.075),
        mix(vec3<f32>(0.38, 0.72, 1.02), vec3<f32>(1.56, 0.82, 0.38), golden * smoothstep(0.05, 0.85, v_dot_sun)),
        day
    );
    let aerial_fade = smoothstep(200.0, 520.0, dist) * 0.48;
    col = mix(col, horizon_tint, aerial_fade);

    return vec4<f32>(col, fade * 0.95);
}
