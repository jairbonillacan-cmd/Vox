// Shader de nubes voxelizadas macro (16×16) en HDR lineal (Reversed-Z).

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
    let golden = exp(-abs(sun.y - 0.15) * 5.2);

    let n = normalize(in.normal);
    let direct_ndl = max(dot(n, sun), 0.0);
    let top_mask = smoothstep(-0.2, 0.8, n.y);
    let lit_factor = clamp(direct_ndl * 0.62 + top_mask * 0.45, 0.0, 1.0);

    // Contraste escultórico nítido: cimas cálidas iluminadas por el sol vs bases frescas azul-violeta
    let top_color = mix(vec3<f32>(1.38, 1.36, 1.34), vec3<f32>(2.05, 1.08, 0.54), golden) * (0.05 + 0.95 * day);
    let under_color = mix(vec3<f32>(0.24, 0.36, 0.62), vec3<f32>(0.42, 0.28, 0.48), golden) * (0.04 + 0.96 * day);
    var col = mix(under_color, top_color, lit_factor);

    // Borde plateado (forward scattering Mie) al mirar nubes cerca del sol
    let view_dir = normalize(in.world_pos - frame.camera_pos.xyz);
    let silver = pow(max(dot(view_dir, sun), 0.0), 6.0) * (0.25 + golden * 0.45) * day;
    let sun_tint = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.4, 0.64, 0.24), golden);
    col += sun_tint * silver * (1.0 - lit_factor * 0.4);

    let dist = length(in.world_pos.xz - frame.camera_pos.xz);
    let fade = 1.0 - smoothstep(280.0, 560.0, dist);
    if fade <= 0.01 {
        discard;
    }

    return vec4<f32>(col, fade * 0.94);
}
