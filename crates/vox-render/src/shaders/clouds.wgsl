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
    let day = smoothstep(-0.10, 0.28, sun.y);
    let golden = exp(-abs(sun.y - 0.13) * 5.2);

    let n = normalize(in.normal);
    let ndl = dot(n, sun) * 0.5 + 0.5;
    let top_color = mix(vec3<f32>(1.15, 1.14, 1.12), vec3<f32>(1.45, 0.84, 0.52), golden) * (0.06 + 0.94 * day);
    let under_color = mix(vec3<f32>(0.42, 0.54, 0.72), vec3<f32>(0.68, 0.38, 0.42), golden) * (0.04 + 0.96 * day);
    let col = mix(under_color, top_color, clamp(ndl * 0.72 + max(n.y, 0.0) * 0.36, 0.0, 1.0));

    let dist = length(in.world_pos.xz - frame.camera_pos.xz);
    let fade = 1.0 - smoothstep(280.0, 560.0, dist);
    if fade <= 0.01 {
        discard;
    }

    return vec4<f32>(col, fade * 0.90);
}
