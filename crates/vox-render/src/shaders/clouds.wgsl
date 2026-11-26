// Shader de nubes voxelizadas macro (16×16) flotando en la atmósfera (estilo @jj3maj).

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    fog_params: vec4<f32>,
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

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sun = normalize(frame.sun_dir.xyz);
    let day = smoothstep(-0.08, 0.25, sun.y);
    let golden = exp(-abs(sun.y - 0.14) * 5.2);

    let ndl = dot(normalize(in.normal), sun) * 0.5 + 0.5;
    let top_color = mix(vec3<f32>(1.05, 1.04, 1.02), vec3<f32>(1.25, 0.78, 0.50), golden) * (0.14 + 0.86 * day);
    let under_color = mix(vec3<f32>(0.52, 0.62, 0.78), vec3<f32>(0.68, 0.42, 0.44), golden) * (0.10 + 0.90 * day);
    let col = mix(under_color, top_color, clamp(ndl * 0.75 + max(in.normal.y, 0.0) * 0.35, 0.0, 1.0));

    let dist = length(in.world_pos.xz - frame.camera_pos.xz);
    let fade = 1.0 - smoothstep(260.0, 480.0, dist);
    if fade <= 0.01 {
        discard;
    }

    return vec4<f32>(aces_tonemap(col), fade * 0.92);
}
