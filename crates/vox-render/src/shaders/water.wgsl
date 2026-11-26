// Shader de agua translúcida con reflejos Fresnel del cielo, brillos solares y tinte costero turquesa.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    fog_params: vec4<f32>,
}

struct ChunkUniform {
    origin: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(1) @binding(0)
var<uniform> chunk: ChunkUniform;

struct VsIn {
    @location(0) packed_pos: u32,
    @location(1) packed_tex: u32,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let lx = f32(v.packed_pos & 0x7Fu);
    let ly = f32((v.packed_pos >> 7u) & 0x7Fu);
    let lz = f32((v.packed_pos >> 14u) & 0x7Fu);

    var wp = chunk.origin.xyz + vec3<f32>(lx, ly - 0.14, lz);
    let t = frame.camera_pos.w;
    wp.y += sin(wp.x * 0.45 + t * 1.8) * 0.04 + cos(wp.z * 0.38 - t * 1.4) * 0.035;

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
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
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let day = smoothstep(-0.08, 0.25, sun.y);
    let golden = exp(-abs(sun.y - 0.14) * 5.2);

    // Micro-ondas pixeladas estilizadas
    let p = floor(in.world_pos.xz * 4.0) * 0.25;
    let nx = cos(p.x * 1.1 + t * 2.1) * 0.07 + sin(p.y * 0.8 - t * 1.6) * 0.05;
    let nz = sin(p.y * 1.2 + t * 1.9) * 0.07 - cos(p.x * 0.9 + t * 1.5) * 0.05;
    let n = normalize(vec3<f32>(nx, 1.0, nz));

    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.001);

    let fresnel = 0.06 + 0.94 * pow(1.0 - max(dot(n, v), 0.0), 4.0);
    let sky_reflect = mix(
        mix(vec3<f32>(0.04, 0.07, 0.13), vec3<f32>(0.42, 0.68, 0.92), day),
        vec3<f32>(0.98, 0.60, 0.34),
        golden * 0.65
    );
    let shallow_tint = mix(vec3<f32>(0.02, 0.08, 0.11), vec3<f32>(0.09, 0.42, 0.48), day);

    let h = normalize(sun + v);
    let spec = pow(max(dot(n, h), 0.0), 96.0) * 2.2 * day;
    let sun_tint = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.66, 0.36), golden);

    var color = mix(shallow_tint, sky_reflect, clamp(fresnel * 0.85, 0.15, 0.92)) + sun_tint * spec;

    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let fog_strength = select(fog_t * fog_t, fog_t * 0.20, frame.sun_dir.w > 0.5);
    color = mix(color, sky_reflect, fog_strength);

    let alpha = clamp(0.68 + fresnel * 0.25, 0.65, 0.94);
    return vec4<f32>(aces_tonemap(color), alpha);
}
