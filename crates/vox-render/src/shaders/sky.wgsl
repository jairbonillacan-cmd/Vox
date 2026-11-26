// Cielo atmosférico físicamente inspirado (Rayleigh + Mie + disco solar + neblina de horizonte)

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = pos, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric (0/1)
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = unused
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle sin vertex buffer
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: VsOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

fn eval_atmosphere(dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.25, 1.0);
    let day = smoothstep(-0.08, 0.32, sun_elev);
    let golden = exp(-abs(sun_elev - 0.14) * 5.2);

    let zenith_day = vec3<f32>(0.13, 0.36, 0.80);
    let zenith_night = vec3<f32>(0.012, 0.020, 0.055);
    let zenith = mix(zenith_night, zenith_day, day);

    let horizon_day = vec3<f32>(0.62, 0.78, 0.94);
    let horizon_golden = vec3<f32>(0.98, 0.56, 0.30);
    let horizon_night = vec3<f32>(0.04, 0.06, 0.11);
    let horizon = mix(mix(horizon_night, horizon_day, day), horizon_golden, golden * 0.75);

    let up = clamp(dir.y, 0.0, 1.0);
    let rayleigh = mix(horizon, zenith, pow(up, 0.52));

    let sun_cos = max(dot(dir, sun), 0.0);
    // Halo Mie suave alrededor del sol
    let mie_halo = pow(sun_cos, 10.0) * (0.28 + golden * 0.55) * day;
    let mie_tight = pow(sun_cos, 160.0) * 0.85 * day;
    let sun_disc = smoothstep(0.9992, 0.9997, sun_cos) * 4.5 * day;
    let sun_tint = mix(vec3<f32>(1.0, 0.94, 0.82), vec3<f32>(1.0, 0.62, 0.32), golden);

    let below_h = smoothstep(0.0, -0.25, dir.y);
    let ground_haze = mix(horizon * 0.65, vec3<f32>(0.06, 0.09, 0.12), 1.0 - day);

    var color = rayleigh + sun_tint * (mie_halo + mie_tight + sun_disc);
    color = mix(color, ground_haze, below_h);
    return color;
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
    var ray_dir: vec3<f32>;

    if frame.sun_dir.w > 0.5 {
        // Fondo atmosférico limpio y artístico para el modo Isométrico
        let y_grad = clamp(in.ndc.y * 0.45 + 0.30, -0.1, 0.95);
        ray_dir = normalize(vec3<f32>(in.ndc.x * 0.25, y_grad, 0.8));
    } else {
        let clip_far = vec4<f32>(in.ndc, 1.0, 1.0);
        let world_far = frame.inv_view_proj * clip_far;
        let wp = world_far.xyz / world_far.w;
        ray_dir = normalize(wp - frame.camera_pos.xyz);
    }

    let sky = eval_atmosphere(ray_dir, sun);
    return vec4<f32>(aces_tonemap(sky), 1.0);
}
