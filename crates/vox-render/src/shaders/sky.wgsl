// Physical HDR sky pass (Reversed-Z z = 0.0, depth_compare = Equal, Vox Engine v4).
// Uses unified vox::atmosphere for all 3 Dimensions (Overworld / Aetherium / Umbra)
// and all 6 Weather moods + lightning flashes.

#import vox::atmosphere::{
    FrameUniforms,
    eval_sky_hdr,
    eval_underwater_fog_color,
    DIM_OVERWORLD,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: VsOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sun = normalize(frame.sun_dir.xyz);
    var ray_dir: vec3<f32>;

    if frame.sun_dir.w > 0.5 {
        let y_grad = clamp(in.ndc.y * 0.42 + 0.30, -0.1, 0.95);
        ray_dir = normalize(vec3<f32>(in.ndc.x * 0.22, y_grad, 0.82));
    } else {
        let clip_mid = vec4<f32>(in.ndc, 0.5, 1.0);
        let world_mid = frame.inv_view_proj * clip_mid;
        let wp = world_mid.xyz / world_mid.w;
        ray_dir = normalize(wp - frame.camera_pos.xyz);
    }

    if frame.underwater_params.x > 0.5 && frame.sun_dir.w < 0.5 {
        let uw_bg = eval_underwater_fog_color(
            ray_dir,
            sun,
            frame.weather_params,
            frame.env_params,
            frame.underwater_params,
        );
        return vec4<f32>(uw_bg, 1.0);
    }

    var sky_hdr = eval_sky_hdr(
        ray_dir,
        sun,
        frame.camera_pos.w,
        frame.weather_params,
        frame.env_params,
        true,
    );

    // Overworld underground cavern void blend (`y < 0` down to `-256`)
    let dim_id = u32(clamp(round(frame.env_params.x), 0.0, 2.0));
    if dim_id == DIM_OVERWORLD {
        let underground = smoothstep(4.0, -24.0, frame.camera_pos.y);
        if underground > 0.001 {
            let deep_mantle = smoothstep(-145.0, -205.0, frame.camera_pos.y);
            let cavern_void = mix(vec3<f32>(0.012, 0.020, 0.036), vec3<f32>(0.038, 0.014, 0.016), deep_mantle);
            sky_hdr = mix(sky_hdr, cavern_void, underground);
        }
    }

    return vec4<f32>(sky_hdr, 1.0);
}
