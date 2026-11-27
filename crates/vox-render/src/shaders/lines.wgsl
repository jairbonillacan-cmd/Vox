// 3D wireframe line shader (targeted block outline & grappling hook rope).
#import vox::atmosphere::FrameUniforms

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var clip = frame.view_proj * vec4<f32>(v.pos, 1.0);
    clip.z += 0.00018 * clip.w;
    var out: VsOut;
    out.clip_pos = clip;
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
