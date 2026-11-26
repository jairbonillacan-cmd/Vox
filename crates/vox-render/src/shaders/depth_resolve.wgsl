// Resuelve un depth buffer Depth32Float multisampleado (2x / 4x) en un Depth32Float single-sample
// tomando el máximo valor de profundidad (superficie más cercana en Reversed-Z).

@group(0) @binding(0)
var msaa_depth: texture_depth_multisampled_2d;

struct ResolveUniforms {
    sample_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(1)
var<uniform> cfg: ResolveUniforms;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @builtin(frag_depth) f32 {
    let pixel = vec2<i32>(frag_coord.xy);
    var closest = 0.0;
    let count = i32(max(cfg.sample_count, 1u));
    for (var s = 0; s < count; s++) {
        let d = textureLoad(msaa_depth, pixel, s);
        closest = max(closest, d);
    }
    return closest;
}
