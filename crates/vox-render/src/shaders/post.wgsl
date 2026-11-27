// Final Post-Process Pass (Vox Engine v4):
// - Optional AMD RCAS-style contrast-adaptive sharpening (`taa_sharpen`, 0 extra taps when disabled!)
// - Volumetric god-ray 5-tap tent composition (0 extra taps when disabled!)
// - Physical 4-level Bloom composition (0 extra taps when disabled!)
// - Shared AgX Filmic Tonemapper + exact sRGB encode + IGN dither via `vox::tonemap`.

#import vox::tonemap::{agx_tonemap_srgb, srgb_to_linear, ign, rcas_sharpen}

struct PostUniforms {
    bloom_intensity: f32,
    exposure: f32,
    vignette: f32,
    output_is_srgb: f32,       // 1.0 when swapchain format is *Srgb
    volumetric_intensity: f32, // 0.0 on Low/disabled
    vol_texel_x: f32,
    vol_texel_y: f32,
    sharpen_strength: f32,     // 0.0 when taa_sharpen == false
    scene_texel_x: f32,
    scene_texel_y: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(0) @binding(0) var hdr_scene: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> post: PostUniforms;
@group(0) @binding(4) var volumetric_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn compress_hdr(c: vec3<f32>) -> vec3<f32> {
    let m = max(c, vec3<f32>(0.0));
    return m / (vec3<f32>(1.0) + m);
}

fn decompress_hdr(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(0.9995));
    return cl / max(vec3<f32>(1.0) - cl, vec3<f32>(1e-4));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var scene_hdr = textureSample(hdr_scene, linear_sampler, in.uv).rgb;

    // Optional AMD RCAS-style sharpening on scene color (0 extra taps when disabled / Low preset)
    if post.sharpen_strength > 0.001 {
        let tx = post.scene_texel_x;
        let ty = post.scene_texel_y;
        let cn = compress_hdr(textureSample(hdr_scene, linear_sampler, in.uv + vec2<f32>(0.0, -ty)).rgb);
        let cs = compress_hdr(textureSample(hdr_scene, linear_sampler, in.uv + vec2<f32>(0.0,  ty)).rgb);
        let ce = compress_hdr(textureSample(hdr_scene, linear_sampler, in.uv + vec2<f32>( tx, 0.0)).rgb);
        let cw = compress_hdr(textureSample(hdr_scene, linear_sampler, in.uv + vec2<f32>(-tx, 0.0)).rgb);
        let cc = compress_hdr(scene_hdr);
        scene_hdr = decompress_hdr(rcas_sharpen(cc, cn, cs, ce, cw, post.sharpen_strength));
    }

    var hdr = scene_hdr;

    if post.volumetric_intensity > 0.001 {
        let dt = vec2<f32>(post.vol_texel_x, post.vol_texel_y) * 1.65;
        let v0 = textureSample(volumetric_tex, linear_sampler, in.uv).rgb;
        let v1 = textureSample(volumetric_tex, linear_sampler, in.uv + vec2<f32>( dt.x,  dt.y)).rgb;
        let v2 = textureSample(volumetric_tex, linear_sampler, in.uv + vec2<f32>(-dt.x,  dt.y)).rgb;
        let v3 = textureSample(volumetric_tex, linear_sampler, in.uv + vec2<f32>( dt.x, -dt.y)).rgb;
        let v4 = textureSample(volumetric_tex, linear_sampler, in.uv + vec2<f32>(-dt.x, -dt.y)).rgb;
        let vol_smooth = v0 * 0.36 + (v1 + v2 + v3 + v4) * 0.16;
        hdr += vol_smooth * post.volumetric_intensity;
    }

    if post.bloom_intensity > 0.001 {
        let bloom_hdr = textureSample(bloom_tex, linear_sampler, in.uv).rgb;
        hdr += bloom_hdr * post.bloom_intensity;
    }

    hdr *= post.exposure;
    var col_srgb = agx_tonemap_srgb(hdr);

    let centered = in.uv * 2.0 - vec2<f32>(1.0);
    let r2 = dot(centered, centered);
    let vig = 1.0 - smoothstep(0.70, 2.35, r2) * post.vignette;
    col_srgb *= vig;

    col_srgb = clamp(col_srgb + (ign(in.clip_pos.xy) - 0.5) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0));

    let out_col = select(col_srgb, srgb_to_linear(col_srgb), post.output_is_srgb > 0.5);
    return vec4<f32>(out_col, 1.0);
}
