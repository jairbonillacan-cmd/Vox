// Cadena física de Bloom HDR de 4 niveles (Jiminez / CoD AW):
// - `fs_prefilter`: downsample de 13 muestras con promedio Karis (elimina parpadeo de fireflies) + umbral soft-knee.
// - `fs_downsample`: downsample de 13 muestras libre de aliasing.
// - `fs_upsample`: filtro tent 9 muestras con blending aditivo (`One + One`).

struct BloomParams {
    texel_size: vec2<f32>, // 1.0 / src_width, 1.0 / src_height
    threshold: f32,
    knee: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomParams;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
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

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn soft_threshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let br = max(max(c.r, c.g), c.b);
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / max(4.0 * knee, 1e-4);
    let contrib = max(soft_contrib, br - threshold) / max(br, 1e-4);
    return max(c * max(contrib, 0.0), vec3<f32>(0.0));
}

fn karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + luma(c));
}

@fragment
fn fs_prefilter(in: VsOut) -> @location(0) vec4<f32> {
    let d = params.texel_size;
    let uv = in.uv;

    let a = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * d.x,  2.0 * d.y)).rgb, params.threshold, params.knee);
    let b = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,        2.0 * d.y)).rgb, params.threshold, params.knee);
    let c = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * d.x,  2.0 * d.y)).rgb, params.threshold, params.knee);
    let d_s = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * d.x,  0.0)).rgb, params.threshold, params.knee);
    let e = soft_threshold(textureSample(src_tex, src_sampler, uv).rgb, params.threshold, params.knee);
    let f = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * d.x,  0.0)).rgb, params.threshold, params.knee);
    let g = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * d.x, -2.0 * d.y)).rgb, params.threshold, params.knee);
    let h = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,       -2.0 * d.y)).rgb, params.threshold, params.knee);
    let i = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * d.x, -2.0 * d.y)).rgb, params.threshold, params.knee);

    let j = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>(-d.x,  d.y)).rgb, params.threshold, params.knee);
    let k = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>( d.x,  d.y)).rgb, params.threshold, params.knee);
    let l = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>(-d.x, -d.y)).rgb, params.threshold, params.knee);
    let m = soft_threshold(textureSample(src_tex, src_sampler, uv + vec2<f32>( d.x, -d.y)).rgb, params.threshold, params.knee);

    let g0 = (j + k + l + m) * 0.25;
    let g1 = (a + b + d_s + e) * 0.25;
    let g2 = (b + c + e + f) * 0.25;
    let g3 = (d_s + e + g + h) * 0.25;
    let g4 = (e + f + h + i) * 0.25;

    let w0 = karis_weight(g0) * 0.5;
    let w1 = karis_weight(g1) * 0.125;
    let w2 = karis_weight(g2) * 0.125;
    let w3 = karis_weight(g3) * 0.125;
    let w4 = karis_weight(g4) * 0.125;

    let out_col = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-4);
    return vec4<f32>(min(out_col, vec3<f32>(16.0)), 1.0);
}

@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
    let d = params.texel_size;
    let uv = in.uv;

    let a = textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * d.x,  2.0 * d.y)).rgb;
    let b = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,        2.0 * d.y)).rgb;
    let c = textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * d.x,  2.0 * d.y)).rgb;
    let d_s = textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * d.x,  0.0)).rgb;
    let e = textureSample(src_tex, src_sampler, uv).rgb;
    let f = textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * d.x,  0.0)).rgb;
    let g = textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * d.x, -2.0 * d.y)).rgb;
    let h = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,       -2.0 * d.y)).rgb;
    let i = textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * d.x, -2.0 * d.y)).rgb;

    let j = textureSample(src_tex, src_sampler, uv + vec2<f32>(-d.x,  d.y)).rgb;
    let k = textureSample(src_tex, src_sampler, uv + vec2<f32>( d.x,  d.y)).rgb;
    let l = textureSample(src_tex, src_sampler, uv + vec2<f32>(-d.x, -d.y)).rgb;
    let m = textureSample(src_tex, src_sampler, uv + vec2<f32>( d.x, -d.y)).rgb;

    var col = e * 0.125;
    col += (a + c + g + i) * 0.03125;
    col += (b + d_s + f + h) * 0.0625;
    col += (j + k + l + m) * 0.125;
    return vec4<f32>(col, 1.0);
}

@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let d = params.texel_size * 1.15;
    let uv = in.uv;

    let a = textureSample(src_tex, src_sampler, uv + vec2<f32>(-d.x,  d.y)).rgb;
    let b = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,  d.y)).rgb;
    let c = textureSample(src_tex, src_sampler, uv + vec2<f32>( d.x,  d.y)).rgb;
    let d_s = textureSample(src_tex, src_sampler, uv + vec2<f32>(-d.x,  0.0)).rgb;
    let e = textureSample(src_tex, src_sampler, uv).rgb;
    let f = textureSample(src_tex, src_sampler, uv + vec2<f32>( d.x,  0.0)).rgb;
    let g = textureSample(src_tex, src_sampler, uv + vec2<f32>(-d.x, -d.y)).rgb;
    let h = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0, -d.y)).rgb;
    let i = textureSample(src_tex, src_sampler, uv + vec2<f32>( d.x, -d.y)).rgb;

    let col = (e * 4.0 + (b + d_s + f + h) * 2.0 + (a + c + g + i)) * (1.0 / 16.0);
    return vec4<f32>(col * 0.85, 1.0);
}
