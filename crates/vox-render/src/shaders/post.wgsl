// Post-proceso final (Vox v3): mezcla HDR + Rayos Crepusculares Volumétricos (suavizado tent 5-tap)
// + Bloom físico + AgX Filmic Tone Mapping (Troy Sobotka), negros profundos limpios,
// viñeta sutil y dithering IGN anti-banding.

struct PostUniforms {
    bloom_intensity: f32,
    exposure: f32,
    vignette: f32,
    output_is_srgb: f32,       // 1.0 cuando el swapchain ya es *Srgb
    volumetric_intensity: f32, // 0.0 en Low/Medium (cero lecturas extra), >0 en High/Ultra/Extreme
    vol_texel_x: f32,
    vol_texel_y: f32,
    _pad: f32,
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

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agx_tonemap_srgb(val_in: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );

    let min_ev = -12.47393;
    let max_ev = 4.026069;

    var v = agx_mat * max(val_in, vec3<f32>(1e-6));
    v = clamp(log2(v), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_default_contrast_approx(v);
    v = max(agx_mat_inv * v, vec3<f32>(0.0));

    // Negros profundos limpios + gradación cinematográfica terrosa `@jj3maj`
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_toe = smoothstep(0.0, 0.14, luma);
    v *= mix(0.86, 1.0, shadow_toe);
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.045));

    let hi_mask = smoothstep(0.45, 0.92, luma);
    v *= mix(vec3<f32>(0.990, 1.000, 1.014), vec3<f32>(1.028, 1.008, 0.976), hi_mask);

    // Saturación pictórica equilibrada (evita tonos chillones de dibujo animado, conserva riqueza terrosa!)
    let luma_post = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = mix(1.09, 1.03, smoothstep(0.72, 1.0, luma_post));
    v = vec3<f32>(luma_post) + (v - vec3<f32>(luma_post)) * sat;
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

fn ign(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let scene_hdr = textureSample(hdr_scene, linear_sampler, in.uv).rgb;
    var hdr = scene_hdr;

    // Composición suave de rayos volumétricos (filtro tent 5-tap sobre textura half-res; 0 coste en Low/Med!)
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
