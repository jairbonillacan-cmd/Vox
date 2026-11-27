#define_import_path vox::tonemap

// Shared AgX Filmic Tonemapper (Troy Sobotka), exact sRGB transfer functions,
// IGN anti-banding dither, and AMD RCAS-style contrast-adaptive sharpening (taa_sharpen).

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

    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_toe = smoothstep(0.0, 0.14, luma);
    v *= mix(0.86, 1.0, shadow_toe);
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.045));

    let hi_mask = smoothstep(0.45, 0.92, luma);
    v *= mix(vec3<f32>(0.990, 1.000, 1.014), vec3<f32>(1.028, 1.008, 0.976), hi_mask);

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

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = cl * 12.92;
    let high = 1.055 * pow(cl, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, cl <= vec3<f32>(0.0031308));
}

fn ign(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

// AMD FidelityFX RCAS-inspired contrast-adaptive sharpening (applied on linear HDR before AgX
// or perceptual sRGB; clamps local lobe weight to prevent ringing halos around crisp voxel edges).
fn rcas_sharpen(
    center: vec3<f32>,
    n: vec3<f32>,
    s: vec3<f32>,
    e: vec3<f32>,
    w: vec3<f32>,
    strength: f32,
) -> vec3<f32> {
    if strength <= 0.001 {
        return center;
    }
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let lc = dot(center, luma_w);
    let ln = dot(n, luma_w);
    let ls = dot(s, luma_w);
    let le = dot(e, luma_w);
    let lw = dot(w, luma_w);

    let min_l = min(lc, min(min(ln, ls), min(le, lw)));
    let max_l = max(lc, max(max(ln, ls), max(le, lw)));
    let range = max(max_l - min_l, 1e-4);

    // Local contrast-adaptive lobe weight (limits amplification on high-contrast silhouettes to prevent halos)
    let hit_min = min_l / max(4.0 * max_l, 1e-4);
    let hit_max = (1.0 - max_l) / min(4.0 * min_l - 4.0, -1e-4);
    let lobe_raw = max(-hit_min, hit_max);
    let lobe = clamp(lobe_raw, -0.18, 0.0) * clamp(strength, 0.0, 1.0) * smoothstep(0.015, 0.14, range);

    let rcp_w = 1.0 / (1.0 + 4.0 * lobe);
    let filtered = (center + (n + s + e + w) * lobe) * rcp_w;
    let min_c = min(center, min(min(n, s), min(e, w)));
    let max_c = max(center, max(max(n, s), max(e, w)));
    return clamp(filtered, min_c, max_c);
}
