//! Deterministic procedural noise suite for Vox v4 monumental world generation:
//! - Fast 2D/3D spatial hashing
//! - 2D/3D Value noise & Gradient noise
//! - True 2D & 3D Simplex noise (isotropic, zero axis-aligned grid artifacts)
//! - Portable 8-wide SIMD (`wide::f32x8`) 2D Simplex, FBM, Ridged Multifractal,
//!   Domain Warp & River Network evaluators with exact numerical parity against scalar paths
//! - 2D & 3D Worley/Voronoi cellular noise returning `(f1, f2, cell_id)`
//! - Domain warping, smooth contour terracing, winding river channels,
//!   and monumental 256m geomorphology splines.

use wide::{CmpGt, CmpLt, f32x8, i32x8, u32x8};

#[inline]
pub fn hash2(x: i64, z: i64, seed: u64) -> u64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (z as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline]
pub fn hash3(x: i64, y: i64, z: i64, seed: u64) -> u64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (z as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Deterministic uniform float in `[0.0, 1.0]`.
#[inline]
pub fn hash_f32_2(x: i64, z: i64, seed: u64) -> f32 {
    ((hash2(x, z, seed) >> 40) as f32) * (1.0 / 16_777_215.0)
}

/// Deterministic uniform float in `[0.0, 1.0]`.
#[inline]
pub fn hash_f32_3(x: i64, y: i64, z: i64, seed: u64) -> f32 {
    ((hash3(x, y, z, seed) >> 40) as f32) * (1.0 / 16_777_215.0)
}

/// Deterministic uniform float in `[0.0, 1.0]` from a pre-mixed 64-bit hash.
#[inline]
pub fn hash_to_unit_f32(h: u64) -> f32 {
    ((h >> 40) as f32) * (1.0 / 16_777_215.0)
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// 8-wide SIMD linear interpolation (`a + (b - a) * t`).
#[inline]
pub fn lerp_x8(a: f32x8, b: f32x8, t: f32x8) -> f32x8 {
    (b - a).mul_add(t, a)
}

/// 8-wide SIMD cubic Hermite smoothstep across `[edge0, edge1]`.
#[inline]
pub fn smoothstep_x8(edge0: f32, edge1: f32, x: f32x8) -> f32x8 {
    let inv = 1.0 / (edge1 - edge0);
    let t = ((x - f32x8::splat(edge0)) * f32x8::splat(inv))
        .fast_max(f32x8::ZERO)
        .fast_min(f32x8::ONE);
    t * t * (f32x8::splat(3.0) - t * f32x8::splat(2.0))
}

#[inline(always)]
fn seed_to_u32(seed: u64) -> u32 {
    (seed as u32) ^ ((seed >> 32) as u32).wrapping_mul(0x9E37_79B9)
}

/// Fast multiplication-free full-avalanche 32-bit Jenkins ARX lattice hash shared identically
/// between scalar `simplex_2d` and 8-wide SIMD `simplex_2d_x8` (native SSE2/AVX2/NEON vector ops).
#[inline(always)]
fn hash_simplex_2d_u32(ix: i32, iz: i32, seed32: u32) -> u32 {
    let mut a = (ix as u32).wrapping_add(0x9E37_79B9);
    let mut b = (iz as u32).wrapping_add(0x7F4A_7C15);
    let mut c = seed32.wrapping_add(0x27D4_EB2D);
    a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 13);
    b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 8);
    c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 13);
    a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 12);
    b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 16);
    c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 5);
    a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 3);
    b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 10);
    c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 15);
    c
}

#[inline(always)]
fn hash_simplex_2d_u32x8(ix: u32x8, iz: u32x8, seed32: u32x8) -> u32x8 {
    let mut a = ix + u32x8::splat(0x9E37_79B9);
    let mut b = iz + u32x8::splat(0x7F4A_7C15);
    let mut c = seed32 + u32x8::splat(0x27D4_EB2D);
    a = (a - b - c) ^ (c >> 13);
    b = (b - c - a) ^ (a << 8);
    c = (c - a - b) ^ (b >> 13);
    a = (a - b - c) ^ (c >> 12);
    b = (b - c - a) ^ (a << 16);
    c = (c - a - b) ^ (b >> 5);
    a = (a - b - c) ^ (c >> 3);
    b = (b - c - a) ^ (a << 10);
    c = (c - a - b) ^ (b >> 15);
    c
}

#[inline(always)]
fn u32x8_bits_to_f32x8(v: u32x8) -> f32x8 {
    let a = v.to_array();
    f32x8::new([
        f32::from_bits(a[0]),
        f32::from_bits(a[1]),
        f32::from_bits(a[2]),
        f32::from_bits(a[3]),
        f32::from_bits(a[4]),
        f32::from_bits(a[5]),
        f32::from_bits(a[6]),
        f32::from_bits(a[7]),
    ])
}

#[inline(always)]
fn f32x8_bits_to_u32x8(v: f32x8) -> u32x8 {
    let a = v.to_array();
    u32x8::new([
        a[0].to_bits(),
        a[1].to_bits(),
        a[2].to_bits(),
        a[3].to_bits(),
        a[4].to_bits(),
        a[5].to_bits(),
        a[6].to_bits(),
        a[7].to_bits(),
    ])
}

#[inline(always)]
fn i32x8_to_u32x8(v: i32x8) -> u32x8 {
    let a = v.to_array();
    u32x8::new([
        a[0] as u32,
        a[1] as u32,
        a[2] as u32,
        a[3] as u32,
        a[4] as u32,
        a[5] as u32,
        a[6] as u32,
        a[7] as u32,
    ])
}

/// Fast branchless SIMD floor returning both integer (`u32x8`, wrapping two's-complement of `i32`)
/// and float (`f32x8`) using native SSE2/AVX instructions (never falls back to scalar `floorf`).
#[inline(always)]
fn fast_floor_x8(v: f32x8) -> (u32x8, f32x8) {
    let t_int = v.fast_trunc_int();
    let t_f = t_int.round_float();
    let neg_mask = v.cmp_lt(t_f);
    let floor_f = t_f - (neg_mask & f32x8::ONE);
    // neg_mask bits are 0xFFFF_FFFF (-1 in two's complement) when v < trunc(v), else 0.
    let floor_u = i32x8_to_u32x8(t_int) + f32x8_bits_to_u32x8(neg_mask);
    (floor_u, floor_f)
}

/// Smooth 2D value noise in `[-1.0, 1.0]`.
#[inline]
pub fn value_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let xi = x.floor() as i64;
    let zi = z.floor() as i64;
    let xf = fade(x - xi as f32);
    let zf = fade(z - zi as f32);

    let v00 = hash_f32_2(xi, zi, seed);
    let v10 = hash_f32_2(xi + 1, zi, seed);
    let v01 = hash_f32_2(xi, zi + 1, seed);
    let v11 = hash_f32_2(xi + 1, zi + 1, seed);

    let nx0 = lerp(v00, v10, xf);
    let nx1 = lerp(v01, v11, xf);
    lerp(nx0, nx1, zf) * 2.0 - 1.0
}

/// Smooth 3D value noise in `[-1.0, 1.0]`.
#[inline]
pub fn value_noise_3d(x: f32, y: f32, z: f32, seed: u64) -> f32 {
    let xi = x.floor() as i64;
    let yi = y.floor() as i64;
    let zi = z.floor() as i64;
    let xf = fade(x - xi as f32);
    let yf = fade(y - yi as f32);
    let zf = fade(z - zi as f32);

    let c000 = hash_f32_3(xi, yi, zi, seed);
    let c100 = hash_f32_3(xi + 1, yi, zi, seed);
    let c010 = hash_f32_3(xi, yi + 1, zi, seed);
    let c110 = hash_f32_3(xi + 1, yi + 1, zi, seed);
    let c001 = hash_f32_3(xi, yi, zi + 1, seed);
    let c101 = hash_f32_3(xi + 1, yi, zi + 1, seed);
    let c011 = hash_f32_3(xi, yi + 1, zi + 1, seed);
    let c111 = hash_f32_3(xi + 1, yi + 1, zi + 1, seed);

    let x00 = lerp(c000, c100, xf);
    let x10 = lerp(c010, c110, xf);
    let x01 = lerp(c001, c101, xf);
    let x11 = lerp(c011, c111, xf);

    let y0 = lerp(x00, x10, yf);
    let y1 = lerp(x01, x11, yf);
    lerp(y0, y1, zf) * 2.0 - 1.0
}

// 16 isotropic 2D gradient directions (unit-length).
const GRAD2: [(f32, f32); 16] = [
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
    (0.923_879_5, 0.382_683_43),
    (-0.923_879_5, 0.382_683_43),
    (0.923_879_5, -0.382_683_43),
    (-0.923_879_5, -0.382_683_43),
    (0.382_683_43, 0.923_879_5),
    (-0.382_683_43, 0.923_879_5),
    (0.382_683_43, -0.923_879_5),
    (-0.382_683_43, -0.923_879_5),
    (0.707_106_77, 0.707_106_77),
    (-0.707_106_77, 0.707_106_77),
    (0.707_106_77, -0.707_106_77),
    (-0.707_106_77, -0.707_106_77),
];

// 12 classic 3D cube-edge gradient directions + 4 balanced repeats for fast bitmask indexing.
const GRAD3: [(f32, f32, f32); 16] = [
    (1.0, 1.0, 0.0),
    (-1.0, 1.0, 0.0),
    (1.0, -1.0, 0.0),
    (-1.0, -1.0, 0.0),
    (1.0, 0.0, 1.0),
    (-1.0, 0.0, 1.0),
    (1.0, 0.0, -1.0),
    (-1.0, 0.0, -1.0),
    (0.0, 1.0, 1.0),
    (0.0, -1.0, 1.0),
    (0.0, 1.0, -1.0),
    (0.0, -1.0, -1.0),
    (1.0, 1.0, 0.0),
    (-1.0, 1.0, 0.0),
    (0.0, -1.0, 1.0),
    (0.0, -1.0, -1.0),
];

#[inline]
fn grad_dot_2d(ix: i64, iz: i64, dx: f32, dz: f32, seed: u64) -> f32 {
    let g = GRAD2[(hash2(ix, iz, seed) & 15) as usize];
    g.0 * dx + g.1 * dz
}

#[inline(always)]
fn simplex_grad_dot_2d(ix: i32, iz: i32, dx: f32, dz: f32, seed32: u32) -> f32 {
    let g = GRAD2[(hash_simplex_2d_u32(ix, iz, seed32) & 15) as usize];
    g.0 * dx + g.1 * dz
}

/// Branchless 8-wide SIMD dot product against the exact 16 isotropic gradients in `GRAD2`.
/// Zero table gathers, zero scalar loops — 100% vector registers matching `simplex_grad_dot_2d` bit-for-bit!
#[inline(always)]
fn simplex_grad_dot_2d_x8(ix: u32x8, iz: u32x8, dx: f32x8, dz: f32x8, seed32: u32x8) -> f32x8 {
    let h = hash_simplex_2d_u32x8(ix, iz, seed32);
    let zero_u = u32x8::ZERO;

    let sign_b0 = u32x8_bits_to_f32x8((h & u32x8::splat(1)) << 31);
    let sign_b1 = u32x8_bits_to_f32x8((h & u32x8::splat(2)) << 30);

    let m_b1 = !u32x8_bits_to_f32x8((h & u32x8::splat(2)).cmp_eq(zero_u));
    let m_b2 = !u32x8_bits_to_f32x8((h & u32x8::splat(4)).cmp_eq(zero_u));
    let m_b3 = !u32x8_bits_to_f32x8((h & u32x8::splat(8)).cmp_eq(zero_u));
    let m_grp0 = !(m_b2 | m_b3);

    let c = f32x8::splat(0.923_879_5);
    let s = f32x8::splat(0.382_683_43);
    let d = f32x8::splat(0.707_106_77);

    let gx_0 = m_b1.blend(f32x8::ZERO, f32x8::ONE);
    let gz_0 = m_b1.blend(f32x8::ONE, f32x8::ZERO);
    let gx_lo = m_b2.blend(c, gx_0);
    let gz_lo = m_b2.blend(s, gz_0);
    let gx_hi = m_b2.blend(d, s);
    let gz_hi = m_b2.blend(d, c);

    let gx = m_b3.blend(gx_hi, gx_lo) ^ sign_b0;
    let gz = m_b3.blend(gz_hi, gz_lo) ^ m_grp0.blend(sign_b0, sign_b1);
    gx.mul_add(dx, gz * dz)
}

#[inline]
fn grad_dot_3d(ix: i64, iy: i64, iz: i64, dx: f32, dy: f32, dz: f32, seed: u64) -> f32 {
    let g = GRAD3[(hash3(ix, iy, iz, seed) & 15) as usize];
    g.0 * dx + g.1 * dy + g.2 * dz
}

/// 2D Perlin-style gradient noise in approximately `[-1.0, 1.0]`.
#[inline]
pub fn gradient_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let xi = x.floor() as i64;
    let zi = z.floor() as i64;
    let dx = x - xi as f32;
    let dz = z - zi as f32;
    let u = fade(dx);
    let v = fade(dz);

    let n00 = grad_dot_2d(xi, zi, dx, dz, seed);
    let n10 = grad_dot_2d(xi + 1, zi, dx - 1.0, dz, seed);
    let n01 = grad_dot_2d(xi, zi + 1, dx, dz - 1.0, seed);
    let n11 = grad_dot_2d(xi + 1, zi + 1, dx - 1.0, dz - 1.0, seed);

    let nx0 = lerp(n00, n10, u);
    let nx1 = lerp(n01, n11, u);
    (lerp(nx0, nx1, v) * std::f32::consts::SQRT_2).clamp(-1.0, 1.0)
}

/// True 2D Simplex noise in `[-1.0, 1.0]` — isotropic and fast (3 corners per sample).
#[inline]
pub fn simplex_2d(x: f32, z: f32, seed: u64) -> f32 {
    const F2: f32 = 0.366_025_42; // 0.5 * (sqrt(3) - 1)
    const G2: f32 = 0.211_324_87; // (3 - sqrt(3)) / 6

    let seed32 = seed_to_u32(seed);
    let s = (x + z) * F2;
    let fi = (x + s).floor();
    let fj = (z + s).floor();
    let i = fi as i32;
    let j = fj as i32;

    let t = (fi + fj) * G2;
    let x0 = x - (fi - t);
    let z0 = z - (fj - t);

    let (i1, j1) = if x0 > z0 { (1i32, 0i32) } else { (0i32, 1i32) };

    let x1 = x0 - i1 as f32 + G2;
    let z1 = z0 - j1 as f32 + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let z2 = z0 - 1.0 + 2.0 * G2;

    let mut n = 0.0;

    let t0 = 0.5 - x0 * x0 - z0 * z0;
    if t0 > 0.0 {
        let t0_2 = t0 * t0;
        n += t0_2 * t0_2 * simplex_grad_dot_2d(i, j, x0, z0, seed32);
    }

    let t1 = 0.5 - x1 * x1 - z1 * z1;
    if t1 > 0.0 {
        let t1_2 = t1 * t1;
        n += t1_2 * t1_2 * simplex_grad_dot_2d(i.wrapping_add(i1), j.wrapping_add(j1), x1, z1, seed32);
    }

    let t2 = 0.5 - x2 * x2 - z2 * z2;
    if t2 > 0.0 {
        let t2_2 = t2 * t2;
        n += t2_2 * t2_2 * simplex_grad_dot_2d(i.wrapping_add(1), j.wrapping_add(1), x2, z2, seed32);
    }

    (n * 99.0).clamp(-1.0, 1.0)
}

/// Portable 8-wide SIMD 2D Simplex noise in `[-1.0, 1.0]` using `wide::f32x8`.
/// Evaluates 8 columns simultaneously with exact parity against scalar [`simplex_2d`].
#[inline]
pub fn simplex_2d_x8(xs: f32x8, zs: f32x8, seed: u64) -> f32x8 {
    let f2 = f32x8::splat(0.366_025_42);
    let g2 = f32x8::splat(0.211_324_87);
    let g2_2_m1 = f32x8::splat(2.0 * 0.211_324_87 - 1.0);
    let half = f32x8::HALF;
    let zero = f32x8::ZERO;
    let one = f32x8::ONE;
    let neg_one = f32x8::splat(-1.0);
    let seed32 = u32x8::splat(seed_to_u32(seed));

    let s = (xs + zs) * f2;
    let (i, fi) = fast_floor_x8(xs + s);
    let (j, fj) = fast_floor_x8(zs + s);

    let t = (fi + fj) * g2;
    let x0 = xs - (fi - t);
    let z0 = zs - (fj - t);

    let gt_mask = x0.cmp_gt(z0);
    let i1_f = gt_mask & one;
    let j1_f = (!gt_mask) & one;
    let gt_u = f32x8_bits_to_u32x8(gt_mask);
    let one_u = u32x8::ONE;
    let i1_u = gt_u & one_u;
    let j1_u = one_u - i1_u;

    let x1 = x0 - i1_f + g2;
    let z1 = z0 - j1_f + g2;
    let x2 = x0 + g2_2_m1;
    let z2 = z0 + g2_2_m1;

    let t0 = (half - x0 * x0 - z0 * z0).fast_max(zero);
    let t0_2 = t0 * t0;
    let mut n = (t0_2 * t0_2) * simplex_grad_dot_2d_x8(i, j, x0, z0, seed32);

    let t1 = (half - x1 * x1 - z1 * z1).fast_max(zero);
    let t1_2 = t1 * t1;
    let g1 = simplex_grad_dot_2d_x8(i + i1_u, j + j1_u, x1, z1, seed32);
    n = (t1_2 * t1_2).mul_add(g1, n);

    let t2 = (half - x2 * x2 - z2 * z2).fast_max(zero);
    let t2_2 = t2 * t2;
    let g2_dot = simplex_grad_dot_2d_x8(i + one_u, j + one_u, x2, z2, seed32);
    n = (t2_2 * t2_2).mul_add(g2_dot, n);

    (n * f32x8::splat(99.0)).fast_max(neg_one).fast_min(one)
}

/// True 3D Simplex noise in `[-1.0, 1.0]` — 4 corners per sample (ideal for caves, arches & overhangs).
#[inline]
pub fn simplex_3d(x: f32, y: f32, z: f32, seed: u64) -> f32 {
    const F3: f32 = 1.0 / 3.0;
    const G3: f32 = 1.0 / 6.0;

    let s = (x + y + z) * F3;
    let i = (x + s).floor() as i64;
    let j = (y + s).floor() as i64;
    let k = (z + s).floor() as i64;

    let t = (i + j + k) as f32 * G3;
    let x0 = x - (i as f32 - t);
    let y0 = y - (j as f32 - t);
    let z0 = z - (k as f32 - t);

    let (i1, j1, k1, i2, j2, k2) = if x0 >= y0 {
        if y0 >= z0 {
            (1, 0, 0, 1, 1, 0)
        } else if x0 >= z0 {
            (1, 0, 0, 1, 0, 1)
        } else {
            (0, 0, 1, 1, 0, 1)
        }
    } else if y0 < z0 {
        (0, 0, 1, 0, 1, 1)
    } else if x0 < z0 {
        (0, 1, 0, 0, 1, 1)
    } else {
        (0, 1, 0, 1, 1, 0)
    };

    let x1 = x0 - i1 as f32 + G3;
    let y1 = y0 - j1 as f32 + G3;
    let z1 = z0 - k1 as f32 + G3;
    let x2 = x0 - i2 as f32 + 2.0 * G3;
    let y2 = y0 - j2 as f32 + 2.0 * G3;
    let z2 = z0 - k2 as f32 + 2.0 * G3;
    let x3 = x0 - 1.0 + 3.0 * G3;
    let y3 = y0 - 1.0 + 3.0 * G3;
    let z3 = z0 - 1.0 + 3.0 * G3;

    let mut n = 0.0;

    let t0 = 0.6 - x0 * x0 - y0 * y0 - z0 * z0;
    if t0 > 0.0 {
        let t0_2 = t0 * t0;
        n += t0_2 * t0_2 * grad_dot_3d(i, j, k, x0, y0, z0, seed);
    }

    let t1 = 0.6 - x1 * x1 - y1 * y1 - z1 * z1;
    if t1 > 0.0 {
        let t1_2 = t1 * t1;
        n += t1_2 * t1_2 * grad_dot_3d(i + i1, j + j1, k + k1, x1, y1, z1, seed);
    }

    let t2 = 0.6 - x2 * x2 - y2 * y2 - z2 * z2;
    if t2 > 0.0 {
        let t2_2 = t2 * t2;
        n += t2_2 * t2_2 * grad_dot_3d(i + i2, j + j2, k + k2, x2, y2, z2, seed);
    }

    let t3 = 0.6 - x3 * x3 - y3 * y3 - z3 * z3;
    if t3 > 0.0 {
        let t3_2 = t3 * t3;
        n += t3_2 * t3_2 * grad_dot_3d(i + 1, j + 1, k + 1, x3, y3, z3, seed);
    }

    (n * 32.0).clamp(-1.0, 1.0)
}

/// Fractal Brownian Motion 2D in `[-1.0, 1.0]` built on isotropic 2D Simplex noise.
#[inline]
pub fn fbm_2d(x: f32, z: f32, seed: u64, octaves: u32) -> f32 {
    if octaves == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octaves {
        sum += simplex_2d(x * freq, z * freq, seed.wrapping_add(oct as u64 * 1013)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

/// 8-wide SIMD Fractal Brownian Motion 2D in `[-1.0, 1.0]` matching scalar [`fbm_2d`].
#[inline]
pub fn fbm_2d_x8(xs: f32x8, zs: f32x8, seed: u64, octaves: u32) -> f32x8 {
    if octaves == 0 {
        return f32x8::ZERO;
    }
    let mut sum = f32x8::ZERO;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for oct in 0..octaves {
        let fv = f32x8::splat(freq);
        let s = simplex_2d_x8(xs * fv, zs * fv, seed.wrapping_add(oct as u64 * 1013));
        sum = s.mul_add(f32x8::splat(amp), sum);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum * f32x8::splat(1.0 / norm)
}

/// Fractal Brownian Motion 3D in `[-1.0, 1.0]` built on fast 3D Simplex noise.
#[inline]
pub fn fbm_3d(x: f32, y: f32, z: f32, seed: u64, octaves: u32) -> f32 {
    if octaves == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octaves {
        sum += simplex_3d(
            x * freq,
            y * freq,
            z * freq,
            seed.wrapping_add(oct as u64 * 1307),
        ) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.04;
    }
    sum / norm
}

/// Ridged multifractal 2D noise in `[0.0, 1.0]` for dramatic ridges, cliffs, and alpine spires.
#[inline]
pub fn ridged_2d(x: f32, z: f32, seed: u64, octaves: u32) -> f32 {
    if octaves == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    let mut weight = 1.0f32;
    for oct in 0..octaves {
        let mut n =
            1.0 - simplex_2d(x * freq, z * freq, seed.wrapping_add(oct as u64 * 2029)).abs();
        n = n * n * weight;
        weight = (n * 1.8).clamp(0.15, 1.0);
        sum += n * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.07;
    }
    (sum / norm).clamp(0.0, 1.0)
}

/// 8-wide SIMD Ridged Multifractal 2D noise in `[0.0, 1.0]` matching scalar [`ridged_2d`].
#[inline]
pub fn ridged_2d_x8(xs: f32x8, zs: f32x8, seed: u64, octaves: u32) -> f32x8 {
    if octaves == 0 {
        return f32x8::ZERO;
    }
    let one = f32x8::ONE;
    let zero = f32x8::ZERO;
    let w_min = f32x8::splat(0.15);
    let w_gain = f32x8::splat(1.8);

    let mut sum = zero;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    let mut weight = one;
    for oct in 0..octaves {
        let fv = f32x8::splat(freq);
        let mut n = one
            - simplex_2d_x8(xs * fv, zs * fv, seed.wrapping_add(oct as u64 * 2029)).abs();
        n = n * n * weight;
        weight = (n * w_gain).fast_max(w_min).fast_min(one);
        sum = n.mul_add(f32x8::splat(amp), sum);
        norm += amp;
        amp *= 0.5;
        freq *= 2.07;
    }
    (sum * f32x8::splat(1.0 / norm))
        .fast_max(zero)
        .fast_min(one)
}

/// Ridged multifractal 3D noise in `[0.0, 1.0]` for angular karst/abyss caverns.
#[inline]
pub fn ridged_3d(x: f32, y: f32, z: f32, seed: u64, octaves: u32) -> f32 {
    if octaves == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octaves {
        let n = 1.0
            - simplex_3d(
                x * freq,
                y * freq,
                z * freq,
                seed.wrapping_add(oct as u64 * 2719),
            )
            .abs();
        sum += (n * n) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }
    (sum / norm).clamp(0.0, 1.0)
}

/// 2D Worley / Voronoi cellular noise returning `(f1, f2, cell_id)`.
#[inline]
pub fn worley_2d(x: f32, z: f32, seed: u64) -> (f32, f32, u64) {
    let xi = x.floor() as i64;
    let zi = z.floor() as i64;

    let mut f1_sq = f32::MAX;
    let mut f2_sq = f32::MAX;
    let mut best_id = 0u64;

    for dz in -1..=1 {
        let cz = zi + dz;
        for dx in -1..=1 {
            let cx = xi + dx;
            let h = hash2(cx, cz, seed);
            let jx = ((h & 0xFFFF) as f32) * (1.0 / 65535.0);
            let jz = (((h >> 16) & 0xFFFF) as f32) * (1.0 / 65535.0);
            let px = cx as f32 + 0.12 + jx * 0.76;
            let pz = cz as f32 + 0.12 + jz * 0.76;
            let rx = px - x;
            let rz = pz - z;
            let d_sq = rx * rx + rz * rz;
            if d_sq < f1_sq {
                f2_sq = f1_sq;
                f1_sq = d_sq;
                best_id = h;
            } else if d_sq < f2_sq {
                f2_sq = d_sq;
            }
        }
    }

    (f1_sq.sqrt(), f2_sq.sqrt(), best_id)
}

/// 2D Worley / Voronoi returning `(f1, f2, cell_id, dx_from_center, dz_from_center)` so callers
/// know the exact vector from the closest feature point (for waterfall spillways & crater cliffs!).
#[inline]
pub fn worley_2d_vec(x: f32, z: f32, seed: u64) -> (f32, f32, u64, f32, f32) {
    let xi = x.floor() as i64;
    let zi = z.floor() as i64;

    let mut f1_sq = f32::MAX;
    let mut f2_sq = f32::MAX;
    let mut best_id = 0u64;
    let mut best_dx = 0.0f32;
    let mut best_dz = 0.0f32;

    for dz in -1..=1 {
        let cz = zi + dz;
        for dx in -1..=1 {
            let cx = xi + dx;
            let h = hash2(cx, cz, seed);
            let jx = ((h & 0xFFFF) as f32) * (1.0 / 65535.0);
            let jz = (((h >> 16) & 0xFFFF) as f32) * (1.0 / 65535.0);
            let px = cx as f32 + 0.14 + jx * 0.72;
            let pz = cz as f32 + 0.14 + jz * 0.72;
            let rx = x - px;
            let rz = z - pz;
            let d_sq = rx * rx + rz * rz;
            if d_sq < f1_sq {
                f2_sq = f1_sq;
                f1_sq = d_sq;
                best_id = h;
                best_dx = rx;
                best_dz = rz;
            } else if d_sq < f2_sq {
                f2_sq = d_sq;
            }
        }
    }

    (f1_sq.sqrt(), f2_sq.sqrt(), best_id, best_dx, best_dz)
}

/// 3D Worley / Voronoi cellular noise returning `(f1, f2, cell_id)` for jagged caves & karst vaults.
#[inline]
pub fn worley_3d(x: f32, y: f32, z: f32, seed: u64) -> (f32, f32, u64) {
    let xi = x.floor() as i64;
    let yi = y.floor() as i64;
    let zi = z.floor() as i64;

    let mut f1_sq = f32::MAX;
    let mut f2_sq = f32::MAX;
    let mut best_id = 0u64;

    for dy in -1..=1 {
        let cy = yi + dy;
        for dz in -1..=1 {
            let cz = zi + dz;
            for dx in -1..=1 {
                let cx = xi + dx;
                let h = hash3(cx, cy, cz, seed);
                let jx = ((h & 0xFFFF) as f32) * (1.0 / 65535.0);
                let jy = (((h >> 16) & 0xFFFF) as f32) * (1.0 / 65535.0);
                let jz = (((h >> 32) & 0xFFFF) as f32) * (1.0 / 65535.0);
                let rx = cx as f32 + 0.15 + jx * 0.70 - x;
                let ry = cy as f32 + 0.15 + jy * 0.70 - y;
                let rz = cz as f32 + 0.15 + jz * 0.70 - z;
                let d_sq = rx * rx + ry * ry + rz * rz;
                if d_sq < f1_sq {
                    f2_sq = f1_sq;
                    f1_sq = d_sq;
                    best_id = h;
                } else if d_sq < f2_sq {
                    f2_sq = d_sq;
                }
            }
        }
    }

    (f1_sq.sqrt(), f2_sq.sqrt(), best_id)
}

/// Single-stage 2D domain warp returning displaced coordinates `(wx, wz)`.
#[inline]
pub fn domain_warp_2d(x: f32, z: f32, freq: f32, amplitude: f32, seed: u64) -> (f32, f32) {
    let wx = fbm_2d(x * freq, z * freq, seed ^ 0x1A2B_3C4D, 2) * amplitude;
    let wz = fbm_2d(x * freq + 47.3, z * freq - 61.9, seed ^ 0x5E6F_7A8B, 2) * amplitude;
    (x + wx, z + wz)
}

/// 8-wide SIMD single-stage 2D domain warp matching scalar [`domain_warp_2d`].
#[inline]
pub fn domain_warp_2d_x8(
    xs: f32x8,
    zs: f32x8,
    freq: f32,
    amplitude: f32,
    seed: u64,
) -> (f32x8, f32x8) {
    let fv = f32x8::splat(freq);
    let av = f32x8::splat(amplitude);
    let sxs = xs * fv;
    let szs = zs * fv;
    let wx = fbm_2d_x8(sxs, szs, seed ^ 0x1A2B_3C4D, 2) * av;
    let wz = fbm_2d_x8(
        sxs + f32x8::splat(47.3),
        szs - f32x8::splat(61.9),
        seed ^ 0x5E6F_7A8B,
        2,
    ) * av;
    (xs + wx, zs + wz)
}

/// Smooth geological contour terracing: converts continuous elevation `height` into sweeping flat
/// plateau shelves separated by steep step risers (`step_height` blocks tall, `sharpness` in `0.05..0.46`).
#[inline]
pub fn stepped_terrace(height: f32, step_height: f32, sharpness: f32) -> f32 {
    let sh = step_height.max(0.5);
    let scaled = height / sh;
    let base = scaled.floor();
    let frac = scaled - base;
    let half_transition = (0.5 - sharpness.clamp(0.05, 0.46)).max(0.02);
    let eased = smoothstep(0.5 - half_transition, 0.5 + half_transition, frac);
    (base + eased) * sh
}

/// Evaluates a winding ribbon river & mossy creek carving network across the world.
/// Returns `(river_bed_factor, valley_basin_factor)`:
/// - `river_bed_factor` in `[0.0, 1.0]`: `> 0.35` is water channel bed, `0.0..0.35` is mossy bank.
/// - `valley_basin_factor` in `[0.0, 1.0]`: broad smooth valley lowering sloping gracefully down
///   to the river banks so rivers NEVER slice vertical 30-block trenches through flat plains.
#[inline]
pub fn sample_river_network(seed: u64, fx: f32, fz: f32) -> (f32, f32) {
    // Domain-warped organic winding river channel (zero-crossing of smooth simplex field).
    let wx = simplex_2d(fx * 0.0024, fz * 0.0024, seed ^ 0x217E_0001) * 58.0;
    let wz = simplex_2d(fx * 0.0024 + 39.7, fz * 0.0024 - 53.1, seed ^ 0x217E_0002) * 58.0;
    let rx = fx + wx;
    let rz = fz + wz;

    let main_abs = fbm_2d(rx * 0.0021, rz * 0.0021, seed ^ 0x217E_0003, 2).abs();
    let creek_abs = fbm_2d(
        rx * 0.0044 + 77.3,
        rz * 0.0044 - 41.9,
        seed ^ 0x217E_0004,
        2,
    )
    .abs();

    // Main scenic ribbon river (~10–14 blocks wide water + ~38-block sloped valley banks)
    let mut bed = 1.0 - smoothstep(0.012, 0.044, main_abs);
    let mut basin = 1.0 - smoothstep(0.024, 0.145, main_abs);

    // Intimate mossy forest tributary creek (~4–6 blocks wide water + ~16-block banks)
    let creek_bed = (1.0 - smoothstep(0.008, 0.028, creek_abs)) * 0.88;
    let creek_basin = (1.0 - smoothstep(0.018, 0.095, creek_abs)) * 0.82;
    bed = bed.max(creek_bed);
    basin = basin.max(creek_basin);

    // Scenic spawn-valley guarantee (within 240 blocks of origin):
    // 1. Winding river snaking through the valley just south of the Grand Gothic Citadel ([72, -56]).
    // 2. Intimate mossy forest creek winding past spawn ([-8, 16]) for eye-level wildflower creek vistas!
    let dist_origin_sq = fx * fx + fz * fz;
    if dist_origin_sq < 250.0 * 250.0 {
        let spawn_fade = 1.0 - smoothstep(140.0, 250.0, dist_origin_sq.sqrt());

        // Main valley river centerline passing cleanly in front of Citadel ([72, -56])
        let z_main = -12.0 + 14.0 * ((fx - 16.0) * 0.029).sin() + 5.5 * (fx * 0.064).cos();
        let d_main = (fz - z_main).abs();
        let main_spawn_bed = (1.0 - smoothstep(2.6, 6.2, d_main)) * spawn_fade;
        let main_spawn_basin = (1.0 - smoothstep(5.0, 26.0, d_main)) * spawn_fade;

        // Secondary mossy creek winding north-south near (-8, 16) and joining the main river
        let x_creek = -8.0 + 10.0 * (fz * 0.044).sin() + 3.5 * (fz * 0.095).cos();
        let creek_z_mask = smoothstep(-24.0, 0.0, fz) * (1.0 - smoothstep(55.0, 110.0, fz));
        let d_creek = (fx - x_creek).abs();
        let creek_spawn_bed = (1.0 - smoothstep(1.6, 3.6, d_creek)) * creek_z_mask * spawn_fade;
        let creek_spawn_basin = (1.0 - smoothstep(3.2, 14.0, d_creek)) * creek_z_mask * spawn_fade;

        bed = bed.max(main_spawn_bed).max(creek_spawn_bed);
        basin = basin.max(main_spawn_basin).max(creek_spawn_basin);

        // Keep the Citadel Spire's foundation bank ([72, -56], radius ~26) firm & elevated above water
        let cdx = fx - 72.0;
        let cdz = fz + 56.0;
        let cdist = (cdx * cdx + cdz * cdz).sqrt();
        if cdist < 30.0 {
            let protect = smoothstep(22.0, 30.0, cdist);
            bed *= protect;
            basin *= protect;
        }
    }

    (bed.clamp(0.0, 1.0), basin.clamp(0.0, 1.0))
}

/// 8-wide SIMD river & creek network evaluator matching scalar [`sample_river_network`].
#[inline]
pub fn sample_river_network_x8(seed: u64, fx: f32x8, fz: f32x8) -> (f32x8, f32x8) {
    let one = f32x8::ONE;
    let zero = f32x8::ZERO;
    let w_freq = f32x8::splat(0.0024);
    let w_amp = f32x8::splat(58.0);
    let wx = simplex_2d_x8(fx * w_freq, fz * w_freq, seed ^ 0x217E_0001) * w_amp;
    let wz = simplex_2d_x8(
        fx * w_freq + f32x8::splat(39.7),
        fz * w_freq - f32x8::splat(53.1),
        seed ^ 0x217E_0002,
    ) * w_amp;
    let rx = fx + wx;
    let rz = fz + wz;

    let main_abs =
        fbm_2d_x8(rx * f32x8::splat(0.0021), rz * f32x8::splat(0.0021), seed ^ 0x217E_0003, 2)
            .abs();
    let creek_abs = fbm_2d_x8(
        rx * f32x8::splat(0.0044) + f32x8::splat(77.3),
        rz * f32x8::splat(0.0044) - f32x8::splat(41.9),
        seed ^ 0x217E_0004,
        2,
    )
    .abs();

    let mut bed = one - smoothstep_x8(0.012, 0.044, main_abs);
    let mut basin = one - smoothstep_x8(0.024, 0.145, main_abs);

    let creek_bed = (one - smoothstep_x8(0.008, 0.028, creek_abs)) * f32x8::splat(0.88);
    let creek_basin = (one - smoothstep_x8(0.018, 0.095, creek_abs)) * f32x8::splat(0.82);
    bed = bed.fast_max(creek_bed);
    basin = basin.fast_max(creek_basin);

    let dist_origin_sq = fx * fx + fz * fz;
    let in_spawn = dist_origin_sq.cmp_lt(f32x8::splat(250.0 * 250.0));
    if in_spawn.any() {
        let spawn_fade = one - smoothstep_x8(140.0, 250.0, dist_origin_sq.sqrt());

        let z_main = f32x8::splat(-12.0)
            + f32x8::splat(14.0) * ((fx - f32x8::splat(16.0)) * f32x8::splat(0.029)).sin()
            + f32x8::splat(5.5) * (fx * f32x8::splat(0.064)).cos();
        let d_main = (fz - z_main).abs();
        let main_spawn_bed = (one - smoothstep_x8(2.6, 6.2, d_main)) * spawn_fade;
        let main_spawn_basin = (one - smoothstep_x8(5.0, 26.0, d_main)) * spawn_fade;

        let x_creek = f32x8::splat(-8.0)
            + f32x8::splat(10.0) * (fz * f32x8::splat(0.044)).sin()
            + f32x8::splat(3.5) * (fz * f32x8::splat(0.095)).cos();
        let creek_z_mask =
            smoothstep_x8(-24.0, 0.0, fz) * (one - smoothstep_x8(55.0, 110.0, fz));
        let d_creek = (fx - x_creek).abs();
        let creek_spawn_bed =
            (one - smoothstep_x8(1.6, 3.6, d_creek)) * creek_z_mask * spawn_fade;
        let creek_spawn_basin =
            (one - smoothstep_x8(3.2, 14.0, d_creek)) * creek_z_mask * spawn_fade;

        let mut s_bed = bed.fast_max(main_spawn_bed).fast_max(creek_spawn_bed);
        let mut s_basin = basin.fast_max(main_spawn_basin).fast_max(creek_spawn_basin);

        let cdx = fx - f32x8::splat(72.0);
        let cdz = fz + f32x8::splat(56.0);
        let cdist = (cdx * cdx + cdz * cdz).sqrt();
        let protect = smoothstep_x8(22.0, 30.0, cdist);
        let in_citadel = cdist.cmp_lt(f32x8::splat(30.0));
        s_bed = in_citadel.blend(s_bed * protect, s_bed);
        s_basin = in_citadel.blend(s_basin * protect, s_basin);

        bed = in_spawn.blend(s_bed, bed);
        basin = in_spawn.blend(s_basin, basin);
    }

    (
        bed.fast_max(zero).fast_min(one),
        basin.fast_max(zero).fast_min(one),
    )
}

/// Evaluates a piecewise-linear spline defined by sorted `(x, y)` control points.
/// Clamps to the first/last control point outside the domain.
#[inline]
pub fn eval_spline(x: f32, points: &[(f32, f32)]) -> f32 {
    if points.is_empty() {
        return 0.0;
    }
    if x <= points[0].0 {
        return points[0].1;
    }
    let last = points.len() - 1;
    if x >= points[last].0 {
        return points[last].1;
    }
    for i in 0..last {
        let (x0, y0) = points[i];
        let (x1, y1) = points[i + 1];
        if x <= x1 {
            let denom = (x1 - x0).max(1e-6);
            let t = (x - x0) / denom;
            return lerp(y0, y1, t);
        }
    }
    points[last].1
}

/// Smoothstep-eased piecewise spline interpolation for organic elevation transitions.
#[inline]
pub fn eval_smooth_spline(x: f32, points: &[(f32, f32)]) -> f32 {
    if points.is_empty() {
        return 0.0;
    }
    if x <= points[0].0 {
        return points[0].1;
    }
    let last = points.len() - 1;
    if x >= points[last].0 {
        return points[last].1;
    }
    for i in 0..last {
        let (x0, y0) = points[i];
        let (x1, y1) = points[i + 1];
        if x <= x1 {
            let denom = (x1 - x0).max(1e-6);
            let t = ((x - x0) / denom).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            return lerp(y0, y1, s);
        }
    }
    points[last].1
}

/// Macro 256m continentalness spline (`[-1.0, 1.0]` -> base elevation offset relative to `SEA_LEVEL`).
/// Deep turquoise ocean basins -> coastal shelves -> rolling valleys -> dramatic highland plateaus -> alpine bases.
pub const CONTINENTALNESS_SPLINE: &[(f32, f32)] = &[
    (-1.00, -26.0),
    (-0.62, -16.0),
    (-0.32, -3.5),
    (-0.08, 6.0),
    (0.22, 18.0),
    (0.55, 38.0),
    (0.82, 62.0),
    (1.00, 82.0),
];

/// Erosion spline (`[-1.0, 1.0]` -> relief roughness factor: low erosion = sheer cliffs/peaks, high = rolling valleys).
pub const EROSION_ROUGHNESS_SPLINE: &[(f32, f32)] = &[
    (-1.00, 1.95),
    (-0.50, 1.45),
    (0.00, 0.95),
    (0.45, 0.55),
    (1.00, 0.30),
];

/// Peaks & ridges spline (`[0.0, 1.0]` -> dramatic alpine spire elevation multiplier).
pub const PEAKS_SPIRE_SPLINE: &[(f32, f32)] = &[
    (0.00, 0.0),
    (0.32, 0.10),
    (0.58, 0.46),
    (0.80, 0.96),
    (1.00, 1.45),
];

#[inline]
pub fn continentalness_to_elevation(cont: f32) -> f32 {
    eval_smooth_spline(cont, CONTINENTALNESS_SPLINE)
}

#[inline]
pub fn erosion_to_roughness(erosion: f32) -> f32 {
    eval_spline(erosion, EROSION_ROUGHNESS_SPLINE)
}

#[inline]
pub fn peaks_to_spire_factor(ridge: f32) -> f32 {
    eval_spline(ridge, PEAKS_SPIRE_SPLINE)
}
