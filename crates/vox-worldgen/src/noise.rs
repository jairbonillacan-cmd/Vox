//! Deterministic procedural noise suite for Vox world generation:
//! - Fast 2D/3D spatial hashing
//! - 2D/3D Value noise & Gradient noise
//! - True 2D & 3D Simplex noise (isotropic, zero axis-aligned grid artifacts)
//! - Fractional Brownian Motion (FBM) & Ridged Multifractal noise
//! - 2D & 3D Worley/Voronoi cellular noise returning `(f1, f2, cell_id)`
//! - Domain warping & piecewise-linear / smooth Hermite terrain splines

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

// 12 isotropic 2D gradient directions (unit-length approximations).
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

    let s = (x + z) * F2;
    let i = (x + s).floor() as i64;
    let j = (z + s).floor() as i64;

    let t = (i + j) as f32 * G2;
    let x0 = x - (i as f32 - t);
    let z0 = z - (j as f32 - t);

    let (i1, j1) = if x0 > z0 { (1i64, 0i64) } else { (0i64, 1i64) };

    let x1 = x0 - i1 as f32 + G2;
    let z1 = z0 - j1 as f32 + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let z2 = z0 - 1.0 + 2.0 * G2;

    let mut n = 0.0;

    let t0 = 0.5 - x0 * x0 - z0 * z0;
    if t0 > 0.0 {
        let t0_2 = t0 * t0;
        n += t0_2 * t0_2 * grad_dot_2d(i, j, x0, z0, seed);
    }

    let t1 = 0.5 - x1 * x1 - z1 * z1;
    if t1 > 0.0 {
        let t1_2 = t1 * t1;
        n += t1_2 * t1_2 * grad_dot_2d(i + i1, j + j1, x1, z1, seed);
    }

    let t2 = 0.5 - x2 * x2 - z2 * z2;
    if t2 > 0.0 {
        let t2_2 = t2 * t2;
        n += t2_2 * t2_2 * grad_dot_2d(i + 1, j + 1, x2, z2, seed);
    }

    // Scale to normalized [-1, 1] range.
    (n * 99.0).clamp(-1.0, 1.0)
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
        let mut n = 1.0 - simplex_2d(x * freq, z * freq, seed.wrapping_add(oct as u64 * 2029)).abs();
        n = n * n * weight;
        weight = (n * 1.8).clamp(0.15, 1.0);
        sum += n * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.07;
    }
    (sum / norm).clamp(0.0, 1.0)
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

/// 2D Worley / Voronoi cellular noise returning `(f1, f2, cell_id)`:
/// - `f1`: Euclidean distance to the closest cell feature point
/// - `f2`: Euclidean distance to the second-closest cell feature point (`f2 - f1` yields crisp borders!)
/// - `cell_id`: Deterministic 64-bit hash of the winning cell (for discrete stepped basalt columns / sky pillars)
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
            // Keep jitter within [0.12, 0.88] so cells form clean hexagonal/polygonal columns.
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

/// Macro continentalness spline (`[-1.0, 1.0]` -> base world elevation relative to sea level).
/// Deep oceans -> coastal shelves -> rolling lowlands -> highland plateaus -> mountain bases.
pub const CONTINENTALNESS_SPLINE: &[(f32, f32)] = &[
    (-1.00, -14.0),
    (-0.62, -9.0),
    (-0.32, -1.5),
    (-0.10, 4.0),
    (0.22, 11.0),
    (0.55, 22.0),
    (0.82, 34.0),
    (1.00, 42.0),
];

/// Erosion spline (`[-1.0, 1.0]` -> relief roughness factor: low erosion = sharp cliffs/peaks, high = flat meadows/plateaus).
pub const EROSION_ROUGHNESS_SPLINE: &[(f32, f32)] = &[
    (-1.00, 1.65),
    (-0.50, 1.25),
    (0.00, 0.85),
    (0.45, 0.45),
    (1.00, 0.22),
];

/// Peaks & ridges spline (`[0.0, 1.0]` -> dramatic alpine spire elevation multiplier).
pub const PEAKS_SPIRE_SPLINE: &[(f32, f32)] = &[
    (0.00, 0.0),
    (0.35, 0.12),
    (0.62, 0.45),
    (0.82, 0.85),
    (1.00, 1.25),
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
