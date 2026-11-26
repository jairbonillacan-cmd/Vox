//! Ruido determinista ultrarrápido (Value/FBM/Ridge 2D y 3D) en Rust puro sin dependencias externas.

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

#[inline]
pub fn hash_f32_2(x: i64, z: i64, seed: u64) -> f32 {
    ((hash2(x, z, seed) >> 40) as f32) * (1.0 / 16_777_215.0)
}

#[inline]
pub fn hash_f32_3(x: i64, y: i64, z: i64, seed: u64) -> f32 {
    ((hash3(x, y, z, seed) >> 40) as f32) * (1.0 / 16_777_215.0)
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Ruido suave 2D en el rango `[-1.0, 1.0]`.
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

/// Ruido suave 3D en el rango `[-1.0, 1.0]` para cuevas, arcos y voladizos.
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

/// Fractal Brownian Motion 2D en `[-1.0, 1.0]`.
pub fn fbm_2d(x: f32, z: f32, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octaves {
        sum += value_noise_2d(x * freq, z * freq, seed.wrapping_add(oct as u64 * 1013)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

/// Ruido de crestas (*Ridged Multifractal*) en `[0.0, 1.0]` para acantilados y montañas escarpadas.
pub fn ridged_2d(x: f32, z: f32, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octaves {
        let n = 1.0 - value_noise_2d(x * freq, z * freq, seed.wrapping_add(oct as u64 * 2029)).abs();
        sum += (n * n) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }
    sum / norm
}
