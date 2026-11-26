//! Generador artístico del atlas `Texture2DArray` PBR 16×16 de 83 capas con cadena completa
//! de 5 niveles de mipmaps (`16 → 8 → 4 → 2 → 1`) generada en espacio lineal correcto.
//!
//! - Albedo (`Rgba8UnormSrgb`): paletas naturales cohesionadas con ruido periódico toroidal
//!   sin costuras para quads greedy-merged.
//! - PBR (`Rgba8Unorm`):
//!   - `R`: roughness (`0..255`)
//!   - `G`: micro_ao (`0..255`)
//!   - `B`: emissive_mask (`0..255`)
//!   - `A`: height / micro-bump (`0..255`)

use vox_voxel::tile;

pub const TILE_SIZE: u32 = 16;
pub const MIP_LEVELS: u32 = 5; // 16, 8, 4, 2, 1

/// Conjunto completo de texturas `Texture2DArray` PBR + sampler anisotrópico 8×.
pub struct VoxelTextureBundle {
    pub albedo_texture: wgpu::Texture,
    pub albedo_view: wgpu::TextureView,
    pub pbr_texture: wgpu::Texture,
    pub pbr_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

#[derive(Clone, Copy)]
struct Texel {
    rgb: [f32; 3], // sRGB 0..1
    alpha: f32,
    roughness: f32,
    micro_ao: f32,
    emissive: f32,
    height: f32,
}

impl Texel {
    #[inline]
    fn new(rgb: [u8; 3], roughness: f32, micro_ao: f32, emissive: f32, height: f32) -> Self {
        Self {
            rgb: [
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0,
            ],
            alpha: 1.0,
            roughness: roughness.clamp(0.04, 1.0),
            micro_ao: micro_ao.clamp(0.45, 1.0),
            emissive: emissive.clamp(0.0, 1.0),
            height: height.clamp(0.0, 1.0),
        }
    }

    #[inline]
    fn with_alpha(mut self, a: f32) -> Self {
        self.alpha = a.clamp(0.0, 1.0);
        self
    }

    #[inline]
    fn to_albedo_rgba8(self) -> [u8; 4] {
        [
            (self.rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.alpha.clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }

    #[inline]
    fn to_pbr_rgba8(self) -> [u8; 4] {
        [
            (self.roughness.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.micro_ao.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.emissive.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.height.clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }
}

#[inline]
fn hash_u32(x: u32, y: u32, salt: u32) -> u32 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        ^ salt.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

#[inline]
fn hash_f(x: u32, y: u32, salt: u32) -> f32 {
    (hash_u32(x, y, salt) & 0xFFFF) as f32 / 65535.0
}

/// Ruido bilinear suave y estrictamente periódico en una rejilla toroidal `period × period`
/// (garantiza que las texturas 16×16 se repitan sin ninguna costura visible en quads greedy).
#[inline]
fn tile_noise(x: u32, y: u32, period: u32, salt: u32) -> f32 {
    let fx = (x as f32 / TILE_SIZE as f32) * period as f32;
    let fy = (y as f32 / TILE_SIZE as f32) * period as f32;
    let x0 = fx.floor() as u32 % period;
    let y0 = fy.floor() as u32 % period;
    let x1 = (x0 + 1) % period;
    let y1 = (y0 + 1) % period;
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);

    let v00 = hash_f(x0, y0, salt);
    let v10 = hash_f(x1, y0, salt);
    let v01 = hash_f(x0, y1, salt);
    let v11 = hash_f(x1, y1, salt);
    let a = v00 + (v10 - v00) * sx;
    let b = v01 + (v11 - v01) * sx;
    a + (b - a) * sy
}

#[inline]
fn tile_fbm(x: u32, y: u32, salt: u32) -> f32 {
    let n1 = tile_noise(x, y, 4, salt);
    let n2 = tile_noise(x, y, 8, salt ^ 0x51A7);
    let n3 = hash_f(x & 15, y & 15, salt ^ 0x9E37);
    n1 * 0.56 + n2 * 0.30 + n3 * 0.14
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round().clamp(0.0, 255.0) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round().clamp(0.0, 255.0) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Interpola en rampa de 3 colores (sombra fría -> tono medio -> luz cálida) para acabado pictórico.
#[inline]
fn ramp3(shadow: [u8; 3], mid: [u8; 3], light: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        lerp_rgb(shadow, mid, t * 2.0)
    } else {
        lerp_rgb(mid, light, (t - 0.5) * 2.0)
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Genera un bloque de follaje orgánico en racimos (sin ruido estridente anti-parpadeo).
fn make_leaves(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
    roughness: f32,
) -> Texel {
    let cluster = tile_noise(x, y, 4, salt);
    let sub = tile_noise(x, y, 8, salt ^ 0x3311);
    let leaf_shape = ((x.wrapping_add(y * 3)) & 3) as f32 * 0.04;
    let v = (cluster * 0.62 + sub * 0.30 + leaf_shape).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    let ao = 0.72 + v * 0.28;
    let height = 0.25 + v * 0.72;
    Texel::new(rgb, roughness - v * 0.06, ao, 0.0, height)
}

/// Genera hierba superior pictórica con briznas sutiles y transición suave.
fn make_grass_top(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
) -> Texel {
    let patch = tile_noise(x, y, 4, salt);
    let blade = tile_noise(x, y, 8, salt ^ 0x71B3);
    let tuft = if hash_u32(x, y, salt ^ 0x22).is_multiple_of(9) {
        0.14
    } else if hash_u32(x, y, salt ^ 0x44).is_multiple_of(11) {
        -0.12
    } else {
        0.0
    };
    let v = (patch * 0.58 + blade * 0.42 + tuft).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(rgb, 0.88 - v * 0.06, 0.84 + v * 0.16, 0.0, 0.35 + v * 0.55)
}

/// Genera cara lateral de pasto colgante sobre tierra/barro.
#[allow(clippy::too_many_arguments)]
fn make_grass_side(
    x: u32,
    y: u32,
    salt: u32,
    top_shadow: [u8; 3],
    top_mid: [u8; 3],
    top_light: [u8; 3],
    soil_shadow: [u8; 3],
    soil_mid: [u8; 3],
    soil_light: [u8; 3],
    soil_rough: f32,
) -> Texel {
    // Borde ondulado y periódico en X para que se una perfectamente entre bloques vecinos
    let wave = (tile_noise(x, 0, 4, salt ^ 0xA5A5) * 3.0).round() as u32;
    let fringe = 3 + wave.min(3);
    let fbm = tile_fbm(x, y, salt);
    if y < fringe {
        let grad = 1.0 - (y as f32 / (fringe as f32 + 0.5)) * 0.25;
        let rgb = ramp3(top_shadow, top_mid, top_light, (fbm * 0.7 + grad * 0.35).clamp(0.0, 1.0));
        Texel::new(rgb, 0.86, 0.86 + grad * 0.12, 0.0, 0.72 + fbm * 0.22)
    } else if y == fringe {
        // Sombra suave debajo del voladizo del césped
        let rgb = lerp_rgb(soil_shadow, top_shadow, 0.32);
        Texel::new(rgb, soil_rough, 0.72, 0.0, 0.32)
    } else {
        let pebble = if hash_u32(x, y, salt ^ 0x67).is_multiple_of(29) {
            0.22
        } else {
            0.0
        };
        let v = (fbm + pebble).clamp(0.0, 1.0);
        let rgb = ramp3(soil_shadow, soil_mid, soil_light, v);
        Texel::new(rgb, soil_rough, 0.84 + v * 0.14, 0.0, 0.25 + v * 0.45)
    }
}

/// Genera anillos concéntricos de madera cortada con corteza exterior.
fn make_wood_top(
    x: u32,
    y: u32,
    salt: u32,
    bark: [u8; 3],
    ring_dark: [u8; 3],
    ring_light: [u8; 3],
) -> Texel {
    let border = x == 0 || y == 0 || x == 15 || y == 15;
    let fbm = tile_fbm(x, y, salt);
    if border {
        let rgb = lerp_rgb(bark, ring_dark, fbm * 0.22);
        return Texel::new(rgb, 0.86, 0.80, 0.0, 0.78);
    }
    let dx = x as f32 - 7.5;
    let dy = y as f32 - 7.5;
    let r = (dx * dx + dy * dy).sqrt() + (fbm - 0.5) * 0.75;
    let ring = ((r * std::f32::consts::PI * 0.95).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
    let rgb = lerp_rgb(ring_dark, ring_light, ring);
    Texel::new(rgb, 0.78 + (1.0 - ring) * 0.08, 0.86 + ring * 0.12, 0.0, 0.40 + ring * 0.35)
}

/// Genera corteza vertical acanalada con vetas suaves y periódicas.
fn make_bark_vertical(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
    roughness: f32,
) -> Texel {
    let ridge = tile_noise(x, y / 2, 8, salt);
    let grain = tile_noise(x, y, 4, salt ^ 0x17E1);
    let furrow = (x as f32 * std::f32::consts::TAU / 4.0 + grain * 1.4).sin() * 0.5 + 0.5;
    let v = (ridge * 0.45 + furrow * 0.40 + grain * 0.15).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(rgb, roughness, 0.72 + v * 0.28, 0.0, 0.20 + v * 0.72)
}

/// Genera roca/terracota sedimentaria con estratos horizontales suaves.
fn make_strata(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
    roughness: f32,
) -> Texel {
    let warp = tile_noise(x, y, 4, salt ^ 0x2A2A);
    let band_y = (y as f32 + warp * 1.6) * std::f32::consts::TAU / 8.0;
    let strata = band_y.sin() * 0.5 + 0.5;
    let fine = tile_fbm(x, y, salt);
    let v = (strata * 0.52 + fine * 0.48).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(rgb, roughness, 0.80 + v * 0.18, 0.0, 0.30 + v * 0.58)
}

/// Genera mampostería de ladrillos antiguos con mortero y biselado sutil.
fn make_bricks(
    x: u32,
    y: u32,
    salt: u32,
    mortar_rgb: [u8; 3],
    brick_shadow: [u8; 3],
    brick_mid: [u8; 3],
    brick_light: [u8; 3],
) -> Texel {
    let row = y / 4;
    let offset = (row & 1) * 4;
    let lx = (x + offset) % 8;
    let ly = y % 4;
    let is_mortar = ly == 0 || lx == 0;
    let fbm = tile_fbm(x, y, salt);
    if is_mortar {
        let rgb = lerp_rgb(mortar_rgb, brick_shadow, fbm * 0.25);
        return Texel::new(rgb, 0.94, 0.64, 0.0, 0.14);
    }
    let brick_id = hash_f(((x + offset) / 8) % 2, row, salt ^ 0xB41C);
    let bevel = if ly == 1 || lx == 1 {
        0.14
    } else if ly == 3 || lx == 7 {
        -0.12
    } else {
        0.0
    };
    let v = (0.35 + brick_id * 0.30 + fbm * 0.35 + bevel).clamp(0.0, 1.0);
    let rgb = ramp3(brick_shadow, brick_mid, brick_light, v);
    Texel::new(rgb, 0.84 - bevel * 0.2, 0.84 + v * 0.15, 0.0, 0.55 + v * 0.38)
}

/// Genera coral arrecifal poroso con volumen cálido.
fn make_coral(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
) -> Texel {
    let fbm = tile_fbm(x, y, salt);
    let pore = hash_u32(x, y, salt ^ 0xC04A).is_multiple_of(7);
    let v = if pore { (fbm * 0.35).clamp(0.0, 1.0) } else { (0.35 + fbm * 0.65).clamp(0.0, 1.0) };
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(rgb, 0.78, if pore { 0.62 } else { 0.88 + v * 0.12 }, 0.0, if pore { 0.18 } else { 0.65 + v * 0.30 })
}

fn eval_texel(layer: u32, x: u32, y: u32) -> Texel {
    let salt = layer.wrapping_mul(131).wrapping_add(17);
    let fbm = tile_fbm(x, y, salt);

    match layer as u16 {
        // --- 0..=15: Capas base ---
        tile::STONE => {
            let crack = tile_noise(x, y, 8, salt ^ 0x5701);
            let strata = ((y as f32 * 0.85 + tile_noise(x, y, 4, salt) * 2.0).sin() * 0.5 + 0.5) * 0.35;
            let dip = if crack < 0.14 { -0.22 } else { 0.0 };
            let v = (0.38 + fbm * 0.45 + strata + dip).clamp(0.0, 1.0);
            let rgb = ramp3([104, 109, 118], [136, 140, 145], [166, 168, 168], v);
            Texel::new(rgb, 0.86, 0.76 + v * 0.22, 0.0, 0.28 + v * 0.62)
        }
        tile::GRASS_TOP => make_grass_top(x, y, salt, [64, 114, 52], [92, 146, 62], [130, 174, 78]),
        tile::GRASS_SIDE => make_grass_side(
            x, y, salt,
            [64, 114, 52], [92, 146, 62], [126, 168, 76],
            [86, 62, 46], [118, 86, 62], [142, 108, 78],
            0.91,
        ),
        tile::DIRT => {
            let pebble = if hash_u32(x, y, salt ^ 0xD147).is_multiple_of(23) { 0.20 } else { 0.0 };
            let v = (fbm + pebble).clamp(0.0, 1.0);
            let rgb = ramp3([86, 60, 44], [118, 86, 62], [144, 110, 80], v);
            Texel::new(rgb, 0.92, 0.80 + v * 0.18, 0.0, 0.30 + v * 0.52)
        }
        tile::BIRCH_SIDE => {
            let lenticel_seed = hash_u32(x / 3, y, salt ^ 0xB14C);
            let is_lenticel = (y % 4 == 1 && (lenticel_seed & 7) < 3)
                || (y % 5 == 3 && (lenticel_seed & 15) == 0);
            let is_knot = (y == 6 || y == 7) && (x == 9 || x == 10);
            let paper = tile_noise(x, y, 4, salt ^ 0x9911);
            if is_knot {
                Texel::new(lerp_rgb([46, 42, 40], [72, 66, 60], fbm), 0.88, 0.62, 0.0, 0.22)
            } else if is_lenticel {
                Texel::new(lerp_rgb([62, 60, 58], [108, 104, 98], fbm), 0.84, 0.72, 0.0, 0.32)
            } else {
                let rgb = ramp3([206, 202, 192], [228, 224, 214], [244, 240, 232], paper * 0.7 + fbm * 0.3);
                Texel::new(rgb, 0.76, 0.90 + paper * 0.10, 0.0, 0.65 + paper * 0.28)
            }
        }
        tile::BIRCH_TOP => make_wood_top(x, y, salt, [224, 220, 210], [154, 120, 82], [194, 160, 116]),
        tile::LEAVES_GREEN => make_leaves(x, y, salt, [44, 88, 44], [72, 132, 54], [116, 168, 72], 0.76),
        tile::LEAVES_GOLD => make_leaves(x, y, salt, [148, 86, 28], [204, 140, 42], [238, 188, 76], 0.75),
        tile::OAK_SIDE => make_bark_vertical(x, y, salt, [64, 46, 34], [96, 72, 52], [122, 94, 68], 0.85),
        tile::WATER => {
            let ripple = ((x as f32 + y as f32) * std::f32::consts::TAU / 16.0).sin() * 0.5 + 0.5;
            let rgb = ramp3([32, 116, 148], [46, 142, 172], [86, 182, 206], fbm * 0.6 + ripple * 0.4);
            Texel::new(rgb, 0.08, 0.96, 0.0, 0.50 + ripple * 0.25).with_alpha(0.82)
        }
        tile::GLOW_MUSHROOM_CYAN => {
            let spot = tile_noise(x, y, 8, salt ^ 0xC4A0) > 0.76
                || ((x == 4 && y == 5) || (x == 11 && y == 4) || (x == 7 && y == 11) || (x == 13 && y == 12));
            if spot {
                Texel::new([170, 255, 252], 0.24, 1.0, 0.98, 0.94)
            } else {
                let gill_var = tile_noise(x, y, 4, salt ^ 0x4121);
                let rgb = ramp3([14, 118, 134], [28, 178, 188], [76, 224, 226], gill_var * 0.65 + fbm * 0.35);
                Texel::new(rgb, 0.40, 0.80 + fbm * 0.18, 0.36 + fbm * 0.14, 0.48 + fbm * 0.36)
            }
        }
        tile::SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.5) * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            let v = (wave * 0.45 + fbm * 0.55).clamp(0.0, 1.0);
            let rgb = ramp3([190, 168, 122], [216, 198, 150], [234, 218, 174], v);
            Texel::new(rgb, 0.88, 0.88 + v * 0.12, 0.0, 0.38 + v * 0.42)
        }
        tile::SLATE => make_strata(x, y, salt, [56, 64, 76], [78, 86, 98], [104, 112, 124], 0.80),
        tile::RUIN_BRICK => make_bricks(x, y, salt, [122, 122, 116], [156, 154, 144], [186, 184, 174], [208, 206, 196]),
        tile::MOSS_STONE => {
            let moss_mask = tile_noise(x, y, 4, salt ^ 0x4055) + (fbm - 0.5) * 0.25;
            if moss_mask > 0.52 {
                let t = ((moss_mask - 0.52) / 0.48).clamp(0.0, 1.0);
                let rgb = ramp3([54, 96, 46], [76, 128, 60], [108, 154, 74], t);
                Texel::new(rgb, 0.89, 0.82 + t * 0.16, 0.0, 0.65 + t * 0.28)
            } else {
                let rgb = ramp3([96, 100, 106], [126, 130, 134], [154, 156, 158], fbm);
                Texel::new(rgb, 0.85, 0.78 + fbm * 0.18, 0.0, 0.30 + fbm * 0.45)
            }
        }
        tile::WILDFLOWER_BLUE => {
            let center = (x == 4 && y == 4) || (x == 11 && y == 11) || (x == 12 && y == 3);
            let petal = (x == 4 && (y == 3 || y == 5))
                || (y == 4 && (x == 3 || x == 5))
                || (x == 11 && (y == 10 || y == 12))
                || (y == 11 && (x == 10 || x == 12))
                || (x == 12 && y == 2)
                || (x == 13 && y == 3)
                || (x == 6 && y == 12);
            if center {
                Texel::new([246, 224, 114], 0.72, 0.98, 0.0, 0.92)
            } else if petal {
                Texel::new(lerp_rgb([84, 158, 246], [134, 198, 255], fbm), 0.74, 0.95, 0.0, 0.86)
            } else {
                make_grass_top(x, y, salt, [62, 112, 50], [90, 144, 62], [122, 168, 74])
            }
        }

        // --- 16..=30: Piedras, estratos y arquitectura antigua ---
        tile::GRANITE => {
            let speck = hash_u32(x, y, salt ^ 0x94A1) % 9;
            let rgb = if speck == 0 {
                [214, 196, 188]
            } else if speck == 1 {
                [108, 86, 82]
            } else {
                ramp3([136, 102, 94], [166, 128, 118], [192, 156, 144], fbm)
            };
            Texel::new(rgb, 0.78, 0.82 + fbm * 0.16, 0.0, 0.35 + fbm * 0.55)
        }
        tile::LIMESTONE => make_strata(x, y, salt, [168, 162, 144], [194, 189, 172], [216, 212, 196], 0.85),
        tile::CHALK => {
            let flint = hash_u32(x, y, salt ^ 0xC4A1).is_multiple_of(37);
            let rgb = if flint {
                [172, 174, 172]
            } else {
                ramp3([214, 212, 204], [232, 230, 222], [246, 245, 240], fbm)
            };
            Texel::new(rgb, 0.92, 0.88 + fbm * 0.12, 0.0, 0.45 + fbm * 0.40)
        }
        tile::BASALT => make_bark_vertical(x, y, salt, [40, 42, 48], [58, 61, 68], [80, 84, 92], 0.76),
        tile::BASALT_TOP => {
            // Patrón de juntas hexagonales/columnares
            let cx = (x as i32 - 8).abs();
            let cy = (y as i32 - 8).abs();
            let hex_rim = (cx + cy > 10) || x == 0 || y == 0 || x == 15 || y == 15;
            if hex_rim {
                Texel::new([34, 36, 42], 0.84, 0.66, 0.0, 0.24)
            } else {
                let rgb = ramp3([48, 50, 56], [64, 67, 74], [84, 88, 96], fbm);
                Texel::new(rgb, 0.74, 0.86 + fbm * 0.12, 0.0, 0.62 + fbm * 0.26)
            }
        }
        tile::OBSIDIAN => {
            let glint = tile_noise(x, y, 8, salt ^ 0x0B51);
            let rgb = ramp3([20, 16, 30], [34, 26, 48], [76, 54, 104], glint * 0.65 + fbm * 0.35);
            Texel::new(rgb, 0.22 + (1.0 - glint) * 0.14, 0.82 + glint * 0.18, 0.0, 0.40 + glint * 0.55)
        }
        tile::TERRACOTTA_RED => make_strata(x, y, salt, [142, 58, 42], [176, 78, 56], [202, 102, 74], 0.85),
        tile::TERRACOTTA_ORANGE => make_strata(x, y, salt, [168, 86, 46], [200, 114, 62], [224, 144, 84], 0.85),
        tile::TERRACOTTA_OCHRE => make_strata(x, y, salt, [174, 128, 60], [206, 160, 84], [228, 188, 112], 0.86),
        tile::TERRACOTTA_BROWN => make_strata(x, y, salt, [92, 58, 40], [122, 82, 58], [148, 104, 74], 0.87),
        tile::SANDSTONE => make_strata(x, y, salt, [184, 158, 108], [212, 188, 136], [232, 210, 162], 0.86),
        tile::RED_SANDSTONE => make_strata(x, y, salt, [156, 84, 52], [190, 110, 72], [216, 138, 94], 0.86),
        tile::DARK_RUIN_BRICK => make_bricks(x, y, salt, [54, 56, 62], [72, 75, 82], [92, 96, 104], [116, 120, 128]),
        tile::ANCIENT_PILLAR_SIDE => {
            // Estrías clásicas verticales con moldura superior e inferior
            if y == 0 || y == 1 || y == 14 || y == 15 {
                let rgb = ramp3([166, 162, 148], [196, 192, 178], [216, 212, 198], fbm);
                Texel::new(rgb, 0.78, 0.84, 0.0, 0.82)
            } else {
                let flute = (x as f32 * std::f32::consts::TAU / 4.0).cos() * 0.5 + 0.5;
                let v = (flute * 0.72 + fbm * 0.28).clamp(0.0, 1.0);
                let rgb = ramp3([158, 154, 140], [198, 194, 180], [224, 220, 206], v);
                Texel::new(rgb, 0.76, 0.74 + flute * 0.26, 0.0, 0.28 + flute * 0.64)
            }
        }
        tile::ANCIENT_PILLAR_TOP => {
            let edge = x == 0 || y == 0 || x == 15 || y == 15;
            let inset = x == 2 || y == 2 || x == 13 || y == 13;
            let rgb = if edge {
                [156, 152, 138]
            } else if inset {
                [168, 164, 150]
            } else {
                ramp3([180, 176, 162], [202, 198, 184], [220, 216, 202], fbm)
            };
            Texel::new(rgb, 0.78, if inset { 0.76 } else { 0.92 }, 0.0, if inset { 0.35 } else { 0.72 })
        }

        // --- 31..=50: Suelos, pastos de biomas, nieve y hielo ---
        tile::GRASS_AUTUMN_TOP => make_grass_top(x, y, salt, [132, 92, 36], [172, 128, 54], [206, 162, 74]),
        tile::GRASS_AUTUMN_SIDE => make_grass_side(
            x, y, salt,
            [132, 92, 36], [172, 128, 54], [202, 156, 70],
            [86, 60, 44], [116, 84, 60], [140, 104, 76],
            0.91,
        ),
        tile::GRASS_TAIGA_TOP => make_grass_top(x, y, salt, [46, 84, 60], [68, 110, 78], [94, 136, 98]),
        tile::GRASS_TAIGA_SIDE => make_grass_side(
            x, y, salt,
            [46, 84, 60], [68, 110, 78], [92, 132, 96],
            [78, 56, 42], [108, 78, 56], [130, 96, 70],
            0.92,
        ),
        tile::GRASS_SAVANNA_TOP => make_grass_top(x, y, salt, [136, 126, 54], [170, 160, 76], [200, 188, 102]),
        tile::GRASS_SAVANNA_SIDE => make_grass_side(
            x, y, salt,
            [136, 126, 54], [170, 160, 76], [198, 184, 98],
            [102, 68, 48], [132, 92, 64], [156, 114, 80],
            0.91,
        ),
        tile::GRASS_LAVENDER_TOP => {
            let speck = hash_u32(x, y, salt ^ 0x1A7E).is_multiple_of(7);
            if speck {
                Texel::new(lerp_rgb([154, 114, 212], [190, 156, 238], fbm), 0.80, 0.96, 0.0, 0.88)
            } else {
                make_grass_top(x, y, salt, [86, 96, 116], [118, 112, 152], [152, 136, 188])
            }
        }
        tile::GRASS_LAVENDER_SIDE => make_grass_side(
            x, y, salt,
            [88, 92, 118], [122, 112, 158], [154, 134, 192],
            [86, 62, 48], [116, 86, 64], [138, 106, 80],
            0.90,
        ),
        tile::GRASS_SWAMP_TOP => make_grass_top(x, y, salt, [52, 76, 46], [74, 102, 64], [98, 126, 78]),
        tile::GRASS_SWAMP_SIDE => make_grass_side(
            x, y, salt,
            [52, 76, 46], [74, 102, 64], [96, 122, 76],
            [48, 38, 32], [70, 56, 46], [90, 74, 60],
            0.68,
        ),
        tile::PODZOL_TOP => {
            let needle = hash_u32(x, y, salt ^ 0x90D2).is_multiple_of(5);
            let rgb = if needle {
                lerp_rgb([138, 86, 46], [164, 108, 58], fbm)
            } else {
                ramp3([78, 52, 34], [108, 74, 48], [132, 92, 58], fbm)
            };
            Texel::new(rgb, 0.93, 0.78 + fbm * 0.20, 0.0, 0.35 + fbm * 0.50)
        }
        tile::PODZOL_SIDE => make_grass_side(
            x, y, salt,
            [82, 54, 34], [112, 76, 48], [142, 96, 58],
            [82, 58, 42], [112, 82, 58], [136, 102, 74],
            0.92,
        ),
        tile::MUD => {
            let puddle = tile_noise(x, y, 4, salt ^ 0x40D0);
            let rgb = ramp3([48, 38, 32], [70, 56, 46], [92, 74, 60], fbm);
            let wet = if puddle > 0.55 { 0.38 } else { 0.68 };
            Texel::new(rgb, wet, 0.78 + fbm * 0.18, 0.0, 0.25 + fbm * 0.45)
        }
        tile::WHITE_SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.0) * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            let v = (wave * 0.4 + fbm * 0.6).clamp(0.0, 1.0);
            let rgb = ramp3([216, 210, 192], [235, 230, 212], [248, 245, 234], v);
            Texel::new(rgb, 0.86, 0.90 + v * 0.10, 0.0, 0.42 + v * 0.36)
        }
        tile::RED_SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.2) * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            let v = (wave * 0.45 + fbm * 0.55).clamp(0.0, 1.0);
            let rgb = ramp3([166, 86, 48], [196, 110, 64], [220, 136, 84], v);
            Texel::new(rgb, 0.88, 0.86 + v * 0.14, 0.0, 0.38 + v * 0.42)
        }
        tile::ASH => {
            let cinder = hash_u32(x, y, salt ^ 0xA540).is_multiple_of(19);
            let rgb = if cinder {
                [56, 56, 62]
            } else {
                ramp3([68, 68, 74], [86, 86, 92], [108, 108, 114], fbm)
            };
            Texel::new(rgb, 0.95, 0.82 + fbm * 0.16, 0.0, 0.32 + fbm * 0.44)
        }
        tile::SNOW => {
            let sparkle = hash_u32(x, y, salt ^ 0x540F).is_multiple_of(23);
            let rgb = if sparkle {
                [252, 254, 255]
            } else {
                ramp3([218, 228, 242], [238, 244, 252], [250, 252, 255], fbm)
            };
            Texel::new(rgb, if sparkle { 0.42 } else { 0.84 }, 0.92 + fbm * 0.08, 0.0, 0.50 + fbm * 0.35)
        }
        tile::PACKED_ICE => {
            let streak = (((x as i32 - y as i32).rem_euclid(8)) == 0) as u32;
            let rgb = if streak == 1 {
                lerp_rgb([196, 228, 250], [222, 242, 255], fbm)
            } else {
                ramp3([136, 186, 226], [166, 210, 242], [194, 228, 250], fbm)
            };
            Texel::new(rgb, 0.24, 0.90 + fbm * 0.10, 0.0, 0.52 + fbm * 0.32)
        }
        tile::GLACIER_ICE => {
            let facet = tile_noise(x, y, 4, salt ^ 0x1CE0);
            let ridge = ((x as i32 + y as i32 * 2).rem_euclid(11)) == 0;
            let rgb = if ridge {
                [206, 242, 255]
            } else {
                ramp3([72, 152, 214], [116, 194, 242], [174, 226, 252], facet * 0.7 + fbm * 0.3)
            };
            Texel::new(rgb, 0.14, 0.92 + facet * 0.08, 0.0, 0.55 + facet * 0.40)
        }
        tile::SNOW_GRASS_SIDE => make_grass_side(
            x, y, salt,
            [216, 226, 242], [238, 244, 252], [252, 254, 255],
            [86, 62, 46], [118, 86, 62], [142, 108, 78],
            0.90,
        ),

        // --- 51..=68: Maderas, cortezas y follajes ---
        tile::WOOD_TOP_DARK => make_wood_top(x, y, salt, [74, 54, 40], [108, 80, 54], [148, 114, 80]),
        tile::WOOD_TOP_REDWOOD => make_wood_top(x, y, salt, [104, 48, 34], [134, 68, 48], [178, 108, 76]),
        tile::PINE_SIDE => make_bark_vertical(x, y, salt, [56, 40, 32], [82, 60, 46], [108, 80, 62], 0.86),
        tile::REDWOOD_SIDE => make_bark_vertical(x, y, salt, [84, 38, 26], [122, 58, 40], [154, 80, 54], 0.84),
        tile::CHERRY_SIDE => {
            let band = y % 4 == 2 && (hash_u32(x / 3, y, salt) & 3) == 0;
            if band {
                Texel::new([142, 102, 108], 0.72, 0.86, 0.0, 0.62)
            } else {
                let rgb = ramp3([66, 38, 44], [94, 56, 64], [118, 74, 82], fbm);
                Texel::new(rgb, 0.74, 0.84 + fbm * 0.14, 0.0, 0.48 + fbm * 0.32)
            }
        }
        tile::ACACIA_SIDE => make_bark_vertical(x, y, salt, [88, 82, 70], [122, 112, 96], [150, 140, 122], 0.86),
        tile::CYPRESS_SIDE => make_bark_vertical(x, y, salt, [62, 54, 46], [88, 78, 66], [112, 100, 84], 0.88),
        tile::BAMBOO_SIDE => {
            let is_node = y == 0 || y == 8;
            let stalk_shade = (x as f32 * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            if is_node {
                let rgb = lerp_rgb([138, 184, 92], [174, 210, 124], stalk_shade);
                Texel::new(rgb, 0.54, 0.84, 0.0, 0.86)
            } else {
                let rgb = ramp3([72, 128, 48], [104, 168, 68], [140, 198, 92], stalk_shade * 0.7 + fbm * 0.3);
                Texel::new(rgb, 0.50, 0.82 + stalk_shade * 0.18, 0.0, 0.45 + stalk_shade * 0.35)
            }
        }
        tile::BAMBOO_TOP => {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            if r > 5.8 {
                Texel::new([84, 146, 54], 0.54, 0.88, 0.0, 0.82)
            } else if r > 3.2 {
                Texel::new(lerp_rgb([188, 196, 140], [216, 222, 170], fbm), 0.72, 0.92, 0.0, 0.65)
            } else {
                Texel::new([74, 86, 58], 0.84, 0.62, 0.0, 0.18)
            }
        }
        tile::PALM_SIDE => {
            let scale = (x + y * 2).is_multiple_of(6) || y.is_multiple_of(4);
            let v = if scale { 0.22 } else { 0.42 + fbm * 0.55 };
            let rgb = ramp3([106, 80, 52], [144, 114, 78], [174, 142, 102], v);
            Texel::new(rgb, 0.84, 0.76 + v * 0.22, 0.0, 0.28 + v * 0.62)
        }
        tile::LEAVES_OAK => make_leaves(x, y, salt, [36, 80, 34], [58, 120, 48], [94, 152, 66], 0.78),
        tile::LEAVES_CRIMSON => make_leaves(x, y, salt, [126, 30, 30], [186, 56, 46], [224, 96, 62], 0.75),
        tile::LEAVES_PINE => make_leaves(x, y, salt, [28, 62, 46], [44, 90, 64], [70, 118, 86], 0.80),
        tile::LEAVES_REDWOOD => make_leaves(x, y, salt, [32, 68, 40], [48, 100, 58], [76, 130, 78], 0.80),
        tile::LEAVES_CHERRY => make_leaves(x, y, salt, [206, 128, 156], [240, 174, 198], [254, 218, 232], 0.72),
        tile::LEAVES_JUNGLE => make_leaves(x, y, salt, [26, 88, 32], [44, 130, 48], [86, 166, 68], 0.74),
        tile::LEAVES_ACACIA => make_leaves(x, y, salt, [86, 106, 40], [120, 142, 58], [156, 172, 78], 0.78),
        tile::LEAVES_PALM => make_leaves(x, y, salt, [48, 106, 38], [78, 150, 58], [118, 184, 78], 0.74),

        // --- 69..=82: Flora, emisivos y aguas ---
        tile::SWAMP_WATER => {
            let ripple = ((x as f32 + y as f32 * 0.7) * std::f32::consts::TAU / 16.0).sin() * 0.5 + 0.5;
            let rgb = ramp3([34, 58, 44], [48, 78, 58], [68, 102, 72], fbm * 0.65 + ripple * 0.35);
            Texel::new(rgb, 0.16, 0.94, 0.0, 0.45 + ripple * 0.20).with_alpha(0.86)
        }
        tile::LAVA_MAGMA => {
            // ~58% costra oscura de basalto carbonizado fracturada por grietas incandescentes rojo-naranja
            let cell_a = tile_noise(x, y, 4, salt ^ 0x1A7A);
            let cell_b = tile_noise(x, y, 4, salt ^ 0xF14E);
            let fine = tile_noise(x, y, 8, salt ^ 0x7711);
            // Crestas estrechas tipo Voronoi donde `cell_a` cruza 0.5 o coincide con `cell_b`
            let crack_dist = (cell_a - 0.50).abs().min((cell_a - cell_b).abs() * 0.85);
            let fissure = (1.0 - (crack_dist / 0.14).clamp(0.0, 1.0)).powf(1.25);
            let heat = (fissure * 0.82 + fine * 0.24 - 0.12).clamp(0.0, 1.0);
            if heat > 0.48 {
                let t = ((heat - 0.48) / 0.52).clamp(0.0, 1.0);
                let rgb = ramp3([196, 36, 10], [248, 92, 14], [255, 186, 44], t);
                Texel::new(rgb, 0.36, 0.96, 0.62 + t * 0.38, 0.24 + (1.0 - t) * 0.25)
            } else {
                let t = (heat / 0.48).clamp(0.0, 1.0);
                let rgb = ramp3([22, 18, 20], [38, 24, 24], [88, 28, 18], t * t);
                Texel::new(rgb, 0.84, 0.70 + (1.0 - t) * 0.22, t * t * 0.18, 0.72 + (1.0 - t) * 0.24)
            }
        }
        tile::GLOW_MUSHROOM_MAGENTA => {
            let spot = tile_noise(x, y, 8, salt ^ 0x4A9E) > 0.76
                || ((x == 3 && y == 6) || (x == 10 && y == 3) || (x == 12 && y == 11) || (x == 6 && y == 13));
            if spot {
                Texel::new([255, 178, 248], 0.24, 1.0, 0.98, 0.94)
            } else {
                let gill_var = tile_noise(x, y, 4, salt ^ 0x9271);
                let rgb = ramp3([118, 22, 108], [184, 42, 162], [232, 92, 212], gill_var * 0.65 + fbm * 0.35);
                Texel::new(rgb, 0.40, 0.80 + fbm * 0.18, 0.36 + fbm * 0.14, 0.48 + fbm * 0.36)
            }
        }
        tile::MUSHROOM_STEM => {
            let fiber = ((x as f32 * std::f32::consts::TAU / 4.0).sin() * 0.5 + 0.5) * 0.3 + fbm * 0.7;
            let rgb = ramp3([178, 170, 160], [206, 200, 190], [228, 224, 216], fiber);
            Texel::new(rgb, 0.76, 0.86 + fiber * 0.14, 0.0, 0.45 + fiber * 0.38)
        }
        tile::AMETHYST_CRYSTAL => {
            let facet = tile_noise(x, y, 4, salt ^ 0xA4E7);
            let edge = ((x as i32 - y as i32).rem_euclid(7) == 0)
                || ((x as i32 + y as i32).rem_euclid(9) == 0);
            if edge {
                Texel::new([224, 174, 255], 0.12, 1.0, 0.94, 0.96)
            } else {
                let rgb = ramp3([94, 42, 156], [156, 82, 226], [204, 136, 250], facet * 0.65 + fbm * 0.35);
                Texel::new(rgb, 0.18, 0.86 + facet * 0.14, 0.50 + facet * 0.35, 0.48 + facet * 0.45)
            }
        }
        tile::CORAL_BLUE => make_coral(x, y, salt, [34, 96, 174], [58, 144, 222], [112, 188, 246]),
        tile::CORAL_PINK => make_coral(x, y, salt, [182, 64, 106], [234, 108, 148], [250, 162, 190]),
        tile::CORAL_GOLD => make_coral(x, y, salt, [184, 132, 32], [238, 186, 62], [252, 222, 118]),
        tile::LANTERN_WARM => {
            let frame = x == 0 || y == 0 || x == 15 || y == 15
                || x == 1 || y == 1 || x == 14 || y == 14
                || x == 7 || x == 8;
            let bar = (y == 7 || y == 8) && (x <= 3 || x >= 12);
            if frame || bar {
                let rgb = lerp_rgb([42, 44, 50], [66, 68, 76], fbm);
                Texel::new(rgb, 0.44, 0.72, 0.0, 0.86)
            } else {
                let dx = (x as f32 - 7.5) / 6.0;
                let dy = (y as f32 - 7.5) / 6.0;
                let glow = (1.0 - (dx * dx + dy * dy).sqrt() * 0.55).clamp(0.25, 1.0);
                let rgb = ramp3([236, 148, 46], [254, 206, 104], [255, 244, 196], glow);
                Texel::new(rgb, 0.24, 1.0, 0.78 + glow * 0.22, 0.58 + glow * 0.32)
            }
        }
        tile::WILDFLOWER_GOLD => {
            let center = (x == 5 && y == 5) || (x == 12 && y == 10) || (x == 3 && y == 12);
            let petal = (x == 5 && (y == 4 || y == 6))
                || (y == 5 && (x == 4 || x == 6))
                || (x == 12 && (y == 9 || y == 11))
                || (y == 10 && (x == 11 || x == 13))
                || (x == 3 && y == 11)
                || (x == 4 && y == 12);
            if center {
                Texel::new([188, 102, 32], 0.78, 0.94, 0.0, 0.90)
            } else if petal {
                Texel::new(lerp_rgb([234, 186, 48], [252, 224, 96], fbm), 0.74, 0.96, 0.0, 0.86)
            } else {
                make_grass_top(x, y, salt, [66, 114, 52], [94, 146, 62], [128, 172, 76])
            }
        }
        tile::LAVENDER_TUFT => {
            let stem = x % 4 == 2 && y > 9;
            let bloom = (x % 4 == 1 || x % 4 == 2 || x % 4 == 3) && (2..=10).contains(&y) && ((x + y) & 1 == 0);
            if bloom {
                let rgb = ramp3([124, 78, 186], [164, 116, 222], [202, 162, 246], fbm);
                Texel::new(rgb, 0.78, 0.94, 0.0, 0.88)
            } else if stem {
                Texel::new([74, 122, 64], 0.84, 0.86, 0.0, 0.65)
            } else {
                make_grass_top(x, y, salt, [74, 96, 98], [104, 118, 126], [134, 138, 160])
            }
        }
        tile::TALL_GRASS => make_leaves(x, y, salt, [56, 104, 46], [92, 150, 62], [136, 186, 82], 0.82),
        tile::FERN => {
            let spine = x == 7 || x == 8;
            let frond = !y.is_multiple_of(3) && ((x as i32 - 7).abs() <= (y as i32 / 2 + 2));
            if spine {
                Texel::new([40, 88, 42], 0.80, 0.80, 0.0, 0.78)
            } else if frond {
                let rgb = ramp3([44, 96, 46], [66, 134, 60], [104, 168, 78], fbm);
                Texel::new(rgb, 0.78, 0.88 + fbm * 0.12, 0.0, 0.68 + fbm * 0.24)
            } else {
                make_leaves(x, y, salt, [36, 78, 40], [56, 112, 54], [82, 142, 68], 0.82)
            }
        }
        tile::LILYPAD => {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            let notch = x > 8 && (y as i32 - 8).abs() <= 1;
            let lotus = r < 2.1;
            if lotus {
                Texel::new([244, 174, 200], 0.62, 0.98, 0.0, 0.94)
            } else if notch || r > 6.8 {
                Texel::new([42, 82, 64], 0.24, 0.78, 0.0, 0.20)
            } else {
                let vein = ((dx.atan2(dy) * 6.0).sin().abs() > 0.85) as u32;
                let rgb = if vein == 1 {
                    [88, 164, 78]
                } else {
                    ramp3([44, 104, 50], [64, 140, 64], [96, 168, 82], fbm)
                };
                Texel::new(rgb, 0.58, 0.88 + fbm * 0.10, 0.0, 0.62 + fbm * 0.24)
            }
        }
        _ => Texel::new(ramp3([128, 128, 128], [164, 164, 164], [192, 192, 192], fbm), 0.85, 0.88, 0.0, 0.5),
    }
}

/// Reduce una textura RGBA8 a la mitad (`w -> w/2`) en espacio de luz lineal (sRGB -> linear -> avg -> sRGB).
pub fn downsample_srgb_mip(src: &[u8], src_size: u32) -> Vec<u8> {
    let dst_size = (src_size / 2).max(1);
    let mut dst = vec![0u8; (dst_size * dst_size * 4) as usize];
    for dy in 0..dst_size {
        for dx in 0..dst_size {
            let mut lr = 0.0_f32;
            let mut lg = 0.0_f32;
            let mut lb = 0.0_f32;
            let mut a = 0.0_f32;
            for oy in 0..2 {
                for ox in 0..2 {
                    let sx = (dx * 2 + ox).min(src_size - 1);
                    let sy = (dy * 2 + oy).min(src_size - 1);
                    let idx = ((sy * src_size + sx) * 4) as usize;
                    lr += srgb_to_linear(src[idx] as f32 / 255.0);
                    lg += srgb_to_linear(src[idx + 1] as f32 / 255.0);
                    lb += srgb_to_linear(src[idx + 2] as f32 / 255.0);
                    a += src[idx + 3] as f32 / 255.0;
                }
            }
            let out = ((dy * dst_size + dx) * 4) as usize;
            dst[out] = (linear_to_srgb(lr * 0.25) * 255.0).round() as u8;
            dst[out + 1] = (linear_to_srgb(lg * 0.25) * 255.0).round() as u8;
            dst[out + 2] = (linear_to_srgb(lb * 0.25) * 255.0).round() as u8;
            dst[out + 3] = ((a * 0.25).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    dst
}

/// Reduce una textura PBR lineal (`R=roughness, G=micro_ao, B=emissive, A=height`) a la mitad.
pub fn downsample_pbr_mip(src: &[u8], src_size: u32) -> Vec<u8> {
    let dst_size = (src_size / 2).max(1);
    let mut dst = vec![0u8; (dst_size * dst_size * 4) as usize];
    for dy in 0..dst_size {
        for dx in 0..dst_size {
            let mut sum = [0.0_f32; 4];
            let mut h_vals = [0.0_f32; 4];
            let mut k = 0;
            for oy in 0..2 {
                for ox in 0..2 {
                    let sx = (dx * 2 + ox).min(src_size - 1);
                    let sy = (dy * 2 + oy).min(src_size - 1);
                    let idx = ((sy * src_size + sx) * 4) as usize;
                    for c in 0..4 {
                        sum[c] += src[idx + c] as f32 / 255.0;
                    }
                    h_vals[k] = src[idx + 3] as f32 / 255.0;
                    k += 1;
                }
            }
            let avg_h = sum[3] * 0.25;
            let h_var: f32 = h_vals.iter().map(|h| (h - avg_h) * (h - avg_h)).sum::<f32>() * 0.25;
            // Filtrado Toksvig sutil: al alejarse, la varianza de micro-relieve aumenta ligeramente la rugosidad (cero destellos lejanos)
            let rough = (sum[0] * 0.25 + h_var.sqrt() * 0.20).clamp(0.04, 1.0);
            let out = ((dy * dst_size + dx) * 4) as usize;
            dst[out] = (rough * 255.0).round() as u8;
            dst[out + 1] = ((sum[1] * 0.25).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[out + 2] = ((sum[2] * 0.25).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[out + 3] = (avg_h.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    dst
}

/// Genera la cadena completa de 5 niveles de mipmaps (`16 → 8 → 4 → 2 → 1`) para una capa
/// devolviendo `(albedo_mips, pbr_mips)`.
pub fn generate_layer_mips(layer: u32) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut albedo_0 = vec![0u8; (TILE_SIZE * TILE_SIZE * 4) as usize];
    let mut pbr_0 = vec![0u8; (TILE_SIZE * TILE_SIZE * 4) as usize];

    for y in 0..TILE_SIZE {
        for x in 0..TILE_SIZE {
            let t = eval_texel(layer, x, y);
            let off = ((y * TILE_SIZE + x) * 4) as usize;
            albedo_0[off..off + 4].copy_from_slice(&t.to_albedo_rgba8());
            pbr_0[off..off + 4].copy_from_slice(&t.to_pbr_rgba8());
        }
    }

    let mut albedo_mips = Vec::with_capacity(MIP_LEVELS as usize);
    let mut pbr_mips = Vec::with_capacity(MIP_LEVELS as usize);
    albedo_mips.push(albedo_0);
    pbr_mips.push(pbr_0);

    let mut size = TILE_SIZE;
    for _ in 1..MIP_LEVELS {
        let next_a = downsample_srgb_mip(albedo_mips.last().unwrap(), size);
        let next_p = downsample_pbr_mip(pbr_mips.last().unwrap(), size);
        albedo_mips.push(next_a);
        pbr_mips.push(next_p);
        size = (size / 2).max(1);
    }

    (albedo_mips, pbr_mips)
}

/// Crea ambos `Texture2DArray` (`16×16×83`, 5 mipmaps: Albedo sRGB + PBR lineal) y el sampler
/// anisotrópico 8× (`Linear` min/mag/mip válido en `wgpu 24`; el shader aplica box-AA pixel-art nítido de cerca).
pub fn create_voxel_textures(device: &wgpu::Device, queue: &wgpu::Queue) -> VoxelTextureBundle {
    create_voxel_textures_with_anisotropy(device, queue, 8)
}

/// Igual que [`create_voxel_textures`], permitiendo ajustar `anisotropy_clamp` (`1..=16`)
/// para máxima compatibilidad en adaptadores GL/downlevel o GPUs integradas antiguas.
pub fn create_voxel_textures_with_anisotropy(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    anisotropy_clamp: u16,
) -> VoxelTextureBundle {
    let anisotropy_clamp = anisotropy_clamp.clamp(1, 16);
    let layers = tile::LAYER_COUNT;
    let size = wgpu::Extent3d {
        width: TILE_SIZE,
        height: TILE_SIZE,
        depth_or_array_layers: layers,
    };

    let albedo_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_albedo_array_16x16_mip5"),
        size,
        mip_level_count: MIP_LEVELS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let pbr_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_pbr_array_16x16_mip5"),
        size,
        mip_level_count: MIP_LEVELS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    for layer in 0..layers {
        let (albedo_mips, pbr_mips) = generate_layer_mips(layer);
        for mip in 0..MIP_LEVELS {
            let dim = (TILE_SIZE >> mip).max(1);
            let write_size = wgpu::Extent3d {
                width: dim,
                height: dim,
                depth_or_array_layers: 1,
            };
            let layout = wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(dim * 4),
                rows_per_image: Some(dim),
            };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &albedo_texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                    aspect: wgpu::TextureAspect::All,
                },
                &albedo_mips[mip as usize],
                layout,
                write_size,
            );
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &pbr_texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                    aspect: wgpu::TextureAspect::All,
                },
                &pbr_mips[mip as usize],
                layout,
                write_size,
            );
        }
    }

    let albedo_view = albedo_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("vox_albedo_array_view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let pbr_view = pbr_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("vox_pbr_array_view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });

    // WebGPU/wgpu 24 exige FilterMode::Linear en mag/min/mipmap cuando anisotropy_clamp > 1.
    // En `voxel.wgsl`, el muestreo combina sharp-pixel box AA en magnificación (píxeles 16×16 nítidos
    // sin parpadeo diagonal) con mipmapping trilineal anisotrópico 8× vía `textureSampleGrad` a distancia.
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("vox_pbr_aniso8_sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        anisotropy_clamp,
        ..Default::default()
    });

    VoxelTextureBundle {
        albedo_texture,
        albedo_view,
        pbr_texture,
        pbr_view,
        sampler,
    }
}

/// Alias retrocompatible para código existente.
pub fn create_voxel_texture_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
    let bundle = create_voxel_textures(device, queue);
    (bundle.albedo_texture, bundle.albedo_view, bundle.sampler)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_83_layers_generate_complete_5_level_albedo_and_pbr_mips() {
        let expected_sizes = [16u32, 8, 4, 2, 1];
        for layer in 0..tile::LAYER_COUNT {
            let (albedo_mips, pbr_mips) = generate_layer_mips(layer);
            assert_eq!(albedo_mips.len(), MIP_LEVELS as usize);
            assert_eq!(pbr_mips.len(), MIP_LEVELS as usize);
            for (i, &dim) in expected_sizes.iter().enumerate() {
                let expected_bytes = (dim * dim * 4) as usize;
                assert_eq!(albedo_mips[i].len(), expected_bytes, "layer {layer} albedo mip {i}");
                assert_eq!(pbr_mips[i].len(), expected_bytes, "layer {layer} pbr mip {i}");
            }
        }
    }

    #[test]
    fn linear_srgb_downsampling_preserves_energy_better_than_gamma_averaging() {
        // Tablero 2×2 blanco (255) y negro (0): en luz lineal el promedio es 0.5 -> sRGB ~188 (no 128)
        let src = [
            255u8, 255, 255, 255, 0, 0, 0, 255,
            0, 0, 0, 255, 255, 255, 255, 255,
        ];
        let mip = downsample_srgb_mip(&src, 2);
        assert_eq!(mip.len(), 4);
        assert!(mip[0] >= 184 && mip[0] <= 190, "expected ~188 linear-light sRGB avg, got {}", mip[0]);
        assert_eq!(mip[3], 255);
    }

    #[test]
    fn emissive_layers_have_emissive_mask_and_stone_has_zero() {
        let emissive_layers = [
            tile::GLOW_MUSHROOM_CYAN,
            tile::LAVA_MAGMA,
            tile::GLOW_MUSHROOM_MAGENTA,
            tile::AMETHYST_CRYSTAL,
            tile::LANTERN_WARM,
        ];
        for layer in emissive_layers {
            let (_, pbr_mips) = generate_layer_mips(layer as u32);
            let max_emissive = pbr_mips[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[2])
                .max()
                .unwrap_or(0);
            assert!(max_emissive >= 200, "layer {layer} should be emissive, max={max_emissive}");
        }
        let (_, stone_pbr) = generate_layer_mips(tile::STONE as u32);
        let stone_em = stone_pbr[0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[2])
            .max()
            .unwrap_or(0);
        assert_eq!(stone_em, 0, "stone should have zero emissive mask");
    }
}
