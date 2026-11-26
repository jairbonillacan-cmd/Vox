//! Generador artístico del atlas `Texture2DArray` PBR 16×16 de 83 capas con cadena completa
//! de 5 niveles de mipmaps (`16 → 8 → 4 → 2 → 1`) generada en espacio lineal correcto.
//!
//! Paleta pictórica terrosa estilo `@jj3maj` (Vox v3):
//! - Albedo (`Rgba8UnormSrgb`): tonos musgosos naturales, caliza envejecida, pizarra estratificada,
//!   terracota carmesí profunda, cortezas fibrosas y **flora alpha-cutout real** (`alpha = 0` en fondo)
//!   con margaritas blancas de centro dorado, flores silvestres azules, briznas de hierba, helechos,
//!   lavanda, nenúfares circulares, corales ramificados y racimos plumosos de hojas.
//! - Mipmaps alpha-cutout conscientes de cobertura (promedio RGB ponderado por alpha para cero halos
//!   negros + preservación de cobertura alpha en mip 1..4 para que la flora nunca desaparezca a distancia).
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

    /// Texel transparente (`alpha = 0.0`) que conserva el RGB vecino del follaje/planta
    /// para eliminar por completo halos negros bajo filtrado bilineal y mipmapping.
    #[inline]
    fn transparent(rgb: [u8; 3], roughness: f32, micro_ao: f32, height: f32) -> Self {
        Self::new(rgb, roughness, micro_ao, 0.0, height).with_alpha(0.0)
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

/// Devuelve `true` para las capas del atlas que contienen máscara `alpha = 0` para recorte 3D (`flora_pipeline`).
#[inline]
pub const fn is_alpha_cutout_layer(layer: u32) -> bool {
    matches!(
        layer as u16,
        tile::LEAVES_GREEN
            | tile::LEAVES_GOLD
            | tile::WILDFLOWER_BLUE
            | tile::LEAVES_OAK
            | tile::LEAVES_CRIMSON
            | tile::LEAVES_PINE
            | tile::LEAVES_REDWOOD
            | tile::LEAVES_CHERRY
            | tile::LEAVES_JUNGLE
            | tile::LEAVES_ACACIA
            | tile::LEAVES_PALM
            | tile::CORAL_BLUE
            | tile::CORAL_PINK
            | tile::CORAL_GOLD
            | tile::WILDFLOWER_GOLD
            | tile::LAVENDER_TUFT
            | tile::TALL_GRASS
            | tile::FERN
            | tile::LILYPAD
            | tile::AETHER_LEAVES
    )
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
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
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

#[derive(Clone, Copy)]
enum LeafStyle {
    Broad,
    Needle,
    Blossom,
    Frond,
}

/// Genera textura dual para hojas (`LEAVES_*`):
/// - En bloques interiores (`voxel_pipeline`, ignora alpha): los huecos oscuros actúan como bolsillos de sombra profundos.
/// - En penachos plumosos exteriores (`flora_pipeline`, descarta `alpha < 0.45`): los huecos `alpha = 0`
///   esculpen siluetas orgánicas aireadas estilo `@jj3maj` (sin cubos duros!).
#[allow(clippy::too_many_arguments)]
fn make_leaves(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
    roughness: f32,
    style: LeafStyle,
) -> Texel {
    let fx = x as f32 - 7.5;
    let fy = y as f32 - 7.5;
    let radial = (fx * fx + fy * fy).sqrt() / 9.2;

    let cluster = tile_noise(x, y, 4, salt);
    let sub = tile_noise(x, y, 8, salt ^ 0x3311);
    let speck = hash_f(x, y, salt ^ 0x91D3);

    // Forma de penacho plumoso: denso en racimos internos con bordes dentados y claros aireados
    let density = match style {
        LeafStyle::Broad => {
            let lobe = ((x.wrapping_add(y * 2)) & 3) as f32 * 0.045;
            cluster * 0.56 + sub * 0.34 + speck * 0.10 + lobe - radial * 0.30
        }
        LeafStyle::Needle => {
            // Agujas en espiga diagonal para pinos y secuoyas
            let diag = (((x as i32 - 8).abs() + (y as i32 * 2 - 15).abs() / 2) as f32) * 0.032;
            let bristle = if ((x + y) & 1) == 0 { 0.08 } else { -0.05 };
            cluster * 0.46 + sub * 0.40 + speck * 0.14 + bristle - diag * 0.55
        }
        LeafStyle::Blossom => {
            // Racimos suaves de pétalos con espacios aireados entre flores
            cluster * 0.52 + sub * 0.36 + speck * 0.12 - radial * 0.28
        }
        LeafStyle::Frond => {
            // Hojas alargadas tropicales / palmera
            let streak = tile_noise(x, y / 2, 8, salt ^ 0x44A1);
            cluster * 0.42 + streak * 0.44 + speck * 0.14 - radial * 0.26
        }
    };

    let is_gap = density < 0.31 || (radial > 0.86 && density < 0.42);
    let v = (cluster * 0.54 + sub * 0.34 + speck * 0.12 + (1.0 - radial.min(1.0)) * 0.12)
        .clamp(0.0, 1.0);

    if is_gap {
        // RGB de sombra profunda del dosel para que los cubos interiores no tengan costuras claras ni halos negros
        let deep_shadow = lerp_rgb(
            [
                (shadow[0] as f32 * 0.68) as u8,
                (shadow[1] as f32 * 0.68) as u8,
                (shadow[2] as f32 * 0.72) as u8,
            ],
            shadow,
            v * 0.5,
        );
        return Texel::transparent(deep_shadow, roughness + 0.06, 0.58, 0.18);
    }

    let rgb = ramp3(shadow, mid, light, v);
    let ao = 0.74 + v * 0.26;
    let height = 0.32 + v * 0.65;
    Texel::new(rgb, roughness - v * 0.05, ao, 0.0, height)
}

/// Evalua si `(x, y)` cae sobre una brizna de hierba curvada (`y = 15` raíz, `y = tip_y` punta).
fn eval_grass_blades(x: u32, y: u32, blades: &[(f32, f32, f32)], salt: u32) -> Option<(f32, f32)> {
    let fx = x as f32 + 0.5;
    let fy = y as f32 + 0.5;
    let mut best_t = -1.0_f32;
    let mut best_id = 0.0_f32;

    for (idx, &(base_x, tip_y, lean)) in blades.iter().enumerate() {
        if fy < tip_y - 0.35 {
            continue;
        }
        let span = (16.0 - tip_y).max(1.0);
        let h_norm = ((16.0 - fy) / span).clamp(0.0, 1.0); // 0 = raíz, 1 = punta
        let cx = base_x + lean * h_norm * h_norm;
        // Brizna fina: ~0.95 px en base, ~0.48 px en punta
        let half_w = 0.92 - h_norm * 0.44;
        let dist = (fx - cx).abs();
        if dist <= half_w {
            let shade = h_norm * 0.78 + (1.0 - dist / half_w.max(0.1)) * 0.22;
            if shade > best_t {
                best_t = shade;
                best_id = hash_f(idx as u32, 7, salt);
            }
        }
    }

    if best_t >= 0.0 {
        Some((best_t.clamp(0.0, 1.0), best_id))
    } else {
        None
    }
}

/// Genera textura alpha-cutout 16×16 de hierba silvestre 3D (`TALL_GRASS`, `v = 0` arriba, `v = 1` raíz).
fn make_tall_grass_cutout(x: u32, y: u32, salt: u32) -> Texel {
    const BLADES: [(f32, f32, f32); 8] = [
        (1.8, 6.2, -1.2),
        (3.8, 3.0, -0.7),
        (5.6, 7.5, 0.5),
        (7.4, 2.2, -0.4),
        (9.2, 4.4, 0.8),
        (11.1, 6.8, -0.6),
        (12.8, 3.4, 1.0),
        (14.3, 7.8, 0.9),
    ];

    let shadow = [28, 56, 30];
    let mid = [50, 92, 42];
    let light = [84, 126, 54];

    if let Some((shade, blade_var)) = eval_grass_blades(x, y, &BLADES, salt) {
        let v = (shade * 0.82 + blade_var * 0.18).clamp(0.0, 1.0);
        let rgb = ramp3(shadow, mid, light, v);
        let root_ao = (0.64 + (1.0 - y as f32 / 15.0) * 0.36).clamp(0.64, 1.0);
        return Texel::new(rgb, 0.80, root_ao, 0.0, 0.35 + v * 0.58);
    }

    // Pequeños brotes basales junto al suelo para anclar la mata sin formar un bloque
    if y >= 14 && !x.is_multiple_of(3) && hash_f(x, y, salt ^ 0x11A) > 0.35 {
        return Texel::new(lerp_rgb(shadow, mid, 0.32), 0.84, 0.66, 0.0, 0.30);
    }

    Texel::transparent(mid, 0.82, 0.72, 0.10)
}

/// Genera textura alpha-cutout 16×16 de margaritas blancas con centro dorado sobre tallos verdes
/// (`WILDFLOWER_GOLD`, réplica fiel de la orilla boscosa de la Imagen 6!).
fn make_white_daisies_cutout(x: u32, y: u32, salt: u32) -> Texel {
    let shadow_g = [30, 60, 32];
    let mid_g = [54, 96, 44];
    let light_g = [86, 128, 56];

    let ix = x as i32;
    let iy = y as i32;

    // 3 margaritas nítidas a distintas alturas: (cx, cy, radius)
    const DAISIES: [(i32, i32, i32); 3] = [
        (5, 4, 2),  // Margarita principal izquierda
        (11, 6, 2), // Margarita principal derecha
        (2, 8, 1),  // Capullo lateral izquierdo
    ];

    // 1. Centros dorados y pétalos blancos crujientes (prioridad sobre tallos)
    for &(cx, cy, rad) in &DAISIES {
        let dx = (ix - cx).abs();
        let dy = (iy - cy).abs();
        if dx == 0 && dy == 0 {
            let gold = if (cx + cy) & 1 == 0 {
                [246, 198, 44]
            } else {
                [238, 184, 38]
            };
            return Texel::new(gold, 0.72, 0.98, 0.0, 0.96);
        }
        let is_petal = if rad >= 2 {
            (dx + dy <= 2) || (dx == 1 && dy == 1)
        } else {
            dx + dy == 1
        };
        if is_petal {
            // Pétalos inferiores ligeramente sombreados en gris perla para dar volumen 3D
            let petal_rgb = if iy > cy {
                [206, 212, 206]
            } else if dx == 2 || dy == 2 {
                [250, 250, 244]
            } else {
                [236, 238, 232]
            };
            return Texel::new(petal_rgb, 0.72, 0.95, 0.0, 0.90);
        }
    }

    // 2. Tallos finos conectando cada margarita hasta el suelo
    let on_stem = (ix == 5 && iy >= 6)
        || (ix == 11 && iy >= 8)
        || (ix == 2 && iy >= 9)
        || (ix == 8 && iy >= 10);
    if on_stem {
        let h_t = (1.0 - y as f32 / 15.0).clamp(0.0, 1.0);
        let rgb = ramp3(shadow_g, mid_g, light_g, 0.30 + h_t * 0.55);
        return Texel::new(rgb, 0.80, 0.72 + h_t * 0.24, 0.0, 0.52);
    }

    // 3. Penacho delicado de briznas de hierba alrededor de los tallos
    const GRASS_TUFTS: [(f32, f32, f32); 6] = [
        (1.6, 10.5, -0.8),
        (3.8, 8.6, -0.5),
        (7.2, 8.2, 0.6),
        (9.3, 9.5, -0.4),
        (13.0, 8.8, 0.9),
        (14.4, 11.2, 0.7),
    ];
    if let Some((shade, bvar)) = eval_grass_blades(x, y, &GRASS_TUFTS, salt ^ 0xD415) {
        let rgb = ramp3(shadow_g, mid_g, light_g, (shade * 0.78 + bvar * 0.22).clamp(0.0, 1.0));
        return Texel::new(rgb, 0.82, 0.70 + shade * 0.26, 0.0, 0.40 + shade * 0.40);
    }

    Texel::transparent(mid_g, 0.80, 0.74, 0.10)
}

/// Genera textura alpha-cutout 16×16 de flores silvestres azules (`WILDFLOWER_BLUE`, Imagen 6!).
fn make_blue_wildflowers_cutout(x: u32, y: u32, salt: u32) -> Texel {
    let shadow_g = [28, 58, 32];
    let mid_g = [50, 92, 44];
    let light_g = [82, 122, 56];

    let ix = x as i32;
    let iy = y as i32;

    const BLOOMS: [(i32, i32, bool); 4] = [
        (4, 4, true),
        (11, 5, true),
        (8, 8, false),
        (14, 9, false),
    ];

    for &(cx, cy, large) in &BLOOMS {
        let dx = (ix - cx).abs();
        let dy = (iy - cy).abs();
        if dx == 0 && dy == 0 {
            return Texel::new([236, 224, 152], 0.72, 0.98, 0.0, 0.94);
        }
        let is_petal = if large {
            (dx <= 1 && dy <= 1) || (dx == 0 && dy == 2)
        } else {
            dx + dy == 1
        };
        if is_petal {
            let n = hash_f(x, y, salt ^ 0xB10E);
            let blue = if iy > cy {
                ramp3([54, 94, 188], [72, 122, 220], [98, 150, 240], n)
            } else {
                ramp3([72, 124, 222], [104, 156, 246], [142, 188, 255], n)
            };
            return Texel::new(blue, 0.72, 0.94, 0.0, 0.88);
        }
    }

    let on_stem = (ix == 4 && iy >= 6)
        || (ix == 11 && iy >= 7)
        || (ix == 8 && iy >= 9)
        || (ix == 13 && iy >= 10);
    if on_stem {
        let h_t = (1.0 - y as f32 / 15.0).clamp(0.0, 1.0);
        return Texel::new(
            ramp3(shadow_g, mid_g, light_g, 0.28 + h_t * 0.56),
            0.80,
            0.70 + h_t * 0.25,
            0.0,
            0.50,
        );
    }

    const GRASS_TUFTS: [(f32, f32, f32); 6] = [
        (1.8, 9.0, -0.9),
        (6.0, 8.2, -0.3),
        (9.5, 9.6, 0.4),
        (12.2, 8.8, 0.7),
        (3.0, 11.0, -0.4),
        (14.5, 11.4, 0.8),
    ];
    if let Some((shade, bvar)) = eval_grass_blades(x, y, &GRASS_TUFTS, salt ^ 0xF10B) {
        let rgb = ramp3(shadow_g, mid_g, light_g, (shade * 0.8 + bvar * 0.2).clamp(0.0, 1.0));
        return Texel::new(rgb, 0.82, 0.68 + shade * 0.28, 0.0, 0.38 + shade * 0.40);
    }

    Texel::transparent(mid_g, 0.80, 0.72, 0.10)
}

/// Genera textura alpha-cutout 16×16 de espigas elegantes de lavanda (`LAVENDER_TUFT`).
fn make_lavender_cutout(x: u32, y: u32, salt: u32) -> Texel {
    let sage_shadow = [44, 68, 52];
    let sage_mid = [72, 98, 76];
    let sage_light = [102, 126, 98];

    let ix = x as i32;
    let iy = y as i32;

    // 4 espigas verticales de lavanda: (sx, top_y, bottom_bloom_y)
    const STALKS: [(i32, i32, i32); 4] = [
        (3, 4, 10),
        (6, 2, 9),
        (10, 3, 10),
        (13, 5, 11),
    ];

    for &(sx, top_y, bot_y) in &STALKS {
        let dx = (ix - sx).abs();
        if iy >= top_y && iy <= bot_y {
            let bud = (dx == 0) || (dx == 1 && ((iy + sx) & 1 == 0) && iy > top_y);
            if bud {
                let h_t = 1.0 - (iy - top_y) as f32 / (bot_y - top_y).max(1) as f32;
                let n = hash_f(x, y, salt ^ 0x1A7E);
                let rgb = ramp3(
                    [88, 60, 138],
                    [130, 96, 184],
                    [178, 148, 224],
                    (h_t * 0.62 + n * 0.38).clamp(0.0, 1.0),
                );
                return Texel::new(rgb, 0.76, 0.84 + h_t * 0.14, 0.0, 0.84);
            }
        }
        if dx == 0 && iy > bot_y {
            let h_t = (1.0 - y as f32 / 15.0).clamp(0.0, 1.0);
            return Texel::new(lerp_rgb(sage_shadow, sage_mid, h_t), 0.82, 0.72 + h_t * 0.20, 0.0, 0.48);
        }
    }

    // Base foliar gris-salvia fina
    const BASAL: [(f32, f32, f32); 6] = [
        (1.6, 10.6, -0.8),
        (4.5, 10.2, -0.4),
        (8.0, 9.8, 0.3),
        (11.4, 10.4, 0.5),
        (14.2, 11.2, 0.8),
        (7.0, 11.5, -0.3),
    ];
    if let Some((shade, _)) = eval_grass_blades(x, y, &BASAL, salt ^ 0x5A6E) {
        return Texel::new(
            ramp3(sage_shadow, sage_mid, sage_light, shade),
            0.84,
            0.68 + shade * 0.24,
            0.0,
            0.38 + shade * 0.36,
        );
    }

    Texel::transparent([106, 86, 138], 0.80, 0.74, 0.10)
}

/// Genera textura alpha-cutout 16×16 de helecho frondoso con frondas arqueadas dentadas (`FERN`).
fn make_fern_cutout(x: u32, y: u32, salt: u32) -> Texel {
    let shadow = [24, 54, 30];
    let mid = [46, 92, 44];
    let light = [78, 126, 60];

    let fx = x as f32 + 0.5;
    let fy = y as f32 + 0.5;
    let n = hash_f(x, y, salt ^ 0xFE40);

    // 3 frondas arqueadas desde el centro basal (8.0, 15.8)
    let fronds: [(f32, f32, f32); 3] = [
        (0.0, 2.2, 3.8),  // Fronda central alta
        (-5.2, 5.2, 3.0), // Fronda izquierda arqueada
        (5.2, 5.2, 3.0),  // Fronda derecha arqueada
    ];

    for &(lean, tip_y, max_span) in &fronds {
        if fy < tip_y - 0.3 {
            continue;
        }
        let h_norm = ((16.0 - fy) / (16.0 - tip_y).max(1.0)).clamp(0.0, 1.0);
        let spine_x = 8.0 + lean * h_norm.powf(1.35);
        let dx = (fx - spine_x).abs();

        // Raquis central oscuro
        if dx < 0.65 && h_norm < 0.96 {
            let rgb = lerp_rgb(shadow, mid, h_norm * 0.65);
            return Texel::new(rgb, 0.78, 0.74 + h_norm * 0.22, 0.0, 0.68);
        }

        // Pinnas alternadas dentadas (ancho máximo en zona media, estrechándose hacia la punta y la base)
        let envelope = (h_norm * std::f32::consts::PI).sin().max(0.0) * max_span;
        let is_pinna_row = (y & 1) == 0 || dx < envelope * 0.45;
        if is_pinna_row && dx <= envelope && h_norm > 0.14 {
            let edge_t = 1.0 - (dx / envelope.max(0.1)).clamp(0.0, 1.0);
            let v = (h_norm * 0.52 + edge_t * 0.30 + n * 0.18).clamp(0.0, 1.0);
            let rgb = ramp3(shadow, mid, light, v);
            return Texel::new(rgb, 0.78, 0.76 + v * 0.22, 0.0, 0.48 + v * 0.44);
        }
    }

    Texel::transparent(mid, 0.80, 0.72, 0.10)
}

/// Genera textura alpha-cutout 16×16 de coral marino ramificado (`CORAL_*`).
fn make_coral_cutout(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
) -> Texel {
    let fx = x as f32 + 0.5;
    let fy = y as f32 + 0.5;
    let fbm = tile_fbm(x, y, salt);

    // 5 ramas orgánicas brotando del tallo arrecifal basal
    let branches: [(f32, f32, f32, f32); 5] = [
        (8.0, 3.0, -0.5, 1.35),
        (6.4, 4.8, -3.4, 1.25),
        (9.6, 4.4, 3.5, 1.25),
        (5.4, 8.2, -4.4, 1.15),
        (10.6, 8.0, 4.2, 1.15),
    ];

    let mut hit = false;
    let mut best_v = 0.0_f32;

    for &(bx, tip_y, lean, width) in &branches {
        if fy < tip_y - 0.5 {
            continue;
        }
        let h_norm = ((16.0 - fy) / (16.0 - tip_y).max(1.0)).clamp(0.0, 1.0);
        let wobble = (h_norm * 5.0 + bx).sin() * 0.45;
        let cx = bx + lean * h_norm.powf(1.25) + wobble;
        let radius = width * (1.0 - h_norm * 0.22);
        let d = (fx - cx).abs();
        if d <= radius {
            hit = true;
            let v = (h_norm * 0.55 + (1.0 - d / radius.max(0.1)) * 0.30 + fbm * 0.25).clamp(0.0, 1.0);
            best_v = best_v.max(v);
        }
    }

    // Base sólida en el lecho marino
    if y >= 13 && (5..=10).contains(&x) {
        hit = true;
        best_v = best_v.max(0.28 + fbm * 0.25);
    }

    if !hit {
        return Texel::transparent(mid, 0.78, 0.72, 0.12);
    }

    let pore = hash_u32(x, y, salt ^ 0xC04A).is_multiple_of(8);
    let v = if pore { (best_v * 0.45).clamp(0.0, 1.0) } else { best_v };
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(
        rgb,
        0.76,
        if pore { 0.66 } else { 0.86 + v * 0.14 },
        0.0,
        if pore { 0.22 } else { 0.62 + v * 0.32 },
    )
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
        0.13
    } else if hash_u32(x, y, salt ^ 0x44).is_multiple_of(11) {
        -0.11
    } else {
        0.0
    };
    let v = (patch * 0.58 + blade * 0.42 + tuft).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(rgb, 0.88 - v * 0.05, 0.82 + v * 0.18, 0.0, 0.35 + v * 0.55)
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
    let wave = (tile_noise(x, 0, 4, salt ^ 0xA5A5) * 3.0).round() as u32;
    let fringe = 3 + wave.min(3);
    let fbm = tile_fbm(x, y, salt);
    if y < fringe {
        let grad = 1.0 - (y as f32 / (fringe as f32 + 0.5)) * 0.25;
        let rgb = ramp3(
            top_shadow,
            top_mid,
            top_light,
            (fbm * 0.7 + grad * 0.35).clamp(0.0, 1.0),
        );
        Texel::new(rgb, 0.86, 0.84 + grad * 0.14, 0.0, 0.72 + fbm * 0.22)
    } else if y == fringe {
        let rgb = lerp_rgb(soil_shadow, top_shadow, 0.30);
        Texel::new(rgb, soil_rough, 0.70, 0.0, 0.30)
    } else {
        let pebble = if hash_u32(x, y, salt ^ 0x67).is_multiple_of(29) {
            0.20
        } else {
            0.0
        };
        let v = (fbm + pebble).clamp(0.0, 1.0);
        let rgb = ramp3(soil_shadow, soil_mid, soil_light, v);
        Texel::new(rgb, soil_rough, 0.82 + v * 0.16, 0.0, 0.25 + v * 0.45)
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
        return Texel::new(rgb, 0.86, 0.78, 0.0, 0.78);
    }
    let dx = x as f32 - 7.5;
    let dy = y as f32 - 7.5;
    let r = (dx * dx + dy * dy).sqrt() + (fbm - 0.5) * 0.75;
    let ring = ((r * std::f32::consts::PI * 0.95).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
    let rgb = lerp_rgb(ring_dark, ring_light, ring);
    Texel::new(
        rgb,
        0.78 + (1.0 - ring) * 0.08,
        0.84 + ring * 0.14,
        0.0,
        0.40 + ring * 0.35,
    )
}

/// Genera corteza vertical acanalada con vetas fibrosas profundas.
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
    let furrow = (x as f32 * std::f32::consts::TAU / 4.0 + grain * 1.45).sin() * 0.5 + 0.5;
    let v = (ridge * 0.44 + furrow * 0.42 + grain * 0.14).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(rgb, roughness, 0.70 + v * 0.30, 0.0, 0.18 + v * 0.74)
}

/// Genera roca/terracota sedimentaria con estratos horizontales nítidos.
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
    let band_y = (y as f32 + warp * 1.45) * std::f32::consts::TAU / 8.0;
    let strata = band_y.sin() * 0.5 + 0.5;
    let fine = tile_fbm(x, y, salt);
    let v = (strata * 0.54 + fine * 0.46).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(rgb, roughness, 0.78 + v * 0.20, 0.0, 0.28 + v * 0.60)
}

/// Genera mampostería de sillares antiguos con mortero hundido y biselado arquitectónico.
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
        let rgb = lerp_rgb(mortar_rgb, brick_shadow, fbm * 0.22);
        return Texel::new(rgb, 0.94, 0.60, 0.0, 0.12);
    }
    let brick_id = hash_f(((x + offset) / 8) % 2, row, salt ^ 0xB41C);
    let bevel = if ly == 1 || lx == 1 {
        0.15
    } else if ly == 3 || lx == 7 {
        -0.13
    } else {
        0.0
    };
    let v = (0.34 + brick_id * 0.30 + fbm * 0.36 + bevel).clamp(0.0, 1.0);
    let rgb = ramp3(brick_shadow, brick_mid, brick_light, v);
    Texel::new(
        rgb,
        0.84 - bevel * 0.2,
        0.82 + v * 0.17,
        0.0,
        0.54 + v * 0.40,
    )
}

fn eval_texel(layer: u32, x: u32, y: u32) -> Texel {
    let salt = layer.wrapping_mul(131).wrapping_add(17);
    let fbm = tile_fbm(x, y, salt);

    match layer as u16 {
        // --- 0..=15: Capas base ---
        tile::STONE => {
            let crack = tile_noise(x, y, 8, salt ^ 0x5701);
            let strata =
                ((y as f32 * 0.85 + tile_noise(x, y, 4, salt) * 1.8).sin() * 0.5 + 0.5) * 0.34;
            let dip = if crack < 0.15 { -0.22 } else { 0.0 };
            let v = (0.36 + fbm * 0.46 + strata + dip).clamp(0.0, 1.0);
            let rgb = ramp3([84, 90, 100], [116, 120, 126], [148, 150, 152], v);
            Texel::new(rgb, 0.86, 0.74 + v * 0.24, 0.0, 0.26 + v * 0.64)
        }
        tile::GRASS_TOP => {
            make_grass_top(x, y, salt, [44, 80, 40], [66, 110, 50], [96, 136, 64])
        }
        tile::GRASS_SIDE => make_grass_side(
            x,
            y,
            salt,
            [44, 80, 40],
            [66, 110, 50],
            [94, 132, 62],
            [72, 50, 38],
            [102, 74, 54],
            [126, 94, 68],
            0.91,
        ),
        tile::DIRT => {
            let pebble = if hash_u32(x, y, salt ^ 0xD147).is_multiple_of(23) {
                0.20
            } else {
                0.0
            };
            let v = (fbm + pebble).clamp(0.0, 1.0);
            let rgb = ramp3([70, 48, 36], [100, 72, 52], [126, 94, 68], v);
            Texel::new(rgb, 0.92, 0.78 + v * 0.20, 0.0, 0.28 + v * 0.54)
        }
        tile::BIRCH_SIDE => {
            let lenticel_seed = hash_u32(x / 3, y, salt ^ 0xB14C);
            let is_lenticel = (y % 4 == 1 && (lenticel_seed & 7) < 3)
                || (y % 5 == 3 && (lenticel_seed & 15) == 0);
            let is_knot = (y == 6 || y == 7) && (x == 9 || x == 10);
            let paper = tile_noise(x, y, 4, salt ^ 0x9911);
            if is_knot {
                Texel::new(
                    lerp_rgb([38, 36, 36], [64, 58, 54], fbm),
                    0.88,
                    0.60,
                    0.0,
                    0.20,
                )
            } else if is_lenticel {
                Texel::new(
                    lerp_rgb([54, 52, 52], [96, 92, 88], fbm),
                    0.84,
                    0.70,
                    0.0,
                    0.30,
                )
            } else {
                let rgb = ramp3(
                    [192, 188, 178],
                    [216, 212, 202],
                    [236, 232, 224],
                    paper * 0.7 + fbm * 0.3,
                );
                Texel::new(rgb, 0.76, 0.88 + paper * 0.12, 0.0, 0.64 + paper * 0.28)
            }
        }
        tile::BIRCH_TOP => {
            make_wood_top(x, y, salt, [212, 208, 198], [140, 108, 74], [180, 148, 106])
        }
        tile::LEAVES_GREEN => make_leaves(
            x,
            y,
            salt,
            [32, 68, 36],
            [56, 104, 46],
            [92, 136, 60],
            0.76,
            LeafStyle::Broad,
        ),
        tile::LEAVES_GOLD => make_leaves(
            x,
            y,
            salt,
            [124, 68, 22],
            [176, 114, 36],
            [216, 160, 62],
            0.75,
            LeafStyle::Broad,
        ),
        tile::OAK_SIDE => {
            make_bark_vertical(x, y, salt, [46, 30, 24], [74, 50, 36], [100, 70, 50], 0.86)
        }
        tile::WATER => {
            let ripple =
                ((x as f32 + y as f32) * std::f32::consts::TAU / 16.0).sin() * 0.5 + 0.5;
            let rgb = ramp3(
                [28, 102, 138],
                [42, 128, 162],
                [78, 168, 196],
                fbm * 0.6 + ripple * 0.4,
            );
            Texel::new(rgb, 0.08, 0.96, 0.0, 0.50 + ripple * 0.25).with_alpha(0.82)
        }
        tile::GLOW_MUSHROOM_CYAN => {
            let spot = tile_noise(x, y, 8, salt ^ 0xC4A0) > 0.78
                || ((x == 4 && y == 5)
                    || (x == 11 && y == 4)
                    || (x == 7 && y == 11)
                    || (x == 13 && y == 12));
            if spot {
                Texel::new([164, 248, 252], 0.24, 1.0, 0.96, 0.94)
            } else {
                let gill_var = tile_noise(x, y, 4, salt ^ 0x4121);
                let sub_var = tile_noise(x, y, 8, salt ^ 0x19C3);
                let rgb = ramp3(
                    [14, 72, 92],
                    [26, 128, 146],
                    [66, 188, 196],
                    (gill_var * 0.56 + sub_var * 0.26 + fbm * 0.18).clamp(0.0, 1.0),
                );
                Texel::new(
                    rgb,
                    0.42,
                    0.78 + fbm * 0.20,
                    0.34 + gill_var * 0.14,
                    0.46 + fbm * 0.36,
                )
            }
        }
        tile::SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.5) * std::f32::consts::TAU / 8.0)
                .sin()
                * 0.5
                + 0.5;
            let v = (wave * 0.45 + fbm * 0.55).clamp(0.0, 1.0);
            let rgb = ramp3([178, 158, 116], [204, 186, 142], [224, 208, 166], v);
            Texel::new(rgb, 0.88, 0.86 + v * 0.14, 0.0, 0.38 + v * 0.42)
        }
        tile::SLATE => {
            make_strata(x, y, salt, [38, 44, 56], [56, 64, 78], [80, 88, 102], 0.80)
        }
        tile::RUIN_BRICK => make_bricks(
            x,
            y,
            salt,
            [102, 106, 110],
            [138, 142, 144],
            [168, 172, 172],
            [196, 198, 194],
        ),
        tile::MOSS_STONE => {
            // Adoquín gris oscuro envejecido entretejido con parches ricos de musgo boscoso (Imagen 6!)
            let cobble_cell = ((x / 4) ^ (y / 4)).wrapping_mul(37);
            let mortar = x.is_multiple_of(4) || y.is_multiple_of(4);
            let moss_mask = tile_noise(x, y, 4, salt ^ 0x4055) + (fbm - 0.5) * 0.26;
            if moss_mask > 0.50 {
                let t = ((moss_mask - 0.50) / 0.50).clamp(0.0, 1.0);
                let rgb = ramp3([36, 72, 38], [56, 102, 48], [84, 126, 60], t);
                Texel::new(rgb, 0.89, 0.78 + t * 0.18, 0.0, 0.66 + t * 0.28)
            } else if mortar {
                Texel::new([54, 60, 66], 0.92, 0.62, 0.0, 0.18)
            } else {
                let stone_var = hash_f(cobble_cell, x / 4, salt ^ 0x7711);
                let v = (fbm * 0.58 + stone_var * 0.42).clamp(0.0, 1.0);
                let rgb = ramp3([72, 76, 84], [104, 108, 114], [134, 138, 142], v);
                Texel::new(rgb, 0.85, 0.76 + v * 0.20, 0.0, 0.34 + v * 0.48)
            }
        }
        tile::WILDFLOWER_BLUE => make_blue_wildflowers_cutout(x, y, salt),

        // --- 16..=30: Piedras, estratos y arquitectura antigua ---
        tile::GRANITE => {
            let speck = hash_u32(x, y, salt ^ 0x94A1) % 9;
            let rgb = if speck == 0 {
                [198, 182, 174]
            } else if speck == 1 {
                [94, 76, 74]
            } else {
                ramp3([120, 92, 86], [148, 116, 108], [174, 142, 132], fbm)
            };
            Texel::new(rgb, 0.78, 0.80 + fbm * 0.18, 0.0, 0.35 + fbm * 0.55)
        }
        tile::LIMESTONE => {
            make_strata(x, y, salt, [148, 146, 136], [178, 176, 166], [204, 202, 192], 0.85)
        }
        tile::CHALK => {
            let flint = hash_u32(x, y, salt ^ 0xC4A1).is_multiple_of(37);
            let rgb = if flint {
                [162, 164, 164]
            } else {
                ramp3([204, 204, 198], [224, 224, 218], [240, 240, 236], fbm)
            };
            Texel::new(rgb, 0.92, 0.86 + fbm * 0.14, 0.0, 0.45 + fbm * 0.40)
        }
        tile::BASALT => {
            make_bark_vertical(x, y, salt, [30, 32, 38], [46, 49, 56], [66, 70, 78], 0.76)
        }
        tile::BASALT_TOP => {
            let cx = (x as i32 - 8).abs();
            let cy = (y as i32 - 8).abs();
            let hex_rim = (cx + cy > 10) || x == 0 || y == 0 || x == 15 || y == 15;
            if hex_rim {
                Texel::new([26, 28, 34], 0.84, 0.64, 0.0, 0.22)
            } else {
                let rgb = ramp3([40, 42, 48], [54, 58, 65], [74, 78, 86], fbm);
                Texel::new(rgb, 0.74, 0.84 + fbm * 0.14, 0.0, 0.62 + fbm * 0.26)
            }
        }
        tile::OBSIDIAN => {
            let glint = tile_noise(x, y, 8, salt ^ 0x0B51);
            let rgb = ramp3(
                [18, 15, 28],
                [30, 24, 44],
                [68, 48, 96],
                glint * 0.65 + fbm * 0.35,
            );
            Texel::new(
                rgb,
                0.22 + (1.0 - glint) * 0.14,
                0.80 + glint * 0.20,
                0.0,
                0.40 + glint * 0.55,
            )
        }
        tile::TERRACOTTA_RED => {
            // Terracota carmesí/óxido de hierro profunda (Imagen 8 Badlands!)
            make_strata(x, y, salt, [114, 34, 28], [148, 48, 36], [176, 68, 50], 0.85)
        }
        tile::TERRACOTTA_ORANGE => {
            make_strata(x, y, salt, [138, 58, 34], [170, 80, 46], [196, 108, 64], 0.85)
        }
        tile::TERRACOTTA_OCHRE => {
            make_strata(x, y, salt, [146, 102, 50], [176, 132, 70], [202, 160, 96], 0.86)
        }
        tile::TERRACOTTA_BROWN => {
            make_strata(x, y, salt, [72, 40, 30], [100, 58, 42], [124, 76, 54], 0.87)
        }
        tile::SANDSTONE => {
            make_strata(x, y, salt, [168, 144, 100], [196, 174, 126], [218, 198, 152], 0.86)
        }
        tile::RED_SANDSTONE => {
            make_strata(x, y, salt, [126, 52, 38], [158, 74, 52], [186, 100, 72], 0.86)
        }
        tile::DARK_RUIN_BRICK => make_bricks(
            x,
            y,
            salt,
            [42, 46, 54],
            [60, 64, 72],
            [80, 84, 94],
            [102, 106, 116],
        ),
        tile::ANCIENT_PILLAR_SIDE => {
            // Estrías góticas/clásicas verticales en caliza fría envejecida (Torre Ciudadela Imagen 1!)
            if y == 0 || y == 1 || y == 14 || y == 15 {
                let rgb = ramp3([142, 146, 144], [172, 176, 172], [198, 200, 194], fbm);
                Texel::new(rgb, 0.78, 0.84, 0.0, 0.82)
            } else {
                let flute = (x as f32 * std::f32::consts::TAU / 4.0).cos() * 0.5 + 0.5;
                let v = (flute * 0.74 + fbm * 0.26).clamp(0.0, 1.0);
                let rgb = ramp3([136, 140, 140], [174, 178, 176], [206, 208, 202], v);
                Texel::new(rgb, 0.76, 0.70 + flute * 0.30, 0.0, 0.24 + flute * 0.68)
            }
        }
        tile::ANCIENT_PILLAR_TOP => {
            let edge = x == 0 || y == 0 || x == 15 || y == 15;
            let inset = x == 2 || y == 2 || x == 13 || y == 13;
            let rgb = if edge {
                [138, 142, 140]
            } else if inset {
                [152, 156, 154]
            } else {
                ramp3([166, 170, 166], [186, 190, 186], [204, 206, 200], fbm)
            };
            Texel::new(
                rgb,
                0.78,
                if inset { 0.74 } else { 0.90 },
                0.0,
                if inset { 0.32 } else { 0.72 },
            )
        }

        // --- 31..=50: Suelos, pastos de biomas, nieve y hielo ---
        tile::GRASS_AUTUMN_TOP => {
            make_grass_top(x, y, salt, [112, 76, 32], [148, 106, 46], [180, 138, 64])
        }
        tile::GRASS_AUTUMN_SIDE => make_grass_side(
            x,
            y,
            salt,
            [112, 76, 32],
            [148, 106, 46],
            [176, 132, 60],
            [72, 50, 38],
            [100, 72, 52],
            [124, 92, 66],
            0.91,
        ),
        tile::GRASS_TAIGA_TOP => {
            make_grass_top(x, y, salt, [34, 64, 46], [52, 86, 62], [74, 110, 78])
        }
        tile::GRASS_TAIGA_SIDE => make_grass_side(
            x,
            y,
            salt,
            [34, 64, 46],
            [52, 86, 62],
            [72, 106, 76],
            [66, 48, 36],
            [92, 68, 48],
            [114, 84, 62],
            0.92,
        ),
        tile::GRASS_SAVANNA_TOP => {
            make_grass_top(x, y, salt, [114, 106, 46], [146, 136, 64], [174, 162, 86])
        }
        tile::GRASS_SAVANNA_SIDE => make_grass_side(
            x,
            y,
            salt,
            [114, 106, 46],
            [146, 136, 64],
            [172, 158, 84],
            [86, 58, 42],
            [116, 80, 56],
            [138, 100, 70],
            0.91,
        ),
        tile::GRASS_LAVENDER_TOP => {
            let speck = hash_u32(x, y, salt ^ 0x1A7E).is_multiple_of(8);
            if speck {
                Texel::new(
                    lerp_rgb([132, 98, 186], [166, 134, 212], fbm),
                    0.80,
                    0.94,
                    0.0,
                    0.86,
                )
            } else {
                make_grass_top(x, y, salt, [68, 82, 96], [96, 98, 126], [126, 118, 158])
            }
        }
        tile::GRASS_LAVENDER_SIDE => make_grass_side(
            x,
            y,
            salt,
            [70, 78, 98],
            [98, 96, 130],
            [128, 116, 160],
            [72, 52, 40],
            [100, 74, 54],
            [122, 92, 70],
            0.90,
        ),
        tile::GRASS_SWAMP_TOP => {
            make_grass_top(x, y, salt, [38, 58, 36], [56, 80, 50], [78, 102, 64])
        }
        tile::GRASS_SWAMP_SIDE => make_grass_side(
            x,
            y,
            salt,
            [38, 58, 36],
            [56, 80, 50],
            [76, 98, 62],
            [42, 34, 28],
            [62, 50, 40],
            [80, 66, 54],
            0.68,
        ),
        tile::PODZOL_TOP => {
            let needle = hash_u32(x, y, salt ^ 0x90D2).is_multiple_of(5);
            let rgb = if needle {
                lerp_rgb([116, 70, 38], [142, 90, 48], fbm)
            } else {
                ramp3([64, 42, 28], [90, 60, 40], [114, 78, 50], fbm)
            };
            Texel::new(rgb, 0.93, 0.76 + fbm * 0.22, 0.0, 0.35 + fbm * 0.50)
        }
        tile::PODZOL_SIDE => make_grass_side(
            x,
            y,
            salt,
            [66, 44, 28],
            [94, 62, 40],
            [122, 82, 50],
            [70, 48, 36],
            [96, 70, 50],
            [120, 88, 64],
            0.92,
        ),
        tile::MUD => {
            let puddle = tile_noise(x, y, 4, salt ^ 0x40D0);
            let rgb = ramp3([42, 34, 28], [62, 50, 42], [82, 66, 54], fbm);
            let wet = if puddle > 0.55 { 0.36 } else { 0.66 };
            Texel::new(rgb, wet, 0.76 + fbm * 0.20, 0.0, 0.25 + fbm * 0.45)
        }
        tile::WHITE_SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.0) * std::f32::consts::TAU / 8.0)
                .sin()
                * 0.5
                + 0.5;
            let v = (wave * 0.4 + fbm * 0.6).clamp(0.0, 1.0);
            let rgb = ramp3([206, 202, 186], [226, 222, 206], [242, 238, 226], v);
            Texel::new(rgb, 0.86, 0.88 + v * 0.12, 0.0, 0.42 + v * 0.36)
        }
        tile::RED_SAND => {
            // Terrazas arenosas rosa-óxido polvorientas de Badlands (Imagen 8!)
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.2) * std::f32::consts::TAU / 8.0)
                .sin()
                * 0.5
                + 0.5;
            let v = (wave * 0.45 + fbm * 0.55).clamp(0.0, 1.0);
            let rgb = ramp3([144, 66, 48], [174, 90, 66], [200, 118, 92], v);
            Texel::new(rgb, 0.88, 0.84 + v * 0.16, 0.0, 0.38 + v * 0.42)
        }
        tile::ASH => {
            let cinder = hash_u32(x, y, salt ^ 0xA540).is_multiple_of(19);
            let rgb = if cinder {
                [48, 48, 54]
            } else {
                ramp3([58, 58, 64], [76, 76, 82], [96, 96, 104], fbm)
            };
            Texel::new(rgb, 0.95, 0.80 + fbm * 0.18, 0.0, 0.32 + fbm * 0.44)
        }
        tile::SNOW => {
            let sparkle = hash_u32(x, y, salt ^ 0x540F).is_multiple_of(23);
            let rgb = if sparkle {
                [248, 252, 255]
            } else {
                ramp3([210, 222, 238], [232, 240, 250], [246, 250, 255], fbm)
            };
            Texel::new(
                rgb,
                if sparkle { 0.42 } else { 0.84 },
                0.90 + fbm * 0.10,
                0.0,
                0.50 + fbm * 0.35,
            )
        }
        tile::PACKED_ICE => {
            let streak = (((x as i32 - y as i32).rem_euclid(8)) == 0) as u32;
            let rgb = if streak == 1 {
                lerp_rgb([188, 222, 246], [216, 238, 252], fbm)
            } else {
                ramp3([126, 178, 218], [156, 202, 236], [186, 222, 246], fbm)
            };
            Texel::new(rgb, 0.24, 0.88 + fbm * 0.12, 0.0, 0.52 + fbm * 0.32)
        }
        tile::GLACIER_ICE => {
            let facet = tile_noise(x, y, 4, salt ^ 0x1CE0);
            let ridge = ((x as i32 + y as i32 * 2).rem_euclid(11)) == 0;
            let rgb = if ridge {
                [198, 236, 252]
            } else {
                ramp3(
                    [66, 142, 206],
                    [108, 184, 234],
                    [166, 218, 246],
                    facet * 0.7 + fbm * 0.3,
                )
            };
            Texel::new(rgb, 0.14, 0.90 + facet * 0.10, 0.0, 0.55 + facet * 0.40)
        }
        tile::SNOW_GRASS_SIDE => make_grass_side(
            x,
            y,
            salt,
            [208, 220, 238],
            [232, 240, 250],
            [248, 252, 255],
            [72, 50, 38],
            [102, 74, 54],
            [126, 94, 68],
            0.90,
        ),

        // --- 51..=68: Maderas, cortezas y follajes ---
        tile::WOOD_TOP_DARK => {
            make_wood_top(x, y, salt, [58, 42, 32], [94, 68, 46], [134, 102, 70])
        }
        tile::WOOD_TOP_REDWOOD => {
            make_wood_top(x, y, salt, [88, 40, 28], [120, 60, 42], [162, 96, 66])
        }
        tile::PINE_SIDE => {
            make_bark_vertical(x, y, salt, [44, 32, 26], [68, 50, 38], [92, 68, 52], 0.86)
        }
        tile::REDWOOD_SIDE => {
            make_bark_vertical(x, y, salt, [70, 32, 22], [106, 48, 34], [136, 68, 46], 0.84)
        }
        tile::CHERRY_SIDE => {
            let band = y % 4 == 2 && (hash_u32(x / 3, y, salt) & 3) == 0;
            if band {
                Texel::new([126, 90, 96], 0.72, 0.84, 0.0, 0.62)
            } else {
                let rgb = ramp3([56, 32, 38], [82, 48, 56], [104, 64, 72], fbm);
                Texel::new(rgb, 0.74, 0.82 + fbm * 0.16, 0.0, 0.48 + fbm * 0.32)
            }
        }
        tile::ACACIA_SIDE => {
            make_bark_vertical(x, y, salt, [76, 70, 60], [108, 98, 84], [136, 126, 110], 0.86)
        }
        tile::CYPRESS_SIDE => {
            make_bark_vertical(x, y, salt, [52, 46, 40], [76, 68, 58], [100, 90, 76], 0.88)
        }
        tile::BAMBOO_SIDE => {
            let is_node = y == 0 || y == 8;
            let stalk_shade = (x as f32 * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            if is_node {
                let rgb = lerp_rgb([116, 158, 78], [148, 184, 106], stalk_shade);
                Texel::new(rgb, 0.54, 0.84, 0.0, 0.86)
            } else {
                let rgb = ramp3(
                    [56, 104, 42],
                    [84, 140, 56],
                    [116, 170, 76],
                    stalk_shade * 0.7 + fbm * 0.3,
                );
                Texel::new(
                    rgb,
                    0.50,
                    0.82 + stalk_shade * 0.18,
                    0.0,
                    0.45 + stalk_shade * 0.35,
                )
            }
        }
        tile::BAMBOO_TOP => {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            if r > 5.8 {
                Texel::new([68, 122, 46], 0.54, 0.88, 0.0, 0.82)
            } else if r > 3.2 {
                Texel::new(
                    lerp_rgb([172, 180, 128], [202, 208, 158], fbm),
                    0.72,
                    0.92,
                    0.0,
                    0.65,
                )
            } else {
                Texel::new([64, 74, 50], 0.84, 0.62, 0.0, 0.18)
            }
        }
        tile::PALM_SIDE => {
            let scale = (x + y * 2).is_multiple_of(6) || y.is_multiple_of(4);
            let v = if scale { 0.22 } else { 0.42 + fbm * 0.55 };
            let rgb = ramp3([90, 68, 44], [126, 98, 66], [156, 124, 88], v);
            Texel::new(rgb, 0.84, 0.74 + v * 0.24, 0.0, 0.28 + v * 0.62)
        }
        tile::LEAVES_OAK => make_leaves(
            x,
            y,
            salt,
            [24, 58, 30],
            [42, 88, 42],
            [72, 120, 54],
            0.78,
            LeafStyle::Broad,
        ),
        tile::LEAVES_CRIMSON => make_leaves(
            x,
            y,
            salt,
            [102, 28, 24],
            [152, 50, 36],
            [192, 84, 50],
            0.75,
            LeafStyle::Broad,
        ),
        tile::LEAVES_PINE => make_leaves(
            x,
            y,
            salt,
            [18, 44, 36],
            [32, 68, 50],
            [52, 92, 66],
            0.80,
            LeafStyle::Needle,
        ),
        tile::LEAVES_REDWOOD => make_leaves(
            x,
            y,
            salt,
            [22, 50, 32],
            [36, 78, 46],
            [60, 104, 62],
            0.80,
            LeafStyle::Needle,
        ),
        tile::LEAVES_CHERRY => make_leaves(
            x,
            y,
            salt,
            [176, 106, 132],
            [214, 148, 174],
            [238, 194, 212],
            0.72,
            LeafStyle::Blossom,
        ),
        tile::LEAVES_JUNGLE => make_leaves(
            x,
            y,
            salt,
            [18, 68, 28],
            [36, 104, 42],
            [68, 138, 56],
            0.74,
            LeafStyle::Frond,
        ),
        tile::LEAVES_ACACIA => make_leaves(
            x,
            y,
            salt,
            [70, 88, 36],
            [100, 118, 50],
            [132, 146, 66],
            0.78,
            LeafStyle::Broad,
        ),
        tile::LEAVES_PALM => make_leaves(
            x,
            y,
            salt,
            [36, 84, 34],
            [62, 120, 50],
            [94, 150, 66],
            0.74,
            LeafStyle::Frond,
        ),

        // --- 69..=82: Flora, emisivos y aguas ---
        tile::SWAMP_WATER => {
            let ripple =
                ((x as f32 + y as f32 * 0.7) * std::f32::consts::TAU / 16.0).sin() * 0.5 + 0.5;
            let rgb = ramp3(
                [30, 52, 40],
                [44, 70, 52],
                [62, 92, 66],
                fbm * 0.65 + ripple * 0.35,
            );
            Texel::new(rgb, 0.16, 0.94, 0.0, 0.45 + ripple * 0.20).with_alpha(0.86)
        }
        tile::LAVA_MAGMA => {
            let cell_a = tile_noise(x, y, 4, salt ^ 0x1A7A);
            let cell_b = tile_noise(x, y, 4, salt ^ 0xF14E);
            let fine = tile_noise(x, y, 8, salt ^ 0x7711);
            let crack_dist = (cell_a - 0.50).abs().min((cell_a - cell_b).abs() * 0.85);
            let fissure = (1.0 - (crack_dist / 0.14).clamp(0.0, 1.0)).powf(1.25);
            let heat = (fissure * 0.82 + fine * 0.24 - 0.12).clamp(0.0, 1.0);
            if heat > 0.48 {
                let t = ((heat - 0.48) / 0.52).clamp(0.0, 1.0);
                let rgb = ramp3([196, 36, 10], [248, 92, 14], [255, 186, 44], t);
                Texel::new(rgb, 0.36, 0.96, 0.62 + t * 0.38, 0.24 + (1.0 - t) * 0.25)
            } else {
                let t = (heat / 0.48).clamp(0.0, 1.0);
                let rgb = ramp3([20, 16, 18], [34, 22, 22], [84, 26, 16], t * t);
                Texel::new(
                    rgb,
                    0.84,
                    0.70 + (1.0 - t) * 0.22,
                    t * t * 0.18,
                    0.72 + (1.0 - t) * 0.24,
                )
            }
        }
        tile::GLOW_MUSHROOM_MAGENTA => {
            // Sombrero aterciopelado violeta real / índigo profundo sin rejillas brillantes ni estallido Bloom (Imagen 7!)
            // Las branquias inferiores (`-Y`) usan `GLOW_MUSHROOM_CYAN` para un contraste dramático turquesa bajo el sombrero oscuro.
            let mottle = tile_noise(x, y, 4, salt ^ 0x9271);
            let fine = tile_noise(x, y, 8, salt ^ 0x4A9E);
            let soft_speckle = (x == 4 && y == 6) || (x == 11 && y == 4) || (x == 8 && y == 12);
            if soft_speckle {
                // Motas orgánicas tenues lavanda-índigo (`emissive ~ 0.30` -> cero blowout en Bloom!)
                Texel::new([136, 98, 192], 0.42, 0.94, 0.30, 0.82)
            } else {
                let v = (mottle * 0.56 + fine * 0.28 + fbm * 0.16).clamp(0.0, 1.0);
                let rgb = ramp3([28, 14, 52], [56, 26, 96], [88, 46, 134], v);
                Texel::new(
                    rgb,
                    0.62 - v * 0.08,
                    0.74 + v * 0.22,
                    0.04 + v * 0.06,
                    0.34 + v * 0.44,
                )
            }
        }
        tile::MUSHROOM_STEM => {
            let fiber =
                ((x as f32 * std::f32::consts::TAU / 4.0).sin() * 0.5 + 0.5) * 0.3 + fbm * 0.7;
            let rgb = ramp3([168, 162, 154], [198, 192, 184], [220, 216, 208], fiber);
            Texel::new(rgb, 0.76, 0.84 + fiber * 0.14, 0.0, 0.45 + fiber * 0.38)
        }
        tile::AMETHYST_CRYSTAL => {
            let facet = tile_noise(x, y, 4, salt ^ 0xA4E7);
            let edge = ((x as i32 - y as i32).rem_euclid(7) == 0)
                || ((x as i32 + y as i32).rem_euclid(9) == 0);
            if edge {
                Texel::new([214, 168, 250], 0.12, 1.0, 0.92, 0.96)
            } else {
                let rgb = ramp3(
                    [82, 38, 142],
                    [138, 72, 208],
                    [188, 124, 240],
                    facet * 0.65 + fbm * 0.35,
                );
                Texel::new(
                    rgb,
                    0.18,
                    0.86 + facet * 0.14,
                    0.48 + facet * 0.34,
                    0.48 + facet * 0.45,
                )
            }
        }
        tile::CORAL_BLUE => make_coral_cutout(x, y, salt, [30, 88, 162], [54, 134, 210], [104, 178, 238]),
        tile::CORAL_PINK => make_coral_cutout(x, y, salt, [164, 58, 96], [212, 98, 136], [238, 152, 178]),
        tile::CORAL_GOLD => make_coral_cutout(x, y, salt, [164, 114, 30], [216, 166, 56], [240, 206, 108]),
        tile::LANTERN_WARM => {
            let frame = x == 0
                || y == 0
                || x == 15
                || y == 15
                || x == 1
                || y == 1
                || x == 14
                || y == 14
                || x == 7
                || x == 8;
            let bar = (y == 7 || y == 8) && (x <= 3 || x >= 12);
            if frame || bar {
                let rgb = lerp_rgb([38, 40, 46], [62, 64, 72], fbm);
                Texel::new(rgb, 0.44, 0.72, 0.0, 0.86)
            } else {
                let dx = (x as f32 - 7.5) / 6.0;
                let dy = (y as f32 - 7.5) / 6.0;
                let glow = (1.0 - (dx * dx + dy * dy).sqrt() * 0.55).clamp(0.25, 1.0);
                let rgb = ramp3([232, 142, 42], [252, 200, 98], [255, 242, 192], glow);
                Texel::new(rgb, 0.24, 1.0, 0.78 + glow * 0.22, 0.58 + glow * 0.32)
            }
        }
        tile::WILDFLOWER_GOLD => make_white_daisies_cutout(x, y, salt),
        tile::LAVENDER_TUFT => make_lavender_cutout(x, y, salt),
        tile::TALL_GRASS => make_tall_grass_cutout(x, y, salt),
        tile::FERN => make_fern_cutout(x, y, salt),
        tile::LILYPAD => {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            let notch = x > 8 && (y as i32 - 8).abs() <= 1;
            let lotus = r < 2.0;
            if notch || r > 6.8 {
                // Fondo transparente real (`alpha = 0`) para nenúfar circular flotando sobre el agua!
                Texel::transparent([46, 94, 48], 0.58, 0.82, 0.16)
            } else if lotus {
                Texel::new([236, 174, 196], 0.62, 0.98, 0.0, 0.94)
            } else {
                let vein = ((dx.atan2(dy) * 6.0).sin().abs() > 0.85) as u32;
                let rgb = if vein == 1 {
                    [72, 134, 62]
                } else {
                    ramp3([34, 78, 40], [52, 110, 52], [80, 138, 66], fbm)
                };
                Texel::new(rgb, 0.58, 0.86 + fbm * 0.12, 0.0, 0.62 + fbm * 0.24)
            }
        }
        tile::AETHER_LEAVES => make_leaves(
            x,
            y,
            salt,
            [74, 152, 168],
            [128, 212, 222],
            [192, 242, 246],
            0.70,
            LeafStyle::Blossom,
        ),
        _ => Texel::new(
            ramp3([118, 120, 122], [154, 156, 158], [184, 186, 186], fbm),
            0.85,
            0.88,
            0.0,
            0.5,
        ),
    }
}

/// Reduce una textura RGBA8 a la mitad (`w -> w/2`) en espacio de luz lineal (sRGB -> linear -> avg -> sRGB).
/// Cuando hay píxeles transparentes mezclados, pondera el RGB por alpha para evitar halos negros.
pub fn downsample_srgb_mip(src: &[u8], src_size: u32) -> Vec<u8> {
    downsample_srgb_mip_inner(src, src_size, false)
}

fn downsample_srgb_mip_inner(src: &[u8], src_size: u32, preserve_cutout_coverage: bool) -> Vec<u8> {
    let dst_size = (src_size / 2).max(1);
    let mut dst = vec![0u8; (dst_size * dst_size * 4) as usize];
    for dy in 0..dst_size {
        for dx in 0..dst_size {
            let mut lr_w = 0.0_f32;
            let mut lg_w = 0.0_f32;
            let mut lb_w = 0.0_f32;
            let mut lr_raw = 0.0_f32;
            let mut lg_raw = 0.0_f32;
            let mut lb_raw = 0.0_f32;
            let mut a_sum = 0.0_f32;
            let mut a_max = 0.0_f32;
            for oy in 0..2 {
                for ox in 0..2 {
                    let sx = (dx * 2 + ox).min(src_size - 1);
                    let sy = (dy * 2 + oy).min(src_size - 1);
                    let idx = ((sy * src_size + sx) * 4) as usize;
                    let r = srgb_to_linear(src[idx] as f32 / 255.0);
                    let g = srgb_to_linear(src[idx + 1] as f32 / 255.0);
                    let b = srgb_to_linear(src[idx + 2] as f32 / 255.0);
                    let a = src[idx + 3] as f32 / 255.0;
                    lr_raw += r;
                    lg_raw += g;
                    lb_raw += b;
                    lr_w += r * a;
                    lg_w += g * a;
                    lb_w += b * a;
                    a_sum += a;
                    a_max = a_max.max(a);
                }
            }
            let (lr, lg, lb) = if a_sum > 0.001 {
                let inv_a = 1.0 / a_sum;
                (lr_w * inv_a, lg_w * inv_a, lb_w * inv_a)
            } else {
                (lr_raw * 0.25, lg_raw * 0.25, lb_raw * 0.25)
            };
            let avg_a = a_sum * 0.25;
            let out_a = if preserve_cutout_coverage {
                // Preservar siluetas finas de hierba/margaritas/hojas en mips 1..4 (Castano alpha coverage)
                (avg_a * 0.62 + a_max * 0.38).clamp(0.0, 1.0)
            } else {
                avg_a.clamp(0.0, 1.0)
            };
            let out = ((dy * dst_size + dx) * 4) as usize;
            dst[out] = (linear_to_srgb(lr) * 255.0).round() as u8;
            dst[out + 1] = (linear_to_srgb(lg) * 255.0).round() as u8;
            dst[out + 2] = (linear_to_srgb(lb) * 255.0).round() as u8;
            dst[out + 3] = (out_a * 255.0).round() as u8;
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

    let preserve_cutout = is_alpha_cutout_layer(layer);
    let mut size = TILE_SIZE;
    for _ in 1..MIP_LEVELS {
        let next_a =
            downsample_srgb_mip_inner(albedo_mips.last().unwrap(), size, preserve_cutout);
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
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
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
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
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
                assert_eq!(
                    albedo_mips[i].len(),
                    expected_bytes,
                    "layer {layer} albedo mip {i}"
                );
                assert_eq!(pbr_mips[i].len(), expected_bytes, "layer {layer} pbr mip {i}");
            }
        }
    }

    #[test]
    fn linear_srgb_downsampling_preserves_energy_better_than_gamma_averaging() {
        let src = [
            255u8, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255,
        ];
        let mip = downsample_srgb_mip(&src, 2);
        assert_eq!(mip.len(), 4);
        assert!(
            mip[0] >= 184 && mip[0] <= 190,
            "expected ~188 linear-light sRGB avg, got {}",
            mip[0]
        );
        assert_eq!(mip[3], 255);
    }

    #[test]
    fn alpha_cutout_flora_and_leaves_have_transparent_background_and_opaque_silhouettes() {
        let cutout_layers = [
            tile::TALL_GRASS,
            tile::WILDFLOWER_BLUE,
            tile::WILDFLOWER_GOLD,
            tile::LAVENDER_TUFT,
            tile::FERN,
            tile::LILYPAD,
            tile::CORAL_BLUE,
            tile::CORAL_PINK,
            tile::CORAL_GOLD,
            tile::LEAVES_GREEN,
            tile::LEAVES_GOLD,
            tile::LEAVES_OAK,
            tile::LEAVES_PINE,
            tile::LEAVES_CHERRY,
        ];
        for layer in cutout_layers {
            assert!(is_alpha_cutout_layer(layer as u32));
            let (albedo_mips, _) = generate_layer_mips(layer as u32);
            let pixels = albedo_mips[0].as_chunks::<4>().0;
            let transparent = pixels.iter().filter(|px| px[3] == 0).count();
            let opaque = pixels.iter().filter(|px| px[3] == 255).count();
            assert!(
                transparent >= 32 && opaque >= 48,
                "cutout layer {layer} should have crisp transparent ({transparent}) and opaque ({opaque}) texels"
            );
        }

        // Bloques sólidos (piedra, ladrillo) deben permanecer 100% opacos
        for solid_layer in [tile::STONE, tile::RUIN_BRICK, tile::TERRACOTTA_RED] {
            let (albedo_mips, _) = generate_layer_mips(solid_layer as u32);
            let all_opaque = albedo_mips[0].as_chunks::<4>().0.iter().all(|px| px[3] == 255);
            assert!(all_opaque, "solid layer {solid_layer} must be 100% opaque");
        }
    }

    #[test]
    fn emissive_layers_have_emissive_mask_and_stone_has_zero() {
        let bright_emissive_layers = [
            tile::GLOW_MUSHROOM_CYAN,
            tile::LAVA_MAGMA,
            tile::AMETHYST_CRYSTAL,
            tile::LANTERN_WARM,
        ];
        for layer in bright_emissive_layers {
            let (_, pbr_mips) = generate_layer_mips(layer as u32);
            let max_emissive = pbr_mips[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[2])
                .max()
                .unwrap_or(0);
            assert!(
                max_emissive >= 200,
                "layer {layer} should be strongly emissive, max={max_emissive}"
            );
        }
        // Sombrero violeta real (`GLOW_MUSHROOM_MAGENTA`): emisión sutil controlada para no quemar Bloom (branquias `-Y` son cian!)
        let (_, mag_pbr) = generate_layer_mips(tile::GLOW_MUSHROOM_MAGENTA as u32);
        let mag_max = mag_pbr[0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[2])
            .max()
            .unwrap_or(0);
        assert!(
            (50..=110).contains(&mag_max),
            "purple mushroom cap emissive should stay subtle (no neon blowout), got {mag_max}"
        );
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
