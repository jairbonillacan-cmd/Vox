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

use std::fs::File;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

use vox_voxel::tile;

pub const TILE_SIZE: u32 = 16;
pub const MIP_LEVELS: u32 = 5; // 16, 8, 4, 2, 1
/// Maximum permitted external override PNG file size (256 KB) to prevent DoS / memory abuse.
pub const MAX_OVERRIDE_FILE_BYTES: u64 = 256 * 1024;
/// Maximum permitted external override PNG width/height (256×256) to prevent decompression bombs.
pub const MAX_OVERRIDE_DIM: u32 = 256;

/// CPU-side full 122-layer PBR atlas (`16×16` + 5 mip levels) for generation, testing, and safe overrides.
#[derive(Debug, Clone)]
pub struct TextureAtlasData {
    pub albedo_mips: Vec<Vec<Vec<u8>>>,
    pub pbr_mips: Vec<Vec<Vec<u8>>>,
}

impl TextureAtlasData {
    pub fn layer_count(&self) -> usize {
        self.albedo_mips.len()
    }
}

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

/// Genera textura alpha-cutout 16×16 de racimos colgantes de campanillas azul cobalto sobre
/// tallos arqueados esmeralda (`WILDFLOWER_BLUE`, Photos 1, 3, 4!).
fn make_blue_wildflowers_cutout(x: u32, y: u32, salt: u32) -> Texel {
    let shadow_g = [20, 62, 34];
    let mid_g = [36, 102, 48];
    let light_g = [68, 142, 62];

    let ix = x as i32;
    let iy = y as i32;
    let n = hash_f(x, y, salt ^ 0xB10E);

    // 1. Campanillas azul cobalto colgantes en racimos arqueados (prioridad visual sobre tallos):
    //    (cx, crown_y, is_large) — cada campana cuelga hacia abajo con cáliz cobalto oscuro y borde celeste luminoso
    const BELLS: [(i32, i32, bool); 5] = [
        (6, 5, true),   // Campana principal izquierda
        (4, 6, false),  // Capullo colgante izquierdo
        (12, 5, true),  // Campana principal superior derecha
        (10, 6, false), // Capullo medio derecho
        (12, 10, true), // Campana inferior derecha
    ];

    for &(cx, cy, large) in &BELLS {
        let dx = (ix - cx).abs();
        let dy = iy - cy;
        if large {
            if dy == 0 && dx == 0 {
                // Cáliz superior cobalto real profundo
                let rgb = lerp_rgb([30, 68, 196], [46, 98, 228], n);
                return Texel::new(rgb, 0.72, 0.88, 0.0, 0.90);
            }
            if dy == 1 && dx <= 1 {
                // Cuerpo acampanado azul cobalto vibrante
                let rgb = if dx == 0 {
                    lerp_rgb([54, 120, 246], [78, 148, 255], n)
                } else {
                    lerp_rgb([40, 96, 224], [62, 128, 248], n)
                };
                return Texel::new(rgb, 0.68, 0.94, 0.0, 0.94);
            }
            if dy == 2 && dx <= 1 {
                // Borde acampanado inferior iluminado azul cielo / pervinca
                let rgb = if dx == 1 {
                    lerp_rgb([126, 190, 255], [174, 222, 255], n)
                } else {
                    lerp_rgb([74, 144, 248], [108, 174, 255], n)
                };
                return Texel::new(rgb, 0.66, 0.98, 0.0, 0.92);
            }
        } else {
            if dy == 0 && dx == 0 {
                let rgb = lerp_rgb([34, 78, 210], [52, 112, 238], n);
                return Texel::new(rgb, 0.72, 0.90, 0.0, 0.88);
            }
            if dy == 1 && (ix == cx || ix == cx - 1) {
                let rgb = lerp_rgb([60, 128, 246], [96, 164, 255], n);
                return Texel::new(rgb, 0.68, 0.94, 0.0, 0.90);
            }
            if dy == 2 && (ix == cx || ix == cx - 1) {
                let rgb = lerp_rgb([122, 186, 255], [166, 216, 255], n);
                return Texel::new(rgb, 0.66, 0.98, 0.0, 0.88);
            }
        }
    }

    // 2. Tres tallos finos verde esmeralda arqueados graciosamente en la punta
    let on_stem_left = (ix == 2 && (7..=15).contains(&iy))
        || (ix == 3 && iy == 6)
        || (ix == 4 && iy == 5)
        || ((ix == 5 || ix == 6) && iy == 4);
    let on_stem_mid = (ix == 9 && (6..=15).contains(&iy))
        || (ix == 10 && iy == 5)
        || ((ix == 11 || ix == 12) && iy == 4);
    let on_stem_right = (ix == 14 && (11..=15).contains(&iy))
        || (ix == 13 && iy == 10)
        || (ix == 12 && iy == 9);
    if on_stem_left || on_stem_mid || on_stem_right {
        let h_t = (1.0 - y as f32 / 15.0).clamp(0.0, 1.0);
        return Texel::new(
            ramp3(shadow_g, mid_g, light_g, 0.25 + h_t * 0.62),
            0.78,
            0.72 + h_t * 0.24,
            0.0,
            0.54 + h_t * 0.14,
        );
    }

    // 3. Hojas basales finas verde esmeralda anclando los racimos al suelo boscoso
    const BASAL_LEAVES: [(f32, f32, f32); 6] = [
        (1.4, 9.8, -0.9),
        (4.5, 9.4, 0.6),
        (6.8, 10.2, -0.6),
        (8.4, 10.6, -0.4),
        (11.2, 11.4, -0.7),
        (14.8, 10.6, 0.8),
    ];
    if let Some((shade, bvar)) = eval_grass_blades(x, y, &BASAL_LEAVES, salt ^ 0xF10B) {
        let rgb = ramp3(shadow_g, mid_g, light_g, (shade * 0.78 + bvar * 0.22).clamp(0.0, 1.0));
        return Texel::new(rgb, 0.80, 0.68 + shade * 0.28, 0.0, 0.38 + shade * 0.42);
    }

    Texel::transparent([46, 112, 134], 0.78, 0.74, 0.10)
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

/// Genera textura alpha-cutout 16×16 de helecho frondoso plumoso con frondas arqueadas
/// verde esmeralda-lima luminoso (`FERN`, Photo 4!).
fn make_fern_cutout(x: u32, y: u32, salt: u32) -> Texel {
    let shadow = [20, 72, 28];
    let mid = [54, 138, 38];
    let light = [138, 210, 48];
    let tip_hi = [166, 226, 62];

    let fx = x as f32 + 0.5;
    let fy = y as f32 + 0.5;
    let n = hash_f(x, y, salt ^ 0xFE40);

    // 5 frondas plumosas arqueadas en abanico exuberante desde la corona basal (8.0, 15.8)
    let fronds: [(f32, f32, f32); 5] = [
        (0.0, 1.4, 3.2),  // Fronda central alta
        (-4.6, 3.0, 2.8), // Fronda media-izquierda arqueada
        (4.6, 3.0, 2.8),  // Fronda media-derecha arqueada
        (-6.8, 6.6, 2.3), // Fronda baja izquierda desplegada
        (6.8, 6.6, 2.3),  // Fronda baja derecha desplegada
    ];

    let mut best_v = -1.0_f32;
    let mut best_is_rachis = false;
    let mut best_h = 0.0_f32;

    for (fi, &(lean, tip_y, max_span)) in fronds.iter().enumerate() {
        if fy < tip_y - 0.35 {
            continue;
        }
        let h_norm = ((16.0 - fy) / (16.0 - tip_y).max(1.0)).clamp(0.0, 1.0);
        let spine_x = 8.0 + lean * h_norm.powf(1.38);
        let dx = (fx - spine_x).abs();

        // Raquis central nítido
        if dx < 0.58 && h_norm < 0.96 {
            let v = (0.22 + h_norm * 0.56).clamp(0.0, 1.0);
            if v > best_v {
                best_v = v;
                best_is_rachis = true;
                best_h = h_norm;
            }
            continue;
        }

        // Pinnas plumosas finamente dentadas con muescas nítidas alternadas
        let envelope = (h_norm * std::f32::consts::PI).sin().max(0.0).powf(0.82) * max_span;
        let phase_row = ((y + (fi as u32 & 1)) & 1) == 0;
        let serrate_reach = if phase_row { 1.0 } else { 0.48 };
        if dx <= envelope * serrate_reach && h_norm > 0.10 {
            let edge_t = (dx / envelope.max(0.1)).clamp(0.0, 1.0);
            // Puntas y bordes exteriores brillan en lima-chartreuse fresco (Photo 4!)
            let v = (0.14 + h_norm * 0.56 + edge_t * 0.24 + n * 0.12).clamp(0.0, 1.0);
            if v > best_v {
                best_v = v;
                best_is_rachis = false;
                best_h = h_norm;
            }
        }
    }

    if best_v >= 0.0 {
        let base_rgb = if best_is_rachis {
            lerp_rgb(shadow, mid, best_h * 0.72)
        } else if best_v > 0.82 {
            lerp_rgb(light, tip_hi, ((best_v - 0.82) / 0.18).clamp(0.0, 1.0))
        } else {
            ramp3(shadow, mid, light, best_v)
        };
        let ao = if best_is_rachis {
            0.72 + best_h * 0.22
        } else {
            0.76 + best_v * 0.24
        };
        let h_val = if best_is_rachis {
            0.66
        } else {
            0.46 + best_v * 0.48
        };
        return Texel::new(base_rgb, 0.74 - best_v * 0.06, ao, 0.0, h_val);
    }

    Texel::transparent([50, 128, 38], 0.76, 0.72, 0.10)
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

/// Genera tablones horizontales de madera artesanal con vetas, biseles y juntas escalonadas.
fn make_planks(
    x: u32,
    y: u32,
    salt: u32,
    shadow: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
    roughness: f32,
) -> Texel {
    let plank_row = y / 4;
    let ly = y % 4;
    let joint_x = (plank_row * 7 + 3) % 16;
    let is_seam = ly == 0 || x == joint_x;
    let grain = tile_noise(x / 2, y, 8, salt ^ 0xA140);
    let streak = ((x as f32 * 0.45 + grain * 2.2).sin() * 0.5 + 0.5) * 0.28;
    let plank_tint = hash_f(plank_row, if x < joint_x { 0 } else { 1 }, salt ^ 0xB271);
    if is_seam {
        let seam_col = lerp_rgb(
            [
                (shadow[0] as f32 * 0.62) as u8,
                (shadow[1] as f32 * 0.60) as u8,
                (shadow[2] as f32 * 0.58) as u8,
            ],
            shadow,
            0.35,
        );
        return Texel::new(seam_col, (roughness + 0.12).min(0.96), 0.58, 0.0, 0.16);
    }
    let bevel = if ly == 1 {
        0.14
    } else if ly == 3 {
        -0.10
    } else {
        0.0
    };
    let v = (0.28 + plank_tint * 0.26 + grain * 0.30 + streak + bevel).clamp(0.0, 1.0);
    let rgb = ramp3(shadow, mid, light, v);
    Texel::new(
        rgb,
        (roughness - bevel * 0.15).clamp(0.45, 0.96),
        0.78 + v * 0.20,
        0.0,
        0.46 + v * 0.42,
    )
}

/// Genera cristal emplomado translúcido (claro o vitral tintado) con marco nítido y brillo diagonal.
#[allow(clippy::too_many_arguments)]
fn make_glass(
    x: u32,
    y: u32,
    salt: u32,
    frame_dark: [u8; 3],
    frame_light: [u8; 3],
    pane_mid: [u8; 3],
    pane_glint: [u8; 3],
    pane_alpha: f32,
    stained: bool,
) -> Texel {
    let fbm = tile_fbm(x, y, salt);
    let is_outer = x == 0 || y == 0 || x == 15 || y == 15;
    let is_inner_rim = x == 1 || y == 1 || x == 14 || y == 14;
    if is_outer {
        return Texel::new(lerp_rgb(frame_dark, frame_light, fbm * 0.45), 0.36, 0.84, 0.0, 0.88)
            .with_alpha(0.95);
    }
    if is_inner_rim && (!(x + y).is_multiple_of(3) || stained) {
        return Texel::new(lerp_rgb(frame_dark, frame_light, 0.55 + fbm * 0.35), 0.22, 0.92, 0.0, 0.78)
            .with_alpha(if stained { 0.84 } else { 0.46 });
    }
    // Delicate leaded diamond mullion on stained glass
    let cx = (x as i32 - 8).abs();
    let cy = (y as i32 - 8).abs();
    if stained && (cx + cy == 5 || (cx == 0 && cy == 0)) {
        return Texel::new(lerp_rgb(frame_dark, frame_light, 0.35), 0.28, 0.86, 0.0, 0.72)
            .with_alpha(0.86);
    }
    // Crisp pixel-art diagonal specular glint lines
    let diag_glint = ((x + y) == 6 && (2..=5).contains(&x))
        || ((x + y) == 7 && (3..=4).contains(&x))
        || ((x + y) == 22 && (10..=12).contains(&x));
    if diag_glint {
        let glint_boost = if stained { 0.36 } else { 0.22 };
        return Texel::new(pane_glint, 0.06, 1.0, 0.0, 0.64)
            .with_alpha((pane_alpha + glint_boost).min(0.86));
    }
    let tint = lerp_rgb(pane_mid, pane_glint, fbm * 0.32);
    Texel::new(tint, 0.08, 0.94, 0.0, 0.42).with_alpha(pane_alpha)
}

/// Genera runas arcanas grabadas en piedra oscura con canales emisivos geométricos.
fn make_glow_rune(
    x: u32,
    y: u32,
    salt: u32,
    rune_core: [u8; 3],
    rune_glow: [u8; 3],
) -> Texel {
    let fbm = tile_fbm(x, y, salt);
    let border = x == 0 || y == 0 || x == 15 || y == 15;
    let dx = (x as i32 - 8).abs();
    let dy = (y as i32 - 8).abs();
    let outer_ring = (dx == 5 && dy <= 5) || (dy == 5 && dx <= 5);
    let inner_diamond = (dx + dy == 3) || (dx == 0 && dy == 0);
    let cardinal_ticks = (dx == 0 && (3..=6).contains(&dy)) || (dy == 0 && (3..=6).contains(&dx));
    let is_rune = outer_ring || inner_diamond || cardinal_ticks;
    if is_rune {
        let hot = inner_diamond || (dx == 0 && dy == 0);
        let rgb = if hot { rune_core } else { rune_glow };
        return Texel::new(rgb, 0.24, 1.0, if hot { 0.98 } else { 0.84 }, 0.30);
    }
    let halo = (dx == 6 && dy <= 6) || (dy == 6 && dx <= 6) || (dx + dy == 4);
    if border {
        return Texel::new(ramp3([36, 40, 48], [52, 56, 66], [68, 72, 82], fbm), 0.74, 0.72, 0.0, 0.82);
    }
    let stone_rgb = ramp3([42, 46, 56], [58, 62, 74], [78, 82, 94], fbm);
    let rgb = if halo {
        lerp_rgb(stone_rgb, rune_glow, 0.22)
    } else {
        stone_rgb
    };
    Texel::new(rgb, 0.76, 0.78 + fbm * 0.18, if halo { 0.16 } else { 0.0 }, 0.62 + fbm * 0.24)
}

/// Genera núcleo de portal arremolinado con energía translúcida HDR.
fn make_portal_core(
    x: u32,
    y: u32,
    salt: u32,
    deep: [u8; 3],
    mid: [u8; 3],
    bright: [u8; 3],
) -> Texel {
    let fx = (x as f32 - 7.5) / 7.5;
    let fy = (y as f32 - 7.5) / 7.5;
    let r = (fx * fx + fy * fy).sqrt();
    let ang = fy.atan2(fx);
    let fbm = tile_fbm(x, y, salt);
    let swirl = ((ang * 3.0 + r * 6.5).sin() * 0.5 + 0.5) * 0.65 + fbm * 0.35;
    let v = (swirl * 0.75 + (1.0 - r.min(1.0)) * 0.25).clamp(0.0, 1.0);
    let rgb = ramp3(deep, mid, bright, v);
    Texel::new(rgb, 0.12, 0.96, 0.72 + v * 0.28, 0.45 + v * 0.45).with_alpha(0.64 + v * 0.22)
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
            // Sharpened silvery-white papery birch bark with crisp horizontal charcoal lenticels & weathered grain (Photos 1, 3, 4!)
            let grain_h = tile_noise(x / 2, y, 8, salt ^ 0x9911);
            let peel = tile_noise(x, y, 4, salt ^ 0x41B2);
            let micro = hash_f(x, y, salt ^ 0xB17C);

            let is_knot = (y == 6 && (x == 10 || x == 11)) || (y == 7 && x == 10);
            let is_lenticel = (y == 1 && (2..=5).contains(&x))
                || (y == 4 && (11..=14).contains(&x))
                || (y == 8 && (1..=3).contains(&x))
                || (y == 10 && (6..=10).contains(&x))
                || (y == 13 && (12..=15).contains(&x))
                || (y == 15 && (3..=5).contains(&x));
            let is_peel_shadow = (y == 2 && (2..=4).contains(&x))
                || (y == 5 && (11..=13).contains(&x))
                || (y == 11 && (7..=9).contains(&x))
                || (y == 7 && (x == 9 || x == 11));

            if is_knot {
                Texel::new(
                    lerp_rgb([28, 28, 32], [50, 48, 48], micro),
                    0.88,
                    0.56,
                    0.0,
                    0.16,
                )
            } else if is_lenticel {
                let edge_fade = if x == 2 || x == 5 || x == 6 || x == 10 || x == 14 {
                    0.45
                } else {
                    0.12
                };
                Texel::new(
                    lerp_rgb([34, 34, 38], [84, 82, 80], (edge_fade + micro * 0.25).clamp(0.0, 1.0)),
                    0.85,
                    0.62,
                    0.0,
                    0.24,
                )
            } else if is_peel_shadow {
                let rgb = lerp_rgb([154, 150, 144], [186, 182, 174], micro * 0.6 + grain_h * 0.4);
                Texel::new(rgb, 0.80, 0.78, 0.0, 0.46)
            } else {
                let v = (grain_h * 0.56 + peel * 0.30 + micro * 0.14).clamp(0.0, 1.0);
                let rgb = ramp3([202, 200, 194], [228, 226, 220], [246, 244, 238], v);
                Texel::new(rgb, 0.74 - v * 0.04, 0.88 + v * 0.12, 0.0, 0.66 + v * 0.28)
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
            // Dappled golden-ochre fallen birch/oak leaf litter over dark rich woodland humus soil (Photos 1 & 3!)
            let leaf_patch = tile_noise(x, y, 4, salt ^ 0xA070);
            let leaf_fine = tile_noise(x, y, 8, salt ^ 0x3C91);
            let fleck = hash_f(x, y, salt ^ 0x7E4F);
            let hue_var = hash_f(x, y, salt ^ 0x1EAF);
            let leaf_cov = leaf_patch * 0.44 + leaf_fine * 0.30 + fleck * 0.26;
            if leaf_cov > 0.41 {
                let t = ((leaf_cov - 0.41) / 0.59).clamp(0.0, 1.0);
                let rgb = if hue_var > 0.76 {
                    // Sunlit bright golden-ochre fallen leaf highlight
                    lerp_rgb([204, 152, 42], [238, 194, 68], t)
                } else if hue_var < 0.22 {
                    // Warm burnished russet-amber leaf
                    lerp_rgb([126, 70, 22], [164, 102, 32], t)
                } else {
                    // Rich honey-ochre woodland leaf carpet
                    ramp3([144, 94, 28], [186, 134, 38], [220, 170, 54], t)
                };
                Texel::new(rgb, 0.82 - t * 0.05, 0.86 + t * 0.14, 0.0, 0.58 + t * 0.34)
            } else {
                // Dark rich woodland earth peeking between fallen golden leaves
                let soil_t = (leaf_cov / 0.41).clamp(0.0, 1.0);
                let rgb = ramp3([36, 24, 16], [56, 38, 24], [78, 54, 32], soil_t * 0.7 + fbm * 0.3);
                Texel::new(rgb, 0.93, 0.64 + soil_t * 0.16, 0.0, 0.18 + soil_t * 0.22)
            }
        }
        tile::GRASS_AUTUMN_SIDE => make_grass_side(
            x,
            y,
            salt,
            [128, 82, 24],
            [180, 128, 36],
            [224, 174, 54],
            [52, 34, 22],
            [78, 54, 34],
            [106, 76, 48],
            0.92,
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
        // --- 83..=95: Tablones, decoración interior, mampostería y metales ---
        tile::OAK_PLANKS => {
            make_planks(x, y, salt, [116, 80, 46], [156, 114, 68], [192, 148, 94], 0.78)
        }
        tile::BIRCH_PLANKS => {
            make_planks(x, y, salt, [168, 148, 104], [204, 186, 138], [232, 216, 172], 0.76)
        }
        tile::REDWOOD_PLANKS => {
            make_planks(x, y, salt, [88, 38, 26], [130, 62, 42], [166, 88, 60], 0.78)
        }
        tile::CHERRY_PLANKS => {
            make_planks(x, y, salt, [152, 92, 98], [198, 134, 142], [232, 176, 182], 0.74)
        }
        tile::BOOKSHELF_SIDE => {
            // Wooden bookcase frame with two shelves of hand-bound leather books
            let is_frame = y == 0 || y == 7 || y == 8 || y == 15 || x == 0 || x == 15;
            if is_frame {
                make_planks(x, y, salt, [102, 70, 40], [142, 102, 60], [176, 134, 84], 0.80)
            } else {
                let shelf = if y < 7 { 0u32 } else { 1u32 };
                let local_y = if y < 7 { y - 1 } else { y - 9 }; // 0..6
                let book_slot = (x + shelf * 3) / 2;
                let h_top = hash_u32(book_slot, shelf, salt ^ 0xB00C) % 2;
                if local_y < h_top {
                    // Dark shadowed gap above shorter books
                    Texel::new([34, 24, 18], 0.92, 0.54, 0.0, 0.14)
                } else {
                    let palette: [[u8; 3]; 6] = [
                        [152, 44, 42],  // Crimson leather
                        [46, 84, 146],  // Cobalt blue
                        [48, 114, 68],  // Forest emerald
                        [178, 130, 48], // Ochre parchment
                        [112, 62, 136], // Royal plum
                        [134, 84, 52],  // Chestnut hide
                    ];
                    let base = palette[(hash_u32(book_slot, shelf + 7, salt) as usize) % palette.len()];
                    let is_spine_edge = (x + shelf * 3).is_multiple_of(2);
                    let is_gold_band = local_y == 2 || local_y == 4;
                    let rgb = if is_gold_band && !is_spine_edge {
                        [216, 182, 98]
                    } else if is_spine_edge {
                        [
                            (base[0] as f32 * 0.72) as u8,
                            (base[1] as f32 * 0.72) as u8,
                            (base[2] as f32 * 0.72) as u8,
                        ]
                    } else {
                        lerp_rgb(base, [235, 225, 205], fbm * 0.14)
                    };
                    Texel::new(
                        rgb,
                        if is_gold_band { 0.42 } else { 0.82 },
                        if is_spine_edge { 0.68 } else { 0.88 },
                        0.0,
                        if is_spine_edge { 0.42 } else { 0.74 },
                    )
                }
            }
        }
        tile::WOOD_CRATE => {
            let border = x <= 1 || x >= 14 || y <= 1 || y >= 14;
            let rivet = (x == 1 || x == 14) && (y == 1 || y == 14);
            let diag = (x as i32 - y as i32).abs() <= 1 && (2..=13).contains(&x);
            if rivet {
                Texel::new([88, 92, 98], 0.34, 0.82, 0.0, 0.92)
            } else if border || diag {
                let rgb = ramp3([94, 64, 36], [134, 96, 56], [166, 124, 76], fbm);
                Texel::new(rgb, 0.82, 0.84, 0.0, 0.84)
            } else {
                let slat_seam = y.is_multiple_of(3);
                if slat_seam {
                    Texel::new([64, 44, 26], 0.92, 0.60, 0.0, 0.22)
                } else {
                    let rgb = ramp3([110, 76, 44], [148, 108, 64], [180, 138, 88], fbm);
                    Texel::new(rgb, 0.84, 0.78 + fbm * 0.16, 0.0, 0.50 + fbm * 0.25)
                }
            }
        }
        tile::COBBLESTONE => {
            // Irregular hand-fitted rounded cobbles with deep dark mortar crevices
            let row = y / 4;
            let shift = (row * 5) % 8;
            let gx = (x + shift) % 5;
            let gy = y % 4;
            let mortar = gx == 0 || gy == 0 || (gx == 4 && gy == 3 && ((x + y) & 1) == 0);
            if mortar {
                Texel::new(lerp_rgb([46, 50, 56], [64, 68, 76], fbm), 0.94, 0.56, 0.0, 0.14)
            } else {
                let stone_id = hash_f((x + shift) / 5, row, salt ^ 0xC0BB);
                let edge_hi = if gy == 1 || gx == 1 { 0.14 } else { -0.06 };
                let v = (0.28 + stone_id * 0.36 + fbm * 0.34 + edge_hi).clamp(0.0, 1.0);
                let rgb = ramp3([78, 82, 90], [114, 118, 126], [156, 160, 166], v);
                Texel::new(rgb, 0.88 - edge_hi * 0.2, 0.76 + v * 0.22, 0.0, 0.45 + v * 0.48)
            }
        }
        tile::STONE_BRICKS => make_bricks(
            x,
            y,
            salt,
            [68, 72, 78],
            [106, 110, 118],
            [138, 142, 148],
            [168, 172, 178],
        ),
        tile::CHISELED_STONE => {
            let dx = (x as i32 - 8).abs();
            let dy = (y as i32 - 8).abs();
            let ring_outer = x == 0 || y == 0 || x == 15 || y == 15;
            let ring_mid = (dx == 5 && dy <= 5) || (dy == 5 && dx <= 5);
            let ring_inner = (dx == 2 && dy <= 2) || (dy == 2 && dx <= 2);
            let groove = ring_outer || ring_mid || ring_inner;
            if groove {
                let rgb = ramp3([72, 76, 82], [92, 96, 102], [112, 116, 120], fbm);
                Texel::new(rgb, 0.88, 0.62, 0.0, 0.20)
            } else {
                let raised = dx <= 1 && dy <= 1;
                let v = (fbm * 0.55 + if raised { 0.40 } else { 0.25 }).clamp(0.0, 1.0);
                let rgb = ramp3([116, 120, 126], [148, 152, 156], [182, 186, 188], v);
                Texel::new(rgb, 0.76, 0.82 + v * 0.16, 0.0, 0.60 + v * 0.35)
            }
        }
        tile::CRACKED_BRICKS => {
            let crack_a = ((x as i32 - y as i32).abs() <= 1
                && (3..=11).contains(&x)
                && hash_f(x, y, salt ^ 0xC4AC) > 0.28)
                || (x == 10 && (9..=14).contains(&y))
                || (y == 6 && (1..=5).contains(&x));
            if crack_a {
                Texel::new([40, 42, 46], 0.96, 0.50, 0.0, 0.08)
            } else {
                make_bricks(
                    x,
                    y,
                    salt ^ 0x331,
                    [58, 62, 68],
                    [92, 96, 102],
                    [120, 124, 130],
                    [146, 150, 154],
                )
            }
        }
        tile::MARBLE => {
            let warp = tile_noise(x, y, 4, salt ^ 0x4A4B) * 2.2;
            let vein_t = ((x as f32 * 0.55 + y as f32 * 0.35 + warp).sin().abs()).powf(0.35);
            let is_vein = vein_t < 0.42;
            if is_vein {
                let t = (vein_t / 0.42).clamp(0.0, 1.0);
                let rgb = lerp_rgb([162, 160, 154], [218, 214, 206], t);
                Texel::new(rgb, 0.42, 0.86 + t * 0.10, 0.0, 0.44 + t * 0.25)
            } else {
                let rgb = ramp3([216, 214, 206], [234, 232, 224], [248, 246, 240], fbm);
                Texel::new(rgb, 0.32 + fbm * 0.08, 0.92 + fbm * 0.08, 0.0, 0.62 + fbm * 0.26)
            }
        }
        tile::COPPER_BLOCK => {
            let border = x == 0 || y == 0 || x == 15 || y == 15;
            let rivet = (x == 2 || x == 13) && (y == 2 || y == 13);
            let patina = tile_noise(x, y, 4, salt ^ 0xC099) > 0.76 && (x <= 3 || y <= 3);
            let brush = tile_noise(x, y / 2, 8, salt ^ 0x5512);
            if patina {
                let rgb = ramp3([74, 136, 120], [102, 168, 148], [134, 192, 174], fbm);
                Texel::new(rgb, 0.66, 0.84, 0.0, 0.52)
            } else if border {
                Texel::new(lerp_rgb([116, 62, 40], [154, 86, 56], fbm), 0.38, 0.72, 0.0, 0.34)
            } else if rivet {
                Texel::new([228, 148, 108], 0.24, 0.96, 0.0, 0.94)
            } else {
                let v = (brush * 0.62 + fbm * 0.38).clamp(0.0, 1.0);
                let rgb = ramp3([152, 82, 54], [194, 114, 76], [232, 152, 106], v);
                Texel::new(rgb, 0.28 + (1.0 - v) * 0.10, 0.86 + v * 0.14, 0.0, 0.56 + v * 0.34)
            }
        }
        tile::GOLD_BLOCK => {
            let border = x == 0 || y == 0 || x == 15 || y == 15;
            let bevel_hi = (x == 1 && (1..=14).contains(&y)) || (y == 1 && (1..=14).contains(&x));
            let bevel_lo = (x == 14 && (1..=14).contains(&y)) || (y == 14 && (1..=14).contains(&x));
            let sheen = ((x as f32 + y as f32) * 0.38 + tile_noise(x, y, 4, salt) * 1.4).sin() * 0.5 + 0.5;
            if border {
                Texel::new([164, 114, 24], 0.32, 0.74, 0.0, 0.36)
            } else if bevel_hi {
                Texel::new([255, 238, 142], 0.16, 1.0, 0.0, 0.94)
            } else if bevel_lo {
                Texel::new([192, 138, 32], 0.28, 0.80, 0.0, 0.48)
            } else {
                let v = (sheen * 0.60 + fbm * 0.40).clamp(0.0, 1.0);
                let rgb = ramp3([202, 148, 34], [242, 194, 62], [255, 232, 118], v);
                Texel::new(rgb, 0.20 + (1.0 - v) * 0.10, 0.90 + v * 0.10, 0.0, 0.62 + v * 0.30)
            }
        }

        // --- 96..=106: Vidrios translúcidos, iluminación cálida y runas ---
        tile::GLASS => make_glass(
            x,
            y,
            salt,
            [148, 178, 192],
            [218, 238, 246],
            [184, 220, 234],
            [244, 252, 255],
            0.11,
            false,
        ),
        tile::STAINED_GLASS_CYAN => make_glass(
            x,
            y,
            salt,
            [32, 58, 72],
            [74, 142, 162],
            [62, 196, 218],
            [176, 244, 252],
            0.44,
            true,
        ),
        tile::STAINED_GLASS_AMBER => make_glass(
            x,
            y,
            salt,
            [78, 52, 24],
            [168, 114, 42],
            [236, 168, 52],
            [255, 230, 146],
            0.44,
            true,
        ),
        tile::STAINED_GLASS_VIOLET => make_glass(
            x,
            y,
            salt,
            [52, 32, 74],
            [116, 68, 164],
            [164, 92, 224],
            [226, 178, 255],
            0.44,
            true,
        ),
        tile::TORCH_EMISSIVE => {
            // Carved stone/wood torch sconce with radiant incandescent amber-white flame top
            let dx = (x as i32 - 8).abs();
            let in_flame = y <= 7 && dx <= (3 - (y as i32 - 4).abs().min(2));
            let in_collar = y == 8 && dx <= 3;
            let in_shaft = y >= 9 && dx <= 2;
            if in_flame {
                let hot = (3..=6).contains(&y) && dx <= 1;
                let rgb = if hot {
                    [255, 246, 192]
                } else {
                    ramp3([236, 114, 24], [255, 178, 48], [255, 228, 120], fbm)
                };
                Texel::new(rgb, 0.24, 1.0, if hot { 0.98 } else { 0.86 }, 0.92)
            } else if in_collar {
                Texel::new([56, 58, 64], 0.42, 0.78, 0.0, 0.84)
            } else if in_shaft {
                let rgb = ramp3([84, 54, 34], [116, 78, 48], [142, 98, 62], fbm);
                Texel::new(rgb, 0.82, 0.80, 0.0, 0.70)
            } else {
                // Dark soot-warmed hearth backdrop so full-cube torches still look sculptural
                let glow_falloff = (1.0 - ((dx as f32) / 9.0 + (y as f32) / 18.0)).clamp(0.0, 1.0);
                let rgb = lerp_rgb([46, 36, 30], [122, 68, 30], glow_falloff * 0.65);
                Texel::new(rgb, 0.80, 0.72, glow_falloff * 0.32, 0.32)
            }
        }
        tile::BRAZIER_TOP => {
            let rim = x <= 1 || x >= 14 || y <= 1 || y >= 14;
            if rim {
                Texel::new(lerp_rgb([36, 38, 44], [64, 68, 76], fbm), 0.40, 0.76, 0.0, 0.88)
            } else {
                let dx = (x as f32 - 7.5) / 6.0;
                let dy = (y as f32 - 7.5) / 6.0;
                let r = (dx * dx + dy * dy).sqrt();
                let heat = (1.0 - r * 0.55 + (fbm - 0.5) * 0.45).clamp(0.0, 1.0);
                let rgb = ramp3([178, 36, 12], [248, 114, 20], [255, 224, 102], heat);
                Texel::new(rgb, 0.36, 0.98, 0.65 + heat * 0.35, 0.38 + heat * 0.44)
            }
        }
        tile::BRAZIER_SIDE => {
            let rim_top = y <= 2 || y >= 14;
            let bar = x <= 1 || x >= 14 || x == 5 || x == 10;
            if rim_top || bar {
                let rgb = ramp3([34, 36, 42], [54, 58, 66], [76, 80, 90], fbm);
                Texel::new(rgb, 0.42, 0.76, 0.0, 0.86)
            } else {
                // Glowing coals visible through iron lattice vents
                let heat = (1.0 - (y as f32 / 15.0) * 0.45 + (fbm - 0.5) * 0.35).clamp(0.0, 1.0);
                let rgb = ramp3([186, 44, 14], [248, 120, 24], [255, 212, 86], heat);
                Texel::new(rgb, 0.42, 0.96, 0.58 + heat * 0.36, 0.30)
            }
        }
        tile::CAMPFIRE_TOP => {
            let dx = (x as f32 - 7.5) / 7.5;
            let dy = (y as f32 - 7.5) / 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            let on_log = (x as i32 - y as i32).abs() <= 1 || (x as i32 + y as i32 - 15).abs() <= 1;
            if r < 0.46 {
                let heat = (1.0 - r * 1.4 + fbm * 0.35).clamp(0.0, 1.0);
                let rgb = ramp3([214, 62, 16], [252, 142, 28], [255, 232, 118], heat);
                Texel::new(rgb, 0.40, 0.98, 0.76 + heat * 0.24, 0.60)
            } else if on_log {
                let rgb = ramp3([44, 30, 22], [72, 48, 34], [98, 66, 44], fbm);
                Texel::new(rgb, 0.86, 0.72, 0.0, 0.80)
            } else {
                let ember = fbm > 0.56;
                if ember {
                    Texel::new([236, 92, 20], 0.62, 0.92, 0.74, 0.32)
                } else {
                    Texel::new(ramp3([36, 30, 28], [56, 46, 42], [78, 62, 54], fbm), 0.92, 0.66, 0.0, 0.24)
                }
            }
        }
        tile::CAMPFIRE_SIDE => {
            let log_band = !y.is_multiple_of(5);
            let end_grain = (x <= 2 || x >= 13) && (y / 5).is_multiple_of(2);
            if !log_band && (3..=12).contains(&x) {
                // Glowing red-orange hearth embers peeking between stacked logs
                let rgb = lerp_rgb([214, 64, 16], [255, 168, 42], fbm);
                Texel::new(rgb, 0.54, 0.96, 0.72 + fbm * 0.22, 0.22)
            } else if end_grain {
                Texel::new(ramp3([110, 78, 48], [148, 108, 68], [176, 134, 88], fbm), 0.82, 0.84, 0.0, 0.78)
            } else {
                make_bark_vertical(y, x, salt, [50, 34, 24], [80, 54, 38], [108, 76, 52], 0.86)
            }
        }
        tile::GLOW_RUNE_GOLD => {
            make_glow_rune(x, y, salt, [255, 244, 174], [244, 188, 56])
        }
        tile::GLOW_RUNE_CYAN => {
            make_glow_rune(x, y, salt, [196, 252, 255], [56, 220, 242])
        }

        // --- 107..=121: Set dimensional Aetherium, Umbra y Portales ---
        tile::AETHER_STONE => {
            let strata = ((y as f32 * 0.75 + tile_noise(x, y, 4, salt) * 1.5).sin() * 0.5 + 0.5) * 0.35;
            let v = (0.34 + fbm * 0.42 + strata).clamp(0.0, 1.0);
            let rgb = ramp3([158, 176, 198], [196, 210, 228], [228, 236, 246], v);
            Texel::new(rgb, 0.70, 0.84 + v * 0.16, 0.0, 0.36 + v * 0.54)
        }
        tile::AETHER_GRASS_TOP => {
            let dew = hash_u32(x, y, salt ^ 0xAE74).is_multiple_of(19);
            if dew {
                Texel::new([192, 248, 242], 0.48, 0.98, 0.0, 0.90)
            } else {
                make_grass_top(x, y, salt, [56, 152, 148], [94, 196, 188], [148, 232, 222])
            }
        }
        tile::AETHER_GRASS_SIDE => make_grass_side(
            x,
            y,
            salt,
            [56, 152, 148],
            [94, 196, 188],
            [144, 228, 218],
            [154, 172, 196],
            [192, 206, 224],
            [222, 232, 244],
            0.74,
        ),
        tile::AETHER_LOG_SIDE => {
            make_bark_vertical(x, y, salt, [168, 158, 138], [212, 202, 182], [242, 234, 216], 0.72)
        }
        tile::AETHER_LOG_TOP => {
            make_wood_top(x, y, salt, [196, 188, 170], [186, 168, 128], [234, 220, 184])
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
        tile::CLOUD_SOLID => {
            let puff = tile_noise(x, y, 4, salt ^ 0xC10D);
            let v = (puff * 0.65 + fbm * 0.35).clamp(0.0, 1.0);
            let rgb = ramp3([206, 220, 238], [236, 242, 250], [252, 254, 255], v);
            Texel::new(rgb, 0.92, 0.88 + v * 0.12, 0.0, 0.44 + v * 0.46)
        }
        tile::GOLD_TEMPLE_BRICK => {
            let row = y / 4;
            let offset = (row & 1) * 4;
            let lx = (x + offset) % 8;
            let ly = y % 4;
            if ly == 0 || lx == 0 {
                Texel::new([148, 114, 46], 0.46, 0.68, 0.0, 0.20)
            } else {
                let trim = ly == 1 || lx == 1;
                let v = (0.35 + fbm * 0.45 + if trim { 0.20 } else { 0.0 }).clamp(0.0, 1.0);
                let rgb = ramp3([188, 148, 66], [224, 188, 102], [250, 226, 154], v);
                Texel::new(rgb, 0.32, 0.86 + v * 0.14, 0.0, 0.58 + v * 0.36)
            }
        }
        tile::UMBRA_BASALT => {
            let ridge = tile_noise(x, y / 2, 8, salt ^ 0x04B4);
            let glint = hash_u32(x, y, salt ^ 0x99A1).is_multiple_of(19);
            if glint {
                Texel::new([82, 54, 112], 0.36, 0.88, 0.0, 0.80)
            } else {
                let v = (ridge * 0.52 + fbm * 0.48).clamp(0.0, 1.0);
                let rgb = ramp3([22, 18, 30], [38, 32, 50], [58, 48, 74], v);
                Texel::new(rgb, 0.78, 0.72 + v * 0.24, 0.0, 0.24 + v * 0.64)
            }
        }
        tile::UMBRA_MOSS => {
            let vein = tile_noise(x, y, 4, salt ^ 0x0405);
            let fine = tile_noise(x, y, 8, salt ^ 0x17B2);
            let moss_mask = vein * 0.68 + fine * 0.32;
            if moss_mask > 0.52 {
                let t = ((moss_mask - 0.52) / 0.48).clamp(0.0, 1.0);
                let rgb = ramp3([20, 88, 84], [40, 148, 136], [96, 224, 198], t);
                Texel::new(rgb, 0.72, 0.86 + t * 0.14, 0.24 + t * 0.36, 0.60 + t * 0.32)
            } else {
                let rgb = ramp3([24, 20, 34], [38, 34, 52], [54, 48, 70], fbm);
                Texel::new(rgb, 0.84, 0.70 + fbm * 0.20, 0.0, 0.28 + fbm * 0.36)
            }
        }
        tile::UMBRA_CRYSTAL => {
            let facet = tile_noise(x, y, 4, salt ^ 0x0C45);
            let edge = ((x as i32 - y as i32).rem_euclid(6) == 0)
                || ((x as i32 + y as i32).rem_euclid(8) == 0);
            if edge {
                Texel::new([244, 152, 255], 0.12, 1.0, 0.96, 0.96)
            } else {
                let v = (facet * 0.65 + fbm * 0.35).clamp(0.0, 1.0);
                let rgb = ramp3([94, 24, 144], [164, 52, 218], [220, 108, 250], v);
                Texel::new(rgb, 0.16, 0.86 + v * 0.14, 0.56 + v * 0.38, 0.50 + v * 0.44)
            }
        }
        tile::PORTAL_AETHER_FRAME => {
            let outer = x == 0 || y == 0 || x == 15 || y == 15;
            let keystone = (x as i32 - 8).abs() <= 2 && (y as i32 - 8).abs() <= 2;
            if keystone {
                let core = (x == 7 || x == 8) && (y == 7 || y == 8);
                let rgb = if core { [196, 250, 255] } else { [82, 204, 224] };
                Texel::new(rgb, 0.22, 1.0, if core { 0.82 } else { 0.44 }, 0.86)
            } else if outer {
                Texel::new([176, 144, 68], 0.36, 0.78, 0.0, 0.40)
            } else {
                let v = fbm;
                let rgb = ramp3([186, 174, 134], [224, 208, 158], [248, 236, 192], v);
                Texel::new(rgb, 0.36, 0.86 + v * 0.14, 0.0, 0.56 + v * 0.34)
            }
        }
        tile::PORTAL_AETHER_CORE => {
            make_portal_core(x, y, salt, [46, 148, 214], [116, 222, 246], [224, 250, 255])
        }
        tile::PORTAL_UMBRA_FRAME => {
            let outer = x == 0 || y == 0 || x == 15 || y == 15;
            let rune = ((x == 3 || x == 12) && (3..=12).contains(&y))
                || ((y == 3 || y == 12) && (3..=12).contains(&x));
            if rune {
                Texel::new(lerp_rgb([168, 48, 224], [234, 114, 255], fbm), 0.24, 1.0, 0.68, 0.40)
            } else if outer {
                Texel::new([20, 14, 30], 0.42, 0.68, 0.0, 0.36)
            } else {
                let rgb = ramp3([28, 18, 44], [46, 30, 68], [70, 48, 98], fbm);
                Texel::new(rgb, 0.32, 0.80 + fbm * 0.16, 0.0, 0.56 + fbm * 0.36)
            }
        }
        tile::PORTAL_UMBRA_CORE => {
            make_portal_core(x, y, salt, [74, 18, 126], [154, 46, 224], [238, 128, 255])
        }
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

/// Genera la cadena completa de 5 niveles de mipmaps (`16 → 8 → 4 → 2 → 1`) para un buffer RGBA8
/// base `16×16` en espacio de luz lineal (respetando cobertura alpha-cutout si aplica).
pub fn build_albedo_mip_chain(albedo_0: Vec<u8>, preserve_cutout: bool) -> Vec<Vec<u8>> {
    debug_assert_eq!(albedo_0.len(), (TILE_SIZE * TILE_SIZE * 4) as usize);
    let mut albedo_mips = Vec::with_capacity(MIP_LEVELS as usize);
    albedo_mips.push(albedo_0);
    let mut size = TILE_SIZE;
    for _ in 1..MIP_LEVELS {
        let next_a =
            downsample_srgb_mip_inner(albedo_mips.last().unwrap(), size, preserve_cutout);
        albedo_mips.push(next_a);
        size = (size / 2).max(1);
    }
    albedo_mips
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

    let albedo_mips = build_albedo_mip_chain(albedo_0, is_alpha_cutout_layer(layer));
    let mut pbr_mips = Vec::with_capacity(MIP_LEVELS as usize);
    pbr_mips.push(pbr_0);
    let mut size = TILE_SIZE;
    for _ in 1..MIP_LEVELS {
        let next_p = downsample_pbr_mip(pbr_mips.last().unwrap(), size);
        pbr_mips.push(next_p);
        size = (size / 2).max(1);
    }

    (albedo_mips, pbr_mips)
}

/// Genera el atlas completo CPU de 122 capas `16×16` con 5 niveles de mipmap cada una.
pub fn generate_full_atlas() -> TextureAtlasData {
    let layers = tile::LAYER_COUNT as usize;
    let mut albedo_mips = Vec::with_capacity(layers);
    let mut pbr_mips = Vec::with_capacity(layers);
    for layer in 0..tile::LAYER_COUNT {
        let (a, p) = generate_layer_mips(layer);
        albedo_mips.push(a);
        pbr_mips.push(p);
    }
    TextureAtlasData {
        albedo_mips,
        pbr_mips,
    }
}

/// Validates that `relative_file` resolves to a regular file strictly contained within the
/// canonicalized `override_dir` (blocks `..`, absolute paths, Windows prefixes, and escaping symlinks).
pub fn validate_override_path(override_dir: &Path, relative_file: &Path) -> Option<PathBuf> {
    if !override_dir.is_dir() {
        return None;
    }
    if relative_file.is_absolute() {
        return None;
    }
    for comp in relative_file.components() {
        match comp {
            std::path::Component::Normal(_) => {}
            _ => return None,
        }
    }
    let canon_root = std::fs::canonicalize(override_dir).ok()?;
    let candidate = override_dir.join(relative_file);
    let canon_file = std::fs::canonicalize(&candidate).ok()?;
    if !canon_file.starts_with(&canon_root) || !canon_file.is_file() {
        return None;
    }
    Some(canon_file)
}

fn is_safe_tile_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= 64
        && slug
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Decodes a bounded external PNG file (<= 256 KB, <= 256×256) and resamples it cleanly in linear
/// light to `16×16` RGBA8.
fn decode_and_scale_override_png(path: &Path) -> Option<Vec<u8>> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() == 0 || meta.len() > MAX_OVERRIDE_FILE_BYTES {
        return None;
    }

    let file = File::open(path).ok()?;
    let mut raw = Vec::with_capacity(meta.len().min(MAX_OVERRIDE_FILE_BYTES) as usize);
    let mut limited = file.take(MAX_OVERRIDE_FILE_BYTES + 1);
    limited.read_to_end(&mut raw).ok()?;
    if raw.len() as u64 > MAX_OVERRIDE_FILE_BYTES {
        return None;
    }

    let limits = png::Limits {
        bytes: 2 * 1024 * 1024,
    };
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(&raw), limits);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let info = reader.info();
    if info.width == 0
        || info.height == 0
        || info.width > MAX_OVERRIDE_DIM
        || info.height > MAX_OVERRIDE_DIM
    {
        return None;
    }
    let src_w = info.width;
    let src_h = info.height;
    let buf_len = reader.output_buffer_size();
    let max_decoded_bytes = (MAX_OVERRIDE_DIM as usize) * (MAX_OVERRIDE_DIM as usize) * 4;
    if buf_len == 0 || buf_len > max_decoded_bytes {
        return None;
    }

    let mut decoded = vec![0u8; buf_len];
    let frame_info = reader.next_frame(&mut decoded).ok()?;
    let slice = &decoded[..frame_info.buffer_size()];
    let rgba_src = convert_png_bytes_to_rgba8(slice, frame_info.color_type, src_w, src_h)?;

    if src_w == TILE_SIZE && src_h == TILE_SIZE {
        return Some(rgba_src);
    }
    Some(scale_rgba8_to_16x16(&rgba_src, src_w, src_h))
}

fn convert_png_bytes_to_rgba8(
    bytes: &[u8],
    color_type: png::ColorType,
    w: u32,
    h: u32,
) -> Option<Vec<u8>> {
    let px_count = (w as usize).checked_mul(h as usize)?;
    match color_type {
        png::ColorType::Rgba => {
            if bytes.len() != px_count * 4 {
                return None;
            }
            Some(bytes.to_vec())
        }
        png::ColorType::Rgb => {
            if bytes.len() != px_count * 3 {
                return None;
            }
            let mut out = Vec::with_capacity(px_count * 4);
            for chunk in bytes.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            Some(out)
        }
        png::ColorType::GrayscaleAlpha => {
            if bytes.len() != px_count * 2 {
                return None;
            }
            let mut out = Vec::with_capacity(px_count * 4);
            for chunk in bytes.as_chunks::<2>().0 {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            Some(out)
        }
        png::ColorType::Grayscale => {
            if bytes.len() != px_count {
                return None;
            }
            let mut out = Vec::with_capacity(px_count * 4);
            for &g in bytes {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            Some(out)
        }
        png::ColorType::Indexed => None,
    }
}

fn scale_rgba8_to_16x16(src: &[u8], src_w: u32, src_h: u32) -> Vec<u8> {
    let mut dst = vec![0u8; (TILE_SIZE * TILE_SIZE * 4) as usize];
    for dy in 0..TILE_SIZE {
        let y0 = ((dy as f32 / TILE_SIZE as f32) * src_h as f32).floor() as u32;
        let y1 = ((((dy + 1) as f32) / TILE_SIZE as f32) * src_h as f32)
            .ceil()
            .max(y0 as f32 + 1.0) as u32;
        let y1 = y1.min(src_h);
        for dx in 0..TILE_SIZE {
            let x0 = ((dx as f32 / TILE_SIZE as f32) * src_w as f32).floor() as u32;
            let x1 = ((((dx + 1) as f32) / TILE_SIZE as f32) * src_w as f32)
                .ceil()
                .max(x0 as f32 + 1.0) as u32;
            let x1 = x1.min(src_w);

            let mut lr_w = 0.0_f32;
            let mut lg_w = 0.0_f32;
            let mut lb_w = 0.0_f32;
            let mut lr_raw = 0.0_f32;
            let mut lg_raw = 0.0_f32;
            let mut lb_raw = 0.0_f32;
            let mut a_sum = 0.0_f32;
            let mut count = 0.0_f32;

            for sy in y0..y1 {
                for sx in x0..x1 {
                    let idx = ((sy * src_w + sx) * 4) as usize;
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
                    count += 1.0;
                }
            }

            let count = count.max(1.0);
            let (lr, lg, lb) = if a_sum > 0.001 {
                (lr_w / a_sum, lg_w / a_sum, lb_w / a_sum)
            } else {
                (lr_raw / count, lg_raw / count, lb_raw / count)
            };
            let out_a = (a_sum / count).clamp(0.0, 1.0);
            let out = ((dy * TILE_SIZE + dx) * 4) as usize;
            dst[out] = (linear_to_srgb(lr) * 255.0).round() as u8;
            dst[out + 1] = (linear_to_srgb(lg) * 255.0).round() as u8;
            dst[out + 2] = (linear_to_srgb(lb) * 255.0).round() as u8;
            dst[out + 3] = (out_a * 255.0).round() as u8;
        }
    }
    dst
}

/// Scans `<override_dir>/<tile_slug>.png`, validates strict canonical path containment inside
/// `override_dir` (zero path traversal!), rejects files > 256 KB or dimensions > 256×256,
/// scales/copies cleanly into `16×16` RGBA8, and regenerates the 5-level linear mipmap chain
/// for every overridden layer. Returns the number of layers successfully overridden.
pub fn load_texture_overrides(atlas: &mut TextureAtlasData, override_dir: &Path) -> usize {
    if !override_dir.is_dir() {
        return 0;
    }
    let layer_limit = atlas.albedo_mips.len().min(tile::LAYER_COUNT as usize);
    let mut overridden = 0usize;

    for (layer, layer_mips) in atlas.albedo_mips.iter_mut().enumerate().take(layer_limit) {
        let slug = tile::tile_slug(layer as u16);
        if !is_safe_tile_slug(slug) {
            continue;
        }
        let rel = PathBuf::from(format!("{slug}.png"));
        let Some(safe_path) = validate_override_path(override_dir, &rel) else {
            continue;
        };
        let Some(rgba16) = decode_and_scale_override_png(&safe_path) else {
            tracing::warn!(
                "Skipping invalid or oversized texture override: {}",
                safe_path.display()
            );
            continue;
        };
        *layer_mips = build_albedo_mip_chain(rgba16, is_alpha_cutout_layer(layer as u32));
        overridden += 1;
    }
    overridden
}

/// Uploads the 5-level mipmap chain of a single albedo layer into a GPU `Texture2DArray`.
pub fn upload_albedo_layer_mips(
    queue: &wgpu::Queue,
    albedo_texture: &wgpu::Texture,
    layer: u32,
    albedo_mips: &[Vec<u8>],
) {
    for (mip_idx, mip_data) in albedo_mips.iter().enumerate().take(MIP_LEVELS as usize) {
        let mip = mip_idx as u32;
        let dim = (TILE_SIZE >> mip).max(1);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: albedo_texture,
                mip_level: mip,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            mip_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(dim * 4),
                rows_per_image: Some(dim),
            },
            wgpu::Extent3d {
                width: dim,
                height: dim,
                depth_or_array_layers: 1,
            },
        );
    }
}

/// Applies safe external texture overrides from `override_dir` directly onto a live GPU
/// [`VoxelTextureBundle`], uploading only the overridden layers' regenerated 5-level mip chains.
pub fn apply_texture_overrides_to_gpu(
    queue: &wgpu::Queue,
    bundle: &VoxelTextureBundle,
    override_dir: &Path,
) -> usize {
    if !override_dir.is_dir() {
        return 0;
    }
    let mut overridden = 0usize;
    for layer in 0..tile::LAYER_COUNT {
        let slug = tile::tile_slug(layer as u16);
        if !is_safe_tile_slug(slug) {
            continue;
        }
        let rel = PathBuf::from(format!("{slug}.png"));
        let Some(safe_path) = validate_override_path(override_dir, &rel) else {
            continue;
        };
        let Some(rgba16) = decode_and_scale_override_png(&safe_path) else {
            tracing::warn!(
                "Skipping invalid or oversized texture override: {}",
                safe_path.display()
            );
            continue;
        };
        let mips = build_albedo_mip_chain(rgba16, is_alpha_cutout_layer(layer));
        upload_albedo_layer_mips(queue, &bundle.albedo_texture, layer, &mips);
        overridden += 1;
    }
    overridden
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
    fn all_122_layers_generate_complete_5_level_albedo_and_pbr_mips() {
        assert_eq!(tile::LAYER_COUNT, 122);
        let atlas = generate_full_atlas();
        assert_eq!(atlas.layer_count(), 122);
        let expected_sizes = [16u32, 8, 4, 2, 1];
        for layer in 0..tile::LAYER_COUNT {
            let albedo_mips = &atlas.albedo_mips[layer as usize];
            let pbr_mips = &atlas.pbr_mips[layer as usize];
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

        // Verify translucent glass & portal layers carry non-opaque interior alpha
        for layer in [
            tile::GLASS,
            tile::STAINED_GLASS_CYAN,
            tile::STAINED_GLASS_AMBER,
            tile::STAINED_GLASS_VIOLET,
            tile::PORTAL_AETHER_CORE,
            tile::PORTAL_UMBRA_CORE,
        ] {
            let min_alpha = atlas.albedo_mips[layer as usize][0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[3])
                .min()
                .unwrap_or(255);
            assert!(
                min_alpha < 210,
                "translucent layer {layer} must have translucent interior alpha, min={min_alpha}"
            );
        }

        // Verify new v4 emissive layers have strong emissive masks
        for layer in [
            tile::TORCH_EMISSIVE,
            tile::BRAZIER_TOP,
            tile::BRAZIER_SIDE,
            tile::CAMPFIRE_TOP,
            tile::CAMPFIRE_SIDE,
            tile::GLOW_RUNE_GOLD,
            tile::GLOW_RUNE_CYAN,
            tile::UMBRA_CRYSTAL,
            tile::PORTAL_AETHER_CORE,
            tile::PORTAL_UMBRA_CORE,
        ] {
            let max_em = atlas.pbr_mips[layer as usize][0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[2])
                .max()
                .unwrap_or(0);
            assert!(
                max_em >= 180,
                "v4 emissive layer {layer} should emit light, max_em={max_em}"
            );
        }

        // Verify Umbra moss has subtle bioluminescent emissive veins
        let moss_em = atlas.pbr_mips[tile::UMBRA_MOSS as usize][0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[2])
            .max()
            .unwrap_or(0);
        assert!(moss_em >= 60, "umbra_moss should have bioluminescent veins, got {moss_em}");
    }

    #[test]
    fn external_texture_override_loads_valid_png_and_blocks_traversal_and_oversize() {
        let base = std::env::temp_dir().join(format!(
            "vox_tex_override_sec_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let override_dir = base.join("pack_textures");
        std::fs::create_dir_all(&override_dir).expect("create override dir");

        // Place a secret PNG outside override_dir to verify path traversal is strictly blocked
        let secret_png = base.join("stone.png");
        let solid_red_16 = [255u8, 0, 0, 255].repeat(16 * 16);
        crate::write_rgba8_png(&secret_png, 16, 16, &solid_red_16).expect("write outside png");

        assert!(
            validate_override_path(&override_dir, Path::new("../stone.png")).is_none(),
            "parent traversal must be rejected"
        );
        assert!(
            validate_override_path(&override_dir, Path::new("..\\stone.png")).is_none(),
            "backslash traversal must be rejected"
        );
        assert!(
            validate_override_path(&override_dir, &secret_png).is_none(),
            "absolute path must be rejected"
        );

        // 1. Valid 16×16 override for stone.png (solid vivid green)
        let solid_green_16 = [16u8, 240, 32, 255].repeat(16 * 16);
        crate::write_rgba8_png(override_dir.join("stone.png"), 16, 16, &solid_green_16)
            .expect("write stone override");

        // 2. Valid 32×32 override for oak_planks.png (scaled cleanly down to 16×16!)
        let solid_blue_32 = [20u8, 40, 250, 255].repeat(32 * 32);
        crate::write_rgba8_png(override_dir.join("oak_planks.png"), 32, 32, &solid_blue_32)
            .expect("write oak_planks 32x32 override");

        // 3. Oversized dimensions (> 256×256) for dirt.png -> must be rejected
        let huge_300 = [200u8, 100, 50, 255].repeat(300 * 300);
        crate::write_rgba8_png(override_dir.join("dirt.png"), 300, 300, &huge_300)
            .expect("write huge 300x300 png");

        // 4. Oversized file (> 256 KB) for sand.png -> must be rejected
        let oversized_bytes = vec![0xABu8; (MAX_OVERRIDE_FILE_BYTES as usize) + 1024];
        std::fs::write(override_dir.join("sand.png"), oversized_bytes)
            .expect("write >256KB file");

        // 5. Corrupt PNG for granite.png -> must be rejected safely
        std::fs::write(override_dir.join("granite.png"), b"not a real png").expect("write corrupt");

        let mut atlas = generate_full_atlas();
        let orig_dirt = atlas.albedo_mips[tile::DIRT as usize][0].clone();
        let orig_sand = atlas.albedo_mips[tile::SAND as usize][0].clone();
        let orig_granite = atlas.albedo_mips[tile::GRANITE as usize][0].clone();

        let applied = load_texture_overrides(&mut atlas, &override_dir);
        assert_eq!(applied, 2, "only stone.png and oak_planks.png should apply");

        // Verify stone.png replaced mip 0 and regenerated mip 4 (1×1)
        assert_eq!(&atlas.albedo_mips[tile::STONE as usize][0][0..4], &[16, 240, 32, 255]);
        assert_eq!(&atlas.albedo_mips[tile::STONE as usize][4][0..4], &[16, 240, 32, 255]);

        // Verify 32×32 oak_planks.png downscaled cleanly into 16×16 and mip 4
        assert_eq!(
            atlas.albedo_mips[tile::OAK_PLANKS as usize][0].len(),
            (TILE_SIZE * TILE_SIZE * 4) as usize
        );
        assert_eq!(
            &atlas.albedo_mips[tile::OAK_PLANKS as usize][0][0..4],
            &[20, 40, 250, 255]
        );

        // Verify rejected overrides left original procedural textures untouched
        assert_eq!(atlas.albedo_mips[tile::DIRT as usize][0], orig_dirt);
        assert_eq!(atlas.albedo_mips[tile::SAND as usize][0], orig_sand);
        assert_eq!(atlas.albedo_mips[tile::GRANITE as usize][0], orig_granite);

        let _ = std::fs::remove_dir_all(&base);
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

    #[test]
    fn v5_painterly_flora_and_bark_palettes_match_reference_targets() {
        // 1. WILDFLOWER_BLUE: drooping cobalt-blue bellflowers on emerald stems
        let (blue_mips, _) = generate_layer_mips(tile::WILDFLOWER_BLUE as u32);
        let blue_px = blue_mips[0].as_chunks::<4>().0;
        let cobalt_bells = blue_px
            .iter()
            .filter(|px| px[3] == 255 && px[2] > 180 && px[2] > px[0].saturating_add(50))
            .count();
        let emerald_stems = blue_px
            .iter()
            .filter(|px| px[3] == 255 && px[1] > px[0].saturating_add(20) && px[1] > px[2])
            .count();
        assert!(
            cobalt_bells >= 20 && emerald_stems >= 30,
            "wildflower_blue should have rich cobalt bells ({cobalt_bells}) and emerald stems ({emerald_stems})"
        );

        // 2. FERN: lush bright emerald-lime arching fronds
        let (fern_mips, _) = generate_layer_mips(tile::FERN as u32);
        let fern_px = fern_mips[0].as_chunks::<4>().0;
        let bright_lime = fern_px
            .iter()
            .filter(|px| px[3] == 255 && px[1] >= 150 && px[0] >= 70 && px[1] > px[2].saturating_add(60))
            .count();
        assert!(
            bright_lime >= 28,
            "fern should have bright chartreuse-lime frond tips, got {bright_lime}"
        );

        // 3. GRASS_AUTUMN_TOP: dappled golden-ochre fallen leaf litter over dark woodland soil
        let (autumn_mips, _) = generate_layer_mips(tile::GRASS_AUTUMN_TOP as u32);
        let autumn_px = autumn_mips[0].as_chunks::<4>().0;
        let golden_leaves = autumn_px
            .iter()
            .filter(|px| px[3] == 255 && px[0] >= 150 && px[1] >= 100 && px[2] <= 80)
            .count();
        let dark_soil = autumn_px
            .iter()
            .filter(|px| px[3] == 255 && px[0] <= 85 && px[1] <= 60 && px[2] <= 40)
            .count();
        assert!(
            golden_leaves >= 50 && dark_soil >= 30,
            "grass_autumn_top should mix golden-ochre leaves ({golden_leaves}) over dark soil ({dark_soil})"
        );

        // 4. BIRCH_SIDE: crisp pearl-white bark with dark charcoal horizontal lenticels
        let (birch_mips, _) = generate_layer_mips(tile::BIRCH_SIDE as u32);
        let birch_px = birch_mips[0].as_chunks::<4>().0;
        let bright_white = birch_px
            .iter()
            .filter(|px| px[3] == 255 && px[0] >= 210 && px[1] >= 208 && px[2] >= 200)
            .count();
        let dark_lenticels = birch_px
            .iter()
            .filter(|px| px[3] == 255 && px[0] <= 95 && px[1] <= 95 && px[2] <= 95)
            .count();
        assert!(
            bright_white >= 160 && (16..=45).contains(&dark_lenticels),
            "birch_side should have crisp white bark ({bright_white}) and subtle dark lenticels ({dark_lenticels})"
        );
    }
}
