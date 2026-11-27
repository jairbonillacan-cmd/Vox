//! Sistema procedural de arte pixel-art e iconos 3D isométricos en Pure Rust (`TextureOptions::NEAREST`):
//! - Iconos 3D isométricos (`32×32` RGBA) para los 105 bloques colocables (`VoxelId::ALL_PLACEABLE`)
//! - Franja colgante repetible de pasto esmeralda, raíces y flores silvestres (`64×20`)
//! - Emblema heroico 3D de bloque de pasto (`64×64`) para el menú `ESC`, HUD y Launcher
//!
//! Todas las texturas se cachean perezosamente en el `egui::Context` sin bloqueos anidados.

use egui::{Color32, ColorImage, Pos2, Rect, TextureHandle, TextureId, TextureOptions, TextureWrapMode};
use vox_voxel::{VoxelId, tile};

pub const VOXEL_ICON_SIZE: usize = 32;
pub const GRASS_BANNER_WIDTH: usize = 64;
pub const GRASS_BANNER_HEIGHT: usize = 20;
pub const GRASS_CREST_SIZE: usize = 64;

/// Caché de texturas pixel-art asociada a cada `egui::Context`.
pub struct UiArtCache;

impl UiArtCache {
    /// Devuelve el `TextureId` (`32×32` `NEAREST`) del icono 3D isométrico de un bloque voxel.
    pub fn voxel_icon(ctx: &egui::Context, id: VoxelId) -> TextureId {
        voxel_icon_texture(ctx, id)
    }

    /// Devuelve el `TextureId` (`64×20` repetible `NEAREST`) de la franja colgante de pasto y flores.
    pub fn grass_banner(ctx: &egui::Context) -> TextureId {
        grass_banner_texture(ctx)
    }

    /// Devuelve el `TextureId` (`64×64` `NEAREST`) del emblema 3D del bloque de pasto.
    pub fn grass_crest(ctx: &egui::Context) -> TextureId {
        grass_crest_texture(ctx)
    }
}

/// Devuelve el `TextureId` nítido (`32×32`, `NEAREST`) del cubo 3D isométrico de cualquier `VoxelId`.
pub fn voxel_icon_texture(ctx: &egui::Context, id: VoxelId) -> TextureId {
    let key = egui::Id::new(("vox_art_voxel_icon_v1", id.0));
    if let Some(handle) = ctx.data(|d| d.get_temp::<TextureHandle>(key)) {
        return handle.id();
    }
    let image = build_voxel_icon_image(id);
    let handle = ctx.load_texture(
        format!("vox_voxel_icon_{}", id.0),
        image,
        TextureOptions::NEAREST,
    );
    let tex_id = handle.id();
    ctx.data_mut(|d| d.insert_temp(key, handle));
    tex_id
}

/// Devuelve el `TextureId` repetible (`64×20`, `NEAREST`, `Repeat`) de la franja colgante de pasto.
pub fn grass_banner_texture(ctx: &egui::Context) -> TextureId {
    let key = egui::Id::new("vox_art_grass_banner_v1");
    if let Some(handle) = ctx.data(|d| d.get_temp::<TextureHandle>(key)) {
        return handle.id();
    }
    let image = build_grass_banner_image();
    let opts = TextureOptions {
        wrap_mode: TextureWrapMode::Repeat,
        ..TextureOptions::NEAREST
    };
    let handle = ctx.load_texture("vox_grass_banner_64x20", image, opts);
    let tex_id = handle.id();
    ctx.data_mut(|d| d.insert_temp(key, handle));
    tex_id
}

/// Devuelve el `TextureId` (`64×64`, `NEAREST`) del emblema 3D del bloque de pasto.
pub fn grass_crest_texture(ctx: &egui::Context) -> TextureId {
    let key = egui::Id::new("vox_art_grass_crest_v1");
    if let Some(handle) = ctx.data(|d| d.get_temp::<TextureHandle>(key)) {
        return handle.id();
    }
    let image = build_grass_crest_image();
    let handle = ctx.load_texture("vox_grass_crest_64x64", image, TextureOptions::NEAREST);
    let tex_id = handle.id();
    ctx.data_mut(|d| d.insert_temp(key, handle));
    tex_id
}

/// Pinta el icono 3D isométrico nítido de un `VoxelId` dentro de `rect` (con halo cálido si es emisivo).
pub fn paint_voxel_icon(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    id: VoxelId,
) {
    if id.is_air() {
        return;
    }
    if let Some(glow) = crate::theme::voxel_emissive_glow(id) {
        painter.circle_filled(
            rect.center(),
            rect.width() * 0.48,
            Color32::from_rgba_unmultiplied(glow.r(), glow.g(), glow.b(), 44),
        );
    }
    let tex = voxel_icon_texture(ctx, id);
    let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
    painter.image(tex, rect, uv, Color32::WHITE);
}

/// Genera la imagen RGBA `32×32` del icono 3D isométrico de un bloque voxel.
pub fn build_voxel_icon_image(id: VoxelId) -> ColorImage {
    let mut pixels = vec![0u8; VOXEL_ICON_SIZE * VOXEL_ICON_SIZE * 4];
    if id.is_air() {
        return ColorImage::from_rgba_unmultiplied([VOXEL_ICON_SIZE, VOXEL_ICON_SIZE], &pixels);
    }

    let top_tile = id.tile_for_face(2);
    let left_tile = id.tile_for_face(0);
    let right_tile = id.tile_for_face(4);

    let top_tex = render_tile_16x16(top_tile);
    let left_tex = render_tile_16x16(left_tile);
    let right_tex = render_tile_16x16(right_tile);

    let is_water = id.is_water();
    let is_translucent = id.is_translucent();
    let is_glossy = is_water
        || is_translucent
        || matches!(
            id,
            VoxelId::GLACIER_ICE
                | VoxelId::PACKED_ICE
                | VoxelId::GOLD_BLOCK
                | VoxelId::COPPER_BLOCK
                | VoxelId::MARBLE
        );
    let emissive_tint = crate::theme::voxel_emissive_glow(id);

    // 1. Halo emisivo suave detrás del cubo para bloques luminosos
    if let Some(glow) = emissive_tint {
        for py in 0..VOXEL_ICON_SIZE {
            for px in 0..VOXEL_ICON_SIZE {
                let dx = px as f32 + 0.5 - 16.0;
                let dy = py as f32 + 0.5 - 16.0;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < 15.6 {
                    let t = (1.0 - dist / 15.6).powf(2.1);
                    let alpha = (t * 105.0).round() as u8;
                    if alpha > 2 {
                        set_px(&mut pixels, VOXEL_ICON_SIZE, px, py, [glow.r(), glow.g(), glow.b(), alpha]);
                    }
                }
            }
        }
    }

    // 2. Rasterización isométrica 2:1 exacta (centro en 16, 15; W=12, H=6, altura lateral S=13)
    //    Vértice superior: (16, 3), Izq-sup: (4, 9), Der-sup: (28, 9), Centro: (16, 15),
    //    Izq-inf: (4, 22), Der-inf: (28, 22), Inferior: (16, 28).
    let mut mask = vec![false; VOXEL_ICON_SIZE * VOXEL_ICON_SIZE];

    for py in 0..VOXEL_ICON_SIZE {
        for px in 0..VOXEL_ICON_SIZE {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;

            // Cara superior (+Y): rombo iluminado por el sol
            let rx = x - 16.0;
            let ry = y - 3.0;
            let tu = (ry / 6.0 + rx / 12.0) * 0.5;
            let tv = (ry / 6.0 - rx / 12.0) * 0.5;
            if (0.0..1.0).contains(&tu) && (0.0..1.0).contains(&tv) {
                let tx = (tu * 16.0).floor().clamp(0.0, 15.0) as usize;
                let ty = (tv * 16.0).floor().clamp(0.0, 15.0) as usize;
                let sample = top_tex[ty * 16 + tx];
                let edge_hi = if tu > 0.87 || tv > 0.87 { 1.09 } else { 1.0 };
                let mut col = shade_pixel(
                    sample,
                    [1.10 * edge_hi, 1.07 * edge_hi, 1.01 * edge_hi],
                    is_water,
                );
                // Destello especular en agua, vidrios, metales y cristales sobre la cara superior
                if is_glossy
                    && ((tx as i32 - ty as i32).abs() <= 1 && (3..=11).contains(&tx))
                {
                    col[0] = col[0].saturating_add(36);
                    col[1] = col[1].saturating_add(40);
                    col[2] = col[2].saturating_add(44);
                }
                set_px(&mut pixels, VOXEL_ICON_SIZE, px, py, col);
                mask[py * VOXEL_ICON_SIZE + px] = true;
                continue;
            }

            // Cara izquierda (+Z): luz lateral cálida
            let lu = (x - 4.0) / 12.0;
            if (0.0..1.0).contains(&lu) {
                let y_top = 9.0 + lu * 6.0;
                let lv = (y - y_top) / 13.0;
                if (0.0..1.0).contains(&lv) {
                    let tx = (lu * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let ty = (lv * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let sample = left_tex[ty * 16 + tx];
                    let ao = if lv > 0.88 { 0.88 } else { 1.0 };
                    let ridge = if lu > 0.90 { 1.06 } else { 1.0 };
                    let col = shade_pixel(
                        sample,
                        [0.88 * ao * ridge, 0.85 * ao * ridge, 0.81 * ao * ridge],
                        is_water,
                    );
                    set_px(&mut pixels, VOXEL_ICON_SIZE, px, py, col);
                    mask[py * VOXEL_ICON_SIZE + px] = true;
                    continue;
                }
            }

            // Cara derecha (+X): sombra atmosférica fría
            let ru = (x - 16.0) / 12.0;
            if (0.0..1.0).contains(&ru) {
                let y_top = 15.0 - ru * 6.0;
                let rv = (y - y_top) / 13.0;
                if (0.0..1.0).contains(&rv) {
                    let tx = (ru * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let ty = (rv * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let sample = right_tex[ty * 16 + tx];
                    let ao = if rv > 0.88 { 0.86 } else { 1.0 };
                    let col = shade_pixel(
                        sample,
                        [0.64 * ao, 0.66 * ao, 0.72 * ao],
                        is_water,
                    );
                    set_px(&mut pixels, VOXEL_ICON_SIZE, px, py, col);
                    mask[py * VOXEL_ICON_SIZE + px] = true;
                }
            }
        }
    }

    // 3. Contorno pixel-art nítido de 1px alrededor de la silueta del cubo
    let outline_col = if is_water {
        [18, 58, 72, 215]
    } else if let Some(glow) = emissive_tint {
        [
            (glow.r() as f32 * 0.28) as u8,
            (glow.g() as f32 * 0.28) as u8,
            (glow.b() as f32 * 0.28) as u8,
            230,
        ]
    } else if is_translucent {
        let [ar, ag, ab] = id.visual().albedo_rgb;
        [
            (ar * 92.0).round().clamp(24.0, 120.0) as u8,
            (ag * 92.0).round().clamp(24.0, 120.0) as u8,
            (ab * 92.0).round().clamp(24.0, 120.0) as u8,
            220,
        ]
    } else {
        [24, 18, 13, 225]
    };

    for py in 0..VOXEL_ICON_SIZE {
        for px in 0..VOXEL_ICON_SIZE {
            if mask[py * VOXEL_ICON_SIZE + px] {
                continue;
            }
            let touches = (px > 0 && mask[py * VOXEL_ICON_SIZE + (px - 1)])
                || (px + 1 < VOXEL_ICON_SIZE && mask[py * VOXEL_ICON_SIZE + (px + 1)])
                || (py > 0 && mask[(py - 1) * VOXEL_ICON_SIZE + px])
                || (py + 1 < VOXEL_ICON_SIZE && mask[(py + 1) * VOXEL_ICON_SIZE + px]);
            if touches {
                set_px(&mut pixels, VOXEL_ICON_SIZE, px, py, outline_col);
            }
        }
    }

    ColorImage::from_rgba_unmultiplied([VOXEL_ICON_SIZE, VOXEL_ICON_SIZE], &pixels)
}

/// Genera la franja pixel-art repetible (`64×20`) de pasto frondoso, raíces y flores silvestres
/// diseñada para coronar paneles, la ventana de Pausa `ESC` y el Launcher.
pub fn build_grass_banner_image() -> ColorImage {
    let w = GRASS_BANNER_WIDTH;
    let h = GRASS_BANNER_HEIGHT;
    let mut pixels = vec![0u8; w * h * 4];

    // Colores ricos de pradera boscosa (#54b442 -> #3a8a2e) con tierra cálida de nogal
    let lime_sun = [146, 224, 102];
    let grass_hi = [106, 198, 76];
    let grass_mid = [84, 180, 66];
    let grass_deep = [58, 138, 46];
    let grass_shadow = [30, 78, 24];

    let soil_light = [116, 80, 52];
    let soil_mid = [84, 56, 36];
    let soil_dark = [52, 34, 22];
    let root_col = [132, 96, 64];
    let drop_shadow = [16, 12, 8];

    for x in 0..w {
        let xu = x as u32;
        // Perfil ondulado periódico en 64px para el borde superior y las briznas colgantes
        let top_tuft = match (xu.wrapping_mul(7).wrapping_add(3)) % 11 {
            0 | 4 => 2usize,
            1 | 7 | 9 => 3usize,
            _ => 4usize,
        };
        let blade_wave = ((x as f32 * std::f32::consts::TAU / 16.0).sin() * 2.2
            + (x as f32 * std::f32::consts::TAU / 8.0 + 1.3).cos() * 1.4)
            .round() as i32;
        let blade_jitter = (hash_u32(xu, 9, 0x6AA5) % 4) as i32;
        let blade_end = (11 + blade_wave + blade_jitter).clamp(9, 17) as usize;
        let soil_end = (12 + ((x as f32 * std::f32::consts::TAU / 32.0).sin() * 1.6).round() as i32)
            .clamp(10, 14) as usize;

        for y in 0..h {
            let yu = y as u32;
            let n = hash_f(xu, yu, 0x4E11);

            if y < top_tuft {
                continue;
            }

            // Capa de pasto frondoso en la parte superior y colgando en flecos
            if y < blade_end {
                let rel = (y - top_tuft) as f32 / (blade_end - top_tuft).max(1) as f32;
                let rgb = if y == top_tuft {
                    lerp_rgb(grass_hi, lime_sun, 0.55 + n * 0.45)
                } else if rel < 0.35 {
                    ramp3(grass_mid, grass_hi, lime_sun, (0.45 + n * 0.55).clamp(0.0, 1.0))
                } else if rel < 0.72 {
                    ramp3(grass_deep, grass_mid, grass_hi, (0.35 + n * 0.55).clamp(0.0, 1.0))
                } else if y + 1 == blade_end {
                    lerp_rgb(grass_shadow, grass_deep, n * 0.55)
                } else {
                    lerp_rgb(grass_deep, grass_mid, n * 0.65)
                };
                set_px(&mut pixels, w, x, y, [rgb[0], rgb[1], rgb[2], 255]);
            } else if y == blade_end && y < h {
                // Sombra suave bajo las briznas colgantes
                set_px(&mut pixels, w, x, y, [drop_shadow[0], drop_shadow[1], drop_shadow[2], 145]);
            } else if y < soil_end {
                // Tierra fértil visible en los huecos entre flecos de pasto
                let is_root = hash_u32(xu, yu, 0x7007).is_multiple_of(13);
                let rgb = if is_root {
                    root_col
                } else {
                    ramp3(soil_dark, soil_mid, soil_light, n)
                };
                set_px(&mut pixels, w, x, y, [rgb[0], rgb[1], rgb[2], 245]);
            } else if y == soil_end {
                set_px(&mut pixels, w, x, y, [drop_shadow[0], drop_shadow[1], drop_shadow[2], 110]);
            }
        }
    }

    // Pequeñas flores silvestres pixel-art (azules, doradas y margaritas crema) asomando en la cima
    let flowers: [(usize, usize, [u8; 3], [u8; 3]); 5] = [
        (8, 2, [104, 186, 255], [255, 232, 118]),   // flor azul silvestre
        (23, 3, [252, 212, 74], [186, 102, 34]),    // flor dorada
        (37, 2, [252, 246, 232], [248, 204, 68]),   // margarita crema
        (50, 3, [120, 196, 255], [255, 234, 132]),  // flor azul silvestre
        (59, 2, [252, 206, 72], [174, 92, 30]),     // flor dorada
    ];
    for (fx, fy, petal, center) in flowers {
        // Tallo verde pequeño
        if fy + 2 < h {
            set_px(&mut pixels, w, fx, fy + 2, [58, 138, 42, 255]);
        }
        // Pétalos en cruz 3×3
        for (ox, oy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
            let px = (fx as i32 + ox).rem_euclid(w as i32) as usize;
            let py = (fy as i32 + oy).clamp(0, (h - 1) as i32) as usize;
            set_px(&mut pixels, w, px, py, [petal[0], petal[1], petal[2], 255]);
        }
        // Centro cálido
        set_px(&mut pixels, w, fx, fy, [center[0], center[1], center[2], 255]);
    }

    ColorImage::from_rgba_unmultiplied([w, h], &pixels)
}

/// Genera el emblema heroico 3D pixel-art (`64×64`) del bloque de pasto con flores silvestres,
/// raíces, tierra tallada y bisel soleado — usado en Pausa `ESC`, HUD y Launcher.
pub fn build_grass_crest_image() -> ColorImage {
    let size = GRASS_CREST_SIZE;
    let mut pixels = vec![0u8; size * size * 4];
    let mut mask = vec![false; size * size];

    // Sombra suave bajo la base del bloque
    for py in 52..62 {
        for px in 10..54 {
            let dx = (px as f32 - 32.0) / 22.0;
            let dy = (py as f32 - 57.0) / 4.5;
            let d = dx * dx + dy * dy;
            if d < 1.0 {
                let a = ((1.0 - d) * 105.0).round() as u8;
                set_px(&mut pixels, size, px, py, [14, 11, 8, a]);
            }
        }
    }

    // Texturas de 16×16 con extra riqueza para el bloque de pasto heroico
    let top_tex = render_tile_16x16(tile::GRASS_TOP);
    let side_tex = render_tile_16x16(tile::GRASS_SIDE);

    // Cubo isométrico 2:1 exacto en 64×64:
    // Top: (32, 6), Left-top: (8, 18), Right-top: (56, 18), Center: (32, 30),
    // Left-bot: (8, 44), Right-bot: (56, 44), Bottom: (32, 56).
    for py in 0..size {
        for px in 0..size {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;

            // Cara superior (+Y)
            let rx = x - 32.0;
            let ry = y - 6.0;
            let tu = (ry / 12.0 + rx / 24.0) * 0.5;
            let tv = (ry / 12.0 - rx / 24.0) * 0.5;
            if (0.0..1.0).contains(&tu) && (0.0..1.0).contains(&tv) {
                let tx = (tu * 16.0).floor().clamp(0.0, 15.0) as usize;
                let ty = (tv * 16.0).floor().clamp(0.0, 15.0) as usize;
                let sample = top_tex[ty * 16 + tx];
                let rim = if tu > 0.91 || tv > 0.91 { 1.15 } else if tu < 0.08 || tv < 0.08 { 0.94 } else { 1.0 };
                let col = shade_pixel(sample, [1.14 * rim, 1.16 * rim, 1.02 * rim], false);
                set_px(&mut pixels, size, px, py, col);
                mask[py * size + px] = true;
                continue;
            }

            // Cara izquierda
            let lu = (x - 8.0) / 24.0;
            if (0.0..1.0).contains(&lu) {
                let y_top = 18.0 + lu * 12.0;
                let lv = (y - y_top) / 26.0;
                if (0.0..1.0).contains(&lv) {
                    let tx = (lu * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let ty = (lv * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let sample = side_tex[ty * 16 + tx];
                    let ao = if lv > 0.88 { 0.84 } else { 1.0 };
                    let ridge = if lu > 0.93 { 1.08 } else { 1.0 };
                    let col = shade_pixel(
                        sample,
                        [0.92 * ao * ridge, 0.90 * ao * ridge, 0.84 * ao * ridge],
                        false,
                    );
                    set_px(&mut pixels, size, px, py, col);
                    mask[py * size + px] = true;
                    continue;
                }
            }

            // Cara derecha
            let ru = (x - 32.0) / 24.0;
            if (0.0..1.0).contains(&ru) {
                let y_top = 30.0 - ru * 12.0;
                let rv = (y - y_top) / 26.0;
                if (0.0..1.0).contains(&rv) {
                    let tx = (ru * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let ty = (rv * 16.0).floor().clamp(0.0, 15.0) as usize;
                    let sample = side_tex[ty * 16 + tx];
                    let ao = if rv > 0.88 { 0.82 } else { 1.0 };
                    let col = shade_pixel(sample, [0.64 * ao, 0.68 * ao, 0.72 * ao], false);
                    set_px(&mut pixels, size, px, py, col);
                    mask[py * size + px] = true;
                }
            }
        }
    }

    // Dos pequeñas flores silvestres pixel-art sobre la cara superior soleada del emblema
    let crest_flowers: [(usize, usize, [u8; 3], [u8; 3]); 3] = [
        (25, 16, [110, 194, 255], [255, 236, 126]),
        (39, 15, [255, 214, 76], [192, 108, 34]),
        (33, 22, [252, 246, 232], [248, 204, 68]),
    ];
    for (fx, fy, petal, center) in crest_flowers {
        for (ox, oy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
            let px = (fx as i32 + ox) as usize;
            let py = (fy as i32 + oy) as usize;
            set_px(&mut pixels, size, px, py, [petal[0], petal[1], petal[2], 255]);
        }
        set_px(&mut pixels, size, fx, fy, [center[0], center[1], center[2], 255]);
    }

    // Contorno tallado oscuro de 2px
    let mut outline = vec![false; size * size];
    for py in 0..size {
        for px in 0..size {
            if mask[py * size + px] {
                continue;
            }
            let mut touches = false;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = px as i32 + dx;
                    let ny = py as i32 + dy;
                    if (0..size as i32).contains(&nx)
                        && (0..size as i32).contains(&ny)
                        && mask[ny as usize * size + nx as usize]
                    {
                        touches = true;
                    }
                }
            }
            if touches {
                outline[py * size + px] = true;
            }
        }
    }
    for py in 0..size {
        for px in 0..size {
            if outline[py * size + px] {
                set_px(&mut pixels, size, px, py, [22, 16, 11, 240]);
            }
        }
    }

    ColorImage::from_rgba_unmultiplied([size, size], &pixels)
}

// ---------------------------------------------------------------------------
// Generador procedural de las 122 caras 16×16 (coherente con el atlas del mundo)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct PixelTexel {
    rgb: [u8; 3],
    alpha: u8,
    emissive: f32,
}

impl PixelTexel {
    #[inline]
    fn solid(rgb: [u8; 3]) -> Self {
        Self {
            rgb,
            alpha: 255,
            emissive: 0.0,
        }
    }

    #[inline]
    fn with_alpha(mut self, alpha: u8) -> Self {
        self.alpha = alpha;
        self
    }

    #[inline]
    fn with_emissive(mut self, emissive: f32) -> Self {
        self.emissive = emissive.clamp(0.0, 1.0);
        self
    }
}

#[inline]
fn shade_pixel(sample: PixelTexel, mul: [f32; 3], is_water: bool) -> [u8; 4] {
    // Los texeles emisivos preservan su brillo propio sin oscurecerse en caras sombreadas
    let e = sample.emissive;
    let mr = mul[0] * (1.0 - e) + (1.08 * e);
    let mg = mul[1] * (1.0 - e) + (1.08 * e);
    let mb = mul[2] * (1.0 - e) + (1.08 * e);
    let alpha = if is_water {
        sample.alpha.min(220)
    } else {
        sample.alpha
    };
    [
        (sample.rgb[0] as f32 * mr).round().clamp(0.0, 255.0) as u8,
        (sample.rgb[1] as f32 * mg).round().clamp(0.0, 255.0) as u8,
        (sample.rgb[2] as f32 * mb).round().clamp(0.0, 255.0) as u8,
        alpha,
    ]
}

#[inline]
fn set_px(buf: &mut [u8], width: usize, x: usize, y: usize, rgba: [u8; 4]) {
    let off = (y * width + x) * 4;
    buf[off..off + 4].copy_from_slice(&rgba);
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

#[inline]
fn tile_noise(x: u32, y: u32, period: u32, salt: u32) -> f32 {
    let fx = (x as f32 / 16.0) * period as f32;
    let fy = (y as f32 / 16.0) * period as f32;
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
    n1 * 0.54 + n2 * 0.30 + n3 * 0.16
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

#[inline]
fn ramp3(shadow: [u8; 3], mid: [u8; 3], light: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        lerp_rgb(shadow, mid, t * 2.0)
    } else {
        lerp_rgb(mid, light, (t - 0.5) * 2.0)
    }
}

fn render_tile_16x16(layer: u16) -> [PixelTexel; 256] {
    let mut out = [PixelTexel::solid([140, 140, 140]); 256];
    for y in 0..16u32 {
        for x in 0..16u32 {
            out[(y * 16 + x) as usize] = eval_tile_texel(layer, x, y);
        }
    }
    out
}

fn make_leaves(x: u32, y: u32, salt: u32, s: [u8; 3], m: [u8; 3], l: [u8; 3]) -> PixelTexel {
    let c = tile_noise(x, y, 4, salt);
    let sub = tile_noise(x, y, 8, salt ^ 0x3311);
    let shape = ((x.wrapping_add(y * 3)) & 3) as f32 * 0.05;
    PixelTexel::solid(ramp3(s, m, l, (c * 0.58 + sub * 0.30 + shape).clamp(0.0, 1.0)))
}

fn make_grass_top(x: u32, y: u32, salt: u32, s: [u8; 3], m: [u8; 3], l: [u8; 3]) -> PixelTexel {
    let p = tile_noise(x, y, 4, salt);
    let b = tile_noise(x, y, 8, salt ^ 0x71B3);
    let tuft = if hash_u32(x, y, salt ^ 0x22).is_multiple_of(8) {
        0.18
    } else if hash_u32(x, y, salt ^ 0x44).is_multiple_of(11) {
        -0.14
    } else {
        0.0
    };
    PixelTexel::solid(ramp3(s, m, l, (p * 0.56 + b * 0.44 + tuft).clamp(0.0, 1.0)))
}

#[allow(clippy::too_many_arguments)]
fn make_grass_side(
    x: u32,
    y: u32,
    salt: u32,
    ts: [u8; 3],
    tm: [u8; 3],
    tl: [u8; 3],
    ss: [u8; 3],
    sm: [u8; 3],
    sl: [u8; 3],
) -> PixelTexel {
    let wave = (tile_noise(x, 0, 4, salt ^ 0xA5A5) * 3.2).round() as u32;
    let fringe = 4 + wave.min(3);
    let fbm = tile_fbm(x, y, salt);
    if y < fringe {
        let grad = 1.0 - (y as f32 / (fringe as f32 + 0.5)) * 0.25;
        PixelTexel::solid(ramp3(ts, tm, tl, (fbm * 0.65 + grad * 0.38).clamp(0.0, 1.0)))
    } else if y == fringe {
        PixelTexel::solid(lerp_rgb(ss, ts, 0.30))
    } else {
        let pebble = if hash_u32(x, y, salt ^ 0x67).is_multiple_of(23) {
            0.22
        } else {
            0.0
        };
        PixelTexel::solid(ramp3(ss, sm, sl, (fbm + pebble).clamp(0.0, 1.0)))
    }
}

fn make_wood_top(x: u32, y: u32, salt: u32, bark: [u8; 3], dark: [u8; 3], light: [u8; 3]) -> PixelTexel {
    let border = x == 0 || y == 0 || x == 15 || y == 15;
    let fbm = tile_fbm(x, y, salt);
    if border {
        return PixelTexel::solid(lerp_rgb(bark, dark, fbm * 0.22));
    }
    let dx = x as f32 - 7.5;
    let dy = y as f32 - 7.5;
    let r = (dx * dx + dy * dy).sqrt() + (fbm - 0.5) * 0.7;
    let ring = ((r * std::f32::consts::PI * 0.95).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
    PixelTexel::solid(lerp_rgb(dark, light, ring))
}

fn make_bark_vertical(x: u32, y: u32, salt: u32, s: [u8; 3], m: [u8; 3], l: [u8; 3]) -> PixelTexel {
    let ridge = tile_noise(x, y / 2, 8, salt);
    let grain = tile_noise(x, y, 4, salt ^ 0x17E1);
    let furrow = (x as f32 * std::f32::consts::TAU / 4.0 + grain * 1.4).sin() * 0.5 + 0.5;
    PixelTexel::solid(ramp3(s, m, l, (ridge * 0.45 + furrow * 0.40 + grain * 0.15).clamp(0.0, 1.0)))
}

fn make_strata(x: u32, y: u32, salt: u32, s: [u8; 3], m: [u8; 3], l: [u8; 3]) -> PixelTexel {
    let warp = tile_noise(x, y, 4, salt ^ 0x2A2A);
    let band = ((y as f32 + warp * 1.6) * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
    let fine = tile_fbm(x, y, salt);
    PixelTexel::solid(ramp3(s, m, l, (band * 0.54 + fine * 0.46).clamp(0.0, 1.0)))
}

fn make_bricks(
    x: u32,
    y: u32,
    salt: u32,
    mortar: [u8; 3],
    s: [u8; 3],
    m: [u8; 3],
    l: [u8; 3],
) -> PixelTexel {
    let row = y / 4;
    let offset = (row & 1) * 4;
    let lx = (x + offset) % 8;
    let ly = y % 4;
    let fbm = tile_fbm(x, y, salt);
    if ly == 0 || lx == 0 {
        return PixelTexel::solid(lerp_rgb(mortar, s, fbm * 0.25));
    }
    let bid = hash_f(((x + offset) / 8) % 2, row, salt ^ 0xB41C);
    let bevel = if ly == 1 || lx == 1 {
        0.16
    } else if ly == 3 || lx == 7 {
        -0.12
    } else {
        0.0
    };
    PixelTexel::solid(ramp3(s, m, l, (0.35 + bid * 0.30 + fbm * 0.35 + bevel).clamp(0.0, 1.0)))
}

fn make_coral(x: u32, y: u32, salt: u32, s: [u8; 3], m: [u8; 3], l: [u8; 3]) -> PixelTexel {
    let fbm = tile_fbm(x, y, salt);
    let pore = hash_u32(x, y, salt ^ 0xC04A).is_multiple_of(7);
    let v = if pore { fbm * 0.32 } else { 0.36 + fbm * 0.64 };
    PixelTexel::solid(ramp3(s, m, l, v.clamp(0.0, 1.0)))
}

fn make_planks(
    x: u32,
    y: u32,
    salt: u32,
    seam: [u8; 3],
    s: [u8; 3],
    m: [u8; 3],
    l: [u8; 3],
) -> PixelTexel {
    let row = y / 4;
    let ly = y % 4;
    let joint_x = (row * 5 + 3) % 16;
    let fbm = tile_fbm(x, y, salt);
    if ly == 0 || x == joint_x {
        return PixelTexel::solid(lerp_rgb(seam, s, fbm * 0.25));
    }
    let plank_id = hash_f(if x < joint_x { 0 } else { 1 }, row, salt ^ 0x91A4);
    let grain = ((x as f32 * 0.55 + plank_id * 6.0 + tile_noise(x, y, 4, salt) * 1.4).sin() * 0.5
        + 0.5)
        * 0.24;
    let bevel = if ly == 1 {
        0.16
    } else if ly == 3 {
        -0.12
    } else {
        0.0
    };
    let v = (0.34 + plank_id * 0.22 + fbm * 0.28 + grain + bevel).clamp(0.0, 1.0);
    PixelTexel::solid(ramp3(s, m, l, v))
}

#[allow(clippy::too_many_arguments)]
fn make_stained_glass(
    x: u32,
    y: u32,
    salt: u32,
    frame: [u8; 3],
    dark: [u8; 3],
    mid: [u8; 3],
    light: [u8; 3],
    clear_glass: bool,
) -> PixelTexel {
    let fbm = tile_fbm(x, y, salt);
    let outer_rim = x == 0 || y == 0 || x == 15 || y == 15;
    let corner_stud = (x <= 1 || x >= 14) && (y <= 1 || y >= 14);
    let inner_bevel = x == 1 || y == 1 || x == 14 || y == 14;
    let glint = (x == 3 && y == 4)
        || (x == 4 && y == 3)
        || (x == 5 && y == 2)
        || (x == 4 && y == 4)
        || (x == 10 && y == 12)
        || (x == 11 && y == 11);
    if corner_stud && !clear_glass {
        return PixelTexel::solid(lerp_rgb(frame, light, 0.30)).with_alpha(252);
    }
    if outer_rim {
        return PixelTexel::solid(lerp_rgb(frame, light, fbm * 0.30)).with_alpha(248);
    }
    if inner_bevel {
        return PixelTexel::solid(lerp_rgb(mid, light, 0.45 + fbm * 0.35)).with_alpha(224);
    }
    if glint {
        return PixelTexel::solid(lerp_rgb(light, [255, 255, 255], 0.72))
            .with_alpha(242)
            .with_emissive(if clear_glass { 0.15 } else { 0.45 });
    }
    let dx = (x as f32 - 7.5).abs() / 6.5;
    let dy = (y as f32 - 7.5).abs() / 6.5;
    let diamond = (dx + dy).clamp(0.0, 1.0);
    let rgb = ramp3(dark, mid, light, ((1.0 - diamond * 0.55) * 0.65 + fbm * 0.35).clamp(0.0, 1.0));
    if clear_glass {
        PixelTexel::solid(rgb).with_alpha(164)
    } else {
        PixelTexel::solid(rgb).with_alpha(182).with_emissive(0.24)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_glow_rune(
    x: u32,
    y: u32,
    salt: u32,
    stone_s: [u8; 3],
    stone_m: [u8; 3],
    stone_l: [u8; 3],
    rune_mid: [u8; 3],
    rune_hi: [u8; 3],
) -> PixelTexel {
    let fbm = tile_fbm(x, y, salt);
    let dx = (x as i32 - 7).abs().min((x as i32 - 8).abs());
    let dy = (y as i32 - 7).abs().min((y as i32 - 8).abs());
    let border_glyph = ((x == 2 || x == 13) && (2..=13).contains(&y))
        || ((y == 2 || y == 13) && (2..=13).contains(&x));
    let diamond_glyph = dx + dy == 4 || (dx == 0 && dy <= 5) || (dy == 0 && dx <= 5);
    let core_glyph = dx <= 1 && dy <= 1;
    if core_glyph {
        PixelTexel::solid(rune_hi).with_emissive(1.0)
    } else if diamond_glyph || border_glyph {
        PixelTexel::solid(lerp_rgb(rune_mid, rune_hi, fbm * 0.65)).with_emissive(0.92)
    } else if x == 0 || y == 0 || x == 15 || y == 15 {
        PixelTexel::solid(lerp_rgb(stone_s, stone_m, fbm * 0.4))
    } else {
        PixelTexel::solid(ramp3(stone_s, stone_m, stone_l, fbm))
    }
}

fn make_portal_core(
    x: u32,
    y: u32,
    salt: u32,
    deep: [u8; 3],
    mid: [u8; 3],
    bright: [u8; 3],
    core: [u8; 3],
) -> PixelTexel {
    let fbm = tile_fbm(x, y, salt);
    let dx = x as f32 - 7.5;
    let dy = y as f32 - 7.5;
    let r = (dx * dx + dy * dy).sqrt();
    let angle = dy.atan2(dx);
    let swirl = ((r * 1.15 - angle * 2.0).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
    let v = (swirl * 0.68 + fbm * 0.32).clamp(0.0, 1.0);
    if r < 2.2 {
        PixelTexel::solid(lerp_rgb(bright, core, 0.72))
            .with_alpha(246)
            .with_emissive(1.0)
    } else if v > 0.64 {
        let t = ((v - 0.64) / 0.36).clamp(0.0, 1.0);
        PixelTexel::solid(lerp_rgb(bright, core, t * 0.65))
            .with_alpha(234)
            .with_emissive(0.88 + t * 0.12)
    } else {
        PixelTexel::solid(ramp3(deep, mid, bright, v / 0.64))
            .with_alpha(180)
            .with_emissive(0.55 + v * 0.30)
    }
}

fn eval_tile_texel(layer: u16, x: u32, y: u32) -> PixelTexel {
    let salt = (layer as u32).wrapping_mul(131).wrapping_add(17);
    let fbm = tile_fbm(x, y, salt);

    match layer {
        tile::STONE => {
            let crack = tile_noise(x, y, 8, salt ^ 0x5701);
            let strata = ((y as f32 * 0.85 + tile_noise(x, y, 4, salt) * 2.0).sin() * 0.5 + 0.5) * 0.35;
            let dip = if crack < 0.16 { -0.24 } else { 0.0 };
            let v = (0.38 + fbm * 0.45 + strata + dip).clamp(0.0, 1.0);
            PixelTexel::solid(ramp3([104, 108, 114], [138, 140, 144], [170, 171, 170], v))
        }
        tile::GRASS_TOP => make_grass_top(x, y, salt, [62, 124, 48], [94, 164, 62], [138, 202, 82]),
        tile::GRASS_SIDE => make_grass_side(
            x, y, salt,
            [58, 122, 46], [92, 162, 60], [134, 198, 80],
            [86, 60, 44], [120, 86, 62], [148, 110, 80],
        ),
        tile::DIRT => {
            let pebble = if hash_u32(x, y, salt ^ 0xD147).is_multiple_of(21) { 0.22 } else { 0.0 };
            PixelTexel::solid(ramp3([86, 60, 44], [118, 86, 62], [148, 112, 82], (fbm + pebble).clamp(0.0, 1.0)))
        }
        tile::BIRCH_SIDE => {
            let lseed = hash_u32(x / 3, y, salt ^ 0xB14C);
            let is_lenticel = (y % 4 == 1 && (lseed & 7) < 3) || (y % 5 == 3 && (lseed & 15) == 0);
            let is_knot = (y == 6 || y == 7) && (x == 9 || x == 10);
            let paper = tile_noise(x, y, 4, salt ^ 0x9911);
            if is_knot {
                PixelTexel::solid(lerp_rgb([44, 40, 38], [72, 66, 60], fbm))
            } else if is_lenticel {
                PixelTexel::solid(lerp_rgb([60, 58, 56], [108, 104, 98], fbm))
            } else {
                PixelTexel::solid(ramp3([208, 204, 194], [232, 228, 218], [248, 244, 236], paper * 0.7 + fbm * 0.3))
            }
        }
        tile::BIRCH_TOP => make_wood_top(x, y, salt, [226, 222, 212], [154, 120, 82], [198, 164, 118]),
        tile::LEAVES_GREEN => make_leaves(x, y, salt, [44, 92, 42], [74, 142, 54], [122, 182, 74]),
        tile::LEAVES_GOLD => make_leaves(x, y, salt, [152, 90, 26], [212, 148, 42], [244, 196, 78]),
        tile::OAK_SIDE => make_bark_vertical(x, y, salt, [64, 46, 32], [98, 72, 50], [126, 96, 68]),
        tile::WATER => {
            let ripple = ((x as f32 + y as f32) * std::f32::consts::TAU / 16.0).sin() * 0.5 + 0.5;
            let rgb = ramp3([30, 124, 158], [48, 154, 188], [94, 196, 222], fbm * 0.55 + ripple * 0.45);
            PixelTexel::solid(rgb).with_alpha(214)
        }
        tile::GLOW_MUSHROOM_CYAN => {
            let spot = tile_noise(x, y, 8, salt ^ 0xC4A0) > 0.74
                || (x == 4 && y == 5)
                || (x == 11 && y == 4)
                || (x == 7 && y == 11)
                || (x == 13 && y == 12);
            if spot {
                PixelTexel::solid([184, 255, 252]).with_emissive(1.0)
            } else {
                let gill = tile_noise(x, y, 4, salt ^ 0x4121);
                PixelTexel::solid(ramp3([16, 126, 140], [34, 188, 198], [84, 232, 234], gill * 0.65 + fbm * 0.35))
                    .with_emissive(0.45)
            }
        }
        tile::SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.5) * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            PixelTexel::solid(ramp3([192, 170, 122], [218, 200, 150], [238, 222, 176], (wave * 0.45 + fbm * 0.55).clamp(0.0, 1.0)))
        }
        tile::SLATE => make_strata(x, y, salt, [56, 64, 76], [80, 88, 100], [108, 116, 128]),
        tile::RUIN_BRICK => make_bricks(x, y, salt, [120, 118, 110], [156, 154, 144], [188, 186, 174], [212, 210, 198]),
        tile::MOSS_STONE => {
            let moss_mask = tile_noise(x, y, 4, salt ^ 0x4055) + (fbm - 0.5) * 0.25;
            if moss_mask > 0.50 {
                let t = ((moss_mask - 0.50) / 0.50).clamp(0.0, 1.0);
                PixelTexel::solid(ramp3([54, 102, 46], [80, 138, 60], [116, 168, 76], t))
            } else {
                PixelTexel::solid(ramp3([96, 100, 104], [126, 130, 134], [156, 158, 160], fbm))
            }
        }
        tile::WILDFLOWER_BLUE => {
            let center = (x == 4 && y == 4) || (x == 11 && y == 11) || (x == 12 && y == 3);
            let petal = (x == 4 && (y == 3 || y == 5))
                || (y == 4 && (x == 3 || x == 5))
                || (x == 11 && (y == 10 || y == 12))
                || (y == 11 && (x == 10 || x == 12))
                || (x == 12 && y == 2)
                || (x == 13 && y == 3);
            if center {
                PixelTexel::solid([250, 228, 116])
            } else if petal {
                PixelTexel::solid(lerp_rgb([86, 162, 248], [142, 206, 255], fbm))
            } else {
                make_grass_top(x, y, salt, [60, 118, 48], [92, 154, 62], [128, 182, 76])
            }
        }
        tile::GRANITE => {
            let speck = hash_u32(x, y, salt ^ 0x94A1) % 9;
            let rgb = if speck == 0 {
                [218, 198, 190]
            } else if speck == 1 {
                [108, 84, 80]
            } else {
                ramp3([138, 102, 94], [168, 128, 118], [196, 158, 146], fbm)
            };
            PixelTexel::solid(rgb)
        }
        tile::LIMESTONE => make_strata(x, y, salt, [168, 162, 144], [196, 190, 172], [220, 214, 198]),
        tile::CHALK => {
            let flint = hash_u32(x, y, salt ^ 0xC4A1).is_multiple_of(35);
            PixelTexel::solid(if flint {
                [172, 174, 172]
            } else {
                ramp3([216, 214, 206], [234, 232, 224], [248, 246, 242], fbm)
            })
        }
        tile::BASALT => make_bark_vertical(x, y, salt, [40, 42, 48], [60, 63, 70], [84, 88, 96]),
        tile::BASALT_TOP => {
            let cx = (x as i32 - 8).abs();
            let cy = (y as i32 - 8).abs();
            if (cx + cy > 10) || x == 0 || y == 0 || x == 15 || y == 15 {
                PixelTexel::solid([32, 34, 40])
            } else {
                PixelTexel::solid(ramp3([48, 50, 56], [66, 69, 76], [88, 92, 100], fbm))
            }
        }
        tile::OBSIDIAN => {
            let glint = tile_noise(x, y, 8, salt ^ 0x0B51);
            PixelTexel::solid(ramp3([22, 18, 34], [42, 32, 60], [92, 66, 126], glint * 0.65 + fbm * 0.35))
        }
        tile::TERRACOTTA_RED => make_strata(x, y, salt, [146, 58, 42], [182, 80, 56], [208, 106, 76]),
        tile::TERRACOTTA_ORANGE => make_strata(x, y, salt, [172, 88, 46], [204, 118, 62], [228, 148, 86]),
        tile::TERRACOTTA_OCHRE => make_strata(x, y, salt, [176, 130, 60], [210, 164, 84], [232, 192, 114]),
        tile::TERRACOTTA_BROWN => make_strata(x, y, salt, [94, 58, 40], [124, 84, 58], [152, 106, 76]),
        tile::SANDSTONE => make_strata(x, y, salt, [186, 160, 108], [214, 190, 138], [236, 214, 164]),
        tile::RED_SANDSTONE => make_strata(x, y, salt, [158, 84, 52], [194, 112, 72], [220, 142, 96]),
        tile::DARK_RUIN_BRICK => make_bricks(x, y, salt, [52, 54, 60], [72, 75, 82], [94, 98, 106], [118, 122, 130]),
        tile::ANCIENT_PILLAR_SIDE => {
            if y <= 1 || y >= 14 {
                PixelTexel::solid(ramp3([168, 164, 148], [198, 194, 178], [220, 216, 200], fbm))
            } else {
                let flute = (x as f32 * std::f32::consts::TAU / 4.0).cos() * 0.5 + 0.5;
                PixelTexel::solid(ramp3([158, 154, 140], [200, 196, 182], [228, 224, 208], (flute * 0.72 + fbm * 0.28).clamp(0.0, 1.0)))
            }
        }
        tile::ANCIENT_PILLAR_TOP => {
            let edge = x == 0 || y == 0 || x == 15 || y == 15;
            let inset = x == 2 || y == 2 || x == 13 || y == 13;
            PixelTexel::solid(if edge {
                [154, 150, 136]
            } else if inset {
                [168, 164, 150]
            } else {
                ramp3([182, 178, 164], [204, 200, 186], [224, 220, 204], fbm)
            })
        }
        tile::GRASS_AUTUMN_TOP => make_grass_top(x, y, salt, [136, 94, 34], [178, 132, 52], [214, 168, 74]),
        tile::GRASS_AUTUMN_SIDE => make_grass_side(
            x, y, salt,
            [136, 94, 34], [178, 132, 52], [210, 162, 70],
            [86, 60, 44], [118, 84, 60], [142, 106, 76],
        ),
        tile::GRASS_TAIGA_TOP => make_grass_top(x, y, salt, [46, 88, 62], [70, 116, 82], [98, 144, 104]),
        tile::GRASS_TAIGA_SIDE => make_grass_side(
            x, y, salt,
            [46, 88, 62], [70, 116, 82], [96, 140, 100],
            [78, 56, 42], [110, 78, 56], [134, 98, 70],
        ),
        tile::GRASS_SAVANNA_TOP => make_grass_top(x, y, salt, [140, 128, 52], [176, 164, 76], [208, 194, 104]),
        tile::GRASS_SAVANNA_SIDE => make_grass_side(
            x, y, salt,
            [140, 128, 52], [176, 164, 76], [204, 190, 98],
            [102, 68, 48], [134, 92, 64], [158, 116, 82],
        ),
        tile::GRASS_LAVENDER_TOP => {
            if hash_u32(x, y, salt ^ 0x1A7E).is_multiple_of(6) {
                PixelTexel::solid(lerp_rgb([158, 116, 218], [198, 162, 244], fbm))
            } else {
                make_grass_top(x, y, salt, [88, 96, 120], [122, 114, 160], [158, 140, 196])
            }
        }
        tile::GRASS_LAVENDER_SIDE => make_grass_side(
            x, y, salt,
            [90, 94, 122], [126, 114, 164], [160, 138, 198],
            [86, 62, 48], [118, 86, 64], [142, 108, 82],
        ),
        tile::GRASS_SWAMP_TOP => make_grass_top(x, y, salt, [52, 80, 46], [76, 108, 64], [102, 134, 80]),
        tile::GRASS_SWAMP_SIDE => make_grass_side(
            x, y, salt,
            [52, 80, 46], [76, 108, 64], [100, 130, 78],
            [48, 38, 32], [72, 58, 46], [94, 76, 62],
        ),
        tile::PODZOL_TOP => {
            let needle = hash_u32(x, y, salt ^ 0x90D2).is_multiple_of(5);
            PixelTexel::solid(if needle {
                lerp_rgb([142, 88, 46], [170, 112, 60], fbm)
            } else {
                ramp3([78, 52, 34], [110, 76, 48], [136, 94, 60], fbm)
            })
        }
        tile::PODZOL_SIDE => make_grass_side(
            x, y, salt,
            [84, 56, 34], [116, 78, 48], [148, 100, 60],
            [82, 58, 42], [114, 82, 58], [138, 104, 74],
        ),
        tile::MUD => PixelTexel::solid(ramp3([48, 38, 32], [72, 58, 46], [96, 78, 62], fbm)),
        tile::WHITE_SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.0) * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            PixelTexel::solid(ramp3([216, 210, 192], [236, 232, 214], [250, 246, 236], (wave * 0.4 + fbm * 0.6).clamp(0.0, 1.0)))
        }
        tile::RED_SAND => {
            let wave = ((y as f32 + tile_noise(x, y, 4, salt) * 2.2) * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            PixelTexel::solid(ramp3([168, 86, 48], [198, 112, 64], [224, 140, 86], (wave * 0.45 + fbm * 0.55).clamp(0.0, 1.0)))
        }
        tile::ASH => {
            let cinder = hash_u32(x, y, salt ^ 0xA540).is_multiple_of(19);
            PixelTexel::solid(if cinder {
                [54, 54, 60]
            } else {
                ramp3([70, 70, 76], [90, 90, 96], [112, 112, 118], fbm)
            })
        }
        tile::SNOW => {
            let sparkle = hash_u32(x, y, salt ^ 0x540F).is_multiple_of(21);
            PixelTexel::solid(if sparkle {
                [254, 255, 255]
            } else {
                ramp3([218, 228, 242], [238, 244, 252], [252, 253, 255], fbm)
            })
        }
        tile::PACKED_ICE => {
            let streak = (x as i32 - y as i32).rem_euclid(8) == 0;
            PixelTexel::solid(if streak {
                lerp_rgb([200, 232, 252], [228, 246, 255], fbm)
            } else {
                ramp3([134, 186, 228], [168, 212, 244], [198, 232, 252], fbm)
            })
        }
        tile::GLACIER_ICE => {
            let facet = tile_noise(x, y, 4, salt ^ 0x1CE0);
            let ridge = (x as i32 + y as i32 * 2).rem_euclid(11) == 0;
            PixelTexel::solid(if ridge {
                [214, 244, 255]
            } else {
                ramp3([72, 154, 218], [118, 198, 244], [178, 230, 254], facet * 0.7 + fbm * 0.3)
            })
        }
        tile::SNOW_GRASS_SIDE => make_grass_side(
            x, y, salt,
            [216, 226, 242], [238, 244, 252], [254, 255, 255],
            [86, 62, 46], [118, 86, 62], [144, 108, 78],
        ),
        tile::WOOD_TOP_DARK => make_wood_top(x, y, salt, [74, 54, 40], [110, 80, 54], [152, 116, 82]),
        tile::WOOD_TOP_REDWOOD => make_wood_top(x, y, salt, [104, 48, 34], [136, 68, 48], [182, 110, 78]),
        tile::PINE_SIDE => make_bark_vertical(x, y, salt, [56, 40, 32], [84, 60, 46], [112, 82, 62]),
        tile::REDWOOD_SIDE => make_bark_vertical(x, y, salt, [86, 38, 26], [126, 58, 40], [160, 82, 54]),
        tile::CHERRY_SIDE => {
            let band = y % 4 == 2 && (hash_u32(x / 3, y, salt) & 3) == 0;
            PixelTexel::solid(if band {
                [148, 106, 112]
            } else {
                ramp3([68, 38, 44], [96, 56, 64], [122, 76, 84], fbm)
            })
        }
        tile::ACACIA_SIDE => make_bark_vertical(x, y, salt, [88, 82, 70], [124, 114, 98], [154, 144, 124]),
        tile::CYPRESS_SIDE => make_bark_vertical(x, y, salt, [62, 54, 46], [90, 80, 68], [116, 102, 86]),
        tile::BAMBOO_SIDE => {
            let is_node = y == 0 || y == 8;
            let stalk = (x as f32 * std::f32::consts::TAU / 8.0).sin() * 0.5 + 0.5;
            PixelTexel::solid(if is_node {
                lerp_rgb([142, 190, 94], [182, 218, 128], stalk)
            } else {
                ramp3([70, 130, 46], [106, 174, 68], [146, 206, 94], stalk * 0.7 + fbm * 0.3)
            })
        }
        tile::BAMBOO_TOP => {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            PixelTexel::solid(if r > 5.8 {
                [84, 150, 54]
            } else if r > 3.2 {
                lerp_rgb([190, 198, 142], [220, 226, 174], fbm)
            } else {
                [74, 88, 58]
            })
        }
        tile::PALM_SIDE => {
            let scale = (x + y * 2).is_multiple_of(6) || y.is_multiple_of(4);
            let v = if scale { 0.22 } else { 0.44 + fbm * 0.54 };
            PixelTexel::solid(ramp3([106, 80, 52], [146, 114, 78], [178, 144, 104], v.clamp(0.0, 1.0)))
        }
        tile::LEAVES_OAK => make_leaves(x, y, salt, [36, 82, 34], [60, 126, 48], [98, 160, 68]),
        tile::LEAVES_CRIMSON => make_leaves(x, y, salt, [130, 30, 30], [192, 58, 46], [230, 100, 64]),
        tile::LEAVES_PINE => make_leaves(x, y, salt, [28, 64, 46], [46, 94, 66], [74, 124, 90]),
        tile::LEAVES_REDWOOD => make_leaves(x, y, salt, [32, 70, 40], [50, 104, 60], [80, 136, 80]),
        tile::LEAVES_CHERRY => make_leaves(x, y, salt, [208, 130, 160], [244, 178, 202], [255, 222, 236]),
        tile::LEAVES_JUNGLE => make_leaves(x, y, salt, [26, 92, 32], [46, 138, 48], [92, 176, 70]),
        tile::LEAVES_ACACIA => make_leaves(x, y, salt, [88, 108, 40], [124, 148, 58], [162, 178, 80]),
        tile::LEAVES_PALM => make_leaves(x, y, salt, [48, 110, 38], [80, 156, 58], [122, 192, 80]),
        tile::SWAMP_WATER => {
            let ripple = ((x as f32 + y as f32 * 0.7) * std::f32::consts::TAU / 16.0).sin() * 0.5 + 0.5;
            PixelTexel::solid(ramp3([36, 62, 46], [52, 84, 60], [74, 112, 76], fbm * 0.65 + ripple * 0.35))
                .with_alpha(220)
        }
        tile::LAVA_MAGMA => {
            let cell_a = tile_noise(x, y, 4, salt ^ 0x1A7A);
            let cell_b = tile_noise(x, y, 4, salt ^ 0xF14E);
            let fine = tile_noise(x, y, 8, salt ^ 0x7711);
            let crack_dist = (cell_a - 0.50).abs().min((cell_a - cell_b).abs() * 0.85);
            let fissure = (1.0 - (crack_dist / 0.16).clamp(0.0, 1.0)).powf(1.2);
            let heat = (fissure * 0.84 + fine * 0.24 - 0.10).clamp(0.0, 1.0);
            if heat > 0.45 {
                let t = ((heat - 0.45) / 0.55).clamp(0.0, 1.0);
                PixelTexel::solid(ramp3([206, 40, 10], [252, 102, 16], [255, 206, 60], t))
                    .with_emissive(0.75 + t * 0.25)
            } else {
                let t = (heat / 0.45).clamp(0.0, 1.0);
                PixelTexel::solid(ramp3([26, 20, 22], [44, 26, 26], [96, 30, 18], t * t))
                    .with_emissive(t * 0.2)
            }
        }
        tile::GLOW_MUSHROOM_MAGENTA => {
            let spot = tile_noise(x, y, 8, salt ^ 0x4A9E) > 0.74
                || (x == 3 && y == 6)
                || (x == 10 && y == 3)
                || (x == 12 && y == 11)
                || (x == 6 && y == 13);
            if spot {
                PixelTexel::solid([255, 186, 250]).with_emissive(1.0)
            } else {
                let gill = tile_noise(x, y, 4, salt ^ 0x9271);
                PixelTexel::solid(ramp3([124, 24, 114], [192, 46, 170], [238, 102, 220], gill * 0.65 + fbm * 0.35))
                    .with_emissive(0.45)
            }
        }
        tile::MUSHROOM_STEM => {
            let fiber = ((x as f32 * std::f32::consts::TAU / 4.0).sin() * 0.5 + 0.5) * 0.3 + fbm * 0.7;
            PixelTexel::solid(ramp3([180, 172, 162], [208, 202, 192], [232, 228, 218], fiber))
        }
        tile::AMETHYST_CRYSTAL => {
            let facet = tile_noise(x, y, 4, salt ^ 0xA4E7);
            let edge = (x as i32 - y as i32).rem_euclid(7) == 0 || (x as i32 + y as i32).rem_euclid(9) == 0;
            if edge {
                PixelTexel::solid([232, 184, 255]).with_emissive(0.95)
            } else {
                PixelTexel::solid(ramp3([98, 44, 164], [162, 86, 232], [212, 144, 252], facet * 0.65 + fbm * 0.35))
                    .with_emissive(0.55)
            }
        }
        tile::CORAL_BLUE => make_coral(x, y, salt, [36, 100, 178], [62, 150, 226], [118, 196, 250]),
        tile::CORAL_PINK => make_coral(x, y, salt, [186, 66, 110], [238, 112, 154], [252, 168, 196]),
        tile::CORAL_GOLD => make_coral(x, y, salt, [188, 136, 32], [242, 192, 64], [254, 226, 124]),
        tile::LANTERN_WARM => {
            let frame = x <= 1 || y <= 1 || x >= 14 || y >= 14 || x == 7 || x == 8;
            let bar = (y == 7 || y == 8) && (x <= 3 || x >= 12);
            if frame || bar {
                PixelTexel::solid(lerp_rgb([46, 44, 46], [74, 70, 72], fbm))
            } else {
                let dx = (x as f32 - 7.5) / 6.0;
                let dy = (y as f32 - 7.5) / 6.0;
                let glow = (1.0 - (dx * dx + dy * dy).sqrt() * 0.55).clamp(0.25, 1.0);
                PixelTexel::solid(ramp3([240, 156, 48], [255, 212, 108], [255, 246, 200], glow))
                    .with_emissive(0.85 + glow * 0.15)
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
                PixelTexel::solid([192, 104, 32])
            } else if petal {
                PixelTexel::solid(lerp_rgb([238, 190, 48], [254, 228, 98], fbm))
            } else {
                make_grass_top(x, y, salt, [64, 120, 50], [96, 156, 62], [134, 186, 78])
            }
        }
        tile::LAVENDER_TUFT => {
            let stem = x % 4 == 2 && y > 9;
            let bloom = (x % 4 == 1 || x % 4 == 2 || x % 4 == 3) && (2..=10).contains(&y) && ((x + y) & 1 == 0);
            if bloom {
                PixelTexel::solid(ramp3([128, 82, 192], [170, 122, 228], [210, 170, 250], fbm))
            } else if stem {
                PixelTexel::solid([74, 128, 62])
            } else {
                make_grass_top(x, y, salt, [74, 100, 96], [104, 122, 124], [136, 144, 162])
            }
        }
        tile::TALL_GRASS => make_leaves(x, y, salt, [54, 108, 44], [94, 160, 62], [142, 198, 84]),
        tile::FERN => {
            let spine = x == 7 || x == 8;
            let frond = !y.is_multiple_of(3) && ((x as i32 - 7).abs() <= (y as i32 / 2 + 2));
            if spine {
                PixelTexel::solid([38, 92, 42])
            } else if frond {
                PixelTexel::solid(ramp3([44, 102, 46], [68, 142, 60], [108, 178, 80], fbm))
            } else {
                make_leaves(x, y, salt, [34, 80, 38], [56, 118, 54], [84, 148, 68])
            }
        }
        tile::LILYPAD => {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            let notch = x > 8 && (y as i32 - 8).abs() <= 1;
            if r < 2.1 {
                PixelTexel::solid([248, 178, 206])
            } else if notch || r > 6.8 {
                PixelTexel::solid([40, 86, 68])
            } else {
                let vein = (dx.atan2(dy) * 6.0).sin().abs() > 0.85;
                PixelTexel::solid(if vein {
                    [92, 172, 80]
                } else {
                    ramp3([44, 108, 50], [66, 146, 64], [100, 176, 84], fbm)
                })
            }
        }
        // --- Tablones, decoración interior, mampostería y metales (83..=95) ---
        tile::OAK_PLANKS => make_planks(
            x,
            y,
            salt,
            [74, 50, 28],
            [118, 82, 48],
            [162, 118, 70],
            [202, 156, 98],
        ),
        tile::BIRCH_PLANKS => make_planks(
            x,
            y,
            salt,
            [134, 118, 86],
            [176, 158, 118],
            [212, 194, 148],
            [240, 224, 182],
        ),
        tile::REDWOOD_PLANKS => make_planks(
            x,
            y,
            salt,
            [62, 26, 18],
            [96, 44, 30],
            [142, 70, 46],
            [178, 98, 66],
        ),
        tile::CHERRY_PLANKS => make_planks(
            x,
            y,
            salt,
            [112, 66, 72],
            [156, 98, 104],
            [206, 142, 148],
            [238, 182, 188],
        ),
        tile::BOOKSHELF_SIDE => {
            // Marco cálido de roble con dos estantes repletos de lomos coloridos de libros
            let is_shelf_plank = y <= 1 || y == 7 || y == 8 || y >= 14 || x == 0 || x == 15;
            if is_shelf_plank {
                make_planks(
                    x,
                    y,
                    salt,
                    [72, 48, 28],
                    [116, 80, 46],
                    [158, 114, 68],
                    [194, 148, 94],
                )
            } else {
                let shelf_row = if y < 7 { 0u32 } else { 1u32 };
                let local_y = if y < 7 { y - 2 } else { y - 9 }; // 0..=4
                let book_slot = (x - 1) / 2; // 7 libros por balda
                let spine_edge = (x - 1) % 2 == 1;
                let seed = hash_u32(book_slot, shelf_row, salt ^ 0xB00C);
                let short_book = (seed & 3) == 0 && local_y == 0;
                if short_book {
                    PixelTexel::solid([38, 26, 18])
                } else {
                    const SPINES: [([u8; 3], [u8; 3]); 6] = [
                        ([154, 42, 38], [202, 74, 64]),   // carmesí
                        ([44, 88, 152], [78, 132, 198]),  // cobalto
                        ([48, 124, 64], [84, 166, 96]),   // esmeralda
                        ([176, 126, 40], [224, 174, 68]), // ocre dorado
                        ([116, 56, 138], [164, 96, 188]), // ciruela
                        ([168, 148, 116], [216, 198, 162]), // pergamino
                    ];
                    let (dark_col, light_col) = SPINES[(seed as usize) % SPINES.len()];
                    let gold_band = local_y == 1 && !spine_edge && ((seed >> 2) & 1 == 0);
                    if gold_band {
                        PixelTexel::solid([242, 202, 86])
                    } else if spine_edge {
                        PixelTexel::solid(lerp_rgb(dark_col, [28, 20, 16], 0.35))
                    } else {
                        PixelTexel::solid(lerp_rgb(dark_col, light_col, 0.45 + fbm * 0.45))
                    }
                }
            }
        }
        tile::WOOD_CRATE => {
            let rim = x <= 1 || y <= 1 || x >= 14 || y >= 14;
            let rivet = (x == 1 || x == 14) && (y == 1 || y == 14);
            let diag = (x as i32 - y as i32).abs() <= 1 && (2..=13).contains(&x);
            if rivet {
                PixelTexel::solid([72, 68, 66])
            } else if rim || diag {
                let hi = x == 0 || y == 0 || (diag && x == y);
                let col = if hi {
                    lerp_rgb([162, 116, 66], [198, 150, 92], fbm)
                } else {
                    lerp_rgb([102, 68, 38], [142, 98, 56], fbm)
                };
                PixelTexel::solid(col)
            } else {
                make_planks(
                    x,
                    y,
                    salt ^ 0xC4A7,
                    [68, 46, 26],
                    [106, 74, 42],
                    [144, 104, 62],
                    [174, 132, 82],
                )
            }
        }
        tile::COBBLESTONE => {
            let row = y / 4;
            let shift = (row * 3) % 5;
            let cx = (x + shift) % 5;
            let cy = y % 4;
            let mortar = cx == 0 || cy == 0 || (cx == 4 && cy == 3);
            if mortar {
                PixelTexel::solid(lerp_rgb([56, 58, 64], [78, 82, 88], fbm))
            } else {
                let cid = hash_f((x + shift) / 5, row, salt ^ 0xC0BB);
                let bevel = if cy == 1 || cx == 1 { 0.18 } else { -0.06 };
                let v = (0.28 + cid * 0.36 + fbm * 0.26 + bevel).clamp(0.0, 1.0);
                PixelTexel::solid(ramp3([90, 94, 100], [130, 134, 140], [174, 176, 178], v))
            }
        }
        tile::STONE_BRICKS => make_bricks(
            x,
            y,
            salt,
            [68, 72, 78],
            [112, 116, 122],
            [148, 152, 158],
            [184, 188, 192],
        ),
        tile::CHISELED_STONE => {
            let d = (x.min(15 - x)).min(y.min(15 - y));
            if d == 0 {
                PixelTexel::solid(lerp_rgb([86, 88, 92], [116, 118, 122], fbm))
            } else if d == 2 || d == 5 {
                PixelTexel::solid(lerp_rgb([64, 66, 72], [88, 90, 96], fbm))
            } else if d == 3 || d == 6 {
                PixelTexel::solid(ramp3([148, 150, 152], [178, 180, 180], [206, 206, 204], fbm))
            } else {
                PixelTexel::solid(ramp3([118, 120, 124], [148, 150, 152], [178, 180, 180], fbm))
            }
        }
        tile::CRACKED_BRICKS => {
            let crack = (x == y && (3..=12).contains(&x))
                || (x + y == 14 && (5..=10).contains(&x))
                || (x == 11 && (2..=6).contains(&y))
                || (y == 10 && (3..=7).contains(&x));
            if crack {
                PixelTexel::solid([42, 44, 48])
            } else {
                make_bricks(
                    x,
                    y,
                    salt,
                    [54, 56, 60],
                    [92, 94, 98],
                    [124, 126, 130],
                    [156, 158, 160],
                )
            }
        }
        tile::MARBLE => {
            let vein_wave =
                ((x as f32 * 0.65 + y as f32 * 0.45 + tile_noise(x, y, 4, salt ^ 0x4A4B) * 3.0)
                    .sin())
                .abs();
            if vein_wave < 0.14 {
                PixelTexel::solid(lerp_rgb([162, 160, 154], [198, 194, 186], fbm))
            } else {
                PixelTexel::solid(ramp3([216, 214, 208], [238, 236, 230], [254, 252, 248], fbm))
            }
        }
        tile::COPPER_BLOCK => {
            let rim = x == 0 || y == 0 || x == 15 || y == 15;
            let rivet = (x == 2 || x == 13) && (y == 2 || y == 13);
            let patina = hash_u32(x, y, salt ^ 0xC099).is_multiple_of(29);
            let sheen = ((x as i32 + y as i32 - 14).abs() <= 2) as u8;
            if rim {
                PixelTexel::solid([118, 62, 40])
            } else if rivet {
                PixelTexel::solid([242, 164, 118])
            } else if patina {
                PixelTexel::solid([94, 174, 148])
            } else if sheen == 1 {
                PixelTexel::solid(lerp_rgb([226, 144, 98], [250, 186, 142], fbm))
            } else {
                PixelTexel::solid(ramp3([148, 80, 50], [198, 116, 74], [234, 154, 108], fbm))
            }
        }
        tile::GOLD_BLOCK => {
            let rim = x == 0 || y == 0 || x == 15 || y == 15;
            let inset = x == 2 || y == 2 || x == 13 || y == 13;
            let glint = (x as i32 - y as i32).abs() <= 1 && (3..=11).contains(&x);
            if rim {
                PixelTexel::solid([154, 106, 24])
            } else if inset {
                PixelTexel::solid(if x == 2 || y == 2 {
                    [255, 240, 142]
                } else {
                    [184, 130, 32]
                })
            } else if glint {
                PixelTexel::solid(lerp_rgb([252, 230, 124], [255, 250, 206], fbm))
            } else {
                PixelTexel::solid(ramp3([192, 138, 32], [238, 192, 62], [255, 228, 114], fbm))
            }
        }

        // --- Vidrios translúcidos, iluminación cálida y runas (96..=106) ---
        tile::GLASS => make_stained_glass(
            x,
            y,
            salt,
            [184, 222, 238],
            [176, 214, 232],
            [208, 236, 248],
            [244, 252, 255],
            true,
        ),
        tile::STAINED_GLASS_CYAN => make_stained_glass(
            x,
            y,
            salt,
            [38, 92, 106],
            [42, 154, 182],
            [78, 212, 236],
            [172, 248, 255],
            false,
        ),
        tile::STAINED_GLASS_AMBER => make_stained_glass(
            x,
            y,
            salt,
            [114, 72, 28],
            [184, 116, 26],
            [238, 174, 52],
            [255, 230, 132],
            false,
        ),
        tile::STAINED_GLASS_VIOLET => make_stained_glass(
            x,
            y,
            salt,
            [74, 42, 108],
            [122, 56, 182],
            [174, 102, 236],
            [232, 184, 255],
            false,
        ),
        tile::TORCH_EMISSIVE => {
            // Antorcha ardiente centrada con cabeza de llama incandescente y soporte tallado
            let in_flame = (2..=7).contains(&y)
                && ((y >= 4 && (6..=9).contains(&x)) || (y < 4 && (7..=8).contains(&x)));
            let in_core = (4..=6).contains(&y) && (7..=8).contains(&x);
            let in_shaft = (8..=14).contains(&y) && (7..=8).contains(&x);
            let spark = (x == 5 && y == 3) || (x == 10 && y == 4);
            if in_core {
                PixelTexel::solid([255, 250, 212]).with_emissive(1.0)
            } else if in_flame {
                let heat = (7 - y) as f32 / 5.0;
                PixelTexel::solid(ramp3([240, 108, 22], [255, 178, 52], [255, 232, 128], heat))
                    .with_emissive(0.95)
            } else if spark {
                PixelTexel::solid([255, 210, 88]).with_emissive(0.9)
            } else if in_shaft {
                PixelTexel::solid(lerp_rgb([104, 68, 38], [148, 102, 58], fbm))
            } else {
                // Halo cálido sobre soporte de piedra oscura tallada
                let dx = x as f32 - 7.5;
                let dy = y as f32 - 5.5;
                let glow = (1.0 - (dx * dx + dy * dy).sqrt() / 9.5).clamp(0.0, 1.0);
                PixelTexel::solid(lerp_rgb([52, 46, 44], [156, 94, 44], glow * 0.65))
                    .with_emissive(glow * 0.35)
            }
        }
        tile::BRAZIER_TOP => {
            let rim = x <= 1 || y <= 1 || x >= 14 || y >= 14;
            if rim {
                PixelTexel::solid(lerp_rgb([44, 42, 48], [76, 72, 80], fbm))
            } else {
                let dx = (x as f32 - 7.5) / 5.5;
                let dy = (y as f32 - 7.5) / 5.5;
                let heat = (1.0 - (dx * dx + dy * dy).sqrt() * 0.7 + (fbm - 0.5) * 0.45)
                    .clamp(0.0, 1.0);
                PixelTexel::solid(ramp3([186, 42, 12], [248, 118, 24], [255, 236, 126], heat))
                    .with_emissive(0.70 + heat * 0.30)
            }
        }
        tile::BRAZIER_SIDE => {
            let rim = y <= 1 || y >= 14 || x == 0 || x == 15;
            let bar = x.is_multiple_of(4) || y == 8;
            if rim || bar {
                PixelTexel::solid(lerp_rgb([42, 40, 46], [76, 74, 82], fbm))
            } else {
                let heat = (1.0 - (y as f32 / 15.0) * 0.5 + fbm * 0.35).clamp(0.2, 1.0);
                PixelTexel::solid(ramp3([192, 46, 14], [248, 122, 26], [255, 224, 96], heat))
                    .with_emissive(0.82)
            }
        }
        tile::CAMPFIRE_TOP => {
            let dx = (x as f32 - 7.5).abs();
            let dy = (y as f32 - 7.5).abs();
            let r = (dx * dx + dy * dy).sqrt();
            let log_cross = ((x as i32 - y as i32).abs() <= 1 || (x + y).abs_diff(15) <= 1) && r > 3.2;
            if r < 3.6 {
                let t = (1.0 - r / 3.6).clamp(0.0, 1.0);
                PixelTexel::solid(ramp3([242, 102, 20], [255, 184, 54], [255, 246, 186], t))
                    .with_emissive(0.95)
            } else if log_cross {
                PixelTexel::solid(ramp3([72, 46, 28], [116, 76, 44], [148, 100, 60], fbm))
            } else {
                PixelTexel::solid(ramp3([58, 38, 28], [112, 48, 22], [218, 92, 24], fbm))
                    .with_emissive(0.42 * fbm)
            }
        }
        tile::CAMPFIRE_SIDE => {
            if y >= 11 {
                // Piedras del fogón en la base
                let stone_seam = x.is_multiple_of(4) || y == 11;
                if stone_seam {
                    PixelTexel::solid([58, 58, 64])
                } else {
                    PixelTexel::solid(ramp3([92, 94, 100], [126, 128, 134], [156, 158, 162], fbm))
                }
            } else if y >= 6 {
                // Troncos cruzados con brasas ardientes entre ellos
                let ember = (y == 7 || y == 9) && (4..=11).contains(&x);
                if ember {
                    PixelTexel::solid(lerp_rgb([238, 92, 20], [255, 206, 74], fbm))
                        .with_emissive(0.90)
                } else {
                    PixelTexel::solid(ramp3([76, 48, 28], [118, 78, 46], [150, 102, 62], fbm))
                }
            } else {
                // Llamas altas
                let dx = (x as f32 - 7.5).abs();
                if dx < (y as f32 + 2.0) * 0.9 {
                    let t = (1.0 - dx / 6.0).clamp(0.0, 1.0);
                    PixelTexel::solid(ramp3([236, 94, 18], [255, 178, 48], [255, 244, 178], t))
                        .with_emissive(0.95)
                } else {
                    PixelTexel::solid([48, 34, 24])
                }
            }
        }
        tile::GLOW_RUNE_GOLD => make_glow_rune(
            x,
            y,
            salt,
            [44, 42, 46],
            [68, 64, 68],
            [92, 86, 90],
            [244, 178, 46],
            [255, 242, 164],
        ),
        tile::GLOW_RUNE_CYAN => make_glow_rune(
            x,
            y,
            salt,
            [36, 44, 54],
            [56, 68, 82],
            [80, 94, 110],
            [42, 214, 236],
            [188, 255, 255],
        ),

        // --- Set dimensional Aetherium, Umbra y Portales (107..=121) ---
        tile::AETHER_STONE => {
            let strata = ((y as f32 * 0.75 + tile_noise(x, y, 4, salt) * 2.0).sin() * 0.5 + 0.5) * 0.35;
            let v = (0.35 + fbm * 0.45 + strata).clamp(0.0, 1.0);
            PixelTexel::solid(ramp3([164, 178, 202], [202, 214, 234], [238, 244, 254], v))
        }
        tile::AETHER_GRASS_TOP => {
            if hash_u32(x, y, salt ^ 0xAE74).is_multiple_of(17) {
                PixelTexel::solid([252, 240, 166])
            } else {
                make_grass_top(x, y, salt, [56, 152, 148], [94, 202, 192], [156, 238, 228])
            }
        }
        tile::AETHER_GRASS_SIDE => make_grass_side(
            x,
            y,
            salt,
            [56, 152, 148],
            [94, 202, 192],
            [154, 238, 226],
            [164, 178, 202],
            [202, 214, 234],
            [236, 242, 252],
        ),
        tile::AETHER_LOG_SIDE => {
            make_bark_vertical(x, y, salt, [168, 158, 138], [212, 204, 184], [244, 238, 220])
        }
        tile::AETHER_LOG_TOP => {
            make_wood_top(x, y, salt, [224, 216, 194], [192, 168, 122], [244, 230, 188])
        }
        tile::AETHER_LEAVES => {
            make_leaves(x, y, salt, [82, 168, 182], [138, 218, 228], [204, 248, 252])
        }
        tile::CLOUD_SOLID => {
            let puff = tile_noise(x, y, 4, salt ^ 0xC10D);
            let shade_bot = if y >= 13 { -0.22 } else { 0.0 };
            let v = (0.45 + puff * 0.45 + fbm * 0.20 + shade_bot).clamp(0.0, 1.0);
            PixelTexel::solid(ramp3([206, 218, 238], [238, 244, 252], [255, 255, 255], v))
        }
        tile::GOLD_TEMPLE_BRICK => make_bricks(
            x,
            y,
            salt,
            [148, 114, 48],
            [196, 154, 62],
            [234, 196, 98],
            [255, 234, 154],
        ),
        tile::UMBRA_BASALT => {
            make_bark_vertical(x, y, salt, [26, 22, 36], [44, 38, 58], [68, 58, 86])
        }
        tile::UMBRA_MOSS => {
            let moss = tile_noise(x, y, 4, salt ^ 0x5B4A) + (fbm - 0.5) * 0.25;
            if moss > 0.44 {
                let t = ((moss - 0.44) / 0.56).clamp(0.0, 1.0);
                let spore = hash_u32(x, y, salt ^ 0x590E).is_multiple_of(13);
                if spore {
                    PixelTexel::solid([136, 252, 234]).with_emissive(0.95)
                } else {
                    PixelTexel::solid(ramp3([22, 92, 90], [42, 154, 146], [88, 218, 202], t))
                        .with_emissive(0.45 + t * 0.35)
                }
            } else {
                PixelTexel::solid(ramp3([26, 22, 36], [42, 36, 56], [62, 54, 80], fbm))
            }
        }
        tile::UMBRA_CRYSTAL => {
            let facet = tile_noise(x, y, 4, salt ^ 0x5C47);
            let ridge = (x as i32 - y as i32).rem_euclid(6) == 0
                || (x as i32 + y as i32).rem_euclid(7) == 0;
            if ridge {
                PixelTexel::solid([252, 194, 255]).with_emissive(1.0)
            } else {
                PixelTexel::solid(ramp3(
                    [92, 24, 134],
                    [184, 58, 226],
                    [236, 128, 254],
                    facet * 0.65 + fbm * 0.35,
                ))
                .with_emissive(0.72)
            }
        }
        tile::PORTAL_AETHER_FRAME => {
            let border = x <= 1 || y <= 1 || x >= 14 || y >= 14;
            let gem = (x == 3 || x == 12) && (y == 3 || y == 12);
            let trim = x == 2 || y == 2 || x == 13 || y == 13;
            if gem {
                PixelTexel::solid([118, 238, 255]).with_emissive(0.85)
            } else if border {
                PixelTexel::solid(ramp3([186, 152, 68], [228, 194, 98], [252, 230, 148], fbm))
            } else if trim {
                PixelTexel::solid([152, 122, 54])
            } else {
                PixelTexel::solid(ramp3([204, 202, 192], [232, 228, 214], [248, 244, 232], fbm))
            }
        }
        tile::PORTAL_AETHER_CORE => make_portal_core(
            x,
            y,
            salt,
            [36, 156, 212],
            [94, 216, 248],
            [178, 246, 255],
            [252, 254, 240],
        ),
        tile::PORTAL_UMBRA_FRAME => {
            let border = x <= 1 || y <= 1 || x >= 14 || y >= 14;
            let gem = (x == 3 || x == 12) && (y == 3 || y == 12);
            let trim = x == 2 || y == 2 || x == 13 || y == 13;
            if gem {
                PixelTexel::solid([224, 108, 255]).with_emissive(0.88)
            } else if trim {
                PixelTexel::solid([122, 56, 168])
            } else if border {
                PixelTexel::solid(ramp3([28, 20, 44], [50, 36, 76], [76, 54, 108], fbm))
            } else {
                PixelTexel::solid(ramp3([20, 16, 30], [36, 28, 52], [58, 44, 82], fbm))
            }
        }
        tile::PORTAL_UMBRA_CORE => make_portal_core(
            x,
            y,
            salt,
            [74, 20, 128],
            [156, 48, 218],
            [226, 118, 255],
            [255, 212, 255],
        ),
        _ => PixelTexel::solid(ramp3([128, 128, 128], [164, 164, 164], [192, 192, 192], fbm)),
    }
}
