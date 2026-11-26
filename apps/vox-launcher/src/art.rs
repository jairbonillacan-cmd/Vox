//! Arte procedural pixel/voxel y widgets táctiles de madera, piedra tallada y pasto
//! para el Vox Launcher (`eframe 0.31` / `egui 0.31`).

use std::collections::HashMap;

use egui::{
    Align2, Color32, ColorImage, CornerRadius, FontId, Margin, Painter, Pos2, Rect, Response,
    Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, TextureWrapMode, Ui, Vec2,
};
use vox_core::BiomeId;

/// Paleta orgánica de pradera soleada, roble tallado, piedra y musgo (armonizada con `vox_ui::VoxPalette`).
pub struct MeadowPalette;

impl MeadowPalette {
    // Madera de roble (barra lateral y marcos)
    pub const OAK_BARK: Color32 = Color32::from_rgb(20, 14, 9);
    pub const OAK_DEEP: Color32 = Color32::from_rgb(28, 20, 14);
    pub const OAK_DARK: Color32 = Color32::from_rgb(38, 29, 21);
    pub const OAK_PLANK_ALT: Color32 = Color32::from_rgb(44, 33, 24);
    pub const OAK_WARM: Color32 = Color32::from_rgb(94, 65, 38);
    pub const OAK_LIGHT: Color32 = Color32::from_rgb(140, 102, 64);

    // Piedra tallada y tierra (tarjetas y dock inferior)
    pub const STONE_DEEP: Color32 = Color32::from_rgb(25, 20, 16);
    pub const STONE_DARK: Color32 = Color32::from_rgb(36, 30, 24);
    pub const STONE_CARD: Color32 = Color32::from_rgb(47, 39, 32);
    pub const STONE_BEVEL_HI: Color32 = Color32::from_rgb(110, 92, 70);
    pub const STONE_BEVEL_LO: Color32 = Color32::from_rgb(21, 16, 12);

    // Pasto esmeralda y musgo (acentos primarios y botón JUGAR)
    pub const GRASS_SUNLIT: Color32 = Color32::from_rgb(149, 235, 101);
    pub const GRASS_BRIGHT: Color32 = Color32::from_rgb(98, 199, 68);
    pub const GRASS_BODY: Color32 = Color32::from_rgb(77, 168, 59);
    pub const GRASS_MOSS_LIP: Color32 = Color32::from_rgb(36, 84, 28);
    pub const MOSS_DARK_BG: Color32 = Color32::from_rgb(38, 72, 30);
    pub const MOSS_TEXT: Color32 = Color32::from_rgb(154, 232, 114);

    // Oro solar, pergamino y terracota
    pub const SUN_GOLD: Color32 = Color32::from_rgb(245, 200, 81);
    pub const SUN_GOLD_BG: Color32 = Color32::from_rgb(86, 61, 24);
    pub const CREAM_TEXT: Color32 = Color32::from_rgb(247, 241, 227);
    pub const PARCHMENT_TEXT: Color32 = Color32::from_rgb(203, 188, 164);
    pub const MUTED_EARTH: Color32 = Color32::from_rgb(143, 127, 106);

    pub const TERRACOTTA_HI: Color32 = Color32::from_rgb(198, 96, 78);
    pub const TERRACOTTA_BODY: Color32 = Color32::from_rgb(143, 56, 45);
    pub const TERRACOTTA_LIP: Color32 = Color32::from_rgb(79, 29, 23);
    pub const TERRACOTTA_TEXT: Color32 = Color32::from_rgb(245, 148, 134);
}

/// Categoría visual de ícono en la barra lateral.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarIconKind {
    Play = 0,
    Worlds = 1,
    Graphics = 2,
    Storage = 3,
    Console = 4,
}

/// Caché de texturas pixel-art generadas proceduralmente en Pure Rust.
pub struct LauncherArt {
    pub meadow_hero: TextureHandle,
    pub grass_trim: TextureHandle,
    pub grass_emblem: TextureHandle,
    pub vox_title: TextureHandle,
    pub tab_icons: [TextureHandle; 5],
    pub dice_icon: TextureHandle,
    pub biome_crests: HashMap<&'static str, TextureHandle>,
}

impl LauncherArt {
    pub fn build(ctx: &egui::Context) -> Self {
        let nearest_clamp = TextureOptions {
            magnification: egui::TextureFilter::Nearest,
            minification: egui::TextureFilter::Nearest,
            wrap_mode: TextureWrapMode::ClampToEdge,
            mipmap_mode: None,
        };
        let nearest_repeat = TextureOptions {
            magnification: egui::TextureFilter::Nearest,
            minification: egui::TextureFilter::Nearest,
            wrap_mode: TextureWrapMode::Repeat,
            mipmap_mode: None,
        };

        let meadow_hero = ctx.load_texture(
            "vox_launcher_meadow_hero",
            generate_meadow_hero_image(440, 216),
            nearest_clamp,
        );
        let grass_trim = ctx.load_texture(
            "vox_launcher_grass_trim",
            generate_grass_trim_image(96, 20),
            nearest_repeat,
        );
        let grass_emblem = ctx.load_texture(
            "vox_launcher_grass_emblem",
            generate_grass_block_emblem(64),
            nearest_clamp,
        );
        let vox_title = ctx.load_texture(
            "vox_launcher_vox_title",
            generate_vox_title_logo(),
            nearest_clamp,
        );
        let tab_icons = [
            ctx.load_texture("vox_tab_play", generate_tab_icon(SidebarIconKind::Play), nearest_clamp),
            ctx.load_texture("vox_tab_worlds", generate_tab_icon(SidebarIconKind::Worlds), nearest_clamp),
            ctx.load_texture("vox_tab_graphics", generate_tab_icon(SidebarIconKind::Graphics), nearest_clamp),
            ctx.load_texture("vox_tab_storage", generate_tab_icon(SidebarIconKind::Storage), nearest_clamp),
            ctx.load_texture("vox_tab_console", generate_tab_icon(SidebarIconKind::Console), nearest_clamp),
        ];
        let dice_icon = ctx.load_texture("vox_dice_icon", generate_dice_icon(), nearest_clamp);

        let categories = [
            "Auto",
            "Forest",
            "Highland",
            "Arid",
            "Coastal",
            "Frozen",
            "Volcanic",
            "Mystic",
            "Monumental",
            "Subterranean",
        ];
        let mut biome_crests = HashMap::with_capacity(categories.len());
        for cat in categories {
            let tex = ctx.load_texture(
                format!("vox_biome_crest_{cat}"),
                generate_biome_crest_image(cat),
                nearest_clamp,
            );
            biome_crests.insert(cat, tex);
        }

        Self {
            meadow_hero,
            grass_trim,
            grass_emblem,
            vox_title,
            tab_icons,
            dice_icon,
            biome_crests,
        }
    }

    pub fn tab_icon(&self, kind: SidebarIconKind) -> &TextureHandle {
        &self.tab_icons[kind as usize]
    }

    pub fn biome_crest(&self, biome: Option<BiomeId>) -> &TextureHandle {
        let key = biome.map(|b| b.category()).unwrap_or("Auto");
        self.biome_crests
            .get(key)
            .unwrap_or_else(|| &self.biome_crests["Auto"])
    }
}

/// Aplica el tema orgánico compartido `vox_ui::apply_vox_theme` (roble, piedra tallada y pasto)
/// y ajusta detalles menores del lanzador.
pub fn apply_launcher_meadow_theme(ctx: &egui::Context) {
    vox_ui::apply_vox_theme(ctx);

    let mut style = (*ctx.style()).clone();
    style.visuals.panel_fill = MeadowPalette::STONE_DARK;
    style.visuals.extreme_bg_color = MeadowPalette::STONE_DEEP;
    style.spacing.item_spacing = Vec2::new(8.0, 6.5);
    ctx.set_style(style);
}

/// Color natural cálido por categoría de bioma (sin neón cian).
pub fn natural_biome_color(category: &str) -> Color32 {
    match category {
        "Forest" => Color32::from_rgb(122, 214, 96),
        "Highland" => Color32::from_rgb(194, 152, 224),
        "Arid" => Color32::from_rgb(235, 154, 78),
        "Coastal" => Color32::from_rgb(102, 196, 218),
        "Frozen" => Color32::from_rgb(172, 224, 242),
        "Volcanic" => Color32::from_rgb(235, 114, 88),
        "Mystic" => Color32::from_rgb(126, 218, 178),
        "Monumental" => Color32::from_rgb(242, 196, 92),
        "Subterranean" => Color32::from_rgb(166, 148, 226),
        _ => MeadowPalette::MOSS_TEXT,
    }
}

/// Etiqueta de categoría en español para agrupar los 24 biomas en el selector.
pub fn biome_category_es(category: &str) -> &'static str {
    match category {
        "Forest" => "Bosques y Praderas",
        "Highland" => "Altiplanos",
        "Arid" => "Cañones y Dunas",
        "Coastal" => "Costas y Arrecifes",
        "Frozen" => "Cumbres Heladas",
        "Volcanic" => "Tierras Volcánicas",
        "Mystic" => "Biomas Místicos",
        "Monumental" => "Monumentos Antiguos",
        "Subterranean" => "Grutas Subterráneas",
        _ => "Otros",
    }
}

/// Orden curado de categorías de biomas para el selector agrupado.
pub const BIOME_CATEGORY_ORDER: [&str; 9] = [
    "Forest",
    "Highland",
    "Arid",
    "Coastal",
    "Frozen",
    "Volcanic",
    "Mystic",
    "Monumental",
    "Subterranean",
];

// ============================================================================
//  Fondos y Marcos Tallados (Roble, Piedra y Borde de Pasto Colgante)
// ============================================================================

/// Pinta el fondo vertical de tablones de roble tallado con vetas sutiles y remaches.
pub fn paint_oak_sidebar_background(painter: &Painter, rect: Rect, grass_trim: &TextureHandle) {
    painter.rect_filled(rect, CornerRadius::ZERO, MeadowPalette::OAK_DARK);

    // 3 tablones verticales de roble con sutiles diferencias de tono y juntas oscuras
    let planks = 3;
    let plank_w = rect.width() / planks as f32;
    for i in 0..planks {
        let x0 = rect.min.x + i as f32 * plank_w;
        let x1 = if i + 1 == planks {
            rect.max.x
        } else {
            x0 + plank_w
        };
        let col = if i % 2 == 0 {
            MeadowPalette::OAK_DARK
        } else {
            MeadowPalette::OAK_PLANK_ALT
        };
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(x0, rect.min.y), Pos2::new(x1, rect.max.y)),
            CornerRadius::ZERO,
            col,
        );

        // Vetas verticales muy suaves
        for g in 0..3 {
            let gx = x0 + plank_w * (0.22 + g as f32 * 0.27);
            let grain_col = if (i + g) % 2 == 0 {
                Color32::from_rgba_unmultiplied(12, 8, 4, 48)
            } else {
                Color32::from_rgba_unmultiplied(150, 108, 66, 16)
            };
            painter.line_segment(
                [Pos2::new(gx, rect.min.y + 18.0), Pos2::new(gx, rect.max.y)],
                Stroke::new(1.0_f32, grain_col),
            );
        }

        // Junta vertical entre tablones
        if i > 0 {
            painter.line_segment(
                [Pos2::new(x0, rect.min.y + 14.0), Pos2::new(x0, rect.max.y)],
                Stroke::new(1.5_f32, MeadowPalette::OAK_DEEP),
            );
            painter.line_segment(
                [
                    Pos2::new(x0 + 1.5, rect.min.y + 14.0),
                    Pos2::new(x0 + 1.5, rect.max.y),
                ],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(124, 90, 56, 26)),
            );
        }
    }

    // Borde derecho tallado de madera con bisel
    painter.line_segment(
        [
            Pos2::new(rect.max.x - 2.5, rect.min.y),
            Pos2::new(rect.max.x - 2.5, rect.max.y),
        ],
        Stroke::new(1.5_f32, Color32::from_rgb(92, 67, 43)),
    );
    painter.line_segment(
        [
            Pos2::new(rect.max.x - 0.8, rect.min.y),
            Pos2::new(rect.max.x - 0.8, rect.max.y),
        ],
        Stroke::new(1.5_f32, MeadowPalette::OAK_BARK),
    );

    // Corona de pasto pixel-art colgando en la parte superior del sidebar
    paint_tiled_grass_trim(
        painter,
        grass_trim,
        rect.min.x,
        rect.max.x - 1.0,
        rect.min.y,
        20.0,
    );
}

/// Pinta una franja repetible de pasto pixel-art con briznas colgantes y florecillas.
pub fn paint_tiled_grass_trim(
    painter: &Painter,
    grass_trim: &TextureHandle,
    x0: f32,
    x1: f32,
    y_top: f32,
    height: f32,
) {
    let width = (x1 - x0).max(1.0);
    let tile_world_w = height * (96.0 / 20.0);
    let uv_max_x = width / tile_world_w;
    let strip_rect = Rect::from_min_max(Pos2::new(x0, y_top), Pos2::new(x1, y_top + height));
    painter.image(
        grass_trim.id(),
        strip_rect,
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(uv_max_x, 1.0)),
        Color32::WHITE,
    );
}

/// Pinta biseles 3D tallados (luz superior-izquierda, sombra inferior-derecha) alrededor de un rectángulo.
pub fn paint_bevel_border(
    painter: &Painter,
    rect: Rect,
    hi: Color32,
    lo: Color32,
    outer: Color32,
    thickness: f32,
) {
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0_f32, outer),
        StrokeKind::Outside,
    );
    let inset = rect.shrink(thickness * 0.5);
    painter.line_segment(
        [Pos2::new(inset.min.x, inset.min.y), Pos2::new(inset.max.x, inset.min.y)],
        Stroke::new(thickness, hi),
    );
    painter.line_segment(
        [Pos2::new(inset.min.x, inset.min.y), Pos2::new(inset.min.x, inset.max.y)],
        Stroke::new(thickness, hi),
    );
    painter.line_segment(
        [Pos2::new(inset.min.x, inset.max.y), Pos2::new(inset.max.x, inset.max.y)],
        Stroke::new(thickness, lo),
    );
    painter.line_segment(
        [Pos2::new(inset.max.x, inset.min.y), Pos2::new(inset.max.x, inset.max.y)],
        Stroke::new(thickness, lo),
    );
}

/// Tarjeta de piedra tallada cálida con biseles 3D y remaches de madera/hierro.
pub fn draw_carved_stone_card<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let mut inner_ret = None;
    let resp = egui::Frame::new()
        .fill(MeadowPalette::STONE_CARD)
        .inner_margin(Margin::symmetric(14, 12))
        .corner_radius(CornerRadius::same(3))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            inner_ret = Some(add_contents(ui));
        });

    let rect = resp.response.rect;
    let p = ui.painter();
    paint_bevel_border(
        p,
        rect,
        Color32::from_rgba_unmultiplied(118, 99, 76, 175),
        MeadowPalette::STONE_BEVEL_LO,
        MeadowPalette::OAK_BARK,
        1.5,
    );

    // Remaches discretos en las 4 esquinas
    let rivet = Color32::from_rgb(84, 70, 54);
    for pos in [
        Pos2::new(rect.min.x + 6.0, rect.min.y + 6.0),
        Pos2::new(rect.max.x - 6.0, rect.min.y + 6.0),
        Pos2::new(rect.min.x + 6.0, rect.max.y - 6.0),
        Pos2::new(rect.max.x - 6.0, rect.max.y - 6.0),
    ] {
        p.rect_filled(
            Rect::from_center_size(pos, Vec2::splat(3.0)),
            CornerRadius::ZERO,
            rivet,
        );
    }

    inner_ret.expect("card closure always runs")
}

/// Encabezado de pestaña de piedra y madera coronado con pasto pixel-art.
pub fn draw_grass_section_header(
    ui: &mut Ui,
    art: &LauncherArt,
    icon_kind: SidebarIconKind,
    title: &str,
    subtitle: &str,
    right_ui: impl FnOnce(&mut Ui),
) {
    let resp = egui::Frame::new()
        .fill(MeadowPalette::OAK_DARK)
        .inner_margin(Margin {
            left: 16,
            right: 16,
            top: 22,
            bottom: 12,
        })
        .corner_radius(CornerRadius::same(3))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                // Ícono pixel-art dentro de un marco de piedra hundido
                let (icon_box, _) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::hover());
                let p = ui.painter();
                p.rect_filled(icon_box, CornerRadius::same(3), MeadowPalette::STONE_DEEP);
                paint_bevel_border(
                    p,
                    icon_box,
                    MeadowPalette::OAK_BARK,
                    MeadowPalette::OAK_LIGHT,
                    MeadowPalette::OAK_BARK,
                    1.0,
                );
                p.image(
                    art.tab_icon(icon_kind).id(),
                    icon_box.shrink(5.0),
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                ui.add_space(4.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(
                        egui::RichText::new(title)
                            .size(18.5)
                            .strong()
                            .color(MeadowPalette::CREAM_TEXT),
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(subtitle)
                                .size(11.5)
                                .color(MeadowPalette::PARCHMENT_TEXT),
                        )
                        .truncate(),
                    );
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right_ui);
            });
        });

    let rect = resp.response.rect;
    let p = ui.painter();
    paint_bevel_border(
        p,
        rect,
        MeadowPalette::OAK_LIGHT,
        MeadowPalette::OAK_BARK,
        MeadowPalette::OAK_BARK,
        1.5,
    );
    paint_tiled_grass_trim(
        p,
        &art.grass_trim,
        rect.min.x,
        rect.max.x,
        rect.min.y - 2.0,
        18.0,
    );
}

// ============================================================================
//  Widgets Táctiles de Videojuego (Botón Pasto 3D, Roble, Terracota, Placas)
// ============================================================================

/// Placa de navegación tallada en madera para la barra lateral izquierda.
pub fn sidebar_nav_plaque(
    ui: &mut Ui,
    icon: &TextureHandle,
    label: &str,
    active: bool,
) -> Response {
    let desired = Vec2::new(ui.available_width(), 42.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let hovered = resp.hovered();
    let pressed = resp.is_pointer_button_down_on();

    let draw_rect = if pressed {
        rect.translate(Vec2::new(0.0, 1.5))
    } else {
        rect
    };

    let p = ui.painter();
    let (bg, hi, lo, text_col) = if active {
        (
            MeadowPalette::MOSS_DARK_BG,
            MeadowPalette::GRASS_BRIGHT,
            MeadowPalette::GRASS_MOSS_LIP,
            Color32::WHITE,
        )
    } else if hovered {
        (
            Color32::from_rgb(72, 52, 34),
            MeadowPalette::OAK_LIGHT,
            MeadowPalette::OAK_BARK,
            MeadowPalette::CREAM_TEXT,
        )
    } else {
        (
            Color32::from_rgb(52, 38, 26),
            Color32::from_rgb(86, 63, 42),
            MeadowPalette::OAK_DEEP,
            MeadowPalette::PARCHMENT_TEXT,
        )
    };

    // Sombra bajo la placa
    p.rect_filled(
        rect.translate(Vec2::new(0.0, 2.0)),
        CornerRadius::same(3),
        Color32::from_black_alpha(105),
    );
    p.rect_filled(draw_rect, CornerRadius::same(3), bg);
    paint_bevel_border(p, draw_rect, hi, lo, MeadowPalette::OAK_BARK, 1.5);

    // Gema/franja lateral de pasto soleado cuando está activa
    if active {
        let strip = Rect::from_min_max(
            Pos2::new(draw_rect.min.x + 2.0, draw_rect.min.y + 3.0),
            Pos2::new(draw_rect.min.x + 6.5, draw_rect.max.y - 3.0),
        );
        p.rect_filled(strip, CornerRadius::same(1), MeadowPalette::GRASS_SUNLIT);
    }

    // Ícono pixel-art crisp
    let icon_rect = Rect::from_center_size(
        Pos2::new(draw_rect.min.x + 25.0, draw_rect.center().y),
        Vec2::splat(20.0),
    );
    p.image(
        icon.id(),
        icon_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );

    // Etiqueta con sombra sutil
    let text_pos = Pos2::new(draw_rect.min.x + 44.0, draw_rect.center().y);
    let font = FontId::proportional(14.0);
    p.text(
        text_pos + Vec2::new(0.0, 1.2),
        Align2::LEFT_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(160),
    );
    p.text(text_pos, Align2::LEFT_CENTER, label, font, text_col);

    resp
}

/// Botón monumental 3D de Pasto Esmeralda — pieza central del Launch Dock ("JUGAR").
pub fn hero_grass_play_button(
    ui: &mut Ui,
    size: Vec2,
    running: bool,
    enabled: bool,
) -> Response {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = enabled && resp.hovered();
    let pressed = enabled && resp.is_pointer_button_down_on();

    let p = ui.painter();

    // Sombra cálida de profundidad en la piedra
    p.rect_filled(
        rect.expand(1.5).translate(Vec2::new(0.0, 3.0)),
        CornerRadius::same(5),
        Color32::from_black_alpha(150),
    );

    let lip_h = if pressed { 3.0 } else { 7.0 };
    let press_dy = if pressed { 4.0 } else { 0.0 };

    let base_rect = Rect::from_min_max(
        Pos2::new(rect.min.x, rect.min.y + press_dy),
        rect.max,
    );
    let face_rect = Rect::from_min_max(
        base_rect.min,
        Pos2::new(base_rect.max.x, (base_rect.max.y - lip_h).max(base_rect.min.y + 8.0)),
    );

    let (lip_col, body_top, body_bot, top_highlight, border_col) = if running {
        (
            Color32::from_rgb(26, 62, 24),
            Color32::from_rgb(54, 128, 44),
            Color32::from_rgb(38, 94, 32),
            Color32::from_rgb(122, 212, 92),
            MeadowPalette::OAK_BARK,
        )
    } else if !enabled {
        (
            Color32::from_rgb(44, 40, 35),
            Color32::from_rgb(74, 68, 60),
            Color32::from_rgb(58, 53, 47),
            Color32::from_rgb(104, 96, 86),
            MeadowPalette::OAK_BARK,
        )
    } else if hovered {
        (
            MeadowPalette::GRASS_MOSS_LIP,
            Color32::from_rgb(104, 214, 72),
            Color32::from_rgb(66, 168, 48),
            Color32::from_rgb(186, 250, 128),
            Color32::from_rgb(245, 224, 130),
        )
    } else {
        (
            MeadowPalette::GRASS_MOSS_LIP,
            Color32::from_rgb(86, 194, 62),
            Color32::from_rgb(54, 148, 40),
            MeadowPalette::GRASS_SUNLIT,
            MeadowPalette::OAK_BARK,
        )
    };

    // Base 3D gruesa de musgo
    p.rect_filled(base_rect, CornerRadius::same(4), lip_col);
    // Cara superior de pasto en dos franjas soleadas
    p.rect_filled(face_rect, CornerRadius::same(4), body_bot);
    let upper_half = Rect::from_min_max(
        face_rect.min,
        Pos2::new(face_rect.max.x, face_rect.min.y + face_rect.height() * 0.52),
    );
    p.rect_filled(
        upper_half,
        CornerRadius {
            nw: 4,
            ne: 4,
            sw: 0,
            se: 0,
        },
        body_top,
    );

    // Labio superior soleado (sunlit lime lip)
    let highlight_rect = Rect::from_min_max(
        Pos2::new(face_rect.min.x + 2.0, face_rect.min.y + 1.5),
        Pos2::new(face_rect.max.x - 2.0, face_rect.min.y + 5.0),
    );
    p.rect_filled(highlight_rect, CornerRadius::same(2), top_highlight);

    // Briznas pixel-art decorativas en los bordes del pasto
    if !running && enabled {
        let tuft_col = if hovered {
            Color32::from_rgb(154, 240, 102)
        } else {
            Color32::from_rgb(112, 212, 78)
        };
        let deep_col = Color32::from_rgb(42, 118, 32);
        let step = 18.0;
        let mut x = face_rect.min.x + 12.0;
        let mut idx = 0usize;
        while x < face_rect.max.x - 14.0 {
            let h = if idx.is_multiple_of(3) { 5.0 } else { 3.5 };
            p.rect_filled(
                Rect::from_min_size(Pos2::new(x, face_rect.min.y + 5.0), Vec2::new(4.0, h)),
                CornerRadius::ZERO,
                tuft_col,
            );
            p.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x + 6.0, face_rect.max.y - 4.5),
                    Vec2::new(4.0, 4.5),
                ),
                CornerRadius::ZERO,
                deep_col,
            );
            x += step;
            idx += 1;
        }
    }

    // Contorno tallado
    p.rect_stroke(
        base_rect,
        CornerRadius::same(4),
        Stroke::new(2.0_f32, border_col),
        StrokeKind::Outside,
    );

    // Triángulo Play pixel-crisp + etiqueta en crema soleada con sombra profunda
    let center = face_rect.center();
    let label = if running { "JUGANDO..." } else { "JUGAR" };
    let font = FontId::proportional(24.0);

    if running {
        // Cristal esmeralda vivo
        let dot_c = Pos2::new(center.x - 74.0, center.y);
        p.circle_filled(dot_c, 7.0, Color32::from_rgba_unmultiplied(154, 245, 116, 70));
        p.circle_filled(dot_c, 4.5, MeadowPalette::GRASS_SUNLIT);
        p.text(
            Pos2::new(center.x + 8.0, center.y + 2.0),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_rgb(16, 44, 14),
        );
        p.text(
            Pos2::new(center.x + 8.0, center.y),
            Align2::CENTER_CENTER,
            label,
            font,
            MeadowPalette::CREAM_TEXT,
        );
    } else {
        // Triángulo vectorial nítido con sombra
        let tri_cx = center.x - 58.0;
        let tri_cy = center.y;
        let shadow_tri = vec![
            Pos2::new(tri_cx - 7.0, tri_cy - 10.0 + 2.0),
            Pos2::new(tri_cx + 11.0, tri_cy + 2.0),
            Pos2::new(tri_cx - 7.0, tri_cy + 10.0 + 2.0),
        ];
        let main_tri = vec![
            Pos2::new(tri_cx - 7.0, tri_cy - 10.0),
            Pos2::new(tri_cx + 11.0, tri_cy),
            Pos2::new(tri_cx - 7.0, tri_cy + 10.0),
        ];
        p.add(egui::Shape::convex_polygon(
            shadow_tri,
            Color32::from_rgb(18, 52, 16),
            Stroke::NONE,
        ));
        p.add(egui::Shape::convex_polygon(
            main_tri,
            Color32::from_rgb(255, 252, 238),
            Stroke::NONE,
        ));

        p.text(
            Pos2::new(center.x + 14.0, center.y + 2.2),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_rgb(18, 52, 16),
        );
        p.text(
            Pos2::new(center.x + 14.0, center.y),
            Align2::CENTER_CENTER,
            label,
            font,
            Color32::from_rgb(255, 253, 242),
        );
    }

    resp
}

/// Botón compacto de pasto esmeralda 3D (para Crear Mundo, Jugar mundo guardado, etc.).
pub fn grass_action_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new((galley.size().x + 26.0).max(86.0), 32.0);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = enabled && resp.hovered();
    let pressed = enabled && resp.is_pointer_button_down_on();

    let p = ui.painter();
    let lip_h = if pressed { 1.5 } else { 3.5 };
    let dy = if pressed { 2.0 } else { 0.0 };
    let draw = Rect::from_min_max(Pos2::new(rect.min.x, rect.min.y + dy), rect.max);
    let face = Rect::from_min_max(draw.min, Pos2::new(draw.max.x, draw.max.y - lip_h));

    let (body, top, lip, txt) = if !enabled {
        (
            Color32::from_rgb(64, 58, 50),
            Color32::from_rgb(86, 78, 68),
            Color32::from_rgb(38, 34, 30),
            MeadowPalette::MUTED_EARTH,
        )
    } else if hovered {
        (
            Color32::from_rgb(92, 198, 64),
            Color32::from_rgb(166, 242, 118),
            MeadowPalette::GRASS_MOSS_LIP,
            Color32::WHITE,
        )
    } else {
        (
            MeadowPalette::GRASS_BODY,
            MeadowPalette::GRASS_SUNLIT,
            MeadowPalette::GRASS_MOSS_LIP,
            Color32::from_rgb(252, 252, 242),
        )
    };

    p.rect_filled(draw, CornerRadius::same(3), lip);
    p.rect_filled(face, CornerRadius::same(3), body);
    p.line_segment(
        [
            Pos2::new(face.min.x + 2.0, face.min.y + 1.2),
            Pos2::new(face.max.x - 2.0, face.min.y + 1.2),
        ],
        Stroke::new(2.0_f32, top),
    );
    p.rect_stroke(
        draw,
        CornerRadius::same(3),
        Stroke::new(1.2_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );

    p.text(
        face.center() + Vec2::new(0.0, 1.2),
        Align2::CENTER_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(145),
    );
    p.text(face.center(), Align2::CENTER_CENTER, label, font, txt);
    resp
}

/// Botón tallado de roble (con acento musgo y oro solar cuando está seleccionado).
pub fn oak_button(ui: &mut Ui, label: &str, selected: bool) -> Response {
    let font = FontId::proportional(12.5);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new((galley.size().x + 22.0).max(66.0), 30.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();
    let pressed = resp.is_pointer_button_down_on();

    let dy = if pressed { 1.5 } else { 0.0 };
    let draw = rect.translate(Vec2::new(0.0, dy));
    let p = ui.painter();

    let (fill, hi, lo, border, text_col) = if selected {
        (
            MeadowPalette::MOSS_DARK_BG,
            MeadowPalette::GRASS_BRIGHT,
            MeadowPalette::GRASS_MOSS_LIP,
            MeadowPalette::SUN_GOLD,
            Color32::WHITE,
        )
    } else if hovered {
        (
            Color32::from_rgb(106, 74, 44),
            Color32::from_rgb(164, 122, 78),
            MeadowPalette::OAK_DEEP,
            MeadowPalette::OAK_BARK,
            Color32::WHITE,
        )
    } else {
        (
            MeadowPalette::OAK_WARM,
            MeadowPalette::OAK_LIGHT,
            Color32::from_rgb(46, 30, 18),
            MeadowPalette::OAK_BARK,
            MeadowPalette::CREAM_TEXT,
        )
    };

    p.rect_filled(draw, CornerRadius::same(3), fill);
    paint_bevel_border(p, draw, hi, lo, border, 1.4);

    p.text(
        draw.center() + Vec2::new(0.0, 1.0),
        Align2::CENTER_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(140),
    );
    p.text(draw.center(), Align2::CENTER_CENTER, label, font, text_col);
    resp
}

/// Botón compacto de terracota tallada para acciones destructivas o detener proceso.
pub fn terracotta_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let font = FontId::proportional(12.5);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new((galley.size().x + 22.0).max(74.0), 30.0);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = enabled && resp.hovered();
    let pressed = enabled && resp.is_pointer_button_down_on();

    let dy = if pressed { 1.5 } else { 0.0 };
    let draw = rect.translate(Vec2::new(0.0, dy));
    let p = ui.painter();

    let (fill, hi, lo, txt) = if !enabled {
        (
            Color32::from_rgb(56, 46, 42),
            Color32::from_rgb(76, 64, 58),
            MeadowPalette::OAK_BARK,
            MeadowPalette::MUTED_EARTH,
        )
    } else if hovered {
        (
            Color32::from_rgb(168, 68, 54),
            Color32::from_rgb(226, 122, 102),
            MeadowPalette::TERRACOTTA_LIP,
            Color32::WHITE,
        )
    } else {
        (
            MeadowPalette::TERRACOTTA_BODY,
            MeadowPalette::TERRACOTTA_HI,
            MeadowPalette::TERRACOTTA_LIP,
            MeadowPalette::CREAM_TEXT,
        )
    };

    p.rect_filled(draw, CornerRadius::same(3), fill);
    paint_bevel_border(p, draw, hi, lo, MeadowPalette::OAK_BARK, 1.4);
    p.text(
        draw.center() + Vec2::new(0.0, 1.0),
        Align2::CENTER_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(150),
    );
    p.text(draw.center(), Align2::CENTER_CENTER, label, font, txt);
    resp
}

/// Botón cuadrado de roble con ícono pixel-art (por ejemplo, dado para semilla aleatoria).
pub fn oak_icon_button(ui: &mut Ui, icon: &TextureHandle, tooltip: &str) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
    let hovered = resp.hovered();
    let pressed = resp.is_pointer_button_down_on();
    let draw = rect.translate(Vec2::new(0.0, if pressed { 1.5 } else { 0.0 }));

    let p = ui.painter();
    let fill = if hovered {
        Color32::from_rgb(112, 78, 46)
    } else {
        MeadowPalette::OAK_WARM
    };
    p.rect_filled(draw, CornerRadius::same(3), fill);
    paint_bevel_border(
        p,
        draw,
        MeadowPalette::OAK_LIGHT,
        MeadowPalette::OAK_DEEP,
        MeadowPalette::OAK_BARK,
        1.2,
    );
    p.image(
        icon.id(),
        draw.shrink(5.0),
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    resp.on_hover_text(tooltip)
}

/// Insignia tallada compacta (reemplaza las píldoras SaaS redondeadas).
pub fn meadow_badge(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, fg.gamma_multiply(0.55)))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .size(11.0)
                    .strong()
                    .color(fg),
            );
        });
}

// ============================================================================
//  Animación en vivo sobre la Pradera Hero (Nubes Voxel + Polen Dorado + Agua)
// ============================================================================

/// Dibuja nubes voxel desplazándose suavemente, motas doradas de polen y destellos en el estanque.
pub fn paint_animated_meadow_overlay(painter: &Painter, hero_rect: Rect, time_sec: f32) {
    let clipped = painter.with_clip_rect(hero_rect);
    let w = hero_rect.width();
    let h = hero_rect.height();

    // 1. Nubes voxel en capas escalonadas deslizándose con paralaje suave
    struct CloudSpec {
        base_x: f32,
        y_frac: f32,
        speed: f32,
        scale: f32,
        blocks: &'static [(f32, f32, f32, f32)],
    }

    const CLOUDS: [CloudSpec; 5] = [
        CloudSpec {
            base_x: 0.45,
            y_frac: 0.13,
            speed: 0.011,
            scale: 1.0,
            blocks: &[(0.0, 6.0, 68.0, 13.0), (14.0, 0.0, 38.0, 10.0), (42.0, 3.0, 22.0, 9.0)],
        },
        CloudSpec {
            base_x: 0.80,
            y_frac: 0.23,
            speed: 0.008,
            scale: 0.85,
            blocks: &[(0.0, 5.0, 56.0, 11.0), (16.0, 0.0, 28.0, 9.0)],
        },
        CloudSpec {
            base_x: 0.29,
            y_frac: 0.30,
            speed: 0.006,
            scale: 0.72,
            blocks: &[(0.0, 4.0, 48.0, 9.0), (10.0, 0.0, 24.0, 7.0)],
        },
        CloudSpec {
            base_x: 0.64,
            y_frac: 0.08,
            speed: 0.014,
            scale: 0.72,
            blocks: &[(0.0, 4.0, 46.0, 9.0), (12.0, 0.0, 20.0, 7.0)],
        },
        CloudSpec {
            base_x: 0.94,
            y_frac: 0.14,
            speed: 0.009,
            scale: 0.92,
            blocks: &[(0.0, 6.0, 62.0, 12.0), (20.0, 0.0, 30.0, 9.0)],
        },
    ];

    for cloud in &CLOUDS {
        let span = w + 180.0;
        let cx = hero_rect.min.x - 90.0 + ((cloud.base_x * span + time_sec * cloud.speed * span) % span);
        let cy = hero_rect.min.y + h * cloud.y_frac;
        let s = cloud.scale;

        // Sombra azul-cielo bajo la nube
        for &(bx, by, bw, bh) in cloud.blocks {
            let r = Rect::from_min_size(
                Pos2::new(cx + bx * s, cy + (by + 3.0) * s),
                Vec2::new(bw * s, bh * s),
            );
            clipped.rect_filled(r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(166, 202, 232, 185));
        }
        // Cuerpo principal blanco cálido
        for &(bx, by, bw, bh) in cloud.blocks {
            let r = Rect::from_min_size(
                Pos2::new(cx + bx * s, cy + by * s),
                Vec2::new(bw * s, bh * s),
            );
            clipped.rect_filled(r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(252, 250, 240, 228));
            // Borde derecho dorado por el sol
            let sun_rim = Rect::from_min_size(
                Pos2::new(r.max.x - 4.0 * s, r.min.y),
                Vec2::new(4.0 * s, r.height() * 0.7),
            );
            clipped.rect_filled(sun_rim, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(255, 238, 178, 210));
        }
    }

    // 2. Destellos suaves sobre el estanque turquesa
    for i in 0..8 {
        let fi = i as f32;
        let shimmer = (time_sec * (1.7 + fi * 0.23) + fi * 1.9).sin() * 0.5 + 0.5;
        if shimmer > 0.35 {
            let sx = hero_rect.min.x + w * (0.42 + ((i * 37) % 24) as f32 * 0.011);
            let sy = hero_rect.min.y + h * (0.74 + ((i * 19) % 13) as f32 * 0.009);
            let alpha = ((shimmer - 0.35) / 0.65 * 210.0) as u8;
            let len = 4.0 + shimmer * 6.0;
            clipped.rect_filled(
                Rect::from_center_size(Pos2::new(sx, sy), Vec2::new(len, 2.0)),
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(255, 250, 212, alpha),
            );
        }
    }

    // 3. Polen soleado y motas doradas flotando suavemente por la pradera
    for i in 0..22 {
        let fi = i as f32;
        let seed_x = ((i * 73 + 17) % 100) as f32 / 100.0;
        let seed_y = ((i * 41 + 29) % 100) as f32 / 100.0;
        let speed_y = 0.022 + (i % 4) as f32 * 0.007;
        let phase = fi * 1.37;

        let y_norm = 0.94 - ((seed_y + time_sec * speed_y) % 0.78);
        let sway = (time_sec * 0.95 + phase).sin() * 14.0;
        let x = hero_rect.min.x + w * (0.04 + seed_x * 0.92) + sway;
        let y = hero_rect.min.y + h * y_norm;

        let pulse = (time_sec * 2.1 + phase).sin() * 0.5 + 0.5;
        let alpha = (70.0 + pulse * 145.0) as u8;
        let sz = if i % 3 == 0 { 3.2 } else { 2.2 };

        // Halo cálido + núcleo pixelado
        clipped.rect_filled(
            Rect::from_center_size(Pos2::new(x, y), Vec2::splat(sz + 3.0)),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(255, 224, 118, alpha / 3),
        );
        clipped.rect_filled(
            Rect::from_center_size(Pos2::new(x, y), Vec2::splat(sz)),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(255, 248, 198, alpha),
        );
    }
}

// ============================================================================
//  Lienzo Pixel-Art y Generadores Procedurales de Escena e Íconos
// ============================================================================

struct PixelCanvas {
    w: usize,
    h: usize,
    data: Vec<[u8; 4]>,
}

impl PixelCanvas {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![[0, 0, 0, 0]; w * h],
        }
    }

    #[inline]
    fn set(&mut self, x: i32, y: i32, c: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        self.data[y as usize * self.w + x as usize] = c;
    }

    fn blend(&mut self, x: i32, y: i32, src: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || src[3] == 0 {
            return;
        }
        let idx = y as usize * self.w + x as usize;
        if src[3] == 255 {
            self.data[idx] = src;
            return;
        }
        let dst = self.data[idx];
        let a = src[3] as f32 / 255.0;
        let inv = 1.0 - a;
        self.data[idx] = [
            (src[0] as f32 * a + dst[0] as f32 * inv).round() as u8,
            (src[1] as f32 * a + dst[1] as f32 * inv).round() as u8,
            (src[2] as f32 * a + dst[2] as f32 * inv).round() as u8,
            dst[3].max(src[3]),
        ];
    }

    fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]) {
        for yy in y..(y + rh) {
            for xx in x..(x + rw) {
                self.set(xx, yy, c);
            }
        }
    }

    fn blend_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]) {
        for yy in y..(y + rh) {
            for xx in x..(x + rw) {
                self.blend(xx, yy, c);
            }
        }
    }

    fn into_color_image(self) -> ColorImage {
        let mut flat = Vec::with_capacity(self.w * self.h * 4);
        for px in self.data {
            flat.extend_from_slice(&px);
        }
        ColorImage::from_rgba_unmultiplied([self.w, self.h], &flat)
    }
}

#[inline]
fn hash2(x: i32, y: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
        255,
    ]
}

#[inline]
fn bayer4(x: i32, y: i32) -> f32 {
    const M: [[u8; 4]; 4] = [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ];
    (M[(y & 3) as usize][(x & 3) as usize] as f32 / 16.0) - 0.5
}

/// Genera la ilustración principal de la pradera voxel soleada (`440×216` píxeles nítidos).
pub fn generate_meadow_hero_image(w: usize, h: usize) -> ColorImage {
    let mut c = PixelCanvas::new(w, h);
    let wi = w as i32;
    let hi = h as i32;

    // 1. Cielo luminoso alpino + sol matutino dorado en la zona superior derecha
    let sun_x = (w as f32) * 0.79;
    let sun_y = (h as f32) * 0.24;

    for y in 0..hi {
        let ty = y as f32 / hi as f32;
        for x in 0..wi {
            let dither = bayer4(x, y) * 0.022;
            let t = (ty + dither).clamp(0.0, 1.0);
            let mut sky = if t < 0.42 {
                lerp_rgb([62, 142, 224], [116, 194, 242], t / 0.42)
            } else if t < 0.72 {
                lerp_rgb([116, 194, 242], [186, 228, 244], (t - 0.42) / 0.30)
            } else {
                lerp_rgb([186, 228, 244], [244, 232, 194], (t - 0.72) / 0.28)
            };

            // Resplandor atmosférico dorado del sol (Mie forward scattering)
            let dx = x as f32 - sun_x;
            let dy = y as f32 - sun_y;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < 135.0 {
                let glow = (1.0 - dist / 135.0).powf(2.2) * 0.55;
                sky = lerp_rgb([sky[0], sky[1], sky[2]], [255, 241, 182], glow);
            }
            if dist < 24.0 {
                let corona = (1.0 - dist / 24.0).powf(1.5) * 0.85;
                sky = lerp_rgb([sky[0], sky[1], sky[2]], [255, 250, 212], corona);
            }
            c.set(x, y, sky);
        }
    }

    // Sol voxel cuadrado soleado
    let sx = sun_x.round() as i32;
    let sy = sun_y.round() as i32;
    c.blend_rect(sx - 12, sy - 12, 24, 24, [255, 242, 176, 120]);
    c.fill_rect(sx - 8, sy - 8, 16, 16, [255, 248, 204, 255]);
    c.fill_rect(sx - 6, sy - 6, 12, 12, [255, 254, 236, 255]);

    // 2. Cordillera voxel lejana en dos planos atmosféricos con sombreado suave
    let step_far = 3;
    let far_ridge_fn = |fx: f32| -> f32 {
        118.0
            - ((fx * 5.0 + 0.35).sin() * 16.0
                + (fx * 10.6 + 1.0).cos() * 8.0
                + (fx * 21.0).sin() * 3.5)
            - if fx > 0.35 && fx < 0.66 {
                let u = 1.0 - ((fx - 0.505).abs() / 0.155);
                u.max(0.0).powf(1.25) * 38.0
            } else {
                0.0
            }
            - if fx > 0.79 {
                ((fx - 0.79) / 0.21).powf(1.2) * 28.0
            } else {
                0.0
            }
    };

    for bx in (0..wi).step_by(step_far) {
        let fx = bx as f32 / wi as f32;
        let ridge = far_ridge_fn(fx);
        let next_ridge = far_ridge_fn((bx + step_far as i32) as f32 / wi as f32);
        let slope = (next_ridge - ridge) * 0.22; // >0 = ladera orientada al sol derecho
        let sun_fac = (0.5 + slope).clamp(0.0, 1.0);
        let top_y = ((ridge / 2.0).round() as i32 * 2).clamp(46, 134);

        for y in top_y..162 {
            let depth = (y - top_y) as f32;
            let haze = ((y - 90) as f32 / 72.0).clamp(0.0, 0.62);
            let snow_line = 80 + ((hash2(bx / 3, 3) % 5) as i32) - 2;
            let rock_col = lerp_rgb([116, 150, 186], [156, 184, 212], sun_fac);
            let snow_col = lerp_rgb([204, 224, 240], [248, 252, 255], sun_fac);
            let base = if y < snow_line && depth < 15.0 {
                [snow_col[0], snow_col[1], snow_col[2]]
            } else {
                [rock_col[0], rock_col[1], rock_col[2]]
            };
            let col = lerp_rgb(base, [202, 226, 238], haze);
            c.fill_rect(bx, y, step_far as i32, 1, col);
        }
    }

    // 2b. Colinas verdes suaves en segundo plano (praderas soleadas lejanas)
    let step_back_hill = 4;
    for bx in (0..wi).step_by(step_back_hill) {
        let fx = bx as f32 / wi as f32;
        let h_raw = 136.0
            - ((fx * 6.8 + 1.8).sin() * 14.0 + (fx * 13.5).cos() * 5.0)
            - (1.0 - (fx / 0.38).clamp(0.0, 1.0)) * 14.0;
        let top_y = ((h_raw / 3.0).round() as i32 * 3).clamp(96, 146);
        for y in top_y..166 {
            let d = y - top_y;
            let base = if d < 4 {
                [122, 206, 102]
            } else if d < 12 {
                [88, 172, 86]
            } else {
                [68, 144, 78]
            };
            let col = lerp_rgb(base, [176, 218, 226], 0.34);
            c.fill_rect(bx, y, step_back_hill as i32, 1, col);
        }
    }

    // 3. Colinas intermedias frondosas escalonadas de pasto esmeralda (énfasis en verde pradera)
    let mut mid_height = vec![148i32; w];
    let step_mid = 4;
    for bx in (0..wi).step_by(step_mid) {
        let fx = bx as f32 / wi as f32;
        let left_hill = (1.0 - (fx / 0.45).clamp(0.0, 1.0)).powf(1.3) * 32.0;
        let right_hill = ((fx - 0.52) / 0.48).clamp(0.0, 1.0).powf(1.2) * 40.0;
        let undul = (fx * 9.5 + 0.6).sin() * 5.5 + (fx * 19.0).cos() * 2.5;
        let raw_y = 148.0 - left_hill - right_hill - undul;
        let top_y = ((raw_y / 4.0).round() as i32 * 4).clamp(94, 152);

        for dx in 0..step_mid {
            let x = bx + dx as i32;
            if x < wi {
                mid_height[x as usize] = top_y;
            }
        }

        for y in top_y..182 {
            let d = y - top_y;
            let n = hash2(bx / 4, y / 4) % 10;
            // Terrazas frondosas de pasto cubriendo gran parte de la ladera + franja de tierra natural
            let col = if d < 4 {
                if n < 3 {
                    [146, 232, 92, 255]
                } else {
                    [116, 212, 76, 255]
                }
            } else if d < 12 {
                if n < 3 {
                    [92, 188, 62, 255]
                } else {
                    [68, 162, 50, 255]
                }
            } else if d < 18 {
                if n < 4 {
                    [56, 140, 44, 255]
                } else {
                    [46, 118, 38, 255]
                }
            } else if d < 22 && n > 3 {
                [38, 102, 32, 255]
            } else if d > 28 && n < 4 {
                [108, 114, 106, 255]
            } else if n == 0 {
                [138, 98, 64, 255]
            } else if n < 4 {
                [102, 70, 44, 255]
            } else {
                [120, 84, 52, 255]
            };
            let final_col = lerp_rgb([col[0], col[1], col[2]], [168, 214, 218], 0.12);
            c.fill_rect(bx, y, step_mid as i32, 1, final_col);
        }
    }

    // 4. Monolito antiguo de piedra con arco, enredaderas y linterna en la colina derecha
    draw_ancient_monolith(&mut c, 300, mid_height[308] + 2);

    // 5. Árboles del fondo medio (pinos, cerezo suave, abedules y arces dorados)
    draw_pine_tree(&mut c, 24, mid_height[24] + 2, 24);
    draw_pine_tree(&mut c, 46, mid_height[46] + 2, 19);
    draw_cherry_tree(&mut c, 114, mid_height[114] + 2);
    draw_birch_tree(&mut c, 152, mid_height[152] + 3, 28, false);
    draw_autumn_tree(&mut c, 216, mid_height[216] + 2, 26);
    draw_autumn_tree(&mut c, 356, mid_height[356] + 2, 30);
    draw_birch_tree(&mut c, 392, mid_height[392] + 2, 32, true);
    draw_pine_tree(&mut c, 424, mid_height[424] + 2, 25);

    // 6. Estanque turquesa voxel y pequeña cascada escalonada
    draw_voxel_pond_and_waterfall(&mut c, wi, hi);

    // 7. Pradera escalonada en primer plano (izquierda, derecha y orilla inferior)
    draw_foreground_meadow(&mut c, wi, hi);

    // 8. Árboles héroes en primer plano (abedul blanco a la izquierda, arce dorado a la derecha)
    draw_birch_tree(&mut c, 64, 162, 42, true);
    draw_autumn_tree(&mut c, 28, 174, 34);
    draw_birch_tree(&mut c, 408, 164, 38, false);

    // 9. Farol de madera de roble en la pradera izquierda con brillo cálido
    draw_meadow_lantern_post(&mut c, 134, 166);

    // 10. Suavizado inferior de tierra oscura para acoplarse al pasto del Launch Dock
    for y in (hi - 16)..hi {
        let t = (y - (hi - 16)) as f32 / 16.0;
        let alpha = (t * t * 115.0) as u8;
        c.blend_rect(0, y, wi, 1, [24, 18, 13, alpha]);
    }

    c.into_color_image()
}

fn draw_ancient_monolith(c: &mut PixelCanvas, base_x: i32, base_y: i32) {
    let spire_h = 68;
    let top_y = base_y - spire_h;

    // Pilares laterales del arco antiguo
    for y in top_y..base_y {
        let dy = y - top_y;
        let half_w = if dy < 10 {
            6
        } else if dy < 22 {
            10
        } else {
            14
        };
        let cx = base_x + 14;
        for x in (cx - half_w)..(cx + half_w) {
            // Hueco del arco central
            let in_arch = y > base_y - 28 && y < base_y - 2 && (x - cx).abs() < 6;
            if in_arch {
                continue;
            }
            let block_n = hash2(x / 4, y / 4) % 9;
            let col = if x >= cx + half_w - 3 {
                // Cara derecha iluminada por el sol dorado
                if block_n < 3 {
                    [204, 198, 176, 255]
                } else {
                    [184, 178, 158, 255]
                }
            } else if x <= cx - half_w + 2 {
                // Borde izquierdo en sombra fría
                [88, 92, 96, 255]
            } else if block_n == 0 {
                [154, 152, 142, 255]
            } else if block_n < 4 {
                [122, 124, 118, 255]
            } else {
                [136, 138, 130, 255]
            };
            c.set(x, y, col);
        }
    }

    // Lintel / corona superior con musgo verde
    c.fill_rect(base_x + 4, top_y + 10, 20, 3, [86, 176, 62, 255]);
    c.fill_rect(base_x + 8, top_y - 2, 12, 3, [122, 214, 82, 255]);

    // Enredaderas colgando por el monolito
    for &(vx, vy0, vlen) in &[(base_x + 5, top_y + 12, 26), (base_x + 21, top_y + 10, 34), (base_x + 10, top_y + 1, 16)] {
        for i in 0..vlen {
            let sway = if (i / 5) % 2 == 0 { 0 } else { 1 };
            let vc = if i % 3 == 0 {
                [118, 208, 76, 255]
            } else {
                [56, 144, 44, 255]
            };
            c.fill_rect(vx + sway, vy0 + i, 2, 1, vc);
        }
    }

    // Linterna colgante cálida dentro del arco
    let lx = base_x + 14;
    let ly = base_y - 19;
    c.fill_rect(lx, ly - 8, 1, 8, [56, 46, 38, 255]);
    c.blend_rect(lx - 5, ly - 4, 11, 11, [255, 206, 92, 75]);
    c.fill_rect(lx - 2, ly - 1, 5, 5, [255, 224, 118, 255]);
    c.fill_rect(lx - 1, ly, 3, 3, [255, 252, 214, 255]);
}

fn draw_birch_tree(c: &mut PixelCanvas, cx: i32, base_y: i32, height: i32, wide: bool) {
    let trunk_w = if wide { 4 } else { 3 };
    let top_y = base_y - height;

    // Tronco blanco de abedul con rayas oscuras horizontales
    for y in (top_y + 8)..base_y {
        for dx in 0..trunk_w {
            let x = cx - trunk_w / 2 + dx;
            let shade = if dx == trunk_w - 1 {
                [246, 242, 232, 255]
            } else if dx == 0 {
                [198, 192, 178, 255]
            } else {
                [228, 222, 210, 255]
            };
            c.set(x, y, shade);
        }
        if (y + cx) % 6 == 0 {
            let dash_x = cx - trunk_w / 2 + ((y / 6) % 2);
            c.fill_rect(dash_x, y, 2, 1, [62, 54, 46, 255]);
        }
    }

    // Copa voxel de hojas verdes soleadas
    let crown_r = if wide { 14 } else { 11 };
    let crown_cy = top_y + 8;
    for dy in (-crown_r + 2)..=(crown_r - 3) {
        for dx in -crown_r..=crown_r {
            // Cuantizar a bloque voxel 2x2
            let qx = (dx / 2) * 2;
            let qy = (dy / 2) * 2;
            let dist = ((qx * qx) as f32 / (crown_r * crown_r) as f32)
                + ((qy * qy) as f32 / ((crown_r - 2) * (crown_r - 2)) as f32);
            let h = hash2(cx + qx, crown_cy + qy) % 10;
            if dist > 1.05 || (dist > 0.78 && h < 3) {
                continue;
            }
            let light = qx as f32 * 0.45 - qy as f32 * 0.65;
            let col = if light > 4.2 {
                [168, 236, 92, 255]
            } else if light > 0.4 {
                [104, 198, 66, 255]
            } else if light > -3.6 {
                [64, 152, 46, 255]
            } else {
                [40, 102, 34, 255]
            };
            c.set(cx + dx, crown_cy + dy, col);
        }
    }
}

fn draw_autumn_tree(c: &mut PixelCanvas, cx: i32, base_y: i32, height: i32) {
    let top_y = base_y - height;
    // Tronco de roble cálido
    for y in (top_y + 8)..base_y {
        c.set(cx - 2, y, [72, 48, 28, 255]);
        c.set(cx - 1, y, [98, 66, 38, 255]);
        c.set(cx, y, [118, 82, 48, 255]);
    }

    let crown_r = 12;
    let crown_cy = top_y + 8;
    for dy in (-crown_r + 2)..=(crown_r - 3) {
        for dx in -crown_r..=crown_r {
            let qx = (dx / 2) * 2;
            let qy = (dy / 2) * 2;
            let dist = ((qx * qx + qy * qy) as f32) / ((crown_r * crown_r) as f32);
            let h = hash2(cx + qx + 7, crown_cy + qy) % 10;
            if dist > 1.0 || (dist > 0.75 && h < 3) {
                continue;
            }
            let light = qx as f32 * 0.45 - qy as f32 * 0.6;
            let col = if light > 4.0 {
                [255, 218, 92, 255]
            } else if light > 0.6 {
                [238, 162, 46, 255]
            } else if light > -3.2 {
                [206, 104, 34, 255]
            } else {
                [146, 58, 24, 255]
            };
            c.set(cx + dx, crown_cy + dy, col);
        }
    }
}

fn draw_cherry_tree(c: &mut PixelCanvas, cx: i32, base_y: i32) {
    let top_y = base_y - 22;
    c.fill_rect(cx - 1, top_y + 8, 3, 14, [96, 62, 52, 255]);
    let crown_cy = top_y + 7;
    for dy in -8..=6 {
        for dx in -10..=10 {
            let qx = (dx / 2) * 2;
            let qy = (dy / 2) * 2;
            let dist = (qx * qx) as f32 / 100.0 + (qy * qy) as f32 / 56.0;
            if dist > 0.96 {
                continue;
            }
            let light = qx as f32 * 0.4 - qy as f32 * 0.65;
            let col = if light > 2.5 {
                [252, 208, 224, 255]
            } else if light > -1.5 {
                [240, 152, 186, 255]
            } else {
                [198, 98, 138, 255]
            };
            c.set(cx + dx, crown_cy + dy, col);
        }
    }
}

fn draw_pine_tree(c: &mut PixelCanvas, cx: i32, base_y: i32, height: i32) {
    let top_y = base_y - height;
    c.fill_rect(cx - 1, base_y - 6, 3, 6, [74, 50, 32, 255]);
    let tiers = 4;
    for t in 0..tiers {
        let ty = top_y + t * (height - 6) / tiers;
        let th = (height - 4) / tiers + 3;
        let max_w = 3 + t * 3;
        for row in 0..th {
            let hw = ((row as f32 / th as f32) * max_w as f32).round() as i32;
            for dx in -hw..=hw {
                let col = if dx > hw / 2 {
                    [78, 156, 74, 255]
                } else if dx >= 0 {
                    [50, 114, 56, 255]
                } else {
                    [34, 82, 46, 255]
                };
                c.set(cx + dx, ty + row, col);
            }
        }
    }
}

fn draw_voxel_pond_and_waterfall(c: &mut PixelCanvas, wi: i32, hi: i32) {
    // Pequeña cascada escalonada bajando desde la colina del monolito
    for y in 126..162 {
        let w = if y < 142 { 9 } else { 12 };
        let x0 = 310 - (y - 126) / 6;
        for dx in 0..w {
            let n = hash2(x0 + dx, y / 2) % 7;
            let col = if dx == 0 || dx == w - 1 || n == 0 {
                [226, 250, 252, 255]
            } else if n < 4 {
                [92, 206, 222, 255]
            } else {
                [56, 174, 198, 255]
            };
            c.set(x0 + dx, y, col);
        }
    }
    // Espuma en la base de la cascada
    c.fill_rect(298, 158, 20, 4, [238, 252, 252, 255]);
    c.blend_rect(294, 155, 26, 5, [224, 248, 250, 160]);

    // Superficie del estanque turquesa cristalino
    for y in 154..hi.min(204) {
        let t = (y - 154) as f32 / 46.0;
        let left_edge = 148 + ((t * 2.4).sin() * 14.0) as i32;
        let right_edge = 336 - ((t * 3.1).cos() * 12.0) as i32;

        // Orilla arenosa soleada
        c.fill_rect(left_edge - 4, y, 4, 1, [212, 188, 134, 255]);
        c.fill_rect(right_edge, y, 4, 1, [212, 188, 134, 255]);

        for x in left_edge..right_edge {
            let edge_d = (x - left_edge).min(right_edge - 1 - x);
            let wave = hash2(x / 4, y / 2) % 12;
            let mut col = if edge_d < 3 {
                [152, 232, 232, 255]
            } else if edge_d < 8 || y < 160 {
                [66, 194, 212, 255]
            } else if t < 0.62 {
                [42, 160, 188, 255]
            } else {
                [28, 126, 156, 255]
            };

            // Reflejos suaves horizontales en el agua (cielo soleado, monolito y arce dorado)
            if y % 3 == 0 {
                if x > 205 && x < 235 && wave < 2 {
                    col = lerp_rgb([col[0], col[1], col[2]], [244, 206, 132], 0.22);
                } else if x > 282 && x < 318 && wave < 2 {
                    col = lerp_rgb([col[0], col[1], col[2]], [248, 252, 232], 0.34);
                } else if wave == 1 {
                    col = lerp_rgb([col[0], col[1], col[2]], [176, 240, 246], 0.25);
                }
            }
            c.set(x, y, col);
        }
    }

    let _ = wi;
}

fn draw_foreground_meadow(c: &mut PixelCanvas, wi: i32, hi: i32) {
    let step = 4;
    for bx in (0..wi).step_by(step) {
        let fx = bx as f32 / wi as f32;
        // Laderas izquierda y derecha enmarcando el estanque + franja baja de pradera
        let raw_y = if fx < 0.40 {
            let u = fx / 0.40;
            152.0 + u * u * 44.0 + (fx * 18.0).sin() * 3.0
        } else if fx > 0.68 {
            let u = (1.0 - fx) / 0.32;
            154.0 + u * u * 42.0 + (fx * 16.0).cos() * 3.0
        } else {
            // Orilla baja verde frente al estanque
            195.0 + ((fx - 0.54) * 14.0).cos() * 4.0
        };
        let top_y = ((raw_y / 3.0).round() as i32 * 3).clamp(146, hi - 14);

        for y in top_y..hi {
            let d = y - top_y;
            let n = hash2(bx / 4, y / 4) % 12;
            // Pradera exuberante con capas gruesas de pasto verde soleado y terrazas de musgo
            let col = if d < 4 {
                if n < 4 {
                    [160, 240, 104, 255]
                } else {
                    [128, 222, 80, 255]
                }
            } else if d < 12 {
                if n < 4 {
                    [98, 196, 64, 255]
                } else {
                    [74, 174, 52, 255]
                }
            } else if d < 22 {
                if n < 3 {
                    [62, 152, 46, 255]
                } else if n < 9 {
                    [48, 130, 38, 255]
                } else {
                    [38, 108, 32, 255]
                }
            } else if d < 26 && n > 3 {
                [36, 98, 30, 255]
            } else if n == 0 {
                [146, 104, 68, 255]
            } else if n < 4 {
                [92, 62, 38, 255]
            } else {
                [116, 80, 50, 255]
            };
            c.fill_rect(bx, y, step as i32, 1, col);
        }

        // Briznas de pasto y flores silvestres sobre la cresta
        let flower_roll = hash2(bx, 91) % 16;
        if flower_roll < 5 {
            // Tallo verde
            c.fill_rect(bx + 1, top_y - 3, 1, 3, [64, 158, 46, 255]);
            let petal = match flower_roll {
                0 => [255, 250, 232, 255], // Margarita blanca
                1 => [248, 206, 62, 255],  // Botón de oro
                2 => [116, 198, 248, 255], // Nomeolvides azul cielo
                3 => [238, 92, 76, 255],   // Amapola roja
                _ => [252, 176, 204, 255], // Flor rosada
            };
            c.fill_rect(bx, top_y - 4, 3, 2, petal);
            if flower_roll == 0 {
                c.set(bx + 1, top_y - 4, [248, 204, 56, 255]);
            }
        } else if flower_roll < 10 {
            // Pequeña brizna de hierba
            c.fill_rect(bx + 1, top_y - 2, 1, 2, [132, 224, 82, 255]);
            c.fill_rect(bx + 2, top_y - 1, 1, 1, [82, 180, 56, 255]);
        }
    }
}

fn draw_meadow_lantern_post(c: &mut PixelCanvas, x: i32, base_y: i32) {
    // Poste de madera de roble
    c.fill_rect(x, base_y - 18, 2, 18, [92, 62, 36, 255]);
    c.fill_rect(x + 1, base_y - 18, 1, 18, [122, 86, 52, 255]);
    // Brazo horizontal
    c.fill_rect(x + 2, base_y - 17, 6, 2, [104, 72, 42, 255]);
    // Resplandor cálido de la linterna
    c.blend_rect(x + 1, base_y - 18, 13, 13, [255, 206, 86, 68]);
    // Linterna colgante
    c.fill_rect(x + 6, base_y - 15, 3, 4, [255, 222, 108, 255]);
    c.fill_rect(x + 7, base_y - 14, 1, 2, [255, 254, 224, 255]);
    c.fill_rect(x + 6, base_y - 16, 3, 1, [54, 44, 36, 255]);
    c.fill_rect(x + 6, base_y - 11, 3, 1, [54, 44, 36, 255]);
}

/// Genera una franja horizontal repetible (`96×20`) de pasto pixel-art colgante con flores.
pub fn generate_grass_trim_image(w: usize, h: usize) -> ColorImage {
    let mut c = PixelCanvas::new(w, h);
    let wi = w as i32;

    for x in 0..wi {
        // Longitud orgánica de las briznas colgantes (repetible en los bordes)
        let wave1 = ((x as f32 / wi as f32) * std::f32::consts::TAU * 6.0).sin();
        let wave2 = ((x as f32 / wi as f32) * std::f32::consts::TAU * 13.0 + 1.1).cos();
        let jitter = (hash2(x % wi, 17) % 4) as i32;
        let overhang = (9.5 + wave1 * 2.8 + wave2 * 1.9) as i32 + (jitter - 1);
        let overhang = overhang.clamp(5, (h as i32) - 2);

        for y in 0..overhang {
            let n = hash2(x, y) % 8;
            let col = if y == 0 {
                [166, 242, 114, 255]
            } else if y <= 2 {
                if n < 3 {
                    [144, 230, 96, 255]
                } else {
                    [112, 208, 72, 255]
                }
            } else if y < overhang - 3 {
                if n < 2 {
                    [92, 192, 62, 255]
                } else {
                    [68, 158, 48, 255]
                }
            } else if y < overhang - 1 {
                [46, 118, 36, 255]
            } else {
                [28, 76, 24, 255]
            };
            c.set(x, y, col);
        }

        // Sombra proyectada sutil de 2px bajo las briznas colgantes
        c.set(x, overhang, [16, 12, 8, 120]);
        c.set(x, overhang + 1, [16, 12, 8, 52]);
    }

    // Florecillas pixeladas repartidas sobre el pasto
    let flowers: [(i32, [u8; 4]); 5] = [
        (10, [255, 250, 232, 255]),
        (29, [250, 210, 68, 255]),
        (48, [126, 206, 248, 255]),
        (68, [255, 250, 232, 255]),
        (84, [242, 102, 84, 255]),
    ];
    for (fx, petal) in flowers {
        c.fill_rect(fx, 1, 3, 2, petal);
        c.set(fx + 1, 2, [246, 202, 54, 255]);
    }

    c.into_color_image()
}

/// Genera el emblema isométrico 3D de bloque de pasto (`size × size`).
pub fn generate_grass_block_emblem(size: usize) -> ColorImage {
    let mut c = PixelCanvas::new(size, size);
    let s = size as f32;
    let cx = s * 0.5;
    let cy = s * 0.5;
    let half_w = s * 0.40;
    let half_h = s * 0.21;
    let side_h = s * 0.40;

    // Puntos clave del cubo isométrico
    let top_y = cy - half_h * 2.0 + 3.0;
    let mid_y = top_y + half_h * 2.0;

    for py in 0..size as i32 {
        for px in 0..size as i32 {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;

            // Coordenadas normalizadas del rombo superior
            let dx = x - cx;
            let dy_top = y - (top_y + half_h);
            let in_top = (dx.abs() / half_w + dy_top.abs() / half_h) <= 1.0;

            if in_top {
                let gx = ((x / 3.0).floor() as i32).abs();
                let gy = ((y / 3.0).floor() as i32).abs();
                let n = hash2(gx, gy) % 12;
                let col = if dy_top < -half_h * 0.35 && n < 5 {
                    [166, 244, 112, 255]
                } else if n < 4 {
                    [136, 224, 86, 255]
                } else if n < 9 {
                    [96, 194, 62, 255]
                } else {
                    [72, 166, 48, 255]
                };
                c.set(px, py, col);
                continue;
            }

            // Cara izquierda (iluminada cálida)
            if x >= cx - half_w && x < cx {
                let t = (x - (cx - half_w)) / half_w; // 0 en esquina izquierda -> 1 en arista central
                let edge_top = top_y + half_h + t * half_h;
                let edge_bot = edge_top + side_h;
                if y >= edge_top && y <= edge_bot {
                    let depth = y - edge_top;
                    let col_idx = ((x - (cx - half_w)) / 3.0) as i32;
                    let overhang = 6.5 + (hash2(col_idx, 5) % 6) as f32;
                    let n = hash2(col_idx, (depth / 3.0) as i32) % 10;
                    let col = if depth < overhang {
                        if depth < 2.5 {
                            [114, 210, 74, 255]
                        } else if n < 4 {
                            [82, 178, 56, 255]
                        } else {
                            [60, 146, 42, 255]
                        }
                    } else if n == 0 {
                        [168, 124, 84, 255]
                    } else if n < 4 {
                        [116, 78, 48, 255]
                    } else {
                        [138, 94, 58, 255]
                    };
                    c.set(px, py, col);
                    continue;
                }
            }

            // Cara derecha (sombreada fría)
            if x >= cx && x <= cx + half_w {
                let t = (x - cx) / half_w; // 0 en arista central -> 1 en esquina derecha
                let edge_top = mid_y - t * half_h;
                let edge_bot = edge_top + side_h;
                if y >= edge_top && y <= edge_bot {
                    let depth = y - edge_top;
                    let col_idx = ((x - cx) / 3.0) as i32;
                    let overhang = 6.5 + (hash2(col_idx + 23, 9) % 6) as f32;
                    let n = hash2(col_idx + 40, (depth / 3.0) as i32) % 10;
                    let col = if depth < overhang {
                        if depth < 2.5 {
                            [74, 162, 52, 255]
                        } else if n < 4 {
                            [54, 130, 38, 255]
                        } else {
                            [38, 98, 28, 255]
                        }
                    } else if n == 0 {
                        [124, 86, 56, 255]
                    } else if n < 4 {
                        [76, 48, 28, 255]
                    } else {
                        [98, 64, 38, 255]
                    };
                    c.set(px, py, col);
                }
            }
        }
    }

    // Contorno pixel-art oscuro cálido de 1px alrededor de la silueta del bloque
    let snapshot = c.data.clone();
    let wi = size as i32;
    for y in 1..(wi - 1) {
        for x in 1..(wi - 1) {
            if snapshot[y as usize * size + x as usize][3] == 0 {
                let touches = [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().any(|(dx, dy)| {
                    snapshot[(y + dy) as usize * size + (x + dx) as usize][3] > 0
                });
                if touches {
                    c.set(x, y, [24, 16, 11, 255]);
                }
            }
        }
    }

    c.into_color_image()
}

/// Genera el logotipo pixel-art 3D "VOX" tallado en piedra/crema y coronado con pasto y flores.
pub fn generate_vox_title_logo() -> ColorImage {
    // Rejilla lógica de 46×16 píxeles escalada 3× -> 138×48 píxeles ultra nítidos
    const PATTERN: [&str; 12] = [
        "###.......###..###########..####......####",
        "###.......###.#############.####......####",
        ".###.....###..####.....####..####....####.",
        ".###.....###..####.....####...####..####..",
        "..###...###...####.....####....########...",
        "..###...###...####.....####.....######....",
        "...###.###....####.....####.....######....",
        "...###.###....####.....####....########...",
        "....#####.....####.....####...####..####..",
        "....#####.....####.....####..####....####.",
        ".....###......#############.####......####",
        ".....###.......###########..####......####",
    ];

    let rows = PATTERN.len() as i32;
    let cols = PATTERN[0].len() as i32;
    let logical_w = cols + 8;
    let logical_h = rows + 7;
    let scale = 3usize;
    let mut c = PixelCanvas::new(logical_w as usize * scale, logical_h as usize * scale);

    let is_solid = |x: i32, y: i32| -> bool {
        if x < 0 || y < 0 || x >= cols || y >= rows {
            return false;
        }
        PATTERN[y as usize].as_bytes()[x as usize] == b'#'
    };

    let put_block = |canvas: &mut PixelCanvas, lx: i32, ly: i32, col: [u8; 4]| {
        canvas.fill_rect(
            lx * scale as i32,
            ly * scale as i32,
            scale as i32,
            scale as i32,
            col,
        );
    };

    let ox = 3;
    let oy = 3;

    // 1. Sombra proyectada y contorno oscuro de silueta
    for y in -1..=(rows + 2) {
        for x in -1..=(cols + 2) {
            let near_front = (-1..=1).any(|dy| (-1..=1).any(|dx| is_solid(x + dx, y + dy)));
            let near_extrude = is_solid(x - 2, y - 2) || is_solid(x - 1, y - 2) || is_solid(x - 2, y - 1);
            if near_front || near_extrude {
                put_block(&mut c, ox + x, oy + y, [22, 15, 10, 255]);
            }
        }
    }

    // 2. Extrusión 3D cálida de roble/piedra
    for y in 0..rows {
        for x in 0..cols {
            if is_solid(x, y) {
                put_block(&mut c, ox + x + 1, oy + y + 1, [82, 58, 38, 255]);
                put_block(&mut c, ox + x + 2, oy + y + 2, [58, 40, 26, 255]);
            }
        }
    }

    // 3. Cara frontal tallada en piedra-crema soleada + corona de pasto verde en bordes superiores
    for y in 0..rows {
        for x in 0..cols {
            if !is_solid(x, y) {
                continue;
            }
            let top_exposed = !is_solid(x, y - 1);
            let near_top = !is_solid(x, y - 2);
            let overhang_drop = near_top && hash2(x, 31).is_multiple_of(3);

            let col = if top_exposed {
                if x % 3 == 0 {
                    [162, 242, 110, 255]
                } else {
                    [124, 218, 76, 255]
                }
            } else if overhang_drop {
                [68, 162, 48, 255]
            } else {
                // Degradado de bloque de piedra-marfil soleado
                let t = y as f32 / (rows - 1) as f32;
                let base = lerp_rgb([252, 244, 218], [198, 174, 134], t);
                let seam = if (x + y * 3) % 7 == 0 { -10 } else { 0 };
                [
                    (base[0] as i32 + seam).clamp(0, 255) as u8,
                    (base[1] as i32 + seam).clamp(0, 255) as u8,
                    (base[2] as i32 + seam).clamp(0, 255) as u8,
                    255,
                ]
            };
            put_block(&mut c, ox + x, oy + y, col);
        }
    }

    // 4. Pequeñas florecillas creciendo sobre las letras V, O, X
    put_block(&mut c, ox + 1, oy - 1, [255, 248, 224, 255]);
    put_block(&mut c, ox + 19, oy - 1, [248, 206, 66, 255]);
    put_block(&mut c, ox + 39, oy - 1, [126, 206, 248, 255]);

    c.into_color_image()
}

/// Genera los 5 íconos pixel-art (`16×16`) de la barra lateral (cero emojis rotos).
pub fn generate_tab_icon(kind: SidebarIconKind) -> ColorImage {
    let mut c = PixelCanvas::new(16, 16);
    match kind {
        SidebarIconKind::Play => {
            // Mini bloque de pasto voxel brillante
            c.fill_rect(2, 2, 12, 12, [24, 16, 10, 255]);
            c.fill_rect(3, 3, 10, 4, [132, 224, 82, 255]);
            c.fill_rect(3, 3, 10, 1, [172, 246, 120, 255]);
            c.fill_rect(3, 7, 10, 6, [134, 92, 56, 255]);
            // Briznas colgantes
            for &(x, h) in &[(4, 2), (6, 3), (9, 2), (11, 3)] {
                c.fill_rect(x, 7, 1, h, [68, 164, 48, 255]);
            }
            // Piedritas en la tierra
            c.set(5, 10, [168, 126, 86, 255]);
            c.set(10, 11, [98, 66, 40, 255]);
        }
        SidebarIconKind::Worlds => {
            // Mini isla voxel flotante sobre agua azul
            c.fill_rect(3, 3, 10, 10, [24, 16, 10, 255]);
            c.fill_rect(4, 4, 8, 8, [68, 178, 204, 255]);
            // Continente verde esmeralda
            c.fill_rect(4, 5, 5, 3, [98, 198, 66, 255]);
            c.fill_rect(6, 7, 3, 2, [74, 164, 48, 255]);
            c.fill_rect(9, 8, 3, 3, [128, 218, 82, 255]);
            c.fill_rect(5, 4, 3, 1, [244, 248, 252, 255]); // Nube/polo
        }
        SidebarIconKind::Graphics => {
            // Sol dorado pixelado con rayos
            c.fill_rect(5, 5, 6, 6, [248, 194, 62, 255]);
            c.fill_rect(6, 6, 4, 4, [255, 236, 134, 255]);
            // Rayos cardinales y diagonales
            for &(rx, ry) in &[
                (7, 1), (8, 1), (7, 2), (8, 2),
                (7, 13), (8, 13), (7, 14), (8, 14),
                (1, 7), (2, 7), (1, 8), (2, 8),
                (13, 7), (14, 7), (13, 8), (14, 8),
                (3, 3), (12, 3), (3, 12), (12, 12),
            ] {
                c.set(rx, ry, [246, 186, 56, 255]);
            }
        }
        SidebarIconKind::Storage => {
            // Cofre de roble con herrajes y cerradura dorada
            c.fill_rect(1, 3, 14, 11, [24, 16, 10, 255]);
            c.fill_rect(2, 4, 12, 9, [152, 104, 58, 255]);
            c.fill_rect(2, 4, 12, 3, [178, 126, 74, 255]);
            // Tapa y borde oscuro
            c.fill_rect(2, 7, 12, 1, [68, 44, 24, 255]);
            // Herrajes metálicos laterales
            c.fill_rect(2, 4, 2, 9, [118, 114, 106, 255]);
            c.fill_rect(12, 4, 2, 9, [118, 114, 106, 255]);
            // Cerradura dorada central
            c.fill_rect(7, 6, 2, 3, [248, 206, 78, 255]);
        }
        SidebarIconKind::Console => {
            // Pergamino / tabla tallada con líneas de texto
            c.fill_rect(2, 1, 12, 14, [24, 16, 10, 255]);
            c.fill_rect(3, 2, 10, 12, [218, 202, 168, 255]);
            c.fill_rect(3, 2, 10, 2, [178, 154, 116, 255]);
            c.fill_rect(3, 12, 10, 2, [178, 154, 116, 255]);
            // Runas/líneas de log
            c.fill_rect(5, 5, 2, 1, [54, 146, 44, 255]);
            c.fill_rect(8, 5, 4, 1, [74, 58, 42, 255]);
            c.fill_rect(5, 7, 6, 1, [74, 58, 42, 255]);
            c.fill_rect(5, 9, 2, 1, [196, 128, 38, 255]);
            c.fill_rect(8, 9, 3, 1, [74, 58, 42, 255]);
        }
    }
    c.into_color_image()
}

/// Genera un ícono pixel-art (`16×16`) de dado tallado en marfil y madera.
pub fn generate_dice_icon() -> ColorImage {
    let mut c = PixelCanvas::new(16, 16);
    c.fill_rect(2, 2, 12, 12, [28, 20, 14, 255]);
    c.fill_rect(3, 3, 10, 10, [244, 232, 204, 255]);
    c.fill_rect(3, 3, 10, 2, [255, 250, 234, 255]);
    c.fill_rect(3, 11, 10, 2, [198, 178, 144, 255]);
    // 5 puntos del dado
    for &(px, py) in &[(5, 5), (10, 5), (7, 7), (5, 10), (10, 10)] {
        c.fill_rect(px, py, 2, 2, [58, 38, 24, 255]);
    }
    c.into_color_image()
}

/// Genera un emblema paisajístico pixel-art (`32×32`) por categoría de bioma para tarjetas de mundos.
pub fn generate_biome_crest_image(category: &str) -> ColorImage {
    let mut c = PixelCanvas::new(32, 32);

    let (sky_top, sky_bot, hill_hi, hill_mid, earth, accent) = match category {
        "Forest" | "Auto" => (
            [74, 156, 228],
            [184, 230, 244],
            [132, 224, 82],
            [72, 166, 52],
            [122, 84, 52],
            [248, 204, 72],
        ),
        "Highland" => (
            [92, 146, 224],
            [218, 210, 244],
            [174, 134, 218],
            [102, 166, 78],
            [114, 86, 62],
            [248, 220, 132],
        ),
        "Arid" => (
            [224, 144, 78],
            [248, 216, 152],
            [228, 156, 78],
            [196, 106, 52],
            [148, 66, 38],
            [255, 242, 186],
        ),
        "Coastal" => (
            [68, 166, 232],
            [182, 238, 246],
            [236, 222, 172],
            [56, 186, 204],
            [34, 132, 162],
            [252, 136, 118],
        ),
        "Frozen" => (
            [86, 134, 198],
            [206, 234, 248],
            [244, 250, 255],
            [168, 212, 236],
            [94, 126, 156],
            [255, 255, 255],
        ),
        "Volcanic" => (
            [58, 38, 44],
            [148, 68, 48],
            [88, 80, 78],
            [54, 48, 50],
            [38, 34, 38],
            [255, 136, 46],
        ),
        "Mystic" => (
            [36, 48, 86],
            [78, 124, 148],
            [86, 212, 174],
            [52, 132, 112],
            [68, 56, 82],
            [238, 116, 206],
        ),
        "Monumental" => (
            [84, 152, 218],
            [228, 216, 184],
            [188, 178, 154],
            [138, 130, 116],
            [98, 86, 72],
            [246, 198, 78],
        ),
        "Subterranean" => (
            [26, 24, 42],
            [52, 46, 78],
            [154, 114, 218],
            [78, 68, 102],
            [44, 38, 58],
            [98, 232, 218],
        ),
        _ => (
            [74, 156, 228],
            [184, 230, 244],
            [132, 224, 82],
            [72, 166, 52],
            [122, 84, 52],
            [248, 204, 72],
        ),
    };

    // Cielo
    for y in 0..32 {
        let t = y as f32 / 22.0;
        let col = lerp_rgb(sky_top, sky_bot, t);
        c.fill_rect(0, y, 32, 1, col);
    }

    // Sol o cristal en el cielo
    c.fill_rect(22, 5, 5, 5, [accent[0], accent[1], accent[2], 255]);

    // Silueta voxel del terreno
    for bx in (0..32).step_by(4) {
        let ridge = 18 + ((bx as f32 * 0.25).sin() * 4.0).round() as i32;
        for y in ridge..32 {
            let d = y - ridge;
            let col = if d < 2 {
                [hill_hi[0], hill_hi[1], hill_hi[2], 255]
            } else if d < 5 {
                [hill_mid[0], hill_mid[1], hill_mid[2], 255]
            } else {
                [earth[0], earth[1], earth[2], 255]
            };
            c.fill_rect(bx, y, 4, 1, col);
        }
    }

    // Detalle emblemático central
    match category {
        "Forest" | "Auto" | "Highland" => {
            c.fill_rect(9, 13, 2, 7, [238, 232, 220, 255]);
            c.fill_rect(6, 9, 8, 5, [hill_mid[0], hill_mid[1], hill_mid[2], 255]);
            c.fill_rect(7, 8, 6, 2, [hill_hi[0], hill_hi[1], hill_hi[2], 255]);
        }
        "Volcanic" => {
            c.fill_rect(12, 22, 8, 3, [accent[0], accent[1], accent[2], 255]);
            c.fill_rect(14, 23, 4, 2, [255, 228, 122, 255]);
        }
        "Monumental" => {
            c.fill_rect(11, 9, 3, 12, [hill_hi[0], hill_hi[1], hill_hi[2], 255]);
            c.fill_rect(18, 9, 3, 12, [hill_mid[0], hill_mid[1], hill_mid[2], 255]);
            c.fill_rect(10, 8, 12, 3, [hill_hi[0], hill_hi[1], hill_hi[2], 255]);
        }
        "Mystic" | "Subterranean" => {
            c.fill_rect(10, 14, 2, 6, [218, 212, 224, 255]);
            c.fill_rect(7, 11, 8, 4, [accent[0], accent[1], accent[2], 255]);
        }
        _ => {}
    }

    // Marco tallado interior de 1px
    for i in 0..32 {
        c.set(i, 0, [24, 16, 10, 255]);
        c.set(i, 31, [24, 16, 10, 255]);
        c.set(0, i, [24, 16, 10, 255]);
        c.set(31, i, [24, 16, 10, 255]);
    }

    c.into_color_image()
}

/// Guarda un `egui::ColorImage` RGBA8 en un archivo PNG usando el crate `png`.
pub fn save_color_image_png(path: &std::path::Path, image: &ColorImage) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("No se pudo crear directorio {}: {e}", parent.display()))?;
    }
    let file = std::fs::File::create(path)
        .map_err(|e| format!("No se pudo crear archivo {}: {e}", path.display()))?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, image.width() as u32, image.height() as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| format!("Error escribiendo cabecera PNG: {e}"))?;
    png_writer
        .write_image_data(image.as_raw())
        .map_err(|e| format!("Error escribiendo píxeles PNG: {e}"))?;
    Ok(())
}
