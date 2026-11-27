//! Arte procedural pixel-voxel pictórico (`640×380`), emblema "VOX" y widgets táctiles
//! de madera de roble, piedra tallada y pasto esmeralda para el Vox Launcher (`eframe 0.31`).

use egui::{
    Align2, Color32, ColorImage, CornerRadius, FontId, Margin, Painter, Pos2, Rect, Response,
    Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, TextureWrapMode, Ui, Vec2,
};
use vox_core::{BiomeId, DimensionId, GraphicsPreset};
use vox_ui::paint_voxel_icon;
use vox_ui::theme::{
    biome_signature_voxel, dimension_accent_color, dimension_signature_voxel, dimension_subtitle_es,
};

/// Resolución nativa del lienzo pictórico hero (`640×380`).
pub const HERO_ART_WIDTH: usize = 640;
pub const HERO_ART_HEIGHT: usize = 380;

/// Paleta orgánica de pradera soleada, roble cálido, piedra tallada y musgo
/// (armonizada con `vox_ui::VoxPalette`, cero neón SaaS).
pub struct MeadowPalette;

impl MeadowPalette {
    // Madera de roble y nogal cálido
    pub const OAK_BARK: Color32 = Color32::from_rgb(18, 13, 9);
    pub const OAK_WARM: Color32 = Color32::from_rgb(86, 60, 36);
    pub const OAK_LIGHT: Color32 = Color32::from_rgb(138, 102, 66);

    // Piedra tallada y tierra cálida (superficies flotantes y tarjetas)
    pub const STONE_DEEP: Color32 = Color32::from_rgb(23, 19, 15);
    pub const STONE_DARK: Color32 = Color32::from_rgb(33, 27, 22);
    pub const STONE_BEVEL_HI: Color32 = Color32::from_rgb(112, 94, 72);

    // Superficies translúcidas cálidas sobre el paisaje hero (premultiplicadas const)
    pub const HEADER_GLASS: Color32 = Color32::from_rgba_premultiplied(21, 16, 12, 218);
    pub const DOCK_GLASS: Color32 = Color32::from_rgba_premultiplied(26, 20, 16, 236);
    pub const PANEL_GLASS: Color32 = Color32::from_rgba_premultiplied(29, 23, 19, 238);
    pub const CARD_GLASS: Color32 = Color32::from_rgba_premultiplied(41, 34, 28, 234);
    pub const VIEW_DIM_VEIL: Color32 = Color32::from_rgba_premultiplied(11, 9, 7, 172);

    // Pasto esmeralda y musgo del bosque
    pub const GRASS_SUNLIT: Color32 = Color32::from_rgb(148, 232, 104);
    pub const GRASS_BRIGHT: Color32 = Color32::from_rgb(92, 194, 68);
    pub const GRASS_BODY: Color32 = Color32::from_rgb(70, 162, 56);
    pub const GRASS_MOSS_LIP: Color32 = Color32::from_rgb(34, 82, 28);
    pub const MOSS_DARK_BG: Color32 = Color32::from_rgb(36, 68, 30);
    pub const MOSS_TEXT: Color32 = Color32::from_rgb(154, 230, 118);

    // Oro solar, pergamino cálido y terracota
    pub const SUN_GOLD: Color32 = Color32::from_rgb(244, 198, 84);
    pub const CREAM_TEXT: Color32 = Color32::from_rgb(245, 238, 224);
    pub const PARCHMENT_TEXT: Color32 = Color32::from_rgb(204, 190, 166);
    pub const MUTED_EARTH: Color32 = Color32::from_rgb(148, 132, 110);

    pub const TERRACOTTA_HI: Color32 = Color32::from_rgb(198, 96, 78);
    pub const TERRACOTTA_BODY: Color32 = Color32::from_rgb(142, 56, 45);
    pub const TERRACOTTA_LIP: Color32 = Color32::from_rgb(78, 28, 22);
    pub const TERRACOTTA_TEXT: Color32 = Color32::from_rgb(244, 148, 134);
}

/// Caché de texturas procedurales generadas una sola vez al arrancar el Launcher.
pub struct LauncherArt {
    pub meadow_hero: TextureHandle,
    pub grass_trim: TextureHandle,
    pub grass_emblem: TextureHandle,
    pub vox_title: TextureHandle,
    pub dice_icon: TextureHandle,
}

impl LauncherArt {
    pub fn build(ctx: &egui::Context) -> Self {
        let nearest_clamp = TextureOptions {
            magnification: egui::TextureFilter::Nearest,
            minification: egui::TextureFilter::Linear,
            wrap_mode: TextureWrapMode::ClampToEdge,
            mipmap_mode: None,
        };
        let hero_opts = TextureOptions {
            magnification: egui::TextureFilter::Linear,
            minification: egui::TextureFilter::Linear,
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
            "vox_launcher_meadow_hero_v3_r2",
            generate_meadow_hero_image(HERO_ART_WIDTH, HERO_ART_HEIGHT),
            hero_opts,
        );
        let grass_trim = ctx.load_texture(
            "vox_launcher_grass_trim_v3",
            generate_grass_trim_image(96, 16),
            nearest_repeat,
        );
        let grass_emblem = ctx.load_texture(
            "vox_launcher_grass_emblem_v3",
            generate_grass_block_emblem(64),
            nearest_clamp,
        );
        let vox_title = ctx.load_texture(
            "vox_launcher_vox_title_v3",
            generate_vox_title_logo(),
            nearest_clamp,
        );
        let dice_icon = ctx.load_texture(
            "vox_dice_icon_v3",
            generate_dice_icon(),
            nearest_clamp,
        );

        Self {
            meadow_hero,
            grass_trim,
            grass_emblem,
            vox_title,
            dice_icon,
        }
    }
}

/// Aplica el tema orgánico compartido `vox_ui::apply_vox_theme` y ajusta detalles del lanzador.
pub fn apply_launcher_meadow_theme(ctx: &egui::Context) {
    vox_ui::apply_vox_theme(ctx);

    let mut style = (*ctx.style()).clone();
    style.visuals.panel_fill = MeadowPalette::STONE_DARK;
    style.visuals.extreme_bg_color = MeadowPalette::STONE_DEEP;
    style.spacing.item_spacing = Vec2::new(8.0, 6.5);
    ctx.set_style(style);
}

/// Color natural cálido por categoría de bioma.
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

/// Etiqueta de categoría en español para agrupar los 24 biomas.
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
//  Utilidades de Imagen, Encabezado Minimalista y Paneles Translúcidos
// ============================================================================

/// Pinta una textura cubriendo `dest` sin deformar su relación de aspecto (modo *cover*).
pub fn paint_cover_image(painter: &Painter, tex: &TextureHandle, dest: Rect, tint: Color32) {
    let tex_sz = tex.size_vec2();
    if tex_sz.x <= 0.0 || tex_sz.y <= 0.0 || dest.width() <= 0.0 || dest.height() <= 0.0 {
        return;
    }
    let tex_aspect = tex_sz.x / tex_sz.y;
    let dst_aspect = dest.width() / dest.height();

    let uv = if dst_aspect > tex_aspect {
        let visible_h = tex_aspect / dst_aspect;
        let top = (1.0 - visible_h) * 0.46;
        Rect::from_min_max(
            Pos2::new(0.0, top),
            Pos2::new(1.0, (top + visible_h).min(1.0)),
        )
    } else {
        let visible_w = dst_aspect / tex_aspect;
        let left = (1.0 - visible_w) * 0.5;
        Rect::from_min_max(
            Pos2::new(left, 0.0),
            Pos2::new((left + visible_w).min(1.0), 1.0),
        )
    };

    painter.image(tex.id(), dest, uv, tint);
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
    let tile_world_w = height * (96.0 / 16.0);
    let uv_max_x = width / tile_world_w;
    let strip_rect = Rect::from_min_max(Pos2::new(x0, y_top), Pos2::new(x1, y_top + height));
    painter.image(
        grass_trim.id(),
        strip_rect,
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(uv_max_x, 1.0)),
        Color32::WHITE,
    );
}

/// Pinta el fondo del encabezado superior minimalista de roble/piedra coronado con pasto delicado.
pub fn paint_top_header_bar(painter: &Painter, rect: Rect, grass_trim: &TextureHandle) {
    painter.rect_filled(
        Rect::from_min_max(
            Pos2::new(rect.min.x, rect.max.y),
            Pos2::new(rect.max.x, rect.max.y + 8.0),
        ),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(12, 10, 8, 52),
    );
    painter.rect_filled(rect, CornerRadius::ZERO, MeadowPalette::HEADER_GLASS);

    painter.line_segment(
        [
            Pos2::new(rect.min.x, rect.max.y - 1.5),
            Pos2::new(rect.max.x, rect.max.y - 1.5),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(146, 112, 72, 95)),
    );
    painter.line_segment(
        [
            Pos2::new(rect.min.x, rect.max.y - 0.5),
            Pos2::new(rect.max.x, rect.max.y - 0.5),
        ],
        Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
    );

    paint_tiled_grass_trim(painter, grass_trim, rect.min.x, rect.max.x, rect.min.y, 11.0);
}

/// Pinta biseles 3D tallados alrededor de un rectángulo.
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
        CornerRadius::same(4),
        Stroke::new(1.0_f32, outer),
        StrokeKind::Outside,
    );
    let inset = rect.shrink(thickness * 0.5);
    painter.line_segment(
        [
            Pos2::new(inset.min.x + 2.0, inset.min.y),
            Pos2::new(inset.max.x - 2.0, inset.min.y),
        ],
        Stroke::new(thickness, hi),
    );
    painter.line_segment(
        [
            Pos2::new(inset.min.x, inset.min.y + 2.0),
            Pos2::new(inset.min.x, inset.max.y - 2.0),
        ],
        Stroke::new(thickness, hi),
    );
    painter.line_segment(
        [
            Pos2::new(inset.min.x + 2.0, inset.max.y),
            Pos2::new(inset.max.x - 2.0, inset.max.y),
        ],
        Stroke::new(thickness, lo),
    );
    painter.line_segment(
        [
            Pos2::new(inset.max.x, inset.min.y + 2.0),
            Pos2::new(inset.max.x, inset.max.y - 2.0),
        ],
        Stroke::new(thickness, lo),
    );
}

/// Contenedor flotante translúcido de piedra y roble coronado con pasto (para Mundos y Ajustes).
pub fn draw_translucent_panel_card<R>(
    ui: &mut Ui,
    grass_trim: &TextureHandle,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    let mut inner_ret = None;
    let resp = egui::Frame::new()
        .fill(MeadowPalette::PANEL_GLASS)
        .inner_margin(Margin {
            left: 22,
            right: 22,
            top: 22,
            bottom: 20,
        })
        .corner_radius(CornerRadius::same(6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            inner_ret = Some(add_contents(ui));
        });

    let rect = resp.response.rect;
    let p = ui.painter();
    p.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(134, 106, 74, 155)),
        StrokeKind::Inside,
    );
    p.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );
    paint_tiled_grass_trim(
        p,
        grass_trim,
        rect.min.x + 2.0,
        rect.max.x - 2.0,
        rect.min.y - 2.0,
        13.0,
    );

    inner_ret.expect("panel closure always runs")
}

/// Tarjeta interna cálida de piedra tallada con borde suave y respiración generosa.
pub fn draw_carved_stone_card<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let mut inner_ret = None;
    let resp = egui::Frame::new()
        .fill(MeadowPalette::CARD_GLASS)
        .inner_margin(Margin::symmetric(14, 12))
        .corner_radius(CornerRadius::same(5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            inner_ret = Some(add_contents(ui));
        });

    let rect = resp.response.rect;
    let p = ui.painter();
    p.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(116, 96, 74, 130)),
        StrokeKind::Inside,
    );
    p.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );

    inner_ret.expect("card closure always runs")
}

// ============================================================================
//  Widgets Minimalistas y Táctiles (Píldoras de Navegación, Dock y Botón Jugar)
// ============================================================================

/// Píldora limpia y elegante para los 3 apartados del encabezado (`Jugar` | `Mundos` | `Ajustes`).
pub fn top_nav_pill(ui: &mut Ui, label: &str, active: bool) -> Response {
    let font = FontId::proportional(14.5);
    let size = Vec2::new(96.0, 34.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();

    let p = ui.painter();
    if active {
        p.rect_filled(
            rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(64, 118, 50, 175),
        );
        p.rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(154, 232, 114, 185)),
            StrokeKind::Inside,
        );
        let bar = Rect::from_min_max(
            Pos2::new(rect.min.x + 16.0, rect.max.y - 3.0),
            Pos2::new(rect.max.x - 16.0, rect.max.y - 1.0),
        );
        p.rect_filled(bar, CornerRadius::same(1), MeadowPalette::GRASS_SUNLIT);
    } else if hovered {
        p.rect_filled(
            rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(88, 66, 44, 125),
        );
        p.rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(152, 120, 82, 110)),
            StrokeKind::Inside,
        );
    }

    let text_col = if active {
        Color32::WHITE
    } else if hovered {
        MeadowPalette::CREAM_TEXT
    } else {
        MeadowPalette::PARCHMENT_TEXT
    };

    p.text(
        rect.center() + Vec2::new(0.0, 1.0),
        Align2::CENTER_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(130),
    );
    p.text(rect.center(), Align2::CENTER_CENTER, label, font, text_col);
    resp
}

/// Sub-pestaña tranquila para las secciones internas de `Ajustes`.
pub fn sub_tab_pill(ui: &mut Ui, label: &str, active: bool) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new((galley.size().x + 26.0).max(90.0), 30.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();

    let p = ui.painter();
    let (fill, stroke, text_col) = if active {
        (
            MeadowPalette::MOSS_DARK_BG,
            Stroke::new(1.2_f32, MeadowPalette::GRASS_BRIGHT),
            Color32::WHITE,
        )
    } else if hovered {
        (
            Color32::from_rgb(64, 50, 38),
            Stroke::new(1.0_f32, MeadowPalette::OAK_LIGHT),
            MeadowPalette::CREAM_TEXT,
        )
    } else {
        (
            Color32::from_rgb(38, 31, 25),
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(104, 86, 66, 110)),
            MeadowPalette::PARCHMENT_TEXT,
        )
    };

    p.rect_filled(rect, CornerRadius::same(5), fill);
    p.rect_stroke(rect, CornerRadius::same(5), stroke, StrokeKind::Inside);
    p.text(rect.center(), Align2::CENTER_CENTER, label, font, text_col);
    resp
}

/// Chip interactivo de mundo activo en el Dock de `Jugar` (hacer clic abre `Mundos`).
pub fn world_selector_chip(
    ui: &mut Ui,
    art: &LauncherArt,
    world_name: &str,
    start_biome: Option<BiomeId>,
    start_dimension: DimensionId,
    width: f32,
) -> Response {
    let ctx = ui.ctx().clone();
    let size = Vec2::new(width, 58.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();
    let pressed = resp.is_pointer_button_down_on();
    let draw = rect.translate(Vec2::new(0.0, if pressed { 1.5 } else { 0.0 }));

    let p = ui.painter();
    let (fill, border) = if hovered {
        (
            Color32::from_rgba_unmultiplied(62, 48, 35, 240),
            MeadowPalette::SUN_GOLD,
        )
    } else {
        (
            Color32::from_rgba_unmultiplied(44, 35, 27, 236),
            Color32::from_rgba_unmultiplied(126, 100, 70, 165),
        )
    };

    p.rect_filled(draw, CornerRadius::same(6), fill);
    p.rect_stroke(
        draw,
        CornerRadius::same(6),
        Stroke::new(1.2_f32, border),
        StrokeKind::Inside,
    );
    p.rect_stroke(
        draw,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );

    let icon_box = Rect::from_center_size(
        Pos2::new(draw.min.x + 29.0, draw.center().y),
        Vec2::splat(36.0),
    );
    p.rect_filled(icon_box, CornerRadius::same(5), MeadowPalette::STONE_DEEP);
    p.rect_stroke(
        icon_box,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(108, 86, 62, 120)),
        StrokeKind::Inside,
    );
    let icon_inner = icon_box.shrink(3.5);
    if start_dimension != DimensionId::Overworld {
        paint_voxel_icon(
            &ctx,
            p,
            icon_inner,
            dimension_signature_voxel(start_dimension),
        );
    } else if let Some(biome) = start_biome {
        paint_voxel_icon(&ctx, p, icon_inner, biome_signature_voxel(biome));
    } else {
        p.image(
            art.grass_emblem.id(),
            icon_inner,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    }

    let text_x = icon_box.max.x + 11.0;
    let max_text_w = (draw.max.x - text_x - 24.0).max(60.0);
    let world_clipped = truncate_for_width(p, world_name, FontId::proportional(15.0), max_text_w);
    p.text(
        Pos2::new(text_x, draw.center().y - 9.0),
        Align2::LEFT_CENTER,
        world_clipped,
        FontId::proportional(15.0),
        MeadowPalette::CREAM_TEXT,
    );

    let sub_text = if start_dimension != DimensionId::Overworld {
        format!(
            "{} · {}",
            start_dimension.display_name(),
            dimension_subtitle_es(start_dimension)
        )
    } else if let Some(b) = start_biome {
        b.display_name().to_string()
    } else {
        "Overworld · Pradera".to_string()
    };
    let sub_clipped = truncate_for_width(p, &sub_text, FontId::proportional(11.5), max_text_w);
    let sub_col = if start_dimension != DimensionId::Overworld {
        dimension_accent_color(start_dimension)
    } else if hovered {
        MeadowPalette::MOSS_TEXT
    } else {
        MeadowPalette::MUTED_EARTH
    };
    p.text(
        Pos2::new(text_x, draw.center().y + 10.0),
        Align2::LEFT_CENTER,
        sub_clipped,
        FontId::proportional(11.5),
        sub_col,
    );

    let chev_x = draw.max.x - 14.0;
    let chev_y = draw.center().y;
    let chev_col = if hovered {
        MeadowPalette::SUN_GOLD
    } else {
        MeadowPalette::MUTED_EARTH
    };
    p.line_segment(
        [
            Pos2::new(chev_x - 3.0, chev_y - 4.5),
            Pos2::new(chev_x + 2.0, chev_y),
        ],
        Stroke::new(1.8_f32, chev_col),
    );
    p.line_segment(
        [
            Pos2::new(chev_x + 2.0, chev_y),
            Pos2::new(chev_x - 3.0, chev_y + 4.5),
        ],
        Stroke::new(1.8_f32, chev_col),
    );

    resp.on_hover_text("Cambiar o crear mundo en Mundos")
}

/// Píldoras táctiles para elegir la Dimensión inicial (`Overworld` | `Aetherium` | `Umbra`)
/// en 1 clic desde `Jugar` o `Mundos`.
pub fn dimension_pill_selector(ui: &mut Ui, current: DimensionId) -> Option<DimensionId> {
    let ctx = ui.ctx().clone();
    let mut picked = None;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        for dim in DimensionId::ALL {
            let selected = current == dim;
            let accent = dimension_accent_color(dim);
            let font = FontId::proportional(12.2);
            let label = dim.display_name();
            let text_w = ui
                .painter()
                .layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE)
                .size()
                .x;
            let size = Vec2::new((text_w + 31.0).max(70.0), 26.0);
            let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click());
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            let hovered = resp.hovered();

            let p = ui.painter();
            let (fill, stroke, text_col) = if selected {
                (
                    Color32::from_rgba_unmultiplied(46, 54, 42, 235),
                    Stroke::new(1.3_f32, accent),
                    Color32::WHITE,
                )
            } else if hovered {
                (
                    Color32::from_rgb(66, 52, 38),
                    Stroke::new(1.0_f32, MeadowPalette::SUN_GOLD),
                    MeadowPalette::CREAM_TEXT,
                )
            } else {
                (
                    Color32::from_rgba_unmultiplied(32, 26, 20, 215),
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(110, 90, 68, 120)),
                    MeadowPalette::PARCHMENT_TEXT,
                )
            };

            p.rect_filled(rect, CornerRadius::same(5), fill);
            p.rect_stroke(rect, CornerRadius::same(5), stroke, StrokeKind::Inside);

            let icon_rect = Rect::from_center_size(
                Pos2::new(rect.min.x + 14.0, rect.center().y),
                Vec2::splat(16.0),
            );
            paint_voxel_icon(&ctx, p, icon_rect, dimension_signature_voxel(dim));

            p.text(
                Pos2::new(icon_rect.max.x + 5.0, rect.center().y),
                Align2::LEFT_CENTER,
                label,
                font,
                text_col,
            );

            let tip = format!("{} — {}", dim.display_name(), dimension_subtitle_es(dim));
            if resp.on_hover_text(tip).clicked() {
                picked = Some(dim);
            }
        }
    });

    picked
}

/// Selector limpio de 3 botones de calidad (`Fluido` | `Equilibrado` | `Épico`)
/// mapeado a `Low` / `High` / `Ultra` (manteniendo `Medium`/`Extreme` en `Ajustes`).
pub fn quality_segment_selector(ui: &mut Ui, current: GraphicsPreset) -> Option<GraphicsPreset> {
    const OPTIONS: [(GraphicsPreset, &str, &str); 3] = [
        (
            GraphicsPreset::Low,
            "Fluido",
            "Low — Máximos FPS en cualquier portátil o GPU integrada (sin RTGI ni sombras DDA).",
        ),
        (
            GraphicsPreset::High,
            "Equilibrado",
            "High — 4x MSAA, sombras solares DDA, Probe RTGI de 2 rebotes y agua cristalina.",
        ),
        (
            GraphicsPreset::Ultra,
            "Épico",
            "Ultra — Máximo detalle con distancia extendida, God-Rays volumétricos y Bloom.",
        ),
    ];

    let is_medium = current == GraphicsPreset::Medium;
    let is_extreme = current == GraphicsPreset::Extreme;
    let mut picked = None;

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Calidad visual")
                    .size(11.5)
                    .color(MeadowPalette::PARCHMENT_TEXT),
            );
            if is_medium || is_extreme {
                let badge_lbl = if is_medium {
                    "Medio (Ajustes)"
                } else {
                    "Extremo (Ajustes)"
                };
                ui.label(
                    egui::RichText::new(format!("•  {badge_lbl}"))
                        .size(11.0)
                        .strong()
                        .color(MeadowPalette::SUN_GOLD),
                );
            }
        });

        let seg_frame = egui::Frame::new()
            .fill(MeadowPalette::STONE_DEEP)
            .stroke(Stroke::new(
                1.0_f32,
                Color32::from_rgba_unmultiplied(112, 92, 68, 130),
            ))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::same(4));

        seg_frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (preset, label, tip) in OPTIONS {
                    let selected = current == preset
                        || (is_medium && preset == GraphicsPreset::High)
                        || (is_extreme && preset == GraphicsPreset::Ultra);
                    let custom_sub = (is_medium && preset == GraphicsPreset::High)
                        || (is_extreme && preset == GraphicsPreset::Ultra);
                    let font = FontId::proportional(13.0);
                    let btn_w = match preset {
                        GraphicsPreset::Low => 86.0,
                        GraphicsPreset::High => 112.0,
                        _ => 94.0,
                    };
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(btn_w, 32.0), Sense::click());
                    let hovered = resp.hovered();

                    let p = ui.painter();
                    let (fill, stroke, text_col) = if selected {
                        (
                            MeadowPalette::MOSS_DARK_BG,
                            Stroke::new(
                                1.2_f32,
                                if custom_sub {
                                    MeadowPalette::SUN_GOLD
                                } else {
                                    MeadowPalette::GRASS_BRIGHT
                                },
                            ),
                            Color32::WHITE,
                        )
                    } else if hovered {
                        (
                            Color32::from_rgb(66, 51, 36),
                            Stroke::new(1.0_f32, MeadowPalette::OAK_LIGHT),
                            MeadowPalette::CREAM_TEXT,
                        )
                    } else {
                        (
                            Color32::TRANSPARENT,
                            Stroke::NONE,
                            MeadowPalette::PARCHMENT_TEXT,
                        )
                    };

                    p.rect_filled(rect, CornerRadius::same(4), fill);
                    if stroke != Stroke::NONE {
                        p.rect_stroke(rect, CornerRadius::same(4), stroke, StrokeKind::Inside);
                    }
                    p.text(rect.center(), Align2::CENTER_CENTER, label, font, text_col);

                    if resp.on_hover_text(tip).clicked() {
                        picked = Some(preset);
                    }
                }
            });
        });
    });

    picked
}

/// Botón monumental 3D de Pasto Esmeralda — acción principal inconfundible ("▶ JUGAR").
pub fn hero_grass_play_button(
    ui: &mut Ui,
    size: Vec2,
    running: bool,
    enabled: bool,
) -> Response {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = enabled && resp.hovered();
    let pressed = enabled && resp.is_pointer_button_down_on();

    let p = ui.painter();

    p.rect_filled(
        rect.expand(1.5).translate(Vec2::new(0.0, 3.0)),
        CornerRadius::same(7),
        Color32::from_black_alpha(150),
    );

    let lip_h = if pressed { 2.5 } else { 6.0 };
    let press_dy = if pressed { 3.5 } else { 0.0 };

    let base_rect = Rect::from_min_max(Pos2::new(rect.min.x, rect.min.y + press_dy), rect.max);
    let face_rect = Rect::from_min_max(
        base_rect.min,
        Pos2::new(
            base_rect.max.x,
            (base_rect.max.y - lip_h).max(base_rect.min.y + 8.0),
        ),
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
            Color32::from_rgb(104, 214, 74),
            Color32::from_rgb(64, 166, 48),
            Color32::from_rgb(186, 248, 128),
            Color32::from_rgb(245, 224, 130),
        )
    } else {
        (
            MeadowPalette::GRASS_MOSS_LIP,
            Color32::from_rgb(84, 192, 62),
            Color32::from_rgb(52, 146, 40),
            MeadowPalette::GRASS_SUNLIT,
            MeadowPalette::OAK_BARK,
        )
    };

    p.rect_filled(base_rect, CornerRadius::same(6), lip_col);
    p.rect_filled(face_rect, CornerRadius::same(6), body_bot);
    let upper_half = Rect::from_min_max(
        face_rect.min,
        Pos2::new(
            face_rect.max.x,
            face_rect.min.y + face_rect.height() * 0.52,
        ),
    );
    p.rect_filled(
        upper_half,
        CornerRadius {
            nw: 6,
            ne: 6,
            sw: 0,
            se: 0,
        },
        body_top,
    );

    let highlight_rect = Rect::from_min_max(
        Pos2::new(face_rect.min.x + 3.0, face_rect.min.y + 1.5),
        Pos2::new(face_rect.max.x - 3.0, face_rect.min.y + 4.5),
    );
    p.rect_filled(highlight_rect, CornerRadius::same(2), top_highlight);

    if !running && enabled {
        let tuft_col = if hovered {
            Color32::from_rgb(154, 238, 102)
        } else {
            Color32::from_rgb(112, 210, 78)
        };
        let deep_col = Color32::from_rgb(42, 118, 32);
        let mut x = face_rect.min.x + 12.0;
        let mut idx = 0usize;
        while x < face_rect.max.x - 14.0 {
            let h = if idx.is_multiple_of(3) { 4.0 } else { 2.5 };
            p.rect_filled(
                Rect::from_min_size(Pos2::new(x, face_rect.min.y + 4.5), Vec2::new(3.5, h)),
                CornerRadius::ZERO,
                tuft_col,
            );
            p.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x + 7.0, face_rect.max.y - 4.0),
                    Vec2::new(3.5, 4.0),
                ),
                CornerRadius::ZERO,
                deep_col,
            );
            x += 20.0;
            idx += 1;
        }
    }

    p.rect_stroke(
        base_rect,
        CornerRadius::same(6),
        Stroke::new(1.8_f32, border_col),
        StrokeKind::Outside,
    );

    let center = face_rect.center();
    let label = if running { "JUGANDO" } else { "JUGAR" };
    let font = FontId::proportional(21.0);

    if running {
        let dot_c = Pos2::new(center.x - 56.0, center.y);
        p.circle_filled(
            dot_c,
            6.5,
            Color32::from_rgba_unmultiplied(154, 245, 116, 75),
        );
        p.circle_filled(dot_c, 4.0, MeadowPalette::GRASS_SUNLIT);
        p.text(
            Pos2::new(center.x + 10.0, center.y + 1.8),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_rgb(16, 44, 14),
        );
        p.text(
            Pos2::new(center.x + 10.0, center.y),
            Align2::CENTER_CENTER,
            label,
            font,
            MeadowPalette::CREAM_TEXT,
        );
    } else {
        let tri_cx = center.x - 46.0;
        let tri_cy = center.y;
        let shadow_tri = vec![
            Pos2::new(tri_cx - 6.0, tri_cy - 8.5 + 1.8),
            Pos2::new(tri_cx + 9.0, tri_cy + 1.8),
            Pos2::new(tri_cx - 6.0, tri_cy + 8.5 + 1.8),
        ];
        let main_tri = vec![
            Pos2::new(tri_cx - 6.0, tri_cy - 8.5),
            Pos2::new(tri_cx + 9.0, tri_cy),
            Pos2::new(tri_cx - 6.0, tri_cy + 8.5),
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
            Pos2::new(center.x + 13.0, center.y + 1.8),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_rgb(18, 52, 16),
        );
        p.text(
            Pos2::new(center.x + 13.0, center.y),
            Align2::CENTER_CENTER,
            label,
            font,
            Color32::from_rgb(255, 253, 242),
        );
    }

    resp
}

/// Botón compacto de pasto esmeralda 3D (para Crear Mundo y Jugar mundo guardado).
pub fn grass_action_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new((galley.size().x + 26.0).max(86.0), 32.0);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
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
            Color32::from_rgb(90, 196, 64),
            Color32::from_rgb(164, 242, 118),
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

    p.rect_filled(draw, CornerRadius::same(5), lip);
    p.rect_filled(face, CornerRadius::same(5), body);
    p.line_segment(
        [
            Pos2::new(face.min.x + 3.0, face.min.y + 1.3),
            Pos2::new(face.max.x - 3.0, face.min.y + 1.3),
        ],
        Stroke::new(1.8_f32, top),
    );
    p.rect_stroke(
        draw,
        CornerRadius::same(5),
        Stroke::new(1.1_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );

    p.text(
        face.center() + Vec2::new(0.0, 1.0),
        Align2::CENTER_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(140),
    );
    p.text(face.center(), Align2::CENTER_CENTER, label, font, txt);
    resp
}

/// Botón tallado de roble cálido.
pub fn oak_button(ui: &mut Ui, label: &str, selected: bool) -> Response {
    let font = FontId::proportional(12.5);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new((galley.size().x + 22.0).max(68.0), 30.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();
    let pressed = resp.is_pointer_button_down_on();

    let dy = if pressed { 1.5 } else { 0.0 };
    let draw = rect.translate(Vec2::new(0.0, dy));
    let p = ui.painter();

    let (fill, stroke, text_col) = if selected {
        (
            MeadowPalette::MOSS_DARK_BG,
            Stroke::new(1.3_f32, MeadowPalette::SUN_GOLD),
            Color32::WHITE,
        )
    } else if hovered {
        (
            Color32::from_rgb(104, 74, 46),
            Stroke::new(1.2_f32, MeadowPalette::OAK_LIGHT),
            Color32::WHITE,
        )
    } else {
        (
            Color32::from_rgb(76, 54, 34),
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(136, 102, 66, 145)),
            MeadowPalette::CREAM_TEXT,
        )
    };

    p.rect_filled(draw, CornerRadius::same(5), fill);
    p.rect_stroke(draw, CornerRadius::same(5), stroke, StrokeKind::Inside);
    p.rect_stroke(
        draw,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );

    p.text(
        draw.center() + Vec2::new(0.0, 1.0),
        Align2::CENTER_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(135),
    );
    p.text(draw.center(), Align2::CENTER_CENTER, label, font, text_col);
    resp
}

/// Botón compacto de terracota tallada para acciones destructivas o detener proceso.
pub fn terracotta_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let font = FontId::proportional(12.5);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new((galley.size().x + 22.0).max(74.0), 30.0);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = enabled && resp.hovered();
    let pressed = enabled && resp.is_pointer_button_down_on();

    let dy = if pressed { 1.5 } else { 0.0 };
    let draw = rect.translate(Vec2::new(0.0, dy));
    let p = ui.painter();

    let (fill, border, txt) = if !enabled {
        (
            Color32::from_rgb(56, 46, 42),
            Color32::from_rgb(76, 64, 58),
            MeadowPalette::MUTED_EARTH,
        )
    } else if hovered {
        (
            Color32::from_rgb(168, 68, 54),
            Color32::from_rgb(226, 122, 102),
            Color32::WHITE,
        )
    } else {
        (
            MeadowPalette::TERRACOTTA_BODY,
            MeadowPalette::TERRACOTTA_HI,
            MeadowPalette::CREAM_TEXT,
        )
    };

    p.rect_filled(draw, CornerRadius::same(5), fill);
    p.rect_stroke(
        draw,
        CornerRadius::same(5),
        Stroke::new(1.1_f32, border),
        StrokeKind::Inside,
    );
    p.rect_stroke(
        draw,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );
    p.text(
        draw.center() + Vec2::new(0.0, 1.0),
        Align2::CENTER_CENTER,
        label,
        font.clone(),
        Color32::from_black_alpha(145),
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
    p.rect_filled(draw, CornerRadius::same(5), fill);
    p.rect_stroke(
        draw,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, MeadowPalette::OAK_LIGHT),
        StrokeKind::Inside,
    );
    p.rect_stroke(
        draw,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
        StrokeKind::Outside,
    );
    p.image(
        icon.id(),
        draw.shrink(5.0),
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    resp.on_hover_text(tooltip)
}

/// Insignia compacta artesanal.
pub fn meadow_badge(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, fg.gamma_multiply(0.5)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(11.0).strong().color(fg));
        });
}

fn truncate_for_width(painter: &Painter, text: &str, font: FontId, max_w: f32) -> String {
    let full = painter.layout_no_wrap(text.to_string(), font.clone(), Color32::WHITE);
    if full.size().x <= max_w {
        return text.to_string();
    }
    let mut out = String::new();
    for ch in text.chars() {
        let mut candidate = out.clone();
        candidate.push(ch);
        candidate.push('…');
        if painter
            .layout_no_wrap(candidate, font.clone(), Color32::WHITE)
            .size()
            .x
            > max_w
        {
            break;
        }
        out.push(ch);
    }
    out.push('…');
    out
}

// ============================================================================
//  Animación Atmosférica en Vivo sobre el Paisaje Hero (60 FPS)
// ============================================================================

/// Dibuja nubes voxel esculpidas en paralaje, destellos luminosos en la bahía turquesa,
/// bruma suave de cascada, luciérnagas/polen dorado y latido cálido en el farol.
pub fn paint_animated_meadow_overlay(painter: &Painter, hero_rect: Rect, time_sec: f32) {
    let clipped = painter.with_clip_rect(hero_rect);
    let w = hero_rect.width();
    let h = hero_rect.height();

    // 1. Nubes voxel en capas suaves deslizándose con paralaje por el cielo alto
    struct CloudSpec {
        base_x: f32,
        y_frac: f32,
        speed: f32,
        scale: f32,
        blocks: &'static [(f32, f32, f32, f32)],
    }

    const CLOUDS: [CloudSpec; 5] = [
        CloudSpec {
            base_x: 0.42,
            y_frac: 0.13,
            speed: 0.0085,
            scale: 1.05,
            blocks: &[
                (0.0, 9.0, 98.0, 12.0),
                (14.0, 3.0, 62.0, 10.0),
                (30.0, 0.0, 30.0, 7.0),
                (64.0, 6.0, 26.0, 8.0),
            ],
        },
        CloudSpec {
            base_x: 0.82,
            y_frac: 0.10,
            speed: 0.011,
            scale: 0.85,
            blocks: &[
                (0.0, 7.0, 76.0, 10.0),
                (16.0, 1.0, 42.0, 9.0),
                (48.0, 4.0, 22.0, 7.0),
            ],
        },
        CloudSpec {
            base_x: 0.30,
            y_frac: 0.27,
            speed: 0.0055,
            scale: 0.72,
            blocks: &[(0.0, 5.0, 66.0, 9.0), (16.0, 0.0, 34.0, 7.0)],
        },
        CloudSpec {
            base_x: 0.68,
            y_frac: 0.24,
            speed: 0.0065,
            scale: 0.76,
            blocks: &[(0.0, 5.0, 60.0, 9.0), (14.0, 0.0, 30.0, 7.0)],
        },
        CloudSpec {
            base_x: 0.02,
            y_frac: 0.11,
            speed: 0.007,
            scale: 0.78,
            blocks: &[(0.0, 6.0, 72.0, 10.0), (18.0, 1.0, 34.0, 8.0)],
        },
    ];

    for cloud in &CLOUDS {
        let span = w + 260.0;
        let cx =
            hero_rect.min.x - 130.0 + ((cloud.base_x * span + time_sec * cloud.speed * span) % span);
        let cy = hero_rect.min.y + h * cloud.y_frac;
        let s = cloud.scale;

        // Base sombreada azul-lavanda suave
        for &(bx, by, bw, bh) in cloud.blocks {
            let r = Rect::from_min_size(
                Pos2::new(cx + bx * s, cy + (by + 3.0) * s),
                Vec2::new(bw * s, bh * s),
            );
            clipped.rect_filled(
                r,
                CornerRadius::same(2),
                Color32::from_rgba_unmultiplied(152, 186, 220, 128),
            );
        }
        // Cuerpo marfil translúcido iluminado por el sol
        for &(bx, by, bw, bh) in cloud.blocks {
            let r = Rect::from_min_size(
                Pos2::new(cx + bx * s, cy + by * s),
                Vec2::new(bw * s, bh * s),
            );
            clipped.rect_filled(
                r,
                CornerRadius::same(2),
                Color32::from_rgba_unmultiplied(253, 250, 240, 198),
            );
            // Filo dorado hacia el sol derecho
            let rim = Rect::from_min_size(
                Pos2::new(r.max.x - 6.0 * s, r.min.y),
                Vec2::new(6.0 * s, r.height() * 0.72),
            );
            clipped.rect_filled(
                rim,
                CornerRadius::same(1),
                Color32::from_rgba_unmultiplied(255, 236, 174, 175),
            );
        }
    }

    // Mapeo exacto de coordenadas normalizadas del lienzo 640×380 al rectángulo cover en pantalla
    let tex_aspect = HERO_ART_WIDTH as f32 / HERO_ART_HEIGHT as f32;
    let dst_aspect = (w / h.max(1.0)).max(0.1);
    let (uv_x0, uv_w, uv_y0, uv_h) = if dst_aspect > tex_aspect {
        let vh = tex_aspect / dst_aspect;
        let top = (1.0 - vh) * 0.46;
        (0.0, 1.0, top, vh)
    } else {
        let vw = dst_aspect / tex_aspect;
        let left = (1.0 - vw) * 0.5;
        (left, vw, 0.0, 1.0)
    };
    let art_pos = |u: f32, v: f32| -> Pos2 {
        Pos2::new(
            hero_rect.min.x + ((u - uv_x0) / uv_w) * w,
            hero_rect.min.y + ((v - uv_y0) / uv_h) * h,
        )
    };

    // 2. Motas finas de espuma viva subiendo suavemente desde la base de la cascada
    for i in 0..7 {
        let fi = i as f32;
        let phase = (time_sec * (0.9 + (i % 3) as f32 * 0.25) + fi * 0.71) % 1.0;
        let u = 0.578 + ((i * 19 % 11) as f32 - 5.0) * 0.0028;
        let v = 0.742 - phase * 0.028;
        let alpha = ((1.0 - phase) * (phase * 4.0).min(1.0) * 165.0) as u8;
        let sz = 2.5 + (1.0 - phase) * 3.0;
        clipped.rect_filled(
            Rect::from_center_size(art_pos(u, v), Vec2::new(sz * 1.4, sz)),
            CornerRadius::same(1),
            Color32::from_rgba_unmultiplied(238, 253, 255, alpha),
        );
    }

    // 3. Destellos luminosos suaves sobre el agua turquesa de la bahía
    for i in 0..14 {
        let fi = i as f32;
        let shimmer = (time_sec * (1.45 + fi * 0.19) + fi * 2.07).sin() * 0.5 + 0.5;
        if shimmer > 0.42 {
            let u = 0.29 + ((i * 37 + 11) % 44) as f32 * 0.0095;
            let v = 0.735 + ((i * 23 + 5) % 16) as f32 * 0.0085;
            let alpha = ((shimmer - 0.42) / 0.58 * 185.0) as u8;
            let len = 5.0 + shimmer * 9.0;
            clipped.rect_filled(
                Rect::from_center_size(art_pos(u, v), Vec2::new(len, 1.8)),
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(255, 250, 214, alpha),
            );
        }
    }

    // 4. Latido cálido suave del farol (capas concéntricas difusas, sin borde duro)
    let lantern_pulse = (time_sec * 2.4).sin() * 0.5 + 0.5;
    let l_pos = art_pos(0.245, 0.742);
    for (r, a_base) in [(17.0, 8.0), (11.0, 14.0), (6.0, 22.0)] {
        let alpha = (a_base + lantern_pulse * (a_base * 0.38)) as u8;
        clipped.circle_filled(
            l_pos,
            r + lantern_pulse * 1.5,
            Color32::from_rgba_unmultiplied(255, 212, 98, alpha),
        );
    }

    // 5. Motas doradas de luz solar flotando suavemente en el valle
    for i in 0..22 {
        let fi = i as f32;
        let seed_x = ((i * 73 + 23) % 100) as f32 / 100.0;
        let seed_y = ((i * 43 + 31) % 100) as f32 / 100.0;
        let speed_y = 0.016 + (i % 4) as f32 * 0.005;
        let phase = fi * 1.43;

        let y_norm = 0.90 - ((seed_y + time_sec * speed_y) % 0.64);
        let sway = (time_sec * 0.75 + phase).sin() * 14.0;
        let x = hero_rect.min.x + w * (0.04 + seed_x * 0.92) + sway;
        let y = hero_rect.min.y + h * y_norm;

        let pulse = (time_sec * 1.8 + phase).sin() * 0.5 + 0.5;
        let alpha = (44.0 + pulse * 125.0) as u8;
        let sz = if i % 3 == 0 { 2.6 } else { 1.8 };

        clipped.rect_filled(
            Rect::from_center_size(Pos2::new(x, y), Vec2::splat(sz + 3.0)),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(255, 224, 120, alpha / 4),
        );
        clipped.rect_filled(
            Rect::from_center_size(Pos2::new(x, y), Vec2::splat(sz)),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(255, 248, 206, alpha),
        );
    }
}

// ============================================================================
//  Lienzo Pixel-Art y Generador Pictórico de Escena Hero (640×380)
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

    #[inline]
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

    #[inline]
    fn add_glow(&mut self, x: i32, y: i32, rgb: [u8; 3], strength: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || strength <= 0.001 {
            return;
        }
        let idx = y as usize * self.w + x as usize;
        let dst = self.data[idx];
        let s = strength.clamp(0.0, 1.0);
        let mix = |d: u8, l: u8| -> u8 {
            let df = d as f32 / 255.0;
            let lf = l as f32 / 255.0;
            let screened = 1.0 - (1.0 - df) * (1.0 - lf * s);
            (screened.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        self.data[idx] = [
            mix(dst[0], rgb[0]),
            mix(dst[1], rgb[1]),
            mix(dst[2], rgb[2]),
            dst[3],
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
fn value_noise_1d(x: f32, seed: i32) -> f32 {
    let i = x.floor() as i32;
    let f = x - x.floor();
    let u = f * f * (3.0 - 2.0 * f);
    let a = (hash2(i, seed) & 0xFFFF) as f32 / 65535.0;
    let b = (hash2(i + 1, seed) & 0xFFFF) as f32 / 65535.0;
    a + (b - a) * u
}

#[inline]
fn fbm_1d(x: f32, seed: i32) -> f32 {
    value_noise_1d(x, seed) * 0.56
        + value_noise_1d(x * 2.13 + 7.1, seed + 17) * 0.28
        + value_noise_1d(x * 4.41 + 19.3, seed + 53) * 0.16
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
fn lerp_rgb3(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let rgba = lerp_rgb(a, b, t);
    [rgba[0], rgba[1], rgba[2]]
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

/// Genera la vista panorámica pictórica hero (`640×380`):
/// - Cielo azul alpino hacia horizonte dorado cálido con sol radiante y rayos volumétricos
/// - 3 cordilleras montañosas escalonadas desvaneciéndose en perspectiva aérea
/// - Monumental Ciudadela Gótica en piedra pálida con ala de contrafuertes y corona ruinosa
/// - Acantilado calizo estratificado conectado al cabo derecho con arco marino, farallones y cascada
/// - Valle de abedules ramificados, arces otoñales, bahía turquesa y pradera esmeralda con farol cálido
pub fn generate_meadow_hero_image(w: usize, h: usize) -> ColorImage {
    let mut c = PixelCanvas::new(w, h);
    let wi = w as i32;
    let hi = h as i32;
    let wf = w as f32;
    let hf = h as f32;

    let sx = |u: f32| -> i32 { (u * wf).round() as i32 };
    let sy = |v: f32| -> i32 { (v * hf).round() as i32 };

    // ------------------------------------------------------------------------
    // 1. Cielo soleado azul alpino -> horizonte dorado cálido + halo solar Mie
    // ------------------------------------------------------------------------
    let sun_x = wf * 0.845;
    let sun_y = hf * 0.215;

    for y in 0..hi {
        let ty = y as f32 / hf;
        for x in 0..wi {
            let tx = x as f32 / wf;
            let dither = bayer4(x, y) * 0.010;
            let t = (ty + dither).clamp(0.0, 1.0);

            let zenith = lerp_rgb3([34, 96, 186], [56, 128, 212], tx * 0.72);
            let upper_sky = lerp_rgb3([78, 158, 224], [116, 186, 232], tx * 0.55);
            let lower_sky = lerp_rgb3([156, 212, 232], [224, 224, 206], tx * 0.80);
            let horizon = lerp_rgb3([242, 224, 184], [254, 216, 152], tx * 0.75);

            let mut sky = if t < 0.24 {
                lerp_rgb(zenith, upper_sky, t / 0.24)
            } else if t < 0.46 {
                lerp_rgb(upper_sky, lower_sky, (t - 0.24) / 0.22)
            } else if t < 0.66 {
                lerp_rgb(lower_sky, horizon, (t - 0.46) / 0.20)
            } else {
                [horizon[0], horizon[1], horizon[2], 255]
            };

            // Resplandor radial dorado del sol (Mie suave, sin anillos duros)
            let dx = x as f32 - sun_x;
            let dy = y as f32 - sun_y;
            let dist = (dx * dx + dy * dy).sqrt();
            let wide_r = wf * 0.48;
            if dist < wide_r {
                let g = (1.0 - dist / wide_r).powf(2.3) * 0.48;
                sky = lerp_rgb([sky[0], sky[1], sky[2]], [255, 232, 168], g);
            }
            let mid_r = wf * 0.14;
            if dist < mid_r {
                let g = (1.0 - dist / mid_r).powf(1.9) * 0.72;
                sky = lerp_rgb([sky[0], sky[1], sky[2]], [255, 246, 202], g);
            }
            let disc_r = wf * 0.025;
            if dist < disc_r * 1.8 {
                let g = (1.0 - (dist / (disc_r * 1.8))).powf(1.5) * 0.96;
                sky = lerp_rgb([sky[0], sky[1], sky[2]], [255, 254, 240], g);
            }
            c.set(x, y, sky);
        }
    }

    // Estelas suaves de cirros altos pescando luz dorada
    for band in 0..3 {
        let by = sy(0.11 + band as f32 * 0.068);
        for x in 0..wi {
            let fx = x as f32 / wf;
            let wisp = fbm_1d(fx * 5.2 + band as f32 * 3.7, 301 + band * 13);
            if wisp > 0.56 {
                let strength = ((wisp - 0.56) / 0.44).clamp(0.0, 1.0);
                let thick = (strength * 7.0) as i32;
                let a = (strength * 64.0) as u8;
                let col = if fx > 0.48 {
                    [255, 244, 214, a]
                } else {
                    [230, 242, 252, a]
                };
                c.blend_rect(x, by - thick / 2, 1, thick.max(1), col);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Tres planos de cordilleras escalonadas con perspectiva aérea (Firewatch / Alto)
    // ------------------------------------------------------------------------

    // Plano A (más lejano): Cadena alpina escarpada con cumbres nevadas luminosas
    let far_peak_fn = |fx: f32| -> f32 {
        let macro_shape = 0.525
            - fbm_1d(fx * 6.5 + 1.2, 101) * 0.145
            - (fx * 3.6 + 0.3).sin().max(0.0).powf(1.3) * 0.075;
        // Cresta escarpada secundaria a la izquierda-centro y a la derecha
        let crag = (0.5 - (fbm_1d(fx * 15.0, 211) - 0.5).abs()) * 0.055;
        // Depresión del valle tras la Ciudadela para enmarcarla contra la luz dorada
        let saddle = if fx > 0.56 && fx < 0.80 {
            let u = 1.0 - ((fx - 0.68).abs() / 0.12);
            u.max(0.0).powf(1.4) * 0.075
        } else {
            0.0
        };
        (macro_shape - crag + saddle) * hf
    };

    for bx in (0..wi).step_by(2) {
        let fx = bx as f32 / wf;
        let ridge = far_peak_fn(fx);
        let next_ridge = far_peak_fn((bx + 2) as f32 / wf);
        let slope = (next_ridge - ridge) * 0.32; // >0 = ladera orientada al sol derecho
        let sun_fac = (0.45 + slope).clamp(0.0, 1.0);
        let top_y = (ridge.round() as i32).clamp(sy(0.24), sy(0.60));
        let bot_y = sy(0.68);
        let snow_line = sy(0.415) + ((fbm_1d(fx * 22.0, 41) - 0.5) * 24.0) as i32;

        for y in top_y..bot_y {
            let depth = (y - top_y) as f32;
            let vert_haze = ((y - sy(0.35)) as f32 / (hf * 0.30)).clamp(0.0, 0.78);
            let rock_col = lerp_rgb3([92, 126, 168], [164, 188, 212], sun_fac);
            let snow_col = lerp_rgb3([206, 224, 240], [254, 250, 240], sun_fac);
            let base = if y < snow_line && depth < hf * 0.075 {
                snow_col
            } else {
                rock_col
            };
            let mist_col = lerp_rgb3([188, 216, 232], [244, 226, 190], fx * 0.82);
            let col = lerp_rgb(base, mist_col, 0.24 + vert_haze * 0.64);
            c.fill_rect(bx, y, 2, 1, col);
        }
    }

    // Plano B (intermedio lejano): Sierra azul-verde con siluetas de coníferas en bruma
    for bx in (0..wi).step_by(2) {
        let fx = bx as f32 / wf;
        let h_raw = (0.575
            - fbm_1d(fx * 5.4 + 4.3, 307) * 0.105
            - (1.0 - (fx / 0.34).clamp(0.0, 1.0)) * 0.055
            - ((fx - 0.74) / 0.26).clamp(0.0, 1.0) * 0.052)
            * hf;
        // Pequeña dentadura de pinos lejanos sobre la cresta
        let pine_jagged = if (hash2(bx / 2, 55) % 5) < 2 { -2 } else { 0 };
        let top_y = (h_raw.round() as i32 + pine_jagged).clamp(sy(0.39), sy(0.64));
        let bot_y = sy(0.71);
        for y in top_y..bot_y {
            let d = y - top_y;
            let base = if d < 6 {
                [76, 134, 114]
            } else if d < 22 {
                [56, 108, 98]
            } else {
                [46, 90, 88]
            };
            let mist = lerp_rgb3([176, 214, 224], [238, 224, 192], fx * 0.75);
            let haze = (0.38 + ((y - top_y) as f32 / (hf * 0.18)).clamp(0.0, 0.32)).min(0.70);
            c.fill_rect(bx, y, 2, 1, lerp_rgb(base, mist, haze));
        }
    }

    // Velo de niebla luminosa descansando en el valle antes de la Ciudadela
    for y in sy(0.49)..sy(0.67) {
        let t = (y - sy(0.49)) as f32 / (hf * 0.18);
        let bell = (t * std::f32::consts::PI).sin().clamp(0.0, 1.0);
        let a = (bell * 64.0) as u8;
        c.blend_rect(0, y, wi, 1, [226, 234, 222, a]);
    }

    // ------------------------------------------------------------------------
    // 3. Monumental Ciudadela Gótica en Piedra Pálida ("The Lift")
    //    Inspirada directamente en la referencia 1: torre telescópica de 4 niveles,
    //    ala izquierda inclinada de contrafuertes, ventanales ojivales y ruinas en el valle.
    // ------------------------------------------------------------------------
    draw_gothic_citadel_spire(&mut c, sx(0.695), sy(0.645), hf);

    // Niebla suave abrazando el pie de la Ciudadela para darle escala colosal
    for y in sy(0.56)..sy(0.67) {
        let t = (y - sy(0.56)) as f32 / (hf * 0.11);
        let bell = (t * std::f32::consts::PI).sin().clamp(0.0, 1.0);
        let a = (bell * 80.0) as u8;
        c.blend_rect(sx(0.44), y, sx(0.56), 1, [218, 230, 224, a]);
    }

    // ------------------------------------------------------------------------
    // 4. Laderas boscosas de abedules y arces otoñales envolviendo el valle
    // ------------------------------------------------------------------------
    let mut mid_height = vec![sy(0.64); w];
    for bx in (0..wi).step_by(2) {
        let fx = bx as f32 / wf;
        let left_slope = (1.0 - (fx / 0.46).clamp(0.0, 1.0)).powf(1.25) * 0.135;
        let right_slope = ((fx - 0.56) / 0.44).clamp(0.0, 1.0).powf(1.2) * 0.125;
        let undul = (fbm_1d(fx * 9.0 + 0.7, 701) - 0.5) * 0.042;
        let raw_y = (0.67 - left_slope - right_slope - undul) * hf;
        let top_y = (raw_y.round() as i32).clamp(sy(0.47), sy(0.69));

        for dx in 0..2 {
            if bx + dx < wi {
                mid_height[(bx + dx) as usize] = top_y;
            }
        }

        let bot_y = sy(0.84);
        for y in top_y..bot_y {
            let d = y - top_y;
            let n = hash2(bx / 2, y / 2) % 10;
            let col = if d < 4 {
                if n < 3 {
                    [138, 218, 88]
                } else {
                    [98, 188, 68]
                }
            } else if d < 16 {
                if n < 3 {
                    [78, 164, 58]
                } else {
                    [56, 134, 48]
                }
            } else if d < 28 {
                [42, 108, 42]
            } else if n < 4 {
                [96, 72, 48]
            } else {
                [112, 82, 54]
            };
            let haze = if fx > 0.40 && fx < 0.78 { 0.24 } else { 0.14 };
            c.fill_rect(bx, y, 2, 1, lerp_rgb(col, [182, 214, 214], haze));
        }
    }

    // Bosque denso en dos planos (arboleda lejana + árboles ramificados de abedul y otoño)
    let valley_trees: &[(f32, u8, i32)] = &[
        (0.02, 0, 42),
        (0.07, 1, 44),
        (0.11, 2, 38),
        (0.16, 1, 40),
        (0.21, 0, 34),
        (0.26, 2, 34),
        (0.31, 3, 28),
        (0.36, 1, 32),
        (0.41, 0, 28),
        (0.46, 2, 26),
        (0.51, 1, 24),
        (0.56, 0, 24),
        (0.62, 1, 26),
        (0.75, 2, 34),
        (0.80, 1, 38),
        (0.85, 2, 42),
        (0.90, 1, 44),
        (0.96, 0, 46),
    ];
    for &(fx, kind, th) in valley_trees {
        let tx = sx(fx).clamp(0, wi - 1);
        let ty = mid_height[tx as usize] + 4;
        match kind {
            0 => draw_organic_pine(&mut c, tx, ty, th),
            1 => draw_organic_birch(&mut c, tx, ty, th, th >= 38),
            2 => draw_organic_autumn(&mut c, tx, ty, th),
            _ => draw_organic_cherry(&mut c, tx, ty),
        }
    }

    // ------------------------------------------------------------------------
    // 5. Bahía turquesa cristalina + Cabo de acantilados calizos estratificados
    //    con arco marino hueco, farallones y cascada natural (homenaje a Ref. 2!)
    // ------------------------------------------------------------------------
    draw_coastal_headland_waterfall_and_bay(&mut c, wi, hi);

    // Arboleda costera de abedules y arces dorados coronando el cabo del acantilado
    draw_organic_autumn(&mut c, sx(0.685), sy(0.618), 32);
    draw_organic_birch(&mut c, sx(0.742), sy(0.612), 36, false);
    draw_organic_autumn(&mut c, sx(0.798), sy(0.625), 34);

    // ------------------------------------------------------------------------
    // 6. Pradera escalonada en primer plano (izquierda, derecha y orilla baja)
    //    con detalle fino de 2px, musgo colgante, flores silvestres y farol cálido
    // ------------------------------------------------------------------------
    draw_foreground_meadow(&mut c, wi, hi);

    // Árboles héroes ramificados enmarcando suavemente ambos bordes
    draw_organic_autumn(&mut c, sx(0.048), sy(0.785), 58);
    draw_organic_birch(&mut c, sx(0.118), sy(0.765), 64, true);
    draw_organic_birch(&mut c, sx(0.942), sy(0.775), 62, true);
    draw_organic_autumn(&mut c, sx(0.878), sy(0.815), 48);

    // Farol cálido de roble junto al borde de la pradera mirando hacia la bahía
    draw_meadow_lantern_post(&mut c, sx(0.228), sy(0.792));

    // ------------------------------------------------------------------------
    // 7. Rayos volumétricos diagonales (God-Rays) atravesando la Ciudadela y el valle
    // ------------------------------------------------------------------------
    let rays: [(f32, f32, f32); 5] = [
        (-0.56, 0.044, 0.16), // Rayo principal barriendo la Ciudadela Gótica
        (-0.34, 0.052, 0.12), // Rayo hacia la cascada y la bahía turquesa
        (-0.79, 0.038, 0.10), // Rayo amplio hacia las cumbres nevadas
        (-0.15, 0.040, 0.11), // Rayo cálido sobre el cabo otoñal derecho
        (-1.02, 0.034, 0.07), // Sutil halo diagonal hacia la izquierda
    ];

    for y in 0..hi {
        for x in 0..wi {
            let dx = x as f32 - sun_x;
            let dy = y as f32 - sun_y;
            if dy < -12.0 {
                continue;
            }
            let dist = (dx * dx + dy * dy).sqrt().max(1.0);
            if dist > wf * 1.02 {
                continue;
            }
            let dir_x = dx / dist;
            let dir_y = dy / dist;
            let angle = dir_x / (dir_y + 0.65);

            let mut ray_sum = 0.0_f32;
            for &(center, half_w, intensity) in &rays {
                let d = ((angle - center) / half_w).abs();
                if d < 1.0 {
                    let profile = (1.0 - d * d).powf(1.65);
                    ray_sum += profile * intensity;
                }
            }
            if ray_sum > 0.004 {
                let atten = (1.0 - dist / (wf * 1.02)).powf(0.82);
                let fade_top = ((dy + 12.0) / 48.0).clamp(0.0, 1.0);
                let strength = (ray_sum * atten * fade_top).clamp(0.0, 0.24);
                c.add_glow(x, y, [255, 240, 188], strength);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 8. Sutil degradado en borde superior e inferior para integrar barra y Dock
    // ------------------------------------------------------------------------
    let top_fade = sy(0.09).max(16);
    for y in 0..top_fade {
        let t = 1.0 - (y as f32 / top_fade as f32);
        let a = (t * t * 44.0) as u8;
        c.blend_rect(0, y, wi, 1, [16, 22, 34, a]);
    }
    let bot_fade = sy(0.14).max(24);
    for y in (hi - bot_fade)..hi {
        let t = (y - (hi - bot_fade)) as f32 / bot_fade as f32;
        let a = (t * t * 116.0) as u8;
        c.blend_rect(0, y, wi, 1, [18, 14, 10, a]);
    }

    c.into_color_image()
}

/// Dibuja la Monumental Aguja de Ciudadela Gótica en piedra pálida (inspirada en Ref. 1).
fn draw_gothic_citadel_spire(c: &mut PixelCanvas, cx: i32, base_y: i32, hf: f32) {
    let total_h = (hf * 0.52).round() as i32; // ~198 px de altura imponente
    let top_y = base_y - total_h;

    // 1. Ruinas de puente y muros escalonados descendiendo hacia el valle izquierdo
    for step in 0..7 {
        let rx = cx - 34 - step * 11;
        let ry = base_y - 16 + step * 3;
        let rw = 10;
        let rh = 24 - step * 2;
        for y in ry..(ry + rh) {
            for x in rx..(rx + rw) {
                let n = hash2(x / 2, y / 2) % 7;
                let col = if x >= rx + rw - 2 {
                    [200, 204, 198, 255]
                } else if x <= rx + 1 {
                    [96, 112, 130, 255]
                } else if n < 3 {
                    [144, 156, 166, 255]
                } else {
                    [164, 174, 182, 255]
                };
                c.set(x, y, col);
            }
        }
    }

    // 2. Torre telescópica gótica en 4 niveles + ala izquierda inclinada de contrafuertes
    for y in top_y..base_y {
        let frac = (y - top_y) as f32 / total_h as f32;

        let (left_ext, right_ext) = if frac < 0.085 {
            // Corona ruinosa asimétrica: pináculo derecho más alto
            let r_w = 5 + ((frac / 0.085) * 3.0) as i32;
            let l_w = if frac < 0.045 { -1 } else { 3 };
            (l_w, r_w)
        } else if frac < 0.27 {
            (9, 10)
        } else if frac < 0.54 {
            (13, 14)
        } else if frac < 0.76 {
            // Ala izquierda inclinada de contrafuertes escalonados (firma de la Ref. 1!)
            let wing = ((frac - 0.54) / 0.22 * 13.0) as i32;
            let r_flare = ((frac - 0.54) / 0.22 * 5.0) as i32;
            (16 + wing, 16 + r_flare)
        } else {
            let l_flare = ((frac - 0.76) / 0.24 * 8.0) as i32;
            let r_flare = ((frac - 0.76) / 0.24 * 8.0) as i32;
            (29 + l_flare, 21 + r_flare)
        };

        for x in (cx - left_ext)..=(cx + right_ext) {
            let rel_x = x - cx;
            if frac < 0.095 && rel_x < 0 && hash2(x / 2, y / 2).is_multiple_of(5) {
                continue;
            }

            // Portal ojival oscuro monumental en la base
            let arch_h = (total_h as f32 * 0.13) as i32;
            let in_portal = if y > base_y - arch_h && rel_x.abs() <= 5 {
                let dy = (base_y - y) as f32 / arch_h as f32;
                let max_x = ((1.0 - dy * dy).max(0.0).sqrt() * 5.6) as i32;
                rel_x.abs() <= max_x
            } else {
                false
            };

            if in_portal {
                let is_glow = y > base_y - 10 && y < base_y - 4 && rel_x.abs() <= 1;
                let col = if is_glow {
                    [248, 204, 102, 255]
                } else {
                    [34, 42, 54, 255]
                };
                c.set(x, y, col);
                continue;
            }

            // Ventanales ojivales estrechos (lancetas góticas)
            let is_lancet = ((frac > 0.14 && frac < 0.23 && (rel_x == -3 || rel_x == 3))
                || (frac > 0.31 && frac < 0.47 && (rel_x == -6 || rel_x == 0 || rel_x == 6))
                || (frac > 0.58
                    && frac < 0.71
                    && (rel_x == -10 || rel_x == -3 || rel_x == 3 || rel_x == 9)))
                && ((y - top_y) % 14 > 2);

            if is_lancet {
                let warm_win = frac > 0.33 && frac < 0.38 && rel_x == 0;
                let col = if warm_win {
                    [250, 216, 130, 255]
                } else {
                    [56, 70, 88, 255]
                };
                c.set(x, y, col);
                continue;
            }

            let n = hash2(x / 2, y / 2) % 9;
            let rib = (rel_x.abs() % 5 == 0) as i32;
            let course = ((y - top_y) % 9 == 0) as i32;

            let base_rgb = if x >= cx + right_ext - 3 {
                if n < 3 {
                    [242, 238, 224]
                } else {
                    [222, 220, 208]
                }
            } else if rel_x > 2 {
                if rib == 1 {
                    [210, 214, 208]
                } else if n < 3 {
                    [194, 200, 198]
                } else {
                    [180, 188, 192]
                }
            } else if x <= cx - left_ext + 4 || rel_x < -16 {
                // Ala inclinada izquierda en sombra fría atmosférica
                if course == 1 {
                    [82, 98, 118]
                } else if n < 3 {
                    [96, 114, 136]
                } else {
                    [114, 130, 150]
                }
            } else if rib == 1 {
                [174, 184, 192]
            } else if course == 1 {
                [132, 146, 160]
            } else if n < 3 {
                [146, 158, 170]
            } else {
                [160, 172, 182]
            };

            let haze = (0.10 + frac * 0.24).clamp(0.0, 0.36);
            c.set(x, y, lerp_rgb(base_rgb, [198, 218, 224], haze));
        }
    }

    // 3. Pináculos góticos finos en las cornisas
    for &(px, py, ph) in &[
        (cx - 10, top_y + (total_h as f32 * 0.27) as i32, 12),
        (cx + 10, top_y + (total_h as f32 * 0.27) as i32, 14),
        (cx - 14, top_y + (total_h as f32 * 0.54) as i32, 15),
        (cx + 14, top_y + (total_h as f32 * 0.54) as i32, 17),
        (cx + 20, top_y + (total_h as f32 * 0.76) as i32, 16),
    ] {
        for i in 0..ph {
            let col = if px > cx {
                [220, 222, 214, 255]
            } else {
                [134, 150, 166, 255]
            };
            c.fill_rect(px, py - i, if i < ph / 2 { 2 } else { 1 }, 1, col);
        }
    }
}

/// Bahía turquesa cristalina conectada orgánicamente a un cabo costero calizo estratificado
/// con arco marino hueco, farallones costeros y cascada brillante.
fn draw_coastal_headland_waterfall_and_bay(c: &mut PixelCanvas, wi: i32, hi: i32) {
    let wf = wi as f32;
    let hf = hi as f32;
    let sx = |u: f32| -> i32 { (u * wf).round() as i32 };
    let sy = |v: f32| -> i32 { (v * hf).round() as i32 };

    // 1. Bahía turquesa cristalina con orilla orgánica y aguas poco profundas esmeralda
    let water_top = sy(0.675);
    let water_bot = sy(0.95);
    for y in water_top..water_bot {
        let t = (y - water_top) as f32 / (water_bot - water_top).max(1) as f32;
        let left_edge =
            sx(0.22) + ((t * 2.3).sin() * 20.0 + (fbm_1d(t * 5.0, 91) - 0.5) * 14.0) as i32;
        let right_edge =
            sx(0.85) - ((t * 2.6).cos() * 18.0 + (fbm_1d(t * 4.5, 113) - 0.5) * 12.0) as i32;

        // Orilla arenosa soleada con espuma fina
        c.fill_rect(left_edge - 5, y, 5, 1, [218, 198, 148, 255]);
        c.fill_rect(right_edge, y, 5, 1, [218, 198, 148, 255]);

        for x in left_edge..right_edge {
            let fx = x as f32 / wf;
            let edge_d = (x - left_edge).min(right_edge - 1 - x) as f32;
            let wave = hash2(x / 5, y / 2) % 14;
            let shore_shallow = (1.0 - (edge_d / 32.0).clamp(0.0, 1.0)).powf(1.5);
            let cliff_shallow = (1.0 - (t / 0.34).clamp(0.0, 1.0)).powf(1.3);
            let depth_t = (1.0 - shore_shallow.max(cliff_shallow)).clamp(0.0, 1.0);
            let smooth_t = (depth_t * 0.65 + t * 0.35 + (bayer4(x, y) * 0.03)).clamp(0.0, 1.0);

            let mut col = if edge_d < 3.5 || y < water_top + 3 {
                [152, 238, 232, 255]
            } else if smooth_t < 0.45 {
                lerp_rgb([96, 222, 224], [52, 188, 206], smooth_t / 0.45)
            } else {
                lerp_rgb([52, 188, 206], [24, 122, 162], (smooth_t - 0.45) / 0.55)
            };

            // Reflejos cálidos del cielo, la ciudadela y destellos horizontales del viento
            if y % 3 == 0 {
                if fx > 0.63 && fx < 0.76 && wave < 3 {
                    col = lerp_rgb([col[0], col[1], col[2]], [244, 238, 216], 0.26);
                } else if fx > 0.52 && fx < 0.64 && wave < 2 {
                    col = lerp_rgb([col[0], col[1], col[2]], [222, 252, 250], 0.32);
                } else if wave == 1 {
                    col = lerp_rgb([col[0], col[1], col[2]], [204, 246, 248], 0.26);
                }
            }
            c.set(x, y, col);
        }
    }

    // 2. Cabo costero calizo estratificado saliendo orgánicamente desde la derecha hacia la bahía
    let cliff_x0 = sx(0.555);
    let cliff_x1 = wi;
    let arch_cx = sx(0.625);
    let arch_rx = (wf * 0.023).round() as i32;
    let arch_top = sy(0.688);

    for x in cliff_x0..cliff_x1 {
        let fx = x as f32 / wf;
        let u = (x - cliff_x0) as f32 / (cliff_x1 - cliff_x0).max(1) as f32;
        // Cresta orgánica que desciende desde la derecha hacia el espolón del arco marino
        let crest = (0.618
            + (1.0 - u).powf(1.8) * 0.025
            + (fbm_1d(fx * 14.0, 503) - 0.5) * 0.020)
            * hf;
        let top_y = crest.round() as i32;
        // La base del acantilado sigue una curva orgánica en el agua (más alta hacia el cabo derecho)
        let bot_y = (0.748 + ((fx - 0.68) * 5.0).sin() * 0.016 - (u * 0.022)).clamp(0.71, 0.77) * hf;
        let bot_yi = bot_y.round() as i32;

        // Reborde izquierdo natural redondeado del espolón
        let left_taper = if x < cliff_x0 + 10 {
            (cliff_x0 + 10 - x) * 2
        } else {
            0
        };
        let eff_top = top_y + left_taper;

        for y in eff_top..bot_yi {
            // Arco marino hueco esculpido en el espolón calizo
            if y >= arch_top && (x - arch_cx).abs() <= arch_rx {
                let nx = (x - arch_cx) as f32 / arch_rx.max(1) as f32;
                let ny = (bot_yi - y) as f32 / (bot_yi - arch_top).max(1) as f32;
                if nx * nx + ny * ny * 0.84 < 0.90 {
                    // Agua sombreada y reflejo turquesa bajo el arco
                    if y > bot_yi - 9 {
                        c.set(x, y, [24, 96, 128, 255]);
                    } else {
                        c.set(x, y, [42, 68, 92, 255]);
                    }
                    continue;
                }
            }

            let d = y - eff_top;
            let n = hash2(x / 2, y / 2) % 8;
            let col = if d < 4 {
                if n < 3 {
                    [146, 230, 96, 255]
                } else {
                    [100, 196, 68, 255]
                }
            } else if d < 8 {
                [64, 146, 50, 255]
            } else if y > sy(0.668) && y < sy(0.686) {
                // Estrato oscuro de pizarra costera (firma de la Ref. 2!)
                if n < 3 {
                    [58, 64, 74, 255]
                } else {
                    [76, 82, 92, 255]
                }
            } else if (x - arch_cx) > arch_rx - 2 && (x - arch_cx) < arch_rx + 12 {
                // Arista soleada de caliza pálida
                if n < 3 {
                    [224, 222, 210, 255]
                } else {
                    [198, 198, 190, 255]
                }
            } else if (x % 4 == 0) && n < 3 {
                // Estriado vertical de columnas calizas
                [142, 150, 156, 255]
            } else if n < 2 {
                [160, 166, 170, 255]
            } else {
                [186, 190, 186, 255]
            };
            c.set(x, y, col);
        }

        // Espuma blanca sutil rompiendo al pie del acantilado
        if !hash2(x / 3, 77).is_multiple_of(3) {
            c.blend_rect(x, bot_yi - 1, 1, 2, [224, 250, 250, 160]);
        }
    }

    // 3. Dos farallones marinos (sea stacks) frente al arco en la bahía turquesa
    for &(st_x, st_y, st_w, st_h, has_tree) in &[
        (sx(0.478), sy(0.752), 18, 19, true),
        (sx(0.422), sy(0.778), 13, 13, false),
    ] {
        for y in (st_y - st_h)..st_y {
            let d = y - (st_y - st_h);
            let inset = if d < 2 { 2 } else { 0 };
            for x in (st_x + inset)..(st_x + st_w - inset) {
                let n = hash2(x / 2, y / 2) % 7;
                let col = if d < 3 {
                    [126, 214, 84, 255]
                } else if x > st_x + st_w - 5 {
                    [216, 216, 206, 255]
                } else if d == st_h / 2 || d == st_h / 2 + 1 {
                    [66, 72, 82, 255]
                } else if n < 2 {
                    [146, 152, 158, 255]
                } else {
                    [174, 178, 176, 255]
                };
                c.set(x, y, col);
            }
        }
        c.blend_rect(st_x - 3, st_y - 1, st_w + 6, 2, [226, 250, 250, 165]);
        // Arbolito solitario sobre el farallón principal (guiño directo a la Ref. 2!)
        if has_tree {
            let tx = st_x + st_w / 2;
            let ty = st_y - st_h;
            c.fill_rect(tx - 1, ty - 11, 2, 11, [78, 56, 36, 255]);
            c.fill_rect(tx - 6, ty - 14, 12, 4, [72, 164, 54, 255]);
            c.fill_rect(tx - 4, ty - 16, 8, 3, [122, 214, 82, 255]);
        }
    }

    // 4. Cascada brillante cayendo desde el borde izquierdo del acantilado a la bahía
    let fall_x0 = sx(0.572);
    let fall_top = sy(0.625);
    let fall_bot = sy(0.746);
    for y in fall_top..fall_bot {
        let t = (y - fall_top) as f32 / (fall_bot - fall_top).max(1) as f32;
        let fw = 11 + (t * 6.0) as i32;
        let x0 = fall_x0 - (t * 3.0) as i32;
        for dx in 0..fw {
            let n = hash2(x0 + dx, y / 2) % 7;
            let col = if dx == 0 || dx == fw - 1 || n == 0 {
                [238, 253, 255, 255]
            } else if n < 4 {
                [108, 224, 234, 255]
            } else {
                [58, 186, 208, 255]
            };
            c.set(x0 + dx, y, col);
        }
    }
    // Espuma pixel-art orgánica al pie de la cascada (sin círculo duro)
    c.fill_rect(fall_x0 - 8, fall_bot - 3, 24, 4, [238, 253, 255, 255]);
    c.blend_rect(fall_x0 - 14, fall_bot - 6, 36, 5, [224, 250, 252, 130]);
    c.blend_rect(fall_x0 - 18, fall_bot - 2, 44, 4, [202, 246, 248, 85]);
}

/// Pradera escalonada en primer plano con textura orgánica fina de 2px, musgo y flores silvestres.
fn draw_foreground_meadow(c: &mut PixelCanvas, wi: i32, hi: i32) {
    let wf = wi as f32;
    let hf = hi as f32;

    for bx in (0..wi).step_by(2) {
        let fx = bx as f32 / wf;
        let micro = (fbm_1d(fx * 18.0, 613) - 0.5) * 0.022;
        let raw_y = if fx < 0.37 {
            let u = fx / 0.37;
            (0.685 + u * u * 0.215 + micro) * hf
        } else if fx > 0.70 {
            let u = (1.0 - fx) / 0.30;
            (0.695 + u * u * 0.205 + micro) * hf
        } else {
            (0.895 + ((fx - 0.535) * 12.0).cos() * 0.015 + micro * 0.6) * hf
        };
        let top_y = (raw_y.round() as i32).clamp((hf * 0.65) as i32, hi - 16);

        for y in top_y..hi {
            let d = y - top_y;
            let n = hash2(bx / 2, y / 2) % 12;
            let moss_hang = 24 + (hash2(bx / 3, 29) % 14) as i32;
            let col = if d < 4 {
                if n < 4 {
                    [164, 240, 104, 255]
                } else {
                    [126, 220, 80, 255]
                }
            } else if d < 14 {
                if n < 4 {
                    [96, 194, 64, 255]
                } else {
                    [72, 170, 52, 255]
                }
            } else if d < moss_hang {
                if n < 3 {
                    [58, 146, 44, 255]
                } else if n < 9 {
                    [44, 122, 36, 255]
                } else {
                    [34, 98, 30, 255]
                }
            } else if n == 0 {
                [142, 104, 68, 255]
            } else if n < 4 {
                [86, 58, 36, 255]
            } else {
                [108, 76, 48, 255]
            };
            c.fill_rect(bx, y, 2, 1, col);
        }

        // Flores silvestres y briznas de hierba sobre toda la cresta
        let flower_roll = hash2(bx / 2, 91) % 18;
        if flower_roll < 5 {
            c.fill_rect(bx, top_y - 4, 1, 4, [60, 152, 46, 255]);
            let petal = match flower_roll {
                0 => [255, 250, 234, 255], // Margarita blanca
                1 => [250, 210, 66, 255],  // Botón de oro
                2 => [120, 202, 248, 255], // Nomeolvides azul cielo
                3 => [238, 94, 78, 255],   // Amapola roja
                _ => [226, 176, 246, 255], // Lavanda silvestre
            };
            c.fill_rect(bx - 1, top_y - 6, 3, 2, petal);
            if flower_roll == 0 {
                c.set(bx, top_y - 6, [248, 204, 56, 255]);
            }
        } else if flower_roll < 12 {
            c.fill_rect(bx, top_y - 3, 1, 3, [132, 224, 84, 255]);
            c.fill_rect(bx + 1, top_y - 2, 1, 2, [78, 178, 54, 255]);
        }
    }
}

/// Dibuja un grupo irregular y plumoso de follaje con sombreado direccional desde el sol derecho.
fn paint_foliage_cluster(
    c: &mut PixelCanvas,
    cx: i32,
    cy: i32,
    rx: i32,
    ry: i32,
    palette: [[u8; 4]; 4], // [sunlit, bright, mid, shadow]
    seed: i32,
) {
    for dy in -ry..=ry {
        for dx in -rx..=rx {
            let nx = dx as f32 / rx.max(1) as f32;
            let ny = dy as f32 / ry.max(1) as f32;
            let d2 = nx * nx + ny * ny;
            let h = hash2(cx + dx / 2 + seed, cy + dy / 2) % 11;
            // Bordes irregulares y aberturas plumosas (no círculos sólidos!)
            if d2 > 1.05 || (d2 > 0.62 && h < 4) || (d2 > 0.82 && h < 7) {
                continue;
            }
            let light = nx * 0.55 - ny * 0.72 + ((h as f32 - 5.0) * 0.045);
            let col = if light > 0.34 {
                palette[0]
            } else if light > -0.02 {
                palette[1]
            } else if light > -0.38 {
                palette[2]
            } else {
                palette[3]
            };
            c.set(cx + dx, cy + dy, col);
        }
    }
}

/// Abedul orgánico ramificado con corteza blanca estriada y copa en múltiples racimos aireados.
fn draw_organic_birch(c: &mut PixelCanvas, cx: i32, base_y: i32, height: i32, wide: bool) {
    let trunk_w = if wide { 4 } else { 3 };
    let top_y = base_y - height;
    let sway = if hash2(cx, 13).is_multiple_of(2) { 1 } else { -1 };

    // Tronco ligeramente orgánico con ensanchamiento en raíz y marcas de abedul
    for y in (top_y + 12)..base_y {
        let t = (y - top_y) as f32 / height.max(1) as f32;
        let bend = ((1.0 - t) * sway as f32 * 2.0).round() as i32;
        for dx in 0..trunk_w {
            let x = cx + bend - trunk_w / 2 + dx;
            let shade = if dx == trunk_w - 1 {
                [248, 244, 234, 255]
            } else if dx == 0 {
                [188, 182, 170, 255]
            } else {
                [226, 220, 208, 255]
            };
            c.set(x, y, shade);
        }
        if (y + cx) % 6 == 0 {
            let dash_x = cx + bend - trunk_w / 2 + ((y / 6) % 2);
            c.fill_rect(dash_x, y, 2, 1, [58, 50, 44, 255]);
        }
    }

    // Ramas principales asomando hacia la copa
    let fork_y = top_y + height / 2;
    for i in 0..10 {
        c.fill_rect(cx - i / 2, fork_y - i, 2, 1, [206, 200, 188, 255]);
        c.fill_rect(cx + i / 2, fork_y - i - 2, 2, 1, [232, 226, 214, 255]);
    }

    // Copa de múltiples racimos escalonados (aireada y natural, nada de esfera sólida)
    let pal = [
        [174, 236, 98, 255],
        [108, 198, 68, 255],
        [62, 148, 48, 255],
        [36, 96, 36, 255],
    ];
    let r = if wide { 14 } else { 10 };
    paint_foliage_cluster(c, cx - r * 3 / 4, top_y + r + 3, r, r * 3 / 4, pal, 11);
    paint_foliage_cluster(c, cx + r * 3 / 4, top_y + r + 1, r, r * 3 / 4, pal, 23);
    paint_foliage_cluster(c, cx, top_y + r / 2 + 2, r + 2, r * 4 / 5, pal, 37);
    if wide {
        paint_foliage_cluster(c, cx + 3, top_y + 2, r * 3 / 4, r / 2 + 2, pal, 53);
    }
}

/// Arce otoñal orgánico ramificado con corona dorada y cobriza.
fn draw_organic_autumn(c: &mut PixelCanvas, cx: i32, base_y: i32, height: i32) {
    let top_y = base_y - height;
    for y in (top_y + 12)..base_y {
        c.set(cx - 2, y, [66, 44, 26, 255]);
        c.set(cx - 1, y, [94, 62, 36, 255]);
        c.set(cx, y, [118, 82, 48, 255]);
    }
    let fork_y = top_y + height / 2;
    for i in 0..9 {
        c.fill_rect(cx - 1 - i / 2, fork_y - i, 2, 1, [82, 54, 32, 255]);
        c.fill_rect(cx + i / 2, fork_y - i - 1, 2, 1, [104, 70, 40, 255]);
    }

    let pal = [
        [255, 222, 98, 255],
        [236, 158, 46, 255],
        [198, 96, 34, 255],
        [134, 52, 24, 255],
    ];
    let r = (height / 4).clamp(8, 14);
    paint_foliage_cluster(c, cx - r * 3 / 4, top_y + r + 2, r, r * 3 / 4, pal, 71);
    paint_foliage_cluster(c, cx + r * 3 / 4, top_y + r + 1, r, r * 3 / 4, pal, 83);
    paint_foliage_cluster(c, cx + 1, top_y + r / 2 + 1, r + 2, r * 4 / 5, pal, 97);
}

/// Cerezo silvestre delicado en racimos escalonados.
fn draw_organic_cherry(c: &mut PixelCanvas, cx: i32, base_y: i32) {
    let top_y = base_y - 26;
    c.fill_rect(cx - 1, top_y + 10, 3, 16, [92, 58, 48, 255]);
    let pal = [
        [254, 214, 228, 255],
        [242, 158, 190, 255],
        [204, 106, 144, 255],
        [146, 68, 102, 255],
    ];
    paint_foliage_cluster(c, cx - 6, top_y + 10, 7, 5, pal, 107);
    paint_foliage_cluster(c, cx + 6, top_y + 9, 7, 5, pal, 113);
    paint_foliage_cluster(c, cx, top_y + 6, 8, 5, pal, 127);
}

/// Pino alpino de ramas escalonadas irregulares (silueta orgánica de bosque).
fn draw_organic_pine(c: &mut PixelCanvas, cx: i32, base_y: i32, height: i32) {
    let top_y = base_y - height;
    c.fill_rect(cx - 1, base_y - 8, 3, 8, [68, 46, 30, 255]);
    let tiers = 5;
    for t in 0..tiers {
        let ty = top_y + t * (height - 8) / tiers;
        let th = (height - 4) / tiers + 3;
        let max_w = 3 + t * 3;
        for row in 0..th {
            let hw = ((row as f32 / th.max(1) as f32) * max_w as f32).round() as i32;
            for dx in -hw..=hw {
                let h = hash2(cx + dx, ty + row) % 9;
                if dx.abs() == hw && h < 3 {
                    continue;
                }
                let col = if dx > hw / 2 {
                    [82, 158, 78, 255]
                } else if dx >= 0 {
                    [48, 114, 58, 255]
                } else {
                    [30, 78, 46, 255]
                };
                c.set(cx + dx, ty + row, col);
            }
        }
    }
}

fn draw_meadow_lantern_post(c: &mut PixelCanvas, x: i32, base_y: i32) {
    c.fill_rect(x, base_y - 26, 3, 26, [88, 60, 34, 255]);
    c.fill_rect(x + 2, base_y - 26, 1, 26, [126, 90, 54, 255]);
    c.fill_rect(x + 3, base_y - 24, 9, 2, [104, 72, 42, 255]);
    // Halo radial suave integrado directamente sobre el lienzo
    let lcx = (x + 11) as f32;
    let lcy = (base_y - 19) as f32;
    for dy in -14..=14 {
        for dx in -14..=14 {
            let dist = ((dx * dx + dy * dy) as f32).sqrt();
            if dist < 14.0 {
                let s = (1.0 - dist / 14.0).powf(2.0) * 0.42;
                c.add_glow(lcx as i32 + dx, lcy as i32 + dy, [255, 210, 92], s);
            }
        }
    }
    c.fill_rect(x + 9, base_y - 22, 4, 6, [255, 224, 112, 255]);
    c.fill_rect(x + 10, base_y - 21, 2, 4, [255, 254, 232, 255]);
    c.fill_rect(x + 9, base_y - 23, 4, 1, [48, 38, 30, 255]);
    c.fill_rect(x + 9, base_y - 16, 4, 1, [48, 38, 30, 255]);
}

// ============================================================================
//  Franja de Pasto, Emblema 3D, Logotipo Refinado "VOX" y Dado Pixel-Art
// ============================================================================

/// Genera una franja horizontal repetible (`96×16`) de pasto pixel-art delicado con florecillas.
pub fn generate_grass_trim_image(w: usize, h: usize) -> ColorImage {
    let mut c = PixelCanvas::new(w, h);
    let wi = w as i32;

    for x in 0..wi {
        let wave1 = ((x as f32 / wi as f32) * std::f32::consts::TAU * 6.0).sin();
        let wave2 = ((x as f32 / wi as f32) * std::f32::consts::TAU * 13.0 + 1.1).cos();
        let jitter = (hash2(x % wi, 17) % 3) as i32;
        let overhang = ((h as f32 * 0.52) + wave1 * 2.1 + wave2 * 1.4) as i32 + (jitter - 1);
        let overhang = overhang.clamp(4, (h as i32) - 2);

        for y in 0..overhang {
            let n = hash2(x, y) % 8;
            let col = if y == 0 {
                [164, 240, 114, 255]
            } else if y <= 2 {
                if n < 3 {
                    [140, 228, 94, 255]
                } else {
                    [108, 206, 72, 255]
                }
            } else if y < overhang - 2 {
                if n < 2 {
                    [88, 188, 60, 255]
                } else {
                    [66, 156, 48, 255]
                }
            } else if y < overhang - 1 {
                [44, 116, 36, 255]
            } else {
                [28, 76, 24, 255]
            };
            c.set(x, y, col);
        }

        c.set(x, overhang, [14, 10, 7, 115]);
        c.set(x, overhang + 1, [14, 10, 7, 48]);
    }

    let flowers: [(i32, [u8; 4]); 5] = [
        (10, [255, 250, 232, 255]),
        (29, [250, 210, 68, 255]),
        (48, [126, 206, 248, 255]),
        (68, [255, 250, 232, 255]),
        (84, [242, 106, 86, 255]),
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

    let top_y = cy - half_h * 2.0 + 3.0;
    let mid_y = top_y + half_h * 2.0;

    for py in 0..size as i32 {
        for px in 0..size as i32 {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;

            let dx = x - cx;
            let dy_top = y - (top_y + half_h);
            if (dx.abs() / half_w + dy_top.abs() / half_h) <= 1.0 {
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

            if x >= cx - half_w && x < cx {
                let t = (x - (cx - half_w)) / half_w;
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

            if x >= cx && x <= cx + half_w {
                let t = (x - cx) / half_w;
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

/// Genera el emblema refinado pixel-art **"VOX"** en piedra marfil tallada, coronado con pasto
/// esmeralda y flores silvestres + sombra atmosférica suave multicapa.
pub fn generate_vox_title_logo() -> ColorImage {
    const PATTERN: [&str; 13] = [
        "###.......###...#########...####.....####",
        "###.......###..###########..####.....####",
        ".###.....###..####.....####..####...####.",
        ".###.....###..####.....####...####.####..",
        "..###...###...####.....####....#######...",
        "..###...###...####.....####.....#####....",
        "...###.###....####.....####.....#####....",
        "...###.###....####.....####....#######...",
        "....#####.....####.....####...####.####..",
        "....#####.....####.....####..####...####.",
        ".....###......####.....####.####.....####",
        ".....###.......###########..####.....####",
        ".....###........#########...####.....####",
    ];

    let rows = PATTERN.len() as i32;
    let cols = PATTERN[0].len() as i32;
    let logical_w = cols + 10;
    let logical_h = rows + 9;
    let scale = 4usize;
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
    let blend_block = |canvas: &mut PixelCanvas, lx: i32, ly: i32, col: [u8; 4]| {
        canvas.blend_rect(
            lx * scale as i32,
            ly * scale as i32,
            scale as i32,
            scale as i32,
            col,
        );
    };

    let ox = 4;
    let oy = 4;

    // 1. Sombra atmosférica suave proyectada
    for y in -2..=(rows + 4) {
        for x in -2..=(cols + 4) {
            let mut min_d2 = 999i32;
            for dy in -3..=3 {
                for dx in -3..=3 {
                    if is_solid(x - 1 + dx, y - 2 + dy) {
                        min_d2 = min_d2.min(dx * dx + dy * dy);
                    }
                }
            }
            if min_d2 <= 9 {
                let alpha = match min_d2 {
                    0..=1 => 96,
                    2..=4 => 56,
                    _ => 22,
                };
                blend_block(&mut c, ox + x, oy + y, [16, 22, 34, alpha]);
            }
        }
    }

    // 2. Contorno fino tallado de 1 bloque alrededor de las letras y su extrusión
    for y in -1..=(rows + 2) {
        for x in -1..=(cols + 2) {
            let near_front = (-1..=1).any(|dy| (-1..=1).any(|dx| is_solid(x + dx, y + dy)));
            let near_extrude =
                is_solid(x - 2, y - 2) || is_solid(x - 1, y - 2) || is_solid(x - 2, y - 1);
            if near_front || near_extrude {
                put_block(&mut c, ox + x, oy + y, [26, 20, 14, 245]);
            }
        }
    }

    // 3. Extrusión 3D cálida de piedra y madera
    for y in 0..rows {
        for x in 0..cols {
            if is_solid(x, y) {
                put_block(&mut c, ox + x + 1, oy + y + 1, [96, 74, 52, 255]);
                put_block(&mut c, ox + x + 2, oy + y + 2, [64, 48, 34, 255]);
            }
        }
    }

    // 4. Cara frontal en piedra marfil soleada + corona viva de pasto esmeralda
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
                    [164, 242, 112, 255]
                } else {
                    [120, 216, 78, 255]
                }
            } else if overhang_drop {
                [66, 162, 50, 255]
            } else {
                let t = y as f32 / (rows - 1) as f32;
                let base = lerp_rgb([254, 248, 228], [208, 188, 152], t);
                let seam = if (x + y * 3) % 8 == 0 { -9 } else { 0 };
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

    // 5. Pequeñas flores silvestres sobre las coronas de pasto de V, O, X
    put_block(&mut c, ox + 1, oy - 1, [255, 250, 232, 255]);
    put_block(&mut c, ox + 19, oy - 1, [250, 210, 68, 255]);
    put_block(&mut c, ox + 38, oy - 1, [126, 208, 248, 255]);

    c.into_color_image()
}

/// Genera un ícono pixel-art (`16×16`) de dado tallado en marfil y madera.
pub fn generate_dice_icon() -> ColorImage {
    let mut c = PixelCanvas::new(16, 16);
    c.fill_rect(2, 2, 12, 12, [28, 20, 14, 255]);
    c.fill_rect(3, 3, 10, 10, [244, 232, 204, 255]);
    c.fill_rect(3, 3, 10, 2, [255, 250, 234, 255]);
    c.fill_rect(3, 11, 10, 2, [198, 178, 144, 255]);
    for &(px, py) in &[(5, 5), (10, 5), (7, 7), (5, 10), (10, 10)] {
        c.fill_rect(px, py, 2, 2, [58, 38, 24, 255]);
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
