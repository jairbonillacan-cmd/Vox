//! Tema visual oscuro translúcido (*obsidian glass + teal/amber*) compartido entre
//! la interfaz in-game (`vox-ui`) y el launcher nativo (`vox-launcher`).

use egui::{
    Color32, CornerRadius, FontFamily, FontId, Margin, Painter, Pos2, Rect, Shadow, Stroke,
    StrokeKind, TextStyle, Vec2, Visuals,
};
use vox_voxel::VoxelId;

/// Paleta coherente de Vox Engine v2.
pub struct VoxPalette;

impl VoxPalette {
    pub const BG_DEEP: Color32 = Color32::from_rgb(10, 14, 21);
    pub const BG_PANEL: Color32 = Color32::from_rgba_premultiplied(13, 18, 27, 232);
    pub const BG_PANEL_SOLID: Color32 = Color32::from_rgb(16, 22, 32);
    pub const BG_CARD: Color32 = Color32::from_rgba_premultiplied(21, 29, 42, 228);
    pub const BG_CARD_HOVER: Color32 = Color32::from_rgba_premultiplied(29, 40, 58, 240);
    pub const BG_INPUT: Color32 = Color32::from_rgba_premultiplied(9, 13, 20, 244);
    pub const BACKDROP_DIM: Color32 = Color32::from_rgba_premultiplied(5, 8, 13, 152);

    pub const BORDER_SUBTLE: Color32 = Color32::from_rgba_premultiplied(54, 72, 96, 155);
    pub const BORDER_BRIGHT: Color32 = Color32::from_rgba_premultiplied(88, 122, 158, 220);

    pub const ACCENT_TEAL: Color32 = Color32::from_rgb(45, 212, 191);
    pub const ACCENT_TEAL_BG: Color32 = Color32::from_rgba_premultiplied(16, 78, 76, 195);
    pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 184, 65);
    pub const ACCENT_AMBER_BG: Color32 = Color32::from_rgba_premultiplied(94, 65, 18, 205);

    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(237, 243, 250);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(154, 171, 194);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(102, 118, 142);

    pub const SUCCESS: Color32 = Color32::from_rgb(52, 211, 153);
    pub const WARNING: Color32 = Color32::from_rgb(251, 191, 36);
    pub const DANGER: Color32 = Color32::from_rgb(244, 92, 108);
    pub const DANGER_BG: Color32 = Color32::from_rgba_premultiplied(95, 28, 38, 210);
}

/// Aplica el tema dark-glass de Vox Engine v2 al `egui::Context`.
pub fn apply_vox_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();

    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(VoxPalette::TEXT_PRIMARY);
    visuals.panel_fill = VoxPalette::BG_DEEP;
    visuals.window_fill = VoxPalette::BG_PANEL;
    visuals.window_stroke = Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE);
    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.window_shadow = Shadow {
        offset: [0, 10],
        blur: 28,
        spread: 0,
        color: Color32::from_black_alpha(150),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(130),
    };
    visuals.extreme_bg_color = VoxPalette::BG_INPUT;
    visuals.faint_bg_color = Color32::from_rgba_premultiplied(24, 33, 48, 160);
    visuals.code_bg_color = VoxPalette::BG_INPUT;
    visuals.hyperlink_color = VoxPalette::ACCENT_TEAL;
    visuals.warn_fg_color = VoxPalette::WARNING;
    visuals.error_fg_color = VoxPalette::DANGER;

    visuals.selection.bg_fill = VoxPalette::ACCENT_TEAL_BG;
    visuals.selection.stroke = Stroke::new(1.0_f32, VoxPalette::ACCENT_TEAL);
    visuals.slider_trailing_fill = true;

    let rounding = CornerRadius::same(7);
    visuals.widgets.noninteractive.bg_fill = VoxPalette::BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = VoxPalette::BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, VoxPalette::TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = rounding;

    // Superficie claramente contrastada sobre BG_CARD para carriles de sliders, checkboxes y botones
    visuals.widgets.inactive.bg_fill = Color32::from_rgba_premultiplied(36, 50, 70, 244);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgba_premultiplied(29, 41, 58, 238);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, VoxPalette::BORDER_BRIGHT);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, VoxPalette::TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = rounding;

    visuals.widgets.hovered.bg_fill = Color32::from_rgba_premultiplied(45, 62, 86, 248);
    visuals.widgets.hovered.weak_bg_fill = VoxPalette::BG_CARD_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, VoxPalette::ACCENT_TEAL);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.5_f32, VoxPalette::TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = rounding;

    visuals.widgets.active.bg_fill = VoxPalette::ACCENT_TEAL_BG;
    visuals.widgets.active.weak_bg_fill = VoxPalette::ACCENT_TEAL_BG;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2_f32, VoxPalette::ACCENT_TEAL);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = rounding;

    visuals.widgets.open.bg_fill = VoxPalette::BG_CARD_HOVER;
    visuals.widgets.open.weak_bg_fill = VoxPalette::BG_CARD_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, VoxPalette::ACCENT_TEAL);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, VoxPalette::TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = rounding;

    style.visuals = visuals;
    style.spacing.item_spacing = Vec2::new(10.0, 7.5);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.window_margin = Margin::same(16);
    style.spacing.slider_width = 200.0;
    style.spacing.scroll.bar_width = 8.0;

    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(20.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Body,
        FontId::new(13.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(13.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(11.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(12.5, FontFamily::Monospace),
    );

    ctx.set_style(style);
}

/// Frame estándar de tarjeta translúcida para agrupar controles.
pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(VoxPalette::BG_CARD)
        .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 10))
}

/// Frame principal para modales flotantes (Settings / Inventario).
pub fn modal_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(VoxPalette::BG_PANEL)
        .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_BRIGHT))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(18, 14))
        .shadow(Shadow {
            offset: [0, 12],
            blur: 32,
            spread: 0,
            color: Color32::from_black_alpha(175),
        })
}

/// Frame de píldora flotante translúcida para el HUD.
pub fn hud_pill_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_rgba_premultiplied(12, 17, 26, 210))
        .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
}

/// Pinta una insignia compacta de color para categorías o estados.
pub fn pill_badge(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, fg.gamma_multiply(0.55)))
        .corner_radius(CornerRadius::same(5))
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

/// Color semántico por categoría de bioma para lectura inmediata.
pub fn biome_category_color(category: &str) -> Color32 {
    match category {
        "Forest" => Color32::from_rgb(74, 222, 128),
        "Highland" => Color32::from_rgb(192, 132, 252),
        "Arid" => Color32::from_rgb(251, 146, 60),
        "Coastal" => Color32::from_rgb(56, 189, 248),
        "Frozen" => Color32::from_rgb(147, 233, 255),
        "Volcanic" => Color32::from_rgb(248, 113, 113),
        "Mystic" => Color32::from_rgb(45, 212, 191),
        "Monumental" => Color32::from_rgb(245, 184, 65),
        "Subterranean" => Color32::from_rgb(167, 139, 250),
        _ => VoxPalette::ACCENT_TEAL,
    }
}

/// Color semántico por categoría de material voxel.
pub fn material_category_color(category: &str) -> Color32 {
    match category {
        "Stone" => Color32::from_rgb(168, 180, 196),
        "Soil" => Color32::from_rgb(186, 146, 98),
        "Wood" => Color32::from_rgb(212, 162, 108),
        "Foliage" => Color32::from_rgb(94, 214, 126),
        "Flora" => Color32::from_rgb(144, 224, 168),
        "Water" => Color32::from_rgb(56, 189, 248),
        "Emissive" => Color32::from_rgb(45, 232, 216),
        "Ruin" => Color32::from_rgb(225, 196, 128),
        _ => VoxPalette::TEXT_SECONDARY,
    }
}

/// Convierte la emisión HDR de un material emisivo en un color de resplandor UI.
pub fn voxel_emissive_glow(id: VoxelId) -> Option<Color32> {
    if !id.is_emissive() {
        return None;
    }
    let [r, g, b] = id.visual().emissive_rgb;
    let max_c = r.max(g).max(b).max(0.001);
    Some(Color32::from_rgb(
        ((r / max_c).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((g / max_c).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((b / max_c).clamp(0.0, 1.0) * 255.0).round() as u8,
    ))
}

/// Pinta una vista previa estilizada con bisel 3D y resplandor emisivo para un bloque voxel.
pub fn draw_voxel_block_preview(painter: &Painter, rect: Rect, voxel: VoxelId) {
    if voxel.is_air() {
        painter.rect_stroke(
            rect.shrink(4.0),
            CornerRadius::same(4),
            Stroke::new(1.0_f32, Color32::from_rgba_premultiplied(80, 96, 120, 90)),
            StrokeKind::Inside,
        );
        return;
    }

    let base = crate::voxel_swatch_color(voxel);
    let visual = voxel.visual();

    if let Some(glow) = voxel_emissive_glow(voxel) {
        painter.rect_filled(
            rect.expand(2.5),
            CornerRadius::same(7),
            Color32::from_rgba_unmultiplied(glow.r(), glow.g(), glow.b(), 62),
        );
    }

    let body_rect = rect.shrink(1.5);
    let alpha = if visual.is_water { 205 } else { 255 };
    let body_color = Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha);
    painter.rect_filled(body_rect, CornerRadius::same(5), body_color);

    // Franja superior iluminada (simula cara +Y recibiendo luz del cielo)
    let top_h = (body_rect.height() * 0.28).max(4.0);
    let top_rect = Rect::from_min_max(
        body_rect.min,
        Pos2::new(body_rect.max.x, body_rect.min.y + top_h),
    );
    let top_color = Color32::from_rgba_unmultiplied(
        base.r().saturating_add(44),
        base.g().saturating_add(44),
        base.b().saturating_add(44),
        alpha,
    );
    painter.rect_filled(
        top_rect,
        CornerRadius {
            nw: 5,
            ne: 5,
            sw: 0,
            se: 0,
        },
        top_color,
    );

    // Franja inferior sombreada (profundidad voxel)
    let bot_h = (body_rect.height() * 0.22).max(3.0);
    let bot_rect = Rect::from_min_max(
        Pos2::new(body_rect.min.x, body_rect.max.y - bot_h),
        body_rect.max,
    );
    let bot_color = Color32::from_rgba_unmultiplied(
        (base.r() as f32 * 0.68) as u8,
        (base.g() as f32 * 0.68) as u8,
        (base.b() as f32 * 0.68) as u8,
        alpha,
    );
    painter.rect_filled(
        bot_rect,
        CornerRadius {
            nw: 0,
            ne: 0,
            sw: 5,
            se: 5,
        },
        bot_color,
    );

    // Detalle especular sutil para agua o cristales
    if visual.roughness < 0.45 {
        let p0 = Pos2::new(body_rect.min.x + 4.0, body_rect.min.y + 4.0);
        let p1 = Pos2::new(body_rect.min.x + body_rect.width() * 0.45, body_rect.min.y + 4.0);
        painter.line_segment(
            [p0, p1],
            Stroke::new(1.5_f32, Color32::from_white_alpha(150)),
        );
    }

    let border_col = if let Some(glow) = voxel_emissive_glow(voxel) {
        glow
    } else {
        Color32::from_white_alpha(45)
    };
    painter.rect_stroke(
        body_rect,
        CornerRadius::same(5),
        Stroke::new(1.0_f32, border_col),
        StrokeKind::Inside,
    );
}

/// Pinta un fondo translúcido oscuro para modales sobre el renderizado 3D.
pub fn draw_modal_backdrop(ctx: &egui::Context, id_salt: &str) {
    let screen = ctx.screen_rect();
    egui::Area::new(egui::Id::new(id_salt))
        .fixed_pos(screen.min)
        .order(egui::Order::Middle)
        .interactable(true)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
            ui.painter()
                .rect_filled(rect, CornerRadius::ZERO, VoxPalette::BACKDROP_DIM);
        });
}
