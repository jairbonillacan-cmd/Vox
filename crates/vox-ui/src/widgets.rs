//! Widgets táctiles artesanales para juego voxel (paneles coronados con pasto, botones de
//! pasto de pradera 3D `#54b442 -> #3a8a2e`, botones de roble/nogal tallado, chips ligeros,
//! encabezados plegables, terracota y sliders de musgo/piedra).
//!
//! Exportados públicamente para compartirse 1:1 entre `vox-ui` (HUD/ESC/Inventario) y `vox-launcher`.

use std::hash::Hash;
use std::ops::RangeInclusive;

use egui::{
    Align2, Color32, CornerRadius, FontId, InnerResponse, Margin, Painter, Pos2, Rect, Response,
    Sense, Shape, Stroke, StrokeKind, Vec2,
};

use crate::pixel_art::{GRASS_BANNER_HEIGHT, GRASS_BANNER_WIDTH, grass_banner_texture};
use crate::theme::VoxPalette;

/// Construye las figuras de una caja con bisel pixel-art 3D (borde exterior oscuro, relleno,
/// bisel superior/izquierdo iluminado y sombra inferior/derecha profunda).
pub fn pixel_bevel_box_shapes(
    rect: Rect,
    fill: Color32,
    hi: Color32,
    lo: Color32,
    outer: Color32,
    bevel_px: f32,
) -> Vec<Shape> {
    let mut shapes = Vec::with_capacity(8);
    let b = bevel_px.max(1.0);
    let inner = rect.shrink(1.0);

    // Marco exterior tallado oscuro
    shapes.push(Shape::rect_filled(rect, CornerRadius::same(4), outer));
    // Cuerpo principal
    shapes.push(Shape::rect_filled(inner, CornerRadius::same(3), fill));

    if inner.width() > b * 2.0 && inner.height() > b * 2.0 {
        // Bisel superior iluminado
        shapes.push(Shape::rect_filled(
            Rect::from_min_max(inner.min, Pos2::new(inner.max.x, inner.min.y + b)),
            CornerRadius::ZERO,
            hi,
        ));
        // Bisel izquierdo iluminado
        shapes.push(Shape::rect_filled(
            Rect::from_min_max(
                Pos2::new(inner.min.x, inner.min.y + b),
                Pos2::new(inner.min.x + b, inner.max.y - b),
            ),
            CornerRadius::ZERO,
            hi.gamma_multiply(0.82),
        ));
        // Bisel inferior profundo
        shapes.push(Shape::rect_filled(
            Rect::from_min_max(Pos2::new(inner.min.x, inner.max.y - b), inner.max),
            CornerRadius::ZERO,
            lo,
        ));
        // Bisel derecho sombreado
        shapes.push(Shape::rect_filled(
            Rect::from_min_max(
                Pos2::new(inner.max.x - b, inner.min.y + b),
                Pos2::new(inner.max.x, inner.max.y - b),
            ),
            CornerRadius::ZERO,
            lo.gamma_multiply(0.90),
        ));
    }

    shapes
}

/// Pinta directamente una caja con bisel pixel-art 3D en `painter`.
pub fn draw_pixel_bevel_box(
    painter: &Painter,
    rect: Rect,
    fill: Color32,
    hi: Color32,
    lo: Color32,
    outer: Color32,
    bevel_px: f32,
) {
    for shape in pixel_bevel_box_shapes(rect, fill, hi, lo, outer, bevel_px) {
        painter.add(shape);
    }
}

/// Pinta la franja pixel-art repetible de pasto frondoso y flores silvestres a lo ancho de `rect`.
/// Dibuja baldosas explícitas (`uv <= 1.0`) para garantizar repetición nítida en cualquier backend GPU.
pub fn draw_grass_overhang_strip(ctx: &egui::Context, painter: &Painter, rect: Rect) {
    if rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }
    let tex = grass_banner_texture(ctx);
    let scale = (rect.height() / GRASS_BANNER_HEIGHT as f32).max(0.5);
    let tile_w = (GRASS_BANNER_WIDTH as f32 * scale).max(8.0);
    let mut x = rect.min.x;
    while x < rect.max.x {
        let seg_w = (rect.max.x - x).min(tile_w);
        let seg_rect = Rect::from_min_size(Pos2::new(x, rect.min.y), Vec2::new(seg_w, rect.height()));
        let u_end = (seg_w / tile_w).clamp(0.0, 1.0);
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(u_end, 1.0));
        painter.image(tex, seg_rect, uv, Color32::WHITE);
        x += tile_w;
    }
}

/// Panel principal de nogal y piedra tallada con bisel 3D cálido, sombra suave y corona
/// colgante de pasto de pradera + flores silvestres en el borde superior.
pub fn draw_grass_crowned_panel<R>(
    ui: &mut egui::Ui,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> InnerResponse<R> {
    let bg_slot = ui.painter().add(Shape::Noop);

    let inner_resp = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(Margin {
            left: 20,
            right: 20,
            top: 24,
            bottom: 14,
        })
        .show(ui, add_contents);

    let rect = inner_resp.response.rect;
    let mut bg_shapes = Vec::with_capacity(14);
    // Sombra proyectada profunda y suave bajo el panel
    bg_shapes.push(Shape::rect_filled(
        rect.translate(Vec2::new(0.0, 8.0)).expand(4.0),
        CornerRadius::same(8),
        Color32::from_black_alpha(120),
    ));
    bg_shapes.push(Shape::rect_filled(
        rect.translate(Vec2::new(0.0, 3.0)).expand(1.5),
        CornerRadius::same(6),
        Color32::from_black_alpha(95),
    ));
    bg_shapes.extend(pixel_bevel_box_shapes(
        rect,
        VoxPalette::BG_PANEL,
        VoxPalette::BEVEL_LIGHT,
        VoxPalette::BEVEL_DARK,
        VoxPalette::OUTLINE_DARK,
        2.0,
    ));

    // Sutiles juntas horizontales de mampostería cálida en el fondo del panel
    let mortar = Color32::from_rgba_unmultiplied(16, 12, 9, 36);
    let inner = rect.shrink(6.0);
    let step_y = 48.0;
    let mut y = inner.min.y + 38.0;
    while y < inner.max.y - 14.0 {
        bg_shapes.push(Shape::line_segment(
            [Pos2::new(inner.min.x, y), Pos2::new(inner.max.x, y)],
            Stroke::new(1.0_f32, mortar),
        ));
        y += step_y;
    }

    ui.painter().set(bg_slot, Shape::Vec(bg_shapes));

    // Franja colgante de pasto y flores silvestres sobre el borde superior
    let grass_rect = Rect::from_min_size(
        Pos2::new(rect.min.x - 1.0, rect.min.y - 4.0),
        Vec2::new(rect.width() + 2.0, 21.0),
    );
    draw_grass_overhang_strip(ui.ctx(), ui.painter(), grass_rect);

    inner_resp
}

/// Tarjeta interior de piedra cálida tallada con bisel limpio y espaciado aireado.
pub fn draw_carved_stone_card<R>(
    ui: &mut egui::Ui,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> InnerResponse<R> {
    let bg_slot = ui.painter().add(Shape::Noop);
    let inner_resp = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui)
        });
    let rect = inner_resp.response.rect;
    let shapes = pixel_bevel_box_shapes(
        rect,
        VoxPalette::BG_CARD,
        Color32::from_rgb(92, 75, 56),
        VoxPalette::BEVEL_DARK,
        Color32::from_rgb(22, 17, 13),
        1.5,
    );
    ui.painter().set(bg_slot, Shape::Vec(shapes));
    inner_resp
}

/// Panel de tablones de roble tallado con vetas sutiles y bisel 3D (docks, HUD y barras).
pub fn draw_oak_timber_panel<R>(
    ui: &mut egui::Ui,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> InnerResponse<R> {
    let bg_slot = ui.painter().add(Shape::Noop);
    let inner_resp = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, add_contents);

    let rect = inner_resp.response.rect;
    let mut shapes = pixel_bevel_box_shapes(
        rect,
        VoxPalette::OAK_FRAME,
        VoxPalette::OAK_HIGHLIGHT,
        VoxPalette::OAK_DARK,
        VoxPalette::OUTLINE_DARK,
        2.0,
    );

    // Vetas horizontales sutiles de madera de nogal/roble
    let grain = Color32::from_rgba_unmultiplied(34, 21, 11, 56);
    let inner = rect.shrink(4.0);
    let mut gy = inner.min.y + 8.0;
    while gy < inner.max.y - 4.0 {
        shapes.push(Shape::line_segment(
            [Pos2::new(inner.min.x, gy), Pos2::new(inner.max.x, gy)],
            Stroke::new(1.0_f32, grain),
        ));
        gy += 10.0;
    }

    ui.painter().set(bg_slot, Shape::Vec(shapes));
    inner_resp
}

/// Pinta un destello pixel-art dorado de 4 puntas (sin depender de glifos Unicode).
pub fn paint_pixel_sparkle(painter: &Painter, center: Pos2, radius: f32, color: Color32) {
    let c = Pos2::new(center.x.round(), center.y.round());
    let r = radius.max(3.0);
    painter.circle_filled(
        c,
        r * 1.15,
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 52),
    );
    painter.rect_filled(
        Rect::from_center_size(c, Vec2::new(2.0, r * 2.0)),
        CornerRadius::ZERO,
        color,
    );
    painter.rect_filled(
        Rect::from_center_size(c, Vec2::new(r * 2.0, 2.0)),
        CornerRadius::ZERO,
        color,
    );
    painter.rect_filled(
        Rect::from_center_size(c, Vec2::splat((r * 0.85).max(3.0))),
        CornerRadius::ZERO,
        color,
    );
    painter.rect_filled(
        Rect::from_center_size(c, Vec2::splat(2.0)),
        CornerRadius::ZERO,
        Color32::from_rgb(255, 250, 224),
    );
}

/// Encabezado cálido de sección con pequeño rombo de musgo esmeralda.
pub fn vox_section_header(ui: &mut egui::Ui, title: &str) {
    ui.horizontal(|ui| {
        let (pip_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
        let c = pip_rect.center();
        let r = 4.0;
        ui.painter().add(Shape::convex_polygon(
            vec![
                Pos2::new(c.x, c.y - r),
                Pos2::new(c.x + r, c.y),
                Pos2::new(c.x, c.y + r),
                Pos2::new(c.x - r, c.y),
            ],
            VoxPalette::GRASS_BRIGHT,
            Stroke::new(1.0_f32, VoxPalette::GRASS_DEEP),
        ));
        ui.label(
            egui::RichText::new(title)
                .size(13.0)
                .strong()
                .color(VoxPalette::GOLD_SUN),
        );
    });
}

/// Botón táctil robusto de **Pasto de Pradera** (`#54b442 -> #3a8a2e`) con bisel soleado superior,
/// sombra cálida, labio inferior 3D de musgo profundo y hundimiento físico al pulsar.
pub fn vox_grass_button(ui: &mut egui::Ui, label: &str, big: bool) -> Response {
    let font = FontId::proportional(if big { 15.5 } else { 13.0 });
    let text_galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, VoxPalette::TEXT_PRIMARY);
    let pad_x = if big { 24.0 } else { 15.0 };
    let height = if big { 42.0 } else { 30.0 };
    let min_w = if big { 152.0 } else { 78.0 };
    let width = (text_galley.size().x + pad_x * 2.0).max(min_w);
    vox_grass_button_sized(ui, label, big, Vec2::new(width, height))
}

/// Variante de tamaño explícito de `vox_grass_button` (ideal para botones de ancho completo en tarjetas).
pub fn vox_grass_button_sized(
    ui: &mut egui::Ui,
    label: &str,
    big: bool,
    desired: Vec2,
) -> Response {
    let font = FontId::proportional(if big { 15.5 } else { 13.0 });
    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_enabled() {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let enabled = ui.is_enabled();
        let hovered = enabled && response.hovered();
        let pressed = enabled && response.is_pointer_button_down_on();
        let lip = if big { 4.5 } else { 3.5 };
        let press_shift = if pressed { 2.0 } else { 0.0 };

        let painter = ui.painter();
        // Sombra suave bajo el botón
        painter.rect_filled(
            rect.translate(Vec2::new(0.0, 2.5)),
            CornerRadius::same(5),
            Color32::from_black_alpha(95),
        );
        if hovered && !pressed {
            painter.rect_filled(
                rect.expand(2.0),
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(138, 220, 98, 52),
            );
        }

        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.min.x, rect.min.y + press_shift),
            rect.max,
        );

        let (top_body, low_body, hi, deep, outline, fg) = if !enabled {
            (
                Color32::from_rgb(56, 72, 50),
                Color32::from_rgb(46, 60, 42),
                Color32::from_rgb(76, 94, 68),
                Color32::from_rgb(32, 44, 28),
                VoxPalette::OUTLINE_DARK,
                VoxPalette::TEXT_MUTED,
            )
        } else if pressed {
            (
                VoxPalette::GRASS_SHADE,
                Color32::from_rgb(46, 114, 36),
                VoxPalette::GRASS_BRIGHT,
                VoxPalette::GRASS_DEEP,
                Color32::from_rgb(16, 36, 13),
                VoxPalette::TEXT_PRIMARY,
            )
        } else if hovered {
            (
                Color32::from_rgb(98, 196, 76),
                Color32::from_rgb(68, 156, 54),
                Color32::from_rgb(164, 236, 118),
                Color32::from_rgb(38, 92, 30),
                Color32::from_rgb(18, 42, 15),
                Color32::WHITE,
            )
        } else {
            (
                VoxPalette::GRASS_BRIGHT,
                VoxPalette::GRASS_SHADE,
                VoxPalette::GRASS_HIGHLIGHT,
                VoxPalette::GRASS_DEEP,
                Color32::from_rgb(18, 38, 14),
                VoxPalette::TEXT_PRIMARY,
            )
        };

        painter.rect_filled(draw_rect, CornerRadius::same(5), outline);
        let inner = draw_rect.shrink(1.5);
        // Degradado orgánico de 2 tonos (#54b442 -> #3a8a2e)
        painter.rect_filled(inner, CornerRadius::same(4), low_body);
        let upper_half = Rect::from_min_max(
            inner.min,
            Pos2::new(inner.max.x, inner.min.y + inner.height() * 0.54),
        );
        painter.rect_filled(upper_half, CornerRadius::same(3), top_body);

        // Labio inferior 3D de musgo profundo
        let eff_lip = (lip - press_shift * 0.6).max(1.5);
        let bot_rect = Rect::from_min_max(
            Pos2::new(inner.min.x, inner.max.y - eff_lip),
            inner.max,
        );
        painter.rect_filled(bot_rect, CornerRadius::same(2), deep);

        // Brillo soleado superior
        let top_h = if big { 3.0 } else { 2.0 };
        let top_rect = Rect::from_min_max(
            inner.min,
            Pos2::new(inner.max.x, inner.min.y + top_h),
        );
        painter.rect_filled(top_rect, CornerRadius::same(2), hi);

        // Texto centrado con sombra tallada oscura
        let text_center = Pos2::new(
            inner.center().x,
            (inner.min.y + inner.max.y - eff_lip) * 0.5 + 0.5,
        );
        painter.text(
            text_center + Vec2::new(0.0, 1.5),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_rgba_unmultiplied(14, 32, 11, 215),
        );
        painter.text(text_center, Align2::CENTER_CENTER, label, font, fg);
    }

    response
}

/// Botón tallado de **Roble / Nogal Cálido** con corona verde pradera y borde dorado cuando está `selected`.
pub fn vox_wood_button(ui: &mut egui::Ui, label: &str, selected: bool) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, VoxPalette::TEXT_PRIMARY);
    let desired = Vec2::new((galley.size().x + 24.0).max(64.0), 30.0);
    vox_wood_button_sized(ui, label, selected, desired)
}

/// Variante de tamaño explícito de `vox_wood_button` para menús simétricos y barras segmentadas.
pub fn vox_wood_button_sized(
    ui: &mut egui::Ui,
    label: &str,
    selected: bool,
    desired: Vec2,
) -> Response {
    let font = FontId::proportional(if desired.y >= 36.0 { 14.0 } else { 13.0 });
    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_enabled() {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let enabled = ui.is_enabled();
        let hovered = enabled && response.hovered();
        let pressed = enabled && response.is_pointer_button_down_on();
        let shift = if pressed { 1.5 } else { 0.0 };

        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.min.x, rect.min.y + shift),
            rect.max,
        );

        let (body, hi, lo, text_col) = if !enabled {
            (
                Color32::from_rgb(54, 44, 34),
                Color32::from_rgb(72, 60, 48),
                VoxPalette::BEVEL_DARK,
                VoxPalette::TEXT_MUTED,
            )
        } else if selected {
            (
                Color32::from_rgb(108, 76, 44),
                VoxPalette::GRASS_HIGHLIGHT,
                VoxPalette::OAK_DARK,
                VoxPalette::GOLD_BRIGHT,
            )
        } else if hovered {
            (
                VoxPalette::OAK_HOVER,
                Color32::from_rgb(168, 126, 82),
                VoxPalette::OAK_DARK,
                VoxPalette::TEXT_PRIMARY,
            )
        } else {
            (
                VoxPalette::OAK_BODY,
                VoxPalette::OAK_HIGHLIGHT,
                VoxPalette::OAK_DARK,
                VoxPalette::TEXT_PRIMARY,
            )
        };

        let painter = ui.painter();
        painter.rect_filled(
            rect.translate(Vec2::new(0.0, 2.0)),
            CornerRadius::same(4),
            Color32::from_black_alpha(75),
        );
        draw_pixel_bevel_box(
            painter,
            draw_rect,
            body,
            hi,
            lo,
            if selected {
                VoxPalette::GOLD_SUN
            } else if hovered {
                VoxPalette::BORDER_BRIGHT
            } else {
                VoxPalette::OUTLINE_DARK
            },
            1.8,
        );

        // Remate de pasto verde en la parte superior cuando está seleccionado
        if selected {
            let cap = Rect::from_min_max(
                Pos2::new(draw_rect.min.x + 2.5, draw_rect.min.y + 1.5),
                Pos2::new(draw_rect.max.x - 2.5, draw_rect.min.y + 4.0),
            );
            painter.rect_filled(cap, CornerRadius::same(1), VoxPalette::GRASS_BRIGHT);
        }

        // Sutil veta horizontal de madera
        let grain_y = draw_rect.center().y + 3.5;
        painter.line_segment(
            [
                Pos2::new(draw_rect.min.x + 5.0, grain_y),
                Pos2::new(draw_rect.max.x - 5.0, grain_y),
            ],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(34, 21, 11, 48)),
        );

        let tc = Pos2::new(
            draw_rect.center().x,
            draw_rect.center().y + if selected { 0.5 } else { 0.0 },
        );
        painter.text(
            tc + Vec2::new(0.0, 1.0),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_black_alpha(165),
        );
        painter.text(tc, Align2::CENTER_CENTER, label, font, text_col);
    }

    response
}

/// Chip táctil más esbelto (`25px`) para filtros rápidos (categorías de inventario, biomas y horas).
pub fn vox_chip_button(ui: &mut egui::Ui, label: &str, selected: bool) -> Response {
    let font = FontId::proportional(12.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), VoxPalette::TEXT_PRIMARY);
    let desired = Vec2::new((galley.size().x + 20.0).max(46.0), 25.0);

    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_enabled() {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let hovered = ui.is_enabled() && response.hovered();
        let painter = ui.painter();
        let (fill, stroke, text_col) = if selected {
            (
                VoxPalette::MOSS_DARK_BG,
                Stroke::new(1.3_f32, VoxPalette::GRASS_BRIGHT),
                VoxPalette::GRASS_HIGHLIGHT,
            )
        } else if hovered {
            (
                VoxPalette::BG_CARD_HOVER,
                Stroke::new(1.0_f32, VoxPalette::GOLD_SUN),
                VoxPalette::TEXT_PRIMARY,
            )
        } else {
            (
                VoxPalette::BG_INPUT,
                Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE),
                VoxPalette::TEXT_SECONDARY,
            )
        };
        painter.rect_filled(rect, CornerRadius::same(5), fill);
        painter.rect_stroke(rect, CornerRadius::same(5), stroke, StrokeKind::Inside);
        painter.text(rect.center(), Align2::CENTER_CENTER, label, font, text_col);
    }
    response
}

/// Botón limpio de retorno con flecha izquierda geométrica pintada a mano (cero fallos de fuente).
pub fn vox_back_button(ui: &mut egui::Ui, label: &str) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), VoxPalette::TEXT_PRIMARY);
    let desired = Vec2::new((galley.size().x + 34.0).max(86.0), 30.0);

    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_enabled() {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let hovered = ui.is_enabled() && response.hovered();
        let pressed = ui.is_enabled() && response.is_pointer_button_down_on();
        let shift = if pressed { 1.0 } else { 0.0 };
        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.min.x, rect.min.y + shift),
            rect.max,
        );
        let painter = ui.painter();
        draw_pixel_bevel_box(
            painter,
            draw_rect,
            if hovered {
                VoxPalette::OAK_HOVER
            } else {
                VoxPalette::OAK_BODY
            },
            if hovered {
                Color32::from_rgb(168, 126, 82)
            } else {
                VoxPalette::OAK_HIGHLIGHT
            },
            VoxPalette::OAK_DARK,
            if hovered {
                VoxPalette::GOLD_SUN
            } else {
                VoxPalette::OUTLINE_DARK
            },
            1.5,
        );

        let cy = draw_rect.center().y;
        let ax = draw_rect.min.x + 12.0;
        let arrow_col = if hovered {
            VoxPalette::GOLD_BRIGHT
        } else {
            VoxPalette::TEXT_PRIMARY
        };
        let stroke = Stroke::new(1.8_f32, arrow_col);
        painter.line_segment([Pos2::new(ax + 4.0, cy - 4.0), Pos2::new(ax, cy)], stroke);
        painter.line_segment([Pos2::new(ax, cy), Pos2::new(ax + 4.0, cy + 4.0)], stroke);
        painter.line_segment([Pos2::new(ax + 0.5, cy), Pos2::new(ax + 8.5, cy)], stroke);

        let text_pos = Pos2::new(draw_rect.min.x + 26.0, cy);
        painter.text(
            text_pos + Vec2::new(0.0, 1.0),
            Align2::LEFT_CENTER,
            label,
            font.clone(),
            Color32::from_black_alpha(150),
        );
        painter.text(text_pos, Align2::LEFT_CENTER, label, font, arrow_col);
    }
    response
}

/// Barra plegable artesanal en madera/piedra con chevrón geométrico limpio.
/// Devuelve `true` si el estado `open` cambió al hacer clic.
pub fn vox_collapsible_header(
    ui: &mut egui::Ui,
    open: &mut bool,
    title: &str,
    subtitle: Option<&str>,
) -> bool {
    let width = ui.available_width().max(180.0);
    let desired = Vec2::new(width, 36.0);
    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_enabled() {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }

    let mut toggled = false;
    if response.clicked() {
        *open = !*open;
        toggled = true;
    }

    if ui.is_rect_visible(rect) {
        let hovered = response.hovered();
        let painter = ui.painter();
        draw_pixel_bevel_box(
            painter,
            rect,
            if *open {
                Color32::from_rgb(56, 45, 34)
            } else if hovered {
                VoxPalette::BG_CARD_HOVER
            } else {
                VoxPalette::BG_CARD
            },
            if *open {
                VoxPalette::OAK_HIGHLIGHT
            } else {
                Color32::from_rgb(88, 72, 54)
            },
            VoxPalette::BEVEL_DARK,
            if hovered || *open {
                VoxPalette::GOLD_SUN
            } else {
                VoxPalette::OUTLINE_DARK
            },
            1.5,
        );

        // Chevrón geométrico pintado (▸ cerrado / ▾ abierto)
        let cx = rect.min.x + 16.0;
        let cy = rect.center().y;
        let chev_col = if *open {
            VoxPalette::GRASS_HIGHLIGHT
        } else {
            VoxPalette::GOLD_SUN
        };
        let tri = if *open {
            vec![
                Pos2::new(cx - 4.5, cy - 2.5),
                Pos2::new(cx + 4.5, cy - 2.5),
                Pos2::new(cx, cy + 3.5),
            ]
        } else {
            vec![
                Pos2::new(cx - 2.5, cy - 4.5),
                Pos2::new(cx + 3.5, cy),
                Pos2::new(cx - 2.5, cy + 4.5),
            ]
        };
        painter.add(Shape::convex_polygon(tri, chev_col, Stroke::NONE));

        painter.text(
            Pos2::new(rect.min.x + 30.0, cy),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(13.5),
            if *open || hovered {
                VoxPalette::TEXT_PRIMARY
            } else {
                VoxPalette::TEXT_SECONDARY
            },
        );

        if let Some(sub) = subtitle {
            painter.text(
                Pos2::new(rect.max.x - 12.0, cy),
                Align2::RIGHT_CENTER,
                sub,
                FontId::proportional(11.5),
                VoxPalette::TEXT_MUTED,
            );
        }
    }

    toggled
}

/// Botón de **Terracota** rojo ladrillo con bisel cálido para Salir / Eliminar.
pub fn vox_terracotta_button(ui: &mut egui::Ui, label: &str) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, VoxPalette::TEXT_PRIMARY);
    let desired = Vec2::new((galley.size().x + 24.0).max(80.0), 30.0);
    vox_terracotta_button_sized(ui, label, desired)
}

/// Variante de tamaño explícito de `vox_terracotta_button`.
pub fn vox_terracotta_button_sized(ui: &mut egui::Ui, label: &str, desired: Vec2) -> Response {
    let font = FontId::proportional(13.0);
    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_enabled() {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let enabled = ui.is_enabled();
        let hovered = enabled && response.hovered();
        let pressed = enabled && response.is_pointer_button_down_on();
        let shift = if pressed { 1.5 } else { 0.0 };

        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.min.x, rect.min.y + shift),
            rect.max,
        );

        let (body, hi, lo) = if !enabled {
            (
                Color32::from_rgb(82, 46, 42),
                Color32::from_rgb(104, 62, 56),
                Color32::from_rgb(46, 22, 20),
            )
        } else if hovered {
            (
                VoxPalette::TERRACOTTA_HOVER,
                Color32::from_rgb(222, 118, 98),
                VoxPalette::TERRACOTTA_DEEP,
            )
        } else {
            (
                VoxPalette::TERRACOTTA_BODY,
                VoxPalette::TERRACOTTA_HIGHLIGHT,
                VoxPalette::TERRACOTTA_DEEP,
            )
        };

        let painter = ui.painter();
        painter.rect_filled(
            rect.translate(Vec2::new(0.0, 2.0)),
            CornerRadius::same(4),
            Color32::from_black_alpha(75),
        );
        draw_pixel_bevel_box(
            painter,
            draw_rect,
            body,
            hi,
            lo,
            Color32::from_rgb(38, 16, 13),
            1.8,
        );

        let tc = draw_rect.center();
        painter.text(
            tc + Vec2::new(0.0, 1.0),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_black_alpha(175),
        );
        painter.text(tc, Align2::CENTER_CENTER, label, font, VoxPalette::TEXT_PRIMARY);
    }

    response
}

/// Checkbox táctil de piedra hundida con relleno de pasto verde y palomita soleada.
pub fn vox_nature_checkbox(ui: &mut egui::Ui, checked: &mut bool, label: &str) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), VoxPalette::TEXT_PRIMARY);
    let box_sz = 18.0;
    let gap = 7.0;
    let desired = Vec2::new(box_sz + gap + galley.size().x + 4.0, 22.0);

    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_enabled() {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    if response.clicked() {
        *checked = !*checked;
        response.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let enabled = ui.is_enabled();
        let hovered = enabled && response.hovered();
        let painter = ui.painter();

        let box_rect = Rect::from_min_size(
            Pos2::new(rect.min.x, rect.center().y - box_sz * 0.5),
            Vec2::splat(box_sz),
        );

        if *checked {
            draw_pixel_bevel_box(
                painter,
                box_rect,
                VoxPalette::GRASS_BRIGHT,
                VoxPalette::GRASS_HIGHLIGHT,
                VoxPalette::GRASS_DEEP,
                if hovered {
                    VoxPalette::GOLD_SUN
                } else {
                    VoxPalette::OUTLINE_DARK
                },
                1.5,
            );
            let p0 = Pos2::new(box_rect.min.x + 4.5, box_rect.center().y + 0.5);
            let p1 = Pos2::new(box_rect.center().x - 1.0, box_rect.max.y - 5.0);
            let p2 = Pos2::new(box_rect.max.x - 4.0, box_rect.min.y + 5.0);
            painter.line_segment([p0, p1], Stroke::new(2.2_f32, Color32::WHITE));
            painter.line_segment([p1, p2], Stroke::new(2.2_f32, Color32::WHITE));
        } else {
            draw_pixel_bevel_box(
                painter,
                box_rect,
                VoxPalette::BG_INPUT,
                VoxPalette::BEVEL_DARK,
                Color32::from_rgb(76, 62, 48),
                if hovered {
                    VoxPalette::GOLD_SUN
                } else {
                    VoxPalette::BORDER_SUBTLE
                },
                1.5,
            );
        }

        let text_col = if !enabled {
            VoxPalette::TEXT_MUTED
        } else if hovered {
            VoxPalette::TEXT_PRIMARY
        } else {
            VoxPalette::TEXT_SECONDARY
        };
        painter.text(
            Pos2::new(box_rect.max.x + gap, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            font,
            text_col,
        );
    }

    response
}

/// Slider artesanal en ranura de piedra tallada con relleno verde pradera (`#54b442`),
/// perilla táctil de roble/oro y valor formateado mostrado UNA SOLA VEZ a la derecha.
pub fn vox_nature_slider(
    ui: &mut egui::Ui,
    id_salt: impl Hash,
    value: &mut f32,
    range: RangeInclusive<f32>,
    step: Option<f32>,
    value_text: impl Fn(f32) -> String,
) -> Response {
    vox_nature_slider_sized(ui, id_salt, value, range, step, 190.0, 92.0, value_text)
}

/// Variante de ancho configurable de `vox_nature_slider` (ideal para rejillas compactas 2×2).
#[allow(clippy::too_many_arguments)]
pub fn vox_nature_slider_sized(
    ui: &mut egui::Ui,
    id_salt: impl Hash,
    value: &mut f32,
    range: RangeInclusive<f32>,
    step: Option<f32>,
    track_w: f32,
    pill_w: f32,
    value_text: impl Fn(f32) -> String,
) -> Response {
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(f32::EPSILON);

    let track_w = track_w.max(60.0);
    let pill_w = pill_w.max(42.0);
    let gap = if pill_w <= 56.0 { 6.0_f32 } else { 10.0_f32 };
    let total_h = 24.0_f32;
    let desired = Vec2::new(track_w + gap + pill_w, total_h);

    let (full_rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let track_hit_rect = Rect::from_min_size(full_rect.min, Vec2::new(track_w, total_h));
    let id = ui.make_persistent_id(id_salt);
    let mut response = ui.interact(track_hit_rect, id, Sense::click_and_drag());
    let enabled = ui.is_enabled();
    if enabled {
        let cursor = if response.dragged() {
            egui::CursorIcon::Grabbing
        } else {
            egui::CursorIcon::Grab
        };
        response = response.on_hover_cursor(cursor);
    }
    let thumb_w = 13.0_f32;
    let groove_pad = thumb_w * 0.5;
    let usable_w = (track_w - thumb_w).max(1.0);

    if enabled && (response.dragged() || response.clicked())
        && let Some(pointer_pos) = response.interact_pointer_pos()
    {
        let t = ((pointer_pos.x - (track_hit_rect.min.x + groove_pad)) / usable_w).clamp(0.0, 1.0);
        let mut next = min_v + t * span;
        if let Some(s) = step
            && s > 0.0
        {
            next = (next / s).round() * s;
        }
        next = next.clamp(min_v, max_v);
        if (next - *value).abs() > 1e-6 {
            *value = next;
            response.mark_changed();
        }
    }

    if ui.is_rect_visible(full_rect) {
        let painter = ui.painter();
        let norm = ((*value - min_v) / span).clamp(0.0, 1.0);
        let cy = track_hit_rect.center().y;

        // Ranura hundida de piedra tallada
        let groove_rect = Rect::from_center_size(
            Pos2::new(track_hit_rect.center().x, cy),
            Vec2::new(track_w, 11.0),
        );
        draw_pixel_bevel_box(
            painter,
            groove_rect,
            VoxPalette::BG_INPUT,
            Color32::from_rgb(15, 11, 8),
            Color32::from_rgb(76, 62, 48),
            VoxPalette::OUTLINE_DARK,
            1.5,
        );

        // Relleno verde pradera soleado
        let fill_inner = groove_rect.shrink(2.0);
        let fill_w = (fill_inner.width() * norm).clamp(0.0, fill_inner.width());
        if fill_w > 1.5 {
            let fill_rect = Rect::from_min_size(fill_inner.min, Vec2::new(fill_w, fill_inner.height()));
            let body_col = if enabled {
                VoxPalette::GRASS_BRIGHT
            } else {
                Color32::from_rgb(66, 86, 60)
            };
            let hi_col = if enabled {
                VoxPalette::GRASS_HIGHLIGHT
            } else {
                Color32::from_rgb(88, 108, 82)
            };
            painter.rect_filled(fill_rect, CornerRadius::same(1), body_col);
            painter.rect_filled(
                Rect::from_min_size(fill_rect.min, Vec2::new(fill_rect.width(), 2.0)),
                CornerRadius::ZERO,
                hi_col,
            );
        }

        // Perilla tallada de roble y oro
        let thumb_cx = track_hit_rect.min.x + groove_pad + norm * usable_w;
        let active = enabled && (response.hovered() || response.dragged());
        let thumb_h = if active { 21.0 } else { 19.0 };
        let thumb_rect = Rect::from_center_size(Pos2::new(thumb_cx, cy), Vec2::new(thumb_w, thumb_h));
        draw_pixel_bevel_box(
            painter,
            thumb_rect,
            if active {
                VoxPalette::GOLD_SUN
            } else {
                VoxPalette::OAK_HIGHLIGHT
            },
            if active {
                VoxPalette::GOLD_BRIGHT
            } else {
                Color32::from_rgb(202, 160, 104)
            },
            VoxPalette::OAK_DARK,
            VoxPalette::OUTLINE_DARK,
            1.5,
        );
        painter.line_segment(
            [
                Pos2::new(thumb_cx, thumb_rect.min.y + 5.0),
                Pos2::new(thumb_cx, thumb_rect.max.y - 5.0),
            ],
            Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(44, 28, 14, 150)),
        );

        // Etiqueta única de valor en piedra tallada a la derecha
        let pill_rect = Rect::from_min_size(
            Pos2::new(track_hit_rect.max.x + gap, full_rect.min.y + 1.0),
            Vec2::new(pill_w, total_h - 2.0),
        );
        painter.rect_filled(pill_rect, CornerRadius::same(4), VoxPalette::BG_INPUT);
        painter.rect_stroke(
            pill_rect,
            CornerRadius::same(4),
            Stroke::new(
                1.0_f32,
                if active {
                    VoxPalette::GOLD_SUN
                } else {
                    VoxPalette::BORDER_SUBTLE
                },
            ),
            StrokeKind::Inside,
        );
        painter.text(
            pill_rect.center(),
            Align2::CENTER_CENTER,
            value_text(*value),
            FontId::monospace(11.5),
            if enabled {
                VoxPalette::GOLD_BRIGHT
            } else {
                VoxPalette::TEXT_MUTED
            },
        );
    }

    response
}

/// Variante entera (`u32`) de `vox_nature_slider` con paso exacto de `1`.
pub fn vox_nature_slider_u32(
    ui: &mut egui::Ui,
    id_salt: impl Hash,
    value: &mut u32,
    range: RangeInclusive<u32>,
    value_text: impl Fn(u32) -> String,
) -> Response {
    let mut fval = *value as f32;
    let fmin = *range.start() as f32;
    let fmax = *range.end() as f32;
    let resp = vox_nature_slider(ui, id_salt, &mut fval, fmin..=fmax, Some(1.0), |v| {
        value_text(v.round() as u32)
    });
    if resp.changed() {
        *value = fval.round().clamp(fmin, fmax) as u32;
    }
    resp
}
