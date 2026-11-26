//! Widgets táctiles artesanales para juego voxel (paneles coronados con pasto, botones de
//! pasto esmeralda 3D, botones de roble tallado, botones de terracota y sliders de musgo/piedra).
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
    shapes.push(Shape::rect_filled(rect, CornerRadius::same(3), outer));
    // Cuerpo principal
    shapes.push(Shape::rect_filled(inner, CornerRadius::same(2), fill));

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
            hi.gamma_multiply(0.84),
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
            lo.gamma_multiply(0.92),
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

/// Panel principal de piedra y madera tallada (`#2a231c`) con bisel 3D pixelado y corona
/// colgante de pasto verde esmeralda + flores silvestres en el borde superior.
pub fn draw_grass_crowned_panel<R>(
    ui: &mut egui::Ui,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> InnerResponse<R> {
    let bg_slot = ui.painter().add(Shape::Noop);

    let inner_resp = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(Margin {
            left: 18,
            right: 18,
            top: 22,
            bottom: 12,
        })
        .show(ui, add_contents);

    let rect = inner_resp.response.rect;
    let mut bg_shapes = Vec::with_capacity(14);
    // Sombra proyectada cálida bajo el panel
    bg_shapes.push(Shape::rect_filled(
        rect.translate(Vec2::new(0.0, 6.0)).expand(2.0),
        CornerRadius::same(6),
        Color32::from_black_alpha(110),
    ));
    bg_shapes.extend(pixel_bevel_box_shapes(
        rect,
        VoxPalette::BG_PANEL,
        VoxPalette::BEVEL_LIGHT,
        VoxPalette::BEVEL_DARK,
        VoxPalette::OUTLINE_DARK,
        2.5,
    ));

    // Sutiles juntas de bloques de piedra cálida en el fondo del panel
    let mortar = Color32::from_rgba_unmultiplied(18, 14, 10, 48);
    let inner = rect.shrink(5.0);
    let step_y = 44.0;
    let mut y = inner.min.y + 34.0;
    while y < inner.max.y - 12.0 {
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
        Vec2::new(rect.width() + 2.0, 22.0),
    );
    draw_grass_overhang_strip(ui.ctx(), ui.painter(), grass_rect);

    inner_resp
}

/// Tarjeta interior de piedra cálida tallada (`#332b22`) con bisel 3D limpio.
pub fn draw_carved_stone_card<R>(
    ui: &mut egui::Ui,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> InnerResponse<R> {
    let bg_slot = ui.painter().add(Shape::Noop);
    let inner_resp = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(Margin::symmetric(14, 8))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui)
        });
    let rect = inner_resp.response.rect;
    let shapes = pixel_bevel_box_shapes(
        rect,
        VoxPalette::BG_CARD,
        Color32::from_rgb(90, 74, 56),
        VoxPalette::BEVEL_DARK,
        Color32::from_rgb(24, 19, 14),
        1.5,
    );
    ui.painter().set(bg_slot, Shape::Vec(shapes));
    inner_resp
}

/// Panel de tablones de roble tallado con vetas sutiles y bisel 3D (útil para docks, HUD y sidebar).
pub fn draw_oak_timber_panel<R>(
    ui: &mut egui::Ui,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> InnerResponse<R> {
    let bg_slot = ui.painter().add(Shape::Noop);
    let inner_resp = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(Margin::symmetric(12, 9))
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

    // Vetas horizontales sutiles de madera de roble
    let grain = Color32::from_rgba_unmultiplied(38, 24, 13, 62);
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

/// Pinta un destello pixel-art dorado de 4 puntas (evita dependencias de glifos Unicode).
pub fn paint_pixel_sparkle(painter: &Painter, center: Pos2, radius: f32, color: Color32) {
    let c = Pos2::new(center.x.round(), center.y.round());
    let r = radius.max(3.0);
    // Halo suave cálido
    painter.circle_filled(
        c,
        r * 1.15,
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 52),
    );
    // Brazos pixel-art vertical y horizontal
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
    // Núcleo cálido y destello central brillante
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

/// Encabezado cálido de sección con pequeño rombo de musgo esmeralda y línea tallada.
pub fn vox_section_header(ui: &mut egui::Ui, title: &str) {
    ui.horizontal(|ui| {
        let (pip_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
        let c = pip_rect.center();
        let r = 4.2;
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

/// Botón táctil robusto de **Pasto Esmeralda** con bisel soleado superior (`#86db5c`),
/// cuerpo verde frondoso (`#4da83b`), grosor inferior 3D de musgo (`#24541c`) y hundimiento físico al pulsar.
pub fn vox_grass_button(ui: &mut egui::Ui, label: &str, big: bool) -> Response {
    let font = FontId::proportional(if big { 15.5 } else { 13.0 });
    let text_galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let pad_x = if big { 22.0 } else { 14.0 };
    let height = if big { 40.0 } else { 30.0 };
    let min_w = if big { 148.0 } else { 78.0 };
    let desired = Vec2::new((text_galley.size().x + pad_x * 2.0).max(min_w), height);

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
        if hovered && !pressed {
            painter.rect_filled(
                rect.expand(2.0),
                CornerRadius::same(5),
                Color32::from_rgba_unmultiplied(134, 219, 92, 54),
            );
        }

        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.min.x, rect.min.y + press_shift),
            rect.max,
        );

        let (body, hi, deep, outline, fg) = if !enabled {
            (
                Color32::from_rgb(56, 72, 50),
                Color32::from_rgb(76, 94, 68),
                Color32::from_rgb(34, 46, 30),
                VoxPalette::OUTLINE_DARK,
                VoxPalette::TEXT_MUTED,
            )
        } else if pressed {
            (
                Color32::from_rgb(64, 146, 48),
                Color32::from_rgb(104, 192, 74),
                VoxPalette::GRASS_DEEP,
                Color32::from_rgb(18, 36, 14),
                VoxPalette::TEXT_PRIMARY,
            )
        } else if hovered {
            (
                Color32::from_rgb(92, 188, 70),
                Color32::from_rgb(160, 238, 114),
                Color32::from_rgb(38, 92, 30),
                Color32::from_rgb(20, 42, 16),
                Color32::WHITE,
            )
        } else {
            (
                VoxPalette::GRASS_MID,
                VoxPalette::GRASS_HIGHLIGHT,
                VoxPalette::GRASS_DEEP,
                Color32::from_rgb(20, 40, 15),
                VoxPalette::TEXT_PRIMARY,
            )
        };

        painter.rect_filled(draw_rect, CornerRadius::same(4), outline);
        let inner = draw_rect.shrink(1.5);
        painter.rect_filled(inner, CornerRadius::same(3), body);

        // Labio inferior 3D de musgo profundo
        let eff_lip = (lip - press_shift * 0.6).max(1.5);
        let bot_rect = Rect::from_min_max(
            Pos2::new(inner.min.x, inner.max.y - eff_lip),
            inner.max,
        );
        painter.rect_filled(bot_rect, CornerRadius::same(2), deep);

        // Brillo soleado superior (briznas de luz)
        let top_h = if big { 3.5 } else { 2.5 };
        let top_rect = Rect::from_min_max(
            inner.min,
            Pos2::new(inner.max.x, inner.min.y + top_h),
        );
        painter.rect_filled(top_rect, CornerRadius::same(2), hi);

        // Texto centrado con sombra tallada oscura
        let text_center = Pos2::new(inner.center().x, (inner.min.y + inner.max.y - eff_lip) * 0.5 + 0.5);
        painter.text(
            text_center + Vec2::new(0.0, 1.5),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            Color32::from_rgba_unmultiplied(15, 34, 12, 210),
        );
        painter.text(text_center, Align2::CENTER_CENTER, label, font, fg);
    }

    response
}

/// Botón tallado de **Roble Cálido** (`#5e4126`) con biseles `#8c6640` / `#332112` y
/// corona verde musgo + borde dorado soleado cuando está `selected`.
pub fn vox_wood_button(ui: &mut egui::Ui, label: &str, selected: bool) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), VoxPalette::TEXT_PRIMARY);
    let desired = Vec2::new((galley.size().x + 22.0).max(62.0), 28.0);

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
                Color32::from_rgb(106, 74, 42),
                VoxPalette::GRASS_HIGHLIGHT,
                VoxPalette::OAK_DARK,
                VoxPalette::GOLD_BRIGHT,
            )
        } else if hovered {
            (
                VoxPalette::OAK_HOVER,
                Color32::from_rgb(162, 122, 78),
                VoxPalette::OAK_DARK,
                VoxPalette::TEXT_PRIMARY,
            )
        } else {
            (
                VoxPalette::OAK_BODY,
                VoxPalette::OAK_HIGHLIGHT,
                VoxPalette::OAK_DARK,
                VoxPalette::TEXT_SECONDARY,
            )
        };

        let painter = ui.painter();
        draw_pixel_bevel_box(
            painter,
            draw_rect,
            body,
            hi,
            lo,
            if selected {
                VoxPalette::GOLD_SUN
            } else {
                VoxPalette::OUTLINE_DARK
            },
            2.0,
        );

        // Remate de musgo verde en la parte superior cuando está seleccionado (pestaña/opción activa)
        if selected {
            let cap = Rect::from_min_max(
                Pos2::new(draw_rect.min.x + 2.0, draw_rect.min.y + 1.5),
                Pos2::new(draw_rect.max.x - 2.0, draw_rect.min.y + 4.5),
            );
            painter.rect_filled(cap, CornerRadius::same(1), VoxPalette::GRASS_BRIGHT);
        }

        // Sutil veta de madera
        let grain_y = draw_rect.center().y + 3.0;
        painter.line_segment(
            [
                Pos2::new(draw_rect.min.x + 4.0, grain_y),
                Pos2::new(draw_rect.max.x - 4.0, grain_y),
            ],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(36, 22, 12, 55)),
        );

        let tc = Pos2::new(draw_rect.center().x, draw_rect.center().y + if selected { 0.5 } else { 0.0 });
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

/// Botón de **Terracota** rojo ladrillo (`#8f382d`) con bisel cálido para Salir / Eliminar.
pub fn vox_terracotta_button(ui: &mut egui::Ui, label: &str) -> Response {
    let font = FontId::proportional(13.0);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), VoxPalette::TEXT_PRIMARY);
    let desired = Vec2::new((galley.size().x + 24.0).max(80.0), 30.0);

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
                Color32::from_rgb(218, 114, 96),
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
        draw_pixel_bevel_box(
            painter,
            draw_rect,
            body,
            hi,
            lo,
            Color32::from_rgb(38, 16, 13),
            2.0,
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
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), VoxPalette::TEXT_PRIMARY);
    let box_sz = 18.0;
    let gap = 7.0;
    let desired = Vec2::new(box_sz + gap + galley.size().x + 4.0, 22.0);

    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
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
                VoxPalette::GRASS_MID,
                VoxPalette::GRASS_HIGHLIGHT,
                VoxPalette::GRASS_DEEP,
                if hovered {
                    VoxPalette::GOLD_SUN
                } else {
                    VoxPalette::OUTLINE_DARK
                },
                1.5,
            );
            // Palomita pixel-art nítida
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

/// Slider artesanal en ranura de piedra tallada (`#1f1a15`) con relleno verde musgo (`#5db844`),
/// perilla táctil de roble/oro y valor formateado mostrado UNA SOLA VEZ a la derecha.
pub fn vox_nature_slider(
    ui: &mut egui::Ui,
    id_salt: impl Hash,
    value: &mut f32,
    range: RangeInclusive<f32>,
    step: Option<f32>,
    value_text: impl Fn(f32) -> String,
) -> Response {
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(f32::EPSILON);

    let track_w = 190.0_f32;
    let pill_w = 96.0_f32;
    let gap = 10.0_f32;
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
            Vec2::new(track_w, 12.0),
        );
        draw_pixel_bevel_box(
            painter,
            groove_rect,
            VoxPalette::BG_INPUT,
            Color32::from_rgb(16, 12, 9),
            Color32::from_rgb(76, 63, 49),
            VoxPalette::OUTLINE_DARK,
            1.5,
        );

        // Relleno verde musgo soleado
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
                Rect::from_min_size(fill_rect.min, Vec2::new(fill_rect.width(), 2.5)),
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
                Color32::from_rgb(198, 158, 102)
            },
            VoxPalette::OAK_DARK,
            VoxPalette::OUTLINE_DARK,
            1.5,
        );
        // Ranura central decorativa en la perilla
        painter.line_segment(
            [
                Pos2::new(thumb_cx, thumb_rect.min.y + 5.0),
                Pos2::new(thumb_cx, thumb_rect.max.y - 5.0),
            ],
            Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(44, 28, 14, 150)),
        );

        // Etiqueta única de valor en piedra tallada a la derecha (nunca duplicada)
        let pill_rect = Rect::from_min_size(
            Pos2::new(track_hit_rect.max.x + gap, full_rect.min.y + 1.0),
            Vec2::new(pill_w, total_h - 2.0),
        );
        painter.rect_filled(pill_rect, CornerRadius::same(3), VoxPalette::BG_INPUT);
        painter.rect_stroke(
            pill_rect,
            CornerRadius::same(3),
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
