//! HUD artesanal e inmersivo in-game:
//! - Mira pixel-art nítida con sombra oscura (legible sobre nieve, cielo o cuevas)
//! - Placa acogedora de bioma en madera tallada y musgo (esquina superior izquierda;
//!   métricas técnicas F3 únicamente cuando `settings.gameplay.show_debug_hud` está activo)
//! - Hotbar centrada de 9 espacios en roble tallado y musgo con iconos 3D isométricos reales

use egui::{
    Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Sense, Shape, Stroke, StrokeKind,
    Vec2,
};
use vox_core::GameSettings;
use vox_render::CameraMode;

use crate::pixel_art::{grass_crest_texture, paint_voxel_icon};
use crate::theme::{VoxPalette, voxel_emissive_glow};
use crate::widgets::{draw_pixel_bevel_box, paint_pixel_sparkle};
use crate::{HudState, UiTelemetry};

/// Dibuja los elementos del HUD sobre la escena 3D (ocultos limpiamente cuando hay un modal abierto).
pub fn draw_hud(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &GameSettings,
    telemetry: &UiTelemetry,
) {
    if hud.is_modal_open() {
        return;
    }
    draw_crosshair(ctx, telemetry.target_voxel.is_some());
    draw_cozy_biome_crest(ctx, hud, settings, telemetry);
    draw_carved_oak_hotbar(ctx, hud);
}

fn draw_crosshair(ctx: &egui::Context, has_target: bool) {
    let screen = ctx.screen_rect();
    let center = Pos2::new(screen.center().x.round(), screen.center().y.round());
    let painter = ctx.layer_painter(egui::LayerId::new(
        Order::Foreground,
        egui::Id::new("vox_hud_crosshair"),
    ));

    let arm = 6.5_f32;
    let gap = 3.0_f32;
    let shadow = Stroke::new(3.5_f32, Color32::from_rgba_unmultiplied(16, 12, 9, 175));
    let fg_color = if has_target {
        VoxPalette::TEXT_PRIMARY
    } else {
        Color32::from_rgba_unmultiplied(246, 239, 226, 215)
    };
    let fg = Stroke::new(1.5_f32, fg_color);

    let segments = [
        [Pos2::new(center.x - arm - gap, center.y), Pos2::new(center.x - gap, center.y)],
        [Pos2::new(center.x + gap, center.y), Pos2::new(center.x + arm + gap, center.y)],
        [Pos2::new(center.x, center.y - arm - gap), Pos2::new(center.x, center.y - gap)],
        [Pos2::new(center.x, center.y + gap), Pos2::new(center.x, center.y + arm + gap)],
    ];

    for seg in segments {
        painter.line_segment(seg, shadow);
        painter.line_segment(seg, fg);
    }

    // Punto central pixel-art con sombra
    painter.rect_filled(
        Rect::from_center_size(center, Vec2::splat(3.5)),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(16, 12, 9, 180),
    );
    painter.rect_filled(
        Rect::from_center_size(center, Vec2::splat(1.8)),
        CornerRadius::ZERO,
        fg_color,
    );

    // Cuatro sutiles esquinas doradas cuando un bloque está al alcance de edición
    if has_target {
        let r = 11.5;
        let t = 3.0;
        let gold = Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(242, 193, 78, 190));
        let corners = [
            (Pos2::new(center.x - r, center.y - r), Vec2::new(t, 0.0), Vec2::new(0.0, t)),
            (Pos2::new(center.x + r, center.y - r), Vec2::new(-t, 0.0), Vec2::new(0.0, t)),
            (Pos2::new(center.x - r, center.y + r), Vec2::new(t, 0.0), Vec2::new(0.0, -t)),
            (Pos2::new(center.x + r, center.y + r), Vec2::new(-t, 0.0), Vec2::new(0.0, -t)),
        ];
        for (c, dx, dy) in corners {
            painter.line_segment([c, c + dx], gold);
            painter.line_segment([c, c + dy], gold);
        }
    }
}

fn draw_cozy_biome_crest(
    ctx: &egui::Context,
    hud: &HudState,
    settings: &GameSettings,
    telemetry: &UiTelemetry,
) {
    egui::Area::new(egui::Id::new("vox_hud_top_left"))
        .anchor(Align2::LEFT_TOP, Vec2::new(16.0, 16.0))
        .order(Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            let bg_slot = ui.painter().add(Shape::Noop);
            let inner = egui::Frame::new()
                .fill(Color32::TRANSPARENT)
                .stroke(Stroke::NONE)
                .inner_margin(egui::Margin {
                    left: 10,
                    right: 13,
                    top: 10,
                    bottom: 8,
                })
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        // Emblema 3D del bloque de pasto en marco tallado
                        let (crest_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(28.0), Sense::hover());
                        draw_pixel_bevel_box(
                            ui.painter(),
                            crest_rect,
                            VoxPalette::BG_INPUT,
                            VoxPalette::BEVEL_DARK,
                            VoxPalette::OAK_HIGHLIGHT,
                            VoxPalette::OUTLINE_DARK,
                            1.0,
                        );
                        let tex = grass_crest_texture(ctx);
                        ui.painter().image(
                            tex,
                            crest_rect.shrink(2.0),
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );

                        ui.add_space(4.0);

                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.label(
                                egui::RichText::new(telemetry.current_biome.display_name())
                                    .size(14.0)
                                    .strong()
                                    .color(VoxPalette::TEXT_PRIMARY),
                            );

                            // Fila compacta de estado sutil (Walk / Fly / Iso + Gancho si activo)
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                draw_mode_icon_badge(
                                    ui,
                                    hud.camera_mode,
                                    telemetry.walk_mode,
                                    telemetry.grapple_active,
                                );
                            });
                        });
                    });

                    // Panel técnico F3: únicamente visible cuando `show_debug_hud` es true
                    if settings.gameplay.show_debug_hud {
                        ui.add_space(6.0);
                        let sep_w = ui.available_width().max(240.0);
                        let (sep_rect, _) =
                            ui.allocate_exact_size(Vec2::new(sep_w, 2.0), Sense::hover());
                        ui.painter().rect_filled(
                            Rect::from_min_size(sep_rect.min, Vec2::new(sep_w, 1.0)),
                            CornerRadius::ZERO,
                            VoxPalette::BEVEL_DARK,
                        );
                        ui.painter().rect_filled(
                            Rect::from_min_size(
                                Pos2::new(sep_rect.min.x, sep_rect.min.y + 1.0),
                                Vec2::new(sep_w, 1.0),
                            ),
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(140, 102, 64, 90),
                        );
                        ui.add_space(4.0);

                        let fps_color = if telemetry.fps >= 90.0 {
                            VoxPalette::GRASS_HIGHLIGHT
                        } else if telemetry.fps >= 50.0 {
                            VoxPalette::GOLD_SUN
                        } else {
                            VoxPalette::DANGER
                        };
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.0} FPS ({:.2} ms)",
                                    telemetry.fps, telemetry.frame_time_ms
                                ))
                                .monospace()
                                .size(11.5)
                                .strong()
                                .color(fps_color),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "· Chunks {}/{} · {}q",
                                    telemetry.visible_chunks,
                                    telemetry.loaded_chunks,
                                    format_compact_count(telemetry.drawn_quads)
                                ))
                                .monospace()
                                .size(11.0)
                                .color(VoxPalette::TEXT_SECONDARY),
                            );
                        });
                        let [px, py, pz] = telemetry.player_pos;
                        ui.label(
                            egui::RichText::new(format!(
                                "XYZ ({:.1}, {:.1}, {:.1}) · {:.1} m/s · Probes {} · Cueva {:.0}%",
                                px,
                                py,
                                pz,
                                telemetry.speed_mps,
                                telemetry.probes_updated,
                                telemetry.cave_enclosure.clamp(0.0, 1.0) * 100.0
                            ))
                            .monospace()
                            .size(10.5)
                            .color(VoxPalette::TEXT_MUTED),
                        );
                    }
                });

            let rect = inner.response.rect;
            let mut bg = Vec::with_capacity(14);
            bg.push(Shape::rect_filled(
                rect.translate(Vec2::new(0.0, 3.0)),
                CornerRadius::same(4),
                Color32::from_black_alpha(95),
            ));
            bg.extend(crate::widgets::pixel_bevel_box_shapes(
                rect,
                Color32::from_rgba_premultiplied(58, 41, 25, 228),
                VoxPalette::OAK_HIGHLIGHT,
                VoxPalette::OAK_DARK,
                VoxPalette::OUTLINE_DARK,
                2.0,
            ));
            // Remate superior de musgo verde fresco a lo largo de la placa
            bg.push(Shape::rect_filled(
                Rect::from_min_size(
                    Pos2::new(rect.min.x + 2.0, rect.min.y + 1.5),
                    Vec2::new((rect.width() - 4.0).max(0.0), 3.0),
                ),
                CornerRadius::ZERO,
                VoxPalette::GRASS_MID,
            ));
            bg.push(Shape::rect_filled(
                Rect::from_min_size(
                    Pos2::new(rect.min.x + 2.0, rect.min.y + 1.5),
                    Vec2::new((rect.width() - 4.0).max(0.0), 1.5),
                ),
                CornerRadius::ZERO,
                VoxPalette::GRASS_HIGHLIGHT,
            ));
            ui.painter().set(bg_slot, Shape::Vec(bg));
        });
}

fn draw_mode_icon_badge(
    ui: &mut egui::Ui,
    camera_mode: CameraMode,
    walk_mode: bool,
    grapple_active: bool,
) {
    let (label, accent, kind) = match (camera_mode, walk_mode) {
        (CameraMode::Isometric, _) => ("Isométrico", VoxPalette::GOLD_SUN, 0u8),
        (CameraMode::FirstPerson, true) => ("Exploración", VoxPalette::GRASS_HIGHLIGHT, 1u8),
        (CameraMode::FirstPerson, false) => ("Vuelo", Color32::from_rgb(154, 212, 232), 2u8),
    };

    // Pequeño icono pixel-art dibujado a mano (sin emojis genéricos)
    let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
    let p = ui.painter();
    let c = icon_rect.center();
    match kind {
        0 => {
            // Diamante isométrico
            p.add(Shape::convex_polygon(
                vec![
                    Pos2::new(c.x, c.y - 4.5),
                    Pos2::new(c.x + 4.5, c.y),
                    Pos2::new(c.x, c.y + 4.5),
                    Pos2::new(c.x - 4.5, c.y),
                ],
                accent,
                Stroke::new(1.0_f32, VoxPalette::OUTLINE_DARK),
            ));
        }
        1 => {
            // Bota / hoja de paso de explorador
            p.rect_filled(
                Rect::from_min_size(Pos2::new(c.x - 2.5, c.y - 4.0), Vec2::new(3.5, 6.0)),
                CornerRadius::same(1),
                accent,
            );
            p.rect_filled(
                Rect::from_min_size(Pos2::new(c.x - 2.5, c.y + 0.5), Vec2::new(6.5, 3.0)),
                CornerRadius::same(1),
                accent,
            );
        }
        _ => {
            // Ala pequeña para modo vuelo
            p.add(Shape::convex_polygon(
                vec![
                    Pos2::new(c.x - 4.5, c.y + 2.5),
                    Pos2::new(c.x - 1.0, c.y - 4.0),
                    Pos2::new(c.x + 4.5, c.y - 1.0),
                    Pos2::new(c.x, c.y + 3.0),
                ],
                accent,
                Stroke::NONE,
            ));
        }
    }

    ui.label(
        egui::RichText::new(label)
            .size(11.5)
            .color(VoxPalette::TEXT_SECONDARY),
    );

    if grapple_active {
        ui.label(
            egui::RichText::new("· Gancho")
                .size(11.5)
                .strong()
                .color(VoxPalette::GOLD_SUN),
        );
    }
}

fn draw_carved_oak_hotbar(ctx: &egui::Context, hud: &mut HudState) {
    let selected_voxel = hud.selected_voxel();
    let visual = selected_voxel.visual();

    egui::Area::new(egui::Id::new("vox_hud_hotbar"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -16.0))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                // Placa limpia y ceñida con el nombre del bloque seleccionado centrada sobre la hotbar
                let name_label = if selected_voxel.is_air() {
                    "Espacio vacío"
                } else {
                    visual.display_name
                };
                let glow = voxel_emissive_glow(selected_voxel);
                let label_font = FontId::proportional(13.0);
                let text_size = ui
                    .painter()
                    .layout_no_wrap(name_label.to_string(), label_font.clone(), VoxPalette::TEXT_PRIMARY)
                    .size();
                let sparkle_space = if glow.is_some() { 15.0 } else { 0.0 };
                let pill_w = (text_size.x + sparkle_space + 26.0).ceil();
                let pill_h = (text_size.y + 10.0).ceil().max(26.0);
                let (pill_rect, _) =
                    ui.allocate_exact_size(Vec2::new(pill_w, pill_h), Sense::hover());

                let painter = ui.painter();
                painter.rect_filled(
                    pill_rect.translate(Vec2::new(0.0, 2.0)),
                    CornerRadius::same(4),
                    Color32::from_black_alpha(85),
                );
                draw_pixel_bevel_box(
                    painter,
                    pill_rect,
                    Color32::from_rgba_premultiplied(46, 34, 22, 228),
                    VoxPalette::OAK_HIGHLIGHT,
                    VoxPalette::OAK_DARK,
                    VoxPalette::OUTLINE_DARK,
                    1.5,
                );

                let content_w = text_size.x + sparkle_space;
                let start_x = pill_rect.center().x - content_w * 0.5;
                let text_x = if let Some(glow_col) = glow {
                    paint_pixel_sparkle(
                        painter,
                        Pos2::new(start_x + 5.0, pill_rect.center().y),
                        4.5,
                        VoxPalette::GOLD_BRIGHT.lerp_to_gamma(glow_col, 0.40),
                    );
                    start_x + sparkle_space
                } else {
                    start_x
                };
                let text_pos = Pos2::new(text_x, pill_rect.center().y);
                painter.text(
                    text_pos + Vec2::new(0.0, 1.0),
                    Align2::LEFT_CENTER,
                    name_label,
                    label_font.clone(),
                    Color32::from_black_alpha(180),
                );
                painter.text(
                    text_pos,
                    Align2::LEFT_CENTER,
                    name_label,
                    label_font,
                    VoxPalette::TEXT_PRIMARY,
                );

                ui.add_space(4.0);

                // Marco de roble tallado con acentos de musgo en las 4 esquinas
                let bar_bg_slot = ui.painter().add(Shape::Noop);
                let bar_resp = egui::Frame::new()
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            for slot_idx in 0..9 {
                                let voxel = hud.hotbar[slot_idx];
                                let is_selected = hud.selected_slot == slot_idx;
                                let slot_size = Vec2::splat(50.0);
                                let (rect, resp) =
                                    ui.allocate_exact_size(slot_size, Sense::click());
                                if resp.clicked() {
                                    hud.selected_slot = slot_idx;
                                }

                                let painter = ui.painter();
                                let draw_rect = if is_selected {
                                    rect.translate(Vec2::new(0.0, -3.0)).expand(2.0)
                                } else {
                                    rect
                                };

                                if is_selected {
                                    // Halo cálido de oro solar y pasto para el slot seleccionado
                                    painter.rect_filled(
                                        draw_rect.expand(2.5),
                                        CornerRadius::same(5),
                                        Color32::from_rgba_unmultiplied(242, 193, 78, 56),
                                    );
                                    draw_pixel_bevel_box(
                                        painter,
                                        draw_rect,
                                        Color32::from_rgb(56, 45, 29),
                                        VoxPalette::GOLD_BRIGHT,
                                        VoxPalette::GRASS_MID,
                                        VoxPalette::GOLD_SUN,
                                        2.5,
                                    );
                                    // Pequeña coronita verde musgo en el borde superior del slot activo
                                    painter.rect_filled(
                                        Rect::from_min_size(
                                            Pos2::new(draw_rect.min.x + 4.0, draw_rect.min.y + 1.5),
                                            Vec2::new(draw_rect.width() - 8.0, 2.5),
                                        ),
                                        CornerRadius::ZERO,
                                        VoxPalette::GRASS_HIGHLIGHT,
                                    );
                                } else {
                                    let pit_fill = if resp.hovered() {
                                        Color32::from_rgb(44, 37, 29)
                                    } else {
                                        VoxPalette::BG_INPUT
                                    };
                                    draw_pixel_bevel_box(
                                        painter,
                                        draw_rect,
                                        pit_fill,
                                        VoxPalette::BEVEL_DARK,
                                        Color32::from_rgb(76, 63, 49),
                                        VoxPalette::OUTLINE_DARK,
                                        1.5,
                                    );
                                }

                                // Icono 3D isométrico real (32×32 NEAREST escalado a 36×36)
                                let icon_rect = Rect::from_center_size(
                                    draw_rect.center() + Vec2::new(0.0, 2.0),
                                    Vec2::splat(36.0),
                                );
                                paint_voxel_icon(ctx, painter, icon_rect, voxel);

                                // Número de tecla 1-9 discreto en esquina superior izquierda
                                let num_pos = Pos2::new(draw_rect.min.x + 5.0, draw_rect.min.y + 3.5);
                                let num_str = (slot_idx + 1).to_string();
                                painter.text(
                                    num_pos + Vec2::new(1.0, 1.0),
                                    Align2::LEFT_TOP,
                                    &num_str,
                                    FontId::monospace(10.0),
                                    Color32::from_black_alpha(190),
                                );
                                painter.text(
                                    num_pos,
                                    Align2::LEFT_TOP,
                                    num_str,
                                    FontId::monospace(10.0),
                                    if is_selected {
                                        VoxPalette::GOLD_BRIGHT
                                    } else {
                                        VoxPalette::TEXT_MUTED
                                    },
                                );
                            }
                        });
                    });

                let bar_rect = bar_resp.response.rect;
                let mut bg = Vec::with_capacity(20);
                bg.push(Shape::rect_filled(
                    bar_rect.translate(Vec2::new(0.0, 4.0)).expand(1.0),
                    CornerRadius::same(5),
                    Color32::from_black_alpha(115),
                ));
                bg.extend(crate::widgets::pixel_bevel_box_shapes(
                    bar_rect,
                    VoxPalette::OAK_FRAME,
                    VoxPalette::OAK_HIGHLIGHT,
                    VoxPalette::OAK_DARK,
                    VoxPalette::OUTLINE_DARK,
                    2.5,
                ));
                ui.painter().set(bar_bg_slot, Shape::Vec(bg));

                // Acentos pixel-art de musgo verde en las esquinas del marco de roble
                paint_moss_corner_accents(ui.painter(), bar_rect);
            });
        });
}

fn paint_moss_corner_accents(painter: &egui::Painter, rect: Rect) {
    let corners = [
        (Pos2::new(rect.min.x + 1.5, rect.min.y + 1.5), 1.0_f32, 1.0_f32),
        (Pos2::new(rect.max.x - 1.5, rect.min.y + 1.5), -1.0_f32, 1.0_f32),
        (Pos2::new(rect.min.x + 1.5, rect.max.y - 1.5), 1.0_f32, -1.0_f32),
        (Pos2::new(rect.max.x - 1.5, rect.max.y - 1.5), -1.0_f32, -1.0_f32),
    ];
    for (origin, dx, dy) in corners {
        let blocks: [(f32, f32, f32, f32, Color32); 4] = [
            (0.0, 0.0, 7.0, 4.0, VoxPalette::GRASS_MID),
            (0.0, 0.0, 4.0, 7.0, VoxPalette::GRASS_DEEP),
            (1.0, 1.0, 4.0, 2.0, VoxPalette::GRASS_HIGHLIGHT),
            (6.0, 0.0, 3.0, 2.5, VoxPalette::GRASS_HIGHLIGHT),
        ];
        for (ox, oy, w, h, col) in blocks {
            let x0 = origin.x + ox * dx;
            let y0 = origin.y + oy * dy;
            let x1 = x0 + w * dx;
            let y1 = y0 + h * dy;
            let r = Rect::from_two_pos(Pos2::new(x0, y0), Pos2::new(x1, y1));
            painter.rect_filled(r, CornerRadius::ZERO, col);
        }
    }
    // Borde sutil interior para sellar la unión
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0_f32, VoxPalette::OUTLINE_DARK),
        StrokeKind::Inside,
    );
}

fn format_compact_count(value: u64) -> String {
    if value >= 1_000_000 {
        format!("{:.2}M", value as f64 / 1_000_000.0)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}
