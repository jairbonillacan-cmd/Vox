//! HUD minimalista e inmersivo in-game:
//! - Mira pixel-art limpia con sombra suave
//! - Píldora ligera superior izquierda con icono 3D del bioma + nombre (indicador de modo
//!   únicamente al volar, usar gancho o cámara isométrica; panel técnico F3 oculto salvo `show_debug_hud`)
//! - Hotbar compacta de 9 espacios (`42px`) en roble tallado, esquinas musgosas sutiles,
//!   iconos 3D isométricos nítidos, borde dorado suave en el activo y título discreto encima

use egui::{
    Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Sense, Shape, Stroke, StrokeKind,
    Vec2,
};
use vox_core::GameSettings;
use vox_render::CameraMode;

use crate::pixel_art::paint_voxel_icon;
use crate::theme::{VoxPalette, biome_signature_voxel, voxel_emissive_glow};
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
    draw_minimal_biome_pill(ctx, hud, settings, telemetry);
    draw_compact_oak_hotbar(ctx, hud);
}

fn draw_crosshair(ctx: &egui::Context, has_target: bool) {
    let screen = ctx.screen_rect();
    let center = Pos2::new(screen.center().x.round(), screen.center().y.round());
    let painter = ctx.layer_painter(egui::LayerId::new(
        Order::Foreground,
        egui::Id::new("vox_hud_crosshair"),
    ));

    let arm = 5.5_f32;
    let gap = 2.5_f32;
    let shadow = Stroke::new(3.0_f32, Color32::from_rgba_unmultiplied(15, 11, 8, 165));
    let fg_color = if has_target {
        VoxPalette::TEXT_PRIMARY
    } else {
        Color32::from_rgba_unmultiplied(242, 234, 220, 210)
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

    painter.rect_filled(
        Rect::from_center_size(center, Vec2::splat(3.0)),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(15, 11, 8, 175),
    );
    painter.rect_filled(
        Rect::from_center_size(center, Vec2::splat(1.6)),
        CornerRadius::ZERO,
        fg_color,
    );

    if has_target {
        let r = 10.5;
        let t = 2.6;
        let gold = Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(240, 192, 82, 185));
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

/// Píldora minimalista superior izquierda: icono 3D del bioma + nombre; modo solo cuando es especial.
fn draw_minimal_biome_pill(
    ctx: &egui::Context,
    hud: &HudState,
    settings: &GameSettings,
    telemetry: &UiTelemetry,
) {
    let show_iso = hud.camera_mode == CameraMode::Isometric;
    let show_fly = !telemetry.walk_mode && !show_iso;
    let show_grapple = telemetry.grapple_active;

    egui::Area::new(egui::Id::new("vox_hud_top_left"))
        .anchor(Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
        .order(Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;

                // Píldora ligera y translúcida de bioma (sin caja pesada)
                let bg_slot = ui.painter().add(Shape::Noop);
                let pill_resp = egui::Frame::new()
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 7.0;

                            // Pequeño icono 3D isométrico representativo del bioma actual
                            let (icon_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
                            paint_voxel_icon(
                                ctx,
                                ui.painter(),
                                icon_rect,
                                biome_signature_voxel(telemetry.current_biome),
                            );

                            ui.label(
                                egui::RichText::new(telemetry.current_biome.display_name())
                                    .size(13.0)
                                    .strong()
                                    .color(VoxPalette::TEXT_PRIMARY),
                            );

                            // Indicadores sutiles SOLO cuando el modo no es caminar normal en FPS
                            if show_iso {
                                draw_subtle_mode_tag(ui, "Isométrico", VoxPalette::GOLD_SUN, 0);
                            } else if show_fly {
                                draw_subtle_mode_tag(
                                    ui,
                                    "Vuelo",
                                    Color32::from_rgb(152, 212, 232),
                                    1,
                                );
                            }
                            if show_grapple {
                                draw_subtle_mode_tag(ui, "Gancho", VoxPalette::GOLD_BRIGHT, 2);
                            }
                        });
                    });

                let rect = pill_resp.response.rect;
                let bg = vec![
                    Shape::rect_filled(
                        rect.translate(Vec2::new(0.0, 2.0)),
                        CornerRadius::same(7),
                        Color32::from_black_alpha(72),
                    ),
                    Shape::rect_filled(
                        rect,
                        CornerRadius::same(6),
                        Color32::from_rgba_unmultiplied(28, 22, 16, 178),
                    ),
                    Shape::rect_stroke(
                        rect,
                        CornerRadius::same(6),
                        Stroke::new(
                            1.0_f32,
                            Color32::from_rgba_unmultiplied(150, 110, 70, 115),
                        ),
                        StrokeKind::Inside,
                    ),
                ];
                ui.painter().set(bg_slot, Shape::Vec(bg));

                // Panel técnico F3: completamente oculto salvo `settings.gameplay.show_debug_hud == true`
                if settings.gameplay.show_debug_hud {
                    draw_f3_debug_card(ui, telemetry);
                }
            });
        });
}

fn draw_subtle_mode_tag(ui: &mut egui::Ui, label: &str, accent: Color32, kind: u8) {
    ui.label(
        egui::RichText::new("·")
            .size(12.0)
            .color(VoxPalette::TEXT_MUTED),
    );
    let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    let p = ui.painter();
    let c = icon_rect.center();
    match kind {
        0 => {
            // Diamante isométrico
            p.add(Shape::convex_polygon(
                vec![
                    Pos2::new(c.x, c.y - 4.0),
                    Pos2::new(c.x + 4.0, c.y),
                    Pos2::new(c.x, c.y + 4.0),
                    Pos2::new(c.x - 4.0, c.y),
                ],
                accent,
                Stroke::NONE,
            ));
        }
        1 => {
            // Ala sutil de vuelo
            p.add(Shape::convex_polygon(
                vec![
                    Pos2::new(c.x - 4.0, c.y + 2.0),
                    Pos2::new(c.x - 0.5, c.y - 3.5),
                    Pos2::new(c.x + 4.0, c.y - 0.5),
                    Pos2::new(c.x, c.y + 2.5),
                ],
                accent,
                Stroke::NONE,
            ));
        }
        _ => {
            // Punto ancla para gancho
            p.circle_filled(c, 3.2, accent);
        }
    }
    ui.label(
        egui::RichText::new(label)
            .size(11.5)
            .strong()
            .color(accent),
    );
}

fn draw_f3_debug_card(ui: &mut egui::Ui, telemetry: &UiTelemetry) {
    let fps_color = if telemetry.fps >= 90.0 {
        VoxPalette::GRASS_HIGHLIGHT
    } else if telemetry.fps >= 50.0 {
        VoxPalette::GOLD_SUN
    } else {
        VoxPalette::DANGER
    };

    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(24, 19, 14, 196))
        .stroke(Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(118, 96, 72, 120),
        ))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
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
        });
}

/// Hotbar refinada y compacta (`42px` por casilla) en roble tallado con esquinas musgosas sutiles.
fn draw_compact_oak_hotbar(ctx: &egui::Context, hud: &mut HudState) {
    let selected_voxel = hud.selected_voxel();
    let visual = selected_voxel.visual();

    egui::Area::new(egui::Id::new("vox_hud_hotbar"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -14.0))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                // Título limpio y ligero del bloque seleccionado flotando sobre la hotbar
                let name_label = if selected_voxel.is_air() {
                    "Espacio vacío"
                } else {
                    visual.display_name
                };
                let glow = voxel_emissive_glow(selected_voxel);
                let label_font = FontId::proportional(12.0);
                let text_size = ui
                    .painter()
                    .layout_no_wrap(
                        name_label.to_string(),
                        label_font.clone(),
                        VoxPalette::TEXT_PRIMARY,
                    )
                    .size();
                let sparkle_space = if glow.is_some() { 14.0 } else { 0.0 };
                let pill_w = (text_size.x + sparkle_space + 20.0).ceil();
                let pill_h = (text_size.y + 8.0).ceil().max(22.0);
                let (pill_rect, _) =
                    ui.allocate_exact_size(Vec2::new(pill_w, pill_h), Sense::hover());

                let painter = ui.painter();
                painter.rect_filled(
                    pill_rect.translate(Vec2::new(0.0, 1.5)),
                    CornerRadius::same(5),
                    Color32::from_black_alpha(70),
                );
                painter.rect_filled(
                    pill_rect,
                    CornerRadius::same(5),
                    Color32::from_rgba_unmultiplied(28, 22, 16, 188),
                );
                painter.rect_stroke(
                    pill_rect,
                    CornerRadius::same(5),
                    Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(150, 110, 70, 125),
                    ),
                    StrokeKind::Inside,
                );

                let content_w = text_size.x + sparkle_space;
                let start_x = pill_rect.center().x - content_w * 0.5;
                let text_x = if let Some(glow_col) = glow {
                    paint_pixel_sparkle(
                        painter,
                        Pos2::new(start_x + 4.5, pill_rect.center().y),
                        4.0,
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
                    Color32::from_black_alpha(165),
                );
                painter.text(
                    text_pos,
                    Align2::LEFT_CENTER,
                    name_label,
                    label_font,
                    VoxPalette::TEXT_PRIMARY,
                );

                ui.add_space(5.0);

                // Marco compacto de roble tallado con acentos musgosos sutiles en las 4 esquinas
                let bar_bg_slot = ui.painter().add(Shape::Noop);
                let bar_resp = egui::Frame::new()
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for slot_idx in 0..9 {
                                let voxel = hud.hotbar[slot_idx];
                                let is_selected = hud.selected_slot == slot_idx;
                                let slot_size = Vec2::splat(42.0);
                                let (rect, resp) =
                                    ui.allocate_exact_size(slot_size, Sense::click());
                                if resp.clicked() {
                                    hud.selected_slot = slot_idx;
                                }

                                let painter = ui.painter();
                                let draw_rect = if is_selected {
                                    rect.translate(Vec2::new(0.0, -2.0)).expand(1.5)
                                } else {
                                    rect
                                };

                                if is_selected {
                                    // Halo dorado suave en el slot activo
                                    painter.rect_filled(
                                        draw_rect.expand(2.0),
                                        CornerRadius::same(5),
                                        Color32::from_rgba_unmultiplied(240, 192, 82, 48),
                                    );
                                    draw_pixel_bevel_box(
                                        painter,
                                        draw_rect,
                                        Color32::from_rgb(54, 43, 28),
                                        VoxPalette::GOLD_BRIGHT,
                                        VoxPalette::OAK_DARK,
                                        VoxPalette::GOLD_SUN,
                                        2.0,
                                    );
                                    // Sutil destello verde pradera en la arista superior activa
                                    painter.rect_filled(
                                        Rect::from_min_size(
                                            Pos2::new(draw_rect.min.x + 5.0, draw_rect.min.y + 1.5),
                                            Vec2::new(draw_rect.width() - 10.0, 2.0),
                                        ),
                                        CornerRadius::ZERO,
                                        VoxPalette::GRASS_HIGHLIGHT,
                                    );
                                } else {
                                    let pit_fill = if resp.hovered() {
                                        Color32::from_rgb(44, 36, 28)
                                    } else {
                                        VoxPalette::BG_INPUT
                                    };
                                    draw_pixel_bevel_box(
                                        painter,
                                        draw_rect,
                                        pit_fill,
                                        VoxPalette::BEVEL_DARK,
                                        Color32::from_rgb(76, 62, 48),
                                        VoxPalette::OUTLINE_DARK,
                                        1.2,
                                    );
                                }

                                // Icono 3D isométrico nítido
                                let icon_sz = if is_selected { 32.0 } else { 30.0 };
                                let icon_rect = Rect::from_center_size(
                                    draw_rect.center() + Vec2::new(0.0, 1.5),
                                    Vec2::splat(icon_sz),
                                );
                                paint_voxel_icon(ctx, painter, icon_rect, voxel);

                                // Número de tecla 1-9 discreto
                                let num_pos = Pos2::new(draw_rect.min.x + 4.0, draw_rect.min.y + 2.5);
                                let num_str = (slot_idx + 1).to_string();
                                painter.text(
                                    num_pos + Vec2::new(1.0, 1.0),
                                    Align2::LEFT_TOP,
                                    &num_str,
                                    FontId::monospace(9.5),
                                    Color32::from_black_alpha(180),
                                );
                                painter.text(
                                    num_pos,
                                    Align2::LEFT_TOP,
                                    num_str,
                                    FontId::monospace(9.5),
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
                let mut bg = Vec::with_capacity(16);
                bg.push(Shape::rect_filled(
                    bar_rect.translate(Vec2::new(0.0, 3.5)).expand(1.0),
                    CornerRadius::same(6),
                    Color32::from_black_alpha(110),
                ));
                bg.extend(crate::widgets::pixel_bevel_box_shapes(
                    bar_rect,
                    VoxPalette::OAK_FRAME,
                    VoxPalette::OAK_HIGHLIGHT,
                    VoxPalette::OAK_DARK,
                    VoxPalette::OUTLINE_DARK,
                    2.0,
                ));
                ui.painter().set(bar_bg_slot, Shape::Vec(bg));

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
        let blocks: [(f32, f32, f32, f32, Color32); 3] = [
            (0.0, 0.0, 5.5, 3.0, VoxPalette::GRASS_SHADE),
            (0.0, 0.0, 3.0, 5.5, VoxPalette::GRASS_DEEP),
            (1.0, 1.0, 3.0, 1.8, VoxPalette::GRASS_HIGHLIGHT),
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
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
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
