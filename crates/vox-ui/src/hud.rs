//! HUD minimalista in-game: mira central, píldora de información superior izquierda
//! (bioma, velocidad, modo, gancho y telemetría F3 opcional) y hotbar de 9 espacios.

use egui::{Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use vox_core::GameSettings;
use vox_render::CameraMode;

use crate::theme::{
    VoxPalette, biome_category_color, draw_voxel_block_preview, hud_pill_frame, pill_badge,
    voxel_emissive_glow,
};
use crate::{HudState, UiTelemetry};

/// Dibuja todos los elementos permanentes del HUD sobre la escena 3D.
pub fn draw_hud(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &GameSettings,
    telemetry: &UiTelemetry,
) {
    if !hud.is_modal_open() {
        draw_crosshair(ctx, telemetry.target_voxel.is_some());
    }
    draw_top_left_info_pill(ctx, hud, settings, telemetry);
    draw_bottom_hotbar(ctx, hud);
}

fn draw_crosshair(ctx: &egui::Context, has_target: bool) {
    let screen = ctx.screen_rect();
    let center = screen.center();
    let painter = ctx.layer_painter(egui::LayerId::new(
        Order::Foreground,
        egui::Id::new("vox_hud_crosshair"),
    ));

    let arm = 7.0;
    let gap = 3.0;
    let outline = Stroke::new(3.0_f32, Color32::from_black_alpha(150));
    let fg_color = if has_target {
        Color32::from_rgba_unmultiplied(238, 252, 250, 235)
    } else {
        Color32::from_rgba_unmultiplied(240, 245, 252, 195)
    };
    let fg = Stroke::new(1.5_f32, fg_color);

    let segments = [
        [Pos2::new(center.x - arm - gap, center.y), Pos2::new(center.x - gap, center.y)],
        [Pos2::new(center.x + gap, center.y), Pos2::new(center.x + arm + gap, center.y)],
        [Pos2::new(center.x, center.y - arm - gap), Pos2::new(center.x, center.y - gap)],
        [Pos2::new(center.x, center.y + gap), Pos2::new(center.x, center.y + arm + gap)],
    ];

    for seg in segments {
        painter.line_segment(seg, outline);
        painter.line_segment(seg, fg);
    }

    // Punto central discreto
    painter.circle_filled(center, 1.35, fg_color);

    // Sutil acento teal cuando un bloque está al alcance de edición
    if has_target {
        painter.circle_stroke(
            center,
            13.5,
            Stroke::new(1.0_f32, VoxPalette::ACCENT_TEAL.gamma_multiply(0.55)),
        );
    }
}

fn draw_top_left_info_pill(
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
            hud_pill_frame().show(ui, |ui| {
                ui.set_min_width(250.0);
                // Fila 1: Bioma actual + Categoría
                ui.horizontal(|ui| {
                    let biome = telemetry.current_biome;
                    let cat_col = biome_category_color(biome.category());
                    ui.label(
                        egui::RichText::new(biome.display_name())
                            .size(14.5)
                            .strong()
                            .color(VoxPalette::TEXT_PRIMARY),
                    );
                    pill_badge(
                        ui,
                        biome.category(),
                        cat_col,
                        Color32::from_rgba_unmultiplied(cat_col.r(), cat_col.g(), cat_col.b(), 36),
                    );
                });

                ui.add_space(3.0);

                // Fila 2: Velocidad, Modo y Gancho
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{:.1} m/s", telemetry.speed_mps))
                            .monospace()
                            .size(12.5)
                            .color(VoxPalette::ACCENT_TEAL),
                    );

                    let mode_label = match (hud.camera_mode, telemetry.walk_mode) {
                        (CameraMode::Isometric, _) => "ISO",
                        (CameraMode::FirstPerson, true) => "WALK",
                        (CameraMode::FirstPerson, false) => "FLY",
                    };
                    let mode_color = match mode_label {
                        "ISO" => VoxPalette::ACCENT_AMBER,
                        "WALK" => VoxPalette::SUCCESS,
                        _ => Color32::from_rgb(96, 165, 250),
                    };
                    pill_badge(
                        ui,
                        mode_label,
                        mode_color,
                        Color32::from_rgba_unmultiplied(
                            mode_color.r(),
                            mode_color.g(),
                            mode_color.b(),
                            35,
                        ),
                    );

                    if telemetry.grapple_active {
                        pill_badge(
                            ui,
                            "GANCHO",
                            VoxPalette::ACCENT_AMBER,
                            VoxPalette::ACCENT_AMBER_BG,
                        );
                    }

                    if let Some(target) = telemetry.target_voxel
                        && !target.is_air()
                    {
                        ui.separator();
                        let (swatch_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(13.0), Sense::hover());
                        draw_voxel_block_preview(ui.painter(), swatch_rect, target);
                        ui.label(
                            egui::RichText::new(target.visual().display_name)
                                .size(11.5)
                                .color(VoxPalette::TEXT_SECONDARY),
                        );
                    }
                });

                // Fila 3 (Opcional F3): FPS, frame-time, chunks y posición
                if settings.gameplay.show_debug_hud {
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(2.0);
                    let fps_color = if telemetry.fps >= 90.0 {
                        VoxPalette::SUCCESS
                    } else if telemetry.fps >= 50.0 {
                        VoxPalette::WARNING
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
                                "• Chunks {}/{} • {}q",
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
                            "XYZ ({:.1}, {:.1}, {:.1}) • Probes/f {} • Cueva {:.0}%",
                            px,
                            py,
                            pz,
                            telemetry.probes_updated,
                            (telemetry.cave_enclosure.clamp(0.0, 1.0)) * 100.0
                        ))
                        .monospace()
                        .size(11.0)
                        .color(VoxPalette::TEXT_MUTED),
                    );
                }
            });
        });
}

fn draw_bottom_hotbar(ctx: &egui::Context, hud: &mut HudState) {
    let selected_voxel = hud.selected_voxel();
    let visual = selected_voxel.visual();

    egui::Area::new(egui::Id::new("vox_hud_hotbar"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -14.0))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                // Etiqueta flotante del bloque activo sobre la hotbar (oculta cuando un modal está abierto)
                if !hud.is_modal_open() {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_premultiplied(11, 16, 24, 195))
                        .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(egui::Margin::symmetric(10, 3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let label = if selected_voxel.is_air() {
                                    "Espacio vacío"
                                } else {
                                    visual.display_name
                                };
                                ui.label(
                                    egui::RichText::new(label)
                                        .size(12.5)
                                        .strong()
                                        .color(VoxPalette::TEXT_PRIMARY),
                                );
                                if !selected_voxel.is_air() {
                                    ui.label(
                                        egui::RichText::new(visual.category)
                                            .size(10.5)
                                            .color(VoxPalette::TEXT_MUTED),
                                    );
                                }
                                if selected_voxel.is_emissive() {
                                    pill_badge(
                                        ui,
                                        "EMISIVO",
                                        VoxPalette::ACCENT_TEAL,
                                        VoxPalette::ACCENT_TEAL_BG,
                                    );
                                }
                            });
                        });

                    ui.add_space(5.0);
                }

                // Contenedor dark-glass de los 9 espacios
                egui::Frame::new()
                    .fill(Color32::from_rgba_premultiplied(11, 16, 24, 222))
                    .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_BRIGHT))
                    .corner_radius(CornerRadius::same(11))
                    .inner_margin(egui::Margin::symmetric(8, 7))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            for slot_idx in 0..9 {
                                let voxel = hud.hotbar[slot_idx];
                                let is_selected = hud.selected_slot == slot_idx;
                                let slot_size = Vec2::splat(48.0);
                                let (rect, resp) = ui.allocate_exact_size(slot_size, Sense::click());
                                if resp.clicked() {
                                    hud.selected_slot = slot_idx;
                                }

                                let painter = ui.painter();
                                let slot_bg = if is_selected {
                                    Color32::from_rgba_premultiplied(46, 36, 16, 235)
                                } else if resp.hovered() {
                                    VoxPalette::BG_CARD_HOVER
                                } else {
                                    Color32::from_rgba_premultiplied(18, 25, 36, 215)
                                };

                                if is_selected {
                                    painter.rect_filled(
                                        rect.expand(2.0),
                                        CornerRadius::same(9),
                                        Color32::from_rgba_unmultiplied(245, 184, 65, 52),
                                    );
                                }

                                painter.rect_filled(rect, CornerRadius::same(7), slot_bg);

                                // Preview del material centrado en el slot
                                let preview_rect = Rect::from_center_size(
                                    rect.center() + Vec2::new(0.0, 2.0),
                                    Vec2::splat(30.0),
                                );
                                draw_voxel_block_preview(painter, preview_rect, voxel);

                                // Número de tecla 1-9 arriba izquierda
                                let num_color = if is_selected {
                                    VoxPalette::ACCENT_AMBER
                                } else {
                                    VoxPalette::TEXT_MUTED
                                };
                                painter.text(
                                    Pos2::new(rect.min.x + 5.0, rect.min.y + 3.0),
                                    Align2::LEFT_TOP,
                                    (slot_idx + 1).to_string(),
                                    FontId::monospace(10.5),
                                    num_color,
                                );

                                // Indicador emisivo en esquina superior derecha
                                if let Some(glow) = voxel_emissive_glow(voxel) {
                                    painter.circle_filled(
                                        Pos2::new(rect.max.x - 6.0, rect.min.y + 6.0),
                                        2.6,
                                        glow,
                                    );
                                }

                                // Borde dorado para slot seleccionado
                                let border = if is_selected {
                                    Stroke::new(2.0_f32, VoxPalette::ACCENT_AMBER)
                                } else if resp.hovered() {
                                    Stroke::new(1.0_f32, VoxPalette::ACCENT_TEAL)
                                } else {
                                    Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE)
                                };
                                painter.rect_stroke(
                                    rect,
                                    CornerRadius::same(7),
                                    border,
                                    StrokeKind::Inside,
                                );
                            }
                        });
                    });

                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new(
                        "E Inventario  •  F Gancho  •  I Isométrico  •  V Volar  •  F2 Captura  •  ESC Pausa",
                    )
                    .size(10.5)
                    .color(Color32::from_rgba_unmultiplied(210, 224, 240, 145)),
                );
            });
        });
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
