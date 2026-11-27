//! HUD minimalista e inmersivo in-game:
//! - Mira pixel-art limpia con sombra suave
//! - Píldora ligera superior izquierda con icono 3D del bioma o dimensión + clima activo cuando
//!   no es despejado (indicador de modo únicamente al volar, usar gancho o cámara isométrica;
//!   panel técnico F3 con barras CPU/GPU oculto salvo `show_debug_hud`)
//! - Estandarte escénico de llegada dimensional y notificaciones transitorias (`F5` shaders)
//! - Hotbar compacta de 9 espacios (`42px`) en roble tallado, esquinas musgosas sutiles,
//!   iconos 3D isométricos nítidos, borde dorado suave en el activo y título discreto encima

use egui::{
    Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Sense, Shape, Stroke, StrokeKind,
    Vec2,
};
use vox_core::{DimensionId, FrameStageTimings, GameSettings, WeatherKind};
use vox_render::CameraMode;

use crate::pixel_art::paint_voxel_icon;
use crate::theme::{
    VoxPalette, biome_signature_voxel, dimension_accent_color, dimension_signature_voxel,
    dimension_subtitle_es, voxel_emissive_glow, weather_accent_color, weather_short_label,
};
use crate::widgets::{draw_pixel_bevel_box, paint_pixel_sparkle};
use crate::{HudState, UiTelemetry};

/// Dibuja los elementos del HUD sobre la escena 3D (ocultos limpiamente cuando hay un modal abierto,
/// preservando las notificaciones toast superiores).
pub fn draw_hud(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &GameSettings,
    telemetry: &UiTelemetry,
) {
    if hud.is_modal_open() {
        draw_toast_overlay(ctx, hud, false);
        return;
    }
    draw_crosshair(ctx, telemetry.target_voxel.is_some());
    draw_minimal_biome_pill(ctx, hud, settings, telemetry);
    draw_dimension_arrival_banner(ctx, hud);
    draw_toast_overlay(ctx, hud, hud.dimension_banner.is_some());
    draw_portal_charge_bar(ctx, hud);
    draw_compact_oak_hotbar(ctx, hud);
}

/// Barra de progreso sutil y luminosa centrada sobre la hotbar mientras el jugador carga un portal.
fn draw_portal_charge_bar(ctx: &egui::Context, hud: &HudState) {
    if !hud.portal_charge.is_finite() || hud.portal_charge <= 0.02 {
        return;
    }
    let progress = hud.portal_charge.clamp(0.0, 1.0);
    let accent = match hud.active_dimension {
        DimensionId::Overworld => Color32::from_rgb(174, 140, 242),
        DimensionId::Aetherium => Color32::from_rgb(122, 224, 218),
        DimensionId::Umbra => VoxPalette::GOLD_SUN,
    };

    egui::Area::new(egui::Id::new("vox_hud_portal_charge"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -110.0))
        .order(Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            let bg_slot = ui.painter().add(Shape::Noop);
            let resp = egui::Frame::new()
                .fill(Color32::TRANSPARENT)
                .stroke(Stroke::NONE)
                .inner_margin(egui::Margin::symmetric(14, 7))
                .show(ui, |ui| {
                    ui.set_width(232.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 5.0;
                        ui.horizontal(|ui| {
                            let (pip_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                            paint_pixel_sparkle(ui.painter(), pip_rect.center(), 4.2, accent);
                            ui.label(
                                egui::RichText::new("Viajando por el portal...")
                                    .size(12.0)
                                    .strong()
                                    .color(VoxPalette::TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{:.0}%",
                                            progress * 100.0
                                        ))
                                        .monospace()
                                        .size(11.0)
                                        .strong()
                                        .color(VoxPalette::GOLD_BRIGHT),
                                    );
                                },
                            );
                        });

                        let (bar_rect, _) =
                            ui.allocate_exact_size(Vec2::new(232.0, 7.0), Sense::hover());
                        let p = ui.painter();
                        p.rect_filled(bar_rect, CornerRadius::same(3), VoxPalette::BG_DEEP);
                        p.rect_stroke(
                            bar_rect,
                            CornerRadius::same(3),
                            Stroke::new(
                                1.0_f32,
                                Color32::from_rgba_unmultiplied(116, 94, 70, 145),
                            ),
                            StrokeKind::Inside,
                        );
                        let inner = bar_rect.shrink(1.5);
                        let fill_w = (inner.width() * progress).max(3.0).min(inner.width());
                        let fill_rect = Rect::from_min_size(
                            inner.min,
                            Vec2::new(fill_w, inner.height()),
                        );
                        p.rect_filled(
                            fill_rect.expand(1.5),
                            CornerRadius::same(3),
                            Color32::from_rgba_unmultiplied(
                                accent.r(),
                                accent.g(),
                                accent.b(),
                                68,
                            ),
                        );
                        p.rect_filled(fill_rect, CornerRadius::same(2), accent);
                        p.rect_filled(
                            Rect::from_min_size(
                                fill_rect.min,
                                Vec2::new(fill_rect.width(), 1.6),
                            ),
                            CornerRadius::same(1),
                            Color32::from_rgba_unmultiplied(255, 250, 236, 185),
                        );
                    });
                });

            let rect = resp.response.rect;
            let glow_alpha = (46.0 + progress * 48.0).round() as u8;
            let shapes = vec![
                Shape::rect_filled(
                    rect.translate(Vec2::new(0.0, 2.5)).expand(1.5),
                    CornerRadius::same(7),
                    Color32::from_black_alpha(105),
                ),
                Shape::rect_filled(
                    rect.expand(1.5),
                    CornerRadius::same(7),
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), glow_alpha),
                ),
                Shape::rect_filled(
                    rect,
                    CornerRadius::same(6),
                    Color32::from_rgba_unmultiplied(26, 20, 15, 224),
                ),
                Shape::rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(
                        1.2_f32,
                        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 196),
                    ),
                    StrokeKind::Inside,
                ),
            ];
            ui.painter().set(bg_slot, Shape::Vec(shapes));
        });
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

/// Píldora minimalista superior izquierda: icono 3D del bioma (o dimensión activa) + clima cuando
/// no es despejado + modo solo cuando es especial.
fn draw_minimal_biome_pill(
    ctx: &egui::Context,
    hud: &HudState,
    settings: &GameSettings,
    telemetry: &UiTelemetry,
) {
    let show_iso = hud.camera_mode == CameraMode::Isometric;
    let show_fly = !telemetry.walk_mode && !show_iso;
    let show_grapple = telemetry.grapple_active;
    let non_default_dim = hud.active_dimension != DimensionId::Overworld;
    let non_clear_weather = hud.active_weather.kind != WeatherKind::Clear;

    egui::Area::new(egui::Id::new("vox_hud_top_left"))
        .anchor(Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
        .order(Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;

                // Píldora ligera y translúcida de ubicación/dimensión/clima (sin caja pesada)
                let bg_slot = ui.painter().add(Shape::Noop);
                let pill_resp = egui::Frame::new()
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 7.0;

                            // Icono 3D isométrico del bioma en Overworld o de la dimensión en Aetherium/Umbra
                            let (icon_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
                            let primary_voxel = if non_default_dim {
                                dimension_signature_voxel(hud.active_dimension)
                            } else {
                                biome_signature_voxel(telemetry.current_biome)
                            };
                            paint_voxel_icon(ctx, ui.painter(), icon_rect, primary_voxel);

                            if non_default_dim {
                                ui.label(
                                    egui::RichText::new(hud.active_dimension.display_name())
                                        .size(13.0)
                                        .strong()
                                        .color(dimension_accent_color(hud.active_dimension)),
                                );
                            } else {
                                ui.label(
                                    egui::RichText::new(telemetry.current_biome.display_name())
                                        .size(13.0)
                                        .strong()
                                        .color(VoxPalette::TEXT_PRIMARY),
                                );
                            }

                            // Etiqueta compacta de clima cuando es distinto a Despejado
                            if non_clear_weather {
                                draw_subtle_weather_tag(ui, hud.active_weather.kind);
                            }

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
                let border_col = if non_default_dim {
                    let accent = dimension_accent_color(hud.active_dimension);
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 135)
                } else {
                    Color32::from_rgba_unmultiplied(150, 110, 70, 115)
                };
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
                        Stroke::new(1.0_f32, border_col),
                        StrokeKind::Inside,
                    ),
                ];
                ui.painter().set(bg_slot, Shape::Vec(bg));

                // Panel técnico F3: completamente oculto salvo `settings.gameplay.show_debug_hud == true`
                if settings.gameplay.show_debug_hud {
                    draw_f3_debug_card(ui, hud, telemetry);
                }
            });
        });
}

fn draw_subtle_weather_tag(ui: &mut egui::Ui, kind: WeatherKind) {
    let accent = weather_accent_color(kind);
    ui.label(
        egui::RichText::new("·")
            .size(12.0)
            .color(VoxPalette::TEXT_MUTED),
    );
    let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
    paint_weather_glyph(ui.painter(), icon_rect.center(), kind, accent);
    ui.label(
        egui::RichText::new(weather_short_label(kind))
            .size(11.5)
            .strong()
            .color(accent),
    );
}

fn paint_weather_glyph(painter: &egui::Painter, c: Pos2, kind: WeatherKind, accent: Color32) {
    match kind {
        WeatherKind::Clear => {
            painter.circle_filled(c, 3.4, accent);
        }
        WeatherKind::Overcast => {
            painter.circle_filled(Pos2::new(c.x - 2.0, c.y + 0.5), 2.8, accent);
            painter.circle_filled(Pos2::new(c.x + 1.5, c.y - 0.5), 3.1, accent);
            painter.rect_filled(
                Rect::from_center_size(Pos2::new(c.x, c.y + 2.0), Vec2::new(7.5, 2.5)),
                CornerRadius::same(1),
                accent,
            );
        }
        WeatherKind::Rain => {
            let s = Stroke::new(1.4_f32, accent);
            painter.line_segment([Pos2::new(c.x - 2.5, c.y - 3.0), Pos2::new(c.x - 4.0, c.y + 3.0)], s);
            painter.line_segment([Pos2::new(c.x + 0.8, c.y - 3.5), Pos2::new(c.x - 0.8, c.y + 3.5)], s);
            painter.line_segment([Pos2::new(c.x + 3.8, c.y - 2.5), Pos2::new(c.x + 2.2, c.y + 3.0)], s);
        }
        WeatherKind::Thunderstorm => {
            let s = Stroke::new(1.7_f32, accent);
            painter.line_segment([Pos2::new(c.x + 1.2, c.y - 4.5), Pos2::new(c.x - 2.2, c.y + 0.2)], s);
            painter.line_segment([Pos2::new(c.x - 2.2, c.y + 0.2), Pos2::new(c.x + 1.8, c.y + 0.2)], s);
            painter.line_segment([Pos2::new(c.x + 1.8, c.y + 0.2), Pos2::new(c.x - 1.5, c.y + 4.8)], s);
        }
        WeatherKind::Snow => {
            let s = Stroke::new(1.2_f32, accent);
            painter.line_segment([Pos2::new(c.x - 4.0, c.y), Pos2::new(c.x + 4.0, c.y)], s);
            painter.line_segment([Pos2::new(c.x, c.y - 4.0), Pos2::new(c.x, c.y + 4.0)], s);
            painter.line_segment([Pos2::new(c.x - 2.8, c.y - 2.8), Pos2::new(c.x + 2.8, c.y + 2.8)], s);
            painter.line_segment([Pos2::new(c.x + 2.8, c.y - 2.8), Pos2::new(c.x - 2.8, c.y + 2.8)], s);
        }
        WeatherKind::Sandstorm => {
            let s = Stroke::new(1.4_f32, accent);
            painter.line_segment([Pos2::new(c.x - 4.5, c.y - 2.5), Pos2::new(c.x + 3.5, c.y - 2.5)], s);
            painter.line_segment([Pos2::new(c.x - 3.0, c.y + 0.3), Pos2::new(c.x + 4.5, c.y + 0.3)], s);
            painter.line_segment([Pos2::new(c.x - 4.0, c.y + 3.0), Pos2::new(c.x + 2.5, c.y + 3.0)], s);
        }
    }
}

/// Estandarte escénico superior-central al entrar en una dimensión (se desvanece suavemente en 3.5s).
fn draw_dimension_arrival_banner(ctx: &egui::Context, hud: &HudState) {
    let Some((dim, rem)) = hud.dimension_banner else {
        return;
    };
    if rem <= 0.0 {
        return;
    }

    let elapsed = (3.5 - rem).clamp(0.0, 3.5);
    let fade_in = (elapsed / 0.45).clamp(0.0, 1.0);
    let fade_out = (rem / 0.75).clamp(0.0, 1.0);
    let alpha = fade_in.min(fade_out);
    if alpha <= 0.02 {
        return;
    }

    let accent = dimension_accent_color(dim);
    let bg_alpha = (alpha * 208.0).round() as u8;
    let border_alpha = (alpha * 185.0).round() as u8;
    let text_alpha = (alpha * 255.0).round() as u8;

    egui::Area::new(egui::Id::new("vox_hud_dimension_banner"))
        .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 20.0))
        .order(Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            let bg_slot = ui.painter().add(Shape::Noop);
            let resp = egui::Frame::new()
                .fill(Color32::TRANSPARENT)
                .stroke(Stroke::NONE)
                .inner_margin(egui::Margin::symmetric(16, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        let (ic_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(28.0), Sense::hover());
                        if alpha > 0.25 {
                            paint_voxel_icon(
                                ctx,
                                ui.painter(),
                                ic_rect,
                                dimension_signature_voxel(dim),
                            );
                        }
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(
                                egui::RichText::new(dim.display_name())
                                    .size(16.5)
                                    .strong()
                                    .color(Color32::from_rgba_unmultiplied(
                                        accent.r(),
                                        accent.g(),
                                        accent.b(),
                                        text_alpha,
                                    )),
                            );
                            ui.label(
                                egui::RichText::new(dimension_subtitle_es(dim))
                                    .size(11.5)
                                    .color(Color32::from_rgba_unmultiplied(
                                        VoxPalette::TEXT_SECONDARY.r(),
                                        VoxPalette::TEXT_SECONDARY.g(),
                                        VoxPalette::TEXT_SECONDARY.b(),
                                        text_alpha,
                                    )),
                            );
                        });
                    });
                });

            let rect = resp.response.rect;
            let shapes = vec![
                Shape::rect_filled(
                    rect.translate(Vec2::new(0.0, 3.0)),
                    CornerRadius::same(7),
                    Color32::from_black_alpha((alpha * 95.0).round() as u8),
                ),
                Shape::rect_filled(
                    rect,
                    CornerRadius::same(6),
                    Color32::from_rgba_unmultiplied(28, 22, 16, bg_alpha),
                ),
                Shape::rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(
                        1.2_f32,
                        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), border_alpha),
                    ),
                    StrokeKind::Inside,
                ),
                Shape::rect_filled(
                    Rect::from_min_size(
                        Pos2::new(rect.min.x + 12.0, rect.min.y + 1.5),
                        Vec2::new((rect.width() - 24.0).max(0.0), 2.0),
                    ),
                    CornerRadius::same(1),
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), border_alpha),
                ),
            ];
            ui.painter().set(bg_slot, Shape::Vec(shapes));
        });
}

/// Notificación transitoria superior-central (ej. recarga en caliente de shaders `F5`).
fn draw_toast_overlay(ctx: &egui::Context, hud: &HudState, below_banner: bool) {
    let Some((ref msg, is_error, rem)) = hud.toast_message else {
        return;
    };
    if rem <= 0.0 || msg.is_empty() {
        return;
    }

    let alpha = (rem / 0.5).clamp(0.0, 1.0);
    if alpha <= 0.02 {
        return;
    }

    let accent = if is_error {
        VoxPalette::DANGER
    } else {
        VoxPalette::GRASS_HIGHLIGHT
    };
    let y_offset = if below_banner { 82.0 } else { 18.0 };
    let bg_a = (alpha * 226.0).round() as u8;
    let border_a = (alpha * 210.0).round() as u8;
    let text_a = (alpha * 255.0).round() as u8;

    egui::Area::new(egui::Id::new("vox_hud_toast_overlay"))
        .anchor(Align2::CENTER_TOP, Vec2::new(0.0, y_offset))
        .order(Order::Tooltip)
        .interactable(false)
        .show(ctx, |ui| {
            let bg_slot = ui.painter().add(Shape::Noop);
            let resp = egui::Frame::new()
                .fill(Color32::TRANSPARENT)
                .stroke(Stroke::NONE)
                .inner_margin(egui::Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;
                        let (pip_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(9.0), Sense::hover());
                        let c = pip_rect.center();
                        ui.painter().add(Shape::convex_polygon(
                            vec![
                                Pos2::new(c.x, c.y - 3.8),
                                Pos2::new(c.x + 3.8, c.y),
                                Pos2::new(c.x, c.y + 3.8),
                                Pos2::new(c.x - 3.8, c.y),
                            ],
                            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), text_a),
                            Stroke::NONE,
                        ));
                        ui.label(
                            egui::RichText::new(msg)
                                .size(12.5)
                                .strong()
                                .color(Color32::from_rgba_unmultiplied(
                                    VoxPalette::TEXT_PRIMARY.r(),
                                    VoxPalette::TEXT_PRIMARY.g(),
                                    VoxPalette::TEXT_PRIMARY.b(),
                                    text_a,
                                )),
                        );
                    });
                });

            let rect = resp.response.rect;
            let bg_col = if is_error {
                Color32::from_rgba_unmultiplied(54, 24, 20, bg_a)
            } else {
                Color32::from_rgba_unmultiplied(28, 22, 16, bg_a)
            };
            let shapes = vec![
                Shape::rect_filled(
                    rect.translate(Vec2::new(0.0, 2.5)),
                    CornerRadius::same(6),
                    Color32::from_black_alpha((alpha * 92.0).round() as u8),
                ),
                Shape::rect_filled(rect, CornerRadius::same(6), bg_col),
                Shape::rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(
                        1.2_f32,
                        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), border_a),
                    ),
                    StrokeKind::Inside,
                ),
            ];
            ui.painter().set(bg_slot, Shape::Vec(shapes));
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

fn draw_f3_debug_card(ui: &mut egui::Ui, hud: &HudState, telemetry: &UiTelemetry) {
    let fps_color = if telemetry.fps >= 90.0 {
        VoxPalette::GRASS_HIGHLIGHT
    } else if telemetry.fps >= 50.0 {
        VoxPalette::GOLD_SUN
    } else {
        VoxPalette::DANGER
    };

    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(15, 12, 9, 244))
        .stroke(Stroke::new(
            1.1_f32,
            Color32::from_rgba_unmultiplied(138, 112, 82, 178),
        ))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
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
                    .color(Color32::from_rgb(234, 226, 212)),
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
                .color(Color32::from_rgb(236, 228, 214)),
            );
            ui.label(
                egui::RichText::new(format!(
                    "Dim: {} · Clima: {} ({:.0}%) · Mobs: {}",
                    hud.active_dimension.display_name(),
                    hud.active_weather.kind.display_name(),
                    hud.active_weather.intensity.clamp(0.0, 1.0) * 100.0,
                    hud.active_mobs,
                ))
                .monospace()
                .size(10.5)
                .color(Color32::from_rgb(232, 222, 204)),
            );

            ui.add_space(3.0);
            draw_stage_timing_bars(ui, &hud.stage_timings);
        });
}

/// Dibuja mini barras horizontales de perfilado CPU/GPU en microsegundos para el HUD `F3`.
pub(crate) fn draw_stage_timing_bars(ui: &mut egui::Ui, t: &FrameStageTimings) {
    let cpu_stages: [(&str, u32, Color32); 4] = [
        ("Sim", t.sim_physics_us, VoxPalette::GRASS_HIGHLIGHT),
        ("Mobs", t.mobs_ai_us, Color32::from_rgb(162, 214, 128)),
        ("Stream", t.chunk_stream_us, VoxPalette::GOLD_SUN),
        ("Brickmap", t.brickmap_us, Color32::from_rgb(232, 160, 88)),
    ];
    let gpu_stages: [(&str, u32, Color32); 4] = [
        ("GPU RTGI", t.gpu_shadow_rtgi_us, Color32::from_rgb(122, 212, 224)),
        ("GPU Opaque", t.gpu_opaque_us, Color32::from_rgb(154, 198, 240)),
        ("GPU Water/FX", t.gpu_water_fx_us, Color32::from_rgb(186, 152, 236)),
        ("GPU Post", t.gpu_post_ui_us, Color32::from_rgb(236, 144, 118)),
    ];

    let max_us = cpu_stages
        .iter()
        .chain(gpu_stages.iter())
        .map(|(_, us, _)| *us)
        .max()
        .unwrap_or(0)
        .max(2_000) as f32;

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for (label, us, col) in cpu_stages {
                paint_mini_timing_bar(ui, label, us, max_us, col);
            }
        });
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for (label, us, col) in gpu_stages {
                paint_mini_timing_bar(ui, label, us, max_us, col);
            }
        });
    });

    let cpu_total = t
        .sim_physics_us
        .saturating_add(t.mobs_ai_us)
        .saturating_add(t.chunk_stream_us)
        .saturating_add(t.brickmap_us);
    let gpu_sum = t
        .gpu_shadow_rtgi_us
        .saturating_add(t.gpu_opaque_us)
        .saturating_add(t.gpu_water_fx_us)
        .saturating_add(t.gpu_post_ui_us);
    let gpu_total = t.gpu_total_us.max(gpu_sum);
    let ts_tag = if t.gpu_timestamps_supported {
        "GPU HW"
    } else {
        "GPU est."
    };
    ui.label(
        egui::RichText::new(format!(
            "CPU {} · {ts_tag} {}",
            format_micros(cpu_total),
            format_micros(gpu_total)
        ))
        .monospace()
        .size(10.0)
        .strong()
        .color(Color32::from_rgb(242, 234, 218)),
    );
}

fn paint_mini_timing_bar(ui: &mut egui::Ui, label: &str, us: u32, max_us: f32, color: Color32) {
    let row_w = 194.0_f32;
    let row_h = 13.0_f32;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(row_w, row_h), Sense::hover());
    let p = ui.painter();

    // Punto indicador del color de etapa + etiqueta luminosa de alto contraste sobre cielo brillante
    p.circle_filled(Pos2::new(rect.min.x + 3.0, rect.center().y), 2.3, color);
    let label_pos = Pos2::new(rect.min.x + 8.5, rect.center().y);
    p.text(
        label_pos + Vec2::new(0.0, 0.8),
        Align2::LEFT_CENTER,
        label,
        FontId::monospace(10.0),
        Color32::from_black_alpha(190),
    );
    p.text(
        label_pos,
        Align2::LEFT_CENTER,
        label,
        FontId::monospace(10.0),
        Color32::from_rgb(246, 239, 226),
    );

    let bar_x0 = rect.min.x + 86.0;
    let bar_w = 60.0;
    let bar_rect = Rect::from_center_size(
        Pos2::new(bar_x0 + bar_w * 0.5, rect.center().y),
        Vec2::new(bar_w, 6.5),
    );
    p.rect_filled(bar_rect, CornerRadius::same(2), Color32::from_rgb(36, 30, 23));
    p.rect_stroke(
        bar_rect,
        CornerRadius::same(2),
        Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(98, 82, 62, 130)),
        StrokeKind::Inside,
    );
    let frac = (us as f32 / max_us).clamp(0.0, 1.0);
    if frac > 0.01 {
        let fill_w = (bar_w * frac).max(2.5);
        p.rect_filled(
            Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, bar_rect.height())),
            CornerRadius::same(2),
            color,
        );
    }

    p.text(
        Pos2::new(rect.max.x, rect.center().y),
        Align2::RIGHT_CENTER,
        format_micros(us),
        FontId::monospace(10.0),
        Color32::from_rgb(252, 246, 236),
    );
}

fn format_micros(us: u32) -> String {
    if us >= 10_000 {
        format!("{:.1}ms", us as f32 / 1000.0)
    } else if us >= 1_000 {
        format!("{:.2}ms", us as f32 / 1000.0)
    } else {
        format!("{us}us")
    }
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
