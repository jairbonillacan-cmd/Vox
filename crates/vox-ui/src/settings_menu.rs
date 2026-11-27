//! Menú de Pausa limpio en 2 pasos (`ESC`) coronado con pasto de pradera y emblema 3D:
//! 1. **Tarjeta de Pausa compacta (`380px`)**: `▶ Reanudar`, `Explorar Mundos y Biomas`, `Ajustes`,
//!    y fila inferior compacta (`Guardar` | `Captura (F2)` | `Salir`).
//! 2. **Sub-vistas limpias**:
//!    - `PauseView::Settings`: **3 Tarjetas Visuales de Calidad** (`Fluido / Low`,
//!      `Equilibrado / High`, `Épico / Ultra`) + controles esenciales (`Hora del día`,
//!      `Clima`, `Audio` con `Volumen`/`Música`/`Efectos`/`Silenciar`) + 1 sección plegable
//!      `Ajustes avanzados` (Render Distance, MSAA, RTGI, Sombras, God-Rays, Nitidez, Agua,
//!      `Recargar Shaders (F5)`, Sensibilidad, FOV, Cámara, Movimiento y diagnóstico).
//!    - `PauseView::Biomes`: `"Explorar Mundos y Biomas"` con fila superior de 3 Tarjetas de
//!      Viaje Dimensional (`Overworld`, `Aetherium`, `Umbra`) + rejilla de los 24 biomas.
//!
//! También expone `draw_simple_quality_cards`, `draw_quality_pill_bar` y
//! `draw_graphics_settings_editor` para compartirse 1:1 con `apps/vox-launcher`.

use egui::{
    Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Sense, Shape, Stroke, Vec2,
};
use serde::{Deserialize, Serialize};
use vox_core::{
    BiomeId, DimensionId, GameSettings, GraphicsPreset, GraphicsSettings, WaterQuality, WeatherKind,
};
use vox_render::CameraMode;
use vox_voxel::VoxelId;

use crate::pixel_art::{grass_crest_texture, paint_voxel_icon};
use crate::theme::{
    VoxPalette, biome_category_color, biome_signature_voxel, dimension_accent_color,
    dimension_signature_voxel, dimension_subtitle_es, draw_modal_backdrop, pill_badge,
    weather_short_label,
};
use crate::widgets::{
    draw_carved_stone_card, draw_grass_crowned_panel, draw_pixel_bevel_box, vox_back_button,
    vox_chip_button, vox_collapsible_header, vox_grass_button, vox_grass_button_sized,
    vox_nature_checkbox, vox_nature_slider, vox_nature_slider_sized, vox_nature_slider_u32,
    vox_section_header, vox_terracotta_button_sized, vox_wood_button, vox_wood_button_sized,
};
use crate::{HudState, UiAction, UiTelemetry};

/// Vista activa dentro del flujo de pausa de 2 pasos (`ESC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PauseView {
    /// Tarjeta compacta de pausa (`380px`) que se abre al pulsar `ESC`.
    #[default]
    Menu,
    /// Ajustes simples con 3 tarjetas de calidad, controles esenciales y plegable avanzado.
    Settings,
    /// Selector visual de los 24 biomas con iconos 3D y viaje en 1 clic.
    Biomes,
}

/// Pestañas legadas del menú de Pausa (mantenidas por compatibilidad con `HudState` y QA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SettingsTab {
    #[default]
    Graphics,
    Controls,
    WorldBiomes,
    Diagnostics,
}

impl SettingsTab {
    pub const ALL: [Self; 4] = [
        Self::Graphics,
        Self::Controls,
        Self::WorldBiomes,
        Self::Diagnostics,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Graphics => "Gráficos",
            Self::Controls => "Controles",
            Self::WorldBiomes => "24 Biomas",
            Self::Diagnostics => "Rendimiento",
        }
    }
}

/// Etiqueta amigable universal por perfil gráfico (compartida con el Launcher).
pub const fn preset_friendly_label(preset: GraphicsPreset) -> &'static str {
    match preset {
        GraphicsPreset::Low => "Fluido (Low)",
        GraphicsPreset::Medium => "Medio",
        GraphicsPreset::High => "Equilibrado (High)",
        GraphicsPreset::Ultra => "Épico (Ultra)",
        GraphicsPreset::Extreme => "Extremo",
    }
}

/// Nombre corto de nivel visual para los 3 niveles simples (útil en chips del menú y launcher).
pub const fn simple_quality_label(preset: GraphicsPreset) -> &'static str {
    match preset {
        GraphicsPreset::Low => "Fluido",
        GraphicsPreset::Medium | GraphicsPreset::High => "Equilibrado",
        GraphicsPreset::Ultra | GraphicsPreset::Extreme => "Épico",
    }
}

/// Aplica un preset gráfico conservando hora del día, ciclo solar, clima y FOV actuales del jugador.
fn apply_preset_preserving_camera(graphics: &mut GraphicsSettings, preset: GraphicsPreset) {
    let prev_time = graphics.time_of_day;
    let prev_auto = graphics.auto_day_cycle;
    let prev_fov = graphics.fov_deg;
    let prev_weather_auto = graphics.weather_auto;
    let prev_weather_override = graphics.weather_override;
    *graphics = GraphicsSettings::from_preset(preset);
    graphics.time_of_day = prev_time;
    graphics.auto_day_cycle = prev_auto;
    graphics.fov_deg = prev_fov;
    graphics.weather_auto = prev_weather_auto;
    graphics.weather_override = prev_weather_override;
}

/// **3 Tarjetas Visuales de Calidad** compartidas entre `vox-ui` (Ajustes simples `ESC`)
/// y `vox-launcher`:
/// - `Fluido` -> `GraphicsPreset::Low`
/// - `Equilibrado` -> `GraphicsPreset::High` (también activo con `Medium`)
/// - `Épico` -> `GraphicsPreset::Ultra` (también activo con `Extreme`)
///
/// Devuelve `true` si el usuario seleccionó un nuevo perfil.
pub fn draw_simple_quality_cards(ui: &mut egui::Ui, graphics: &mut GraphicsSettings) -> bool {
    let mut changed = false;

    let cards: [(&str, &str, GraphicsPreset, VoxelId); 3] = [
        ("Fluido", "Low · Máx. FPS", GraphicsPreset::Low, VoxelId::GRASS),
        (
            "Equilibrado",
            "High · RTGI y Sombras",
            GraphicsPreset::High,
            VoxelId::BIRCH_LOG,
        ),
        (
            "Épico",
            "Ultra · God-Rays y Bloom",
            GraphicsPreset::Ultra,
            VoxelId::GLOW_RUNE_GOLD,
        ),
    ];

    let gap = 10.0;
    let avail_w = ui.available_width().max(300.0);
    let card_w = ((avail_w - gap * 2.0) / 3.0).max(96.0);
    let card_h = 74.0;
    let ctx = ui.ctx().clone();

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (title, subtitle, target_preset, icon_voxel) in cards {
            let is_selected = match target_preset {
                GraphicsPreset::Low => graphics.preset == GraphicsPreset::Low,
                GraphicsPreset::High => {
                    matches!(graphics.preset, GraphicsPreset::Medium | GraphicsPreset::High)
                }
                _ => matches!(
                    graphics.preset,
                    GraphicsPreset::Ultra | GraphicsPreset::Extreme
                ),
            };

            let (rect, mut resp) =
                ui.allocate_exact_size(Vec2::new(card_w, card_h), Sense::click());
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            if resp.clicked() && graphics.preset != target_preset {
                apply_preset_preserving_camera(graphics, target_preset);
                changed = true;
            }

            let hovered = resp.hovered();
            let painter = ui.painter();

            if is_selected {
                painter.rect_filled(
                    rect.expand(1.5),
                    CornerRadius::same(6),
                    Color32::from_rgba_unmultiplied(84, 180, 66, 42),
                );
            }

            let (fill, hi, lo, outer) = if is_selected {
                (
                    Color32::from_rgb(44, 58, 35),
                    VoxPalette::GRASS_HIGHLIGHT,
                    VoxPalette::GRASS_DEEP,
                    VoxPalette::GOLD_SUN,
                )
            } else if hovered {
                (
                    VoxPalette::BG_CARD_HOVER,
                    VoxPalette::OAK_HIGHLIGHT,
                    VoxPalette::BEVEL_DARK,
                    VoxPalette::GOLD_SUN,
                )
            } else {
                (
                    VoxPalette::BG_INPUT,
                    Color32::from_rgb(80, 65, 49),
                    VoxPalette::BEVEL_DARK,
                    VoxPalette::OUTLINE_DARK,
                )
            };
            draw_pixel_bevel_box(painter, rect, fill, hi, lo, outer, 1.5);

            // Remate superior de pasto en la tarjeta activa
            if is_selected {
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(rect.min.x + 2.5, rect.min.y + 1.5),
                        Vec2::new((rect.width() - 5.0).max(0.0), 3.0),
                    ),
                    CornerRadius::same(1),
                    VoxPalette::GRASS_BRIGHT,
                );
            }

            // Icono 3D centrado arriba
            let icon_rect = Rect::from_center_size(
                Pos2::new(rect.center().x, rect.min.y + 21.0),
                Vec2::splat(26.0),
            );
            paint_voxel_icon(&ctx, painter, icon_rect, icon_voxel);

            // Título y subtítulo limpio
            painter.text(
                Pos2::new(rect.center().x, rect.min.y + 44.0),
                Align2::CENTER_CENTER,
                title,
                FontId::proportional(12.5),
                if is_selected {
                    VoxPalette::GOLD_BRIGHT
                } else {
                    VoxPalette::TEXT_PRIMARY
                },
            );

            let sub_text = if is_selected && graphics.preset == GraphicsPreset::Medium {
                "Activo: Medio"
            } else if is_selected && graphics.preset == GraphicsPreset::Extreme {
                "Activo: Extremo"
            } else {
                subtitle
            };
            painter.text(
                Pos2::new(rect.center().x, rect.min.y + 60.0),
                Align2::CENTER_CENTER,
                sub_text,
                FontId::proportional(10.8),
                if is_selected {
                    Color32::from_rgb(234, 242, 218)
                } else if hovered {
                    VoxPalette::TEXT_PRIMARY
                } else {
                    VoxPalette::TEXT_SECONDARY
                },
            );
        }
    });

    if changed {
        *graphics = graphics.clone().sanitized();
    }
    changed
}

/// Barra compacta de 3 botones (`Fluido` | `Equilibrado` | `Épico`) para docks
/// (como el Launcher principal). Devuelve `true` si cambió el preset.
pub fn draw_quality_pill_bar(ui: &mut egui::Ui, graphics: &mut GraphicsSettings) -> bool {
    let mut changed = false;
    let tiers: [(&str, GraphicsPreset); 3] = [
        ("Fluido", GraphicsPreset::Low),
        ("Equilibrado", GraphicsPreset::High),
        ("Épico", GraphicsPreset::Ultra),
    ];

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        for (label, target) in tiers {
            let selected = match target {
                GraphicsPreset::Low => graphics.preset == GraphicsPreset::Low,
                GraphicsPreset::High => {
                    matches!(graphics.preset, GraphicsPreset::Medium | GraphicsPreset::High)
                }
                _ => matches!(
                    graphics.preset,
                    GraphicsPreset::Ultra | GraphicsPreset::Extreme
                ),
            };
            if vox_wood_button(ui, label, selected).clicked() && graphics.preset != target {
                apply_preset_preserving_camera(graphics, target);
                changed = true;
            }
        }
    });

    if changed {
        *graphics = graphics.clone().sanitized();
    }
    changed
}

/// Editor granular completo de `GraphicsSettings` compartido 1:1 con `apps/vox-launcher`
/// y con la sección plegable `Ajustes avanzados` del menú `ESC`.
/// Devuelve `true` si el usuario modificó cualquier parámetro.
pub fn draw_graphics_settings_editor(ui: &mut egui::Ui, graphics: &mut GraphicsSettings) -> bool {
    let mut changed = false;

    // 1. Perfil Gráfico Rápido (los 5 perfiles completos)
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Perfil Gráfico");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for preset in GraphicsPreset::ALL {
                let selected = graphics.preset == preset;
                if vox_wood_button(ui, preset_friendly_label(preset), selected).clicked() {
                    apply_preset_preserving_camera(graphics, preset);
                    changed = true;
                }
            }
        });
        ui.label(
            egui::RichText::new(
                "Desactivar RTGI, Sombras DDA, Bloom (0.00) o MSAA omite esos pases de GPU para máximo rendimiento.",
            )
            .size(11.2)
            .color(VoxPalette::TEXT_MUTED),
        );
    });

    ui.add_space(2.0);

    // 2. Calidad y Rendimiento
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Calidad y Rendimiento");
        if draw_advanced_perf_grid(ui, graphics) {
            changed = true;
        }
    });

    ui.add_space(2.0);

    // 3. Iluminación Ray-Traced, Atmósfera y Ciclo Solar
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Iluminación, Sombras y Ciclo Solar");
        if draw_advanced_lighting_grid(ui, graphics, true) {
            changed = true;
        }
    });

    if changed {
        *graphics = graphics.clone().sanitized();
    }
    changed
}

fn draw_advanced_perf_grid(ui: &mut egui::Ui, graphics: &mut GraphicsSettings) -> bool {
    let mut changed = false;

    egui::Grid::new("vox_gfx_perf_grid")
        .num_columns(2)
        .min_col_width(200.0)
        .spacing(Vec2::new(16.0, 5.0))
        .show(ui, |ui| {
            ui.label("Distancia de Renderizado");
            if vox_nature_slider_u32(
                ui,
                "vox_slider_render_dist",
                &mut graphics.render_distance_chunks,
                4..=14,
                |v| format!("{v} ch ({}m)", v * 64),
            )
            .changed()
            {
                changed = true;
            }
            ui.end_row();

            ui.label("Antialiasing MSAA");
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for (samples, label) in [(1u32, "Off"), (2, "2x"), (4, "4x")] {
                    if vox_chip_button(ui, label, graphics.msaa_samples == samples).clicked() {
                        graphics.msaa_samples = samples;
                        changed = true;
                    }
                }
            });
            ui.end_row();

            ui.label("Escala de Resolución");
            let mut scale_pct = (graphics.render_scale * 100.0).clamp(50.0, 100.0);
            if vox_nature_slider(
                ui,
                "vox_slider_render_scale",
                &mut scale_pct,
                50.0..=100.0,
                Some(5.0),
                |v| format!("{v:.0}%"),
            )
            .changed()
            {
                graphics.render_scale = (scale_pct / 100.0).clamp(0.5, 1.0);
                changed = true;
            }
            ui.end_row();

            ui.label("Calidad del Agua");
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for quality in WaterQuality::ALL {
                    let q_label = match quality {
                        WaterQuality::Low => "Baja",
                        WaterQuality::Medium => "Media",
                        WaterQuality::High => "Alta",
                    };
                    if vox_chip_button(ui, q_label, graphics.water_quality == quality).clicked() {
                        graphics.water_quality = quality;
                        changed = true;
                    }
                }
            });
            ui.end_row();

            ui.label("Sincronización y FPS");
            ui.horizontal(|ui| {
                if vox_nature_checkbox(ui, &mut graphics.vsync, "VSync").changed() {
                    changed = true;
                }
                ui.add_space(10.0);
                egui::ComboBox::from_id_salt("vox_fps_limit_combo")
                    .selected_text(if graphics.fps_limit == 0 {
                        "Sin límite".to_string()
                    } else {
                        format!("{} FPS", graphics.fps_limit)
                    })
                    .show_ui(ui, |ui| {
                        for (limit, text) in [
                            (0u32, "Sin límite"),
                            (60, "60 FPS"),
                            (90, "90 FPS"),
                            (120, "120 FPS"),
                            (144, "144 FPS"),
                            (240, "240 FPS"),
                        ] {
                            if ui
                                .selectable_value(&mut graphics.fps_limit, limit, text)
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
            });
            ui.end_row();
        });

    changed
}

fn draw_advanced_lighting_grid(
    ui: &mut egui::Ui,
    graphics: &mut GraphicsSettings,
    include_time_of_day: bool,
) -> bool {
    let mut changed = false;

    egui::Grid::new("vox_gfx_rt_grid")
        .num_columns(2)
        .min_col_width(200.0)
        .spacing(Vec2::new(16.0, 5.0))
        .show(ui, |ui| {
            ui.label("Sombras Solares DDA");
            ui.horizontal(|ui| {
                if vox_nature_checkbox(ui, &mut graphics.rt_sun_shadows, "Activar").changed() {
                    changed = true;
                }
                ui.add_space(4.0);
                ui.add_enabled_ui(graphics.rt_sun_shadows, |ui| {
                    if vox_nature_slider_u32(
                        ui,
                        "vox_slider_shadow_steps",
                        &mut graphics.rt_shadow_steps,
                        32..=256,
                        |v| format!("{v} pasos"),
                    )
                    .changed()
                    {
                        changed = true;
                    }
                });
            });
            ui.end_row();

            ui.label("Probe RTGI (Luz Global)");
            ui.horizontal(|ui| {
                if vox_nature_checkbox(ui, &mut graphics.probe_gi_enabled, "Activar").changed() {
                    changed = true;
                }
                ui.add_space(4.0);
                ui.add_enabled_ui(graphics.probe_gi_enabled, |ui| {
                    if vox_nature_slider_u32(
                        ui,
                        "vox_slider_probe_budget",
                        &mut graphics.probe_updates_per_frame,
                        16..=512,
                        |v| format!("{v} pr/f"),
                    )
                    .changed()
                    {
                        changed = true;
                    }
                });
            });
            ui.end_row();

            ui.label("Intensidad de Bloom");
            if vox_nature_slider(
                ui,
                "vox_slider_bloom",
                &mut graphics.bloom_intensity,
                0.0..=1.5,
                Some(0.05),
                |v| format!("{v:.2}"),
            )
            .changed()
            {
                changed = true;
            }
            ui.end_row();

            ui.label("Atmósfera y Post-AA");
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(10.0, 4.0);
                if vox_nature_checkbox(ui, &mut graphics.cloud_shadows, "Sombras de Nubes")
                    .changed()
                {
                    changed = true;
                }
                if vox_nature_checkbox(ui, &mut graphics.volumetric_godrays, "God-Rays").changed() {
                    changed = true;
                }
                if vox_nature_checkbox(ui, &mut graphics.taa_sharpen, "Nitidez CAS").changed() {
                    changed = true;
                }
            });
            ui.end_row();

            if include_time_of_day {
                ui.label("Hora del Día");
                if vox_nature_slider(
                    ui,
                    "vox_slider_time_of_day",
                    &mut graphics.time_of_day,
                    0.0..=24.0,
                    Some(0.25),
                    format_time_of_day,
                )
                .changed()
                {
                    changed = true;
                }
                ui.end_row();
            }
        });

    if include_time_of_day {
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
            for (label, hour) in [
                ("Amanecer", 6.25f32),
                ("Mediodía", 12.5f32),
                ("Hora Dorada", 17.25f32),
                ("Noche", 22.25f32),
            ] {
                let is_near = (graphics.time_of_day - hour).abs() < 0.75;
                if vox_chip_button(ui, label, is_near).clicked() {
                    graphics.time_of_day = hour;
                    changed = true;
                }
            }
            ui.add_space(6.0);
            if vox_nature_checkbox(ui, &mut graphics.auto_day_cycle, "Ciclo automático").changed() {
                changed = true;
            }
        });
    }

    changed
}

/// Dibuja el flujo modal de Pausa en 2 pasos (`ESC`):
/// - `PauseView::Menu`: Tarjeta compacta y calmada (`380px`)
/// - `PauseView::Settings`: Ajustes simples + 1 plegable avanzado/diagnóstico
/// - `PauseView::Biomes`: Explorador visual de los 24 biomas
pub fn draw_settings_modal(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &mut GameSettings,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    draw_modal_backdrop(ctx, "vox_pause_backdrop");

    match hud.pause_view {
        PauseView::Menu => draw_compact_pause_card(ctx, hud, settings, telemetry, actions),
        PauseView::Settings => draw_simple_settings_view(ctx, hud, settings, telemetry, actions),
        PauseView::Biomes => draw_biomes_explorer_view(ctx, hud, telemetry, actions),
    }
}

/// Paso 1: Tarjeta de Pausa compacta y serena (`380px` de ancho total).
fn draw_compact_pause_card(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &GameSettings,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    // 380px ancho exterior -> 340px de contenido interior (20px de margen a cada lado)
    let inner_w = 340.0;

    egui::Area::new(egui::Id::new("vox_pause_menu_card"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            draw_grass_crowned_panel(ui, |ui| {
                ui.set_width(inner_w);

                // Emblema 3D del bloque de pasto + título limpio "VOX" + subtítulo mundo • bioma
                ui.vertical_centered(|ui| {
                    ui.add_space(2.0);

                    let (emblem_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(52.0), Sense::hover());
                    draw_pixel_bevel_box(
                        ui.painter(),
                        emblem_rect,
                        VoxPalette::BG_INPUT,
                        VoxPalette::BEVEL_DARK,
                        VoxPalette::OAK_HIGHLIGHT,
                        VoxPalette::OUTLINE_DARK,
                        1.5,
                    );
                    let crest = grass_crest_texture(ctx);
                    ui.painter().image(
                        crest,
                        emblem_rect.shrink(3.0),
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );

                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("VOX")
                            .size(24.0)
                            .strong()
                            .color(VoxPalette::TEXT_PRIMARY),
                    );
                    ui.add_space(2.0);

                    let location_lbl = if hud.active_dimension == DimensionId::Overworld {
                        telemetry.current_biome.display_name()
                    } else {
                        hud.active_dimension.display_name()
                    };
                    let subtitle = format!(
                        "{} • {}",
                        truncate_text(&telemetry.world_name, 16),
                        truncate_text(location_lbl, 24)
                    );
                    ui.label(
                        egui::RichText::new(subtitle)
                            .size(12.0)
                            .color(VoxPalette::TEXT_MUTED),
                    );
                });

                ui.add_space(10.0);
                draw_carved_divider(ui);
                ui.add_space(10.0);

                // Botón 1: Reanudar (protagonista en pasto de pradera)
                if vox_grass_button_sized(ui, "▶ Reanudar", true, Vec2::new(inner_w, 44.0))
                    .clicked()
                {
                    hud.close_pause();
                    actions.push(UiAction::ResumeGame);
                }

                ui.add_space(8.0);

                // Botón 2: Explorar Mundos y Biomas
                if vox_wood_button_sized(
                    ui,
                    "Explorar Mundos y Biomas",
                    false,
                    Vec2::new(inner_w, 38.0),
                )
                .clicked()
                {
                    hud.pause_view = PauseView::Biomes;
                }

                ui.add_space(8.0);

                // Botón 3: Ajustes (con pista discreta del perfil actual)
                let settings_label = format!(
                    "Ajustes  ·  {}",
                    simple_quality_label(settings.graphics.preset)
                );
                if vox_wood_button_sized(ui, &settings_label, false, Vec2::new(inner_w, 38.0))
                    .clicked()
                {
                    hud.pause_view = PauseView::Settings;
                }

                ui.add_space(10.0);
                draw_carved_divider(ui);
                ui.add_space(10.0);

                // Fila inferior compacta: Guardar | Captura (F2) | Salir (terracota)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if vox_wood_button_sized(ui, "Guardar", false, Vec2::new(104.0, 32.0)).clicked()
                    {
                        actions.push(UiAction::SaveWorld);
                    }
                    if vox_wood_button_sized(ui, "Captura (F2)", false, Vec2::new(126.0, 32.0))
                        .clicked()
                    {
                        actions.push(UiAction::TakeScreenshot);
                    }
                    if vox_terracotta_button_sized(ui, "Salir", Vec2::new(98.0, 32.0)).clicked() {
                        actions.push(UiAction::QuitToDesktop);
                    }
                });

                ui.add_space(9.0);
                draw_pause_controls_legend(ui);
            });
        });
}

/// Referencia rápida de controles reales del cliente en la tarjeta de pausa (`ESC`).
fn draw_pause_controls_legend(ui: &mut egui::Ui) {
    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(24, 19, 14, 195))
        .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(9, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.label(
                    egui::RichText::new("Controles")
                        .size(10.5)
                        .strong()
                        .color(VoxPalette::GOLD_SUN),
                );
                let rows: [&[(&str, &str)]; 5] = [
                    &[("WASD", "Mover"), ("Shift / W×2", "Correr"), ("Ctrl / C", "Agacharse")],
                    &[("Espacio", "Saltar / Trepar 2 bloques")],
                    &[("LMB/RMB", "Minar/Colocar"), ("E/Tab", "Bloques")],
                    &[("F", "Gancho"), ("V", "Volar/Caminar"), ("I", "Isométrico")],
                    &[("F2", "Captura"), ("F3", "Diagnóstico"), ("F5", "Shaders"), ("ESC", "Pausa")],
                ];
                for row in rows {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                        for (idx, (key, action)) in row.iter().enumerate() {
                            if idx > 0 {
                                ui.label(
                                    egui::RichText::new("·")
                                        .size(9.8)
                                        .color(VoxPalette::TEXT_MUTED),
                                );
                            }
                            ui.label(
                                egui::RichText::new(*key)
                                    .monospace()
                                    .size(9.6)
                                    .strong()
                                    .color(VoxPalette::GOLD_BRIGHT),
                            );
                            ui.label(
                                egui::RichText::new(*action)
                                    .size(9.8)
                                    .color(VoxPalette::TEXT_SECONDARY),
                            );
                        }
                    });
                }
            });
        });
}

/// Referencia compacta de controles reales para la sección de Ajustes Avanzados.
fn draw_controls_reference_strip(ui: &mut egui::Ui) {
    const KEYBINDS: [(&str, &str); 13] = [
        ("WASD", "Mover"),
        ("Shift / W×2", "Correr"),
        ("Ctrl / C", "Agacharse"),
        ("Espacio", "Saltar / Trepar 2 bloques"),
        ("LMB/RMB", "Minar/Colocar"),
        ("E/Tab", "Bloques"),
        ("F", "Gancho"),
        ("V", "Volar/Caminar"),
        ("I", "Isométrico"),
        ("F2", "Captura"),
        ("F3", "Diagnóstico"),
        ("F5", "Shaders"),
        ("ESC", "Pausa"),
    ];

    egui::Frame::new()
        .fill(VoxPalette::BG_INPUT)
        .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                ui.label(
                    egui::RichText::new("Controles rápidos")
                        .size(11.5)
                        .strong()
                        .color(VoxPalette::GOLD_SUN),
                );
                egui::Grid::new("vox_adv_controls_keybinds_grid")
                    .num_columns(2)
                    .spacing(Vec2::new(16.0, 4.0))
                    .show(ui, |ui| {
                        for (idx, (key, action)) in KEYBINDS.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                egui::Frame::new()
                                    .fill(VoxPalette::BG_CARD)
                                    .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_BRIGHT))
                                    .corner_radius(CornerRadius::same(3))
                                    .inner_margin(egui::Margin::symmetric(5, 1))
                                    .show(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new(*key)
                                                .monospace()
                                                .size(10.0)
                                                .strong()
                                                .color(VoxPalette::GOLD_BRIGHT),
                                        );
                                    });
                                ui.label(
                                    egui::RichText::new(*action)
                                        .size(11.0)
                                        .color(VoxPalette::TEXT_PRIMARY),
                                );
                            });
                            if idx % 2 == 1 {
                                ui.end_row();
                            }
                        }
                    });
            });
        });
}

/// Paso 2A: Vista de **Ajustes Simples** + 1 sección plegable de ajustes avanzados y diagnóstico.
fn draw_simple_settings_view(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &mut GameSettings,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    let inner_w = (screen.width() - 88.0).clamp(580.0, 680.0);
    let needs_scroll = hud.advanced_settings_open || screen.height() < 640.0;
    let max_body_h = (screen.height() - 140.0).clamp(320.0, 660.0);

    egui::Area::new(egui::Id::new("vox_pause_settings_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            draw_grass_crowned_panel(ui, |ui| {
                ui.set_width(inner_w);

                // Cabecera limpia con botón Volver + título + Reanudar rápido
                ui.horizontal(|ui| {
                    if vox_back_button(ui, "Volver").clicked() {
                        hud.pause_view = PauseView::Menu;
                    }
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("Ajustes")
                            .size(19.5)
                            .strong()
                            .color(VoxPalette::TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if vox_grass_button(ui, "▶ Reanudar", false).clicked() {
                            hud.close_pause();
                            actions.push(UiAction::ResumeGame);
                        }
                    });
                });

                ui.add_space(5.0);
                draw_carved_divider(ui);
                ui.add_space(5.0);

                let settings_changed = if needs_scroll {
                    egui::ScrollArea::vertical()
                        .id_salt("vox_simple_settings_scroll")
                        .max_height(max_body_h)
                        .auto_shrink([false, true])
                        .scroll_bar_visibility(
                            egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                        )
                        .show(ui, |ui| {
                            ui.set_min_width(inner_w - 10.0);
                            draw_simple_settings_body(ui, hud, settings, telemetry, actions)
                        })
                        .inner
                } else {
                    draw_simple_settings_body(ui, hud, settings, telemetry, actions)
                };

                if settings_changed {
                    *settings = settings.clone().sanitized();
                    actions.push(UiAction::SettingsChanged);
                }
            });
        });
}

fn draw_simple_settings_body(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    settings: &mut GameSettings,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) -> bool {
    let mut settings_changed = false;

    // 1. Tres tarjetas visuales de calidad (Fluido / Equilibrado / Épico)
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Calidad Visual");
        ui.add_space(2.0);
        if draw_simple_quality_cards(ui, &mut settings.graphics) {
            settings_changed = true;
        }
    });

    ui.add_space(5.0);

    // 2. Hora del día y Clima (esenciales compactos sin desborde vertical)
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Hora y Clima");
        ui.add_space(2.0);

        egui::Grid::new("vox_simple_world_grid")
            .num_columns(2)
            .min_col_width(110.0)
            .spacing(Vec2::new(14.0, 5.0))
            .show(ui, |ui| {
                // Fila 1: Hora del día + slider
                ui.label("Hora del día");
                if vox_nature_slider(
                    ui,
                    "vox_simple_time_of_day",
                    &mut settings.graphics.time_of_day,
                    0.0..=24.0,
                    Some(0.25),
                    format_time_of_day,
                )
                .changed()
                {
                    settings_changed = true;
                }
                ui.end_row();

                // Fila 2: chips rápidos de hora + ciclo automático
                ui.allocate_space(Vec2::ZERO);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    for (label, hour) in [
                        ("Amanecer", 6.25f32),
                        ("Mediodía", 12.5f32),
                        ("Dorada", 17.25f32),
                        ("Noche", 22.25f32),
                    ] {
                        let near = (settings.graphics.time_of_day - hour).abs() < 0.75;
                        if vox_chip_button(ui, label, near).clicked() {
                            settings.graphics.time_of_day = hour;
                            settings_changed = true;
                        }
                    }
                    ui.add_space(4.0);
                    if vox_nature_checkbox(
                        ui,
                        &mut settings.graphics.auto_day_cycle,
                        "Ciclo",
                    )
                    .changed()
                    {
                        settings_changed = true;
                    }
                });
                ui.end_row();

                // Fila 3: Selector de Clima en píldoras limpias
                ui.label("Clima");
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    let auto_active = settings.graphics.weather_auto
                        && settings.graphics.weather_override.is_none();
                    if vox_chip_button(ui, "Auto", auto_active).clicked() {
                        settings.graphics.weather_auto = true;
                        settings.graphics.weather_override = None;
                        settings_changed = true;
                        actions.push(UiAction::SetWeatherOverride(None));
                    }
                    for kind in [
                        WeatherKind::Clear,
                        WeatherKind::Rain,
                        WeatherKind::Thunderstorm,
                        WeatherKind::Snow,
                        WeatherKind::Sandstorm,
                        WeatherKind::Overcast,
                    ] {
                        let selected = settings.graphics.weather_override == Some(kind)
                            && !settings.graphics.weather_auto;
                        if vox_chip_button(ui, weather_short_label(kind), selected).clicked() {
                            settings.graphics.weather_auto = false;
                            settings.graphics.weather_override = Some(kind);
                            settings_changed = true;
                            actions.push(UiAction::SetWeatherOverride(Some(kind)));
                        }
                    }
                });
                ui.end_row();
            });
    });

    ui.add_space(5.0);

    // 3. Audio completo en rejilla compacta 2×2 (General, Música, Efectos, Ambiente + Silenciar)
    draw_carved_stone_card(ui, |ui| {
        ui.horizontal(|ui| {
            vox_section_header(ui, "Audio");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if vox_nature_checkbox(ui, &mut settings.audio.muted, "Silenciar").changed() {
                    settings_changed = true;
                }
            });
        });
        ui.add_space(3.0);

        ui.add_enabled_ui(!settings.audio.muted, |ui| {
            let col_gap = 16.0_f32;
            let avail_w = ui.available_width().max(460.0);
            let col_w = (avail_w - col_gap) * 0.5;
            let label_w = 64.0_f32;
            let pill_w = 48.0_f32;
            let track_w = (col_w - label_w - pill_w - 14.0).clamp(96.0, 178.0);

            egui::Grid::new("vox_simple_audio_grid_2x2")
                .num_columns(2)
                .min_col_width(col_w)
                .max_col_width(col_w)
                .spacing(Vec2::new(col_gap, 5.0))
                .show(ui, |ui| {
                    // Fila 1: General | Música
                    if draw_compact_audio_cell(
                        ui,
                        "General",
                        "vox_simple_audio_master",
                        &mut settings.audio.master_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        settings_changed = true;
                    }
                    if draw_compact_audio_cell(
                        ui,
                        "Música",
                        "vox_simple_audio_music",
                        &mut settings.audio.music_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        settings_changed = true;
                    }
                    ui.end_row();

                    // Fila 2: Efectos | Ambiente
                    if draw_compact_audio_cell(
                        ui,
                        "Efectos",
                        "vox_simple_audio_sfx",
                        &mut settings.audio.sfx_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        settings_changed = true;
                    }
                    if draw_compact_audio_cell(
                        ui,
                        "Ambiente",
                        "vox_simple_audio_ambient",
                        &mut settings.audio.ambient_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        settings_changed = true;
                    }
                    ui.end_row();
                });
        });
    });

    ui.add_space(5.0);

    // 4. ÚNICO desplegable limpio: Ajustes avanzados (Gráficos, Shaders F5, Sensibilidad, FOV, Diagnóstico)
    let diag_hint = format!("{:.0} FPS", telemetry.fps);
    vox_collapsible_header(
        ui,
        &mut hud.advanced_settings_open,
        "Ajustes avanzados",
        Some(&diag_hint),
    );

    if hud.advanced_settings_open {
        ui.add_space(6.0);

        // Gráficos granulares (MSAA, Distancia, Sombras DDA, Probe RTGI, God-Rays, Nitidez, Agua, VSync, F5)
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Motor Gráfico Avanzado");
            ui.add_space(4.0);

            // Todos los presets incluidos Medio / Extremo
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                for preset in GraphicsPreset::ALL {
                    let active = settings.graphics.preset == preset;
                    if vox_chip_button(ui, preset_friendly_label(preset), active).clicked() {
                        apply_preset_preserving_camera(&mut settings.graphics, preset);
                        settings_changed = true;
                    }
                }
            });

            ui.add_space(6.0);
            if draw_advanced_perf_grid(ui, &mut settings.graphics) {
                settings_changed = true;
            }
            ui.add_space(4.0);
            if draw_advanced_lighting_grid(ui, &mut settings.graphics, false) {
                settings_changed = true;
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if vox_wood_button(ui, "Recargar Shaders (F5)", false).clicked() {
                    actions.push(UiAction::ReloadShaders);
                }
                ui.label(
                    egui::RichText::new("Recompila WGSL en caliente sin reiniciar")
                        .size(11.0)
                        .color(VoxPalette::TEXT_MUTED),
                );
            });
        });

        ui.add_space(6.0);

        // Controles, Cámara y Audio Ambiental
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Controles, Cámara y HUD");
            ui.add_space(4.0);
            egui::Grid::new("vox_adv_controls_grid")
                .num_columns(2)
                .min_col_width(140.0)
                .spacing(Vec2::new(16.0, 5.0))
                .show(ui, |ui| {
                    ui.label("FOV");
                    if vox_nature_slider(
                        ui,
                        "vox_adv_fov",
                        &mut settings.graphics.fov_deg,
                        60.0..=110.0,
                        Some(1.0),
                        |v| format!("{v:.0}°"),
                    )
                    .changed()
                    {
                        settings_changed = true;
                    }
                    ui.end_row();

                    ui.label("Sensibilidad");
                    if vox_nature_slider(
                        ui,
                        "vox_adv_sens",
                        &mut settings.gameplay.mouse_sensitivity,
                        0.1..=5.0,
                        Some(0.05),
                        |v| format!("{v:.2}x"),
                    )
                    .changed()
                    {
                        settings_changed = true;
                    }
                    ui.end_row();

                    ui.label("Modo Cámara");
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let is_fps = hud.camera_mode == CameraMode::FirstPerson;
                        if vox_wood_button_sized(ui, "FPS", is_fps, Vec2::new(108.0, 28.0))
                            .clicked()
                            && !is_fps
                        {
                            actions.push(UiAction::ToggleCameraMode);
                        }
                        if vox_wood_button_sized(
                            ui,
                            "Isométrico",
                            !is_fps,
                            Vec2::new(120.0, 28.0),
                        )
                        .clicked()
                            && is_fps
                        {
                            actions.push(UiAction::ToggleCameraMode);
                        }
                    });
                    ui.end_row();

                    ui.label("Movimiento");
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let walking = telemetry.walk_mode;
                        if vox_wood_button_sized(ui, "Caminar", walking, Vec2::new(108.0, 28.0))
                            .clicked()
                            && !walking
                        {
                            actions.push(UiAction::ToggleWalkMode);
                        }
                        if vox_wood_button_sized(ui, "Volar", !walking, Vec2::new(120.0, 28.0))
                            .clicked()
                            && walking
                        {
                            actions.push(UiAction::ToggleWalkMode);
                        }
                    });
                    ui.end_row();
                });

            ui.add_space(5.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(12.0, 6.0);
                if vox_nature_checkbox(ui, &mut settings.gameplay.invert_y, "Invertir Eje Y")
                    .changed()
                {
                    settings_changed = true;
                }
                if vox_nature_checkbox(
                    ui,
                    &mut settings.gameplay.show_debug_hud,
                    "HUD Diagnóstico (F3)",
                )
                .changed()
                {
                    settings_changed = true;
                }
                if vox_nature_checkbox(
                    ui,
                    &mut settings.gameplay.start_in_walk_mode,
                    "Iniciar caminando",
                )
                .changed()
                {
                    settings_changed = true;
                }
            });

            ui.add_space(7.0);
            draw_controls_reference_strip(ui);
        });

        ui.add_space(6.0);

        // Diagnóstico en vivo y gráfica de FPS / Frametime + Perfilado por Etapas
        draw_diagnostics_section(ui, hud, telemetry);
    }

    settings_changed
}

fn draw_compact_audio_cell(
    ui: &mut egui::Ui,
    label: &str,
    id_salt: &str,
    value: &mut f32,
    label_w: f32,
    track_w: f32,
    pill_w: f32,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add_sized(
            Vec2::new(label_w, 22.0),
            egui::Label::new(
                egui::RichText::new(label)
                    .size(12.5)
                    .color(VoxPalette::TEXT_PRIMARY),
            ),
        );
        let mut pct = (*value * 100.0).clamp(0.0, 100.0);
        if vox_nature_slider_sized(
            ui,
            id_salt,
            &mut pct,
            0.0..=100.0,
            Some(1.0),
            track_w,
            pill_w,
            |v| format!("{v:.0}%"),
        )
        .changed()
        {
            *value = (pct / 100.0).clamp(0.0, 1.0);
            changed = true;
        }
    });
    changed
}

fn biome_category_es(category: &str) -> &'static str {
    match category {
        "Forest" => "Bosque",
        "Highland" => "Altiplano",
        "Arid" => "Árido",
        "Coastal" => "Costa",
        "Frozen" => "Helado",
        "Volcanic" => "Volcánico",
        "Mystic" => "Místico",
        "Monumental" => "Monumental",
        "Subterranean" => "Subterráneo",
        _ => "Bioma",
    }
}

/// Paso 2B: Explorador visual limpio de las 3 Dimensiones y los 24 Biomas con viaje en 1 clic.
fn draw_biomes_explorer_view(
    ctx: &egui::Context,
    hud: &mut HudState,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    let inner_w = (screen.width() - 88.0).clamp(560.0, 780.0);
    let modal_h = (screen.height() - 72.0).clamp(500.0, 720.0);

    egui::Area::new(egui::Id::new("vox_pause_biomes_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            draw_grass_crowned_panel(ui, |ui| {
                ui.set_width(inner_w);
                ui.set_height(modal_h);

                // Cabecera con Volver + Título + Ubicación actual
                ui.horizontal(|ui| {
                    if vox_back_button(ui, "Volver").clicked() {
                        hud.pause_view = PauseView::Menu;
                    }
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("Explorar Mundos y Biomas")
                            .size(19.0)
                            .strong()
                            .color(VoxPalette::TEXT_PRIMARY),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        egui::Frame::new()
                            .fill(VoxPalette::BG_INPUT)
                            .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(egui::Margin::symmetric(8, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    let (ic, _) =
                                        ui.allocate_exact_size(Vec2::splat(18.0), Sense::hover());
                                    let (badge_voxel, badge_text) =
                                        if hud.active_dimension == DimensionId::Overworld {
                                            (
                                                biome_signature_voxel(telemetry.current_biome),
                                                telemetry.current_biome.display_name(),
                                            )
                                        } else {
                                            (
                                                dimension_signature_voxel(hud.active_dimension),
                                                hud.active_dimension.display_name(),
                                            )
                                        };
                                    paint_voxel_icon(ctx, ui.painter(), ic, badge_voxel);
                                    ui.label(
                                        egui::RichText::new(badge_text)
                                            .size(11.5)
                                            .strong()
                                            .color(VoxPalette::TEXT_SECONDARY),
                                    );
                                });
                            });
                    });
                });

                ui.add_space(7.0);
                draw_carved_divider(ui);
                ui.add_space(7.0);

                // Fila superior prominente: 3 Tarjetas de Viaje Dimensional (Overworld / Aetherium / Umbra)
                draw_dimension_travel_row(ctx, ui, hud, actions);

                ui.add_space(8.0);
                draw_carved_divider(ui);
                ui.add_space(7.0);

                // Búsqueda rápida + filtros de categoría en chips ligeros
                let query = hud.biome_search.trim().to_ascii_lowercase();
                let filtered: Vec<BiomeId> = BiomeId::ALL
                    .into_iter()
                    .filter(|biome| {
                        if !hud.biome_category_filter.is_empty()
                            && biome.category() != hud.biome_category_filter
                        {
                            return false;
                        }
                        if query.is_empty() {
                            return true;
                        }
                        biome.display_name().to_ascii_lowercase().contains(&query)
                            || biome.category().to_ascii_lowercase().contains(&query)
                            || biome_category_es(biome.category())
                                .to_ascii_lowercase()
                                .contains(&query)
                            || biome.description().to_ascii_lowercase().contains(&query)
                    })
                    .collect();

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.add(
                        egui::TextEdit::singleline(&mut hud.biome_search)
                            .desired_width(240.0)
                            .hint_text("Buscar bioma..."),
                    );
                    if !hud.biome_search.is_empty() && vox_chip_button(ui, "×", false).clicked() {
                        hud.biome_search.clear();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} / {} biomas",
                                filtered.len(),
                                BiomeId::COUNT
                            ))
                            .size(12.0)
                            .color(VoxPalette::TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(6.0);

                let categories: [(&str, &str); 10] = [
                    ("Todos", ""),
                    ("Bosque", "Forest"),
                    ("Pradera", "Highland"),
                    ("Árido", "Arid"),
                    ("Costa", "Coastal"),
                    ("Helado", "Frozen"),
                    ("Volcánico", "Volcanic"),
                    ("Místico", "Mystic"),
                    ("Monumental", "Monumental"),
                    ("Subterráneo", "Subterranean"),
                ];
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                    for (label, key) in categories {
                        let selected = hud.biome_category_filter == key;
                        if vox_chip_button(ui, label, selected).clicked() {
                            hud.biome_category_filter = key.to_string();
                        }
                    }
                });

                ui.add_space(8.0);

                // Rejilla visual de 2 columnas con iconos 3D, margen limpio y botón "Viajar" en 1 clic
                let scroll_h = (ui.available_height() - 56.0).max(160.0);
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(24, 19, 14, 150))
                    .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("vox_biomes_explorer_scroll")
                            .max_height((scroll_h - 14.0).max(144.0))
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.add_space(4.0);
                                if filtered.is_empty() {
                                    ui.add_space(36.0);
                                    ui.vertical_centered(|ui| {
                                        ui.label(
                                            egui::RichText::new(
                                                "Ningún bioma coincide con la búsqueda.",
                                            )
                                            .color(VoxPalette::TEXT_SECONDARY),
                                        );
                                    });
                                    return;
                                }

                                let avail_w = (ui.available_width() - 14.0).max(320.0);
                                let col_w = ((avail_w - 10.0) * 0.5).floor().max(220.0);
                                let inner_card_w = (col_w - 22.0).max(176.0);

                                egui::Grid::new("vox_biomes_24_grid")
                                    .num_columns(2)
                                    .min_col_width(col_w)
                                    .max_col_width(col_w)
                                    .spacing(Vec2::new(10.0, 9.0))
                                    .show(ui, |ui| {
                                        for (idx, biome) in filtered.iter().copied().enumerate() {
                                            let is_current = biome == telemetry.current_biome;
                                            let cat_col = biome_category_color(biome.category());
                                            let sig_voxel = biome_signature_voxel(biome);

                                            let card_bg_slot = ui.painter().add(Shape::Noop);
                                            let card_resp = egui::Frame::new()
                                                .fill(Color32::TRANSPARENT)
                                                .stroke(Stroke::NONE)
                                                .inner_margin(egui::Margin {
                                                    left: 12,
                                                    right: 10,
                                                    top: 9,
                                                    bottom: 9,
                                                })
                                                .show(ui, |ui| {
                                                    ui.vertical(|ui| {
                                                        ui.set_width(inner_card_w);
                                                        ui.set_max_width(inner_card_w);

                                                        ui.horizontal(|ui| {
                                                            let (ic_rect, _) = ui
                                                                .allocate_exact_size(
                                                                    Vec2::splat(36.0),
                                                                    Sense::hover(),
                                                                );
                                                            draw_pixel_bevel_box(
                                                                ui.painter(),
                                                                ic_rect,
                                                                VoxPalette::BG_DEEP,
                                                                VoxPalette::BEVEL_DARK,
                                                                VoxPalette::BORDER_SUBTLE,
                                                                VoxPalette::OUTLINE_DARK,
                                                                1.0,
                                                            );
                                                            paint_voxel_icon(
                                                                ctx,
                                                                ui.painter(),
                                                                ic_rect.shrink(3.0),
                                                                sig_voxel,
                                                            );

                                                            let title_w =
                                                                (inner_card_w - 46.0).max(120.0);
                                                            ui.vertical(|ui| {
                                                                ui.set_max_width(title_w);
                                                                ui.spacing_mut().item_spacing.y =
                                                                    2.0;
                                                                ui.add(
                                                                    egui::Label::new(
                                                                        egui::RichText::new(
                                                                            biome.display_name(),
                                                                        )
                                                                        .size(13.0)
                                                                        .strong()
                                                                        .color(
                                                                            VoxPalette::TEXT_PRIMARY,
                                                                        ),
                                                                    )
                                                                    .wrap(),
                                                                );
                                                                ui.label(
                                                                    egui::RichText::new(
                                                                        biome_category_es(
                                                                            biome.category(),
                                                                        ),
                                                                    )
                                                                    .size(10.5)
                                                                    .strong()
                                                                    .color(cat_col),
                                                                );
                                                            });
                                                        });

                                                        ui.add_space(5.0);
                                                        ui.add(
                                                            egui::Label::new(
                                                                egui::RichText::new(
                                                                    biome.description(),
                                                                )
                                                                .size(11.3)
                                                                .color(VoxPalette::TEXT_SECONDARY),
                                                            )
                                                            .wrap(),
                                                        );
                                                        ui.add_space(6.0);

                                                        ui.horizontal(|ui| {
                                                            ui.set_width(inner_card_w);
                                                            if is_current {
                                                                pill_badge(
                                                                    ui,
                                                                    "Aquí estás",
                                                                    VoxPalette::GRASS_HIGHLIGHT,
                                                                    VoxPalette::MOSS_DARK_BG,
                                                                );
                                                            }
                                                            ui.with_layout(
                                                                egui::Layout::right_to_left(
                                                                    egui::Align::Center,
                                                                ),
                                                                |ui| {
                                                                    if vox_grass_button(
                                                                        ui, "Viajar", false,
                                                                    )
                                                                    .clicked()
                                                                    {
                                                                        actions.push(
                                                                            UiAction::TeleportToBiome(
                                                                                biome,
                                                                            ),
                                                                        );
                                                                        hud.close_pause();
                                                                    }
                                                                },
                                                            );
                                                        });
                                                    });
                                                });

                                            let r = card_resp.response.rect;
                                            let mut shapes = crate::widgets::pixel_bevel_box_shapes(
                                                r,
                                                if is_current {
                                                    Color32::from_rgb(41, 56, 34)
                                                } else {
                                                    VoxPalette::BG_INPUT
                                                },
                                                if is_current {
                                                    VoxPalette::GRASS_BRIGHT
                                                } else {
                                                    Color32::from_rgb(76, 62, 48)
                                                },
                                                VoxPalette::BEVEL_DARK,
                                                if is_current {
                                                    VoxPalette::GOLD_SUN
                                                } else {
                                                    VoxPalette::OUTLINE_DARK
                                                },
                                                1.5,
                                            );
                                            shapes.push(Shape::rect_filled(
                                                Rect::from_min_size(
                                                    Pos2::new(r.min.x + 2.0, r.min.y + 3.0),
                                                    Vec2::new(3.5, (r.height() - 6.0).max(0.0)),
                                                ),
                                                CornerRadius::same(1),
                                                cat_col,
                                            ));
                                            ui.painter().set(card_bg_slot, Shape::Vec(shapes));

                                            if idx % 2 == 1 {
                                                ui.end_row();
                                            }
                                        }
                                    });
                                ui.add_space(10.0);
                            });
                    });

                ui.add_space(6.0);
                draw_carved_divider(ui);
                ui.add_space(6.0);

                // Barra discreta de semilla al pie
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        egui::RichText::new("Semilla:")
                            .size(12.0)
                            .color(VoxPalette::TEXT_SECONDARY),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut hud.pending_seed_text)
                            .desired_width(135.0)
                            .hint_text("2026"),
                    );
                    if vox_chip_button(ui, "Aleatoria", false).clicked() {
                        let next_seed = generate_pseudo_random_seed(telemetry.world_seed);
                        hud.pending_seed_text = next_seed.to_string();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if vox_wood_button(ui, "Regenerar Mundo", false).clicked() {
                            let seed =
                                parse_seed_or_hash(&hud.pending_seed_text, telemetry.world_seed);
                            hud.pending_seed_text = seed.to_string();
                            hud.close_pause();
                            actions.push(UiAction::RegenerateSeed(seed));
                        }
                    });
                });
            });
        });
}

fn draw_dimension_travel_row(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    hud: &mut HudState,
    actions: &mut Vec<UiAction>,
) {
    vox_section_header(ui, "Dimensiones");
    ui.add_space(4.0);

    let gap = 10.0;
    let avail_w = ui.available_width().max(320.0);
    let card_w = ((avail_w - gap * 2.0) / 3.0).max(100.0);
    let card_h = 66.0;

    let mut chosen_dim: Option<DimensionId> = None;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for dim in DimensionId::ALL {
            let is_active = hud.active_dimension == dim;
            let accent = dimension_accent_color(dim);
            let (rect, mut resp) =
                ui.allocate_exact_size(Vec2::new(card_w, card_h), Sense::click());
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            if resp.clicked() {
                chosen_dim = Some(dim);
            }

            let hovered = resp.hovered();
            let p = ui.painter();

            let (fill, hi, lo, outer) = if is_active {
                (
                    Color32::from_rgb(44, 54, 38),
                    accent,
                    VoxPalette::BEVEL_DARK,
                    VoxPalette::GOLD_SUN,
                )
            } else if hovered {
                (
                    VoxPalette::BG_CARD_HOVER,
                    VoxPalette::OAK_HIGHLIGHT,
                    VoxPalette::BEVEL_DARK,
                    accent,
                )
            } else {
                (
                    VoxPalette::BG_INPUT,
                    Color32::from_rgb(80, 65, 49),
                    VoxPalette::BEVEL_DARK,
                    VoxPalette::OUTLINE_DARK,
                )
            };
            draw_pixel_bevel_box(p, rect, fill, hi, lo, outer, 1.5);

            // Remate superior de color dimensional
            p.rect_filled(
                Rect::from_min_size(
                    Pos2::new(rect.min.x + 2.5, rect.min.y + 1.5),
                    Vec2::new((rect.width() - 5.0).max(0.0), 3.0),
                ),
                CornerRadius::same(1),
                if is_active || hovered {
                    accent
                } else {
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 120)
                },
            );

            // Icono 3D en hueco tallado
            let icon_well = Rect::from_min_size(
                Pos2::new(rect.min.x + 10.0, rect.center().y - 18.0),
                Vec2::splat(38.0),
            );
            draw_pixel_bevel_box(
                p,
                icon_well,
                VoxPalette::BG_DEEP,
                VoxPalette::BEVEL_DARK,
                VoxPalette::BORDER_SUBTLE,
                VoxPalette::OUTLINE_DARK,
                1.0,
            );
            paint_voxel_icon(ctx, p, icon_well.shrink(3.5), dimension_signature_voxel(dim));

            let tx = icon_well.max.x + 9.0;
            p.text(
                Pos2::new(tx, rect.min.y + 16.0),
                Align2::LEFT_TOP,
                dim.display_name(),
                FontId::proportional(13.5),
                if is_active {
                    VoxPalette::GOLD_BRIGHT
                } else {
                    VoxPalette::TEXT_PRIMARY
                },
            );
            p.text(
                Pos2::new(tx, rect.min.y + 34.0),
                Align2::LEFT_TOP,
                dimension_subtitle_es(dim),
                FontId::proportional(10.5),
                VoxPalette::TEXT_SECONDARY,
            );

            // Insignia "Activo" o píldora legible "Viajar" en la esquina superior derecha
            let tag_text = if is_active { "Activo" } else { "Viajar" };
            let tag_font = FontId::proportional(10.5);
            let tag_w = p
                .layout_no_wrap(tag_text.to_string(), tag_font.clone(), Color32::WHITE)
                .size()
                .x
                + 12.0;
            let tag_rect = Rect::from_min_size(
                Pos2::new(rect.max.x - 8.0 - tag_w, rect.min.y + 11.0),
                Vec2::new(tag_w, 17.0),
            );
            let (tag_bg, tag_border, tag_col) = if is_active {
                (
                    VoxPalette::MOSS_DARK_BG,
                    VoxPalette::GRASS_BRIGHT,
                    Color32::from_rgb(188, 246, 148),
                )
            } else if hovered {
                (
                    VoxPalette::ACCENT_AMBER_BG,
                    VoxPalette::GOLD_SUN,
                    VoxPalette::GOLD_BRIGHT,
                )
            } else {
                (
                    Color32::from_rgb(52, 42, 32),
                    VoxPalette::BORDER_BRIGHT,
                    Color32::from_rgb(228, 214, 188),
                )
            };
            p.rect_filled(tag_rect, CornerRadius::same(3), tag_bg);
            p.rect_stroke(
                tag_rect,
                CornerRadius::same(3),
                Stroke::new(0.9_f32, tag_border),
                egui::StrokeKind::Inside,
            );
            p.text(
                tag_rect.center(),
                Align2::CENTER_CENTER,
                tag_text,
                tag_font,
                tag_col,
            );
        }
    });

    if let Some(dim) = chosen_dim {
        actions.push(UiAction::SwitchDimension(dim));
        hud.close_pause();
    }
}

fn draw_carved_divider(ui: &mut egui::Ui) {
    let w = ui.available_width().max(40.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 2.5), Sense::hover());
    ui.painter().rect_filled(
        Rect::from_min_size(rect.min, Vec2::new(w, 1.2)),
        CornerRadius::ZERO,
        VoxPalette::BEVEL_DARK,
    );
    ui.painter().rect_filled(
        Rect::from_min_size(Pos2::new(rect.min.x, rect.min.y + 1.2), Vec2::new(w, 1.0)),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(116, 94, 70, 95),
    );
}

fn draw_diagnostics_section(ui: &mut egui::Ui, hud: &HudState, telemetry: &UiTelemetry) {
    draw_carved_stone_card(ui, |ui| {
        ui.horizontal(|ui| {
            vox_section_header(ui, "Diagnóstico y Gráfica de FPS");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{:.1} FPS  ·  {:.2} ms",
                        telemetry.fps, telemetry.frame_time_ms
                    ))
                    .monospace()
                    .size(12.0)
                    .strong()
                    .color(VoxPalette::GOLD_BRIGHT),
                );
            });
        });

        ui.add_space(4.0);
        draw_frametime_sparkline(ui, &telemetry.frame_history, telemetry.frame_time_ms);
        ui.add_space(6.0);

        ui.columns(2, |cols| {
            metric_row(&mut cols[0], "GPU", &truncate_text(&telemetry.gpu_name, 22));
            metric_row(&mut cols[0], "Backend", &telemetry.gpu_backend);
            metric_row(
                &mut cols[0],
                "Chunks",
                &format!("{} / {}", telemetry.visible_chunks, telemetry.loaded_chunks),
            );
            metric_row(
                &mut cols[0],
                "Quads",
                &format_grouped_u64(telemetry.drawn_quads),
            );
            metric_row(&mut cols[0], "Dimensión", hud.active_dimension.display_name());

            let [x, y, z] = telemetry.player_pos;
            metric_row(&mut cols[1], "Posición", &format!("{x:.0}, {y:.0}, {z:.0}"));
            metric_row(&mut cols[1], "Velocidad", &format!("{:.1} m/s", telemetry.speed_mps));
            metric_row(
                &mut cols[1],
                "Probes RTGI",
                &telemetry.probes_updated.to_string(),
            );
            metric_row(
                &mut cols[1],
                "Clima / Mobs",
                &format!(
                    "{} · {}",
                    weather_short_label(hud.active_weather.kind),
                    hud.active_mobs
                ),
            );
            metric_row(
                &mut cols[1],
                "Cueva",
                &format!("{:.0}%", telemetry.cave_enclosure.clamp(0.0, 1.0) * 100.0),
            );
        });

        ui.add_space(6.0);
        crate::hud::draw_stage_timing_bars(ui, &hud.stage_timings);
    });
}

fn draw_frametime_sparkline(ui: &mut egui::Ui, history: &[f32], current_ms: f32) {
    let desired = Vec2::new(ui.available_width().max(240.0), 96.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter();

    draw_pixel_bevel_box(
        painter,
        rect,
        VoxPalette::BG_INPUT,
        VoxPalette::BEVEL_DARK,
        Color32::from_rgb(76, 62, 48),
        VoxPalette::OUTLINE_DARK,
        1.5,
    );

    let plot = rect.shrink2(Vec2::new(8.0, 9.0));
    let max_ms = history
        .iter()
        .copied()
        .fold(25.0f32, f32::max)
        .clamp(20.0, 60.0);

    for (ms_ref, label, color) in [
        (16.67f32, "60 FPS", Color32::from_rgba_unmultiplied(240, 192, 82, 105)),
        (8.33f32, "120 FPS", Color32::from_rgba_unmultiplied(112, 206, 84, 110)),
    ] {
        let t = (ms_ref / max_ms).clamp(0.0, 1.0);
        let y = plot.max.y - t * plot.height();
        painter.line_segment(
            [Pos2::new(plot.min.x, y), Pos2::new(plot.max.x, y)],
            Stroke::new(1.0_f32, color),
        );
        painter.text(
            Pos2::new(plot.max.x - 4.0, y - 2.0),
            Align2::RIGHT_BOTTOM,
            label,
            FontId::monospace(9.5),
            color,
        );
    }

    let samples: Vec<f32> = if history.is_empty() {
        vec![current_ms.max(0.1); 2]
    } else if history.len() == 1 {
        vec![history[0], history[0]]
    } else {
        history.to_vec()
    };

    let n = samples.len();
    let mut points = Vec::with_capacity(n);
    for (i, &ms) in samples.iter().enumerate() {
        let x = plot.min.x + (i as f32 / (n - 1) as f32) * plot.width();
        let norm = (ms.max(0.0) / max_ms).clamp(0.0, 1.0);
        let y = plot.max.y - norm * plot.height();
        points.push(Pos2::new(x, y));
    }

    for window in points.windows(2) {
        let a = window[0];
        let b = window[1];
        let mid_ms = (1.0 - ((a.y - plot.min.y) / plot.height().max(1.0))) * max_ms;
        let seg_color = if mid_ms <= 10.0 {
            VoxPalette::GRASS_HIGHLIGHT
        } else if mid_ms <= 17.5 {
            VoxPalette::GOLD_SUN
        } else {
            VoxPalette::DANGER
        };
        let fill_rect = Rect::from_min_max(
            Pos2::new(a.x, a.y.min(b.y)),
            Pos2::new(b.x.max(a.x + 1.0), plot.max.y),
        );
        painter.rect_filled(
            fill_rect,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(seg_color.r(), seg_color.g(), seg_color.b(), 34),
        );
        painter.line_segment([a, b], Stroke::new(2.0_f32, seg_color));
    }

    let mut sorted = samples.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min_ms = sorted.first().copied().unwrap_or(0.0);
    let avg_ms = samples.iter().sum::<f32>() / samples.len() as f32;
    let p99_idx = ((sorted.len() as f32 * 0.99).floor() as usize).min(sorted.len() - 1);
    let p99_ms = sorted[p99_idx];

    painter.text(
        Pos2::new(plot.min.x + 4.0, plot.min.y + 2.0),
        Align2::LEFT_TOP,
        format!("Min {min_ms:.2}ms  ·  Avg {avg_ms:.2}ms  ·  P99 {p99_ms:.2}ms"),
        FontId::monospace(10.0),
        VoxPalette::TEXT_SECONDARY,
    );
}

fn metric_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(label)
                .size(11.5)
                .color(VoxPalette::TEXT_SECONDARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value)
                    .monospace()
                    .size(11.5)
                    .color(VoxPalette::TEXT_PRIMARY),
            );
        });
    });
}

fn format_time_of_day(hours: f32) -> String {
    let wrapped = hours.rem_euclid(24.0);
    let whole_h = wrapped.floor() as u32;
    let mins = ((wrapped - whole_h as f32) * 60.0).round() as u32 % 60;
    format!("{whole_h:02}:{mins:02}")
}

fn format_grouped_u64(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn truncate_text(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

/// Convierte un texto de semilla en `u64` (acepta enteros directos o texto arbitrario vía FNV-1a).
pub fn parse_seed_or_hash(raw: &str, fallback: u64) -> u64 {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return fallback;
    }
    if let Ok(num) = trimmed.parse::<u64>() {
        return num;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in trimmed.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn generate_pseudo_random_seed(prev: u64) -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let mut x = prev ^ nanos ^ 0xa076_1d64_78bd_642f;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x % 999_999_999).max(1)
}
