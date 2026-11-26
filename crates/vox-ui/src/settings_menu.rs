//! Ventana modal artesanal de Pausa y Ajustes (`ESC`) coronada con pasto pixel-art y
//! flores silvestres + editor gráfico compartido 1:1 con `apps/vox-launcher`.

use egui::{Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use serde::{Deserialize, Serialize};
use vox_core::{BiomeId, GameSettings, GraphicsPreset, GraphicsSettings, WaterQuality};
use vox_render::CameraMode;

use crate::pixel_art::{grass_crest_texture, paint_voxel_icon};
use crate::theme::{
    VoxPalette, biome_category_color, biome_signature_voxel, draw_modal_backdrop, pill_badge,
};
use crate::widgets::{
    draw_carved_stone_card, draw_grass_crowned_panel, draw_oak_timber_panel, draw_pixel_bevel_box,
    vox_grass_button, vox_nature_checkbox, vox_nature_slider, vox_nature_slider_u32,
    vox_section_header, vox_terracotta_button, vox_wood_button,
};
use crate::{HudState, UiAction, UiTelemetry};

/// Pestañas del menú de Pausa y Ajustes (`ESC`).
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
        GraphicsPreset::Low => "Bajo (Portátil / Máx. FPS)",
        GraphicsPreset::Medium => "Medio (Equilibrado)",
        GraphicsPreset::High => "Alto (RTGI)",
        GraphicsPreset::Ultra => "Ultra",
        GraphicsPreset::Extreme => "Extremo",
    }
}

/// Editor compartido de `GraphicsSettings` usado tanto en el menú in-game `ESC`
/// como en la pestaña "Gráficos" del Launcher nativo.
/// Devuelve `true` si el usuario modificó cualquier parámetro.
pub fn draw_graphics_settings_editor(ui: &mut egui::Ui, graphics: &mut GraphicsSettings) -> bool {
    let mut changed = false;

    // 1. Perfil Gráfico Rápido
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Perfil Gráfico Rápido");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for preset in GraphicsPreset::ALL {
                let selected = graphics.preset == preset;
                if vox_wood_button(ui, preset_friendly_label(preset), selected).clicked() {
                    let prev_time = graphics.time_of_day;
                    let prev_auto = graphics.auto_day_cycle;
                    let prev_fov = graphics.fov_deg;
                    *graphics = GraphicsSettings::from_preset(preset);
                    graphics.time_of_day = prev_time;
                    graphics.auto_day_cycle = prev_auto;
                    graphics.fov_deg = prev_fov;
                    changed = true;
                }
            }
        });
        ui.label(
            egui::RichText::new(
                "Tip: desactivar RTGI, Sombras DDA, Bloom (0.00) o MSAA omite esos pases de GPU por completo para máximo rendimiento en cualquier PC.",
            )
            .size(11.5)
            .color(VoxPalette::TEXT_MUTED),
        );
    });

    ui.add_space(2.0);

    // 2. Calidad y Rendimiento
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Calidad y Rendimiento");

        egui::Grid::new("vox_gfx_perf_grid")
            .num_columns(2)
            .min_col_width(215.0)
            .spacing(Vec2::new(18.0, 5.0))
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
                        if vox_wood_button(ui, label, graphics.msaa_samples == samples).clicked() {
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
                            WaterQuality::Low => "Baja (Rápida)",
                            WaterQuality::Medium => "Media",
                            WaterQuality::High => "Alta",
                        };
                        if vox_wood_button(ui, q_label, graphics.water_quality == quality).clicked()
                        {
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
    });

    ui.add_space(2.0);

    // 3. Iluminación Ray-Traced, Atmósfera y Ciclo Solar
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Iluminación, Sombras y Ciclo Solar");

        egui::Grid::new("vox_gfx_rt_grid")
            .num_columns(2)
            .min_col_width(215.0)
            .spacing(Vec2::new(18.0, 5.0))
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
                    if vox_nature_checkbox(ui, &mut graphics.probe_gi_enabled, "Activar").changed()
                    {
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

                ui.label("Sombras de Nubes");
                if vox_nature_checkbox(
                    ui,
                    &mut graphics.cloud_shadows,
                    "Proyectar sombras de nubes en el terreno",
                )
                .changed()
                {
                    changed = true;
                }
                ui.end_row();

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
            });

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
                if vox_wood_button(ui, label, is_near).clicked() {
                    graphics.time_of_day = hour;
                    changed = true;
                }
            }
            ui.add_space(8.0);
            if vox_nature_checkbox(ui, &mut graphics.auto_day_cycle, "Ciclo automático").changed() {
                changed = true;
            }
        });
    });

    if changed {
        *graphics = graphics.clone().sanitized();
    }
    changed
}

/// Dibuja la ventana modal principal de Pausa y Ajustes (`ESC`).
pub fn draw_settings_modal(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &mut GameSettings,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    draw_modal_backdrop(ctx, "vox_pause_backdrop");

    let screen = ctx.screen_rect();
    let modal_w = (screen.width() - 64.0).clamp(560.0, 900.0);
    let modal_h = (screen.height() - 56.0).clamp(500.0, 764.0);

    egui::Area::new(egui::Id::new("vox_pause_settings_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            draw_grass_crowned_panel(ui, |ui| {
                ui.set_width(modal_w);
                ui.set_height(modal_h);

                // Cabecera con emblema 3D del bloque de pasto y título cálido
                ui.horizontal(|ui| {
                    let (emblem_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(42.0), Sense::hover());
                    draw_pixel_bevel_box(
                        ui.painter(),
                        emblem_rect,
                        VoxPalette::BG_INPUT,
                        VoxPalette::BEVEL_DARK,
                        VoxPalette::BEVEL_LIGHT,
                        VoxPalette::OUTLINE_DARK,
                        1.5,
                    );
                    let crest = grass_crest_texture(ctx);
                    ui.painter().image(
                        crest,
                        emblem_rect.shrink(2.0),
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );

                    ui.add_space(6.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            egui::RichText::new("VOX — Pausa y Ajustes")
                                .size(20.0)
                                .strong()
                                .color(VoxPalette::TEXT_PRIMARY),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "Mundo: {}  ·  Semilla {}",
                                telemetry.world_name, telemetry.world_seed
                            ))
                            .size(12.0)
                            .color(VoxPalette::TEXT_MUTED),
                        );
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Insignia del bioma actual con su icono 3D real
                        egui::Frame::new()
                            .fill(VoxPalette::BG_INPUT)
                            .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(8, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    let (ic, _) =
                                        ui.allocate_exact_size(Vec2::splat(18.0), Sense::hover());
                                    paint_voxel_icon(
                                        ctx,
                                        ui.painter(),
                                        ic,
                                        biome_signature_voxel(telemetry.current_biome),
                                    );
                                    ui.label(
                                        egui::RichText::new(telemetry.current_biome.display_name())
                                            .size(12.0)
                                            .strong()
                                            .color(VoxPalette::TEXT_SECONDARY),
                                    );
                                });
                            });
                    });
                });

                ui.add_space(4.0);

                // Pestañas táctiles de madera tallada con remate de musgo verde en la activa
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 5.0);
                    for tab in SettingsTab::ALL {
                        let active = hud.settings_tab == tab;
                        if vox_wood_button(ui, tab.label(), active).clicked() {
                            hud.settings_tab = tab;
                        }
                    }
                });

                ui.add_space(4.0);
                draw_carved_divider(ui);
                ui.add_space(4.0);

                // Cuerpo desplazable con altura calculada exactamente respecto al dock inferior (cero recortes)
                let bottom_dock_reserve = 68.0;
                let scroll_h = (ui.available_height() - bottom_dock_reserve).max(180.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_settings_content_scroll")
                    .max_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        match hud.settings_tab {
                            SettingsTab::Graphics => {
                                if draw_graphics_settings_editor(ui, &mut settings.graphics) {
                                    actions.push(UiAction::SettingsChanged);
                                }
                            }
                            SettingsTab::Controls => {
                                draw_controls_tab(ui, hud, settings, telemetry, actions);
                            }
                            SettingsTab::WorldBiomes => {
                                draw_world_biomes_tab(ctx, ui, hud, telemetry, actions);
                            }
                            SettingsTab::Diagnostics => {
                                draw_diagnostics_tab(ui, telemetry);
                            }
                        }
                        ui.add_space(6.0);
                    });

                ui.add_space(4.0);

                // Dock inferior de madera tallada (Reanudar en pasto esmeralda, Roble Guardar/Captura, Terracota Salir)
                draw_oak_timber_panel(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;

                        if vox_grass_button(ui, "▶ Reanudar", true).clicked() {
                            hud.pause_open = false;
                            actions.push(UiAction::ResumeGame);
                        }

                        if vox_wood_button(ui, "Guardar", false).clicked() {
                            actions.push(UiAction::SaveWorld);
                        }

                        if vox_wood_button(ui, "Captura (F2)", false).clicked() {
                            actions.push(UiAction::TakeScreenshot);
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if vox_terracotta_button(ui, "Salir").clicked() {
                                actions.push(UiAction::QuitToDesktop);
                            }
                        });
                    });
                });
            });
        });
}

fn draw_carved_divider(ui: &mut egui::Ui) {
    let w = ui.available_width().max(40.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 3.0), Sense::hover());
    ui.painter().rect_filled(
        Rect::from_min_size(rect.min, Vec2::new(w, 1.5)),
        CornerRadius::ZERO,
        VoxPalette::BEVEL_DARK,
    );
    ui.painter().rect_filled(
        Rect::from_min_size(Pos2::new(rect.min.x, rect.min.y + 1.5), Vec2::new(w, 1.0)),
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(110, 92, 70, 120),
    );
}

fn draw_controls_tab(
    ui: &mut egui::Ui,
    hud: &HudState,
    settings: &mut GameSettings,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    let mut changed = false;

    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Cámara y Sensibilidad");

        egui::Grid::new("vox_controls_grid")
            .num_columns(2)
            .min_col_width(215.0)
            .spacing(Vec2::new(18.0, 6.0))
            .show(ui, |ui| {
                ui.label("Campo de Visión (FOV)");
                if vox_nature_slider(
                    ui,
                    "vox_slider_fov",
                    &mut settings.graphics.fov_deg,
                    60.0..=110.0,
                    Some(1.0),
                    |v| format!("{v:.0}°"),
                )
                .changed()
                {
                    changed = true;
                }
                ui.end_row();

                ui.label("Sensibilidad del Ratón");
                if vox_nature_slider(
                    ui,
                    "vox_slider_mouse_sens",
                    &mut settings.gameplay.mouse_sensitivity,
                    0.1..=5.0,
                    Some(0.05),
                    |v| format!("{v:.2}x"),
                )
                .changed()
                {
                    changed = true;
                }
                ui.end_row();

                ui.label("Opciones de Entrada");
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(10.0, 6.0);
                    if vox_nature_checkbox(ui, &mut settings.gameplay.invert_y, "Invertir Eje Y")
                        .changed()
                    {
                        changed = true;
                    }
                    if vox_nature_checkbox(
                        ui,
                        &mut settings.gameplay.show_debug_hud,
                        "HUD Diagnóstico (F3)",
                    )
                    .changed()
                    {
                        changed = true;
                    }
                    if vox_nature_checkbox(
                        ui,
                        &mut settings.gameplay.start_in_walk_mode,
                        "Iniciar con Físicas",
                    )
                    .changed()
                    {
                        changed = true;
                    }
                });
                ui.end_row();

                ui.label("Modo de Cámara");
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let is_fps = hud.camera_mode == CameraMode::FirstPerson;
                    if vox_wood_button(ui, "Primera Persona", is_fps).clicked() && !is_fps {
                        actions.push(UiAction::ToggleCameraMode);
                    }
                    if vox_wood_button(ui, "Isométrico", !is_fps).clicked() && is_fps {
                        actions.push(UiAction::ToggleCameraMode);
                    }
                });
                ui.end_row();

                ui.label("Modo de Movimiento");
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let walk_active = telemetry.walk_mode;
                    if vox_wood_button(ui, "Exploración", walk_active).clicked() && !walk_active {
                        actions.push(UiAction::ToggleWalkMode);
                    }
                    if vox_wood_button(ui, "Vuelo Libre", !walk_active).clicked() && walk_active {
                        actions.push(UiAction::ToggleWalkMode);
                    }
                });
                ui.end_row();
            });
    });

    if changed {
        *settings = settings.clone().sanitized();
        actions.push(UiAction::SettingsChanged);
    }

    ui.add_space(6.0);

    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Atajos de Teclado y Ratón");

        let binds = [
            ("WASD", "Moverse / Volar"),
            ("Space", "Saltar / Ascender / Nadar"),
            ("Shift / Ctrl", "Descender / Sprint"),
            ("F", "Gancho de Agarre"),
            ("Click Izq", "Minar bloque"),
            ("Click Der", "Colocar bloque"),
            ("1 – 9 / Rueda", "Cambiar espacio de hotbar"),
            ("E / Tab", "Abrir Cofre de Bloques"),
            ("I", "Primera Persona / Isométrico"),
            ("V", "Físicas / Vuelo Libre"),
            ("F2", "Guardar captura PNG"),
            ("F3", "Alternar métricas en HUD"),
            ("ESC", "Pausa y Ajustes"),
        ];

        egui::Grid::new("vox_keybind_cheatsheet")
            .num_columns(4)
            .spacing(Vec2::new(14.0, 6.0))
            .show(ui, |ui| {
                for pair in binds.chunks(2) {
                    for (key, desc) in pair {
                        pill_badge(ui, key, VoxPalette::GOLD_BRIGHT, VoxPalette::BG_INPUT);
                        ui.label(
                            egui::RichText::new(*desc)
                                .size(12.5)
                                .color(VoxPalette::TEXT_SECONDARY),
                        );
                    }
                    ui.end_row();
                }
            });
    });
}

fn draw_world_biomes_tab(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    hud: &mut HudState,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    // 1. Semilla y Regeneración
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Mundo Activo y Semilla");

        ui.horizontal_wrapped(|ui| {
            ui.label("Nombre:");
            ui.add(
                egui::TextEdit::singleline(&mut hud.pending_world_name)
                    .desired_width(165.0)
                    .hint_text("vox-world"),
            );
            ui.add_space(6.0);
            ui.label("Semilla:");
            ui.add(
                egui::TextEdit::singleline(&mut hud.pending_seed_text)
                    .desired_width(125.0)
                    .hint_text("2026"),
            );

            if vox_wood_button(ui, "Aleatoria", false).clicked() {
                let next_seed = generate_pseudo_random_seed(telemetry.world_seed);
                hud.pending_seed_text = next_seed.to_string();
            }

            if vox_grass_button(ui, "Regenerar Mundo", false).clicked() {
                let seed = parse_seed_or_hash(&hud.pending_seed_text, telemetry.world_seed);
                hud.pending_seed_text = seed.to_string();
                actions.push(UiAction::RegenerateSeed(seed));
            }
        });
    });

    ui.add_space(6.0);

    // 2. Teletransportador de los 24 Biomas
    draw_carved_stone_card(ui, |ui| {
        ui.horizontal(|ui| {
            vox_section_header(ui, "Viaje Rápido — 24 Biomas");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Actual: {}",
                        telemetry.current_biome.display_name()
                    ))
                    .size(12.0)
                    .strong()
                    .color(VoxPalette::GRASS_HIGHLIGHT),
                );
            });
        });

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut hud.biome_search)
                    .desired_width(240.0)
                    .hint_text("Buscar entre los 24 biomas..."),
            );
            if !hud.biome_search.is_empty() && vox_wood_button(ui, "Limpiar", false).clicked() {
                hud.biome_search.clear();
            }
        });

        ui.add_space(5.0);

        let categories = [
            "Todos",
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
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for cat in categories {
                let selected = if cat == "Todos" {
                    hud.biome_category_filter.is_empty()
                } else {
                    hud.biome_category_filter == cat
                };
                if vox_wood_button(ui, cat, selected).clicked() {
                    hud.biome_category_filter = if cat == "Todos" {
                        String::new()
                    } else {
                        cat.to_string()
                    };
                }
            }
        });

        ui.add_space(6.0);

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
                    || biome.description().to_ascii_lowercase().contains(&query)
            })
            .collect();

        ui.label(
            egui::RichText::new(format!("Mostrando {} / {} biomas", filtered.len(), BiomeId::COUNT))
                .size(11.5)
                .color(VoxPalette::TEXT_MUTED),
        );
        ui.add_space(6.0);

        let avail_w = ui.available_width();
        let col_w = ((avail_w - 10.0) / 2.0).max(240.0);

        egui::Grid::new("vox_biomes_24_grid")
            .num_columns(2)
            .spacing(Vec2::new(10.0, 8.0))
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
                            top: 8,
                            bottom: 8,
                        })
                        .show(ui, |ui| {
                            ui.set_width(col_w - 24.0);
                            ui.horizontal(|ui| {
                                // Icono 3D isométrico del bloque característico del bioma
                                let (ic_rect, _) =
                                    ui.allocate_exact_size(Vec2::splat(34.0), Sense::hover());
                                draw_pixel_bevel_box(
                                    ui.painter(),
                                    ic_rect,
                                    VoxPalette::BG_DEEP,
                                    VoxPalette::BEVEL_DARK,
                                    VoxPalette::BORDER_SUBTLE,
                                    VoxPalette::OUTLINE_DARK,
                                    1.0,
                                );
                                paint_voxel_icon(ctx, ui.painter(), ic_rect.shrink(2.0), sig_voxel);

                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 2.0;
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(biome.display_name())
                                                .size(13.0)
                                                .strong()
                                                .color(VoxPalette::TEXT_PRIMARY),
                                        );
                                    });
                                    pill_badge(
                                        ui,
                                        biome.category(),
                                        cat_col,
                                        Color32::from_rgba_unmultiplied(
                                            cat_col.r(),
                                            cat_col.g(),
                                            cat_col.b(),
                                            34,
                                        ),
                                    );
                                });
                            });

                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new(biome.description())
                                    .size(11.5)
                                    .color(VoxPalette::TEXT_SECONDARY),
                            );
                            ui.add_space(6.0);

                            ui.horizontal(|ui| {
                                if is_current {
                                    pill_badge(
                                        ui,
                                        "AQUÍ ESTÁS",
                                        VoxPalette::GRASS_HIGHLIGHT,
                                        VoxPalette::MOSS_DARK_BG,
                                    );
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if vox_grass_button(ui, "Viajar", false).clicked() {
                                            actions.push(UiAction::TeleportToBiome(biome));
                                            hud.pause_open = false;
                                        }
                                    },
                                );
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
                            Color32::from_rgb(76, 63, 49)
                        },
                        VoxPalette::BEVEL_DARK,
                        if is_current {
                            VoxPalette::GOLD_SUN
                        } else {
                            VoxPalette::OUTLINE_DARK
                        },
                        1.5,
                    );
                    // Franja lateral con la paleta natural del bioma
                    shapes.push(Shape::rect_filled(
                        Rect::from_min_size(
                            Pos2::new(r.min.x + 2.0, r.min.y + 3.0),
                            Vec2::new(4.0, (r.height() - 6.0).max(0.0)),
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
    });
}

fn draw_diagnostics_tab(ui: &mut egui::Ui, telemetry: &UiTelemetry) {
    // 1. Gráfica de Frametime / FPS
    draw_carved_stone_card(ui, |ui| {
        ui.horizontal(|ui| {
            vox_section_header(ui, "Rendimiento de Frametime en Vivo");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{:.1} FPS  ·  {:.2} ms",
                        telemetry.fps, telemetry.frame_time_ms
                    ))
                    .monospace()
                    .strong()
                    .color(VoxPalette::GOLD_BRIGHT),
                );
            });
        });

        ui.add_space(4.0);
        draw_frametime_sparkline(ui, &telemetry.frame_history, telemetry.frame_time_ms);
    });

    ui.add_space(6.0);

    // 2. GPU y Estado del Jugador
    ui.columns(2, |cols| {
        draw_carved_stone_card(&mut cols[0], |ui| {
            vox_section_header(ui, "GPU y Escena");
            metric_row(ui, "Adaptador GPU", &telemetry.gpu_name);
            metric_row(ui, "Backend", &telemetry.gpu_backend);
            metric_row(
                ui,
                "Chunks (Vis / Cargados)",
                &format!("{} / {}", telemetry.visible_chunks, telemetry.loaded_chunks),
            );
            metric_row(ui, "Quads Dibujados", &format_grouped_u64(telemetry.drawn_quads));
            metric_row(
                ui,
                "Probes RTGI / frame",
                &telemetry.probes_updated.to_string(),
            );
        });

        draw_carved_stone_card(&mut cols[1], |ui| {
            vox_section_header(ui, "Explorador y Acústica");
            let [x, y, z] = telemetry.player_pos;
            metric_row(ui, "Coordenadas", &format!("X {x:.1}  Y {y:.1}  Z {z:.1}"));
            metric_row(ui, "Velocidad", &format!("{:.2} m/s", telemetry.speed_mps));
            metric_row(ui, "Bioma Actual", telemetry.current_biome.display_name());
            metric_row(
                ui,
                "Movimiento",
                if telemetry.walk_mode {
                    "Exploración Físicas"
                } else {
                    "Vuelo Libre"
                },
            );

            ui.add_space(6.0);
            let enclosure = telemetry.cave_enclosure.clamp(0.0, 1.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Oclusión de Cueva")
                        .size(12.0)
                        .color(VoxPalette::TEXT_SECONDARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{:.0}%", enclosure * 100.0))
                            .monospace()
                            .strong()
                            .color(VoxPalette::GRASS_HIGHLIGHT),
                    );
                });
            });
            draw_enclosure_bar(ui, enclosure);
        });
    });
}

fn draw_frametime_sparkline(ui: &mut egui::Ui, history: &[f32], current_ms: f32) {
    let desired = Vec2::new(ui.available_width().max(260.0), 116.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter();

    draw_pixel_bevel_box(
        painter,
        rect,
        VoxPalette::BG_INPUT,
        VoxPalette::BEVEL_DARK,
        Color32::from_rgb(76, 63, 49),
        VoxPalette::OUTLINE_DARK,
        1.5,
    );

    let plot = rect.shrink2(Vec2::new(8.0, 10.0));
    let max_ms = history
        .iter()
        .copied()
        .fold(25.0f32, f32::max)
        .clamp(20.0, 60.0);

    for (ms_ref, label, color) in [
        (16.67f32, "60 FPS (16.7ms)", Color32::from_rgba_unmultiplied(242, 193, 78, 105)),
        (8.33f32, "120 FPS (8.3ms)", Color32::from_rgba_unmultiplied(118, 212, 87, 110)),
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
            Color32::from_rgba_unmultiplied(seg_color.r(), seg_color.g(), seg_color.b(), 36),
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
        FontId::monospace(10.5),
        VoxPalette::TEXT_SECONDARY,
    );
}

fn draw_enclosure_bar(ui: &mut egui::Ui, ratio: f32) {
    let desired = Vec2::new(ui.available_width().max(120.0), 12.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(3), VoxPalette::BG_INPUT);
    let fill_w = (rect.width() - 2.0) * ratio.clamp(0.0, 1.0);
    if fill_w > 1.0 {
        let fill_rect = Rect::from_min_size(
            Pos2::new(rect.min.x + 1.0, rect.min.y + 1.0),
            Vec2::new(fill_w, rect.height() - 2.0),
        );
        let fill_col = if ratio < 0.4 {
            VoxPalette::GRASS_BRIGHT
        } else if ratio < 0.75 {
            VoxPalette::GOLD_SUN
        } else {
            Color32::from_rgb(176, 134, 224)
        };
        painter.rect_filled(fill_rect, CornerRadius::same(2), fill_col);
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE),
        StrokeKind::Inside,
    );
}

fn metric_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(label)
                .size(12.0)
                .color(VoxPalette::TEXT_SECONDARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value)
                    .monospace()
                    .size(12.0)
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
