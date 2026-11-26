//! Ventana modal de Pausa y Ajustes (`ESC`) con 4 pestañas + editor gráfico compartido
//! 1:1 con `apps/vox-launcher`.

use egui::{Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Stroke, StrokeKind, Vec2};
use serde::{Deserialize, Serialize};
use vox_core::{BiomeId, GameSettings, GraphicsPreset, GraphicsSettings, WaterQuality};
use vox_render::CameraMode;

use crate::theme::{
    VoxPalette, biome_category_color, card_frame, draw_modal_backdrop, modal_frame, pill_badge,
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
            Self::Controls => "Controles y Cámara",
            Self::WorldBiomes => "Mundo y 24 Biomas",
            Self::Diagnostics => "Diagnóstico",
        }
    }
}

fn full_width_card(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        add_contents(ui);
    });
}

/// Editor compartido de `GraphicsSettings` usado tanto en el menú in-game `ESC`
/// como en la pestaña "Ajustes Gráficos" del Launcher nativo.
/// Devuelve `true` si el usuario modificó cualquier parámetro.
pub fn draw_graphics_settings_editor(ui: &mut egui::Ui, graphics: &mut GraphicsSettings) -> bool {
    let mut changed = false;

    // 1. Selector rápido de Presets
    full_width_card(ui, |ui| {
        ui.label(
            egui::RichText::new("PERFIL GRÁFICO RÁPIDO")
                .size(11.5)
                .strong()
                .color(VoxPalette::ACCENT_TEAL),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for preset in GraphicsPreset::ALL {
                let selected = graphics.preset == preset;
                let btn = egui::Button::new(
                    egui::RichText::new(preset.display_name())
                        .strong()
                        .color(if selected {
                            Color32::WHITE
                        } else {
                            VoxPalette::TEXT_SECONDARY
                        }),
                )
                .fill(if selected {
                    VoxPalette::ACCENT_TEAL_BG
                } else {
                    VoxPalette::BG_INPUT
                })
                .stroke(Stroke::new(
                    if selected { 1.4 } else { 1.0_f32 },
                    if selected {
                        VoxPalette::ACCENT_TEAL
                    } else {
                        VoxPalette::BORDER_SUBTLE
                    },
                ));

                if ui.add(btn).clicked() {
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
    });

    ui.add_space(6.0);

    // 2. Geometría, Antialiasing y Presentación
    full_width_card(ui, |ui| {
        ui.label(
            egui::RichText::new("GEOMETRÍA Y RENDIMIENTO")
                .size(11.5)
                .strong()
                .color(VoxPalette::ACCENT_TEAL),
        );
        ui.add_space(4.0);

        egui::Grid::new("vox_gfx_perf_grid")
            .num_columns(2)
            .min_col_width(240.0)
            .spacing(Vec2::new(22.0, 7.5))
            .show(ui, |ui| {
                ui.label("Distancia de Renderizado");
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::Slider::new(&mut graphics.render_distance_chunks, 4..=14)
                            .suffix(" chunks"),
                    );
                    if resp.changed() {
                        changed = true;
                    }
                    let meters = graphics.render_distance_chunks * 64;
                    ui.label(
                        egui::RichText::new(format!("(~{meters} m)"))
                            .size(11.5)
                            .color(VoxPalette::TEXT_MUTED),
                    );
                });
                ui.end_row();

                ui.label("Antialiasing MSAA");
                ui.horizontal(|ui| {
                    for (samples, label) in [(1u32, "Off"), (2, "2x"), (4, "4x")] {
                        if ui
                            .selectable_value(&mut graphics.msaa_samples, samples, label)
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
                ui.end_row();

                ui.label("Escala de Resolución");
                ui.horizontal(|ui| {
                    let mut scale_pct = (graphics.render_scale * 100.0).clamp(50.0, 100.0);
                    if ui
                        .add(
                            egui::Slider::new(&mut scale_pct, 50.0..=100.0)
                                .step_by(5.0)
                                .fixed_decimals(0)
                                .suffix("%"),
                        )
                        .changed()
                    {
                        graphics.render_scale = (scale_pct / 100.0).clamp(0.5, 1.0);
                        changed = true;
                    }
                });
                ui.end_row();

                ui.label("Calidad del Agua (Beer-Lambert)");
                ui.horizontal(|ui| {
                    for quality in WaterQuality::ALL {
                        if ui
                            .selectable_value(
                                &mut graphics.water_quality,
                                quality,
                                quality.display_name(),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
                ui.end_row();

                ui.label("Sincronización y FPS");
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut graphics.vsync, "VSync").changed() {
                        changed = true;
                    }
                    ui.add_space(10.0);
                    egui::ComboBox::from_id_salt("vox_fps_limit_combo")
                        .selected_text(if graphics.fps_limit == 0 {
                            "FPS: Sin límite".to_string()
                        } else {
                            format!("FPS: {}", graphics.fps_limit)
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

    ui.add_space(6.0);

    // 3. Iluminación Ray-Traced, Probe RTGI y Post-Proceso
    full_width_card(ui, |ui| {
        ui.label(
            egui::RichText::new("ILUMINACIÓN RAY-TRACED Y ATMÓSFERA")
                .size(11.5)
                .strong()
                .color(VoxPalette::ACCENT_AMBER),
        );
        ui.add_space(4.0);

        egui::Grid::new("vox_gfx_rt_grid")
            .num_columns(2)
            .min_col_width(240.0)
            .spacing(Vec2::new(22.0, 7.5))
            .show(ui, |ui| {
                ui.label("Sombras Solares Ray-Traced");
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut graphics.rt_sun_shadows, "Activar DDA").changed() {
                        changed = true;
                    }
                    ui.add_enabled_ui(graphics.rt_sun_shadows, |ui| {
                        if ui
                            .add(
                                egui::Slider::new(&mut graphics.rt_shadow_steps, 32..=256)
                                    .suffix(" pasos"),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    });
                });
                ui.end_row();

                ui.label("Probe RTGI (Iluminación Global)");
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut graphics.probe_gi_enabled, "Activar").changed() {
                        changed = true;
                    }
                    ui.add_enabled_ui(graphics.probe_gi_enabled, |ui| {
                        if ui
                            .add(
                                egui::Slider::new(
                                    &mut graphics.probe_updates_per_frame,
                                    16..=512,
                                )
                                .suffix(" probes/f"),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    });
                });
                ui.end_row();

                ui.label("Intensidad de Bloom Físico");
                if ui
                    .add(
                        egui::Slider::new(&mut graphics.bloom_intensity, 0.0..=1.5)
                            .fixed_decimals(2),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();

                ui.label("Sombras de Nubes 16×16");
                if ui
                    .checkbox(&mut graphics.cloud_shadows, "Proyectar sombras en terreno")
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();
            });
    });

    ui.add_space(6.0);

    // 4. Hora del Día y Ciclo Solar
    full_width_card(ui, |ui| {
        ui.label(
            egui::RichText::new("SOL Y CICLO DÍA / NOCHE")
                .size(11.5)
                .strong()
                .color(VoxPalette::ACCENT_AMBER),
        );
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.label("Hora del día");
            let formatted = format_time_of_day(graphics.time_of_day);
            if ui
                .add(
                    egui::Slider::new(&mut graphics.time_of_day, 0.0..=24.0)
                        .step_by(0.25)
                        .custom_formatter(|v, _| format_time_of_day(v as f32)),
                )
                .changed()
            {
                changed = true;
            }
            ui.label(
                egui::RichText::new(formatted)
                    .monospace()
                    .color(VoxPalette::ACCENT_AMBER),
            );
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for (label, hour) in [
                ("Amanecer", 6.25f32),
                ("Mediodía", 12.5f32),
                ("Hora Dorada", 17.5f32),
                ("Noche", 22.5f32),
            ] {
                if ui.button(label).clicked() {
                    graphics.time_of_day = hour;
                    changed = true;
                }
            }
            ui.add_space(12.0);
            if ui
                .checkbox(&mut graphics.auto_day_cycle, "Ciclo Día/Noche Automático")
                .changed()
            {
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
    let modal_w = (screen.width() - 48.0).clamp(480.0, 900.0);
    let modal_h = (screen.height() - 108.0).clamp(480.0, 690.0);

    egui::Area::new(egui::Id::new("vox_pause_settings_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::new(0.0, -24.0))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            modal_frame().show(ui, |ui| {
                ui.set_width(modal_w);
                ui.set_height(modal_h);

                // Cabecera + Tabs
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("VOX ENGINE")
                            .size(19.0)
                            .strong()
                            .color(VoxPalette::ACCENT_TEAL),
                    );
                    ui.label(
                        egui::RichText::new("// PAUSA Y AJUSTES")
                            .size(16.0)
                            .strong()
                            .color(VoxPalette::TEXT_PRIMARY),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let world_badge = format!(
                            "{}  •  Seed {}",
                            telemetry.world_name, telemetry.world_seed
                        );
                        pill_badge(
                            ui,
                            &world_badge,
                            VoxPalette::TEXT_SECONDARY,
                            VoxPalette::BG_INPUT,
                        );
                    });
                });

                ui.add_space(8.0);

                ui.horizontal_wrapped(|ui| {
                    for tab in SettingsTab::ALL {
                        let active = hud.settings_tab == tab;
                        let btn = egui::Button::new(
                            egui::RichText::new(tab.label())
                                .size(13.5)
                                .strong()
                                .color(if active {
                                    Color32::WHITE
                                } else {
                                    VoxPalette::TEXT_SECONDARY
                                }),
                        )
                        .fill(if active {
                            VoxPalette::ACCENT_TEAL_BG
                        } else {
                            VoxPalette::BG_CARD
                        })
                        .stroke(Stroke::new(
                            if active { 1.4 } else { 1.0_f32 },
                            if active {
                                VoxPalette::ACCENT_TEAL
                            } else {
                                VoxPalette::BORDER_SUBTLE
                            },
                        ));
                        if ui.add(btn).clicked() {
                            hud.settings_tab = tab;
                        }
                    }
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                // Cuerpo con ScrollArea
                let content_h = (modal_h - 134.0).max(200.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_settings_content_scroll")
                    .max_height(content_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| match hud.settings_tab {
                        SettingsTab::Graphics => {
                            if draw_graphics_settings_editor(ui, &mut settings.graphics) {
                                actions.push(UiAction::SettingsChanged);
                            }
                        }
                        SettingsTab::Controls => {
                            draw_controls_tab(ui, hud, settings, telemetry, actions);
                        }
                        SettingsTab::WorldBiomes => {
                            draw_world_biomes_tab(ui, hud, telemetry, actions);
                        }
                        SettingsTab::Diagnostics => {
                            draw_diagnostics_tab(ui, telemetry);
                        }
                    });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                // Barra inferior de acciones rápidas
                ui.horizontal(|ui| {
                    let resume_btn = egui::Button::new(
                        egui::RichText::new("▶ Reanudar (ESC)")
                            .strong()
                            .color(VoxPalette::BG_DEEP),
                    )
                    .fill(VoxPalette::ACCENT_TEAL)
                    .stroke(Stroke::NONE);
                    if ui.add(resume_btn).clicked() {
                        hud.pause_open = false;
                        actions.push(UiAction::ResumeGame);
                    }

                    if ui.button("Guardar Mundo").clicked() {
                        actions.push(UiAction::SaveWorld);
                    }

                    if ui.button("Captura (F2)").clicked() {
                        actions.push(UiAction::TakeScreenshot);
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let quit_btn = egui::Button::new(
                            egui::RichText::new("Salir al Escritorio")
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(VoxPalette::DANGER_BG)
                        .stroke(Stroke::new(1.0_f32, VoxPalette::DANGER));
                        if ui.add(quit_btn).clicked() {
                            actions.push(UiAction::QuitToDesktop);
                        }
                    });
                });
            });
        });
}

fn draw_controls_tab(
    ui: &mut egui::Ui,
    hud: &HudState,
    settings: &mut GameSettings,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    let mut changed = false;

    full_width_card(ui, |ui| {
        ui.label(
            egui::RichText::new("CÁMARA Y SENSIBILIDAD")
                .size(11.5)
                .strong()
                .color(VoxPalette::ACCENT_TEAL),
        );
        ui.add_space(4.0);

        egui::Grid::new("vox_controls_grid")
            .num_columns(2)
            .min_col_width(220.0)
            .spacing(Vec2::new(22.0, 7.5))
            .show(ui, |ui| {
                ui.label("Campo de Visión (FOV)");
                if ui
                    .add(
                        egui::Slider::new(&mut settings.graphics.fov_deg, 60.0..=110.0)
                            .fixed_decimals(0)
                            .suffix("°"),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();

                ui.label("Sensibilidad del Ratón");
                if ui
                    .add(
                        egui::Slider::new(&mut settings.gameplay.mouse_sensitivity, 0.1..=5.0)
                            .fixed_decimals(2)
                            .suffix("x"),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();

                ui.label("Opciones de Entrada y HUD");
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(&mut settings.gameplay.invert_y, "Invertir Eje Y")
                        .changed()
                    {
                        changed = true;
                    }
                    if ui
                        .checkbox(
                            &mut settings.gameplay.show_debug_hud,
                            "Mostrar HUD Diagnóstico (F3)",
                        )
                        .changed()
                    {
                        changed = true;
                    }
                    if ui
                        .checkbox(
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
                    let is_fps = hud.camera_mode == CameraMode::FirstPerson;
                    if ui.selectable_label(is_fps, "Primera Persona").clicked() && !is_fps {
                        actions.push(UiAction::ToggleCameraMode);
                    }
                    if ui.selectable_label(!is_fps, "Isométrico").clicked() && is_fps {
                        actions.push(UiAction::ToggleCameraMode);
                    }
                });
                ui.end_row();

                ui.label("Modo de Movimiento");
                ui.horizontal(|ui| {
                    let walk_active = telemetry.walk_mode;
                    if ui
                        .selectable_label(walk_active, "Exploración Físicas")
                        .clicked()
                        && !walk_active
                    {
                        actions.push(UiAction::ToggleWalkMode);
                    }
                    if ui
                        .selectable_label(!walk_active, "Vuelo Libre")
                        .clicked()
                        && walk_active
                    {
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

    ui.add_space(8.0);

    // Guía visual de atajos
    full_width_card(ui, |ui| {
        ui.label(
            egui::RichText::new("ATAJOS DE TECLADO Y RATÓN")
                .size(11.5)
                .strong()
                .color(VoxPalette::ACCENT_AMBER),
        );
        ui.add_space(6.0);

        let binds = [
            ("WASD", "Moverse / Volar"),
            ("Space", "Saltar / Ascender / Nadar"),
            ("Shift / Ctrl", "Descender / Sprint Turbo"),
            ("F", "Disparar Gancho de Agarre"),
            ("Click Izq", "Minar bloque apuntado"),
            ("Click Der", "Colocar bloque de hotbar"),
            ("1 – 9 / Scroll", "Cambiar espacio de hotbar"),
            ("E / Tab", "Abrir Inventario (70 bloques)"),
            ("I", "Alternar Primera Persona / Isométrico"),
            ("V", "Alternar Físicas / Vuelo Libre"),
            ("F2", "Guardar captura de pantalla PNG"),
            ("F3", "Alternar métricas en HUD"),
            ("ESC", "Abrir / Cerrar Menú de Pausa"),
        ];

        egui::Grid::new("vox_keybind_cheatsheet")
            .num_columns(4)
            .spacing(Vec2::new(16.0, 7.0))
            .show(ui, |ui| {
                for pair in binds.chunks(2) {
                    for (key, desc) in pair {
                        pill_badge(ui, key, VoxPalette::ACCENT_TEAL, VoxPalette::BG_INPUT);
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
    ui: &mut egui::Ui,
    hud: &mut HudState,
    telemetry: &UiTelemetry,
    actions: &mut Vec<UiAction>,
) {
    // 1. Semilla y Regeneración de Mundo
    full_width_card(ui, |ui| {
        ui.label(
            egui::RichText::new("MUNDO ACTIVO Y SEMILLA")
                .size(11.5)
                .strong()
                .color(VoxPalette::ACCENT_TEAL),
        );
        ui.add_space(4.0);

        ui.horizontal_wrapped(|ui| {
            ui.label("Nombre:");
            ui.add(
                egui::TextEdit::singleline(&mut hud.pending_world_name)
                    .desired_width(170.0)
                    .hint_text("vox-world"),
            );
            ui.add_space(8.0);
            ui.label("Semilla:");
            ui.add(
                egui::TextEdit::singleline(&mut hud.pending_seed_text)
                    .desired_width(130.0)
                    .hint_text("2026"),
            );

            if ui.button("Aleatoria").clicked() {
                let next_seed = generate_pseudo_random_seed(telemetry.world_seed);
                hud.pending_seed_text = next_seed.to_string();
            }

            let regen_btn = egui::Button::new(
                egui::RichText::new("Regenerar Mundo")
                    .strong()
                    .color(VoxPalette::BG_DEEP),
            )
            .fill(VoxPalette::ACCENT_AMBER)
            .stroke(Stroke::NONE);

            if ui.add(regen_btn).clicked() {
                let seed = parse_seed_or_hash(&hud.pending_seed_text, telemetry.world_seed);
                hud.pending_seed_text = seed.to_string();
                actions.push(UiAction::RegenerateSeed(seed));
            }
        });
    });

    ui.add_space(8.0);

    // 2. Explorador y Teletransportador de los 24 Biomas
    full_width_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("EXPLORADOR DE LOS 24 BIOMAS")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_AMBER),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Actual: {}",
                        telemetry.current_biome.display_name()
                    ))
                    .size(12.0)
                    .color(VoxPalette::ACCENT_TEAL),
                );
            });
        });

        ui.add_space(6.0);

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut hud.biome_search)
                    .desired_width(240.0)
                    .hint_text("Buscar entre los 24 biomas..."),
            );
            if !hud.biome_search.is_empty() && ui.small_button("✕").clicked() {
                hud.biome_search.clear();
            }
        });

        ui.add_space(6.0);

        // Chips de categoría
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
                if ui.selectable_label(selected, cat).clicked() {
                    hud.biome_category_filter = if cat == "Todos" {
                        String::new()
                    } else {
                        cat.to_string()
                    };
                }
            }
        });

        ui.add_space(8.0);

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
        let col_w = ((avail_w - 12.0) / 2.0).max(240.0);

        egui::Grid::new("vox_biomes_24_grid")
            .num_columns(2)
            .spacing(Vec2::new(10.0, 10.0))
            .show(ui, |ui| {
                for (idx, biome) in filtered.iter().copied().enumerate() {
                    let is_current = biome == telemetry.current_biome;
                    let cat_col = biome_category_color(biome.category());

                    egui::Frame::new()
                        .fill(if is_current {
                            Color32::from_rgba_premultiplied(18, 48, 52, 225)
                        } else {
                            VoxPalette::BG_INPUT
                        })
                        .stroke(Stroke::new(
                            if is_current { 1.4 } else { 1.0_f32 },
                            if is_current {
                                VoxPalette::ACCENT_TEAL
                            } else {
                                VoxPalette::BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(col_w - 22.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(biome.display_name())
                                        .size(13.0)
                                        .strong()
                                        .color(VoxPalette::TEXT_PRIMARY),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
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
                                    },
                                );
                            });

                            ui.add_space(3.0);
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
                                        "UBICACIÓN ACTUAL",
                                        VoxPalette::ACCENT_TEAL,
                                        VoxPalette::ACCENT_TEAL_BG,
                                    );
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("✦ Teletransportar").clicked() {
                                            actions.push(UiAction::TeleportToBiome(biome));
                                            hud.pause_open = false;
                                        }
                                    },
                                );
                            });
                        });

                    if idx % 2 == 1 {
                        ui.end_row();
                    }
                }
            });
    });
}

fn draw_diagnostics_tab(ui: &mut egui::Ui, telemetry: &UiTelemetry) {
    // 1. Gráfica Sparkline de Frametime / FPS
    full_width_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("TELEMETRÍA DE FRAMETIME EN VIVO")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_TEAL),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{:.1} FPS  •  {:.2} ms",
                        telemetry.fps, telemetry.frame_time_ms
                    ))
                    .monospace()
                    .strong()
                    .color(VoxPalette::ACCENT_AMBER),
                );
            });
        });

        ui.add_space(6.0);
        draw_frametime_sparkline(ui, &telemetry.frame_history, telemetry.frame_time_ms);
    });

    ui.add_space(8.0);

    // 2. Tarjetas de GPU, Geometría y Posición
    ui.columns(2, |cols| {
        full_width_card(&mut cols[0], |ui| {
            ui.label(
                egui::RichText::new("GPU Y PIPELINE")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_TEAL),
            );
            ui.add_space(6.0);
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

        full_width_card(&mut cols[1], |ui| {
            ui.label(
                egui::RichText::new("ESTADO DEL JUGADOR Y ACÚSTICA")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_AMBER),
            );
            ui.add_space(6.0);
            let [x, y, z] = telemetry.player_pos;
            metric_row(ui, "Coordenadas", &format!("X {x:.1}  Y {y:.1}  Z {z:.1}"));
            metric_row(ui, "Velocidad", &format!("{:.2} m/s", telemetry.speed_mps));
            metric_row(ui, "Bioma Actual", telemetry.current_biome.display_name());
            metric_row(
                ui,
                "Modo",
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
                    egui::RichText::new("Oclusión Acústica de Cueva")
                        .size(12.0)
                        .color(VoxPalette::TEXT_SECONDARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{:.0}%", enclosure * 100.0))
                            .monospace()
                            .strong()
                            .color(VoxPalette::ACCENT_TEAL),
                    );
                });
            });
            draw_enclosure_bar(ui, enclosure);
        });
    });
}

fn draw_frametime_sparkline(ui: &mut egui::Ui, history: &[f32], current_ms: f32) {
    let desired = Vec2::new(ui.available_width().max(260.0), 118.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();

    painter.rect_filled(rect, CornerRadius::same(8), VoxPalette::BG_INPUT);
    painter.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let plot = rect.shrink2(Vec2::new(8.0, 10.0));
    let max_ms = history
        .iter()
        .copied()
        .fold(25.0f32, f32::max)
        .clamp(20.0, 60.0);

    // Líneas guía de 60 FPS (16.67 ms) y 120 FPS (8.33 ms)
    for (ms_ref, label, color) in [
        (16.67f32, "60 FPS (16.7ms)", Color32::from_rgba_unmultiplied(251, 191, 36, 90)),
        (8.33f32, "120 FPS (8.3ms)", Color32::from_rgba_unmultiplied(52, 211, 153, 95)),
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

    // Relleno suave bajo la curva usando barras verticales ligeras
    for window in points.windows(2) {
        let a = window[0];
        let b = window[1];
        let mid_ms = (1.0 - ((a.y - plot.min.y) / plot.height().max(1.0))) * max_ms;
        let seg_color = if mid_ms <= 10.0 {
            VoxPalette::ACCENT_TEAL
        } else if mid_ms <= 17.5 {
            VoxPalette::ACCENT_AMBER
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

    // Resumen estadístico min / avg / p99
    let mut sorted = samples.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min_ms = sorted.first().copied().unwrap_or(0.0);
    let avg_ms = samples.iter().sum::<f32>() / samples.len() as f32;
    let p99_idx = ((sorted.len() as f32 * 0.99).floor() as usize).min(sorted.len() - 1);
    let p99_ms = sorted[p99_idx];

    painter.text(
        Pos2::new(plot.min.x + 4.0, plot.min.y + 2.0),
        Align2::LEFT_TOP,
        format!("Min {min_ms:.2}ms  •  Avg {avg_ms:.2}ms  •  P99 {p99_ms:.2}ms"),
        FontId::monospace(10.5),
        VoxPalette::TEXT_SECONDARY,
    );
}

fn draw_enclosure_bar(ui: &mut egui::Ui, ratio: f32) {
    let desired = Vec2::new(ui.available_width().max(120.0), 12.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(6), VoxPalette::BG_INPUT);
    let fill_w = rect.width() * ratio.clamp(0.0, 1.0);
    if fill_w > 1.0 {
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        let fill_col = if ratio < 0.4 {
            VoxPalette::ACCENT_TEAL
        } else if ratio < 0.75 {
            VoxPalette::ACCENT_AMBER
        } else {
            Color32::from_rgb(167, 139, 250)
        };
        painter.rect_filled(fill_rect, CornerRadius::same(6), fill_col);
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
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
