//! Vox Launcher — Lanzador nativo en Pure Rust (`eframe 0.31` sobre `wgpu`).
//!
//! Funcionalidades:
//! - Pestaña **Jugar**: Banner hero, perfiles/presets, mundo, semilla, bioma inicial opcional y lanzamiento en vivo.
//! - Pestaña **Ajustes Gráficos**: Editor compartido 1:1 con `.vox-data/config/settings.toml` y menú `ESC`.
//! - Pestaña **Mundos**: Escaneo de `.vox-data/saves/`, tamaño en disco, jugar, crear y eliminar.
//! - Pestaña **Almacenamiento Rust**: Auditoría visual de `C:\VoxRust\*` + verificación de fugas + limpieza segura de `target/`.
//! - Pestaña **Consola / Logs**: Captura en tiempo real de stdout/stderr de `vox-client.exe`.
//! - Flag `--smoke-test` para verificación automatizada sin abrir ventana.

mod disk_audit;
mod process;
mod worlds;

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2};
use serde::{Deserialize, Serialize};
use vox_core::{BiomeId, GameSettings, GraphicsPreset, GraphicsSettings, PortablePaths, WorldLaunchArgs};
use vox_ui::theme::{VoxPalette, biome_category_color, card_frame, pill_badge};
use vox_ui::{apply_vox_theme, draw_graphics_settings_editor, parse_seed_or_hash};

use crate::disk_audit::{AuditCategory, DiskAuditReport, clean_target_dir, format_bytes, run_disk_audit};
use crate::process::{
    ClientBinaryLocation, LogLevel, LogLine, RunningClient, locate_vox_client, spawn_vox_client,
};
use crate::worlds::{
    SavedWorldEntry, create_world, delete_world, sanitize_world_folder_name, scan_worlds,
};

const DEFAULT_RUST_ROOT: &str = r"C:\VoxRust";
const MAX_LOG_LINES: usize = 1_500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LauncherTab {
    Play,
    Graphics,
    Worlds,
    Storage,
    Console,
}

impl LauncherTab {
    const ALL: [Self; 5] = [
        Self::Play,
        Self::Graphics,
        Self::Worlds,
        Self::Storage,
        Self::Console,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Play => "▶  Jugar",
            Self::Graphics => "⚙  Ajustes Gráficos",
            Self::Worlds => "🌍  Mundos",
            Self::Storage => "💾  Almacenamiento Rust",
            Self::Console => "🖥  Consola / Logs",
        }
    }
}

/// Estado ligero de preferencias del Launcher guardado en `.vox-data/config/launcher.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
struct LauncherPreferences {
    profile_name: String,
    world_name: String,
    seed: u64,
    start_biome: Option<BiomeId>,
}

impl Default for LauncherPreferences {
    fn default() -> Self {
        Self {
            profile_name: "RX 9060 XT High".to_string(),
            world_name: "vox-world".to_string(),
            seed: 2026,
            start_biome: None,
        }
    }
}

impl LauncherPreferences {
    fn load_or_default(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| toml::from_str::<Self>(&raw).ok())
            .unwrap_or_default()
    }

    fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(serialized) = toml::to_string_pretty(self) {
            let _ = std::fs::write(path, serialized);
        }
    }
}

fn preset_profile_label(preset: GraphicsPreset) -> &'static str {
    match preset {
        GraphicsPreset::Low => "Alto Rendimiento (Low)",
        GraphicsPreset::Medium => "Balanceado (Medium)",
        GraphicsPreset::High => "RX 9060 XT High",
        GraphicsPreset::Ultra => "RX 9060 XT Ultra RTGI",
        GraphicsPreset::Extreme => "RX 9060 XT Extreme",
    }
}

struct VoxLauncherApp {
    project_root: PathBuf,
    rust_root: PathBuf,
    paths: PortablePaths,
    settings_path: PathBuf,
    prefs_path: PathBuf,
    settings: GameSettings,
    prefs: LauncherPreferences,
    seed_input: String,
    active_tab: LauncherTab,

    // Mundos
    worlds: Vec<SavedWorldEntry>,
    new_world_name: String,
    new_world_seed: String,
    new_world_biome: Option<BiomeId>,
    pending_delete_folder: Option<String>,

    // Binario y proceso en vivo
    client_binary: Option<ClientBinaryLocation>,
    running_client: Option<RunningClient>,
    log_tx: Sender<LogLine>,
    log_rx: Receiver<LogLine>,
    logs: Vec<LogLine>,
    console_auto_scroll: bool,

    // Auditoría de disco en segundo plano
    disk_report: Option<DiskAuditReport>,
    audit_rx: Option<Receiver<DiskAuditReport>>,
    audit_in_progress: bool,
    storage_status_msg: Option<(String, Color32)>,

    // Mensajes de feedback
    status_banner: Option<(String, Color32)>,
    app_start: Instant,
}

impl VoxLauncherApp {
    fn new(project_root: PathBuf, rust_root: PathBuf) -> Self {
        let paths = PortablePaths::from_root(project_root.join(".vox-data"));
        let _ = paths.ensure_dirs();
        let settings_path = GameSettings::default_settings_path(&paths);
        let prefs_path = paths.config.join("launcher.toml");

        let settings = GameSettings::load_or_default(&settings_path);
        let mut prefs = LauncherPreferences::load_or_default(&prefs_path);
        if prefs.profile_name.trim().is_empty() {
            prefs.profile_name = preset_profile_label(settings.graphics.preset).to_string();
        }
        let seed_input = prefs.seed.to_string();

        let worlds = scan_worlds(&paths.saves);
        let client_binary = locate_vox_client(&rust_root);
        let (log_tx, log_rx) = mpsc::channel();
        let app_start = Instant::now();

        let mut app = Self {
            project_root,
            rust_root,
            paths,
            settings_path,
            prefs_path,
            settings,
            prefs,
            seed_input,
            active_tab: LauncherTab::Play,
            worlds,
            new_world_name: String::new(),
            new_world_seed: random_seed(2026).to_string(),
            new_world_biome: None,
            pending_delete_folder: None,
            client_binary,
            running_client: None,
            log_tx,
            log_rx,
            logs: Vec::new(),
            console_auto_scroll: true,
            disk_report: None,
            audit_rx: None,
            audit_in_progress: false,
            storage_status_msg: None,
            status_banner: None,
            app_start,
        };

        app.push_log(
            LogLevel::System,
            format!(
                "Vox Launcher iniciado | Proyecto: {} | Toolchain: {}",
                app.project_root.display(),
                app.rust_root.display()
            ),
        );
        if let Some(bin) = &app.client_binary {
            app.push_log(
                LogLevel::System,
                format!("Cliente detectado ({}): {}", bin.build_kind, bin.path.display()),
            );
        } else {
            app.push_log(
                LogLevel::Error,
                "No se encontró vox-client.exe en C:\\VoxRust\\target\\(release|debug). Compila con `cargo build --release -p vox-client`.",
            );
        }

        app.trigger_disk_audit();
        app
    }

    fn push_log(&mut self, level: LogLevel, message: impl Into<String>) {
        self.logs.push(LogLine {
            elapsed_sec: self.app_start.elapsed().as_secs_f32(),
            level,
            message: message.into(),
        });
        if self.logs.len() > MAX_LOG_LINES {
            let drain_count = self.logs.len() - MAX_LOG_LINES;
            self.logs.drain(0..drain_count);
        }
    }

    fn save_settings_and_prefs(&mut self) -> Result<(), String> {
        self.settings = self.settings.clone().sanitized();
        self.prefs.seed = parse_seed_or_hash(&self.seed_input, self.prefs.seed);
        self.seed_input = self.prefs.seed.to_string();
        self.prefs.save(&self.prefs_path);
        self.settings
            .save(&self.settings_path)
            .map_err(|e| format!("Error al guardar settings.toml: {e}"))
    }

    fn trigger_disk_audit(&mut self) {
        if self.audit_in_progress {
            return;
        }
        let rust_root = self.rust_root.clone();
        let project_root = self.project_root.clone();
        let (tx, rx) = mpsc::channel();
        self.audit_rx = Some(rx);
        self.audit_in_progress = true;
        std::thread::spawn(move || {
            let report = run_disk_audit(&rust_root, &project_root);
            let _ = tx.send(report);
        });
    }

    fn poll_background_tasks(&mut self) {
        // Recoger líneas de consola del proceso cliente
        while let Ok(line) = self.log_rx.try_recv() {
            self.logs.push(line);
            if self.logs.len() > MAX_LOG_LINES {
                self.logs.remove(0);
            }
        }

        // Comprobar si vox-client terminó
        let finished_status = if let Some(running) = &mut self.running_client {
            match running.child.try_wait() {
                Ok(Some(status)) => Some((running.world_name.clone(), status.to_string())),
                Ok(None) => None,
                Err(err) => Some((running.world_name.clone(), format!("error: {err}"))),
            }
        } else {
            None
        };
        if let Some((world_name, status)) = finished_status {
            self.running_client = None;
            self.push_log(
                LogLevel::System,
                format!("vox-client ('{world_name}') finalizó con estado: {status}"),
            );
            self.worlds = scan_worlds(&self.paths.saves);
        }

        // Recoger auditoría de disco en segundo plano
        if let Some(rx) = &self.audit_rx
            && let Ok(report) = rx.try_recv()
        {
            self.disk_report = Some(report);
            self.audit_in_progress = false;
            self.audit_rx = None;
        }
    }

    fn launch_world(&mut self, world_name: String, seed: u64, start_biome: Option<BiomeId>) {
        if self.running_client.is_some() {
            self.status_banner = Some((
                "Ya hay una instancia de Vox Engine en ejecución.".to_string(),
                VoxPalette::WARNING,
            ));
            return;
        }

        self.prefs.world_name = sanitize_world_folder_name(&world_name);
        self.prefs.seed = seed;
        self.prefs.start_biome = start_biome;
        self.seed_input = seed.to_string();

        if let Err(err) = self.save_settings_and_prefs() {
            self.status_banner = Some((err.clone(), VoxPalette::DANGER));
            self.push_log(LogLevel::Error, err);
            return;
        }

        self.client_binary = locate_vox_client(&self.rust_root);
        let Some(binary) = self.client_binary.clone() else {
            let msg = "No se encontró vox-client.exe. Compílalo primero con `cargo build --release -p vox-client`.".to_string();
            self.status_banner = Some((msg.clone(), VoxPalette::DANGER));
            self.push_log(LogLevel::Error, msg);
            return;
        };

        let launch_args = WorldLaunchArgs {
            profile_name: self.prefs.profile_name.clone(),
            world_name: self.prefs.world_name.clone(),
            seed: self.prefs.seed,
            start_biome: self.prefs.start_biome,
        };

        match spawn_vox_client(
            &binary.path,
            &self.project_root,
            &launch_args,
            self.log_tx.clone(),
            self.app_start,
        ) {
            Ok(running) => {
                let msg = format!(
                    "Vox Engine lanzado ({}, PID {}) — Mundo '{}'",
                    binary.build_kind, running.pid, running.world_name
                );
                self.status_banner = Some((msg, VoxPalette::SUCCESS));
                self.running_client = Some(running);
            }
            Err(err) => {
                let msg = format!("Error al lanzar {}: {err}", binary.path.display());
                self.status_banner = Some((msg.clone(), VoxPalette::DANGER));
                self.push_log(LogLevel::Error, msg);
            }
        }
    }

    fn stop_running_client(&mut self) {
        if let Some(mut running) = self.running_client.take() {
            let _ = running.child.kill();
            let _ = running.child.wait();
            self.push_log(
                LogLevel::System,
                format!("Proceso vox-client (PID {}) detenido por el usuario.", running.pid),
            );
            self.status_banner = Some(("Instancia detenida.".to_string(), VoxPalette::WARNING));
        }
    }

    fn draw_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("vox_launcher_sidebar")
            .resizable(false)
            .exact_width(226.0)
            .frame(
                egui::Frame::new()
                    .fill(VoxPalette::BG_PANEL_SOLID)
                    .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                // Marca VOX
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, CornerRadius::same(7), VoxPalette::ACCENT_TEAL_BG);
                    p.rect_stroke(
                        rect,
                        CornerRadius::same(7),
                        Stroke::new(1.5_f32, VoxPalette::ACCENT_TEAL),
                        StrokeKind::Inside,
                    );
                    p.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "V",
                        FontId::proportional(17.0),
                        VoxPalette::ACCENT_TEAL,
                    );

                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            egui::RichText::new("VOX LAUNCHER")
                                .size(15.0)
                                .strong()
                                .color(VoxPalette::TEXT_PRIMARY),
                        );
                        ui.label(
                            egui::RichText::new("Engine v2 • Pure Rust")
                                .size(10.5)
                                .color(VoxPalette::TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(16.0);
                ui.separator();
                ui.add_space(10.0);

                for tab in LauncherTab::ALL {
                    let active = self.active_tab == tab;
                    let text_color = if active {
                        Color32::WHITE
                    } else {
                        VoxPalette::TEXT_SECONDARY
                    };
                    let btn = egui::Button::new(
                        egui::RichText::new(tab.label())
                            .size(13.5)
                            .strong()
                            .color(text_color),
                    )
                    .min_size(Vec2::new(ui.available_width(), 38.0))
                    .fill(if active {
                        VoxPalette::ACCENT_TEAL_BG
                    } else {
                        Color32::TRANSPARENT
                    })
                    .stroke(Stroke::new(
                        if active { 1.3 } else { 0.0_f32 },
                        if active {
                            VoxPalette::ACCENT_TEAL
                        } else {
                            Color32::TRANSPARENT
                        },
                    ));
                    if ui.add(btn).clicked() {
                        self.active_tab = tab;
                    }
                    ui.add_space(4.0);
                }

                // Panel de estado inferior del Sidebar
                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if let Some(running) = &self.running_client {
                            let secs = running.started_at.elapsed().as_secs();
                            pill_badge(
                                ui,
                                "EN EJECUCIÓN",
                                VoxPalette::SUCCESS,
                                Color32::from_rgba_unmultiplied(16, 84, 58, 180),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} • PID {} ({}s)",
                                    running.world_name, running.pid, secs
                                ))
                                .monospace()
                                .size(11.0)
                                .color(VoxPalette::TEXT_SECONDARY),
                            );
                            ui.add_space(6.0);
                            if ui.small_button("⏹ Detener cliente").clicked() {
                                self.stop_running_client();
                            }
                        } else {
                            ui.label(
                                egui::RichText::new("ESTADO DEL CLIENTE")
                                    .size(10.0)
                                    .strong()
                                    .color(VoxPalette::TEXT_MUTED),
                            );
                            match &self.client_binary {
                                Some(bin) => {
                                    pill_badge(
                                        ui,
                                        &format!("Listo ({})", bin.build_kind),
                                        VoxPalette::ACCENT_TEAL,
                                        VoxPalette::ACCENT_TEAL_BG,
                                    );
                                }
                                None => {
                                    pill_badge(
                                        ui,
                                        "Sin compilar",
                                        VoxPalette::WARNING,
                                        VoxPalette::ACCENT_AMBER_BG,
                                    );
                                }
                            }
                            ui.add_space(3.0);
                            ui.label(
                                egui::RichText::new(format!(
                                    "Preset: {}",
                                    self.settings.graphics.preset.display_name()
                                ))
                                .size(11.0)
                                .color(VoxPalette::TEXT_SECONDARY),
                            );
                        }
                    });
                });
            });
    }

    fn draw_play_tab(&mut self, ui: &mut egui::Ui) {
        // 1. Hero Banner "VOX ENGINE"
        draw_hero_banner(ui, self.client_binary.as_ref());
        ui.add_space(12.0);

        if let Some((msg, color)) = &self.status_banner {
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 28))
                .stroke(Stroke::new(1.0_f32, *color))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.label(egui::RichText::new(msg).color(*color).strong());
                });
            ui.add_space(10.0);
        }

        // 2. Perfil Activo y Selector de Preset Gráfico
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("PERFIL Y PRESET GRÁFICO ACTIVO")
                        .size(11.5)
                        .strong()
                        .color(VoxPalette::ACCENT_TEAL),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "MSAA {}x • {} chunks • RTGI {}",
                            self.settings.graphics.msaa_samples,
                            self.settings.graphics.render_distance_chunks,
                            if self.settings.graphics.probe_gi_enabled {
                                "ON"
                            } else {
                                "OFF"
                            }
                        ))
                        .monospace()
                        .size(11.0)
                        .color(VoxPalette::TEXT_SECONDARY),
                    );
                });
            });
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                for preset in GraphicsPreset::ALL {
                    let selected = self.settings.graphics.preset == preset;
                    let label = preset_profile_label(preset);
                    let btn = egui::Button::new(
                        egui::RichText::new(label)
                            .size(12.5)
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
                        let prev_time = self.settings.graphics.time_of_day;
                        let prev_auto = self.settings.graphics.auto_day_cycle;
                        self.settings.graphics = GraphicsSettings::from_preset(preset);
                        self.settings.graphics.time_of_day = prev_time;
                        self.settings.graphics.auto_day_cycle = prev_auto;
                        self.prefs.profile_name = label.to_string();
                        let _ = self.save_settings_and_prefs();
                    }
                }
            });
        });

        ui.add_space(12.0);

        // 3. Configuración del Mundo, Semilla y Bioma Inicial (24 Biomas)
        card_frame().show(ui, |ui| {
            ui.label(
                egui::RichText::new("CONFIGURACIÓN DE LANZAMIENTO DEL MUNDO")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_AMBER),
            );
            ui.add_space(8.0);

            egui::Grid::new("vox_launcher_play_grid")
                .num_columns(2)
                .spacing(Vec2::new(18.0, 10.0))
                .show(ui, |ui| {
                    ui.label("Nombre del Mundo");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.prefs.world_name)
                                .desired_width(240.0)
                                .hint_text("vox-world"),
                        );
                        if !self.worlds.is_empty() {
                            egui::ComboBox::from_id_salt("vox_quick_saved_world")
                                .selected_text("Mundos guardados...")
                                .show_ui(ui, |ui| {
                                    for w in &self.worlds {
                                        if ui
                                            .selectable_label(
                                                self.prefs.world_name == w.folder_name,
                                                format!("{} (Seed {})", w.meta.name, w.meta.seed),
                                            )
                                            .clicked()
                                        {
                                            self.prefs.world_name = w.folder_name.clone();
                                            self.prefs.seed = w.meta.seed;
                                            self.seed_input = w.meta.seed.to_string();
                                            self.prefs.start_biome = w.meta.start_biome;
                                        }
                                    }
                                });
                        }
                    });
                    ui.end_row();

                    ui.label("Semilla del Mundo");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.seed_input)
                                .desired_width(200.0)
                                .hint_text("2026"),
                        );
                        if ui.button("🎲 Semilla aleatoria").clicked() {
                            let next = random_seed(self.prefs.seed);
                            self.prefs.seed = next;
                            self.seed_input = next.to_string();
                        }
                    });
                    ui.end_row();

                    ui.label("Bioma Inicial (24 Biomas)");
                    ui.horizontal(|ui| {
                        let current_label = match self.prefs.start_biome {
                            None => "Por defecto (Automático)".to_string(),
                            Some(b) => format!("{} [{}]", b.display_name(), b.category()),
                        };
                        egui::ComboBox::from_id_salt("vox_start_biome_combo")
                            .width(310.0)
                            .selected_text(current_label)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.prefs.start_biome,
                                    None,
                                    "Por defecto (Automático)",
                                );
                                ui.separator();
                                for biome in BiomeId::ALL {
                                    ui.selectable_value(
                                        &mut self.prefs.start_biome,
                                        Some(biome),
                                        format!("{}  —  {}", biome.display_name(), biome.category()),
                                    );
                                }
                            });
                    });
                    ui.end_row();
                });

            if let Some(biome) = self.prefs.start_biome {
                ui.add_space(6.0);
                let col = biome_category_color(biome.category());
                ui.horizontal(|ui| {
                    pill_badge(
                        ui,
                        biome.category(),
                        col,
                        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 34),
                    );
                    ui.label(
                        egui::RichText::new(biome.description())
                            .size(12.0)
                            .color(VoxPalette::TEXT_SECONDARY),
                    );
                });
            }
        });

        ui.add_space(16.0);

        // 4. Botón Principal "▶ LANZAR VOX"
        let is_running = self.running_client.is_some();
        ui.horizontal(|ui| {
            let launch_btn = egui::Button::new(
                egui::RichText::new(if is_running {
                    "● VOX EN EJECUCIÓN"
                } else {
                    "▶  LANZAR VOX"
                })
                .size(18.0)
                .strong()
                .color(if is_running {
                    VoxPalette::TEXT_PRIMARY
                } else {
                    VoxPalette::BG_DEEP
                }),
            )
            .min_size(Vec2::new(260.0, 50.0))
            .corner_radius(CornerRadius::same(10))
            .fill(if is_running {
                VoxPalette::ACCENT_TEAL_BG
            } else {
                VoxPalette::ACCENT_AMBER
            })
            .stroke(Stroke::new(
                1.5_f32,
                if is_running {
                    VoxPalette::ACCENT_TEAL
                } else {
                    Color32::from_rgb(255, 214, 118)
                },
            ));

            if ui.add_enabled(!is_running, launch_btn).clicked() {
                let seed = parse_seed_or_hash(&self.seed_input, self.prefs.seed);
                let world = self.prefs.world_name.clone();
                let biome = self.prefs.start_biome;
                self.launch_world(world, seed, biome);
            }

            ui.add_space(12.0);
            if is_running {
                if ui
                    .add(
                        egui::Button::new("Ver Consola en vivo")
                            .min_size(Vec2::new(150.0, 44.0)),
                    )
                    .clicked()
                {
                    self.active_tab = LauncherTab::Console;
                }
            } else if ui
                .add(
                    egui::Button::new("🔍 Re-detectar binario")
                        .min_size(Vec2::new(165.0, 44.0)),
                )
                .clicked()
            {
                self.client_binary = locate_vox_client(&self.rust_root);
            }
        });
    }

    fn draw_graphics_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("AJUSTES GRÁFICOS Y JUGABILIDAD")
                    .size(18.0)
                    .strong()
                    .color(VoxPalette::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("↺ Restablecer High").clicked() {
                    self.settings = GameSettings::default();
                    self.prefs.profile_name =
                        preset_profile_label(self.settings.graphics.preset).to_string();
                    let _ = self.save_settings_and_prefs();
                }
                if ui.button("💾 Guardar settings.toml").clicked() {
                    match self.save_settings_and_prefs() {
                        Ok(()) => {
                            self.status_banner = Some((
                                format!("Ajustes guardados en {}", self.settings_path.display()),
                                VoxPalette::SUCCESS,
                            ));
                        }
                        Err(e) => {
                            self.status_banner = Some((e, VoxPalette::DANGER));
                        }
                    }
                }
            });
        });

        ui.label(
            egui::RichText::new(format!(
                "Sincronizado 1:1 con el menú ESC in-game → {}",
                self.settings_path.display()
            ))
            .size(11.5)
            .color(VoxPalette::TEXT_MUTED),
        );
        ui.add_space(10.0);

        let mut changed = draw_graphics_settings_editor(ui, &mut self.settings.graphics);

        ui.add_space(8.0);
        card_frame().show(ui, |ui| {
            ui.label(
                egui::RichText::new("CONTROLES Y JUGABILIDAD")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_TEAL),
            );
            ui.add_space(6.0);
            egui::Grid::new("vox_launcher_gameplay_grid")
                .num_columns(2)
                .spacing(Vec2::new(20.0, 10.0))
                .show(ui, |ui| {
                    ui.label("Campo de Visión (FOV)");
                    if ui
                        .add(
                            egui::Slider::new(&mut self.settings.graphics.fov_deg, 60.0..=110.0)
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
                            egui::Slider::new(
                                &mut self.settings.gameplay.mouse_sensitivity,
                                0.1..=5.0,
                            )
                            .fixed_decimals(2)
                            .suffix("x"),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                    ui.end_row();

                    ui.label("Preferencias al iniciar");
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .checkbox(
                                &mut self.settings.gameplay.start_in_walk_mode,
                                "Arrancar en Modo Exploración (Físicas + Gancho)",
                            )
                            .changed()
                        {
                            changed = true;
                        }
                        if ui
                            .checkbox(&mut self.settings.gameplay.invert_y, "Invertir Y")
                            .changed()
                        {
                            changed = true;
                        }
                        if ui
                            .checkbox(
                                &mut self.settings.gameplay.show_debug_hud,
                                "Mostrar HUD F3 por defecto",
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    });
                    ui.end_row();
                });
        });

        if changed {
            self.prefs.profile_name =
                preset_profile_label(self.settings.graphics.preset).to_string();
            let _ = self.save_settings_and_prefs();
        }
    }

    fn draw_worlds_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("MUNDOS GUARDADOS")
                    .size(18.0)
                    .strong()
                    .color(VoxPalette::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("🔄 Refrescar").clicked() {
                    self.worlds = scan_worlds(&self.paths.saves);
                    self.pending_delete_folder = None;
                }
            });
        });
        ui.label(
            egui::RichText::new(format!("Carpeta: {}", self.paths.saves.display()))
                .size(11.5)
                .color(VoxPalette::TEXT_MUTED),
        );
        ui.add_space(10.0);

        // Formulario Crear Nuevo Mundo
        card_frame().show(ui, |ui| {
            ui.label(
                egui::RichText::new("CREAR NUEVO MUNDO")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_TEAL),
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_world_name)
                        .desired_width(180.0)
                        .hint_text("Nombre del mundo"),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_world_seed)
                        .desired_width(130.0)
                        .hint_text("Semilla"),
                );
                if ui.small_button("🎲").clicked() {
                    let cur = parse_seed_or_hash(&self.new_world_seed, 2026);
                    self.new_world_seed = random_seed(cur).to_string();
                }

                let biome_label = self
                    .new_world_biome
                    .map(|b| b.display_name())
                    .unwrap_or("Bioma: Auto");
                egui::ComboBox::from_id_salt("vox_new_world_biome_combo")
                    .width(210.0)
                    .selected_text(biome_label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.new_world_biome, None, "Bioma: Auto");
                        for b in BiomeId::ALL {
                            ui.selectable_value(
                                &mut self.new_world_biome,
                                Some(b),
                                b.display_name(),
                            );
                        }
                    });

                let create_btn = egui::Button::new(
                    egui::RichText::new("+ Crear Mundo")
                        .strong()
                        .color(VoxPalette::BG_DEEP),
                )
                .fill(VoxPalette::ACCENT_TEAL)
                .stroke(Stroke::NONE);
                if ui.add(create_btn).clicked() {
                    let name = if self.new_world_name.trim().is_empty() {
                        format!("mundo-{}", self.worlds.len() + 1)
                    } else {
                        self.new_world_name.trim().to_string()
                    };
                    let seed = parse_seed_or_hash(&self.new_world_seed, 2026);
                    match create_world(&self.paths.saves, &name, seed, self.new_world_biome) {
                        Ok(created) => {
                            self.push_log(
                                LogLevel::System,
                                format!(
                                    "Mundo '{}' creado (seed {}) en {}",
                                    created.meta.name,
                                    created.meta.seed,
                                    created.path.display()
                                ),
                            );
                            self.new_world_name.clear();
                            self.new_world_seed = random_seed(seed).to_string();
                            self.worlds = scan_worlds(&self.paths.saves);
                        }
                        Err(err) => {
                            self.push_log(LogLevel::Error, format!("Error creando mundo: {err}"));
                        }
                    }
                }
            });
        });

        ui.add_space(10.0);

        // Lista de mundos guardados
        if self.worlds.is_empty() {
            card_frame().show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(24.0);
                    ui.label(
                        egui::RichText::new("Aún no hay mundos guardados en .vox-data/saves/")
                            .color(VoxPalette::TEXT_SECONDARY),
                    );
                    ui.label(
                        egui::RichText::new(
                            "Crea uno arriba o pulsa LANZAR VOX en la pestaña Jugar.",
                        )
                        .size(12.0)
                        .color(VoxPalette::TEXT_MUTED),
                    );
                    ui.add_space(24.0);
                });
            });
            return;
        }

        let mut action_play: Option<(String, u64, Option<BiomeId>)> = None;
        let mut action_select: Option<(String, u64, Option<BiomeId>)> = None;
        let mut action_delete: Option<String> = None;

        for world in &self.worlds {
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(&world.meta.name)
                                    .size(15.0)
                                    .strong()
                                    .color(VoxPalette::TEXT_PRIMARY),
                            );
                            pill_badge(
                                ui,
                                &format!("Seed {}", world.meta.seed),
                                VoxPalette::ACCENT_TEAL,
                                VoxPalette::ACCENT_TEAL_BG,
                            );
                            pill_badge(
                                ui,
                                &format_bytes(world.size_bytes),
                                VoxPalette::ACCENT_AMBER,
                                VoxPalette::ACCENT_AMBER_BG,
                            );
                            if let Some(biome) = world.meta.start_biome {
                                let c = biome_category_color(biome.category());
                                pill_badge(
                                    ui,
                                    biome.display_name(),
                                    c,
                                    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 34),
                                );
                            }
                        });
                        ui.label(
                            egui::RichText::new(format!(
                                "Carpeta: {} • Chunks delta: {} ({} archivos) • Modo: {} • Hora: {:02.0}h • Pos ({:.0}, {:.0}, {:.0})",
                                world.folder_name,
                                world.meta.modified_chunks,
                                world.chunk_files,
                                if world.meta.walk_mode { "Físicas" } else { "Vuelo" },
                                world.meta.time_of_day.rem_euclid(24.0),
                                world.meta.player_pos[0],
                                world.meta.player_pos[1],
                                world.meta.player_pos[2]
                            ))
                            .size(11.5)
                            .color(VoxPalette::TEXT_MUTED),
                        );
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let confirming =
                            self.pending_delete_folder.as_deref() == Some(&world.folder_name);
                        if confirming {
                            let confirm_btn = egui::Button::new(
                                egui::RichText::new("Confirmar borrado")
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(VoxPalette::DANGER_BG)
                            .stroke(Stroke::new(1.0_f32, VoxPalette::DANGER));
                            if ui.add(confirm_btn).clicked() {
                                action_delete = Some(world.folder_name.clone());
                            }
                            if ui.small_button("Cancelar").clicked() {
                                self.pending_delete_folder = None;
                            }
                        } else if ui.button("🗑 Eliminar").clicked() {
                            self.pending_delete_folder = Some(world.folder_name.clone());
                        }

                        if ui.button("Seleccionar").clicked() {
                            action_select = Some((
                                world.folder_name.clone(),
                                world.meta.seed,
                                world.meta.start_biome,
                            ));
                        }

                        let play_btn = egui::Button::new(
                            egui::RichText::new("▶ Jugar")
                                .strong()
                                .color(VoxPalette::BG_DEEP),
                        )
                        .fill(VoxPalette::ACCENT_AMBER)
                        .stroke(Stroke::NONE);
                        if ui
                            .add_enabled(self.running_client.is_none(), play_btn)
                            .clicked()
                        {
                            action_play = Some((
                                world.folder_name.clone(),
                                world.meta.seed,
                                world.meta.start_biome,
                            ));
                        }
                    });
                });
            });
            ui.add_space(6.0);
        }

        if let Some((folder, seed, biome)) = action_select {
            self.prefs.world_name = folder;
            self.prefs.seed = seed;
            self.seed_input = seed.to_string();
            self.prefs.start_biome = biome;
            self.active_tab = LauncherTab::Play;
        }
        if let Some((folder, seed, biome)) = action_play {
            self.launch_world(folder, seed, biome);
        }
        if let Some(folder) = action_delete {
            match delete_world(&self.paths.saves, &folder) {
                Ok(()) => {
                    self.push_log(LogLevel::System, format!("Mundo '{folder}' eliminado."));
                    self.pending_delete_folder = None;
                    self.worlds = scan_worlds(&self.paths.saves);
                }
                Err(err) => {
                    self.push_log(
                        LogLevel::Error,
                        format!("No se pudo eliminar '{folder}': {err}"),
                    );
                }
            }
        }
    }

    fn draw_storage_tab(&mut self, ui: &mut egui::Ui) {
        let is_running = self.running_client.is_some();

        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("ALMACENAMIENTO AISLADO RUST")
                    .size(18.0)
                    .strong()
                    .color(VoxPalette::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let refresh_btn = egui::Button::new(if self.audit_in_progress {
                    "⏳ Escaneando..."
                } else {
                    "🔄 Refrescar auditoría"
                });
                if ui.add_enabled(!self.audit_in_progress, refresh_btn).clicked() {
                    self.trigger_disk_audit();
                }

                let clean_btn = egui::Button::new(
                    egui::RichText::new("🧹 Limpiar target/")
                        .strong()
                        .color(if is_running {
                            VoxPalette::TEXT_MUTED
                        } else {
                            Color32::WHITE
                        }),
                )
                .fill(if is_running {
                    VoxPalette::BG_CARD
                } else {
                    VoxPalette::DANGER_BG
                })
                .stroke(Stroke::new(
                    1.0_f32,
                    if is_running {
                        VoxPalette::BORDER_SUBTLE
                    } else {
                        VoxPalette::DANGER
                    },
                ));

                let clean_resp = ui
                    .add_enabled(!is_running && !self.audit_in_progress, clean_btn)
                    .on_disabled_hover_text(
                        "Deshabilitado mientras Vox Engine está en ejecución o escaneando.",
                    );
                if clean_resp.clicked() {
                    match clean_target_dir(&self.rust_root) {
                        Ok(res) => {
                            let mut msg = format!(
                                "Intermedios de target/ limpiados: {} liberados ({} binarios preservados",
                                format_bytes(res.freed_bytes),
                                res.preserved_bins
                            );
                            if res.skipped_locked > 0 {
                                msg.push_str(&format!(
                                    ", {} bloqueados omitidos",
                                    res.skipped_locked
                                ));
                            }
                            msg.push_str(").");
                            self.storage_status_msg = Some((msg.clone(), VoxPalette::SUCCESS));
                            self.push_log(LogLevel::System, msg);
                            self.client_binary = locate_vox_client(&self.rust_root);
                            self.trigger_disk_audit();
                        }
                        Err(err) => {
                            let msg = format!("Error al limpiar target/: {err}");
                            self.storage_status_msg = Some((msg.clone(), VoxPalette::DANGER));
                            self.push_log(LogLevel::Error, msg);
                        }
                    }
                }
            });
        });

        if let Some((msg, col)) = &self.storage_status_msg {
            ui.add_space(6.0);
            ui.label(egui::RichText::new(msg).color(*col).strong());
        }

        ui.add_space(10.0);

        let Some(report) = &self.disk_report else {
            card_frame().show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(28.0);
                    ui.label("Auditando C:\\VoxRust\\ y .vox-data...");
                    ui.add_space(28.0);
                });
            });
            return;
        };

        // Resumen + Barra apilada visual
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("TOTAL RUST AISLADO (C:\\VoxRust)")
                            .size(11.0)
                            .strong()
                            .color(VoxPalette::TEXT_MUTED),
                    );
                    ui.label(
                        egui::RichText::new(format_bytes(report.total_rust_bytes))
                            .size(22.0)
                            .strong()
                            .color(VoxPalette::ACCENT_AMBER),
                    );
                });
                ui.add_space(28.0);
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("DATOS PORTABLES (.vox-data)")
                            .size(11.0)
                            .strong()
                            .color(VoxPalette::TEXT_MUTED),
                    );
                    ui.label(
                        egui::RichText::new(format_bytes(report.total_vox_data_bytes))
                            .size(22.0)
                            .strong()
                            .color(VoxPalette::ACCENT_TEAL),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if report.hygiene_clean {
                        pill_badge(
                            ui,
                            "✓ HIGIENE PERFECTA (0 FUGAS)",
                            VoxPalette::SUCCESS,
                            Color32::from_rgba_unmultiplied(16, 84, 58, 190),
                        );
                    } else {
                        pill_badge(
                            ui,
                            "⚠ FUGA DETECTADA EN %USERPROFILE% / target",
                            VoxPalette::DANGER,
                            VoxPalette::DANGER_BG,
                        );
                    }
                });
            });

            ui.add_space(10.0);
            draw_storage_stacked_bar(ui, report);
        });

        ui.add_space(10.0);

        // Tabla de directorios auditados
        card_frame().show(ui, |ui| {
            ui.label(
                egui::RichText::new("DESGLOSE DE COMPONENTES")
                    .size(11.5)
                    .strong()
                    .color(VoxPalette::ACCENT_TEAL),
            );
            ui.add_space(8.0);

            egui::Grid::new("vox_disk_audit_table")
                .num_columns(4)
                .striped(true)
                .spacing(Vec2::new(16.0, 8.0))
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("Componente").strong());
                    ui.label(egui::RichText::new("Estado").strong());
                    ui.label(egui::RichText::new("Tamaño").strong());
                    ui.label(egui::RichText::new("Ruta").strong());
                    ui.end_row();

                    for entry in &report.entries {
                        ui.horizontal(|ui| {
                            let (dot, _) =
                                ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                            ui.painter().circle_filled(dot.center(), 4.5, entry.color);
                            ui.label(&entry.label);
                        });

                        match (entry.category, entry.exists) {
                            (AuditCategory::HygieneLeak, false) => {
                                pill_badge(
                                    ui,
                                    "✓ No existe",
                                    VoxPalette::SUCCESS,
                                    Color32::from_rgba_unmultiplied(16, 84, 58, 160),
                                );
                            }
                            (AuditCategory::HygieneLeak, true) => {
                                pill_badge(
                                    ui,
                                    "⚠ Detectado",
                                    VoxPalette::DANGER,
                                    VoxPalette::DANGER_BG,
                                );
                            }
                            (_, true) => {
                                pill_badge(
                                    ui,
                                    &format!("{} archivos", entry.files),
                                    VoxPalette::TEXT_PRIMARY,
                                    VoxPalette::BG_INPUT,
                                );
                            }
                            (_, false) => {
                                pill_badge(
                                    ui,
                                    "Ausente",
                                    VoxPalette::TEXT_MUTED,
                                    VoxPalette::BG_INPUT,
                                );
                            }
                        }

                        ui.label(
                            egui::RichText::new(format_bytes(entry.bytes))
                                .monospace()
                                .strong(),
                        );

                        ui.label(
                            egui::RichText::new(entry.path.display().to_string())
                                .monospace()
                                .size(11.0)
                                .color(VoxPalette::TEXT_MUTED),
                        );
                        ui.end_row();
                    }
                });
        });
    }

    fn draw_console_tab(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("CONSOLA Y LOGS EN VIVO")
                    .size(18.0)
                    .strong()
                    .color(VoxPalette::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("📋 Copiar Logs").clicked() {
                    let full_text = self
                        .logs
                        .iter()
                        .map(|l| {
                            format!(
                                "[{:06.1}s] [{}] {}",
                                l.elapsed_sec,
                                log_level_tag(l.level),
                                l.message
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    ctx.copy_text(full_text);
                    self.status_banner = Some((
                        "Logs copiados al portapapeles.".to_string(),
                        VoxPalette::ACCENT_TEAL,
                    ));
                }
                if ui.button("🗑 Limpiar").clicked() {
                    self.logs.clear();
                }
                ui.checkbox(&mut self.console_auto_scroll, "Auto-scroll");
            });
        });

        ui.add_space(8.0);

        egui::Frame::new()
            .fill(VoxPalette::BG_INPUT)
            .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                let avail_h = ui.available_height().max(340.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_launcher_console_scroll")
                    .max_height(avail_h)
                    .stick_to_bottom(self.console_auto_scroll)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.logs.is_empty() {
                            ui.label(
                                egui::RichText::new("Sin salida todavía. Lanza Vox para ver stdout/stderr en tiempo real.")
                                    .monospace()
                                    .color(VoxPalette::TEXT_MUTED),
                            );
                            return;
                        }
                        for line in &self.logs {
                            let color = match line.level {
                                LogLevel::System => VoxPalette::ACCENT_TEAL,
                                LogLevel::Stdout => VoxPalette::TEXT_PRIMARY,
                                LogLevel::Stderr => VoxPalette::ACCENT_AMBER,
                                LogLevel::Error => VoxPalette::DANGER,
                            };
                            ui.label(
                                egui::RichText::new(format!(
                                    "[{:06.1}s] [{}] {}",
                                    line.elapsed_sec,
                                    log_level_tag(line.level),
                                    line.message
                                ))
                                .monospace()
                                .size(12.0)
                                .color(color),
                            );
                        }
                    });
            });
    }
}

impl eframe::App for VoxLauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background_tasks();

        if self.running_client.is_some() || self.audit_in_progress {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }

        self.draw_sidebar(ctx);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(VoxPalette::BG_DEEP)
                    .inner_margin(egui::Margin::same(22)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("vox_launcher_main_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.active_tab {
                        LauncherTab::Play => self.draw_play_tab(ui),
                        LauncherTab::Graphics => self.draw_graphics_tab(ui),
                        LauncherTab::Worlds => self.draw_worlds_tab(ui),
                        LauncherTab::Storage => self.draw_storage_tab(ui),
                        LauncherTab::Console => self.draw_console_tab(ctx, ui),
                    });
            });
    }
}

fn draw_hero_banner(ui: &mut egui::Ui, client_bin: Option<&ClientBinaryLocation>) {
    let desired = Vec2::new(ui.available_width().max(480.0), 132.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();

    // Fondo degradado por bandas horizontales (obsidiana -> horizonte teal nocturno)
    painter.rect_filled(rect, CornerRadius::same(12), Color32::from_rgb(13, 21, 33));
    let bands = 10;
    for i in 0..bands {
        let t = i as f32 / bands as f32;
        let y0 = rect.min.y + t * rect.height();
        let y1 = rect.min.y + ((i + 1) as f32 / bands as f32) * rect.height();
        let col = Color32::from_rgba_unmultiplied(
            (16.0 + t * 14.0) as u8,
            (32.0 + t * 52.0) as u8,
            (46.0 + t * 44.0) as u8,
            (55.0 + t * 75.0) as u8,
        );
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(rect.min.x, y0), Pos2::new(rect.max.x, y1)),
            CornerRadius::ZERO,
            col,
        );
    }

    // Silueta estilizada de terreno voxel a la derecha
    let blocks = [
        (0.0, 26.0, 24.0, Color32::from_rgba_unmultiplied(45, 212, 191, 48)),
        (24.0, 44.0, 24.0, Color32::from_rgba_unmultiplied(45, 212, 191, 70)),
        (48.0, 62.0, 24.0, Color32::from_rgba_unmultiplied(245, 184, 65, 82)),
        (72.0, 38.0, 24.0, Color32::from_rgba_unmultiplied(45, 212, 191, 62)),
        (96.0, 52.0, 24.0, Color32::from_rgba_unmultiplied(45, 212, 191, 88)),
        (120.0, 74.0, 24.0, Color32::from_rgba_unmultiplied(245, 184, 65, 92)),
        (144.0, 34.0, 24.0, Color32::from_rgba_unmultiplied(45, 212, 191, 54)),
    ];
    let right_base = rect.max.x - 186.0;
    for (ox, h, w, col) in blocks {
        let b_rect = Rect::from_min_max(
            Pos2::new(right_base + ox, rect.max.y - h - 8.0),
            Pos2::new(right_base + ox + w - 3.0, rect.max.y - 8.0),
        );
        painter.rect_filled(b_rect, CornerRadius::same(4), col);
        painter.rect_stroke(
            b_rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, Color32::from_white_alpha(32)),
            StrokeKind::Inside,
        );
    }

    painter.rect_stroke(
        rect,
        CornerRadius::same(12),
        Stroke::new(1.2_f32, VoxPalette::ACCENT_TEAL.gamma_multiply(0.55)),
        StrokeKind::Inside,
    );

    // Texto principal
    painter.text(
        Pos2::new(rect.min.x + 22.0, rect.min.y + 22.0),
        Align2::LEFT_TOP,
        "VOX ENGINE",
        FontId::proportional(30.0),
        VoxPalette::TEXT_PRIMARY,
    );
    painter.text(
        Pos2::new(rect.min.x + 22.0, rect.min.y + 60.0),
        Align2::LEFT_TOP,
        "Pure Rust  •  Vulkan / wgpu  •  Ray-Traced Sun Shadows & Probe RTGI  •  24 Biomes",
        FontId::proportional(13.0),
        VoxPalette::ACCENT_TEAL,
    );

    let bin_text = match client_bin {
        Some(bin) => format!("Binario ({}): {}", bin.build_kind, bin.path.display()),
        None => "Binario vox-client.exe no detectado aún (compila con cargo build --release -p vox-client)".to_string(),
    };
    painter.text(
        Pos2::new(rect.min.x + 22.0, rect.max.y - 22.0),
        Align2::LEFT_BOTTOM,
        bin_text,
        FontId::monospace(11.0),
        VoxPalette::TEXT_SECONDARY,
    );
}

fn draw_storage_stacked_bar(ui: &mut egui::Ui, report: &DiskAuditReport) {
    let desired = Vec2::new(ui.available_width().max(300.0), 18.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();

    painter.rect_filled(rect, CornerRadius::same(6), VoxPalette::BG_INPUT);
    let total: u64 = report
        .entries
        .iter()
        .filter(|e| e.category != AuditCategory::HygieneLeak)
        .map(|e| e.bytes)
        .sum::<u64>()
        .max(1);

    let mut cursor_x = rect.min.x;
    for entry in report
        .entries
        .iter()
        .filter(|e| e.category != AuditCategory::HygieneLeak && e.bytes > 0)
    {
        let frac = entry.bytes as f64 / total as f64;
        let seg_w = (frac * rect.width() as f64).max(3.0) as f32;
        let end_x = (cursor_x + seg_w).min(rect.max.x);
        let seg_rect = Rect::from_min_max(
            Pos2::new(cursor_x, rect.min.y),
            Pos2::new(end_x, rect.max.y),
        );
        painter.rect_filled(seg_rect, CornerRadius::same(3), entry.color);
        cursor_x = end_x;
    }

    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE),
        StrokeKind::Inside,
    );
}

fn log_level_tag(level: LogLevel) -> &'static str {
    match level {
        LogLevel::System => "SYS",
        LogLevel::Stdout => "OUT",
        LogLevel::Stderr => "ERR",
        LogLevel::Error => "FAIL",
    }
}

fn random_seed(prev: u64) -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let mut x = prev ^ nanos ^ 0x517c_c1b7_2722_0a95;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x % 999_999_999).max(1)
}

fn resolve_project_root() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir()
        && (cwd.join("Cargo.toml").is_file() || cwd.join(".vox-data").is_dir())
    {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join("Cargo.toml").is_file() {
                return ancestor.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_rust_root() -> PathBuf {
    if let Ok(target) = std::env::var("CARGO_TARGET_DIR") {
        let path = PathBuf::from(target);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            return parent.to_path_buf();
        }
    }
    PathBuf::from(DEFAULT_RUST_ROOT)
}

fn run_smoke_test(project_root: &Path, rust_root: &Path) -> Result<(), String> {
    let paths = PortablePaths::from_root(project_root.join(".vox-data"));
    paths
        .ensure_dirs()
        .map_err(|e| format!("ensure_dirs falló: {e}"))?;

    let settings_path = GameSettings::default_settings_path(&paths);
    let settings = GameSettings::load_or_default(&settings_path);
    let worlds = scan_worlds(&paths.saves);
    let report = run_disk_audit(rust_root, project_root);
    let client = locate_vox_client(rust_root);

    tracing::info!(
        "[LAUNCHER SMOKE TEST OK] Preset={} | RenderDist={} | MSAA={}x | Mundos={} | RustTotal={} (target={}) | VoxData={} | HigieneLimpia={} | Cliente={}",
        settings.graphics.preset.display_name(),
        settings.graphics.render_distance_chunks,
        settings.graphics.msaa_samples,
        worlds.len(),
        format_bytes(report.total_rust_bytes),
        format_bytes(report.target_bytes()),
        format_bytes(report.total_vox_data_bytes),
        report.hygiene_clean,
        client
            .as_ref()
            .map(|c| format!("{} ({})", c.build_kind, c.path.display()))
            .unwrap_or_else(|| "no compilado".to_string()),
    );
    Ok(())
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("info".parse().unwrap())
                .add_directive("wgpu_core=error".parse().unwrap())
                .add_directive("wgpu_hal=error".parse().unwrap()),
        )
        .init();

    let project_root = resolve_project_root();
    let rust_root = resolve_rust_root();

    if std::env::args().any(|arg| arg == "--smoke-test") {
        if let Err(err) = run_smoke_test(&project_root, &rust_root) {
            tracing::error!("[LAUNCHER SMOKE TEST FAIL] {err}");
            std::process::exit(1);
        }
        return;
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Vox Launcher — Vox Engine v2")
            .with_inner_size([1080.0, 680.0])
            .with_min_inner_size([920.0, 580.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    let res = eframe::run_native(
        "Vox Launcher",
        options,
        Box::new(move |cc| {
            apply_vox_theme(&cc.egui_ctx);
            Ok(Box::new(VoxLauncherApp::new(project_root, rust_root)))
        }),
    );

    if let Err(err) = res {
        tracing::error!("Error al iniciar eframe (wgpu): {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_create_scan_and_delete_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "vox_launcher_worlds_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let saves = tmp.join("saves");

        let created = create_world(
            &saves,
            "My Birch Valley!",
            777_888,
            Some(BiomeId::CherryBlossomSanctuary),
        )
        .expect("create world");
        assert_eq!(created.folder_name, "My-Birch-Valley");
        assert!(created.size_bytes > 0);

        // Simular un archivo chunk delta dentro del mundo
        std::fs::write(created.path.join("chunks").join("c_0_0_0.voxc"), [42u8; 512])
            .expect("write mock chunk");

        let scanned = scan_worlds(&saves);
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].meta.name, "My Birch Valley!");
        assert_eq!(scanned[0].meta.seed, 777_888);
        assert_eq!(
            scanned[0].meta.start_biome,
            Some(BiomeId::CherryBlossomSanctuary)
        );
        assert_eq!(scanned[0].chunk_files, 1);
        assert!(scanned[0].size_bytes >= 512);

        // Protección contra path traversal
        assert!(delete_world(&saves, "../escape").is_err());

        delete_world(&saves, &created.folder_name).expect("delete world");
        assert!(scan_worlds(&saves).is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn disk_audit_measures_and_cleans_target_preserving_executables() {
        let tmp = std::env::temp_dir().join(format!(
            "vox_launcher_audit_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let rust_root = tmp.join("rust");
        let project_root = tmp.join("proj");

        let debug_deps = rust_root.join("target").join("debug").join("deps");
        let debug_inc = rust_root.join("target").join("debug").join("incremental");
        let release_dir = rust_root.join("target").join("release");
        let release_fp = release_dir.join(".fingerprint");
        std::fs::create_dir_all(&debug_deps).unwrap();
        std::fs::create_dir_all(&debug_inc).unwrap();
        std::fs::create_dir_all(&release_fp).unwrap();
        std::fs::create_dir_all(rust_root.join("cargo")).unwrap();
        std::fs::create_dir_all(project_root.join(".vox-data").join("config")).unwrap();

        // Intermedios de compilación que deben eliminarse (2048 + 512 + 256 = 2816 B)
        std::fs::write(debug_deps.join("libfoo.rlib"), vec![1u8; 2048]).unwrap();
        std::fs::write(debug_inc.join("session.bin"), vec![3u8; 512]).unwrap();
        std::fs::write(release_fp.join("hash.json"), vec![4u8; 256]).unwrap();

        // Ejecutables que deben preservarse intactos (500 + 600 + 300 = 1400 B)
        let launcher_exe = release_dir.join("vox-launcher.exe");
        let client_exe = release_dir.join("vox-client.exe");
        let custom_exe = rust_root.join("target").join("debug").join("running-self.exe");
        std::fs::write(&launcher_exe, vec![9u8; 500]).unwrap();
        std::fs::write(&client_exe, vec![8u8; 600]).unwrap();
        std::fs::write(&custom_exe, vec![7u8; 300]).unwrap();

        std::fs::write(rust_root.join("cargo").join("index.dat"), vec![2u8; 1024]).unwrap();
        std::fs::write(
            project_root.join(".vox-data").join("config").join("settings.toml"),
            b"test",
        )
        .unwrap();

        let report = run_disk_audit(&rust_root, &project_root);
        assert_eq!(report.target_bytes(), 2816 + 1400);
        assert_eq!(report.total_rust_bytes, 2816 + 1400 + 1024);
        assert_eq!(report.total_vox_data_bytes, 4);

        let res = crate::disk_audit::clean_target_dir_preserving(
            &rust_root,
            std::slice::from_ref(&custom_exe),
        )
        .expect("clean target preserving executables");
        assert_eq!(res.freed_bytes, 2816);
        assert_eq!(res.preserved_bins, 3);
        assert_eq!(res.skipped_locked, 0);

        assert!(launcher_exe.is_file(), "vox-launcher.exe must survive");
        assert!(client_exe.is_file(), "vox-client.exe must survive");
        assert!(custom_exe.is_file(), "current_exe must survive");
        assert!(!debug_deps.exists(), "deps/ should be removed");
        assert!(!debug_inc.exists(), "incremental/ should be removed");
        assert!(!release_fp.exists(), ".fingerprint/ should be removed");

        let report_after = run_disk_audit(&rust_root, &project_root);
        assert_eq!(report_after.target_bytes(), 1400);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn format_bytes_formats_all_scales() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MB");
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3.00 GB");
    }

    #[test]
    fn sanitize_world_name_guards_empty_and_invalid_chars() {
        assert_eq!(sanitize_world_folder_name("  "), "vox-world");
        assert_eq!(sanitize_world_folder_name("../bad/name"), "bad_name");
        assert_eq!(sanitize_world_folder_name("Valle Dorado 2026"), "Valle-Dorado-2026");
    }
}
