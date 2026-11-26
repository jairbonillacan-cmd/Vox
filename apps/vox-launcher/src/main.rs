//! Vox Launcher — Lanzador nativo de aventura voxel en Pure Rust (`eframe 0.31` sobre `wgpu`).
//!
//! Funcionalidades:
//! - Pestaña **Jugar**: Paisaje animado de pradera voxel soleada, emblema 3D "VOX", presets universales
//!   (desde portátiles con GPU integrada hasta RX 9060 XT Extremo) y Launch Dock de piedra y pasto.
//! - Pestaña **Mundos**: Tarjetas visuales con emblema de bioma, semilla, tamaño, jugar, crear y borrado seguro en 2 pasos.
//! - Pestaña **Gráficos**: Editor compartido 1:1 con `.vox-data/config/settings.toml` y menú `ESC`.
//! - Pestaña **Disco Rust**: Auditoría visual de `C:\VoxRust\*`, verificación de cero fugas y limpieza segura de `target/`.
//! - Pestaña **Consola**: Pergamino de piedra tallada con captura en vivo de stdout/stderr de `vox-client.exe`.
//! - Flags CLI: `--smoke-test` (headless rápido), `--capture-preview <ruta.png>` y `--tab <nombre>`.

mod art;
mod disk_audit;
mod process;
mod worlds;

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use egui::{Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Stroke, StrokeKind, Vec2};
use serde::{Deserialize, Serialize};
use vox_core::{BiomeId, GameSettings, GraphicsPreset, GraphicsSettings, PortablePaths, WorldLaunchArgs};
use vox_ui::theme::biome_signature_voxel;
use vox_ui::{
    draw_graphics_settings_editor, grass_crest_texture, paint_voxel_icon, parse_seed_or_hash,
    vox_nature_checkbox, vox_nature_slider, vox_section_header,
};

use crate::art::{
    BIOME_CATEGORY_ORDER, LauncherArt, MeadowPalette, SidebarIconKind, apply_launcher_meadow_theme,
    biome_category_es, draw_carved_stone_card, draw_grass_section_header, grass_action_button,
    hero_grass_play_button, meadow_badge, natural_biome_color, oak_button, oak_icon_button,
    paint_animated_meadow_overlay, paint_bevel_border, paint_oak_sidebar_background,
    paint_tiled_grass_trim, save_color_image_png, sidebar_nav_plaque, terracotta_button,
};
use crate::disk_audit::{
    AuditCategory, DiskAuditReport, clean_target_dir, format_bytes, run_disk_audit,
};
use crate::process::{
    ClientBinaryLocation, LogLevel, LogLine, RunningClient, locate_vox_client, spawn_vox_client,
};
use crate::worlds::{
    SavedWorldEntry, create_world, delete_world, sanitize_world_folder_name, scan_worlds,
};

const DEFAULT_RUST_ROOT: &str = r"C:\VoxRust";
const MAX_LOG_LINES: usize = 1_500;
const SIDEBAR_WIDTH: f32 = 208.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LauncherTab {
    Play,
    Worlds,
    Graphics,
    Storage,
    Console,
}

impl LauncherTab {
    const ALL: [Self; 5] = [
        Self::Play,
        Self::Worlds,
        Self::Graphics,
        Self::Storage,
        Self::Console,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Play => "Jugar",
            Self::Worlds => "Mundos",
            Self::Graphics => "Gráficos",
            Self::Storage => "Disco Rust",
            Self::Console => "Consola",
        }
    }

    const fn icon_kind(self) -> SidebarIconKind {
        match self {
            Self::Play => SidebarIconKind::Play,
            Self::Worlds => SidebarIconKind::Worlds,
            Self::Graphics => SidebarIconKind::Graphics,
            Self::Storage => SidebarIconKind::Storage,
            Self::Console => SidebarIconKind::Console,
        }
    }

    fn parse_cli(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "play" | "jugar" => Some(Self::Play),
            "worlds" | "mundos" => Some(Self::Worlds),
            "graphics" | "graficos" => Some(Self::Graphics),
            "storage" | "disco" => Some(Self::Storage),
            "console" | "consola" => Some(Self::Console),
            _ => None,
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
            profile_name: preset_profile_label(GraphicsPreset::High).to_string(),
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

/// Etiqueta completa de perfil gráfico (orientada a rendimiento universal en cualquier equipo).
fn preset_profile_label(preset: GraphicsPreset) -> &'static str {
    match preset {
        GraphicsPreset::Low => "Bajo (Portátil / Máx. FPS)",
        GraphicsPreset::Medium => "Medio (Equilibrado)",
        GraphicsPreset::High => "Alto (RTGI)",
        GraphicsPreset::Ultra => "Ultra",
        GraphicsPreset::Extreme => "Extremo (RX 9060 XT)",
    }
}

/// Etiqueta compacta para la barra rápida sobre el paisaje hero.
fn preset_short_label(preset: GraphicsPreset) -> &'static str {
    match preset {
        GraphicsPreset::Low => "Bajo (Máx. FPS)",
        GraphicsPreset::Medium => "Medio",
        GraphicsPreset::High => "Alto (RTGI)",
        GraphicsPreset::Ultra => "Ultra",
        GraphicsPreset::Extreme => "Extremo",
    }
}

/// Descripción amigable de rendimiento universal para tooltips de preset.
fn preset_tooltip(preset: GraphicsPreset) -> &'static str {
    match preset {
        GraphicsPreset::Low => {
            "Portátil / GPU integrada: omite RTGI, sombras DDA, MSAA y bloom (0% costo GPU) para máximos FPS."
        }
        GraphicsPreset::Medium => {
            "Equilibrado: 2x MSAA, sombras solares DDA y Probe RTGI ligero para gran fluidez."
        }
        GraphicsPreset::High => {
            "Cinemático: 4x MSAA, sombras solares DDA, Probe RTGI completo y agua cristalina."
        }
        GraphicsPreset::Ultra => {
            "Alta distancia: 11 chunks, 4x MSAA y actualizaciones densas de iluminación global RTGI."
        }
        GraphicsPreset::Extreme => {
            "RX 9060 XT Extremo: 14 chunks, 256 pasos DDA y detalle máximo de horizonte."
        }
    }
}

/// Estado de captura automática de vista previa (`--capture-preview <ruta.png>`).
struct CapturePreviewState {
    output_path: PathBuf,
    frame_count: u32,
    requested: bool,
    saved: bool,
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

    // Arte procedural en caché (construido una sola vez, cero realojamientos por frame)
    art: LauncherArt,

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

    // Feedback general y reloj de animación
    status_banner: Option<(String, Color32)>,
    app_start: Instant,
    capture_preview: Option<CapturePreviewState>,
}

impl VoxLauncherApp {
    fn new(
        ctx: &egui::Context,
        project_root: PathBuf,
        rust_root: PathBuf,
        initial_tab: LauncherTab,
        capture_preview_path: Option<PathBuf>,
    ) -> Self {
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
        let art = LauncherArt::build(ctx);

        let capture_preview = capture_preview_path.map(|output_path| CapturePreviewState {
            output_path,
            frame_count: 0,
            requested: false,
            saved: false,
        });

        let mut app = Self {
            project_root,
            rust_root,
            paths,
            settings_path,
            prefs_path,
            settings,
            prefs,
            seed_input,
            active_tab: initial_tab,
            art,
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
            capture_preview,
        };

        app.push_log(
            LogLevel::System,
            format!(
                "Vox Launcher iniciado | Proyecto: {} | Entorno Rust: {}",
                app.project_root.display(),
                app.rust_root.display()
            ),
        );
        if let Some(bin) = &app.client_binary {
            app.push_log(
                LogLevel::System,
                format!("Cliente listo ({}): {}", bin.build_kind, bin.path.display()),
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

    fn apply_preset(&mut self, preset: GraphicsPreset) {
        let prev_time = self.settings.graphics.time_of_day;
        let prev_auto = self.settings.graphics.auto_day_cycle;
        let prev_fov = self.settings.graphics.fov_deg;
        self.settings.graphics = GraphicsSettings::from_preset(preset);
        self.settings.graphics.time_of_day = prev_time;
        self.settings.graphics.auto_day_cycle = prev_auto;
        self.settings.graphics.fov_deg = prev_fov;
        self.prefs.profile_name = preset_profile_label(preset).to_string();
        let _ = self.save_settings_and_prefs();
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
        while let Ok(line) = self.log_rx.try_recv() {
            self.logs.push(line);
            if self.logs.len() > MAX_LOG_LINES {
                self.logs.remove(0);
            }
        }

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

        if let Some(rx) = &self.audit_rx
            && let Ok(report) = rx.try_recv()
        {
            self.disk_report = Some(report);
            self.audit_in_progress = false;
            self.audit_rx = None;
        }
    }

    fn handle_capture_preview(&mut self, ctx: &egui::Context) {
        let Some(cap) = &mut self.capture_preview else {
            return;
        };
        if cap.saved {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        // Comprobar si ya llegó el evento Screenshot desde eframe/wgpu
        let screenshot_img = ctx.input(|i| {
            i.events.iter().find_map(|ev| match ev {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });

        if let Some(image) = screenshot_img {
            match save_color_image_png(&cap.output_path, &image) {
                Ok(()) => {
                    tracing::info!(
                        "[LAUNCHER PREVIEW SAVED] {} ({}x{})",
                        cap.output_path.display(),
                        image.width(),
                        image.height()
                    );
                }
                Err(err) => {
                    tracing::error!("[LAUNCHER PREVIEW FAIL] {err}");
                }
            }
            cap.saved = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        cap.frame_count = cap.frame_count.saturating_add(1);
        let waiting_for_audit =
            self.active_tab == LauncherTab::Storage && self.audit_in_progress && cap.frame_count < 90;
        if !cap.requested && cap.frame_count >= 6 && !waiting_for_audit {
            cap.requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        } else if cap.frame_count >= 150 {
            tracing::error!(
                "[LAUNCHER PREVIEW TIMEOUT] No se recibió captura tras {} frames.",
                cap.frame_count
            );
            cap.saved = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        ctx.request_repaint();
    }

    fn launch_world(&mut self, world_name: String, seed: u64, start_biome: Option<BiomeId>) {
        if self.running_client.is_some() {
            self.status_banner = Some((
                "Ya hay una partida de Vox en ejecución.".to_string(),
                MeadowPalette::SUN_GOLD,
            ));
            return;
        }

        self.prefs.world_name = sanitize_world_folder_name(&world_name);
        self.prefs.seed = seed;
        self.prefs.start_biome = start_biome;
        self.seed_input = seed.to_string();

        if let Err(err) = self.save_settings_and_prefs() {
            self.status_banner = Some((err.clone(), MeadowPalette::TERRACOTTA_TEXT));
            self.push_log(LogLevel::Error, err);
            return;
        }

        self.client_binary = locate_vox_client(&self.rust_root);
        let Some(binary) = self.client_binary.clone() else {
            let msg =
                "No se encontró vox-client.exe. Compílalo con `cargo build --release -p vox-client`."
                    .to_string();
            self.status_banner = Some((msg.clone(), MeadowPalette::TERRACOTTA_TEXT));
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
                    "Vox iniciado ({}, PID {}) — '{}'",
                    binary.build_kind, running.pid, running.world_name
                );
                self.status_banner = Some((msg, MeadowPalette::MOSS_TEXT));
                self.running_client = Some(running);
            }
            Err(err) => {
                let msg = format!("Error al lanzar {}: {err}", binary.path.display());
                self.status_banner = Some((msg.clone(), MeadowPalette::TERRACOTTA_TEXT));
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
            self.status_banner = Some(("Partida detenida.".to_string(), MeadowPalette::SUN_GOLD));
        }
    }

    // ========================================================================
    //  Barra Lateral de Roble Tallado y Pasto Colgante
    // ========================================================================

    fn draw_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("vox_launcher_oak_sidebar")
            .resizable(false)
            .exact_width(SIDEBAR_WIDTH)
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let full_rect = ui.max_rect();
                paint_oak_sidebar_background(ui.painter(), full_rect, &self.art.grass_trim);

                egui::Frame::NONE
                    .inner_margin(Margin {
                        left: 14,
                        right: 16,
                        top: 26,
                        bottom: 14,
                    })
                    .show(ui, |ui| {
                        // Emblema 3D Bloque de Pasto + Nombre VOX
                        ui.horizontal(|ui| {
                            let (emblem_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(44.0), egui::Sense::hover());
                            ui.painter().image(
                                self.art.grass_emblem.id(),
                                emblem_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );

                            ui.add_space(2.0);
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.add_space(3.0);
                                ui.label(
                                    egui::RichText::new("VOX")
                                        .size(21.0)
                                        .strong()
                                        .color(MeadowPalette::CREAM_TEXT),
                                );
                                ui.label(
                                    egui::RichText::new("Aventura Voxel")
                                        .size(11.5)
                                        .color(MeadowPalette::MOSS_TEXT),
                                );
                            });
                        });

                        ui.add_space(12.0);
                        // Separador tallado en madera
                        let (sep_rect, _) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width(), 4.0),
                            egui::Sense::hover(),
                        );
                        ui.painter().line_segment(
                            [
                                Pos2::new(sep_rect.min.x, sep_rect.center().y),
                                Pos2::new(sep_rect.max.x, sep_rect.center().y),
                            ],
                            Stroke::new(1.5_f32, MeadowPalette::OAK_BARK),
                        );
                        ui.painter().line_segment(
                            [
                                Pos2::new(sep_rect.min.x, sep_rect.center().y + 1.5),
                                Pos2::new(sep_rect.max.x, sep_rect.center().y + 1.5),
                            ],
                            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(140, 102, 64, 70)),
                        );
                        ui.add_space(10.0);

                        // Placas táctiles de navegación
                        for tab in LauncherTab::ALL {
                            let active = self.active_tab == tab;
                            let icon = self.art.tab_icon(tab.icon_kind());
                            if sidebar_nav_plaque(ui, icon, tab.label(), active).clicked() {
                                self.active_tab = tab;
                            }
                            ui.add_space(6.0);
                        }

                        // Medallón inferior compacto de piedra tallada anclado al pie del sidebar
                        let status_h = if self.running_client.is_some() {
                            98.0
                        } else {
                            76.0
                        };
                        let spacer_h = (ui.available_height() - status_h).max(12.0);
                        ui.add_space(spacer_h);

                        let (box_rect, _) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width(), status_h),
                            egui::Sense::hover(),
                        );
                        ui.painter().rect_filled(
                            box_rect,
                            CornerRadius::same(3),
                            MeadowPalette::STONE_DEEP,
                        );
                        paint_bevel_border(
                            ui.painter(),
                            box_rect,
                            MeadowPalette::OAK_BARK,
                            Color32::from_rgb(76, 56, 38),
                            MeadowPalette::OAK_BARK,
                            1.2,
                        );

                        let inner_box = box_rect.shrink2(Vec2::new(11.0, 9.0));
                        ui.scope_builder(egui::UiBuilder::new().max_rect(inner_box), |ui| {
                            if let Some(running) = &self.running_client {
                                let secs = running.started_at.elapsed().as_secs();
                                ui.horizontal(|ui| {
                                    let (dot, _) = ui.allocate_exact_size(
                                        Vec2::splat(9.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().circle_filled(
                                        dot.center(),
                                        4.0,
                                        MeadowPalette::GRASS_SUNLIT,
                                    );
                                    ui.label(
                                        egui::RichText::new("Jugando")
                                            .size(12.5)
                                            .strong()
                                            .color(MeadowPalette::MOSS_TEXT),
                                    );
                                });
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} ({}s)",
                                        running.world_name, secs
                                    ))
                                    .size(11.0)
                                    .color(MeadowPalette::PARCHMENT_TEXT),
                                );
                                ui.add_space(5.0);
                                if terracotta_button(ui, "Detener", true).clicked() {
                                    self.stop_running_client();
                                }
                            } else {
                                ui.horizontal(|ui| {
                                    let (dot, _) = ui.allocate_exact_size(
                                        Vec2::splat(9.0),
                                        egui::Sense::hover(),
                                    );
                                    let dot_col = if self.client_binary.is_some() {
                                        MeadowPalette::GRASS_BRIGHT
                                    } else {
                                        MeadowPalette::SUN_GOLD
                                    };
                                    ui.painter().circle_filled(dot.center(), 4.0, dot_col);
                                    let status_txt = match &self.client_binary {
                                        Some(bin) => format!("Listo ({})", bin.build_kind),
                                        None => "Sin compilar".to_string(),
                                    };
                                    ui.label(
                                        egui::RichText::new(status_txt)
                                            .size(12.0)
                                            .strong()
                                            .color(MeadowPalette::CREAM_TEXT),
                                    );
                                });
                                ui.add_space(2.0);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Calidad: {}",
                                        preset_short_label(self.settings.graphics.preset)
                                    ))
                                    .size(11.0)
                                    .color(MeadowPalette::PARCHMENT_TEXT),
                                );
                                let mode_tag = if !self.settings.graphics.probe_gi_enabled
                                    && !self.settings.graphics.rt_sun_shadows
                                {
                                    "Modo Ultra-Ligero"
                                } else if self.settings.graphics.probe_gi_enabled {
                                    "RTGI + Sombras DDA"
                                } else {
                                    "Sombras Solares DDA"
                                };
                                ui.label(
                                    egui::RichText::new(mode_tag)
                                        .size(10.5)
                                        .color(MeadowPalette::MUTED_EARTH),
                                );
                            }
                        });
                    });
            });
    }

    // ========================================================================
    //  Pestaña Principal "Jugar" — Paisaje Pradera Voxel + Launch Dock Pasto
    // ========================================================================

    fn draw_play_tab(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let hero_h = (avail.y * 0.61).clamp(320.0, 445.0);
        let dock_h = (avail.y - hero_h).max(228.0);

        // 1. Paisaje Hero a sangre completa (Pradera Voxel Soleada + Animación 60 FPS)
        let (hero_rect, _) =
            ui.allocate_exact_size(Vec2::new(avail.x, hero_h), egui::Sense::hover());

        {
            let p = ui.painter();
            // Ilustración pixel-art nítida cubriendo toda el área hero
            p.image(
                self.art.meadow_hero.id(),
                hero_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            // Animación en vivo: nubes voxel, destellos en el agua y polen dorado
            let anim_t = if self.capture_preview.is_some() {
                4.2
            } else {
                self.app_start.elapsed().as_secs_f32()
            };
            paint_animated_meadow_overlay(p, hero_rect, anim_t);

            // Emblema 3D Bloque de Pasto + Logotipo Pixel-Art "VOX" coronado con pasto
            let crest_pos = Pos2::new(hero_rect.min.x + 24.0, hero_rect.min.y + 18.0);
            let emblem_rect = Rect::from_min_size(crest_pos, Vec2::splat(66.0));
            p.image(
                self.art.grass_emblem.id(),
                emblem_rect.translate(Vec2::new(2.0, 3.0)),
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::from_black_alpha(110),
            );
            p.image(
                self.art.grass_emblem.id(),
                emblem_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            // Logotipo "VOX" tallado con pasto (relación ~150x57 escalada con nitidez)
            let title_size = Vec2::new(178.0, 68.0);
            let title_rect = Rect::from_min_size(
                Pos2::new(emblem_rect.max.x + 8.0, crest_pos.y - 2.0),
                title_size,
            );
            p.image(
                self.art.vox_title.id(),
                title_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            // Cinta de madera cálida bajo el título
            let ribbon_rect = Rect::from_min_size(
                Pos2::new(crest_pos.x + 4.0, emblem_rect.max.y + 6.0),
                Vec2::new(244.0, 24.0),
            );
            p.rect_filled(
                ribbon_rect,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(28, 20, 14, 198),
            );
            paint_bevel_border(
                p,
                ribbon_rect,
                Color32::from_rgba_unmultiplied(156, 120, 76, 160),
                MeadowPalette::OAK_BARK,
                MeadowPalette::OAK_BARK,
                1.0,
            );
            p.text(
                ribbon_rect.center(),
                Align2::CENTER_CENTER,
                "Explora 24 biomas en mundo abierto",
                FontId::proportional(12.0),
                MeadowPalette::CREAM_TEXT,
            );
        }

        // Placa flotante compacta en la esquina superior derecha (Mundo y Bioma activos)
        {
            let p = ui.painter();
            let biome_name = self
                .prefs
                .start_biome
                .map(|b| b.display_name())
                .unwrap_or("Pradera natural");
            let pill_text = format!("{}  •  {}", self.prefs.world_name, biome_name);
            let pill_font = FontId::proportional(12.5);
            let galley = p.layout_no_wrap(pill_text.clone(), pill_font.clone(), MeadowPalette::CREAM_TEXT);
            let pill_w = (galley.size().x + 48.0).clamp(150.0, 380.0);
            let pill_h = 30.0;
            let pill_rect = Rect::from_min_size(
                Pos2::new(hero_rect.max.x - 20.0 - pill_w, hero_rect.min.y + 18.0),
                Vec2::new(pill_w, pill_h),
            );
            p.rect_filled(
                pill_rect,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(28, 20, 14, 215),
            );
            paint_bevel_border(
                p,
                pill_rect,
                Color32::from_rgba_unmultiplied(150, 114, 72, 170),
                MeadowPalette::OAK_BARK,
                MeadowPalette::OAK_BARK,
                1.0,
            );
            let icon_rect = Rect::from_center_size(
                Pos2::new(pill_rect.min.x + 19.0, pill_rect.center().y),
                Vec2::splat(20.0),
            );
            if let Some(biome) = self.prefs.start_biome {
                paint_voxel_icon(ui.ctx(), p, icon_rect, biome_signature_voxel(biome));
            } else {
                p.image(
                    grass_crest_texture(ui.ctx()),
                    icon_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            p.text(
                Pos2::new(icon_rect.max.x + 7.0, pill_rect.center().y),
                Align2::LEFT_CENTER,
                pill_text,
                pill_font,
                MeadowPalette::CREAM_TEXT,
            );
        }

        // Barra flotante de Selector Rápido de Presets sobre la parte inferior de la pradera
        let preset_bar_rect = Rect::from_min_max(
            Pos2::new(hero_rect.min.x + 20.0, hero_rect.max.y - 54.0),
            Pos2::new(hero_rect.max.x - 20.0, hero_rect.max.y - 12.0),
        );
        ui.painter().rect_filled(
            preset_bar_rect,
            CornerRadius::same(3),
            Color32::from_rgba_unmultiplied(26, 20, 14, 218),
        );
        paint_bevel_border(
            ui.painter(),
            preset_bar_rect,
            Color32::from_rgba_unmultiplied(140, 108, 70, 155),
            MeadowPalette::OAK_BARK,
            MeadowPalette::OAK_BARK,
            1.2,
        );

        let mut picked_preset: Option<GraphicsPreset> = None;
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(preset_bar_rect.shrink2(Vec2::new(10.0, 5.0))),
            |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        egui::RichText::new("Calidad:")
                            .size(12.0)
                            .strong()
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    for preset in GraphicsPreset::ALL {
                        let selected = self.settings.graphics.preset == preset;
                        let resp = oak_button(ui, preset_short_label(preset), selected)
                            .on_hover_text(preset_tooltip(preset));
                        if resp.clicked() {
                            picked_preset = Some(preset);
                        }
                    }

                    if avail.x >= 740.0 {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let g = &self.settings.graphics;
                            let spec = if !g.probe_gi_enabled && !g.rt_sun_shadows {
                                format!("{} chunks • Ultra-Ligero", g.render_distance_chunks)
                            } else {
                                format!(
                                    "{}x MSAA • {} ch • {}",
                                    g.msaa_samples,
                                    g.render_distance_chunks,
                                    if g.probe_gi_enabled { "RTGI" } else { "DDA" }
                                )
                            };
                            ui.label(
                                egui::RichText::new(spec)
                                    .size(11.5)
                                    .strong()
                                    .color(MeadowPalette::SUN_GOLD),
                            );
                        });
                    }
                });
            },
        );
        if let Some(preset) = picked_preset {
            self.apply_preset(preset);
        }

        // 2. Launch Dock Inferior de Piedra Tallada Coronado con Pasto Colgante
        let (dock_rect, _) =
            ui.allocate_exact_size(Vec2::new(avail.x, dock_h), egui::Sense::hover());

        {
            let p = ui.painter();
            // Fondo de piedra cálida con sutil patrón de bloques tallados
            p.rect_filled(dock_rect, CornerRadius::ZERO, MeadowPalette::STONE_DARK);
            let brick_line = Color32::from_rgba_unmultiplied(16, 12, 9, 75);
            let brick_hi = Color32::from_rgba_unmultiplied(110, 92, 70, 18);
            let mut row_y = dock_rect.min.y + 38.0;
            let mut row_idx = 0usize;
            while row_y < dock_rect.max.y {
                p.line_segment(
                    [Pos2::new(dock_rect.min.x, row_y), Pos2::new(dock_rect.max.x, row_y)],
                    Stroke::new(1.0_f32, brick_line),
                );
                p.line_segment(
                    [
                        Pos2::new(dock_rect.min.x, row_y + 1.0),
                        Pos2::new(dock_rect.max.x, row_y + 1.0),
                    ],
                    Stroke::new(1.0_f32, brick_hi),
                );
                let offset = if row_idx.is_multiple_of(2) { 42.0 } else { 96.0 };
                let mut col_x = dock_rect.min.x + offset;
                while col_x < dock_rect.max.x {
                    p.line_segment(
                        [Pos2::new(col_x, row_y), Pos2::new(col_x, (row_y + 36.0).min(dock_rect.max.y))],
                        Stroke::new(1.0_f32, brick_line),
                    );
                    col_x += 116.0;
                }
                row_y += 36.0;
                row_idx += 1;
            }

            // Borde superior de tierra/roca + pasto pixel-art colgando sobre el dock
            p.line_segment(
                [dock_rect.left_top(), dock_rect.right_top()],
                Stroke::new(3.0_f32, MeadowPalette::OAK_BARK),
            );
            paint_tiled_grass_trim(
                p,
                &self.art.grass_trim,
                dock_rect.min.x,
                dock_rect.max.x,
                dock_rect.min.y - 5.0,
                22.0,
            );
        }

        // Contenido del Launch Dock en dos columnas limpias y equilibradas
        let inner_dock = Rect::from_min_max(
            Pos2::new(dock_rect.min.x + 22.0, dock_rect.min.y + 24.0),
            Pos2::new(dock_rect.max.x - 22.0, dock_rect.max.y - 16.0),
        );
        let split_gap = 20.0;
        let left_w = (inner_dock.width() * 0.59).clamp(360.0, 540.0);
        let left_rect = Rect::from_min_max(
            inner_dock.min,
            Pos2::new(inner_dock.min.x + left_w, inner_dock.max.y),
        );
        let right_rect = Rect::from_min_max(
            Pos2::new(left_rect.max.x + split_gap, inner_dock.min.y),
            inner_dock.max,
        );

        // Columna izquierda: Mundo, Semilla y Bioma Inicial (24 biomas agrupados)
        ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
            let v_pad = ((left_rect.height() - 188.0) * 0.45).max(2.0);
            ui.add_space(v_pad);
            draw_carved_stone_card(ui, |ui| {
                vox_section_header(ui, "Tu Aventura");
                ui.add_space(4.0);
                egui::Grid::new("vox_launch_dock_grid")
                    .num_columns(2)
                    .spacing(Vec2::new(14.0, 9.0))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new("Mundo")
                                .strong()
                                .color(MeadowPalette::PARCHMENT_TEXT),
                        );
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.prefs.world_name)
                                    .desired_width(185.0)
                                    .hint_text("vox-world"),
                            );
                            if !self.worlds.is_empty() {
                                egui::ComboBox::from_id_salt("vox_dock_saved_worlds")
                                    .width(120.0)
                                    .selected_text("Guardados...")
                                    .show_ui(ui, |ui| {
                                        for w in &self.worlds {
                                            if ui
                                                .selectable_label(
                                                    self.prefs.world_name == w.folder_name,
                                                    format!("{} ({})", w.meta.name, w.meta.seed),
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

                        ui.label(
                            egui::RichText::new("Semilla")
                                .strong()
                                .color(MeadowPalette::PARCHMENT_TEXT),
                        );
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.seed_input)
                                    .desired_width(185.0)
                                    .hint_text("2026"),
                            );
                            if oak_icon_button(ui, &self.art.dice_icon, "Generar semilla aleatoria")
                                .clicked()
                            {
                                let next = random_seed(self.prefs.seed);
                                self.prefs.seed = next;
                                self.seed_input = next.to_string();
                            }
                        });
                        ui.end_row();

                        ui.label(
                            egui::RichText::new("Bioma inicial")
                                .strong()
                                .color(MeadowPalette::PARCHMENT_TEXT),
                        );
                        draw_grouped_biome_combobox(
                            ui,
                            "vox_play_grouped_biome",
                            265.0,
                            &mut self.prefs.start_biome,
                        );
                        ui.end_row();
                    });

                ui.add_space(7.0);
                if let Some(biome) = self.prefs.start_biome {
                    let col = natural_biome_color(biome.category());
                    ui.horizontal(|ui| {
                        let (icon_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(20.0), egui::Sense::hover());
                        paint_voxel_icon(
                            ui.ctx(),
                            ui.painter(),
                            icon_rect,
                            biome_signature_voxel(biome),
                        );
                        meadow_badge(
                            ui,
                            biome_category_es(biome.category()),
                            col,
                            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 36),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(biome.description())
                                    .size(11.5)
                                    .color(MeadowPalette::PARCHMENT_TEXT),
                            )
                            .truncate(),
                        );
                    });
                } else {
                    ui.label(
                        egui::RichText::new(
                            "Desactivar RTGI, sombras o bloom omite esos pases GPU (0% costo) para volar en cualquier PC.",
                        )
                        .size(11.0)
                        .color(MeadowPalette::MUTED_EARTH),
                    );
                }
            });
        });

        // Columna derecha: Botón Gigante 3D de Pasto Esmeralda "JUGAR" + estado
        let is_running = self.running_client.is_some();
        ui.scope_builder(egui::UiBuilder::new().max_rect(right_rect), |ui| {
            ui.vertical_centered(|ui| {
                let top_pad = ((right_rect.height() - 120.0) * 0.42).max(6.0);
                ui.add_space(top_pad);

                let btn_w = right_rect.width().clamp(210.0, 290.0);
                let play_resp =
                    hero_grass_play_button(ui, Vec2::new(btn_w, 72.0), is_running, !is_running);
                if play_resp.clicked() && !is_running {
                    let seed = parse_seed_or_hash(&self.seed_input, self.prefs.seed);
                    let world = self.prefs.world_name.clone();
                    let biome = self.prefs.start_biome;
                    self.launch_world(world, seed, biome);
                }

                ui.add_space(10.0);

                if is_running {
                    ui.horizontal(|ui| {
                        let sub_w = 186.0;
                        let pad = ((ui.available_width() - sub_w) * 0.5).max(0.0);
                        ui.add_space(pad);
                        if oak_button(ui, "Ver Consola", false).clicked() {
                            self.active_tab = LauncherTab::Console;
                        }
                        if terracotta_button(ui, "Detener", true).clicked() {
                            self.stop_running_client();
                        }
                    });
                } else if let Some((msg, col)) = &self.status_banner {
                    ui.label(
                        egui::RichText::new(msg)
                            .size(11.5)
                            .strong()
                            .color(*col),
                    );
                } else {
                    match &self.client_binary {
                        Some(bin) => {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Cliente {} listo  •  {}",
                                    bin.build_kind,
                                    preset_profile_label(self.settings.graphics.preset)
                                ))
                                .size(11.5)
                                .color(MeadowPalette::PARCHMENT_TEXT),
                            );
                        }
                        None => {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Falta compilar vox-client.exe")
                                        .size(11.5)
                                        .color(MeadowPalette::SUN_GOLD),
                                );
                                if oak_button(ui, "Detectar", false).clicked() {
                                    self.client_binary = locate_vox_client(&self.rust_root);
                                }
                            });
                        }
                    }
                }
            });
        });
    }

    // ========================================================================
    //  Pestaña "Mundos" — Tarjetas Visuales con Emblema de Bioma
    // ========================================================================

    fn draw_worlds_tab(&mut self, ui: &mut egui::Ui) {
        let mut refresh_clicked = false;
        draw_grass_section_header(
            ui,
            &self.art,
            SidebarIconKind::Worlds,
            "Mundos Guardados",
            &format!("Carpeta portable: {}", self.paths.saves.display()),
            |ui| {
                if oak_button(ui, "Refrescar", false).clicked() {
                    refresh_clicked = true;
                }
            },
        );
        if refresh_clicked {
            self.worlds = scan_worlds(&self.paths.saves);
            self.pending_delete_folder = None;
        }

        ui.add_space(12.0);

        // Formulario Crear Nuevo Mundo
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Crear Nuevo Mundo");
            ui.add_space(5.0);
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_world_name)
                        .desired_width(175.0)
                        .hint_text("Nombre del mundo"),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_world_seed)
                        .desired_width(120.0)
                        .hint_text("Semilla"),
                );
                if oak_icon_button(ui, &self.art.dice_icon, "Semilla aleatoria").clicked() {
                    let cur = parse_seed_or_hash(&self.new_world_seed, 2026);
                    self.new_world_seed = random_seed(cur).to_string();
                }

                draw_grouped_biome_combobox(
                    ui,
                    "vox_new_world_biome_grouped",
                    210.0,
                    &mut self.new_world_biome,
                );

                if grass_action_button(ui, "+ Crear Mundo", true).clicked() {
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

        ui.add_space(12.0);

        if self.worlds.is_empty() {
            draw_carved_stone_card(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(22.0);
                    ui.label(
                        egui::RichText::new("Todavía no hay mundos guardados en .vox-data/saves/")
                            .size(14.0)
                            .color(MeadowPalette::CREAM_TEXT),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(
                            "Crea un mundo arriba o pulsa JUGAR en la pestaña principal para comenzar tu aventura.",
                        )
                        .size(12.0)
                        .color(MeadowPalette::MUTED_EARTH),
                    );
                    ui.add_space(22.0);
                });
            });
            return;
        }

        let mut action_play: Option<(String, u64, Option<BiomeId>)> = None;
        let mut action_select: Option<(String, u64, Option<BiomeId>)> = None;
        let mut action_delete: Option<String> = None;

        for world in &self.worlds {
            draw_carved_stone_card(ui, |ui| {
                ui.horizontal(|ui| {
                    // Emblema visual pixel-art del bioma del mundo (48×48)
                    let (crest_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(48.0), egui::Sense::hover());
                    let crest = self.art.biome_crest(world.meta.start_biome);
                    ui.painter().image(
                        crest.id(),
                        crest_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    paint_bevel_border(
                        ui.painter(),
                        crest_rect,
                        MeadowPalette::OAK_LIGHT,
                        MeadowPalette::OAK_BARK,
                        MeadowPalette::OAK_BARK,
                        1.5,
                    );

                    ui.add_space(6.0);

                    ui.vertical(|ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(&world.meta.name)
                                    .size(15.5)
                                    .strong()
                                    .color(MeadowPalette::CREAM_TEXT),
                            );
                            meadow_badge(
                                ui,
                                &format!("Semilla {}", world.meta.seed),
                                MeadowPalette::MOSS_TEXT,
                                MeadowPalette::MOSS_DARK_BG,
                            );
                            meadow_badge(
                                ui,
                                &format_bytes(world.size_bytes),
                                MeadowPalette::SUN_GOLD,
                                MeadowPalette::SUN_GOLD_BG,
                            );
                            if let Some(biome) = world.meta.start_biome {
                                let c = natural_biome_color(biome.category());
                                meadow_badge(
                                    ui,
                                    biome.display_name(),
                                    c,
                                    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 34),
                                );
                            }
                        });
                        ui.add_space(2.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "Carpeta: {}  •  Chunks modificados: {} ({} archivos)  •  {}  •  {:02.0}:00h",
                                world.folder_name,
                                world.meta.modified_chunks,
                                world.chunk_files,
                                if world.meta.walk_mode {
                                    "Exploración"
                                } else {
                                    "Vuelo libre"
                                },
                                world.meta.time_of_day.rem_euclid(24.0),
                            ))
                            .size(11.5)
                            .color(MeadowPalette::MUTED_EARTH),
                        );
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let confirming =
                            self.pending_delete_folder.as_deref() == Some(&world.folder_name);
                        if confirming {
                            if terracotta_button(ui, "Confirmar", true).clicked() {
                                action_delete = Some(world.folder_name.clone());
                            }
                            if oak_button(ui, "Cancelar", false).clicked() {
                                self.pending_delete_folder = None;
                            }
                        } else if terracotta_button(ui, "Eliminar", true).clicked() {
                            self.pending_delete_folder = Some(world.folder_name.clone());
                        }

                        if oak_button(ui, "Elegir", false).clicked() {
                            action_select = Some((
                                world.folder_name.clone(),
                                world.meta.seed,
                                world.meta.start_biome,
                            ));
                        }

                        if grass_action_button(ui, "Jugar", self.running_client.is_none()).clicked()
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
            ui.add_space(8.0);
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

    // ========================================================================
    //  Pestaña "Gráficos" — Sincronizada 1:1 con settings.toml y Menú ESC
    // ========================================================================

    fn draw_graphics_tab(&mut self, ui: &mut egui::Ui) {
        let mut save_clicked = false;
        let mut reset_low_clicked = false;
        let mut reset_high_clicked = false;

        draw_grass_section_header(
            ui,
            &self.art,
            SidebarIconKind::Graphics,
            "Ajustes Gráficos y Jugabilidad",
            "Sincronizado 1:1 con .vox-data/config/settings.toml y el menú ESC",
            |ui| {
                if oak_button(ui, "Restablecer Alto", false).clicked() {
                    reset_high_clicked = true;
                }
                if oak_button(ui, "Modo Portátil", false).clicked() {
                    reset_low_clicked = true;
                }
                if grass_action_button(ui, "Guardar", true).clicked() {
                    save_clicked = true;
                }
            },
        );

        if reset_high_clicked {
            self.settings = GameSettings::default();
            self.prefs.profile_name = preset_profile_label(self.settings.graphics.preset).to_string();
            let _ = self.save_settings_and_prefs();
        }
        if reset_low_clicked {
            self.apply_preset(GraphicsPreset::Low);
        }
        if save_clicked {
            match self.save_settings_and_prefs() {
                Ok(()) => {
                    self.status_banner = Some((
                        "Ajustes guardados en settings.toml".to_string(),
                        MeadowPalette::MOSS_TEXT,
                    ));
                }
                Err(e) => {
                    self.status_banner = Some((e, MeadowPalette::TERRACOTTA_TEXT));
                }
            }
        }

        ui.add_space(10.0);

        let mut changed = draw_graphics_settings_editor(ui, &mut self.settings.graphics);

        ui.add_space(10.0);
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Controles y Cámara");
            ui.add_space(4.0);
            egui::Grid::new("vox_launcher_gameplay_grid")
                .num_columns(2)
                .min_col_width(220.0)
                .spacing(Vec2::new(22.0, 9.0))
                .show(ui, |ui| {
                    ui.label("Campo de Visión (FOV)");
                    if vox_nature_slider(
                        ui,
                        "vox_launcher_fov_slider",
                        &mut self.settings.graphics.fov_deg,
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
                        "vox_launcher_sens_slider",
                        &mut self.settings.gameplay.mouse_sensitivity,
                        0.1..=5.0,
                        Some(0.05),
                        |v| format!("{v:.2}x"),
                    )
                    .changed()
                    {
                        changed = true;
                    }
                    ui.end_row();

                    ui.label("Opciones al iniciar");
                    ui.horizontal_wrapped(|ui| {
                        if vox_nature_checkbox(
                            ui,
                            &mut self.settings.gameplay.start_in_walk_mode,
                            "Iniciar en Exploración (Físicas + Gancho)",
                        )
                        .changed()
                        {
                            changed = true;
                        }
                        if vox_nature_checkbox(
                            ui,
                            &mut self.settings.gameplay.invert_y,
                            "Invertir Eje Y",
                        )
                        .changed()
                        {
                            changed = true;
                        }
                        if vox_nature_checkbox(
                            ui,
                            &mut self.settings.gameplay.show_debug_hud,
                            "Mostrar HUD técnico (F3)",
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

    // ========================================================================
    //  Pestaña "Disco Rust" — Auditoría Visual de C:\VoxRust\ + Limpieza Segura
    // ========================================================================

    fn draw_storage_tab(&mut self, ui: &mut egui::Ui) {
        let is_running = self.running_client.is_some();
        let audit_busy = self.audit_in_progress;
        let mut trigger_refresh = false;
        let mut trigger_clean = false;

        draw_grass_section_header(
            ui,
            &self.art,
            SidebarIconKind::Storage,
            "Almacenamiento Aislado Rust",
            &format!("Entorno portable en {} — cero archivos fuera del directorio", self.rust_root.display()),
            |ui| {
                let refresh_lbl = if audit_busy {
                    "Escaneando..."
                } else {
                    "Refrescar"
                };
                if ui
                    .add_enabled_ui(!audit_busy, |ui| oak_button(ui, refresh_lbl, false))
                    .inner
                    .clicked()
                {
                    trigger_refresh = true;
                }

                let clean_resp = terracotta_button(
                    ui,
                    "Limpiar temporales de target/",
                    !is_running && !audit_busy,
                )
                .on_disabled_hover_text(
                    "Deshabilitado mientras Vox está en ejecución o escaneando disco.",
                );
                if clean_resp.clicked() {
                    trigger_clean = true;
                }
            },
        );

        if trigger_refresh {
            self.trigger_disk_audit();
        }
        if trigger_clean {
            match clean_target_dir(&self.rust_root) {
                Ok(res) => {
                    let mut msg = format!(
                        "Temporales de target/ limpiados: {} liberados ({} binarios preservados",
                        format_bytes(res.freed_bytes),
                        res.preserved_bins
                    );
                    if res.skipped_locked > 0 {
                        msg.push_str(&format!(", {} bloqueados omitidos", res.skipped_locked));
                    }
                    msg.push_str(").");
                    self.storage_status_msg = Some((msg.clone(), MeadowPalette::MOSS_TEXT));
                    self.push_log(LogLevel::System, msg);
                    self.client_binary = locate_vox_client(&self.rust_root);
                    self.trigger_disk_audit();
                }
                Err(err) => {
                    let msg = format!("Error al limpiar target/: {err}");
                    self.storage_status_msg = Some((msg.clone(), MeadowPalette::TERRACOTTA_TEXT));
                    self.push_log(LogLevel::Error, msg);
                }
            }
        }

        if let Some((msg, col)) = &self.storage_status_msg {
            ui.add_space(8.0);
            ui.label(egui::RichText::new(msg).color(*col).strong());
        }

        ui.add_space(12.0);

        let Some(report) = &self.disk_report else {
            draw_carved_stone_card(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(26.0);
                    ui.label(
                        egui::RichText::new("Analizando C:\\VoxRust\\ y .vox-data...")
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    ui.add_space(26.0);
                });
            });
            return;
        };

        // Tarjeta de resumen + barra segmentada natural
        draw_carved_stone_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Total Rust Aislado (C:\\VoxRust)")
                            .size(11.5)
                            .color(MeadowPalette::MUTED_EARTH),
                    );
                    ui.label(
                        egui::RichText::new(format_bytes(report.total_rust_bytes))
                            .size(23.0)
                            .strong()
                            .color(MeadowPalette::SUN_GOLD),
                    );
                });
                ui.add_space(28.0);
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Datos Portables (.vox-data)")
                            .size(11.5)
                            .color(MeadowPalette::MUTED_EARTH),
                    );
                    ui.label(
                        egui::RichText::new(format_bytes(report.total_vox_data_bytes))
                            .size(23.0)
                            .strong()
                            .color(MeadowPalette::MOSS_TEXT),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if report.hygiene_clean {
                        meadow_badge(
                            ui,
                            "Higiene Perfecta  ·  0 fugas",
                            MeadowPalette::GRASS_SUNLIT,
                            MeadowPalette::MOSS_DARK_BG,
                        );
                    } else {
                        meadow_badge(
                            ui,
                            "Fuga detectada fuera de C:\\VoxRust",
                            MeadowPalette::TERRACOTTA_TEXT,
                            MeadowPalette::TERRACOTTA_LIP,
                        );
                    }
                });
            });

            ui.add_space(10.0);
            draw_storage_stacked_bar(ui, report);
        });

        ui.add_space(12.0);

        // Desglose por carpeta
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Desglose de Carpetas");
            ui.add_space(6.0);

            egui::Grid::new("vox_disk_audit_table")
                .num_columns(4)
                .striped(true)
                .spacing(Vec2::new(12.0, 8.0))
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("Componente").strong());
                    ui.label(egui::RichText::new("Estado").strong());
                    ui.label(egui::RichText::new("Tamaño").strong());
                    ui.label(egui::RichText::new("Ubicación").strong());
                    ui.end_row();

                    for entry in &report.entries {
                        ui.horizontal(|ui| {
                            let (sq, _) =
                                ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                            ui.painter().rect_filled(sq, CornerRadius::same(1), entry.color);
                            ui.painter().rect_stroke(
                                sq,
                                CornerRadius::same(1),
                                Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
                                StrokeKind::Inside,
                            );
                            ui.label(&entry.label);
                        });

                        match (entry.category, entry.exists) {
                            (AuditCategory::HygieneLeak, false) => {
                                meadow_badge(
                                    ui,
                                    "Limpio",
                                    MeadowPalette::MOSS_TEXT,
                                    MeadowPalette::MOSS_DARK_BG,
                                );
                            }
                            (AuditCategory::HygieneLeak, true) => {
                                meadow_badge(
                                    ui,
                                    "Detectado",
                                    MeadowPalette::TERRACOTTA_TEXT,
                                    MeadowPalette::TERRACOTTA_LIP,
                                );
                            }
                            (_, true) => {
                                meadow_badge(
                                    ui,
                                    &format!("{} archivos", entry.files),
                                    MeadowPalette::CREAM_TEXT,
                                    MeadowPalette::STONE_DEEP,
                                );
                            }
                            (_, false) => {
                                meadow_badge(
                                    ui,
                                    "Ausente",
                                    MeadowPalette::MUTED_EARTH,
                                    MeadowPalette::STONE_DEEP,
                                );
                            }
                        }

                        ui.label(
                            egui::RichText::new(format_bytes(entry.bytes))
                                .monospace()
                                .strong()
                                .color(MeadowPalette::CREAM_TEXT),
                        );

                        ui.label(
                            egui::RichText::new(entry.path.display().to_string())
                                .monospace()
                                .size(10.5)
                                .color(MeadowPalette::MUTED_EARTH),
                        );
                        ui.end_row();
                    }
                });
        });
    }

    // ========================================================================
    //  Pestaña "Consola" — Pergamino de Piedra Tallada con Logs en Vivo
    // ========================================================================

    fn draw_console_tab(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let mut copy_clicked = false;
        let mut clear_clicked = false;
        let mut auto_scroll = self.console_auto_scroll;

        draw_grass_section_header(
            ui,
            &self.art,
            SidebarIconKind::Console,
            "Consola del Juego",
            "Registro en vivo de stdout y stderr emitido por vox-client.exe",
            |ui| {
                if oak_button(ui, "Copiar Logs", false).clicked() {
                    copy_clicked = true;
                }
                if terracotta_button(ui, "Limpiar", true).clicked() {
                    clear_clicked = true;
                }
                vox_nature_checkbox(ui, &mut auto_scroll, "Auto-scroll");
            },
        );
        self.console_auto_scroll = auto_scroll;

        if copy_clicked {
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
                MeadowPalette::MOSS_TEXT,
            ));
        }
        if clear_clicked {
            self.logs.clear();
        }

        ui.add_space(12.0);

        let console_resp = egui::Frame::new()
            .fill(MeadowPalette::STONE_DEEP)
            .corner_radius(CornerRadius::same(3))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                let avail_h = ui.available_height().max(360.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_launcher_console_scroll")
                    .max_height(avail_h)
                    .stick_to_bottom(self.console_auto_scroll)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.logs.is_empty() {
                            ui.label(
                                egui::RichText::new(
                                    "Sin salida todavía. Pulsa JUGAR para ver los registros en tiempo real.",
                                )
                                .monospace()
                                .color(MeadowPalette::MUTED_EARTH),
                            );
                            return;
                        }
                        for line in &self.logs {
                            let color = match line.level {
                                LogLevel::System => MeadowPalette::MOSS_TEXT,
                                LogLevel::Stdout => MeadowPalette::CREAM_TEXT,
                                LogLevel::Stderr => MeadowPalette::SUN_GOLD,
                                LogLevel::Error => MeadowPalette::TERRACOTTA_TEXT,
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

        paint_bevel_border(
            ui.painter(),
            console_resp.response.rect,
            MeadowPalette::OAK_BARK,
            MeadowPalette::STONE_BEVEL_HI,
            MeadowPalette::OAK_BARK,
            1.5,
        );
    }
}

impl eframe::App for VoxLauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background_tasks();
        self.handle_capture_preview(ctx);

        // 60 FPS fluidos en la vista de pradera animada; mínimo consumo en pestañas estáticas
        if self.active_tab == LauncherTab::Play {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if self.running_client.is_some() || self.audit_in_progress {
            ctx.request_repaint_after(Duration::from_millis(120));
        }

        self.draw_sidebar(ctx);

        if self.active_tab == LauncherTab::Play {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(MeadowPalette::STONE_DARK))
                .show(ctx, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::ZERO;
                    self.draw_play_tab(ui);
                });
        } else {
            egui::CentralPanel::default()
                .frame(
                    egui::Frame::new()
                        .fill(MeadowPalette::STONE_DARK)
                        .inner_margin(Margin::same(20)),
                )
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("vox_launcher_secondary_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| match self.active_tab {
                            LauncherTab::Play => {}
                            LauncherTab::Worlds => self.draw_worlds_tab(ui),
                            LauncherTab::Graphics => self.draw_graphics_tab(ui),
                            LauncherTab::Storage => self.draw_storage_tab(ui),
                            LauncherTab::Console => self.draw_console_tab(ctx, ui),
                        });
                });
        }
    }
}

/// Selector de los 24 biomas agrupado limpiamente por categoría natural.
fn draw_grouped_biome_combobox(
    ui: &mut egui::Ui,
    id_salt: &str,
    width: f32,
    selected: &mut Option<BiomeId>,
) {
    let current_label = match selected {
        None => "Automático (Pradera natural)".to_string(),
        Some(b) => b.display_name().to_string(),
    };
    egui::ComboBox::from_id_salt(id_salt)
        .width(width)
        .selected_text(current_label)
        .show_ui(ui, |ui| {
            ui.selectable_value(selected, None, "Automático (Pradera natural)");
            for category in BIOME_CATEGORY_ORDER {
                ui.add_space(4.0);
                ui.separator();
                let cat_col = natural_biome_color(category);
                ui.label(
                    egui::RichText::new(biome_category_es(category))
                        .size(11.0)
                        .strong()
                        .color(cat_col),
                );
                for biome in BiomeId::ALL
                    .into_iter()
                    .filter(|b| b.category() == category)
                {
                    ui.selectable_value(selected, Some(biome), biome.display_name());
                }
            }
        });
}

fn draw_storage_stacked_bar(ui: &mut egui::Ui, report: &DiskAuditReport) {
    let desired = Vec2::new(ui.available_width().max(300.0), 20.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let p = ui.painter();

    p.rect_filled(rect, CornerRadius::same(2), MeadowPalette::STONE_DEEP);
    let total: u64 = report
        .entries
        .iter()
        .filter(|e| e.category != AuditCategory::HygieneLeak)
        .map(|e| e.bytes)
        .sum::<u64>()
        .max(1);

    let mut cursor_x = rect.min.x + 2.0;
    let inner_max_x = rect.max.x - 2.0;
    let inner_w = (inner_max_x - cursor_x).max(1.0);
    for entry in report
        .entries
        .iter()
        .filter(|e| e.category != AuditCategory::HygieneLeak && e.bytes > 0)
    {
        let frac = entry.bytes as f64 / total as f64;
        let seg_w = (frac * inner_w as f64).max(4.0) as f32;
        let end_x = (cursor_x + seg_w).min(inner_max_x);
        let seg_rect = Rect::from_min_max(
            Pos2::new(cursor_x, rect.min.y + 2.0),
            Pos2::new(end_x, rect.max.y - 2.0),
        );
        p.rect_filled(seg_rect, CornerRadius::ZERO, entry.color);
        // Franja superior iluminada tipo bloque voxel
        p.rect_filled(
            Rect::from_min_max(
                seg_rect.min,
                Pos2::new(seg_rect.max.x, seg_rect.min.y + 4.0),
            ),
            CornerRadius::ZERO,
            Color32::from_white_alpha(55),
        );
        cursor_x = end_x;
    }

    paint_bevel_border(
        p,
        rect,
        MeadowPalette::OAK_BARK,
        MeadowPalette::STONE_BEVEL_HI,
        MeadowPalette::OAK_BARK,
        1.2,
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

struct CliOptions {
    smoke_test: bool,
    capture_preview: Option<PathBuf>,
    initial_tab: LauncherTab,
}

fn parse_cli_options<I>(args: I) -> CliOptions
where
    I: IntoIterator<Item = String>,
{
    let mut opts = CliOptions {
        smoke_test: false,
        capture_preview: None,
        initial_tab: LauncherTab::Play,
    };
    let mut iter = args.into_iter().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--smoke-test" => opts.smoke_test = true,
            "--capture-preview" => {
                if let Some(path) = iter.next() {
                    opts.capture_preview = Some(PathBuf::from(path));
                }
            }
            "--tab" => {
                if let Some(tab_str) = iter.next()
                    && let Some(tab) = LauncherTab::parse_cli(&tab_str)
                {
                    opts.initial_tab = tab;
                }
            }
            _ => {}
        }
    }
    opts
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

    // Verificar generación procedural del arte principal sin abrir ventana
    let hero = art::generate_meadow_hero_image(440, 216);
    let trim = art::generate_grass_trim_image(96, 20);
    let emblem = art::generate_grass_block_emblem(64);
    let title = art::generate_vox_title_logo();
    if hero.width() != 440 || trim.width() != 96 || emblem.width() != 64 || title.width() == 0 {
        return Err("Falló verificación de dimensiones del arte procedural".to_string());
    }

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
    let cli = parse_cli_options(std::env::args());

    if cli.smoke_test {
        if let Err(err) = run_smoke_test(&project_root, &rust_root) {
            tracing::error!("[LAUNCHER SMOKE TEST FAIL] {err}");
            std::process::exit(1);
        }
        return;
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Vox — Lanzador")
            .with_inner_size([1080.0, 680.0])
            .with_min_inner_size([920.0, 600.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    let initial_tab = cli.initial_tab;
    let capture_preview = cli.capture_preview;

    let res = eframe::run_native(
        "Vox Launcher",
        options,
        Box::new(move |cc| {
            apply_launcher_meadow_theme(&cc.egui_ctx);
            Ok(Box::new(VoxLauncherApp::new(
                &cc.egui_ctx,
                project_root,
                rust_root,
                initial_tab,
                capture_preview,
            )))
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

        std::fs::write(debug_deps.join("libfoo.rlib"), vec![1u8; 2048]).unwrap();
        std::fs::write(debug_inc.join("session.bin"), vec![3u8; 512]).unwrap();
        std::fs::write(release_fp.join("hash.json"), vec![4u8; 256]).unwrap();

        let launcher_exe = release_dir.join("vox-launcher.exe");
        let client_exe = release_dir.join("vox-client.exe");
        let custom_exe = rust_root.join("target").join("debug").join("running-self.exe");
        std::fs::write(&launcher_exe, vec![9u8; 500]).unwrap();
        std::fs::write(&client_exe, vec![8u8; 600]).unwrap();
        std::fs::write(&custom_exe, vec![7u8; 300]).unwrap();

        std::fs::write(rust_root.join("cargo").join("index.dat"), vec![2u8; 1024]).unwrap();
        std::fs::write(
            project_root
                .join(".vox-data")
                .join("config")
                .join("settings.toml"),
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
    fn procedural_meadow_art_and_png_roundtrip_work() {
        let hero = art::generate_meadow_hero_image(440, 216);
        assert_eq!(hero.size, [440, 216]);
        // Verificar que la pradera contiene píxeles verdes de pasto y azules de cielo soleado
        let green_pixels = hero
            .pixels
            .iter()
            .filter(|c| {
                c.g() > 140
                    && c.g() > c.r().saturating_add(20)
                    && c.g() > c.b().saturating_add(20)
            })
            .count();
        let sky_pixels = hero
            .pixels
            .iter()
            .filter(|c| c.b() > 180 && c.b() > c.r().saturating_add(30))
            .count();
        assert!(green_pixels > 2_000, "meadow should have lush green grass");
        assert!(sky_pixels > 5_000, "meadow should have sunlit blue sky");

        let trim = art::generate_grass_trim_image(96, 20);
        assert_eq!(trim.size, [96, 20]);
        assert!(trim.pixels.iter().any(|c| c.a() == 0), "overhang has cutout transparency");
        assert!(trim.pixels.iter().any(|c| c.g() > 180 && c.a() == 255));

        let emblem = art::generate_grass_block_emblem(64);
        assert_eq!(emblem.size, [64, 64]);

        let logo = art::generate_vox_title_logo();
        assert!(logo.width() >= 120 && logo.height() >= 40);

        for kind in [
            SidebarIconKind::Play,
            SidebarIconKind::Worlds,
            SidebarIconKind::Graphics,
            SidebarIconKind::Storage,
            SidebarIconKind::Console,
        ] {
            let icon = art::generate_tab_icon(kind);
            assert_eq!(icon.size, [16, 16]);
        }

        let dice = art::generate_dice_icon();
        assert_eq!(dice.size, [16, 16]);

        for cat in BIOME_CATEGORY_ORDER {
            let crest = art::generate_biome_crest_image(cat);
            assert_eq!(crest.size, [32, 32]);
        }

        // Verificar guardado real de PNG
        let tmp_png = std::env::temp_dir().join(format!(
            "vox_launcher_preview_test_{}.png",
            std::process::id()
        ));
        save_color_image_png(&tmp_png, &emblem).expect("save png");
        let bytes = std::fs::read(&tmp_png).expect("read png");
        assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
        let _ = std::fs::remove_file(&tmp_png);
    }

    #[test]
    fn cli_options_parse_smoke_capture_and_tab() {
        let opts = parse_cli_options(vec![
            "vox-launcher.exe".to_string(),
            "--capture-preview".to_string(),
            "out/preview.png".to_string(),
            "--tab".to_string(),
            "worlds".to_string(),
        ]);
        assert!(!opts.smoke_test);
        assert_eq!(opts.capture_preview, Some(PathBuf::from("out/preview.png")));
        assert_eq!(opts.initial_tab, LauncherTab::Worlds);

        let smoke = parse_cli_options(vec![
            "vox-launcher.exe".to_string(),
            "--smoke-test".to_string(),
        ]);
        assert!(smoke.smoke_test);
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
        assert_eq!(
            sanitize_world_folder_name("Valle Dorado 2026"),
            "Valle-Dorado-2026"
        );
    }
}
