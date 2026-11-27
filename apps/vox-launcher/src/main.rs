//! Vox Launcher — Lanzador indie minimalista en Pure Rust (`eframe 0.31` sobre `wgpu`).
//!
//! Diseño ultra-simple de 3 apartados en barra superior sobre paisaje hero a ventana completa:
//! - **Jugar**: Vista panorámica animada (`640×380` pictórico) con Ciudadela Gótica, bahía turquesa
//!   y Dock flotante minimalista (chip de mundo, selector de 3 calidades y botón 3D `▶ JUGAR`).
//! - **Mundos**: Tarjeta translúcida de piedra y roble con cuadrícula de mundos guardados y
//!   creador rápido de nuevos mundos (nombre, semilla + dado y bioma inicial opcional de 24 biomas).
//! - **Ajustes**: Ventana serena con sub-secciones limpias (**Gráficos** sincronizado 1:1 con
//!   `settings.toml`, **Almacenamiento Rust `C:\VoxRust\`** y **Consola de salida** en vivo).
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
use vox_core::{
    BiomeId, DimensionId, GameSettings, GraphicsPreset, GraphicsSettings, PortablePaths,
    WeatherKind, WorldLaunchArgs,
};
use vox_ui::theme::{
    biome_signature_voxel, dimension_accent_color, dimension_signature_voxel,
};
use vox_ui::{
    draw_graphics_settings_editor, draw_simple_quality_cards, paint_voxel_icon, parse_seed_or_hash,
    vox_chip_button, vox_collapsible_header, vox_nature_checkbox, vox_nature_slider,
    vox_nature_slider_sized, vox_section_header, weather_short_label,
};

use crate::art::{
    BIOME_CATEGORY_ORDER, HERO_ART_HEIGHT, HERO_ART_WIDTH, LauncherArt, MeadowPalette,
    apply_launcher_meadow_theme, biome_category_es, dimension_pill_selector, draw_carved_stone_card,
    draw_translucent_panel_card, grass_action_button, hero_grass_play_button, meadow_badge,
    natural_biome_color, oak_button, oak_icon_button, paint_animated_meadow_overlay,
    paint_bevel_border, paint_cover_image, paint_tiled_grass_trim, paint_top_header_bar,
    quality_segment_selector, save_color_image_png, sub_tab_pill, terracotta_button, top_nav_pill,
    world_selector_chip,
};
use crate::disk_audit::{
    AuditCategory, DiskAuditReport, clean_target_dir, format_bytes, run_disk_audit,
};
use crate::process::{
    ClientBinaryLocation, LogLevel, LogLine, RunningClient, display_clean_path, locate_vox_client,
    spawn_vox_client,
};
use crate::worlds::{
    SavedWorldEntry, create_world, delete_world, sanitize_world_folder_name, scan_worlds,
};

const DEFAULT_RUST_ROOT: &str = r"C:\VoxRust";
const MAX_LOG_LINES: usize = 1_500;
const TOP_BAR_HEIGHT: f32 = 54.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LauncherTab {
    Play,
    Worlds,
    Settings,
}

impl LauncherTab {
    const ALL: [Self; 3] = [Self::Play, Self::Worlds, Self::Settings];

    const fn label(self) -> &'static str {
        match self {
            Self::Play => "Jugar",
            Self::Worlds => "Mundos",
            Self::Settings => "Ajustes",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettingsSection {
    Graphics,
    Storage,
    Console,
}

impl SettingsSection {
    const ALL: [Self; 3] = [Self::Graphics, Self::Storage, Self::Console];

    const fn label(self) -> &'static str {
        match self {
            Self::Graphics => "Gráficos",
            Self::Storage => "Almacenamiento Rust",
            Self::Console => "Consola de salida",
        }
    }
}

fn parse_cli_tab(raw: &str) -> Option<(LauncherTab, SettingsSection)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "play" | "jugar" => Some((LauncherTab::Play, SettingsSection::Graphics)),
        "worlds" | "mundos" => Some((LauncherTab::Worlds, SettingsSection::Graphics)),
        "settings" | "ajustes" | "graphics" | "graficos" => {
            Some((LauncherTab::Settings, SettingsSection::Graphics))
        }
        "storage" | "disco" => Some((LauncherTab::Settings, SettingsSection::Storage)),
        "console" | "consola" => Some((LauncherTab::Settings, SettingsSection::Console)),
        _ => None,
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
    start_dimension: DimensionId,
}

impl Default for LauncherPreferences {
    fn default() -> Self {
        Self {
            profile_name: preset_profile_label(GraphicsPreset::High).to_string(),
            world_name: "vox-world".to_string(),
            seed: 2026,
            start_biome: None,
            start_dimension: DimensionId::Overworld,
        }
    }
}

impl LauncherPreferences {
    fn load_or_default(path: &Path) -> Self {
        crate::worlds::read_bounded_toml_string(path, crate::worlds::MAX_TOML_BYTES)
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
        GraphicsPreset::Low => "Fluido (Low)",
        GraphicsPreset::Medium => "Medio",
        GraphicsPreset::High => "Equilibrado (High)",
        GraphicsPreset::Ultra => "Épico (Ultra)",
        GraphicsPreset::Extreme => "Extremo",
    }
}

/// Estado de captura automática de vista previa (`--capture-preview <ruta.png>`).
struct CapturePreviewState {
    output_path: PathBuf,
    started_at: Instant,
    frame_count: u32,
    frames_after_audit: u32,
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
    active_tab: LauncherTab,
    settings_section: SettingsSection,
    launcher_advanced_graphics_open: bool,

    // Arte procedural en caché (construido una sola vez, cero realojamientos por frame)
    art: LauncherArt,

    // Mundos
    worlds: Vec<SavedWorldEntry>,
    new_world_name: String,
    new_world_seed: String,
    new_world_biome: Option<BiomeId>,
    new_world_dimension: DimensionId,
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
    audit_started_at: Option<Instant>,
    storage_status_msg: Option<(String, Color32)>,

    // Feedback transitorio y reloj de animación
    status_toast: Option<(String, Color32)>,
    app_start: Instant,
    capture_preview: Option<CapturePreviewState>,
}

impl VoxLauncherApp {
    fn new(
        ctx: &egui::Context,
        project_root: PathBuf,
        rust_root: PathBuf,
        initial_tab: LauncherTab,
        initial_settings_section: SettingsSection,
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
        if prefs.world_name.trim().is_empty() {
            prefs.world_name = "vox-world".to_string();
        }

        let worlds = scan_worlds(&paths.saves);
        let client_binary = locate_vox_client(&rust_root);
        let (log_tx, log_rx) = mpsc::channel();
        let app_start = Instant::now();
        let art = LauncherArt::build(ctx);

        let capture_preview = capture_preview_path.map(|output_path| CapturePreviewState {
            output_path,
            started_at: Instant::now(),
            frame_count: 0,
            frames_after_audit: 0,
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
            active_tab: initial_tab,
            settings_section: initial_settings_section,
            launcher_advanced_graphics_open: false,
            art,
            worlds,
            new_world_name: String::new(),
            new_world_seed: random_seed(2026).to_string(),
            new_world_biome: None,
            new_world_dimension: DimensionId::Overworld,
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
            audit_started_at: None,
            storage_status_msg: None,
            status_toast: None,
            app_start,
            capture_preview,
        };

        app.push_log(
            LogLevel::System,
            format!(
                "Vox Launcher iniciado | Proyecto: {} | Entorno Rust: {}",
                display_clean_path(&app.project_root),
                display_clean_path(&app.rust_root)
            ),
        );
        if let Some(bin) = &app.client_binary {
            app.push_log(
                LogLevel::System,
                format!(
                    "Cliente listo ({}): {}",
                    bin.build_kind,
                    display_clean_path(&bin.path)
                ),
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
        self.prefs.save(&self.prefs_path);
        self.settings
            .save(&self.settings_path)
            .map_err(|e| format!("Error al guardar settings.toml: {e}"))
    }

    fn apply_preset(&mut self, preset: GraphicsPreset) {
        let prev_time = self.settings.graphics.time_of_day;
        let prev_auto = self.settings.graphics.auto_day_cycle;
        let prev_fov = self.settings.graphics.fov_deg;
        let prev_weather_auto = self.settings.graphics.weather_auto;
        let prev_weather_override = self.settings.graphics.weather_override;
        self.settings.graphics = GraphicsSettings::from_preset(preset);
        self.settings.graphics.time_of_day = prev_time;
        self.settings.graphics.auto_day_cycle = prev_auto;
        self.settings.graphics.fov_deg = prev_fov;
        self.settings.graphics.weather_auto = prev_weather_auto;
        self.settings.graphics.weather_override = prev_weather_override;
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
        self.audit_started_at = Some(Instant::now());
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
            self.audit_started_at = None;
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
        let elapsed = cap.started_at.elapsed();
        let on_storage = self.active_tab == LauncherTab::Settings
            && self.settings_section == SettingsSection::Storage;
        // En la pestaña de Almacenamiento esperar el escaneo real en disco (acotado a ~5s de reloj)
        // y 2 frames extra tras recibir el informe para que los números y la barra se pinten en pantalla.
        let waiting_for_audit = if on_storage {
            if self.audit_in_progress && elapsed < Duration::from_secs(5) {
                true
            } else {
                cap.frames_after_audit = cap.frames_after_audit.saturating_add(1);
                cap.frames_after_audit < 2
            }
        } else {
            false
        };

        if !cap.requested && cap.frame_count >= 6 && !waiting_for_audit {
            cap.requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        } else if elapsed >= Duration::from_secs(9) {
            tracing::error!(
                "[LAUNCHER PREVIEW TIMEOUT] No se recibió captura tras {:.1}s ({} frames).",
                elapsed.as_secs_f32(),
                cap.frame_count
            );
            cap.saved = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        if waiting_for_audit {
            ctx.request_repaint_after(Duration::from_millis(32));
        } else {
            ctx.request_repaint();
        }
    }

    fn launch_world(
        &mut self,
        world_name: String,
        seed: u64,
        start_biome: Option<BiomeId>,
        start_dimension: DimensionId,
    ) {
        if self.running_client.is_some() {
            self.status_toast = Some((
                "Ya hay una partida de Vox en ejecución.".to_string(),
                MeadowPalette::SUN_GOLD,
            ));
            return;
        }

        self.prefs.world_name = sanitize_world_folder_name(&world_name);
        self.prefs.seed = seed;
        self.prefs.start_biome = start_biome;
        self.prefs.start_dimension = start_dimension;

        if let Err(err) = self.save_settings_and_prefs() {
            self.status_toast = Some((err.clone(), MeadowPalette::TERRACOTTA_TEXT));
            self.push_log(LogLevel::Error, err);
            return;
        }

        self.client_binary = locate_vox_client(&self.rust_root);
        let Some(binary) = self.client_binary.clone() else {
            let msg =
                "No se encontró vox-client.exe. Compílalo con `cargo build --release -p vox-client`."
                    .to_string();
            self.status_toast = Some((msg.clone(), MeadowPalette::TERRACOTTA_TEXT));
            self.push_log(LogLevel::Error, msg);
            return;
        };

        let launch_args = WorldLaunchArgs {
            profile_name: self.prefs.profile_name.clone(),
            world_name: self.prefs.world_name.clone(),
            seed: self.prefs.seed,
            start_biome: self.prefs.start_biome,
            start_dimension: self.prefs.start_dimension,
        };

        match spawn_vox_client(
            &binary.path,
            &self.rust_root,
            &self.project_root,
            &launch_args,
            self.log_tx.clone(),
            self.app_start,
        ) {
            Ok(running) => {
                let msg = format!(
                    "Iniciando '{}' en {} ({}, PID {})",
                    running.world_name,
                    self.prefs.start_dimension.display_name(),
                    binary.build_kind,
                    running.pid
                );
                self.status_toast = Some((msg, MeadowPalette::MOSS_TEXT));
                self.running_client = Some(running);
            }
            Err(err) => {
                let msg = format!(
                    "Error al lanzar {}: {err}",
                    display_clean_path(&binary.path)
                );
                self.status_toast = Some((msg.clone(), MeadowPalette::TERRACOTTA_TEXT));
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
                format!(
                    "Proceso vox-client (PID {}) detenido por el usuario.",
                    running.pid
                ),
            );
            self.status_toast = Some(("Partida detenida.".to_string(), MeadowPalette::SUN_GOLD));
        }
    }

    // ========================================================================
    //  Barra Superior Minimalista (Roble/Piedra + Borde de Pasto + 3 Píldoras)
    // ========================================================================

    fn draw_top_header(&mut self, ui: &mut egui::Ui, bar_rect: Rect) {
        paint_top_header_bar(ui.painter(), bar_rect, &self.art.grass_trim);

        let content_y = bar_rect.min.y + 8.0;
        let content_h = (bar_rect.height() - 10.0).max(34.0);

        // 1. Izquierda: Emblema 3D Bloque de Pasto + "VOX" (clic vuelve a Jugar)
        let left_rect = Rect::from_min_size(
            Pos2::new(bar_rect.min.x + 20.0, content_y),
            Vec2::new(140.0, content_h),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let (icon_rect, icon_resp) =
                    ui.allocate_exact_size(Vec2::splat(30.0), egui::Sense::click());
                ui.painter().image(
                    self.art.grass_emblem.id(),
                    icon_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                let title_resp = ui.add(
                    egui::Label::new(
                        egui::RichText::new("VOX")
                            .size(19.0)
                            .strong()
                            .color(MeadowPalette::CREAM_TEXT),
                    )
                    .sense(egui::Sense::click()),
                );
                if icon_resp.clicked() || title_resp.clicked() {
                    self.active_tab = LauncherTab::Play;
                }
            });
        });

        // 2. Centro exacto: ÚNICAMENTE 3 píldoras limpias (Jugar | Mundos | Ajustes)
        let nav_w = 304.0;
        let center_rect = Rect::from_min_size(
            Pos2::new(bar_rect.center().x - nav_w * 0.5, content_y),
            Vec2::new(nav_w, content_h),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(center_rect), |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                for tab in LauncherTab::ALL {
                    let active = self.active_tab == tab;
                    if top_nav_pill(ui, tab.label(), active).clicked() {
                        self.active_tab = tab;
                    }
                }
            });
        });

        // 3. Derecha: Indicador sutil de estado (punto verde + Listo / Jugando...)
        let right_rect = Rect::from_min_size(
            Pos2::new(bar_rect.max.x - 190.0, content_y),
            Vec2::new(170.0, content_h),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(right_rect), |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (dot_col, status_txt, tip) = if let Some(running) = &self.running_client {
                    let secs = running.started_at.elapsed().as_secs();
                    (
                        MeadowPalette::GRASS_SUNLIT,
                        "Jugando...",
                        format!("{} (PID {}, {}s)", running.world_name, running.pid, secs),
                    )
                } else if let Some(bin) = &self.client_binary {
                    (
                        MeadowPalette::GRASS_BRIGHT,
                        "Listo",
                        format!(
                            "Cliente {} listo ({})",
                            bin.build_kind,
                            display_clean_path(&bin.path)
                        ),
                    )
                } else {
                    (
                        MeadowPalette::SUN_GOLD,
                        "Sin compilar",
                        "Haz clic para volver a buscar vox-client.exe".to_string(),
                    )
                };

                let status_font = FontId::proportional(12.0);
                let text_w = ui
                    .painter()
                    .layout_no_wrap(status_txt.to_string(), status_font.clone(), MeadowPalette::CREAM_TEXT)
                    .size()
                    .x;
                let pill_w = (text_w + 36.0).max(74.0);
                let (pill_rect, pill_resp) =
                    ui.allocate_exact_size(Vec2::new(pill_w, 26.0), egui::Sense::click());
                let p = ui.painter();
                p.rect_filled(
                    pill_rect,
                    CornerRadius::same(13),
                    Color32::from_rgba_unmultiplied(20, 16, 12, 148),
                );
                p.rect_stroke(
                    pill_rect,
                    CornerRadius::same(13),
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(120, 98, 74, 85)),
                    StrokeKind::Inside,
                );
                let dot_c = Pos2::new(pill_rect.min.x + 14.0, pill_rect.center().y);
                p.circle_filled(
                    dot_c,
                    5.2,
                    Color32::from_rgba_unmultiplied(dot_col.r(), dot_col.g(), dot_col.b(), 65),
                );
                p.circle_filled(dot_c, 3.4, dot_col);
                p.text(
                    Pos2::new(dot_c.x + 9.0, pill_rect.center().y),
                    Align2::LEFT_CENTER,
                    status_txt,
                    status_font,
                    MeadowPalette::CREAM_TEXT,
                );

                if pill_resp.on_hover_text(tip).clicked() {
                    if self.running_client.is_some() {
                        self.active_tab = LauncherTab::Settings;
                        self.settings_section = SettingsSection::Console;
                    } else if self.client_binary.is_none() {
                        self.client_binary = locate_vox_client(&self.rust_root);
                    }
                }
            });
        });
    }

    // ========================================================================
    //  Pantalla Principal "Jugar" — Paisaje Abierto + Dock Flotante Minimalista
    // ========================================================================

    fn draw_play_overlay(&mut self, ui: &mut egui::Ui, body_rect: Rect) {
        let dock_margin_x = 28.0;
        let dock_margin_bot = 22.0;
        let dock_h = 92.0;

        let dock_rect = Rect::from_min_max(
            Pos2::new(
                body_rect.min.x + dock_margin_x,
                (body_rect.max.y - dock_margin_bot - dock_h).max(body_rect.min.y + 180.0),
            ),
            Pos2::new(
                body_rect.max.x - dock_margin_x,
                body_rect.max.y - dock_margin_bot,
            ),
        );

        let open_vista_h = (dock_rect.min.y - body_rect.min.y).max(120.0);

        // 1. Emblema flotante "VOX" coronado con pasto + subtítulo sereno sobre el cielo abierto
        {
            let p = ui.painter();
            let crest_x = body_rect.min.x + 52.0;
            let crest_y = body_rect.min.y + (open_vista_h * 0.10).clamp(24.0, 62.0);

            let logo_native = self.art.vox_title.size_vec2();
            let logo_h = 98.0;
            let logo_w = if logo_native.y > 0.0 {
                logo_h * (logo_native.x / logo_native.y)
            } else {
                232.0
            };
            let logo_rect =
                Rect::from_min_size(Pos2::new(crest_x, crest_y), Vec2::new(logo_w, logo_h));

            p.image(
                self.art.vox_title.id(),
                logo_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            // Subtítulo limpio y aéreo justo debajo del emblema con sombra sutil
            let tagline = "Mundo abierto voxel  •  3 dimensiones  •  24 biomas";
            let tag_pos = Pos2::new(logo_rect.min.x + 14.0, logo_rect.max.y + 4.0);
            let tag_font = FontId::proportional(14.5);
            p.text(
                tag_pos + Vec2::new(0.0, 1.6),
                Align2::LEFT_TOP,
                tagline,
                tag_font.clone(),
                Color32::from_rgba_unmultiplied(12, 18, 28, 195),
            );
            p.text(
                tag_pos + Vec2::new(1.0, 1.0),
                Align2::LEFT_TOP,
                tagline,
                tag_font.clone(),
                Color32::from_rgba_unmultiplied(12, 18, 28, 125),
            );
            p.text(
                tag_pos,
                Align2::LEFT_TOP,
                tagline,
                tag_font,
                Color32::from_rgb(252, 248, 236),
            );
        }

        // 1B. Selector flotante compacto de Dimensión (Overworld | Aetherium | Umbra) ajustado al contenido
        {
            let dim_bar_h = 36.0;
            let bar_origin = Pos2::new(dock_rect.min.x, dock_rect.min.y - dim_bar_h - 10.0);
            let bg_slot = ui.painter().add(egui::Shape::Noop);
            let mut picked_dim = None;

            let inner_resp = ui.scope_builder(
                egui::UiBuilder::new().max_rect(Rect::from_min_size(
                    bar_origin,
                    Vec2::new(dock_rect.width(), dim_bar_h),
                )),
                |ui| {
                    egui::Frame::new()
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::NONE)
                        .inner_margin(Margin::symmetric(10, 5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 7.0;
                                ui.label(
                                    egui::RichText::new("Dimensión")
                                        .size(11.5)
                                        .strong()
                                        .color(MeadowPalette::PARCHMENT_TEXT),
                                );
                                picked_dim = dimension_pill_selector(ui, self.prefs.start_dimension);
                            });
                        })
                },
            );

            let dim_rect = inner_resp.inner.response.rect;
            ui.painter().set(
                bg_slot,
                egui::Shape::Vec(vec![
                    egui::Shape::rect_filled(
                        dim_rect.translate(Vec2::new(0.0, 2.0)),
                        CornerRadius::same(7),
                        Color32::from_black_alpha(90),
                    ),
                    egui::Shape::rect_filled(
                        dim_rect,
                        CornerRadius::same(7),
                        MeadowPalette::DOCK_GLASS,
                    ),
                    egui::Shape::rect_stroke(
                        dim_rect,
                        CornerRadius::same(7),
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(142, 112, 76, 145)),
                        StrokeKind::Inside,
                    ),
                ]),
            );

            if let Some(dim) = picked_dim
                && self.prefs.start_dimension != dim
            {
                self.prefs.start_dimension = dim;
                let _ = self.save_settings_and_prefs();
            }
        }

        // 2. Aviso flotante transitorio (solo cuando hay un mensaje de estado o error)
        if let Some((msg, col)) = self.status_toast.clone() {
            let toast_h = 30.0;
            let font = FontId::proportional(12.5);
            let text_w = ui
                .painter()
                .layout_no_wrap(msg.clone(), font.clone(), col)
                .size()
                .x;
            let toast_w = (text_w + 52.0).clamp(180.0, dock_rect.width());
            let toast_rect = Rect::from_min_size(
                Pos2::new(dock_rect.max.x - toast_w, dock_rect.min.y - toast_h - 10.0),
                Vec2::new(toast_w, toast_h),
            );
            ui.painter().rect_filled(
                toast_rect,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(24, 19, 15, 224),
            );
            ui.painter().rect_stroke(
                toast_rect,
                CornerRadius::same(6),
                Stroke::new(1.0_f32, col.gamma_multiply(0.65)),
                StrokeKind::Inside,
            );

            let mut dismiss = false;
            ui.scope_builder(
                egui::UiBuilder::new().max_rect(toast_rect.shrink2(Vec2::new(12.0, 2.0))),
                |ui| {
                    ui.horizontal_centered(|ui| {
                        ui.label(egui::RichText::new(&msg).size(12.5).strong().color(col));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("×")
                                            .size(14.0)
                                            .color(MeadowPalette::MUTED_EARTH),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                dismiss = true;
                            }
                        });
                    });
                },
            );
            if dismiss {
                self.status_toast = None;
            }
        }

        // 3. Dock Flotante Inferior de Roble y Piedra Coronado con Pasto Delicado
        {
            let p = ui.painter();
            // Sombra cálida suave sobre la pradera
            p.rect_filled(
                dock_rect.expand(2.0).translate(Vec2::new(0.0, 5.0)),
                CornerRadius::same(10),
                Color32::from_black_alpha(115),
            );
            // Cuerpo translúcido de piedra y roble
            p.rect_filled(dock_rect, CornerRadius::same(8), MeadowPalette::DOCK_GLASS);
            p.rect_stroke(
                dock_rect,
                CornerRadius::same(8),
                Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(142, 112, 76, 155)),
                StrokeKind::Inside,
            );
            p.rect_stroke(
                dock_rect,
                CornerRadius::same(8),
                Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
                StrokeKind::Outside,
            );
            // Delicada corona de pasto colgante en el borde superior del Dock
            paint_tiled_grass_trim(
                p,
                &self.art.grass_trim,
                dock_rect.min.x + 4.0,
                dock_rect.max.x - 4.0,
                dock_rect.min.y - 3.0,
                13.0,
            );
        }

        // Contenido del Dock: 3 zonas equilibradas con amplio espacio para respirar
        let inner = Rect::from_min_max(
            Pos2::new(dock_rect.min.x + 18.0, dock_rect.min.y + 18.0),
            Pos2::new(dock_rect.max.x - 18.0, dock_rect.max.y - 12.0),
        );
        let is_running = self.running_client.is_some();
        let chip_w = (inner.width() * 0.27).clamp(210.0, 265.0);
        let play_zone_w = if is_running { 246.0 } else { 216.0 };

        // Izquierda: Chip interactivo de Mundo -> clic abre Mundos
        let left_slot = Rect::from_min_size(inner.min, Vec2::new(chip_w, inner.height()));
        ui.scope_builder(egui::UiBuilder::new().max_rect(left_slot), |ui| {
            ui.horizontal_centered(|ui| {
                let chip_resp = world_selector_chip(
                    ui,
                    &self.art,
                    &self.prefs.world_name,
                    self.prefs.start_biome,
                    self.prefs.start_dimension,
                    chip_w,
                );
                if chip_resp.clicked() {
                    self.active_tab = LauncherTab::Worlds;
                }
            });
        });

        // Centro: Selector limpio de 3 calidades (Fluido | Equilibrado | Épico)
        let mid_min_x = left_slot.max.x + 14.0;
        let mid_max_x = (inner.max.x - play_zone_w - 14.0).max(mid_min_x + 280.0);
        let mid_slot = Rect::from_min_max(
            Pos2::new(mid_min_x, inner.min.y),
            Pos2::new(mid_max_x, inner.max.y),
        );
        let mut picked_preset: Option<GraphicsPreset> = None;
        ui.scope_builder(egui::UiBuilder::new().max_rect(mid_slot), |ui| {
            let selector_w = 320.0;
            let h_pad = ((mid_slot.width() - selector_w) * 0.5).max(0.0);
            ui.horizontal_centered(|ui| {
                ui.add_space(h_pad);
                picked_preset = quality_segment_selector(ui, self.settings.graphics.preset);
            });
        });
        if let Some(preset) = picked_preset {
            self.apply_preset(preset);
        }

        // Derecha: Botón monumental táctil emerald-grass "▶ JUGAR"
        let right_slot = Rect::from_min_max(
            Pos2::new(inner.max.x - play_zone_w, inner.min.y),
            inner.max,
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(right_slot), |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if is_running {
                    if terracotta_button(ui, "Detener", true).clicked() {
                        self.stop_running_client();
                    }
                    ui.add_space(6.0);
                    let _ = hero_grass_play_button(ui, Vec2::new(152.0, 56.0), true, false);
                } else {
                    let play_resp =
                        hero_grass_play_button(ui, Vec2::new(212.0, 58.0), false, true);
                    if play_resp.clicked() {
                        let world = self.prefs.world_name.clone();
                        let seed = self.prefs.seed;
                        let biome = self.prefs.start_biome;
                        let dim = self.prefs.start_dimension;
                        self.launch_world(world, seed, biome, dim);
                    }
                }
            });
        });
    }

    // ========================================================================
    //  Vista "Mundos" — Cuadrícula Limpia + Creador Simple de Nuevo Mundo
    // ========================================================================

    fn draw_worlds_view(&mut self, ui: &mut egui::Ui) {
        let grass_trim = self.art.grass_trim.clone();
        draw_translucent_panel_card(ui, &grass_trim, |ui| {
            // Cabecera tranquila
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        egui::RichText::new("Mundos")
                            .size(22.0)
                            .strong()
                            .color(MeadowPalette::CREAM_TEXT),
                    );
                    let count_txt = match self.worlds.len() {
                        0 => "Crea tu primer mundo o pulsa Jugar para empezar".to_string(),
                        1 => "1 mundo guardado en .vox-data/saves/".to_string(),
                        n => format!("{n} mundos guardados en .vox-data/saves/"),
                    };
                    ui.label(
                        egui::RichText::new(count_txt)
                            .size(12.0)
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if oak_button(ui, "Refrescar", false).clicked() {
                        self.worlds = scan_worlds(&self.paths.saves);
                        self.pending_delete_folder = None;
                    }
                });
            });

            ui.add_space(10.0);
            self.draw_inline_status_banner(ui);

            // Creador simple "Nuevo Mundo"
            draw_carved_stone_card(ui, |ui| {
                vox_section_header(ui, "Nuevo Mundo");
                ui.add_space(6.0);
                let is_overworld = self.new_world_dimension == DimensionId::Overworld;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_world_name)
                            .desired_width(195.0)
                            .hint_text("Nombre del mundo"),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_world_seed)
                            .desired_width(126.0)
                            .hint_text("Semilla"),
                    );
                    if oak_icon_button(ui, &self.art.dice_icon, "Semilla aleatoria").clicked() {
                        let cur = parse_seed_or_hash(&self.new_world_seed, 2026);
                        self.new_world_seed = random_seed(cur).to_string();
                    }

                    draw_grouped_biome_combobox(
                        ui,
                        "vox_new_world_biome_v3",
                        230.0,
                        is_overworld,
                        &mut self.new_world_biome,
                    );

                    if grass_action_button(ui, "+ Crear Mundo", true).clicked() {
                        let name = if self.new_world_name.trim().is_empty() {
                            format!("mundo-{}", self.worlds.len() + 1)
                        } else {
                            self.new_world_name.trim().to_string()
                        };
                        let seed = parse_seed_or_hash(&self.new_world_seed, 2026);
                        let effective_biome = if is_overworld {
                            self.new_world_biome
                        } else {
                            None
                        };
                        match create_world(
                            &self.paths.saves,
                            &name,
                            seed,
                            effective_biome,
                            self.new_world_dimension,
                        ) {
                            Ok(created) => {
                                self.prefs.world_name = created.folder_name.clone();
                                self.prefs.seed = created.meta.seed;
                                self.prefs.start_biome = created.meta.start_biome;
                                self.prefs.start_dimension = created.meta.active_dimension;
                                let _ = self.save_settings_and_prefs();
                                let msg = format!(
                                    "Mundo '{}' creado en {} (seed {}).",
                                    created.meta.name,
                                    created.meta.active_dimension.display_name(),
                                    created.meta.seed
                                );
                                self.status_toast = Some((msg, MeadowPalette::MOSS_TEXT));
                                self.push_log(
                                    LogLevel::System,
                                    format!(
                                        "Mundo '{}' creado ({}, seed {}) en {}",
                                        created.meta.name,
                                        created.meta.active_dimension.display_name(),
                                        created.meta.seed,
                                        display_clean_path(&created.path)
                                    ),
                                );
                                self.new_world_name.clear();
                                self.new_world_seed = random_seed(seed).to_string();
                                self.worlds = scan_worlds(&self.paths.saves);
                            }
                            Err(err) => {
                                let msg = format!("Error creando mundo: {err}");
                                self.status_toast =
                                    Some((msg.clone(), MeadowPalette::TERRACOTTA_TEXT));
                                self.push_log(LogLevel::Error, msg);
                            }
                        }
                    }
                });
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
                    ui.label(
                        egui::RichText::new("Dimensión inicial:")
                            .size(12.0)
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    if let Some(dim) = dimension_pill_selector(ui, self.new_world_dimension) {
                        self.new_world_dimension = dim;
                    }
                    if !is_overworld {
                        ui.label(
                            egui::RichText::new("· Bioma inicial: Solo Overworld")
                                .size(11.5)
                                .color(MeadowPalette::MUTED_EARTH),
                        );
                    }
                });
            });

            ui.add_space(14.0);

            if self.worlds.is_empty() {
                draw_carved_stone_card(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(26.0);
                        ui.label(
                            egui::RichText::new("Todavía no hay mundos guardados")
                                .size(15.0)
                                .strong()
                                .color(MeadowPalette::CREAM_TEXT),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(
                                "Crea un nuevo mundo arriba o vuelve a Jugar para generar 'vox-world' al instante.",
                            )
                            .size(12.5)
                            .color(MeadowPalette::MUTED_EARTH),
                        );
                        ui.add_space(14.0);
                        if grass_action_button(ui, "Volver a Jugar", true).clicked() {
                            self.active_tab = LauncherTab::Play;
                        }
                        ui.add_space(20.0);
                    });
                });
                return;
            }

            // Cuadrícula de 2 columnas con tarjetas de mundos guardados
            let mut action_play: Option<(String, u64, Option<BiomeId>, DimensionId)> = None;
            let mut action_select: Option<(String, u64, Option<BiomeId>, DimensionId)> = None;
            let mut action_delete: Option<String> = None;

            let worlds_snapshot = self.worlds.clone();
            let active_world = self.prefs.world_name.clone();
            let can_play = self.running_client.is_none();

            let col_gap = 12.0;
            let col_w = ((ui.available_width() - col_gap) * 0.5).max(280.0);

            for pair in worlds_snapshot.chunks(2) {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = col_gap;
                    for world in pair {
                        ui.allocate_ui_with_layout(
                            Vec2::new(col_w, 0.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                let is_selected = active_world == world.folder_name;
                                draw_carved_stone_card(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        // Emblema 3D de bloque voxel (dimensión, pasto o bioma)
                                        let (crest_box, _) = ui.allocate_exact_size(
                                            Vec2::splat(46.0),
                                            egui::Sense::hover(),
                                        );
                                        let p = ui.painter();
                                        p.rect_filled(
                                            crest_box,
                                            CornerRadius::same(6),
                                            MeadowPalette::STONE_DEEP,
                                        );
                                        p.rect_stroke(
                                            crest_box,
                                            CornerRadius::same(6),
                                            Stroke::new(
                                                1.0_f32,
                                                if is_selected {
                                                    MeadowPalette::GRASS_BRIGHT
                                                } else {
                                                    Color32::from_rgba_unmultiplied(116, 94, 70, 130)
                                                },
                                            ),
                                            StrokeKind::Inside,
                                        );
                                        let inner_icon = crest_box.shrink(4.0);
                                        if world.meta.active_dimension != DimensionId::Overworld {
                                            paint_voxel_icon(
                                                ui.ctx(),
                                                p,
                                                inner_icon,
                                                dimension_signature_voxel(
                                                    world.meta.active_dimension,
                                                ),
                                            );
                                        } else if let Some(biome) = world.meta.start_biome {
                                            paint_voxel_icon(
                                                ui.ctx(),
                                                p,
                                                inner_icon,
                                                biome_signature_voxel(biome),
                                            );
                                        } else {
                                            p.image(
                                                self.art.grass_emblem.id(),
                                                inner_icon,
                                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                                Color32::WHITE,
                                            );
                                        }

                                        ui.add_space(6.0);
                                        ui.vertical(|ui| {
                                            ui.spacing_mut().item_spacing.y = 3.0;
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    egui::Label::new(
                                                        egui::RichText::new(&world.meta.name)
                                                            .size(15.5)
                                                            .strong()
                                                            .color(MeadowPalette::CREAM_TEXT),
                                                    )
                                                    .truncate(),
                                                );
                                                if is_selected {
                                                    meadow_badge(
                                                        ui,
                                                        "Activo",
                                                        MeadowPalette::GRASS_SUNLIT,
                                                        MeadowPalette::MOSS_DARK_BG,
                                                    );
                                                }
                                            });

                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Semilla {}  •  {}",
                                                    world.meta.seed,
                                                    format_bytes(world.size_bytes),
                                                ))
                                                .size(12.0)
                                                .color(MeadowPalette::PARCHMENT_TEXT),
                                            );

                                            ui.horizontal_wrapped(|ui| {
                                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 3.0);
                                                let dim = world.meta.active_dimension;
                                                let dim_col = dimension_accent_color(dim);
                                                meadow_badge(
                                                    ui,
                                                    dim.display_name(),
                                                    dim_col,
                                                    Color32::from_rgba_unmultiplied(
                                                        dim_col.r(),
                                                        dim_col.g(),
                                                        dim_col.b(),
                                                        30,
                                                    ),
                                                );
                                                if let Some(biome) = world.meta.start_biome {
                                                    let c = natural_biome_color(biome.category());
                                                    meadow_badge(
                                                        ui,
                                                        biome.display_name(),
                                                        c,
                                                        Color32::from_rgba_unmultiplied(
                                                            c.r(),
                                                            c.g(),
                                                            c.b(),
                                                            32,
                                                        ),
                                                    );
                                                }
                                            });
                                        });
                                    });

                                    ui.add_space(10.0);

                                    // Acciones limpias: 1-clic Jugar, Elegir y borrado seguro en 2 pasos
                                    ui.horizontal(|ui| {
                                        if grass_action_button(ui, "▶ Jugar", can_play).clicked() {
                                            action_play = Some((
                                                world.folder_name.clone(),
                                                world.meta.seed,
                                                world.meta.start_biome,
                                                world.meta.active_dimension,
                                            ));
                                        }

                                        if !is_selected && oak_button(ui, "Elegir", false).clicked()
                                        {
                                            action_select = Some((
                                                world.folder_name.clone(),
                                                world.meta.seed,
                                                world.meta.start_biome,
                                                world.meta.active_dimension,
                                            ));
                                        }

                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                let confirming = self
                                                    .pending_delete_folder
                                                    .as_deref()
                                                    == Some(&world.folder_name);
                                                if confirming {
                                                    if terracotta_button(ui, "Confirmar", true)
                                                        .clicked()
                                                    {
                                                        action_delete =
                                                            Some(world.folder_name.clone());
                                                    }
                                                    if oak_button(ui, "Cancelar", false).clicked() {
                                                        self.pending_delete_folder = None;
                                                    }
                                                } else if terracotta_button(ui, "Eliminar", true)
                                                    .clicked()
                                                {
                                                    self.pending_delete_folder =
                                                        Some(world.folder_name.clone());
                                                }
                                            },
                                        );
                                    });
                                });
                            },
                        );
                    }
                });
                ui.add_space(10.0);
            }

            if let Some((folder, seed, biome, dim)) = action_select {
                self.prefs.world_name = folder;
                self.prefs.seed = seed;
                self.prefs.start_biome = biome;
                self.prefs.start_dimension = dim;
                let _ = self.save_settings_and_prefs();
                self.active_tab = LauncherTab::Play;
            }
            if let Some((folder, seed, biome, dim)) = action_play {
                self.active_tab = LauncherTab::Play;
                self.launch_world(folder, seed, biome, dim);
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
        });
    }

    fn draw_inline_status_banner(&mut self, ui: &mut egui::Ui) {
        let Some((msg, col)) = self.status_toast.clone() else {
            return;
        };
        let mut dismiss = false;
        egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(24, 19, 15, 224))
            .stroke(Stroke::new(1.0_f32, col.gamma_multiply(0.70)))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::symmetric(10, 5))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&msg).size(12.0).strong().color(col));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("×")
                                        .size(13.5)
                                        .color(MeadowPalette::PARCHMENT_TEXT),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            dismiss = true;
                        }
                    });
                });
            });
        ui.add_space(6.0);
        if dismiss {
            self.status_toast = None;
        }
    }

    // ========================================================================
    //  Vista "Ajustes" — Una Sola Ventana Serena con 3 Sub-Secciones Limpias
    // ========================================================================

    fn draw_settings_view(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let grass_trim = self.art.grass_trim.clone();
        draw_translucent_panel_card(ui, &grass_trim, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Ajustes")
                        .size(22.0)
                        .strong()
                        .color(MeadowPalette::CREAM_TEXT),
                );
                ui.add_space(14.0);
                for section in SettingsSection::ALL {
                    let active = self.settings_section == section;
                    if sub_tab_pill(ui, section.label(), active).clicked() {
                        self.settings_section = section;
                    }
                }
            });

            ui.add_space(9.0);
            self.draw_inline_status_banner(ui);

            match self.settings_section {
                SettingsSection::Graphics => self.draw_settings_graphics_section(ui),
                SettingsSection::Storage => self.draw_settings_storage_section(ui),
                SettingsSection::Console => self.draw_settings_console_section(ctx, ui),
            }
        });
    }

    fn draw_settings_graphics_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(
                    "Sincronizado 1:1 con .vox-data/config/settings.toml y el menú ESC del juego.",
                )
                .size(12.0)
                .color(MeadowPalette::PARCHMENT_TEXT),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if grass_action_button(ui, "Guardar", true).clicked() {
                    match self.save_settings_and_prefs() {
                        Ok(()) => {
                            self.status_toast = Some((
                                "Ajustes guardados en settings.toml".to_string(),
                                MeadowPalette::MOSS_TEXT,
                            ));
                        }
                        Err(e) => {
                            self.status_toast = Some((e, MeadowPalette::TERRACOTTA_TEXT));
                        }
                    }
                }
                if oak_button(ui, "Modo Portátil", false).clicked() {
                    self.apply_preset(GraphicsPreset::Low);
                }
                if oak_button(ui, "Restablecer Alto", false).clicked() {
                    self.settings = GameSettings::default();
                    self.prefs.profile_name =
                        preset_profile_label(self.settings.graphics.preset).to_string();
                    let _ = self.save_settings_and_prefs();
                }
            });
        });

        ui.add_space(7.0);

        let changed = draw_launcher_graphics_body(
            ui,
            &mut self.settings,
            &mut self.launcher_advanced_graphics_open,
        );

        if changed {
            self.prefs.profile_name =
                preset_profile_label(self.settings.graphics.preset).to_string();
            let _ = self.save_settings_and_prefs();
        }
    }

    fn draw_settings_storage_section(&mut self, ui: &mut egui::Ui) {
        let is_running = self.running_client.is_some();
        let audit_busy = self.audit_in_progress;

        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "Entorno aislado en {} — cero archivos fuera del directorio.",
                    display_clean_path(&self.rust_root)
                ))
                .size(12.0)
                .color(MeadowPalette::PARCHMENT_TEXT),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let clean_resp = terracotta_button(
                    ui,
                    "Limpiar temporales de target/",
                    !is_running && !audit_busy,
                )
                .on_disabled_hover_text(
                    "Deshabilitado mientras Vox está en ejecución o escaneando disco.",
                );
                if clean_resp.clicked() {
                    match clean_target_dir(&self.rust_root) {
                        Ok(res) => {
                            let mut msg = format!(
                                "Temporales de target/ limpiados: {} liberados ({} binarios preservados",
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
                            self.storage_status_msg = Some((msg.clone(), MeadowPalette::MOSS_TEXT));
                            self.push_log(LogLevel::System, msg);
                            self.client_binary = locate_vox_client(&self.rust_root);
                            self.trigger_disk_audit();
                        }
                        Err(err) => {
                            let msg = format!("Error al limpiar target/: {err}");
                            self.storage_status_msg =
                                Some((msg.clone(), MeadowPalette::TERRACOTTA_TEXT));
                            self.push_log(LogLevel::Error, msg);
                        }
                    }
                }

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
                    self.trigger_disk_audit();
                }
            });
        });

        if let Some((msg, col)) = &self.storage_status_msg {
            ui.add_space(6.0);
            ui.label(egui::RichText::new(msg).size(12.0).color(*col).strong());
        }

        ui.add_space(10.0);

        let Some(report) = &self.disk_report else {
            let elapsed_s = self
                .audit_started_at
                .map(|t| t.elapsed().as_secs_f32())
                .unwrap_or(0.0);
            draw_storage_scanning_card(
                ui,
                &display_clean_path(&self.rust_root),
                self.app_start.elapsed().as_secs_f32(),
                elapsed_s,
            );
            return;
        };

        if audit_busy {
            let elapsed_s = self
                .audit_started_at
                .map(|t| t.elapsed().as_secs_f32())
                .unwrap_or(0.0);
            ui.horizontal(|ui| {
                meadow_badge(
                    ui,
                    &format!("Actualizando escaneo ({elapsed_s:.1}s)..."),
                    MeadowPalette::SUN_GOLD,
                    MeadowPalette::STONE_DEEP,
                );
            });
            ui.add_space(6.0);
        }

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
                            .size(22.0)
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
                            .size(22.0)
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

        ui.add_space(10.0);

        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Desglose de Carpetas");
            ui.add_space(6.0);

            egui::Grid::new("vox_disk_audit_table_v3")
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
                            ui.painter()
                                .rect_filled(sq, CornerRadius::same(2), entry.color);
                            ui.painter().rect_stroke(
                                sq,
                                CornerRadius::same(2),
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

                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(display_clean_path(&entry.path))
                                    .monospace()
                                    .size(10.5)
                                    .color(MeadowPalette::MUTED_EARTH),
                            )
                            .truncate(),
                        );
                        ui.end_row();
                    }
                });
        });
    }

    fn draw_settings_console_section(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("Salida en vivo (stdout/stderr) de vox-client.exe")
                    .size(12.0)
                    .color(MeadowPalette::PARCHMENT_TEXT),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if terracotta_button(ui, "Limpiar", true).clicked() {
                    self.logs.clear();
                }
                if oak_button(ui, "Copiar", false).clicked() {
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
                    self.status_toast = Some((
                        "Logs copiados al portapapeles.".to_string(),
                        MeadowPalette::MOSS_TEXT,
                    ));
                }
                vox_nature_checkbox(ui, &mut self.console_auto_scroll, "Auto-scroll");
            });
        });

        ui.add_space(10.0);

        let console_resp = egui::Frame::new()
            .fill(MeadowPalette::STONE_DEEP)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                let avail_h = ui.available_height().clamp(320.0, 440.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_launcher_console_scroll_v3")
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
            1.2,
        );
    }
}

impl eframe::App for VoxLauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background_tasks();
        self.handle_capture_preview(ctx);

        // 60 FPS fluidos sobre el paisaje animado; animación suave durante escaneo de disco
        if self.active_tab == LauncherTab::Play {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if self.audit_in_progress {
            ctx.request_repaint_after(Duration::from_millis(45));
        } else if self.running_client.is_some() {
            ctx.request_repaint_after(Duration::from_millis(120));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let full_rect = ui.max_rect();

                // 1. Fondo panorámico a ventana completa (640×380 pictórico + animación viva)
                {
                    let p = ui.painter();
                    paint_cover_image(p, &self.art.meadow_hero, full_rect, Color32::WHITE);

                    let anim_t = if self.capture_preview.is_some() {
                        4.2
                    } else {
                        self.app_start.elapsed().as_secs_f32()
                    };
                    paint_animated_meadow_overlay(p, full_rect, anim_t);

                    // En Mundos / Ajustes atenuamos suavemente el paisaje para máxima legibilidad
                    if self.active_tab != LauncherTab::Play {
                        p.rect_filled(full_rect, CornerRadius::ZERO, MeadowPalette::VIEW_DIM_VEIL);
                    }
                }

                // 2. Barra superior minimalista (54px) con pasto delicado y 3 píldoras
                let bar_rect = Rect::from_min_max(
                    full_rect.min,
                    Pos2::new(full_rect.max.x, full_rect.min.y + TOP_BAR_HEIGHT),
                );
                self.draw_top_header(ui, bar_rect);

                // 3. Cuerpo principal debajo del encabezado
                let body_rect = Rect::from_min_max(
                    Pos2::new(full_rect.min.x, bar_rect.max.y),
                    full_rect.max,
                );

                match self.active_tab {
                    LauncherTab::Play => {
                        self.draw_play_overlay(ui, body_rect);
                    }
                    LauncherTab::Worlds | LauncherTab::Settings => {
                        let max_content_w = 940.0_f32.min(body_rect.width() - 48.0).max(400.0);
                        let pad_x = ((body_rect.width() - max_content_w) * 0.5).max(16.0);
                        let content_rect = Rect::from_min_max(
                            Pos2::new(body_rect.min.x + pad_x, body_rect.min.y + 18.0),
                            Pos2::new(body_rect.max.x - pad_x, body_rect.max.y - 18.0),
                        );

                        ui.scope_builder(egui::UiBuilder::new().max_rect(content_rect), |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("vox_launcher_overlay_scroll_v3")
                                .auto_shrink([false, false])
                                .show(ui, |ui| match self.active_tab {
                                    LauncherTab::Worlds => self.draw_worlds_view(ui),
                                    LauncherTab::Settings => self.draw_settings_view(ctx, ui),
                                    LauncherTab::Play => {}
                                });
                        });
                    }
                }
            });
    }
}

/// Cuerpo principal de `Ajustes > Gráficos`: vista compacta alineada 1:1 con el menú ESC
/// (3 tarjetas de calidad, Hora/Clima, Audio 2×2 y desplegable de Motor Avanzado + Controles)
/// que cabe íntegra y sin recorte a `1080×680`.
fn draw_launcher_graphics_body(
    ui: &mut egui::Ui,
    settings: &mut GameSettings,
    advanced_open: &mut bool,
) -> bool {
    let mut changed = false;

    // 1. Tres tarjetas visuales de calidad (Fluido / Equilibrado / Épico)
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Calidad Visual");
        ui.add_space(3.0);
        if draw_simple_quality_cards(ui, &mut settings.graphics) {
            changed = true;
        }
    });

    ui.add_space(7.0);

    // 2. Hora del Día y Clima en 2 filas limpias
    draw_carved_stone_card(ui, |ui| {
        vox_section_header(ui, "Hora del Día y Clima");
        ui.add_space(4.0);

        egui::Grid::new("vox_launcher_world_grid_v4")
            .num_columns(2)
            .min_col_width(96.0)
            .spacing(Vec2::new(12.0, 6.0))
            .show(ui, |ui| {
                ui.label("Hora del Día");
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    if vox_nature_slider_sized(
                        ui,
                        "vox_launcher_time_of_day",
                        &mut settings.graphics.time_of_day,
                        0.0..=24.0,
                        Some(0.25),
                        162.0,
                        60.0,
                        format_launcher_time_of_day,
                    )
                    .changed()
                    {
                        changed = true;
                    }
                    for (label, hour) in [
                        ("Amanecer", 6.25f32),
                        ("Mediodía", 12.5f32),
                        ("Dorada", 17.25f32),
                        ("Noche", 22.25f32),
                    ] {
                        let near = (settings.graphics.time_of_day - hour).abs() < 0.75;
                        if vox_chip_button(ui, label, near).clicked() {
                            settings.graphics.time_of_day = hour;
                            changed = true;
                        }
                    }
                    if vox_nature_checkbox(
                        ui,
                        &mut settings.graphics.auto_day_cycle,
                        "Ciclo",
                    )
                    .changed()
                    {
                        changed = true;
                    }
                });
                ui.end_row();

                ui.label("Clima");
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                    let auto_active = settings.graphics.weather_auto
                        && settings.graphics.weather_override.is_none();
                    if vox_chip_button(ui, "Auto", auto_active).clicked() {
                        settings.graphics.weather_auto = true;
                        settings.graphics.weather_override = None;
                        changed = true;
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
                            changed = true;
                        }
                    }
                });
                ui.end_row();
            });
    });

    ui.add_space(7.0);

    // 3. Audio completo en rejilla compacta 2×2 (General, Música, Efectos, Ambiente + Silenciar)
    draw_carved_stone_card(ui, |ui| {
        ui.horizontal(|ui| {
            vox_section_header(ui, "Audio");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if vox_nature_checkbox(ui, &mut settings.audio.muted, "Silenciar").changed() {
                    changed = true;
                }
            });
        });
        ui.add_space(4.0);
        ui.add_enabled_ui(!settings.audio.muted, |ui| {
            let col_gap = 20.0_f32;
            let avail_w = ui.available_width().max(520.0);
            let col_w = (avail_w - col_gap) * 0.5;
            let label_w = 70.0_f32;
            let pill_w = 50.0_f32;
            let track_w = (col_w - label_w - pill_w - 16.0).clamp(110.0, 220.0);

            egui::Grid::new("vox_launcher_audio_grid_2x2")
                .num_columns(2)
                .min_col_width(col_w)
                .max_col_width(col_w)
                .spacing(Vec2::new(col_gap, 5.0))
                .show(ui, |ui| {
                    if draw_launcher_audio_cell(
                        ui,
                        "General",
                        "vox_launcher_audio_master",
                        &mut settings.audio.master_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        changed = true;
                    }
                    if draw_launcher_audio_cell(
                        ui,
                        "Música",
                        "vox_launcher_audio_music",
                        &mut settings.audio.music_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        changed = true;
                    }
                    ui.end_row();

                    if draw_launcher_audio_cell(
                        ui,
                        "Efectos",
                        "vox_launcher_audio_sfx",
                        &mut settings.audio.sfx_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        changed = true;
                    }
                    if draw_launcher_audio_cell(
                        ui,
                        "Ambiente",
                        "vox_launcher_audio_ambient",
                        &mut settings.audio.ambient_volume,
                        label_w,
                        track_w,
                        pill_w,
                    ) {
                        changed = true;
                    }
                    ui.end_row();
                });
        });
    });

    ui.add_space(7.0);

    // 4. Desplegable limpio de motor gráfico granular + Controles y Cámara
    vox_collapsible_header(
        ui,
        advanced_open,
        "Ajustes avanzados de motor y controles",
        Some("MSAA · RTGI · Sombras · FOV · Sensibilidad"),
    );

    if *advanced_open {
        ui.add_space(7.0);
        if draw_graphics_settings_editor(ui, &mut settings.graphics) {
            changed = true;
        }

        ui.add_space(8.0);
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Controles y Cámara");
            ui.add_space(6.0);
            egui::Grid::new("vox_launcher_gameplay_grid_v3")
                .num_columns(2)
                .min_col_width(210.0)
                .spacing(Vec2::new(22.0, 8.0))
                .show(ui, |ui| {
                    ui.label("Campo de Visión (FOV)");
                    if vox_nature_slider(
                        ui,
                        "vox_launcher_fov_slider",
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
                        "vox_launcher_sens_slider",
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

                    ui.label("Opciones al iniciar");
                    ui.horizontal_wrapped(|ui| {
                        if vox_nature_checkbox(
                            ui,
                            &mut settings.gameplay.start_in_walk_mode,
                            "Iniciar en Exploración",
                        )
                        .changed()
                        {
                            changed = true;
                        }
                        if vox_nature_checkbox(
                            ui,
                            &mut settings.gameplay.invert_y,
                            "Invertir Eje Y",
                        )
                        .changed()
                        {
                            changed = true;
                        }
                        if vox_nature_checkbox(
                            ui,
                            &mut settings.gameplay.show_debug_hud,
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
    }

    changed
}

fn draw_launcher_audio_cell(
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
                    .color(MeadowPalette::CREAM_TEXT),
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

fn format_launcher_time_of_day(hours: f32) -> String {
    let wrapped = hours.rem_euclid(24.0);
    let whole_h = wrapped.floor() as u32;
    let mins = ((wrapped - whole_h as f32) * 60.0).round() as u32 % 60;
    format!("{whole_h:02}:{mins:02}")
}

/// Tarjeta artesanal animada de progreso mientras se escanea `C:\VoxRust\` y `.vox-data`.
fn draw_storage_scanning_card(
    ui: &mut egui::Ui,
    rust_root_display: &str,
    anim_t: f32,
    elapsed_secs: f32,
) {
    draw_carved_stone_card(ui, |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(20.0);

            // Indicador pixel-art animado de 4 bloques esmeralda/oro en secuencia
            let (dots_rect, _) =
                ui.allocate_exact_size(Vec2::new(64.0, 14.0), egui::Sense::hover());
            let p = ui.painter();
            let active_idx = ((anim_t * 4.5) as usize) % 4;
            for i in 0..4 {
                let cx = dots_rect.min.x + 8.0 + i as f32 * 16.0;
                let cy = dots_rect.center().y;
                let is_lit = i == active_idx;
                let sz = if is_lit { 9.0 } else { 6.5 };
                let col = if is_lit {
                    MeadowPalette::GRASS_SUNLIT
                } else if (i + 1) % 4 == active_idx {
                    MeadowPalette::SUN_GOLD
                } else {
                    Color32::from_rgb(76, 62, 48)
                };
                let sq = Rect::from_center_size(Pos2::new(cx, cy), Vec2::splat(sz));
                p.rect_filled(sq, CornerRadius::same(2), col);
                p.rect_stroke(
                    sq,
                    CornerRadius::same(2),
                    Stroke::new(1.0_f32, MeadowPalette::OAK_BARK),
                    StrokeKind::Inside,
                );
            }

            ui.add_space(10.0);
            ui.label(
                egui::RichText::new(format!(
                    "Escaneando {rust_root_display} y .vox-data..."
                ))
                .size(13.5)
                .strong()
                .color(MeadowPalette::CREAM_TEXT),
            );
            ui.add_space(8.0);

            // Barra de progreso indeterminada tallada en piedra y pasto
            let (bar_rect, _) =
                ui.allocate_exact_size(Vec2::new(280.0, 10.0), egui::Sense::hover());
            let p = ui.painter();
            p.rect_filled(bar_rect, CornerRadius::same(4), MeadowPalette::STONE_DEEP);
            p.rect_stroke(
                bar_rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, MeadowPalette::STONE_BEVEL_HI),
                StrokeKind::Inside,
            );
            let inner = bar_rect.shrink(2.0);
            let seg_w = inner.width() * 0.34;
            let phase = (anim_t * 0.72).fract();
            let travel = inner.width() - seg_w;
            // Vaivén suave sinusoidal
            let t = 0.5 - 0.5 * (phase * std::f32::consts::TAU).cos();
            let x0 = inner.min.x + travel * t;
            let seg = Rect::from_min_size(Pos2::new(x0, inner.min.y), Vec2::new(seg_w, inner.height()));
            p.rect_filled(seg, CornerRadius::same(2), MeadowPalette::GRASS_BRIGHT);
            p.rect_filled(
                Rect::from_min_size(seg.min, Vec2::new(seg.width(), 2.0)),
                CornerRadius::ZERO,
                MeadowPalette::GRASS_SUNLIT,
            );

            ui.add_space(7.0);
            ui.label(
                egui::RichText::new(format!(
                    "Midendo target/, cargo/, rustup/, llvm-mingw/ e higiene del entorno ({elapsed_secs:.1}s)"
                ))
                .size(11.5)
                .color(MeadowPalette::PARCHMENT_TEXT),
            );
            ui.add_space(18.0);
        });
    });
}

/// Selector de los 24 biomas agrupado limpiamente por categoría natural.
fn draw_grouped_biome_combobox(
    ui: &mut egui::Ui,
    id_salt: &str,
    width: f32,
    enabled: bool,
    selected: &mut Option<BiomeId>,
) {
    let current_label = if !enabled {
        "Bioma: Solo Overworld".to_string()
    } else {
        match selected {
            None => "Bioma: Automático (Pradera)".to_string(),
            Some(b) => b.display_name().to_string(),
        }
    };
    let combo_resp = ui.add_enabled_ui(enabled, |ui| {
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
            })
    });
    if !enabled {
        combo_resp.response.on_disabled_hover_text(
            "El selector de bioma inicial solo aplica a la dimensión Overworld.",
        );
    }
}

fn draw_storage_stacked_bar(ui: &mut egui::Ui, report: &DiskAuditReport) {
    let desired = Vec2::new(ui.available_width().max(300.0), 20.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let p = ui.painter();

    p.rect_filled(rect, CornerRadius::same(4), MeadowPalette::STONE_DEEP);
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
        p.rect_filled(
            Rect::from_min_max(
                seg_rect.min,
                Pos2::new(seg_rect.max.x, seg_rect.min.y + 4.0),
            ),
            CornerRadius::ZERO,
            Color32::from_white_alpha(52),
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
    initial_settings_section: SettingsSection,
}

fn parse_cli_options<I>(args: I) -> CliOptions
where
    I: IntoIterator<Item = String>,
{
    let mut opts = CliOptions {
        smoke_test: false,
        capture_preview: None,
        initial_tab: LauncherTab::Play,
        initial_settings_section: SettingsSection::Graphics,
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
                    && let Some((tab, section)) = parse_cli_tab(&tab_str)
                {
                    opts.initial_tab = tab;
                    opts.initial_settings_section = section;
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

    // Verificar generación procedural del arte principal 640×380 sin abrir ventana
    let hero = art::generate_meadow_hero_image(HERO_ART_WIDTH, HERO_ART_HEIGHT);
    let trim = art::generate_grass_trim_image(96, 16);
    let emblem = art::generate_grass_block_emblem(64);
    let title = art::generate_vox_title_logo();
    if hero.width() != HERO_ART_WIDTH
        || hero.height() != HERO_ART_HEIGHT
        || trim.width() != 96
        || emblem.width() != 64
        || title.width() == 0
    {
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
            .map(|c| format!("{} ({})", c.build_kind, display_clean_path(&c.path)))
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
    let initial_settings_section = cli.initial_settings_section;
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
                initial_settings_section,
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
            DimensionId::Aetherium,
        )
        .expect("create world");
        assert_eq!(created.folder_name, "My-Birch-Valley");
        assert_eq!(created.meta.active_dimension, DimensionId::Aetherium);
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
        assert_eq!(scanned[0].meta.active_dimension, DimensionId::Aetherium);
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
        let custom_exe = rust_root
            .join("target")
            .join("debug")
            .join("running-self.exe");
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
    fn procedural_painterly_hero_art_and_png_roundtrip_work() {
        let hero = art::generate_meadow_hero_image(HERO_ART_WIDTH, HERO_ART_HEIGHT);
        assert_eq!(hero.size, [HERO_ART_WIDTH, HERO_ART_HEIGHT]);

        let green_pixels = hero
            .pixels
            .iter()
            .filter(|c| {
                c.g() > 135
                    && c.g() > c.r().saturating_add(18)
                    && c.g() > c.b().saturating_add(18)
            })
            .count();
        let sky_pixels = hero
            .pixels
            .iter()
            .filter(|c| c.b() > 175 && c.b() > c.r().saturating_add(25))
            .count();
        let turquoise_bay_pixels = hero
            .pixels
            .iter()
            .filter(|c| c.g() > 130 && c.b() > 165 && c.b() > c.r().saturating_add(70))
            .count();

        assert!(
            green_pixels > 5_000,
            "640x380 vista should have lush emerald grass ({green_pixels})"
        );
        assert!(
            sky_pixels > 25_000,
            "640x380 vista should have expansive sunlit azure sky ({sky_pixels})"
        );
        assert!(
            turquoise_bay_pixels > 4_000,
            "640x380 vista should have sparkling turquoise bay ({turquoise_bay_pixels})"
        );

        let trim = art::generate_grass_trim_image(96, 16);
        assert_eq!(trim.size, [96, 16]);
        assert!(
            trim.pixels.iter().any(|c| c.a() == 0),
            "overhang has cutout transparency"
        );
        assert!(trim.pixels.iter().any(|c| c.g() > 180 && c.a() == 255));

        let emblem = art::generate_grass_block_emblem(64);
        assert_eq!(emblem.size, [64, 64]);

        let logo = art::generate_vox_title_logo();
        assert!(logo.width() >= 180 && logo.height() >= 70);

        let dice = art::generate_dice_icon();
        assert_eq!(dice.size, [16, 16]);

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

        let storage = parse_cli_options(vec![
            "vox-launcher.exe".to_string(),
            "--tab".to_string(),
            "storage".to_string(),
        ]);
        assert_eq!(storage.initial_tab, LauncherTab::Settings);
        assert_eq!(storage.initial_settings_section, SettingsSection::Storage);

        let console = parse_cli_options(vec![
            "vox-launcher.exe".to_string(),
            "--tab".to_string(),
            "consola".to_string(),
        ]);
        assert_eq!(console.initial_tab, LauncherTab::Settings);
        assert_eq!(console.initial_settings_section, SettingsSection::Console);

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
        // Reserved Windows device names are rewritten safely
        assert!(!crate::worlds::is_windows_reserved_name(
            &sanitize_world_folder_name("CON")
        ));
        assert!(!crate::worlds::is_windows_reserved_name(
            &sanitize_world_folder_name("nul")
        ));
    }

    #[test]
    fn hardened_world_name_validation_rejects_reserved_traversal_and_control_chars() {
        let bad_names = [
            "",
            "   ",
            ".",
            "..",
            "../escape",
            "foo/bar",
            r"foo\bar",
            "foo..bar",
            "world\0name",
            "world\nname",
            "trailing.",
            "trailing ",
            "CON",
            "con",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "com9",
            "LPT1",
            "lpt9",
            "CON.txt",
            "CON .txt",
            "nul .toml",
            " COM1 .dat",
            "nul.toml",
            "aux.",
            "-flag",
            "--profile",
            " -leading-dash",
        ];
        for bad in bad_names {
            assert!(
                crate::worlds::validate_world_name(bad).is_err(),
                "expected validate_world_name({bad:?}) to fail"
            );
        }
        assert!(crate::worlds::is_windows_reserved_name("CON .txt"));
        assert!(crate::worlds::is_windows_reserved_name("nul .toml"));
        assert!(crate::worlds::is_windows_reserved_name(" COM1 .dat"));

        for good in ["vox-world", "Aether_Islands", "Umbra-2026", "My World"] {
            assert!(
                crate::worlds::validate_world_name(good).is_ok(),
                "expected validate_world_name({good:?}) to succeed"
            );
        }

        let tmp = std::env::temp_dir().join(format!(
            "vox_launcher_hardening_worlds_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let saves = tmp.join("saves");
        assert!(create_world(&saves, "CON", 1, None, DimensionId::Overworld).is_err());
        assert!(create_world(&saves, "CON .txt", 1, None, DimensionId::Overworld).is_err());
        assert!(create_world(&saves, "-inject", 1, None, DimensionId::Overworld).is_err());
        assert!(create_world(&saves, "../pwn", 1, None, DimensionId::Overworld).is_err());
        assert!(create_world(&saves, "bad\0name", 1, None, DimensionId::Overworld).is_err());
        assert!(delete_world(&saves, "NUL").is_err());
        assert!(delete_world(&saves, "-inject").is_err());
        assert!(delete_world(&saves, "..\\outside").is_err());

        // Oversized (>64 KiB) TOML files must be rejected safely without unbounded allocation
        let oversized_toml = tmp.join("oversized.toml");
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(&oversized_toml, vec![b'a'; (crate::worlds::MAX_TOML_BYTES + 128) as usize])
            .unwrap();
        assert!(
            crate::worlds::read_bounded_toml_string(
                &oversized_toml,
                crate::worlds::MAX_TOML_BYTES
            )
            .is_err()
        );
        // Oversized launcher.toml gracefully falls back to defaults
        let loaded_prefs = LauncherPreferences::load_or_default(&oversized_toml);
        assert_eq!(loaded_prefs.world_name, "vox-world");

        // Regular directory and file are not symlinks/reparse points
        assert!(!crate::disk_audit::is_symlink_or_reparse_point(&tmp));
        assert!(!crate::disk_audit::is_symlink_or_reparse_point(&oversized_toml));

        // On Windows, verify real NTFS Directory Junction detection & refusal in delete/create/measure
        #[cfg(windows)]
        {
            let outside_dir = tmp.join("outside_secret");
            let outside_file = outside_dir.join("keep.txt");
            std::fs::create_dir_all(&outside_dir).unwrap();
            std::fs::write(&outside_file, b"do-not-delete").unwrap();
            std::fs::create_dir_all(&saves).unwrap();
            let junction_path = saves.join("linked_world");
            let mklink_ok = std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(&junction_path)
                .arg(&outside_dir)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if mklink_ok {
                assert!(
                    crate::disk_audit::is_symlink_or_reparse_point(&junction_path),
                    "NTFS directory junction must be detected via FILE_ATTRIBUTE_REPARSE_POINT"
                );
                assert!(
                    delete_world(&saves, "linked_world").is_err(),
                    "delete_world must refuse NTFS directory junctions"
                );
                assert!(
                    create_world(&saves, "linked_world", 99, None, DimensionId::Overworld).is_err(),
                    "create_world must refuse pre-existing NTFS directory junctions"
                );
                // measure_dir must not descend into junction
                let (_, bytes, files) = crate::disk_audit::measure_dir(&saves);
                assert_eq!(bytes, 0);
                assert_eq!(files, 0);

                // clean_target_dir_preserving must never descend into an NTFS junction inside target/
                let rust_root = tmp.join("rust_junc");
                let target_debug = rust_root.join("target").join("debug");
                std::fs::create_dir_all(&target_debug).unwrap();
                let target_junc = target_debug.join("escape_junc");
                let j2_ok = std::process::Command::new("cmd")
                    .args(["/C", "mklink", "/J"])
                    .arg(&target_junc)
                    .arg(&outside_dir)
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                if j2_ok {
                    let _ = crate::disk_audit::clean_target_dir_preserving(&rust_root, &[]);
                    assert!(
                        outside_file.is_file(),
                        "clean_target_dir_preserving must never delete files behind an NTFS junction"
                    );
                    let _ = std::fs::remove_dir(&target_junc);
                }

                // Outside target file must remain completely untouched
                assert!(outside_file.is_file());
                let _ = std::fs::remove_dir(&junction_path);
            }
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hardened_client_binary_validation_and_cli_arg_sanitization_work() {
        let tmp = std::env::temp_dir().join(format!(
            "vox_launcher_hardening_exe_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let release_dir = tmp.join("target").join("release");
        let outside_dir = tmp.join("untrusted");
        std::fs::create_dir_all(&release_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let good_exe = release_dir.join("vox-client.exe");
        let wrong_name = release_dir.join("cmd.exe");
        let outside_exe = outside_dir.join("vox-client.exe");
        std::fs::write(&good_exe, b"MZ-mock").unwrap();
        std::fs::write(&wrong_name, b"MZ-cmd").unwrap();
        std::fs::write(&outside_exe, b"MZ-outside").unwrap();

        let allowed = vec![release_dir.clone()];

        // Valid canonical vox-client.exe inside allowed target dir passes
        let resolved = crate::process::validate_client_binary_path(&good_exe, &allowed)
            .expect("valid client exe");
        assert!(resolved.is_file());
        assert!(
            resolved
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("vox-client.exe"))
        );

        // Wrong filename, directory, missing file, and outside-allowed-dir must fail
        assert!(crate::process::validate_client_binary_path(&wrong_name, &allowed).is_err());
        assert!(crate::process::validate_client_binary_path(&release_dir, &allowed).is_err());
        assert!(crate::process::validate_client_binary_path(&outside_exe, &allowed).is_err());
        assert!(
            crate::process::validate_client_binary_path(
                &release_dir.join("missing.exe"),
                &allowed
            )
            .is_err()
        );

        // Sanitized CLI args include dimension and reject traversal/injection
        let valid_args = WorldLaunchArgs {
            profile_name: "Épico (Ultra)".to_string(),
            world_name: "aether-run".to_string(),
            seed: 4242,
            start_biome: None,
            start_dimension: DimensionId::Aetherium,
        };
        let cli = crate::process::build_sanitized_cli_args(&valid_args).expect("valid cli args");
        assert!(cli.windows(2).any(|w| w == ["--dimension", "aetherium"]));

        let bad_world_args = WorldLaunchArgs {
            world_name: "../escape".to_string(),
            ..valid_args.clone()
        };
        assert!(crate::process::build_sanitized_cli_args(&bad_world_args).is_err());

        let reserved_world_args = WorldLaunchArgs {
            world_name: "CON".to_string(),
            ..valid_args.clone()
        };
        assert!(crate::process::build_sanitized_cli_args(&reserved_world_args).is_err());

        let leading_dash_world_args = WorldLaunchArgs {
            world_name: "-injected-flag".to_string(),
            ..valid_args.clone()
        };
        assert!(crate::process::build_sanitized_cli_args(&leading_dash_world_args).is_err());

        let flag_inject_profile = WorldLaunchArgs {
            profile_name: "--evil".to_string(),
            ..valid_args
        };
        assert!(crate::process::build_sanitized_cli_args(&flag_inject_profile).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn world_toml_active_dimension_roundtrip_blocks_overwrite_and_counts_v4_regions() {
        let tmp = std::env::temp_dir().join(format!(
            "vox_launcher_v4_worlds_schema_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let saves = tmp.join("saves");

        // 1. Crear mundo en Umbra y verificar que world.toml persiste `active_dimension`
        let created = create_world(&saves, "Umbra Citadel", 90909, None, DimensionId::Umbra)
            .expect("create Umbra world");
        let raw_toml = std::fs::read_to_string(created.path.join("world.toml")).unwrap();
        assert!(
            raw_toml.contains("active_dimension = \"Umbra\""),
            "world.toml must serialize active_dimension matching vox_storage::WorldMetadata, got:\n{raw_toml}"
        );
        assert!(
            !raw_toml.contains("start_dimension"),
            "world.toml should no longer write legacy start_dimension key"
        );

        // 2. Rechazar sobrescritura silenciosa de un mundo existente
        let dup_err = create_world(&saves, "Umbra Citadel", 12345, None, DimensionId::Overworld)
            .expect_err("create_world must refuse to overwrite an existing world");
        assert_eq!(dup_err.kind(), std::io::ErrorKind::AlreadyExists);
        // Verificar que la semilla y dimensión originales quedaron intactas
        let after_dup = scan_worlds(&saves);
        assert_eq!(after_dup.len(), 1);
        assert_eq!(after_dup[0].meta.seed, 90909);
        assert_eq!(after_dup[0].meta.active_dimension, DimensionId::Umbra);

        // 3. Retrocompatibilidad leyendo un world.toml legado con `start_dimension`
        let legacy_dir = saves.join("legacy-aether");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        std::fs::write(
            legacy_dir.join("world.toml"),
            "name = \"Legacy Aether\"\nseed = 4242\nstart_dimension = \"Aetherium\"\n",
        )
        .unwrap();

        // 4. Conteo v4 de regiones en dimensions/<dim>/regions/*.voxr + legados chunks/*.voxc y regions/*.voxr
        let ov_reg = created
            .path
            .join("dimensions")
            .join("overworld")
            .join("regions");
        let ae_reg = created
            .path
            .join("dimensions")
            .join("aetherium")
            .join("regions");
        let um_reg = created.path.join("dimensions").join("umbra").join("regions");
        let leg_reg = created.path.join("regions");
        std::fs::create_dir_all(&ov_reg).unwrap();
        std::fs::create_dir_all(&ae_reg).unwrap();
        std::fs::create_dir_all(&um_reg).unwrap();
        std::fs::create_dir_all(&leg_reg).unwrap();

        std::fs::write(ov_reg.join("r_0_0.voxr"), b"reg1").unwrap();
        std::fs::write(ae_reg.join("r_0_0.voxr"), b"reg2").unwrap();
        std::fs::write(um_reg.join("r_-1_0.voxr"), b"reg3").unwrap();
        std::fs::write(um_reg.join("r_-1_0.voxr.tmp"), b"ignore-tmp").unwrap();
        std::fs::write(leg_reg.join("r_0_1.voxr"), b"legacy-reg").unwrap();
        std::fs::write(created.path.join("chunks").join("c_0_0_0.voxc"), b"legacy-chunk").unwrap();

        assert_eq!(crate::worlds::count_chunk_files(&created.path), 5);

        let scanned = scan_worlds(&saves);
        assert_eq!(scanned.len(), 2);
        let legacy = scanned
            .iter()
            .find(|w| w.folder_name == "legacy-aether")
            .expect("legacy world scanned");
        assert_eq!(legacy.meta.active_dimension, DimensionId::Aetherium);
        let umbra = scanned
            .iter()
            .find(|w| w.folder_name == "Umbra-Citadel")
            .expect("umbra world scanned");
        assert_eq!(umbra.meta.active_dimension, DimensionId::Umbra);
        assert_eq!(umbra.chunk_files, 5);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn display_clean_path_strips_windows_verbatim_prefixes() {
        assert_eq!(
            display_clean_path(Path::new(r"\\?\C:\VoxRust\target\release\vox-client.exe")),
            r"C:\VoxRust\target\release\vox-client.exe"
        );
        assert_eq!(
            display_clean_path(Path::new(r"\\?\UNC\server\share\vox-client.exe")),
            r"\\server\share\vox-client.exe"
        );
        assert_eq!(
            display_clean_path(Path::new(r"C:\VoxRust\target\release\vox-client.exe")),
            r"C:\VoxRust\target\release\vox-client.exe"
        );
    }

    #[test]
    fn launcher_settings_graphics_collapsed_fits_cleanly_at_1080x680() {
        let ctx = egui::Context::default();
        apply_launcher_meadow_theme(&ctx);
        let mut settings = GameSettings::default();
        let mut advanced_open = false;

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(1080.0, 680.0),
            )),
            ..Default::default()
        };

        let mut body_height = 0.0_f32;
        for _ in 0..2 {
            let _ = ctx.run(raw_input.clone(), |ctx| {
                egui::Area::new(egui::Id::new("measure_launcher_gfx_collapsed"))
                    .fixed_pos(Pos2::ZERO)
                    .show(ctx, |ui| {
                        // 940px panel max width - 44px horizontal inner margins = 896px
                        ui.set_width(896.0);
                        let start_y = ui.cursor().min.y;
                        let _ = draw_launcher_graphics_body(ui, &mut settings, &mut advanced_open);
                        body_height = ui.cursor().min.y - start_y;
                    });
            });
        }
        // Available height inside 1080x680: 680 - 54 (top bar) - 36 (margins) - 42 (panel pad) - 82 (header+sync) = 466px
        assert!(
            body_height < 462.0,
            "Collapsed Launcher Graphics body height ({body_height:.1}px) overflows 1080x680 viewport!"
        );
    }
}
