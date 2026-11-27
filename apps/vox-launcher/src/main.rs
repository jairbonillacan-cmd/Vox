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
mod chrome;
mod disk_audit;
mod process;
mod worlds;

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use chrome::{NavIcon, NewsCard, RailItem, RailState, VoxPalette};
use egui::{Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Stroke, StrokeKind, Vec2};
use serde::{Deserialize, Serialize};
use vox_core::{
    BiomeId, DimensionId, GameSettings, GraphicsPreset, GraphicsSettings, PortablePaths,
    WeatherKind, WorldLaunchArgs,
};
use vox_ui::theme::{biome_signature_voxel, dimension_accent_color, dimension_signature_voxel};
use vox_ui::{
    draw_graphics_settings_editor, draw_simple_quality_cards, paint_voxel_icon, parse_seed_or_hash,
    vox_chip_button, vox_collapsible_header, vox_nature_checkbox, vox_nature_slider,
    vox_nature_slider_sized, vox_section_header, weather_short_label,
};

use crate::art::{
    BIOME_CATEGORY_ORDER, HERO_ART_HEIGHT, HERO_ART_WIDTH, LauncherArt, MeadowPalette,
    apply_launcher_meadow_theme, biome_category_es, dimension_pill_selector,
    draw_carved_stone_card, draw_translucent_panel_card, grass_action_button,
    hero_grass_play_button, meadow_badge, natural_biome_color, oak_button, oak_icon_button,
    paint_animated_meadow_overlay, paint_bevel_border, paint_cover_image, paint_tiled_grass_trim,
    paint_top_header_bar, quality_segment_selector, save_color_image_png, sub_tab_pill,
    terracotta_button, top_nav_pill, world_selector_chip,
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
const RAIL_WIDTH: f32 = 92.0;
const CONTEXT_BAR_HEIGHT: f32 = 56.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LauncherTab {
    Home,
    Worlds,
    Builds,
    Settings,
}

impl LauncherTab {
    const ALL: [Self; 4] = [Self::Home, Self::Worlds, Self::Builds, Self::Settings];

    const fn label(self) -> &'static str {
        match self {
            Self::Home => "Inicio",
            Self::Worlds => "Mundos",
            Self::Builds => "Instalar",
            Self::Settings => "Ajustes",
        }
    }

    const fn rail_icon(self) -> NavIcon {
        match self {
            Self::Home => NavIcon::Home,
            Self::Worlds => NavIcon::Worlds,
            Self::Builds => NavIcon::Builds,
            Self::Settings => NavIcon::Settings,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettingsSection {
    General,
    Graphics,
    Storage,
    Console,
}

impl SettingsSection {
    const ALL: [Self; 4] = [Self::General, Self::Graphics, Self::Storage, Self::Console];

    const fn label(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Graphics => "Gráficos",
            Self::Storage => "Almacenamiento Rust",
            Self::Console => "Consola de salida",
        }
    }
}

fn parse_cli_tab(raw: &str) -> Option<(LauncherTab, SettingsSection)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "home" | "inicio" | "play" | "jugar" => Some((LauncherTab::Home, SettingsSection::General)),
        "worlds" | "mundos" => Some((LauncherTab::Worlds, SettingsSection::General)),
        "builds" | "instalaciones" | "installations" | "instalar" => {
            Some((LauncherTab::Builds, SettingsSection::General))
        }
        "settings" | "ajustes" | "general" => {
            Some((LauncherTab::Settings, SettingsSection::General))
        }
        "graphics" | "graficos" => Some((LauncherTab::Settings, SettingsSection::Graphics)),
        "storage" | "disco" => Some((LauncherTab::Settings, SettingsSection::Storage)),
        "console" | "consola" => Some((LauncherTab::Settings, SettingsSection::Console)),
        _ => None,
    }
}

/// Canal de una instalación de Vox (equivalente a `release` / `snapshot` del launcher oficial).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum BuildChannel {
    Estable,
    Experimental,
    Snapshot,
}

impl BuildChannel {
    const ALL: [Self; 3] = [Self::Estable, Self::Experimental, Self::Snapshot];

    const fn label(self) -> &'static str {
        match self {
            Self::Estable => "Estable",
            Self::Experimental => "Experimental",
            Self::Snapshot => "Snapshot",
        }
    }

    fn color(self) -> Color32 {
        match self {
            Self::Estable => VoxPalette::GRASS,
            Self::Experimental => VoxPalette::AMBER,
            Self::Snapshot => VoxPalette::MYSTIC,
        }
    }
}

/// Instalación/perfil de lanzamiento — el equivalente Vox de `launcher_profiles.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BuildProfile {
    id: String,
    name: String,
    channel: BuildChannel,
    preset: GraphicsPreset,
    world_name: String,
    seed: u64,
    start_biome: Option<BiomeId>,
    start_dimension: DimensionId,
    #[serde(default)]
    notes: String,
}

fn default_builds() -> Vec<BuildProfile> {
    vec![
        BuildProfile {
            id: "stable".to_string(),
            name: "Vox Estable".to_string(),
            channel: BuildChannel::Estable,
            preset: GraphicsPreset::High,
            world_name: "vox-world".to_string(),
            seed: 2026,
            start_biome: None,
            start_dimension: DimensionId::Overworld,
            notes: "Rama principal · RTGI de 2 rebotes y agua cristalina.".to_string(),
        },
        BuildProfile {
            id: "experimental".to_string(),
            name: "Vox Experimental".to_string(),
            channel: BuildChannel::Experimental,
            preset: GraphicsPreset::Ultra,
            world_name: "vox-experimental".to_string(),
            seed: 7331,
            start_biome: None,
            start_dimension: DimensionId::Overworld,
            notes: "Preset Épico · pruebas de God-Rays y distancia extendida.".to_string(),
        },
    ]
}

struct NewsItem {
    tag: &'static str,
    title: &'static str,
    excerpt: &'static str,
    body: &'static str,
    accent: Color32,
    uv: Rect,
}

const LAUNCHER_NEWS: [NewsItem; 3] = [
    NewsItem {
        tag: "RTGI",
        title: "Iluminación global en tiempo real",
        excerpt: "16 384 probes con rebotes suaves en cuevas y agua.",
        body: "El renderer cachea un brickmap de 48×16×48 bricks en GPU y mantiene 16 384 probes RTGI con una grilla toroidal de 32×16×32. Cada probe se invalida de forma local (`stale`) cuando cambia el terreno y el planificador round-robin trabaja primero los más cercanos a la cámara. El resultado: rebotes indirectos de dos saltos sin recompilar el mundo entero.",
        accent: VoxChromeAccent::TEAL,
        uv: Rect::from_min_max(Pos2::new(0.58, 0.02), Pos2::new(0.92, 0.50)),
    },
    NewsItem {
        tag: "MUNDO",
        title: "24 biomas en clima 5D",
        excerpt: "Flora dedicada y cinco monumentos antiguos por descubrir.",
        body: "Cada bioma de Vox se define en un espacio climático de cinco dimensiones y arrastra su propia flora. La generación procedural coloca cinco estructuras monumentales (Monolith Spire, Multi-Arch Aqueduct, Mossy Ruins, Desert Obelisk y Alpine Watchtower) respetando pendientes y costas. Explora los 24 biomas desde la semilla o deja que el dado elija por ti.",
        accent: VoxChromeAccent::GRASS,
        uv: Rect::from_min_max(Pos2::new(0.03, 0.56), Pos2::new(0.38, 0.98)),
    },
    NewsItem {
        tag: "LAUNCHER",
        title: "Perfiles de lanzamiento",
        excerpt: "Canal, calidad y semilla guardados en launcher.toml.",
        body: "La nueva pestaña Instalaciones guarda perfiles en `.vox-data/config/launcher.toml`, igual que el launcher oficial guarda sus perfiles. Puedes tener una instalación estable, una experimental y tus propias variantes (canal, preset, mundo, semilla, bioma y dimensión). Al pulsar JUGAR, el overlay de lanzamiento muestra las fases reales: cliente verificado, ajustes persistidos y motor iniciado.",
        accent: VoxChromeAccent::AMBER,
        uv: Rect::from_min_max(Pos2::new(0.64, 0.16), Pos2::new(0.98, 0.66)),
    },
];

struct VoxChromeAccent;
impl VoxChromeAccent {
    const TEAL: Color32 = VoxPalette::TEAL;
    const GRASS: Color32 = VoxPalette::GRASS;
    const AMBER: Color32 = VoxPalette::AMBER;
}

/// Estado ligero de preferencias del Launcher guardado en `.vox-data/config/launcher.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
struct LauncherPreferences {
    profile_name: String,
    player_name: String,
    world_name: String,
    seed: u64,
    start_biome: Option<BiomeId>,
    start_dimension: DimensionId,
    builds: Vec<BuildProfile>,
    active_build: String,
}

impl Default for LauncherPreferences {
    fn default() -> Self {
        Self {
            profile_name: preset_profile_label(GraphicsPreset::High).to_string(),
            player_name: "Aventurero".to_string(),
            world_name: "vox-world".to_string(),
            seed: 2026,
            start_biome: None,
            start_dimension: DimensionId::Overworld,
            builds: default_builds(),
            active_build: "stable".to_string(),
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

#[derive(Debug, Clone)]
enum BuildEditorMode {
    New,
    Edit(String),
    Duplicate(String),
}

struct BuildEditorState {
    mode: BuildEditorMode,
    name: String,
    channel: BuildChannel,
    preset: GraphicsPreset,
    world_name: String,
    seed_text: String,
    biome: Option<BiomeId>,
    dimension: DimensionId,
    notes: String,
    error: Option<String>,
}

impl BuildEditorState {
    fn new() -> Self {
        Self {
            mode: BuildEditorMode::New,
            name: String::new(),
            channel: BuildChannel::Estable,
            preset: GraphicsPreset::High,
            world_name: "vox-world".to_string(),
            seed_text: "2026".to_string(),
            biome: None,
            dimension: DimensionId::Overworld,
            notes: String::new(),
            error: None,
        }
    }

    fn from_build(mode: BuildEditorMode, build: &BuildProfile) -> Self {
        Self {
            mode,
            name: build.name.clone(),
            channel: build.channel,
            preset: build.preset,
            world_name: build.world_name.clone(),
            seed_text: build.seed.to_string(),
            biome: build.start_biome,
            dimension: build.start_dimension,
            notes: build.notes.clone(),
            error: None,
        }
    }
}

struct LaunchOverlayState {
    started: Instant,
    world_name: String,
    build_name: String,
    result: Option<Result<u32, String>>,
}

enum BuildCardAction {
    None,
    Activate(String),
    Play(String),
    Edit(String),
    Duplicate(String),
    Delete(String),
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
    tab_changed_at: Instant,
    capture_preview: Option<CapturePreviewState>,

    // Capa de launcher estilo Minecraft: novedades, instalaciones y overlay de arranque
    news_open: Option<usize>,
    build_editor: Option<BuildEditorState>,
    pending_delete_build: Option<String>,
    launch_overlay: Option<LaunchOverlayState>,
}

impl VoxLauncherApp {
    fn new(
        ctx: &egui::Context,
        project_root: PathBuf,
        rust_root: PathBuf,
        initial_tab: LauncherTab,
        initial_settings_section: SettingsSection,
        capture_preview_path: Option<PathBuf>,
        demo_modal: Option<String>,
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
        if prefs.player_name.trim().is_empty() {
            prefs.player_name = "Aventurero".to_string();
        }
        if prefs.builds.is_empty() {
            prefs.builds = default_builds();
        }
        if !prefs.builds.iter().any(|b| b.id == prefs.active_build) {
            prefs.active_build = prefs
                .builds
                .first()
                .map(|b| b.id.clone())
                .unwrap_or_default();
        }
        if !prefs.builds.iter().any(|b| b.id == prefs.active_build) {
            prefs.builds = default_builds();
            prefs.active_build = "stable".to_string();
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
            tab_changed_at: app_start,
            capture_preview,
            news_open: None,
            build_editor: None,
            pending_delete_build: None,
            launch_overlay: None,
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
        match demo_modal.as_deref() {
            Some("editor") => app.build_editor = Some(BuildEditorState::new()),
            Some("news") => app.news_open = Some(0),
            Some("launch-error") => {
                app.launch_overlay = Some(LaunchOverlayState {
                    started: Instant::now(),
                    world_name: "vox-world".to_string(),
                    build_name: "Vox Experimental".to_string(),
                    result: Some(Err(
                        "No se encontró vox-client.exe en C:\\VoxRust\\target\\release. \
                         Compila con `cargo build --release -p vox-client`."
                            .to_string(),
                    )),
                });
            }
            Some("launch") => {
                app.launch_overlay = Some(LaunchOverlayState {
                    started: Instant::now(),
                    world_name: "vox-world".to_string(),
                    build_name: "Vox Estable".to_string(),
                    result: Some(Ok(4242)),
                });
            }
            _ => {}
        }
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
        if let Some(build) = self.active_build_mut() {
            build.preset = preset;
        }
        let _ = self.save_settings_and_prefs();
    }

    // ========================================================================
    //  Instalaciones (perfiles) — equivalente a launcher_profiles.json
    // ========================================================================

    fn active_build(&self) -> Option<&BuildProfile> {
        self.prefs
            .builds
            .iter()
            .find(|b| b.id == self.prefs.active_build)
    }

    fn active_build_mut(&mut self) -> Option<&mut BuildProfile> {
        let id = self.prefs.active_build.clone();
        self.prefs.builds.iter_mut().find(|b| b.id == id)
    }

    fn active_build_cloned(&self) -> Option<BuildProfile> {
        self.active_build().cloned()
    }

    fn set_active_build(&mut self, id: &str) {
        if self.prefs.builds.iter().any(|b| b.id == id) {
            self.prefs.active_build = id.to_string();
            let _ = self.save_settings_and_prefs();
        }
    }

    fn apply_build_to_session(&mut self, build: &BuildProfile) {
        self.apply_preset(build.preset);
        self.prefs.active_build = build.id.clone();
        self.prefs.world_name = sanitize_world_folder_name(&build.world_name);
        self.prefs.seed = build.seed;
        self.prefs.start_biome = build.start_biome;
        self.prefs.start_dimension = build.start_dimension;
        let _ = self.save_settings_and_prefs();
    }

    /// Lanza el perfil activo y abre el overlay con fases reales del arranque.
    fn launch_active_build(&mut self) {
        if self.running_client.is_some() {
            self.status_toast = Some((
                "Ya hay una partida de Vox en ejecución.".to_string(),
                VoxPalette::AMBER,
            ));
            return;
        }
        let Some(build) = self.active_build_cloned() else {
            self.status_toast = Some((
                "No hay una instalación activa. Crea una en Instalaciones.".to_string(),
                VoxPalette::AMBER,
            ));
            return;
        };
        self.apply_build_to_session(&build);
        self.begin_launch(
            build.world_name.clone(),
            build.name.clone(),
            build.seed,
            build.start_biome,
            build.start_dimension,
            build.preset,
        );
    }

    fn begin_launch(
        &mut self,
        world_name: String,
        build_name: String,
        seed: u64,
        biome: Option<BiomeId>,
        dimension: DimensionId,
        preset: GraphicsPreset,
    ) {
        self.apply_preset(preset);
        self.launch_world(world_name.clone(), seed, biome, dimension);
        let result = match (&self.running_client, &self.status_toast) {
            (Some(running), _) => Ok(running.pid),
            (None, Some((msg, _))) => Err(msg.clone()),
            (None, None) => Err("El cliente no llegó a iniciarse.".to_string()),
        };
        self.launch_overlay = Some(LaunchOverlayState {
            started: Instant::now(),
            world_name: sanitize_world_folder_name(&world_name),
            build_name,
            result: Some(result),
        });
    }

    fn open_new_build_editor(&mut self) {
        self.build_editor = Some(BuildEditorState::new());
    }

    fn open_edit_build(&mut self, id: &str) {
        if let Some(build) = self.prefs.builds.iter().find(|b| b.id == id) {
            self.build_editor = Some(BuildEditorState::from_build(
                BuildEditorMode::Edit(id.to_string()),
                build,
            ));
        }
    }

    fn open_duplicate_build(&mut self, id: &str) {
        if let Some(build) = self.prefs.builds.iter().find(|b| b.id == id) {
            let mut editor =
                BuildEditorState::from_build(BuildEditorMode::Duplicate(id.to_string()), build);
            editor.name = format!("{} (copia)", build.name);
            self.build_editor = Some(editor);
        }
    }

    fn save_build_editor(&mut self) {
        let Some(editor) = self.build_editor.as_ref() else {
            return;
        };
        let name = editor.name.trim().to_string();
        if name.is_empty() {
            if let Some(editor) = self.build_editor.as_mut() {
                editor.error = Some("La instalación necesita un nombre.".to_string());
            }
            return;
        }
        let world_name = sanitize_world_folder_name(&editor.world_name);
        let seed = parse_seed_or_hash(&editor.seed_text, 2026);
        let mode = editor.mode.clone();
        let channel = editor.channel;
        let preset = editor.preset;
        let biome = editor.biome;
        let dimension = editor.dimension;
        let notes = editor.notes.clone();

        let id = match &mode {
            BuildEditorMode::Edit(id) => id.clone(),
            BuildEditorMode::New | BuildEditorMode::Duplicate(_) => {
                let base = sanitize_world_folder_name(&name).to_ascii_lowercase();
                let base_id = if base.is_empty() {
                    "build".to_string()
                } else {
                    base
                };
                let mut candidate = base_id.clone();
                let mut n = 2;
                while self.prefs.builds.iter().any(|b| b.id == candidate) {
                    candidate = format!("{base_id}-{n}");
                    n += 1;
                }
                candidate
            }
        };

        if let Some(existing) = self.prefs.builds.iter_mut().find(|b| b.id == id) {
            existing.name = name;
            existing.channel = channel;
            existing.preset = preset;
            existing.world_name = world_name;
            existing.seed = seed;
            existing.start_biome = biome;
            existing.start_dimension = dimension;
            existing.notes = notes;
        } else {
            self.prefs.builds.push(BuildProfile {
                id: id.clone(),
                name,
                channel,
                preset,
                world_name,
                seed,
                start_biome: biome,
                start_dimension: dimension,
                notes,
            });
        }
        self.prefs.active_build = id;
        self.build_editor = None;
        match self.save_settings_and_prefs() {
            Ok(()) => {
                self.status_toast = Some((
                    "Instalación guardada y marcada como activa.".to_string(),
                    VoxPalette::GRASS,
                ));
            }
            Err(err) => {
                self.status_toast = Some((err, VoxPalette::RED));
            }
        }
    }

    fn request_delete_build(&mut self, id: &str) {
        if self.prefs.builds.len() <= 1 {
            self.status_toast = Some((
                "Debe existir al menos una instalación.".to_string(),
                VoxPalette::AMBER,
            ));
            return;
        }
        self.pending_delete_build = Some(id.to_string());
    }

    fn confirm_delete_build(&mut self) {
        let Some(id) = self.pending_delete_build.take() else {
            return;
        };
        self.prefs.builds.retain(|b| b.id != id);
        if self.prefs.active_build == id {
            self.prefs.active_build = self
                .prefs
                .builds
                .first()
                .map(|b| b.id.clone())
                .unwrap_or_else(|| "stable".to_string());
        }
        let _ = self.save_settings_and_prefs();
        self.status_toast = Some(("Instalación eliminada.".to_string(), VoxPalette::MUTED));
    }

    fn launcher_subtitle(&self) -> String {
        match &self.running_client {
            Some(running) => format!("Jugando en {}", running.world_name),
            None => self
                .active_build()
                .map(|b| format!("{} · {}", b.name, b.channel.label()))
                .unwrap_or_else(|| "Sin instalación activa".to_string()),
        }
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
    //  Shell estilo Minecraft Launcher: rail + barra de contexto + páginas
    // ========================================================================

    fn launcher_status(&self) -> (String, Color32) {
        if let Some(running) = &self.running_client {
            let secs = running.started_at.elapsed().as_secs();
            (
                format!("Jugando · {}s · PID {}", secs, running.pid),
                VoxPalette::GRASS,
            )
        } else if self.client_binary.is_some() {
            ("Listo para jugar".to_string(), VoxPalette::TEAL)
        } else {
            ("Cliente sin compilar".to_string(), VoxPalette::AMBER)
        }
    }

    fn draw_rail(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let items: Vec<RailItem> = LauncherTab::ALL
            .iter()
            .map(|tab| RailItem {
                icon: tab.rail_icon(),
                label: tab.label(),
            })
            .collect();
        let (_, status_color) = self.launcher_status();
        let rail_status = if self.running_client.is_some() {
            "Jugando".to_string()
        } else if self.client_binary.is_some() {
            "Listo".to_string()
        } else {
            "Sin cliente".to_string()
        };
        let subtitle = self
            .active_build()
            .map(|b| b.name.clone())
            .unwrap_or_else(|| "Perfil local".to_string());
        let version_label = "v0.2.1-dev";
        let active = LauncherTab::ALL
            .iter()
            .position(|tab| *tab == self.active_tab)
            .unwrap_or(0);
        let playing = self.running_client.is_some();
        let state = RailState {
            active,
            player_name: &self.prefs.player_name,
            subtitle: &subtitle,
            status_text: &rail_status,
            status_color,
            version_label,
            emblem: &self.art.grass_emblem,
            playing,
        };
        let clicked = chrome::paint_rail(ui, rect, &items, &state);
        if let Some(index) = clicked {
            let tab = LauncherTab::ALL[index];
            if tab != self.active_tab {
                self.active_tab = tab;
                self.tab_changed_at = Instant::now();
            }
        }
    }

    fn draw_context_bar(&mut self, ui: &mut egui::Ui, rect: Rect, title: &str, subtitle: &str) {
        let p = ui.painter();
        chrome::vertical_gradient(
            p,
            rect,
            Color32::from_rgba_unmultiplied(22, 18, 16, 235),
            Color32::from_rgba_unmultiplied(15, 13, 11, 120),
        );
        p.line_segment(
            [
                Pos2::new(rect.min.x, rect.max.y - 1.0),
                Pos2::new(rect.max.x, rect.max.y - 1.0),
            ],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(150, 128, 104, 34)),
        );

        p.text(
            Pos2::new(rect.min.x + 24.0, rect.center().y - 9.0),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(19.0),
            VoxPalette::TEXT,
        );
        p.text(
            Pos2::new(rect.min.x + 24.0, rect.center().y + 11.0),
            Align2::LEFT_CENTER,
            subtitle,
            FontId::proportional(11.0),
            VoxPalette::MUTED,
        );

        // Chip de perfil a la derecha (estructura del account chip del launcher oficial).
        let avatar_rect = Rect::from_center_size(
            Pos2::new(rect.max.x - 38.0, rect.center().y),
            Vec2::splat(32.0),
        );
        chrome::paint_face(p, avatar_rect, self.app_start.elapsed().as_secs_f32());
        let name_resp = ui.interact(
            Rect::from_center_size(
                Pos2::new(rect.max.x - 38.0, rect.center().y),
                Vec2::new(150.0, 44.0),
            ),
            ui.id().with("vox_context_profile"),
            egui::Sense::click(),
        );
        p.text(
            Pos2::new(rect.max.x - 60.0, rect.center().y - 8.0),
            Align2::RIGHT_CENTER,
            chrome::truncate(
                p,
                &self.prefs.player_name,
                FontId::proportional(12.0),
                100.0,
            ),
            FontId::proportional(12.0),
            VoxPalette::TEXT,
        );
        p.text(
            Pos2::new(rect.max.x - 60.0, rect.center().y + 9.0),
            Align2::RIGHT_CENTER,
            self.active_build()
                .map(|b| b.channel.label())
                .unwrap_or("Perfil local"),
            FontId::proportional(9.5),
            VoxPalette::FAINT,
        );
        if name_resp.clicked() {
            self.active_tab = LauncherTab::Settings;
            self.settings_section = SettingsSection::General;
            self.tab_changed_at = Instant::now();
        }

        // Píldora de estado justo a la izquierda del perfil.
        let (status_text, status_color) = self.launcher_status();
        let status_font = FontId::proportional(10.5);
        let text_w = p
            .layout_no_wrap(status_text.clone(), status_font.clone(), VoxPalette::TEXT)
            .size()
            .x;
        let pill_w = (text_w + 30.0).min(230.0);
        let pill = Rect::from_center_size(
            Pos2::new(rect.max.x - 210.0 - pill_w * 0.5, rect.center().y),
            Vec2::new(pill_w, 24.0),
        );
        p.rect_filled(
            pill,
            CornerRadius::same(12),
            Color32::from_rgba_unmultiplied(255, 255, 255, 9),
        );
        p.circle_filled(
            Pos2::new(pill.min.x + 11.0, pill.center().y),
            3.4,
            status_color,
        );
        p.text(
            Pos2::new(pill.min.x + 19.0, pill.center().y),
            Align2::LEFT_CENTER,
            chrome::truncate(p, &status_text, status_font.clone(), pill_w - 28.0),
            status_font,
            if self.running_client.is_some() {
                VoxPalette::GRASS
            } else {
                VoxPalette::TEXT
            },
        );
        let status_resp = ui.interact(
            pill,
            ui.id().with("vox_context_status"),
            egui::Sense::click(),
        );
        if status_resp.clicked() {
            self.active_tab = LauncherTab::Settings;
            self.settings_section = SettingsSection::Console;
            self.tab_changed_at = Instant::now();
        }
    }

    /// Página de Inicio: hero con arte voxel + dock de juego + novedades + mundos recientes.
    fn draw_home_view(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let margin = 18.0;
        let context_rect = Rect::from_min_max(
            rect.min,
            Pos2::new(rect.max.x, rect.min.y + CONTEXT_BAR_HEIGHT),
        );
        let subtitle = format!(
            "Bienvenido, {} · {}",
            self.prefs.player_name,
            self.active_build()
                .map(|b| b.name.clone())
                .unwrap_or_else(|| "Perfil local".to_string())
        );
        self.draw_context_bar(ui, context_rect, "Inicio", &subtitle);

        let body = Rect::from_min_max(Pos2::new(rect.min.x, context_rect.max.y), rect.max);
        let width = (body.width() - margin * 2.0).max(400.0);
        let available_h = body.height() - 12.0;
        let news_h = 150.0_f32.min((available_h * 0.27).max(120.0));
        let recent_h = 74.0;
        let gap = 12.0;
        let hero_h = (available_h - news_h - recent_h - gap * 2.0).max(220.0);
        let hero = Rect::from_min_size(
            Pos2::new(body.min.x + margin, body.min.y + 12.0),
            Vec2::new(width, hero_h),
        );

        // Fondo del hero + animación viva.
        {
            let p = ui.painter();
            let anim_t = if self.capture_preview.is_some() {
                4.2
            } else {
                self.app_start.elapsed().as_secs_f32()
            };
            let clip = ui.clip_rect();
            let painter = p.with_clip_rect(hero.intersect(clip));
            paint_cover_image(&painter, &self.art.meadow_hero, hero, Color32::WHITE);
            paint_animated_meadow_overlay(&painter, hero, anim_t);
            chrome::vertical_gradient(
                &painter,
                Rect::from_min_max(
                    Pos2::new(hero.min.x, hero.min.y + hero.height() * 0.46),
                    hero.max,
                ),
                Color32::TRANSPARENT,
                Color32::from_rgba_unmultiplied(13, 11, 10, 242),
            );
            chrome::horizontal_gradient(
                &painter,
                Rect::from_min_max(
                    hero.min,
                    Pos2::new(hero.min.x + hero.width() * 0.58, hero.max.y),
                ),
                Color32::from_rgba_unmultiplied(10, 9, 8, 150),
                Color32::TRANSPARENT,
            );
            painter.rect_stroke(
                hero,
                CornerRadius::ZERO,
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
                StrokeKind::Inside,
            );
        }

        // Emblema, tagline y versión.
        {
            let p = ui.painter().with_clip_rect(hero);
            let native = self.art.vox_title.size_vec2();
            let logo_h = 72.0_f32.min(hero.height() * 0.26);
            let logo_w = if native.y > 0.0 {
                logo_h * (native.x / native.y)
            } else {
                180.0
            };
            let logo_rect = Rect::from_min_size(
                Pos2::new(hero.min.x + 26.0, hero.min.y + 20.0),
                Vec2::new(logo_w, logo_h),
            );
            p.image(
                self.art.vox_title.id(),
                logo_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
            let tagline = "Mundo abierto voxel  ·  3 dimensiones  ·  24 biomas";
            p.text(
                Pos2::new(logo_rect.min.x + 8.0, logo_rect.max.y + 6.0),
                Align2::LEFT_TOP,
                tagline,
                FontId::proportional(12.5),
                Color32::from_rgb(238, 232, 219),
            );

            // Insignia de versión arriba a la derecha.
            let badge_font = FontId::proportional(10.0);
            let badge_text = "v0.2.1-dev · RTGI";
            let badge_w = p
                .layout_no_wrap(badge_text.to_string(), badge_font.clone(), VoxPalette::TEXT)
                .size()
                .x
                + 24.0;
            let badge = Rect::from_min_size(
                Pos2::new(hero.max.x - badge_w - 20.0, hero.min.y + 18.0),
                Vec2::new(badge_w, 24.0),
            );
            p.rect_filled(
                badge,
                CornerRadius::same(12),
                Color32::from_rgba_unmultiplied(12, 10, 9, 150),
            );
            p.circle_filled(
                Pos2::new(badge.min.x + 11.0, badge.center().y),
                3.2,
                VoxPalette::TEAL,
            );
            p.text(
                Pos2::new(badge.min.x + 18.0, badge.center().y),
                Align2::LEFT_CENTER,
                badge_text,
                badge_font,
                Color32::from_rgb(238, 232, 219),
            );
        }

        // Selector de dimensión bajo el tagline.
        let mut picked_dimension = None;
        {
            let dim_rect = Rect::from_min_size(
                Pos2::new(hero.min.x + 28.0, hero.min.y + 20.0 + 72.0 + 30.0),
                Vec2::new(300.0, 34.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(dim_rect), |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(
                        egui::RichText::new("Dimensión")
                            .size(10.5)
                            .color(Color32::from_rgb(214, 204, 188)),
                    );
                    picked_dimension = dimension_pill_selector(ui, self.prefs.start_dimension);
                });
            });
        }
        if let Some(dim) = picked_dimension
            && self.prefs.start_dimension != dim
        {
            self.prefs.start_dimension = dim;
            let _ = self.save_settings_and_prefs();
        }

        // Accesos rápidos a la derecha del hero.
        let mut quick_action: Option<u8> = None;
        if hero.height() >= 340.0 {
            let qa_w = 196.0_f32;
            let qa_h = 112.0_f32;
            let qa = Rect::from_min_size(
                Pos2::new(hero.max.x - qa_w - 20.0, hero.min.y + 64.0),
                Vec2::new(qa_w, qa_h),
            );
            let p = ui.painter();
            chrome::glass_card(
                p,
                qa,
                10,
                Color32::from_rgba_unmultiplied(15, 13, 11, 182),
                VoxPalette::BORDER,
                false,
            );
            p.text(
                Pos2::new(qa.min.x + 12.0, qa.min.y + 13.0),
                Align2::LEFT_CENTER,
                "ACCESOS",
                FontId::proportional(8.5),
                VoxPalette::TEAL,
            );
            let rows = [
                ("Mundos", NavIcon::Worlds),
                ("Instalaciones", NavIcon::Builds),
                ("Ajustes", NavIcon::Settings),
            ];
            for (index, (label, icon)) in rows.iter().enumerate() {
                let row = Rect::from_min_size(
                    Pos2::new(qa.min.x + 8.0, qa.min.y + 24.0 + index as f32 * 26.0),
                    Vec2::new(qa.width() - 16.0, 24.0),
                );
                let resp = ui.interact(
                    row,
                    ui.id().with(("vox_hero_quick", index)),
                    egui::Sense::click(),
                );
                if resp.hovered() {
                    p.rect_filled(
                        row,
                        CornerRadius::same(6),
                        Color32::from_rgba_unmultiplied(255, 255, 255, 16),
                    );
                }
                chrome::paint_nav_icon(
                    p,
                    Pos2::new(row.min.x + 11.0, row.center().y),
                    15.0,
                    *icon,
                    if resp.hovered() {
                        VoxPalette::TEAL
                    } else {
                        VoxPalette::MUTED
                    },
                );
                p.text(
                    Pos2::new(row.min.x + 24.0, row.center().y),
                    Align2::LEFT_CENTER,
                    *label,
                    FontId::proportional(10.5),
                    VoxPalette::TEXT,
                );
                if resp.clicked() {
                    quick_action = Some(index as u8);
                }
            }
        }
        match quick_action {
            Some(0) => {
                self.active_tab = LauncherTab::Worlds;
                self.tab_changed_at = Instant::now();
            }
            Some(1) => {
                self.active_tab = LauncherTab::Builds;
                self.tab_changed_at = Instant::now();
            }
            Some(2) => {
                self.active_tab = LauncherTab::Settings;
                self.settings_section = SettingsSection::General;
                self.tab_changed_at = Instant::now();
            }
            _ => {}
        }

        // Dock de juego (equivalente a la tarjeta PLAY del launcher oficial).
        let dock_h = 112.0;
        let dock = Rect::from_min_max(
            Pos2::new(hero.min.x + 18.0, hero.max.y - dock_h - 18.0),
            Pos2::new(hero.max.x - 18.0, hero.max.y - 18.0),
        );
        {
            let p = ui.painter();
            chrome::glass_card(
                p,
                dock,
                12,
                Color32::from_rgba_unmultiplied(18, 15, 13, 228),
                Color32::from_rgba_unmultiplied(210, 190, 160, 80),
                true,
            );
        }

        let mut open_worlds = false;
        let mut open_builds = false;
        let mut picked_preset = None;
        let mut launch_now = false;
        let mut stop_now = false;

        // Fila 1: mundo + instalación + JUGAR.
        let row1_y = dock.min.y + 12.0;
        let world_rect =
            Rect::from_min_size(Pos2::new(dock.min.x + 14.0, row1_y), Vec2::new(232.0, 56.0));
        let build_rect = Rect::from_min_size(
            Pos2::new(world_rect.max.x + 10.0, row1_y),
            Vec2::new(204.0, 54.0),
        );
        let play_w = 198.0;
        let play_rect = Rect::from_min_size(
            Pos2::new(dock.max.x - 14.0 - play_w, row1_y),
            Vec2::new(play_w, 54.0),
        );

        ui.scope_builder(egui::UiBuilder::new().max_rect(world_rect), |ui| {
            ui.horizontal_centered(|ui| {
                let resp = world_selector_chip(
                    ui,
                    &self.art,
                    &self.prefs.world_name,
                    self.prefs.start_biome,
                    self.prefs.start_dimension,
                    232.0,
                );
                if resp.clicked() {
                    open_worlds = true;
                }
            });
        });

        let build_name = self
            .active_build()
            .map(|b| b.name.clone())
            .unwrap_or_else(|| "Sin instalación".to_string());
        let channel_label = self
            .active_build()
            .map(|b| b.channel.label())
            .unwrap_or("—");
        let channel_color = self
            .active_build()
            .map(|b| b.channel.color())
            .unwrap_or(VoxPalette::FAINT);
        ui.scope_builder(egui::UiBuilder::new().max_rect(build_rect), |ui| {
            if chrome::build_chip(ui, &build_name, channel_label, channel_color, 204.0).clicked() {
                open_builds = true;
            }
        });

        let is_running = self.running_client.is_some();
        ui.scope_builder(egui::UiBuilder::new().max_rect(play_rect), |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if is_running {
                    if terracotta_button(ui, "Detener", true).clicked() {
                        stop_now = true;
                    }
                    ui.add_space(6.0);
                    let _ = hero_grass_play_button(ui, Vec2::new(132.0, 54.0), true, false);
                } else {
                    let resp = hero_grass_play_button(ui, Vec2::new(198.0, 54.0), false, true);
                    if resp.clicked() {
                        launch_now = true;
                    }
                }
            });
        });

        // Fila 2: calidad + estado.
        {
            let row2_y = dock.max.y - 34.0;
            ui.painter().text(
                Pos2::new(dock.min.x + 16.0, row2_y + 13.0),
                Align2::LEFT_CENTER,
                "Calidad",
                FontId::proportional(10.5),
                VoxPalette::MUTED,
            );
            let preset_rect =
                Rect::from_min_size(Pos2::new(dock.min.x + 74.0, row2_y), Vec2::new(270.0, 27.0));
            let home_preset = self
                .active_build()
                .map(|b| b.preset)
                .unwrap_or(self.settings.graphics.preset);
            ui.scope_builder(egui::UiBuilder::new().max_rect(preset_rect), |ui| {
                picked_preset = chrome::compact_preset_picker(ui, home_preset);
            });
            let detail = match self.active_build() {
                Some(b) => format!(
                    "{} · Semilla {} · {}",
                    preset_profile_label(b.preset),
                    b.seed,
                    b.start_dimension.display_name()
                ),
                None => "Crea una instalación para jugar".to_string(),
            };
            ui.painter().text(
                Pos2::new(dock.max.x - 16.0, row2_y + 13.0),
                Align2::RIGHT_CENTER,
                chrome::truncate(ui.painter(), &detail, FontId::proportional(10.5), 420.0),
                FontId::proportional(10.5),
                VoxPalette::FAINT,
            );
        }

        if open_worlds {
            self.active_tab = LauncherTab::Worlds;
            self.tab_changed_at = Instant::now();
        }
        if open_builds {
            self.active_tab = LauncherTab::Builds;
            self.tab_changed_at = Instant::now();
        }
        if let Some(preset) = picked_preset {
            self.apply_preset(preset);
        }
        if stop_now {
            self.stop_running_client();
        }
        if launch_now {
            self.launch_active_build();
        }

        // Novedades.
        let news_top = hero.max.y + gap;
        let news_header_h = 24.0;
        let cards_y = news_top + news_header_h;
        let card_gap = 10.0;
        let card_w = ((width - card_gap * 2.0) / 3.0).max(180.0);
        let card_h = (news_h - news_header_h).max(90.0);
        ui.painter().text(
            Pos2::new(hero.min.x, news_top + 10.0),
            Align2::LEFT_CENTER,
            "Novedades",
            FontId::proportional(14.0),
            VoxPalette::TEXT,
        );
        ui.painter().text(
            Pos2::new(hero.min.x + 88.0, news_top + 10.0),
            Align2::LEFT_CENTER,
            "·  lo último de Vox",
            FontId::proportional(10.5),
            VoxPalette::FAINT,
        );
        for (index, item) in LAUNCHER_NEWS.iter().enumerate() {
            let card_rect = Rect::from_min_size(
                Pos2::new(hero.min.x + index as f32 * (card_w + card_gap), cards_y),
                Vec2::new(card_w, card_h),
            );
            let mut clicked = false;
            ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                let resp = chrome::news_card(
                    ui,
                    &NewsCard {
                        tag: item.tag,
                        title: item.title,
                        excerpt: item.excerpt,
                        accent: item.accent,
                        uv: item.uv,
                    },
                    &self.art.meadow_hero,
                    Vec2::new(card_w, card_h),
                );
                clicked = resp.clicked();
            });
            if clicked {
                self.news_open = Some(index);
            }
        }

        // Mundos recientes.
        let recent_top = cards_y + card_h + gap;
        ui.painter().text(
            Pos2::new(hero.min.x, recent_top + 10.0),
            Align2::LEFT_CENTER,
            "Mundos recientes",
            FontId::proportional(13.0),
            VoxPalette::TEXT,
        );
        let manage_resp = ui.interact(
            Rect::from_min_size(
                Pos2::new(hero.min.x + 136.0, recent_top + 1.0),
                Vec2::new(96.0, 20.0),
            ),
            ui.id().with("vox_home_manage_worlds"),
            egui::Sense::click(),
        );
        ui.painter().text(
            Pos2::new(hero.min.x + 138.0, recent_top + 10.0),
            Align2::LEFT_CENTER,
            "Gestionar >",
            FontId::proportional(10.5),
            if manage_resp.hovered() {
                VoxPalette::TEAL
            } else {
                VoxPalette::FAINT
            },
        );
        if manage_resp.clicked() {
            self.active_tab = LauncherTab::Worlds;
            self.tab_changed_at = Instant::now();
        }

        let mut launch_world: Option<(String, u64, Option<BiomeId>, DimensionId)> = None;
        let worlds: Vec<SavedWorldEntry> = self.worlds.iter().take(3).cloned().collect();
        let recent_card_w = ((width - card_gap * 2.0) / 3.0).max(180.0);
        for (index, world) in worlds.iter().enumerate() {
            let card = Rect::from_min_size(
                Pos2::new(
                    hero.min.x + index as f32 * (recent_card_w + card_gap),
                    recent_top + 22.0,
                ),
                Vec2::new(recent_card_w, recent_h - 24.0),
            );
            let resp = ui.interact(
                card,
                ui.id().with(("vox_recent_world", index)),
                egui::Sense::click(),
            );
            let p = ui.painter();
            chrome::glass_card(
                p,
                card,
                8,
                if resp.hovered() {
                    VoxPalette::CARD_HI
                } else {
                    VoxPalette::CARD
                },
                VoxPalette::BORDER_HI,
                false,
            );
            let icon_rect = Rect::from_center_size(
                Pos2::new(card.min.x + 24.0, card.center().y),
                Vec2::splat(26.0),
            );
            if world.meta.active_dimension != DimensionId::Overworld {
                paint_voxel_icon(
                    ui.ctx(),
                    p,
                    icon_rect,
                    dimension_signature_voxel(world.meta.active_dimension),
                );
            } else if let Some(biome) = world.meta.start_biome {
                paint_voxel_icon(ui.ctx(), p, icon_rect, biome_signature_voxel(biome));
            } else {
                p.image(
                    self.art.grass_emblem.id(),
                    icon_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            p.text(
                Pos2::new(card.min.x + 44.0, card.center().y - 7.0),
                Align2::LEFT_CENTER,
                chrome::truncate(
                    p,
                    &world.meta.name,
                    FontId::proportional(12.0),
                    card.width() - 88.0,
                ),
                FontId::proportional(12.0),
                VoxPalette::TEXT,
            );
            p.text(
                Pos2::new(card.min.x + 44.0, card.center().y + 9.0),
                Align2::LEFT_CENTER,
                format!(
                    "Semilla {} · {}",
                    world.meta.seed,
                    format_bytes(world.size_bytes)
                ),
                FontId::proportional(9.5),
                VoxPalette::FAINT,
            );
            let tri = Pos2::new(card.max.x - 20.0, card.center().y);
            p.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(tri.x - 4.0, tri.y - 6.0),
                    Pos2::new(tri.x + 5.0, tri.y),
                    Pos2::new(tri.x - 4.0, tri.y + 6.0),
                ],
                if resp.hovered() {
                    VoxPalette::GRASS
                } else {
                    VoxPalette::MUTED
                },
                Stroke::NONE,
            ));
            if resp.clicked() {
                launch_world = Some((
                    world.folder_name.clone(),
                    world.meta.seed,
                    world.meta.start_biome,
                    world.meta.active_dimension,
                ));
            }
        }
        if let Some((world, seed, biome, dimension)) = launch_world
            && self.running_client.is_none()
        {
            let preset = self.settings.graphics.preset;
            let build_name = self
                .active_build()
                .map(|b| b.name.clone())
                .unwrap_or_else(|| "Vox".to_string());
            self.begin_launch(world, build_name, seed, biome, dimension, preset);
        }

        if worlds.len() < 3 {
            let index = worlds.len();
            let card = Rect::from_min_size(
                Pos2::new(
                    hero.min.x + index as f32 * (recent_card_w + card_gap),
                    recent_top + 22.0,
                ),
                Vec2::new(recent_card_w, recent_h - 24.0),
            );
            let resp = ui.interact(
                card,
                ui.id().with(("vox_recent_create", index)),
                egui::Sense::click(),
            );
            chrome::glass_card(
                ui.painter(),
                card,
                8,
                VoxPalette::CARD,
                VoxPalette::BORDER,
                false,
            );
            ui.painter().text(
                card.center(),
                Align2::CENTER_CENTER,
                "Nuevo mundo",
                FontId::proportional(11.5),
                if resp.hovered() {
                    VoxPalette::TEAL
                } else {
                    VoxPalette::MUTED
                },
            );
            if resp.clicked() {
                self.active_tab = LauncherTab::Worlds;
                self.tab_changed_at = Instant::now();
            }
        }
    }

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
                    self.active_tab = LauncherTab::Home;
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
                    .layout_no_wrap(
                        status_txt.to_string(),
                        status_font.clone(),
                        MeadowPalette::CREAM_TEXT,
                    )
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

    /// Instalaciones: perfiles de lanzamiento equivalentes a `launcher_profiles.json`.
    fn draw_builds_view(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let context_rect = Rect::from_min_max(
            rect.min,
            Pos2::new(rect.max.x, rect.min.y + CONTEXT_BAR_HEIGHT),
        );
        self.draw_context_bar(
            ui,
            context_rect,
            "Instalaciones",
            "Perfiles con canal, calidad, mundo y semilla — como el launcher oficial.",
        );
        let body = Rect::from_min_max(Pos2::new(rect.min.x, context_rect.max.y), rect.max);
        let content_w = (body.width() - 48.0).max(420.0);
        let content = Rect::from_min_size(
            Pos2::new(
                body.min.x + (body.width() - content_w) * 0.5,
                body.min.y + 16.0,
            ),
            Vec2::new(content_w, body.height() - 24.0),
        );

        let mut create_new = false;
        ui.scope_builder(egui::UiBuilder::new().max_rect(content), |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Tus instalaciones")
                            .size(17.0)
                            .strong()
                            .color(VoxPalette::TEXT),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "{} perfiles · la activa se usa al pulsar JUGAR",
                            self.prefs.builds.len()
                        ))
                        .size(10.5)
                        .color(VoxPalette::FAINT),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if chrome::solid_button(ui, "Nueva instalación", 168.0, VoxPalette::GRASS)
                        .clicked()
                    {
                        create_new = true;
                    }
                });
            });

            ui.add_space(14.0);
            let mut action = BuildCardAction::None;
            egui::ScrollArea::vertical()
                .id_salt("vox_builds_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let gap = 12.0;
                    let card_h = 156.0;
                    let card_w = ((ui.available_width() - gap) * 0.5).max(300.0);
                    let builds = self.prefs.builds.clone();
                    let rows = builds.len().div_ceil(2).max(1);
                    for row in 0..rows {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for col in 0..2 {
                                let index = row * 2 + col;
                                let Some(build) = builds.get(index) else {
                                    break;
                                };
                                let (card, _) = ui.allocate_exact_size(
                                    Vec2::new(card_w, card_h),
                                    egui::Sense::hover(),
                                );
                                let card_action = self.draw_build_card(
                                    ui,
                                    card,
                                    build,
                                    build.id == self.prefs.active_build,
                                );
                                if !matches!(card_action, BuildCardAction::None) {
                                    action = card_action;
                                }
                            }
                        });
                        ui.add_space(gap);
                    }

                    ui.add_space(6.0);
                    let cw = ((ui.available_width() - gap) * 0.5).max(260.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        let (create_card, create_resp) =
                            ui.allocate_exact_size(Vec2::new(cw, 86.0), egui::Sense::click());
                        chrome::glass_card(
                            ui.painter(),
                            create_card,
                            12,
                            if create_resp.hovered() {
                                VoxPalette::CARD_HI
                            } else {
                                Color32::from_rgba_unmultiplied(22, 19, 16, 220)
                            },
                            VoxPalette::BORDER_HI,
                            false,
                        );
                        let plus_c = Pos2::new(create_card.min.x + 28.0, create_card.center().y);
                        ui.painter().circle_stroke(
                            plus_c,
                            12.0,
                            Stroke::new(1.2_f32, VoxPalette::TEAL),
                        );
                        ui.painter().line_segment(
                            [plus_c + Vec2::new(-5.0, 0.0), plus_c + Vec2::new(5.0, 0.0)],
                            Stroke::new(1.6_f32, VoxPalette::TEAL),
                        );
                        ui.painter().line_segment(
                            [plus_c + Vec2::new(0.0, -5.0), plus_c + Vec2::new(0.0, 5.0)],
                            Stroke::new(1.6_f32, VoxPalette::TEAL),
                        );
                        ui.painter().text(
                            Pos2::new(create_card.min.x + 50.0, create_card.center().y - 8.0),
                            Align2::LEFT_CENTER,
                            "Nueva instalación",
                            FontId::proportional(13.0),
                            VoxPalette::TEXT,
                        );
                        ui.painter().text(
                            Pos2::new(create_card.min.x + 50.0, create_card.center().y + 10.0),
                            Align2::LEFT_CENTER,
                            "Canal, calidad, mundo y semilla",
                            FontId::proportional(9.5),
                            VoxPalette::FAINT,
                        );
                        if create_resp.clicked() {
                            create_new = true;
                        }

                        let (tip_card, _) =
                            ui.allocate_exact_size(Vec2::new(cw, 86.0), egui::Sense::hover());
                        chrome::glass_card(
                            ui.painter(),
                            tip_card,
                            12,
                            Color32::from_rgba_unmultiplied(20, 17, 15, 180),
                            VoxPalette::BORDER,
                            false,
                        );
                        ui.painter().text(
                            Pos2::new(tip_card.min.x + 16.0, tip_card.min.y + 18.0),
                            Align2::LEFT_CENTER,
                            "CONSEJO",
                            FontId::proportional(8.5),
                            VoxPalette::AMBER,
                        );
                        ui.painter().text(
                            Pos2::new(tip_card.min.x + 16.0, tip_card.min.y + 40.0),
                            Align2::LEFT_CENTER,
                            "La instalación activa se usa al pulsar JUGAR.",
                            FontId::proportional(10.5),
                            VoxPalette::MUTED,
                        );
                        ui.painter().text(
                            Pos2::new(tip_card.min.x + 16.0, tip_card.min.y + 58.0),
                            Align2::LEFT_CENTER,
                            "Duplica un perfil para probar otro preset sin perder el actual.",
                            FontId::proportional(9.5),
                            VoxPalette::FAINT,
                        );
                    });
                });

            match action {
                BuildCardAction::None => {}
                BuildCardAction::Activate(id) => self.set_active_build(&id),
                BuildCardAction::Play(id) => {
                    if self.running_client.is_some() {
                        self.status_toast = Some((
                            "Ya hay una partida de Vox en ejecución.".to_string(),
                            VoxPalette::AMBER,
                        ));
                    } else if let Some(build) =
                        self.prefs.builds.iter().find(|b| b.id == id).cloned()
                    {
                        self.set_active_build(&id);
                        self.apply_build_to_session(&build);
                        self.begin_launch(
                            build.world_name.clone(),
                            build.name.clone(),
                            build.seed,
                            build.start_biome,
                            build.start_dimension,
                            build.preset,
                        );
                    }
                }
                BuildCardAction::Edit(id) => self.open_edit_build(&id),
                BuildCardAction::Duplicate(id) => self.open_duplicate_build(&id),
                BuildCardAction::Delete(id) => self.request_delete_build(&id),
            }
        });

        if create_new {
            self.open_new_build_editor();
        }
    }

    fn draw_build_card(
        &self,
        ui: &mut egui::Ui,
        rect: Rect,
        build: &BuildProfile,
        active: bool,
    ) -> BuildCardAction {
        let mut card_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));
        let ui = &mut card_ui;
        let mut action = BuildCardAction::None;
        let p = ui.painter();
        chrome::glass_card(
            p,
            rect,
            12,
            if active {
                Color32::from_rgba_unmultiplied(27, 33, 29, 244)
            } else {
                VoxPalette::CARD
            },
            VoxPalette::BORDER_HI,
            active,
        );

        // Icono voxel de la dimensión.
        let icon_rect = Rect::from_min_size(rect.min + Vec2::new(16.0, 16.0), Vec2::splat(46.0));
        p.rect_filled(
            icon_rect,
            CornerRadius::same(8),
            Color32::from_rgb(17, 14, 12),
        );
        p.rect_stroke(
            icon_rect,
            CornerRadius::same(8),
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 22)),
            StrokeKind::Inside,
        );
        paint_voxel_icon(
            ui.ctx(),
            p,
            icon_rect.shrink(6.0),
            dimension_signature_voxel(build.start_dimension),
        );

        p.text(
            Pos2::new(icon_rect.max.x + 12.0, rect.min.y + 24.0),
            Align2::LEFT_CENTER,
            chrome::truncate(
                p,
                &build.name,
                FontId::proportional(15.5),
                rect.width() - 160.0,
            ),
            FontId::proportional(15.5),
            VoxPalette::TEXT,
        );
        // Canal.
        let ch_font = FontId::proportional(9.5);
        let ch_w =
            p.layout_no_wrap(
                build.channel.label().to_string(),
                ch_font.clone(),
                VoxPalette::TEXT,
            )
            .size()
            .x + 14.0;
        let ch_rect = Rect::from_min_size(
            Pos2::new(icon_rect.max.x + 12.0, rect.min.y + 36.0),
            Vec2::new(ch_w, 17.0),
        );
        p.rect_filled(
            ch_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(
                build.channel.color().r(),
                build.channel.color().g(),
                build.channel.color().b(),
                30,
            ),
        );
        p.text(
            ch_rect.center(),
            Align2::CENTER_CENTER,
            build.channel.label(),
            ch_font,
            build.channel.color(),
        );
        p.text(
            Pos2::new(ch_rect.max.x + 8.0, ch_rect.center().y),
            Align2::LEFT_CENTER,
            chrome::truncate(
                p,
                &format!(
                    "{} · {} · Vox 0.2.1-dev",
                    preset_profile_label(build.preset),
                    build.start_dimension.display_name()
                ),
                FontId::proportional(10.0),
                (rect.max.x - ch_rect.max.x - 80.0).max(40.0),
            ),
            FontId::proportional(10.0),
            VoxPalette::FAINT,
        );

        p.text(
            Pos2::new(rect.min.x + 16.0, rect.min.y + 76.0),
            Align2::LEFT_CENTER,
            format!("Mundo: {}", build.world_name),
            FontId::proportional(11.0),
            VoxPalette::MUTED,
        );
        p.text(
            Pos2::new(rect.min.x + 16.0, rect.min.y + 93.0),
            Align2::LEFT_CENTER,
            format!(
                "Semilla {} · {}{}",
                build.seed,
                build.start_dimension.display_name(),
                build
                    .start_biome
                    .map(|b| format!(" · {}", b.display_name()))
                    .unwrap_or_default()
            ),
            FontId::proportional(10.0),
            VoxPalette::FAINT,
        );
        if !build.notes.trim().is_empty() {
            p.text(
                Pos2::new(rect.min.x + 16.0, rect.min.y + 112.0),
                Align2::LEFT_CENTER,
                chrome::truncate(
                    p,
                    &build.notes,
                    FontId::proportional(10.0),
                    rect.width() - 32.0,
                ),
                FontId::proportional(10.0),
                VoxPalette::MUTED,
            );
        }

        if active {
            let badge = Rect::from_min_size(
                Pos2::new(rect.max.x - 74.0, rect.min.y + 14.0),
                Vec2::new(58.0, 18.0),
            );
            p.rect_filled(
                badge,
                CornerRadius::same(9),
                Color32::from_rgba_unmultiplied(86, 224, 204, 28),
            );
            p.text(
                badge.center(),
                Align2::CENTER_CENTER,
                "ACTIVA",
                FontId::proportional(9.0),
                VoxPalette::TEAL,
            );
        }

        // Botones inferiores.
        let btn_y = rect.max.y - 34.0;
        let mut x = rect.min.x + 16.0;
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(Rect::from_min_size(
                Pos2::new(x, btn_y),
                Vec2::new(74.0, 28.0),
            )),
            |ui| {
                if chrome::solid_button(ui, "▶ Jugar", 74.0, VoxPalette::GRASS).clicked() {
                    action = BuildCardAction::Play(build.id.clone());
                }
            },
        );
        x += 74.0 + 8.0;
        for (label, width) in [
            ("Editar", 62.0_f32),
            ("Duplicar", 70.0_f32),
            ("Eliminar", 68.0_f32),
        ] {
            let button_action = match label {
                "Editar" => BuildCardAction::Edit(build.id.clone()),
                "Duplicar" => BuildCardAction::Duplicate(build.id.clone()),
                _ => BuildCardAction::Delete(build.id.clone()),
            };
            let rect_b = Rect::from_min_size(Pos2::new(x, btn_y), Vec2::new(width, 28.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(rect_b), |ui| {
                if chrome::ghost_button(ui, label, width).clicked() {
                    action = button_action;
                }
            });
            x += width + 8.0;
        }
        if !active && rect.width() >= 430.0 {
            ui.scope_builder(
                egui::UiBuilder::new().max_rect(Rect::from_min_size(
                    Pos2::new(rect.max.x - 16.0 - 78.0, btn_y),
                    Vec2::new(78.0, 28.0),
                )),
                |ui| {
                    if chrome::ghost_button(ui, "Activar", 78.0).clicked() {
                        action = BuildCardAction::Activate(build.id.clone());
                    }
                },
            );
        }
        action
    }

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
                                picked_dim =
                                    dimension_pill_selector(ui, self.prefs.start_dimension);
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
        let right_slot =
            Rect::from_min_max(Pos2::new(inner.max.x - play_zone_w, inner.min.y), inner.max);
        ui.scope_builder(egui::UiBuilder::new().max_rect(right_slot), |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if is_running {
                    if terracotta_button(ui, "Detener", true).clicked() {
                        self.stop_running_client();
                    }
                    ui.add_space(6.0);
                    let _ = hero_grass_play_button(ui, Vec2::new(152.0, 56.0), true, false);
                } else {
                    let play_resp = hero_grass_play_button(ui, Vec2::new(212.0, 58.0), false, true);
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
                ui.label(
                    egui::RichText::new("Mundos guardados")
                        .size(15.0)
                        .strong()
                        .color(MeadowPalette::CREAM_TEXT),
                );
                ui.add_space(8.0);
                let count_txt = match self.worlds.len() {
                    0 => "Crea tu primer mundo o pulsa Jugar para empezar".to_string(),
                    1 => "1 mundo guardado en .vox-data/saves/".to_string(),
                    n => format!("{n} mundos guardados en .vox-data/saves/"),
                };
                ui.label(
                    egui::RichText::new(count_txt)
                        .size(10.5)
                        .color(MeadowPalette::PARCHMENT_TEXT),
                );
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
                            self.active_tab = LauncherTab::Home;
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
                                                    Color32::from_rgba_unmultiplied(
                                                        116, 94, 70, 130,
                                                    )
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
                                        if grass_action_button(ui, "▶ Jugar", can_play).clicked()
                                        {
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
                                                let confirming =
                                                    self.pending_delete_folder.as_deref()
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
                self.active_tab = LauncherTab::Home;
            }
            if let Some((folder, seed, biome, dim)) = action_play {
                self.active_tab = LauncherTab::Home;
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
                    egui::RichText::new("Secciones")
                        .size(11.0)
                        .color(MeadowPalette::PARCHMENT_TEXT),
                );
                ui.add_space(6.0);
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
                SettingsSection::General => self.draw_settings_general_section(ui),
                SettingsSection::Graphics => self.draw_settings_graphics_section(ui),
                SettingsSection::Storage => self.draw_settings_storage_section(ui),
                SettingsSection::Console => self.draw_settings_console_section(ctx, ui),
            }
        });
    }

    fn draw_settings_general_section(&mut self, ui: &mut egui::Ui) {
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Perfil local");
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let (face_rect, _) =
                    ui.allocate_exact_size(Vec2::splat(52.0), egui::Sense::hover());
                chrome::paint_face(
                    ui.painter(),
                    face_rect,
                    self.app_start.elapsed().as_secs_f32(),
                );
                ui.add_space(4.0);
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Nombre de jugador")
                            .size(11.0)
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.prefs.player_name)
                            .desired_width(240.0)
                            .hint_text("Aventurero"),
                    );
                    if resp.lost_focus() {
                        if self.prefs.player_name.trim().is_empty() {
                            self.prefs.player_name = "Aventurero".to_string();
                        }
                        let _ = self.save_settings_and_prefs();
                    }
                    ui.label(
                        egui::RichText::new("Se guarda en .vox-data/config/launcher.toml")
                            .size(9.5)
                            .color(MeadowPalette::MUTED_EARTH),
                    );
                });
            });
        });

        ui.add_space(7.0);

        let mut selected_build: Option<String> = None;
        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Instalación activa");
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for build in &self.prefs.builds {
                    let active = build.id == self.prefs.active_build;
                    if vox_chip_button(ui, &build.name, active).clicked() && !active {
                        selected_build = Some(build.id.clone());
                    }
                }
            });
            if let Some(build) = self.active_build().cloned() {
                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new(format!(
                        "{} · {} · Mundo {} · Semilla {}",
                        build.channel.label(),
                        preset_profile_label(build.preset),
                        build.world_name,
                        build.seed
                    ))
                    .size(11.0)
                    .color(MeadowPalette::MUTED_EARTH),
                );
            }
        });
        if let Some(id) = selected_build {
            self.set_active_build(&id);
        }

        ui.add_space(7.0);

        draw_carved_stone_card(ui, |ui| {
            vox_section_header(ui, "Acerca de Vox Launcher");
            ui.add_space(4.0);
            egui::Grid::new("vox_about_grid")
                .num_columns(2)
                .spacing(Vec2::new(16.0, 4.0))
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("Versión").size(11.0));
                    ui.label(
                        egui::RichText::new("0.2.1-dev · Chrome estilo Minecraft Launcher")
                            .size(11.0)
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    ui.end_row();
                    ui.label(egui::RichText::new("Proyecto").size(11.0));
                    ui.label(
                        egui::RichText::new(display_clean_path(&self.project_root))
                            .size(11.0)
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    ui.end_row();
                    ui.label(egui::RichText::new("Entorno Rust").size(11.0));
                    ui.label(
                        egui::RichText::new(display_clean_path(&self.rust_root))
                            .size(11.0)
                            .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    ui.end_row();
                    ui.label(egui::RichText::new("Instalaciones").size(11.0));
                    ui.label(
                        egui::RichText::new(format!(
                            "{} perfiles guardados",
                            self.prefs.builds.len()
                        ))
                        .size(11.0)
                        .color(MeadowPalette::PARCHMENT_TEXT),
                    );
                    ui.end_row();
                });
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
            let preset = self.settings.graphics.preset;
            self.prefs.profile_name = preset_profile_label(preset).to_string();
            if let Some(build) = self.active_build_mut() {
                build.preset = preset;
            }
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
    // ========================================================================
    //  Modales: novedades, instalaciones y overlay de lanzamiento
    // ========================================================================

    fn paint_modal_veil(ctx: &egui::Context, salt: &'static str) {
        let veil = ctx.layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::new(salt)));
        veil.rect_filled(
            ctx.screen_rect(),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(6, 5, 4, 170),
        );
    }

    fn draw_news_modal(&mut self, ctx: &egui::Context) {
        let Some(index) = self.news_open else {
            return;
        };
        let Some(item) = LAUNCHER_NEWS.get(index) else {
            self.news_open = None;
            return;
        };
        let mut close = false;
        egui::Window::new("Novedad")
            .id(egui::Id::new("vox_news_modal"))
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .movable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(540.0, 300.0))
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(26, 22, 19))
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(210, 190, 160, 70),
                    ))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::same(22)),
            )
            .show(ctx, |ui| {
                ui.set_width(496.0);
                ui.label(
                    egui::RichText::new(item.tag.to_uppercase())
                        .size(10.0)
                        .strong()
                        .color(item.accent),
                );
                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new(item.title)
                        .size(21.0)
                        .strong()
                        .color(VoxPalette::TEXT),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(item.body)
                        .size(12.0)
                        .color(Color32::from_rgb(196, 184, 166)),
                );
                ui.add_space(10.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Vox Launcher · {} · leído desde contenido local del launcher",
                        "v0.2.1-dev"
                    ))
                    .size(9.5)
                    .color(VoxPalette::FAINT),
                );
                ui.add_space(8.0);
                if chrome::ghost_button(ui, "Cerrar", 84.0).clicked() {
                    close = true;
                }
            });
        if close || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.news_open = None;
        }
    }

    fn draw_build_editor_modal(&mut self, ctx: &egui::Context) {
        let Some(editor) = self.build_editor.as_mut() else {
            return;
        };
        let mut save = false;
        let mut cancel = false;
        egui::Window::new("Instalación")
            .id(egui::Id::new("vox_build_editor_modal"))
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .movable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(560.0, 500.0))
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(26, 22, 19))
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(210, 190, 160, 70),
                    ))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::same(22)),
            )
            .show(ctx, |ui| {
                ui.set_width(516.0);
                let title = match &editor.mode {
                    BuildEditorMode::New => "Nueva instalación",
                    BuildEditorMode::Edit(_) => "Editar instalación",
                    BuildEditorMode::Duplicate(_) => "Duplicar instalación",
                };
                ui.label(
                    egui::RichText::new(title)
                        .size(19.0)
                        .strong()
                        .color(VoxPalette::TEXT),
                );
                ui.label(
                    egui::RichText::new(
                        "Los perfiles se guardan en launcher.toml, igual que el launcher oficial guarda installations.",
                    )
                    .size(10.5)
                    .color(VoxPalette::MUTED),
                );
                ui.add_space(10.0);

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Nombre").size(11.0));
                    ui.add(
                        egui::TextEdit::singleline(&mut editor.name)
                            .desired_width(340.0)
                            .hint_text("Mi instalación de Vox"),
                    );
                });
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Canal").size(11.0));
                    for channel in BuildChannel::ALL {
                        if chrome::chip(
                            ui,
                            channel.label(),
                            editor.channel == channel,
                            channel.color(),
                            92.0,
                        )
                        .clicked()
                        {
                            editor.channel = channel;
                        }
                    }
                });
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Calidad").size(11.0));
                    if let Some(preset) =
                        chrome::compact_preset_picker(ui, editor.preset)
                    {
                        editor.preset = match preset {
                            GraphicsPreset::Medium => GraphicsPreset::High,
                            GraphicsPreset::Extreme => GraphicsPreset::Ultra,
                            other => other,
                        };
                    }
                });
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Mundo").size(11.0));
                    ui.add(
                        egui::TextEdit::singleline(&mut editor.world_name)
                            .desired_width(200.0)
                            .hint_text("vox-world"),
                    );
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new("Semilla").size(11.0));
                    ui.add(
                        egui::TextEdit::singleline(&mut editor.seed_text)
                            .desired_width(110.0),
                    );
                    if chrome::ghost_button(ui, "Aleatoria", 84.0).clicked() {
                        editor.seed_text = random_seed(
                            editor.seed_text.parse::<u64>().unwrap_or(2026),
                        )
                        .to_string();
                    }
                });
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Dimensión").size(11.0));
                    if let Some(dim) = dimension_pill_selector(ui, editor.dimension) {
                        editor.dimension = dim;
                    }
                });
                ui.add_space(4.0);
                draw_grouped_biome_combobox(
                    ui,
                    "vox_build_biome",
                    300.0,
                    editor.dimension == DimensionId::Overworld,
                    &mut editor.biome,
                );
                ui.add_space(6.0);

                ui.label(egui::RichText::new("Notas").size(11.0));
                ui.add(
                    egui::TextEdit::multiline(&mut editor.notes)
                        .desired_width(516.0)
                        .desired_rows(2)
                        .hint_text("Qué diferencia a esta instalación…"),
                );

                if let Some(error) = &editor.error {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(error)
                            .size(10.5)
                            .color(VoxPalette::RED),
                    );
                }

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if chrome::solid_button(ui, "Guardar instalación", 170.0, VoxPalette::GRASS)
                        .clicked()
                    {
                        save = true;
                    }
                    if chrome::ghost_button(ui, "Cancelar", 90.0).clicked() {
                        cancel = true;
                    }
                });
            });
        if cancel || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.build_editor = None;
            return;
        }
        if save {
            self.save_build_editor();
        }
    }

    fn draw_delete_confirm(&mut self, ctx: &egui::Context) {
        let Some(id) = self.pending_delete_build.clone() else {
            return;
        };
        let build = self.prefs.builds.iter().find(|b| b.id == id).cloned();
        let Some(build) = build else {
            self.pending_delete_build = None;
            return;
        };
        let mut confirm = false;
        let mut cancel = false;
        egui::Window::new("Eliminar instalación")
            .id(egui::Id::new("vox_delete_modal"))
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .movable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(420.0, 172.0))
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(28, 23, 20))
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(224, 112, 92, 90),
                    ))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::same(22)),
            )
            .show(ctx, |ui| {
                ui.set_width(376.0);
                ui.label(
                    egui::RichText::new("Eliminar instalación")
                        .size(17.0)
                        .strong()
                        .color(VoxPalette::TEXT),
                );
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(format!(
                        "¿Quitar «{}» de la lista? Los mundos guardados no se borran.",
                        build.name
                    ))
                    .size(11.5)
                    .color(VoxPalette::MUTED),
                );
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if chrome::solid_button(ui, "Eliminar", 100.0, VoxPalette::RED).clicked() {
                        confirm = true;
                    }
                    if chrome::ghost_button(ui, "Cancelar", 90.0).clicked() {
                        cancel = true;
                    }
                });
            });
        if confirm {
            self.confirm_delete_build();
        } else if cancel {
            self.pending_delete_build = None;
        }
    }

    fn draw_launch_overlay(&mut self, ui: &mut egui::Ui, full: Rect) {
        let Some(overlay) = self.launch_overlay.as_ref() else {
            return;
        };
        let elapsed = overlay.started.elapsed().as_secs_f32();
        let error = match &overlay.result {
            Some(Err(err)) => Some(err.clone()),
            _ => None,
        };
        let success = matches!(&overlay.result, Some(Ok(_)));

        chrome::modal_veil(ui.painter(), full);
        let _ = ui.interact(
            full,
            ui.id().with("vox_launch_overlay_block"),
            egui::Sense::click_and_drag(),
        );
        let panel = Rect::from_center_size(full.center(), Vec2::new(520.0, 286.0));
        chrome::glass_card(
            ui.painter(),
            panel,
            14,
            Color32::from_rgb(24, 20, 17),
            Color32::from_rgba_unmultiplied(210, 190, 160, 80),
            true,
        );
        let p = ui.painter();
        p.text(
            Pos2::new(panel.min.x + 26.0, panel.min.y + 26.0),
            Align2::LEFT_TOP,
            if error.is_some() {
                "No se pudo iniciar Vox"
            } else {
                "Iniciando Vox"
            },
            FontId::proportional(20.0),
            VoxPalette::TEXT,
        );
        p.text(
            Pos2::new(panel.min.x + 26.0, panel.min.y + 52.0),
            Align2::LEFT_TOP,
            format!("{} · {}", overlay.build_name, overlay.world_name),
            FontId::proportional(11.0),
            VoxPalette::MUTED,
        );

        if let Some(ref err) = error {
            let circle = Pos2::new(panel.min.x + 46.0, panel.min.y + 100.0);
            p.circle_filled(
                circle,
                16.0,
                Color32::from_rgba_unmultiplied(224, 112, 92, 30),
            );
            p.text(
                circle,
                Align2::CENTER_CENTER,
                "!",
                FontId::proportional(18.0),
                VoxPalette::RED,
            );
            let galley = p.layout(
                err.clone(),
                FontId::proportional(12.0),
                Color32::from_rgb(224, 178, 166),
                panel.width() - 100.0,
            );
            p.galley(
                Pos2::new(panel.min.x + 72.0, panel.min.y + 84.0),
                galley,
                VoxPalette::RED,
            );
            p.text(
                Pos2::new(panel.min.x + 26.0, panel.max.y - 74.0),
                Align2::LEFT_TOP,
                "Sugerencia: compila el cliente con `cargo build --release -p vox-client`\no revisa la consola en Ajustes > Consola de salida.",
                FontId::proportional(10.5),
                VoxPalette::FAINT,
            );
        } else {
            let steps = [
                "Cliente vox-client localizado",
                "Mundo y ajustes persistidos",
                "Motor voxel iniciado",
            ];
            let thresholds = [0.0_f32, 0.22, 0.55];
            for (index, label) in steps.iter().enumerate() {
                let y = panel.min.y + 96.0 + index as f32 * 32.0;
                let done = success && elapsed >= thresholds[index];
                let center = Pos2::new(panel.min.x + 42.0, y);
                if done {
                    p.circle_filled(
                        center,
                        8.5,
                        Color32::from_rgba_unmultiplied(140, 219, 106, 32),
                    );
                    p.circle_stroke(center, 8.5, Stroke::new(1.2_f32, VoxPalette::GRASS));
                    p.line_segment(
                        [center + Vec2::new(-4.0, 0.0), center + Vec2::new(-1.0, 3.0)],
                        Stroke::new(1.8_f32, VoxPalette::GRASS),
                    );
                    p.line_segment(
                        [center + Vec2::new(-1.0, 3.0), center + Vec2::new(4.5, -3.0)],
                        Stroke::new(1.8_f32, VoxPalette::GRASS),
                    );
                } else {
                    // Spinner simple de 8 segmentos.
                    let rot = elapsed * 6.0;
                    for seg in 0..8 {
                        let a0 = rot + seg as f32 * 0.42;
                        let a1 = a0 + 0.24;
                        let r0 = 5.0;
                        let r1 = 8.5;
                        let c0 = center + Vec2::new(a0.cos() * r0, a0.sin() * r0);
                        let c1 = center + Vec2::new(a1.cos() * r1, a1.sin() * r1);
                        let alpha = 40 + (seg as u8) * 16;
                        p.line_segment(
                            [c0, c1],
                            Stroke::new(
                                1.7_f32,
                                Color32::from_rgba_unmultiplied(86, 224, 204, alpha),
                            ),
                        );
                    }
                }
                p.text(
                    Pos2::new(panel.min.x + 60.0, y),
                    Align2::LEFT_CENTER,
                    *label,
                    FontId::proportional(12.0),
                    if done {
                        VoxPalette::TEXT
                    } else {
                        VoxPalette::MUTED
                    },
                );
            }

            let bar = Rect::from_min_size(
                Pos2::new(panel.min.x + 26.0, panel.max.y - 58.0),
                Vec2::new(panel.width() - 52.0, 8.0),
            );
            let t = if success {
                (elapsed / 1.15).clamp(0.06, 1.0)
            } else {
                (elapsed * 0.5).clamp(0.06, 0.35)
            };
            chrome::progress_bar(p, bar, t, VoxPalette::TEAL);
            p.text(
                Pos2::new(panel.min.x + 26.0, panel.max.y - 42.0),
                Align2::LEFT_TOP,
                if success {
                    "El cliente se abre en una ventana aparte. Esta tarjeta se cierra sola."
                } else {
                    "Preparando el motor…"
                },
                FontId::proportional(10.0),
                VoxPalette::FAINT,
            );
        }

        let mut dismiss = false;
        if error.is_some() {
            let close_rect = Rect::from_min_size(
                Pos2::new(panel.max.x - 118.0, panel.max.y - 54.0),
                Vec2::new(92.0, 30.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(close_rect), |ui| {
                if chrome::ghost_button(ui, "Cerrar", 92.0).clicked() {
                    dismiss = true;
                }
            });
        }
        if dismiss || (success && elapsed > 1.5) {
            self.launch_overlay = None;
        }
    }
}

impl eframe::App for VoxLauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background_tasks();
        self.handle_capture_preview(ctx);

        // Cierre automático del overlay cuando el cliente ya arrancó.
        if let Some(overlay) = &self.launch_overlay
            && matches!(overlay.result, Some(Ok(_)))
            && overlay.started.elapsed() > Duration::from_millis(1600)
            && self.capture_preview.is_none()
        {
            self.launch_overlay = None;
        }

        let modal_open = self.news_open.is_some()
            || self.build_editor.is_some()
            || self.pending_delete_build.is_some()
            || self.launch_overlay.is_some();
        if self.active_tab == LauncherTab::Home || modal_open {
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
                {
                    let painter = ui.painter();
                    painter.rect_filled(full_rect, CornerRadius::ZERO, VoxPalette::BG);
                }

                let rail_rect = Rect::from_min_max(
                    full_rect.min,
                    Pos2::new(full_rect.min.x + RAIL_WIDTH, full_rect.max.y),
                );
                let content_rect =
                    Rect::from_min_max(Pos2::new(rail_rect.max.x, full_rect.min.y), full_rect.max);

                // Ambiente visual para páginas que no son el hero de Inicio.
                if self.active_tab != LauncherTab::Home {
                    let band_h = (content_rect.height() * 0.42).min(260.0);
                    let band = Rect::from_min_max(
                        content_rect.min,
                        Pos2::new(content_rect.max.x, content_rect.min.y + band_h),
                    );
                    let painter = ui.painter().with_clip_rect(band);
                    paint_cover_image(
                        &painter,
                        &self.art.meadow_hero,
                        band,
                        Color32::from_rgba_unmultiplied(255, 255, 255, 40),
                    );
                    chrome::vertical_gradient(
                        &painter,
                        band,
                        Color32::from_rgba_unmultiplied(13, 11, 10, 60),
                        VoxPalette::BG,
                    );
                }

                self.draw_rail(ui, rail_rect);

                match self.active_tab {
                    LauncherTab::Home => self.draw_home_view(ui, content_rect),
                    LauncherTab::Builds => self.draw_builds_view(ui, content_rect),
                    LauncherTab::Worlds => {
                        let context = Rect::from_min_max(
                            content_rect.min,
                            Pos2::new(content_rect.max.x, content_rect.min.y + CONTEXT_BAR_HEIGHT),
                        );
                        self.draw_context_bar(
                            ui,
                            context,
                            "Mundos",
                            &format!("{} mundos guardados en .vox-data/saves", self.worlds.len()),
                        );
                        let body = Rect::from_min_max(
                            Pos2::new(content_rect.min.x, context.max.y),
                            content_rect.max,
                        );
                        let max_w = 980.0_f32.min(body.width() - 40.0).max(420.0);
                        let pad_x = ((body.width() - max_w) * 0.5).max(16.0);
                        let area = Rect::from_min_max(
                            Pos2::new(body.min.x + pad_x, body.min.y + 14.0),
                            Pos2::new(body.max.x - pad_x, body.max.y - 18.0),
                        );
                        ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("vox_worlds_scroll_v4")
                                .auto_shrink([false, false])
                                .show(ui, |ui| self.draw_worlds_view(ui));
                        });
                    }
                    LauncherTab::Settings => {
                        let context = Rect::from_min_max(
                            content_rect.min,
                            Pos2::new(content_rect.max.x, content_rect.min.y + CONTEXT_BAR_HEIGHT),
                        );
                        self.draw_context_bar(
                            ui,
                            context,
                            "Ajustes",
                            "Sincronizado 1:1 con .vox-data/config/settings.toml y el menú ESC.",
                        );
                        let body = Rect::from_min_max(
                            Pos2::new(content_rect.min.x, context.max.y),
                            content_rect.max,
                        );
                        let max_w = 980.0_f32.min(body.width() - 40.0).max(420.0);
                        let pad_x = ((body.width() - max_w) * 0.5).max(16.0);
                        let area = Rect::from_min_max(
                            Pos2::new(body.min.x + pad_x, body.min.y + 14.0),
                            Pos2::new(body.max.x - pad_x, body.max.y - 18.0),
                        );
                        ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("vox_settings_scroll_v4")
                                .auto_shrink([false, false])
                                .show(ui, |ui| self.draw_settings_view(ctx, ui));
                        });
                    }
                }

                self.draw_launch_overlay(ui, full_rect);

                if self.news_open.is_some()
                    || self.build_editor.is_some()
                    || self.pending_delete_build.is_some()
                {
                    chrome::modal_veil(ui.painter(), full_rect);
                    let _ = ui.interact(
                        full_rect,
                        ui.id().with("vox_modal_input_block"),
                        egui::Sense::click_and_drag(),
                    );
                }
            });

        self.draw_news_modal(ctx);
        self.draw_build_editor_modal(ctx);
        self.draw_delete_confirm(ctx);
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
                    if vox_nature_checkbox(ui, &mut settings.graphics.auto_day_cycle, "Ciclo")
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
    demo_modal: Option<String>,
    window_size: Option<[f32; 2]>,
}

fn parse_cli_options<I>(args: I) -> CliOptions
where
    I: IntoIterator<Item = String>,
{
    let mut opts = CliOptions {
        smoke_test: false,
        capture_preview: None,
        initial_tab: LauncherTab::Home,
        initial_settings_section: SettingsSection::Graphics,
        demo_modal: None,
        window_size: None,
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
            "--demo" => {
                if let Some(name) = iter.next() {
                    opts.demo_modal = Some(name);
                }
            }
            "--size" => {
                if let Some(size) = iter.next() {
                    let parts: Vec<&str> = size.split(['x', 'X']).collect();
                    if parts.len() == 2 {
                        if let (Ok(w), Ok(h)) = (parts[0].parse::<f32>(), parts[1].parse::<f32>()) {
                            opts.window_size = Some([w, h]);
                        }
                    }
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
            .with_inner_size(cli.window_size.unwrap_or([1080.0, 680.0]))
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
                cli.demo_modal.clone(),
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
        let tmp =
            std::env::temp_dir().join(format!("vox_launcher_worlds_test_{}", std::process::id()));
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

        std::fs::write(
            created.path.join("chunks").join("c_0_0_0.voxc"),
            [42u8; 512],
        )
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
        let tmp =
            std::env::temp_dir().join(format!("vox_launcher_audit_test_{}", std::process::id()));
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
                c.g() > 135 && c.g() > c.r().saturating_add(18) && c.g() > c.b().saturating_add(18)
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
    fn launcher_cli_routes_new_tabs_and_build_profiles_roundtrip() {
        let home = parse_cli_options(vec![
            "vox-launcher.exe".to_string(),
            "--tab".to_string(),
            "inicio".to_string(),
            "--size".to_string(),
            "920x600".to_string(),
        ]);
        assert_eq!(home.initial_tab, LauncherTab::Home);
        assert_eq!(home.window_size, Some([920.0, 600.0]));

        let builds = parse_cli_options(vec![
            "vox-launcher.exe".to_string(),
            "--tab".to_string(),
            "instalaciones".to_string(),
        ]);
        assert_eq!(builds.initial_tab, LauncherTab::Builds);

        let general = parse_cli_options(vec![
            "vox-launcher.exe".to_string(),
            "--tab".to_string(),
            "general".to_string(),
        ]);
        assert_eq!(general.initial_tab, LauncherTab::Settings);
        assert_eq!(general.initial_settings_section, SettingsSection::General);

        let prefs = LauncherPreferences::default();
        assert_eq!(prefs.builds.len(), 2);
        assert_eq!(prefs.active_build, "stable");
        let serialized = toml::to_string(&prefs).expect("serialize launcher prefs");
        let restored: LauncherPreferences =
            toml::from_str(&serialized).expect("deserialize launcher prefs");
        assert_eq!(restored.player_name, "Aventurero");
        assert_eq!(restored.builds.len(), 2);
        assert_eq!(restored.builds[1].channel, BuildChannel::Experimental);
        assert_eq!(restored.builds[0].preset, GraphicsPreset::High);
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
        std::fs::write(
            &oversized_toml,
            vec![b'a'; (crate::worlds::MAX_TOML_BYTES + 128) as usize],
        )
        .unwrap();
        assert!(
            crate::worlds::read_bounded_toml_string(&oversized_toml, crate::worlds::MAX_TOML_BYTES)
                .is_err()
        );
        // Oversized launcher.toml gracefully falls back to defaults
        let loaded_prefs = LauncherPreferences::load_or_default(&oversized_toml);
        assert_eq!(loaded_prefs.world_name, "vox-world");

        // Regular directory and file are not symlinks/reparse points
        assert!(!crate::disk_audit::is_symlink_or_reparse_point(&tmp));
        assert!(!crate::disk_audit::is_symlink_or_reparse_point(
            &oversized_toml
        ));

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
        let tmp =
            std::env::temp_dir().join(format!("vox_launcher_hardening_exe_{}", std::process::id()));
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
            crate::process::validate_client_binary_path(&release_dir.join("missing.exe"), &allowed)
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
        let um_reg = created
            .path
            .join("dimensions")
            .join("umbra")
            .join("regions");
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
        std::fs::write(
            created.path.join("chunks").join("c_0_0_0.voxc"),
            b"legacy-chunk",
        )
        .unwrap();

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
