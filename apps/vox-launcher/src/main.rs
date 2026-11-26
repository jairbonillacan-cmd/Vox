use serde::{Deserialize, Serialize};
use vox_core::{EngineConfig, GameSettings, PortablePaths};
use vox_render::RenderConfig;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LauncherProfile {
    pub name: String,
    pub channel: String,
    pub engine: EngineConfig,
    pub render: RenderConfig,
}

impl Default for LauncherProfile {
    fn default() -> Self {
        Self {
            name: "Vox Default (RX 9060 XT High)".to_string(),
            channel: "dev".to_string(),
            engine: EngineConfig::default(),
            render: RenderConfig::default(),
        }
    }
}

struct LauncherStubApp {
    profile_name: String,
    settings: GameSettings,
}

impl eframe::App for LauncherStubApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Vox Launcher");
            ui.label(format!(
                "Profile: {} | Preset: {}",
                self.profile_name,
                self.settings.graphics.preset.display_name()
            ));
        });
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("info".parse().unwrap()),
        )
        .init();

    let paths = PortablePaths::from_root(".vox-data");
    let _ = paths.ensure_dirs();
    let profile = LauncherProfile::default();
    let profile_path = paths.config.join("default-profile.toml");
    let settings_path = GameSettings::default_settings_path(&paths);
    let settings = GameSettings::load_or_default(&settings_path);

    if !profile_path.exists()
        && let Ok(serialized) = toml::to_string_pretty(&profile)
    {
        let _ = std::fs::write(&profile_path, serialized);
    }

    if std::env::args().any(|arg| arg == "--gui") {
        let options = eframe::NativeOptions::default();
        let app = LauncherStubApp {
            profile_name: profile.name,
            settings,
        };
        if let Err(err) = eframe::run_native("Vox Launcher", options, Box::new(|_cc| Ok(Box::new(app)))) {
            tracing::error!("Error al iniciar eframe: {err}");
        }
        return;
    }

    tracing::info!(
        "Vox Launcher (eframe 0.31 listo) | Perfil: '{}' | Preset: {} | Config: {}",
        profile.name,
        settings.graphics.preset.display_name(),
        profile_path.display()
    );
}
