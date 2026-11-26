use serde::{Deserialize, Serialize};
use vox_core::{EngineConfig, PortablePaths};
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

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env().add_directive("info".parse().unwrap()))
        .init();

    let paths = PortablePaths::from_root(".vox-data");
    let _ = paths.ensure_dirs();
    let profile = LauncherProfile::default();
    let profile_path = paths.config.join("default-profile.toml");

    if !profile_path.exists()
        && let Ok(serialized) = toml::to_string_pretty(&profile)
    {
        let _ = std::fs::write(&profile_path, serialized);
    }

    tracing::info!(
        "Vox Launcher (Hito 0 CLI / Rust Nativo listo para egui) | Perfil: '{}' | Config: {}",
        profile.name,
        profile_path.display()
    );
}
