//! Argumentos de línea de comandos para `vox-client` (100% compatible con `WorldLaunchArgs::to_cli_args()`).

use std::path::PathBuf;

use vox_core::{BiomeId, DimensionId, GraphicsPreset, WeatherKind};
use vox_ui::parse_seed_or_hash;

/// Override efímero de clima pasado por `--weather` (nunca sobrescribe `settings.toml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliWeatherOverride {
    /// Fuerza ciclo meteorológico automático durante la sesión sin tocar `settings.toml`.
    Auto,
    /// Fuerza un clima concreto durante la sesión sin tocar `settings.toml`.
    Forced(WeatherKind),
}

/// Modos y parámetros parseados desde CLI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliArgs {
    pub world_name: String,
    pub seed_override: Option<u64>,
    pub start_biome: Option<BiomeId>,
    /// Dimensión inicial solicitada por CLI (`--dimension <overworld|aetherium|umbra>`).
    /// `None` significa usar la dimensión guardada en `world.toml` (o `DimensionId::Overworld` por defecto).
    pub start_dimension: Option<DimensionId>,
    /// Override climático efímero (`--weather <auto|clear|overcast|rain|thunderstorm|snow|sandstorm>`).
    /// Nunca sobrescribe `settings.toml`.
    pub weather_override: Option<CliWeatherOverride>,
    pub profile_override: Option<GraphicsPreset>,
    /// `true` cuando el usuario pasó `--preset <x>` como override temporal de sesión (no sobrescribe `settings.toml`).
    pub ephemeral_preset: bool,
    pub radius_override: Option<u32>,
    pub smoke_frames: Option<u32>,
    pub benchmark_frames: Option<u32>,
    pub capture_shots_dir: Option<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            world_name: "vox-world".to_string(),
            seed_override: None,
            start_biome: None,
            start_dimension: None,
            weather_override: None,
            profile_override: None,
            ephemeral_preset: false,
            radius_override: None,
            smoke_frames: None,
            benchmark_frames: None,
            capture_shots_dir: None,
        }
    }
}

impl CliArgs {
    /// Parsea los argumentos actuales del proceso (`std::env::args().skip(1)`).
    pub fn from_env() -> Self {
        Self::parse_from(std::env::args().skip(1))
    }

    /// Parsea una secuencia arbitraria de argumentos (útil para tests unitarios).
    pub fn parse_from<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut args = iter.into_iter().peekable();
        let mut out = Self::default();

        while let Some(raw_arg) = args.next() {
            let arg = raw_arg.as_ref();
            match arg {
                "--world" => {
                    if let Some(val) = args.next() {
                        let cleaned = vox_storage::sanitize_world_name(val.as_ref());
                        out.world_name = cleaned;
                    }
                }
                "--seed" => {
                    if let Some(val) = args.next() {
                        let trimmed = val.as_ref().trim();
                        if !trimmed.is_empty() {
                            out.seed_override = Some(parse_seed_or_hash(trimmed, 2026));
                        }
                    }
                }
                "--biome" => {
                    if let Some(val) = args.next() {
                        out.start_biome = BiomeId::from_slug(val.as_ref());
                    }
                }
                "--dimension" => {
                    if let Some(val) = args.next() {
                        out.start_dimension = DimensionId::from_slug(val.as_ref());
                    }
                }
                "--weather" => {
                    if let Some(val) = args.next() {
                        out.weather_override = parse_weather_flag(val.as_ref());
                    }
                }
                "--profile" => {
                    if let Some(val) = args.next() {
                        out.profile_override = parse_profile_preset(val.as_ref());
                    }
                }
                "--preset" => {
                    if let Some(val) = args.next() {
                        out.profile_override = parse_profile_preset(val.as_ref());
                        if out.profile_override.is_some() {
                            out.ephemeral_preset = true;
                        }
                    }
                }
                "--radius" => {
                    if let Some(val) = args.next()
                        && let Ok(r) = val.as_ref().parse::<u32>()
                    {
                        out.radius_override = Some(r.clamp(4, 14));
                    }
                }
                "--smoke-test" => {
                    out.smoke_frames.get_or_insert(20);
                }
                "--frames" => {
                    if let Some(val) = args.next()
                        && let Ok(n) = val.as_ref().parse::<u32>()
                    {
                        out.smoke_frames = Some(n.max(1));
                    }
                }
                "--benchmark" => {
                    let parsed_count = args
                        .peek()
                        .and_then(|next| next.as_ref().parse::<u32>().ok());
                    if let Some(n) = parsed_count {
                        let _ = args.next();
                        out.benchmark_frames = Some(n.max(10));
                    } else {
                        out.benchmark_frames = Some(240);
                    }
                }
                "--capture-shots" => {
                    if let Some(val) = args.next() {
                        let p = PathBuf::from(val.as_ref());
                        if !p.as_os_str().is_empty() {
                            out.capture_shots_dir = Some(p);
                        }
                    }
                }
                _ => {}
            }
        }

        out
    }

    /// Devuelve la dimensión inicial resuelta priorizando `--dimension`, luego `--biome` (Overworld),
    /// luego `saved_dimension` y finalmente `DimensionId::Overworld`.
    #[inline]
    pub fn resolved_dimension(&self, saved_dimension: Option<DimensionId>) -> DimensionId {
        if let Some(dim) = self.start_dimension {
            dim
        } else if self.start_biome.is_some() {
            DimensionId::Overworld
        } else {
            saved_dimension.unwrap_or(DimensionId::Overworld)
        }
    }

    /// Devuelve `true` si el cliente corre en un modo automatizado sin interacción de ratón.
    #[inline]
    pub fn is_automated(&self) -> bool {
        self.smoke_frames.is_some()
            || self.benchmark_frames.is_some()
            || self.capture_shots_dir.is_some()
    }
}

/// Parsea el valor del flag `--weather <auto|clear|overcast|rain|thunderstorm|snow|sandstorm>`.
pub fn parse_weather_flag(raw: &str) -> Option<CliWeatherOverride> {
    let norm = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    if norm.is_empty() {
        return None;
    }
    if norm == "auto" {
        return Some(CliWeatherOverride::Auto);
    }
    WeatherKind::from_slug(&norm).map(CliWeatherOverride::Forced)
}

/// Mapea nombres de perfil del Launcher o presets CLI a `GraphicsPreset`.
pub fn parse_profile_preset(raw: &str) -> Option<GraphicsPreset> {
    let norm = raw.trim().to_lowercase();
    if norm.is_empty() {
        return None;
    }
    if norm.contains("extreme") || norm.contains("9060") {
        Some(GraphicsPreset::Extreme)
    } else if norm.contains("ultra") || norm.contains("epico") || norm.contains("épico") {
        Some(GraphicsPreset::Ultra)
    } else if norm.contains("high")
        || norm.contains("alto")
        || norm.contains("balance")
        || norm.contains("equilibrado")
    {
        Some(GraphicsPreset::High)
    } else if norm.contains("med") {
        Some(GraphicsPreset::Medium)
    } else if norm.contains("low")
        || norm.contains("bajo")
        || norm.contains("perf")
        || norm.contains("rendimiento")
        || norm.contains("fluido")
    {
        Some(GraphicsPreset::Low)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_core::WorldLaunchArgs;

    #[test]
    fn cli_parses_world_launch_args_roundtrip() {
        let launch = WorldLaunchArgs {
            profile_name: "Ultra".to_string(),
            world_name: "emerald_valley".to_string(),
            seed: 98765,
            start_biome: Some(BiomeId::CherryBlossomSanctuary),
            start_dimension: DimensionId::Overworld,
        };
        let parsed = CliArgs::parse_from(launch.to_cli_args());
        assert_eq!(parsed.profile_override, Some(GraphicsPreset::Ultra));
        assert_eq!(parsed.world_name, "emerald_valley");
        assert_eq!(parsed.seed_override, Some(98765));
        assert_eq!(parsed.start_biome, Some(BiomeId::CherryBlossomSanctuary));
        assert_eq!(parsed.start_dimension, None);
        assert_eq!(parsed.resolved_dimension(None), DimensionId::Overworld);
        assert!(!parsed.is_automated());

        let aether_launch = WorldLaunchArgs {
            start_dimension: DimensionId::Aetherium,
            start_biome: None,
            ..launch
        };
        let parsed_aether = CliArgs::parse_from(aether_launch.to_cli_args());
        assert_eq!(parsed_aether.start_dimension, Some(DimensionId::Aetherium));
        assert_eq!(
            parsed_aether.resolved_dimension(Some(DimensionId::Overworld)),
            DimensionId::Aetherium
        );

        let umbra_launch = WorldLaunchArgs {
            start_dimension: DimensionId::Umbra,
            ..aether_launch
        };
        let parsed_umbra = CliArgs::parse_from(umbra_launch.to_cli_args());
        assert_eq!(parsed_umbra.start_dimension, Some(DimensionId::Umbra));
    }

    #[test]
    fn cli_parses_dimension_and_ephemeral_weather_flags() {
        assert_eq!(
            CliArgs::parse_from(["--dimension", "overworld"]).start_dimension,
            Some(DimensionId::Overworld)
        );
        assert_eq!(
            CliArgs::parse_from(["--dimension", "AETHERIUM"]).start_dimension,
            Some(DimensionId::Aetherium)
        );
        assert_eq!(
            CliArgs::parse_from(["--dimension", "umbra"]).start_dimension,
            Some(DimensionId::Umbra)
        );
        assert_eq!(
            CliArgs::parse_from(["--dimension", "invalid"]).start_dimension,
            None
        );

        assert_eq!(
            CliArgs::parse_from(["--weather", "auto"]).weather_override,
            Some(CliWeatherOverride::Auto)
        );
        for kind in WeatherKind::ALL {
            let parsed = CliArgs::parse_from(["--weather", kind.slug()]);
            assert_eq!(parsed.weather_override, Some(CliWeatherOverride::Forced(kind)));
        }
        assert_eq!(
            CliArgs::parse_from(["--weather", "unknown"]).weather_override,
            None
        );
    }

    #[test]
    fn cli_parses_qa_and_benchmark_flags() {
        let parsed = CliArgs::parse_from([
            "--world",
            "qa-world",
            "--seed",
            "4242",
            "--radius",
            "10",
            "--benchmark",
            "240",
            "--capture-shots",
            "shots/wave3",
        ]);
        assert_eq!(parsed.world_name, "qa-world");
        assert_eq!(parsed.seed_override, Some(4242));
        assert_eq!(parsed.radius_override, Some(10));
        assert_eq!(parsed.benchmark_frames, Some(240));
        assert_eq!(parsed.capture_shots_dir, Some(PathBuf::from("shots/wave3")));
        assert!(parsed.is_automated());
    }

    #[test]
    fn cli_benchmark_without_number_and_frames_before_smoke_test_preserve_flags() {
        let bench_no_num = CliArgs::parse_from(["--benchmark", "--world", "foo"]);
        assert_eq!(bench_no_num.benchmark_frames, Some(240));
        assert_eq!(bench_no_num.world_name, "foo");

        let frames_then_smoke = CliArgs::parse_from(["--frames", "5", "--smoke-test"]);
        assert_eq!(frames_then_smoke.smoke_frames, Some(5));
    }

    #[test]
    fn cli_preset_flag_parses_all_five_presets_as_ephemeral() {
        let low = CliArgs::parse_from(["--preset", "low"]);
        assert_eq!(low.profile_override, Some(GraphicsPreset::Low));
        assert!(low.ephemeral_preset);
        assert_eq!(
            CliArgs::parse_from(["--preset", "medium"]).profile_override,
            Some(GraphicsPreset::Medium)
        );
        assert_eq!(
            CliArgs::parse_from(["--preset", "high"]).profile_override,
            Some(GraphicsPreset::High)
        );
        assert_eq!(
            CliArgs::parse_from(["--preset", "ultra"]).profile_override,
            Some(GraphicsPreset::Ultra)
        );
        assert_eq!(
            CliArgs::parse_from(["--preset", "extreme"]).profile_override,
            Some(GraphicsPreset::Extreme)
        );
        assert_eq!(
            CliArgs::parse_from(["--profile", "Fluido"]).profile_override,
            Some(GraphicsPreset::Low)
        );
        assert_eq!(
            CliArgs::parse_from(["--profile", "Equilibrado"]).profile_override,
            Some(GraphicsPreset::High)
        );
        assert_eq!(
            CliArgs::parse_from(["--profile", "Épico"]).profile_override,
            Some(GraphicsPreset::Ultra)
        );
        // Launcher `--profile` keeps normal persistence behavior
        let launcher = CliArgs::parse_from(["--profile", "High"]);
        assert_eq!(launcher.profile_override, Some(GraphicsPreset::High));
        assert!(!launcher.ephemeral_preset);
    }
}
