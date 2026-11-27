//! Dynamic biome- and dimension-aware weather controller for Vox Engine v4.
//!
//! Smoothly transitions weather intensity, PBR surface wetness (ramping up over ~12s in rain/storm
//! and drying over ~25s in clear sun), atmospheric fog density, wind strength, and procedural
//! thunderstorm lightning bursts with thunder distance telemetry for `vox-audio`.

use vox_core::{BiomeId, DimensionId, WeatherKind, WeatherState};

/// Result returned each frame by [`WeatherController::update`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherTickResult {
    /// Current smoothly interpolated weather state for shaders, particles, and HUD.
    pub state: WeatherState,
    /// `true` on the exact frame a thunderstorm lightning bolt strikes.
    pub lightning_just_struck: bool,
    /// Normalized thunder distance (`0.15..=0.95`, lower = closer & louder) when lightning struck.
    pub thunder_distance: f32,
}

/// Stateful dynamic weather simulator shared across dimensions and biomes.
#[derive(Debug, Clone)]
pub struct WeatherController {
    state: WeatherState,
    base_auto_kind: WeatherKind,
    phase_timer: f32,
    lightning_cooldown: f32,
    rng_state: u64,
}

impl Default for WeatherController {
    fn default() -> Self {
        Self::new()
    }
}

impl WeatherController {
    pub fn new() -> Self {
        Self::with_seed(0x564F_5857_4541_5448)
    }

    pub fn with_seed(seed: u64) -> Self {
        let seed = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self {
            state: WeatherState::default(),
            base_auto_kind: WeatherKind::Clear,
            phase_timer: 135.0,
            lightning_cooldown: 6.5,
            rng_state: seed,
        }
    }

    /// Returns the most recent sanitized weather state.
    #[inline]
    pub fn state(&self) -> WeatherState {
        self.state.sanitized()
    }

    /// Immediately sets the active weather state to steady-state values for `kind`
    /// (useful for loading saved worlds or deterministic QA captures).
    pub fn set_immediate(&mut self, kind: WeatherKind, dim: DimensionId) {
        self.base_auto_kind = kind;
        let profile = target_profile(kind, dim);
        self.state = WeatherState {
            kind,
            intensity: profile.intensity,
            wetness: profile.wetness_target,
            lightning_flash: 0.0,
            wind_strength: profile.wind_strength,
            fog_density: profile.fog_density,
        }
        .sanitized();
        self.lightning_cooldown = 4.5;
    }

    /// Advances dynamic weather simulation by `dt` seconds.
    pub fn update(
        &mut self,
        dt: f32,
        dim: DimensionId,
        biome: BiomeId,
        auto_weather: bool,
        override_kind: Option<WeatherKind>,
    ) -> WeatherTickResult {
        if !dt.is_finite() || dt <= 0.0 {
            return WeatherTickResult {
                state: self.state.sanitized(),
                lightning_just_struck: false,
                thunder_distance: 0.0,
            };
        }
        let dt = dt.clamp(0.0001, 0.5);

        // 1. Determine active weather kind from override or biome/dimension-aware auto cycle.
        let active_kind = if let Some(forced) = override_kind {
            forced
        } else {
            if auto_weather {
                self.phase_timer -= dt;
                if self.phase_timer <= 0.0 {
                    self.base_auto_kind = self.roll_next_weather_kind(dim);
                    self.phase_timer = 85.0 + self.next_f32() * 115.0;
                }
            }
            resolve_weather_for_environment(self.base_auto_kind, dim, biome)
        };

        self.state.kind = active_kind;

        // 2. Smoothly blend intensity, fog density, and wind strength toward environment targets.
        let profile = target_profile(active_kind, dim);
        let smooth = (1.0 - (-dt * 0.45).exp()).clamp(0.0, 1.0);
        self.state.intensity += (profile.intensity - self.state.intensity) * smooth;
        self.state.fog_density += (profile.fog_density - self.state.fog_density) * smooth;
        self.state.wind_strength += (profile.wind_strength - self.state.wind_strength) * smooth;

        // 3. Physically motivated wetness ramp (~12s to soak in rain/storm, ~25s to dry in sun).
        if profile.wetness_target > self.state.wetness {
            let rate = match active_kind {
                WeatherKind::Thunderstorm => 1.0 / 9.5,
                WeatherKind::Rain => 1.0 / 12.0,
                WeatherKind::Snow => 1.0 / 24.0,
                _ => 1.0 / 18.0,
            };
            self.state.wetness = (self.state.wetness + rate * dt).min(profile.wetness_target);
        } else if profile.wetness_target < self.state.wetness {
            let dry_rate = match active_kind {
                WeatherKind::Sandstorm => 1.0 / 14.0,
                WeatherKind::Clear => 1.0 / 25.0,
                _ => 1.0 / 30.0,
            };
            self.state.wetness = (self.state.wetness - dry_rate * dt).max(profile.wetness_target);
        }

        // 4. Procedural lightning bursts during Thunderstorm.
        let mut lightning_just_struck = false;
        let mut thunder_distance = 0.0;

        self.state.lightning_flash = (self.state.lightning_flash - dt * 3.6).max(0.0);
        if active_kind == WeatherKind::Thunderstorm && self.state.intensity >= 0.45 {
            self.lightning_cooldown -= dt;
            if self.lightning_cooldown <= 0.0 {
                lightning_just_struck = true;
                thunder_distance = 0.15 + self.next_f32() * 0.80;
                self.state.lightning_flash = (1.0 - thunder_distance * 0.35).clamp(0.55, 1.0);
                self.lightning_cooldown = 4.5 + self.next_f32() * 9.5;
            }
        } else {
            self.lightning_cooldown = self.lightning_cooldown.clamp(1.5, 5.0);
        }

        self.state = self.state.sanitized();
        WeatherTickResult {
            state: self.state,
            lightning_just_struck,
            thunder_distance,
        }
    }

    fn roll_next_weather_kind(&mut self, dim: DimensionId) -> WeatherKind {
        let r = self.next_f32();
        match dim {
            DimensionId::Umbra => WeatherKind::Overcast,
            DimensionId::Aetherium => {
                if r < 0.82 {
                    WeatherKind::Clear
                } else {
                    WeatherKind::Overcast
                }
            }
            DimensionId::Overworld => {
                if r < 0.44 {
                    WeatherKind::Clear
                } else if r < 0.64 {
                    WeatherKind::Overcast
                } else if r < 0.86 {
                    WeatherKind::Rain
                } else {
                    WeatherKind::Thunderstorm
                }
            }
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Resolves an automatic weather cycle choice to the biome & dimension's natural weather kind.
pub const fn resolve_weather_for_environment(
    base: WeatherKind,
    dim: DimensionId,
    biome: BiomeId,
) -> WeatherKind {
    match dim {
        DimensionId::Umbra => WeatherKind::Overcast,
        DimensionId::Aetherium => match base {
            WeatherKind::Clear => WeatherKind::Clear,
            _ => WeatherKind::Overcast,
        },
        DimensionId::Overworld => match biome {
            // Freezing alpine & ice-spire regions turn precipitation into Snow.
            BiomeId::AlpineSnowPeaks | BiomeId::FrozenIceSpires => match base {
                WeatherKind::Rain | WeatherKind::Thunderstorm | WeatherKind::Snow => {
                    WeatherKind::Snow
                }
                WeatherKind::Overcast => WeatherKind::Overcast,
                _ => WeatherKind::Clear,
            },
            // Arid dunes & red canyons turn storms into sweeping Sandstorms.
            BiomeId::GoldenSandDunes | BiomeId::StratifiedRedCanyon => match base {
                WeatherKind::Rain | WeatherKind::Thunderstorm | WeatherKind::Sandstorm => {
                    WeatherKind::Sandstorm
                }
                WeatherKind::Overcast => WeatherKind::Overcast,
                _ => WeatherKind::Clear,
            },
            // Volcanic calderas & ash wastes favor smoky overcast haze rather than lush rain.
            BiomeId::VolcanicBasaltCaldera | BiomeId::ObsidianAshWastes => match base {
                WeatherKind::Rain => WeatherKind::Overcast,
                WeatherKind::Thunderstorm => WeatherKind::Thunderstorm,
                WeatherKind::Clear => WeatherKind::Clear,
                _ => WeatherKind::Overcast,
            },
            _ => base,
        },
    }
}

#[derive(Debug, Clone, Copy)]
struct WeatherProfile {
    intensity: f32,
    wetness_target: f32,
    wind_strength: f32,
    fog_density: f32,
}

const fn target_profile(kind: WeatherKind, dim: DimensionId) -> WeatherProfile {
    match dim {
        DimensionId::Umbra => match kind {
            WeatherKind::Clear => WeatherProfile {
                intensity: 0.10,
                wetness_target: 0.0,
                wind_strength: 0.30,
                fog_density: 0.24,
            },
            WeatherKind::Rain => WeatherProfile {
                intensity: 0.65,
                wetness_target: 0.75,
                wind_strength: 0.80,
                fog_density: 0.45,
            },
            WeatherKind::Thunderstorm => WeatherProfile {
                intensity: 1.0,
                wetness_target: 0.90,
                wind_strength: 1.45,
                fog_density: 0.60,
            },
            WeatherKind::Snow => WeatherProfile {
                intensity: 0.70,
                wetness_target: 0.20,
                wind_strength: 0.65,
                fog_density: 0.45,
            },
            WeatherKind::Sandstorm => WeatherProfile {
                intensity: 0.85,
                wetness_target: 0.0,
                wind_strength: 1.65,
                fog_density: 0.70,
            },
            WeatherKind::Overcast => WeatherProfile {
                intensity: 0.28,
                wetness_target: 0.0,
                wind_strength: 0.42,
                fog_density: 0.34,
            },
        },
        DimensionId::Aetherium => match kind {
            WeatherKind::Clear => WeatherProfile {
                intensity: 0.0,
                wetness_target: 0.0,
                wind_strength: 0.55,
                fog_density: 0.06,
            },
            WeatherKind::Overcast => WeatherProfile {
                intensity: 0.32,
                wetness_target: 0.0,
                wind_strength: 0.82,
                fog_density: 0.22,
            },
            WeatherKind::Rain => WeatherProfile {
                intensity: 0.70,
                wetness_target: 0.82,
                wind_strength: 1.05,
                fog_density: 0.38,
            },
            WeatherKind::Thunderstorm => WeatherProfile {
                intensity: 1.0,
                wetness_target: 1.0,
                wind_strength: 1.65,
                fog_density: 0.54,
            },
            WeatherKind::Snow => WeatherProfile {
                intensity: 0.72,
                wetness_target: 0.22,
                wind_strength: 0.85,
                fog_density: 0.40,
            },
            WeatherKind::Sandstorm => WeatherProfile {
                intensity: 0.85,
                wetness_target: 0.0,
                wind_strength: 1.70,
                fog_density: 0.62,
            },
        },
        DimensionId::Overworld => match kind {
            WeatherKind::Clear => WeatherProfile {
                intensity: 0.0,
                wetness_target: 0.0,
                wind_strength: 0.35,
                fog_density: 0.04,
            },
            WeatherKind::Overcast => WeatherProfile {
                intensity: 0.36,
                wetness_target: 0.0,
                wind_strength: 0.60,
                fog_density: 0.26,
            },
            WeatherKind::Rain => WeatherProfile {
                intensity: 0.74,
                wetness_target: 0.88,
                wind_strength: 0.98,
                fog_density: 0.44,
            },
            WeatherKind::Thunderstorm => WeatherProfile {
                intensity: 1.0,
                wetness_target: 1.0,
                wind_strength: 1.68,
                fog_density: 0.62,
            },
            WeatherKind::Snow => WeatherProfile {
                intensity: 0.76,
                wetness_target: 0.25,
                wind_strength: 0.76,
                fog_density: 0.48,
            },
            WeatherKind::Sandstorm => WeatherProfile {
                intensity: 0.92,
                wetness_target: 0.0,
                wind_strength: 1.82,
                fog_density: 0.72,
            },
        },
    }
}
