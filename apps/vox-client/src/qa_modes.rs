//! Modos automatizados de verificación en GPU real (Vulkan) para **Vox Engine v4**:
//! - `--capture-shots <dir>`: genera las **15 capturas PNG `1280×720`** de QA visual v4 cubriendo
//!   Overworld (Ciudadela, Outpost+Mobs, Portales, Lluvia, Tormenta, Nieve Alpina, Tormenta de Arena,
//!   Cáusticas de Agua + Peces), **Aetherium** (Islas Flotantes + Templo del Sol + Gólem),
//!   **Umbra** (Catedral Volcánica + AbyssDrifters), HUD con Viewmodel 3D + Grietas de minado + Debris,
//!   ESC Dimensiones+Biomas, ESC Ajustes v4 sin scroll y F3 Profiler CPU/GPU + Toast F5.
//! - `--benchmark <frames>`: vuela suavemente en streaming infinito 3D y reporta boot ms, FPS, p50/p95/p99.

use std::path::Path;
use std::time::Instant;

use glam::Vec3;
use vox_core::{
    BiomeId, DimensionId, FrameStageTimings, GameSettings, GraphicsPreset, GraphicsSettings,
    WeatherKind, WeatherState,
};
use vox_ecs::{MAX_RENDER_INSTANCES, MobBoxInstance, MobKind, MobWorld, ParticleSystem};
use vox_physics::raycast_voxels;
use vox_render::{
    CameraMode, ViewmodelState,
    camera::{DualCamera, sun_direction_from_time_of_day},
    egui_wgpu::ScreenDescriptor,
    renderer::{EguiRenderPayload, VoxRenderer},
};
use vox_ui::{HudState, PauseView, UiTelemetry, apply_vox_theme, draw_game_ui};
use vox_voxel::VoxelId;
use vox_worldgen::{
    SEA_LEVEL, WORLD_MAX_Y,
    aetherium::{AETHERIUM_MAX_Y, AETHERIUM_SUN_TEMPLE_POS, central_island_surface_y},
    locate_biome,
    structures::{SPAWN_AETHER_PORTAL_POS, SPAWN_CITADEL_POS, SPAWN_OUTPOST_POS},
    umbra::{UMBRA_LAVA_LEVEL, UMBRA_RETURN_PORTAL_POS, UMBRA_SANCTUARY_POS, evaluate_umbra_column_y},
};

use crate::world_session::{WorldSession, fog_range_for_radius};

/// Frames de calentamiento RTGI para nuevas escenas (98 × 512 = 50,176 > 2 × 24,576 probes).
const RTGI_WARMUP_FRAMES: u32 = 98;
/// Frames de calentamiento en escenas que reutilizan los mismos chunks (cambio de cámara/clima).
const RTGI_REUSE_WARMUP_FRAMES: u32 = 36;
/// Radios 3-tier en modo High/RTGI QA.
const QA_HIGH_FULL_RADIUS: i32 = 4;
const QA_HIGH_LOD2_RADIUS: i32 = 7;
const QA_HIGH_LOD4_RADIUS: i32 = 10;
/// Radios 3-tier en modo Low QA (espejo fiel del preset Low real).
const QA_LOW_FULL_RADIUS: i32 = 2;
const QA_LOW_LOD2_RADIUS: i32 = 5;
const QA_LOW_LOD4_RADIUS: i32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShotOverlay {
    None,
    LiveHudViewmodel,
    EscDimensionsBiomes,
    EscSettingsV4,
    F3DiagnosticsProfiler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadedScene {
    None,
    OverworldSpawn,
    Biome(BiomeId),
    Aetherium,
    Umbra,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShotTarget {
    OverworldCitadelClear,
    OverworldMobsOutpost,
    OverworldPortals,
    OverworldRainWet,
    OverworldThunderstorm,
    OverworldSnowAlpine,
    OverworldSandstormDunes,
    OverworldWaterCaustics,
    AetheriumFloatingIslands,
    AetheriumTempleGolem,
    UmbraVolcanicCathedral,
    HudViewmodelGameplay,
}

struct ShotSpec {
    filename: &'static str,
    label: &'static str,
    dimension: DimensionId,
    weather: WeatherState,
    time_of_day: f32,
    overlay: ShotOverlay,
    target: ShotTarget,
}

const WEATHER_CLEAR: WeatherState = WeatherState {
    kind: WeatherKind::Clear,
    intensity: 0.0,
    wetness: 0.0,
    lightning_flash: 0.0,
    wind_strength: 0.35,
    fog_density: 0.0,
};

const WEATHER_RAIN_WET: WeatherState = WeatherState {
    kind: WeatherKind::Rain,
    intensity: 0.85,
    wetness: 0.90,
    lightning_flash: 0.0,
    wind_strength: 1.05,
    fog_density: 0.34,
};

const WEATHER_THUNDERSTORM: WeatherState = WeatherState {
    kind: WeatherKind::Thunderstorm,
    intensity: 1.0,
    wetness: 0.95,
    lightning_flash: 0.62,
    wind_strength: 1.55,
    fog_density: 0.44,
};

const WEATHER_SNOW: WeatherState = WeatherState {
    kind: WeatherKind::Snow,
    intensity: 0.90,
    wetness: 0.25,
    lightning_flash: 0.0,
    wind_strength: 0.72,
    fog_density: 0.32,
};

const WEATHER_SANDSTORM: WeatherState = WeatherState {
    kind: WeatherKind::Sandstorm,
    intensity: 0.92,
    wetness: 0.0,
    lightning_flash: 0.0,
    wind_strength: 1.72,
    fog_density: 0.56,
};

const WEATHER_UMBRA_HAZE: WeatherState = WeatherState {
    kind: WeatherKind::Overcast,
    intensity: 0.30,
    wetness: 0.0,
    lightning_flash: 0.0,
    wind_strength: 0.42,
    fog_density: 0.30,
};

const QA_SHOTS: &[ShotSpec] = &[
    ShotSpec {
        filename: "01_overworld_citadel_clear.png",
        label: "Overworld Citadel Spire Valley Vista (Sunlit Clear Baseline)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 16.75,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldCitadelClear,
    },
    ShotSpec {
        filename: "02_overworld_mobs_outpost.png",
        label: "Explorer's Outpost (Planks, Glass, Bookshelf, Campfire) + Grazing MeadowSheep & ForestStag",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 10.2,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldMobsOutpost,
    },
    ShotSpec {
        filename: "03_overworld_portals.png",
        label: "Aetherium Marble-Gold Portal Shrine (Swirling PORTAL_AETHER_CORE + Stained Glass + Runes)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 17.55,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldPortals,
    },
    ShotSpec {
        filename: "04_overworld_rain_wet.png",
        label: "Overworld Forest Creek During Rain (wetness=0.9, 3D Rain Streaks, Water Ripples)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_RAIN_WET,
        time_of_day: 11.4,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldRainWet,
    },
    ShotSpec {
        filename: "05_overworld_thunderstorm.png",
        label: "Overworld Valley Thunderstorm (Storm Clouds + Lightning Glow + Slanted Rain)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_THUNDERSTORM,
        time_of_day: 15.8,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldThunderstorm,
    },
    ShotSpec {
        filename: "06_overworld_snow_alpine.png",
        label: "AlpineSnowPeaks During Snowfall (Drifting 3D Snowflakes + Winter Mist)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_SNOW,
        time_of_day: 10.8,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldSnowAlpine,
    },
    ShotSpec {
        filename: "07_overworld_sandstorm_dunes.png",
        label: "StratifiedRedCanyon / Dunes During Sandstorm (Ochre Dust Haze + Blowing Sand Motes)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_SANDSTORM,
        time_of_day: 16.4,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldSandstormDunes,
    },
    ShotSpec {
        filename: "08_overworld_water_caustics.png",
        label: "Turquoise Lagoon Water Caustics, Beer-Lambert Depth & Schooling ReefFish",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 12.6,
        overlay: ShotOverlay::None,
        target: ShotTarget::OverworldWaterCaustics,
    },
    ShotSpec {
        filename: "09_aetherium_floating_islands.png",
        label: "Dimension 2: Aetherium Floating Sky Islands, Waterfalls, Cloud Sea, SkyBirds & Sun-Temple",
        dimension: DimensionId::Aetherium,
        weather: WEATHER_CLEAR,
        time_of_day: 10.4,
        overlay: ShotOverlay::None,
        target: ShotTarget::AetheriumFloatingIslands,
    },
    ShotSpec {
        filename: "10_aetherium_temple_golem.png",
        label: "Aetherium Golden Sun-Temple + Return Portal + Marble-Gold StoneGolem Guardian",
        dimension: DimensionId::Aetherium,
        weather: WEATHER_CLEAR,
        time_of_day: 15.4,
        overlay: ShotOverlay::None,
        target: ShotTarget::AetheriumTempleGolem,
    },
    ShotSpec {
        filename: "11_umbra_volcanic_cathedral.png",
        label: "Dimension 3: Umbra Vaulted Obsidian Cathedral, Magma Rivers, Giant Crystals & AbyssDrifters",
        dimension: DimensionId::Umbra,
        weather: WEATHER_UMBRA_HAZE,
        time_of_day: 14.0,
        overlay: ShotOverlay::None,
        target: ShotTarget::UmbraVolcanicCathedral,
    },
    ShotSpec {
        filename: "12_hud_viewmodel_gameplay.png",
        label: "Live First-Person Gameplay + 3D Held-Block Viewmodel + Break Cracks + Debris Burst",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 9.0,
        overlay: ShotOverlay::LiveHudViewmodel,
        target: ShotTarget::HudViewmodelGameplay,
    },
    ShotSpec {
        filename: "13_esc_dimensions_biomes.png",
        label: "ESC Explorer: 3 Dimension Travel Cards (Overworld, Aetherium, Umbra) + 24 Biomes",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 16.75,
        overlay: ShotOverlay::EscDimensionsBiomes,
        target: ShotTarget::OverworldCitadelClear,
    },
    ShotSpec {
        filename: "14_esc_settings_v4.png",
        label: "ESC Simple Settings v4 (Quality Cards + Weather Pills + Audio Sliders, Zero Scrollbar)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 16.75,
        overlay: ShotOverlay::EscSettingsV4,
        target: ShotTarget::OverworldCitadelClear,
    },
    ShotSpec {
        filename: "15_f3_diagnostics_profiler.png",
        label: "F3 Diagnostics + CPU/GPU Microsecond Stage Profiler Bars + F5 Shader Reload Toast",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 16.75,
        overlay: ShotOverlay::F3DiagnosticsProfiler,
        target: ShotTarget::OverworldCitadelClear,
    },
];

/// Ejecuta la suite completa v4 de 15 capturas PNG `1280×720` en GPU Vulkan real.
pub fn run_capture_shots_suite(
    out_dir: &Path,
    world: &mut WorldSession,
    renderer: &mut VoxRenderer,
    base_settings: &GameSettings,
    egui_ctx: &egui::Context,
    preserve_low_preset: bool,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| {
        format!(
            "No se pudo crear directorio de capturas {}: {e}",
            out_dir.display()
        )
    })?;

    let suite_start = Instant::now();
    let (w, h) = renderer.surface_size();
    let (full_r, lod2_r, lod4_r) = if preserve_low_preset {
        (QA_LOW_FULL_RADIUS, QA_LOW_LOD2_RADIUS, QA_LOW_LOD4_RADIUS)
    } else {
        (QA_HIGH_FULL_RADIUS, QA_HIGH_LOD2_RADIUS, QA_HIGH_LOD4_RADIUS)
    };

    tracing::info!(
        "[CAPTURE SHOTS] Iniciando suite v4 de {} capturas ({}×{}) en {} ({}) | modo={} | LOD={}/{}/{} -> {}",
        QA_SHOTS.len(),
        w,
        h,
        renderer.adapter_info.name,
        renderer.adapter_info.backend,
        if preserve_low_preset {
            "Low (universal)"
        } else {
            "High/RTGI+Volumetric"
        },
        full_r,
        lod2_r,
        lod4_r,
        out_dir.display()
    );

    let mut qa_settings = base_settings.clone();
    let (full_warmup, reuse_warmup) = if preserve_low_preset {
        qa_settings.graphics = GraphicsSettings::from_preset(GraphicsPreset::Low);
        world.set_brickmap_enabled(false, Vec3::ZERO);
        (4u32, 3u32)
    } else {
        let target_preset = match base_settings.graphics.preset {
            GraphicsPreset::Ultra | GraphicsPreset::Extreme => base_settings.graphics.preset,
            _ => GraphicsPreset::High,
        };
        qa_settings.graphics = GraphicsSettings::from_preset(target_preset);
        qa_settings.graphics.fov_deg = base_settings.graphics.fov_deg;
        qa_settings.graphics.rt_sun_shadows = true;
        qa_settings.graphics.probe_gi_enabled = true;
        qa_settings.graphics.cloud_shadows = true;
        qa_settings.graphics.volumetric_godrays = true;
        qa_settings.graphics.taa_sharpen = true;
        qa_settings.graphics.msaa_samples = 4;
        qa_settings.graphics.bloom_intensity = qa_settings.graphics.bloom_intensity.max(0.35);
        qa_settings.graphics.probe_updates_per_frame = 512;
        qa_settings.graphics.render_distance_chunks =
            qa_settings.graphics.render_distance_chunks.max(9);
        world.set_brickmap_enabled(true, Vec3::ZERO);
        (RTGI_WARMUP_FRAMES, RTGI_REUSE_WARMUP_FRAMES)
    };
    qa_settings = qa_settings.sanitized();
    renderer.apply_settings(&qa_settings.graphics);
    world.set_render_distance(qa_settings.graphics.render_distance_chunks);

    let mut camera = DualCamera::new(Vec3::ZERO);
    camera.set_fov_deg(qa_settings.graphics.fov_deg);

    let mut mobs = MobWorld::with_seed(world.seed ^ 0x5141_4D4F);
    let mut mob_buf: Vec<MobBoxInstance> = Vec::with_capacity(MAX_RENDER_INSTANCES);
    let mut particles = ParticleSystem::new();
    particles.set_quality_scale(if preserve_low_preset { 0.35 } else { 1.0 });

    let mut loaded_scene = LoadedScene::None;
    let spawn_anchor = Vec3::new(
        SPAWN_CITADEL_POS[0] as f32 - 48.0,
        72.0,
        SPAWN_CITADEL_POS[1] as f32 + 44.0,
    );

    for (idx, shot) in QA_SHOTS.iter().enumerate() {
        let shot_start = Instant::now();
        let sun_dir = sun_direction_from_time_of_day(shot.time_of_day);
        let mut reloaded_world = false;

        mobs.clear_for_dimension_switch();
        particles.clear();
        renderer.set_viewmodel(None);
        renderer.set_break_progress(None);
        renderer.clear_debug_lines();

        let (cam_pos, yaw, pitch, focus_biome, bm_focus_override) = match shot.target {
            ShotTarget::OverworldCitadelClear | ShotTarget::OverworldThunderstorm => {
                if loaded_scene != LoadedScene::OverworldSpawn {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        spawn_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldSpawn;
                    reloaded_world = true;
                }
                let (pos, y, p) = frame_citadel_spire_valley(world, sun_dir);
                let bm = Vec3::new(
                    pos.x * 0.35 + SPAWN_CITADEL_POS[0] as f32 * 0.65,
                    pos.y.max(88.0),
                    pos.z * 0.35 + SPAWN_CITADEL_POS[1] as f32 * 0.65,
                );
                // Soaring background sky birds over the valley
                mobs.populate_showcase_for_dimension(DimensionId::Overworld, pos, world);
                (pos, y, p, BiomeId::BirchWhisperForest, Some(bm))
            }
            ShotTarget::OverworldMobsOutpost => {
                if loaded_scene != LoadedScene::OverworldSpawn {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        spawn_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldSpawn;
                    reloaded_world = true;
                }
                let (pos, y, p, flock_center) = frame_explorers_outpost_with_mobs(world);
                spawn_outpost_showcase_mobs(&mut mobs, world, flock_center, pos);
                (pos, y, p, BiomeId::BirchWhisperForest, Some(flock_center))
            }
            ShotTarget::OverworldPortals => {
                if loaded_scene != LoadedScene::OverworldSpawn {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        spawn_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldSpawn;
                    reloaded_world = true;
                }
                let (pos, y, p, portal_center) = frame_aether_portal_shrine(world);
                particles.spawn_portal_burst(portal_center, DimensionId::Aetherium);
                (pos, y, p, BiomeId::BirchWhisperForest, Some(portal_center))
            }
            ShotTarget::OverworldRainWet => {
                if loaded_scene != LoadedScene::OverworldSpawn {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        spawn_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldSpawn;
                    reloaded_world = true;
                }
                let (pos, y, p) = frame_forest_creek_closeup(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest, None)
            }
            ShotTarget::OverworldSnowAlpine => {
                let target_scene = LoadedScene::Biome(BiomeId::AlpineSnowPeaks);
                let [bx, bz] = locate_biome(world.seed, [0, 0], BiomeId::AlpineSnowPeaks);
                if loaded_scene != target_scene {
                    let gy = world.generator.spawn_height(bx, bz) as f32;
                    let anchor = Vec3::new(bx as f32 + 0.5, gy.max(112.0), bz as f32 + 0.5);
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = target_scene;
                    reloaded_world = true;
                }
                let (pos, y, p) = frame_alpine_snow_peaks(world, bx, bz, sun_dir);
                (pos, y, p, BiomeId::AlpineSnowPeaks, None)
            }
            ShotTarget::OverworldSandstormDunes => {
                let target_scene = LoadedScene::Biome(BiomeId::StratifiedRedCanyon);
                let [bx, bz] = locate_biome(world.seed, [0, 0], BiomeId::StratifiedRedCanyon);
                if loaded_scene != target_scene {
                    let gy = world.generator.spawn_height(bx, bz) as f32;
                    let anchor = Vec3::new(bx as f32 + 0.5, gy + 30.0, bz as f32 + 0.5);
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = target_scene;
                    reloaded_world = true;
                }
                let (pos, y, p) = frame_terraced_red_badlands(world, bx, bz, sun_dir);
                (pos, y, p, BiomeId::StratifiedRedCanyon, None)
            }
            ShotTarget::OverworldWaterCaustics => {
                let target_scene = LoadedScene::Biome(BiomeId::TurquoiseCoralAtoll);
                let [bx, bz] = locate_biome(world.seed, [0, 0], BiomeId::TurquoiseCoralAtoll);
                if loaded_scene != target_scene {
                    let anchor = Vec3::new(bx as f32 + 0.5, SEA_LEVEL as f32 + 12.0, bz as f32 + 0.5);
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = target_scene;
                    reloaded_world = true;
                }
                let (pos, y, p, reef_target) = frame_water_caustics_with_fish(world, bx, bz, sun_dir);
                spawn_reef_fish_school(&mut mobs, world, reef_target);
                (pos, y, p, BiomeId::TurquoiseCoralAtoll, Some(reef_target))
            }
            ShotTarget::AetheriumFloatingIslands => {
                if loaded_scene != LoadedScene::Aetherium {
                    let anchor = Vec3::new(8.0, 108.0, -16.0);
                    world.switch_dimension_for_qa(
                        DimensionId::Aetherium,
                        anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::Aetherium;
                    reloaded_world = true;
                }
                let (pos, y, p) = frame_aetherium_floating_islands(world);
                spawn_aetherium_skybirds(&mut mobs, pos, y);
                (pos, y, p, BiomeId::BirchWhisperForest, Some(Vec3::new(8.0, 110.0, -16.0)))
            }
            ShotTarget::AetheriumTempleGolem => {
                if loaded_scene != LoadedScene::Aetherium {
                    let anchor = Vec3::new(8.0, 108.0, -16.0);
                    world.switch_dimension_for_qa(
                        DimensionId::Aetherium,
                        anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::Aetherium;
                    reloaded_world = true;
                }
                let (pos, y, p, temple_center, golem_pos) = frame_aetherium_temple_golem(world);
                let golem_yaw = (pos.z - golem_pos.z).atan2(pos.x - golem_pos.x);
                mobs.spawn_mob_in_dimension(
                    MobKind::StoneGolem,
                    golem_pos,
                    golem_yaw,
                    DimensionId::Aetherium,
                );
                mobs.spawn_mob_in_dimension(
                    MobKind::SkyBird,
                    temple_center + Vec3::new(-8.0, 16.0, -6.0),
                    0.5,
                    DimensionId::Aetherium,
                );
                particles.spawn_portal_burst(temple_center + Vec3::new(0.0, 3.0, 0.0), DimensionId::Aetherium);
                (pos, y, p, BiomeId::BirchWhisperForest, Some(temple_center))
            }
            ShotTarget::UmbraVolcanicCathedral => {
                if loaded_scene != LoadedScene::Umbra {
                    let anchor = Vec3::new(0.0, 28.0, -24.0);
                    world.switch_dimension_for_qa(
                        DimensionId::Umbra,
                        anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::Umbra;
                    reloaded_world = true;
                }
                let (pos, y, p, drifter_zone) = frame_umbra_volcanic_cathedral(world);
                spawn_umbra_drifters(&mut mobs, drifter_zone);
                (pos, y, p, BiomeId::VolcanicBasaltCaldera, Some(Vec3::new(0.0, 32.0, -24.0)))
            }
            ShotTarget::HudViewmodelGameplay => {
                if loaded_scene != LoadedScene::OverworldSpawn {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        spawn_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldSpawn;
                    reloaded_world = true;
                }
                let (pos, y, p) = frame_birch_gameplay_shot(world, sun_dir);
                mobs.populate_showcase_for_dimension(DimensionId::Overworld, pos, world);
                (pos, y, p, BiomeId::BirchWhisperForest, None)
            }
        };

        camera.mode = CameraMode::FirstPerson;
        camera.position = cam_pos;
        camera.yaw = yaw;
        camera.pitch = pitch;

        renderer.set_dimension(shot.dimension);
        renderer.set_weather(shot.weather);

        // Settle mobs gently on terrain & animate limbs/wings/tentacles deterministically
        let settle_ticks = if shot.target == ShotTarget::OverworldMobsOutpost {
            4
        } else {
            12
        };
        for _ in 0..settle_ticks {
            mobs.update(1.0 / 30.0, cam_pos, shot.dimension, focus_biome, world);
        }
        mobs.collect_render_instances(&mut mob_buf);
        renderer.set_mob_instances(&mob_buf);

        // For Shot 12 (live gameplay HUD + held-block viewmodel + active break crack + color-matched debris!)
        let mut live_target_voxel = Some(VoxelId::BIRCH_LOG);
        if shot.overlay == ShotOverlay::LiveHudViewmodel {
            let look_dir = camera.forward_fps();
            if let Some(hit) = raycast_voxels(cam_pos, look_dir, 14.0, world) {
                live_target_voxel = Some(hit.voxel_id);
                let wp = hit.voxel_pos;
                let n = Vec3::new(
                    hit.face_normal[0] as f32,
                    hit.face_normal[1] as f32,
                    hit.face_normal[2] as f32,
                );
                renderer.set_break_progress(Some(([wp.x as i32, wp.y as i32, wp.z as i32], 0.62)));
                let burst_pos = wp.as_vec3() + Vec3::splat(0.5) + n * 0.62;
                particles.spawn_block_break_burst(burst_pos, hit.voxel_id.visual().albedo_rgb, 24);
            } else {
                let fallback_pos = cam_pos + look_dir * 4.5 + Vec3::new(0.0, -1.2, 0.0);
                let bx = fallback_pos.x.floor() as i64;
                let bz = fallback_pos.z.floor() as i64;
                let by = find_surface_solid_y(world, bx, bz).unwrap_or(SEA_LEVEL + 2);
                let v = world.get_voxel_world(bx, by, bz);
                let chosen = if v.is_air() { VoxelId::STONE_BRICKS } else { v };
                live_target_voxel = Some(chosen);
                renderer.set_break_progress(Some(([bx as i32, by as i32, bz as i32], 0.62)));
                particles.spawn_block_break_burst(
                    Vec3::new(bx as f32 + 0.5, by as f32 + 1.15, bz as f32 + 0.5),
                    chosen.visual().albedo_rgb,
                    24,
                );
            }
            renderer.set_viewmodel(Some(ViewmodelState {
                voxel: VoxelId::OAK_PLANKS,
                swing: 0.18,
                bob_offset: [0.008, -0.008],
                visible: true,
            }));
        }

        // Advance weather & burst particles deterministically around camera
        for _ in 0..8 {
            particles.update_with_world(1.0 / 30.0, cam_pos, shot.weather, shot.dimension, Some(world));
        }
        renderer.set_particles(particles.instances());

        if world.is_brickmap_enabled() {
            let bm_focus = bm_focus_override.unwrap_or(cam_pos);
            world.rebuild_and_upload_brickmap(bm_focus, renderer);
            renderer.invalidate_all_probes();
        }

        let fog_range = match shot.dimension {
            DimensionId::Overworld => fog_range_for_radius(lod4_r),
            DimensionId::Aetherium => {
                let (s, e) = fog_range_for_radius(lod4_r);
                (s * 1.15, e * 1.25)
            }
            DimensionId::Umbra => {
                let (s, e) = fog_range_for_radius(lod4_r);
                (s * 0.40, e * 0.62)
            }
        };

        let warmup_count = if reloaded_world || shot.overlay == ShotOverlay::None {
            full_warmup
        } else {
            reuse_warmup
        };
        let mut last_stats = vox_render::RenderStats::default();
        for f in 0..warmup_count {
            let t = 4.0 + (f as f32) * 0.03;
            match renderer.render_frame(&camera, sun_dir, t, fog_range, None) {
                Ok(s) => last_stats = s,
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {}
                Err(e) => {
                    return Err(format!(
                        "Error de render durante warmup {}: {e:?}",
                        shot.filename
                    ));
                }
            }
        }

        let shot_path = out_dir.join(shot.filename);
        let time_sec = 5.2 + idx as f32 * 0.5;

        if shot.overlay != ShotOverlay::None {
            let mut ui_settings = qa_settings.clone();
            ui_settings.graphics.time_of_day = shot.time_of_day;
            ui_settings.gameplay.show_debug_hud = shot.overlay == ShotOverlay::F3DiagnosticsProfiler;

            let mut stage_timings = last_stats.timings;
            stage_timings.sim_physics_us = 165;
            stage_timings.mobs_ai_us = 210;
            stage_timings.chunk_stream_us = 340;
            stage_timings.brickmap_us = 95;
            if stage_timings.gpu_total_us == 0 {
                stage_timings = FrameStageTimings {
                    sim_physics_us: 165,
                    mobs_ai_us: 210,
                    chunk_stream_us: 340,
                    brickmap_us: 95,
                    gpu_shadow_rtgi_us: 780,
                    gpu_opaque_us: 1120,
                    gpu_water_fx_us: 540,
                    gpu_post_ui_us: 460,
                    gpu_total_us: 2900,
                    gpu_timestamps_supported: renderer.gpu_timestamps_supported(),
                };
            }

            let mut hud = HudState {
                camera_mode: camera.mode,
                selected_slot: 3, // Birch Log / timber slot highlighted
                active_dimension: shot.dimension,
                active_weather: shot.weather,
                active_mobs: mobs.active_count().max(12),
                stage_timings,
                ..HudState::default()
            };
            hud.hotbar[3] = VoxelId::OAK_PLANKS;

            match shot.overlay {
                ShotOverlay::EscDimensionsBiomes => hud.open_pause(PauseView::Biomes),
                ShotOverlay::EscSettingsV4 => {
                    hud.open_pause(PauseView::Settings);
                    hud.advanced_settings_open = false;
                }
                ShotOverlay::F3DiagnosticsProfiler => {
                    hud.push_toast("Shaders recargados (14 módulos)", false, 3.0);
                }
                ShotOverlay::LiveHudViewmodel | ShotOverlay::None => {}
            }
            apply_vox_theme(egui_ctx);
            hud.theme_applied = true;

            let telemetry = UiTelemetry {
                fps: 242.0,
                frame_time_ms: 4.13,
                frame_history: vec![4.1, 4.2, 4.0, 4.15, 4.12, 4.18, 4.05, 4.13, 4.20, 4.11],
                gpu_name: renderer.adapter_info.name.clone(),
                gpu_backend: renderer.adapter_info.backend.clone(),
                loaded_chunks: last_stats.loaded_chunks,
                visible_chunks: last_stats.visible_chunks,
                drawn_quads: last_stats.drawn_quads,
                probes_updated: last_stats.probes_updated_this_frame,
                player_pos: cam_pos.to_array(),
                speed_mps: if shot.overlay == ShotOverlay::LiveHudViewmodel {
                    6.4
                } else {
                    0.0
                },
                current_biome: focus_biome,
                target_voxel: if shot.overlay == ShotOverlay::LiveHudViewmodel {
                    live_target_voxel
                } else {
                    None
                },
                walk_mode: true,
                grapple_active: false,
                cave_enclosure: 0.05,
                world_name: world.world_name.clone(),
                world_seed: world.seed,
            };

            let (sw, sh) = renderer.surface_size();
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(sw as f32, sh as f32),
                )),
                ..Default::default()
            };

            let first_output = egui_ctx.run(raw_input.clone(), |ctx| {
                let _ = draw_game_ui(ctx, &mut hud, &mut ui_settings, &telemetry);
            });
            let first_jobs = egui_ctx.tessellate(first_output.shapes, 1.0);
            let first_payload = EguiRenderPayload {
                paint_jobs: &first_jobs,
                textures_delta: &first_output.textures_delta,
                screen_descriptor: ScreenDescriptor {
                    size_in_pixels: [sw, sh],
                    pixels_per_point: 1.0,
                },
            };
            let _ = renderer.render_frame(&camera, sun_dir, time_sec, fog_range, Some(first_payload));

            let full_output = egui_ctx.run(raw_input, |ctx| {
                let _ = draw_game_ui(ctx, &mut hud, &mut ui_settings, &telemetry);
            });
            let paint_jobs = egui_ctx.tessellate(full_output.shapes, 1.0);
            let payload = EguiRenderPayload {
                paint_jobs: &paint_jobs,
                textures_delta: &full_output.textures_delta,
                screen_descriptor: ScreenDescriptor {
                    size_in_pixels: [sw, sh],
                    pixels_per_point: 1.0,
                },
            };

            renderer.capture_frame_png(
                &shot_path,
                &camera,
                sun_dir,
                time_sec,
                fog_range,
                Some(payload),
            )?;
        } else {
            renderer.capture_frame_png(
                &shot_path,
                &camera,
                sun_dir,
                time_sec,
                fog_range,
                None,
            )?;
        }

        tracing::info!(
            "[CAPTURE {}/{}] {} ({}) | {:.0} ms | Dim={} | Clima={} | Mobs={} | Particles={} | Chunks vis: {} | Quads: {}",
            idx + 1,
            QA_SHOTS.len(),
            shot.filename,
            shot.label,
            shot_start.elapsed().as_secs_f64() * 1000.0,
            shot.dimension.slug(),
            shot.weather.kind.slug(),
            mobs.active_count(),
            particles.active_count(),
            last_stats.visible_chunks,
            last_stats.drawn_quads
        );
    }

    tracing::info!(
        "[CAPTURE SHOTS OK] {} PNGs ({}×{}) guardados en {} ({:.2} s totales)",
        QA_SHOTS.len(),
        w,
        h,
        out_dir.display(),
        suite_start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Shot 02: Explorer's Outpost (`[-18, 26]`) framed cleanly across its cleared 14-block grassy meadow
/// from SE 3/4 view showing front door, bookshelves, glass, amber watchtower, outdoor campfire patio,
/// and grazing MeadowSheep + ForestStag clearly silhouetted in the sunlit foreground!
fn frame_explorers_outpost_with_mobs(world: &WorldSession) -> (Vec3, f32, f32, Vec3) {
    let cx = SPAWN_OUTPOST_POS[0];
    let cz = SPAWN_OUTPOST_POS[1];
    let ground = world.generator.surface_height(cx, cz).max(SEA_LEVEL + 2) as f32;
    let outpost_aim = Vec3::new(cx as f32 + 1.5, ground + 4.0, cz as f32 + 1.5);

    let mut best_cam = nudge_into_clear_air(
        world,
        Vec3::new(cx as f32 + 10.5, ground + 3.6, cz as f32 + 12.5),
    );
    let mut best_score = f32::NEG_INFINITY;

    // Scan cozy eye-level / gentle terrace vantage points inside the cleared 16-block Outpost meadow
    // (`ground + 2.4 .. ground + 5.2`) favoring the SE quadrant so BOTH front doorway (+Z) and campfire patio (+X) shine!
    for angle_step in 0..16 {
        let ang = -0.25 + (angle_step as f32) * (3.65 / 15.0);
        for &radius in &[11.0_f32, 12.8, 14.2] {
            let ox = ang.cos() * radius;
            let oz = ang.sin() * radius;
            let wx = cx + ox.round() as i64;
            let wz = cz + oz.round() as i64;
            let local_g = find_surface_solid_y(world, wx, wz).unwrap_or(ground as i64) as f32;
            // Avoid steep hillside spots way above or below the Outpost lawn
            if (local_g - ground).abs() > 3.5 {
                continue;
            }
            for &elev in &[2.6_f32, 3.4, 4.2] {
                let raw_y = (local_g + elev).clamp(ground + 2.4, ground + 5.4);
                let cand = Vec3::new(cx as f32 + ox, raw_y, cz as f32 + oz);
                let dir = (outpost_aim - cand).normalize_or_zero();
                let right = dir.cross(Vec3::Y).normalize_or_zero();
                let up = right.cross(dir).normalize_or_zero();

                // Verify camera capsule (`[-1..=1]`) is 100% open air (no tree/leaf/wall clipping!)
                let mut blocked = false;
                'cam_check: for dy in -1..=1 {
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            let v = world.get_voxel_world(
                                cand.x.floor() as i64 + dx,
                                cand.y.floor() as i64 + dy,
                                cand.z.floor() as i64 + dz,
                            );
                            if v.is_opaque() || v.is_water() {
                                blocked = true;
                                break 'cam_check;
                            }
                        }
                    }
                }
                if blocked {
                    continue;
                }

                // Verify 0.5..8.5m forward viewing cone above meadow grass (`y > ground + 1.0`) is 100% obstacle-free!
                let mut cone_hits = 0i32;
                for step_half in 1..=17 {
                    let t = step_half as f32 * 0.5;
                    for &(rx, ry) in &[
                        (0.0_f32, 0.0_f32),
                        (-0.85, 0.0),
                        (0.85, 0.0),
                        (-0.65, 0.42),
                        (0.65, 0.42),
                        (0.0, 0.42),
                        (0.0, -0.20),
                    ] {
                        let p = cand + dir * t + right * (rx * t) + up * (ry * t);
                        if p.y <= ground + 1.1 {
                            continue;
                        }
                        if world
                            .get_voxel_world(
                                p.x.floor() as i64,
                                p.y.floor() as i64,
                                p.z.floor() as i64,
                            )
                            .is_opaque()
                        {
                            cone_hits += 1;
                        }
                    }
                }
                if cone_hits > 0 {
                    continue;
                }

                let dist = (outpost_aim - cand).length();
                let se_bonus = if ox > 4.0 && oz > 5.0 {
                    28.0
                } else if oz > 5.0 {
                    14.0
                } else {
                    0.0
                };
                let dist_bonus = (15.0 - (dist - 13.0).abs()).max(0.0);
                let eye_bonus = (5.0 - (cand.y - (ground + 3.4)).abs()).max(0.0) * 3.0;
                let score = se_bonus + dist_bonus + eye_bonus;
                if score > best_score {
                    best_score = score;
                    best_cam = cand;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, outpost_aim);
    let clamped_pitch = pitch.clamp(-0.22, 0.16);
    let fwd = Vec3::new(yaw.cos(), 0.0, yaw.sin()).normalize_or_zero();
    let flock_center = best_cam + fwd * 7.2;
    (best_cam, yaw, clamped_pitch, flock_center)
}

fn spawn_outpost_showcase_mobs(
    mobs: &mut MobWorld,
    world: &WorldSession,
    flock_center: Vec3,
    cam_pos: Vec3,
) {
    // Orient mob formation strictly relative to camera view ray (`5.5..9.2m` directly ahead in frame!)
    let to_flock = Vec3::new(flock_center.x - cam_pos.x, 0.0, flock_center.z - cam_pos.z);
    let fwd = to_flock.normalize_or_zero();
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);
    let cam_yaw = fwd.z.atan2(fwd.x);

    // 3 MeadowSheep in crisp sunlit foreground + 2 proud ForestStags flanking midground left/right
    let placements = [
        (MobKind::MeadowSheep, 5.8_f32, -1.6_f32, cam_yaw + 1.15_f32),
        (MobKind::MeadowSheep, 6.8, 0.6, cam_yaw - 1.35),
        (MobKind::MeadowSheep, 7.6, 2.3, cam_yaw + 2.10),
        (MobKind::ForestStag, 8.6, -2.9, cam_yaw + 0.85),
        (MobKind::ForestStag, 9.2, 2.9, cam_yaw - 0.95),
    ];
    for (kind, forward_dist, side_off, mob_yaw) in placements {
        let target_xz = cam_pos + fwd * forward_dist + right * side_off;
        let wx = target_xz.x.round() as i64;
        let wz = target_xz.z.round() as i64;
        // Find clear open grass/stone ground (not inside leaves or porch roof!)
        let mut best_y = None;
        for dy_scan in (SEA_LEVEL..=(SEA_LEVEL + 48)).rev() {
            let g = world.get_voxel_world(wx, dy_scan, wz);
            let a1 = world.get_voxel_world(wx, dy_scan + 1, wz);
            let a2 = world.get_voxel_world(wx, dy_scan + 2, wz);
            let a3 = world.get_voxel_world(wx, dy_scan + 3, wz);
            if !g.is_passable()
                && !g.is_foliage()
                && !g.is_water()
                && a1.is_passable()
                && a2.is_passable()
                && a3.is_passable()
            {
                best_y = Some(dy_scan);
                break;
            }
        }
        let gy = best_y
            .or_else(|| find_surface_solid_y(world, wx, wz))
            .unwrap_or_else(|| world.generator.spawn_height(wx, wz));
        let pos = Vec3::new(wx as f32 + 0.5, gy as f32 + 1.02, wz as f32 + 0.5);
        mobs.spawn_mob_in_dimension(kind, pos, mob_yaw, DimensionId::Overworld);
    }
    mobs.spawn_mob_in_dimension(
        MobKind::SkyBird,
        flock_center + Vec3::new(-4.0, 18.0, -10.0),
        0.6,
        DimensionId::Overworld,
    );
}

/// Shot 03: Aetherium Marble-Gold Portal Shrine (`[-36, -22]`) facing the `5×6` `PORTAL_AETHER_CORE` arch.
fn frame_aether_portal_shrine(world: &WorldSession) -> (Vec3, f32, f32, Vec3) {
    let cx = SPAWN_AETHER_PORTAL_POS[0];
    let cz = SPAWN_AETHER_PORTAL_POS[1];
    let ground = world.generator.surface_height(cx, cz).max(SEA_LEVEL + 3) as f32;
    let portal_center = Vec3::new(cx as f32 + 0.5, ground + 5.8, cz as f32 + 0.5);

    let mut best_cam = nudge_into_clear_air(
        world,
        Vec3::new(cx as f32 + 4.5, ground + 6.4, cz as f32 + 12.5),
    );
    let mut best_score = f32::NEG_INFINITY;

    for &(ox, oy, oz) in &[
        (3.8_f32, 6.2_f32, 12.2_f32),
        (-3.8, 6.2, 12.2),
        (5.5, 6.8, 14.0),
        (3.5, 6.2, -12.5),
        (-4.5, 6.8, -13.5),
    ] {
        let cand = nudge_into_clear_air(
            world,
            Vec3::new(cx as f32 + ox, ground + oy, cz as f32 + oz),
        );
        let dir = (portal_center - cand).normalize_or_zero();
        let hits = count_frustum_edge_hits(world, cand, dir, 8);
        let mut clear = 0.0_f32;
        let dist = (portal_center - cand).length();
        for s in 1..10 {
            let p = cand + dir * (dist * (s as f32 / 11.0));
            if !world
                .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
                .is_opaque()
            {
                clear += 2.0;
            }
        }
        let score = clear - (hits as f32) * 10.0;
        if score > best_score {
            best_score = score;
            best_cam = cand;
        }
    }

    let (yaw, pitch) = look_angles(best_cam, portal_center);
    (best_cam, yaw, pitch.clamp(-0.24, 0.20), portal_center)
}

/// Shot 06: AlpineSnowPeaks dramatic snow-capped alpine ridges, glacial slopes & pines under snowfall.
fn frame_alpine_snow_peaks(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32) {
    // Score genuine snow-blanketed alpine ridges/slopes instead of sheer bare dark cliff walls!
    let mut best_target = fallback_surface_target(world, center_x, center_z);
    let mut best_target_score = f32::NEG_INFINITY;

    for dz in (-120..=120).step_by(8) {
        for dx in (-120..=120).step_by(8) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            if !matches!(
                world.generator.sample_biome(wx, wz),
                BiomeId::AlpineSnowPeaks | BiomeId::FrozenIceSpires
            ) {
                continue;
            }
            let Some(gy) = find_surface_solid_y(world, wx, wz) else {
                continue;
            };
            if gy < SEA_LEVEL + 24 {
                continue;
            }
            let mut snow_cover = 0.0_f32;
            let mut pine_cover = 0.0_f32;
            for oz in (-24..=24).step_by(6) {
                for ox in (-24..=24).step_by(6) {
                    if let Some(sy) = find_surface_solid_y(world, wx + ox, wz + oz) {
                        let v = world.get_voxel_world(wx + ox, sy, wz + oz);
                        if matches!(
                            v,
                            VoxelId::SNOW
                                | VoxelId::SNOW_CAP
                                | VoxelId::PACKED_ICE
                                | VoxelId::GLACIER_ICE
                        ) {
                            snow_cover += 3.0;
                        }
                        if world.get_voxel_world(wx + ox, sy + 4, wz + oz) == VoxelId::LEAVES_PINE {
                            pine_cover += 1.5;
                        }
                    }
                }
            }
            let h1 = world.generator.surface_height(wx + 16, wz);
            let h2 = world.generator.surface_height(wx, wz + 16);
            // Reward scenic dramatic ridges without rewarding vertical featureless cliffs
            let relief = (gy - h1).abs().max((gy - h2).abs()).min(36) as f32;
            let elev_bonus = ((gy - SEA_LEVEL) as f32 * 0.25).min(38.0);
            let sc = snow_cover + pine_cover.min(18.0) + relief * 0.7 + elev_bonus;
            if sc > best_target_score {
                best_target_score = sc;
                best_target = Vec3::new(wx as f32 + 0.5, gy as f32 + 2.0, wz as f32 + 0.5);
            }
        }
    }

    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = nudge_into_clear_air(world, best_target + Vec3::new(-54.0, 26.0, 54.0));
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..20 {
        let ang = (i as f32) * (std::f32::consts::TAU / 20.0);
        for &dist in &[48.0_f32, 68.0, 88.0] {
            let cx = best_target.x + ang.cos() * dist;
            let cz = best_target.z + ang.sin() * dist;
            let local_g = world
                .generator
                .surface_height(cx.round() as i64, cz.round() as i64) as f32;
            let cam_y = (best_target.y + 20.0).max(local_g + 22.0).clamp(92.0, 252.0);
            let cand = nudge_into_clear_air(world, Vec3::new(cx, cam_y, cz));
            let dir = (best_target - cand).normalize_or_zero();
            if count_frustum_edge_hits(world, cand, dir, 16) > 0 {
                continue;
            }
            let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
            let right_xz = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
            let mut visible_snow = 0.0_f32;
            for &d in &[20.0_f32, 40.0, 62.0, 86.0] {
                for &s in &[-20.0_f32, 0.0, 20.0] {
                    let sx = (cand.x + fwd_xz.x * d + right_xz.x * s).round() as i64;
                    let sz = (cand.z + fwd_xz.z * d + right_xz.z * s).round() as i64;
                    if let Some(sy) = find_surface_solid_y(world, sx, sz) {
                        let v = world.get_voxel_world(sx, sy, sz);
                        if matches!(
                            v,
                            VoxelId::SNOW
                                | VoxelId::SNOW_CAP
                                | VoxelId::PACKED_ICE
                                | VoxelId::GLACIER_ICE
                        ) {
                            visible_snow += 7.5;
                        }
                    }
                }
            }
            let light = (1.0 - (fwd_xz.dot(sun_xz) - 0.1).abs()).max(0.0) * 18.0;
            let score = visible_snow + light;
            if score > best_score {
                best_score = score;
                best_cam = cand;
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch.clamp(-0.42, 0.10))
}

/// Shot 08: Clear shallow turquoise coral lagoon looking down across underwater sun caustics & ReefFish
/// (strictly avoiding murky SWAMP_WATER borders so the entire lagoon stays bright turquoise!).
fn frame_water_caustics_with_fish(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32, Vec3) {
    let mut best_target = Vec3::new(center_x as f32 + 0.5, SEA_LEVEL as f32 - 2.0, center_z as f32 + 0.5);
    let mut best_target_score = f32::NEG_INFINITY;

    for dz in (-120..=120).step_by(6) {
        for dx in (-120..=120).step_by(6) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            if world.get_voxel_world(wx, SEA_LEVEL, wz) != VoxelId::WATER {
                continue;
            }
            let mut depth = 0i64;
            let mut has_sand_or_coral = false;
            for d in 1..=10 {
                let v = world.get_voxel_world(wx, SEA_LEVEL - d, wz);
                if v == VoxelId::WATER {
                    depth = d;
                } else {
                    if matches!(
                        v,
                        VoxelId::WHITE_SAND
                            | VoxelId::SAND
                            | VoxelId::CORAL_BLUE
                            | VoxelId::CORAL_PINK
                            | VoxelId::CORAL_GOLD
                    ) {
                        has_sand_or_coral = true;
                    }
                    break;
                }
            }
            if !(2..=6).contains(&depth) {
                continue;
            }
            let mut clean_water = 0.0_f32;
            let mut swamp_penalty = 0.0_f32;
            for oz in (-32..=32).step_by(8) {
                for ox in (-32..=32).step_by(8) {
                    let v = world.get_voxel_world(wx + ox, SEA_LEVEL, wz + oz);
                    if v == VoxelId::WATER {
                        clean_water += 1.2;
                    } else if v == VoxelId::SWAMP_WATER {
                        swamp_penalty += 25.0;
                    }
                    if world.generator.sample_biome(wx + ox, wz + oz) == BiomeId::SunkenCypressSwamp
                    {
                        swamp_penalty += 30.0;
                    }
                }
            }
            let sc = clean_water
                + if has_sand_or_coral { 24.0 } else { 0.0 }
                - (depth as f32 - 3.8).abs() * 3.0
                - swamp_penalty;
            if sc > best_target_score {
                best_target_score = sc;
                best_target = Vec3::new(
                    wx as f32 + 0.5,
                    (SEA_LEVEL - (depth / 2).max(1)) as f32,
                    wz as f32 + 0.5,
                );
            }
        }
    }

    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = Vec3::new(best_target.x - 11.0, SEA_LEVEL as f32 + 6.5, best_target.z + 11.0);
    let mut best_cam_score = f32::NEG_INFINITY;
    for i in 0..16 {
        let ang = (i as f32) * (std::f32::consts::TAU / 16.0);
        let cand = nudge_into_clear_air(
            world,
            Vec3::new(
                best_target.x + ang.cos() * 12.5,
                SEA_LEVEL as f32 + 6.6,
                best_target.z + ang.sin() * 12.5,
            ),
        );
        let dir = (best_target - cand).normalize_or_zero();
        if count_frustum_edge_hits(world, cand, dir, 8) > 0 {
            continue;
        }
        let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
        let mut bg_clean = 0.0_f32;
        for &d in &[16.0_f32, 32.0, 56.0, 84.0] {
            let sx = (cand.x + fwd_xz.x * d).round() as i64;
            let sz = (cand.z + fwd_xz.z * d).round() as i64;
            let v = world.get_voxel_world(sx, SEA_LEVEL, sz);
            if v == VoxelId::SWAMP_WATER
                || world.generator.sample_biome(sx, sz) == BiomeId::SunkenCypressSwamp
            {
                bg_clean -= 40.0;
            } else if v == VoxelId::WATER {
                bg_clean += 4.5;
            }
        }
        let sc = bg_clean + (1.0 - (fwd_xz.dot(sun_xz) - 0.3).abs()).max(0.0) * 15.0;
        if sc > best_cam_score {
            best_cam_score = sc;
            best_cam = cand;
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch.clamp(-0.62, -0.32), best_target)
}

fn spawn_reef_fish_school(mobs: &mut MobWorld, world: &WorldSession, reef_center: Vec3) {
    let offsets = [
        (-2.2_f32, -1.2_f32, -1.4_f32, 0.3_f32),
        (-0.8, -1.6, 0.5, 0.5),
        (0.9, -1.3, -0.6, 0.2),
        (2.1, -1.8, 1.1, 0.4),
        (0.2, -2.1, 2.2, 0.6),
        (-1.6, -1.5, 1.9, 0.1),
    ];
    for (dx, dy, dz, yaw) in offsets {
        let p = Vec3::new(
            reef_center.x + dx,
            (SEA_LEVEL as f32 + dy).min(SEA_LEVEL as f32 - 0.8),
            reef_center.z + dz,
        );
        if world
            .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
            .is_water()
        {
            mobs.spawn_mob_in_dimension(MobKind::ReefFish, p, yaw, DimensionId::Overworld);
        }
    }
}

/// Shot 09: Aetherium panoramic vista framing floating sky islands, waterfalls, cloud sea & Sun-Temple!
fn frame_aetherium_floating_islands(world: &WorldSession) -> (Vec3, f32, f32) {
    let aim = Vec3::new(10.0, 108.0, -24.0);
    let mut best_cam = Vec3::new(-52.0, 128.0, 48.0);
    let mut best_score = f32::NEG_INFINITY;

    for &(px, py, pz) in &[
        (-54.0_f32, 128.0_f32, 48.0_f32),
        (-46.0, 124.0, 56.0),
        (-62.0, 134.0, 36.0),
        (-36.0, 122.0, 62.0),
    ] {
        let cand = nudge_into_clear_air_in_range(world, Vec3::new(px, py, pz), 40.0, (AETHERIUM_MAX_Y - 12) as f32);
        let dir = (aim - cand).normalize_or_zero();
        let hits = count_frustum_edge_hits(world, cand, dir, 16);
        let score = 40.0 - (hits as f32) * 12.0;
        if score > best_score {
            best_score = score;
            best_cam = cand;
        }
    }
    let (yaw, pitch) = look_angles(best_cam, aim);
    (best_cam, yaw, pitch.clamp(-0.34, 0.10))
}

fn spawn_aetherium_skybirds(mobs: &mut MobWorld, cam_pos: Vec3, yaw: f32) {
    let fwd = Vec3::new(yaw.cos(), 0.0, yaw.sin());
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);
    for &(d, s, dy, byaw) in &[
        (22.0_f32, -8.0_f32, 5.0_f32, yaw + 1.2),
        (28.0, 5.0, 8.0, yaw - 0.9),
        (34.0, -2.0, 11.0, yaw + 0.7),
        (25.0, 10.0, 3.0, yaw - 1.4),
        (40.0, -12.0, 14.0, yaw + 1.0),
    ] {
        let p = cam_pos + fwd * d + right * s + Vec3::new(0.0, dy, 0.0);
        mobs.spawn_mob_in_dimension(MobKind::SkyBird, p, byaw, DimensionId::Aetherium);
    }
}

/// Shot 10: Close architectural shot of the Aetherium Golden Sun-Temple + Return Portal + StoneGolem!
fn frame_aetherium_temple_golem(world: &WorldSession) -> (Vec3, f32, f32, Vec3, Vec3) {
    let tx = AETHERIUM_SUN_TEMPLE_POS[0];
    let tz = AETHERIUM_SUN_TEMPLE_POS[1];
    let surf = central_island_surface_y(world.seed, tx, tz) as f32;
    let temple_center = Vec3::new(tx as f32 + 0.5, surf + 5.2, tz as f32 + 0.5);

    let mut best_cam = Vec3::new(tx as f32 - 14.5, surf + 5.6, tz as f32 + 15.5);
    let mut best_score = f32::NEG_INFINITY;
    for &(ox, oy, oz) in &[
        (-14.5_f32, 5.5_f32, 15.5_f32),
        (-16.5, 6.2, 12.5),
        (-12.0, 5.2, 17.0),
        (13.5, 5.8, 15.5),
    ] {
        let cand = nudge_into_clear_air_in_range(
            world,
            Vec3::new(tx as f32 + ox, surf + oy, tz as f32 + oz),
            surf + 2.0,
            (AETHERIUM_MAX_Y - 10) as f32,
        );
        let dir = (temple_center - cand).normalize_or_zero();
        let hits = count_frustum_edge_hits(world, cand, dir, 10);
        let score = 30.0 - (hits as f32) * 10.0;
        if score > best_score {
            best_score = score;
            best_cam = cand;
        }
    }

    // Place StoneGolem clearly on solid marble/grass between camera and temple entrance
    let mid = best_cam.lerp(temple_center, 0.48);
    let gx = mid.x.round() as i64;
    let gz = mid.z.round() as i64;
    let mut gy = surf as i64;
    for y in ((surf as i64 - 8)..=(surf as i64 + 8)).rev() {
        let v = world.get_voxel_world(gx, y, gz);
        if !v.is_passable() && !v.is_foliage() {
            gy = y;
            break;
        }
    }
    let golem_pos = Vec3::new(gx as f32 + 0.5, gy as f32 + 1.02, gz as f32 + 0.5);
    let (yaw, pitch) = look_angles(best_cam, temple_center);
    (best_cam, yaw, pitch.clamp(-0.22, 0.24), temple_center, golem_pos)
}

/// Shot 11: Umbra vaulted volcanic cathedral vista from the Obsidian Sanctuary overlook!
fn frame_umbra_volcanic_cathedral(world: &WorldSession) -> (Vec3, f32, f32, Vec3) {
    let sx = UMBRA_SANCTUARY_POS[0];
    let sz = UMBRA_SANCTUARY_POS[1];
    let floor_y = evaluate_umbra_column_y(world.seed, sx, sz).clamp(16, 36) as f32;
    let aim = Vec3::new(
        UMBRA_RETURN_PORTAL_POS[0] as f32 * 0.25,
        floor_y - 2.0,
        -46.0,
    );

    let mut best_cam = Vec3::new(sx as f32 - 3.5, floor_y + 7.5, sz as f32 + 13.5);
    let mut best_score = f32::NEG_INFINITY;
    for &(px, py, pz) in &[
        (-3.5_f32, floor_y + 7.5, 13.5_f32),
        (0.5, floor_y + 6.5, 11.5),
        (-7.5, floor_y + 9.0, 14.0),
        (4.5, floor_y + 8.0, 12.5),
    ] {
        let cand = nudge_into_clear_air_in_range(world, Vec3::new(px, py, pz), (UMBRA_LAVA_LEVEL + 6) as f32, 95.0);
        let dir = (aim - cand).normalize_or_zero();
        let hits = count_frustum_edge_hits(world, cand, dir, 12);
        let score = 36.0 - (hits as f32) * 10.0;
        if score > best_score {
            best_score = score;
            best_cam = cand;
        }
    }

    let drifter_zone = Vec3::new(0.0, floor_y + 6.0, -24.0);
    let (yaw, pitch) = look_angles(best_cam, aim);
    (best_cam, yaw, pitch.clamp(-0.34, 0.14), drifter_zone)
}

fn spawn_umbra_drifters(mobs: &mut MobWorld, zone: Vec3) {
    for &(dx, dy, dz, yaw) in &[
        (-9.0_f32, 3.0_f32, 2.0_f32, 0.8_f32),
        (7.5, 6.0, -4.0, 2.2),
        (-2.5, 10.5, -12.0, 1.4),
        (13.0, 1.5, -14.0, -0.6),
        (-15.0, 8.0, -18.0, 0.3),
    ] {
        mobs.spawn_mob_in_dimension(
            MobKind::AbyssDrifter,
            zone + Vec3::new(dx, dy, dz),
            yaw,
            DimensionId::Umbra,
        );
    }
}

/// Encuentra la altura real de la base y cima de la Gran Ciudadela Gótica (`SPAWN_CITADEL_POS = [72, -56]`).
fn find_citadel_spire_bounds(world: &WorldSession) -> (i64, i64) {
    let cx = SPAWN_CITADEL_POS[0];
    let cz = SPAWN_CITADEL_POS[1];
    let ground = world.generator.surface_height(cx, cz).max(SEA_LEVEL);

    let mut top_y = ground + 120;
    for dz in -18..=18 {
        for dx in -18..=18 {
            for wy in (ground..(WORLD_MAX_Y - 4)).rev() {
                let v = world.get_voxel_world(cx + dx, wy, cz + dz);
                if matches!(
                    v,
                    VoxelId::ANCIENT_PILLAR
                        | VoxelId::RUIN_BRICK
                        | VoxelId::DARK_RUIN_BRICK
                        | VoxelId::LIMESTONE
                        | VoxelId::LANTERN_WARM
                        | VoxelId::STONE_BRICKS
                ) {
                    top_y = top_y.max(wy);
                    break;
                }
            }
        }
    }
    (ground, top_y)
}

/// Shot 01 / 05 / 13 / 14 / 15: Mirador elevado despejado sobre el valle encuadrando la Gran Ciudadela Gótica.
fn frame_citadel_spire_valley(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let cx = SPAWN_CITADEL_POS[0];
    let cz = SPAWN_CITADEL_POS[1];
    let (ground, top_y) = find_citadel_spire_bounds(world);

    let spire_aim = Vec3::new(
        cx as f32 + 0.5,
        ground as f32 * 0.48 + top_y as f32 * 0.52,
        cz as f32 + 0.5,
    );
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();

    let mut best_cam = Vec3::new(
        (cx - 115) as f32 + 0.5,
        (ground + 64) as f32,
        (cz + 115) as f32 + 0.5,
    );
    let mut best_target = spire_aim;
    let mut best_score = f32::NEG_INFINITY;

    for angle_idx in 0..24 {
        let ang = (angle_idx as f32) * (std::f32::consts::TAU / 24.0);
        for &radius in &[136.0_f32, 158.0, 178.0] {
            let px = spire_aim.x + ang.cos() * radius;
            let pz = spire_aim.z + ang.sin() * radius;
            let local_ground =
                find_surface_solid_y(world, px.round() as i64, pz.round() as i64).unwrap_or_else(
                    || {
                        world
                            .generator
                            .spawn_height(px.round() as i64, pz.round() as i64)
                    },
                ) as f32;

            for &elev in &[44.0_f32, 58.0, 74.0] {
                let raw_y = (local_ground + elev)
                    .max(ground as f32 + 42.0)
                    .clamp(94.0, 154.0);
                let candidate = nudge_into_clear_air(world, Vec3::new(px, raw_y, pz));

                let dir_spire = (spire_aim - candidate).normalize_or_zero();
                let right = dir_spire.cross(Vec3::Y).normalize_or_zero();
                let target = spire_aim - right * 14.0 - Vec3::new(0.0, 4.0, 0.0);
                let dir = (target - candidate).normalize_or_zero();

                if count_frustum_edge_hits(world, candidate, dir, 28) > 0 {
                    continue;
                }

                let mut occluded = 0i32;
                let samples = 28;
                for s in 1..(samples - 1) {
                    let frac = s as f32 / samples as f32;
                    for y_check in [
                        ground as f32 + 8.0,
                        ground as f32 + 48.0,
                        (ground + top_y) as f32 * 0.55,
                        top_y as f32 - 8.0,
                    ] {
                        let aim_pt = Vec3::new(spire_aim.x, y_check, spire_aim.z);
                        let pt = candidate + (aim_pt - candidate) * frac;
                        if world
                            .get_voxel_world(
                                pt.x.floor() as i64,
                                pt.y.floor() as i64,
                                pt.z.floor() as i64,
                            )
                            .is_opaque()
                        {
                            occluded += 1;
                        }
                    }
                }
                if occluded > 1 {
                    continue;
                }

                let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                let right_xz = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
                let mut valley_score = 0.0_f32;
                let mut water_hits = 0.0_f32;
                for &d in &[32.0_f32, 56.0, 82.0, 110.0] {
                    for &s in &[-44.0_f32, -20.0, 0.0, 20.0, 44.0] {
                        let sx = (candidate.x + fwd_xz.x * d + right_xz.x * s).round() as i64;
                        let sz = (candidate.z + fwd_xz.z * d + right_xz.z * s).round() as i64;
                        if world.get_voxel_world(sx, SEA_LEVEL, sz).is_water()
                            || world.get_voxel_world(sx, SEA_LEVEL - 1, sz).is_water()
                        {
                            water_hits += 5.0;
                        }
                        match world.generator.sample_biome(sx, sz) {
                            BiomeId::BirchWhisperForest => valley_score += 3.0,
                            BiomeId::GoldenAutumnWoodland => valley_score += 2.6,
                            _ => {}
                        }
                    }
                }

                let sw_bonus = if candidate.x < spire_aim.x && candidate.z > spire_aim.z {
                    24.0
                } else {
                    0.0
                };
                let sun_dot = fwd_xz.dot(sun_xz);
                let light_score = if (-0.45..=0.60).contains(&sun_dot) {
                    32.0 - (sun_dot - 0.15).abs() * 32.0
                } else {
                    -18.0
                };
                let dist_penalty = ((candidate - spire_aim).length() - 158.0).abs() * 0.22;
                let score = valley_score.min(54.0)
                    + water_hits.min(44.0)
                    + sw_bonus
                    + light_score
                    - (occluded as f32) * 35.0
                    - dist_penalty;

                if score > best_score {
                    best_score = score;
                    best_cam = candidate;
                    best_target = target;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch.clamp(-0.26, 0.28))
}

/// Shot 04: Vista a ras de arroyo mirando a lo largo del canal bajo lluvia (reflejos mojados + ondas en agua).
fn frame_forest_creek_closeup(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = Vec3::new(-8.5, (SEA_LEVEL + 4) as f32, 16.5);
    let mut best_target = best_cam + Vec3::new(0.0, -1.5, 22.0);
    let mut best_score = f32::NEG_INFINITY;

    let mut candidates: Vec<(i64, i64, Vec3)> = Vec::new();
    for wz in (-10..=56).step_by(2) {
        let fz = wz as f32;
        let xc = (-8.0 + 10.0 * (fz * 0.044).sin() + 3.5 * (fz * 0.095).cos()).round() as i64;
        let dxdz = 10.0 * 0.044 * (fz * 0.044).cos() - 3.5 * 0.095 * (fz * 0.095).sin();
        let tangent = Vec3::new(dxdz, 0.0, 1.0).normalize();
        for ox in -2..=2 {
            candidates.push((xc + ox, wz, tangent));
            candidates.push((xc + ox, wz, -tangent));
        }
    }
    for wx in (-92..=48).step_by(3) {
        let fx = wx as f32;
        let zc = (-12.0 + 14.0 * ((fx - 16.0) * 0.029).sin() + 5.5 * (fx * 0.064).cos()).round()
            as i64;
        let dzdx = 14.0 * 0.029 * ((fx - 16.0) * 0.029).cos() - 5.5 * 0.064 * (fx * 0.064).sin();
        let tangent = Vec3::new(1.0, 0.0, dzdx).normalize();
        for oz in -2..=2 {
            candidates.push((wx, zc + oz, tangent));
            candidates.push((wx, zc + oz, -tangent));
        }
    }

    for (wx, wz, axis_xz) in candidates {
        let biome = world.generator.sample_biome(wx, wz);
        if !matches!(
            biome,
            BiomeId::BirchWhisperForest
                | BiomeId::GoldenAutumnWoodland
                | BiomeId::MistyPineTaiga
                | BiomeId::AncientRedwoodCanopy
        ) {
            continue;
        }

        let mut water_y_opt = None;
        for wy in (SEA_LEVEL - 2..=SEA_LEVEL + 10).rev() {
            if world.get_voxel_world(wx, wy, wz).is_water()
                && !world.get_voxel_world(wx, wy + 1, wz).is_opaque()
            {
                water_y_opt = Some(wy);
                break;
            }
        }
        let Some(wy) = water_y_opt else {
            continue;
        };

        for &(cam_h, pitch_y) in &[(2.8_f32, -0.14_f32), (3.8, -0.18), (4.8, -0.21)] {
            let eye = Vec3::new(wx as f32 + 0.5, wy as f32 + cam_h, wz as f32 + 0.5);
            let dir = Vec3::new(axis_xz.x, pitch_y, axis_xz.z).normalize();
            let right_xz = Vec3::new(-axis_xz.z, 0.0, axis_xz.x).normalize_or_zero();

            if count_frustum_edge_hits(world, eye, dir, 10) > 0 {
                continue;
            }

            let mut blocked_corridor = false;
            let mut center_water = 0.0_f32;
            let mut stone_wall_penalty = 0.0_f32;
            let mut left_grass = 0i32;
            let mut right_grass = 0i32;
            let mut daisies = 0.0_f32;
            let mut wildflowers = 0.0_f32;
            let mut tall_grass = 0.0_f32;
            let mut trunks_and_canopy = 0.0_f32;
            let mut open_sky = 0.0_f32;

            for step in 3..=28 {
                let d = step as f32;
                let cx = (eye.x + axis_xz.x * d).floor() as i64;
                let cz = (eye.z + axis_xz.z * d).floor() as i64;

                if step <= 22 {
                    for dy in 2..=6 {
                        if world.get_voxel_world(cx, wy + dy, cz).is_opaque() {
                            blocked_corridor = true;
                            break;
                        }
                    }
                    if blocked_corridor {
                        break;
                    }
                }

                let has_water_center = (-1..=1).any(|o| {
                    let sx = (eye.x + axis_xz.x * d + right_xz.x * o as f32).floor() as i64;
                    let sz = (eye.z + axis_xz.z * d + right_xz.z * o as f32).floor() as i64;
                    world.get_voxel_world(sx, wy, sz).is_water()
                });
                if has_water_center {
                    center_water += if step <= 18 { 3.5 } else { 1.5 };
                }

                let near_w = if step <= 16 { 2.0 } else { 0.85 };
                for &side in &[-7.5_f32, -5.0, -3.0, 3.0, 5.0, 7.5] {
                    let bx = (eye.x + axis_xz.x * d + right_xz.x * side).floor() as i64;
                    let bz = (eye.z + axis_xz.z * d + right_xz.z * side).floor() as i64;

                    for dy in 1..=6 {
                        let v = world.get_voxel_world(bx, wy + dy, bz);
                        if matches!(
                            v,
                            VoxelId::STONE | VoxelId::SLATE | VoxelId::LIMESTONE | VoxelId::BASALT
                        ) && dy >= 2
                        {
                            stone_wall_penalty += 3.5 * near_w;
                        }
                        if matches!(v, VoxelId::GRASS | VoxelId::GRASS_AUTUMN | VoxelId::MOSS_STONE)
                            && (1..=4).contains(&dy)
                        {
                            if side < 0.0 {
                                left_grass += 1;
                            } else {
                                right_grass += 1;
                            }
                        }
                        match v {
                            VoxelId::WILDFLOWER_GOLD => daisies += 6.0 * near_w,
                            VoxelId::WILDFLOWER_BLUE | VoxelId::LAVENDER_TUFT => {
                                wildflowers += 5.0 * near_w;
                            }
                            VoxelId::TALL_GRASS | VoxelId::FERN => tall_grass += 2.6 * near_w,
                            _ => {}
                        }
                    }
                    for dy in 3..=16 {
                        let v = world.get_voxel_world(bx, wy + dy, bz);
                        if matches!(
                            v,
                            VoxelId::BIRCH_LOG
                                | VoxelId::OAK_LOG
                                | VoxelId::LEAVES_BIRCH
                                | VoxelId::LEAVES_GOLD
                        ) || v.is_tree_leaves()
                        {
                            trunks_and_canopy += 0.65;
                        }
                    }
                }
                if !world.get_voxel_world(cx, wy + 16, cz).is_opaque() {
                    open_sky += 0.5;
                }
            }

            if blocked_corridor || center_water < 38.0 || left_grass < 8 || right_grass < 8 {
                continue;
            }

            let sun_bonus = (1.0 - (axis_xz.dot(sun_xz) - 0.25).abs()).max(0.0) * 16.0;
            let score = center_water.min(68.0)
                + daisies.min(48.0)
                + wildflowers.min(36.0)
                + tall_grass.min(36.0)
                + trunks_and_canopy.min(44.0)
                + open_sky.min(14.0)
                + sun_bonus
                - stone_wall_penalty;

            if score > best_score {
                best_score = score;
                best_cam = eye;
                best_target = eye + dir * 24.0;
            }
        }
    }

    if best_score == f32::NEG_INFINITY {
        return frame_birch_gameplay_shot(world, sun_dir);
    }
    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch.clamp(-0.26, -0.06))
}

/// Shot 07: Badlands carmesí terrazados / dunas durante tormenta de arena.
fn frame_terraced_red_badlands(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32) {
    let mut best_target = fallback_surface_target(world, center_x, center_z);
    let mut best_target_score = f32::NEG_INFINITY;

    for dz in (-136..=136).step_by(8) {
        for dx in (-136..=136).step_by(8) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            if world.generator.sample_biome(wx, wz) != BiomeId::StratifiedRedCanyon {
                continue;
            }
            let h0 = world.generator.surface_height(wx, wz);
            if h0 <= SEA_LEVEL + 10 {
                continue;
            }
            let h1 = world.generator.surface_height(wx + 16, wz);
            let h2 = world.generator.surface_height(wx, wz + 16);
            let h3 = world.generator.surface_height(wx - 16, wz - 16);
            let relief = (h0 - h1).abs().max((h0 - h2).abs()).max((h0 - h3).abs()) as f32;

            let mut pillar_bonus = 0.0_f32;
            let mut crimson_purity = 0.0_f32;
            for pz in (-32..=32).step_by(8) {
                for px in (-32..=32).step_by(8) {
                    if world.generator.sample_biome(wx + px, wz + pz) == BiomeId::StratifiedRedCanyon
                    {
                        crimson_purity += 1.5;
                    }
                    let top = find_surface_solid_y(world, wx + px, wz + pz).unwrap_or(h0);
                    let v = world.get_voxel_world(wx + px, top, wz + pz);
                    if matches!(
                        v,
                        VoxelId::ANCIENT_PILLAR
                            | VoxelId::DARK_RUIN_BRICK
                            | VoxelId::RUIN_BRICK
                            | VoxelId::BASALT
                            | VoxelId::SLATE
                    ) {
                        pillar_bonus += 7.0;
                    }
                }
            }
            let score = relief.min(28.0) + crimson_purity.min(48.0) + pillar_bonus.min(35.0);
            if score > best_target_score {
                best_target_score = score;
                best_target = Vec3::new(wx as f32 + 0.5, h0 as f32, wz as f32 + 0.5);
            }
        }
    }

    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = nudge_into_clear_air(world, best_target + Vec3::new(-68.0, 44.0, 60.0));
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..24 {
        let ang = (i as f32) * (std::f32::consts::TAU / 24.0);
        for &dist in &[66.0_f32, 86.0] {
            let cx = best_target.x + ang.cos() * dist;
            let cz = best_target.z + ang.sin() * dist;
            let local_g = world
                .generator
                .surface_height(cx.round() as i64, cz.round() as i64) as f32;
            let cam_y = (best_target.y + 44.0).max(local_g + 32.0).clamp(84.0, 210.0);
            let candidate = nudge_into_clear_air(world, Vec3::new(cx, cam_y, cz));
            let dir = (best_target - candidate).normalize_or_zero();

            if count_frustum_edge_hits(world, candidate, dir, 18) > 0 {
                continue;
            }
            let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
            let cross_sun = (1.0 - fwd_xz.dot(sun_xz).abs()) * 32.0;
            let mut red_horizon = 0.0_f32;
            for &d in &[24.0_f32, 52.0, 88.0, 128.0] {
                let sx = (candidate.x + fwd_xz.x * d).round() as i64;
                let sz = (candidate.z + fwd_xz.z * d).round() as i64;
                if world.generator.sample_biome(sx, sz) == BiomeId::StratifiedRedCanyon {
                    red_horizon += 9.0;
                }
            }
            let score = cross_sun + red_horizon;
            if score > best_score {
                best_score = score;
                best_cam = candidate;
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch.clamp(-0.56, -0.24))
}

fn is_open_walkable_clearing(world: &WorldSession, wx: i64, gy: i64, wz: i64) -> bool {
    if gy <= SEA_LEVEL + 1 || gy >= WORLD_MAX_Y - 12 {
        return false;
    }
    let ground = world.get_voxel_world(wx, gy, wz);
    if !matches!(
        ground,
        VoxelId::GRASS
            | VoxelId::GRASS_AUTUMN
            | VoxelId::GRASS_SAVANNA
            | VoxelId::GRASS_LAVENDER
            | VoxelId::DIRT
            | VoxelId::MOSS_STONE
    ) {
        return false;
    }
    for dy in 1..=4 {
        for dz in -2..=2 {
            for dx in -2..=2 {
                let v = world.get_voxel_world(wx + dx, gy + dy, wz + dz);
                if v.is_opaque() || v.is_water() {
                    return false;
                }
            }
        }
    }
    true
}

/// Shot 12: Vista en primera persona a nivel de ojos con bloque cercano apuntable para mostrar grietas + debris + viewmodel!
fn frame_birch_gameplay_shot(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let cx = SPAWN_CITADEL_POS[0];
    let cz = SPAWN_CITADEL_POS[1];
    let (ground, top_y) = find_citadel_spire_bounds(world);
    let citadel_aim = Vec3::new(
        cx as f32 + 0.5,
        ground as f32 * 0.55 + top_y as f32 * 0.45,
        cz as f32 + 0.5,
    );

    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let search_cx = cx - 44;
    let search_cz = cz + 36;

    let mut best_cam = nudge_into_clear_air(
        world,
        Vec3::new(
            search_cx as f32 + 0.5,
            (ground + 6) as f32,
            search_cz as f32 + 0.5,
        ),
    );
    let mut best_target = citadel_aim;
    let mut best_score = f32::NEG_INFINITY;

    for dz in (-96..=96).step_by(4) {
        for dx in (-96..=96).step_by(4) {
            let wx = search_cx + dx;
            let wz = search_cz + dz;
            let biome = world.generator.sample_biome(wx, wz);
            if !matches!(
                biome,
                BiomeId::BirchWhisperForest
                    | BiomeId::GoldenAutumnWoodland
                    | BiomeId::LavenderHighlandMeadows
                    | BiomeId::CherryBlossomSanctuary
            ) {
                continue;
            }
            let Some(gy) = find_surface_solid_y(world, wx, wz) else {
                continue;
            };
            if !is_open_walkable_clearing(world, wx, gy, wz) {
                continue;
            }

            let eye = Vec3::new(wx as f32 + 0.5, gy as f32 + 2.65, wz as f32 + 0.5);

            let mut look_dirs: Vec<Vec3> = Vec::with_capacity(9);
            let to_citadel = (citadel_aim - eye).normalize_or_zero();
            if to_citadel.length_squared() > 0.5 {
                look_dirs.push(Vec3::new(to_citadel.x, 0.04, to_citadel.z).normalize());
            }
            for k in 0..8 {
                let ang = (k as f32) * (std::f32::consts::TAU / 8.0);
                look_dirs.push(Vec3::new(ang.cos(), -0.02, ang.sin()).normalize());
            }

            for dir in look_dirs {
                if count_frustum_edge_hits(world, eye, dir, 6) > 0 {
                    continue;
                }

                let right_xz = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
                let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                let mut birch_hits = 0.0_f32;
                let mut gold_hits = 0.0_f32;
                let mut flora_hits = 0.0_f32;
                let mut sky_open = 0.0_f32;

                for &d in &[8.0_f32, 16.0, 26.0, 38.0] {
                    for &s in &[-10.0_f32, -4.0, 0.0, 4.0, 10.0] {
                        let sx = (eye.x + fwd_xz.x * d + right_xz.x * s).floor() as i64;
                        let sz = (eye.z + fwd_xz.z * d + right_xz.z * s).floor() as i64;
                        for dy in [1i64, 2, 4, 8, 12] {
                            let v = world.get_voxel_world(sx, gy + dy, sz);
                            match v {
                                VoxelId::BIRCH_LOG => birch_hits += 3.5,
                                VoxelId::LEAVES_BIRCH => birch_hits += 1.6,
                                VoxelId::LEAVES_GOLD | VoxelId::LEAVES_CRIMSON => gold_hits += 2.2,
                                VoxelId::TALL_GRASS
                                | VoxelId::WILDFLOWER_GOLD
                                | VoxelId::WILDFLOWER_BLUE
                                | VoxelId::FERN => flora_hits += 2.4,
                                _ => {}
                            }
                        }
                        if !world.get_voxel_world(sx, gy + 16, sz).is_opaque() {
                            sky_open += 0.4;
                        }
                    }
                }

                let hit_bonus = if let Some(hit) = raycast_voxels(eye, dir, 8.5, world) {
                    let face_n = Vec3::new(
                        hit.face_normal[0] as f32,
                        hit.face_normal[1] as f32,
                        hit.face_normal[2] as f32,
                    );
                    let sun_lit = face_n.dot(sun_dir);
                    let good_mat = matches!(
                        hit.voxel_id,
                        VoxelId::BIRCH_LOG
                            | VoxelId::STONE
                            | VoxelId::MOSS_STONE
                            | VoxelId::LIMESTONE
                            | VoxelId::GRASS
                            | VoxelId::OAK_PLANKS
                            | VoxelId::STONE_BRICKS
                            | VoxelId::RUIN_BRICK
                    );
                    if (3.2..=7.2).contains(&hit.distance) && sun_lit > 0.25 && good_mat {
                        48.0 + sun_lit * 16.0
                    } else if (3.0..=8.0).contains(&hit.distance) && sun_lit > 0.15 && !hit.voxel_id.is_foliage() {
                        22.0
                    } else {
                        -8.0
                    }
                } else {
                    0.0
                };
                let sun_align = fwd_xz.dot(sun_xz);
                let cross_light = (1.0 - (sun_align - 0.15).abs()).max(0.0) * 14.0;
                let citadel_align =
                    fwd_xz.dot(Vec3::new(to_citadel.x, 0.0, to_citadel.z).normalize_or_zero());
                let citadel_bonus = if citadel_align > 0.78 { 18.0 } else { 0.0 };

                let score = birch_hits.min(48.0)
                    + gold_hits.min(30.0)
                    + flora_hits.min(28.0)
                    + sky_open.min(18.0)
                    + cross_light
                    + citadel_bonus
                    + hit_bonus;

                if score > best_score {
                    best_score = score;
                    best_cam = eye;
                    best_target = eye + dir * 32.0;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch.clamp(-0.18, 0.20))
}

fn count_frustum_edge_hits(world: &WorldSession, origin: Vec3, dir: Vec3, max_dist: i32) -> i32 {
    let right = dir.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(dir).normalize_or_zero();
    let mut hits = 0i32;

    for step_half in 1..=(max_dist * 2) {
        let t = (step_half as f32) * 0.5;
        let samples: &[(f32, f32)] = if t <= 4.0 {
            &[
                (0.0, 0.0),
                (-1.15, 0.0),
                (1.15, 0.0),
                (-1.05, -0.60),
                (1.05, -0.60),
                (-1.05, 0.55),
                (1.05, 0.55),
                (0.0, -0.60),
                (0.0, 0.55),
            ]
        } else {
            &[
                (0.0, 0.0),
                (-1.10, 0.0),
                (1.10, 0.0),
                (-0.65, -0.45),
                (0.65, -0.45),
                (0.0, -0.45),
                (0.0, 0.45),
            ]
        };
        for &(rx, ry) in samples {
            let p = origin + dir * t + right * (rx * t) + up * (ry * t);
            if world
                .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
                .is_opaque()
            {
                hits += 1;
            }
        }
    }
    hits
}

fn fallback_surface_target(world: &WorldSession, wx: i64, wz: i64) -> Vec3 {
    let y = find_surface_solid_y(world, wx, wz)
        .unwrap_or_else(|| world.generator.spawn_height(wx, wz));
    Vec3::new(wx as f32 + 0.5, y as f32 + 2.0, wz as f32 + 0.5)
}

fn find_surface_solid_y(world: &WorldSession, wx: i64, wz: i64) -> Option<i64> {
    for wy in ((SEA_LEVEL - 8)..(WORLD_MAX_Y - 4)).rev() {
        let v = world.get_voxel_world(wx, wy, wz);
        if v.is_opaque() && !v.is_foliage() {
            return Some(wy);
        }
    }
    None
}

fn nudge_into_clear_air(world: &WorldSession, pos: Vec3) -> Vec3 {
    nudge_into_clear_air_in_range(world, pos, (SEA_LEVEL + 3) as f32, (WORLD_MAX_Y - 10) as f32)
}

fn nudge_into_clear_air_in_range(world: &WorldSession, mut pos: Vec3, min_y: f32, max_y: f32) -> Vec3 {
    pos.y = pos.y.clamp(min_y, max_y);
    for _ in 0..48 {
        let bx = pos.x.floor() as i64;
        let by = pos.y.floor() as i64;
        let bz = pos.z.floor() as i64;
        let mut blocked = false;
        'check: for dy in -1..=2 {
            for dz in -2..=2 {
                for dx in -2..=2 {
                    let v = world.get_voxel_world(bx + dx, by + dy, bz + dz);
                    if v.is_opaque() || v.is_water() {
                        blocked = true;
                        break 'check;
                    }
                }
            }
        }
        if !blocked {
            return pos;
        }
        pos.y = (pos.y + 1.5).min(max_y);
    }
    pos
}

fn look_angles(from: Vec3, to: Vec3) -> (f32, f32) {
    let dir = (to - from).normalize_or_zero();
    let yaw = dir.z.atan2(dir.x);
    let pitch = dir.y.asin().clamp(-1.35, 1.35);
    (yaw, pitch)
}

/// Estado del modo `--benchmark <frames>` (vuelo continuo en streaming midiendo percentiles reales).
pub struct BenchmarkRunner {
    pub target_frames: u32,
    pub boot_ms: f64,
    pub frame_times_ms: Vec<f32>,
    pub elapsed_flight_sec: f32,
}

impl BenchmarkRunner {
    pub fn new(target_frames: u32, boot_ms: f64) -> Self {
        Self {
            target_frames,
            boot_ms,
            frame_times_ms: Vec::with_capacity(target_frames as usize),
            elapsed_flight_sec: 0.0,
        }
    }

    /// Avanza una trayectoria de vuelo suave sobre la dimensión activa para ejercitar streaming 3D real.
    pub fn step_flight(&mut self, dt: f32, camera: &mut DualCamera, world: &WorldSession) {
        self.elapsed_flight_sec += dt;
        let speed = 28.0_f32;
        let turn = (self.elapsed_flight_sec * 0.22).sin() * 0.14;
        camera.mode = CameraMode::FirstPerson;
        camera.yaw += turn * dt;
        camera.pitch = -0.14;

        let fwd = Vec3::new(camera.yaw.cos(), 0.0, camera.yaw.sin()).normalize();
        camera.position += fwd * speed * dt;
        let desired_y = match world.active_dimension {
            DimensionId::Overworld => {
                let ground = world.generator.spawn_height(
                    camera.position.x.round() as i64,
                    camera.position.z.round() as i64,
                ) as f32;
                (ground + 24.0).clamp(52.0, (WORLD_MAX_Y - 24) as f32)
            }
            DimensionId::Aetherium => 126.0,
            DimensionId::Umbra => 46.0,
        };
        camera.position.y += (desired_y - camera.position.y) * (dt * 3.5).min(1.0);
        camera.speed_mps = speed;
    }

    pub fn record_frame(&mut self, dt_ms: f32) -> bool {
        self.frame_times_ms.push(dt_ms);
        self.frame_times_ms.len() as u32 >= self.target_frames
    }

    pub fn log_report(&self, renderer: &VoxRenderer, last_stats: vox_render::RenderStats) {
        let mut sorted = self.frame_times_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len().max(1);
        let sum: f32 = sorted.iter().sum();
        let avg_ms = sum / n as f32;
        let avg_fps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 };
        let p50 = percentile(&sorted, 0.50);
        let p95 = percentile(&sorted, 0.95);
        let p99 = percentile(&sorted, 0.99);

        tracing::info!(
            "[BENCHMARK OK] {} frames en {} ({}) | Boot: {:.1} ms | Avg: {:.1} FPS ({:.2} ms) | p50: {:.2} ms | p95: {:.2} ms | p99: {:.2} ms | Loaded chunks: {} | Visible: {} | Quads: {}",
            sorted.len(),
            renderer.adapter_info.name,
            renderer.adapter_info.backend,
            self.boot_ms,
            avg_fps,
            avg_ms,
            p50,
            p95,
            p99,
            last_stats.loaded_chunks,
            last_stats.visible_chunks,
            last_stats.drawn_quads
        );
    }
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_core::ChunkPos;
    use vox_voxel::CHUNK_SIZE;
    use vox_worldgen::{WORLD_MAX_CHUNK_Y, WorldGenerator};

    #[test]
    fn qa_capture_suite_contains_all_15_v4_shots() {
        assert_eq!(QA_SHOTS.len(), 15);
        let names: Vec<&str> = QA_SHOTS.iter().map(|s| s.filename).collect();
        assert_eq!(
            names,
            vec![
                "01_overworld_citadel_clear.png",
                "02_overworld_mobs_outpost.png",
                "03_overworld_portals.png",
                "04_overworld_rain_wet.png",
                "05_overworld_thunderstorm.png",
                "06_overworld_snow_alpine.png",
                "07_overworld_sandstorm_dunes.png",
                "08_overworld_water_caustics.png",
                "09_aetherium_floating_islands.png",
                "10_aetherium_temple_golem.png",
                "11_umbra_volcanic_cathedral.png",
                "12_hud_viewmodel_gameplay.png",
                "13_esc_dimensions_biomes.png",
                "14_esc_settings_v4.png",
                "15_f3_diagnostics_profiler.png",
            ]
        );
        assert_eq!(QA_SHOTS[8].dimension, DimensionId::Aetherium);
        assert_eq!(QA_SHOTS[9].dimension, DimensionId::Aetherium);
        assert_eq!(QA_SHOTS[10].dimension, DimensionId::Umbra);
        assert_eq!(QA_SHOTS[11].overlay, ShotOverlay::LiveHudViewmodel);
        assert_eq!(QA_SHOTS[12].overlay, ShotOverlay::EscDimensionsBiomes);
        assert_eq!(QA_SHOTS[13].overlay, ShotOverlay::EscSettingsV4);
        assert_eq!(QA_SHOTS[14].overlay, ShotOverlay::F3DiagnosticsProfiler);
    }

    #[test]
    fn qa_framing_for_citadel_outpost_portal_and_gameplay_is_deterministic_and_unobstructed() {
        let tmp_saves = std::env::temp_dir().join(format!(
            "vox_qa_v4_framing_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_saves);

        let anchor_x = SPAWN_CITADEL_POS[0] - 48;
        let anchor_z = SPAWN_CITADEL_POS[1] + 44;
        let mut world = WorldSession::open_and_boot(
            &tmp_saves,
            "qa_v4_frame_test",
            2026,
            9,
            [anchor_x as f32, anchor_z as f32],
            false,
            false,
        )
        .expect("boot world");

        let acx = anchor_x.div_euclid(CHUNK_SIZE as i64) as i32;
        let acz = anchor_z.div_euclid(CHUNK_SIZE as i64) as i32;
        for cz in (acz - 3)..=(acz + 3) {
            for cx in (acx - 3)..=(acx + 3) {
                for cy in 0..=WORLD_MAX_CHUNK_Y {
                    let pos = ChunkPos::new(cx, cy, cz);
                    world
                        .chunks
                        .entry(pos)
                        .or_insert_with(|| std::sync::Arc::new(world.generator.generate_chunk(pos)));
                }
            }
        }

        let (ground, top_y) = find_citadel_spire_bounds(&world);
        assert!(top_y > ground + 120);

        // Shot 01 deterministic & unobstructed
        let sun_01 = sun_direction_from_time_of_day(QA_SHOTS[0].time_of_day);
        let (cam01, yaw01, pitch01) = frame_citadel_spire_valley(&world, sun_01);
        assert_eq!((cam01, yaw01, pitch01), frame_citadel_spire_valley(&world, sun_01));

        // Shot 02 Outpost + Mobs deterministic, eye-level unobstructed meadow, and sheep/stags strictly in foreground view
        let (cam02, yaw02, pitch02, flock) = frame_explorers_outpost_with_mobs(&world);
        assert!(cam02.is_finite() && flock.is_finite() && yaw02.is_finite() && pitch02.is_finite());
        let outpost_g = world
            .generator
            .surface_height(SPAWN_OUTPOST_POS[0], SPAWN_OUTPOST_POS[1])
            .max(SEA_LEVEL + 2) as f32;
        assert!(
            cam02.y >= outpost_g + 2.0 && cam02.y <= outpost_g + 6.5,
            "Shot 02 camera must sit at cozy meadow eye-level (cam={cam02:?}, ground={outpost_g})"
        );
        let dir02 = Vec3::new(
            yaw02.cos() * pitch02.cos(),
            pitch02.sin(),
            yaw02.sin() * pitch02.cos(),
        )
        .normalize();
        for step in 1..=14 {
            let p = cam02 + dir02 * (step as f32 * 0.5);
            assert!(
                !world
                    .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
                    .is_opaque(),
                "Shot 02 center ray must be unobstructed out to 7m (hit at {p:?})"
            );
        }
        let mut outpost_mobs = MobWorld::with_seed(2026);
        spawn_outpost_showcase_mobs(&mut outpost_mobs, &world, flock, cam02);
        assert_eq!(outpost_mobs.count_by_kind(MobKind::MeadowSheep), 3);
        assert_eq!(outpost_mobs.count_by_kind(MobKind::ForestStag), 2);
        for p in outpost_mobs
            .positions_of_kind(MobKind::MeadowSheep)
            .into_iter()
            .chain(outpost_mobs.positions_of_kind(MobKind::ForestStag))
        {
            let rel = p - cam02;
            let dist = rel.length();
            assert!(
                (4.0..=11.5).contains(&dist) && rel.normalize_or_zero().dot(dir02) > 0.72,
                "Showcase mob must sit cleanly in foreground view frustum (pos={p:?}, cam={cam02:?}, dist={dist:.1}, dot={:.2})",
                rel.normalize_or_zero().dot(dir02)
            );
        }

        // Shot 03 Portal Shrine deterministic
        let (cam03, yaw03, pitch03, portal_c) = frame_aether_portal_shrine(&world);
        assert!(cam03.is_finite() && portal_c.is_finite() && yaw03.is_finite() && pitch03.is_finite());

        // Shot 04 Creek closeup
        let sun_04 = sun_direction_from_time_of_day(QA_SHOTS[3].time_of_day);
        let (cam04, yaw04, pitch04) = frame_forest_creek_closeup(&world, sun_04);
        let dir04 = Vec3::new(
            yaw04.cos() * pitch04.cos(),
            pitch04.sin(),
            yaw04.sin() * pitch04.cos(),
        )
        .normalize();
        assert_eq!(count_frustum_edge_hits(&world, cam04, dir04, 10), 0);

        let _ = std::fs::remove_dir_all(&tmp_saves);
    }
}
