//! Modos automatizados de verificación en GPU real (Vulkan) para **Vox Engine v5**:
//! - `--capture-shots <dir>`: genera las **21 capturas PNG `1280×720`** de QA visual v5 cubriendo
//!   Overworld (Ciudadela, Outpost+Mobs, Portales, Lluvia, Tormenta, Nieve Alpina, Tormenta de Arena,
//!   Cáusticas de Agua + Peces), **Aetherium** (Islas Flotantes + Templo del Sol + Gólem),
//!   **Umbra** (Catedral Volcánica + AbyssDrifters), HUD con Viewmodel 3D + Grietas de minado + Debris,
//!   ESC Dimensiones+Biomas, ESC Ajustes v4 sin scroll, F3 Profiler CPU/GPU + Toast F5,
//!   **Noche con Luz Lunar + Emisivos RTGI (16)**, **Cámara Submarina + Ventana de Snell (17)**,
//!   **Cofre Creativo de 105 Bloques (18)**, **Catedral de Abedules + Cielo Cobalto (19)**,
//!   **Pradera de Roble y Abedul Ancestrales (20)** y **Lago de Cráter + Gran Abadía (21)**.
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
    renderer::{EguiRenderPayload, LineVertex, VoxRenderer},
};
use vox_ui::{HudState, InventorySort, PauseView, UiTelemetry, apply_vox_theme, draw_game_ui};
use vox_voxel::VoxelId;
use vox_worldgen::{
    SEA_LEVEL, SPAWN_ABBEY_POS, SPAWN_CRATER_LAKE_ISLETS, SPAWN_CRATER_LAKE_POS,
    SPAWN_ELDER_BIRCH_POS, SPAWN_ELDER_GROVE_POS, SPAWN_MOSSY_ARCH_POS, WORLD_MAX_Y,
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
    CreativeInventory105,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadedScene {
    None,
    OverworldSpawn,
    OverworldCraterLake,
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
    NightMoonlightEmissives,
    UnderwaterReefSnell,
    BirchCathedralSky,
    GnarledOakMeadow,
    CraterLakeAbbey,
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
    ShotSpec {
        filename: "16_night_moonlight_emissives.png",
        label: "Midnight Moonlight, Stars, Explorer's Outpost Campfire/Lanterns & Glowing Aetherium Portal RTGI",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 23.0,
        overlay: ShotOverlay::None,
        target: ShotTarget::NightMoonlightEmissives,
    },
    ShotSpec {
        filename: "17_underwater_reef_snell.png",
        label: "Submerged Turquoise Lagoon: Beer-Lambert Fog, Caustics, ReefFish & Overhead Snell's Window",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 12.2,
        overlay: ShotOverlay::None,
        target: ShotTarget::UnderwaterReefSnell,
    },
    ShotSpec {
        filename: "18_creative_inventory_105.png",
        label: "Creative Block Inventory (105 Blocks: Stained Glass & Portals Readable, Warm Oak Scrollbar & Hotbar)",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 16.75,
        overlay: ShotOverlay::CreativeInventory105,
        target: ShotTarget::OverworldCitadelClear,
    },
    ShotSpec {
        filename: "19_birch_cathedral_sky.png",
        label: "Cathedral Birch Grove: 25-38m White Birch Colonnades, Golden-Olive Crowns, 3-Plane Ferns & Bluebells Against Cobalt Mackerel Sky",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 9.5,
        overlay: ShotOverlay::None,
        target: ShotTarget::BirchCathedralSky,
    },
    ShotSpec {
        filename: "20_gnarled_oak_meadow.png",
        label: "Gnarled Ancient Oak & Pale Elder Birch Meadow: Sweeping Bare Boughs, Backlit Chartreuse Canopies, Ferns & Bluebells",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 10.2,
        overlay: ShotOverlay::None,
        target: ShotTarget::GnarledOakMeadow,
    },
    ShotSpec {
        filename: "21_crater_lake_abbey.png",
        label: "Amphitheater Crater Lake & Grand Lakeside Stone Abbey: Turquoise Crescent Bay, 2 Wooded Islets, White-Sand Beaches, Bell Tower, Pier & Golden Horizon Cumulus",
        dimension: DimensionId::Overworld,
        weather: WEATHER_CLEAR,
        time_of_day: 8.4,
        overlay: ShotOverlay::None,
        target: ShotTarget::CraterLakeAbbey,
    },
];

/// Ejecuta la suite completa v5 de 21 capturas PNG `1280×720` en GPU Vulkan real.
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
        "[CAPTURE SHOTS] Iniciando suite v5 de {} capturas ({}×{}) en {} ({}) | modo={} | LOD={}/{}/{} -> {}",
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
    let crater_lake_anchor = Vec3::new(-80.0, 68.0, 64.0);

    for (idx, shot) in QA_SHOTS.iter().enumerate() {
        let shot_start = Instant::now();
        let sun_dir = sun_direction_from_time_of_day(shot.time_of_day);
        let mut reloaded_world = false;

        mobs.clear_for_dimension_switch();
        particles.clear();
        renderer.set_viewmodel(None);
        renderer.set_break_progress(None);
        renderer.clear_debug_lines();
        renderer.set_underwater_state(0, 0.0);
        renderer.set_gpu_profiling_enabled(shot.overlay == ShotOverlay::F3DiagnosticsProfiler);
        let mut underwater_state: (u8, f32) = (0, 0.0);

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
                spawn_reef_fish_school(&mut mobs, world, pos, y, p, reef_target);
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
            ShotTarget::NightMoonlightEmissives => {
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
                let (pos, y, p, night_focus, portal_center) =
                    frame_night_moonlight_emissives(world);
                particles.spawn_portal_burst(portal_center, DimensionId::Aetherium);
                // Ambient fireflies dancing near the moonlit Outpost campfire patio
                for &(dx, dy, dz, fyaw) in &[
                    (-4.0_f32, 2.2_f32, -6.0_f32, 0.4_f32),
                    (2.5, 2.8, -8.0, 1.8),
                    (-8.0, 3.2, -12.0, 2.6),
                    (-1.5, 3.8, -14.0, 0.9),
                ] {
                    mobs.spawn_mob_in_dimension(
                        MobKind::Firefly,
                        night_focus + Vec3::new(dx, dy, dz),
                        fyaw,
                        DimensionId::Overworld,
                    );
                }
                (pos, y, p, BiomeId::BirchWhisperForest, Some(night_focus))
            }
            ShotTarget::UnderwaterReefSnell => {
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
                let (pos, y, p, eye_depth, reef_anchor) =
                    frame_underwater_reef_snell(world, bx, bz, sun_dir);
                underwater_state = (1, eye_depth);
                spawn_underwater_snell_fish(&mut mobs, world, pos, y);
                (pos, y, p, BiomeId::TurquoiseCoralAtoll, Some(reef_anchor))
            }
            ShotTarget::BirchCathedralSky => {
                if loaded_scene != LoadedScene::OverworldCraterLake {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        crater_lake_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldCraterLake;
                    reloaded_world = true;
                }
                let (pos, y, p, focus) = frame_birch_cathedral_sky(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest, Some(focus))
            }
            ShotTarget::GnarledOakMeadow => {
                if loaded_scene != LoadedScene::OverworldCraterLake {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        crater_lake_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldCraterLake;
                    reloaded_world = true;
                }
                let (pos, y, p, focus) = frame_gnarled_oak_meadow(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest, Some(focus))
            }
            ShotTarget::CraterLakeAbbey => {
                if loaded_scene != LoadedScene::OverworldCraterLake {
                    world.switch_dimension_for_qa(
                        DimensionId::Overworld,
                        crater_lake_anchor,
                        full_r,
                        lod2_r,
                        lod4_r,
                        renderer,
                    );
                    loaded_scene = LoadedScene::OverworldCraterLake;
                    reloaded_world = true;
                }
                let (pos, y, p, focus) = frame_crater_lake_abbey(world, sun_dir);
                // Distant soaring skybirds over the amphitheater lake for panoramic scale
                for &(dx, dy, dz, byaw) in &[
                    (-6.0_f32, 26.0_f32, -8.0_f32, 0.4_f32),
                    (10.0, 31.0, -4.0, 1.1),
                    (22.0, 28.0, 6.0, 0.8),
                    (-14.0, 34.0, 10.0, 1.5),
                ] {
                    mobs.spawn_mob_in_dimension(
                        MobKind::SkyBird,
                        Vec3::new(
                            SPAWN_CRATER_LAKE_POS[0] as f32 + dx,
                            SEA_LEVEL as f32 + dy,
                            SPAWN_CRATER_LAKE_POS[1] as f32 + dz,
                        ),
                        byaw,
                        DimensionId::Overworld,
                    );
                }
                (pos, y, p, BiomeId::BirchWhisperForest, Some(focus))
            }
        };

        camera.mode = CameraMode::FirstPerson;
        camera.position = cam_pos;
        camera.yaw = yaw;
        camera.pitch = pitch;

        renderer.set_dimension(shot.dimension);
        renderer.set_weather(shot.weather);
        renderer.set_underwater_state(underwater_state.0, underwater_state.1);

        // Settle mobs gently on terrain & animate limbs/wings/tentacles deterministically
        let settle_ticks = if matches!(
            shot.target,
            ShotTarget::OverworldMobsOutpost
                | ShotTarget::OverworldWaterCaustics
                | ShotTarget::UnderwaterReefSnell
        ) {
            2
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
            if let Some(hit) = raycast_voxels(cam_pos, look_dir, 8.0, world) {
                live_target_voxel = Some(hit.voxel_id);
                let wp = hit.voxel_pos;
                let n = Vec3::new(
                    hit.face_normal[0] as f32,
                    hit.face_normal[1] as f32,
                    hit.face_normal[2] as f32,
                );
                let outline = LineVertex::block_outline(
                    wp.as_vec3() - Vec3::splat(0.005),
                    wp.as_vec3() + Vec3::ONE + Vec3::splat(0.005),
                    [0.95, 0.99, 1.0, 0.92],
                );
                renderer.set_debug_lines(&outline);
                renderer.set_break_progress(Some(([wp.x as i32, wp.y as i32, wp.z as i32], 0.68)));
                let burst_pos = wp.as_vec3() + Vec3::splat(0.5) + n * 0.62;
                particles.spawn_block_break_burst(burst_pos, hit.voxel_id.visual().albedo_rgb, 26);
            } else {
                let fallback_pos = cam_pos + look_dir * 4.2 + Vec3::new(0.0, -0.8, 0.0);
                let bx = fallback_pos.x.floor() as i64;
                let bz = fallback_pos.z.floor() as i64;
                let by = find_surface_solid_y(world, bx, bz).unwrap_or(SEA_LEVEL + 2);
                let v = world.get_voxel_world(bx, by, bz);
                let chosen = if v.is_air() { VoxelId::STONE_BRICKS } else { v };
                live_target_voxel = Some(chosen);
                renderer.set_break_progress(Some(([bx as i32, by as i32, bz as i32], 0.68)));
                particles.spawn_block_break_burst(
                    Vec3::new(bx as f32 + 0.5, by as f32 + 1.15, bz as f32 + 0.5),
                    chosen.visual().albedo_rgb,
                    26,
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
                ShotOverlay::CreativeInventory105 => {
                    hud.inventory_open = true;
                    hud.pause_open = false;
                    hud.inventory_category.clear();
                    hud.search_query.clear();
                    hud.sort = InventorySort::Category;
                    hud.hotbar = [
                        VoxelId::OAK_PLANKS,
                        VoxelId::STAINED_GLASS_CYAN,
                        VoxelId::STAINED_GLASS_AMBER,
                        VoxelId::STAINED_GLASS_VIOLET,
                        VoxelId::PORTAL_AETHER_FRAME,
                        VoxelId::PORTAL_AETHER_CORE,
                        VoxelId::PORTAL_UMBRA_FRAME,
                        VoxelId::LANTERN_WARM,
                        VoxelId::CAMPFIRE,
                    ];
                    hud.selected_slot = 1;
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
            let base_raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(sw as f32, sh as f32),
                )),
                ..Default::default()
            };

            // Warm up egui layout & icons on frame 1 (and scroll Creative Inventory to Glass + Metal + Portal rows!)
            let first_output = egui_ctx.run(base_raw_input.clone(), |ctx| {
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

            if shot.overlay == ShotOverlay::CreativeInventory105 {
                let center = egui::pos2(sw as f32 * 0.5, sh as f32 * 0.50);
                // Scroll smoothly across 3 frames so Glass (Stained Glass Amber/Cyan/Violet), Metal,
                // and Portal (Portal Aether/Umbra Core/Frame) sit dead-center in the 105-block grid!
                for _ in 0..3 {
                    let mut scroll_input = base_raw_input.clone();
                    scroll_input.events.push(egui::Event::PointerMoved(center));
                    scroll_input.events.push(egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta: egui::vec2(0.0, -340.0),
                        modifiers: egui::Modifiers::default(),
                    });
                    let scroll_output = egui_ctx.run(scroll_input, |ctx| {
                        let _ = draw_game_ui(ctx, &mut hud, &mut ui_settings, &telemetry);
                    });
                    let scroll_jobs = egui_ctx.tessellate(scroll_output.shapes, 1.0);
                    let scroll_payload = EguiRenderPayload {
                        paint_jobs: &scroll_jobs,
                        textures_delta: &scroll_output.textures_delta,
                        screen_descriptor: ScreenDescriptor {
                            size_in_pixels: [sw, sh],
                            pixels_per_point: 1.0,
                        },
                    };
                    let _ = renderer.render_frame(
                        &camera,
                        sun_dir,
                        time_sec,
                        fog_range,
                        Some(scroll_payload),
                    );
                }
            }

            let full_output = egui_ctx.run(base_raw_input, |ctx| {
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

/// Shot 02: Explorer's Outpost (`[-18, 26]`) framed cleanly from a SE meadow vantage (`~17-20m` from
/// center, `~10-12m` from the sunlit front-east patio) so the ENTIRE pitched timber roof & signal
/// lantern fit inside frame with sky margin, the sunlit outdoor `CAMPFIRE` / `WOOD_CRATE` / `BOOKSHELF`
/// patio and clear `GLASS` windows shine cleanly, and 3 `MeadowSheep` + 2 `ForestStag` stand on clear
/// grass facing 3/4 toward the camera!
fn frame_explorers_outpost_with_mobs(world: &WorldSession) -> (Vec3, f32, f32, Vec3) {
    let cx = SPAWN_OUTPOST_POS[0];
    let cz = SPAWN_OUTPOST_POS[1];
    let ground = world.generator.surface_height(cx, cz).max(SEA_LEVEL + 2) as f32;
    let outpost_aim = Vec3::new(cx as f32 + 1.8, ground + 6.5, cz as f32 + 2.0);
    let roof_apex = Vec3::new(cx as f32 + 0.5, ground + 16.0, cz as f32 + 0.5);
    let roof_clearance_pt = Vec3::new(cx as f32 + 0.5, ground + 16.8, cz as f32 + 0.5);
    let campfire_pt = Vec3::new(cx as f32 + 5.5, ground + 2.2, cz as f32 + 6.5);
    let doorway_pt = Vec3::new(cx as f32 + 0.5, ground + 2.5, cz as f32 + 5.2);

    let mut best_cam = nudge_into_clear_air(
        world,
        Vec3::new(cx as f32 + 8.5, ground + 5.2, cz as f32 + 12.5),
    );
    let mut best_score = f32::NEG_INFINITY;

    let half_vfov = 35.0_f32.to_radians();

    // Scan full sunlit South / SE cleared meadow arc (`ang 0.05..2.15 rad`, `radius 13.0..17.0m`)
    // keeping strictly on the flat meadow side so the ENTIRE pitched roof + crowning signal lantern
    // fit comfortably inside frame with >= 6° blue sky above, alongside the campfire patio & grazing mobs!
    for angle_step in 0..28 {
        let ang = 0.05 + (angle_step as f32) * (2.10 / 27.0);
        for &radius in &[13.0_f32, 14.2, 15.4, 16.6] {
            let ox = 2.0 + ang.cos() * radius;
            let oz = ang.sin() * radius;
            let wx = cx + ox.round() as i64;
            let wz = cz + oz.round() as i64;
            let local_g = find_surface_solid_y(world, wx, wz).unwrap_or(ground as i64) as f32;
            if (local_g - ground).abs() > 5.0 {
                continue;
            }
            for &target_h in &[3.6_f32, 4.6, 5.6] {
                let raw_y = (ground + target_h).max(local_g + 2.4).clamp(ground + 3.4, ground + 6.2);
                let cand = Vec3::new(cx as f32 + ox, raw_y, cz as f32 + oz);
                let dir = (outpost_aim - cand).normalize_or_zero();
                let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                let right = dir.cross(Vec3::Y).normalize_or_zero();
                let up = right.cross(dir).normalize_or_zero();

                // Verify camera capsule (`[-1..=1]`) is 100% open air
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

                // Reject vantage points separated from the Outpost by the deep eastern creek (`fg_y < ground - 3.5`)
                let fx = (cand.x + fwd_xz.x * 6.5).round() as i64;
                let fz = (cand.z + fwd_xz.z * 6.5).round() as i64;
                let fg_y = find_surface_solid_y(world, fx, fz).unwrap_or(ground as i64) as f32;
                if fg_y < ground - 3.5 {
                    continue;
                }

                // Mathematically guarantee open blue sky ABOVE the roof apex + crowning lantern!
                let (_, aim_pitch) = look_angles(cand, outpost_aim);
                let clamped_aim_pitch = aim_pitch.clamp(0.03, 0.24);
                let (_, apex_pitch) = look_angles(cand, roof_apex);
                let roof_headroom = (clamped_aim_pitch + half_vfov) - apex_pitch;
                if roof_headroom < 0.08 {
                    continue;
                }

                // Strictly verify central forward ray/cone (`t = 0.5..8.0m`) has ZERO blocking trees/hills!
                let mut center_hits = 0i32;
                let mut periph_hits = 0i32;
                for step_half in 1..=16 {
                    let t = step_half as f32 * 0.5;
                    for &(rx, ry, is_center) in &[
                        (0.0_f32, 0.0_f32, true),
                        (-0.26, 0.0, true),
                        (0.26, 0.0, true),
                        (0.0, 0.26, true),
                        (-0.65, 0.0, false),
                        (0.65, 0.0, false),
                        (-0.48, 0.34, false),
                        (0.48, 0.34, false),
                    ] {
                        let p = cand + dir * t + right * (rx * t) + up * (ry * t);
                        if p.y <= ground + 1.2 {
                            continue;
                        }
                        let px = p.x.floor() as i64;
                        let py = p.y.floor() as i64;
                        let pz = p.z.floor() as i64;
                        let in_cabin = (px - cx).abs() <= 5 && (pz - cz).abs() <= 5;
                        let in_outpost_zone = (px - cx).abs() <= 9 && (pz - cz).abs() <= 9;
                        if !in_cabin && world.get_voxel_world(px, py, pz).is_opaque() {
                            if is_center && (!in_outpost_zone || rx == 0.0) {
                                center_hits += 1;
                            } else if !in_outpost_zone {
                                periph_hits += 1;
                            }
                        }
                    }
                }
                if center_hits > 0 {
                    continue;
                }

                let campfire_clear = segment_is_clear_of_opaque(world, cand, campfire_pt, 0.85);
                let doorway_clear = segment_is_clear_of_opaque(world, cand, doorway_pt, 0.85);
                let apex_clear = segment_is_clear_of_opaque(world, cand, roof_clearance_pt, 0.92);

                let dist = (outpost_aim - cand).length();
                let se_bonus = if ox > 7.5 && oz > 9.0 {
                    52.0
                } else if ox > 4.0 && oz > 8.5 {
                    32.0
                } else {
                    0.0
                };
                let campfire_bonus = if campfire_clear { 42.0 } else { -24.0 };
                let doorway_bonus = if doorway_clear { 26.0 } else { -10.0 };
                let apex_bonus = if apex_clear { 26.0 } else { -30.0 };
                let dist_bonus = (22.0 - (dist - 17.5).abs() * 1.5).max(0.0);
                let headroom_bonus = (roof_headroom * 65.0).min(24.0);
                let eye_bonus = (4.0 - (cand.y - (ground + 4.6)).abs()).max(0.0) * 3.0;
                let score = se_bonus
                    + campfire_bonus
                    + doorway_bonus
                    + apex_bonus
                    + dist_bonus
                    + headroom_bonus
                    + eye_bonus
                    - (periph_hits as f32) * 8.0;
                if score > best_score {
                    best_score = score;
                    best_cam = cand;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, outpost_aim);
    let clamped_pitch = pitch.clamp(0.03, 0.24);
    let fwd = Vec3::new(yaw.cos(), 0.0, yaw.sin()).normalize_or_zero();
    let flock_center = best_cam + fwd * 9.8;
    (best_cam, yaw, clamped_pitch, flock_center)
}

fn spawn_outpost_showcase_mobs(
    mobs: &mut MobWorld,
    world: &WorldSession,
    flock_center: Vec3,
    cam_pos: Vec3,
) {
    let cx = SPAWN_OUTPOST_POS[0];
    let cz = SPAWN_OUTPOST_POS[1];
    let ground = world.generator.surface_height(cx, cz).max(SEA_LEVEL + 2) as f32;
    let to_flock = Vec3::new(flock_center.x - cam_pos.x, 0.0, flock_center.z - cam_pos.z);
    let fwd = to_flock.normalize_or_zero();
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);

    // 3 MeadowSheep + 2 ForestStags on the sunlit front terrace/patio (`9.8..11.2m` ahead so ALL 5
    // stand FULL-BODY above the bottom border of the camera frustum while staying strictly at ground
    // level, NEVER on the cabin roof, and facing 3/4 TOWARD the camera!)
    let placements = [
        (MobKind::MeadowSheep, 9.8_f32, -1.5_f32, 0.58_f32),
        (MobKind::MeadowSheep, 10.4, 0.7, -0.54),
        (MobKind::MeadowSheep, 10.2, 2.5, -0.66),
        (MobKind::ForestStag, 10.2, -3.2, 0.55),
        (MobKind::ForestStag, 10.9, 3.6, -0.58),
    ];

    let mut used_spots: Vec<(i64, i64)> = Vec::new();
    for (kind, forward_dist, side_off, face_turn_rad) in placements {
        let ideal = cam_pos + fwd * forward_dist + right * side_off;
        let base_x = ideal.x.round() as i64;
        let base_z = ideal.z.round() as i64;

        let mut chosen_spot: Option<(i64, i64, i64, f32)> = None;
        for rz in -3i64..=3 {
            for rx in -3i64..=3 {
                let wx = base_x + rx;
                let wz = base_z + rz;
                // Keep strictly outside cabin footprint (`-5..=5, -5..=5`), porch lanterns, and campfire hearth
                let rel_cx = wx - cx;
                let rel_cz = wz - cz;
                if (-5..=5).contains(&rel_cx) && (-5..=5).contains(&rel_cz) {
                    continue;
                }
                if (wx - (cx + 5)).abs() <= 1 && (wz - (cz + 6)).abs() <= 1 {
                    continue;
                }
                if used_spots
                    .iter()
                    .any(|&(ux, uz)| (ux - wx).abs() <= 1 && (uz - wz).abs() <= 1)
                {
                    continue;
                }
                let to_mob_vec = Vec3::new(
                    wx as f32 + 0.5 - cam_pos.x,
                    0.0,
                    wz as f32 + 0.5 - cam_pos.z,
                );
                let horiz_dist = to_mob_vec.length();
                if !(8.6..=13.3).contains(&horiz_dist) {
                    continue;
                }
                let to_mob_xz = to_mob_vec / horiz_dist;
                if to_mob_xz.dot(fwd) < 0.78 {
                    continue;
                }

                // Scan strictly at meadow/patio ground height (`ground - 3 ..= ground + 2`), NEVER the cabin roof!
                let g_min = (ground as i64 - 3).max(SEA_LEVEL);
                let g_max = ground as i64 + 2;
                let mut found_y = None;
                for dy_scan in (g_min..=g_max).rev() {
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
                        found_y = Some((dy_scan, g, a1));
                        break;
                    }
                }
                let Some((gy, g, a1)) = found_y else {
                    continue;
                };

                // Strongly prefer clear open grass/stone with ZERO tall grass/flowers at feet OR in front!
                let mut sc = 36.0
                    - ((rx * rx + rz * rz) as f32) * 2.2
                    - (gy as f32 - ground).abs() * 6.0;
                if a1 == VoxelId::AIR {
                    sc += 48.0;
                } else if a1.is_cross_flora() {
                    sc -= 60.0;
                }
                if matches!(
                    g,
                    VoxelId::GRASS | VoxelId::GRASS_AUTUMN | VoxelId::COBBLESTONE | VoxelId::STONE_BRICKS
                ) {
                    sc += 10.0;
                }
                for step in 1..=3 {
                    let fx = (wx as f32 - fwd.x * step as f32).round() as i64;
                    let fz = (wz as f32 - fwd.z * step as f32).round() as i64;
                    let fv = world.get_voxel_world(fx, gy + 1, fz);
                    if fv == VoxelId::AIR {
                        sc += 14.0;
                    } else if fv.is_cross_flora() {
                        sc -= 22.0;
                    }
                }
                if chosen_spot.is_none_or(|(_, _, _, best)| sc > best) {
                    chosen_spot = Some((wx, gy, wz, sc));
                }
            }
        }

        let (wx, gy, wz) = if let Some((x, y, z, _)) = chosen_spot {
            (x, y, z)
        } else {
            // Safe lawn fallback directly on front-south apron (guaranteed at ground level, NEVER on cabin roof!)
            let fx = cx + (side_off.round() as i64).clamp(-4, 7);
            let fz = cz + 7;
            let gy = world.generator.surface_height(fx, fz).clamp(ground as i64 - 2, ground as i64 + 1);
            (fx, gy, fz)
        };
        used_spots.push((wx, wz));
        let pos = Vec3::new(wx as f32 + 0.5, gy as f32 + 1.02, wz as f32 + 0.5);
        let to_cam_yaw = (cam_pos.z - pos.z).atan2(cam_pos.x - pos.x);
        mobs.spawn_mob_in_dimension(kind, pos, to_cam_yaw + face_turn_rad, DimensionId::Overworld);
    }
    mobs.spawn_mob_in_dimension(
        MobKind::SkyBird,
        flock_center + Vec3::new(-4.0, 20.0, -10.0),
        0.6,
        DimensionId::Overworld,
    );
}

/// Shot 16: Midnight (`time_of_day = 23.0`) looking across the Explorer's Outpost campfire/lanterns
/// (left-center) AND the glowing Aetherium Portal Shrine (right-center) under silver-blue moonlight & stars!
fn frame_night_moonlight_emissives(world: &WorldSession) -> (Vec3, f32, f32, Vec3, Vec3) {
    let ox_base = SPAWN_OUTPOST_POS[0];
    let oz_base = SPAWN_OUTPOST_POS[1];
    let px_base = SPAWN_AETHER_PORTAL_POS[0];
    let pz_base = SPAWN_AETHER_PORTAL_POS[1];

    let g_out = world.generator.surface_height(ox_base, oz_base).max(SEA_LEVEL + 2) as f32;
    let g_port = world.generator.surface_height(px_base, pz_base).max(SEA_LEVEL + 3) as f32;

    let campfire_pt = Vec3::new(ox_base as f32 + 5.5, g_out + 1.8, oz_base as f32 + 6.5);
    let outpost_tower = Vec3::new(ox_base as f32 + 0.5, g_out + 9.0, oz_base as f32 + 0.5);
    let portal_center = Vec3::new(px_base as f32 + 0.5, g_port + 5.8, pz_base as f32 + 0.5);

    let mut best_cam = nudge_into_clear_air(
        world,
        Vec3::new(ox_base as f32 + 19.0, g_out + 12.0, oz_base as f32 + 17.0),
    );
    let mut best_aim = campfire_pt.lerp(portal_center, 0.34) + Vec3::new(0.0, 4.5, 0.0);
    let mut best_score = f32::NEG_INFINITY;

    for dx in (10..=28).step_by(3) {
        for dz in (10..=28).step_by(3) {
            let wx = ox_base + dx;
            let wz = oz_base + dz;
            let local_g = find_surface_solid_y(world, wx, wz).unwrap_or(g_out as i64) as f32;
            for &elev in &[6.0_f32, 9.5, 13.0] {
                let raw_y = (local_g + elev).max(g_out + 6.0).clamp(g_out + 5.0, g_out + 20.0);
                let cand = nudge_into_clear_air(world, Vec3::new(wx as f32 + 0.5, raw_y, wz as f32 + 0.5));

                let yaw_out = (outpost_tower.z - cand.z).atan2(outpost_tower.x - cand.x);
                let yaw_port = (portal_center.z - cand.z).atan2(portal_center.x - cand.x);
                let sep = angle_diff_rad(yaw_out, yaw_port).abs();
                // Keep both landmarks cleanly separated inside horizontal FOV (~14°..42°)
                if !(0.22..=0.72).contains(&sep) {
                    continue;
                }

                let aim = outpost_tower.lerp(portal_center, 0.35) + Vec3::new(0.0, 2.5, 0.0);
                let dir = (aim - cand).normalize_or_zero();
                if count_frustum_edge_hits(world, cand, dir, 12) > 0 {
                    continue;
                }
                if !segment_is_clear_of_opaque(world, cand, campfire_pt, 0.90) {
                    continue;
                }
                if !segment_is_clear_of_opaque(world, cand, outpost_tower, 0.90) {
                    continue;
                }
                let portal_clear = segment_is_clear_of_opaque(world, cand, portal_center, 0.92);

                let dist_out = (outpost_tower - cand).length();
                let dist_score = (24.0 - (dist_out - 24.0).abs()).max(0.0);
                let sep_score = (26.0 - (sep - 0.38).abs() * 60.0).max(0.0);
                let portal_score = if portal_clear { 55.0 } else { -40.0 };
                let score = dist_score + sep_score + portal_score;
                if score > best_score {
                    best_score = score;
                    best_cam = cand;
                    best_aim = aim;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_aim);
    let clamped_pitch = pitch.clamp(-0.08, 0.14);
    let night_focus = Vec3::new(
        (ox_base + px_base) as f32 * 0.5,
        g_out.max(g_port) + 8.0,
        (oz_base + pz_base) as f32 * 0.5,
    );
    (best_cam, yaw, clamped_pitch, night_focus, portal_center)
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

/// Shot 06: AlpineSnowPeaks panoramic snowy pine valley & broad snow-capped peaks with open winter sky
/// across the upper frame (strictly rejecting close sheer cliff walls that block sky/horizon!).
fn frame_alpine_snow_peaks(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32) {
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = Vec3::new(center_x as f32 + 0.5, 195.0, center_z as f32 + 0.5);
    let mut best_yaw = 0.0_f32;
    let mut best_pitch = -0.16_f32;
    let mut best_score = f32::NEG_INFINITY;

    // Directly score elevated alpine ridge overlooks (`cam_y = 185..268`) looking out over broad
    // snowy pine valleys & snow-capped mountain silhouettes under wide open winter sky!
    for dz in (-132..=132).step_by(24) {
        for dx in (-132..=132).step_by(24) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            let Some(local_g) = find_surface_solid_y(world, wx, wz) else {
                continue;
            };
            for &elev in &[44.0_f32, 68.0, 96.0] {
                let cam_y = (local_g as f32 + elev).clamp(180.0, 268.0);
                let cand = nudge_into_clear_air(
                    world,
                    Vec3::new(wx as f32 + 0.5, cam_y, wz as f32 + 0.5),
                );
                for dir_idx in 0..12 {
                    let yaw = (dir_idx as f32) * (std::f32::consts::TAU / 12.0);
                    let pitch = -0.18_f32;
                    let fwd_xz = Vec3::new(yaw.cos(), 0.0, yaw.sin());
                    let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);
                    let dir = Vec3::new(fwd_xz.x * pitch.cos(), pitch.sin(), fwd_xz.z * pitch.cos())
                        .normalize();

                    if count_frustum_edge_hits(world, cand, dir, 22) > 0 {
                        continue;
                    }

                    // 1. STRICT SKY HORIZON CHECK: upper third of frame (`+0.06 rad` above horizontal)
                    //    must remain wide-open winter sky across left, center, and right (ZERO close cliff walls!)
                    let mut sky_blocked = 0i32;
                    for &d in &[20.0_f32, 38.0, 60.0, 86.0, 114.0] {
                        for &sf in &[-0.50_f32, -0.25, 0.0, 0.25, 0.50] {
                            let sx = (cand.x + fwd_xz.x * d + right_xz.x * (sf * d)).round() as i64;
                            let sz = (cand.z + fwd_xz.z * d + right_xz.z * (sf * d)).round() as i64;
                            let sy = find_surface_solid_y(world, sx, sz)
                                .unwrap_or_else(|| world.generator.surface_height(sx, sz))
                                as f32;
                            if sy > cand.y + d * 0.06 {
                                sky_blocked += 1;
                            }
                        }
                    }
                    if sky_blocked > 1 {
                        continue;
                    }

                    // 2. Score snowy pine valley in foreground/midground + snow-capped peaks across horizon
                    let mut left_snow = 0.0_f32;
                    let mut right_snow = 0.0_f32;
                    let mut pine_hits = 0.0_f32;
                    let mut peaks_silhouette = 0.0_f32;
                    let mut rock_wall_pen = 0.0_f32;

                    for &d in &[24.0_f32, 42.0, 64.0, 90.0, 120.0] {
                        for &sf in &[-0.48_f32, -0.24, 0.0, 0.24, 0.48] {
                            let sx = (cand.x + fwd_xz.x * d + right_xz.x * (sf * d)).round() as i64;
                            let sz = (cand.z + fwd_xz.z * d + right_xz.z * (sf * d)).round() as i64;
                            let Some(sy) = find_surface_solid_y(world, sx, sz) else {
                                continue;
                            };
                            let sy_f = sy as f32;
                            let v = world.get_voxel_world(sx, sy, sz);

                            // Reject close dark vertical walls looming near camera height
                            if d <= 52.0 && sy_f >= cand.y - 8.0 {
                                rock_wall_pen += 42.0;
                            }

                            if matches!(
                                v,
                                VoxelId::SNOW
                                    | VoxelId::SNOW_CAP
                                    | VoxelId::PACKED_ICE
                                    | VoxelId::GLACIER_ICE
                            ) {
                                if sf < 0.0 {
                                    left_snow += 5.5;
                                } else if sf > 0.0 {
                                    right_snow += 5.5;
                                } else {
                                    left_snow += 3.0;
                                    right_snow += 3.0;
                                }
                                // Distant snow-capped peaks rising near horizon level (`cand.y - 30 .. cand.y + 10`)!
                                if d >= 64.0 && sy_f >= cand.y - 34.0 && sy_f <= cand.y + 12.0 {
                                    peaks_silhouette += 5.0;
                                }
                            } else if matches!(v, VoxelId::STONE | VoxelId::SLATE | VoxelId::BASALT)
                                && d <= 75.0
                            {
                                rock_wall_pen += 12.0;
                            }

                            // Snowy pine trees in foreground/midground valley below camera!
                            if d <= 80.0
                                && sy_f < cand.y - 10.0
                                && (1..=8).any(|h| {
                                    world.get_voxel_world(sx, sy + h, sz) == VoxelId::LEAVES_PINE
                                })
                            {
                                pine_hits += 6.0;
                            }
                        }
                    }

                    let balanced_snow = left_snow.min(right_snow) * 2.4 + (left_snow + right_snow) * 0.4;
                    let sky_bonus = (25 - sky_blocked) as f32 * 2.2;
                    let light = (1.0 - (fwd_xz.dot(sun_xz) - 0.15).abs()).max(0.0) * 16.0;
                    let score = balanced_snow
                        + pine_hits.min(44.0)
                        + peaks_silhouette.min(44.0)
                        + sky_bonus
                        + light
                        - rock_wall_pen;
                    if score > best_score {
                        best_score = score;
                        best_cam = cand;
                        best_yaw = yaw;
                        best_pitch = pitch;
                    }
                }
            }
        }
    }

    (best_cam, best_yaw, best_pitch)
}

/// Shot 08: Sunlit open turquoise coral/sand lagoon with sky horizon visible at top, crisp horizontal
/// seabed Voronoi caustics (no wall smearing), and 7 vibrant enlarged `ReefFish` in the clear foreground!
fn frame_water_caustics_with_fish(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32, Vec3) {
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    // Guaranteed open-water fallback anchored directly over our verified turquoise lagoon pool!
    let (uw_pos, uw_yaw, _, _, _) = frame_underwater_reef_snell(world, center_x, center_z, sun_dir);
    let mut best_cam = Vec3::new(uw_pos.x, SEA_LEVEL as f32 + 3.0, uw_pos.z);
    let mut best_yaw = uw_yaw;
    let mut best_target = Vec3::new(
        best_cam.x + best_yaw.cos() * 5.5,
        SEA_LEVEL as f32 - 1.5,
        best_cam.z + best_yaw.sin() * 5.5,
    );
    let mut best_score = f32::NEG_INFINITY;

    // Directly place camera STRICTLY OVER OPEN WATER (`±3m` clear water around camera, ZERO sand/rock within 4m!)
    // looking out across wide shallow sunlit coral-sand lagoon toward an open blue sky horizon!
    for dz in (-120..=120).step_by(6) {
        for dx in (-120..=120).step_by(6) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            let Some((depth_here, _)) = probe_clear_lagoon_column(world, wx, wz) else {
                continue;
            };
            if depth_here < 2 {
                continue;
            }

            // HARD GUARD: every column within ±3m of camera MUST be open WATER with zero blocks above SEA_LEVEL!
            let mut cam_area_open = true;
            'cam_water: for oz in (-3..=3).step_by(2) {
                for ox in (-3..=3).step_by(2) {
                    if world.get_voxel_world(wx + ox, SEA_LEVEL, wz + oz) != VoxelId::WATER {
                        cam_area_open = false;
                        break 'cam_water;
                    }
                    for dy in 1..=6 {
                        if world.get_voxel_world(wx + ox, SEA_LEVEL + dy, wz + oz).is_opaque() {
                            cam_area_open = false;
                            break 'cam_water;
                        }
                    }
                }
            }
            if !cam_area_open {
                continue;
            }

            let cand = Vec3::new(wx as f32 + 0.5, SEA_LEVEL as f32 + 3.0, wz as f32 + 0.5);
            for dir_idx in 0..12 {
                let yaw = (dir_idx as f32) * (std::f32::consts::TAU / 12.0);
                let fwd_xz = Vec3::new(yaw.cos(), 0.0, yaw.sin());
                let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);
                let pitch = -0.28_f32;
                let dir = Vec3::new(fwd_xz.x * pitch.cos(), pitch.sin(), fwd_xz.z * pitch.cos())
                    .normalize();

                if count_frustum_edge_hits(world, cand, dir, 12) > 0 {
                    continue;
                }

                // Foreground (`2.5..12m` ahead) MUST stay open clear turquoise water along center ray (no sand wall!)
                let mut fg_score = 0.0_f32;
                let mut fg_blocked = false;
                for &d in &[3.0_f32, 5.0, 7.0, 9.5, 12.0] {
                    for &s in &[-2.5_f32, 0.0, 2.5] {
                        let sx = (cand.x + fwd_xz.x * d + right_xz.x * s).round() as i64;
                        let sz = (cand.z + fwd_xz.z * d + right_xz.z * s).round() as i64;
                        if let Some((d_col, has_sand)) = probe_clear_lagoon_column(world, sx, sz) {
                            fg_score += if has_sand { 7.5 } else { 3.5 };
                            if (2..=6).contains(&d_col) {
                                fg_score += 3.5;
                            }
                        } else if d <= 8.5 && s.abs() < 1.5 {
                            fg_blocked = true;
                            break;
                        } else {
                            fg_score -= 12.0;
                        }
                    }
                    if fg_blocked {
                        break;
                    }
                }
                if fg_blocked {
                    continue;
                }

                // Mid/Far horizon (`18..92m`): open turquoise sea & low sandy islands (NEVER tall cliffs blocking sky!)
                let mut horizon_score = 0.0_f32;
                for &d in &[18.0_f32, 32.0, 50.0, 72.0, 92.0] {
                    for &sf in &[-0.38_f32, 0.0, 0.38] {
                        let sx = (cand.x + fwd_xz.x * d + right_xz.x * (sf * d)).round() as i64;
                        let sz = (cand.z + fwd_xz.z * d + right_xz.z * (sf * d)).round() as i64;
                        let v = world.get_voxel_world(sx, SEA_LEVEL, sz);
                        if v == VoxelId::SWAMP_WATER
                            || world.generator.sample_biome(sx, sz) == BiomeId::SunkenCypressSwamp
                        {
                            horizon_score -= 60.0;
                        } else if v == VoxelId::WATER {
                            horizon_score += 5.5;
                        } else if let Some(top_y) = find_surface_solid_y(world, sx, sz) {
                            let above = (top_y - SEA_LEVEL) as f32;
                            if above > 4.0 {
                                horizon_score -= above * (if d <= 42.0 { 6.5 } else { 2.5 });
                            } else {
                                horizon_score += 2.0;
                            }
                        }
                    }
                }

                let light = (1.0 - (fwd_xz.dot(sun_xz) - 0.25).abs()).max(0.0) * 16.0;
                let sc = fg_score + horizon_score + light;
                if sc > best_score {
                    best_score = sc;
                    best_cam = cand;
                    best_yaw = yaw;
                    best_target = Vec3::new(
                        cand.x + fwd_xz.x * 5.5,
                        SEA_LEVEL as f32 - 1.5,
                        cand.z + fwd_xz.z * 5.5,
                    );
                }
            }
        }
    }

    (best_cam, best_yaw, -0.28_f32, best_target)
}

fn spawn_reef_fish_school(
    mobs: &mut MobWorld,
    world: &WorldSession,
    cam_pos: Vec3,
    cam_yaw: f32,
    _cam_pitch: f32,
    reef_center: Vec3,
) {
    let fwd = Vec3::new(cam_yaw.cos(), 0.0, cam_yaw.sin()).normalize_or_zero();
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);

    // 7 vibrant enlarged ReefFish swimming unmistakably right in the clear foreground water column (`2.8..6.4m`)!
    let school = [
        (3.1_f32, -1.0_f32, -0.95_f32, 1.15_f32),
        (3.6, 0.85, -1.25, -1.20),
        (4.2, -0.15, -1.05, 1.35),
        (4.8, -1.65, -1.45, 0.95),
        (5.1, 1.45, -1.15, -1.05),
        (5.7, 0.35, -1.60, 1.25),
        (6.3, -0.85, -1.35, -1.30),
    ];

    for (fwd_dist, side_off, water_dy, rel_yaw) in school {
        let ideal = Vec3::new(
            cam_pos.x + fwd.x * fwd_dist + right.x * side_off,
            (SEA_LEVEL as f32 + water_dy).min(SEA_LEVEL as f32 - 0.75),
            cam_pos.z + fwd.z * fwd_dist + right.z * side_off,
        );
        let pos = find_nearby_water_spot(world, ideal).unwrap_or_else(|| {
            Vec3::new(
                reef_center.x + side_off * 0.5,
                (SEA_LEVEL as f32 - 1.2).max(reef_center.y),
                reef_center.z,
            )
        });
        mobs.spawn_mob_in_dimension(
            MobKind::ReefFish,
            pos,
            cam_yaw + rel_yaw,
            DimensionId::Overworld,
        );
    }
}

/// Shot 17: Camera submerged `~2.5m` beneath a sunlit turquoise lagoon looking diagonally upward
/// (`pitch ≈ +0.34..+0.40`) showcasing underwater Beer-Lambert teal fog, seabed caustics, `ReefFish`,
/// and the bright circular **Snell's Window** sky portal overhead!
fn frame_underwater_reef_snell(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32, f32, Vec3) {
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = Vec3::new(center_x as f32 + 0.5, SEA_LEVEL as f32 - 2.4, center_z as f32 + 0.5);
    let mut best_yaw = sun_xz.z.atan2(sun_xz.x);
    let mut best_depth = 2.5_f32;
    let mut best_score = f32::NEG_INFINITY;

    for dz in (-120..=120).step_by(6) {
        for dx in (-120..=120).step_by(6) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            let Some((depth, has_sand_or_coral)) = probe_clear_lagoon_column(world, wx, wz) else {
                continue;
            };
            // Need enough water depth (`4..=8m`) to submerge ~2.5m cleanly above bright sandy seabed
            if !(4..=8).contains(&depth) {
                continue;
            }
            // Verify clear open sky directly overhead so Snell's Window glows cleanly!
            if (1..=14).any(|h| world.get_voxel_world(wx, SEA_LEVEL + h, wz).is_opaque()) {
                continue;
            }
            let eye_depth = ((depth as f32 * 0.54).clamp(2.2, 2.9)).min(depth as f32 - 1.3);
            let cam_y = SEA_LEVEL as f32 + 0.9 - eye_depth;
            let cand = Vec3::new(wx as f32 + 0.5, cam_y, wz as f32 + 0.5);
            if world.get_voxel_world(wx, cam_y.floor() as i64, wz) != VoxelId::WATER {
                continue;
            }

            // Verify surrounding 3×3 water clearance & zero swamp nearby
            let mut open_pool = 0.0_f32;
            let mut swamp_pen = 0.0_f32;
            for oz in (-16..=16).step_by(4) {
                for ox in (-16..=16).step_by(4) {
                    let v = world.get_voxel_world(wx + ox, SEA_LEVEL, wz + oz);
                    if v == VoxelId::WATER {
                        open_pool += 1.2;
                    } else if v == VoxelId::SWAMP_WATER {
                        swamp_pen += 40.0;
                    }
                }
            }
            if swamp_pen > 0.0 || open_pool < 42.0 {
                continue;
            }

            for dir_idx in 0..8 {
                let yaw = (dir_idx as f32) * (std::f32::consts::TAU / 8.0);
                let fwd_xz = Vec3::new(yaw.cos(), 0.0, yaw.sin());
                let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);

                // Ensure forward swim corridor (`2..10m`) stays strictly open water (no sand cliff in face!)
                let mut corridor_clear = true;
                let mut seabed_vis = 0.0_f32;
                let mut sky_overhead_clear = 0.0_f32;
                for &d in &[2.5_f32, 4.5, 7.0, 10.0] {
                    for &s in &[-2.0_f32, 0.0, 2.0] {
                        let sx = (cand.x + fwd_xz.x * d + right_xz.x * s).round() as i64;
                        let sz = (cand.z + fwd_xz.z * d + right_xz.z * s).round() as i64;
                        let v_eye = world.get_voxel_world(sx, cam_y.floor() as i64, sz);
                        if d <= 7.0 && s.abs() <= 1.0 && v_eye != VoxelId::WATER {
                            corridor_clear = false;
                            break;
                        }
                        if let Some((d_col, sand)) = probe_clear_lagoon_column(world, sx, sz)
                            && d_col >= 3
                        {
                            seabed_vis += if sand { 3.5 } else { 1.5 };
                        }
                        if !world.get_voxel_world(sx, SEA_LEVEL + 4, sz).is_opaque() {
                            sky_overhead_clear += 1.0;
                        }
                    }
                    if !corridor_clear {
                        break;
                    }
                }
                if !corridor_clear {
                    continue;
                }

                let sun_bonus = (fwd_xz.dot(sun_xz) * 0.5 + 0.5) * 16.0;
                let sc = open_pool
                    + seabed_vis
                    + sky_overhead_clear
                    + sun_bonus
                    + if has_sand_or_coral { 22.0 } else { 0.0 }
                    - (depth as f32 - 5.2).abs() * 3.0;
                if sc > best_score {
                    best_score = sc;
                    best_cam = cand;
                    best_yaw = yaw;
                    best_depth = eye_depth;
                }
            }
        }
    }

    let pitch = 0.36_f32; // Looking diagonally upward (~20.6°) -> Snell's Window fills top-center while seabed & fish fill lower frame!
    let anchor = Vec3::new(best_cam.x, SEA_LEVEL as f32, best_cam.z);
    (best_cam, best_yaw, pitch, best_depth, anchor)
}

fn spawn_underwater_snell_fish(
    mobs: &mut MobWorld,
    world: &WorldSession,
    cam_pos: Vec3,
    cam_yaw: f32,
) {
    let fwd = Vec3::new(cam_yaw.cos(), 0.0, cam_yaw.sin()).normalize_or_zero();
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);
    // 7 vibrant ReefFish swimming across the mid-water column (`3.2..7.2m` ahead), framed against Snell's Window & sandy seabed!
    let offsets = [
        (3.4_f32, -1.2_f32, 0.35_f32, 1.25_f32),
        (4.1, 1.05, 0.55, -1.15),
        (4.7, -0.25, 0.85, 1.40),
        (5.4, -1.85, 0.10, 1.05),
        (5.8, 1.65, 0.95, -1.30),
        (6.4, 0.45, 0.20, 1.20),
        (7.1, -0.95, 1.15, -1.10),
    ];
    for (d, s, dy, rel_yaw) in offsets {
        let ideal = Vec3::new(
            cam_pos.x + fwd.x * d + right.x * s,
            (cam_pos.y + dy).clamp(SEA_LEVEL as f32 - 4.0, SEA_LEVEL as f32 - 0.65),
            cam_pos.z + fwd.z * d + right.z * s,
        );
        if let Some(pos) = find_nearby_water_spot(world, ideal) {
            mobs.spawn_mob_in_dimension(
                MobKind::ReefFish,
                pos,
                cam_yaw + rel_yaw,
                DimensionId::Overworld,
            );
        }
    }
}

fn probe_clear_lagoon_column(world: &WorldSession, wx: i64, wz: i64) -> Option<(i64, bool)> {
    if world.get_voxel_world(wx, SEA_LEVEL, wz) != VoxelId::WATER {
        return None;
    }
    if world.get_voxel_world(wx, SEA_LEVEL + 1, wz).is_opaque() {
        return None;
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
    Some((depth, has_sand_or_coral))
}

fn find_nearby_water_spot(world: &WorldSession, ideal: Vec3) -> Option<Vec3> {
    let bx = ideal.x.floor() as i64;
    let by = ideal.y.floor() as i64;
    let bz = ideal.z.floor() as i64;
    if world.get_voxel_world(bx, by, bz) == VoxelId::WATER {
        return Some(ideal);
    }
    for r in 1i64..=3 {
        for dy in [0i64, -1, 1] {
            for dz in -r..=r {
                for dx in -r..=r {
                    let x = bx + dx;
                    let y = (by + dy).min(SEA_LEVEL - 1);
                    let z = bz + dz;
                    if world.get_voxel_world(x, y, z) == VoxelId::WATER {
                        return Some(Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5));
                    }
                }
            }
        }
    }
    None
}

fn segment_is_clear_of_opaque(world: &WorldSession, from: Vec3, to: Vec3, end_frac: f32) -> bool {
    let delta = to - from;
    let len = delta.length();
    if len < 0.5 {
        return true;
    }
    let steps = (len * 2.0).ceil().clamp(6.0, 96.0) as i32;
    let max_step = ((steps as f32) * end_frac).floor() as i32;
    for s in 2..=max_step {
        let t = s as f32 / steps as f32;
        let p = from + delta * t;
        if world
            .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
            .is_opaque()
        {
            return false;
        }
    }
    true
}

#[inline]
fn angle_diff_rad(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % std::f32::consts::TAU;
    if d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    } else if d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    d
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

/// Shot 12: Vista en primera persona apuntando DIRECTAMENTE a una cara sólida iluminada por el sol
/// (`3.2..4.8m` frente a la mira) para mostrar simultáneamente grietas de minado, burst de escombros
/// 3D, contorno del bloque y viewmodel 3D (`0.118`) iluminado por el mundo!
fn frame_birch_gameplay_shot(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let cx = SPAWN_OUTPOST_POS[0];
    let cz = SPAWN_OUTPOST_POS[1];
    let ground = world.generator.surface_height(cx, cz).max(SEA_LEVEL + 2);

    let mut best_cam = nudge_into_clear_air(
        world,
        Vec3::new((cx + 8) as f32 + 0.5, (ground + 2) as f32 + 0.65, (cz + 8) as f32 + 0.5),
    );
    let mut best_dir = Vec3::new(-1.0, -0.04, -1.0).normalize();
    let mut best_score = f32::NEG_INFINITY;

    // 1. Scan sunlit solid wood/stone blocks across the Explorer's Outpost & surrounding birch meadow
    //    so the crosshair hits a crisp sunlit face at `3.2..4.8m` with open forest/sky visible around it!
    for dz in (-42..=42).step_by(2) {
        for dx in (-42..=42).step_by(2) {
            let wx = cx + dx;
            let wz = cz + dz;
            let Some(gy) = find_surface_solid_y(world, wx, wz) else {
                continue;
            };
            if gy <= SEA_LEVEL + 1 || gy >= WORLD_MAX_Y - 12 {
                continue;
            }
            let eye = Vec3::new(wx as f32 + 0.5, gy as f32 + 2.60, wz as f32 + 0.5);

            // Ensure player standing capsule has open air
            let mut stand_blocked = false;
            'stand: for dy in 1..=3 {
                for sz in -1..=1 {
                    for sx in -1..=1 {
                        let v = world.get_voxel_world(wx + sx, gy + dy, wz + sz);
                        if v.is_opaque() || v.is_water() {
                            stand_blocked = true;
                            break 'stand;
                        }
                    }
                }
            }
            if stand_blocked {
                continue;
            }

            for k in 0..16 {
                let ang = (k as f32) * (std::f32::consts::TAU / 16.0);
                for &pitch_y in &[-0.08_f32, -0.02, 0.05] {
                    let dir = Vec3::new(ang.cos(), pitch_y, ang.sin()).normalize();
                    let Some(hit) = raycast_voxels(eye, dir, 5.0, world) else {
                        continue;
                    };
                    if !(3.2..=4.8).contains(&hit.distance) {
                        continue;
                    }
                    let good_mat = matches!(
                        hit.voxel_id,
                        VoxelId::BIRCH_LOG
                            | VoxelId::OAK_LOG
                            | VoxelId::OAK_PLANKS
                            | VoxelId::BIRCH_PLANKS
                            | VoxelId::STONE_BRICKS
                            | VoxelId::COBBLESTONE
                            | VoxelId::STONE
                            | VoxelId::MOSS_STONE
                            | VoxelId::LIMESTONE
                            | VoxelId::RUIN_BRICK
                            | VoxelId::ANCIENT_PILLAR
                            | VoxelId::WOOD_CRATE
                    );
                    if !good_mat {
                        continue;
                    }
                    let face_n = Vec3::new(
                        hit.face_normal[0] as f32,
                        hit.face_normal[1] as f32,
                        hit.face_normal[2] as f32,
                    );
                    // Require a brightly sunlit block face (prefer vertical side face for crisp cracks!)
                    let sun_lit = face_n.dot(sun_dir);
                    if sun_lit < 0.22 {
                        continue;
                    }
                    // Verify no obstacle right in front of the camera (`0.5..2.5m`)
                    let right = dir.cross(Vec3::Y).normalize_or_zero();
                    let mut near_blocked = false;
                    for &t in &[1.0_f32, 2.0] {
                        for &rx in &[-0.55_f32, 0.0, 0.55] {
                            let p = eye + dir * t + right * (rx * t);
                            if world
                                .get_voxel_world(
                                    p.x.floor() as i64,
                                    p.y.floor() as i64,
                                    p.z.floor() as i64,
                                )
                                .is_opaque()
                            {
                                near_blocked = true;
                                break;
                            }
                        }
                        if near_blocked {
                            break;
                        }
                    }
                    if near_blocked {
                        continue;
                    }

                    // Reward open sunlit sky/forest beside & above the targeted block (avoid cramped walls!)
                    let mut side_open = 0.0_f32;
                    for &side in &[-2.8_f32, 2.8] {
                        for &d_check in &[4.5_f32, 9.0, 15.0] {
                            let p = eye + dir * d_check + right * side + Vec3::new(0.0, 1.0, 0.0);
                            if !world
                                .get_voxel_world(
                                    p.x.floor() as i64,
                                    p.y.floor() as i64,
                                    p.z.floor() as i64,
                                )
                                .is_opaque()
                            {
                                side_open += 3.2;
                            }
                        }
                    }
                    let sky_above = if !world
                        .get_voxel_world(
                            hit.voxel_pos.x,
                            hit.voxel_pos.y + 8,
                            hit.voxel_pos.z,
                        )
                        .is_opaque()
                    {
                        12.0
                    } else {
                        0.0
                    };
                    let vertical_face_bonus = if hit.face_normal[1] == 0 { 16.0 } else { 4.0 };
                    let dist_bonus = (12.0 - (hit.distance - 3.9).abs() * 8.0).max(0.0);
                    let mat_bonus = match hit.voxel_id {
                        VoxelId::BIRCH_LOG | VoxelId::STONE_BRICKS | VoxelId::OAK_PLANKS => 18.0,
                        VoxelId::COBBLESTONE | VoxelId::OAK_LOG | VoxelId::BIRCH_PLANKS => 14.0,
                        _ => 8.0,
                    };
                    let score = sun_lit * 42.0
                        + side_open
                        + sky_above
                        + vertical_face_bonus
                        + dist_bonus
                        + mat_bonus;
                    if score > best_score {
                        best_score = score;
                        best_cam = eye;
                        best_dir = dir;
                    }
                }
            }
        }
    }

    let yaw = best_dir.z.atan2(best_dir.x);
    let pitch = best_dir.y.asin().clamp(-0.20, 0.20);
    (best_cam, yaw, pitch)
}

#[inline]
fn is_blocking_sight(v: VoxelId) -> bool {
    v.is_opaque() || v.is_tree_leaves()
}

/// Checks that the segment `from -> to` (up to `end_frac`) is clear of BOTH opaque solids AND tree foliage.
fn segment_is_clear_of_blocking(world: &WorldSession, from: Vec3, to: Vec3, end_frac: f32) -> bool {
    let delta = to - from;
    let len = delta.length();
    if len < 0.5 {
        return true;
    }
    let steps = (len * 2.0).ceil().clamp(6.0, 128.0) as i32;
    let max_step = ((steps as f32) * end_frac).floor() as i32;
    for s in 2..=max_step {
        let t = s as f32 / steps as f32;
        let p = from + delta * t;
        let v = world.get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64);
        if is_blocking_sight(v) {
            return false;
        }
    }
    true
}

/// Dense 1m-stepped sky raymarch (`d = 1..=max_dist`) across the upper frustum relative to pitched
/// `dir`, returning `(total_open_frac, center_sun_corridor_open_frac)`.
fn measure_upper_sky_open_frac(
    world: &WorldSession,
    origin: Vec3,
    dir: Vec3,
    max_dist: i32,
) -> (f32, f32) {
    let right = dir.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(dir).normalize_or_zero();
    let rxs = [-0.45_f32, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45];
    let rys = [0.14_f32, 0.26, 0.39, 0.52];

    let mut total_open = 0i32;
    let mut total_rays = 0i32;
    let mut center_open = 0i32;
    let mut center_rays = 0i32;

    for &ry in &rys {
        for &rx in &rxs {
            let ray = (dir + right * rx + up * ry).normalize();
            let mut blocked = false;
            for d in 1..=max_dist {
                let p = origin + ray * (d as f32);
                let py = p.y.floor() as i64;
                if py >= WORLD_MAX_Y - 2 {
                    break;
                }
                let v = world.get_voxel_world(p.x.floor() as i64, py, p.z.floor() as i64);
                if is_blocking_sight(v) {
                    blocked = true;
                    break;
                }
            }
            total_rays += 1;
            if !blocked {
                total_open += 1;
            }
            if rx.abs() <= 0.16 && ry >= 0.24 {
                center_rays += 1;
                if !blocked {
                    center_open += 1;
                }
            }
        }
    }
    (
        total_open as f32 / total_rays.max(1) as f32,
        center_open as f32 / center_rays.max(1) as f32,
    )
}

/// Strict full-FOV clearance check down to `ry = -0.82` out to `max_dist` (0.5m steps), rejecting
/// BOTH opaque solids AND tree foliage (including feathery leaf tufts directly beneath the lens!).
fn count_frustum_clearance_hits(
    world: &WorldSession,
    origin: Vec3,
    dir: Vec3,
    max_dist: i32,
) -> i32 {
    let right = dir.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(dir).normalize_or_zero();
    let mut hits = 0i32;

    // Immediate capsule around & directly below the lens (`dy = -3..=2, dx/dz = -2..=2`)
    let ox = origin.x.floor() as i64;
    let oy = origin.y.floor() as i64;
    let oz = origin.z.floor() as i64;
    for dy in -3..=2 {
        for dz in -2..=2 {
            for dx in -2..=2 {
                let v = world.get_voxel_world(ox + dx, oy + dy, oz + dz);
                if is_blocking_sight(v) || v.is_water() {
                    hits += 1;
                }
            }
        }
    }

    let samples: &[(f32, f32)] = &[
        // Full lower edge (`ry = -0.80`, clearing 70° vFOV + feathery outer leaf tufts!)
        (-1.12, -0.80),
        (-0.74, -0.80),
        (-0.36, -0.80),
        (0.0, -0.80),
        (0.36, -0.80),
        (0.74, -0.80),
        (1.12, -0.80),
        // Mid-lower band (`ry = -0.52`)
        (-1.12, -0.52),
        (-0.56, -0.52),
        (0.0, -0.52),
        (0.56, -0.52),
        (1.12, -0.52),
        // Center horizon band (`ry = 0.0`)
        (-1.12, 0.0),
        (-0.56, 0.0),
        (0.0, 0.0),
        (0.56, 0.0),
        (1.12, 0.0),
        // Upper band (`ry = +0.55`)
        (-0.95, 0.55),
        (0.0, 0.55),
        (0.95, 0.55),
    ];

    for step_half in 1..=(max_dist * 2) {
        let t = (step_half as f32) * 0.5;
        for &(rx, ry) in samples {
            let p = origin + dir * t + right * (rx * t) + up * (ry * t);
            let px = p.x.floor() as i64;
            let py = p.y.floor() as i64;
            let pz = p.z.floor() as i64;
            let v = world.get_voxel_world(px, py, pz);
            if is_blocking_sight(v) {
                hits += 1;
            } else if ry <= -0.50 && t <= 12.0 {
                // Guard against feathery sub-voxel foliage tufts projecting ~0.7m upward from tree leaves
                let below = world.get_voxel_world(px, py - 1, pz);
                if below.is_tree_leaves() {
                    hits += 1;
                }
            }
        }
    }
    hits
}

/// Returns `true` if the standing cell or any column in the forward viewing cone (`d ∈ 1..=max_d`,
/// lateral half-width expanding with FOV up to `max_side`) has beach sand or water (`WATER`,
/// `SWAMP_WATER`, `WHITE_SAND`, `SAND`) at ground or surface level.
fn foreground_has_water_or_sand(
    world: &WorldSession,
    origin: Vec3,
    fwd_xz: Vec3,
    ref_y: i64,
    max_d: i32,
    max_side: i32,
) -> bool {
    let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);
    let check_col = |sx: i64, sz: i64| -> bool {
        let Some(lg) = find_local_ground_y(world, sx, sz, ref_y, 8) else {
            return true;
        };
        if lg <= SEA_LEVEL + 1 {
            return true;
        }
        let g = world.get_voxel_world(sx, lg, sz);
        let above = world.get_voxel_world(sx, lg + 1, sz);
        matches!(
            g,
            VoxelId::WATER | VoxelId::SWAMP_WATER | VoxelId::WHITE_SAND | VoxelId::SAND
        ) || above.is_water()
    };

    if check_col(origin.x.floor() as i64, origin.z.floor() as i64) {
        return true;
    }

    for d in 1..=max_d {
        let df = d as f32;
        let side_lim = ((df * 0.90).ceil() as i32).clamp(1, max_side);
        for side in -side_lim..=side_lim {
            let sf = side as f32;
            let sx = (origin.x + fwd_xz.x * df + right_xz.x * sf).floor() as i64;
            let sz = (origin.z + fwd_xz.z * df + right_xz.z * sf).floor() as i64;
            if check_col(sx, sz) {
                return true;
            }
        }
    }
    false
}

/// Shot 19: Ground-level golden-daylight (`time_of_day = 9.5`) cathedral birch grove view
/// (`eye ≈ ground + 1.8m`, upward pitch `+0.22..+0.30` toward the sun) standing in a sunlit forest
/// glade with golden leaf-litter, lush 3-plane ferns & cobalt bluebells in immediate foreground,
/// looking UP through a wide open sky corridor (`>= 45%` cobalt mackerel/cirrus sky + dazzling sun)
/// flanked on left & right thirds by tall 22–38m white birch colonnades & golden-olive crowns!
fn frame_birch_cathedral_sky(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32, Vec3) {
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let sun_yaw = sun_xz.z.atan2(sun_xz.x);

    let fallback_g = world.generator.surface_height(-34, 42).max(SEA_LEVEL + 3) as f32;
    let mut best_cam = Vec3::new(-33.5, fallback_g + 2.75, 42.5);
    let mut best_yaw = sun_yaw;
    let mut best_pitch = 0.27_f32;
    let mut best_score = f32::NEG_INFINITY;

    for wz in (-56..=116).step_by(2) {
        for wx in (-150..=56).step_by(2) {
            let biome = world.generator.sample_biome(wx, wz);
            if !matches!(
                biome,
                BiomeId::BirchWhisperForest | BiomeId::GoldenAutumnWoodland
            ) {
                continue;
            }
            // Keep outside the Crater Lake basin, Abbey bluff, Outpost patio, Portal & Elder Grove pair
            let lake_d2 = (wx - SPAWN_CRATER_LAKE_POS[0]).pow(2)
                + (wz - SPAWN_CRATER_LAKE_POS[1]).pow(2);
            if lake_d2 < 52 * 52 {
                continue;
            }
            let abbey_d2 = (wx - SPAWN_ABBEY_POS[0]).pow(2) + (wz - SPAWN_ABBEY_POS[1]).pow(2);
            if abbey_d2 < 28 * 28 {
                continue;
            }
            let out_d2 = (wx - SPAWN_OUTPOST_POS[0]).pow(2) + (wz - SPAWN_OUTPOST_POS[1]).pow(2);
            if out_d2 < 20 * 20 {
                continue;
            }
            let portal_d2 = (wx - SPAWN_AETHER_PORTAL_POS[0]).pow(2)
                + (wz - SPAWN_AETHER_PORTAL_POS[1]).pow(2);
            if portal_d2 < 18 * 18 {
                continue;
            }
            let elder_d2 = (wx - SPAWN_ELDER_GROVE_POS[0]).pow(2)
                + (wz - SPAWN_ELDER_GROVE_POS[1]).pow(2);
            let birch_e_d2 = (wx - SPAWN_ELDER_BIRCH_POS[0]).pow(2)
                + (wz - SPAWN_ELDER_BIRCH_POS[1]).pow(2);
            if elder_d2 < 18 * 18 || birch_e_d2 < 16 * 16 {
                continue;
            }

            let est_y = world.generator.surface_height(wx, wz);
            let Some(gy) = find_local_ground_y(world, wx, wz, est_y, 8) else {
                continue;
            };
            if gy <= SEA_LEVEL + 3 || gy >= 132 {
                continue;
            }
            let ground_v = world.get_voxel_world(wx, gy, wz);
            if !matches!(
                ground_v,
                VoxelId::GRASS | VoxelId::GRASS_AUTUMN | VoxelId::PODZOL | VoxelId::MOSS_STONE
            ) {
                continue;
            }

            // Require wide-open sunlit clearing directly overhead (ZERO canopy roof over the camera!)
            let mut overhead_blocked = false;
            'overhead: for dy in 1..=42 {
                let rad = if dy <= 5 { 2 } else { 1 };
                for dz in -rad..=rad {
                    for dx in -rad..=rad {
                        let v = world.get_voxel_world(wx + dx, gy + dy, wz + dz);
                        if is_blocking_sight(v) || v.is_water() {
                            overhead_blocked = true;
                            break 'overhead;
                        }
                    }
                }
            }
            if overhead_blocked {
                continue;
            }

            // Ground surface top is `gy + 1.0`, so `gy + 2.75` places eye at `ground + 1.75m`
            let eye = Vec3::new(wx as f32 + 0.5, gy as f32 + 2.75, wz as f32 + 0.5);
            let citadel_dx = SPAWN_CITADEL_POS[0] as f32 - eye.x;
            let citadel_dz = SPAWN_CITADEL_POS[1] as f32 - eye.z;
            let citadel_dist = (citadel_dx * citadel_dx + citadel_dz * citadel_dz).sqrt();
            let citadel_yaw = citadel_dz.atan2(citadel_dx);

            for &yaw_off in &[
                -0.56_f32, -0.38, -0.22, -0.08, 0.0, 0.08, 0.22, 0.38, 0.56,
            ] {
                let yaw = sun_yaw + yaw_off;
                // Keep the 166m Citadel Spire completely out of the central birch sky corridor!
                let citadel_ang = angle_diff_rad(citadel_yaw, yaw).abs();
                if citadel_dist < 220.0 && citadel_ang < 0.48 {
                    continue;
                }
                let fwd_xz = Vec3::new(yaw.cos(), 0.0, yaw.sin());
                let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);

                // Forbid water/sand in the `1..=8m` foreground meadow floor
                if foreground_has_water_or_sand(world, eye, fwd_xz, gy, 8, 4) {
                    continue;
                }

                // 1. Score lush immediate foreground: golden leaf-litter + 3-plane ferns + cobalt bluebells
                let mut fern_hits = 0i32;
                let mut bluebell_hits = 0i32;
                let mut grass_hits = 0i32;
                let mut leaf_litter_hits = 0i32;
                for d in 2..=8 {
                    let df = d as f32;
                    for side in -4..=4 {
                        let sf = side as f32;
                        let sx = (eye.x + fwd_xz.x * df + right_xz.x * sf).floor() as i64;
                        let sz = (eye.z + fwd_xz.z * df + right_xz.z * sf).floor() as i64;
                        if let Some(lg) = find_local_ground_y(world, sx, sz, gy, 4) {
                            if world.get_voxel_world(sx, lg, sz) == VoxelId::GRASS_AUTUMN {
                                leaf_litter_hits += 1;
                            }
                            match world.get_voxel_world(sx, lg + 1, sz) {
                                VoxelId::FERN => fern_hits += 1,
                                VoxelId::WILDFLOWER_BLUE => bluebell_hits += 1,
                                VoxelId::TALL_GRASS => grass_hits += 1,
                                _ => {}
                            }
                        }
                    }
                }
                if fern_hits < 3 || bluebell_hits < 1 {
                    continue;
                }

                let pitch = 0.27_f32;
                let dir = Vec3::new(
                    fwd_xz.x * pitch.cos(),
                    pitch.sin(),
                    fwd_xz.z * pitch.cos(),
                )
                .normalize();
                let up = right_xz.cross(dir).normalize_or_zero();

                // 2. STRICT CENTRAL CORRIDOR CHECK (`d = 1..=14m`, `|side| <= 3.5m` along pitched frustum):
                //    ZERO trunks (`BIRCH_LOG` OR `OAK_LOG`) and ZERO leaves inside the central cone!
                let mut center_corridor_blocked = false;
                'corridor: for d in 1..=14 {
                    let df = d as f32;
                    let max_lat = (df * 0.60).min(3.5);
                    let steps_lat = max_lat.ceil() as i32;
                    for lat_i in -steps_lat..=steps_lat {
                        let lat = (lat_i as f32).clamp(-3.5, 3.5);
                        for &vy_off in &[0.0_f32, 0.16, 0.32, 0.48] {
                            let p = eye + dir * df + right_xz * lat + up * (vy_off * df);
                            let px = p.x.floor() as i64;
                            let py = p.y.floor() as i64;
                            let pz = p.z.floor() as i64;
                            let local_g = world.generator.surface_height(px, pz);
                            if py <= local_g + 1 {
                                continue;
                            }
                            let v = world.get_voxel_world(px, py, pz);
                            if is_blocking_sight(v) || v.is_water() {
                                center_corridor_blocked = true;
                                break 'corridor;
                            }
                        }
                    }
                }
                if center_corridor_blocked {
                    continue;
                }

                // 3. DENSE 1m-STEPPED SKY RAYMARCH (`d = 1..=48m`):
                //    Require >= 48% unobstructed cobalt mackerel sky across upper frame AND >= 78%
                //    clear central sun corridor so the dazzling sun & sky shine wide open!
                let (sky_open_frac, center_sky_frac) =
                    measure_upper_sky_open_frac(world, eye, dir, 48);
                if sky_open_frac < 0.48 || center_sky_frac < 0.78 {
                    continue;
                }

                // 4. Score tall 22–38m white birch colonnades & golden-olive crowns FLANKING left & right thirds!
                let mut left_birch = 0i32;
                let mut right_birch = 0i32;
                let mut tall_birch_hits = 0i32;
                let mut left_crowns = 0i32;
                let mut right_crowns = 0i32;
                let mut gold_crowns = 0i32;
                let mut oak_base_hits = 0i32;

                for &d in &[7.0_f32, 11.0, 16.0, 22.0, 29.0, 36.0] {
                    for &side in &[-18.0_f32, -14.0, -10.0, -7.0, -4.5, 4.5, 7.0, 10.0, 14.0, 18.0] {
                        let sx = (eye.x + fwd_xz.x * d + right_xz.x * side).floor() as i64;
                        let sz = (eye.z + fwd_xz.z * d + right_xz.z * side).floor() as i64;
                        let mut col_has_birch = false;
                        for dy in (4..=36).step_by(2) {
                            let v = world.get_voxel_world(sx, gy + dy, sz);
                            if v == VoxelId::BIRCH_LOG {
                                col_has_birch = true;
                                if side < 0.0 {
                                    left_birch += 1;
                                } else {
                                    right_birch += 1;
                                }
                                if dy >= 18 {
                                    tall_birch_hits += 2;
                                } else if dy >= 12 {
                                    tall_birch_hits += 1;
                                }
                            } else if dy >= 12 {
                                match v {
                                    VoxelId::LEAVES_GOLD => {
                                        gold_crowns += 1;
                                        if side < 0.0 {
                                            left_crowns += 2;
                                        } else {
                                            right_crowns += 2;
                                        }
                                    }
                                    VoxelId::LEAVES_BIRCH => {
                                        if side < 0.0 {
                                            left_crowns += 1;
                                        } else {
                                            right_crowns += 1;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if col_has_birch && world.get_voxel_world(sx, gy + 2, sz) == VoxelId::OAK_LOG
                        {
                            oak_base_hits += 1;
                        }
                    }
                }
                if left_birch < 2 || right_birch < 2 || left_crowns < 4 || right_crowns < 4 {
                    continue;
                }

                let colonnade_score = (left_birch.min(right_birch) as f32 * 5.5).min(48.0)
                    + (tall_birch_hits as f32 * 2.0).min(38.0)
                    + (oak_base_hits as f32 * 3.0).min(14.0);
                let flank_crown_score = (left_crowns.min(right_crowns) as f32 * 2.4).min(42.0)
                    + (gold_crowns as f32 * 2.0).min(34.0);
                let fg_score = (fern_hits as f32 * 3.5).min(36.0)
                    + (bluebell_hits as f32 * 7.0).min(36.0)
                    + (leaf_litter_hits as f32 * 1.4).min(24.0)
                    + (grass_hits as f32 * 0.9).min(12.0);
                // Sweet-spot open sky (~58–76%) with clean dazzling sun corridor
                let sky_score = (1.0 - (sky_open_frac - 0.66).abs() * 1.8).max(0.0) * 44.0
                    + center_sky_frac * 28.0;
                let sun_score = fwd_xz.dot(sun_xz).max(0.0) * 28.0;
                // Prefer views where the distant Citadel Spire stays completely outside horizontal FOV
                // and stay comfortably inside Low-preset full-detail chunk bounds (`wz >= -36`)
                let pure_forest_bonus = if citadel_ang > 0.92 || citadel_dist >= 220.0 {
                    24.0
                } else {
                    0.0
                };
                let chunk_margin_bonus = if wz >= -36 { 10.0 } else { 0.0 };
                let score = colonnade_score
                    + flank_crown_score
                    + fg_score
                    + sky_score
                    + sun_score
                    + pure_forest_bonus
                    + chunk_margin_bonus;

                if score > best_score {
                    best_score = score;
                    best_cam = eye;
                    best_yaw = yaw;
                    best_pitch = pitch;
                }
            }
        }
    }

    let fwd = Vec3::new(best_yaw.cos(), 0.0, best_yaw.sin());
    let focus = best_cam + fwd * 18.0 + Vec3::Y * 12.0;
    (best_cam, best_yaw, best_pitch.clamp(0.22, 0.30), focus)
}

/// Shot 20: Standing in the lush fern & bluebell meadow (`time_of_day = 10.2`, gentle upward pitch
/// `+0.10..+0.18`, ZERO beach sand/water in foreground!) facing BOTH `SPAWN_ELDER_GROVE_POS = [-54, 46]`
/// (Gnarled Ancient Oak) and `SPAWN_ELDER_BIRCH_POS = [-64, 34]` (Pale Elder Birch), showcasing
/// sweeping crooked bare boughs AND uncropped backlit chartreuse-emerald canopies against a wide
/// cobalt mackerel-sky window!
fn frame_gnarled_oak_meadow(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32, Vec3) {
    let [ox, oz] = SPAWN_ELDER_GROVE_POS;
    let [bx, bz] = SPAWN_ELDER_BIRCH_POS;
    let g_oak = world.generator.surface_height(ox, oz).max(SEA_LEVEL + 2) as f32;
    let g_birch = world.generator.surface_height(bx, bz).max(SEA_LEVEL + 2) as f32;

    let oak_aim = Vec3::new(ox as f32 + 0.5, g_oak + 10.5, oz as f32 + 0.5);
    let birch_aim = Vec3::new(bx as f32 + 0.5, g_birch + 10.5, bz as f32 + 0.5);
    let oak_bole = Vec3::new(ox as f32 + 0.5, g_oak + 4.5, oz as f32 + 0.5);
    let birch_bole = Vec3::new(bx as f32 + 0.5, g_birch + 4.5, bz as f32 + 0.5);
    let oak_top = Vec3::new(ox as f32 + 0.5, g_oak + 24.5, oz as f32 + 0.5);
    let birch_top = Vec3::new(bx as f32 + 0.5, g_birch + 24.5, bz as f32 + 0.5);
    let focus = oak_aim.lerp(birch_aim, 0.5);
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let half_vfov = 35.0_f32.to_radians();

    // Safe meadow fallback on the lush elevated glade west of the Elder Birch & Elder Oak
    let fb_x = -70i64;
    let fb_z = 38i64;
    let fb_g = world.generator.surface_height(fb_x, fb_z).max(SEA_LEVEL + 4) as f32;
    let mut best_cam = Vec3::new(fb_x as f32 + 0.5, fb_g + 2.65, fb_z as f32 + 0.5);
    let mut best_yaw = -0.06_f32;
    let mut best_pitch = 0.17_f32;
    let mut best_score = f32::NEG_INFINITY;

    // Fine 1-block scan across the lush elevated fern & bluebell meadow surrounding BOTH Hero Elder trees
    for wz in 14..=66 {
        for wx in -84..=-30 {
            // Stay outside the Mossy Standing Arch ruin (`[-76, 36]`) so stone blocks never clip the lens
            let arch_d2 = (wx - SPAWN_MOSSY_ARCH_POS[0]).pow(2)
                + (wz - SPAWN_MOSSY_ARCH_POS[1]).pow(2);
            if arch_d2 < 6 * 6 {
                continue;
            }

            let est_y = world.generator.surface_height(wx, wz);
            let Some(gy) = find_local_ground_y(world, wx, wz, est_y, 8) else {
                continue;
            };
            // Stay on elevated meadow floor well above the Crater Lake waterline & beach
            if gy <= SEA_LEVEL + 3 || (gy as f32 - g_oak) < -6.0 || (gy as f32 - g_oak) > 8.0 {
                continue;
            }
            let gv = world.get_voxel_world(wx, gy, wz);
            if !matches!(
                gv,
                VoxelId::GRASS | VoxelId::GRASS_AUTUMN | VoxelId::PODZOL | VoxelId::MOSS_STONE
            ) {
                continue;
            }

            // Clear standing capsule around eye height (`dy = 1..=4`, allowing dramatic high canopy boughs above)
            let mut stand_blocked = false;
            'stand: for dy in 1..=4 {
                let rad = if dy <= 3 { 1 } else { 0 };
                for dz in -rad..=rad {
                    for dx in -rad..=rad {
                        let v = world.get_voxel_world(wx + dx, gy + dy, wz + dz);
                        if is_blocking_sight(v) || v.is_water() {
                            stand_blocked = true;
                            break 'stand;
                        }
                    }
                }
            }
            if stand_blocked {
                continue;
            }

            let cand = Vec3::new(wx as f32 + 0.5, gy as f32 + 2.65, wz as f32 + 0.5);
            let oak_dist = (oak_bole - cand).length();
            let birch_dist = (birch_bole - cand).length();
            if !(9.0..=30.0).contains(&oak_dist) || !(9.0..=30.0).contains(&birch_dist) {
                continue;
            }

            let yaw_oak = (oak_aim.z - cand.z).atan2(oak_aim.x - cand.x);
            let yaw_birch = (birch_aim.z - cand.z).atan2(birch_aim.x - cand.x);
            let sep = angle_diff_rad(yaw_oak, yaw_birch).abs();
            // Frame BOTH hero gnarled trees dramatically on left/right sides of the clearing (`24°..84°`)
            if !(0.42..=1.46).contains(&sep) {
                continue;
            }

            // Clear unobstructed sightlines to BOTH hero gnarled trunks/boles (`g + 4.5`, below their
            // own 13m sweeping canopies so their sunlit leaves don't self-occlude the check!)
            let oak_end = ((oak_dist - 3.6) / oak_dist).clamp(0.40, 0.85);
            let birch_end = ((birch_dist - 3.6) / birch_dist).clamp(0.40, 0.85);
            if !segment_is_clear_of_blocking(world, cand, oak_bole, oak_end)
                || !segment_is_clear_of_blocking(world, cand, birch_bole, birch_end)
            {
                continue;
            }
            let oak_bough_clear = segment_is_clear_of_opaque(
                world,
                cand,
                Vec3::new(ox as f32 + 0.5, g_oak + 8.5, oz as f32 + 0.5),
                oak_end,
            );
            let birch_bough_clear = segment_is_clear_of_opaque(
                world,
                cand,
                Vec3::new(bx as f32 + 0.5, g_birch + 8.5, bz as f32 + 0.5),
                birch_end,
            );

            let mid_yaw = yaw_birch + angle_diff_rad(yaw_oak, yaw_birch) * 0.5;

            for &yaw_nudge in &[-0.16_f32, -0.08, 0.0, 0.08, 0.16] {
                let yaw = mid_yaw + yaw_nudge;
                // Keep BOTH hero trees comfortably inside 16:9 horizontal FOV (`±45°` max)
                if angle_diff_rad(yaw_oak, yaw).abs() > 0.78
                    || angle_diff_rad(yaw_birch, yaw).abs() > 0.78
                {
                    continue;
                }
                let fwd_xz = Vec3::new(yaw.cos(), 0.0, yaw.sin());
                let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);

                // HARD GUARD: ZERO `WATER`, `WHITE_SAND`, or `SAND` anywhere in the `1..=8m` foreground cone!
                if foreground_has_water_or_sand(world, cand, fwd_xz, gy, 8, 5) {
                    continue;
                }

                // Lush immediate foreground fern & bluebell meadow carpet (`1..=9m` ahead)
                let mut ferns = 0i32;
                let mut bluebells = 0i32;
                let mut grass = 0i32;
                for d in 1..=9 {
                    let df = d as f32;
                    let side_lim = ((df * 0.85).ceil() as i32).clamp(1, 4);
                    for side in -side_lim..=side_lim {
                        let sf = side as f32;
                        let sx = (cand.x + fwd_xz.x * df + right_xz.x * sf).floor() as i64;
                        let sz = (cand.z + fwd_xz.z * df + right_xz.z * sf).floor() as i64;
                        if let Some(lg) = find_local_ground_y(world, sx, sz, gy, 4) {
                            match world.get_voxel_world(sx, lg + 1, sz) {
                                VoxelId::FERN => ferns += 1,
                                VoxelId::WILDFLOWER_BLUE => bluebells += 1,
                                VoxelId::TALL_GRASS => grass += 1,
                                _ => {}
                            }
                        }
                    }
                }
                if ferns < 3 || bluebells < 1 {
                    continue;
                }

                for &clamped_pitch in &[0.14_f32, 0.17_f32] {
                    let dir = Vec3::new(
                        fwd_xz.x * clamped_pitch.cos(),
                        clamped_pitch.sin(),
                        fwd_xz.z * clamped_pitch.cos(),
                    )
                    .normalize();
                    let up = right_xz.cross(dir).normalize_or_zero();

                    // Ground-aware immediate lens clearance (`1..=4m` ahead, skipping ground below `local_g + 1`)
                    let mut near_blocked = false;
                    'near: for step_half in 2..=8 {
                        let t = step_half as f32 * 0.5;
                        for &(rx, ry) in &[
                            (0.0_f32, 0.0_f32),
                            (-0.45, 0.0),
                            (0.45, 0.0),
                            (0.0, 0.22),
                        ] {
                            let p = cand + dir * t + right_xz * (rx * t) + up * (ry * t);
                            let px = p.x.floor() as i64;
                            let py = p.y.floor() as i64;
                            let pz = p.z.floor() as i64;
                            let local_g = world.generator.surface_height(px, pz);
                            if py <= local_g + 1 {
                                continue;
                            }
                            let v = world.get_voxel_world(px, py, pz);
                            if is_blocking_sight(v) || v.is_water() {
                                near_blocked = true;
                                break 'near;
                            }
                        }
                    }
                    if near_blocked {
                        continue;
                    }

                    // Dense 1m-stepped upper sky raymarch (`d = 1..=44m`) requiring a clear central
                    // window of cobalt mackerel sky opening between the two backlit chartreuse canopies!
                    let (sky_open_frac, center_sky_frac) =
                        measure_upper_sky_open_frac(world, cand, dir, 44);
                    if center_sky_frac < 0.44 || sky_open_frac < 0.18 {
                        continue;
                    }

                    // Reward full uncropped backlit canopies with open cobalt sky margin above!
                    let (_, oak_top_pitch) = look_angles(cand, oak_top);
                    let (_, birch_top_pitch) = look_angles(cand, birch_top);
                    let canopy_headroom =
                        (clamped_pitch + half_vfov) - oak_top_pitch.max(birch_top_pitch);
                    let headroom_score = if canopy_headroom >= 0.0 {
                        (canopy_headroom * 120.0).min(38.0)
                    } else {
                        (canopy_headroom * 90.0).max(-18.0)
                    };

                    // Backlit / 3/4 sun so chartreuse-emerald canopies glow against the mackerel sky!
                    let sun_dot = fwd_xz.dot(sun_xz);
                    let sun_score = (1.0 - (sun_dot - 0.55).abs()).max(0.0) * 28.0;
                    // Prefer Pale Elder Birch framing left & Gnarled Ancient Oak framing right (Ref Photo 4!)
                    let birch_left_bonus = if angle_diff_rad(yaw_oak, yaw_birch) > 0.0 {
                        16.0
                    } else {
                        0.0
                    };
                    let sep_score = (28.0 - (sep - 0.86).abs() * 34.0).max(0.0);
                    let dist_score =
                        (30.0 - (birch_dist.min(oak_dist) - 15.0).abs() * 2.2).max(0.0);
                    let bough_score = if oak_bough_clear { 20.0 } else { 0.0 }
                        + if birch_bough_clear { 20.0 } else { 0.0 };
                    let fg_score = (ferns as f32 * 2.8).min(42.0)
                        + (bluebells as f32 * 6.5).min(42.0)
                        + (grass as f32 * 1.0).min(14.0);
                    let sky_score = sky_open_frac * 145.0 + center_sky_frac * 90.0;
                    let score = bough_score
                        + fg_score
                        + sep_score
                        + headroom_score
                        + dist_score
                        + sun_score
                        + birch_left_bonus
                        + sky_score;

                    if score > best_score {
                        best_score = score;
                        best_cam = cand;
                        best_yaw = yaw;
                        best_pitch = clamped_pitch;
                    }
                }
            }
        }
    }

    (best_cam, best_yaw, best_pitch.clamp(0.10, 0.18), focus)
}

/// Shot 21: Elevated panoramic golden-hour aerial vista (`time_of_day = 8.4`) overlooking the
/// **Amphitheater Crater Lake** (`SPAWN_CRATER_LAKE_POS = [-104, 72]`), its 2 wooded islets
/// (`SPAWN_CRATER_LAKE_ISLETS`), concentric stepped white-sand beach shelves, forested amphitheater
/// hillsides, the **Grand Lakeside Stone Abbey** (`SPAWN_ABBEY_POS = [-46, 86]`) with its 35m Bell
/// Tower & wooden lakeside pier, AND the towering sunlit cream-and-peach horizon cumulus clouds —
/// strictly guaranteed ZERO foreground leaves or trunks clipping the bottom lens AND every landmark
/// framed comfortably inside BOTH horizontal and vertical 16:9 FOV!
fn frame_crater_lake_abbey(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32, Vec3) {
    let lake_c = Vec3::new(
        SPAWN_CRATER_LAKE_POS[0] as f32 + 0.5,
        SEA_LEVEL as f32 + 0.5,
        SPAWN_CRATER_LAKE_POS[1] as f32 + 0.5,
    );
    let islet1 = Vec3::new(
        SPAWN_CRATER_LAKE_ISLETS[0][0] as f32 + 0.5,
        SEA_LEVEL as f32 + 3.5,
        SPAWN_CRATER_LAKE_ISLETS[0][1] as f32 + 0.5,
    );
    let islet2 = Vec3::new(
        SPAWN_CRATER_LAKE_ISLETS[1][0] as f32 + 0.5,
        SEA_LEVEL as f32 + 3.0,
        SPAWN_CRATER_LAKE_ISLETS[1][1] as f32 + 0.5,
    );
    let abbey_g = world
        .generator
        .surface_height(SPAWN_ABBEY_POS[0], SPAWN_ABBEY_POS[1])
        .max(SEA_LEVEL + 4) as f32;
    let abbey_west = Vec3::new(
        (SPAWN_ABBEY_POS[0] - 12) as f32 + 0.5,
        abbey_g + 11.0,
        SPAWN_ABBEY_POS[1] as f32 + 0.5,
    );
    let abbey_tower = Vec3::new(
        (SPAWN_ABBEY_POS[0] + 8) as f32 + 0.5,
        abbey_g + 26.0,
        (SPAWN_ABBEY_POS[1] - 10) as f32 + 0.5,
    );
    let abbey_pier = Vec3::new(
        (SPAWN_ABBEY_POS[0] - 29) as f32 + 0.5,
        SEA_LEVEL as f32 + 2.0,
        SPAWN_ABBEY_POS[1] as f32 + 0.5,
    );
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let bm_focus = Vec3::new(-74.0, SEA_LEVEL as f32 + 18.0, 78.0);

    let mut best_cam = nudge_into_clear_air(
        world,
        Vec3::new(lake_c.x - 66.0, SEA_LEVEL as f32 + 40.0, lake_c.z + 40.0),
    );
    let mut best_yaw = -0.22_f32;
    let mut best_pitch = -0.26_f32;
    let mut best_score = f32::NEG_INFINITY;

    // Sweep SSW -> SW -> W -> WNW -> NW amphitheater aerial vantages (`110°..250°`) across BOTH
    // open lakeside-bay hovers (`r = 36..52m, elev = 24..44m`, clear in front of rim trees!) and
    // high above-treetop amphitheater ridges (`r = 60..84m, elev = 52..72m`) with strict full-FOV
    // lower-frustum foliage clearance (`ry = -0.80`, `t <= 18m`) AND explicit vertical-FOV framing
    // of the full crescent lake, stepped beaches, BOTH wooded islets, Grand Abbey & cumulus horizon!
    for step in 0..29 {
        let deg = 110.0 + (step as f32) * (140.0 / 28.0);
        let ang = deg.to_radians();
        for &radius in &[36.0_f32, 44.0, 52.0, 60.0, 68.0, 76.0, 84.0] {
            let cx = lake_c.x + ang.cos() * radius;
            let cz = lake_c.z + ang.sin() * radius;
            // Stay inside full-detail loaded chunks across High, Low & deterministic unit-test bounds
            if cx < -184.0 || cz > 176.0 || cz < -20.0 {
                continue;
            }
            let local_g = world
                .generator
                .surface_height(cx.round() as i64, cz.round() as i64) as f32;

            for &elev in &[24.0_f32, 30.0, 36.0, 44.0, 52.0, 62.0, 72.0] {
                let raw_y = (SEA_LEVEL as f32 + elev)
                    .max(local_g + 16.0)
                    .clamp(SEA_LEVEL as f32 + 24.0, 128.0);
                let cand = Vec3::new(cx, raw_y, cz);
                let aim = Vec3::new(
                    lake_c.x * 0.56 + abbey_west.x * 0.44,
                    SEA_LEVEL as f32 + 12.0,
                    lake_c.z * 0.56 + abbey_west.z * 0.44,
                );
                let (yaw, _) = look_angles(cand, aim);
                let fwd_xz = Vec3::new(yaw.cos(), 0.0, yaw.sin());

                // Verify ALL key panoramic landmarks fit comfortably inside horizontal FOV (`±38°`)
                let mut max_h_off = 0.0_f32;
                for pt in [lake_c, islet1, islet2, abbey_west, abbey_tower, abbey_pier] {
                    let pt_yaw = (pt.z - cand.z).atan2(pt.x - cand.x);
                    max_h_off = max_h_off.max(angle_diff_rad(pt_yaw, yaw).abs());
                }
                if max_h_off > 0.66 {
                    continue;
                }

                // Near crescent sandy beach point (`14m` toward camera from lake center)
                let to_cam_xz = Vec3::new(cand.x - lake_c.x, 0.0, cand.z - lake_c.z).normalize_or_zero();
                let lake_near_shore = lake_c + to_cam_xz * 14.0;

                for &clamped_pitch in &[-0.30_f32, -0.26, -0.22, -0.18] {
                    // Explicit vertical-FOV framing check (`half_vfov = 35° = 0.611 rad`):
                    // keep lake center, near crescent beach, BOTH islets, pier & Grand Abbey strictly
                    // inside vertical screen margins so NOTHING is cropped at the bottom, while
                    // reserving >= 35% upper sky for towering golden horizon cumulus clouds!
                    let mut v_ok = true;
                    for pt in [lake_c, islet1, islet2, abbey_pier, abbey_west, abbey_tower] {
                        let (_, pt_pitch) = look_angles(cand, pt);
                        let rel_v = pt_pitch - clamped_pitch;
                        if !(-0.46..=0.34).contains(&rel_v) {
                            v_ok = false;
                            break;
                        }
                    }
                    if !v_ok {
                        continue;
                    }
                    let (_, near_shore_pitch) = look_angles(cand, lake_near_shore);
                    if near_shore_pitch - clamped_pitch < -0.54 {
                        continue;
                    }

                    let dir = Vec3::new(
                        fwd_xz.x * clamped_pitch.cos(),
                        clamped_pitch.sin(),
                        fwd_xz.z * clamped_pitch.cos(),
                    )
                    .normalize();

                    // HARD GUARD: ZERO opaque solids OR foliage leaves anywhere inside the 18m full FOV
                    // (all the way down to `ry = -0.80` + feathery leaf-tuft margin!)
                    if count_frustum_clearance_hits(world, cand, dir, 18) > 0 {
                        continue;
                    }

                    // Verify unobstructed sightlines (BOTH opaque & foliage!) to lake, islets, pier & Grand Abbey
                    let lake_clear =
                        segment_is_clear_of_blocking(world, cand, lake_c + Vec3::Y * 1.5, 0.94);
                    let islet1_clear =
                        segment_is_clear_of_blocking(world, cand, islet1 + Vec3::Y * 2.0, 0.88);
                    let islet2_clear =
                        segment_is_clear_of_blocking(world, cand, islet2 + Vec3::Y * 2.0, 0.88);
                    let abbey_clear = segment_is_clear_of_blocking(world, cand, abbey_west, 0.84);
                    let tower_clear = segment_is_clear_of_blocking(world, cand, abbey_tower, 0.84);
                    let pier_clear = segment_is_clear_of_blocking(world, cand, abbey_pier, 0.90);
                    if !lake_clear || !abbey_clear || !tower_clear || !islet1_clear || !islet2_clear {
                        continue;
                    }

                    // Verify broad open water & white-sand beach sightlines across the crescent bay
                    let mut lake_surface_vis = 0i32;
                    for &(ox, oz) in &[
                        (-14.0_f32, -8.0_f32),
                        (-12.0, 10.0),
                        (0.0, -14.0),
                        (2.0, 14.0),
                        (16.0, -6.0),
                        (18.0, 12.0),
                    ] {
                        let pt = Vec3::new(lake_c.x + ox, SEA_LEVEL as f32 + 1.2, lake_c.z + oz);
                        if segment_is_clear_of_blocking(world, cand, pt, 0.94) {
                            lake_surface_vis += 1;
                        }
                    }
                    if lake_surface_vis < 5 {
                        continue;
                    }

                    // Reward clean horizontal separation between the two islets and the Abbey facade
                    let yaw_islet1 = (islet1.z - cand.z).atan2(islet1.x - cand.x);
                    let yaw_islet2 = (islet2.z - cand.z).atan2(islet2.x - cand.x);
                    let yaw_abbey = (abbey_west.z - cand.z).atan2(abbey_west.x - cand.x);
                    let sep_bonus = (angle_diff_rad(yaw_islet1, yaw_abbey).abs() * 85.0).min(24.0)
                        + (angle_diff_rad(yaw_islet1, yaw_islet2).abs() * 90.0).min(16.0);

                    // Verify wide-open horizon above the far amphitheater rim for towering golden cumulus clouds!
                    let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);
                    let mut horizon_open = 0i32;
                    for &d in &[95.0_f32, 135.0, 175.0] {
                        for &sf in &[-0.36_f32, 0.0, 0.36] {
                            let hx = (cand.x + fwd_xz.x * d + right_xz.x * (sf * d)).round() as i64;
                            let hz = (cand.z + fwd_xz.z * d + right_xz.z * (sf * d)).round() as i64;
                            let hy = world.generator.surface_height(hx, hz) as f32;
                            if hy < cand.y + d * 0.03 {
                                horizon_open += 1;
                            }
                        }
                    }

                    let sun_dot = fwd_xz.dot(sun_xz);
                    let golden_sun_score = (1.0 - (sun_dot - 0.65).abs()).max(0.0) * 34.0;
                    // Prefer WSW/SW vantage so BOTH the Abbey's West Rose Window + Lakeside Pier
                    // AND South Cloister + 35m Bell Tower face the camera cleanly!
                    let wsw_bonus = if cand.z >= lake_c.z + 10.0 {
                        26.0
                    } else if cand.z >= lake_c.z - 4.0 {
                        14.0
                    } else {
                        0.0
                    };
                    let pier_bonus = if pier_clear { 26.0 } else { -12.0 };
                    let framing_score = (34.0 - max_h_off * 38.0).max(0.0);
                    // Sweet-spot lake-center vertical position (~12–18° below screen center) and
                    // aerial elevation (~30–40m above lake surface) showing full stepped beaches,
                    // BOTH islets, Grand Abbey & 40%+ golden cumulus sky!
                    let (_, lake_pitch) = look_angles(cand, lake_c);
                    let lake_rel_v = lake_pitch - clamped_pitch;
                    let vertical_comp_score = (26.0 - (lake_rel_v + 0.24).abs() * 70.0).max(0.0);
                    let elev_pref =
                        (14.0 - (cand.y - (SEA_LEVEL as f32 + 34.0)).abs() * 0.45).max(0.0);
                    let score = (lake_surface_vis as f32) * 8.0
                        + pier_bonus
                        + sep_bonus
                        + framing_score
                        + vertical_comp_score
                        + elev_pref
                        + golden_sun_score
                        + wsw_bonus
                        + (horizon_open as f32) * 3.0;

                    if score > best_score {
                        best_score = score;
                        best_cam = cand;
                        best_yaw = yaw;
                        best_pitch = clamped_pitch;
                    }
                }
            }
        }
    }

    (best_cam, best_yaw, best_pitch.clamp(-0.30, -0.18), bm_focus)
}

fn find_local_ground_y(
    world: &WorldSession,
    wx: i64,
    wz: i64,
    ref_y: i64,
    radius: i64,
) -> Option<i64> {
    let lo = (ref_y - radius).max(SEA_LEVEL - 8);
    let hi = (ref_y + radius).min(WORLD_MAX_Y - 4);
    for wy in (lo..=hi).rev() {
        let v = world.get_voxel_world(wx, wy, wz);
        if v.is_opaque() && !v.is_foliage() {
            return Some(wy);
        }
    }
    None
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
    fn qa_capture_suite_contains_all_21_v5_shots() {
        assert_eq!(QA_SHOTS.len(), 21);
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
                "16_night_moonlight_emissives.png",
                "17_underwater_reef_snell.png",
                "18_creative_inventory_105.png",
                "19_birch_cathedral_sky.png",
                "20_gnarled_oak_meadow.png",
                "21_crater_lake_abbey.png",
            ]
        );
        assert_eq!(QA_SHOTS[8].dimension, DimensionId::Aetherium);
        assert_eq!(QA_SHOTS[9].dimension, DimensionId::Aetherium);
        assert_eq!(QA_SHOTS[10].dimension, DimensionId::Umbra);
        assert_eq!(QA_SHOTS[11].overlay, ShotOverlay::LiveHudViewmodel);
        assert_eq!(QA_SHOTS[12].overlay, ShotOverlay::EscDimensionsBiomes);
        assert_eq!(QA_SHOTS[13].overlay, ShotOverlay::EscSettingsV4);
        assert_eq!(QA_SHOTS[14].overlay, ShotOverlay::F3DiagnosticsProfiler);
        assert_eq!(QA_SHOTS[15].target, ShotTarget::NightMoonlightEmissives);
        assert_eq!(QA_SHOTS[16].target, ShotTarget::UnderwaterReefSnell);
        assert_eq!(QA_SHOTS[17].overlay, ShotOverlay::CreativeInventory105);
        assert_eq!(QA_SHOTS[18].target, ShotTarget::BirchCathedralSky);
        assert_eq!(QA_SHOTS[19].target, ShotTarget::GnarledOakMeadow);
        assert_eq!(QA_SHOTS[20].target, ShotTarget::CraterLakeAbbey);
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

        // Shot 02 Outpost + Mobs deterministic, pitched roof unclipped, and sheep/stags cleanly in foreground view
        let (cam02, yaw02, pitch02, flock) = frame_explorers_outpost_with_mobs(&world);
        assert!(cam02.is_finite() && flock.is_finite() && yaw02.is_finite() && pitch02.is_finite());
        let outpost_g = world
            .generator
            .surface_height(SPAWN_OUTPOST_POS[0], SPAWN_OUTPOST_POS[1])
            .max(SEA_LEVEL + 2) as f32;
        assert!(
            cam02.y >= outpost_g + 2.0 && cam02.y <= outpost_g + 7.5,
            "Shot 02 camera must sit at cozy meadow vantage (cam={cam02:?}, ground={outpost_g})"
        );
        let dir02 = Vec3::new(
            yaw02.cos() * pitch02.cos(),
            pitch02.sin(),
            yaw02.sin() * pitch02.cos(),
        )
        .normalize();
        for step in 1..=16 {
            let p = cam02 + dir02 * (step as f32 * 0.5);
            assert!(
                !world
                    .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
                    .is_opaque(),
                "Shot 02 center ray must be unobstructed out to 8m (hit at {p:?})"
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
            let body_center = p + Vec3::new(0.0, 0.8, 0.0);
            let rel = body_center - cam02;
            let dist = rel.length();
            assert!(
                (4.0..=14.0).contains(&dist) && rel.normalize_or_zero().dot(dir02) > 0.68,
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

        // Shot 12 Gameplay HUD + Break Crack: crosshair MUST hit a sunlit solid block at 3.0..5.0m!
        let sun_12 = sun_direction_from_time_of_day(QA_SHOTS[11].time_of_day);
        let (cam12, yaw12, pitch12) = frame_birch_gameplay_shot(&world, sun_12);
        let dir12 = Vec3::new(
            yaw12.cos() * pitch12.cos(),
            pitch12.sin(),
            yaw12.sin() * pitch12.cos(),
        )
        .normalize();
        let hit12 = raycast_voxels(cam12, dir12, 5.2, &world)
            .expect("Shot 12 crosshair must directly hit a solid block within 5.2m");
        assert!(
            (3.0..=5.0).contains(&hit12.distance) && !hit12.voxel_id.is_foliage(),
            "Shot 12 hit must be a solid block at 3.0..5.0m (got {:?} at {:.2}m)",
            hit12.voxel_id,
            hit12.distance
        );

        // Shot 16 Night Moonlight Emissives deterministic, finite & clear sightlines to Outpost campfire/tower
        let (cam16, yaw16, pitch16, focus16, portal16) = frame_night_moonlight_emissives(&world);
        assert!(
            cam16.is_finite()
                && yaw16.is_finite()
                && pitch16.is_finite()
                && focus16.is_finite()
                && portal16.is_finite()
        );
        let out_g16 = world
            .generator
            .surface_height(SPAWN_OUTPOST_POS[0], SPAWN_OUTPOST_POS[1])
            .max(SEA_LEVEL + 2) as f32;
        let campfire16 = Vec3::new(
            SPAWN_OUTPOST_POS[0] as f32 + 5.5,
            out_g16 + 1.8,
            SPAWN_OUTPOST_POS[1] as f32 + 6.5,
        );
        assert!(
            segment_is_clear_of_opaque(&world, cam16, campfire16, 0.90),
            "Shot 16 must maintain clear line of sight to Outpost campfire despite taller v5 birches (cam16={cam16:?})"
        );

        // Shot 19 Cathedral Birch Sky: ground-level view (+0.22..+0.30 upward pitch), >= 45% open cobalt
        // mackerel sky + clear sun corridor, ZERO trunks/leaves in central cone!
        let sun_19 = sun_direction_from_time_of_day(QA_SHOTS[18].time_of_day);
        let (cam19, yaw19, pitch19, focus19) = frame_birch_cathedral_sky(&world, sun_19);
        assert!(
            cam19.is_finite() && yaw19.is_finite() && pitch19.is_finite() && focus19.is_finite()
        );
        assert!(
            (0.22..=0.30).contains(&pitch19),
            "Shot 19 must look upward into birch cathedral sky (+0.22..+0.30, got {pitch19:.3})"
        );
        let g19 = find_local_ground_y(
            &world,
            cam19.x.floor() as i64,
            cam19.z.floor() as i64,
            world
                .generator
                .surface_height(cam19.x.floor() as i64, cam19.z.floor() as i64),
            8,
        )
        .expect("Shot 19 ground below camera") as f32;
        assert!(
            (cam19.y - (g19 + 1.0) - 1.75).abs() <= 0.35,
            "Shot 19 eye must sit near ground + 1.8m (eye_y={:.2}, ground_top={:.2})",
            cam19.y,
            g19 + 1.0
        );
        let dir19 = Vec3::new(
            yaw19.cos() * pitch19.cos(),
            pitch19.sin(),
            yaw19.sin() * pitch19.cos(),
        )
        .normalize();
        let (sky19, center_sky19) = measure_upper_sky_open_frac(&world, cam19, dir19, 48);
        assert!(
            sky19 >= 0.45 && center_sky19 >= 0.75,
            "Shot 19 must have >= 45% open cobalt sky and clear central sun corridor (sky={sky19:.2}, center={center_sky19:.2}, cam19={cam19:?})"
        );
        assert_eq!(
            (cam19, yaw19, pitch19, focus19),
            frame_birch_cathedral_sky(&world, sun_19)
        );

        // Shot 20 Gnarled Ancient Oak & Pale Elder Birch Meadow: ZERO water/sand in 1..=8m foreground,
        // unobstructed sightlines to both elder trees, AND open cobalt mackerel sky above!
        let sun_20 = sun_direction_from_time_of_day(QA_SHOTS[19].time_of_day);
        let (cam20, yaw20, pitch20, focus20) = frame_gnarled_oak_meadow(&world, sun_20);
        assert!(
            cam20.is_finite() && yaw20.is_finite() && pitch20.is_finite() && focus20.is_finite()
        );
        assert!(
            (0.10..=0.18).contains(&pitch20),
            "Shot 20 must use gentle upward pitch (+0.10..+0.18, got {pitch20:.3})"
        );
        let fwd20_xz = Vec3::new(yaw20.cos(), 0.0, yaw20.sin());
        let g20 = find_local_ground_y(
            &world,
            cam20.x.floor() as i64,
            cam20.z.floor() as i64,
            world
                .generator
                .surface_height(cam20.x.floor() as i64, cam20.z.floor() as i64),
            8,
        )
        .expect("Shot 20 meadow ground");
        assert!(
            !foreground_has_water_or_sand(&world, cam20, fwd20_xz, g20, 8, 4),
            "Shot 20 foreground (1..=8m) must be lush fern/bluebell meadow with ZERO water or beach sand (cam20={cam20:?})"
        );
        let dir20 = Vec3::new(
            yaw20.cos() * pitch20.cos(),
            pitch20.sin(),
            yaw20.sin() * pitch20.cos(),
        )
        .normalize();
        let (sky20, center_sky20) = measure_upper_sky_open_frac(&world, cam20, dir20, 44);
        assert!(
            center_sky20 >= 0.44 && sky20 >= 0.16,
            "Shot 20 must frame a clear cobalt mackerel sky window between canopies (sky20={sky20:.2}, center_sky20={center_sky20:.2}, cam20={cam20:?})"
        );
        let oak_g20 = world
            .generator
            .surface_height(SPAWN_ELDER_GROVE_POS[0], SPAWN_ELDER_GROVE_POS[1])
            .max(SEA_LEVEL + 2) as f32;
        let birch_g20 = world
            .generator
            .surface_height(SPAWN_ELDER_BIRCH_POS[0], SPAWN_ELDER_BIRCH_POS[1])
            .max(SEA_LEVEL + 2) as f32;
        let oak_bole20 = Vec3::new(
            SPAWN_ELDER_GROVE_POS[0] as f32 + 0.5,
            oak_g20 + 4.5,
            SPAWN_ELDER_GROVE_POS[1] as f32 + 0.5,
        );
        let birch_bole20 = Vec3::new(
            SPAWN_ELDER_BIRCH_POS[0] as f32 + 0.5,
            birch_g20 + 4.5,
            SPAWN_ELDER_BIRCH_POS[1] as f32 + 0.5,
        );
        let oak_d20 = (oak_bole20 - cam20).length().max(1.0);
        let birch_d20 = (birch_bole20 - cam20).length().max(1.0);
        let oak_end20 = ((oak_d20 - 3.6) / oak_d20).clamp(0.40, 0.85);
        let birch_end20 = ((birch_d20 - 3.6) / birch_d20).clamp(0.40, 0.85);
        assert!(
            segment_is_clear_of_blocking(&world, cam20, oak_bole20, oak_end20)
                && segment_is_clear_of_blocking(&world, cam20, birch_bole20, birch_end20),
            "Shot 20 must have clear sightlines to both Elder Oak & Elder Birch trunks (cam20={cam20:?})"
        );

        // Shot 21 Crater Lake & Grand Lakeside Stone Abbey: ZERO foreground leaves/trunks in 18m full FOV
        // (down to ry = -0.80) and unobstructed panoramic sightlines to lake, BOTH islets & Grand Abbey!
        let sun_21 = sun_direction_from_time_of_day(QA_SHOTS[20].time_of_day);
        let (cam21, yaw21, pitch21, focus21) = frame_crater_lake_abbey(&world, sun_21);
        assert!(
            cam21.is_finite() && yaw21.is_finite() && pitch21.is_finite() && focus21.is_finite()
        );
        assert!(
            cam21.y >= SEA_LEVEL as f32 + 22.0 && (-0.31..=-0.17).contains(&pitch21),
            "Shot 21 must be elevated panoramic aerial vista (cam21={cam21:?}, pitch21={pitch21:.3})"
        );
        let dir21 = Vec3::new(
            yaw21.cos() * pitch21.cos(),
            pitch21.sin(),
            yaw21.sin() * pitch21.cos(),
        )
        .normalize();
        assert_eq!(
            count_frustum_clearance_hits(&world, cam21, dir21, 18),
            0,
            "Shot 21 must have ZERO foreground leaves/trunks clipping the 18m full FOV down to ry=-0.80 (cam21={cam21:?})"
        );
        let lake_c21 = Vec3::new(
            SPAWN_CRATER_LAKE_POS[0] as f32 + 0.5,
            SEA_LEVEL as f32 + 2.0,
            SPAWN_CRATER_LAKE_POS[1] as f32 + 0.5,
        );
        let islet1_21 = Vec3::new(
            SPAWN_CRATER_LAKE_ISLETS[0][0] as f32 + 0.5,
            SEA_LEVEL as f32 + 5.5,
            SPAWN_CRATER_LAKE_ISLETS[0][1] as f32 + 0.5,
        );
        let islet2_21 = Vec3::new(
            SPAWN_CRATER_LAKE_ISLETS[1][0] as f32 + 0.5,
            SEA_LEVEL as f32 + 5.0,
            SPAWN_CRATER_LAKE_ISLETS[1][1] as f32 + 0.5,
        );
        let abbey_g21 = world
            .generator
            .surface_height(SPAWN_ABBEY_POS[0], SPAWN_ABBEY_POS[1])
            .max(SEA_LEVEL + 4) as f32;
        let abbey_w21 = Vec3::new(
            (SPAWN_ABBEY_POS[0] - 12) as f32 + 0.5,
            abbey_g21 + 11.0,
            SPAWN_ABBEY_POS[1] as f32 + 0.5,
        );
        let abbey_t21 = Vec3::new(
            (SPAWN_ABBEY_POS[0] + 8) as f32 + 0.5,
            abbey_g21 + 26.0,
            (SPAWN_ABBEY_POS[1] - 10) as f32 + 0.5,
        );
        for (name, pt) in [
            ("lake_c", lake_c21),
            ("islet1", islet1_21),
            ("islet2", islet2_21),
            ("abbey_west", abbey_w21),
            ("abbey_tower", abbey_t21),
        ] {
            let (pt_yaw, pt_pitch) = look_angles(cam21, pt);
            let dh = angle_diff_rad(pt_yaw, yaw21).abs();
            let dv = pt_pitch - pitch21;
            assert!(
                dh <= 0.68 && (-0.48..=0.36).contains(&dv),
                "Shot 21 landmark {name} must fit cleanly inside 16:9 FOV (dh={dh:.2}, dv={dv:.2}, cam21={cam21:?}, pitch21={pitch21:.2})"
            );
        }
        assert!(
            segment_is_clear_of_blocking(&world, cam21, lake_c21, 0.94)
                && segment_is_clear_of_blocking(&world, cam21, islet1_21, 0.88)
                && segment_is_clear_of_blocking(&world, cam21, islet2_21, 0.88)
                && segment_is_clear_of_blocking(&world, cam21, abbey_w21, 0.84),
            "Shot 21 must have unobstructed panoramic sightlines to Crater Lake, both islets & Grand Abbey (cam21={cam21:?})"
        );

        let _ = std::fs::remove_dir_all(&tmp_saves);
    }
}
