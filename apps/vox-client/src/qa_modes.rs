//! Modos automatizados de verificación en GPU real (Vulkan):
//! - `--capture-shots <dir>`: genera las 10 capturas PNG `1440×860` de QA visual de Vox v3
//!   (Ciudadela Gótica de 166 m, arroyo con flora 3D, arcos marinos costeros, badlands terrazados,
//!   pilares kársticos con pozas turquesa, lago cráter bioluminiscente RTGI, isométrico, nuevo menú ESC
//!   en 2 pasos y HUD minimalista) con horizontes 3-tier LOD y RTGI 2-bounce convergido.
//! - `--benchmark <frames>`: vuela suavemente en streaming infinito 3D y reporta boot ms, FPS, p50/p95/p99.

use std::path::Path;
use std::time::Instant;

use glam::Vec3;
use vox_core::{BiomeId, ChunkPos, GameSettings, GraphicsPreset, GraphicsSettings};
use vox_render::{
    CameraMode,
    camera::{DualCamera, sun_direction_from_time_of_day},
    egui_wgpu::ScreenDescriptor,
    renderer::{EguiRenderPayload, VoxRenderer},
};
use vox_ui::{HudState, PauseView, UiTelemetry, apply_vox_theme, draw_game_ui};
use vox_voxel::{CHUNK_SIZE, VoxelId};
use vox_worldgen::{SEA_LEVEL, WORLD_MAX_Y, locate_biome, structures::SPAWN_CITADEL_POS};

use crate::world_session::{WorldSession, fog_range_for_radius};

/// Frames de calentamiento por escena para que las 24,576 probes RTGI (`32×24×32`) converjan en 2 rebotes
/// completos (`98 frames × 512 probes/frame = 50,176` actualizaciones > `2 × 24,576`).
const RTGI_WARMUP_FRAMES: u32 = 98;
/// Radios 3-tier de carga síncrona en modo High/RTGI QA: Full `r <= 4` (576 m), LOD2 `5..=7`, LOD4 `8..=10` (1.3 km diámetro!).
const QA_HIGH_FULL_RADIUS: i32 = 4;
const QA_HIGH_LOD2_RADIUS: i32 = 7;
const QA_HIGH_LOD4_RADIUS: i32 = 10;
/// Radios 3-tier de carga síncrona en modo Low QA (espejo fiel del preset Low real: `rd = 5, extra = 0`).
const QA_LOW_FULL_RADIUS: i32 = 2;
const QA_LOW_LOD2_RADIUS: i32 = 5;
const QA_LOW_LOD4_RADIUS: i32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShotOverlay {
    None,
    EscPauseMenu,
    EscSettingsSimple,
    LiveHud,
}

struct ShotSpec {
    filename: &'static str,
    label: &'static str,
    time_of_day: f32,
    camera_mode: CameraMode,
    overlay: ShotOverlay,
    target: ShotTarget,
}

enum ShotTarget {
    CitadelSpireValley,
    ForestCreekCloseup,
    CoastalSeaArches,
    TerracedRedBadlands,
    KarstCliffPools,
    CraterMushroomsRtgi,
    IsometricCitadel,
    BirchForestGameplay,
}

const QA_SHOTS: &[ShotSpec] = &[
    ShotSpec {
        filename: "01_citadel_spire_valley.png",
        label: "Grand Gothic Citadel Spire (The Lift) + Winding Valley River & Sunbeams",
        time_of_day: 16.75,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::CitadelSpireValley,
    },
    ShotSpec {
        filename: "02_forest_creek_closeup.png",
        label: "Mossy Forest Creek Close-Up + 3D Crossed Grass, Daisies, Wildflowers & Feathery Canopy",
        time_of_day: 9.4,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::ForestCreekCloseup,
    },
    ShotSpec {
        filename: "03_coastal_sea_arches.png",
        label: "Stratified Coastal Cliffs, Hollow Sea Arches, Sea Stacks & Ocean Wave Streaks",
        time_of_day: 13.8,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::CoastalSeaArches,
    },
    ShotSpec {
        filename: "04_terraced_red_badlands.png",
        label: "Stepped Contour-Terraced Crimson Badlands, Monolith Pillars & Warm Dusk Shadows",
        time_of_day: 17.0,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::TerracedRedBadlands,
    },
    ShotSpec {
        filename: "05_karst_cliff_pools.png",
        label: "200m Stratified Karst Pillars, Elevated Turquoise Cliff-Top Pools & Misty Canyon",
        time_of_day: 10.6,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::KarstCliffPools,
    },
    ShotSpec {
        filename: "06_crater_mushrooms_rtgi.png",
        label: "Crater Lake & Glowing Royal-Purple/Cyan Giant Mushrooms (2-Bounce RTGI + Bloom)",
        time_of_day: 19.35,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::CraterMushroomsRtgi,
    },
    ShotSpec {
        filename: "07_isometric_citadel.png",
        label: "Isometric Diorama — Grand Gothic Citadel Spire, River Valley & Long DDA Shadows",
        time_of_day: 16.85,
        camera_mode: CameraMode::Isometric,
        overlay: ShotOverlay::None,
        target: ShotTarget::IsometricCitadel,
    },
    ShotSpec {
        filename: "08_esc_pause_menu.png",
        label: "Simplified 2-Step ESC Pause Card (PauseView::Menu) Over Live Citadel Vista",
        time_of_day: 16.75,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::EscPauseMenu,
        target: ShotTarget::CitadelSpireValley,
    },
    ShotSpec {
        filename: "09_esc_settings_simple.png",
        label: "Simplified ESC Settings View (3 Quality Cards + Essential Sliders)",
        time_of_day: 16.75,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::EscSettingsSimple,
        target: ShotTarget::CitadelSpireValley,
    },
    ShotSpec {
        filename: "10_hud_live_gameplay.png",
        label: "Minimalist HUD + Sleek 3D-Icon Carved-Oak Hotbar in Sunlit Branching Birch Forest",
        time_of_day: 8.6,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::LiveHud,
        target: ShotTarget::BirchForestGameplay,
    },
];

/// Ejecuta la suite completa de 10 capturas PNG `1440×860` en GPU Vulkan real.
/// Cuando `preserve_low_preset` es `true` (p. ej. `--preset low --capture-shots`), conserva los
/// ajustes de bajo consumo (sin RTGI, sin sombras DDA, sin Brickmap, sin god-rays, MSAA 1x).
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
        "[CAPTURE SHOTS] Iniciando suite v3 de {} capturas ({}×{}) en {} ({}) | modo={} | LOD={}/{}/{} -> {}",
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
    let warmup_frames = if preserve_low_preset {
        qa_settings.graphics = GraphicsSettings::from_preset(GraphicsPreset::Low);
        world.set_brickmap_enabled(false, Vec3::ZERO);
        4u32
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
        qa_settings.graphics.msaa_samples = 4;
        qa_settings.graphics.bloom_intensity = qa_settings.graphics.bloom_intensity.max(0.35);
        qa_settings.graphics.probe_updates_per_frame = 512;
        qa_settings.graphics.render_distance_chunks =
            qa_settings.graphics.render_distance_chunks.max(9);
        world.set_brickmap_enabled(true, Vec3::ZERO);
        RTGI_WARMUP_FRAMES
    };
    qa_settings = qa_settings.sanitized();
    renderer.apply_settings(&qa_settings.graphics);
    world.set_render_distance(qa_settings.graphics.render_distance_chunks);

    let mut camera = DualCamera::new(Vec3::ZERO);
    camera.set_fov_deg(qa_settings.graphics.fov_deg);

    // Recordar último centro cargado para reutilizar el valle de la Ciudadela en shots 01/02 y 07/08/09/10
    let mut last_loaded_spawn = false;
    let spawn_anchor = Vec3::new(
        SPAWN_CITADEL_POS[0] as f32 - 32.0,
        72.0,
        SPAWN_CITADEL_POS[1] as f32 + 32.0,
    );

    for (idx, shot) in QA_SHOTS.iter().enumerate() {
        let shot_start = Instant::now();
        let sun_dir = sun_direction_from_time_of_day(shot.time_of_day);
        let mut iso_zoom = 138.0_f32;
        let mut iso_yaw = std::f32::consts::FRAC_PI_4;

        let (cam_pos, yaw, pitch, focus_biome) = match shot.target {
            ShotTarget::CitadelSpireValley => {
                if !last_loaded_spawn {
                    world.reload_around_with_lod(spawn_anchor, full_r, lod2_r, lod4_r, renderer);
                    last_loaded_spawn = true;
                }
                let (pos, y, p) = frame_citadel_spire_valley(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest)
            }
            ShotTarget::ForestCreekCloseup => {
                if !last_loaded_spawn {
                    world.reload_around_with_lod(spawn_anchor, full_r, lod2_r, lod4_r, renderer);
                    last_loaded_spawn = true;
                }
                let (pos, y, p) = frame_forest_creek_closeup(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest)
            }
            ShotTarget::CoastalSeaArches => {
                last_loaded_spawn = false;
                let [bx, bz] = locate_biome(world.seed, [0, 0], BiomeId::CoastalSeaArches);
                let anchor = Vec3::new(bx as f32 + 0.5, 68.0, bz as f32 + 0.5);
                world.reload_around_with_lod(anchor, full_r, lod2_r, lod4_r, renderer);
                let (pos, y, p) = frame_coastal_sea_arches(world, bx, bz, sun_dir);
                (pos, y, p, BiomeId::CoastalSeaArches)
            }
            ShotTarget::TerracedRedBadlands => {
                last_loaded_spawn = false;
                let [bx, bz] = locate_biome(world.seed, [0, 0], BiomeId::StratifiedRedCanyon);
                let gy = world.generator.spawn_height(bx, bz) as f32;
                let anchor = Vec3::new(bx as f32 + 0.5, gy + 30.0, bz as f32 + 0.5);
                world.reload_around_with_lod(anchor, full_r, lod2_r, lod4_r, renderer);
                let (pos, y, p) = frame_terraced_red_badlands(world, bx, bz, sun_dir);
                (pos, y, p, BiomeId::StratifiedRedCanyon)
            }
            ShotTarget::KarstCliffPools => {
                last_loaded_spawn = false;
                let [bx, bz] = locate_biome(world.seed, [0, 0], BiomeId::ShatteredSkyPillars);
                let gy = world.generator.spawn_height(bx, bz) as f32;
                let anchor = Vec3::new(bx as f32 + 0.5, gy.max(120.0), bz as f32 + 0.5);
                world.reload_around_with_lod(anchor, full_r, lod2_r, lod4_r, renderer);
                let (pos, y, p) = frame_karst_cliff_pools(world, bx, bz, sun_dir);
                (pos, y, p, BiomeId::ShatteredSkyPillars)
            }
            ShotTarget::CraterMushroomsRtgi => {
                last_loaded_spawn = false;
                let [bx, bz] =
                    locate_biome(world.seed, [0, 0], BiomeId::BioluminescentMushroomForest);
                let gy = world.generator.spawn_height(bx, bz) as f32;
                let anchor = Vec3::new(bx as f32 + 0.5, gy.max(60.0), bz as f32 + 0.5);
                world.reload_around_with_lod(anchor, full_r, lod2_r, lod4_r, renderer);
                let (pos, y, p) = frame_crater_mushrooms_rtgi(world, bx, bz);
                (pos, y, p, BiomeId::BioluminescentMushroomForest)
            }
            ShotTarget::IsometricCitadel => {
                if !last_loaded_spawn {
                    world.reload_around_with_lod(spawn_anchor, full_r, lod2_r, lod4_r, renderer);
                    last_loaded_spawn = true;
                }
                let (iso_focus, zoom, iyaw) = frame_isometric_citadel(world);
                iso_zoom = zoom;
                iso_yaw = iyaw;
                (iso_focus, -0.75, -0.2, BiomeId::BirchWhisperForest)
            }
            ShotTarget::BirchForestGameplay => {
                if !last_loaded_spawn {
                    world.reload_around_with_lod(spawn_anchor, full_r, lod2_r, lod4_r, renderer);
                    last_loaded_spawn = true;
                }
                let (pos, y, p) = frame_birch_gameplay_shot(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest)
            }
        };

        camera.mode = shot.camera_mode;
        camera.position = cam_pos;
        camera.yaw = yaw;
        camera.pitch = pitch;
        camera.iso_zoom = iso_zoom;
        camera.iso_yaw = iso_yaw;

        // Recentrar el brickmap 192m exacto en la toma (centrado en la Ciudadela en tomas de valle/isométrico)
        if world.is_brickmap_enabled() {
            let bm_focus = match shot.target {
                ShotTarget::CitadelSpireValley | ShotTarget::IsometricCitadel => Vec3::new(
                    cam_pos.x * 0.35 + SPAWN_CITADEL_POS[0] as f32 * 0.65,
                    cam_pos.y.max(88.0),
                    cam_pos.z * 0.35 + SPAWN_CITADEL_POS[1] as f32 * 0.65,
                ),
                _ => cam_pos,
            };
            world.rebuild_and_upload_brickmap(bm_focus, renderer);
            renderer.invalidate_all_probes();
        }
        renderer.clear_debug_lines();

        let fog_range = fog_range_for_radius(lod4_r);

        // Calentar Probe RTGI (98 frames × 512 probes = 50,176 actualizaciones -> 2 rebotes 100% convergidos!)
        let mut last_stats = vox_render::RenderStats::default();
        for f in 0..warmup_frames {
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
            ui_settings.gameplay.show_debug_hud = false;

            let mut hud = HudState {
                camera_mode: camera.mode,
                selected_slot: 1, // Lush Grass resaltado en la hotbar
                ..HudState::default()
            };
            match shot.overlay {
                ShotOverlay::EscPauseMenu => hud.open_pause(PauseView::Menu),
                ShotOverlay::EscSettingsSimple => {
                    hud.open_pause(PauseView::Settings);
                    hud.advanced_settings_open = false;
                }
                ShotOverlay::LiveHud | ShotOverlay::None => {}
            }
            apply_vox_theme(egui_ctx);
            hud.theme_applied = true;

            let telemetry = UiTelemetry {
                fps: 228.0,
                frame_time_ms: 4.38,
                frame_history: vec![4.2, 4.4, 4.3, 4.5, 4.35, 4.4, 4.32, 4.38, 4.42, 4.36],
                gpu_name: renderer.adapter_info.name.clone(),
                gpu_backend: renderer.adapter_info.backend.clone(),
                loaded_chunks: last_stats.loaded_chunks,
                visible_chunks: last_stats.visible_chunks,
                drawn_quads: last_stats.drawn_quads,
                probes_updated: last_stats.probes_updated_this_frame,
                player_pos: cam_pos.to_array(),
                speed_mps: if shot.overlay == ShotOverlay::LiveHud {
                    6.2
                } else {
                    0.0
                },
                current_biome: focus_biome,
                target_voxel: if shot.overlay == ShotOverlay::LiveHud {
                    Some(VoxelId::BIRCH_LOG)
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

            // Pasada 1: sube el atlas de fuentes e iconos 3D pixel-art de `vox-ui` y asienta layouts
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

            // Pasada 2: layout asentado y texturas 3D cargadas en VRAM -> captura PNG exacta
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
            "[CAPTURE {}/{}] {} ({}) | {:.0} ms | Cam=({:.1},{:.1},{:.1}) | Chunks vis: {} | Quads: {} | Probes/f: {}",
            idx + 1,
            QA_SHOTS.len(),
            shot.filename,
            shot.label,
            shot_start.elapsed().as_secs_f64() * 1000.0,
            cam_pos.x,
            cam_pos.y,
            cam_pos.z,
            last_stats.visible_chunks,
            last_stats.drawn_quads,
            last_stats.probes_updated_this_frame
        );
    }

    tracing::info!(
        "[CAPTURE SHOTS OK] {} PNGs guardados en {} ({:.2} s totales)",
        QA_SHOTS.len(),
        out_dir.display(),
        suite_start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Orden determinista de las claves de chunks cargados (evita deriva aleatoria de `HashMap`).
fn sorted_chunk_keys(world: &WorldSession) -> Vec<ChunkPos> {
    let mut keys: Vec<ChunkPos> = world.chunks.keys().copied().collect();
    keys.sort_unstable_by_key(|p| (p.0.x, p.0.y, p.0.z));
    keys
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
                ) {
                    top_y = top_y.max(wy);
                    break;
                }
            }
        }
    }
    (ground, top_y)
}

/// Shot 01: Mirador elevado despejado sobre el valle encuadrando los 166 m completos de la Gran
/// Ciudadela Gótica ("The Lift") desde su base/río hasta su corona fracturada (0 árboles tapando!).
fn frame_citadel_spire_valley(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let cx = SPAWN_CITADEL_POS[0];
    let cz = SPAWN_CITADEL_POS[1];
    let (ground, top_y) = find_citadel_spire_bounds(world);

    // Apuntar al centro geométrico vertical de la torre para que base + río + corona quepan enteros en FOV 72°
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

            // Elevación bien por encima de las copas del bosque (44..74 m sobre el suelo) para vistas 100% limpias!
            for &elev in &[44.0_f32, 58.0, 74.0] {
                let raw_y = (local_ground + elev)
                    .max(ground as f32 + 42.0)
                    .clamp(94.0, 154.0);
                let candidate = nudge_into_clear_air(world, Vec3::new(px, raw_y, pz));

                let dir_spire = (spire_aim - candidate).normalize_or_zero();
                let right = dir_spire.cross(Vec3::Y).normalize_or_zero();
                // Regla de tercios: aguja majestuosa a un lado, río serpenteante y valle de abedules al otro
                let target = spire_aim - right * 14.0 - Vec3::new(0.0, 4.0, 0.0);
                let dir = (target - candidate).normalize_or_zero();

                // Exigir 28 m frontales 100% libres de copas/troncos (nunca un árbol cortando el primer plano!)
                if count_frustum_edge_hits(world, candidate, dir, 28) > 0 {
                    continue;
                }

                // Verificar línea de vista limpia desde la base arruinada hasta la corona fracturada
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

                // Premiar presencia del río serpenteante y el valle boscoso entre cámara y Ciudadela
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

                // Bonus por mirar desde el cuadrante SW/S (río serpenteando frente a la fachada con arcos y cola de ruinas!)
                let sw_bonus = if candidate.x < spire_aim.x && candidate.z > spire_aim.z {
                    24.0
                } else {
                    0.0
                };

                // Luz dorada cruzada / semi-contraluz suave para rayos volumétricos y relieve en los arcos góticos
                let sun_dot = fwd_xz.dot(sun_xz);
                let light_score = if (-0.45..=0.60).contains(&sun_dot) {
                    32.0 - (sun_dot - 0.15).abs() * 32.0
                } else {
                    -18.0
                };

                let dist_ideal = 158.0_f32;
                let dist_penalty = ((candidate - spire_aim).length() - dist_ideal).abs() * 0.22;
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

/// Shot 02: Vista a ras de orilla/arroyo mirando ESTRICTAMENTE a lo largo del canal del arroyo
/// cristalino rodeado por ambos lados de pasto verde, margaritas blancas 3D, flores azules,
/// troncos ramificados de abedul/roble y copas plumosas con rayos de sol filtrados (Imagen 6!).
fn frame_forest_creek_closeup(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = Vec3::new(-8.5, (SEA_LEVEL + 4) as f32, 16.5);
    let mut best_target = best_cam + Vec3::new(0.0, -1.5, 22.0);
    let mut best_score = f32::NEG_INFINITY;

    // Candidatos con tangente analítica exacta a lo largo del arroyo tributario (`x_creek(z)`)
    // y el río principal del valle (`z_main(x)`), donde las orillas son praderas musgosas con flores 3D!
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

        // Confirmar agua abierta en el centro del arroyo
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

        // Probar alturas ligeramente elevadas sobre el agua (+2.8..+4.6 m) para mirar hacia abajo a lo largo
        // del arroyo y lucir el agua brillante + orillas verdes floridas a ambos lados (nunca un muro de piedra!)
        for &(cam_h, pitch_y) in &[(2.8_f32, -0.14_f32), (3.8, -0.18), (4.8, -0.21)] {
            let eye = Vec3::new(wx as f32 + 0.5, wy as f32 + cam_h, wz as f32 + 0.5);
            let dir = Vec3::new(axis_xz.x, pitch_y, axis_xz.z).normalize();
            let right_xz = Vec3::new(-axis_xz.z, 0.0, axis_xz.x).normalize_or_zero();

            // Exigir 10 m frontales 100% libres de paredes, troncos u hojas pegadas a la lente!
            if count_frustum_edge_hits(world, eye, dir, 10) > 0 {
                continue;
            }

            // Verificar que el pasillo central a lo largo del eje del arroyo (4..28 m) sea 100% abierto (0 muros!)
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

                // Rechazar inmediatamente si una curva del arroyo pone una pared sólida en frente!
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

                // Contar agua visible a lo largo de la línea central del arroyo
                let has_water_center = (-1..=1).any(|o| {
                    let sx = (eye.x + axis_xz.x * d + right_xz.x * o as f32).floor() as i64;
                    let sz = (eye.z + axis_xz.z * d + right_xz.z * o as f32).floor() as i64;
                    world.get_voxel_world(sx, wy, sz).is_water()
                });
                if has_water_center {
                    center_water += if step <= 18 { 3.5 } else { 1.5 };
                }

                // Inspeccionar ambas orillas (±2..±8 m): premiar pasto verde, margaritas blancas, flores azules y abedules;
                // penalizar fuertemente muros altos de piedra gris (`STONE` / `SLATE` / `GRAVEL`)!
                let near_w = if step <= 16 { 2.0 } else { 0.85 };
                for &side in &[-7.5_f32, -5.0, -3.0, 3.0, 5.0, 7.5] {
                    let bx = (eye.x + axis_xz.x * d + right_xz.x * side).floor() as i64;
                    let bz = (eye.z + axis_xz.z * d + right_xz.z * side).floor() as i64;

                    // Penalizar acantilados de piedra desnuda pegados al arroyo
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
                            VoxelId::BIRCH_LOG | VoxelId::OAK_LOG | VoxelId::LEAVES_BIRCH | VoxelId::LEAVES_GOLD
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

/// Shot 03: Vista elevada sobre la bahía turquesa abierta encuadrando un arco marino hueco real,
/// acantilados costeros estratificados, pilares cilíndricos mar adentro y oleaje blanco (Imagen 4!).
fn frame_coastal_sea_arches(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32) {
    let mut arch_hits: Vec<Vec3> = Vec::new();
    let mut sea_stack_hits: Vec<Vec3> = Vec::new();
    let mut cliff_coast_hits: Vec<Vec3> = Vec::new();

    for dz in (-160..=160).step_by(4) {
        for dx in (-160..=160).step_by(4) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            if world.get_voxel_world(wx, SEA_LEVEL, wz).is_water() {
                let air_above = !world.get_voxel_world(wx, SEA_LEVEL + 3, wz).is_opaque()
                    && !world.get_voxel_world(wx, SEA_LEVEL + 5, wz).is_opaque();
                if air_above {
                    for wy in (SEA_LEVEL + 8)..=(SEA_LEVEL + 36) {
                        if world.get_voxel_world(wx, wy, wz).is_opaque() {
                            arch_hits.push(Vec3::new(
                                wx as f32 + 0.5,
                                (SEA_LEVEL + 9) as f32,
                                wz as f32 + 0.5,
                            ));
                            break;
                        }
                    }
                }
            } else {
                let Some(gy) = find_surface_solid_y(world, wx, wz) else {
                    continue;
                };
                let ocean_sides = [(12, 0), (-12, 0), (0, 12), (0, -12)]
                    .iter()
                    .filter(|&&(ox, oz)| world.get_voxel_world(wx + ox, SEA_LEVEL, wz + oz).is_water())
                    .count();
                if ocean_sides >= 3 && (SEA_LEVEL + 4..=SEA_LEVEL + 26).contains(&gy) {
                    sea_stack_hits.push(Vec3::new(wx as f32 + 0.5, (SEA_LEVEL + 8) as f32, wz as f32 + 0.5));
                } else if ocean_sides >= 1 && gy >= SEA_LEVEL + 16 {
                    cliff_coast_hits.push(Vec3::new(wx as f32 + 0.5, (SEA_LEVEL + 12) as f32, wz as f32 + 0.5));
                }
            }
        }
    }

    let target = if !arch_hits.is_empty() {
        let mut best = arch_hits[0];
        let mut best_score = f32::NEG_INFINITY;
        for cand in &arch_hits {
            let arch_cnt = arch_hits
                .iter()
                .filter(|p| p.distance_squared(*cand) < 400.0)
                .count() as f32;
            let nearby_stacks = sea_stack_hits
                .iter()
                .filter(|p| p.distance_squared(*cand) < 2500.0)
                .count() as f32;
            let score = arch_cnt * 2.0 + nearby_stacks * 1.5;
            if score > best_score {
                best_score = score;
                best = *cand;
            }
        }
        best
    } else if !cliff_coast_hits.is_empty() {
        cliff_coast_hits[cliff_coast_hits.len() / 2]
    } else {
        Vec3::new(center_x as f32 + 0.5, (SEA_LEVEL + 12) as f32, center_z as f32 + 0.5)
    };

    // Colocar cámara mar adentro sobre bahía abierta (32..46 m sobre SEA_LEVEL) mirando 3/4 al arco + promontorio + pilares
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = nudge_into_clear_air(world, target + Vec3::new(-58.0, 34.0, 58.0));
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..24 {
        let ang = (i as f32) * (std::f32::consts::TAU / 24.0);
        for &dist in &[56.0_f32, 72.0, 88.0] {
            for &cam_h in &[32.0_f32, 42.0] {
                let candidate = nudge_into_clear_air(
                    world,
                    Vec3::new(
                        target.x + ang.cos() * dist,
                        SEA_LEVEL as f32 + cam_h,
                        target.z + ang.sin() * dist,
                    ),
                );
                let dir = (target - candidate).normalize_or_zero();
                if count_frustum_edge_hits(world, candidate, dir, 18) > 0 {
                    continue;
                }

                // Medir cuánta bahía turquesa abierta rodea la cámara y se ve en primer plano
                let mut bay_water = 0.0_f32;
                let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                let right_xz = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
                for &d in &[0.0_f32, 16.0, 32.0, 48.0] {
                    for &s in &[-24.0_f32, 0.0, 24.0] {
                        let sx = (candidate.x + fwd_xz.x * d + right_xz.x * s).round() as i64;
                        let sz = (candidate.z + fwd_xz.z * d + right_xz.z * s).round() as i64;
                        if world.get_voxel_world(sx, SEA_LEVEL, sz).is_water() {
                            bay_water += 3.5;
                        }
                    }
                }

                let mut clear = 0.0_f32;
                let total_d = (target - candidate).length();
                for s in 1..16 {
                    let p = candidate + dir * (total_d * (s as f32 / 16.0));
                    if !world
                        .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
                        .is_opaque()
                    {
                        clear += 2.2;
                    }
                }
                let light_bonus = (1.0 - (fwd_xz.dot(sun_xz) + 0.25).abs()).max(0.0) * 14.0;
                let score = clear + bay_water + light_bonus;
                if score > best_score {
                    best_score = score;
                    best_cam = candidate;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, target);
    (best_cam, yaw, pitch.clamp(-0.54, -0.18))
}

/// Shot 04: Panorámica aérea oblicua sobre colinas badlands carmesí terrazadas de contorno suave,
/// pilares monolíticos oscuros de basalto y sombras cálidas rasantes del atardecer (Imagen 8!).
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

            // Contar densidad de terrazas carmesí y pilares monolíticos oscuros alrededor
            let mut pillar_bonus = 0.0_f32;
            let mut crimson_purity = 0.0_f32;
            for pz in (-32..=32).step_by(8) {
                for px in (-32..=32).step_by(8) {
                    if world.generator.sample_biome(wx + px, wz + pz) == BiomeId::StratifiedRedCanyon {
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
            // Luz rasante lateral al atardecer para esculpir sombras largas en cada terraza escalonada!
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

/// Shot 05: Mirador elevado sobre las pozas turquesa encajadas en bordes de piedra de los pilares
/// kársticos de 180-200 m con cañones neblinosos extendiéndose hacia el horizonte (Imagen 5!).
fn frame_karst_cliff_pools(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    sun_dir: Vec3,
) -> (Vec3, f32, f32) {
    let mut elevated_pools: Vec<Vec3> = Vec::new();
    let cs = CHUNK_SIZE as i64;
    for cpos in sorted_chunk_keys(world) {
        if cpos.0.y < 1 {
            continue;
        }
        let Some(chunk) = world.chunks.get(&cpos) else {
            continue;
        };
        let base_x = cpos.0.x as i64 * cs;
        let base_y = cpos.0.y as i64 * cs;
        let base_z = cpos.0.z as i64 * cs;
        if (base_x + 32 - center_x).abs() > 176 || (base_z + 32 - center_z).abs() > 176 {
            continue;
        }
        for ly in (0..CHUNK_SIZE).step_by(2) {
            let wy = base_y + ly as i64;
            if wy < SEA_LEVEL + 42 {
                continue;
            }
            for lz in (0..CHUNK_SIZE).step_by(2) {
                for lx in (0..CHUNK_SIZE).step_by(2) {
                    if chunk.get(lx, ly, lz).is_water() {
                        elevated_pools.push(Vec3::new(
                            (base_x + lx as i64) as f32 + 0.5,
                            wy as f32 + 0.5,
                            (base_z + lz as i64) as f32 + 0.5,
                        ));
                    }
                }
            }
        }
    }

    let target = if !elevated_pools.is_empty() {
        let stride = (elevated_pools.len() / 64).max(1);
        let mut best = elevated_pools[0];
        let mut best_score = f32::NEG_INFINITY;
        for cand in elevated_pools.iter().step_by(stride) {
            let near_pool = elevated_pools
                .iter()
                .filter(|p| p.distance_squared(*cand) < 1600.0)
                .count() as f32;
            let score = near_pool * 1.4 + cand.y * 0.35;
            if score > best_score {
                best_score = score;
                best = *cand;
            }
        }
        best
    } else {
        find_highest_relief_target(world, center_x, center_z, BiomeId::ShatteredSkyPillars)
            .unwrap_or_else(|| fallback_surface_target(world, center_x, center_z))
    };

    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let mut best_cam = nudge_into_clear_air(world, target + Vec3::new(-62.0, 36.0, 62.0));
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..24 {
        let ang = (i as f32) * (std::f32::consts::TAU / 24.0);
        for &dist in &[54.0_f32, 72.0, 92.0] {
            let candidate = nudge_into_clear_air(
                world,
                Vec3::new(
                    target.x + ang.cos() * dist,
                    (target.y + 34.0).clamp(118.0, 260.0),
                    target.z + ang.sin() * dist,
                ),
            );
            let aim = target - Vec3::new(0.0, 10.0, 0.0);
            let dir = (aim - candidate).normalize_or_zero();
            if count_frustum_edge_hits(world, candidate, dir, 18) > 0 {
                continue;
            }

            let mut clear = 0.0_f32;
            let total_d = (target - candidate).length();
            for s in 1..14 {
                let p = candidate + dir * (total_d * (s as f32 / 14.0));
                if !world
                    .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
                    .is_opaque()
                {
                    clear += 2.2;
                }
            }
            // Premiar cañón kárstico neblinoso detrás de las pozas (profundidad épica estilo Imagen 5!)
            let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
            let mut canyon_drop = 0.0_f32;
            for &beyond in &[40.0_f32, 85.0, 135.0, 185.0] {
                let bx = (target.x + fwd_xz.x * beyond).round() as i64;
                let bz = (target.z + fwd_xz.z * beyond).round() as i64;
                let bh = world.generator.surface_height(bx, bz) as f32;
                if bh < target.y - 24.0 {
                    canyon_drop += 8.5;
                }
            }
            let light_bonus = (1.0 - (fwd_xz.dot(sun_xz) + 0.1).abs()).max(0.0) * 14.0;
            let score = clear + canyon_drop + light_bonus;
            if score > best_score {
                best_score = score;
                best_cam = candidate;
            }
        }
    }

    let aim = target - Vec3::new(0.0, 10.0, 0.0);
    let (yaw, pitch) = look_angles(best_cam, aim);
    (best_cam, yaw, pitch.clamp(-0.56, -0.20))
}

/// Shot 06: Crepúsculo sobre el lago cráter y orilla arenosa con hongos gigantes de sombrero púrpura
/// oscuro y branquias cian luminosas en primer plano + RTGI 2-bounce y Bloom (Imagen 7!).
fn frame_crater_mushrooms_rtgi(world: &WorldSession, center_x: i64, center_z: i64) -> (Vec3, f32, f32) {
    let wanted = &[VoxelId::GLOW_MUSHROOM_CYAN, VoxelId::GLOW_MUSHROOM_MAGENTA];
    // Buscar hongos bioluminiscentes situados JUNTO al lago cráter y playa blanca
    let mut target = find_emissive_rock_cluster(world, center_x, center_z, wanted)
        .or_else(|| find_densest_voxel_cluster(world, center_x, center_z, wanted))
        .unwrap_or_else(|| fallback_surface_target(world, center_x, center_z));

    // Refinar hacia un grupo de hongos cercano a `WATER` + `SAND` del lago cráter si existe
    let mut crater_shrooms: Vec<Vec3> = Vec::new();
    let cs = CHUNK_SIZE as i64;
    for cpos in sorted_chunk_keys(world) {
        if cpos.0.y < 0 {
            continue;
        }
        let Some(chunk) = world.chunks.get(&cpos) else {
            continue;
        };
        let base_x = cpos.0.x as i64 * cs;
        let base_y = cpos.0.y as i64 * cs;
        let base_z = cpos.0.z as i64 * cs;
        if (base_x + 32 - center_x).abs() > 160 || (base_z + 32 - center_z).abs() > 160 {
            continue;
        }
        for ly in (0..CHUNK_SIZE).step_by(2) {
            for lz in (0..CHUNK_SIZE).step_by(2) {
                for lx in (0..CHUNK_SIZE).step_by(2) {
                    let v = chunk.get(lx, ly, lz);
                    if matches!(v, VoxelId::GLOW_MUSHROOM_MAGENTA | VoxelId::GLOW_MUSHROOM_CYAN) {
                        crater_shrooms.push(Vec3::new(
                            (base_x + lx as i64) as f32 + 0.5,
                            (base_y + ly as i64) as f32 + 0.5,
                            (base_z + lz as i64) as f32 + 0.5,
                        ));
                    }
                }
            }
        }
    }
    if !crater_shrooms.is_empty() {
        let stride = (crater_shrooms.len() / 64).max(1);
        let mut best_lake_score = f32::NEG_INFINITY;
        for cand in crater_shrooms.iter().step_by(stride) {
            let peers = crater_shrooms
                .iter()
                .filter(|p| p.distance_squared(*cand) < 400.0)
                .count() as f32;
            let mut lake_near = 0.0_f32;
            for dz in (-44..=44).step_by(11) {
                for dx in (-44..=44).step_by(11) {
                    let sx = cand.x.floor() as i64 + dx;
                    let sz = cand.z.floor() as i64 + dz;
                    if world.get_voxel_world(sx, SEA_LEVEL, sz).is_water() {
                        lake_near += 3.0;
                    } else if matches!(
                        world.get_voxel_world(sx, SEA_LEVEL + 1, sz),
                        VoxelId::SAND | VoxelId::LIMESTONE
                    ) {
                        lake_near += 1.5;
                    }
                }
            }
            let sc = peers * 1.6 + lake_near.min(54.0);
            if sc > best_lake_score {
                best_lake_score = sc;
                target = *cand;
            }
        }
    }

    let aim = target + Vec3::new(0.0, -3.0, 0.0);
    let mut best_cam = nudge_into_clear_air(world, target + Vec3::new(-30.0, 18.0, 30.0));
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..24 {
        let ang = (i as f32) * (std::f32::consts::TAU / 24.0) + 0.15;
        for &(dist, elev) in &[(28.0_f32, 16.0_f32), (40.0, 24.0), (52.0, 30.0)] {
            let candidate = nudge_into_clear_air(
                world,
                target + Vec3::new(ang.cos() * dist, elev, ang.sin() * dist),
            );
            let dir = (aim - candidate).normalize_or_zero();
            if count_frustum_edge_hits(world, candidate, dir, 12) > 0 {
                continue;
            }

            let mut clear = 0.0_f32;
            let total_d = (target - candidate).length();
            for s in 1..14 {
                let p = candidate + dir * (total_d * (s as f32 / 14.0));
                if !world
                    .get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64)
                    .is_opaque()
                {
                    clear += 2.0;
                }
            }

            // Premiar ángulo donde hongos brillan en primer plano y el lago cráter + playa se abren detrás!
            let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
            let mut lake_and_shore = 0.0_f32;
            for &d in &[28.0_f32, 48.0, 72.0, 96.0] {
                let sx = (candidate.x + fwd_xz.x * d).round() as i64;
                let sz = (candidate.z + fwd_xz.z * d).round() as i64;
                if world.get_voxel_world(sx, SEA_LEVEL, sz).is_water() {
                    lake_and_shore += 9.0;
                }
                if matches!(
                    world.get_voxel_world(sx, SEA_LEVEL + 1, sz),
                    VoxelId::SAND | VoxelId::LIMESTONE
                ) {
                    lake_and_shore += 3.0;
                }
            }
            // Verificar hongos visibles en primer plano (entre cámara y objetivo)
            let mut fg_shrooms = 0.0_f32;
            for &d in &[12.0_f32, 22.0, 32.0] {
                let sx = (candidate.x + fwd_xz.x * d).round() as i64;
                let sz = (candidate.z + fwd_xz.z * d).round() as i64;
                for dy in -4..=14 {
                    if matches!(
                        world.get_voxel_world(sx, SEA_LEVEL + dy, sz),
                        VoxelId::GLOW_MUSHROOM_CYAN | VoxelId::GLOW_MUSHROOM_MAGENTA
                    ) {
                        fg_shrooms += 3.5;
                    }
                }
            }

            let score = clear + lake_and_shore.min(54.0) + fg_shrooms.min(36.0);
            if score > best_score {
                best_score = score;
                best_cam = candidate;
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, aim);
    (best_cam, yaw, pitch.clamp(-0.54, -0.14))
}

/// Shot 07: Encuadre Isométrico estilo `@jj3maj` (Imagen 1) centrando la Ciudadela Gótica de 166 m,
/// su cola de ruinas caídas, el río serpenteante y los bosques ramificados con sombras diagonales largas.
fn frame_isometric_citadel(world: &WorldSession) -> (Vec3, f32, f32) {
    let cx = SPAWN_CITADEL_POS[0] as f32 + 0.5;
    let cz = SPAWN_CITADEL_POS[1] as f32 + 0.5;
    let (ground, top_y) = find_citadel_spire_bounds(world);

    let focus = Vec3::new(
        cx - 16.0,
        ground as f32 * 0.60 + top_y as f32 * 0.40,
        cz + 14.0,
    );
    let iso_zoom = 132.0_f32;
    let iso_yaw = std::f32::consts::FRAC_PI_4;
    (focus, iso_zoom, iso_yaw)
}

/// Comprueba que una posición de pie sobre el suelo en `(wx, gy, wz)` sea un claro caminable
/// 100% libre de bloques sólidos, troncos y agua (caja de aire `5×4×5` despejada a altura de jugador).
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

/// Shot 10: Vista de juego en Primera Persona a nivel de ojos (`gy + 2.65`) dentro de un claro soleado
/// del bosque de abedules/otoño con flora 3D cruzada, troncos ramificados y la Ciudadela al fondo.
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
    // Buscar en todo el valle cargado alrededor del ancla de spawn (`[cx - 32, cz + 32]`)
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
                look_dirs.push(Vec3::new(to_citadel.x, 0.08, to_citadel.z).normalize());
            }
            for k in 0..8 {
                let ang = (k as f32) * (std::f32::consts::TAU / 8.0);
                look_dirs.push(Vec3::new(ang.cos(), 0.05, ang.sin()).normalize());
            }

            for dir in look_dirs {
                if count_frustum_edge_hits(world, eye, dir, 10) > 0 {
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
                    + citadel_bonus;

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

/// Cuenta voxels opacos/follaje invadiendo el frustum cercano real de `1440×860` (`FOV 72°`,
/// ancho horizontal `±1.15 * t` y vertical `[-0.65, +0.55] * t`) para evitar troncos o bloques
/// recortando el centro o los bordes de la imagen (ignora flora 3D baja `is_cross_flora`).
fn count_frustum_edge_hits(
    world: &WorldSession,
    origin: Vec3,
    dir: Vec3,
    max_dist: i32,
) -> i32 {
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
                .get_voxel_world(
                    p.x.floor() as i64,
                    p.y.floor() as i64,
                    p.z.floor() as i64,
                )
                .is_opaque()
            {
                hits += 1;
            }
        }
    }
    hits
}

/// Encuentra un grupo denso determinista de hongos bioluminiscentes junto a roca oscura/musgo/lago
/// para exhibir con claridad el rebote real de color RTGI sobre superficies oscuras cercanas (Shot 06).
fn find_emissive_rock_cluster(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    wanted: &[VoxelId],
) -> Option<Vec3> {
    let search_r = 128i64;
    let mut hits: Vec<Vec3> = Vec::new();
    let cs = CHUNK_SIZE as i64;

    for cpos in sorted_chunk_keys(world) {
        if cpos.0.y < 0 {
            continue;
        }
        let Some(chunk) = world.chunks.get(&cpos) else {
            continue;
        };
        let base_x = cpos.0.x as i64 * cs;
        let base_y = cpos.0.y as i64 * cs;
        let base_z = cpos.0.z as i64 * cs;
        if (base_x + 32 - center_x).abs() > search_r + 32
            || (base_z + 32 - center_z).abs() > search_r + 32
        {
            continue;
        }
        for ly in (0..CHUNK_SIZE).step_by(2) {
            for lz in (0..CHUNK_SIZE).step_by(2) {
                for lx in (0..CHUNK_SIZE).step_by(2) {
                    let v = chunk.get(lx, ly, lz);
                    if wanted.contains(&v) {
                        hits.push(Vec3::new(
                            (base_x + lx as i64) as f32 + 0.5,
                            (base_y + ly as i64) as f32 + 0.5,
                            (base_z + lz as i64) as f32 + 0.5,
                        ));
                    }
                }
            }
        }
    }

    if hits.is_empty() {
        return None;
    }

    let stride = (hits.len() / 64).max(1);
    let mut best_pos = hits[0];
    let mut best_score = f32::NEG_INFINITY;
    for candidate in hits.iter().step_by(stride) {
        let emissive_neighbors = hits
            .iter()
            .filter(|p| p.distance_squared(*candidate) < 400.0)
            .count() as f32;

        let cx = candidate.x.floor() as i64;
        let cy = candidate.y.floor() as i64;
        let cz = candidate.z.floor() as i64;
        let mut dark_surface_bounce = 0.0_f32;
        for dy in -6..=2 {
            for dz in (-6..=6).step_by(3) {
                for dx in (-6..=6).step_by(3) {
                    let v = world.get_voxel_world(cx + dx, cy + dy, cz + dz);
                    if matches!(
                        v,
                        VoxelId::SLATE
                            | VoxelId::MOSS_STONE
                            | VoxelId::STONE
                            | VoxelId::GRASS_SWAMP
                            | VoxelId::MUSHROOM_STEM
                            | VoxelId::BASALT
                    ) {
                        dark_surface_bounce += 1.0;
                    }
                }
            }
        }

        let score = emissive_neighbors * 1.4 + dark_surface_bounce.min(45.0) * 0.9;
        if score > best_score {
            best_score = score;
            best_pos = *candidate;
        }
    }
    Some(best_pos)
}

/// Busca de forma 100% determinista (iterando chunks ordenados) el corazón del grupo más denso de `wanted`.
fn find_densest_voxel_cluster(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    wanted: &[VoxelId],
) -> Option<Vec3> {
    let search_r = 128i64;
    let mut hits: Vec<Vec3> = Vec::new();
    let cs = CHUNK_SIZE as i64;

    for cpos in sorted_chunk_keys(world) {
        if cpos.0.y < 0 {
            continue;
        }
        let Some(chunk) = world.chunks.get(&cpos) else {
            continue;
        };
        let base_x = cpos.0.x as i64 * cs;
        let base_y = cpos.0.y as i64 * cs;
        let base_z = cpos.0.z as i64 * cs;
        if (base_x + 32 - center_x).abs() > search_r + 32
            || (base_z + 32 - center_z).abs() > search_r + 32
        {
            continue;
        }
        for ly in (0..CHUNK_SIZE).step_by(2) {
            for lz in (0..CHUNK_SIZE).step_by(2) {
                for lx in (0..CHUNK_SIZE).step_by(2) {
                    let v = chunk.get(lx, ly, lz);
                    if wanted.contains(&v) {
                        hits.push(Vec3::new(
                            (base_x + lx as i64) as f32 + 0.5,
                            (base_y + ly as i64) as f32 + 0.5,
                            (base_z + lz as i64) as f32 + 0.5,
                        ));
                    }
                }
            }
        }
    }

    if hits.is_empty() {
        return None;
    }

    let stride = (hits.len() / 64).max(1);
    let mut best_pos = hits[0];
    let mut best_count = 0usize;
    for candidate in hits.iter().step_by(stride) {
        let count = hits
            .iter()
            .filter(|p| p.distance_squared(*candidate) < 256.0)
            .count();
        if count > best_count {
            best_count = count;
            best_pos = *candidate;
        }
    }
    Some(best_pos)
}

fn find_highest_relief_target(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    required_biome: BiomeId,
) -> Option<Vec3> {
    let mut best = None;
    let mut best_relief = -1i64;
    for dz in (-104..=104).step_by(8) {
        for dx in (-104..=104).step_by(8) {
            let wx = center_x + dx;
            let wz = center_z + dz;
            if world.generator.sample_biome(wx, wz) != required_biome {
                continue;
            }
            let h0 = world.generator.surface_height(wx, wz);
            if h0 <= SEA_LEVEL + 4 {
                continue;
            }
            let h1 = world.generator.surface_height(wx + 12, wz);
            let h2 = world.generator.surface_height(wx, wz + 12);
            let relief = (h0 - h1).abs().max((h0 - h2).abs());
            if relief > best_relief {
                best_relief = relief;
                best = Some(Vec3::new(wx as f32 + 0.5, h0 as f32 - 3.0, wz as f32 + 0.5));
            }
        }
    }
    best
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

/// Eleva la cámara suavemente si está demasiado cerca o dentro de terreno/hojas (`[-2..=2]` en XZ),
/// soportando todo el rango vertical monumental hasta `Y = 310`.
fn nudge_into_clear_air(world: &WorldSession, mut pos: Vec3) -> Vec3 {
    let max_cam_y = (WORLD_MAX_Y - 10) as f32;
    pos.y = pos.y.clamp((SEA_LEVEL + 3) as f32, max_cam_y);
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
        pos.y = (pos.y + 1.5).min(max_cam_y);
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

    /// Avanza una trayectoria de vuelo suave sobre los biomas monumentales (`Y <= 290`) para ejercitar
    /// el streaming 3D real con 3 niveles LOD.
    pub fn step_flight(&mut self, dt: f32, camera: &mut DualCamera, world: &WorldSession) {
        self.elapsed_flight_sec += dt;
        let speed = 28.0_f32;
        let turn = (self.elapsed_flight_sec * 0.22).sin() * 0.14;
        camera.mode = CameraMode::FirstPerson;
        camera.yaw += turn * dt;
        camera.pitch = -0.14;

        let fwd = Vec3::new(camera.yaw.cos(), 0.0, camera.yaw.sin()).normalize();
        camera.position += fwd * speed * dt;
        let ground = world.generator.spawn_height(
            camera.position.x.round() as i64,
            camera.position.z.round() as i64,
        ) as f32;
        let desired_y = (ground + 24.0).clamp(52.0, (WORLD_MAX_Y - 24) as f32);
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
    use vox_worldgen::{WORLD_MAX_CHUNK_Y, WorldGenerator};

    #[test]
    fn qa_capture_suite_contains_all_10_v3_shots() {
        assert_eq!(QA_SHOTS.len(), 10);
        let names: Vec<&str> = QA_SHOTS.iter().map(|s| s.filename).collect();
        assert_eq!(
            names,
            vec![
                "01_citadel_spire_valley.png",
                "02_forest_creek_closeup.png",
                "03_coastal_sea_arches.png",
                "04_terraced_red_badlands.png",
                "05_karst_cliff_pools.png",
                "06_crater_mushrooms_rtgi.png",
                "07_isometric_citadel.png",
                "08_esc_pause_menu.png",
                "09_esc_settings_simple.png",
                "10_hud_live_gameplay.png",
            ]
        );
        assert_eq!(QA_SHOTS[6].camera_mode, CameraMode::Isometric);
        assert_eq!(QA_SHOTS[7].overlay, ShotOverlay::EscPauseMenu);
        assert_eq!(QA_SHOTS[8].overlay, ShotOverlay::EscSettingsSimple);
        assert_eq!(QA_SHOTS[9].overlay, ShotOverlay::LiveHud);
    }

    #[test]
    fn qa_framing_for_citadel_valley_and_gameplay_is_deterministic_and_unobstructed() {
        let tmp_saves = std::env::temp_dir().join(format!(
            "vox_qa_v3_framing_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_saves);

        let anchor_x = SPAWN_CITADEL_POS[0] - 32;
        let anchor_z = SPAWN_CITADEL_POS[1] + 32;
        let mut world = WorldSession::open_and_boot(
            &tmp_saves,
            "qa_v3_frame_test",
            2026,
            9,
            [anchor_x as f32, anchor_z as f32],
            false,
            false,
        )
        .expect("boot world");

        // Ensure citadel spire + valley + birch clearing chunks (`r = 3`, `cy = 0..=4`) are loaded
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

        // 1. Citadel spire detected cleanly above 180m
        let (ground, top_y) = find_citadel_spire_bounds(&world);
        assert!(
            top_y > ground + 120,
            "Grand Gothic Citadel Spire must rise >120m above ground (ground={ground}, top_y={top_y})"
        );

        // 2. Shot 01 (Citadel Spire Valley) is deterministic and unobstructed out to 24m
        let sun_01 = sun_direction_from_time_of_day(QA_SHOTS[0].time_of_day);
        let (cam01, yaw01, pitch01) = frame_citadel_spire_valley(&world, sun_01);
        let (cam01_b, yaw01_b, pitch01_b) = frame_citadel_spire_valley(&world, sun_01);
        assert_eq!((cam01, yaw01, pitch01), (cam01_b, yaw01_b, pitch01_b));
        let dir01 = Vec3::new(
            yaw01.cos() * pitch01.cos(),
            pitch01.sin(),
            yaw01.sin() * pitch01.cos(),
        )
        .normalize();
        assert_eq!(
            count_frustum_edge_hits(&world, cam01, dir01, 24),
            0,
            "Shot 01 camera must have 0 foreground frustum obstructions out to 24m (cam={cam01:?})"
        );

        // 3. Shot 02 (Mossy Forest Creek Close-Up) has 10m clear view looking straight down the sparkling stream
        let sun_02 = sun_direction_from_time_of_day(QA_SHOTS[1].time_of_day);
        let (cam02, yaw02, pitch02) = frame_forest_creek_closeup(&world, sun_02);
        let dir02 = Vec3::new(
            yaw02.cos() * pitch02.cos(),
            pitch02.sin(),
            yaw02.sin() * pitch02.cos(),
        )
        .normalize();
        assert_eq!(
            count_frustum_edge_hits(&world, cam02, dir02, 10),
            0,
            "Shot 02 creek camera must have 0 foreground obstructions out to 10m (cam={cam02:?})"
        );
        let fwd02_xz = Vec3::new(dir02.x, 0.0, dir02.z).normalize_or_zero();
        let water_ahead = (4..=20).any(|d| {
            let sx = (cam02.x + fwd02_xz.x * d as f32).floor() as i64;
            let sz = (cam02.z + fwd02_xz.z * d as f32).floor() as i64;
            world.get_voxel_world(sx, SEA_LEVEL, sz).is_water()
        });
        assert!(
            water_ahead,
            "Shot 02 creek camera must frame sparkling creek water straight ahead (cam={cam02:?}, dir={dir02:?})"
        );

        // 4. Shot 10 (Walkable eye-level birch clearing) is in clean open air
        let sun_10 = sun_direction_from_time_of_day(QA_SHOTS[9].time_of_day);
        let (cam10, yaw10, pitch10) = frame_birch_gameplay_shot(&world, sun_10);
        let dir10 = Vec3::new(
            yaw10.cos() * pitch10.cos(),
            pitch10.sin(),
            yaw10.sin() * pitch10.cos(),
        )
        .normalize();
        assert_eq!(
            count_frustum_edge_hits(&world, cam10, dir10, 10),
            0,
            "Shot 10 camera must have 0 foreground obstructions (cam={cam10:?})"
        );

        let _ = std::fs::remove_dir_all(&tmp_saves);
    }
}
