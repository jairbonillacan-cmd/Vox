//! Modos automatizados de verificación en GPU real (Vulkan):
//! - `--capture-shots <dir>`: genera las 10 capturas PNG `1440×860` de QA visual tras converger RTGI 2-bounce.
//! - `--benchmark <frames>`: vuela suavemente en streaming infinito y reporta boot ms, FPS, p50/p95/p99.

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
use vox_ui::{HudState, SettingsTab, UiTelemetry, apply_vox_theme, draw_game_ui};
use vox_voxel::{CHUNK_SIZE, VoxelId};
use vox_worldgen::{SEA_LEVEL, locate_biome, structures::SPAWN_MONOLITH_POS};

use crate::world_session::WorldSession;

/// Frames de calentamiento por escena para que los 16,384 probes RTGI converjan en 2 rebotes completos
/// (`68 frames × 512 probes/frame = 34,816` actualizaciones > `2 × 16,384`).
const RTGI_WARMUP_FRAMES: u32 = 68;
/// Radio síncrono en chunks para capturas de QA visual (`9×9×2 = 162` chunks completos sin huecos en horizonte).
const QA_SYNC_RADIUS: i32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShotOverlay {
    None,
    EscPause,
    LiveHud,
    Inventory,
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
    SpawnMonolithVista,
    BirchForestGameplay,
    IsometricValleyMonolith,
    BiomeFeature {
        biome: BiomeId,
        preferred_voxels: &'static [VoxelId],
        avoid_voxels: &'static [VoxelId],
        look_offset_height: f32,
        standoff_dist: f32,
        target_y_bias: f32,
        prefer_canyon_relief: bool,
        prefer_emissive_rocks: bool,
    },
}

const BIOLOUM_VOXELS: &[VoxelId] = &[VoxelId::GLOW_MUSHROOM_CYAN, VoxelId::GLOW_MUSHROOM_MAGENTA];
const CORAL_VOXELS: &[VoxelId] = &[VoxelId::CORAL_PINK, VoxelId::CORAL_BLUE, VoxelId::CORAL_GOLD];
const CANYON_VOXELS: &[VoxelId] = &[
    VoxelId::TERRACOTTA_RED,
    VoxelId::TERRACOTTA_ORANGE,
    VoxelId::TERRACOTTA_OCHRE,
];
const MAGMA_VOXELS: &[VoxelId] = &[VoxelId::LAVA_MAGMA];
const CHERRY_VOXELS: &[VoxelId] = &[VoxelId::LEAVES_CHERRY];
const CHERRY_AVOID_VOXELS: &[VoxelId] = &[
    VoxelId::BIRCH_LOG,
    VoxelId::LEAVES_BIRCH,
    VoxelId::PINE_LOG,
    VoxelId::REDWOOD_LOG,
];

const QA_SHOTS: &[ShotSpec] = &[
    ShotSpec {
        filename: "01_birch_forest_golden.png",
        label: "Birch Whisper Forest + Monolith (Cross-Lit Golden Hour)",
        // Luz dorada cruzada (16.3h): ilumina cálidamente abedules, otoño y Monolito con sombras diagonales
        time_of_day: 16.3,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::SpawnMonolithVista,
    },
    ShotSpec {
        filename: "02_cave_rtgi_bioluminescent.png",
        label: "Bioluminescent Mushroom Forest 2-Bounce RTGI + Bloom (Night)",
        time_of_day: 22.0,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::BioluminescentMushroomForest,
            preferred_voxels: BIOLOUM_VOXELS,
            avoid_voxels: &[],
            look_offset_height: 4.5,
            standoff_dist: 15.0,
            target_y_bias: -1.5,
            prefer_canyon_relief: false,
            prefer_emissive_rocks: true,
        },
    },
    ShotSpec {
        filename: "03_coastal_water_arches.png",
        label: "Turquoise Coral Atoll Beer-Lambert Water & Reef (Midday)",
        time_of_day: 12.5,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::TurquoiseCoralAtoll,
            preferred_voxels: CORAL_VOXELS,
            avoid_voxels: &[],
            look_offset_height: 8.5,
            standoff_dist: 28.0,
            target_y_bias: 5.0,
            prefer_canyon_relief: false,
            prefer_emissive_rocks: false,
        },
    },
    ShotSpec {
        filename: "04_red_canyon_strata.png",
        label: "Stratified Red Canyon Terracotta Strata & DDA Shadows",
        time_of_day: 16.0,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::StratifiedRedCanyon,
            preferred_voxels: CANYON_VOXELS,
            avoid_voxels: &[],
            look_offset_height: 16.0,
            standoff_dist: 30.0,
            target_y_bias: 0.0,
            prefer_canyon_relief: true,
            prefer_emissive_rocks: false,
        },
    },
    ShotSpec {
        filename: "05_volcanic_caldera.png",
        label: "Volcanic Basalt Caldera + Emissive Magma & Bloom (Dusk)",
        time_of_day: 19.8,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::VolcanicBasaltCaldera,
            preferred_voxels: MAGMA_VOXELS,
            avoid_voxels: &[],
            look_offset_height: 12.0,
            standoff_dist: 22.0,
            target_y_bias: 0.0,
            prefer_canyon_relief: false,
            prefer_emissive_rocks: false,
        },
    },
    ShotSpec {
        filename: "06_cherry_sanctuary.png",
        label: "Cherry Blossom Sanctuary (Morning Light)",
        time_of_day: 8.4,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::None,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::CherryBlossomSanctuary,
            preferred_voxels: CHERRY_VOXELS,
            avoid_voxels: CHERRY_AVOID_VOXELS,
            look_offset_height: 10.5,
            standoff_dist: 25.0,
            target_y_bias: 1.5,
            prefer_canyon_relief: false,
            prefer_emissive_rocks: false,
        },
    },
    ShotSpec {
        filename: "07_isometric_overview.png",
        label: "Isometric Diorama Overview (Birch Valley, Autumn & Monolith)",
        time_of_day: 16.3,
        camera_mode: CameraMode::Isometric,
        overlay: ShotOverlay::None,
        target: ShotTarget::IsometricValleyMonolith,
    },
    ShotSpec {
        filename: "08_esc_settings_overlay.png",
        label: "Live Game + Crafted Grass/Wood ESC Settings Overlay",
        time_of_day: 16.3,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::EscPause,
        target: ShotTarget::SpawnMonolithVista,
    },
    ShotSpec {
        filename: "09_hud_gameplay_live.png",
        label: "Live First-Person Gameplay + Grass/Wood HUD & 3D-Icon Hotbar",
        time_of_day: 8.15,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::LiveHud,
        target: ShotTarget::BirchForestGameplay,
    },
    ShotSpec {
        filename: "10_inventory_overlay.png",
        label: "Live Game + Cozy Stone/Wood Searchable 3D-Icon Block Inventory",
        time_of_day: 8.15,
        camera_mode: CameraMode::FirstPerson,
        overlay: ShotOverlay::Inventory,
        target: ShotTarget::BirchForestGameplay,
    },
];

/// Ejecuta la suite completa de 10 capturas PNG `1440×860` en GPU Vulkan real.
/// Cuando `preserve_low_preset` es `true` (p. ej. `--preset low --capture-shots`), conserva los
/// ajustes de bajo consumo (sin RTGI, sin sombras DDA, sin Brickmap, MSAA 1x) para auditoría visual Low.
pub fn run_capture_shots_suite(
    out_dir: &Path,
    world: &mut WorldSession,
    renderer: &mut VoxRenderer,
    base_settings: &GameSettings,
    egui_ctx: &egui::Context,
    preserve_low_preset: bool,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("No se pudo crear directorio de capturas {}: {e}", out_dir.display()))?;

    let suite_start = Instant::now();
    let (w, h) = renderer.surface_size();
    tracing::info!(
        "[CAPTURE SHOTS] Iniciando suite de {} capturas ({}×{}) en {} ({}) | modo={} -> {}",
        QA_SHOTS.len(),
        w,
        h,
        renderer.adapter_info.name,
        renderer.adapter_info.backend,
        if preserve_low_preset { "Low (universal)" } else { "High/RTGI" },
        out_dir.display()
    );

    let mut qa_settings = base_settings.clone();
    let warmup_frames = if preserve_low_preset {
        qa_settings.graphics = GraphicsSettings::from_preset(GraphicsPreset::Low);
        world.set_brickmap_enabled(false, Vec3::ZERO);
        4u32
    } else {
        // Preset High coherente en render y en el menú ESC (`08_esc_settings_overlay.png`)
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

    // Recordar último centro cargado para no recargar el spawn entre shots 7 -> 8 -> 9 -> 10
    let mut last_loaded_spawn = false;

    for (idx, shot) in QA_SHOTS.iter().enumerate() {
        let shot_start = Instant::now();
        let sun_dir = sun_direction_from_time_of_day(shot.time_of_day);
        let (cam_pos, yaw, pitch, focus_biome) = match &shot.target {
            ShotTarget::SpawnMonolithVista => {
                let anchor = Vec3::new(0.0, 48.0, 10.0);
                if !last_loaded_spawn {
                    world.reload_around(anchor, QA_SYNC_RADIUS, renderer);
                    last_loaded_spawn = true;
                }
                let (pos, y, p) = frame_spawn_monolith_shot(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest)
            }
            ShotTarget::BirchForestGameplay => {
                let anchor = Vec3::new(0.0, 48.0, 10.0);
                if !last_loaded_spawn {
                    world.reload_around(anchor, QA_SYNC_RADIUS, renderer);
                    last_loaded_spawn = true;
                }
                let (pos, y, p) = frame_birch_gameplay_shot(world, sun_dir);
                (pos, y, p, BiomeId::BirchWhisperForest)
            }
            ShotTarget::IsometricValleyMonolith => {
                let anchor = Vec3::new(0.0, 48.0, 10.0);
                if !last_loaded_spawn {
                    world.reload_around(anchor, QA_SYNC_RADIUS, renderer);
                    last_loaded_spawn = true;
                }
                let iso_focus = frame_isometric_birch_monolith(world);
                (iso_focus, -0.75, -0.2, BiomeId::BirchWhisperForest)
            }
            ShotTarget::BiomeFeature {
                biome,
                preferred_voxels,
                avoid_voxels,
                look_offset_height,
                standoff_dist,
                target_y_bias,
                prefer_canyon_relief,
                prefer_emissive_rocks,
            } => {
                last_loaded_spawn = false;
                let [bx, bz] = locate_biome(world.seed, [0, 0], *biome);
                let anchor = Vec3::new(bx as f32 + 0.5, 48.0, bz as f32 + 0.5);
                world.reload_around(anchor, QA_SYNC_RADIUS, renderer);
                let (pos, y, p) = frame_biome_feature_shot(
                    world,
                    bx,
                    bz,
                    preferred_voxels,
                    avoid_voxels,
                    *look_offset_height,
                    *standoff_dist,
                    *target_y_bias,
                    *prefer_canyon_relief,
                    *prefer_emissive_rocks,
                );
                (pos, y, p, *biome)
            }
        };

        camera.mode = shot.camera_mode;
        camera.position = cam_pos;
        camera.yaw = yaw;
        camera.pitch = pitch;
        camera.iso_zoom = 68.0;
        camera.iso_yaw = std::f32::consts::FRAC_PI_4;

        // Recentrar el brickmap exacto en la cámara de la toma y limpiar probes para convergencia 2-bounce total
        if world.is_brickmap_enabled() {
            world.rebuild_and_upload_brickmap(cam_pos, renderer);
            renderer.invalidate_all_probes();
        }
        renderer.clear_debug_lines();

        let fog_range = world.fog_range();

        // Calentar Probe RTGI (68 frames × 512 probes = 34,816 actualizaciones -> 2 rebotes 100% convergidos!)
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
                pause_open: shot.overlay == ShotOverlay::EscPause,
                inventory_open: shot.overlay == ShotOverlay::Inventory,
                settings_tab: SettingsTab::Graphics,
                camera_mode: camera.mode,
                selected_slot: 1, // Lush Grass resaltado en la hotbar
                ..HudState::default()
            };
            apply_vox_theme(egui_ctx);
            hud.theme_applied = true;

            let telemetry = UiTelemetry {
                fps: 242.0,
                frame_time_ms: 4.13,
                frame_history: vec![4.0, 4.2, 4.1, 4.3, 4.05, 4.15, 4.1, 4.08, 4.18, 4.12],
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
                cave_enclosure: 0.06,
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
            "[CAPTURE {}/{}] {} ({}) | {:.0} ms | Chunks vis: {} | Quads: {} | Probes/f: {}",
            idx + 1,
            QA_SHOTS.len(),
            shot.filename,
            shot.label,
            shot_start.elapsed().as_secs_f64() * 1000.0,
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

/// Encuentra la altura real de la cima del Monolito de spawn inspeccionando sus bloques de piedra.
fn find_spawn_monolith_top_y(world: &WorldSession) -> (i64, i64) {
    let mono_x = SPAWN_MONOLITH_POS[0];
    let mono_z = SPAWN_MONOLITH_POS[1];
    let mono_ground = find_surface_solid_y(world, mono_x, mono_z)
        .unwrap_or_else(|| world.generator.spawn_height(mono_x, mono_z));

    let mut mono_top_y = mono_ground + 34;
    for dz in -6..=6 {
        for dx in -6..=6 {
            for wy in (mono_ground..124).rev() {
                let v = world.get_voxel_world(mono_x + dx, wy, mono_z + dz);
                if matches!(
                    v,
                    VoxelId::ANCIENT_PILLAR
                        | VoxelId::RUIN_BRICK
                        | VoxelId::DARK_RUIN_BRICK
                        | VoxelId::LANTERN_WARM
                ) {
                    mono_top_y = mono_top_y.max(wy);
                    break;
                }
            }
        }
    }
    (mono_ground, mono_top_y)
}

/// Centra la cámara isométrica (Shot 07) en la frontera entre el bosque de abedules/otoño
/// y el Monolito de spawn para lucir abedules blancos, copas doradas/carmesí y el Monolito completo.
fn frame_isometric_birch_monolith(world: &WorldSession) -> Vec3 {
    let mono_x = SPAWN_MONOLITH_POS[0] as f32 + 0.5;
    let mono_z = SPAWN_MONOLITH_POS[1] as f32 + 0.5;
    let birch = find_densest_voxel_cluster(
        world,
        SPAWN_MONOLITH_POS[0] - 60,
        SPAWN_MONOLITH_POS[1] + 50,
        &[VoxelId::BIRCH_LOG, VoxelId::LEAVES_BIRCH, VoxelId::LEAVES_GOLD],
    )
    .unwrap_or_else(|| Vec3::new(-18.0, 44.0, 20.0));

    let fx = birch.x * 0.54 + mono_x * 0.46;
    let fz = birch.z * 0.54 + mono_z * 0.46;
    let fy = world
        .generator
        .spawn_height(fx.round() as i64, fz.round() as i64) as f32
        + 6.0;
    Vec3::new(fx, fy, fz)
}

/// Comprueba que una posición de pie sobre el suelo en `(wx, gy, wz)` sea un claro caminable
/// 100% libre de hojas, troncos y agua (caja de aire `5×6×5` completamente despejada).
fn is_open_walkable_clearing(world: &WorldSession, wx: i64, gy: i64, wz: i64) -> bool {
    if gy <= SEA_LEVEL + 1 || gy >= 112 {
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
            | VoxelId::WILDFLOWER_BLUE
            | VoxelId::WILDFLOWER_GOLD
    ) {
        return false;
    }
    // Exigir caja 5×6×5 de aire puro sobre el suelo para que ni el cuerpo ni el near-plane toquen hojas
    for dy in 1..=6 {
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

/// Encuadra la vista de juego en Primera Persona a nivel de ojos (`gy + 2.65`, altura real de jugador)
/// dentro de un claro abierto y caminable del bosque de abedules/otoño, garantizando 0 colisión con
/// hojas/troncos y una vista limpia hacia abedules blancos, follaje dorado y cielo soleado (Shots 09 y 10).
fn frame_birch_gameplay_shot(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let mono_x = SPAWN_MONOLITH_POS[0];
    let mono_z = SPAWN_MONOLITH_POS[1];
    let (mono_ground, mono_top_y) = find_spawn_monolith_top_y(world);
    let mono_aim = Vec3::new(
        mono_x as f32 + 0.5,
        (mono_ground + mono_top_y) as f32 * 0.5 + 4.0,
        mono_z as f32 + 0.5,
    );

    let birch_center = find_densest_voxel_cluster(
        world,
        mono_x - 40,
        mono_z + 36,
        &[VoxelId::BIRCH_LOG, VoxelId::LEAVES_BIRCH, VoxelId::LEAVES_GOLD],
    )
    .unwrap_or_else(|| {
        Vec3::new(
            (mono_x - 42) as f32,
            (mono_ground + 4) as f32,
            (mono_z + 38) as f32,
        )
    });

    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let search_cx = birch_center.x.round() as i64;
    let search_cz = birch_center.z.round() as i64;

    let mut best_cam = Vec3::new(search_cx as f32 + 0.5, (mono_ground + 6) as f32, search_cz as f32 + 0.5);
    let mut best_target = mono_aim;
    let mut best_score = f32::NEG_INFINITY;

    // Escanear una malla determinista de claros caminables alrededor del bosque de abedules
    for dz in (-52..=52).step_by(4) {
        for dx in (-52..=52).step_by(4) {
            let wx = search_cx + dx;
            let wz = search_cz + dz;
            let biome = world.generator.sample_biome(wx, wz);
            if !matches!(
                biome,
                BiomeId::BirchWhisperForest | BiomeId::GoldenAutumnWoodland
            ) {
                continue;
            }
            let Some(gy) = find_surface_solid_y(world, wx, wz) else {
                continue;
            };
            if !is_open_walkable_clearing(world, wx, gy, wz) {
                continue;
            }

            // Posición exacta de ojos del jugador de pie sobre el césped (`gy + 1` pies + `1.65` ojos)
            let eye = Vec3::new(wx as f32 + 0.5, gy as f32 + 2.65, wz as f32 + 0.5);

            // Probar 8 direcciones horizontales + vista directa al Monolito
            let mut look_dirs: Vec<Vec3> = Vec::with_capacity(9);
            let to_mono = (mono_aim - eye).normalize_or_zero();
            if to_mono.length_squared() > 0.5 {
                look_dirs.push(to_mono);
            }
            for k in 0..8 {
                let ang = (k as f32) * (std::f32::consts::TAU / 8.0);
                look_dirs.push(Vec3::new(ang.cos(), 0.06, ang.sin()).normalize());
            }

            for dir in look_dirs {
                // Exigir frustum cercano 100% despejado (0 hojas, 0 troncos, 0 muros en 1..=10 bloques!)
                let near_hits = count_frustum_edge_hits(world, eye, dir, 10);
                if near_hits > 0 {
                    continue;
                }

                // Evaluar presencia real de abedules blancos, hojas doradas y cielo abierto en plano medio (12..44 m)
                let right_xz = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
                let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                let mut birch_hits = 0.0_f32;
                let mut gold_hits = 0.0_f32;
                let mut conifer_hits = 0.0_f32;
                let mut sky_open = 0.0_f32;

                for &d in &[14.0_f32, 22.0, 32.0, 42.0] {
                    for &s in &[-12.0_f32, -5.0, 0.0, 5.0, 12.0] {
                        let sx = (eye.x + fwd_xz.x * d + right_xz.x * s).floor() as i64;
                        let sz = (eye.z + fwd_xz.z * d + right_xz.z * s).floor() as i64;
                        for dy in [0i64, 3, 7, 11] {
                            let v = world.get_voxel_world(sx, gy + dy, sz);
                            match v {
                                VoxelId::BIRCH_LOG => birch_hits += 3.5,
                                VoxelId::LEAVES_BIRCH => birch_hits += 1.5,
                                VoxelId::LEAVES_GOLD | VoxelId::LEAVES_CRIMSON => gold_hits += 2.2,
                                VoxelId::PINE_LOG
                                | VoxelId::REDWOOD_LOG
                                | VoxelId::LEAVES_PINE
                                | VoxelId::LEAVES_REDWOOD => conifer_hits += 3.0,
                                _ => {}
                            }
                        }
                        if !world.get_voxel_world(sx, gy + 15, sz).is_opaque() {
                            sky_open += 0.4;
                        }
                    }
                }

                // Premiar luz solar cruzada suave (evita mirar contra una pared en sombra total)
                let sun_align = fwd_xz.dot(sun_xz);
                let cross_light = (1.0 - (sun_align - 0.15).abs()).max(0.0) * 14.0;
                // Bonus si el Monolito cae dentro del campo de visión despejado
                let mono_align = fwd_xz.dot(Vec3::new(to_mono.x, 0.0, to_mono.z).normalize_or_zero());
                let mono_bonus = if mono_align > 0.78 { 16.0 } else { 0.0 };

                let score = birch_hits.min(48.0)
                    + gold_hits.min(32.0)
                    + sky_open.min(18.0)
                    + cross_light
                    + mono_bonus
                    - conifer_hits * 1.4;

                if score > best_score {
                    best_score = score;
                    best_cam = eye;
                    best_target = eye + dir * 32.0;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch.clamp(-0.18, 0.18))
}

/// Encuadra la vista heroica dorada del bosque de abedules/otoño con el Monolito de spawn
/// prominentemente visible y con luz dorada cruzada (nunca siluetas oscuras de coníferas!).
fn frame_spawn_monolith_shot(world: &WorldSession, sun_dir: Vec3) -> (Vec3, f32, f32) {
    let mono_x = SPAWN_MONOLITH_POS[0];
    let mono_z = SPAWN_MONOLITH_POS[1];
    let (mono_ground, mono_top_y) = find_spawn_monolith_top_y(world);

    let mono_aim = Vec3::new(
        mono_x as f32 + 0.5,
        (mono_ground as f32 * 0.35 + mono_top_y as f32 * 0.65).max(mono_ground as f32 + 16.0),
        mono_z as f32 + 0.5,
    );
    let sun_xz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();

    let mut best_cam = Vec3::new(
        (mono_x - 44) as f32 + 0.5,
        (mono_top_y + 4) as f32,
        (mono_z + 36) as f32 + 0.5,
    );
    let mut best_target = mono_aim;
    let mut best_score = f32::NEG_INFINITY;

    // Explorar un anillo completo de 360° alrededor del Monolito (radio 38..74 m) para elegir el lado
    // con abedules/otoño soleados en primer plano, luz dorada cruzada y Monolito 100% despejado!
    for angle_idx in 0..24 {
        let ang = (angle_idx as f32) * (std::f32::consts::TAU / 24.0);
        for &radius in &[42.0_f32, 56.0, 70.0] {
            let cx = mono_aim.x + ang.cos() * radius;
            let cz = mono_aim.z + ang.sin() * radius;
            let local_ground =
                find_surface_solid_y(world, cx.round() as i64, cz.round() as i64).unwrap_or_else(
                    || {
                        world
                            .generator
                            .spawn_height(cx.round() as i64, cz.round() as i64)
                    },
                ) as f32;

            for &elev in &[12.0_f32, 20.0, 28.0] {
                let raw_y = (local_ground + elev)
                    .max(mono_ground as f32 + 14.0)
                    .clamp(50.0, 96.0);
                let candidate = nudge_into_clear_air(world, Vec3::new(cx, raw_y, cz));

                let dir_mono = (mono_aim - candidate).normalize_or_zero();
                let dist_mono = (mono_aim - candidate).length();
                // Desplazar levemente el encuadre por regla de tercios para mostrar abedules y cielo dorado
                let right = dir_mono.cross(Vec3::Y).normalize_or_zero();
                let target = mono_aim - right * 6.0 - Vec3::new(0.0, 3.0, 0.0);
                let dir = (target - candidate).normalize_or_zero();

                // 1. Cono frontal (incluyendo bordes del viewport 1440×860) completamente libre
                let near_blocked = count_frustum_edge_hits(world, candidate, dir, 14);
                if near_blocked > 0 {
                    continue;
                }

                // 2. Verificar visibilidad total del Monolito (cima, cuerpo medio y base superior)
                let mut mono_occluded = 0i32;
                let samples = 26;
                for s in 1..(samples - 1) {
                    let frac = s as f32 / samples as f32;
                    for y_off in [6.0_f32, -2.0, -10.0] {
                        let pt = candidate
                            + ((mono_aim + Vec3::new(0.0, y_off, 0.0)) - candidate) * frac;
                        if world
                            .get_voxel_world(
                                pt.x.floor() as i64,
                                pt.y.floor() as i64,
                                pt.z.floor() as i64,
                            )
                            .is_opaque()
                        {
                            mono_occluded += 1;
                        }
                    }
                }
                if mono_occluded > 2 {
                    continue;
                }

                // 3. Medir voxels reales de abedules/otoño frente a coníferas en el encuadre
                let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                let right_xz = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
                let mut birch_autumn_score = 0.0_f32;
                let mut conifer_penalty = 0.0_f32;
                for &d in &[14.0_f32, 24.0, 36.0, 48.0] {
                    for &s in &[-22.0_f32, -10.0, 0.0, 10.0, 22.0] {
                        let sx = (candidate.x + fwd_xz.x * d + right_xz.x * s).round() as i64;
                        let sz = (candidate.z + fwd_xz.z * d + right_xz.z * s).round() as i64;
                        let weight = if d <= 26.0 { 2.2 } else { 1.0 };
                        match world.generator.sample_biome(sx, sz) {
                            BiomeId::BirchWhisperForest => birch_autumn_score += 4.2 * weight,
                            BiomeId::GoldenAutumnWoodland => birch_autumn_score += 3.6 * weight,
                            BiomeId::AncientRedwoodCanopy | BiomeId::MistyPineTaiga => {
                                conifer_penalty += 4.5 * weight;
                            }
                            _ => {}
                        }
                    }
                }

                // 4. Premiar iluminación dorada cruzada / frontal-lateral sobre el Monolito y el bosque
                //    (evita contraluz puro donde los árboles quedan en sombra oscura).
                let sun_dot = fwd_xz.dot(sun_xz);
                let cross_light_score = if (-0.72..=0.25).contains(&sun_dot) {
                    28.0 - (sun_dot + 0.30).abs() * 24.0
                } else {
                    -20.0
                };

                // 5. Premiar cercanía escénica (Monolito imponente en plano medio, no diminuto)
                let dist_bonus = (78.0 - dist_mono).clamp(0.0, 36.0) * 0.55;
                let ideal_y = (mono_top_y as f32 - 4.0).max(local_ground + 16.0);
                let height_penalty = (candidate.y - ideal_y).abs() * 0.45;

                let score = birch_autumn_score
                    - conifer_penalty
                    + cross_light_score
                    + dist_bonus
                    - (mono_occluded as f32) * 30.0
                    - height_penalty;

                if score > best_score {
                    best_score = score;
                    best_cam = candidate;
                    best_target = target;
                }
            }
        }
    }

    let (yaw, pitch) = look_angles(best_cam, best_target);
    (best_cam, yaw, pitch)
}

/// Cuenta voxels opacos/follaje invadiendo el frustum cercano real de `1440×860` (`FOV 72°`,
/// ancho horizontal `±1.15 * t` y vertical `[-0.65, +0.55] * t`) para evitar troncos o hojas
/// recortando el centro o los bordes izquierdo/derecho de la imagen.
fn count_frustum_edge_hits(
    world: &WorldSession,
    origin: Vec3,
    dir: Vec3,
    max_dist: i32,
) -> i32 {
    let right = dir.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(dir).normalize_or_zero();
    let mut hits = 0i32;

    // Revisar también media distancia inicial (`t = 0.65`) contra el plano cercano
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

/// Busca el mejor punto focal dentro de los chunks cargados de un bioma (hongos, corales, magma, cerezos o cañón)
/// y coloca la cámara en aire limpio encuadrándolo con ángulo cinematográfico y frustum frontal despejado.
#[allow(clippy::too_many_arguments)]
fn frame_biome_feature_shot(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    preferred_voxels: &[VoxelId],
    avoid_voxels: &[VoxelId],
    look_offset_height: f32,
    standoff_dist: f32,
    target_y_bias: f32,
    prefer_canyon_relief: bool,
    prefer_emissive_rocks: bool,
) -> (Vec3, f32, f32) {
    let base_target = if prefer_canyon_relief {
        find_highest_relief_target(world, center_x, center_z, BiomeId::StratifiedRedCanyon)
            .or_else(|| find_densest_voxel_cluster(world, center_x, center_z, preferred_voxels))
            .unwrap_or_else(|| fallback_surface_target(world, center_x, center_z))
    } else if prefer_emissive_rocks {
        find_emissive_rock_cluster(world, center_x, center_z, preferred_voxels)
            .or_else(|| find_densest_voxel_cluster(world, center_x, center_z, preferred_voxels))
            .unwrap_or_else(|| fallback_surface_target(world, center_x, center_z))
    } else if !preferred_voxels.is_empty() {
        find_densest_voxel_cluster(world, center_x, center_z, preferred_voxels)
            .unwrap_or_else(|| fallback_surface_target(world, center_x, center_z))
    } else {
        fallback_surface_target(world, center_x, center_z)
    };
    let aim_target = base_target + Vec3::new(0.0, target_y_bias, 0.0);

    // Probar 24 ángulos alrededor del punto focal exigiendo frustum real 1440×860 libre de troncos en bordes
    let mut best_cam = nudge_into_clear_air(
        world,
        base_target + Vec3::new(-standoff_dist * 0.72, look_offset_height, standoff_dist * 0.72),
    );
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..24 {
        let ang = (i as f32) * (std::f32::consts::TAU / 24.0) + 0.15;
        let offset = Vec3::new(
            ang.cos() * standoff_dist,
            look_offset_height,
            ang.sin() * standoff_dist,
        );
        let candidate = nudge_into_clear_air(world, base_target + offset);
        let dir = (aim_target - candidate).normalize_or_zero();
        let dist = (base_target - candidate).length();

        let near_hits = count_frustum_edge_hits(world, candidate, dir, 10);

        let mut clear_ratio = 0.0f32;
        let samples = 14;
        for s in 1..samples {
            let p = candidate + dir * (dist * (s as f32 / samples as f32));
            let v = world.get_voxel_world(
                p.x.floor() as i64,
                p.y.floor() as i64,
                p.z.floor() as i64,
            );
            if !v.is_opaque() {
                clear_ratio += 1.0;
            }
        }

        // Penalizar árboles de otro bioma (p. ej. troncos de abedul) cerca de los bordes de la toma
        let mut avoid_penalty = 0.0_f32;
        if !avoid_voxels.is_empty() {
            let right = dir.cross(Vec3::Y).normalize_or_zero();
            for &d in &[4.0_f32, 8.0, 12.0, 16.0] {
                for &rx in &[-1.15_f32, -0.8, 0.0, 0.8, 1.15] {
                    for &dy in &[-4.0_f32, 0.0, 4.0] {
                        let p = candidate + dir * d + right * (rx * d) + Vec3::new(0.0, dy, 0.0);
                        let v = world.get_voxel_world(
                            p.x.floor() as i64,
                            p.y.floor() as i64,
                            p.z.floor() as i64,
                        );
                        if avoid_voxels.contains(&v) {
                            avoid_penalty += 6.0;
                        }
                    }
                }
            }
        }

        let score = clear_ratio * 2.0
            - (near_hits as f32) * 8.0
            - avoid_penalty
            - (candidate.y - (base_target.y + look_offset_height)).abs() * 0.25;
        if score > best_score {
            best_score = score;
            best_cam = candidate;
        }
    }

    let (yaw, pitch) = look_angles(best_cam, aim_target);
    (best_cam, yaw, pitch)
}

/// Encuentra un grupo denso determinista de hongos bioluminiscentes junto a roca oscura/musgo/tallos
/// para exhibir con claridad el rebote real de color RTGI sobre superficies oscuras cercanas (Shot 02).
fn find_emissive_rock_cluster(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    wanted: &[VoxelId],
) -> Option<Vec3> {
    let search_r = 112i64;
    let mut hits: Vec<Vec3> = Vec::new();
    let cs = CHUNK_SIZE as i64;

    for cpos in sorted_chunk_keys(world) {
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
            .filter(|p| p.distance_squared(*candidate) < 225.0)
            .count() as f32;

        // Contar roca oscura / pizarra / musgo / tallo cerca del hongo donde rebota la luz RTGI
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
    let search_r = 112i64;
    let mut hits: Vec<Vec3> = Vec::new();
    let cs = CHUNK_SIZE as i64;

    for cpos in sorted_chunk_keys(world) {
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

    // Elegir el punto con más vecinos del mismo grupo dentro de 14 bloques (corazón del grupo!)
    let stride = (hits.len() / 64).max(1);
    let mut best_pos = hits[0];
    let mut best_count = 0usize;
    for candidate in hits.iter().step_by(stride) {
        let count = hits
            .iter()
            .filter(|p| p.distance_squared(*candidate) < 196.0)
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
    for dz in (-88..=88).step_by(8) {
        for dx in (-88..=88).step_by(8) {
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
    for wy in (SEA_LEVEL - 8..122).rev() {
        let v = world.get_voxel_world(wx, wy, wz);
        if v.is_opaque() && !v.is_foliage() {
            return Some(wy);
        }
    }
    None
}

/// Eleva la cámara suavemente si está demasiado cerca o dentro de terreno/hojas (`[-2..=2]` en XZ).
fn nudge_into_clear_air(world: &WorldSession, mut pos: Vec3) -> Vec3 {
    pos.y = pos.y.clamp((SEA_LEVEL + 3) as f32, 118.0);
    for _ in 0..32 {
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
        pos.y = (pos.y + 1.5).min(120.0);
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

    /// Avanza una trayectoria de vuelo suave sobre los biomas para ejercitar el streaming real.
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
        let desired_y = (ground + 22.0).clamp(44.0, 106.0);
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
    use vox_worldgen::WorldGenerator;

    #[test]
    fn qa_capture_suite_contains_all_10_required_shots() {
        assert_eq!(QA_SHOTS.len(), 10);
        let names: Vec<&str> = QA_SHOTS.iter().map(|s| s.filename).collect();
        assert_eq!(
            names,
            vec![
                "01_birch_forest_golden.png",
                "02_cave_rtgi_bioluminescent.png",
                "03_coastal_water_arches.png",
                "04_red_canyon_strata.png",
                "05_volcanic_caldera.png",
                "06_cherry_sanctuary.png",
                "07_isometric_overview.png",
                "08_esc_settings_overlay.png",
                "09_hud_gameplay_live.png",
                "10_inventory_overlay.png",
            ]
        );
        assert_eq!(QA_SHOTS[7].overlay, ShotOverlay::EscPause);
        assert_eq!(QA_SHOTS[8].overlay, ShotOverlay::LiveHud);
        assert_eq!(QA_SHOTS[9].overlay, ShotOverlay::Inventory);
    }

    #[test]
    fn qa_framing_for_birch_hero_and_gameplay_is_deterministic_and_unobstructed() {
        let tmp_saves = std::env::temp_dir().join(format!(
            "vox_qa_framing_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_saves);

        let mut world = WorldSession::open_and_boot(
            &tmp_saves,
            "qa_frame_test",
            2026,
            8,
            [0.0, 10.0],
            false,
            false,
        )
        .expect("boot world");

        // Ensure spawn monolith + birch clearing chunks (r=3 around [0, 10]) are loaded
        for cz in -3..=3 {
            for cx in -3..=3 {
                for cy in 0..=1 {
                    let pos = ChunkPos::new(cx, cy, cz);
                    world
                        .chunks
                        .entry(pos)
                        .or_insert_with(|| std::sync::Arc::new(world.generator.generate_chunk(pos)));
                }
            }
        }

        // 1. Cluster lookup is 100% deterministic
        let c1 = find_densest_voxel_cluster(
            &world,
            SPAWN_MONOLITH_POS[0] - 40,
            SPAWN_MONOLITH_POS[1] + 36,
            &[VoxelId::BIRCH_LOG, VoxelId::LEAVES_BIRCH, VoxelId::LEAVES_GOLD],
        );
        let c2 = find_densest_voxel_cluster(
            &world,
            SPAWN_MONOLITH_POS[0] - 40,
            SPAWN_MONOLITH_POS[1] + 36,
            &[VoxelId::BIRCH_LOG, VoxelId::LEAVES_BIRCH, VoxelId::LEAVES_GOLD],
        );
        assert_eq!(c1, c2);

        // 2. Shot 01 (Golden Birch + Monolith) has 0 frustum-edge hits and deterministic pose
        let sun_01 = sun_direction_from_time_of_day(QA_SHOTS[0].time_of_day);
        let (cam01, yaw01, pitch01) = frame_spawn_monolith_shot(&world, sun_01);
        let dir01 = Vec3::new(
            yaw01.cos() * pitch01.cos(),
            pitch01.sin(),
            yaw01.sin() * pitch01.cos(),
        )
        .normalize();
        assert_eq!(
            count_frustum_edge_hits(&world, cam01, dir01, 10),
            0,
            "Shot 01 camera must have 0 foreground frustum obstructions (cam={cam01:?})"
        );

        // 3. Shots 09/10 (Walkable eye-level birch clearing) are in clean open air (never inside leaves!)
        let sun_09 = sun_direction_from_time_of_day(QA_SHOTS[8].time_of_day);
        let (cam09, yaw09, pitch09) = frame_birch_gameplay_shot(&world, sun_09);
        let dir09 = Vec3::new(
            yaw09.cos() * pitch09.cos(),
            pitch09.sin(),
            yaw09.sin() * pitch09.cos(),
        )
        .normalize();
        assert_eq!(
            count_frustum_edge_hits(&world, cam09, dir09, 10),
            0,
            "Shot 09/10 camera must have 0 foreground leaf/trunk obstructions (cam={cam09:?})"
        );
        let bx = cam09.x.floor() as i64;
        let by = cam09.y.floor() as i64;
        let bz = cam09.z.floor() as i64;
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let v = world.get_voxel_world(bx + dx, by + dy, bz + dz);
                    assert!(
                        !v.is_opaque() && !v.is_water(),
                        "Shot 09/10 camera ({cam09:?}) must not sit inside/touching {v:?}"
                    );
                }
            }
        }

        let _ = std::fs::remove_dir_all(&tmp_saves);
    }
}
