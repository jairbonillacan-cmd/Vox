//! Modos automatizados de verificación en GPU real (Vulkan):
//! - `--capture-shots <dir>`: genera las 8 capturas PNG `1440×860` de QA visual tras converger RTGI.
//! - `--benchmark <frames>`: vuela suavemente en streaming infinito y reporta boot ms, FPS, p50/p95/p99.

use std::path::Path;
use std::time::Instant;

use glam::Vec3;
use vox_core::{BiomeId, GameSettings};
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

/// Frames de calentamiento por escena para que la caché toroidal de Light Probes RTGI converja limpiamente.
const RTGI_WARMUP_FRAMES: u32 = 38;
/// Radio síncrono en chunks para capturas de QA visual (`9×9×2 = 162` chunks completos sin huecos en horizonte).
const QA_SYNC_RADIUS: i32 = 4;

struct ShotSpec {
    filename: &'static str,
    label: &'static str,
    time_of_day: f32,
    camera_mode: CameraMode,
    open_pause_overlay: bool,
    target: ShotTarget,
}

enum ShotTarget {
    SpawnMonolithVista,
    IsometricValleyMonolith,
    BiomeFeature {
        biome: BiomeId,
        preferred_voxels: &'static [VoxelId],
        look_offset_height: f32,
        standoff_dist: f32,
        target_y_bias: f32,
        prefer_canyon_relief: bool,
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

const QA_SHOTS: &[ShotSpec] = &[
    ShotSpec {
        filename: "01_birch_forest_golden.png",
        label: "Birch Whisper Forest + Monolith (Golden Hour)",
        time_of_day: 16.9,
        camera_mode: CameraMode::FirstPerson,
        open_pause_overlay: false,
        target: ShotTarget::SpawnMonolithVista,
    },
    ShotSpec {
        filename: "02_cave_rtgi_bioluminescent.png",
        label: "Bioluminescent Mushroom Forest RTGI + Bloom (Twilight)",
        time_of_day: 21.5,
        camera_mode: CameraMode::FirstPerson,
        open_pause_overlay: false,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::BioluminescentMushroomForest,
            preferred_voxels: BIOLOUM_VOXELS,
            look_offset_height: 8.0,
            standoff_dist: 17.0,
            target_y_bias: 0.0,
            prefer_canyon_relief: false,
        },
    },
    ShotSpec {
        filename: "03_coastal_water_arches.png",
        label: "Turquoise Coral Atoll Beer-Lambert Water & Reef (Midday)",
        time_of_day: 12.5,
        camera_mode: CameraMode::FirstPerson,
        open_pause_overlay: false,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::TurquoiseCoralAtoll,
            preferred_voxels: CORAL_VOXELS,
            look_offset_height: 8.5,
            standoff_dist: 28.0,
            target_y_bias: 5.0,
            prefer_canyon_relief: false,
        },
    },
    ShotSpec {
        filename: "04_red_canyon_strata.png",
        label: "Stratified Red Canyon Terracotta Strata & DDA Shadows",
        time_of_day: 16.0,
        camera_mode: CameraMode::FirstPerson,
        open_pause_overlay: false,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::StratifiedRedCanyon,
            preferred_voxels: CANYON_VOXELS,
            look_offset_height: 16.0,
            standoff_dist: 30.0,
            target_y_bias: 0.0,
            prefer_canyon_relief: true,
        },
    },
    ShotSpec {
        filename: "05_volcanic_caldera.png",
        label: "Volcanic Basalt Caldera + Emissive Magma & Bloom (Dusk)",
        time_of_day: 19.8,
        camera_mode: CameraMode::FirstPerson,
        open_pause_overlay: false,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::VolcanicBasaltCaldera,
            preferred_voxels: MAGMA_VOXELS,
            look_offset_height: 12.0,
            standoff_dist: 22.0,
            target_y_bias: 0.0,
            prefer_canyon_relief: false,
        },
    },
    ShotSpec {
        filename: "06_cherry_sanctuary.png",
        label: "Cherry Blossom Sanctuary (Morning Light)",
        time_of_day: 8.4,
        camera_mode: CameraMode::FirstPerson,
        open_pause_overlay: false,
        target: ShotTarget::BiomeFeature {
            biome: BiomeId::CherryBlossomSanctuary,
            preferred_voxels: CHERRY_VOXELS,
            look_offset_height: 11.5,
            standoff_dist: 27.0,
            target_y_bias: 1.5,
            prefer_canyon_relief: false,
        },
    },
    ShotSpec {
        filename: "07_isometric_overview.png",
        label: "Isometric Diorama Overview (Birch Valley, Autumn & Monolith)",
        time_of_day: 16.6,
        camera_mode: CameraMode::Isometric,
        open_pause_overlay: false,
        target: ShotTarget::IsometricValleyMonolith,
    },
    ShotSpec {
        filename: "08_esc_settings_overlay.png",
        label: "Live Game + Translucent ESC Settings Overlay",
        time_of_day: 16.9,
        camera_mode: CameraMode::FirstPerson,
        open_pause_overlay: true,
        target: ShotTarget::SpawnMonolithVista,
    },
];

/// Ejecuta la suite completa de 8 capturas PNG `1440×860` en GPU Vulkan real.
pub fn run_capture_shots_suite(
    out_dir: &Path,
    world: &mut WorldSession,
    renderer: &mut VoxRenderer,
    base_settings: &GameSettings,
    egui_ctx: &egui::Context,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("No se pudo crear directorio de capturas {}: {e}", out_dir.display()))?;

    let suite_start = Instant::now();
    let (w, h) = renderer.surface_size();
    tracing::info!(
        "[CAPTURE SHOTS] Iniciando suite de {} capturas ({}×{}) en {} ({}) -> {}",
        QA_SHOTS.len(),
        w,
        h,
        renderer.adapter_info.name,
        renderer.adapter_info.backend,
        out_dir.display()
    );

    // Garantizar alta calidad RTGI + sombras + MSAA 4x durante QA visual
    let mut qa_settings = base_settings.clone();
    qa_settings.graphics.rt_sun_shadows = true;
    qa_settings.graphics.probe_gi_enabled = true;
    qa_settings.graphics.cloud_shadows = true;
    qa_settings.graphics.msaa_samples = 4;
    qa_settings.graphics.bloom_intensity = qa_settings.graphics.bloom_intensity.max(0.35);
    qa_settings.graphics.probe_updates_per_frame = 512;
    qa_settings.graphics.render_distance_chunks = qa_settings.graphics.render_distance_chunks.max(8);
    renderer.apply_settings(&qa_settings.graphics);
    world.set_render_distance(qa_settings.graphics.render_distance_chunks);

    let mut camera = DualCamera::new(Vec3::ZERO);
    camera.set_fov_deg(qa_settings.graphics.fov_deg);

    // Recordar último centro cargado para no recargar el spawn en shot 7 -> shot 8
    let mut last_loaded_spawn = false;

    for (idx, shot) in QA_SHOTS.iter().enumerate() {
        let shot_start = Instant::now();
        let (cam_pos, yaw, pitch, focus_biome) = match &shot.target {
            ShotTarget::SpawnMonolithVista => {
                let anchor = Vec3::new(0.0, 48.0, 10.0);
                if !last_loaded_spawn {
                    world.reload_around(anchor, QA_SYNC_RADIUS, renderer);
                    last_loaded_spawn = true;
                }
                let (pos, y, p) = frame_spawn_monolith_shot(world);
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
                look_offset_height,
                standoff_dist,
                target_y_bias,
                prefer_canyon_relief,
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
                    *look_offset_height,
                    *standoff_dist,
                    *target_y_bias,
                    *prefer_canyon_relief,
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

        // Recentrar el brickmap exacto en la cámara de la toma y limpiar probes para convergencia total
        world.rebuild_and_upload_brickmap(cam_pos, renderer);
        renderer.invalidate_all_probes();
        renderer.clear_debug_lines();

        let sun_dir = sun_direction_from_time_of_day(shot.time_of_day);
        let fog_range = world.fog_range();

        // Calentar Probe RTGI (~38 frames × 512 probes = 19,456 actualizaciones -> 100% convergido!)
        let mut last_stats = vox_render::RenderStats::default();
        for f in 0..RTGI_WARMUP_FRAMES {
            let t = 4.0 + (f as f32) * 0.03;
            match renderer.render_frame(&camera, sun_dir, t, fog_range, None) {
                Ok(s) => last_stats = s,
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {}
                Err(e) => return Err(format!("Error de render durante warmup {}: {e:?}", shot.filename)),
            }
        }

        let shot_path = out_dir.join(shot.filename);
        let time_sec = 5.2 + idx as f32 * 0.5;

        if shot.open_pause_overlay {
            let mut ui_settings = base_settings.clone();
            ui_settings.graphics.time_of_day = shot.time_of_day;
            let mut hud = HudState {
                pause_open: true,
                settings_tab: SettingsTab::Graphics,
                camera_mode: camera.mode,
                ..HudState::default()
            };
            apply_vox_theme(egui_ctx);
            hud.theme_applied = true;

            let telemetry = UiTelemetry {
                fps: 142.0,
                frame_time_ms: 7.04,
                frame_history: vec![6.9, 7.1, 7.0, 6.8, 7.2, 7.0, 7.1, 6.95, 7.05, 7.0],
                gpu_name: renderer.adapter_info.name.clone(),
                gpu_backend: renderer.adapter_info.backend.clone(),
                loaded_chunks: last_stats.loaded_chunks,
                visible_chunks: last_stats.visible_chunks,
                drawn_quads: last_stats.drawn_quads,
                probes_updated: last_stats.probes_updated_this_frame,
                player_pos: cam_pos.to_array(),
                speed_mps: 0.0,
                current_biome: focus_biome,
                target_voxel: None,
                walk_mode: true,
                grapple_active: false,
                cave_enclosure: 0.08,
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

            // Pasada 1: sube el atlas de fuentes egui (`Managed(0)`) y calcula tamaños de ventana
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

            // Pasada 2: layout modal ya asentado y atlas de fuentes cargado en VRAM -> captura PNG exacta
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

/// Centra la cámara isométrica (Shot 07) en la frontera entre el bosque de abedules/otoño
/// y el Monolito de spawn para lucir abedules blancos, copas doradas/carmesí, coníferas y el Monolito completo.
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
    let fy = world.generator.spawn_height(fx.round() as i64, fz.round() as i64) as f32 + 6.0;
    Vec3::new(fx, fy, fz)
}

/// Encuadra la vista dorada del bosque de abedules mirando hacia el Monolito de spawn
/// desde la ladera de abedules/otoño con:
/// 1. Despeje absoluto en el cono frontal (18 bloques)
/// 2. Primer plano dominado por abedules blancos y copas doradas (penalizando muros de coníferas)
/// 3. Silueta clara del Monolito contra cielo dorado y nubes macro
fn frame_spawn_monolith_shot(world: &WorldSession) -> (Vec3, f32, f32) {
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

    let birch_center = find_densest_voxel_cluster(
        world,
        mono_x - 68,
        mono_z + 52,
        &[VoxelId::BIRCH_LOG, VoxelId::LEAVES_BIRCH, VoxelId::LEAVES_GOLD],
    )
    .unwrap_or_else(|| Vec3::new((mono_x - 82) as f32, (mono_ground + 8) as f32, (mono_z + 64) as f32));

    let mono_aim = Vec3::new(
        mono_x as f32 + 0.5,
        (mono_top_y - 6) as f32,
        mono_z as f32 + 0.5,
    );
    let dir_birch_to_mono = Vec3::new(
        mono_aim.x - birch_center.x,
        0.0,
        mono_aim.z - birch_center.z,
    )
    .normalize_or_zero();
    let perp = Vec3::new(-dir_birch_to_mono.z, 0.0, dir_birch_to_mono.x);

    let mut best_cam = Vec3::new(
        birch_center.x - dir_birch_to_mono.x * 24.0,
        (mono_top_y + 10) as f32,
        birch_center.z - dir_birch_to_mono.z * 24.0,
    );
    let mut best_target = mono_aim;
    let mut best_score = f32::NEG_INFINITY;

    for &back_dist in &[-6.0_f32, 6.0, 18.0, 32.0] {
        for &side in &[12.0_f32, 26.0, 42.0, 58.0, -12.0] {
            for &y_delta in &[2.0_f32, 10.0, 18.0, 24.0] {
                let cx = birch_center.x - dir_birch_to_mono.x * back_dist + perp.x * side;
                let cz = birch_center.z - dir_birch_to_mono.z * back_dist + perp.z * side;
                let local_ground = find_surface_solid_y(world, cx.round() as i64, cz.round() as i64)
                    .unwrap_or_else(|| world.generator.spawn_height(cx.round() as i64, cz.round() as i64))
                    as f32;
                let raw_y = (mono_top_y as f32 + y_delta).max(local_ground + 24.0).clamp(68.0, 106.0);
                let candidate = nudge_into_clear_air(world, Vec3::new(cx, raw_y, cz));

                // Composición por regla de tercios: abedules y otoño protagonizan el primer plano
                // y el valle central, mientras el Monolito se alza despejado contra el cielo dorado.
                let fg_birch = Vec3::new(
                    birch_center.x + perp.x * 16.0,
                    birch_center.y + 8.0,
                    birch_center.z + perp.z * 16.0,
                );
                let target = mono_aim.lerp(fg_birch, 0.34);
                let dir = (target - candidate).normalize_or_zero();
                let dir_mono = (mono_aim - candidate).normalize_or_zero();
                let dist_mono = (mono_aim - candidate).length();

                // 1. Cono frontal libre de obstrucciones (16 bloques)
                let near_blocked = count_foreground_cone_hits(world, candidate, dir, 16);

                // 2. Comprobar que el Monolito (cuerpo superior + cima) tiene línea de visión libre
                let mut mono_occluded = 0i32;
                let samples = 28;
                for s in 1..(samples - 1) {
                    let frac = s as f32 / samples as f32;
                    let p_top = candidate + dir_mono * (dist_mono * frac);
                    let p_mid = candidate
                        + ((mono_aim - Vec3::new(0.0, 10.0, 0.0)) - candidate) * frac;
                    if world
                        .get_voxel_world(p_top.x.floor() as i64, p_top.y.floor() as i64, p_top.z.floor() as i64)
                        .is_opaque()
                    {
                        mono_occluded += 2;
                    }
                    if world
                        .get_voxel_world(p_mid.x.floor() as i64, p_mid.y.floor() as i64, p_mid.z.floor() as i64)
                        .is_opaque()
                    {
                        mono_occluded += 1;
                    }
                }

                // 3. Medir qué biomas dominan realmente el primer y medio plano delante de ESTA cámara
                let right_xz = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
                let fwd_xz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                let mut birch_fg_score = 0.0_f32;
                let mut conifer_fg_penalty = 0.0_f32;
                for &d in &[14.0_f32, 26.0, 40.0, 56.0] {
                    for &s in &[-24.0_f32, -10.0, 0.0, 10.0, 24.0] {
                        let sx = (candidate.x + fwd_xz.x * d + right_xz.x * s).round() as i64;
                        let sz = (candidate.z + fwd_xz.z * d + right_xz.z * s).round() as i64;
                        let weight = if d <= 28.0 { 2.4 } else { 1.0 };
                        match world.generator.sample_biome(sx, sz) {
                            BiomeId::BirchWhisperForest => birch_fg_score += 4.0 * weight,
                            BiomeId::GoldenAutumnWoodland => birch_fg_score += 3.2 * weight,
                            BiomeId::AncientRedwoodCanopy | BiomeId::MistyPineTaiga => {
                                conifer_fg_penalty += 2.8 * weight;
                            }
                            _ => {}
                        }
                    }
                }

                // 4. Premiar elevación panorámica por encima del dosel de coníferas con Monolito libre
                let ideal_y = (mono_top_y as f32 + 8.0).max(local_ground + 28.0);
                let height_penalty = (candidate.y - ideal_y).abs() * 0.40;
                let score = birch_fg_score
                    - conifer_fg_penalty
                    - (near_blocked as f32) * 14.0
                    - (mono_occluded as f32) * 18.0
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

/// Cuenta voxels opacos/follaje invadiendo el cono frontal cercano de la cámara para evitar obstrucciones de lente.
fn count_foreground_cone_hits(
    world: &WorldSession,
    origin: Vec3,
    dir: Vec3,
    max_dist: i32,
) -> i32 {
    let right = dir.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(dir).normalize_or_zero();
    let mut hits = 0i32;
    for step in 1..=max_dist {
        let t = step as f32;
        let spread = t * 0.30;
        for &(rx, ry) in &[
            (0.0, 0.0),
            (-1.0, 0.0),
            (1.0, 0.0),
            (-0.85, -0.75),
            (0.85, -0.75),
            (0.0, -0.75),
            (0.0, 0.55),
        ] {
            let p = origin + dir * t + right * (rx * spread) + up * (ry * spread);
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

/// Busca el mejor punto focal dentro de los chunks cargados de un bioma (hongos, corales, magma, cerezos o cañón)
/// y coloca la cámara en aire limpio encuadrándolo con ángulo cinematográfico y cono frontal despejado.
#[allow(clippy::too_many_arguments)]
fn frame_biome_feature_shot(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    preferred_voxels: &[VoxelId],
    look_offset_height: f32,
    standoff_dist: f32,
    target_y_bias: f32,
    prefer_canyon_relief: bool,
) -> (Vec3, f32, f32) {
    let base_target = if prefer_canyon_relief {
        find_highest_relief_target(world, center_x, center_z, BiomeId::StratifiedRedCanyon)
            .or_else(|| find_densest_voxel_cluster(world, center_x, center_z, preferred_voxels))
            .unwrap_or_else(|| fallback_surface_target(world, center_x, center_z))
    } else if !preferred_voxels.is_empty() {
        find_densest_voxel_cluster(world, center_x, center_z, preferred_voxels)
            .unwrap_or_else(|| fallback_surface_target(world, center_x, center_z))
    } else {
        fallback_surface_target(world, center_x, center_z)
    };
    let aim_target = base_target + Vec3::new(0.0, target_y_bias, 0.0);

    // Probar 12 ángulos alrededor del punto focal exigiendo cono frontal libre (>= 8 bloques)
    let mut best_cam = nudge_into_clear_air(
        world,
        base_target + Vec3::new(-standoff_dist * 0.72, look_offset_height, standoff_dist * 0.72),
    );
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..12 {
        let ang = (i as f32) * (std::f32::consts::TAU / 12.0) + 0.25;
        let offset = Vec3::new(
            ang.cos() * standoff_dist,
            look_offset_height,
            ang.sin() * standoff_dist,
        );
        let candidate = nudge_into_clear_air(world, base_target + offset);
        let dir = (aim_target - candidate).normalize_or_zero();
        let dist = (base_target - candidate).length();

        let near_hits = count_foreground_cone_hits(world, candidate, dir, 8);

        let mut clear_ratio = 0.0f32;
        let samples = 14;
        for s in 1..samples {
            let p = candidate + dir * (dist * (s as f32 / samples as f32));
            let v = world.get_voxel_world(p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64);
            if !v.is_opaque() {
                clear_ratio += 1.0;
            }
        }
        let score = clear_ratio * 1.5
            - (near_hits as f32) * 4.5
            - (candidate.y - (base_target.y + look_offset_height)).abs() * 0.25;
        if score > best_score {
            best_score = score;
            best_cam = candidate;
        }
    }

    let (yaw, pitch) = look_angles(best_cam, aim_target);
    (best_cam, yaw, pitch)
}

fn find_densest_voxel_cluster(
    world: &WorldSession,
    center_x: i64,
    center_z: i64,
    wanted: &[VoxelId],
) -> Option<Vec3> {
    let search_r = 112i64;
    let mut hits: Vec<Vec3> = Vec::new();
    let cs = CHUNK_SIZE as i64;

    for (&cpos, chunk) in &world.chunks {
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

/// Eleva la cámara suavemente si está demasiado cerca o dentro de terreno/hojas.
fn nudge_into_clear_air(world: &WorldSession, mut pos: Vec3) -> Vec3 {
    pos.y = pos.y.clamp((SEA_LEVEL + 3) as f32, 118.0);
    for _ in 0..28 {
        let bx = pos.x.floor() as i64;
        let by = pos.y.floor() as i64;
        let bz = pos.z.floor() as i64;
        let mut blocked = false;
        'check: for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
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
        let ground = world
            .generator
            .spawn_height(camera.position.x.round() as i64, camera.position.z.round() as i64)
            as f32;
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
