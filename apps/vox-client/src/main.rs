#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod cli;
mod qa_modes;
mod world_session;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use glam::Vec3;
use vox_audio::{AcousticEnvironment, AudioConfig, AudioEngine, measure_cave_enclosure};
use vox_core::{
    BiomeId, DimensionId, EngineConfig, GameSettings, GraphicsPreset, GraphicsSettings,
    PortablePaths, WeatherKind, WorldPos,
};
use vox_ecs::{MAX_RENDER_INSTANCES, MobBoxInstance, MobWorld, ParticleSystem};
use vox_net::{ClientMessage, ServerMessage, create_local_transport};
use vox_physics::{
    BlockBreaker, CameraFeel, MovementMode, PlayerController, PlayerInput, PortalTracker, VoxelHit,
    WeatherController, dimension_min_safe_y, raycast_targetable_voxels,
    resolve_weather_for_environment,
};
use vox_render::{
    CameraMode, RenderConfig, RenderStats, ViewmodelState,
    camera::{CameraInput, DualCamera, sun_direction_from_time_of_day},
    egui_wgpu::ScreenDescriptor,
    renderer::{EguiRenderPayload, LineVertex, VoxRenderer},
};
use vox_ui::{HudState, UiAction, UiTelemetry, apply_vox_theme, draw_game_ui};
use vox_voxel::VoxelId;
use vox_worldgen::{find_dimension_spawn, locate_biome};
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalSize},
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use cli::{CliArgs, CliWeatherOverride};
use qa_modes::{BenchmarkRunner, run_capture_shots_suite};
use world_session::{DEFAULT_SPAWN_XZ, DEFAULT_UPLOAD_BUDGET_PER_FRAME, WorldSession};

const FIXED_SIM_DT: f32 = 1.0 / 60.0;
const DAY_CYCLE_HOURS_PER_SEC: f32 = 0.035;
const RAYCAST_REACH: f32 = 8.0;
const FRAME_HISTORY_CAPACITY: usize = 120;
const AUTOSAVE_INTERVAL_SECS: f32 = 15.0;
const DOUBLE_TAP_W_WINDOW: Duration = Duration::from_millis(280);
const MINE_HIT_SFX_INTERVAL_SECS: f32 = 0.18;

type DebugLinesCacheKey = (Option<WorldPos>, Option<([u32; 3], [u32; 3])>);

/// Estado ergonómico de teclas de sprint (`ShiftLeft`/`ShiftRight` o doble toque `W` en `<= 0.28s`)
/// y agacharse / descender (`ControlLeft`/`ControlRight`/`KeyC`), sincronizado en Walk, Fly e Isométrico.
#[derive(Debug, Default)]
struct MovementKeyTracker {
    shift_left: bool,
    shift_right: bool,
    ctrl_left: bool,
    ctrl_right: bool,
    crouch_c: bool,
    w_double_tap_sprint: bool,
    last_w_tap: Option<Instant>,
}

impl MovementKeyTracker {
    fn clear(&mut self) {
        self.shift_left = false;
        self.shift_right = false;
        self.ctrl_left = false;
        self.ctrl_right = false;
        self.crouch_c = false;
        self.w_double_tap_sprint = false;
        self.last_w_tap = None;
    }

    fn on_key_w(&mut self, pressed: bool, repeat: bool, now: Instant) {
        if pressed {
            if !repeat {
                if self
                    .last_w_tap
                    .is_some_and(|prev| now.duration_since(prev) <= DOUBLE_TAP_W_WINDOW)
                {
                    self.w_double_tap_sprint = true;
                    self.last_w_tap = None;
                } else {
                    self.last_w_tap = Some(now);
                }
            }
        } else {
            self.w_double_tap_sprint = false;
        }
    }

    #[inline]
    fn sprint_active(&self) -> bool {
        self.shift_left || self.shift_right || self.w_double_tap_sprint
    }

    #[inline]
    fn crouch_active(&self) -> bool {
        self.ctrl_left || self.ctrl_right || self.crouch_c
    }

    #[inline]
    fn apply_to_inputs(&self, player_input: &mut PlayerInput, iso_input: &mut CameraInput) {
        let sprint = self.sprint_active();
        let crouch = self.crouch_active();
        player_input.sprint = sprint;
        iso_input.sprint = sprint;
        player_input.crouch = crouch;
        iso_input.down = crouch;
    }
}

struct VoxApp {
    cli: CliArgs,
    paths: PortablePaths,
    settings_path: PathBuf,
    settings: GameSettings,
    first_boot_auto_preset: bool,
    ephemeral_weather: Option<CliWeatherOverride>,
    world: WorldSession,
    player: PlayerController,
    camera: DualCamera,
    player_input: PlayerInput,
    iso_input: CameraInput,
    movement_keys: MovementKeyTracker,
    hud: HudState,

    // Subsistemas Vox Engine v5 (Mobs, Partículas, Game Feel, Portales, Clima, Audio)
    mobs: MobWorld,
    mob_instances_buf: Vec<MobBoxInstance>,
    debug_lines_buf: Vec<LineVertex>,
    last_debug_lines_key: DebugLinesCacheKey,
    renderer_has_debug_lines: bool,
    telemetry: UiTelemetry,
    particles: ParticleSystem,
    feel: CameraFeel,
    block_breaker: BlockBreaker,
    portal_tracker: PortalTracker,
    weather: WeatherController,
    audio: AudioEngine,
    last_acoustic_env: AcousticEnvironment,
    last_audio_underwater: bool,
    mine_hit_sfx_timer: f32,
    lava_feedback_cooldown: f32,
    screenshot_seq: u64,

    window: Option<Arc<Window>>,
    renderer: Option<VoxRenderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    cursor_captured: bool,
    holding_left_mouse: bool,
    sun_forward: bool,
    sun_backward: bool,
    current_hit: Option<VoxelHit>,
    cached_biome_cell: Option<(i64, i64)>,
    cached_biome: BiomeId,
    cave_enclosure: f32,
    acoustics_timer: f32,
    autosave_timer: f32,
    sim_accumulator: f32,
    pending_screenshot: bool,

    // Tiempos CPU por etapa en microsegundos (combinados con GPU timestamps en `hud.stage_timings`)
    cpu_sim_physics_us: u32,
    cpu_mobs_ai_us: u32,
    cpu_chunk_stream_us: u32,
    cpu_brickmap_us: u32,

    process_start: Instant,
    boot_ms: f64,
    start_time: Instant,
    render_start: Instant,
    last_frame: Instant,
    fps_accum_time: f32,
    fps_accum_frames: u32,
    current_fps: f32,
    last_frame_ms: f32,
    last_render_stats: RenderStats,
    frame_history: VecDeque<f32>,
    total_frames: u32,

    benchmark: Option<BenchmarkRunner>,
}

impl VoxApp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cli: CliArgs,
        paths: PortablePaths,
        settings_path: PathBuf,
        settings: GameSettings,
        first_boot_auto_preset: bool,
        world: WorldSession,
        mut player: PlayerController,
        weather: WeatherController,
        audio: AudioEngine,
        process_start: Instant,
    ) -> Self {
        player.set_dimension_gravity(world.active_dimension);
        player.set_dimension_bounds(world.active_dimension);
        let mut camera = DualCamera::new(player.eye_position());
        camera.yaw = player.yaw;
        camera.pitch = player.pitch;
        camera.set_fov_deg(settings.graphics.fov_deg);

        let mut block_breaker = BlockBreaker::new();
        block_breaker.set_dimension(world.active_dimension);

        let initial_acoustic_env = if !cli.is_automated() && audio.is_active() {
            measure_cave_enclosure(player.eye_position(), &world)
        } else {
            AcousticEnvironment::default()
        };

        let mut mobs = MobWorld::with_seed(world.seed ^ 0x4D4F_4253);
        mobs.populate_showcase_for_dimension(world.active_dimension, player.position, &world);

        let mut particles = ParticleSystem::new();
        particles.set_quality_scale(particle_quality_for_preset(settings.graphics.preset));

        let mut hud = HudState {
            active_dimension: world.active_dimension,
            active_weather: weather.state(),
            active_mobs: mobs.active_count(),
            pending_world_name: world.world_name.clone(),
            pending_seed_text: world.seed.to_string(),
            ..HudState::default()
        };
        if !cli.is_automated() {
            hud.show_dimension_banner(world.active_dimension);
        }

        let mut telemetry = UiTelemetry {
            gpu_name: "GPU".to_string(),
            gpu_backend: "Vulkan".to_string(),
            world_name: world.world_name.clone(),
            world_seed: world.seed,
            ..UiTelemetry::default()
        };
        telemetry.frame_history.reserve(FRAME_HISTORY_CAPACITY);

        let ephemeral_weather = cli.weather_override;
        let now = Instant::now();
        Self {
            cli,
            paths,
            settings_path,
            settings,
            first_boot_auto_preset,
            ephemeral_weather,
            world,
            player,
            camera,
            player_input: PlayerInput::default(),
            iso_input: CameraInput::default(),
            movement_keys: MovementKeyTracker::default(),
            hud,
            mobs,
            mob_instances_buf: Vec::with_capacity(MAX_RENDER_INSTANCES),
            debug_lines_buf: Vec::with_capacity(32),
            last_debug_lines_key: (None, None),
            renderer_has_debug_lines: false,
            telemetry,
            particles,
            feel: CameraFeel::new(),
            block_breaker,
            portal_tracker: PortalTracker::new(),
            weather,
            audio,
            last_acoustic_env: initial_acoustic_env,
            last_audio_underwater: false,
            mine_hit_sfx_timer: 0.0,
            lava_feedback_cooldown: 0.0,
            screenshot_seq: 0,
            window: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            cursor_captured: false,
            holding_left_mouse: false,
            sun_forward: false,
            sun_backward: false,
            current_hit: None,
            cached_biome_cell: None,
            cached_biome: BiomeId::BirchWhisperForest,
            cave_enclosure: initial_acoustic_env.cave_enclosure,
            acoustics_timer: 0.0,
            autosave_timer: 0.0,
            sim_accumulator: 0.0,
            pending_screenshot: false,
            cpu_sim_physics_us: 0,
            cpu_mobs_ai_us: 0,
            cpu_chunk_stream_us: 0,
            cpu_brickmap_us: 0,
            process_start,
            boot_ms: 0.0,
            start_time: now,
            render_start: now,
            last_frame: now,
            fps_accum_time: 0.0,
            fps_accum_frames: 0,
            current_fps: 0.0,
            last_frame_ms: 0.0,
            last_render_stats: RenderStats::default(),
            frame_history: VecDeque::with_capacity(FRAME_HISTORY_CAPACITY),
            total_frames: 0,
            benchmark: None,
        }
    }

    fn set_cursor_capture(&mut self, captured: bool) {
        if self.cli.is_automated() {
            return;
        }
        if let Some(win) = &self.window {
            let mode = if captured {
                CursorGrabMode::Locked
            } else {
                CursorGrabMode::None
            };
            let ok = win.set_cursor_grab(mode).is_ok()
                || (captured && win.set_cursor_grab(CursorGrabMode::Confined).is_ok());
            if ok || !captured {
                win.set_cursor_visible(!captured);
                self.cursor_captured = captured;
            }
        }
    }

    fn clear_movement_inputs(&mut self) {
        self.player_input = PlayerInput::default();
        self.iso_input = CameraInput::default();
        self.movement_keys.clear();
        self.sun_forward = false;
        self.sun_backward = false;
        self.holding_left_mouse = false;
        self.mine_hit_sfx_timer = 0.0;
        self.block_breaker.reset();
    }

    fn sync_audio_underwater(&mut self, force: bool) {
        let submerged = !self.cli.is_automated() && self.player.head_submerged;
        if force || submerged != self.last_audio_underwater {
            self.last_audio_underwater = submerged;
            self.audio.set_underwater(submerged);
        }
    }

    fn sync_camera_from_player(&mut self) {
        let walk_mode = matches!(self.player.mode, MovementMode::Walk);
        let eye_offset = if walk_mode && self.camera.mode == CameraMode::FirstPerson {
            self.feel.eye_world_offset(self.player.flat_right())
        } else {
            Vec3::ZERO
        };
        self.camera.position = self.player.eye_position() + eye_offset;
        self.camera.yaw = self.player.yaw;
        self.camera.pitch = self.player.pitch;
        self.camera.roll_rad = if walk_mode && self.camera.mode == CameraMode::FirstPerson {
            self.feel.roll_rad
        } else {
            0.0
        };
        self.camera.velocity = self.player.velocity;
        self.camera.speed_mps = self.player.speed_mps;
        let fov_offset = if self.camera.mode == CameraMode::FirstPerson {
            self.feel.fov_offset_deg
        } else {
            0.0
        };
        self.camera
            .set_fov_deg((self.settings.graphics.fov_deg + fov_offset).clamp(45.0, 120.0));
    }

    fn save_settings_quietly(&self) {
        if self.cli.is_automated() || self.cli.ephemeral_preset {
            return;
        }
        if let Err(err) = self.settings.save(&self.settings_path) {
            tracing::warn!(
                "No se pudo guardar {}: {err}",
                self.settings_path.display()
            );
        }
    }

    fn save_world_quietly(&mut self) {
        if self.cli.is_automated() {
            return;
        }
        let weather_kind = self.weather.state().kind;
        if let Err(err) =
            self.world
                .save_metadata(&self.player, self.settings.graphics.time_of_day, weather_kind)
        {
            tracing::warn!("{err}");
        }
    }

    fn apply_live_settings(&mut self) {
        self.settings = self.settings.clone().sanitized();
        self.save_settings_quietly();
        let fov_offset = if self.camera.mode == CameraMode::FirstPerson {
            self.feel.fov_offset_deg
        } else {
            0.0
        };
        self.camera
            .set_fov_deg((self.settings.graphics.fov_deg + fov_offset).clamp(45.0, 120.0));
        self.world
            .set_render_distance(self.settings.graphics.render_distance_chunks);
        let needs_brickmap =
            self.settings.graphics.rt_sun_shadows || self.settings.graphics.probe_gi_enabled;
        self.world
            .set_brickmap_enabled(needs_brickmap, self.camera.position);
        self.particles
            .set_quality_scale(particle_quality_for_preset(self.settings.graphics.preset));
        self.audio.set_settings(self.settings.audio.clone());
        if let Some(renderer) = &mut self.renderer {
            renderer.apply_settings(&self.settings.graphics);
        }
    }

    /// Ejecuta la rotura de un bloque, genera partículas de escombros y dispara SFX de material.
    fn apply_block_break(&mut self, broken_pos: WorldPos, broken_voxel: VoxelId) -> bool {
        let edited = if let Some(renderer) = &mut self.renderer {
            self.world.edit_voxel(broken_pos, VoxelId::AIR, renderer)
        } else {
            false
        };
        if edited {
            self.feel.trigger_swing();
            let center = broken_pos.as_vec3() + Vec3::splat(0.5);
            self.particles.spawn_block_break_burst(
                center,
                broken_voxel.visual().albedo_rgb,
                18,
            );
            self.audio.play_block_break(broken_voxel.surface_sound());
        }
        edited
    }

    /// Alterna el gancho y reproduce SFX diferenciado para enganche, lanzamiento o desenganche.
    fn handle_grapple_toggle(&mut self) {
        let was_active = self.player.grapple.active;
        let latched = self.player.toggle_grapple(&self.world);
        if was_active && !latched {
            self.audio.play_grapple_detach();
        } else {
            self.audio.play_grapple(latched);
        }
    }

    /// Recalcula oclusión acústica en la posición actual del jugador y sincroniza el motor de audio.
    fn sync_audio_and_acoustics_now(&mut self) {
        if !self.cli.is_automated()
            && (self.audio.is_active() || self.settings.gameplay.show_debug_hud)
        {
            let acoustic = measure_cave_enclosure(self.player.eye_position(), &self.world);
            self.cave_enclosure = acoustic.cave_enclosure;
            self.last_acoustic_env = acoustic;
        }
        self.audio.set_environment(
            self.world.active_dimension,
            self.weather.state(),
            self.last_acoustic_env,
            self.settings.graphics.time_of_day,
        );
    }

    /// Rescata de forma segura al jugador si cae al vacío (p. ej. bajo islas flotantes de Aetherium).
    fn rescue_from_void(&mut self) {
        let spawn = self.world.default_spawn_feet;
        if (self.player.position - spawn).length() > 128.0
            && let Some(renderer) = &mut self.renderer
        {
            let sync_r = self.world.streamer.config().sync_core_radius;
            self.world.reload_around(spawn, sync_r, renderer);
        }
        let safe_pos = self
            .world
            .find_safe_standing_pos(spawn.x.round() as i64, spawn.z.round() as i64);
        self.player.teleport(safe_pos);
        self.player.set_dimension_bounds(self.world.active_dimension);
        self.block_breaker.reset();
        self.feel.reset();
        self.holding_left_mouse = false;
        self.mine_hit_sfx_timer = 0.0;
        self.player_input.grapple_reel = false;
        self.sim_accumulator = 0.0;
        self.sync_camera_from_player();
        self.sync_audio_underwater(true);
        if let Some(renderer) = &mut self.renderer {
            renderer.set_break_progress(None);
            renderer.set_underwater_state(
                self.player.underwater_kind(),
                self.player.head_water_depth,
            );
        }
        self.audio.play_void_rescue();
        self.hud
            .push_toast("Corriente ascendente: rescatado del vacío", false, 3.6);
        tracing::info!(
            "Rescate del vacío en {} -> ({:.1}, {:.1}, {:.1})",
            self.world.active_dimension.display_name(),
            safe_pos.x,
            safe_pos.y,
            safe_pos.z
        );
    }

    /// Estado sumergido `(kind: 0..=2, depth_m)` del punto de vista actual de la cámara.
    fn current_camera_underwater_state(&self) -> (u8, f32) {
        if self.camera.mode == CameraMode::FirstPerson && self.benchmark.is_none() {
            return (self.player.underwater_kind(), self.player.head_water_depth);
        }
        let eye = self.camera.position;
        let wx = eye.x.floor() as i64;
        let wy = eye.y.floor() as i64;
        let wz = eye.z.floor() as i64;
        let v = self.world.get_voxel_world(wx, wy, wz);
        if !v.is_water() {
            return (0, 0.0);
        }
        let kind = if v == VoxelId::SWAMP_WATER { 2 } else { 1 };
        let mut depth = (wy as f32 + 1.0 - eye.y).clamp(0.05, 1.0);
        for dy in 1..=15 {
            if self.world.get_voxel_world(wx, wy + dy, wz).is_water() {
                depth += 1.0;
            } else {
                break;
            }
        }
        (kind, depth.clamp(0.0, 16.0))
    }

    /// Transición dimensional completa y libre de fugas (`Overworld` ↔ `Aetherium` ↔ `Umbra`).
    fn switch_dimension(&mut self, target_dim: DimensionId) {
        if self.renderer.is_none() {
            return;
        }
        self.clear_movement_inputs();
        self.feel.reset();
        self.player.grapple.active = false;

        let (safe_feet, yaw, pitch) = {
            let Some(renderer) = self.renderer.as_mut() else {
                return;
            };
            renderer.set_break_progress(None);
            self.world.switch_dimension_world(target_dim, renderer)
        };

        self.mobs.clear_for_dimension_switch();
        self.particles.clear();
        self.player.set_dimension_gravity(target_dim);
        self.player.set_dimension_bounds(target_dim);
        self.block_breaker.set_dimension(target_dim);
        self.block_breaker.reset();
        self.player.teleport(safe_feet);
        self.player.yaw = yaw;
        self.player.pitch = pitch;
        self.sync_camera_from_player();
        self.cached_biome_cell = None;

        self.mobs
            .populate_showcase_for_dimension(target_dim, safe_feet, &self.world);

        // Adaptar clima inmediatamente al nuevo entorno dimensional (limpiando overrides incompatibles de Overworld)
        let biome = self.world.biome_at(safe_feet);
        if self.ephemeral_weather.is_none()
            && target_dim != DimensionId::Overworld
            && let Some(forced) = self.settings.graphics.weather_override
            && resolve_weather_for_environment(forced, target_dim, biome) != forced
        {
            self.settings.graphics.weather_override = None;
            self.settings.graphics.weather_auto = true;
            self.save_settings_quietly();
        }
        let (weather_auto, weather_override) = self.effective_weather_policy();
        if weather_auto && weather_override.is_none() {
            let natural =
                resolve_weather_for_environment(self.weather.state().kind, target_dim, biome);
            self.weather.set_immediate(natural, target_dim);
        } else if let Some(forced) = weather_override {
            self.weather.set_immediate(forced, target_dim);
        }
        let weather_state = self.weather.state();

        self.portal_tracker.trigger_cooldown();
        self.hud.portal_charge = 0.0;
        self.audio.play_portal_travel(target_dim);
        self.sync_audio_and_acoustics_now();
        self.sync_audio_underwater(true);
        self.hud.active_dimension = target_dim;
        self.hud.active_weather = weather_state;
        self.hud.active_mobs = self.mobs.active_count();
        self.hud.show_dimension_banner(target_dim);
        self.particles
            .spawn_portal_burst(safe_feet + Vec3::new(0.0, 1.1, 0.0), target_dim);

        let (uw_kind, uw_depth) = self.current_camera_underwater_state();
        if let Some(renderer) = &mut self.renderer {
            renderer.set_dimension(target_dim);
            renderer.set_weather(weather_state);
            renderer.set_underwater_state(uw_kind, uw_depth);
        }

        self.save_world_quietly();
        tracing::info!(
            "Viaje dimensional completado -> {} en ({:.1}, {:.1}, {:.1}) | gravedad {:.2}x | mobs: {}",
            target_dim.display_name(),
            safe_feet.x,
            safe_feet.y,
            safe_feet.z,
            target_dim.gravity_scale(),
            self.mobs.active_count()
        );
    }

    /// Recarga en caliente (`F5` o botón en Ajustes Avanzados) de todos los shaders WGSL sin crashear.
    fn reload_shaders_hot(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            match renderer.reload_shaders() {
                Ok(count) => {
                    tracing::info!("Shaders WGSL recargados en caliente ({count} módulos)");
                    self.hud
                        .push_toast(format!("Shaders recargados ({count} módulos)"), false, 3.0);
                }
                Err(msg) => {
                    tracing::warn!("Error WGSL (revertido): {msg}");
                    self.hud
                        .push_toast(format!("Error WGSL (revertido): {msg}"), true, 5.0);
                }
            }
        }
    }

    #[inline]
    fn effective_weather_policy(&self) -> (bool, Option<vox_core::WeatherKind>) {
        match self.ephemeral_weather {
            Some(CliWeatherOverride::Auto) => (true, None),
            Some(CliWeatherOverride::Forced(k)) => (false, Some(k)),
            None => (
                self.settings.graphics.weather_auto,
                self.settings.graphics.weather_override,
            ),
        }
    }

    fn next_screenshot_path(&mut self) -> PathBuf {
        let dir = self.paths.root.join("screenshots");
        let _ = std::fs::create_dir_all(&dir);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        self.screenshot_seq = self.screenshot_seq.wrapping_add(1);
        dir.join(format!("vox_{stamp}_{:03}.png", self.screenshot_seq))
    }

    fn sync_debug_lines_to_renderer(&mut self) {
        let outline_target = if self.camera.mode == CameraMode::FirstPerson
            && !self.hud.is_modal_open()
            && self.benchmark.is_none()
        {
            self.current_hit.map(|h| h.voxel_pos)
        } else {
            None
        };
        let rope_endpoints = self.player.grapple_rope_endpoints();
        let rope_key = rope_endpoints.map(|(h, a)| {
            (
                [h.x.to_bits(), h.y.to_bits(), h.z.to_bits()],
                [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
            )
        });
        let new_key = (outline_target, rope_key);

        if new_key.0.is_none() && new_key.1.is_none() {
            if self.renderer_has_debug_lines {
                if let Some(renderer) = &mut self.renderer {
                    renderer.clear_debug_lines();
                }
                self.renderer_has_debug_lines = false;
                self.last_debug_lines_key = (None, None);
            }
            return;
        }

        if self.renderer_has_debug_lines && self.last_debug_lines_key == new_key {
            return;
        }

        self.debug_lines_buf.clear();
        if let Some(wp) = outline_target {
            let p = wp.as_vec3();
            let eps = Vec3::splat(0.005);
            self.debug_lines_buf.extend(LineVertex::block_outline(
                p - eps,
                p + Vec3::ONE + eps,
                [0.95, 0.99, 1.0, 0.92],
            ));
        }

        if let Some((hand, anchor)) = rope_endpoints {
            let rope_color = [0.98, 0.78, 0.30, 1.0];
            self.debug_lines_buf
                .extend_from_slice(&LineVertex::segment(hand, anchor, rope_color));
            let offset = Vec3::new(0.015, 0.015, 0.0);
            self.debug_lines_buf.extend_from_slice(&LineVertex::segment(
                hand + offset,
                anchor + offset,
                [0.95, 0.62, 0.18, 0.85],
            ));
        }

        if let Some(renderer) = &mut self.renderer {
            renderer.set_debug_lines(&self.debug_lines_buf);
            self.renderer_has_debug_lines = !self.debug_lines_buf.is_empty();
            self.last_debug_lines_key = new_key;
        }
    }

    fn handle_ui_actions(&mut self, actions: Vec<UiAction>, event_loop: &ActiveEventLoop) {
        for action in actions {
            match action {
                UiAction::ResumeGame => {
                    self.hud.close_pause();
                    self.hud.inventory_open = false;
                    self.set_cursor_capture(true);
                }
                UiAction::SettingsChanged => {
                    self.apply_live_settings();
                }
                UiAction::SwitchDimension(dim) => {
                    self.hud.close_pause();
                    self.hud.inventory_open = false;
                    self.switch_dimension(dim);
                    self.set_cursor_capture(true);
                }
                UiAction::SetWeatherOverride(opt) => {
                    // Interacción explícita del usuario en ESC sustituye cualquier flag `--weather` efímero.
                    self.ephemeral_weather = None;
                    self.settings.graphics.weather_auto = opt.is_none();
                    self.settings.graphics.weather_override = opt;
                    if let Some(kind) = opt {
                        self.weather.set_immediate(kind, self.world.active_dimension);
                    }
                    let state = self.weather.state();
                    self.hud.active_weather = state;
                    if let Some(renderer) = &mut self.renderer {
                        renderer.set_weather(state);
                    }
                    self.audio.set_environment(
                        self.world.active_dimension,
                        state,
                        self.last_acoustic_env,
                        self.settings.graphics.time_of_day,
                    );
                    self.apply_live_settings();
                }
                UiAction::ReloadShaders => {
                    self.reload_shaders_hot();
                }
                UiAction::TeleportToBiome(biome) => {
                    self.hud.close_pause();
                    self.hud.inventory_open = false;
                    self.clear_movement_inputs();
                    self.feel.reset();
                    self.player.grapple.active = false;
                    let was_other_dim = self.world.active_dimension != DimensionId::Overworld;
                    let safe_feet_opt = if let Some(renderer) = &mut self.renderer {
                        renderer.set_break_progress(None);
                        Some(self.world.teleport_to_biome(
                            biome,
                            self.player.position,
                            renderer,
                        ))
                    } else {
                        None
                    };
                    if let Some(safe_feet) = safe_feet_opt {
                        self.player.set_dimension_gravity(DimensionId::Overworld);
                        self.player.set_dimension_bounds(DimensionId::Overworld);
                        self.block_breaker.set_dimension(DimensionId::Overworld);
                        self.block_breaker.reset();
                        self.player.teleport(safe_feet);
                        self.sync_camera_from_player();
                        self.cached_biome_cell = None;
                        self.mobs.clear_for_dimension_switch();
                        self.particles.clear();
                        self.mobs.populate_showcase_for_dimension(
                            DimensionId::Overworld,
                            safe_feet,
                            &self.world,
                        );
                        let (weather_auto, weather_override) = self.effective_weather_policy();
                        if weather_auto && weather_override.is_none() {
                            let natural = resolve_weather_for_environment(
                                self.weather.state().kind,
                                DimensionId::Overworld,
                                biome,
                            );
                            self.weather.set_immediate(natural, DimensionId::Overworld);
                        }
                        let weather_state = self.weather.state();
                        self.hud.active_dimension = DimensionId::Overworld;
                        self.hud.active_weather = weather_state;
                        self.hud.active_mobs = self.mobs.active_count();
                        self.hud.portal_charge = 0.0;
                        let (uw_kind, uw_depth) = self.current_camera_underwater_state();
                        if let Some(renderer) = &mut self.renderer {
                            renderer.set_weather(weather_state);
                            renderer.set_underwater_state(uw_kind, uw_depth);
                        }
                        if was_other_dim {
                            self.portal_tracker.trigger_cooldown();
                            self.audio.play_portal_travel(DimensionId::Overworld);
                            self.hud.show_dimension_banner(DimensionId::Overworld);
                        }
                        self.sync_audio_and_acoustics_now();
                        self.sync_audio_underwater(true);
                        if was_other_dim {
                            self.save_world_quietly();
                        }
                        tracing::info!(
                            "Teletransportado a bioma '{}' en ({:.1}, {:.1}, {:.1})",
                            biome.display_name(),
                            safe_feet.x,
                            safe_feet.y,
                            safe_feet.z
                        );
                    }
                    self.set_cursor_capture(true);
                }
                UiAction::RegenerateSeed(new_seed) => {
                    self.hud.close_pause();
                    self.hud.inventory_open = false;
                    self.clear_movement_inputs();
                    self.feel.reset();
                    self.player.grapple.active = false;
                    let regen_opt = if let Some(renderer) = &mut self.renderer {
                        renderer.set_break_progress(None);
                        Some(self.world.regenerate_seed(new_seed, renderer))
                    } else {
                        None
                    };
                    if let Some((feet, yaw, pitch)) = regen_opt {
                        self.player.set_dimension_gravity(DimensionId::Overworld);
                        self.player.set_dimension_bounds(DimensionId::Overworld);
                        self.block_breaker.set_dimension(DimensionId::Overworld);
                        self.block_breaker.reset();
                        self.portal_tracker = PortalTracker::new();
                        self.hud.portal_charge = 0.0;
                        self.player.teleport(feet);
                        self.player.yaw = yaw;
                        self.player.pitch = pitch;
                        self.sync_camera_from_player();
                        self.cached_biome_cell = None;
                        self.mobs = MobWorld::with_seed(new_seed ^ 0x4D4F_4253);
                        self.mobs.populate_showcase_for_dimension(
                            DimensionId::Overworld,
                            feet,
                            &self.world,
                        );
                        self.particles.clear();
                        self.weather = WeatherController::with_seed(new_seed ^ 0x5745_4154);
                        let (_, weather_override) = self.effective_weather_policy();
                        if let Some(forced) = weather_override {
                            self.weather.set_immediate(forced, DimensionId::Overworld);
                        }
                        let weather_state = self.weather.state();
                        let (uw_kind, uw_depth) = self.current_camera_underwater_state();
                        if let Some(renderer) = &mut self.renderer {
                            renderer.set_weather(weather_state);
                            renderer.set_underwater_state(uw_kind, uw_depth);
                        }
                        self.hud.active_dimension = DimensionId::Overworld;
                        self.hud.active_weather = weather_state;
                        self.hud.active_mobs = self.mobs.active_count();
                        self.hud.pending_seed_text = new_seed.to_string();
                        self.sync_audio_and_acoustics_now();
                        self.sync_audio_underwater(true);
                        self.save_world_quietly();
                        tracing::info!("Mundo regenerado con nueva semilla: {new_seed}");
                    }
                    self.set_cursor_capture(true);
                }
                UiAction::SaveWorld => {
                    self.save_settings_quietly();
                    self.save_world_quietly();
                    tracing::info!(
                        "Mundo '{}' guardado ({} chunks, {} regiones .voxr)",
                        self.world.world_name,
                        self.world.storage.count_saved_chunks(),
                        self.world.storage.count_region_files()
                    );
                }
                UiAction::TakeScreenshot => {
                    self.pending_screenshot = true;
                }
                UiAction::ToggleCameraMode => {
                    self.camera.toggle_mode();
                    self.hud.camera_mode = self.camera.mode;
                    if self.camera.mode == CameraMode::FirstPerson {
                        self.sync_camera_from_player();
                    } else {
                        self.camera.roll_rad = 0.0;
                        self.hud.inventory_open = false;
                        self.block_breaker.reset();
                        self.mine_hit_sfx_timer = 0.0;
                    }
                }
                UiAction::ToggleWalkMode => {
                    let mode = self.player.toggle_mode();
                    tracing::info!("Modo de movimiento cambiado a {:?}", mode);
                }
                UiAction::QuitToDesktop => {
                    self.save_settings_quietly();
                    self.save_world_quietly();
                    event_loop.exit();
                }
            }
        }
    }
}

impl Drop for VoxApp {
    fn drop(&mut self) {
        if !self.cli.is_automated() {
            self.save_world_quietly();
        }
    }
}

impl ApplicationHandler for VoxApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let mut attrs = Window::default_attributes()
            .with_title("Vox Engine v4 — Vulkan RTGI")
            .with_visible(true);
        if self.cli.capture_shots_dir.is_some() {
            // Resolución física exacta 1280×720 para la suite QA de 21 PNGs reproducibles
            attrs = attrs
                .with_inner_size(PhysicalSize::new(1280u32, 720u32))
                .with_resizable(false);
        } else {
            attrs = attrs.with_inner_size(LogicalSize::new(1440.0, 860.0));
        }

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("crear ventana winit"),
        );
        window.set_visible(true);
        if !self.cli.is_automated() {
            window.focus_window();
        }

        let render_cfg = RenderConfig {
            prefer_vulkan_backend: true,
            vsync: self.settings.graphics.vsync,
            render_scale: self.settings.graphics.render_scale,
            ..RenderConfig::default()
        };
        let mut renderer =
            VoxRenderer::new(window.clone(), &render_cfg).expect("inicializar VoxRenderer");

        // Cargar overrides externos seguros desde `assets/textures/` si el directorio existe
        let textures_override_dir = Path::new("assets/textures");
        if textures_override_dir.is_dir() {
            let loaded_overrides = renderer.load_texture_overrides(textures_override_dir);
            if loaded_overrides > 0 {
                tracing::info!(
                    "Texturas personalizadas cargadas desde {}: {} capas",
                    textures_override_dir.display(),
                    loaded_overrides
                );
            }
        }

        let focus = self.player.eye_position();
        if self.first_boot_auto_preset {
            self.first_boot_auto_preset = false;
            let recommended = renderer.recommended_preset();
            let prev_time = self.settings.graphics.time_of_day;
            let prev_auto = self.settings.graphics.auto_day_cycle;
            let prev_fov = self.settings.graphics.fov_deg;
            self.settings.graphics = GraphicsSettings::from_preset(recommended);
            self.settings.graphics.time_of_day = prev_time;
            self.settings.graphics.auto_day_cycle = prev_auto;
            self.settings.graphics.fov_deg = prev_fov;
            if let Some(radius) = self.cli.radius_override {
                self.settings.graphics.render_distance_chunks = radius.clamp(4, 14);
            }
            self.settings = self.settings.clone().sanitized();
            self.camera.set_fov_deg(self.settings.graphics.fov_deg);
            self.world
                .set_render_distance(self.settings.graphics.render_distance_chunks);
            self.particles
                .set_quality_scale(particle_quality_for_preset(self.settings.graphics.preset));
            let needs_brickmap =
                self.settings.graphics.rt_sun_shadows || self.settings.graphics.probe_gi_enabled;
            if needs_brickmap {
                self.world.enable_brickmap_sync_for_boot(focus);
            } else {
                self.world.set_brickmap_enabled(false, focus);
            }
            if !self.cli.is_automated() {
                self.save_settings_quietly();
            }
            tracing::info!(
                "Primer arranque: preset automático {:?} para GPU '{}' ({})",
                recommended,
                renderer.adapter_info.name,
                renderer.adapter_info.device_type
            );
        }

        renderer.apply_settings(&self.settings.graphics);
        renderer.set_gpu_profiling_enabled(
            self.settings.gameplay.show_debug_hud && self.cli.benchmark_frames.is_none(),
        );
        renderer.set_dimension(self.world.active_dimension);
        renderer.set_weather(self.weather.state());
        let (uw_kind, uw_depth) = self.current_camera_underwater_state();
        renderer.set_underwater_state(uw_kind, uw_depth);
        self.world.upload_initial_to_renderer(&mut renderer, focus);
        self.telemetry.gpu_name = renderer.adapter_info.name.clone();
        self.telemetry.gpu_backend = renderer.adapter_info.backend.clone();

        self.audio.set_settings(self.settings.audio.clone());
        self.audio.set_environment(
            self.world.active_dimension,
            self.weather.state(),
            self.last_acoustic_env,
            self.settings.graphics.time_of_day,
        );
        self.sync_audio_underwater(true);

        apply_vox_theme(&self.egui_ctx);
        self.hud.theme_applied = true;
        self.hud.camera_mode = self.camera.mode;

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            event_loop,
            Some(window.scale_factor() as f32),
            window.theme(),
            None,
        );

        self.boot_ms = self.process_start.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "Vox Engine v4 listo en {:.1} ms | Mundo: '{}' (seed {}) | Dimensión: {} | Clima: {} | Audio: {} | GPU: {} ({}) | MSAA {}x | RT Shadows: {} | Probe RTGI: {} | Timestamps: {} | Horizonte: {} chunks",
            self.boot_ms,
            self.world.world_name,
            self.world.seed,
            self.world.active_dimension.display_name(),
            self.weather.state().kind.display_name(),
            if self.audio.is_active() { "WASAPI activo" } else { "silencioso" },
            renderer.adapter_info.name,
            renderer.adapter_info.backend,
            renderer.active_msaa_samples(),
            self.settings.graphics.rt_sun_shadows,
            self.settings.graphics.probe_gi_enabled,
            renderer.gpu_timestamps_supported(),
            self.world.total_stream_radius()
        );
        tracing::info!(
            "Controles: WASD Mover · Shift / W×2 Correr · Ctrl / C Agacharse · Espacio Saltar / Trepar 2 bloques · LMB/RMB Minar/Colocar · E/Tab Bloques · F Gancho · V Volar/Caminar · I Isométrico · F2 Captura · F3 Diagnóstico · F5 Shaders · ESC Pausa"
        );

        // Modo automatizado --capture-shots <dir>: capturar las 21 escenas QA v5 (1280×720) y salir
        if let Some(shots_dir) = self.cli.capture_shots_dir.clone() {
            let preserve_low_preset = self.cli.profile_override == Some(GraphicsPreset::Low);
            let res = run_capture_shots_suite(
                &shots_dir,
                &mut self.world,
                &mut renderer,
                &self.settings,
                &self.egui_ctx,
                preserve_low_preset,
            );
            if let Err(err) = res {
                tracing::error!("[CAPTURE SHOTS ERROR] {err}");
                std::process::exit(1);
            }
            event_loop.exit();
            return;
        }

        if let Some(bench_frames) = self.cli.benchmark_frames {
            self.player.set_mode(MovementMode::Fly);
            self.benchmark = Some(BenchmarkRunner::new(bench_frames, self.boot_ms));
        }

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);
        let now = Instant::now();
        self.render_start = now;
        self.last_frame = now;
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.cursor_captured
            && !self.hud.is_modal_open()
        {
            let sens = self.settings.gameplay.mouse_sensitivity;
            let invert_y = self.settings.gameplay.invert_y;
            match self.camera.mode {
                CameraMode::FirstPerson => {
                    self.player
                        .add_look_delta(dx as f32, dy as f32, sens, invert_y);
                    self.camera.yaw = self.player.yaw;
                    self.camera.pitch = self.player.pitch;
                }
                CameraMode::Isometric => {
                    self.camera
                        .add_mouse_delta_with_settings(dx as f32, dy as f32, sens, invert_y);
                }
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let mut egui_consumed = false;
        let pointer_event = matches!(
            event,
            WindowEvent::MouseInput { .. }
                | WindowEvent::MouseWheel { .. }
                | WindowEvent::CursorMoved { .. }
                | WindowEvent::CursorEntered { .. }
                | WindowEvent::CursorLeft { .. }
        );
        if !(self.cursor_captured && !self.hud.is_modal_open() && pointer_event)
            && let (Some(win), Some(egui_state)) = (&self.window, &mut self.egui_state)
        {
            let resp = egui_state.on_window_event(win, &event);
            egui_consumed = resp.consumed;
        }

        match event {
            WindowEvent::CloseRequested => {
                self.save_settings_quietly();
                self.save_world_quietly();
                event_loop.exit();
            }
            WindowEvent::Focused(false) => {
                self.set_cursor_capture(false);
                self.clear_movement_inputs();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left && state == ElementState::Released {
                    self.holding_left_mouse = false;
                    self.mine_hit_sfx_timer = 0.0;
                }
                if state == ElementState::Pressed && !self.hud.is_modal_open() && !egui_consumed {
                    match button {
                        MouseButton::Left => {
                            if !self.cursor_captured {
                                self.set_cursor_capture(true);
                            } else if self.camera.mode == CameraMode::FirstPerson {
                                self.holding_left_mouse = true;
                                self.mine_hit_sfx_timer = 0.0;
                                self.feel.trigger_swing();
                                self.block_breaker.on_tap_press();
                                let targeted =
                                    self.current_hit.map(|h| (h.voxel_pos, h.voxel_id));
                                if let Some((broken_pos, broken_voxel)) = self
                                    .block_breaker
                                    .try_tap_break(targeted, self.world.active_dimension)
                                    && self.apply_block_break(broken_pos, broken_voxel)
                                {
                                    self.current_hit = None;
                                }
                            }
                        }
                        MouseButton::Right => {
                            if self.cursor_captured
                                && self.camera.mode == CameraMode::FirstPerson
                                && let Some(hit) = self.current_hit
                            {
                                let selected = self.hud.selected_voxel();
                                if !selected.is_air()
                                    && (selected.is_water()
                                        || selected.is_portal_core()
                                        || selected.is_cross_flora()
                                        || self.player.can_place_block(hit.adjacent_pos))
                                    && let Some(renderer) = &mut self.renderer
                                    && self.world.edit_voxel(hit.adjacent_pos, selected, renderer)
                                {
                                    self.feel.trigger_swing();
                                    let center = hit.adjacent_pos.as_vec3() + Vec3::splat(0.5);
                                    self.particles.spawn_block_place_puff(
                                        center,
                                        selected.visual().albedo_rgb,
                                    );
                                    self.audio.play_block_place(selected.surface_sound());
                                }
                            }
                        }
                        MouseButton::Middle
                            if self.cursor_captured
                                && self.camera.mode == CameraMode::FirstPerson =>
                        {
                            self.handle_grapple_toggle();
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !self.hud.is_modal_open() && !egui_consumed {
                    let amount = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.02,
                    };
                    if amount.abs() > 1e-4 {
                        match self.camera.mode {
                            CameraMode::Isometric => self.camera.add_scroll(amount),
                            CameraMode::FirstPerson => {
                                self.hud.scroll_hotbar(if amount > 0.0 { -1 } else { 1 });
                                self.block_breaker.reset();
                            }
                        }
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };

                // Teclas globales (ESC / F2 / F3 / F5 / Tab / E)
                match code {
                    KeyCode::Escape if pressed && !event.repeat => {
                        self.hud.toggle_pause();
                        if self.hud.is_modal_open() {
                            self.set_cursor_capture(false);
                            self.clear_movement_inputs();
                        } else {
                            self.set_cursor_capture(true);
                        }
                        return;
                    }
                    KeyCode::F2 if pressed && !event.repeat => {
                        self.pending_screenshot = true;
                        return;
                    }
                    KeyCode::F3 if pressed && !event.repeat => {
                        self.settings.gameplay.show_debug_hud =
                            !self.settings.gameplay.show_debug_hud;
                        self.save_settings_quietly();
                        return;
                    }
                    KeyCode::F5 if pressed && !event.repeat => {
                        self.reload_shaders_hot();
                        return;
                    }
                    KeyCode::Tab
                        if pressed && !event.repeat && !self.egui_ctx.wants_keyboard_input() =>
                    {
                        if self.hud.inventory_open {
                            self.hud.inventory_open = false;
                            self.set_cursor_capture(true);
                            return;
                        }
                        if self.camera.mode == CameraMode::FirstPerson {
                            self.hud.toggle_inventory();
                            if self.hud.is_modal_open() {
                                self.set_cursor_capture(false);
                                self.clear_movement_inputs();
                            } else {
                                self.set_cursor_capture(true);
                            }
                        }
                        return;
                    }
                    _ => {}
                }

                if code == KeyCode::KeyE && pressed && !event.repeat {
                    if self.hud.inventory_open && !self.egui_ctx.wants_keyboard_input() {
                        self.hud.inventory_open = false;
                        self.set_cursor_capture(true);
                        return;
                    }
                    if !self.hud.is_modal_open() && self.camera.mode == CameraMode::FirstPerson {
                        self.hud.toggle_inventory();
                        self.set_cursor_capture(false);
                        self.clear_movement_inputs();
                        return;
                    }
                }

                if self.hud.is_modal_open() {
                    return;
                }

                match code {
                    KeyCode::KeyW => {
                        self.movement_keys.on_key_w(pressed, event.repeat, Instant::now());
                        self.player_input.forward = pressed;
                        self.iso_input.forward = pressed;
                        self.movement_keys
                            .apply_to_inputs(&mut self.player_input, &mut self.iso_input);
                    }
                    KeyCode::KeyS => {
                        self.player_input.backward = pressed;
                        self.iso_input.backward = pressed;
                    }
                    KeyCode::KeyA => {
                        self.player_input.left = pressed;
                        self.iso_input.left = pressed;
                    }
                    KeyCode::KeyD => {
                        self.player_input.right = pressed;
                        self.iso_input.right = pressed;
                    }
                    KeyCode::Space => {
                        if pressed && !event.repeat {
                            self.player_input.jump_pressed = true;
                        }
                        self.player_input.jump = pressed;
                        self.iso_input.up = pressed;
                    }
                    KeyCode::ShiftLeft => {
                        self.movement_keys.shift_left = pressed;
                        self.movement_keys
                            .apply_to_inputs(&mut self.player_input, &mut self.iso_input);
                    }
                    KeyCode::ShiftRight => {
                        self.movement_keys.shift_right = pressed;
                        self.movement_keys
                            .apply_to_inputs(&mut self.player_input, &mut self.iso_input);
                    }
                    KeyCode::ControlLeft => {
                        self.movement_keys.ctrl_left = pressed;
                        self.movement_keys
                            .apply_to_inputs(&mut self.player_input, &mut self.iso_input);
                    }
                    KeyCode::ControlRight => {
                        self.movement_keys.ctrl_right = pressed;
                        self.movement_keys
                            .apply_to_inputs(&mut self.player_input, &mut self.iso_input);
                    }
                    KeyCode::KeyC => {
                        self.movement_keys.crouch_c = pressed;
                        self.movement_keys
                            .apply_to_inputs(&mut self.player_input, &mut self.iso_input);
                    }
                    KeyCode::KeyQ => {
                        self.iso_input.orbit_left = pressed;
                    }
                    KeyCode::KeyE => {
                        self.iso_input.orbit_right = pressed;
                    }
                    KeyCode::KeyF => {
                        if pressed && !event.repeat && self.camera.mode == CameraMode::FirstPerson {
                            self.handle_grapple_toggle();
                        }
                        self.player_input.grapple_reel = pressed && self.player.grapple.active;
                    }
                    KeyCode::KeyV if pressed && !event.repeat => {
                        let mode = self.player.toggle_mode();
                        tracing::info!("Modo de movimiento cambiado a {:?}", mode);
                    }
                    KeyCode::KeyI if pressed && !event.repeat => {
                        self.camera.toggle_mode();
                        self.hud.camera_mode = self.camera.mode;
                        if self.camera.mode == CameraMode::FirstPerson {
                            self.sync_camera_from_player();
                        } else {
                            self.camera.roll_rad = 0.0;
                            self.hud.inventory_open = false;
                            self.block_breaker.reset();
                            self.mine_hit_sfx_timer = 0.0;
                        }
                        tracing::info!("Modo de cámara cambiado a {:?}", self.camera.mode);
                    }
                    KeyCode::KeyT => self.sun_forward = pressed,
                    KeyCode::KeyG => self.sun_backward = pressed,
                    KeyCode::KeyR if pressed && !event.repeat => {
                        let spawn = self.world.default_spawn_feet;
                        if (self.player.position - spawn).length() > 128.0
                            && let Some(renderer) = &mut self.renderer
                        {
                            let sync_r = self.world.streamer.config().sync_core_radius;
                            self.world.reload_around(spawn, sync_r, renderer);
                        }
                        let safe_spawn = self.world.find_safe_standing_pos(
                            spawn.x.round() as i64,
                            spawn.z.round() as i64,
                        );
                        self.feel.reset();
                        self.block_breaker.reset();
                        self.holding_left_mouse = false;
                        self.mine_hit_sfx_timer = 0.0;
                        self.player.teleport(safe_spawn);
                        self.player.yaw = self.world.default_spawn_yaw;
                        self.player.pitch = self.world.default_spawn_pitch;
                        self.sync_camera_from_player();
                        self.sync_audio_underwater(true);
                        if let Some(renderer) = &mut self.renderer {
                            renderer.set_break_progress(None);
                        }
                    }
                    KeyCode::Digit1 if pressed => {
                        self.hud.select_slot(0);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit2 if pressed => {
                        self.hud.select_slot(1);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit3 if pressed => {
                        self.hud.select_slot(2);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit4 if pressed => {
                        self.hud.select_slot(3);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit5 if pressed => {
                        self.hud.select_slot(4);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit6 if pressed => {
                        self.hud.select_slot(5);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit7 if pressed => {
                        self.hud.select_slot(6);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit8 if pressed => {
                        self.hud.select_slot(7);
                        self.block_breaker.reset();
                    }
                    KeyCode::Digit9 if pressed => {
                        self.hud.select_slot(8);
                        self.block_breaker.reset();
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let frame_begin = Instant::now();
                let dt = (frame_begin - self.last_frame)
                    .as_secs_f32()
                    .clamp(0.0001, 0.1);
                self.last_frame = frame_begin;

                // 0. Temporizadores HUD (banners dimensionales + toasts de recarga F5) y autoguardado `.voxr`
                self.hud.tick_timers(dt);
                self.lava_feedback_cooldown = (self.lava_feedback_cooldown - dt).max(0.0);
                if !self.cli.is_automated() && self.world.dirty_chunk_count() > 0 {
                    self.autosave_timer += dt;
                    if self.autosave_timer >= AUTOSAVE_INTERVAL_SECS {
                        self.autosave_timer = 0.0;
                        if let Err(err) = self.world.flush_dirty_chunks() {
                            tracing::warn!("{err}");
                        }
                    }
                }

                // 1. Ciclo solar (manual T/G o ciclo automático suave)
                if self.sun_forward {
                    self.settings.graphics.time_of_day =
                        (self.settings.graphics.time_of_day + 2.2 * dt).rem_euclid(24.0);
                } else if self.sun_backward {
                    self.settings.graphics.time_of_day =
                        (self.settings.graphics.time_of_day - 2.2 * dt).rem_euclid(24.0);
                } else if self.settings.graphics.auto_day_cycle
                    && !self.hud.is_modal_open()
                    && self.benchmark.is_none()
                {
                    self.settings.graphics.time_of_day =
                        (self.settings.graphics.time_of_day + DAY_CYCLE_HOURS_PER_SEC * dt)
                            .rem_euclid(24.0);
                }

                // 2. Simulación física fija a 60 Hz + Game Feel + Pasos + Rescate Vacío + Magma + PortalTracker
                let sim_start = Instant::now();
                let mut pending_portal_dim: Option<DimensionId> = None;
                let mut void_rescued = false;
                let mut touched_lava = false;
                if let Some(bench) = &mut self.benchmark {
                    bench.step_flight(dt, &mut self.camera, &self.world);
                    self.camera.roll_rad = 0.0;
                    self.player.position = self.camera.position - Vec3::new(0.0, 1.6, 0.0);
                    self.player.yaw = self.camera.yaw;
                    self.player.pitch = self.camera.pitch;
                    self.player.speed_mps = self.camera.speed_mps;
                } else if !self.hud.is_modal_open() {
                    match self.camera.mode {
                        CameraMode::FirstPerson => {
                            let grapple_was_active = self.player.grapple.active;
                            let mut max_landed_speed = 0.0_f32;
                            let mut landed_surface = self.player.ground_voxel;
                            let mut footstep_surface: Option<VoxelId> = None;
                            let mut any_jumped = false;
                            let mut any_mantled = false;
                            let mut entered_water_speed: Option<f32> = None;
                            let mut exited_water_speed: Option<f32> = None;
                            self.sim_accumulator = (self.sim_accumulator + dt).min(0.15);
                            while self.sim_accumulator >= FIXED_SIM_DT {
                                self.player.update(
                                    &self.player_input,
                                    FIXED_SIM_DT,
                                    &self.world,
                                );
                                if self.player.void_rescue_triggered {
                                    void_rescued = true;
                                    self.player_input.jump_pressed = false;
                                    break;
                                }
                                if self.player.just_touched_lava {
                                    touched_lava = true;
                                }
                                if self.player.just_landed_speed > max_landed_speed {
                                    max_landed_speed = self.player.just_landed_speed;
                                    landed_surface = self.player.ground_voxel;
                                }
                                if self.player.footstep_triggered {
                                    footstep_surface = Some(self.player.ground_voxel);
                                }
                                if self.player.just_jumped {
                                    any_jumped = true;
                                }
                                if self.player.just_mantled {
                                    any_mantled = true;
                                }
                                if self.player.just_entered_water {
                                    let speed = self.player.water_impact_speed;
                                    entered_water_speed = Some(
                                        entered_water_speed.map_or(speed, |prev| prev.max(speed)),
                                    );
                                }
                                if self.player.just_exited_water {
                                    let speed = self.player.water_impact_speed;
                                    exited_water_speed = Some(
                                        exited_water_speed.map_or(speed, |prev| prev.max(speed)),
                                    );
                                }
                                if pending_portal_dim.is_none() {
                                    pending_portal_dim = self.portal_tracker.update(
                                        FIXED_SIM_DT,
                                        self.player.position,
                                        self.world.active_dimension,
                                        &self.world,
                                    );
                                }
                                self.player_input.jump_pressed = false;
                                self.sim_accumulator -= FIXED_SIM_DT;
                            }
                            if !void_rescued {
                                if !self.cli.is_automated() {
                                    if grapple_was_active && !self.player.grapple.active {
                                        self.audio.play_grapple_detach();
                                    }
                                    if let Some(ground_voxel) = footstep_surface {
                                        self.audio.play_footstep(ground_voxel.surface_sound());
                                    }
                                    if any_jumped {
                                        self.audio.play_jump();
                                    }
                                    if any_mantled {
                                        self.audio.play_mantle();
                                    }
                                    if max_landed_speed > 2.4 {
                                        self.audio.play_land(
                                            landed_surface.surface_sound(),
                                            max_landed_speed,
                                        );
                                    }
                                    if let Some(speed) = entered_water_speed {
                                        self.audio.play_water_splash(true, speed);
                                    }
                                    if let Some(speed) = exited_water_speed {
                                        self.audio.play_water_splash(false, speed);
                                    }
                                }
                                let horiz_speed =
                                    self.player.velocity.x.hypot(self.player.velocity.z);
                                let walk_mode = matches!(self.player.mode, MovementMode::Walk);
                                self.feel.update_v5(
                                    dt,
                                    horiz_speed,
                                    self.player.lateral_speed_signed,
                                    self.player.on_ground,
                                    walk_mode,
                                    self.player_input.sprint,
                                    self.player_input.crouch,
                                    self.player.grapple.active,
                                    max_landed_speed,
                                    any_jumped,
                                    any_mantled,
                                );
                                self.sync_camera_from_player();
                                self.sync_audio_underwater(false);
                            }
                        }
                        CameraMode::Isometric => {
                            self.camera.roll_rad = 0.0;
                            self.camera.update(&self.iso_input, dt);
                        }
                    }
                }
                self.cpu_sim_physics_us = sim_start.elapsed().as_micros() as u32;

                if void_rescued {
                    self.rescue_from_void();
                    pending_portal_dim = None;
                } else if touched_lava {
                    self.particles.spawn_block_break_burst(
                        self.player.position + Vec3::new(0.0, 0.35, 0.0),
                        [1.0, 0.38, 0.08],
                        14,
                    );
                    if self.lava_feedback_cooldown <= 0.0 {
                        self.lava_feedback_cooldown = 1.6;
                        self.audio
                            .play_block_break(VoxelId::LAVA_MAGMA.surface_sound());
                        self.hud
                            .push_toast("¡Magma ardiente! Impulsado a salvo", true, 2.2);
                    }
                }

                if let Some(target_dim) = pending_portal_dim {
                    self.switch_dimension(target_dim);
                }
                self.hud.portal_charge = self.portal_tracker.dwell_progress();

                // 3. Streaming asíncrono infinito + LOD + GPU Brickmap
                let focus_pos = self.camera.position;
                let cam_fwd = self.camera.forward_fps();
                if let Some(renderer) = &mut self.renderer {
                    let stream_timings = self.world.tick_streaming(
                        focus_pos,
                        cam_fwd,
                        renderer,
                        DEFAULT_UPLOAD_BUDGET_PER_FRAME,
                    );
                    self.cpu_chunk_stream_us = stream_timings.chunk_stream_us;
                    self.cpu_brickmap_us = stream_timings.brickmap_us;
                }

                // 4. Raycast de voxel apuntado (incluyendo flora y núcleos de portal) + Minado progresivo + Viewmodel
                self.current_hit = if self.camera.mode == CameraMode::FirstPerson
                    && !self.hud.is_modal_open()
                    && self.benchmark.is_none()
                {
                    raycast_targetable_voxels(
                        self.player.eye_position(),
                        self.player.forward(),
                        RAYCAST_REACH,
                        &self.world,
                    )
                } else {
                    None
                };

                let holding_mine = self.holding_left_mouse
                    && self.cursor_captured
                    && !self.hud.is_modal_open()
                    && self.camera.mode == CameraMode::FirstPerson
                    && self.benchmark.is_none();
                let targeted = self.current_hit.map(|h| (h.voxel_pos, h.voxel_id));
                if holding_mine
                    && targeted.is_some_and(|(p, v)| {
                        !BlockBreaker::is_unbreakable(p, v, self.world.active_dimension)
                    })
                    && !self.feel.is_swinging()
                {
                    self.feel.trigger_swing();
                }
                if let Some((broken_pos, broken_voxel)) = self.block_breaker.update_in_dimension(
                    dt,
                    holding_mine,
                    targeted,
                    self.world.active_dimension,
                    false,
                ) && self.apply_block_break(broken_pos, broken_voxel)
                {
                    self.current_hit = None;
                }

                self.sync_debug_lines_to_renderer();
                let active_break = self.block_breaker.active_progress();
                if !self.cli.is_automated()
                    && holding_mine
                    && let Some((_, prog)) = active_break
                    && prog > 0.0
                    && let Some((_, voxel)) = targeted
                {
                    self.mine_hit_sfx_timer -= dt;
                    if self.mine_hit_sfx_timer <= 0.0 {
                        self.audio.play_mine_hit(voxel.surface_sound(), prog);
                        self.mine_hit_sfx_timer = MINE_HIT_SFX_INTERVAL_SECS;
                    }
                } else {
                    self.mine_hit_sfx_timer = 0.0;
                }
                let break_state =
                    active_break.map(|(wp, prog)| ([wp.x as i32, wp.y as i32, wp.z as i32], prog));
                let viewmodel = if self.camera.mode == CameraMode::FirstPerson
                    && !self.hud.is_modal_open()
                    && self.benchmark.is_none()
                {
                    let held = self.hud.selected_voxel();
                    Some(ViewmodelState {
                        voxel: held,
                        swing: self.feel.swing_progress,
                        bob_offset: self.feel.viewmodel_bob,
                        visible: !held.is_air(),
                    })
                } else {
                    None
                };

                let (uw_kind, uw_depth) = self.current_camera_underwater_state();
                let gpu_profiling_active =
                    self.settings.gameplay.show_debug_hud && self.benchmark.is_none();
                if let Some(renderer) = &mut self.renderer {
                    renderer.set_gpu_profiling_enabled(gpu_profiling_active);
                    renderer.set_underwater_state(uw_kind, uw_depth);
                    renderer.set_break_progress(break_state);
                    renderer.set_viewmodel(viewmodel);
                }

                // 5. Bioma actual + Clima dinámico + Fauna articulada (MobWorld) + Partículas + Audio
                let biome_cell = (
                    (focus_pos.x.floor() as i64) >> 2,
                    (focus_pos.z.floor() as i64) >> 2,
                );
                if self.cached_biome_cell != Some(biome_cell) {
                    self.cached_biome = self.world.biome_at(focus_pos);
                    self.cached_biome_cell = Some(biome_cell);
                }
                let current_biome = self.cached_biome;

                let is_low_preset = self.settings.graphics.preset == GraphicsPreset::Low;
                let in_benchmark = self.benchmark.is_some();
                let sim_dt = if self.hud.is_modal_open() { 0.0 } else { dt };
                let (weather_auto, weather_override) = self.effective_weather_policy();
                let weather_tick = self.weather.update(
                    sim_dt,
                    self.world.active_dimension,
                    current_biome,
                    weather_auto,
                    weather_override,
                );
                if weather_tick.lightning_just_struck {
                    self.audio.play_thunder(weather_tick.thunder_distance);
                }
                self.hud.active_weather = weather_tick.state;
                self.hud.active_dimension = self.world.active_dimension;

                let mobs_start = Instant::now();
                let should_update_mobs = sim_dt > 0.0
                    && (!in_benchmark || !is_low_preset || self.total_frames.is_multiple_of(4));
                let should_update_particles = sim_dt > 0.0
                    && !(in_benchmark
                        && is_low_preset
                        && weather_tick.state.kind == WeatherKind::Clear);
                if should_update_mobs {
                    let mob_dt = if in_benchmark && is_low_preset {
                        (sim_dt * 4.0).min(0.1)
                    } else {
                        sim_dt
                    };
                    self.mobs.update(
                        mob_dt,
                        self.player.position,
                        self.world.active_dimension,
                        current_biome,
                        &self.world,
                    );
                    self.mobs
                        .collect_render_instances(&mut self.mob_instances_buf);
                }
                if should_update_particles {
                    self.particles.update_with_world(
                        sim_dt,
                        self.camera.position,
                        weather_tick.state,
                        self.world.active_dimension,
                        Some(&self.world),
                    );
                } else if in_benchmark && is_low_preset && self.particles.active_count() > 0 {
                    self.particles.clear();
                }
                self.cpu_mobs_ai_us = mobs_start.elapsed().as_micros() as u32;
                self.hud.active_mobs = self.mobs.active_count();

                if let Some(renderer) = &mut self.renderer {
                    renderer.set_weather(weather_tick.state);
                    if should_update_mobs || self.total_frames == 0 {
                        renderer.set_mob_instances(&self.mob_instances_buf);
                    }
                    if should_update_particles || self.total_frames == 0 {
                        renderer.set_particles(self.particles.instances());
                    }
                }

                // Oclusión acústica de cuevas + sincronización de entorno de audio
                // Omitida por completo cuando el audio está inactivo y F3 cerrado (0 coste en --benchmark y headless).
                let need_acoustics =
                    self.audio.is_active() || self.settings.gameplay.show_debug_hud;
                if need_acoustics {
                    let acoustic_interval = if is_low_preset || in_benchmark {
                        0.50
                    } else {
                        0.25
                    };
                    self.acoustics_timer += dt;
                    if self.acoustics_timer >= acoustic_interval {
                        self.acoustics_timer = 0.0;
                        let acoustic =
                            measure_cave_enclosure(self.player.eye_position(), &self.world);
                        self.cave_enclosure = acoustic.cave_enclosure;
                        self.last_acoustic_env = acoustic;
                        self.audio.set_environment(
                            self.world.active_dimension,
                            weather_tick.state,
                            acoustic,
                            self.settings.graphics.time_of_day,
                        );
                    }
                }

                // 6. Construir overlay egui (HUD, Hotbar, Inventario, Menú ESC Settings, F3 Profiler)
                let sun_dir = sun_direction_from_time_of_day(self.settings.graphics.time_of_day);
                let time_sec = self.start_time.elapsed().as_secs_f32();
                let fog_range = self.world.fog_range();

                let mut stage_timings = self.last_render_stats.timings;
                stage_timings.sim_physics_us = self.cpu_sim_physics_us;
                stage_timings.mobs_ai_us = self.cpu_mobs_ai_us;
                stage_timings.chunk_stream_us = self.cpu_chunk_stream_us;
                stage_timings.brickmap_us = self.cpu_brickmap_us;
                self.hud.stage_timings = stage_timings;

                let mut ui_actions = Vec::new();
                let (loaded_chunks, surf_w, surf_h) = self
                    .renderer
                    .as_ref()
                    .map(|r| {
                        let (w, h) = r.surface_size();
                        (r.stats_summary().0 as u32, w, h)
                    })
                    .unwrap_or((0, 1440, 860));

                let skip_benchmark_egui = in_benchmark
                    && !self.hud.is_modal_open()
                    && !self.settings.gameplay.show_debug_hud;

                let egui_output = if skip_benchmark_egui {
                    None
                } else if let (Some(win), Some(egui_state)) = (&self.window, &mut self.egui_state) {
                    self.telemetry.fps = self.current_fps;
                    self.telemetry.frame_time_ms = self.last_frame_ms;
                    if self.settings.gameplay.show_debug_hud {
                        self.telemetry.frame_history.clear();
                        self.telemetry
                            .frame_history
                            .extend(self.frame_history.iter().copied());
                    }
                    self.telemetry.loaded_chunks =
                        self.last_render_stats.loaded_chunks.max(loaded_chunks);
                    self.telemetry.visible_chunks = self.last_render_stats.visible_chunks;
                    self.telemetry.drawn_quads = self.last_render_stats.drawn_quads;
                    self.telemetry.probes_updated = self.last_render_stats.probes_updated_this_frame;
                    self.telemetry.player_pos = self.player.position.to_array();
                    self.telemetry.speed_mps = self.camera.speed_mps;
                    self.telemetry.current_biome = current_biome;
                    self.telemetry.target_voxel = self.current_hit.map(|h| h.voxel_id);
                    self.telemetry.walk_mode = matches!(self.player.mode, MovementMode::Walk);
                    self.telemetry.grapple_active = self.player.grapple.active;
                    self.telemetry.cave_enclosure = self.cave_enclosure;
                    self.telemetry.world_seed = self.world.seed;

                    let raw_input = egui_state.take_egui_input(win);
                    let full = self.egui_ctx.run(raw_input, |ctx| {
                        ui_actions =
                            draw_game_ui(ctx, &mut self.hud, &mut self.settings, &self.telemetry);
                    });
                    egui_state.handle_platform_output(win, full.platform_output);
                    let paint_jobs = self
                        .egui_ctx
                        .tessellate(full.shapes, full.pixels_per_point);
                    Some((paint_jobs, full.textures_delta, full.pixels_per_point))
                } else {
                    None
                };

                // 7. Captura F2 / botón de captura (con toast de estado y sufijo monotónico)
                if self.pending_screenshot {
                    self.pending_screenshot = false;
                    let shot_path = self.next_screenshot_path();
                    let capture_res = if let Some(renderer) = &mut self.renderer {
                        Some(renderer.capture_frame_png(
                            &shot_path,
                            &self.camera,
                            sun_dir,
                            time_sec,
                            fog_range,
                            None,
                        ))
                    } else {
                        None
                    };
                    if let Some(res) = capture_res {
                        match res {
                            Ok(_) => {
                                let name = shot_path
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("captura.png");
                                tracing::info!("Captura guardada en {}", shot_path.display());
                                self.hud.push_toast(
                                    format!("Captura guardada: {name}"),
                                    false,
                                    3.0,
                                );
                            }
                            Err(err) => {
                                tracing::error!("Error al guardar captura: {err}");
                                self.hud.push_toast(
                                    format!("Error al guardar captura: {err}"),
                                    true,
                                    4.5,
                                );
                            }
                        }
                    }
                }

                // 8. Renderizado completo del frame al swapchain
                let mut render_stats_opt = None;
                if let Some(renderer) = &mut self.renderer {
                    let payload = egui_output.as_ref().map(|(jobs, delta, ppp)| EguiRenderPayload {
                        paint_jobs: jobs,
                        textures_delta: delta,
                        screen_descriptor: ScreenDescriptor {
                            size_in_pixels: [surf_w, surf_h],
                            pixels_per_point: *ppp,
                        },
                    });

                    match renderer.render_frame(&self.camera, sun_dir, time_sec, fog_range, payload)
                    {
                        Ok(stats) => {
                            render_stats_opt = Some(stats);
                            self.last_render_stats = stats;
                            self.total_frames += 1;
                            self.fps_accum_frames += 1;
                            self.fps_accum_time += dt;
                            self.last_frame_ms = dt * 1000.0;
                            if self.frame_history.len() >= FRAME_HISTORY_CAPACITY {
                                self.frame_history.pop_front();
                            }
                            self.frame_history.push_back(self.last_frame_ms);

                            if self.fps_accum_time >= 0.35 {
                                self.current_fps =
                                    self.fps_accum_frames as f32 / self.fps_accum_time;
                                self.fps_accum_frames = 0;
                                self.fps_accum_time = 0.0;
                                if let Some(win) = &self.window {
                                    let mode_str = match (self.camera.mode, self.player.mode) {
                                        (CameraMode::Isometric, _) => "ISO",
                                        (CameraMode::FirstPerson, MovementMode::Walk) => "WALK",
                                        (CameraMode::FirstPerson, MovementMode::Fly) => "FLY",
                                    };
                                    let p = self.camera.position;
                                    let location_str = match self.world.active_dimension {
                                        DimensionId::Overworld => current_biome.display_name(),
                                        dim => dim.display_name(),
                                    };
                                    win.set_title(&format!(
                                        "Vox v4 | {:.0} FPS | {} ({}) | {} | {} | {} | Mobs {} | Chunks {}/{} | ({:.0}, {:.0}, {:.0})",
                                        self.current_fps,
                                        renderer.adapter_info.name,
                                        renderer.adapter_info.backend,
                                        mode_str,
                                        location_str,
                                        weather_tick.state.kind.display_name(),
                                        self.hud.active_mobs,
                                        stats.visible_chunks,
                                        stats.loaded_chunks,
                                        p.x,
                                        p.y,
                                        p.z
                                    ));
                                }
                            }
                        }
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            if let Some(win) = &self.window {
                                let sz = win.inner_size();
                                renderer.resize(sz.width, sz.height);
                            }
                        }
                        Err(wgpu::SurfaceError::OutOfMemory) => {
                            tracing::error!("Sin memoria VRAM; guardando mundo antes de cerrar cliente.");
                            self.save_world_quietly();
                            event_loop.exit();
                            return;
                        }
                        Err(e) => {
                            tracing::warn!("Error transitorio de superficie: {e:?}");
                        }
                    }
                }

                // 9. Ejecutar acciones emitidas por el HUD / Menú ESC Settings
                if !ui_actions.is_empty() {
                    self.handle_ui_actions(ui_actions, event_loop);
                }

                // 10. Salida automatizada para --smoke-test / --frames / --benchmark
                if let Some(stats) = render_stats_opt {
                    if let Some(max_frames) = self.cli.smoke_frames
                        && self.total_frames >= max_frames
                    {
                        let render_s = self.render_start.elapsed().as_secs_f32().max(0.0001);
                        if let Some(renderer) = &self.renderer {
                            tracing::info!(
                                "[SMOKE TEST OK] {} frames renderizados en {} ({}) | Dim: {} | Boot: {:.1} ms | Chunks: {}/{} | Quads: {} | Mobs: {} | Rendimiento real: {:.1} FPS ({:.2} ms/frame)",
                                self.total_frames,
                                renderer.adapter_info.name,
                                renderer.adapter_info.backend,
                                self.world.active_dimension.display_name(),
                                self.boot_ms,
                                stats.visible_chunks,
                                stats.loaded_chunks,
                                stats.drawn_quads,
                                self.hud.active_mobs,
                                self.total_frames as f32 / render_s,
                                (render_s * 1000.0) / self.total_frames as f32
                            );
                        }
                        event_loop.exit();
                        return;
                    }

                    if let Some(bench) = &mut self.benchmark
                        && self.total_frames > 1
                        && bench.record_frame(self.last_frame_ms)
                    {
                        if let Some(renderer) = &self.renderer {
                            bench.log_report(renderer, stats);
                        }
                        event_loop.exit();
                        return;
                    }
                }

                // 11. Límite opcional de FPS (cuando VSync está desactivado y no estamos en QA/bench)
                if !self.cli.is_automated()
                    && !self.settings.graphics.vsync
                    && self.settings.graphics.fps_limit > 0
                {
                    let target =
                        Duration::from_secs_f64(1.0 / self.settings.graphics.fps_limit as f64);
                    let elapsed = frame_begin.elapsed();
                    if let Some(rem) = target.checked_sub(elapsed)
                        && rem > Duration::from_micros(500)
                    {
                        std::thread::sleep(rem - Duration::from_micros(300));
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = &self.window {
            win.request_redraw();
        }
    }
}

#[inline]
const fn particle_quality_for_preset(preset: GraphicsPreset) -> f32 {
    match preset {
        GraphicsPreset::Low => 0.35,
        GraphicsPreset::Medium => 0.70,
        GraphicsPreset::High | GraphicsPreset::Ultra | GraphicsPreset::Extreme => 1.0,
    }
}

fn main() {
    let process_start = Instant::now();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("info".parse().unwrap())
                .add_directive("naga=warn".parse().unwrap())
                .add_directive("wgpu_core=error".parse().unwrap())
                .add_directive("wgpu_hal=error".parse().unwrap()),
        )
        .init();

    let cli = CliArgs::from_env();
    let paths = PortablePaths::from_root(".vox-data");
    if let Err(err) = paths.ensure_dirs() {
        tracing::error!("No se pudieron crear directorios portables: {err}");
        return;
    }

    let settings_path = GameSettings::default_settings_path(&paths);
    let settings_existed = settings_path.is_file();
    let first_boot_auto_preset = !settings_existed && cli.profile_override.is_none();
    let mut settings = GameSettings::load_or_default(&settings_path);

    if let Some(preset) = cli.profile_override {
        let prev_time = settings.graphics.time_of_day;
        let prev_auto = settings.graphics.auto_day_cycle;
        let prev_fov = settings.graphics.fov_deg;
        let prev_weather_auto = settings.graphics.weather_auto;
        let prev_weather_override = settings.graphics.weather_override;
        settings.graphics = GraphicsSettings::from_preset(preset);
        settings.graphics.time_of_day = prev_time;
        settings.graphics.auto_day_cycle = prev_auto;
        settings.graphics.fov_deg = prev_fov;
        settings.graphics.weather_auto = prev_weather_auto;
        settings.graphics.weather_override = prev_weather_override;
    }
    if let Some(radius) = cli.radius_override {
        settings.graphics.render_distance_chunks = radius.clamp(4, 14);
    }
    settings = settings.sanitized();

    let engine_cfg = EngineConfig::default();
    let audio_cfg = AudioConfig::default();

    // Arrancar motor de audio procedural (silencioso en modos QA/benchmark automatizados)
    let audio = AudioEngine::start_with_config(cli.is_automated(), audio_cfg.clone());
    audio.set_settings(settings.audio.clone());

    let pre_storage = vox_storage::WorldStorage::open(&paths.saves, &cli.world_name).ok();
    let saved_meta = pre_storage
        .as_ref()
        .and_then(|s| s.load_metadata().ok())
        .map(vox_storage::WorldMetadata::sanitized);

    let seed = cli
        .seed_override
        .or_else(|| saved_meta.as_ref().map(|m| m.seed))
        .unwrap_or(2026);
    let seed_matches_saved = saved_meta
        .as_ref()
        .is_none_or(|m| cli.seed_override.is_none() || cli.seed_override == Some(m.seed));

    let saved_dim = if !cli.is_automated() && seed_matches_saved {
        saved_meta.as_ref().map(|m| m.active_dimension)
    } else {
        None
    };
    let start_dimension = cli.resolved_dimension(saved_dim);

    // Handshake local cliente-servidor integrado v4
    let (client, server) = create_local_transport();
    let _ = client.tx.send(ClientMessage::Handshake {
        protocol_version: 4,
        player_name: "Explorer".to_string(),
    });
    if let Ok(ClientMessage::Handshake { player_name, .. }) = server.rx.recv() {
        let _ = server.tx.send(ServerMessage::Welcome {
            tick_rate_hz: engine_cfg.tick_rate_hz,
            world_seed: seed,
        });
        tracing::info!(
            "Vox Client v4 | Jugador: '{}' | Mundo: '{}' | Seed: {} | Dimensión: {} | Tick: {} Hz | Eco cuevas: {}",
            player_name,
            cli.world_name,
            seed,
            start_dimension.display_name(),
            engine_cfg.tick_rate_hz,
            audio_cfg.enable_voxel_reverb
        );
    }

    if let Ok(pack) =
        vox_scripting::load_pack_from_file_safe(Path::new("assets"), Path::new("materials/core.ron"))
    {
        tracing::info!(
            "Pack '{}' v{} cargado de forma segura ({} definiciones)",
            pack.id,
            pack.version,
            pack.materials.len()
        );
    }

    let resuming_same_saved_dim = !cli.is_automated()
        && cli.start_biome.is_none()
        && seed_matches_saved
        && saved_meta
            .as_ref()
            .is_some_and(|m| m.active_dimension == start_dimension);

    let min_safe_y_for_start = dimension_min_safe_y(start_dimension);
    let saved_pos_safe = saved_meta
        .as_ref()
        .is_some_and(|m| m.player_pos[1].is_finite() && m.player_pos[1] >= min_safe_y_for_start);

    let (initial_focus_xz, initial_focus_y) = if let Some(biome) = cli.start_biome {
        let [bx, bz] = locate_biome(seed, [0, 0], biome);
        ([bx as f32 + 0.5, bz as f32 + 0.5], None)
    } else if resuming_same_saved_dim
        && saved_pos_safe
        && let Some(meta) = &saved_meta
    {
        (
            [meta.player_pos[0], meta.player_pos[2]],
            Some(meta.player_pos[1]),
        )
    } else if start_dimension != DimensionId::Overworld {
        let dim_spawn = find_dimension_spawn(seed, start_dimension);
        ([dim_spawn.x, dim_spawn.z], Some(dim_spawn.y + 1.6))
    } else {
        (DEFAULT_SPAWN_XZ, None)
    };

    let use_saved_deltas = !cli.is_automated() && seed_matches_saved;
    let initial_brickmap_enabled = if first_boot_auto_preset {
        false
    } else {
        settings.graphics.rt_sun_shadows || settings.graphics.probe_gi_enabled
    };

    let world = WorldSession::open_and_boot_in_dimension(
        &paths.saves,
        &cli.world_name,
        seed,
        start_dimension,
        settings.graphics.render_distance_chunks,
        initial_focus_xz,
        initial_focus_y,
        use_saved_deltas,
        initial_brickmap_enabled,
    )
    .expect("inicializar WorldSession");

    let mut weather = WeatherController::with_seed(seed ^ 0x5745_4154);
    match cli.weather_override {
        Some(CliWeatherOverride::Forced(kind)) => weather.set_immediate(kind, start_dimension),
        Some(CliWeatherOverride::Auto) => {}
        None => {
            if !settings.graphics.weather_auto
                && let Some(kind) = settings.graphics.weather_override
            {
                weather.set_immediate(kind, start_dimension);
            } else if resuming_same_saved_dim && let Some(meta) = &saved_meta {
                weather.set_immediate(meta.weather_kind, start_dimension);
            }
        }
    }

    let default_mode = if settings.gameplay.start_in_walk_mode {
        MovementMode::Walk
    } else {
        MovementMode::Fly
    };

    let player = if let Some(biome) = cli.start_biome {
        let feet = world.find_safe_standing_pos(
            initial_focus_xz[0].round() as i64,
            initial_focus_xz[1].round() as i64,
        );
        tracing::info!(
            "Iniciando en bioma solicitado '{}' en ({:.1}, {:.1}, {:.1})",
            biome.display_name(),
            feet.x,
            feet.y,
            feet.z
        );
        PlayerController::new(feet)
            .with_dimension_bounds(start_dimension)
            .with_mode(default_mode)
            .with_look(-0.65, -0.14)
    } else if resuming_same_saved_dim && let Some(meta) = saved_meta {
        let meta = meta.sanitized();
        settings.graphics.time_of_day = if meta.time_of_day.is_finite() {
            meta.time_of_day.rem_euclid(24.0)
        } else {
            7.5
        };
        let saved_mode = if meta.walk_mode {
            MovementMode::Walk
        } else {
            MovementMode::Fly
        };
        let restored_pos = if meta.player_pos[1].is_finite()
            && meta.player_pos[1] >= min_safe_y_for_start
        {
            Vec3::from_array(meta.player_pos)
        } else {
            tracing::warn!(
                "Posición guardada fuera de límites en {} ({:?}); rescatando a spawn seguro",
                start_dimension.display_name(),
                meta.player_pos
            );
            world.find_safe_standing_pos(
                world.default_spawn_feet.x.round() as i64,
                world.default_spawn_feet.z.round() as i64,
            )
        };
        PlayerController::new(restored_pos)
            .with_dimension_bounds(start_dimension)
            .with_mode(saved_mode)
            .with_look(meta.player_yaw, meta.player_pitch)
    } else {
        let feet = world.find_safe_standing_pos(
            world.default_spawn_feet.x.round() as i64,
            world.default_spawn_feet.z.round() as i64,
        );
        PlayerController::new(feet)
            .with_dimension_bounds(start_dimension)
            .with_mode(default_mode)
            .with_look(world.default_spawn_yaw, world.default_spawn_pitch)
    };

    let event_loop = EventLoop::new().expect("crear EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = VoxApp::new(
        cli,
        paths,
        settings_path,
        settings,
        first_boot_auto_preset,
        world,
        player,
        weather,
        audio,
        process_start,
    );
    event_loop.run_app(&mut app).expect("ejecutar loop Vox");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movement_key_tracker_handles_shift_ctrl_c_and_double_tap_w_cleanly() {
        let mut tracker = MovementKeyTracker::default();
        let mut p = PlayerInput::default();
        let mut iso = CameraInput::default();
        let t0 = Instant::now();

        // 1. ShiftLeft / ShiftRight activate sprint in BOTH PlayerInput & CameraInput
        tracker.shift_left = true;
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(p.sprint && iso.sprint && !p.crouch && !iso.down);

        tracker.shift_right = true;
        tracker.shift_left = false;
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(p.sprint && iso.sprint, "releasing ShiftLeft while ShiftRight is held keeps sprint");

        tracker.shift_right = false;
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(!p.sprint && !iso.sprint);

        // 2. ControlLeft / ControlRight / KeyC activate crouch & iso_input.down
        tracker.ctrl_left = true;
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(p.crouch && iso.down && !p.sprint);
        tracker.ctrl_left = false;
        tracker.crouch_c = true;
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(p.crouch && iso.down);
        tracker.ctrl_right = true;
        tracker.crouch_c = false;
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(p.crouch && iso.down);
        tracker.ctrl_right = false;
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(!p.crouch && !iso.down);

        // 3. Double-tap W within 0.28s triggers sprint; OS key repeat keeps it; release W resets cleanly!
        tracker.on_key_w(true, false, t0);
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(!p.sprint);
        tracker.on_key_w(false, false, t0 + Duration::from_millis(70));
        tracker.on_key_w(true, false, t0 + Duration::from_millis(190));
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(p.sprint && iso.sprint, "double-tap W within 280ms must engage sprint");

        // Key repeat events while holding W keep sprint active
        tracker.on_key_w(true, true, t0 + Duration::from_millis(500));
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(p.sprint && iso.sprint);

        // Releasing W resets double-tap sprint cleanly
        tracker.on_key_w(false, false, t0 + Duration::from_millis(620));
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(!p.sprint && !iso.sprint, "releasing W must reset double-tap sprint");

        // Slow double-tap (> 280ms) must NOT trigger sprint
        tracker.on_key_w(true, false, t0 + Duration::from_millis(1000));
        tracker.on_key_w(false, false, t0 + Duration::from_millis(1120));
        tracker.on_key_w(true, false, t0 + Duration::from_millis(1350));
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(!p.sprint && !iso.sprint, "taps > 280ms apart must not sprint");

        // Clear resets all modifier & double-tap state
        tracker.shift_left = true;
        tracker.crouch_c = true;
        tracker.clear();
        tracker.apply_to_inputs(&mut p, &mut iso);
        assert!(!p.sprint && !p.crouch && !iso.sprint && !iso.down);
    }
}
