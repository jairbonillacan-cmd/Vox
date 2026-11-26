#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod cli;
mod qa_modes;
mod world_session;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use glam::Vec3;
use vox_audio::{AudioConfig, measure_cave_enclosure};
use vox_core::{EngineConfig, GameSettings, GraphicsPreset, GraphicsSettings, PortablePaths};
use vox_net::{ClientMessage, ServerMessage, create_local_transport};
use vox_physics::{MovementMode, PlayerController, PlayerInput, VoxelHit, raycast_voxels};
use vox_render::{
    CameraMode, RenderConfig, RenderStats,
    camera::{CameraInput, DualCamera, sun_direction_from_time_of_day},
    egui_wgpu::ScreenDescriptor,
    renderer::{EguiRenderPayload, LineVertex, VoxRenderer},
};
use vox_ui::{HudState, UiAction, UiTelemetry, apply_vox_theme, draw_game_ui};
use vox_voxel::VoxelId;
use vox_worldgen::locate_biome;
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalSize},
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use cli::CliArgs;
use qa_modes::{BenchmarkRunner, run_capture_shots_suite};
use world_session::{DEFAULT_SPAWN_XZ, DEFAULT_UPLOAD_BUDGET_PER_FRAME, WorldSession};

const FIXED_SIM_DT: f32 = 1.0 / 60.0;
const DAY_CYCLE_HOURS_PER_SEC: f32 = 0.035;
const RAYCAST_REACH: f32 = 8.0;
const FRAME_HISTORY_CAPACITY: usize = 120;

struct VoxApp {
    cli: CliArgs,
    paths: PortablePaths,
    settings_path: PathBuf,
    settings: GameSettings,
    first_boot_auto_preset: bool,
    world: WorldSession,
    player: PlayerController,
    camera: DualCamera,
    player_input: PlayerInput,
    iso_input: CameraInput,
    hud: HudState,

    window: Option<Arc<Window>>,
    renderer: Option<VoxRenderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    cursor_captured: bool,
    sun_forward: bool,
    sun_backward: bool,
    current_hit: Option<VoxelHit>,
    cached_biome_cell: Option<(i64, i64)>,
    cached_biome: vox_core::BiomeId,
    cave_enclosure: f32,
    acoustics_timer: f32,
    sim_accumulator: f32,
    pending_screenshot: bool,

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
        player: PlayerController,
        process_start: Instant,
    ) -> Self {
        let mut camera = DualCamera::new(player.eye_position());
        camera.yaw = player.yaw;
        camera.pitch = player.pitch;
        camera.set_fov_deg(settings.graphics.fov_deg);

        let now = Instant::now();
        Self {
            cli,
            paths,
            settings_path,
            settings,
            first_boot_auto_preset,
            world,
            player,
            camera,
            player_input: PlayerInput::default(),
            iso_input: CameraInput::default(),
            hud: HudState::default(),
            window: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            cursor_captured: false,
            sun_forward: false,
            sun_backward: false,
            current_hit: None,
            cached_biome_cell: None,
            cached_biome: vox_core::BiomeId::BirchWhisperForest,
            cave_enclosure: 0.0,
            acoustics_timer: 0.0,
            sim_accumulator: 0.0,
            pending_screenshot: false,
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
        self.sun_forward = false;
        self.sun_backward = false;
    }

    fn sync_camera_from_player(&mut self) {
        self.camera.position = self.player.eye_position();
        self.camera.yaw = self.player.yaw;
        self.camera.pitch = self.player.pitch;
        self.camera.velocity = self.player.velocity;
        self.camera.speed_mps = self.player.speed_mps;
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

    fn save_world_quietly(&self) {
        if let Err(err) = self
            .world
            .save_metadata(&self.player, self.settings.graphics.time_of_day)
        {
            tracing::warn!("{err}");
        }
    }

    fn apply_live_settings(&mut self) {
        self.settings = self.settings.clone().sanitized();
        self.save_settings_quietly();
        self.camera.set_fov_deg(self.settings.graphics.fov_deg);
        self.world
            .set_render_distance(self.settings.graphics.render_distance_chunks);
        let needs_brickmap =
            self.settings.graphics.rt_sun_shadows || self.settings.graphics.probe_gi_enabled;
        self.world
            .set_brickmap_enabled(needs_brickmap, self.camera.position);
        if let Some(renderer) = &mut self.renderer {
            renderer.apply_settings(&self.settings.graphics);
        }
    }

    fn next_screenshot_path(&self) -> PathBuf {
        let dir = self.paths.root.join("screenshots");
        let _ = std::fs::create_dir_all(&dir);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        dir.join(format!("vox_{stamp}.png"))
    }

    fn build_debug_lines(&self) -> Vec<LineVertex> {
        let mut lines = Vec::new();
        if self.camera.mode == CameraMode::FirstPerson
            && !self.hud.is_modal_open()
            && let Some(hit) = self.current_hit
        {
            let p = hit.voxel_pos.as_vec3();
            let eps = Vec3::splat(0.005);
            lines.extend(LineVertex::block_outline(
                p - eps,
                p + Vec3::ONE + eps,
                [0.95, 0.99, 1.0, 0.92],
            ));
        }

        if let Some((hand, anchor)) = self.player.grapple_rope_endpoints() {
            let rope_color = [0.98, 0.78, 0.30, 1.0];
            lines.extend_from_slice(&LineVertex::segment(hand, anchor, rope_color));
            let offset = Vec3::new(0.015, 0.015, 0.0);
            lines.extend_from_slice(&LineVertex::segment(
                hand + offset,
                anchor + offset,
                [0.95, 0.62, 0.18, 0.85],
            ));
        }
        lines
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
                UiAction::TeleportToBiome(biome) => {
                    self.hud.close_pause();
                    self.hud.inventory_open = false;
                    self.clear_movement_inputs();
                    if let Some(renderer) = &mut self.renderer {
                        let safe_feet = self.world.teleport_to_biome(
                            biome,
                            self.player.position,
                            renderer,
                        );
                        self.player.teleport(safe_feet);
                        self.sync_camera_from_player();
                        self.cached_biome_cell = None;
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
                    if let Some(renderer) = &mut self.renderer {
                        let (feet, yaw, pitch) = self.world.regenerate_seed(new_seed, renderer);
                        self.player.teleport(feet);
                        self.player.yaw = yaw;
                        self.player.pitch = pitch;
                        self.sync_camera_from_player();
                        self.cached_biome_cell = None;
                        self.hud.pending_seed_text = new_seed.to_string();
                        self.save_world_quietly();
                        tracing::info!("Mundo regenerado con nueva semilla: {new_seed}");
                    }
                    self.set_cursor_capture(true);
                }
                UiAction::SaveWorld => {
                    self.save_settings_quietly();
                    self.save_world_quietly();
                    tracing::info!(
                        "Mundo '{}' guardado ({} chunks modificados)",
                        self.world.world_name,
                        self.world.storage.count_saved_chunks()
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

impl ApplicationHandler for VoxApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let mut attrs = Window::default_attributes()
            .with_title("Vox Engine v3 — Vulkan RTGI")
            .with_visible(true);
        if self.cli.capture_shots_dir.is_some() {
            // Resolución física exacta 1440×860 para capturas PNG reproducibles independiente del DPI
            attrs = attrs
                .with_inner_size(PhysicalSize::new(1440u32, 860u32))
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
        self.world.upload_initial_to_renderer(&mut renderer, focus);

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
            "Vox Engine v3 listo en {:.1} ms | Mundo: '{}' (seed {}) | GPU: {} ({}) | MSAA {}x | RT Shadows: {} | Probe RTGI: {} | Horizonte: {} chunks",
            self.boot_ms,
            self.world.world_name,
            self.world.seed,
            renderer.adapter_info.name,
            renderer.adapter_info.backend,
            renderer.active_msaa_samples(),
            self.settings.graphics.rt_sun_shadows,
            self.settings.graphics.probe_gi_enabled,
            self.world.total_stream_radius()
        );
        tracing::info!(
            "Controles: Click=Capturar/Minar | Click Der=Colocar | WASD+Space/Shift (+Ctrl sprint) | F=Gancho | V=Walk/Fly | I=Isométrico | E/Tab=Inventario | 1-9/Scroll=Hotbar | F2=Captura | F3=Debug | ESC=Pausa"
        );

        // Modo automatizado --capture-shots <dir>: capturar las 10 escenas QA y salir limpiamente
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
                    self.player.add_look_delta(dx as f32, dy as f32, sens, invert_y);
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
        // Cuando el ratón está capturado en modo juego (sin modales abiertos), no enviar eventos
        // de puntero a egui para evitar que la hotbar intercepte clicks de minar/colocar o scroll.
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
                if state == ElementState::Pressed && !self.hud.is_modal_open() && !egui_consumed {
                    match button {
                        MouseButton::Left => {
                            if !self.cursor_captured {
                                self.set_cursor_capture(true);
                            } else if self.camera.mode == CameraMode::FirstPerson
                                && let Some(hit) = self.current_hit
                                && let Some(renderer) = &mut self.renderer
                            {
                                self.world.edit_voxel(hit.voxel_pos, VoxelId::AIR, renderer);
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
                                        || self.player.can_place_block(hit.adjacent_pos))
                                    && let Some(renderer) = &mut self.renderer
                                {
                                    self.world.edit_voxel(hit.adjacent_pos, selected, renderer);
                                }
                            }
                        }
                        MouseButton::Middle
                            if self.cursor_captured && self.camera.mode == CameraMode::FirstPerson =>
                        {
                            self.player.toggle_grapple(&self.world);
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

                // Teclas globales (ESC / F2 / F3 / Tab)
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
                    KeyCode::Tab if pressed && !event.repeat && !self.egui_ctx.wants_keyboard_input() => {
                        self.hud.toggle_inventory();
                        if self.hud.is_modal_open() {
                            self.set_cursor_capture(false);
                            self.clear_movement_inputs();
                        } else {
                            self.set_cursor_capture(true);
                        }
                        return;
                    }
                    _ => {}
                }

                // Tecla E abre/cierra Inventario en FPS (o cuando el inventario ya está abierto y no escribimos en búsqueda)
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

                // Suprimir controles de juego mientras un modal esté abierto
                if self.hud.is_modal_open() {
                    return;
                }

                match code {
                    KeyCode::KeyW => {
                        self.player_input.forward = pressed;
                        self.iso_input.forward = pressed;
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
                    KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                        self.player_input.crouch = pressed;
                        self.iso_input.down = pressed;
                    }
                    KeyCode::ControlLeft | KeyCode::ControlRight => {
                        self.player_input.sprint = pressed;
                        self.iso_input.sprint = pressed;
                    }
                    KeyCode::KeyQ => {
                        self.iso_input.orbit_left = pressed;
                    }
                    KeyCode::KeyE => {
                        self.iso_input.orbit_right = pressed;
                    }
                    KeyCode::KeyF => {
                        if pressed && !event.repeat && self.camera.mode == CameraMode::FirstPerson {
                            self.player.toggle_grapple(&self.world);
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
                        self.player.teleport(safe_spawn);
                        self.player.yaw = self.world.default_spawn_yaw;
                        self.player.pitch = self.world.default_spawn_pitch;
                        self.sync_camera_from_player();
                    }
                    KeyCode::Digit1 if pressed => self.hud.select_slot(0),
                    KeyCode::Digit2 if pressed => self.hud.select_slot(1),
                    KeyCode::Digit3 if pressed => self.hud.select_slot(2),
                    KeyCode::Digit4 if pressed => self.hud.select_slot(3),
                    KeyCode::Digit5 if pressed => self.hud.select_slot(4),
                    KeyCode::Digit6 if pressed => self.hud.select_slot(5),
                    KeyCode::Digit7 if pressed => self.hud.select_slot(6),
                    KeyCode::Digit8 if pressed => self.hud.select_slot(7),
                    KeyCode::Digit9 if pressed => self.hud.select_slot(8),
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let frame_begin = Instant::now();
                let dt = (frame_begin - self.last_frame)
                    .as_secs_f32()
                    .clamp(0.0001, 0.1);
                self.last_frame = frame_begin;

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

                // 2. Simulación física fija a 60 Hz o vuelo automatizado de benchmark
                if let Some(bench) = &mut self.benchmark {
                    bench.step_flight(dt, &mut self.camera, &self.world);
                    self.player.position = self.camera.position - Vec3::new(0.0, 1.6, 0.0);
                    self.player.yaw = self.camera.yaw;
                    self.player.pitch = self.camera.pitch;
                    self.player.speed_mps = self.camera.speed_mps;
                } else if !self.hud.is_modal_open() {
                    match self.camera.mode {
                        CameraMode::FirstPerson => {
                            self.sim_accumulator = (self.sim_accumulator + dt).min(0.15);
                            while self.sim_accumulator >= FIXED_SIM_DT {
                                self.player.update(
                                    &self.player_input,
                                    FIXED_SIM_DT,
                                    &self.world,
                                );
                                self.player_input.jump_pressed = false;
                                self.sim_accumulator -= FIXED_SIM_DT;
                            }
                            self.sync_camera_from_player();
                        }
                        CameraMode::Isometric => {
                            self.camera.update(&self.iso_input, dt);
                        }
                    }
                }

                // 3. Streaming asíncrono infinito + LOD + GPU Brickmap
                let focus_pos = self.camera.position;
                let cam_fwd = self.camera.forward_fps();
                if let Some(renderer) = &mut self.renderer {
                    self.world.tick_streaming(
                        focus_pos,
                        cam_fwd,
                        renderer,
                        DEFAULT_UPLOAD_BUDGET_PER_FRAME,
                    );
                }

                // 4. Raycast de voxel apuntado + líneas wireframe 3D (contorno + cable gancho)
                self.current_hit = if self.camera.mode == CameraMode::FirstPerson
                    && !self.hud.is_modal_open()
                    && self.benchmark.is_none()
                {
                    raycast_voxels(
                        self.player.eye_position(),
                        self.player.forward(),
                        RAYCAST_REACH,
                        &self.world,
                    )
                } else {
                    None
                };

                let lines = self.build_debug_lines();
                if let Some(renderer) = &mut self.renderer {
                    if lines.is_empty() {
                        renderer.clear_debug_lines();
                    } else {
                        renderer.set_debug_lines(&lines);
                    }
                }

                // 5. Oclusión acústica de cuevas (~4 Hz)
                self.acoustics_timer += dt;
                if self.acoustics_timer >= 0.25 {
                    self.acoustics_timer = 0.0;
                    let acoustic = measure_cave_enclosure(self.player.eye_position(), &self.world);
                    self.cave_enclosure = acoustic.cave_enclosure;
                }

                // 6. Construir overlay egui (HUD, Hotbar, Inventario, Menú ESC Settings)
                let sun_dir = sun_direction_from_time_of_day(self.settings.graphics.time_of_day);
                let time_sec = self.start_time.elapsed().as_secs_f32();
                let fog_range = self.world.fog_range();

                let mut ui_actions = Vec::new();
                let biome_cell = (
                    (focus_pos.x.floor() as i64) >> 2,
                    (focus_pos.z.floor() as i64) >> 2,
                );
                if self.cached_biome_cell != Some(biome_cell) {
                    self.cached_biome = self.world.biome_at(focus_pos);
                    self.cached_biome_cell = Some(biome_cell);
                }
                let current_biome = self.cached_biome;
                let (adapter_name, adapter_backend, loaded_chunks, surf_w, surf_h) = self
                    .renderer
                    .as_ref()
                    .map(|r| {
                        let (w, h) = r.surface_size();
                        (
                            r.adapter_info.name.clone(),
                            r.adapter_info.backend.clone(),
                            r.stats_summary().0 as u32,
                            w,
                            h,
                        )
                    })
                    .unwrap_or_else(|| ("GPU".to_string(), "Vulkan".to_string(), 0, 1440, 860));

                let telemetry = UiTelemetry {
                    fps: self.current_fps,
                    frame_time_ms: self.last_frame_ms,
                    frame_history: self.frame_history.iter().copied().collect(),
                    gpu_name: adapter_name,
                    gpu_backend: adapter_backend,
                    loaded_chunks: self.last_render_stats.loaded_chunks.max(loaded_chunks),
                    visible_chunks: self.last_render_stats.visible_chunks,
                    drawn_quads: self.last_render_stats.drawn_quads,
                    probes_updated: self.last_render_stats.probes_updated_this_frame,
                    player_pos: self.player.position.to_array(),
                    speed_mps: self.camera.speed_mps,
                    current_biome,
                    target_voxel: self.current_hit.map(|h| h.voxel_id),
                    walk_mode: matches!(self.player.mode, MovementMode::Walk),
                    grapple_active: self.player.grapple.active,
                    cave_enclosure: self.cave_enclosure,
                    world_name: self.world.world_name.clone(),
                    world_seed: self.world.seed,
                };

                let egui_output = if let (Some(win), Some(egui_state)) =
                    (&self.window, &mut self.egui_state)
                {
                    let raw_input = egui_state.take_egui_input(win);
                    let full = self.egui_ctx.run(raw_input, |ctx| {
                        ui_actions = draw_game_ui(ctx, &mut self.hud, &mut self.settings, &telemetry);
                    });
                    egui_state.handle_platform_output(win, full.platform_output);
                    let paint_jobs = self
                        .egui_ctx
                        .tessellate(full.shapes, full.pixels_per_point);
                    Some((paint_jobs, full.textures_delta, full.pixels_per_point))
                } else {
                    None
                };

                // 7. Captura F2 / botón de captura (escena limpia sin bloqueo)
                if self.pending_screenshot {
                    self.pending_screenshot = false;
                    let shot_path = self.next_screenshot_path();
                    if let Some(renderer) = &mut self.renderer {
                        match renderer.capture_frame_png(
                            &shot_path,
                            &self.camera,
                            sun_dir,
                            time_sec,
                            fog_range,
                            None,
                        ) {
                            Ok(_) => tracing::info!("Captura guardada en {}", shot_path.display()),
                            Err(err) => tracing::error!("Error al guardar captura: {err}"),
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

                    match renderer.render_frame(&self.camera, sun_dir, time_sec, fog_range, payload) {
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
                                    win.set_title(&format!(
                                        "Vox v3 | {:.0} FPS | {} ({}) | {} | {} | Chunks {}/{} | Quads {} | ({:.0}, {:.0}, {:.0})",
                                        self.current_fps,
                                        renderer.adapter_info.name,
                                        renderer.adapter_info.backend,
                                        mode_str,
                                        current_biome.display_name(),
                                        stats.visible_chunks,
                                        stats.loaded_chunks,
                                        stats.drawn_quads,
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
                            tracing::error!("Sin memoria VRAM; cerrando cliente.");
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
                                "[SMOKE TEST OK] {} frames renderizados en {} ({}) | Boot: {:.1} ms | Chunks: {}/{} | Quads: {} | Rendimiento real: {:.1} FPS ({:.2} ms/frame)",
                                self.total_frames,
                                renderer.adapter_info.name,
                                renderer.adapter_info.backend,
                                self.boot_ms,
                                stats.visible_chunks,
                                stats.loaded_chunks,
                                stats.drawn_quads,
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
                    let target = Duration::from_secs_f64(1.0 / self.settings.graphics.fps_limit as f64);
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

    // Aplicar perfil CLI (si lo envió vox-launcher o línea de comandos)
    if let Some(preset) = cli.profile_override {
        let prev_time = settings.graphics.time_of_day;
        let prev_auto = settings.graphics.auto_day_cycle;
        let prev_fov = settings.graphics.fov_deg;
        settings.graphics = GraphicsSettings::from_preset(preset);
        settings.graphics.time_of_day = prev_time;
        settings.graphics.auto_day_cycle = prev_auto;
        settings.graphics.fov_deg = prev_fov;
    }
    if let Some(radius) = cli.radius_override {
        settings.graphics.render_distance_chunks = radius.clamp(4, 14);
    }
    settings = settings.sanitized();

    let engine_cfg = EngineConfig::default();
    let audio_cfg = AudioConfig::default();

    // Abrir metadatos previos del mundo si existen
    let pre_storage = vox_storage::WorldStorage::open(&paths.saves, &cli.world_name).ok();
    let saved_meta = pre_storage.as_ref().and_then(|s| s.load_metadata().ok());

    let seed = cli
        .seed_override
        .or_else(|| saved_meta.as_ref().map(|m| m.seed))
        .unwrap_or(2026);

    // Handshake local cliente-servidor integrado
    let (client, server) = create_local_transport();
    let _ = client.tx.send(ClientMessage::Handshake {
        protocol_version: 2,
        player_name: "Explorer".to_string(),
    });
    if let Ok(ClientMessage::Handshake { player_name, .. }) = server.rx.recv() {
        let _ = server.tx.send(ServerMessage::Welcome {
            tick_rate_hz: engine_cfg.tick_rate_hz,
            world_seed: seed,
        });
        tracing::info!(
            "Vox Client v3 | Jugador: '{}' | Mundo: '{}' | Seed: {} | Tick: {} Hz | Eco cuevas: {}",
            player_name,
            cli.world_name,
            seed,
            engine_cfg.tick_rate_hz,
            audio_cfg.enable_voxel_reverb
        );
    }

    if let Ok(raw_pack) = std::fs::read_to_string("assets/materials/core.ron")
        && let Ok(pack) = vox_scripting::load_pack_from_str(&raw_pack)
    {
        tracing::info!(
            "Pack '{}' v{} cargado ({} definiciones)",
            pack.id,
            pack.version,
            pack.materials.len()
        );
    }

    // Determinar punto inicial de enfoque antes de generar el núcleo síncrono (<150 ms)
    let (initial_focus_xz, initial_focus_y) = if let Some(biome) = cli.start_biome {
        let [bx, bz] = locate_biome(seed, [0, 0], biome);
        ([bx as f32 + 0.5, bz as f32 + 0.5], None)
    } else if let Some(meta) = &saved_meta {
        if cli.seed_override.is_none() || cli.seed_override == Some(meta.seed) {
            (
                [meta.player_pos[0], meta.player_pos[2]],
                Some(meta.player_pos[1]),
            )
        } else {
            (DEFAULT_SPAWN_XZ, None)
        }
    } else {
        (DEFAULT_SPAWN_XZ, None)
    };

    let seed_matches_saved = saved_meta
        .as_ref()
        .is_none_or(|m| cli.seed_override.is_none() || cli.seed_override == Some(m.seed));
    let use_saved_deltas = !cli.is_automated() && seed_matches_saved;

    let initial_brickmap_enabled = if first_boot_auto_preset {
        // Se decide tras detectar el adaptador GPU en `resumed()` para ahorrar CPU/VRAM en portátiles iGPU.
        false
    } else {
        settings.graphics.rt_sun_shadows || settings.graphics.probe_gi_enabled
    };

    let world = WorldSession::open_and_boot_at(
        &paths.saves,
        &cli.world_name,
        seed,
        settings.graphics.render_distance_chunks,
        initial_focus_xz,
        initial_focus_y,
        use_saved_deltas,
        initial_brickmap_enabled,
    )
    .expect("inicializar WorldSession");

    // Construir PlayerController desde spawn seguro, bioma solicitado o guardado previo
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
            .with_mode(default_mode)
            .with_look(-0.65, -0.14)
    } else if let Some(meta) = saved_meta
        && (cli.seed_override.is_none() || cli.seed_override == Some(meta.seed))
    {
        settings.graphics.time_of_day = meta.time_of_day.rem_euclid(24.0);
        let saved_mode = if meta.walk_mode {
            MovementMode::Walk
        } else {
            MovementMode::Fly
        };
        PlayerController::new(Vec3::from_array(meta.player_pos))
            .with_mode(saved_mode)
            .with_look(meta.player_yaw, meta.player_pitch)
    } else {
        let feet = world.find_safe_standing_pos(
            world.default_spawn_feet.x.round() as i64,
            world.default_spawn_feet.z.round() as i64,
        );
        PlayerController::new(feet)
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
        process_start,
    );
    event_loop.run_app(&mut app).expect("ejecutar loop Vox");
}
