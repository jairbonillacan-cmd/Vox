use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use rayon::prelude::*;
use vox_audio::AudioConfig;
use vox_core::{ChunkPos, EngineConfig, PortablePaths};
use vox_net::{ClientMessage, ServerMessage, create_local_transport};
use vox_physics::GrappleState;
use vox_render::{
    CameraMode, RenderConfig,
    camera::{CameraInput, DualCamera},
    renderer::VoxRenderer,
};
use vox_ui::HudState;
use vox_voxel::{
    Chunk64,
    mesher::{ChunkMesh, ChunkNeighbors, MesherScratch},
};
use vox_worldgen::{BaselineGenerator, CloudVoxel, WorldGenerator};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

struct CliArgs {
    smoke_frames: Option<u32>,
    radius: i32,
}

fn parse_cli() -> CliArgs {
    let mut args = std::env::args().skip(1);
    let mut smoke_frames = None;
    let mut radius = 4; // 9×9×2 = 162 chunks 64³ (~42.4M voxels!)
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke-test" => smoke_frames = Some(20),
            "--frames" => {
                if let Some(n) = args.next().and_then(|s| s.parse::<u32>().ok()) {
                    smoke_frames = Some(n);
                }
            }
            "--radius" => {
                if let Some(r) = args.next().and_then(|s| s.parse::<i32>().ok()) {
                    radius = r.clamp(1, 8);
                }
            }
            _ => {}
        }
    }
    CliArgs { smoke_frames, radius }
}

struct WorldData {
    meshes: Vec<(ChunkPos, ChunkMesh)>,
    clouds: Vec<CloudVoxel>,
    spawn_pos: Vec3,
    fog_range: (f32, f32),
}

fn build_initial_world(radius: i32) -> WorldData {
    let gen_start = Instant::now();
    let generator = BaselineGenerator::new(2026);

    let coords: Vec<ChunkPos> = (-radius..=radius)
        .flat_map(|cx| {
            (-radius..=radius)
                .flat_map(move |cz| (0..=1).map(move |cy| ChunkPos::new(cx, cy, cz)))
        })
        .collect();

    let chunk_list: Vec<(ChunkPos, Chunk64)> = coords
        .par_iter()
        .map(|&pos| (pos, generator.generate_chunk(pos)))
        .collect();

    let total_ram_mb: f64 = chunk_list
        .iter()
        .map(|(_, c)| c.memory_bytes() as f64)
        .sum::<f64>()
        / (1024.0 * 1024.0);
    let gen_ms = gen_start.elapsed().as_secs_f64() * 1000.0;

    let chunk_map: HashMap<ChunkPos, Chunk64> = chunk_list.into_iter().collect();

    let mesh_start = Instant::now();
    let meshes: Vec<(ChunkPos, ChunkMesh)> = coords
        .par_iter()
        .map_init(MesherScratch::new, |scratch, &pos| {
            let chunk = &chunk_map[&pos];
            let neighbors = ChunkNeighbors {
                pos_x: chunk_map.get(&ChunkPos::new(pos.0.x + 1, pos.0.y, pos.0.z)),
                neg_x: chunk_map.get(&ChunkPos::new(pos.0.x - 1, pos.0.y, pos.0.z)),
                pos_y: chunk_map.get(&ChunkPos::new(pos.0.x, pos.0.y + 1, pos.0.z)),
                neg_y: chunk_map.get(&ChunkPos::new(pos.0.x, pos.0.y - 1, pos.0.z)),
                pos_z: chunk_map.get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z + 1)),
                neg_z: chunk_map.get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z - 1)),
            };
            (pos, scratch.mesh_chunk(chunk, &neighbors))
        })
        .collect();
    let mesh_ms = mesh_start.elapsed().as_secs_f64() * 1000.0;

    let total_quads: usize = meshes
        .iter()
        .map(|(_, m)| m.opaque.quad_count() + m.water.quad_count())
        .sum();

    let world_half = (radius as f32 + 0.5) * 64.0;
    let clouds = generator.generate_clouds((world_half as i64).max(320));
    let spawn_y = generator.spawn_height(-24, 34) as f32 + 24.0;

    tracing::info!(
        "Mundo generado en paralelo ({} chunks 64³ = {:.1}M voxels): Gen {:.1} ms | Binary Greedy Meshing {:.1} ms | {:.2} MB RAM | {} quads | {} nubes 16×16",
        coords.len(),
        (coords.len() as f64 * 262_144.0) / 1_000_000.0,
        gen_ms,
        mesh_ms,
        total_ram_mb,
        total_quads,
        clouds.len()
    );

    WorldData {
        meshes,
        clouds,
        spawn_pos: Vec3::new(-24.0, spawn_y, 34.0),
        fog_range: (world_half * 0.42, world_half * 0.96),
    }
}

struct VoxApp {
    cli: CliArgs,
    render_cfg: RenderConfig,
    world_data: Option<WorldData>,
    window: Option<Arc<Window>>,
    renderer: Option<VoxRenderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    camera: DualCamera,
    spawn_pos: Vec3,
    fog_range: (f32, f32),
    input: CameraInput,
    hud: HudState,
    cursor_captured: bool,
    sun_angle: f32, // radianes: ~0.26 = hora dorada estilo @jj3maj
    sun_forward: bool,
    sun_backward: bool,
    start_time: Instant,
    render_start: Instant,
    last_frame: Instant,
    fps_accum_time: f32,
    fps_accum_frames: u32,
    current_fps: f32,
    total_frames: u32,
}

impl VoxApp {
    fn new(cli: CliArgs, render_cfg: RenderConfig, world: WorldData) -> Self {
        let spawn_pos = world.spawn_pos;
        let fog_range = world.fog_range;
        let now = Instant::now();
        Self {
            cli,
            render_cfg,
            world_data: Some(world),
            window: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            camera: DualCamera::new(spawn_pos),
            spawn_pos,
            fog_range,
            input: CameraInput::default(),
            hud: HudState::default(),
            cursor_captured: false,
            sun_angle: 0.28, // Sol bajo dorado filtrándose entre abedules y acantilados
            sun_forward: false,
            sun_backward: false,
            start_time: now,
            render_start: now,
            last_frame: now,
            fps_accum_time: 0.0,
            fps_accum_frames: 0,
            current_fps: 0.0,
            total_frames: 0,
        }
    }

    fn set_cursor_capture(&mut self, captured: bool) {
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

    fn sun_direction(&self) -> Vec3 {
        let elev = self.sun_angle.sin();
        let horiz = self.sun_angle.cos();
        Vec3::new(horiz * 0.78, elev, -horiz * 0.62).normalize()
    }
}

impl ApplicationHandler for VoxApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Vox Engine — Hito 1 (Vulkan / wgpu)")
            .with_inner_size(LogicalSize::new(1440.0, 860.0))
            .with_visible(true);
        let window = Arc::new(event_loop.create_window(attrs).expect("crear ventana winit"));
        window.set_visible(true);
        window.focus_window();

        let mut renderer =
            VoxRenderer::new(window.clone(), &self.render_cfg).expect("inicializar VoxRenderer");

        if let Some(world) = self.world_data.take() {
            let upload_start = Instant::now();
            renderer.upload_chunks(&world.meshes);
            renderer.upload_clouds(&world.clouds);
            let (chunks, oq, wq) = renderer.stats_summary();
            tracing::info!(
                "Mallas subidas a VRAM en {:.2} ms | Chunks activos: {} | Quads opacos: {} | Quads agua: {}",
                upload_start.elapsed().as_secs_f64() * 1000.0,
                chunks,
                oq,
                wq
            );
        }

        tracing::info!(
            "Controles: Click=Capturar ratón | WASD+Space/Shift (+Ctrl turbo) | I=Modo Isométrico (Q/E rotar, Scroll zoom) | T/G=Sol | R=Inicio | Esc=Soltar ratón"
        );

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            event_loop,
            Some(window.scale_factor() as f32),
            window.theme(),
            None,
        );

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
        {
            self.camera.add_mouse_delta(dx as f32, dy as f32);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let (Some(win), Some(egui_state)) = (&self.window, &mut self.egui_state) {
            let _ = egui_state.on_window_event(win, &event);
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.cursor_captured {
                    self.set_cursor_capture(true);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.02,
                };
                self.camera.add_scroll(amount);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW => self.input.forward = pressed,
                        KeyCode::KeyS => self.input.backward = pressed,
                        KeyCode::KeyA => self.input.left = pressed,
                        KeyCode::KeyD => self.input.right = pressed,
                        KeyCode::Space => self.input.up = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.down = pressed,
                        KeyCode::ControlLeft | KeyCode::ControlRight => self.input.sprint = pressed,
                        KeyCode::KeyQ => self.input.orbit_left = pressed,
                        KeyCode::KeyE => self.input.orbit_right = pressed,
                        KeyCode::KeyT => self.sun_forward = pressed,
                        KeyCode::KeyG => self.sun_backward = pressed,
                        KeyCode::KeyI if pressed && !event.repeat => {
                            self.camera.toggle_mode();
                            self.hud.camera_mode = self.camera.mode;
                            tracing::info!("Modo de cámara cambiado a {:?}", self.camera.mode);
                        }
                        KeyCode::KeyR if pressed && !event.repeat => {
                            self.camera.position = self.spawn_pos;
                            self.camera.velocity = Vec3::ZERO;
                            self.camera.yaw = -0.65;
                            self.camera.pitch = -0.18;
                        }
                        KeyCode::Escape if pressed => {
                            if self.cursor_captured {
                                self.set_cursor_capture(false);
                            } else {
                                event_loop.exit();
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
                self.last_frame = now;

                if self.sun_forward {
                    self.sun_angle += 0.55 * dt;
                }
                if self.sun_backward {
                    self.sun_angle -= 0.55 * dt;
                }

                self.camera.update(&self.input, dt);
                self.hud.speed_mps = self.camera.speed_mps;

                let time_sec = self.start_time.elapsed().as_secs_f32();
                let sun = self.sun_direction();

                if let Some(renderer) = &mut self.renderer {
                    match renderer.render(&self.camera, sun, time_sec, self.fog_range) {
                        Ok(stats) => {
                            self.total_frames += 1;
                            self.fps_accum_frames += 1;
                            self.fps_accum_time += dt;

                            if self.fps_accum_time >= 0.35 {
                                self.current_fps = self.fps_accum_frames as f32 / self.fps_accum_time;
                                self.fps_accum_frames = 0;
                                self.fps_accum_time = 0.0;
                                if let Some(win) = &self.window {
                                    let mode_str = match self.camera.mode {
                                        CameraMode::FirstPerson => "FPS",
                                        CameraMode::Isometric => "ISOMÉTRICO",
                                    };
                                    let p = self.camera.position;
                                    win.set_title(&format!(
                                        "Vox | {:.0} FPS | {} ({}) | {} | Chunks: {} | Quads: {} | {:.1} m/s | ({:.0}, {:.0}, {:.0})",
                                        self.current_fps,
                                        renderer.adapter_info.name,
                                        renderer.adapter_info.backend,
                                        mode_str,
                                        stats.visible_chunks,
                                        stats.drawn_quads,
                                        self.hud.speed_mps,
                                        p.x,
                                        p.y,
                                        p.z
                                    ));
                                }
                            }

                            if let Some(max_frames) = self.cli.smoke_frames
                                && self.total_frames >= max_frames
                            {
                                let render_s = self.render_start.elapsed().as_secs_f32().max(0.0001);
                                tracing::info!(
                                    "[SMOKE TEST OK] {} frames renderizados en {} ({}) | Chunks: {} | Quads: {} | Rendimiento real: {:.1} FPS ({:.2} ms/frame)",
                                    self.total_frames,
                                    renderer.adapter_info.name,
                                    renderer.adapter_info.backend,
                                    stats.visible_chunks,
                                    stats.drawn_quads,
                                    self.total_frames as f32 / render_s,
                                    (render_s * 1000.0) / self.total_frames as f32
                                );
                                event_loop.exit();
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
                        }
                        Err(e) => {
                            tracing::warn!("Error transitorio de superficie: {e:?}");
                        }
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
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("info".parse().unwrap())
                .add_directive("wgpu_core=error".parse().unwrap())
                .add_directive("wgpu_hal=error".parse().unwrap()),
        )
        .init();

    let cli = parse_cli();
    let paths = PortablePaths::from_root(".vox-data");
    if let Err(err) = paths.ensure_dirs() {
        tracing::error!("No se pudieron crear directorios portables: {err}");
        return;
    }

    let engine_cfg = EngineConfig::default();
    let render_cfg = RenderConfig::default();
    let audio_cfg = AudioConfig::default();
    let grapple = GrappleState::default();

    // Handshake local cliente-servidor integrado
    let (client, server) = create_local_transport();
    client
        .tx
        .send(ClientMessage::Handshake {
            protocol_version: 1,
            player_name: "Builder".to_string(),
        })
        .expect("handshake");
    if let Ok(ClientMessage::Handshake { player_name, .. }) = server.rx.recv() {
        let _ = server.tx.send(ServerMessage::Welcome {
            tick_rate_hz: engine_cfg.tick_rate_hz,
            world_seed: 2026,
        });
        tracing::info!(
            "Vox Client Hito 1 | Jugador: '{}' | Tick: {} Hz | Eco cuevas: {} | Gancho: {}",
            player_name,
            engine_cfg.tick_rate_hz,
            audio_cfg.enable_voxel_reverb,
            grapple.active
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

    let world = build_initial_world(cli.radius);

    let event_loop = EventLoop::new().expect("crear EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = VoxApp::new(cli, render_cfg, world);
    event_loop.run_app(&mut app).expect("ejecutar loop Vox");
}
