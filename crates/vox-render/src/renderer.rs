//! Renderer principal de Vox v3 sobre `wgpu 24` (Backend Vulkan nativo + fallback universal DX12/GL).
//!
//! Orden de pasadas por frame (con bypass real de coste cero para opciones desactivadas):
//! 0. **Compute RTGI Probes Multi-Rebote (`rtgi_probes.wgsl`, 192 m verticales)**: omitido si `probe_gi_enabled == false`.
//! 1. **Depth-Only Pre-Pass (`depth_prepass.wgsl`, cero fragment shader)** ordenado **front-to-back**
//!    sobre el buffer Reversed-Z MSAA (`Depth32Float`) para opacos + follaje interior -> 0% overdraw en DDA/RTGI!
//! 2. **Main HDR MSAA Pass (`Rgba16Float`, `1x / 2x / 4x`, `LoadOp::Load` sobre Reversed-Z)**:
//!    - Terreno opaco + follaje interior PBR (`voxel.wgsl::fs_main`, `depth_write: false, depth_compare: Equal`).
//!    - Flora 3D cruzada alpha-cutout y penachos plumosos exteriores (`voxel.wgsl::fs_flora`, `cull_mode: None`, `depth_write: true`).
//!    - Cielo físico Rayleigh/Mie + atardeceres magenta + estrellas + aurora (`sky.wgsl`, `z = 0.0`, `depth_compare: Equal`).
//!    - Agua ligera directa (`water.wgsl::fs_low`) cuando `water_quality == Low` (0 copias, 0 depth resolve, 0 DDA!).
//!    - Nubes macro voxelizadas `16×16` (`clouds.wgsl`) y líneas 3D (`lines.wgsl`).
//! 3. **Depth Resolve compartido (si MSAA > 1 y agua High/Med o volumétricos activos)** + **Agua Refractiva Beer-Lambert con sombras DDA y estelas de viento (`water.wgsl::fs_main`)** + **Rayos Volumétricos Crepusculares a media resolución (`volumetric.wgsl`, SOLO High/Ultra/Extreme!)**.
//! 4. **Bloom Físico de 4 niveles (`bloom.wgsl`)**: omitido completamente si `bloom_intensity <= 0.001`.
//! 5. **Post-Proceso AgX Filmic + Composición Volumétrica 5-tap (`post.wgsl`)** al swapchain (o captura PNG).
//! 6. **Overlay nativo `egui-wgpu 0.31`**.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use vox_core::{
    ChunkPos, DimensionId, FrameStageTimings, GraphicsPreset, GraphicsSettings, WaterQuality,
    WeatherState,
};
use vox_ecs::{MobBoxInstance, ParticleInstance};
use vox_voxel::{
    BRICK_SIZE, CHUNK_SIZE,
    brickmap::{
        BRICKMAP_D, BRICKMAP_H, BRICKMAP_W, GpuBrickmapVolume, MATERIAL_WORDS_PER_BRICK,
        OCCUPANCY_WORDS_PER_BRICK, UNIFORM_BRICK_FLAG,
    },
    mesher::{ChunkMesh, PackedVoxelVertex},
};
use vox_worldgen::{CloudVoxel, SEA_LEVEL};
use wgpu::util::DeviceExt;
use winit::window::Window;

pub use crate::recommended_preset_for_adapter;
use crate::{
    CameraMode, RenderConfig, RenderStats, ViewmodelState,
    camera::{DualCamera, Frustum},
    lighting::{BrickmapUploadData, GpuMaterialEntry, LightingSystem},
    shaders::{ComposedShaderSet, compose_all_shaders},
    textures::{
        VoxelTextureBundle, apply_texture_overrides_to_gpu, create_voxel_textures_with_anisotropy,
    },
};

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const BLOOM_LEVELS: usize = 4;
const CLOUD_LAYER_HEIGHT: f32 = 276.0;

/// Pre-allocated GPU instance capacity for 3D particles (`16,384 × 48 B = 786 KB`).
pub const MAX_PARTICLE_INSTANCES: usize = 16_384;
/// Pre-allocated GPU instance capacity for articulated 3D voxel mob boxes (`4,096 × 48 B = 196 KB`).
pub const MAX_MOB_INSTANCES: usize = 4_096;

const GPU_TIMER_QUERY_COUNT: u32 = 12; // 6 begin/end timestamp pairs
const GPU_TIMER_BUFFER_BYTES: u64 = (GPU_TIMER_QUERY_COUNT as u64) * 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],        // xyz = eye, w = time_sec
    sun_dir: [f32; 4],           // xyz = normalized sun dir, w = is_isometric (0/1)
    fog_params: [f32; 4],        // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: [f32; 4],      // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
    volumetric_params: [f32; 4], // x = vol_strength, y = vol_steps, z = sea_level, w = cloud_height
    weather_params: [f32; 4],    // x = weather_kind (0..5), y = intensity, z = wetness, w = lightning_flash
    env_params: [f32; 4],        // x = dimension_id (0..2), y = wind_strength, z = fog_density, w = fov_y_rad
    underwater_params: [f32; 4], // x = underwater_kind (0=dry, 1=clear, 2=swamp), y = eye_depth_m, z = 0, w = 0
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CubeVertex {
    local_pos: [f32; 3],
    normal: [f32; 3],
    uv_face: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ViewmodelUniforms {
    model_view_proj: [[f32; 4]; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    camera_fwd: [f32; 4],
    face_tiles_0: [u32; 4],
    face_tiles_1: [u32; 4],
    emissive_rgb: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BreakUniforms {
    block_pos_stage: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CloudVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DepthResolveUniforms {
    sample_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BloomParams {
    texel_size: [f32; 2],
    threshold: f32,
    knee: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PostUniforms {
    bloom_intensity: f32,
    exposure: f32,
    vignette: f32,
    output_is_srgb: f32,
    volumetric_intensity: f32,
    vol_texel_x: f32,
    vol_texel_y: f32,
    sharpen_strength: f32,
    scene_texel_x: f32,
    scene_texel_y: f32,
    underwater_kind: f32,
    underwater_depth: f32,
    time_sec: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

/// Vértice de línea 3D para contorno de bloque apuntado y cable del Grappling Hook.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

impl LineVertex {
    #[inline]
    pub const fn new(pos: [f32; 3], color: [f32; 4]) -> Self {
        Self { pos, color }
    }

    /// Genera los 24 vértices (12 aristas) de un cubo wireframe alrededor de `[min, max]`.
    pub fn block_outline(min: Vec3, max: Vec3, color: [f32; 4]) -> Vec<Self> {
        let c = [
            [min.x, min.y, min.z],
            [max.x, min.y, min.z],
            [max.x, min.y, max.z],
            [min.x, min.y, max.z],
            [min.x, max.y, min.z],
            [max.x, max.y, min.z],
            [max.x, max.y, max.z],
            [min.x, max.y, max.z],
        ];
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        let mut out = Vec::with_capacity(24);
        for (a, b) in EDGES {
            out.push(Self::new(c[a], color));
            out.push(Self::new(c[b], color));
        }
        out
    }

    /// Crea un segmento de línea (ej. cable del gancho entre mano y ancla).
    #[inline]
    pub fn segment(a: Vec3, b: Vec3, color: [f32; 4]) -> [Self; 2] {
        [
            Self::new(a.to_array(), color),
            Self::new(b.to_array(), color),
        ]
    }
}

/// Carga útil opcional de `egui` para renderizar el HUD / Menú `ESC` / Inventario sobre el frame.
pub struct EguiRenderPayload<'a> {
    pub paint_jobs: &'a [egui::ClippedPrimitive],
    pub textures_delta: &'a egui::TexturesDelta,
    pub screen_descriptor: egui_wgpu::ScreenDescriptor,
}

/// Información del adaptador GPU seleccionado para telemetría y diagnóstico.
#[derive(Debug, Clone)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
}

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    quad_count: u64,
}

struct GpuChunk {
    pos: ChunkPos,
    _origin_buf: wgpu::Buffer,
    origin_bg: wgpu::BindGroup,
    opaque: Option<GpuMesh>,
    foliage: Option<GpuMesh>,
    flora: Option<GpuMesh>,
    water: Option<GpuMesh>,
    translucent: Option<GpuMesh>,
}

struct TimerReadbackSlot {
    readback_buf: wgpu::Buffer,
    in_flight: bool,
    ready: Arc<AtomicBool>,
    ok: Arc<AtomicBool>,
    written_mask: u32,
}

struct GpuProfiler {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    slots: [TimerReadbackSlot; 2],
    next_slot: usize,
    timestamp_period_ns: f32,
    last_gpu_timings: FrameStageTimings,
}

impl GpuProfiler {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("vox_gpu_timestamp_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: GPU_TIMER_QUERY_COUNT,
        });
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_gpu_timestamp_resolve"),
            size: GPU_TIMER_BUFFER_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let make_slot = |label: &str| TimerReadbackSlot {
            readback_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: GPU_TIMER_BUFFER_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            in_flight: false,
            ready: Arc::new(AtomicBool::new(false)),
            ok: Arc::new(AtomicBool::new(false)),
            written_mask: 0,
        };
        let last_gpu_timings = FrameStageTimings {
            gpu_timestamps_supported: true,
            ..FrameStageTimings::default()
        };
        Self {
            query_set,
            resolve_buf,
            slots: [
                make_slot("vox_gpu_timer_readback_0"),
                make_slot("vox_gpu_timer_readback_1"),
            ],
            next_slot: 0,
            timestamp_period_ns: queue.get_timestamp_period(),
            last_gpu_timings,
        }
    }

    fn poll_completed(&mut self, device: &wgpu::Device) {
        device.poll(wgpu::Maintain::Poll);
        let period_ns = self.timestamp_period_ns as f64;
        for slot in &mut self.slots {
            if slot.in_flight && slot.ready.load(Ordering::Acquire) {
                if slot.ok.load(Ordering::Acquire) {
                    let slice = slot.readback_buf.slice(..);
                    let mapped = slice.get_mapped_range();
                    let raw: &[u64] = bytemuck::cast_slice(&mapped);
                    if raw.len() >= GPU_TIMER_QUERY_COUNT as usize {
                        let pair_us = |pair_idx: usize| -> u32 {
                            if (slot.written_mask & (1u32 << pair_idx)) == 0 {
                                return 0;
                            }
                            let a = raw[pair_idx * 2];
                            let b = raw[pair_idx * 2 + 1];
                            let ticks = b.saturating_sub(a) as f64;
                            let us = (ticks * period_ns) / 1_000.0;
                            if us.is_finite() && us >= 0.0 {
                                us.round().min(u32::MAX as f64) as u32
                            } else {
                                0
                            }
                        };
                        let rtgi = pair_us(0);
                        let opaque = pair_us(1).saturating_add(pair_us(2));
                        let water_fx = pair_us(3).saturating_add(pair_us(4));
                        let post = pair_us(5);
                        self.last_gpu_timings.gpu_shadow_rtgi_us = rtgi;
                        self.last_gpu_timings.gpu_opaque_us = opaque;
                        self.last_gpu_timings.gpu_water_fx_us = water_fx;
                        self.last_gpu_timings.gpu_post_ui_us = post;
                        self.last_gpu_timings.gpu_total_us = rtgi
                            .saturating_add(opaque)
                            .saturating_add(water_fx)
                            .saturating_add(post);
                        self.last_gpu_timings.gpu_timestamps_supported = true;
                    }
                    drop(mapped);
                    slot.readback_buf.unmap();
                }
                slot.in_flight = false;
                slot.ready.store(false, Ordering::Release);
            }
        }
    }

    fn acquire_slot_index(&mut self) -> Option<usize> {
        let idx = self.next_slot;
        if !self.slots[idx].in_flight {
            self.next_slot = (idx + 1) % self.slots.len();
            Some(idx)
        } else {
            let alt = (idx + 1) % self.slots.len();
            if !self.slots[alt].in_flight {
                self.next_slot = (alt + 1) % self.slots.len();
                Some(alt)
            } else {
                None
            }
        }
    }

    fn resolve_into_slot(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        slot_idx: usize,
        written_mask: u32,
    ) {
        if written_mask == 0 {
            return;
        }
        encoder.resolve_query_set(
            &self.query_set,
            0..GPU_TIMER_QUERY_COUNT,
            &self.resolve_buf,
            0,
        );
        encoder.copy_buffer_to_buffer(
            &self.resolve_buf,
            0,
            &self.slots[slot_idx].readback_buf,
            0,
            GPU_TIMER_BUFFER_BYTES,
        );
        self.slots[slot_idx].written_mask = written_mask;
    }

    fn start_readback(&mut self, slot_idx: usize, written_mask: u32) {
        if written_mask == 0 {
            return;
        }
        let slot = &mut self.slots[slot_idx];
        slot.in_flight = true;
        slot.ready.store(false, Ordering::Release);
        slot.ok.store(false, Ordering::Release);
        let ready = Arc::clone(&slot.ready);
        let ok = Arc::clone(&slot.ok);
        slot.readback_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                ok.store(res.is_ok(), Ordering::Release);
                ready.store(true, Ordering::Release);
            });
    }
}

struct BloomLevel {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

struct RenderTargets {
    width: u32,
    height: u32,
    msaa_samples: u32,
    _hdr_msaa_tex: Option<wgpu::Texture>,
    hdr_msaa_view: Option<wgpu::TextureView>,
    hdr_resolved_tex: wgpu::Texture,
    hdr_resolved_view: wgpu::TextureView,
    hdr_scene_copy_tex: wgpu::Texture,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    resolved_depth_tex: Option<wgpu::Texture>,
    resolved_depth_view: Option<wgpu::TextureView>,
    scene_depth_copy_tex: wgpu::Texture,
    depth_resolve_bg: Option<wgpu::BindGroup>,
    water_scene_bg: wgpu::BindGroup,
    _volumetric_tex: wgpu::Texture,
    volumetric_view: wgpu::TextureView,
    volumetric_width: u32,
    volumetric_height: u32,
    volumetric_depth_bg: wgpu::BindGroup,
    bloom_levels: Vec<BloomLevel>,
    bloom_prefilter_bg: wgpu::BindGroup,
    bloom_down_bgs: Vec<wgpu::BindGroup>,
    bloom_up_bgs: Vec<wgpu::BindGroup>,
    post_bg: wgpu::BindGroup,
}

struct MsaaPipelines {
    depth_prepass: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    voxel: wgpu::RenderPipeline,
    voxel_no_prepass: wgpu::RenderPipeline,
    flora: wgpu::RenderPipeline,
    translucent: wgpu::RenderPipeline,
    water_low: wgpu::RenderPipeline,
    cloud: wgpu::RenderPipeline,
    mobs: wgpu::RenderPipeline,
    crack: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
    viewmodel: wgpu::RenderPipeline,
}

/// 1x-sampled pipelines rendered AFTER the refractive water pass into `hdr_resolved_view`
/// against resolved scene+water depth (`depth_write: false`) so glass, portals, cracks, lines,
/// particles, and the held-block viewmodel always composite cleanly in front of water!
struct PostWaterPipelines {
    translucent: wgpu::RenderPipeline,
    crack: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
    viewmodel: wgpu::RenderPipeline,
}

pub struct VoxRenderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    available_present_modes: Vec<wgpu::PresentMode>,
    supported_msaa_2x: bool,
    supported_msaa_4x: bool,

    settings: GraphicsSettings,
    active_msaa_samples: u32,
    active_dimension: DimensionId,
    weather_state: WeatherState,
    underwater_kind: u8,
    underwater_depth: f32,
    composed_shaders: ComposedShaderSet,

    frame_uniform_buf: wgpu::Buffer,
    frame_layout: wgpu::BindGroupLayout,
    frame_bind_group: wgpu::BindGroup,

    textures: VoxelTextureBundle,
    texture_layout: wgpu::BindGroupLayout,
    texture_bind_group: wgpu::BindGroup,

    chunk_origin_layout: wgpu::BindGroupLayout,

    lighting: LightingSystem,

    unit_cube_vb: wgpu::Buffer,
    mob_instance_buf: wgpu::Buffer,
    mob_count: u32,
    particle_instance_buf: wgpu::Buffer,
    particle_count: u32,

    mobs_aux_layout: wgpu::BindGroupLayout,
    mobs_aux_bind_group: wgpu::BindGroup,
    viewmodel_uniform_buf: wgpu::Buffer,
    break_uniform_buf: wgpu::Buffer,
    viewmodel: Option<ViewmodelState>,
    break_progress: Option<([i32; 3], f32)>,
    post_water_pipelines: PostWaterPipelines,

    linear_clamp_sampler: wgpu::Sampler,
    depth_resolve_layout: wgpu::BindGroupLayout,
    depth_resolve_pipeline: wgpu::RenderPipeline,
    water_scene_layout: wgpu::BindGroupLayout,
    water_pipeline: wgpu::RenderPipeline,
    volumetric_depth_layout: wgpu::BindGroupLayout,
    volumetric_pipeline: wgpu::RenderPipeline,

    bloom_layout: wgpu::BindGroupLayout,
    bloom_prefilter_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_upsample_pipeline: wgpu::RenderPipeline,

    post_layout: wgpu::BindGroupLayout,
    post_uniform_buf: wgpu::Buffer,
    post_pipeline: wgpu::RenderPipeline,

    msaa_pipelines: MsaaPipelines,
    targets: RenderTargets,

    chunks: Vec<GpuChunk>,
    chunk_indices: HashMap<ChunkPos, usize>,
    visible_chunks_scratch: Vec<(f32, usize)>,
    cloud_mesh: Option<GpuMesh>,
    debug_line_buf: Option<wgpu::Buffer>,
    debug_line_cap: usize,
    debug_line_count: u32,
    total_opaque_quads: u64,
    total_foliage_quads: u64,
    total_flora_quads: u64,
    total_water_quads: u64,
    total_translucent_quads: u64,

    gpu_profiler: Option<GpuProfiler>,
    gpu_profiling_enabled: bool,
    last_rtgi_frame_time_bits: Option<u32>,
    last_brickmap_cpu_us: u32,

    egui_renderer: egui_wgpu::Renderer,

    raw_adapter_info: wgpu::AdapterInfo,
    pub adapter_info: AdapterSummary,
}

impl VoxRenderer {
    pub fn new(window: Arc<Window>, render_cfg: &RenderConfig) -> Result<Self, String> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let backends = if render_cfg.prefer_vulkan_backend {
            wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::PRIMARY | wgpu::Backends::GL
        } else {
            wgpu::Backends::PRIMARY | wgpu::Backends::GL
        };

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("No se pudo crear superficie wgpu: {e}"))?;

        let adapter = pick_best_adapter(&instance, &surface, render_cfg.prefer_vulkan_backend)?;
        let raw_adapter_info = adapter.get_info();
        let adapter_info = AdapterSummary {
            name: raw_adapter_info.name.clone(),
            backend: format!("{:?}", raw_adapter_info.backend),
            device_type: format!("{:?}", raw_adapter_info.device_type),
            driver: format!("{} ({})", raw_adapter_info.driver, raw_adapter_info.driver_info),
        };
        tracing::info!(
            "GPU seleccionada: {} | Backend: {} | Tipo: {} | Driver: {} | Preset recomendado: {:?}",
            adapter_info.name,
            adapter_info.backend,
            adapter_info.device_type,
            adapter_info.driver,
            recommended_preset_for_adapter(&raw_adapter_info),
        );

        // Request TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES (MSAA 2x) and optional TIMESTAMP_QUERY (GPU profiler)
        let adapter_features = adapter.features();
        let mut required_features =
            adapter_features & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let has_timestamp_query = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        if has_timestamp_query {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let hdr_feats = adapter.get_texture_format_features(HDR_FORMAT).flags;
        let depth_feats = adapter.get_texture_format_features(DEPTH_FORMAT).flags;
        let supported_msaa_2x = required_features
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && hdr_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2)
            && depth_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2);
        let supported_msaa_4x = hdr_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
            && depth_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4);

        let downlevel = adapter.get_downlevel_capabilities();
        let anisotropy_clamp = if downlevel
            .flags
            .contains(wgpu::DownlevelFlags::ANISOTROPIC_FILTERING)
        {
            8
        } else {
            1
        };

        let required_limits = safe_limits_for_adapter(&adapter);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vox_gpu_device"),
                required_features,
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Error al inicializar dispositivo GPU: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let surface_format = select_surface_format(&caps.formats);

        let available_present_modes = caps.present_modes.clone();
        let present_mode = select_present_mode(&available_present_modes, render_cfg.vsync);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let settings = GraphicsSettings {
            vsync: render_cfg.vsync,
            render_scale: render_cfg.render_scale,
            ..GraphicsSettings::default()
        }
        .sanitized();

        let active_msaa_samples =
            resolve_msaa_samples(settings.msaa_samples, supported_msaa_2x, supported_msaa_4x);

        // --- Uniformes globales por frame (Group 0) ---
        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_frame_uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_frame_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_frame_bg"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            }],
        });

        // --- Atlas PBR 83 capas mipmapped (Group 1 en voxel) ---
        let textures = create_voxel_textures_with_anisotropy(&device, &queue, anisotropy_clamp);
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_pbr_texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_pbr_texture_bg"),
            layout: &texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&textures.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&textures.pbr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&textures.sampler),
                },
            ],
        });

        // --- Origen individual por chunk (Group 2 en voxel, Group 1 en water) ---
        let chunk_origin_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vox_chunk_origin_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                }],
            });

        // --- Sistema de iluminación GPU Brickmap + Light Probes RTGI ---
        let lighting = LightingSystem::new(&device, &frame_layout);

        // --- Compose all modular naga_oil WGSL shaders ---
        let composed_shaders = compose_all_shaders(false)?;

        // --- Pre-allocated buffers for Unit Cube, Mobs (4,096), Particles (16,384), Viewmodel & Crack ---
        let unit_cube_verts = build_unit_cube_vertices();
        let unit_cube_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_unit_cube_vb"),
            contents: bytemuck::cast_slice(&unit_cube_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mob_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_mob_instances_vb"),
            size: (MAX_MOB_INSTANCES * std::mem::size_of::<MobBoxInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particle_instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_particle_instances_vb"),
            size: (MAX_PARTICLE_INSTANCES * std::mem::size_of::<ParticleInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let viewmodel_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_viewmodel_uniforms"),
            contents: bytemuck::bytes_of(&ViewmodelUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let break_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_break_overlay_uniforms"),
            contents: bytemuck::bytes_of(&BreakUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let mobs_aux_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_mobs_aux_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let mobs_aux_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_mobs_aux_bg"),
            layout: &mobs_aux_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: viewmodel_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: break_uniform_buf.as_entire_binding(),
                },
            ],
        });
        let post_water_pipelines = create_post_water_pipelines(
            &device,
            &composed_shaders,
            &frame_layout,
            &texture_layout,
            &chunk_origin_layout,
            &lighting.fragment_layout,
            &mobs_aux_layout,
        );

        // --- Sampler lineal clamp-to-edge para agua, bloom y post-proceso ---
        let linear_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vox_linear_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // --- Layouts y pipelines auxiliares (Depth Resolve, Water, Bloom, Post) ---
        let depth_resolve_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vox_depth_resolve_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: true,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let depth_resolve_pipeline =
            create_depth_resolve_pipeline(&device, &composed_shaders, &depth_resolve_layout);

        let water_scene_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vox_water_scene_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let water_pipeline = create_water_pipeline(
            &device,
            &composed_shaders,
            &frame_layout,
            &chunk_origin_layout,
            &water_scene_layout,
            &lighting.fragment_layout,
        );

        let volumetric_depth_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vox_volumetric_depth_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let volumetric_pipeline = create_volumetric_pipeline(
            &device,
            &composed_shaders,
            &frame_layout,
            &lighting.fragment_layout,
            &volumetric_depth_layout,
        );

        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_bloom_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let (bloom_prefilter_pipeline, bloom_downsample_pipeline, bloom_upsample_pipeline) =
            create_bloom_pipelines(&device, &composed_shaders, &bloom_layout);

        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_post_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let (rw, rh) = scaled_dimensions(width, height, settings.render_scale);
        let post_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_post_uniforms"),
            contents: bytemuck::bytes_of(&PostUniforms {
                bloom_intensity: settings.bloom_intensity,
                exposure: 0.98,
                vignette: 0.12,
                output_is_srgb: if surface_format.is_srgb() { 1.0 } else { 0.0 },
                volumetric_intensity: 0.0,
                vol_texel_x: 1.0 / (rw / 2).max(1) as f32,
                vol_texel_y: 1.0 / (rh / 2).max(1) as f32,
                sharpen_strength: if settings.taa_sharpen { 0.28 } else { 0.0 },
                scene_texel_x: 1.0 / rw.max(1) as f32,
                scene_texel_y: 1.0 / rh.max(1) as f32,
                underwater_kind: 0.0,
                underwater_depth: 0.0,
                time_sec: 0.0,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let post_pipeline =
            create_post_pipeline(&device, &composed_shaders, surface_format, &post_layout);

        let msaa_pipelines = create_msaa_pipelines(
            &device,
            &composed_shaders,
            active_msaa_samples,
            &frame_layout,
            &texture_layout,
            &chunk_origin_layout,
            &lighting.fragment_layout,
            &mobs_aux_layout,
        );

        let targets = create_render_targets(
            &device,
            rw,
            rh,
            active_msaa_samples,
            &linear_clamp_sampler,
            &depth_resolve_layout,
            &water_scene_layout,
            &volumetric_depth_layout,
            &bloom_layout,
            &post_layout,
            &post_uniform_buf,
        );

        let gpu_profiler = if has_timestamp_query {
            Some(GpuProfiler::new(&device, &queue))
        } else {
            None
        };

        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, true);

        Ok(Self {
            surface,
            device,
            queue,
            surface_config,
            available_present_modes,
            supported_msaa_2x,
            supported_msaa_4x,
            settings,
            active_msaa_samples,
            active_dimension: DimensionId::Overworld,
            weather_state: WeatherState::default(),
            underwater_kind: 0,
            underwater_depth: 0.0,
            composed_shaders,
            frame_uniform_buf,
            frame_layout,
            frame_bind_group,
            textures,
            texture_layout,
            texture_bind_group,
            chunk_origin_layout,
            lighting,
            unit_cube_vb,
            mob_instance_buf,
            mob_count: 0,
            particle_instance_buf,
            particle_count: 0,
            mobs_aux_layout,
            mobs_aux_bind_group,
            viewmodel_uniform_buf,
            break_uniform_buf,
            viewmodel: None,
            break_progress: None,
            post_water_pipelines,
            linear_clamp_sampler,
            depth_resolve_layout,
            depth_resolve_pipeline,
            water_scene_layout,
            water_pipeline,
            volumetric_depth_layout,
            volumetric_pipeline,
            bloom_layout,
            bloom_prefilter_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            post_layout,
            post_uniform_buf,
            post_pipeline,
            msaa_pipelines,
            targets,
            chunks: Vec::new(),
            chunk_indices: HashMap::new(),
            visible_chunks_scratch: Vec::with_capacity(512),
            cloud_mesh: None,
            debug_line_buf: None,
            debug_line_cap: 0,
            debug_line_count: 0,
            total_opaque_quads: 0,
            total_foliage_quads: 0,
            total_flora_quads: 0,
            total_water_quads: 0,
            total_translucent_quads: 0,
            gpu_profiler,
            gpu_profiling_enabled: false,
            last_rtgi_frame_time_bits: None,
            last_brickmap_cpu_us: 0,
            egui_renderer,
            raw_adapter_info,
            adapter_info,
        })
    }

    pub fn raw_adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.raw_adapter_info
    }

    pub fn recommended_preset(&self) -> GraphicsPreset {
        recommended_preset_for_adapter(&self.raw_adapter_info)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_config.format
    }

    pub fn surface_size(&self) -> (u32, u32) {
        (self.surface_config.width, self.surface_config.height)
    }

    pub fn active_msaa_samples(&self) -> u32 {
        self.active_msaa_samples
    }

    pub fn settings(&self) -> &GraphicsSettings {
        &self.settings
    }

    pub fn aspect(&self) -> f32 {
        self.surface_config.width as f32 / self.surface_config.height.max(1) as f32
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.rebuild_targets();
    }

    /// Aplica `GraphicsSettings` en vivo (MSAA, VSync, Render Scale, RT Shadows, RTGI, Bloom, Water Quality)
    /// reconstruyendo únicamente los recursos GPU que cambiaron, sin reiniciar el juego.
    pub fn apply_settings(&mut self, new_settings: &GraphicsSettings) {
        let sanitized = new_settings.clone().sanitized();
        let new_msaa = resolve_msaa_samples(
            sanitized.msaa_samples,
            self.supported_msaa_2x,
            self.supported_msaa_4x,
        );
        let msaa_changed = new_msaa != self.active_msaa_samples;
        let scale_changed = (sanitized.render_scale - self.settings.render_scale).abs() > 1e-3;
        let vsync_changed = sanitized.vsync != self.settings.vsync;
        let gi_toggled_on = sanitized.probe_gi_enabled && !self.settings.probe_gi_enabled;

        self.settings = sanitized;
        self.active_msaa_samples = new_msaa;

        if vsync_changed {
            self.surface_config.present_mode =
                select_present_mode(&self.available_present_modes, self.settings.vsync);
            self.surface.configure(&self.device, &self.surface_config);
        }

        if msaa_changed {
            self.msaa_pipelines = create_msaa_pipelines(
                &self.device,
                &self.composed_shaders,
                self.active_msaa_samples,
                &self.frame_layout,
                &self.texture_layout,
                &self.chunk_origin_layout,
                &self.lighting.fragment_layout,
                &self.mobs_aux_layout,
            );
        }

        if msaa_changed || scale_changed {
            self.rebuild_targets();
        }

        if gi_toggled_on {
            self.lighting.invalidate_all_probes();
        }
    }

    fn rebuild_targets(&mut self) {
        let (rw, rh) = scaled_dimensions(
            self.surface_config.width,
            self.surface_config.height,
            self.settings.render_scale,
        );
        self.targets = create_render_targets(
            &self.device,
            rw,
            rh,
            self.active_msaa_samples,
            &self.linear_clamp_sampler,
            &self.depth_resolve_layout,
            &self.water_scene_layout,
            &self.volumetric_depth_layout,
            &self.bloom_layout,
            &self.post_layout,
            &self.post_uniform_buf,
        );
    }

    /// Sets the active rendering dimension (`Overworld`, `Aetherium`, `Umbra`).
    /// Automatically invalidates RTGI probes when switching dimensions.
    pub fn set_dimension(&mut self, dim: DimensionId) {
        if self.active_dimension != dim {
            self.active_dimension = dim;
            self.lighting.invalidate_all_probes();
            self.last_rtgi_frame_time_bits = None;
        }
    }

    /// Returns the currently active rendering dimension.
    pub fn active_dimension(&self) -> DimensionId {
        self.active_dimension
    }

    /// Updates the dynamic weather state (`Clear`, `Overcast`, `Rain`, `Thunderstorm`, `Snow`, `Sandstorm`).
    pub fn set_weather(&mut self, weather: WeatherState) {
        self.weather_state = weather.sanitized();
    }

    /// Returns the current weather state applied to atmosphere, wetness, water ripples & fog.
    pub fn weather_state(&self) -> WeatherState {
        self.weather_state
    }

    /// Sets the camera underwater immersion state (`0 = dry`, `1 = clear water`, `2 = swamp water`)
    /// and approximate eye depth below the water surface in meters.
    pub fn set_underwater_state(&mut self, submerged_kind: u8, eye_depth: f32) {
        self.underwater_kind = submerged_kind.min(2);
        self.underwater_depth = if self.underwater_kind > 0 {
            eye_depth.clamp(0.0, 64.0)
        } else {
            0.0
        };
    }

    /// Returns the current `(underwater_kind, eye_depth_m)` immersion state.
    pub fn underwater_state(&self) -> (u8, f32) {
        (self.underwater_kind, self.underwater_depth)
    }

    /// Enables or disables Vulkan `TIMESTAMP_QUERY` GPU stage profiling (default `false`).
    /// When disabled, ALL timestamp query acquires, writes, resolves, staging copies, `map_async`,
    /// and `device.poll` calls are completely skipped for zero per-frame overhead.
    pub fn set_gpu_profiling_enabled(&mut self, enabled: bool) {
        self.gpu_profiling_enabled = enabled;
    }

    /// Returns `true` if GPU `TIMESTAMP_QUERY` stage profiling is currently enabled.
    pub fn gpu_profiling_enabled(&self) -> bool {
        self.gpu_profiling_enabled
    }

    /// Returns `true` if GPU `TIMESTAMP_QUERY` profiling is supported on this adapter.
    pub fn gpu_timestamps_supported(&self) -> bool {
        self.gpu_profiler.is_some()
    }

    /// Live `F5` shader hot-reload: reads WGSL modules from `crates/vox-render/src/shaders/` on disk
    /// (falling back to embedded `include_str!` if absent), composes with `naga_oil`, builds ALL
    /// pipelines inside a `wgpu::ErrorFilter::Validation` error scope, and ONLY swaps active
    /// pipelines if ALL succeed (zero crash on WGSL errors!).
    pub fn reload_shaders(&mut self) -> Result<usize, String> {
        let new_shaders = compose_all_shaders(true)?;

        self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let new_msaa = create_msaa_pipelines(
            &self.device,
            &new_shaders,
            self.active_msaa_samples,
            &self.frame_layout,
            &self.texture_layout,
            &self.chunk_origin_layout,
            &self.lighting.fragment_layout,
            &self.mobs_aux_layout,
        );
        let new_post_water = create_post_water_pipelines(
            &self.device,
            &new_shaders,
            &self.frame_layout,
            &self.texture_layout,
            &self.chunk_origin_layout,
            &self.lighting.fragment_layout,
            &self.mobs_aux_layout,
        );
        let new_depth_resolve =
            create_depth_resolve_pipeline(&self.device, &new_shaders, &self.depth_resolve_layout);
        let new_water = create_water_pipeline(
            &self.device,
            &new_shaders,
            &self.frame_layout,
            &self.chunk_origin_layout,
            &self.water_scene_layout,
            &self.lighting.fragment_layout,
        );
        let new_volumetric = create_volumetric_pipeline(
            &self.device,
            &new_shaders,
            &self.frame_layout,
            &self.lighting.fragment_layout,
            &self.volumetric_depth_layout,
        );
        let (new_bloom_pre, new_bloom_down, new_bloom_up) =
            create_bloom_pipelines(&self.device, &new_shaders, &self.bloom_layout);
        let new_post = create_post_pipeline(
            &self.device,
            &new_shaders,
            self.surface_config.format,
            &self.post_layout,
        );
        let new_rtgi = self.lighting.build_compute_pipeline(
            &self.device,
            &self.frame_layout,
            &new_shaders.rtgi_probes,
        );

        let val_err = pollster::block_on(self.device.pop_error_scope());
        let int_err = pollster::block_on(self.device.pop_error_scope());
        if let Some(err) = val_err {
            return Err(format!("GPU validation error during shader reload: {err}"));
        }
        if let Some(err) = int_err {
            return Err(format!("GPU internal error during shader reload: {err}"));
        }

        // All pipelines compiled & validated cleanly — swap atomically!
        self.msaa_pipelines = new_msaa;
        self.post_water_pipelines = new_post_water;
        self.depth_resolve_pipeline = new_depth_resolve;
        self.water_pipeline = new_water;
        self.volumetric_pipeline = new_volumetric;
        self.bloom_prefilter_pipeline = new_bloom_pre;
        self.bloom_downsample_pipeline = new_bloom_down;
        self.bloom_upsample_pipeline = new_bloom_up;
        self.post_pipeline = new_post;
        self.lighting.replace_compute_pipeline(new_rtgi);
        self.composed_shaders = new_shaders;

        Ok(ComposedShaderSet::SHADER_COUNT)
    }

    /// Scans `override_dir` for `<tile_slug>.png` external texture pack overrides (strict path
    /// containment, <= 256 KB, <= 256×256) and updates the GPU albedo atlas + 5-level mip chains.
    pub fn load_texture_overrides(&mut self, override_dir: &Path) -> usize {
        apply_texture_overrides_to_gpu(&self.queue, &self.textures, override_dir)
    }

    /// Updates the GPU instanced 3D particles buffer (up to `MAX_PARTICLE_INSTANCES = 16,384`).
    pub fn set_particles(&mut self, particles: &[ParticleInstance]) {
        let count = particles.len().min(MAX_PARTICLE_INSTANCES);
        if count > 0 {
            self.queue.write_buffer(
                &self.particle_instance_buf,
                0,
                bytemuck::cast_slice(&particles[..count]),
            );
        }
        self.particle_count = count as u32;
    }

    /// Updates the GPU instanced articulated 3D voxel mobs buffer (up to `MAX_MOB_INSTANCES = 4,096`).
    pub fn set_mob_instances(&mut self, instances: &[MobBoxInstance]) {
        let count = instances.len().min(MAX_MOB_INSTANCES);
        if count > 0 {
            self.queue.write_buffer(
                &self.mob_instance_buf,
                0,
                bytemuck::cast_slice(&instances[..count]),
            );
        }
        self.mob_count = count as u32;
    }

    /// Sets the first-person held-block viewmodel state rendered in the bottom-right corner.
    pub fn set_viewmodel(&mut self, vm: Option<ViewmodelState>) {
        self.viewmodel = vm;
    }

    /// Sets the block-breaking crack overlay (`Some(([x, y, z], progress))` with `progress in 0.0..=1.0`).
    pub fn set_break_progress(&mut self, state: Option<([i32; 3], f32)>) {
        self.break_progress = state.map(|(p, prog)| (p, prog.clamp(0.0, 1.0)));
    }

    /// Frees/clears all chunk GPU meshes, brickmap state, RTGI probes, mobs, particles, and overlays
    /// cleanly for instant leak-free dimension or world switching.
    pub fn clear_world_chunks(&mut self) {
        self.clear_chunks();
        self.lighting.reset_for_world_switch(&self.queue);
        self.last_rtgi_frame_time_bits = None;
        self.mob_count = 0;
        self.particle_count = 0;
        self.break_progress = None;
        self.clear_debug_lines();
    }

    /// Inserta o reemplaza un único chunk en VRAM a partir de slices sin reconstruir el resto del mundo.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_chunk_slices(
        &mut self,
        pos: ChunkPos,
        opaque_v: &[PackedVoxelVertex],
        opaque_i: &[u32],
        foliage_v: &[PackedVoxelVertex],
        foliage_i: &[u32],
        flora_v: &[PackedVoxelVertex],
        flora_i: &[u32],
        water_v: &[PackedVoxelVertex],
        water_i: &[u32],
    ) {
        self.upsert_chunk_slices_v4(
            pos,
            opaque_v,
            opaque_i,
            foliage_v,
            foliage_i,
            flora_v,
            flora_i,
            water_v,
            water_i,
            &[],
            &[],
        );
    }

    /// Inserta o reemplaza un único chunk en VRAM incluyendo la pasada `translucent` (vidrios y portales).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_chunk_slices_v4(
        &mut self,
        pos: ChunkPos,
        opaque_v: &[PackedVoxelVertex],
        opaque_i: &[u32],
        foliage_v: &[PackedVoxelVertex],
        foliage_i: &[u32],
        flora_v: &[PackedVoxelVertex],
        flora_i: &[u32],
        water_v: &[PackedVoxelVertex],
        water_i: &[u32],
        translucent_v: &[PackedVoxelVertex],
        translucent_i: &[u32],
    ) {
        self.remove_chunk(pos);

        if opaque_i.is_empty()
            && foliage_i.is_empty()
            && flora_i.is_empty()
            && water_i.is_empty()
            && translucent_i.is_empty()
        {
            return;
        }

        let origin: [f32; 4] = [
            (pos.0.x * CHUNK_SIZE as i32) as f32,
            (pos.0.y * CHUNK_SIZE as i32) as f32,
            (pos.0.z * CHUNK_SIZE as i32) as f32,
            0.0,
        ];
        let origin_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_chunk_origin"),
                contents: bytemuck::bytes_of(&origin),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let origin_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_chunk_origin_bg"),
            layout: &self.chunk_origin_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: origin_buf.as_entire_binding(),
            }],
        });

        let opaque = if !opaque_i.is_empty() {
            let m = upload_voxel_mesh(&self.device, opaque_v, opaque_i);
            self.total_opaque_quads += m.quad_count;
            Some(m)
        } else {
            None
        };

        let foliage = if !foliage_i.is_empty() {
            let m = upload_voxel_mesh(&self.device, foliage_v, foliage_i);
            self.total_foliage_quads += m.quad_count;
            Some(m)
        } else {
            None
        };

        let flora = if !flora_i.is_empty() {
            let m = upload_voxel_mesh(&self.device, flora_v, flora_i);
            self.total_flora_quads += m.quad_count;
            Some(m)
        } else {
            None
        };

        let water = if !water_i.is_empty() {
            let m = upload_voxel_mesh(&self.device, water_v, water_i);
            self.total_water_quads += m.quad_count;
            Some(m)
        } else {
            None
        };

        let translucent = if !translucent_i.is_empty() {
            let m = upload_voxel_mesh(&self.device, translucent_v, translucent_i);
            self.total_translucent_quads += m.quad_count;
            Some(m)
        } else {
            None
        };

        let idx = self.chunks.len();
        self.chunks.push(GpuChunk {
            pos,
            _origin_buf: origin_buf,
            origin_bg,
            opaque,
            foliage,
            flora,
            water,
            translucent,
        });
        self.chunk_indices.insert(pos, idx);
    }

    /// Inserta o reemplaza un chunk usando directamente `vox_voxel::mesher::ChunkMesh` (incluyendo `translucent`).
    pub fn upsert_chunk(&mut self, pos: ChunkPos, mesh: &ChunkMesh) {
        self.upsert_chunk_slices_v4(
            pos,
            &mesh.opaque.vertices,
            &mesh.opaque.indices,
            &mesh.foliage.vertices,
            &mesh.foliage.indices,
            &mesh.flora.vertices,
            &mesh.flora.indices,
            &mesh.water.vertices,
            &mesh.water.indices,
            &mesh.translucent.vertices,
            &mesh.translucent.indices,
        );
    }

    /// Elimina un chunk de VRAM en O(1) actualizando los contadores de quads.
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> bool {
        if let Some(idx) = self.chunk_indices.remove(&pos) {
            let old = self.chunks.swap_remove(idx);
            if idx < self.chunks.len() {
                let moved_pos = self.chunks[idx].pos;
                self.chunk_indices.insert(moved_pos, idx);
            }
            if let Some(m) = old.opaque {
                self.total_opaque_quads = self.total_opaque_quads.saturating_sub(m.quad_count);
            }
            if let Some(m) = old.foliage {
                self.total_foliage_quads = self.total_foliage_quads.saturating_sub(m.quad_count);
            }
            if let Some(m) = old.flora {
                self.total_flora_quads = self.total_flora_quads.saturating_sub(m.quad_count);
            }
            if let Some(m) = old.water {
                self.total_water_quads = self.total_water_quads.saturating_sub(m.quad_count);
            }
            if let Some(m) = old.translucent {
                self.total_translucent_quads =
                    self.total_translucent_quads.saturating_sub(m.quad_count);
            }
            true
        } else {
            false
        }
    }

    /// Vacía todos los chunks cargados en VRAM.
    pub fn clear_chunks(&mut self) {
        self.chunks.clear();
        self.chunk_indices.clear();
        self.visible_chunks_scratch.clear();
        self.total_opaque_quads = 0;
        self.total_foliage_quads = 0;
        self.total_flora_quads = 0;
        self.total_water_quads = 0;
        self.total_translucent_quads = 0;
    }

    /// Sube en lote un slice de chunks (API retrocompatible con Hito 1).
    pub fn upload_chunks(&mut self, chunk_meshes: &[(ChunkPos, ChunkMesh)]) {
        self.clear_chunks();
        for (pos, mesh) in chunk_meshes {
            self.upsert_chunk(*pos, mesh);
        }
    }

    /// Sube el GPU Brickmap usando el tipo `BrickmapUploadData`.
    pub fn upload_brickmap(&mut self, data: &BrickmapUploadData<'_>) {
        let t0 = Instant::now();
        self.lighting.upload_brickmap(&self.device, &self.queue, data);
        self.last_brickmap_cpu_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
    }

    /// Sube directamente un `vox_voxel::brickmap::GpuBrickmapVolume`.
    pub fn upload_brickmap_volume(&mut self, volume: &GpuBrickmapVolume) {
        let t0 = Instant::now();
        let lut: &[GpuMaterialEntry] = bytemuck::cast_slice(&volume.materials_lut);
        let data = BrickmapUploadData {
            origin_bricks: volume.header.origin_bricks,
            dims_bricks: volume.header.dims_bricks,
            brick_grid: &volume.brick_grid,
            brick_occupancy: &volume.brick_occupancy,
            brick_materials: &volume.brick_materials,
            materials_lut: lut,
        };
        self.lighting.upload_brickmap(&self.device, &self.queue, &data);
        self.last_brickmap_cpu_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
    }

    /// Sube el GPU Brickmap a partir de slices sin acoplar tipos entre crates.
    pub fn upload_brickmap_raw(
        &mut self,
        origin_bricks: [i32; 4],
        dims_bricks: [u32; 4],
        brick_grid: &[u32],
        brick_occupancy: &[u32],
        brick_materials: &[u32],
        materials_lut: &[[f32; 8]],
    ) {
        let lut: &[GpuMaterialEntry] = bytemuck::cast_slice(materials_lut);
        let data = BrickmapUploadData {
            origin_bricks,
            dims_bricks,
            brick_grid,
            brick_occupancy,
            brick_materials,
            materials_lut: lut,
        };
        self.lighting.upload_brickmap(&self.device, &self.queue, &data);
    }

    /// Parchea en O(1) una sola celda del GPU Brickmap (`brick_grid` + slot detallado opcional)
    /// sin re-subir el volumen completo.
    pub fn patch_brickmap_cell(
        &mut self,
        grid_index: usize,
        cell_value: u32,
        detailed_slot: Option<(u32, &[u32], &[u32])>,
        detailed_brick_count: Option<u32>,
    ) -> bool {
        self.lighting.patch_brickmap_cell(
            &self.queue,
            grid_index,
            cell_value,
            detailed_slot,
            detailed_brick_count,
        )
    }

    /// Parchea incrementalmente en GPU (~580 B en O(1)) el brick afectado tras `volume.patch_voxel(wx, wy, wz, id)`.
    /// Si el brickmap se recentró o los pools crecieron, cae automáticamente a `upload_brickmap_volume`.
    pub fn patch_brickmap_voxel(
        &mut self,
        volume: &GpuBrickmapVolume,
        world_pos: [i64; 3],
    ) -> bool {
        let origin = [
            volume.header.origin_bricks[0],
            volume.header.origin_bricks[1],
            volume.header.origin_bricks[2],
        ];
        if self.lighting.cached_origin_bricks() != Some(origin) {
            self.upload_brickmap_volume(volume);
            return true;
        }
        let b = BRICK_SIZE as i64;
        let gx = world_pos[0].div_euclid(b) - origin[0] as i64;
        let gy = world_pos[1].div_euclid(b) - origin[1] as i64;
        let gz = world_pos[2].div_euclid(b) - origin[2] as i64;
        if gx < 0
            || gx >= BRICKMAP_W as i64
            || gy < 0
            || gy >= BRICKMAP_H as i64
            || gz < 0
            || gz >= BRICKMAP_D as i64
        {
            return false;
        }
        let g_idx = GpuBrickmapVolume::grid_index(gx as usize, gy as usize, gz as usize);
        let cell_val = volume.brick_grid[g_idx];
        let detailed_slot = if cell_val != 0 && (cell_val & UNIFORM_BRICK_FLAG) == 0 {
            let slot = cell_val - 1;
            let occ_start = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
            let mat_start = (slot as usize) * MATERIAL_WORDS_PER_BRICK;
            let occ_end = occ_start + OCCUPANCY_WORDS_PER_BRICK;
            let mat_end = mat_start + MATERIAL_WORDS_PER_BRICK;
            if occ_end <= volume.brick_occupancy.len() && mat_end <= volume.brick_materials.len() {
                Some((
                    slot,
                    &volume.brick_occupancy[occ_start..occ_end],
                    &volume.brick_materials[mat_start..mat_end],
                ))
            } else {
                None
            }
        } else {
            None
        };

        if !self.lighting.patch_brickmap_cell(
            &self.queue,
            g_idx,
            cell_val,
            detailed_slot,
            Some(volume.header.dims_bricks[3]),
        ) {
            self.upload_brickmap_volume(volume);
        }
        true
    }

    /// Invalida localmente (`stale`) las Light Probes RTGI dentro de `radius` metros de `world_pos`.
    pub fn mark_probes_stale(&mut self, world_pos: Vec3, radius: f32) {
        self.lighting.mark_probes_stale(world_pos, radius);
    }

    /// Fuerza la actualización de toda la caché de Light Probes RTGI.
    pub fn invalidate_all_probes(&mut self) {
        self.lighting.invalidate_all_probes();
        self.last_rtgi_frame_time_bits = None;
    }

    /// Actualiza las líneas 3D de depuración/interacción (contorno de bloque y cuerda del gancho).
    /// Reutiliza un buffer GPU persistente `VERTEX | COPY_DST` (crecimiento amortizado, 0 alloc/destroy por frame).
    pub fn set_debug_lines(&mut self, lines: &[LineVertex]) {
        if lines.is_empty() {
            self.debug_line_count = 0;
            return;
        }
        if lines.len() > self.debug_line_cap || self.debug_line_buf.is_none() {
            let new_cap = lines.len().next_power_of_two().max(64);
            let byte_size = (new_cap * std::mem::size_of::<LineVertex>()) as u64;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vox_debug_lines_vb"),
                size: byte_size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.debug_line_buf = Some(buf);
            self.debug_line_cap = new_cap;
        }
        if let Some(buf) = &self.debug_line_buf {
            self.queue.write_buffer(buf, 0, bytemuck::cast_slice(lines));
        }
        self.debug_line_count = lines.len() as u32;
    }

    pub fn clear_debug_lines(&mut self) {
        self.debug_line_count = 0;
    }

    /// Construye y sube la malla de nubes voxelizadas macro (`16×16`).
    pub fn upload_clouds(&mut self, clouds: &[CloudVoxel]) {
        if clouds.is_empty() {
            self.cloud_mesh = None;
            return;
        }
        let mut vertices = Vec::with_capacity(clouds.len() * 24);
        let mut indices = Vec::with_capacity(clouds.len() * 36);

        for c in clouds {
            let [x0, y0, z0] = c.origin;
            let [sx, sy, sz] = c.size;
            let x1 = x0 + sx;
            let y1 = y0 + sy;
            let z1 = z0 + sz;

            let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
                ([[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], [1.0, 0.0, 0.0]),
                ([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0]),
                ([[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], [0.0, 1.0, 0.0]),
                ([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]),
                ([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]),
                ([[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], [0.0, 0.0, -1.0]),
            ];

            for (corners, normal) in faces {
                let base = vertices.len() as u32;
                for pos in corners {
                    vertices.push(CloudVertex { pos, normal });
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }

        let vb = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_cloud_vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let ib = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_cloud_ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
        self.cloud_mesh = Some(GpuMesh {
            vertex_buffer: vb,
            index_buffer: ib,
            index_count: indices.len() as u32,
            quad_count: (indices.len() / 6) as u64,
        });
    }

    /// Renderiza un frame al swapchain sin overlay egui (retrocompatible con Hito 1).
    pub fn render(
        &mut self,
        camera: &DualCamera,
        sun_dir: Vec3,
        time_sec: f32,
        fog_range: (f32, f32),
    ) -> Result<RenderStats, wgpu::SurfaceError> {
        self.render_frame(camera, sun_dir, time_sec, fog_range, None)
    }

    /// Renderiza un frame completo (RTGI + HDR MSAA + Agua Beer-Lambert + Bloom + AgX + `egui`) al swapchain.
    pub fn render_frame(
        &mut self,
        camera: &DualCamera,
        sun_dir: Vec3,
        time_sec: f32,
        fog_range: (f32, f32),
        egui_payload: Option<EguiRenderPayload<'_>>,
    ) -> Result<RenderStats, wgpu::SurfaceError> {
        let output = self.surface.get_current_texture()?;
        let color_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let (stats, freed_textures) = self.submit_frame_to_view(
            &color_view,
            camera,
            sun_dir,
            time_sec,
            fog_range,
            egui_payload,
            None,
        );
        output.present();
        for id in freed_textures {
            self.egui_renderer.free_texture(&id);
        }
        Ok(stats)
    }

    /// Renderiza el frame actual (con o sin overlay `egui`) en un render target offscreen,
    /// lee los píxeles de vuelta a CPU y guarda un PNG sRGB exacto (para `F2` y `--capture-shots`).
    pub fn capture_frame_png(
        &mut self,
        path: impl AsRef<Path>,
        camera: &DualCamera,
        sun_dir: Vec3,
        time_sec: f32,
        fog_range: (f32, f32),
        egui_payload: Option<EguiRenderPayload<'_>>,
    ) -> Result<RenderStats, String> {
        let width = self.surface_config.width.max(1);
        let height = self.surface_config.height.max(1);
        let format = self.surface_config.format;

        let capture_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox_capture_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let capture_view = capture_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_capture_staging"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let (stats, freed_textures) = self.submit_frame_to_view(
            &capture_view,
            camera,
            sun_dir,
            time_sec,
            fog_range,
            egui_payload,
            Some((&capture_tex, &staging_buf, padded_bytes_per_row, width, height)),
        );

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("Canal de captura PNG interrumpido: {e}"))?
            .map_err(|e| format!("Error al mapear buffer de captura PNG: {e:?}"))?;

        let mapped = slice.get_mapped_range();
        let is_bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        for row in 0..height as usize {
            let src_start = row * padded_bytes_per_row as usize;
            let dst_start = row * unpadded_bytes_per_row as usize;
            let src_row = &mapped[src_start..src_start + unpadded_bytes_per_row as usize];
            let dst_row = &mut rgba[dst_start..dst_start + unpadded_bytes_per_row as usize];
            if is_bgra {
                for (s, d) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                    d[3] = 255;
                }
            } else {
                dst_row.copy_from_slice(src_row);
                for d in dst_row.as_chunks_mut::<4>().0 {
                    d[3] = 255;
                }
            }
        }
        drop(mapped);
        staging_buf.unmap();

        for id in freed_textures {
            self.egui_renderer.free_texture(&id);
        }

        crate::write_rgba8_png(path, width, height, &rgba)
            .map_err(|e| format!("Error escribiendo captura PNG: {e}"))?;

        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_frame_to_view(
        &mut self,
        target_view: &wgpu::TextureView,
        camera: &DualCamera,
        sun_dir: Vec3,
        time_sec: f32,
        fog_range: (f32, f32),
        egui_payload: Option<EguiRenderPayload<'_>>,
        copy_out: Option<(&wgpu::Texture, &wgpu::Buffer, u32, u32, u32)>,
    ) -> (RenderStats, Vec<egui::TextureId>) {
        let is_capture = copy_out.is_some();
        let profiling_active = self.gpu_profiling_enabled && !is_capture;

        // Zero-overhead profiling gate: skip ALL Vulkan TIMESTAMP_QUERY poll/acquire/resolve/copy/map
        // work when GPU profiling is disabled (Low/High gameplay & --benchmark with F3 closed!) or during PNG capture.
        if profiling_active && let Some(profiler) = &mut self.gpu_profiler {
            profiler.poll_completed(&self.device);
        }
        let timer_slot = if profiling_active {
            self.gpu_profiler
                .as_mut()
                .and_then(GpuProfiler::acquire_slot_index)
        } else {
            None
        };
        let mut written_timer_mask: u32 = 0;

        let aspect = self.aspect();
        let (vp, inv_vp, eye) = camera.matrices(aspect);
        let sun = sun_dir.normalize();
        let is_iso = if camera.mode == CameraMode::Isometric { 1.0 } else { 0.0 };
        let uw_kind_f = if camera.mode == CameraMode::Isometric {
            0.0
        } else {
            self.underwater_kind as f32
        };
        let uw_depth_f = if uw_kind_f > 0.5 {
            self.underwater_depth
        } else {
            0.0
        };

        // Volumetric god-rays: strictly gated on `settings.volumetric_godrays` AND `rt_sun_shadows`
        // (guaranteed 0 cost on `Low` preset, Umbra vault, and when submerged underwater!)
        let volumetric_enabled = self.settings.volumetric_godrays
            && self.settings.rt_sun_shadows
            && self.active_dimension != DimensionId::Umbra
            && uw_kind_f < 0.5;
        let (vol_strength, vol_steps) = if !volumetric_enabled {
            (0.0, 0.0)
        } else if self.settings.rt_shadow_steps >= 192 {
            (1.15, 12.0)
        } else if self.settings.rt_shadow_steps >= 112 {
            (1.0, 10.0)
        } else {
            (0.85, 8.0)
        };

        let effective_fog_start = fog_range.0.max(40.0);
        let effective_fog_end = fog_range.1.max(effective_fog_start + 80.0);
        let weather = self.weather_state;

        let uniforms = FrameUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, time_sec],
            sun_dir: [sun.x, sun.y, sun.z, is_iso],
            fog_params: [
                effective_fog_start,
                effective_fog_end,
                aspect,
                self.settings.water_quality.as_u32() as f32,
            ],
            render_flags: [
                if self.settings.rt_sun_shadows { 1.0 } else { 0.0 },
                self.settings.rt_shadow_steps as f32,
                if self.settings.cloud_shadows { 1.0 } else { 0.0 },
                if self.settings.probe_gi_enabled { 1.0 } else { 0.0 },
            ],
            volumetric_params: [vol_strength, vol_steps, SEA_LEVEL as f32, CLOUD_LAYER_HEIGHT],
            weather_params: [
                weather.kind.as_u32() as f32,
                weather.intensity,
                weather.wetness,
                weather.lightning_flash,
            ],
            env_params: [
                self.active_dimension.index() as f32,
                weather.wind_strength,
                weather.fog_density,
                camera.fov_y_rad,
            ],
            underwater_params: [uw_kind_f, uw_depth_f, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let sharpen_strength = if self.settings.taa_sharpen { 0.28 } else { 0.0 };
        let post_uniforms = PostUniforms {
            bloom_intensity: self.settings.bloom_intensity,
            exposure: 0.98,
            vignette: 0.12,
            output_is_srgb: if self.surface_config.format.is_srgb() { 1.0 } else { 0.0 },
            volumetric_intensity: vol_strength,
            vol_texel_x: 1.0 / self.targets.volumetric_width.max(1) as f32,
            vol_texel_y: 1.0 / self.targets.volumetric_height.max(1) as f32,
            sharpen_strength,
            scene_texel_x: 1.0 / self.targets.width.max(1) as f32,
            scene_texel_y: 1.0 / self.targets.height.max(1) as f32,
            underwater_kind: uw_kind_f,
            underwater_depth: uw_depth_f,
            time_sec,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        self.queue
            .write_buffer(&self.post_uniform_buf, 0, bytemuck::bytes_of(&post_uniforms));

        // Update optional viewmodel and block-breaking crack uniforms
        let draw_viewmodel = camera.mode == CameraMode::FirstPerson
            && self
                .viewmodel
                .is_some_and(|vm| vm.visible && !vm.voxel.is_air());
        if let Some(vm) = self.viewmodel
            && draw_viewmodel
        {
            let vm_u = build_viewmodel_uniforms(vm, camera, aspect);
            self.queue
                .write_buffer(&self.viewmodel_uniform_buf, 0, bytemuck::bytes_of(&vm_u));
        }

        let draw_crack = self
            .break_progress
            .is_some_and(|(_, prog)| prog > 0.01);
        if let Some((pos, prog)) = self.break_progress
            && draw_crack
        {
            let br_u = BreakUniforms {
                block_pos_stage: [pos[0] as f32, pos[1] as f32, pos[2] as f32, prog],
            };
            self.queue
                .write_buffer(&self.break_uniform_buf, 0, bytemuck::bytes_of(&br_u));
        }

        // Frustum culling + strict front-to-back sorting by squared distance (reuses scratch Vec, 0 alloc/frame!)
        let frustum = Frustum::from_view_proj_reversed_z(vp);
        let chunk_half = CHUNK_SIZE as f32 * 0.5;
        let chunk_size_f = CHUNK_SIZE as f32;
        self.visible_chunks_scratch.clear();
        for (idx, c) in self.chunks.iter().enumerate() {
            if frustum.is_chunk_visible(c.pos) {
                let center = Vec3::new(
                    c.pos.0.x as f32 * chunk_size_f + chunk_half,
                    c.pos.0.y as f32 * chunk_size_f + chunk_half,
                    c.pos.0.z as f32 * chunk_size_f + chunk_half,
                );
                self.visible_chunks_scratch
                    .push((center.distance_squared(eye), idx));
            }
        }
        self.visible_chunks_scratch
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let mut drawn_quads: u64 = 0;
        let mut has_visible_water = false;
        let mut has_visible_flora = false;
        let mut has_visible_translucent = false;
        for &(_, idx) in &self.visible_chunks_scratch {
            let c = &self.chunks[idx];
            if let Some(m) = &c.opaque {
                drawn_quads += m.quad_count;
            }
            if let Some(m) = &c.foliage {
                drawn_quads += m.quad_count;
            }
            if let Some(m) = &c.flora {
                drawn_quads += m.quad_count;
                has_visible_flora = true;
            }
            if let Some(m) = &c.water {
                drawn_quads += m.quad_count;
                has_visible_water = true;
            }
            if let Some(m) = &c.translucent {
                drawn_quads += m.quad_count;
                has_visible_translucent = true;
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vox_frame_encoder"),
            });

        // 0. Compute Shader: World-Space Cached Light Probes RTGI (0 cost when disabled!)
        // When `capture_frame_png` (F2) runs in the exact same frame as `render_frame`, skip redundant probe advance!
        let time_bits = time_sec.to_bits();
        let skip_redundant_rtgi = is_capture
            && self.last_rtgi_frame_time_bits == Some(time_bits)
            && self.lighting.is_probe_grid_ready();
        let probes_updated = if skip_redundant_rtgi {
            0
        } else {
            let rtgi_ts = if timer_slot.is_some()
                && self.settings.probe_gi_enabled
                && self.lighting.is_brickmap_valid()
            {
                self.gpu_profiler
                    .as_ref()
                    .map(|p| wgpu::ComputePassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    })
            } else {
                None
            };
            let updated = self.lighting.update_and_dispatch_with_timestamps(
                &self.queue,
                &mut encoder,
                &self.frame_bind_group,
                camera.position,
                sun,
                self.settings.probe_gi_enabled,
                self.settings.probe_updates_per_frame,
                rtgi_ts,
            );
            if self.settings.probe_gi_enabled && self.lighting.is_brickmap_valid() {
                self.last_rtgi_frame_time_bits = Some(time_bits);
            }
            if updated > 0 && timer_slot.is_some() {
                written_timer_mask |= 1u32 << 0;
            }
            updated
        };

        // 1. Depth-Only Pre-Pass (ONLY when RT sun shadows or RTGI probes are active!)
        // Skipped completely on `Low` preset so opaque + foliage render in ONE pass with half the draw calls & vertex work!
        let run_depth_prepass = self.settings.rt_sun_shadows || self.settings.probe_gi_enabled;
        if run_depth_prepass {
            let depth_ts = if timer_slot.is_some() {
                self.gpu_profiler.as_ref().map(|p| {
                    written_timer_mask |= 1u32 << 1;
                    wgpu::RenderPassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    }
                })
            } else {
                None
            };
            let mut zpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox_depth_prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: depth_ts,
                occlusion_query_set: None,
            });
            zpass.set_pipeline(&self.msaa_pipelines.depth_prepass);
            zpass.set_bind_group(0, &self.frame_bind_group, &[]);
            for &(_, idx) in &self.visible_chunks_scratch {
                let chunk = &self.chunks[idx];
                if let Some(mesh) = &chunk.opaque {
                    zpass.set_bind_group(1, &chunk.origin_bg, &[]);
                    zpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    zpass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    zpass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            for &(_, idx) in &self.visible_chunks_scratch {
                let chunk = &self.chunks[idx];
                if let Some(mesh) = &chunk.foliage {
                    zpass.set_bind_group(1, &chunk.origin_bg, &[]);
                    zpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    zpass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    zpass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }

        let use_low_water_fast_path =
            has_visible_water && self.settings.water_quality == WaterQuality::Low;
        let need_refractive_water = has_visible_water && !use_low_water_fast_path;

        // 2. Main HDR MSAA Pass (`LoadOp::Load` when depth pre-pass ran, `LoadOp::Clear(0.0)` on Low single-pass!)
        {
            let (color_view, resolve_target) = match &self.targets.hdr_msaa_view {
                Some(msaa_v) => (msaa_v, Some(&self.targets.hdr_resolved_view)),
                None => (&self.targets.hdr_resolved_view, None),
            };
            let main_ts = if timer_slot.is_some() {
                self.gpu_profiler.as_ref().map(|p| {
                    written_timer_mask |= 1u32 << 2;
                    wgpu::RenderPassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(4),
                        end_of_pass_write_index: Some(5),
                    }
                })
            } else {
                None
            };

            let depth_load = if run_depth_prepass {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(0.0)
            };

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox_hdr_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.01,
                            g: 0.02,
                            b: 0.05,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: depth_load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: main_ts,
                occlusion_query_set: None,
            });

            // 2a. Opaque terrain + interior foliage PBR (`Equal` w/ prepass, `GreaterEqual` + depth write on Low!)
            if run_depth_prepass {
                pass.set_pipeline(&self.msaa_pipelines.voxel);
            } else {
                pass.set_pipeline(&self.msaa_pipelines.voxel_no_prepass);
            }
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, &self.texture_bind_group, &[]);
            pass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
            for &(_, idx) in &self.visible_chunks_scratch {
                let chunk = &self.chunks[idx];
                if let Some(mesh) = &chunk.opaque {
                    pass.set_bind_group(2, &chunk.origin_bg, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            for &(_, idx) in &self.visible_chunks_scratch {
                let chunk = &self.chunks[idx];
                if let Some(mesh) = &chunk.foliage {
                    pass.set_bind_group(2, &chunk.origin_bg, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }

            // 2a-bis. Cross flora & exterior feathery leaf tufts (alpha-cutout, double-sided)
            if has_visible_flora {
                pass.set_pipeline(&self.msaa_pipelines.flora);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &self.texture_bind_group, &[]);
                pass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
                for &(_, idx) in &self.visible_chunks_scratch {
                    let chunk = &self.chunks[idx];
                    if let Some(mesh) = &chunk.flora {
                        pass.set_bind_group(2, &chunk.origin_bg, &[]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
            }

            // 2a-ter. Articulated 3D Voxel Mobs (GPU instanced unit cubes, depth write ON)
            if self.mob_count > 0 {
                pass.set_pipeline(&self.msaa_pipelines.mobs);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &self.lighting.fragment_bind_group, &[]);
                pass.set_vertex_buffer(0, self.unit_cube_vb.slice(..));
                pass.set_vertex_buffer(1, self.mob_instance_buf.slice(..));
                pass.draw(0..36, 0..self.mob_count);
            }

            // 2b. Unified 3-Dimension / 6-Weather Physical Sky (`z = 0.0`, `Equal`)
            pass.set_pipeline(&self.msaa_pipelines.sky);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.draw(0..3, 0..1);

            // 2c. Macro 16×16 voxel clouds (hidden in Isometric, Umbra & underwater; drawn before water_low)
            if camera.mode == CameraMode::FirstPerson
                && self.active_dimension != DimensionId::Umbra
                && uw_kind_f < 0.5
                && let Some(clouds) = &self.cloud_mesh
            {
                pass.set_pipeline(&self.msaa_pipelines.cloud);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, clouds.vertex_buffer.slice(..));
                pass.set_index_buffer(clouds.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..clouds.index_count, 0, 0..1);
            }

            // 2d. Ultra-fast Low quality water (0 depth resolve, 0 scene copies, 0 DDA; writes depth!)
            if use_low_water_fast_path {
                pass.set_pipeline(&self.msaa_pipelines.water_low);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                for &(_, idx) in &self.visible_chunks_scratch {
                    let chunk = &self.chunks[idx];
                    if let Some(mesh) = &chunk.water {
                        pass.set_bind_group(1, &chunk.origin_bg, &[]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
            }

            // When refractive water is NOT running this frame (Low preset or dry scene with 0 visible water),
            // draw translucent glass/portals, break cracks, lines, particles, and folded viewmodel right here!
            // When refractive water IS active, these run AFTER water in Pass 3b so they render IN FRONT of water
            // and are NEVER refracted as seabed!
            if !need_refractive_water {
                if has_visible_translucent {
                    pass.set_pipeline(&self.msaa_pipelines.translucent);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.set_bind_group(1, &self.texture_bind_group, &[]);
                    pass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
                    for &(_, idx) in self.visible_chunks_scratch.iter().rev() {
                        let chunk = &self.chunks[idx];
                        if let Some(mesh) = &chunk.translucent {
                            pass.set_bind_group(2, &chunk.origin_bg, &[]);
                            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                            pass.set_index_buffer(
                                mesh.index_buffer.slice(..),
                                wgpu::IndexFormat::Uint32,
                            );
                            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                }

                if draw_crack {
                    pass.set_pipeline(&self.msaa_pipelines.crack);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.set_bind_group(1, &self.lighting.fragment_bind_group, &[]);
                    pass.set_bind_group(2, &self.texture_bind_group, &[]);
                    pass.set_bind_group(3, &self.mobs_aux_bind_group, &[]);
                    pass.set_vertex_buffer(0, self.unit_cube_vb.slice(..));
                    pass.draw(0..36, 0..1);
                }

                if let Some(line_buf) = &self.debug_line_buf
                    && self.debug_line_count >= 2
                {
                    let byte_len =
                        (self.debug_line_count as u64) * (std::mem::size_of::<LineVertex>() as u64);
                    pass.set_pipeline(&self.msaa_pipelines.lines);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.set_vertex_buffer(0, line_buf.slice(..byte_len));
                    pass.draw(0..self.debug_line_count, 0..1);
                }

                if self.particle_count > 0 {
                    pass.set_pipeline(&self.msaa_pipelines.particles);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.set_vertex_buffer(0, self.particle_instance_buf.slice(..));
                    pass.draw(0..6, 0..self.particle_count);
                }

                if draw_viewmodel {
                    pass.set_pipeline(&self.msaa_pipelines.viewmodel);
                    pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    pass.set_bind_group(1, &self.lighting.fragment_bind_group, &[]);
                    pass.set_bind_group(2, &self.texture_bind_group, &[]);
                    pass.set_bind_group(3, &self.mobs_aux_bind_group, &[]);
                    pass.set_vertex_buffer(0, self.unit_cube_vb.slice(..));
                    pass.draw(0..36, 0..1);
                }
            }
        }

        // 3a. Shared Depth Resolve (only when MSAA > 1 and refractive water or volumetrics active!)
        if self.targets.msaa_samples > 1
            && (need_refractive_water || volumetric_enabled)
            && let (Some(resolved_view), Some(resolve_bg)) = (
                &self.targets.resolved_depth_view,
                &self.targets.depth_resolve_bg,
            )
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox_depth_resolve_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: resolved_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.depth_resolve_pipeline);
            rpass.set_bind_group(0, resolve_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // 3b. Snapshot + Next-Gen Refractive Water + Post-Water Overlays (Translucent/Cracks/Lines/Particles/Viewmodel)
        if need_refractive_water {
            let extent = wgpu::Extent3d {
                width: self.targets.width,
                height: self.targets.height,
                depth_or_array_layers: 1,
            };

            encoder.copy_texture_to_texture(
                self.targets.hdr_resolved_tex.as_image_copy(),
                self.targets.hdr_scene_copy_tex.as_image_copy(),
                extent,
            );

            if let Some(resolved_tex) = &self.targets.resolved_depth_tex {
                encoder.copy_texture_to_texture(
                    resolved_tex.as_image_copy(),
                    self.targets.scene_depth_copy_tex.as_image_copy(),
                    extent,
                );
            } else {
                encoder.copy_texture_to_texture(
                    self.targets.depth_tex.as_image_copy(),
                    self.targets.scene_depth_copy_tex.as_image_copy(),
                    extent,
                );
            }

            let water_depth_view = self
                .targets
                .resolved_depth_view
                .as_ref()
                .unwrap_or(&self.targets.depth_view);

            let water_ts = if timer_slot.is_some() {
                self.gpu_profiler.as_ref().map(|p| {
                    written_timer_mask |= 1u32 << 3;
                    wgpu::RenderPassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(6),
                        end_of_pass_write_index: Some(7),
                    }
                })
            } else {
                None
            };

            let mut wpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox_water_refractive_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_resolved_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: water_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: water_ts,
                occlusion_query_set: None,
            });

            // 3b-1. Refractive water (writes water depth into `water_depth_view`!)
            wpass.set_pipeline(&self.water_pipeline);
            wpass.set_bind_group(0, &self.frame_bind_group, &[]);
            wpass.set_bind_group(2, &self.targets.water_scene_bg, &[]);
            wpass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
            for &(_, idx) in &self.visible_chunks_scratch {
                let chunk = &self.chunks[idx];
                if let Some(mesh) = &chunk.water {
                    wpass.set_bind_group(1, &chunk.origin_bg, &[]);
                    wpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    wpass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    wpass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }

            // 3b-2. Translucent glass & animated swirling portals AFTER water (depth test ON against scene+water, write OFF!)
            if has_visible_translucent {
                wpass.set_pipeline(&self.post_water_pipelines.translucent);
                wpass.set_bind_group(0, &self.frame_bind_group, &[]);
                wpass.set_bind_group(1, &self.texture_bind_group, &[]);
                wpass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
                for &(_, idx) in self.visible_chunks_scratch.iter().rev() {
                    let chunk = &self.chunks[idx];
                    if let Some(mesh) = &chunk.translucent {
                        wpass.set_bind_group(2, &chunk.origin_bg, &[]);
                        wpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        wpass.set_index_buffer(
                            mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        wpass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
            }

            // 3b-3. Block-breaking crack overlay AFTER water
            if draw_crack {
                wpass.set_pipeline(&self.post_water_pipelines.crack);
                wpass.set_bind_group(0, &self.frame_bind_group, &[]);
                wpass.set_bind_group(1, &self.lighting.fragment_bind_group, &[]);
                wpass.set_bind_group(2, &self.texture_bind_group, &[]);
                wpass.set_bind_group(3, &self.mobs_aux_bind_group, &[]);
                wpass.set_vertex_buffer(0, self.unit_cube_vb.slice(..));
                wpass.draw(0..36, 0..1);
            }

            // 3b-4. 3D debug/interaction lines (targeted block outline + grapple rope) AFTER water
            if let Some(line_buf) = &self.debug_line_buf
                && self.debug_line_count >= 2
            {
                let byte_len =
                    (self.debug_line_count as u64) * (std::mem::size_of::<LineVertex>() as u64);
                wpass.set_pipeline(&self.post_water_pipelines.lines);
                wpass.set_bind_group(0, &self.frame_bind_group, &[]);
                wpass.set_vertex_buffer(0, line_buf.slice(..byte_len));
                wpass.draw(0..self.debug_line_count, 0..1);
            }

            // 3b-5. GPU Instanced 3D Particles (Rain/Snow/Sand/Debris/Firefly/Portal Wisp) AFTER water
            if self.particle_count > 0 {
                wpass.set_pipeline(&self.post_water_pipelines.particles);
                wpass.set_bind_group(0, &self.frame_bind_group, &[]);
                wpass.set_vertex_buffer(0, self.particle_instance_buf.slice(..));
                wpass.draw(0..6, 0..self.particle_count);
            }

            // 3b-6. First-Person Held-Block Viewmodel folded cleanly into post-water pass (0 extra Load+Store pass!)
            if draw_viewmodel {
                wpass.set_pipeline(&self.post_water_pipelines.viewmodel);
                wpass.set_bind_group(0, &self.frame_bind_group, &[]);
                wpass.set_bind_group(1, &self.lighting.fragment_bind_group, &[]);
                wpass.set_bind_group(2, &self.texture_bind_group, &[]);
                wpass.set_bind_group(3, &self.mobs_aux_bind_group, &[]);
                wpass.set_vertex_buffer(0, self.unit_cube_vb.slice(..));
                wpass.draw(0..36, 0..1);
            }
        }

        // 3c. Half-res Volumetric God-Rays (0 cost on Low or when `volumetric_godrays == false`!)
        if volumetric_enabled {
            let vol_ts = if timer_slot.is_some() {
                self.gpu_profiler.as_ref().map(|p| {
                    written_timer_mask |= 1u32 << 4;
                    wgpu::RenderPassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(8),
                        end_of_pass_write_index: Some(9),
                    }
                })
            } else {
                None
            };
            let mut vpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox_volumetric_godrays_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.volumetric_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: vol_ts,
                occlusion_query_set: None,
            });
            vpass.set_pipeline(&self.volumetric_pipeline);
            vpass.set_bind_group(0, &self.frame_bind_group, &[]);
            vpass.set_bind_group(1, &self.lighting.fragment_bind_group, &[]);
            vpass.set_bind_group(2, &self.targets.volumetric_depth_bg, &[]);
            vpass.draw(0..3, 0..1);
        }

        // 4. Physical 4-level HDR Bloom chain (0 cost on Low / bloom_intensity == 0!)
        if self.settings.bloom_intensity > 0.001 {
            run_fullscreen_pass(
                &mut encoder,
                "vox_bloom_prefilter",
                &self.targets.bloom_levels[0].view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &self.bloom_prefilter_pipeline,
                &self.targets.bloom_prefilter_bg,
                None,
            );
            for i in 0..(BLOOM_LEVELS - 1) {
                run_fullscreen_pass(
                    &mut encoder,
                    "vox_bloom_downsample",
                    &self.targets.bloom_levels[i + 1].view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    &self.bloom_downsample_pipeline,
                    &self.targets.bloom_down_bgs[i],
                    None,
                );
            }
            for i in (0..(BLOOM_LEVELS - 1)).rev() {
                run_fullscreen_pass(
                    &mut encoder,
                    "vox_bloom_upsample",
                    &self.targets.bloom_levels[i].view,
                    wgpu::LoadOp::Load,
                    &self.bloom_upsample_pipeline,
                    &self.targets.bloom_up_bgs[i],
                    None,
                );
            }
        }

        // 5. Final Post-Process (Optional RCAS Sharpen + Volumetrics + Bloom + AgX Filmic)
        let post_ts = if timer_slot.is_some() {
            self.gpu_profiler.as_ref().map(|p| {
                written_timer_mask |= 1u32 << 5;
                wgpu::RenderPassTimestampWrites {
                    query_set: &p.query_set,
                    beginning_of_pass_write_index: Some(10),
                    end_of_pass_write_index: Some(11),
                }
            })
        } else {
            None
        };
        run_fullscreen_pass(
            &mut encoder,
            "vox_agx_post_pass",
            target_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            &self.post_pipeline,
            &self.targets.post_bg,
            post_ts,
        );

        // 6. Native egui-wgpu 0.31 overlay
        let mut extra_cmd_bufs = Vec::new();
        let mut freed_textures = Vec::new();
        if let Some(payload) = egui_payload {
            for (id, delta) in &payload.textures_delta.set {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
            extra_cmd_bufs = self.egui_renderer.update_buffers(
                &self.device,
                &self.queue,
                &mut encoder,
                payload.paint_jobs,
                &payload.screen_descriptor,
            );
            {
                let mut epass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("vox_egui_overlay_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    })
                    .forget_lifetime();
                self.egui_renderer.render(
                    &mut epass,
                    payload.paint_jobs,
                    &payload.screen_descriptor,
                );
            }
            freed_textures = payload.textures_delta.free.clone();
        }

        // Resolve GPU timestamp queries into readback slot (non-blocking)
        if let (Some(profiler), Some(slot_idx)) = (&mut self.gpu_profiler, timer_slot) {
            profiler.resolve_into_slot(&mut encoder, slot_idx, written_timer_mask);
        }

        // Optional PNG capture copy
        if let Some((src_tex, dst_buf, padded_bpr, w, h)) = copy_out {
            encoder.copy_texture_to_buffer(
                src_tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: dst_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }

        extra_cmd_bufs.push(encoder.finish());
        self.queue.submit(extra_cmd_bufs);

        if let (Some(profiler), Some(slot_idx)) = (&mut self.gpu_profiler, timer_slot) {
            profiler.start_readback(slot_idx, written_timer_mask);
        }

        let mut timings = if self.gpu_profiling_enabled {
            self.gpu_profiler
                .as_ref()
                .map(|p| p.last_gpu_timings)
                .unwrap_or_default()
        } else {
            FrameStageTimings {
                gpu_timestamps_supported: self.gpu_profiler.is_some(),
                ..FrameStageTimings::default()
            }
        };
        timings.brickmap_us = self.last_brickmap_cpu_us;

        let stats = RenderStats {
            fps: 0.0,
            frame_time_ms: 0.0,
            visible_chunks: self.visible_chunks_scratch.len() as u32,
            drawn_quads,
            probes_updated_this_frame: probes_updated,
            loaded_chunks: self.chunks.len() as u32,
            timings,
        };
        (stats, freed_textures)
    }

    pub fn stats_summary(&self) -> (usize, u64, u64) {
        (
            self.chunks.len(),
            self.total_opaque_quads
                + self.total_foliage_quads
                + self.total_flora_quads
                + self.total_translucent_quads,
            self.total_water_quads,
        )
    }

    pub fn detailed_stats_summary(&self) -> (usize, u64, u64, u64) {
        (
            self.chunks.len(),
            self.total_opaque_quads + self.total_translucent_quads,
            self.total_foliage_quads + self.total_flora_quads,
            self.total_water_quads,
        )
    }
}

fn run_fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target_view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes,
        occlusion_query_set: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn scaled_dimensions(width: u32, height: u32, render_scale: f32) -> (u32, u32) {
    let s = render_scale.clamp(0.5, 1.5);
    let rw = ((width as f32 * s).round() as u32).max(1);
    let rh = ((height as f32 * s).round() as u32).max(1);
    (rw, rh)
}

fn resolve_msaa_samples(requested: u32, support_2x: bool, support_4x: bool) -> u32 {
    match requested {
        0..=1 => 1,
        2..=3 => {
            if support_2x {
                2
            } else if support_4x {
                4
            } else {
                1
            }
        }
        _ => {
            if support_4x {
                4
            } else if support_2x {
                2
            } else {
                1
            }
        }
    }
}

/// Prefiere formatos de swapchain no-sRGB (`Bgra8Unorm` / `Rgba8Unorm`) para que `post.wgsl`
/// entregue la curva sRGB exacta de AgX sin doble gamma y `egui-wgpu` mezcle UI/cristal oscuro
/// con máximo contraste y cero advertencias de formato sRGB.
fn select_surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    for preferred in [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ] {
        if formats.contains(&preferred) {
            return preferred;
        }
    }
    formats
        .iter()
        .copied()
        .find(|f| !f.is_srgb())
        .unwrap_or(formats[0])
}

fn select_present_mode(modes: &[wgpu::PresentMode], vsync: bool) -> wgpu::PresentMode {
    if vsync {
        wgpu::PresentMode::AutoVsync
    } else if modes.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else if modes.contains(&wgpu::PresentMode::Immediate) {
        wgpu::PresentMode::Immediate
    } else {
        wgpu::PresentMode::AutoVsync
    }
}

fn safe_limits_for_adapter(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let caps = adapter.limits();
    if adapter.get_info().backend == wgpu::Backend::Gl {
        let mut lim = wgpu::Limits::downlevel_defaults().using_resolution(caps.clone());
        lim.max_storage_buffers_per_shader_stage = caps.max_storage_buffers_per_shader_stage.min(8);
        lim.max_compute_workgroup_size_x = caps.max_compute_workgroup_size_x.min(256);
        lim.max_compute_invocations_per_workgroup =
            caps.max_compute_invocations_per_workgroup.min(256);
        lim
    } else {
        wgpu::Limits::default().using_resolution(caps)
    }
}

fn pick_best_adapter(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
    prefer_vulkan: bool,
) -> Result<wgpu::Adapter, String> {
    if prefer_vulkan {
        let vk_adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        if let Some(discrete) = vk_adapters.into_iter().find(|a| {
            a.is_surface_supported(surface)
                && a.get_info().device_type == wgpu::DeviceType::DiscreteGpu
        }) {
            return Ok(discrete);
        }
    }

    if let Some(hi) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(surface),
        force_fallback_adapter: false,
    })) {
        return Ok(hi);
    }

    if let Some(lo) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: Some(surface),
        force_fallback_adapter: false,
    })) {
        return Ok(lo);
    }

    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        compatible_surface: Some(surface),
        force_fallback_adapter: true,
    }))
    .ok_or_else(|| "No se encontró ninguna GPU compatible con Vulkan/DX12/GL".to_string())
}

fn upload_voxel_mesh(
    device: &wgpu::Device,
    vertices: &[PackedVoxelVertex],
    indices: &[u32],
) -> GpuMesh {
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vox_chunk_vb"),
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vox_chunk_ib"),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buffer,
        index_buffer,
        index_count: indices.len() as u32,
        quad_count: (indices.len() / 6) as u64,
    }
}

#[allow(clippy::too_many_arguments)]
fn create_render_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    msaa_samples: u32,
    linear_sampler: &wgpu::Sampler,
    depth_resolve_layout: &wgpu::BindGroupLayout,
    water_scene_layout: &wgpu::BindGroupLayout,
    volumetric_depth_layout: &wgpu::BindGroupLayout,
    bloom_layout: &wgpu::BindGroupLayout,
    post_layout: &wgpu::BindGroupLayout,
    post_uniform_buf: &wgpu::Buffer,
) -> RenderTargets {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };

    let (hdr_msaa_tex, hdr_msaa_view) = if msaa_samples > 1 {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox_hdr_msaa"),
            size,
            mip_level_count: 1,
            sample_count: msaa_samples,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (Some(tex), Some(view))
    } else {
        (None, None)
    };

    let hdr_resolved_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_hdr_resolved"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_resolved_view = hdr_resolved_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let hdr_scene_copy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_hdr_scene_copy"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let hdr_scene_copy_view =
        hdr_scene_copy_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_usage = if msaa_samples > 1 {
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
    } else {
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
    };
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_depth_buffer"),
        size,
        mip_level_count: 1,
        sample_count: msaa_samples,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: depth_usage,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let (resolved_depth_tex, resolved_depth_view, depth_resolve_bg) = if msaa_samples > 1 {
        let rtex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox_resolved_depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let rview = rtex.create_view(&wgpu::TextureViewDescriptor::default());
        let cfg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_depth_resolve_cfg"),
            contents: bytemuck::bytes_of(&DepthResolveUniforms {
                sample_count: msaa_samples,
                _pad: [0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_depth_resolve_bg"),
            layout: depth_resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cfg_buf.as_entire_binding(),
                },
            ],
        });
        (Some(rtex), Some(rview), Some(bg))
    } else {
        (None, None, None)
    };

    let scene_depth_copy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_scene_depth_copy"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let scene_depth_copy_view =
        scene_depth_copy_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let water_scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vox_water_scene_bg"),
        layout: water_scene_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_scene_copy_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&scene_depth_copy_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
        ],
    });

    // Textura volumétrica de rayos crepusculares a media resolución (4× menos píxeles que pantalla completa!)
    let volumetric_width = (width / 2).max(1);
    let volumetric_height = (height / 2).max(1);
    let volumetric_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_volumetric_halfres"),
        size: wgpu::Extent3d {
            width: volumetric_width,
            height: volumetric_height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let volumetric_view = volumetric_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let volumetric_depth_source = resolved_depth_view.as_ref().unwrap_or(&depth_view);
    let volumetric_depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vox_volumetric_depth_bg"),
        layout: volumetric_depth_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(volumetric_depth_source),
        }],
    });

    // Cadena de 4 niveles de Bloom HDR
    let mut bloom_levels = Vec::with_capacity(BLOOM_LEVELS);
    for i in 0..BLOOM_LEVELS {
        let bw = (width >> (i + 1)).max(1);
        let bh = (height >> (i + 1)).max(1);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox_bloom_mip"),
            size: wgpu::Extent3d {
                width: bw,
                height: bh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        bloom_levels.push(BloomLevel {
            _tex: tex,
            view,
            width: bw,
            height: bh,
        });
    }

    let bloom_prefilter_bg = make_bloom_bg(
        device,
        bloom_layout,
        &hdr_resolved_view,
        linear_sampler,
        BloomParams {
            texel_size: [1.0 / width as f32, 1.0 / height as f32],
            threshold: 1.08,
            knee: 0.55,
        },
    );

    let mut bloom_down_bgs = Vec::with_capacity(BLOOM_LEVELS - 1);
    let mut bloom_up_bgs = Vec::with_capacity(BLOOM_LEVELS - 1);
    for i in 0..(BLOOM_LEVELS - 1) {
        let src_down = &bloom_levels[i];
        bloom_down_bgs.push(make_bloom_bg(
            device,
            bloom_layout,
            &src_down.view,
            linear_sampler,
            BloomParams {
                texel_size: [1.0 / src_down.width as f32, 1.0 / src_down.height as f32],
                threshold: 0.0,
                knee: 0.0,
            },
        ));
        let src_up = &bloom_levels[i + 1];
        bloom_up_bgs.push(make_bloom_bg(
            device,
            bloom_layout,
            &src_up.view,
            linear_sampler,
            BloomParams {
                texel_size: [1.0 / src_up.width as f32, 1.0 / src_up.height as f32],
                threshold: 0.0,
                knee: 0.0,
            },
        ));
    }

    let post_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vox_post_bg"),
        layout: post_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_resolved_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&bloom_levels[0].view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: post_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&volumetric_view),
            },
        ],
    });

    RenderTargets {
        width,
        height,
        msaa_samples,
        _hdr_msaa_tex: hdr_msaa_tex,
        hdr_msaa_view,
        hdr_resolved_tex,
        hdr_resolved_view,
        hdr_scene_copy_tex,
        depth_tex,
        depth_view,
        resolved_depth_tex,
        resolved_depth_view,
        scene_depth_copy_tex,
        depth_resolve_bg,
        water_scene_bg,
        _volumetric_tex: volumetric_tex,
        volumetric_view,
        volumetric_width,
        volumetric_height,
        volumetric_depth_bg,
        bloom_levels,
        bloom_prefilter_bg,
        bloom_down_bgs,
        bloom_up_bgs,
        post_bg,
    }
}

fn make_bloom_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    src_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    params: BloomParams,
) -> wgpu::BindGroup {
    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vox_bloom_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vox_bloom_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: param_buf.as_entire_binding(),
            },
        ],
    })
}

fn build_unit_cube_vertices() -> [CubeVertex; 36] {
    // 6 CCW outward-facing faces matching vox_voxel face_dir: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    // UVs: v = 0 at top (+Y), v = 1 at bottom (-Y) so side textures render right-side-up.
    let faces: [([[f32; 3]; 4], [f32; 3], f32); 6] = [
        // 0: +X
        (
            [[1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0]],
            [1.0, 0.0, 0.0],
            0.0,
        ),
        // 1: -X
        (
            [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]],
            [-1.0, 0.0, 0.0],
            1.0,
        ),
        // 2: +Y
        (
            [[-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0]],
            [0.0, 1.0, 0.0],
            2.0,
        ),
        // 3: -Y
        (
            [[-1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0]],
            [0.0, -1.0, 0.0],
            3.0,
        ),
        // 4: +Z
        (
            [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]],
            [0.0, 0.0, 1.0],
            4.0,
        ),
        // 5: -Z
        (
            [[1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0]],
            [0.0, 0.0, -1.0],
            5.0,
        ),
    ];
    let uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    let mut out = [CubeVertex::zeroed(); 36];
    let mut k = 0usize;
    for (corners, normal, face_dir) in faces {
        let v0 = CubeVertex {
            local_pos: corners[0],
            normal,
            uv_face: [uvs[0][0], uvs[0][1], face_dir],
        };
        let v1 = CubeVertex {
            local_pos: corners[1],
            normal,
            uv_face: [uvs[1][0], uvs[1][1], face_dir],
        };
        let v2 = CubeVertex {
            local_pos: corners[2],
            normal,
            uv_face: [uvs[2][0], uvs[2][1], face_dir],
        };
        let v3 = CubeVertex {
            local_pos: corners[3],
            normal,
            uv_face: [uvs[3][0], uvs[3][1], face_dir],
        };
        out[k] = v0;
        out[k + 1] = v1;
        out[k + 2] = v2;
        out[k + 3] = v0;
        out[k + 4] = v2;
        out[k + 5] = v3;
        k += 6;
    }
    out
}

fn build_viewmodel_uniforms(
    vm: ViewmodelState,
    camera: &DualCamera,
    aspect: f32,
) -> ViewmodelUniforms {
    let swing = vm.swing.clamp(0.0, 1.0);
    let swing_arc = (swing * std::f32::consts::PI).sin();
    let bob_x = vm.bob_offset[0].clamp(-0.25, 0.25);
    let bob_y = vm.bob_offset[1].clamp(-0.25, 0.25);

    // Dedicated viewmodel perspective projection so the held block sits crisply in bottom-right
    // with all 3 faces clearly visible and well inside the viewport across idle and peak swing.
    let proj = Mat4::perspective_infinite_reverse_rh(58.0_f32.to_radians(), aspect.max(0.2), 0.05);
    let pos = Vec3::new(
        0.56 + bob_x * 0.08 - swing_arc * 0.065,
        -0.30 + bob_y * 0.08 - swing_arc * 0.03,
        -1.34 + swing_arc * 0.05,
    );
    let rot_y = (-44.0_f32 + swing_arc * 5.0).to_radians();
    let rot_x = (17.0_f32 - swing_arc * 5.0).to_radians();
    let rot_z = (-4.0_f32 + swing_arc * 3.0).to_radians();
    let model = Mat4::from_translation(pos)
        * Mat4::from_rotation_y(rot_y)
        * Mat4::from_rotation_x(rot_x)
        * Mat4::from_rotation_z(rot_z)
        * Mat4::from_scale(Vec3::splat(0.118));
    let mvp = proj * model;

    let fwd = camera.forward_fps();
    let up_hint = camera.up_fps();
    let right = fwd.cross(up_hint).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();

    let vis = vm.voxel.visual();
    let mode = if vm.voxel.is_portal_core() {
        2.0
    } else if vm.voxel.is_translucent() || vm.voxel.is_water() {
        1.0
    } else {
        0.0
    };

    ViewmodelUniforms {
        model_view_proj: mvp.to_cols_array_2d(),
        camera_right: [right.x, right.y, right.z, vis.opacity],
        camera_up: [up.x, up.y, up.z, mode],
        camera_fwd: [fwd.x, fwd.y, fwd.z, swing],
        face_tiles_0: [
            vm.voxel.tile_for_face(0) as u32,
            vm.voxel.tile_for_face(1) as u32,
            vm.voxel.tile_for_face(2) as u32,
            vm.voxel.tile_for_face(3) as u32,
        ],
        face_tiles_1: [
            vm.voxel.tile_for_face(4) as u32,
            vm.voxel.tile_for_face(5) as u32,
            if vm.voxel.is_emissive() { 1 } else { 0 },
            0,
        ],
        emissive_rgb: [
            vis.emissive_rgb[0],
            vis.emissive_rgb[1],
            vis.emissive_rgb[2],
            vis.roughness,
        ],
    }
}

fn cube_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<CubeVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

fn mob_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        3 => Float32x3,
        4 => Float32,
        5 => Float32x3,
        6 => Float32,
        7 => Float32x3,
        8 => Float32
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<MobBoxInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRS,
    }
}

fn particle_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32,
        2 => Float32x3,
        3 => Uint32,
        4 => Float32x4
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<ParticleInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRS,
    }
}

fn packed_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Uint32, 1 => Uint32];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<PackedVoxelVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

fn packed_pos_only_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Uint32];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<PackedVoxelVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

#[allow(clippy::too_many_arguments)]
fn create_msaa_pipelines(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
    mobs_aux_layout: &wgpu::BindGroupLayout,
) -> MsaaPipelines {
    MsaaPipelines {
        depth_prepass: create_depth_prepass_pipeline(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            chunk_layout,
        ),
        sky: create_sky_pipeline(device, shaders, msaa_samples, frame_layout),
        voxel: create_voxel_pipeline_variant(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            texture_layout,
            chunk_layout,
            lighting_layout,
            false,
            wgpu::CompareFunction::Equal,
            "vox_voxel_pipeline",
        ),
        voxel_no_prepass: create_voxel_pipeline_variant(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            texture_layout,
            chunk_layout,
            lighting_layout,
            true,
            wgpu::CompareFunction::GreaterEqual,
            "vox_voxel_no_prepass_pipeline",
        ),
        flora: create_flora_pipeline(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            texture_layout,
            chunk_layout,
            lighting_layout,
        ),
        translucent: create_translucent_pipeline(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            texture_layout,
            chunk_layout,
            lighting_layout,
        ),
        water_low: create_water_low_pipeline(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            chunk_layout,
        ),
        cloud: create_cloud_pipeline(device, shaders, msaa_samples, frame_layout),
        mobs: create_mobs_pipeline(device, shaders, msaa_samples, frame_layout, lighting_layout),
        crack: create_crack_pipeline(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            lighting_layout,
            texture_layout,
            mobs_aux_layout,
        ),
        particles: create_particles_pipeline(device, shaders, msaa_samples, frame_layout),
        lines: create_line_pipeline(device, shaders, msaa_samples, frame_layout),
        viewmodel: create_viewmodel_pipeline(
            device,
            shaders,
            msaa_samples,
            frame_layout,
            lighting_layout,
            texture_layout,
            mobs_aux_layout,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn create_post_water_pipelines(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
    mobs_aux_layout: &wgpu::BindGroupLayout,
) -> PostWaterPipelines {
    PostWaterPipelines {
        translucent: create_translucent_pipeline(
            device,
            shaders,
            1,
            frame_layout,
            texture_layout,
            chunk_layout,
            lighting_layout,
        ),
        crack: create_crack_pipeline(
            device,
            shaders,
            1,
            frame_layout,
            lighting_layout,
            texture_layout,
            mobs_aux_layout,
        ),
        particles: create_particles_pipeline(device, shaders, 1, frame_layout),
        lines: create_line_pipeline(device, shaders, 1, frame_layout),
        viewmodel: create_viewmodel_pipeline(
            device,
            shaders,
            1,
            frame_layout,
            lighting_layout,
            texture_layout,
            mobs_aux_layout,
        ),
    }
}

fn create_depth_prepass_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_depth_prepass_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.depth_prepass.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_depth_prepass_layout"),
        bind_group_layouts: &[frame_layout, chunk_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_depth_prepass_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[packed_pos_only_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_water_low_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_water_low_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.water.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_water_low_layout"),
        bind_group_layouts: &[frame_layout, chunk_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_water_low_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[packed_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_low"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn msaa_state(sample_count: u32) -> wgpu::MultisampleState {
    wgpu::MultisampleState {
        count: sample_count,
        mask: !0,
        alpha_to_coverage_enabled: false,
    }
}

fn create_sky_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_sky_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.sky.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_sky_layout"),
        bind_group_layouts: &[frame_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_sky_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Equal,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_voxel_pipeline_variant(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
    depth_write_enabled: bool,
    depth_compare: wgpu::CompareFunction,
    label: &str,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_voxel_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.voxel.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_voxel_layout"),
        bind_group_layouts: &[frame_layout, texture_layout, chunk_layout, lighting_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[packed_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled,
            depth_compare,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_flora_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_flora_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.voxel.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_flora_layout"),
        bind_group_layouts: &[frame_layout, texture_layout, chunk_layout, lighting_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_flora_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[packed_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_flora"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_translucent_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_translucent_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.translucent.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_translucent_layout"),
        bind_group_layouts: &[frame_layout, texture_layout, chunk_layout, lighting_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_translucent_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[packed_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_mobs_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_mobs_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.mobs.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_mobs_layout"),
        bind_group_layouts: &[frame_layout, lighting_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_mobs_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_mob"),
            buffers: &[cube_vertex_layout(), mob_instance_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_mob"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_viewmodel_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    mobs_aux_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_viewmodel_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.mobs.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_viewmodel_layout"),
        bind_group_layouts: &[frame_layout, lighting_layout, texture_layout, mobs_aux_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_viewmodel_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_viewmodel"),
            buffers: &[cube_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_viewmodel"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Always,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_crack_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    mobs_aux_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_crack_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.mobs.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_crack_layout"),
        bind_group_layouts: &[frame_layout, lighting_layout, texture_layout, mobs_aux_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_crack_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_crack"),
            buffers: &[cube_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_crack"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_particles_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_particles_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.particles.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_particles_layout"),
        bind_group_layouts: &[frame_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_particles_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[particle_instance_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_cloud_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    const CLOUD_ATTRS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_cloud_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.clouds.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_cloud_layout"),
        bind_group_layouts: &[frame_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_cloud_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<CloudVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &CLOUD_ATTRS,
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_line_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    const LINE_ATTRS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_lines_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.lines.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_lines_layout"),
        bind_group_layouts: &[frame_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_lines_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<LineVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LINE_ATTRS,
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_depth_resolve_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    resolve_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_depth_resolve_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.depth_resolve.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_depth_resolve_pipeline_layout"),
        bind_group_layouts: &[resolve_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_depth_resolve_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Always,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(1),
        multiview: None,
        cache: None,
    })
}

fn create_water_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    frame_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    water_scene_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_water_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.water.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_water_layout"),
        bind_group_layouts: &[
            frame_layout,
            chunk_layout,
            water_scene_layout,
            lighting_layout,
        ],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_water_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[packed_vertex_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(1),
        multiview: None,
        cache: None,
    })
}

fn create_volumetric_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    frame_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
    volumetric_depth_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_volumetric_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.volumetric.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_volumetric_pipeline_layout"),
        bind_group_layouts: &[frame_layout, lighting_layout, volumetric_depth_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_volumetric_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: msaa_state(1),
        multiview: None,
        cache: None,
    })
}

fn create_bloom_pipelines(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    bloom_layout: &wgpu::BindGroupLayout,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_bloom_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.bloom.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_bloom_pipeline_layout"),
        bind_group_layouts: &[bloom_layout],
        push_constant_ranges: &[],
    });

    let make = |label: &str, fs_entry: &str, additive: bool| {
        let blend = if additive {
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            })
        } else {
            None
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fs_entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: msaa_state(1),
            multiview: None,
            cache: None,
        })
    };

    (
        make("vox_bloom_prefilter_pipeline", "fs_prefilter", false),
        make("vox_bloom_downsample_pipeline", "fs_downsample", false),
        make("vox_bloom_upsample_pipeline", "fs_upsample", true),
    )
}

fn create_post_pipeline(
    device: &wgpu::Device,
    shaders: &ComposedShaderSet,
    surface_format: wgpu::TextureFormat,
    post_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_post_shader"),
        source: wgpu::ShaderSource::Wgsl(shaders.post.as_str().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_post_pipeline_layout"),
        bind_group_layouts: &[post_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_post_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: msaa_state(1),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Valida TODOS los shaders WGSL + creación de pipelines (MSAA 1x, 2x, 4x) directamente sobre `wgpu 24`!
    #[test]
    fn all_wgsl_shaders_and_msaa_pipelines_validate_cleanly_on_gpu() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..Default::default()
        });
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })) else {
            // Entorno headless sin GPU: no fallar en CI sin adaptador
            return;
        };

        let mut required_features =
            adapter.features() & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if has_ts {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vox_render_test_device"),
                required_features,
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("create headless wgpu device");

        let composed = compose_all_shaders(false).expect("compose all v4 shaders");
        let _profiler = if has_ts {
            Some(GpuProfiler::new(&device, &queue))
        } else {
            None
        };

        device.push_error_scope(wgpu::ErrorFilter::Validation);

        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let textures = create_voxel_textures_with_anisotropy(&device, &queue, 8);
        let _ = (&textures.albedo_view, &textures.pbr_view, &textures.sampler);

        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let chunk_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            }],
        });

        let mut cam = DualCamera::new(Vec3::new(3.0, 12.0, 3.0));
        cam.yaw = std::f32::consts::FRAC_PI_4;
        cam.pitch = -0.25;
        let (vp, inv_vp, eye) = cam.matrices(128.0 / 72.0);
        let sun = Vec3::new(0.6, 0.55, -0.5).normalize();

        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_test_frame_buf"),
            contents: bytemuck::bytes_of(&FrameUniforms {
                view_proj: vp.to_cols_array_2d(),
                inv_view_proj: inv_vp.to_cols_array_2d(),
                camera_pos: [eye.x, eye.y, eye.z, 1.0],
                sun_dir: [sun.x, sun.y, sun.z, 0.0],
                fog_params: [100.0, 320.0, 128.0 / 72.0, 2.0],
                render_flags: [1.0, 128.0, 1.0, 1.0],
                volumetric_params: [1.0, 8.0, SEA_LEVEL as f32, CLOUD_LAYER_HEIGHT],
                weather_params: [0.0, 0.0, 0.25, 0.0],
                env_params: [0.0, 0.5, 0.0, cam.fov_y_rad],
                underwater_params: [0.0, 0.0, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });
        let texture_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&textures.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&textures.pbr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&textures.sampler),
                },
            ],
        });

        let mut lighting = LightingSystem::new(&device, &frame_layout);
        // Antes de la primera subida, los buffers son dummies mínimos (1 slot = 576 B) para ahorrar VRAM en modo Low
        assert_eq!(lighting.brick_pool_capacity_slots(), 1);
        assert_eq!(GraphicsSettings::from_preset(GraphicsPreset::Low).bloom_intensity, 0.0);
        // Subir un GpuBrickmapVolume real con suelo + follaje + agua + hongo emisivo para validar pre-pass + RTGI + parcheo incremental!
        let mut test_chunk = vox_voxel::Chunk64::new_empty(ChunkPos::ZERO);
        for z in 6..14 {
            for x in 6..14 {
                test_chunk.set(x, 8, z, vox_voxel::VoxelId::GRASS);
            }
        }
        test_chunk.set(9, 9, 9, vox_voxel::VoxelId::GLOW_MUSHROOM);
        test_chunk.set(8, 9, 8, vox_voxel::VoxelId::WILDFLOWER_GOLD);
        test_chunk.set(11, 9, 8, vox_voxel::VoxelId::TALL_GRASS);
        test_chunk.set(10, 10, 10, vox_voxel::VoxelId::LEAVES_GOLD);
        test_chunk.set(10, 11, 10, vox_voxel::VoxelId::LEAVES_BIRCH);
        test_chunk.set(7, 8, 7, vox_voxel::VoxelId::WATER);
        test_chunk.set(12, 9, 10, vox_voxel::VoxelId::GLASS);
        test_chunk.set(12, 10, 10, vox_voxel::VoxelId::PORTAL_AETHER_CORE);

        let mut scratch = vox_voxel::mesher::MesherScratch::new();
        let test_mesh =
            scratch.mesh_chunk(&test_chunk, &vox_voxel::mesher::ChunkNeighbors::default());
        assert!(!test_mesh.opaque.is_empty());
        assert!(!test_mesh.foliage.is_empty());
        assert!(!test_mesh.flora.is_empty());
        assert!(!test_mesh.water.is_empty());
        assert!(!test_mesh.translucent.is_empty());

        let opaque_gpu = upload_voxel_mesh(&device, &test_mesh.opaque.vertices, &test_mesh.opaque.indices);
        let foliage_gpu = upload_voxel_mesh(&device, &test_mesh.foliage.vertices, &test_mesh.foliage.indices);
        let flora_gpu = upload_voxel_mesh(&device, &test_mesh.flora.vertices, &test_mesh.flora.indices);
        let water_gpu = upload_voxel_mesh(&device, &test_mesh.water.vertices, &test_mesh.water.indices);
        let translucent_gpu = upload_voxel_mesh(
            &device,
            &test_mesh.translucent.vertices,
            &test_mesh.translucent.indices,
        );
        let chunk_origin_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_test_chunk_origin"),
            contents: bytemuck::bytes_of(&[0.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let chunk_origin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &chunk_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: chunk_origin_buf.as_entire_binding(),
            }],
        });

        let mut cmap = HashMap::new();
        cmap.insert(ChunkPos::ZERO, test_chunk);
        let mut vol = GpuBrickmapVolume::build_from_chunks([8, 8, 8], &cmap);
        let lut: &[GpuMaterialEntry] = bytemuck::cast_slice(&vol.materials_lut);
        lighting.upload_brickmap(
            &device,
            &queue,
            &BrickmapUploadData {
                origin_bricks: vol.header.origin_bricks,
                dims_bricks: vol.header.dims_bricks,
                brick_grid: &vol.brick_grid,
                brick_occupancy: &vol.brick_occupancy,
                brick_materials: &vol.brick_materials,
                materials_lut: lut,
            },
        );
        let full_bytes = lighting.last_brickmap_upload_bytes;
        assert!(full_bytes > 100_000, "initial upload should upload full brickmap, got {full_bytes}");
        assert!(
            lighting.brick_pool_capacity_slots() >= crate::lighting::MIN_ACTIVE_BRICK_SLOTS,
            "first brickmap upload should pre-allocate >= 32768 slots to avoid mid-flight p99 stalls"
        );

        // Validar subida parcial automática (dirty-range) al editar 1 bloque en el mismo origen
        assert!(vol.patch_voxel(11, 9, 11, vox_voxel::VoxelId::LANTERN_WARM));
        let lut2: &[GpuMaterialEntry] = bytemuck::cast_slice(&vol.materials_lut);
        lighting.upload_brickmap(
            &device,
            &queue,
            &BrickmapUploadData {
                origin_bricks: vol.header.origin_bricks,
                dims_bricks: vol.header.dims_bricks,
                brick_grid: &vol.brick_grid,
                brick_occupancy: &vol.brick_occupancy,
                brick_materials: &vol.brick_materials,
                materials_lut: lut2,
            },
        );
        let incremental_bytes = lighting.last_brickmap_upload_bytes;
        assert!(
            incremental_bytes > 0 && incremental_bytes < 4_096,
            "incremental brickmap upload should only write dirty ranges, got {incremental_bytes} vs full {full_bytes}"
        );

        // Validar `patch_brickmap_cell` O(1) directo
        let patched_cell = lighting.patch_brickmap_cell(&queue, 0, 0, None, None);
        assert!(patched_cell);
        assert_eq!(lighting.last_brickmap_upload_bytes, 4);

        lighting.mark_probes_stale(Vec3::new(9.0, 9.0, 9.0), 18.0);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let depth_resolve_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: true,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let water_scene_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let volumetric_depth_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let post_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&PostUniforms {
                bloom_intensity: 0.35,
                exposure: 0.98,
                vignette: 0.12,
                output_is_srgb: 0.0,
                volumetric_intensity: 1.0,
                vol_texel_x: 1.0 / 64.0,
                vol_texel_y: 1.0 / 36.0,
                sharpen_strength: 0.28,
                scene_texel_x: 1.0 / 128.0,
                scene_texel_y: 1.0 / 72.0,
                underwater_kind: 0.0,
                underwater_depth: 0.0,
                time_sec: 1.0,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let unit_cube_verts = build_unit_cube_vertices();
        let unit_cube_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_test_cube_vb"),
            contents: bytemuck::cast_slice(&unit_cube_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let test_mobs = [
            MobBoxInstance {
                center: [9.0, 9.8, 10.5],
                yaw: 0.4,
                half_extents: [0.45, 0.55, 0.35],
                pitch: 0.1,
                color_rgb: [0.92, 0.90, 0.86],
                emissive: 0.0,
            },
            MobBoxInstance {
                center: [10.0, 10.2, 11.0],
                yaw: -0.3,
                half_extents: [0.18, 0.18, 0.18],
                pitch: 0.0,
                color_rgb: [0.35, 0.95, 1.0],
                emissive: 1.5,
            },
        ];
        let mob_inst_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_test_mob_vb"),
            contents: bytemuck::cast_slice(&test_mobs),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let test_particles = [
            ParticleInstance {
                pos: [8.0, 11.0, 9.0],
                size: 0.12,
                vel: [0.0, -9.0, 0.2],
                kind: vox_ecs::particle_kind::RAIN,
                color_rgba: [0.75, 0.85, 1.0, 0.65],
            },
            ParticleInstance {
                pos: [9.5, 10.5, 9.5],
                size: 0.16,
                vel: [0.2, 0.4, -0.1],
                kind: vox_ecs::particle_kind::FIREFLY,
                color_rgba: [0.95, 0.92, 0.35, 0.95],
            },
        ];
        let particle_inst_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_test_particle_vb"),
            contents: bytemuck::cast_slice(&test_particles),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let vm_u = build_viewmodel_uniforms(
            ViewmodelState {
                voxel: vox_voxel::VoxelId::GRASS,
                swing: 0.25,
                bob_offset: [0.02, -0.01],
                visible: true,
            },
            &cam,
            128.0 / 72.0,
        );
        let vm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&vm_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let break_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&BreakUniforms {
                block_pos_stage: [9.0, 8.0, 9.0, 0.65],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mobs_aux_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let mobs_aux_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &mobs_aux_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: break_buf.as_entire_binding(),
                },
            ],
        });

        let dr_pipe = create_depth_resolve_pipeline(&device, &composed, &depth_resolve_layout);
        let water_pipe = create_water_pipeline(
            &device,
            &composed,
            &frame_layout,
            &chunk_layout,
            &water_scene_layout,
            &lighting.fragment_layout,
        );
        let post_water = create_post_water_pipelines(
            &device,
            &composed,
            &frame_layout,
            &texture_layout,
            &chunk_layout,
            &lighting.fragment_layout,
            &mobs_aux_layout,
        );
        let vol_pipe = create_volumetric_pipeline(
            &device,
            &composed,
            &frame_layout,
            &lighting.fragment_layout,
            &volumetric_depth_layout,
        );
        let (bloom_pre, bloom_down, bloom_up) =
            create_bloom_pipelines(&device, &composed, &bloom_layout);
        let post_pipe = create_post_pipeline(
            &device,
            &composed,
            wgpu::TextureFormat::Bgra8Unorm,
            &post_layout,
        );
        let _egui_test =
            egui_wgpu::Renderer::new(&device, wgpu::TextureFormat::Bgra8Unorm, None, 1, true);

        let hdr_feats = adapter.get_texture_format_features(HDR_FORMAT).flags;
        let depth_feats = adapter.get_texture_format_features(DEPTH_FORMAT).flags;
        let support_2x = required_features
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && hdr_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2)
            && depth_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2);
        let support_4x = hdr_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
            && depth_feats.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4);

        let final_out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox_test_final_out"),
            size: wgpu::Extent3d {
                width: 128,
                height: 72,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let final_out_view = final_out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Ejecutar TODAS las pasadas reales en GPU (Depth Pre-Pass + Equal Voxel/Sky + Water Low & High + RTGI + Bloom + AgX) para MSAA 1x, 2x y 4x!
        for req_msaa in [1u32, 2, 4] {
            let msaa = resolve_msaa_samples(req_msaa, support_2x, support_4x);
            let pipes = create_msaa_pipelines(
                &device,
                &composed,
                msaa,
                &frame_layout,
                &texture_layout,
                &chunk_layout,
                &lighting.fragment_layout,
                &mobs_aux_layout,
            );
            let targets = create_render_targets(
                &device,
                128,
                72,
                msaa,
                &sampler,
                &depth_resolve_layout,
                &water_scene_layout,
                &volumetric_depth_layout,
                &bloom_layout,
                &post_layout,
                &post_buf,
            );

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vox_test_encoder"),
            });

            // 0a. Bypass coste cero cuando probe_gi_enabled == false
            let skipped = lighting.update_and_dispatch(
                &queue,
                &mut encoder,
                &frame_bg,
                Vec3::new(8.0, 12.0, 8.0),
                sun,
                false,
                64,
            );
            assert_eq!(skipped, 0);

            // 0b. Compute RTGI Probes Multi-Rebote activo
            let updated = lighting.update_and_dispatch(
                &queue,
                &mut encoder,
                &frame_bg,
                Vec3::new(8.0, 12.0, 8.0),
                sun,
                true,
                64,
            );
            assert!(updated > 0);

            // 1. Depth-Only Pre-Pass (skipped on req_msaa == 1 to also validate the Low single-pass `voxel_no_prepass` path!)
            let test_prepass = req_msaa > 1;
            if test_prepass {
                let mut zpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_depth_prepass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                zpass.set_pipeline(&pipes.depth_prepass);
                zpass.set_bind_group(0, &frame_bg, &[]);
                zpass.set_bind_group(1, &chunk_origin_bg, &[]);
                zpass.set_vertex_buffer(0, opaque_gpu.vertex_buffer.slice(..));
                zpass.set_index_buffer(opaque_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                zpass.draw_indexed(0..opaque_gpu.index_count, 0, 0..1);
                zpass.set_vertex_buffer(0, foliage_gpu.vertex_buffer.slice(..));
                zpass.set_index_buffer(foliage_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                zpass.draw_indexed(0..foliage_gpu.index_count, 0, 0..1);
            }

            // 2. Main HDR MSAA pass (`LoadOp::Load` + `voxel` Equal on MSAA > 1, single-pass `voxel_no_prepass` on 1x)
            {
                let (cv, rv) = match &targets.hdr_msaa_view {
                    Some(m) => (m, Some(&targets.hdr_resolved_view)),
                    None => (&targets.hdr_resolved_view, None),
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_main_hdr"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: cv,
                        resolve_target: rv,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: if test_prepass {
                                wgpu::LoadOp::Load
                            } else {
                                wgpu::LoadOp::Clear(0.0)
                            },
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if test_prepass {
                    pass.set_pipeline(&pipes.voxel);
                } else {
                    pass.set_pipeline(&pipes.voxel_no_prepass);
                }
                pass.set_bind_group(0, &frame_bg, &[]);
                pass.set_bind_group(1, &texture_bg, &[]);
                pass.set_bind_group(2, &chunk_origin_bg, &[]);
                pass.set_bind_group(3, &lighting.fragment_bind_group, &[]);
                pass.set_vertex_buffer(0, opaque_gpu.vertex_buffer.slice(..));
                pass.set_index_buffer(opaque_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..opaque_gpu.index_count, 0, 0..1);
                pass.set_vertex_buffer(0, foliage_gpu.vertex_buffer.slice(..));
                pass.set_index_buffer(foliage_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..foliage_gpu.index_count, 0, 0..1);

                pass.set_pipeline(&pipes.flora);
                pass.set_bind_group(0, &frame_bg, &[]);
                pass.set_bind_group(1, &texture_bg, &[]);
                pass.set_bind_group(2, &chunk_origin_bg, &[]);
                pass.set_bind_group(3, &lighting.fragment_bind_group, &[]);
                pass.set_vertex_buffer(0, flora_gpu.vertex_buffer.slice(..));
                pass.set_index_buffer(flora_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..flora_gpu.index_count, 0, 0..1);

                pass.set_pipeline(&pipes.mobs);
                pass.set_bind_group(0, &frame_bg, &[]);
                pass.set_bind_group(1, &lighting.fragment_bind_group, &[]);
                pass.set_vertex_buffer(0, unit_cube_vb.slice(..));
                pass.set_vertex_buffer(1, mob_inst_vb.slice(..));
                pass.draw(0..36, 0..test_mobs.len() as u32);

                pass.set_pipeline(&pipes.sky);
                pass.set_bind_group(0, &frame_bg, &[]);
                pass.draw(0..3, 0..1);

                if req_msaa == 1 {
                    // Validar también la ruta rápida `WaterQuality::Low` sin copias ni depth_resolve + folded overlays
                    pass.set_pipeline(&pipes.water_low);
                    pass.set_bind_group(0, &frame_bg, &[]);
                    pass.set_bind_group(1, &chunk_origin_bg, &[]);
                    pass.set_vertex_buffer(0, water_gpu.vertex_buffer.slice(..));
                    pass.set_index_buffer(water_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..water_gpu.index_count, 0, 0..1);

                    pass.set_pipeline(&pipes.viewmodel);
                    pass.set_bind_group(0, &frame_bg, &[]);
                    pass.set_bind_group(1, &lighting.fragment_bind_group, &[]);
                    pass.set_bind_group(2, &texture_bg, &[]);
                    pass.set_bind_group(3, &mobs_aux_bg, &[]);
                    pass.set_vertex_buffer(0, unit_cube_vb.slice(..));
                    pass.draw(0..36, 0..1);
                }
            }

            // 3. Depth Resolve + Refractive Water pass + Post-Water Overlays (Translucent/Crack/Particles/Viewmodel)
            let ext = wgpu::Extent3d {
                width: 128,
                height: 72,
                depth_or_array_layers: 1,
            };
            encoder.copy_texture_to_texture(
                targets.hdr_resolved_tex.as_image_copy(),
                targets.hdr_scene_copy_tex.as_image_copy(),
                ext,
            );
            if msaa > 1 {
                if let (Some(rv), Some(bg), Some(rt)) = (
                    &targets.resolved_depth_view,
                    &targets.depth_resolve_bg,
                    &targets.resolved_depth_tex,
                ) {
                    {
                        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: None,
                            color_attachments: &[],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: rv,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(0.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rp.set_pipeline(&dr_pipe);
                        rp.set_bind_group(0, bg, &[]);
                        rp.draw(0..3, 0..1);
                    }
                    encoder.copy_texture_to_texture(
                        rt.as_image_copy(),
                        targets.scene_depth_copy_tex.as_image_copy(),
                        ext,
                    );
                }
            } else {
                encoder.copy_texture_to_texture(
                    targets.depth_tex.as_image_copy(),
                    targets.scene_depth_copy_tex.as_image_copy(),
                    ext,
                );
            }
            {
                let wdv = targets
                    .resolved_depth_view
                    .as_ref()
                    .unwrap_or(&targets.depth_view);
                let mut wp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr_resolved_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: wdv,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                wp.set_pipeline(&water_pipe);
                wp.set_bind_group(0, &frame_bg, &[]);
                wp.set_bind_group(1, &chunk_origin_bg, &[]);
                wp.set_bind_group(2, &targets.water_scene_bg, &[]);
                wp.set_bind_group(3, &lighting.fragment_bind_group, &[]);
                wp.set_vertex_buffer(0, water_gpu.vertex_buffer.slice(..));
                wp.set_index_buffer(water_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                wp.draw_indexed(0..water_gpu.index_count, 0, 0..1);

                wp.set_pipeline(&post_water.translucent);
                wp.set_bind_group(0, &frame_bg, &[]);
                wp.set_bind_group(1, &texture_bg, &[]);
                wp.set_bind_group(2, &chunk_origin_bg, &[]);
                wp.set_bind_group(3, &lighting.fragment_bind_group, &[]);
                wp.set_vertex_buffer(0, translucent_gpu.vertex_buffer.slice(..));
                wp.set_index_buffer(
                    translucent_gpu.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                wp.draw_indexed(0..translucent_gpu.index_count, 0, 0..1);

                wp.set_pipeline(&post_water.crack);
                wp.set_bind_group(0, &frame_bg, &[]);
                wp.set_bind_group(1, &lighting.fragment_bind_group, &[]);
                wp.set_bind_group(2, &texture_bg, &[]);
                wp.set_bind_group(3, &mobs_aux_bg, &[]);
                wp.set_vertex_buffer(0, unit_cube_vb.slice(..));
                wp.draw(0..36, 0..1);

                wp.set_pipeline(&post_water.particles);
                wp.set_bind_group(0, &frame_bg, &[]);
                wp.set_vertex_buffer(0, particle_inst_vb.slice(..));
                wp.draw(0..6, 0..test_particles.len() as u32);

                wp.set_pipeline(&post_water.viewmodel);
                wp.set_bind_group(0, &frame_bg, &[]);
                wp.set_bind_group(1, &lighting.fragment_bind_group, &[]);
                wp.set_bind_group(2, &texture_bg, &[]);
                wp.set_bind_group(3, &mobs_aux_bg, &[]);
                wp.set_vertex_buffer(0, unit_cube_vb.slice(..));
                wp.draw(0..36, 0..1);
            }

            // 3c. Half-res Volumetric God-Rays pass
            {
                let mut vp_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_volumetric"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.volumetric_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                vp_pass.set_pipeline(&vol_pipe);
                vp_pass.set_bind_group(0, &frame_bg, &[]);
                vp_pass.set_bind_group(1, &lighting.fragment_bind_group, &[]);
                vp_pass.set_bind_group(2, &targets.volumetric_depth_bg, &[]);
                vp_pass.draw(0..3, 0..1);
            }

            // 4. 4-level Bloom chain
            run_fullscreen_pass(
                &mut encoder,
                "test_bloom_pre",
                &targets.bloom_levels[0].view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &bloom_pre,
                &targets.bloom_prefilter_bg,
                None,
            );
            for i in 0..(BLOOM_LEVELS - 1) {
                run_fullscreen_pass(
                    &mut encoder,
                    "test_bloom_down",
                    &targets.bloom_levels[i + 1].view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    &bloom_down,
                    &targets.bloom_down_bgs[i],
                    None,
                );
            }
            for i in (0..(BLOOM_LEVELS - 1)).rev() {
                run_fullscreen_pass(
                    &mut encoder,
                    "test_bloom_up",
                    &targets.bloom_levels[i].view,
                    wgpu::LoadOp::Load,
                    &bloom_up,
                    &targets.bloom_up_bgs[i],
                    None,
                );
            }

            // 5. AgX Post pass
            run_fullscreen_pass(
                &mut encoder,
                "test_post",
                &final_out_view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &post_pipe,
                &targets.post_bg,
                None,
            );

            // Verificar readback real en MSAA 1x y 4x: el Depth Pre-Pass + `Equal` debe dibujar píxeles visibles no-negros!
            let readback = if req_msaa == 1 || req_msaa == 4 {
                let padded_bpr = (128u32 * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
                    * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vox_test_readback"),
                    size: (padded_bpr as u64) * 72,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    final_out_tex.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded_bpr),
                            rows_per_image: Some(72),
                        },
                    },
                    ext,
                );
                Some((staging, padded_bpr))
            } else {
                None
            };

            queue.submit(std::iter::once(encoder.finish()));
            device.poll(wgpu::Maintain::Wait);

            if let Some((staging, padded_bpr)) = readback {
                let slice = staging.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                device.poll(wgpu::Maintain::Wait);
                rx.recv().unwrap().unwrap();
                let mapped = slice.get_mapped_range();
                let mut non_black = 0usize;
                let mut sky_like = 0usize;
                let mut terrain_like = 0usize;
                for row in 0..72usize {
                    let base = row * padded_bpr as usize;
                    for px in mapped[base..base + 128 * 4].as_chunks::<4>().0 {
                        // Formato Bgra8Unorm: px = [B, G, R, A]
                        let (b, g, r) = (px[0], px[1], px[2]);
                        if r > 10 || g > 10 || b > 10 {
                            non_black += 1;
                        }
                        if b > r.saturating_add(15) && b > 60 {
                            sky_like += 1;
                        }
                        if g > b.saturating_add(6) && g > 25 {
                            terrain_like += 1;
                        }
                    }
                }
                drop(mapped);
                staging.unmap();
                assert!(
                    non_black > 4_000 && sky_like > 300 && terrain_like > 100,
                    "MSAA {msaa}x render with depth pre-pass + Equal mismatch: non_black={non_black}, sky={sky_like}, terrain={terrain_like}"
                );
            }
        }

        // Verify dimension-switch GPU probe clear path (`reset_for_world_switch` -> `encoder.clear_buffer`)
        lighting.reset_for_world_switch(&queue);
        {
            let mut clear_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vox_test_probe_clear_enc"),
            });
            let cleared_count = lighting.update_and_dispatch(
                &queue,
                &mut clear_enc,
                &frame_bg,
                Vec3::new(8.0, 12.0, 8.0),
                sun,
                false,
                64,
            );
            assert_eq!(cleared_count, 0);
            queue.submit(std::iter::once(clear_enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }

        let err = pollster::block_on(device.pop_error_scope());
        assert!(err.is_none(), "wgpu validation error: {err:?}");
    }

    #[test]
    fn viewmodel_cube_stays_unclipped_with_three_visible_faces() {
        let cam = DualCamera::new(Vec3::ZERO);
        for aspect in [16.0_f32 / 9.0, 4.0_f32 / 3.0] {
            for swing in [0.0_f32, 0.34, 0.5, 1.0] {
                let vm = ViewmodelState {
                    voxel: vox_voxel::VoxelId::OAK_PLANKS,
                    swing,
                    bob_offset: [0.0, 0.0],
                    visible: true,
                };
                let u = build_viewmodel_uniforms(vm, &cam, aspect);
                let mvp = Mat4::from_cols_array_2d(&u.model_view_proj);
                // Every corner of the [-1..+1]^3 cube must project strictly inside the viewport
                for sx in [-1.0_f32, 1.0] {
                    for sy in [-1.0_f32, 1.0] {
                        for sz in [-1.0_f32, 1.0] {
                            let clip = mvp * glam::Vec4::new(sx, sy, sz, 1.0);
                            assert!(clip.w > 0.1, "corner behind camera at swing={swing}");
                            let ndc = clip.truncate() / clip.w;
                            assert!(
                                ndc.x.is_finite()
                                    && ndc.y.is_finite()
                                    && ndc.x > -0.95
                                    && ndc.x < 0.96
                                    && ndc.y > -0.94
                                    && ndc.y < 0.94,
                                "viewmodel corner ({sx},{sy},{sz}) clipped at aspect={aspect:.2} swing={swing}: ndc={ndc:?}"
                            );
                        }
                    }
                }
                // Verify 3 distinct faces (+X, +Y, +Z) project with positive CCW screen area (front-facing!)
                let face_quads: [([f32; 3], [f32; 3], [f32; 3]); 3] = [
                    ([1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0]),   // +X
                    ([-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),    // +Y
                    ([-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0]),    // +Z
                ];
                for (fi, (a, b, c)) in face_quads.into_iter().enumerate() {
                    let pa = {
                        let cl = mvp * glam::Vec4::new(a[0], a[1], a[2], 1.0);
                        cl.truncate() / cl.w
                    };
                    let pb = {
                        let cl = mvp * glam::Vec4::new(b[0], b[1], b[2], 1.0);
                        cl.truncate() / cl.w
                    };
                    let pc = {
                        let cl = mvp * glam::Vec4::new(c[0], c[1], c[2], 1.0);
                        cl.truncate() / cl.w
                    };
                    let signed_area_2 = (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x);
                    assert!(
                        signed_area_2 > 0.005,
                        "viewmodel face {fi} not clearly visible at aspect={aspect:.2} swing={swing}: area2={signed_area_2:.5}"
                    );
                }
            }
        }
    }

    #[test]
    fn frame_and_post_uniforms_are_16b_aligned() {
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 256);
        assert_eq!(std::mem::size_of::<FrameUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<PostUniforms>(), 64);
        assert_eq!(std::mem::size_of::<PostUniforms>() % 16, 0);
    }

    #[test]
    fn block_outline_emits_12_edges_24_vertices() {
        let verts = LineVertex::block_outline(Vec3::ZERO, Vec3::ONE, [1.0, 1.0, 1.0, 0.9]);
        assert_eq!(verts.len(), 24);
    }

    #[test]
    fn surface_format_prefers_non_srgb_unorm_for_egui_and_agx_srgb_output() {
        let caps_win = [
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        assert_eq!(
            select_surface_format(&caps_win),
            wgpu::TextureFormat::Bgra8Unorm
        );

        let caps_rgba_only = [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        assert_eq!(
            select_surface_format(&caps_rgba_only),
            wgpu::TextureFormat::Rgba8Unorm
        );

        let caps_srgb_fallback = [wgpu::TextureFormat::Bgra8UnormSrgb];
        assert_eq!(
            select_surface_format(&caps_srgb_fallback),
            wgpu::TextureFormat::Bgra8UnormSrgb
        );
    }
}
