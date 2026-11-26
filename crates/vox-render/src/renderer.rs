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
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use vox_core::{ChunkPos, GraphicsPreset, GraphicsSettings, WaterQuality};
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
    CameraMode, RenderConfig, RenderStats,
    camera::{DualCamera, Frustum},
    lighting::{BrickmapUploadData, GpuMaterialEntry, LightingSystem},
    textures::{VoxelTextureBundle, create_voxel_textures_with_anisotropy},
};

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const BLOOM_LEVELS: usize = 4;
const CLOUD_LAYER_HEIGHT: f32 = 276.0;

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
    _pad: f32,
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
    flora: wgpu::RenderPipeline,
    water_low: wgpu::RenderPipeline,
    cloud: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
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

    frame_uniform_buf: wgpu::Buffer,
    frame_layout: wgpu::BindGroupLayout,
    frame_bind_group: wgpu::BindGroup,

    _textures: VoxelTextureBundle,
    texture_layout: wgpu::BindGroupLayout,
    texture_bind_group: wgpu::BindGroup,

    chunk_origin_layout: wgpu::BindGroupLayout,

    lighting: LightingSystem,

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

    chunks: HashMap<ChunkPos, GpuChunk>,
    cloud_mesh: Option<GpuMesh>,
    debug_line_buf: Option<wgpu::Buffer>,
    debug_line_count: u32,
    total_opaque_quads: u64,
    total_foliage_quads: u64,
    total_flora_quads: u64,
    total_water_quads: u64,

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

        // Solicitar TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES si la GPU lo soporta para habilitar MSAA 2x nativo
        let adapter_features = adapter.features();
        let required_features =
            adapter_features & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;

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
        let depth_resolve_pipeline = create_depth_resolve_pipeline(&device, &depth_resolve_layout);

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
            create_bloom_pipelines(&device, &bloom_layout);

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
        let post_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_post_uniforms"),
            contents: bytemuck::bytes_of(&PostUniforms {
                bloom_intensity: settings.bloom_intensity,
                exposure: 0.98,
                vignette: 0.12,
                output_is_srgb: if surface_format.is_srgb() { 1.0 } else { 0.0 },
                volumetric_intensity: 0.0,
                vol_texel_x: 1.0 / (width / 2).max(1) as f32,
                vol_texel_y: 1.0 / (height / 2).max(1) as f32,
                _pad: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let post_pipeline = create_post_pipeline(&device, surface_format, &post_layout);

        let msaa_pipelines = create_msaa_pipelines(
            &device,
            active_msaa_samples,
            &frame_layout,
            &texture_layout,
            &chunk_origin_layout,
            &lighting.fragment_layout,
        );

        let (rw, rh) = scaled_dimensions(width, height, settings.render_scale);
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
            frame_uniform_buf,
            frame_layout,
            frame_bind_group,
            _textures: textures,
            texture_layout,
            texture_bind_group,
            chunk_origin_layout,
            lighting,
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
            chunks: HashMap::new(),
            cloud_mesh: None,
            debug_line_buf: None,
            debug_line_count: 0,
            total_opaque_quads: 0,
            total_foliage_quads: 0,
            total_flora_quads: 0,
            total_water_quads: 0,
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
                self.active_msaa_samples,
                &self.frame_layout,
                &self.texture_layout,
                &self.chunk_origin_layout,
                &self.lighting.fragment_layout,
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
        self.remove_chunk(pos);

        if opaque_i.is_empty() && foliage_i.is_empty() && flora_i.is_empty() && water_i.is_empty() {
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

        self.chunks.insert(
            pos,
            GpuChunk {
                pos,
                _origin_buf: origin_buf,
                origin_bg,
                opaque,
                foliage,
                flora,
                water,
            },
        );
    }

    /// Inserta o reemplaza un chunk usando directamente `vox_voxel::mesher::ChunkMesh`.
    pub fn upsert_chunk(&mut self, pos: ChunkPos, mesh: &ChunkMesh) {
        self.upsert_chunk_slices(
            pos,
            &mesh.opaque.vertices,
            &mesh.opaque.indices,
            &mesh.foliage.vertices,
            &mesh.foliage.indices,
            &mesh.flora.vertices,
            &mesh.flora.indices,
            &mesh.water.vertices,
            &mesh.water.indices,
        );
    }

    /// Elimina un chunk de VRAM en O(1) actualizando los contadores de quads.
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> bool {
        if let Some(old) = self.chunks.remove(&pos) {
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
            true
        } else {
            false
        }
    }

    /// Vacía todos los chunks cargados en VRAM.
    pub fn clear_chunks(&mut self) {
        self.chunks.clear();
        self.total_opaque_quads = 0;
        self.total_foliage_quads = 0;
        self.total_flora_quads = 0;
        self.total_water_quads = 0;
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
        self.lighting.upload_brickmap(&self.device, &self.queue, data);
    }

    /// Sube directamente un `vox_voxel::brickmap::GpuBrickmapVolume`.
    pub fn upload_brickmap_volume(&mut self, volume: &GpuBrickmapVolume) {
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
    }

    /// Actualiza las líneas 3D de depuración/interacción (contorno de bloque y cuerda del gancho).
    pub fn set_debug_lines(&mut self, lines: &[LineVertex]) {
        if lines.is_empty() {
            self.debug_line_buf = None;
            self.debug_line_count = 0;
            return;
        }
        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_debug_lines_vb"),
                contents: bytemuck::cast_slice(lines),
                usage: wgpu::BufferUsages::VERTEX,
            });
        self.debug_line_buf = Some(buf);
        self.debug_line_count = lines.len() as u32;
    }

    pub fn clear_debug_lines(&mut self) {
        self.debug_line_buf = None;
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
        let aspect = self.aspect();
        let (vp, inv_vp, eye) = camera.matrices(aspect);
        let sun = sun_dir.normalize();
        let is_iso = if camera.mode == CameraMode::Isometric { 1.0 } else { 0.0 };

        // Rayos volumétricos crepusculares: activos SOLO en High / Ultra / Extreme (0 coste en Low y Medium!)
        let volumetric_enabled = self.settings.rt_sun_shadows
            && self.settings.probe_gi_enabled
            && self.settings.rt_shadow_steps >= 112;
        let (vol_strength, vol_steps) = if !volumetric_enabled {
            (0.0, 0.0)
        } else if self.settings.rt_shadow_steps >= 192 {
            (1.15, 12.0)
        } else {
            (1.0, 10.0)
        };

        let effective_fog_start = fog_range.0.max(40.0);
        let effective_fog_end = fog_range.1.max(effective_fog_start + 80.0);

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
        };
        self.queue
            .write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let post_uniforms = PostUniforms {
            bloom_intensity: self.settings.bloom_intensity,
            exposure: 0.98,
            vignette: 0.12,
            output_is_srgb: if self.surface_config.format.is_srgb() { 1.0 } else { 0.0 },
            volumetric_intensity: vol_strength,
            vol_texel_x: 1.0 / self.targets.volumetric_width.max(1) as f32,
            vol_texel_y: 1.0 / self.targets.volumetric_height.max(1) as f32,
            _pad: 0.0,
        };
        self.queue
            .write_buffer(&self.post_uniform_buf, 0, bytemuck::bytes_of(&post_uniforms));

        // Frustum culling + ordenación estricta front-to-back por distancia² para máximo Early-Z / Hi-Z
        let frustum = Frustum::from_view_proj_reversed_z(vp);
        let chunk_half = CHUNK_SIZE as f32 * 0.5;
        let chunk_size_f = CHUNK_SIZE as f32;
        let mut visible_sorted: Vec<(f32, &GpuChunk)> = self
            .chunks
            .values()
            .filter(|c| frustum.is_chunk_visible(c.pos))
            .map(|c| {
                let center = Vec3::new(
                    c.pos.0.x as f32 * chunk_size_f + chunk_half,
                    c.pos.0.y as f32 * chunk_size_f + chunk_half,
                    c.pos.0.z as f32 * chunk_size_f + chunk_half,
                );
                (center.distance_squared(eye), c)
            })
            .collect();
        visible_sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let mut drawn_quads: u64 = 0;
        let mut has_visible_water = false;
        let mut has_visible_flora = false;
        for &(_, c) in &visible_sorted {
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
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vox_frame_encoder"),
            });

        // 0. Compute Shader: World-Space Cached Light Probes RTGI (bypass coste cero si desactivado)
        let probes_updated = self.lighting.update_and_dispatch(
            &self.queue,
            &mut encoder,
            &self.frame_bind_group,
            camera.position,
            sun,
            self.settings.probe_gi_enabled,
            self.settings.probe_updates_per_frame,
        );

        // 1. Depth-Only Pre-Pass (cero fragment shader, front-to-back) sobre Reversed-Z MSAA:
        //    garantiza 0% overdraw en sombras ray-traced DDA y Probe RTGI de `voxel.wgsl`!
        {
            let mut zpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox_depth_prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        // Reversed-Z: el infinito se limpia a 0.0
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            zpass.set_pipeline(&self.msaa_pipelines.depth_prepass);
            zpass.set_bind_group(0, &self.frame_bind_group, &[]);
            for &(_, chunk) in &visible_sorted {
                if let Some(mesh) = &chunk.opaque {
                    zpass.set_bind_group(1, &chunk.origin_bg, &[]);
                    zpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    zpass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    zpass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            for &(_, chunk) in &visible_sorted {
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

        // 2. Pasada principal HDR (MSAA 1x/2x/4x, reutiliza depth buffer del Pre-Pass con `LoadOp::Load`)
        {
            let (color_view, resolve_target) = match &self.targets.hdr_msaa_view {
                Some(msaa_v) => (msaa_v, Some(&self.targets.hdr_resolved_view)),
                None => (&self.targets.hdr_resolved_view, None),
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
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 2a. Terreno opaco + follaje PBR (`depth_compare = Equal`, 0% overdraw!)
            pass.set_pipeline(&self.msaa_pipelines.voxel);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, &self.texture_bind_group, &[]);
            pass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
            for &(_, chunk) in &visible_sorted {
                if let Some(mesh) = &chunk.opaque {
                    pass.set_bind_group(2, &chunk.origin_bg, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            for &(_, chunk) in &visible_sorted {
                if let Some(mesh) = &chunk.foliage {
                    pass.set_bind_group(2, &chunk.origin_bg, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }

            // 2a-bis. Flora 3D cruzada alpha-cutout y penachos plumosos exteriores (`cull_mode: None`, `depth_write: true`)
            if has_visible_flora {
                pass.set_pipeline(&self.msaa_pipelines.flora);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &self.texture_bind_group, &[]);
                pass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
                for &(_, chunk) in &visible_sorted {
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

            // 2b. Cielo atmosférico Rayleigh/Mie + estrellas + aurora (`depth_compare = Equal` en z=0.0 -> 0 píxeles tras terreno/flora!)
            pass.set_pipeline(&self.msaa_pipelines.sky);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.draw(0..3, 0..1);

            // 2c. Agua ligera directa en `WaterQuality::Low` (omite depth_resolve + copias de escena completamente!)
            if use_low_water_fast_path {
                pass.set_pipeline(&self.msaa_pipelines.water_low);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                for &(_, chunk) in &visible_sorted {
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

            // 2d. Nubes macro voxelizadas 16×16 (ocultas en isométrico para vista de maqueta limpia)
            if camera.mode == CameraMode::FirstPerson
                && let Some(clouds) = &self.cloud_mesh
            {
                pass.set_pipeline(&self.msaa_pipelines.cloud);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, clouds.vertex_buffer.slice(..));
                pass.set_index_buffer(clouds.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..clouds.index_count, 0, 0..1);
            }

            // 2e. Líneas 3D (contorno de bloque apuntado + cable del gancho)
            if let Some(line_buf) = &self.debug_line_buf
                && self.debug_line_count >= 2
            {
                pass.set_pipeline(&self.msaa_pipelines.lines);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, line_buf.slice(..));
                pass.draw(0..self.debug_line_count, 0..1);
            }
        }

        let need_refractive_water = has_visible_water && !use_low_water_fast_path;

        // 3a. Depth Resolve compartido (una sola vez si MSAA > 1 y se usa agua refractiva o rayos volumétricos!)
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

        // 3b. Snapshot + Agua Refractiva Beer-Lambert con sombras DDA y estelas de viento (solo Medium/High con agua visible)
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
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            wpass.set_pipeline(&self.water_pipeline);
            wpass.set_bind_group(0, &self.frame_bind_group, &[]);
            wpass.set_bind_group(2, &self.targets.water_scene_bg, &[]);
            wpass.set_bind_group(3, &self.lighting.fragment_bind_group, &[]);
            for &(_, chunk) in &visible_sorted {
                if let Some(mesh) = &chunk.water {
                    wpass.set_bind_group(1, &chunk.origin_bg, &[]);
                    wpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    wpass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    wpass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }

        // 3c. Rayos Volumétricos Crepusculares a media resolución (SOLO High / Ultra / Extreme — 0 coste en Low y Medium!)
        if volumetric_enabled {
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
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            vpass.set_pipeline(&self.volumetric_pipeline);
            vpass.set_bind_group(0, &self.frame_bind_group, &[]);
            vpass.set_bind_group(1, &self.lighting.fragment_bind_group, &[]);
            vpass.set_bind_group(2, &self.targets.volumetric_depth_bg, &[]);
            vpass.draw(0..3, 0..1);
        }

        // 4. Cadena física de Bloom HDR de 4 niveles (Karis prefilter -> downsamples -> upsamples aditivos)
        if self.settings.bloom_intensity > 0.001 {
            // Prefilter HDR -> bloom[0]
            run_fullscreen_pass(
                &mut encoder,
                "vox_bloom_prefilter",
                &self.targets.bloom_levels[0].view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &self.bloom_prefilter_pipeline,
                &self.targets.bloom_prefilter_bg,
            );
            // Downsample bloom[0] -> [1] -> [2] -> [3]
            for i in 0..(BLOOM_LEVELS - 1) {
                run_fullscreen_pass(
                    &mut encoder,
                    "vox_bloom_downsample",
                    &self.targets.bloom_levels[i + 1].view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    &self.bloom_downsample_pipeline,
                    &self.targets.bloom_down_bgs[i],
                );
            }
            // Upsample aditivo bloom[3] -> [2] -> [1] -> [0]
            for i in (0..(BLOOM_LEVELS - 1)).rev() {
                run_fullscreen_pass(
                    &mut encoder,
                    "vox_bloom_upsample",
                    &self.targets.bloom_levels[i].view,
                    wgpu::LoadOp::Load,
                    &self.bloom_upsample_pipeline,
                    &self.targets.bloom_up_bgs[i],
                );
            }
        }

        // 5. Post-Proceso final (HDR + Bloom + AgX Filmic Tone Mapping -> swapchain/capture)
        run_fullscreen_pass(
            &mut encoder,
            "vox_agx_post_pass",
            target_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            &self.post_pipeline,
            &self.targets.post_bg,
        );

        // 6. Overlay nativo egui-wgpu 0.31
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

        // Copia opcional para captura PNG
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

        let stats = RenderStats {
            fps: 0.0,
            frame_time_ms: 0.0,
            visible_chunks: visible_sorted.len() as u32,
            drawn_quads,
            probes_updated_this_frame: probes_updated,
            loaded_chunks: self.chunks.len() as u32,
        };
        (stats, freed_textures)
    }

    pub fn stats_summary(&self) -> (usize, u64, u64) {
        (
            self.chunks.len(),
            self.total_opaque_quads + self.total_foliage_quads + self.total_flora_quads,
            self.total_water_quads,
        )
    }

    pub fn detailed_stats_summary(&self) -> (usize, u64, u64, u64) {
        (
            self.chunks.len(),
            self.total_opaque_quads,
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
        timestamp_writes: None,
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

fn create_msaa_pipelines(
    device: &wgpu::Device,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> MsaaPipelines {
    MsaaPipelines {
        depth_prepass: create_depth_prepass_pipeline(
            device,
            msaa_samples,
            frame_layout,
            chunk_layout,
        ),
        sky: create_sky_pipeline(device, msaa_samples, frame_layout),
        voxel: create_voxel_pipeline(
            device,
            msaa_samples,
            frame_layout,
            texture_layout,
            chunk_layout,
            lighting_layout,
        ),
        flora: create_flora_pipeline(
            device,
            msaa_samples,
            frame_layout,
            texture_layout,
            chunk_layout,
            lighting_layout,
        ),
        water_low: create_water_low_pipeline(device, msaa_samples, frame_layout, chunk_layout),
        cloud: create_cloud_pipeline(device, msaa_samples, frame_layout),
        lines: create_line_pipeline(device, msaa_samples, frame_layout),
    }
}

fn create_depth_prepass_pipeline(
    device: &wgpu::Device,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_depth_prepass_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/depth_prepass.wgsl").into()),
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
            // Reversed-Z Pre-Pass: más cercano tiene z mayor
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
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_water_low_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/water.wgsl").into()),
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

fn msaa_state(sample_count: u32) -> wgpu::MultisampleState {
    wgpu::MultisampleState {
        count: sample_count,
        mask: !0,
        alpha_to_coverage_enabled: false,
    }
}

fn create_sky_pipeline(
    device: &wgpu::Device,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_sky_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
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
            // Reversed-Z + Depth Pre-Pass: z == 0.0 solo en píxeles de cielo reales (Early-Z descarta todo el terreno!)
            depth_compare: wgpu::CompareFunction::Equal,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa_state(msaa_samples),
        multiview: None,
        cache: None,
    })
}

fn create_voxel_pipeline(
    device: &wgpu::Device,
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_voxel_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/voxel.wgsl").into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_voxel_layout"),
        bind_group_layouts: &[frame_layout, texture_layout, chunk_layout, lighting_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vox_voxel_pipeline"),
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
            depth_write_enabled: false,
            // Hardware Early-Z tras Depth Pre-Pass: cada píxel visible ejecuta DDA + RTGI a lo sumo UNA vez!
            depth_compare: wgpu::CompareFunction::Equal,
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
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_flora_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/voxel.wgsl").into()),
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
            // Doble cara para briznas de hierba, margaritas y penachos plumosos 3D
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            // Reversed-Z sobre el depth pre-pass: descarta flora oculta tras colinas y escribe profundidad exacta del recorte!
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
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    const CLOUD_ATTRS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_cloud_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/clouds.wgsl").into()),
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
    msaa_samples: u32,
    frame_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    const LINE_ATTRS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_lines_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lines.wgsl").into()),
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
    resolve_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_depth_resolve_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/depth_resolve.wgsl").into()),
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
    frame_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
    water_scene_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_water_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/water.wgsl").into()),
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
            depth_write_enabled: false,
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
    frame_layout: &wgpu::BindGroupLayout,
    lighting_layout: &wgpu::BindGroupLayout,
    volumetric_depth_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_volumetric_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/volumetric.wgsl").into()),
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
    bloom_layout: &wgpu::BindGroupLayout,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_bloom_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bloom.wgsl").into()),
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
    surface_format: wgpu::TextureFormat,
    post_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_post_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/post.wgsl").into()),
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

        let required_features =
            adapter.features() & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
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

        let mut scratch = vox_voxel::mesher::MesherScratch::new();
        let test_mesh =
            scratch.mesh_chunk(&test_chunk, &vox_voxel::mesher::ChunkNeighbors::default());
        assert!(!test_mesh.opaque.is_empty());
        assert!(!test_mesh.foliage.is_empty());
        assert!(!test_mesh.flora.is_empty());
        assert!(!test_mesh.water.is_empty());

        let opaque_gpu = upload_voxel_mesh(&device, &test_mesh.opaque.vertices, &test_mesh.opaque.indices);
        let foliage_gpu = upload_voxel_mesh(&device, &test_mesh.foliage.vertices, &test_mesh.foliage.indices);
        let flora_gpu = upload_voxel_mesh(&device, &test_mesh.flora.vertices, &test_mesh.flora.indices);
        let water_gpu = upload_voxel_mesh(&device, &test_mesh.water.vertices, &test_mesh.water.indices);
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
                _pad: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let dr_pipe = create_depth_resolve_pipeline(&device, &depth_resolve_layout);
        let water_pipe = create_water_pipeline(
            &device,
            &frame_layout,
            &chunk_layout,
            &water_scene_layout,
            &lighting.fragment_layout,
        );
        let vol_pipe = create_volumetric_pipeline(
            &device,
            &frame_layout,
            &lighting.fragment_layout,
            &volumetric_depth_layout,
        );
        let (bloom_pre, bloom_down, bloom_up) = create_bloom_pipelines(&device, &bloom_layout);
        let post_pipe =
            create_post_pipeline(&device, wgpu::TextureFormat::Bgra8Unorm, &post_layout);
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
                msaa,
                &frame_layout,
                &texture_layout,
                &chunk_layout,
                &lighting.fragment_layout,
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

            // 1. Depth-Only Pre-Pass (cero fragment shader) sobre opacos + follaje
            {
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

            // 2. Main HDR MSAA pass (`LoadOp::Load` + `voxel` Equal + `sky` Equal + `water_low`)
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
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&pipes.voxel);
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

                pass.set_pipeline(&pipes.sky);
                pass.set_bind_group(0, &frame_bg, &[]);
                pass.draw(0..3, 0..1);

                if req_msaa == 1 {
                    // Validar también la ruta rápida `WaterQuality::Low` sin copias ni depth_resolve
                    pass.set_pipeline(&pipes.water_low);
                    pass.set_bind_group(0, &frame_bg, &[]);
                    pass.set_bind_group(1, &chunk_origin_bg, &[]);
                    pass.set_vertex_buffer(0, water_gpu.vertex_buffer.slice(..));
                    pass.set_index_buffer(water_gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..water_gpu.index_count, 0, 0..1);
                }
            }

            // 3. Depth Resolve + Refractive Water pass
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
            );
            for i in 0..(BLOOM_LEVELS - 1) {
                run_fullscreen_pass(
                    &mut encoder,
                    "test_bloom_down",
                    &targets.bloom_levels[i + 1].view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    &bloom_down,
                    &targets.bloom_down_bgs[i],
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

        let err = pollster::block_on(device.pop_error_scope());
        assert!(err.is_none(), "wgpu validation error: {err:?}");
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
