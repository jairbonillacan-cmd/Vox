//! Renderer principal de Vox sobre `wgpu` (Backend Vulkan nativo).
//! Prioriza GPU discreta Vulkan (ej. AMD Radeon RX 9060 XT), renderiza:
//! 1. Cielo atmosférico físico Rayleigh/Mie (fullscreen triangle).
//! 2. Chunks `64³` opacos con Binary Greedy Meshing + `Texture2DArray` 16×16 + viento senoidal.
//! 3. Nubes voxelizadas macro (`16×16`) con sombreado solar y deriva continua.
//! 4. Superficie de agua translúcida con reflejos Fresnel y brillos solares.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use vox_core::ChunkPos;
use vox_voxel::{
    CHUNK_SIZE,
    mesher::{ChunkMesh, PackedVoxelVertex},
};
use vox_worldgen::CloudVoxel;
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::{
    CameraMode, RenderConfig, RenderStats,
    camera::DualCamera,
    textures::create_voxel_texture_array,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4], // xyz = pos, w = time_sec
    sun_dir: [f32; 4],    // xyz = normalized sun dir, w = is_isometric (0/1)
    fog_params: [f32; 4], // x = fog_start, y = fog_end, z = aspect, w = unused
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CloudVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct GpuChunk {
    dynamic_offset: u32,
    opaque: Option<GpuMesh>,
    water: Option<GpuMesh>,
}

/// Información del adaptador GPU seleccionado para telemetría y diagnóstico.
#[derive(Debug, Clone)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
}

pub struct VoxRenderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,

    frame_uniform_buf: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,

    _voxel_texture: wgpu::Texture,
    texture_bind_group: wgpu::BindGroup,

    chunk_uniform_layout: wgpu::BindGroupLayout,
    chunk_uniform_buf: Option<wgpu::Buffer>,
    chunk_bind_group: Option<wgpu::BindGroup>,
    uniform_align: u32,

    sky_pipeline: wgpu::RenderPipeline,
    voxel_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    cloud_pipeline: wgpu::RenderPipeline,

    chunks: Vec<GpuChunk>,
    cloud_mesh: Option<GpuMesh>,
    total_opaque_quads: u64,
    total_water_quads: u64,

    pub adapter_info: AdapterSummary,
}

impl VoxRenderer {
    pub fn new(window: Arc<Window>, render_cfg: &RenderConfig) -> Result<Self, String> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let backends = if render_cfg.prefer_vulkan_backend {
            wgpu::Backends::VULKAN | wgpu::Backends::DX12
        } else {
            wgpu::Backends::PRIMARY
        };

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("No se pudo crear superficie wgpu: {e}"))?;

        // Seleccionar explícitamente la GPU discreta Vulkan (evita elegir iGPU en CPUs con gráficos integrados)
        let adapter = pick_best_adapter(&instance, &surface, render_cfg.prefer_vulkan_backend)?;
        let info = adapter.get_info();
        let adapter_info = AdapterSummary {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: format!("{} ({})", info.driver, info.driver_info),
        };
        tracing::info!(
            "GPU seleccionada: {} | Backend: {} | Tipo: {} | Driver: {}",
            adapter_info.name,
            adapter_info.backend,
            adapter_info.device_type,
            adapter_info.driver
        );

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vox_gpu_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Error al inicializar dispositivo GPU: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let present_mode = if render_cfg.vsync {
            wgpu::PresentMode::AutoVsync
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::AutoVsync
        };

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

        let depth_view = create_depth_view(&device, width, height);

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
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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

        // --- Texture2DArray 16×16 pixel-art (Group 1 en voxel) ---
        let (voxel_texture, texture_view, sampler) = create_voxel_texture_array(&device, &queue);
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_texture_layout"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_texture_bg"),
            layout: &texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        // --- Uniforme dinámico de origen de chunk (un solo buffer + offset dinámico por chunk) ---
        let uniform_align = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let chunk_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vox_chunk_origin_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                }],
            });

        // --- Pipelines ---
        let sky_pipeline = create_sky_pipeline(&device, surface_format, &frame_layout);
        let voxel_pipeline = create_voxel_pipeline(
            &device,
            surface_format,
            &frame_layout,
            &texture_layout,
            &chunk_uniform_layout,
        );
        let water_pipeline =
            create_water_pipeline(&device, surface_format, &frame_layout, &chunk_uniform_layout);
        let cloud_pipeline = create_cloud_pipeline(&device, surface_format, &frame_layout);

        Ok(Self {
            surface,
            device,
            queue,
            surface_config,
            depth_view,
            frame_uniform_buf,
            frame_bind_group,
            _voxel_texture: voxel_texture,
            texture_bind_group,
            chunk_uniform_layout,
            chunk_uniform_buf: None,
            chunk_bind_group: None,
            uniform_align,
            sky_pipeline,
            voxel_pipeline,
            water_pipeline,
            cloud_pipeline,
            chunks: Vec::new(),
            cloud_mesh: None,
            total_opaque_quads: 0,
            total_water_quads: 0,
            adapter_info,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.depth_view = create_depth_view(&self.device, width, height);
    }

    pub fn aspect(&self) -> f32 {
        self.surface_config.width as f32 / self.surface_config.height.max(1) as f32
    }

    /// Sube a GPU todos los chunks mesheados usando un único buffer de orígenes con offset dinámico.
    pub fn upload_chunks(&mut self, chunk_meshes: &[(ChunkPos, ChunkMesh)]) {
        self.chunks.clear();
        self.total_opaque_quads = 0;
        self.total_water_quads = 0;

        let active: Vec<&(ChunkPos, ChunkMesh)> = chunk_meshes
            .iter()
            .filter(|(_, m)| !m.opaque.is_empty() || !m.water.is_empty())
            .collect();

        if active.is_empty() {
            self.chunk_uniform_buf = None;
            self.chunk_bind_group = None;
            return;
        }

        let stride = self.uniform_align as usize;
        let mut uniform_bytes = vec![0u8; active.len() * stride];

        for (i, (pos, mesh)) in active.iter().enumerate() {
            let origin: [f32; 4] = [
                (pos.0.x * CHUNK_SIZE as i32) as f32,
                (pos.0.y * CHUNK_SIZE as i32) as f32,
                (pos.0.z * CHUNK_SIZE as i32) as f32,
                0.0,
            ];
            let offset = i * stride;
            uniform_bytes[offset..offset + 16].copy_from_slice(bytemuck::bytes_of(&origin));

            let opaque = if !mesh.opaque.is_empty() {
                self.total_opaque_quads += mesh.opaque.quad_count() as u64;
                Some(upload_voxel_mesh(&self.device, &mesh.opaque.vertices, &mesh.opaque.indices))
            } else {
                None
            };

            let water = if !mesh.water.is_empty() {
                self.total_water_quads += mesh.water.quad_count() as u64;
                Some(upload_voxel_mesh(&self.device, &mesh.water.vertices, &mesh.water.indices))
            } else {
                None
            };

            self.chunks.push(GpuChunk {
                dynamic_offset: offset as u32,
                opaque,
                water,
            });
        }

        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_chunk_origins_dynamic"),
                contents: &uniform_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_chunk_origins_bg"),
            layout: &self.chunk_uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            }],
        });

        self.chunk_uniform_buf = Some(buf);
        self.chunk_bind_group = Some(bg);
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
                ([[x1, y0, z1], [x1, y1, z1], [x1, y1, z0], [x1, y0, z0]], [1.0, 0.0, 0.0]),
                ([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]], [-1.0, 0.0, 0.0]),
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
        });
    }

    pub fn render(
        &mut self,
        camera: &DualCamera,
        sun_dir: Vec3,
        time_sec: f32,
        fog_range: (f32, f32),
    ) -> Result<RenderStats, wgpu::SurfaceError> {
        let aspect = self.aspect();
        let (vp, inv_vp, eye) = camera.matrices(aspect);
        let sun = sun_dir.normalize();
        let is_iso = if camera.mode == CameraMode::Isometric { 1.0 } else { 0.0 };

        let uniforms = FrameUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, time_sec],
            sun_dir: [sun.x, sun.y, sun.z, is_iso],
            fog_params: [fog_range.0, fog_range.1, aspect, 0.0],
        };
        self.queue
            .write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let output = self.surface.get_current_texture()?;
        let color_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vox_frame_encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.05,
                            g: 0.08,
                            b: 0.14,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1. Cielo atmosférico Rayleigh/Mie
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.draw(0..3, 0..1);

            // 2. Terreno, bosques y ruinas opacas
            if let Some(chunk_bg) = &self.chunk_bind_group {
                pass.set_pipeline(&self.voxel_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(1, &self.texture_bind_group, &[]);
                for chunk in &self.chunks {
                    if let Some(mesh) = &chunk.opaque {
                        pass.set_bind_group(2, chunk_bg, &[chunk.dynamic_offset]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
            }

            // 3. Nubes voxelizadas macro 16×16 (ocultas en isométrico para vista limpia de maqueta)
            if camera.mode == CameraMode::FirstPerson
                && let Some(clouds) = &self.cloud_mesh
            {
                pass.set_pipeline(&self.cloud_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_vertex_buffer(0, clouds.vertex_buffer.slice(..));
                pass.set_index_buffer(clouds.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..clouds.index_count, 0, 0..1);
            }

            // 4. Agua translúcida con reflejos Fresnel
            if let Some(chunk_bg) = &self.chunk_bind_group {
                pass.set_pipeline(&self.water_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                for chunk in &self.chunks {
                    if let Some(mesh) = &chunk.water {
                        pass.set_bind_group(1, chunk_bg, &[chunk.dynamic_offset]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        Ok(RenderStats {
            fps: 0.0,
            frame_time_ms: 0.0,
            visible_chunks: self.chunks.len() as u32,
            drawn_quads: self.total_opaque_quads + self.total_water_quads,
            probes_updated_this_frame: 0,
        })
    }

    pub fn stats_summary(&self) -> (usize, u64, u64) {
        (self.chunks.len(), self.total_opaque_quads, self.total_water_quads)
    }
}

fn pick_best_adapter(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
    prefer_vulkan: bool,
) -> Result<wgpu::Adapter, String> {
    if prefer_vulkan {
        let vk_adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        // Prioridad 1: GPU discreta sobre Vulkan (RX 9060 XT)
        if let Some(discrete) = vk_adapters.into_iter().find(|a| {
            a.is_surface_supported(surface) && a.get_info().device_type == wgpu::DeviceType::DiscreteGpu
        }) {
            return Ok(discrete);
        }
    }

    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(surface),
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No se encontró ninguna GPU compatible con Vulkan/DX12".to_string())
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
    }
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_depth_buffer"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn packed_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Uint32, 1 => Uint32];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<PackedVoxelVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

fn create_sky_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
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
                format,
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
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Always,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn create_voxel_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    frame_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_voxel_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/voxel.wgsl").into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_voxel_layout"),
        bind_group_layouts: &[frame_layout, texture_layout, chunk_layout],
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
                format,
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
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn create_water_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    frame_layout: &wgpu::BindGroupLayout,
    chunk_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vox_water_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/water.wgsl").into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vox_water_layout"),
        bind_group_layouts: &[frame_layout, chunk_layout],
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
                format,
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
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn create_cloud_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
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
                format,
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
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}
