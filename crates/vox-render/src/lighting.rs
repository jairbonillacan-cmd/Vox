//! Sistema de iluminación en tiempo real de Vox:
//! - Contrato congelado de **GPU Brickmap** (`48 × 16 × 48` bricks de `8³` = `384 × 128 × 384` voxels)
//!   compartido byte-a-byte con `vox_voxel::brickmap` para sombras solares DDA y rebotes RTGI.
//! - **World-Space Cached Light Probes RTGI** (arquitectura `@jj3maj`):
//!   grilla 3D deslizante toroidal de `32 × 16 × 32` (`16,384` probes, espaciado `6.0` bloques = `192 × 96 × 192` m),
//!   con caché persistente (0 rayos/frame en probes limpias), invalidación local `stale` al editar bloques,
//!   y planificador round-robin priorizado por distancia en Compute Shader (`rtgi_probes.wgsl`).

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use vox_voxel::VoxelId;
use wgpu::util::DeviceExt;

pub const BRICKMAP_W: usize = 48;
pub const BRICKMAP_H: usize = 16;
pub const BRICKMAP_D: usize = 48;
pub const BRICKMAP_CELLS: usize = BRICKMAP_W * BRICKMAP_H * BRICKMAP_D; // 36,864
pub const UNIFORM_BRICK_FLAG: u32 = 0x8000_0000;
pub const MAX_GPU_MATERIALS: usize = 128;

pub const PROBE_GRID_X: u32 = 32;
pub const PROBE_GRID_Y: u32 = 16;
pub const PROBE_GRID_Z: u32 = 32;
pub const PROBE_COUNT: usize = (PROBE_GRID_X * PROBE_GRID_Y * PROBE_GRID_Z) as usize; // 16,384
pub const PROBE_SPACING: f32 = 6.0;
pub const MAX_PROBE_UPDATES_PER_FRAME: usize = 512;

/// Cabecera uniforme del GPU Brickmap (32 bytes, alineado con `vox_voxel::brickmap::GpuBrickmapHeader`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuBrickmapHeader {
    /// `[bx0, by0, bz0, valid_flag]` (`valid_flag = 1` cuando hay datos subidos).
    pub origin_bricks: [i32; 4],
    /// `[48, 16, 48, detailed_brick_count]`.
    pub dims_bricks: [u32; 4],
}

/// Entrada PBR/emisiva de material para la LUT en GPU (32 bytes, 128 entradas = 4 KB).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuMaterialEntry {
    /// `.xyz` = albedo lineal RGB, `.w` = roughness.
    pub albedo_roughness: [f32; 4],
    /// `.xyz` = emisión HDR lineal RGB, `.w` = `0.0` opaque / `1.0` foliage / `2.0` water.
    pub emissive_flags: [f32; 4],
}

/// Vista prestada para subir un `GpuBrickmapVolume` a GPU sin copias innecesarias.
pub struct BrickmapUploadData<'a> {
    pub origin_bricks: [i32; 4],
    pub dims_bricks: [u32; 4],
    pub brick_grid: &'a [u32],
    pub brick_occupancy: &'a [u32],
    pub brick_materials: &'a [u32],
    pub materials_lut: &'a [GpuMaterialEntry],
}

/// Uniforme de estado de la grilla de Light Probes RTGI (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ProbeGridUniforms {
    /// `[ox, oy, oz, enabled_flag]` en coordenadas de celda de probe (`mundo = coord * PROBE_SPACING`).
    pub origin_probes: [i32; 4],
    /// `[grid_x, grid_y, grid_z, dispatch_count]`.
    pub dims_and_dispatch: [u32; 4],
    /// `x = spacing`, `y = rays_per_probe`, `z = frame_index`, `w = valid_brickmap`.
    pub params: [f32; 4],
}

/// Estructura GPU de una Light Probe direccional (6 caras + metadatos = 112 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLightProbe {
    /// Irradiancia lineal direccional para `+X, -X, +Y, -Y, +Z, -Z` (`.w` = sky visibility).
    pub faces: [[f32; 4]; 6],
    /// `.xyz` = posición de muestreo en mundo, `.w` = `> 0.5` si válida (no enterrada en roca).
    pub pos_valid: [f32; 4],
}

/// Entrada de la cola de despacho de compute shader:
/// bits 0..16 = índice de slot en `probes`, bit 16 = flag `is_stale` (snap inmediato sin histéresis).
#[inline]
fn pack_dispatch_entry(slot: u32, stale: bool) -> u32 {
    (slot & 0xFFFF) | if stale { 1 << 16 } else { 0 }
}

/// Construye la LUT predeterminada de 128 materiales directamente desde `vox_voxel::VoxelId::visual()`.
pub fn default_materials_lut() -> [GpuMaterialEntry; MAX_GPU_MATERIALS] {
    let mut lut = [GpuMaterialEntry::default(); MAX_GPU_MATERIALS];
    for (i, entry) in lut.iter_mut().enumerate() {
        let vid = VoxelId(i as u16);
        let vis = vid.visual();
        let flag = if vis.is_water {
            2.0
        } else if vis.is_foliage {
            1.0
        } else {
            0.0
        };
        *entry = GpuMaterialEntry {
            albedo_roughness: [
                vis.albedo_rgb[0],
                vis.albedo_rgb[1],
                vis.albedo_rgb[2],
                vis.roughness,
            ],
            emissive_flags: [
                vis.emissive_rgb[0],
                vis.emissive_rgb[1],
                vis.emissive_rgb[2],
                flag,
            ],
        };
    }
    lut
}

#[inline]
pub fn probe_slot_index(gx: i32, gy: i32, gz: i32) -> usize {
    let sx = gx.rem_euclid(PROBE_GRID_X as i32) as usize;
    let sy = gy.rem_euclid(PROBE_GRID_Y as i32) as usize;
    let sz = gz.rem_euclid(PROBE_GRID_Z as i32) as usize;
    sx + sz * PROBE_GRID_X as usize + sy * (PROBE_GRID_X * PROBE_GRID_Z) as usize
}

/// Gestiona los buffers del GPU Brickmap, la caché toroidal de Light Probes y el Compute Shader RTGI.
pub struct LightingSystem {
    header_buf: wgpu::Buffer,
    brick_grid_buf: wgpu::Buffer,
    brick_occ_buf: wgpu::Buffer,
    brick_mat_buf: wgpu::Buffer,
    materials_lut_buf: wgpu::Buffer,
    brick_occ_cap_u32: usize,
    brick_mat_cap_u32: usize,

    probe_uniform_buf: wgpu::Buffer,
    probes_buf: wgpu::Buffer,
    dispatch_buf: wgpu::Buffer,

    pub fragment_layout: wgpu::BindGroupLayout,
    pub fragment_bind_group: wgpu::BindGroup,

    compute_layout: wgpu::BindGroupLayout,
    compute_bind_group: wgpu::BindGroup,
    compute_pipeline: wgpu::ComputePipeline,

    brickmap_valid: bool,
    probe_origin: IVec3,
    probe_origin_initialized: bool,
    /// Coordenada de celda mundial actual almacenada en cada slot toroidal.
    slot_coords: Vec<IVec3>,
    slot_stale: Vec<bool>,
    stale_count: usize,
    rr_near_cursor: usize,
    rr_far_cursor: usize,
    frame_counter: u32,
    last_sun_dir: Vec3,
    pub probes_updated_last_frame: u32,
}

impl LightingSystem {
    pub fn new(device: &wgpu::Device, frame_layout: &wgpu::BindGroupLayout) -> Self {
        let header = GpuBrickmapHeader {
            origin_bricks: [0, 0, 0, 0],
            dims_bricks: [BRICKMAP_W as u32, BRICKMAP_H as u32, BRICKMAP_D as u32, 0],
        };
        let header_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_brickmap_header"),
            contents: bytemuck::bytes_of(&header),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let empty_grid = vec![0u32; BRICKMAP_CELLS];
        let brick_grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_brick_grid"),
            contents: bytemuck::cast_slice(&empty_grid),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // Capacidad inicial razonable (2048 bricks detallados) — crece dinámicamente si el mundo tiene más.
        let init_occ_u32 = 2048 * 16;
        let init_mat_u32 = 2048 * 128;
        let brick_occ_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_brick_occupancy"),
            size: (init_occ_u32 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let brick_mat_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_brick_materials"),
            size: (init_mat_u32 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lut = default_materials_lut();
        let materials_lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_materials_lut"),
            contents: bytemuck::cast_slice(&lut),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let probe_uniform = ProbeGridUniforms {
            origin_probes: [0, 0, 0, 1],
            dims_and_dispatch: [PROBE_GRID_X, PROBE_GRID_Y, PROBE_GRID_Z, 0],
            params: [PROBE_SPACING, 40.0, 0.0, 0.0],
        };
        let probe_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_probe_grid_uniforms"),
            contents: bytemuck::bytes_of(&probe_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let init_probes = vec![GpuLightProbe::zeroed(); PROBE_COUNT];
        let probes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vox_rtgi_probes"),
            contents: bytemuck::cast_slice(&init_probes),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let dispatch_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_probe_dispatch_indices"),
            size: (MAX_PROBE_UPDATES_PER_FRAME * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Group 3 en voxel.wgsl (solo lectura en fragment: 3 storage buffers + 2 uniforms)
        let fragment_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_lighting_fragment_layout"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                storage_entry(1, wgpu::ShaderStages::FRAGMENT, true),
                storage_entry(2, wgpu::ShaderStages::FRAGMENT, true),
                uniform_entry(3, wgpu::ShaderStages::FRAGMENT),
                storage_entry(4, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });

        // Group 1 en rtgi_probes.wgsl (compute: 6 storage buffers + 2 uniforms)
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox_lighting_compute_layout"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, true),
                uniform_entry(5, wgpu::ShaderStages::COMPUTE),
                storage_entry(6, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(7, wgpu::ShaderStages::COMPUTE, true),
            ],
        });

        let fragment_bind_group = Self::create_fragment_bg(
            device,
            &fragment_layout,
            &header_buf,
            &brick_grid_buf,
            &brick_occ_buf,
            &probe_uniform_buf,
            &probes_buf,
        );
        let compute_bind_group = Self::create_compute_bg(
            device,
            &compute_layout,
            &header_buf,
            &brick_grid_buf,
            &brick_occ_buf,
            &brick_mat_buf,
            &materials_lut_buf,
            &probe_uniform_buf,
            &probes_buf,
            &dispatch_buf,
        );

        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vox_rtgi_probes_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/rtgi_probes.wgsl").into()),
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vox_rtgi_probes_pipeline_layout"),
                bind_group_layouts: &[frame_layout, &compute_layout],
                push_constant_ranges: &[],
            });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vox_rtgi_probes_pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("cs_update_probes"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            header_buf,
            brick_grid_buf,
            brick_occ_buf,
            brick_mat_buf,
            materials_lut_buf,
            brick_occ_cap_u32: init_occ_u32,
            brick_mat_cap_u32: init_mat_u32,
            probe_uniform_buf,
            probes_buf,
            dispatch_buf,
            fragment_layout,
            fragment_bind_group,
            compute_layout,
            compute_bind_group,
            compute_pipeline,
            brickmap_valid: false,
            probe_origin: IVec3::ZERO,
            probe_origin_initialized: false,
            slot_coords: vec![IVec3::new(i32::MIN, i32::MIN, i32::MIN); PROBE_COUNT],
            slot_stale: vec![true; PROBE_COUNT],
            stale_count: PROBE_COUNT,
            rr_near_cursor: 0,
            rr_far_cursor: 0,
            frame_counter: 0,
            last_sun_dir: Vec3::Y,
            probes_updated_last_frame: 0,
        }
    }

    fn create_fragment_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        header_buf: &wgpu::Buffer,
        brick_grid_buf: &wgpu::Buffer,
        brick_occ_buf: &wgpu::Buffer,
        probe_uniform_buf: &wgpu::Buffer,
        probes_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_lighting_fragment_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: header_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: brick_grid_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: brick_occ_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: probe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: probes_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_compute_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        header_buf: &wgpu::Buffer,
        brick_grid_buf: &wgpu::Buffer,
        brick_occ_buf: &wgpu::Buffer,
        brick_mat_buf: &wgpu::Buffer,
        materials_lut_buf: &wgpu::Buffer,
        probe_uniform_buf: &wgpu::Buffer,
        probes_buf: &wgpu::Buffer,
        dispatch_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_lighting_compute_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: header_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: brick_grid_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: brick_occ_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: brick_mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: materials_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: probe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: probes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: dispatch_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Sube los buffers del GPU Brickmap y redimensiona pools si es necesario.
    pub fn upload_brickmap(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &BrickmapUploadData<'_>,
    ) {
        let mut rebuilt = false;

        let occ_len = data.brick_occupancy.len().max(16);
        if occ_len > self.brick_occ_cap_u32 {
            let new_cap = occ_len.next_power_of_two();
            self.brick_occ_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vox_brick_occupancy"),
                size: (new_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.brick_occ_cap_u32 = new_cap;
            rebuilt = true;
        }

        let mat_len = data.brick_materials.len().max(128);
        if mat_len > self.brick_mat_cap_u32 {
            let new_cap = mat_len.next_power_of_two();
            self.brick_mat_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vox_brick_materials"),
                size: (new_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.brick_mat_cap_u32 = new_cap;
            rebuilt = true;
        }

        if rebuilt {
            self.fragment_bind_group = Self::create_fragment_bg(
                device,
                &self.fragment_layout,
                &self.header_buf,
                &self.brick_grid_buf,
                &self.brick_occ_buf,
                &self.probe_uniform_buf,
                &self.probes_buf,
            );
            self.compute_bind_group = Self::create_compute_bg(
                device,
                &self.compute_layout,
                &self.header_buf,
                &self.brick_grid_buf,
                &self.brick_occ_buf,
                &self.brick_mat_buf,
                &self.materials_lut_buf,
                &self.probe_uniform_buf,
                &self.probes_buf,
                &self.dispatch_buf,
            );
        }

        let header = GpuBrickmapHeader {
            origin_bricks: [
                data.origin_bricks[0],
                data.origin_bricks[1],
                data.origin_bricks[2],
                1, // valid flag
            ],
            dims_bricks: data.dims_bricks,
        };
        queue.write_buffer(&self.header_buf, 0, bytemuck::bytes_of(&header));

        let grid_count = data.brick_grid.len().min(BRICKMAP_CELLS);
        if grid_count > 0 {
            queue.write_buffer(
                &self.brick_grid_buf,
                0,
                bytemuck::cast_slice(&data.brick_grid[..grid_count]),
            );
        }
        if !data.brick_occupancy.is_empty() {
            queue.write_buffer(
                &self.brick_occ_buf,
                0,
                bytemuck::cast_slice(data.brick_occupancy),
            );
        }
        if !data.brick_materials.is_empty() {
            queue.write_buffer(
                &self.brick_mat_buf,
                0,
                bytemuck::cast_slice(data.brick_materials),
            );
        }
        if !data.materials_lut.is_empty() {
            let count = data.materials_lut.len().min(MAX_GPU_MATERIALS);
            queue.write_buffer(
                &self.materials_lut_buf,
                0,
                bytemuck::cast_slice(&data.materials_lut[..count]),
            );
        }

        if !self.brickmap_valid {
            self.brickmap_valid = true;
            // Primer brickmap válido: marcar todas las probes como stale para rellenar la caché rápido.
            self.slot_stale.fill(true);
            self.stale_count = PROBE_COUNT;
        }
    }

    /// Invalida localmente (`stale = true`) todas las probes dentro de `radius` metros de `world_pos`.
    /// Se llama al romper/colocar bloques o al encender/apagar emisivos (hongos, linternas, magma).
    pub fn mark_probes_stale(&mut self, world_pos: Vec3, radius: f32) {
        if !self.probe_origin_initialized {
            return;
        }
        let r = radius.max(PROBE_SPACING);
        let min_g = ((world_pos - Vec3::splat(r)) / PROBE_SPACING).floor().as_ivec3();
        let max_g = ((world_pos + Vec3::splat(r)) / PROBE_SPACING).ceil().as_ivec3();
        let r2 = r * r;

        let x0 = min_g.x.max(self.probe_origin.x);
        let x1 = max_g.x.min(self.probe_origin.x + PROBE_GRID_X as i32 - 1);
        let y0 = min_g.y.max(self.probe_origin.y);
        let y1 = max_g.y.min(self.probe_origin.y + PROBE_GRID_Y as i32 - 1);
        let z0 = min_g.z.max(self.probe_origin.z);
        let z1 = max_g.z.min(self.probe_origin.z + PROBE_GRID_Z as i32 - 1);

        for gy in y0..=y1 {
            for gz in z0..=z1 {
                for gx in x0..=x1 {
                    let center = Vec3::new(
                        gx as f32 * PROBE_SPACING + PROBE_SPACING * 0.5,
                        gy as f32 * PROBE_SPACING + PROBE_SPACING * 0.5,
                        gz as f32 * PROBE_SPACING + PROBE_SPACING * 0.5,
                    );
                    if center.distance_squared(world_pos) <= r2 {
                        let slot = probe_slot_index(gx, gy, gz);
                        if !self.slot_stale[slot] {
                            self.slot_stale[slot] = true;
                            self.stale_count += 1;
                        }
                    }
                }
            }
        }
    }

    /// Marca toda la caché de probes como `stale` (ej. cambio brusco de hora del día o teletransporte).
    pub fn invalidate_all_probes(&mut self) {
        self.slot_stale.fill(true);
        self.stale_count = PROBE_COUNT;
    }

    /// Desliza la ventana toroidal de probes alrededor del jugador, selecciona hasta `budget` probes
    /// priorizando `stale` cercanos + round-robin por distancia, y despacha `rtgi_probes.wgsl`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_and_dispatch(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame_bind_group: &wgpu::BindGroup,
        player_pos: Vec3,
        sun_dir: Vec3,
        probe_gi_enabled: bool,
        budget: u32,
    ) -> u32 {
        self.frame_counter = self.frame_counter.wrapping_add(1);

        // Si el sol saltó bruscamente (slider manual de hora del día), refrescar la caché rápidamente.
        if sun_dir.dot(self.last_sun_dir) < 0.992 {
            self.invalidate_all_probes();
            self.last_sun_dir = sun_dir;
        } else if self.frame_counter.is_multiple_of(30) {
            self.last_sun_dir = sun_dir;
        }

        // Centro de la ventana deslizante de probes alineado a PROBE_SPACING
        let desired_origin = IVec3::new(
            (player_pos.x / PROBE_SPACING).floor() as i32 - (PROBE_GRID_X as i32 / 2),
            ((player_pos.y / PROBE_SPACING).floor() as i32 - (PROBE_GRID_Y as i32 / 2)).max(-2),
            (player_pos.z / PROBE_SPACING).floor() as i32 - (PROBE_GRID_Z as i32 / 2),
        );

        if !self.probe_origin_initialized || desired_origin != self.probe_origin {
            self.probe_origin = desired_origin;
            self.probe_origin_initialized = true;
            // Marcar únicamente las celdas recién entradas al volumen toroidal (reutilización 97%!)
            for gy in 0..PROBE_GRID_Y as i32 {
                let wy = desired_origin.y + gy;
                for gz in 0..PROBE_GRID_Z as i32 {
                    let wz = desired_origin.z + gz;
                    for gx in 0..PROBE_GRID_X as i32 {
                        let wx = desired_origin.x + gx;
                        let world_coord = IVec3::new(wx, wy, wz);
                        let slot = probe_slot_index(wx, wy, wz);
                        if self.slot_coords[slot] != world_coord {
                            self.slot_coords[slot] = world_coord;
                            if !self.slot_stale[slot] {
                                self.slot_stale[slot] = true;
                                self.stale_count += 1;
                            }
                        }
                    }
                }
            }
        }

        let max_updates = (budget as usize).clamp(16, MAX_PROBE_UPDATES_PER_FRAME);
        let mut dispatch_list: Vec<u32> = Vec::with_capacity(max_updates);

        if probe_gi_enabled && self.brickmap_valid {
            // 1. Prioridad máxima: probes `stale` ordenadas por proximidad al jugador
            if self.stale_count > 0 {
                let mut stale_candidates: Vec<(f32, usize)> = Vec::new();
                for (slot, &is_stale) in self.slot_stale.iter().enumerate() {
                    if is_stale {
                        let c = self.slot_coords[slot];
                        let wp = Vec3::new(
                            c.x as f32 * PROBE_SPACING + PROBE_SPACING * 0.5,
                            c.y as f32 * PROBE_SPACING + PROBE_SPACING * 0.5,
                            c.z as f32 * PROBE_SPACING + PROBE_SPACING * 0.5,
                        );
                        stale_candidates.push((wp.distance_squared(player_pos), slot));
                    }
                }
                if stale_candidates.len() > max_updates {
                    stale_candidates.select_nth_unstable_by(max_updates, |a, b| {
                        a.0.total_cmp(&b.0)
                    });
                    stale_candidates.truncate(max_updates);
                }
                for (_, slot) in stale_candidates {
                    self.slot_stale[slot] = false;
                    self.stale_count = self.stale_count.saturating_sub(1);
                    dispatch_list.push(pack_dispatch_entry(slot as u32, true));
                }
            }

            // 2. Presupuesto restante: round-robin priorizado por distancia (60% anillo cercano, 40% volumen global)
            let remaining = max_updates.saturating_sub(dispatch_list.len());
            if remaining > 0 {
                let near_quota = (remaining * 3) / 5;
                let far_quota = remaining - near_quota;

                // Anillo cercano 12 × 8 × 12 centrado en el jugador
                const NEAR_X: usize = 12;
                const NEAR_Y: usize = 8;
                const NEAR_Z: usize = 12;
                const NEAR_TOTAL: usize = NEAR_X * NEAR_Y * NEAR_Z;
                let near_origin = IVec3::new(
                    self.probe_origin.x + (PROBE_GRID_X as i32 - NEAR_X as i32) / 2,
                    self.probe_origin.y + (PROBE_GRID_Y as i32 - NEAR_Y as i32) / 2,
                    self.probe_origin.z + (PROBE_GRID_Z as i32 - NEAR_Z as i32) / 2,
                );
                for _ in 0..near_quota {
                    let idx = self.rr_near_cursor % NEAR_TOTAL;
                    self.rr_near_cursor = (self.rr_near_cursor + 1) % NEAR_TOTAL;
                    let lx = (idx % NEAR_X) as i32;
                    let lz = ((idx / NEAR_X) % NEAR_Z) as i32;
                    let ly = (idx / (NEAR_X * NEAR_Z)) as i32;
                    let slot = probe_slot_index(
                        near_origin.x + lx,
                        near_origin.y + ly,
                        near_origin.z + lz,
                    );
                    dispatch_list.push(pack_dispatch_entry(slot as u32, false));
                }

                for _ in 0..far_quota {
                    let slot = self.rr_far_cursor % PROBE_COUNT;
                    self.rr_far_cursor = (self.rr_far_cursor + 1) % PROBE_COUNT;
                    dispatch_list.push(pack_dispatch_entry(slot as u32, false));
                }
            }
        }

        let dispatch_count = dispatch_list.len() as u32;
        self.probes_updated_last_frame = dispatch_count;

        let probe_uniform = ProbeGridUniforms {
            origin_probes: [
                self.probe_origin.x,
                self.probe_origin.y,
                self.probe_origin.z,
                if probe_gi_enabled && self.brickmap_valid {
                    1
                } else {
                    0
                },
            ],
            dims_and_dispatch: [PROBE_GRID_X, PROBE_GRID_Y, PROBE_GRID_Z, dispatch_count],
            params: [
                PROBE_SPACING,
                40.0,
                self.frame_counter as f32,
                if self.brickmap_valid { 1.0 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.probe_uniform_buf, 0, bytemuck::bytes_of(&probe_uniform));

        if dispatch_count > 0 {
            queue.write_buffer(&self.dispatch_buf, 0, bytemuck::cast_slice(&dispatch_list));
            let workgroups = dispatch_count.div_ceil(64);
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vox_rtgi_probes_compute_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, frame_bind_group, &[]);
            cpass.set_bind_group(1, &self.compute_bind_group, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }

        dispatch_count
    }

    pub fn is_brickmap_valid(&self) -> bool {
        self.brickmap_valid
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_brickmap_contract_sizes_and_alignment_match_wgsl() {
        assert_eq!(std::mem::size_of::<GpuBrickmapHeader>(), 32);
        assert_eq!(std::mem::size_of::<GpuMaterialEntry>(), 32);
        assert_eq!(std::mem::size_of::<ProbeGridUniforms>(), 48);
        assert_eq!(std::mem::size_of::<GpuLightProbe>(), 112);
        assert_eq!(BRICKMAP_CELLS, 36_864);
        assert_eq!(PROBE_COUNT, 16_384);
    }

    #[test]
    fn default_materials_lut_matches_emissives_and_water() {
        let lut = default_materials_lut();
        assert_eq!(lut.len(), MAX_GPU_MATERIALS);
        // Cyan glow mushroom = ID 7
        assert!(lut[VoxelId::GLOW_MUSHROOM.0 as usize].emissive_flags[1] > 1.5);
        // Lava magma = ID 57
        assert!(lut[VoxelId::LAVA_MAGMA.0 as usize].emissive_flags[0] > 2.0);
        // Water = ID 6 -> flag 2.0
        assert!((lut[VoxelId::WATER.0 as usize].emissive_flags[3] - 2.0).abs() < 1e-4);
        // Birch leaves = ID 5 -> flag 1.0
        assert!((lut[VoxelId::LEAVES.0 as usize].emissive_flags[3] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn toroidal_probe_slot_index_wraps_negative_coordinates_cleanly() {
        let a = probe_slot_index(-1, -1, -1);
        let b = probe_slot_index(
            PROBE_GRID_X as i32 - 1,
            PROBE_GRID_Y as i32 - 1,
            PROBE_GRID_Z as i32 - 1,
        );
        assert_eq!(a, b);
        assert!(a < PROBE_COUNT);
    }
}
