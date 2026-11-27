//! Estructura de aceleración 3D en GPU (**GPU Brickmap**) para Ray-Traced Sun Shadows
//! y World-Space Cached Light Probes RTGI (`vox-render`).
//!
//! Layout congelado compartido byte-a-byte con `crates/vox-render/src/lighting.rs` y WGSL:
//! - Volumen deslizante de `48 × 24 × 48` bricks de `8³` voxels (`384 × 192 × 384` voxels = `55,296` celdas).
//! - `brick_grid`: índice lineal `gx + gz * BRICKMAP_W + gy * (BRICKMAP_W * BRICKMAP_D)`:
//!   - `0`: brick completamente de aire (skip O(1) en 1 paso DDA).
//!   - `(v & UNIFORM_BRICK_FLAG) != 0`: brick sólido uniforme con material `v & 0xFFFF`.
//!   - en otro caso: `slot = v - 1` hacia `brick_occupancy` y `brick_materials`.
//! - `brick_occupancy`: 16 `u32` (512 bits) por slot detallado; bit `lx + (lz << 3) + (ly << 6)`,
//!   donde `1` = sólido/hojas/emisivo/núcleo de portal (`VoxelId::is_opaque() || VoxelId::is_portal_core()`)
//!   y `0` = aire/agua/vidrio/flora cruzada (`is_cross_flora()`).
//! - `brick_materials`: 128 `u32` (512 bytes `u8`, 4 por `u32`) por slot detallado;
//!   material en índice `i` = `(word >> ((i & 3) * 8)) & 0xFF`.
//! - `materials_lut`: tabla fija de `128` (`MAX_GPU_MATERIALS`) entradas [`GpuMaterialEntry`].

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use vox_core::ChunkPos;

use crate::{BRICK_SIZE, BRICKS_PER_AXIS, Brick, Chunk64, MAX_GPU_MATERIALS, VoxelId};

/// Ancho del volumen Brickmap en bricks de `8³` (`48 × 8 = 384` voxels en X).
pub const BRICKMAP_W: usize = 48;
/// Alto del volumen Brickmap en bricks de `8³` (`24 × 8 = 192` voxels en Y para terrenos monumentales 256m).
pub const BRICKMAP_H: usize = 24;
/// Profundidad del volumen Brickmap en bricks de `8³` (`48 × 8 = 384` voxels en Z).
pub const BRICKMAP_D: usize = 48;
/// Total de celdas en `brick_grid` (`48 × 24 × 48 = 55,296`).
pub const BRICKMAP_CELLS: usize = BRICKMAP_W * BRICKMAP_H * BRICKMAP_D;
/// Bit alto en `brick_grid` que marca un brick sólido uniforme (`material = entry & 0xFFFF`).
pub const UNIFORM_BRICK_FLAG: u32 = 0x8000_0000;

/// Número de palabras `u32` de ocupación (512 bits) por slot detallado.
pub const OCCUPANCY_WORDS_PER_BRICK: usize = 16;
/// Número de palabras `u32` de materiales empaquetados (512 × `u8`) por slot detallado.
pub const MATERIAL_WORDS_PER_BRICK: usize = 128;

/// Encabezado uniforme de GPU (32 bytes) describiendo origen y dimensiones del Brickmap.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuBrickmapHeader {
    /// `[bx0, by0, bz0, 0]`: coordenada mínima en espacio de bricks (`world_voxel = brick * 8`).
    pub origin_bricks: [i32; 4],
    /// `[BRICKMAP_W, BRICKMAP_H, BRICKMAP_D, detailed_brick_count]`.
    pub dims_bricks: [u32; 4],
}

/// Entrada PBR y emisiva de la tabla global de materiales en GPU (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuMaterialEntry {
    /// `.xyz` = albedo lineal dominante (`0.0..=1.0`), `.w` = roughness (`0.0..=1.0`).
    pub albedo_roughness: [f32; 4],
    /// `.xyz` = emisión HDR lineal, `.w` = tipo (`0.0` opaco, `1.0` follaje, `2.0` agua).
    pub emissive_flags: [f32; 4],
}

/// Volumen 3D Brickmap listo para subir a buffers `wgpu` y consultar/parchear en CPU.
#[derive(Debug, Clone)]
pub struct GpuBrickmapVolume {
    pub header: GpuBrickmapHeader,
    pub brick_grid: Vec<u32>,
    pub brick_occupancy: Vec<u32>,
    pub brick_materials: Vec<u32>,
    pub materials_lut: Vec<GpuMaterialEntry>,
    /// Slots compartidos (solo lectura, `occupancy == 0`) para bricks uniformes no oclusores
    /// (agua y flora cruzada). Evitan duplicar memoria y usan copy-on-write en `patch_voxel`.
    shared_non_occluding_slots: Vec<(VoxelId, u32)>,
    /// Pool LIFO de slots detallados liberados al colapsar un brick a aire en `patch_voxel`,
    /// reciclados en futuras asignaciones sin crecer los buffers GPU indefinidamente.
    free_detailed_slots: Vec<u32>,
}

impl GpuBrickmapVolume {
    /// Determina si un voxel marca el bit de ocupación del Brickmap para DDA / RTGI.
    /// Incluye todos los bloques opacos y los núcleos emisivos de portal dimensional
    /// (`PORTAL_AETHER_CORE`, `PORTAL_UMBRA_CORE`) para que inyecten luz RTGI real.
    #[inline]
    pub const fn is_brickmap_occupied(id: VoxelId) -> bool {
        id.is_opaque() || id.is_portal_core()
    }

    /// Índice lineal dentro de `brick_grid` para coordenadas locales `(gx, gy, gz)`.
    /// Orden X más rápido, luego Z, luego Y (idéntico a `Chunk64::brick_index` y `local_voxel_index`).
    #[inline]
    pub const fn grid_index(gx: usize, gy: usize, gz: usize) -> usize {
        debug_assert!(gx < BRICKMAP_W && gy < BRICKMAP_H && gz < BRICKMAP_D);
        gx + gz * BRICKMAP_W + gy * (BRICKMAP_W * BRICKMAP_D)
    }

    /// Índice lineal `0..512` de un voxel local `(lx, ly, lz)` dentro de un brick `8³`.
    #[inline]
    pub const fn local_voxel_index(lx: usize, ly: usize, lz: usize) -> usize {
        debug_assert!(lx < BRICK_SIZE && ly < BRICK_SIZE && lz < BRICK_SIZE);
        lx + (lz << 3) + (ly << 6)
    }

    /// Construye la tabla de materiales de GPU de longitud fija `MAX_GPU_MATERIALS` (128).
    pub fn build_materials_lut() -> Vec<GpuMaterialEntry> {
        let mut lut = Vec::with_capacity(MAX_GPU_MATERIALS);
        for raw_id in 0..MAX_GPU_MATERIALS {
            let id = VoxelId(raw_id as u16);
            let vis = id.visual();
            let kind_flag = if vis.is_water {
                2.0
            } else if vis.is_foliage {
                1.0
            } else {
                0.0
            };
            lut.push(GpuMaterialEntry {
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
                    kind_flag,
                ],
            });
        }
        lut
    }

    /// Crea un Brickmap vacío centrado en `center_world` con buffers mínimos no vacíos.
    pub fn empty(center_world: [i32; 3]) -> Self {
        let origin = Self::origin_from_center(center_world);
        Self {
            header: GpuBrickmapHeader {
                origin_bricks: [origin[0], origin[1], origin[2], 0],
                dims_bricks: [BRICKMAP_W as u32, BRICKMAP_H as u32, BRICKMAP_D as u32, 0],
            },
            brick_grid: vec![0u32; BRICKMAP_CELLS],
            brick_occupancy: vec![0u32; OCCUPANCY_WORDS_PER_BRICK],
            brick_materials: vec![0u32; MATERIAL_WORDS_PER_BRICK],
            materials_lut: Self::build_materials_lut(),
            shared_non_occluding_slots: Vec::new(),
            free_detailed_slots: Vec::new(),
        }
    }

    /// Construye el Brickmap centrado en `center_world` a partir del mapa de chunks cargados.
    pub fn build_from_chunks(center_world: [i32; 3], chunks: &HashMap<ChunkPos, Chunk64>) -> Self {
        let origin = Self::origin_from_center(center_world);
        let (bx0, by0, bz0) = (origin[0], origin[1], origin[2]);

        let mut volume = Self {
            header: GpuBrickmapHeader {
                origin_bricks: [bx0, by0, bz0, 0],
                dims_bricks: [BRICKMAP_W as u32, BRICKMAP_H as u32, BRICKMAP_D as u32, 0],
            },
            brick_grid: vec![0u32; BRICKMAP_CELLS],
            brick_occupancy: Vec::new(),
            brick_materials: Vec::new(),
            materials_lut: Self::build_materials_lut(),
            shared_non_occluding_slots: Vec::new(),
            free_detailed_slots: Vec::new(),
        };

        let bricks_per_chunk_axis = BRICKS_PER_AXIS as i32;
        let max_bx = bx0 + BRICKMAP_W as i32;
        let max_by = by0 + BRICKMAP_H as i32;
        let max_bz = bz0 + BRICKMAP_D as i32;

        for (&chunk_pos, chunk) in chunks {
            if chunk.non_empty_brick_count() == 0 {
                continue;
            }
            let cbx = chunk_pos.0.x * bricks_per_chunk_axis;
            let cby = chunk_pos.0.y * bricks_per_chunk_axis;
            let cbz = chunk_pos.0.z * bricks_per_chunk_axis;

            let bx_start = (bx0 - cbx).clamp(0, bricks_per_chunk_axis) as usize;
            let bx_end = (max_bx - cbx).clamp(0, bricks_per_chunk_axis) as usize;
            let by_start = (by0 - cby).clamp(0, bricks_per_chunk_axis) as usize;
            let by_end = (max_by - cby).clamp(0, bricks_per_chunk_axis) as usize;
            let bz_start = (bz0 - cbz).clamp(0, bricks_per_chunk_axis) as usize;
            let bz_end = (max_bz - cbz).clamp(0, bricks_per_chunk_axis) as usize;

            if bx_start >= bx_end || by_start >= by_end || bz_start >= bz_end {
                continue;
            }

            for by in by_start..by_end {
                let gy = (cby + by as i32 - by0) as usize;
                for bz in bz_start..bz_end {
                    let gz = (cbz + bz as i32 - bz0) as usize;
                    for bx in bx_start..bx_end {
                        if !chunk.is_brick_occupied(bx, by, bz) {
                            continue;
                        }
                        let gx = (cbx + bx as i32 - bx0) as usize;
                        let g_idx = Self::grid_index(gx, gy, gz);

                        match chunk.brick(bx, by, bz) {
                            Brick::Empty => {}
                            Brick::Uniform(id) => {
                                if id.is_air() {
                                    continue;
                                }
                                if Self::is_brickmap_occupied(*id) {
                                    volume.brick_grid[g_idx] =
                                        UNIFORM_BRICK_FLAG | (Self::encode_mat_u8(*id) as u32);
                                } else {
                                    // Agua, vidrio o flora cruzada uniforme: slot detallado compartido con occupancy = 0
                                    // para que rayos DDA atraviesen sin perder paridad en sample_voxel.
                                    let slot = volume.get_or_alloc_shared_non_occluding_slot(*id);
                                    volume.brick_grid[g_idx] = slot + 1;
                                }
                            }
                            Brick::Detailed(detailed) => {
                                let slot = volume.alloc_detailed_slot();
                                let occ_base = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
                                let mat_base = (slot as usize) * MATERIAL_WORDS_PER_BRICK;

                                for ly in 0..BRICK_SIZE {
                                    for lz in 0..BRICK_SIZE {
                                        let row_voxel_base = (lz << 3) + (ly << 6);
                                        let occ_word_idx = occ_base + (row_voxel_base >> 5);
                                        let occ_shift_base = row_voxel_base & 31;

                                        let mut occ_row_bits = 0u32;
                                        let mut m_lo = 0u32;
                                        let mut m_hi = 0u32;

                                        for lx in 0..4 {
                                            let id = detailed.get(lx, ly, lz);
                                            if Self::is_brickmap_occupied(id) {
                                                occ_row_bits |= 1u32 << lx;
                                            }
                                            m_lo |= (Self::encode_mat_u8(id) as u32) << (lx * 8);
                                        }
                                        for lx in 4..8 {
                                            let id = detailed.get(lx, ly, lz);
                                            if Self::is_brickmap_occupied(id) {
                                                occ_row_bits |= 1u32 << lx;
                                            }
                                            m_hi |=
                                                (Self::encode_mat_u8(id) as u32) << ((lx - 4) * 8);
                                        }

                                        volume.brick_occupancy[occ_word_idx] |=
                                            occ_row_bits << occ_shift_base;
                                        let mat_word_idx = mat_base + (row_voxel_base >> 2);
                                        volume.brick_materials[mat_word_idx] = m_lo;
                                        volume.brick_materials[mat_word_idx + 1] = m_hi;
                                    }
                                }

                                volume.brick_grid[g_idx] = slot + 1;
                            }
                        }
                    }
                }
            }
        }

        volume.ensure_non_empty_pools();
        volume
    }

    /// Parchea incrementalmente un voxel en coordenadas de mundo `(wx, wy, wz)`.
    /// Devuelve `true` si la coordenada cae dentro del volumen del Brickmap, `false` si está fuera.
    pub fn patch_voxel(&mut self, wx: i64, wy: i64, wz: i64, voxel: VoxelId) -> bool {
        let Some((g_idx, local_idx)) = self.world_to_indices(wx, wy, wz) else {
            return false;
        };

        let entry = self.brick_grid[g_idx];
        let mat_byte = Self::encode_mat_u8(voxel);

        if entry == 0 {
            if voxel.is_air() {
                return true;
            }
            let slot = self.alloc_detailed_slot();
            self.write_detailed_voxel(slot, local_idx, voxel, mat_byte);
            self.brick_grid[g_idx] = slot + 1;
            return true;
        }

        if (entry & UNIFORM_BRICK_FLAG) != 0 {
            let prev_id = VoxelId((entry & 0xFFFF) as u16);
            if prev_id == voxel {
                return true;
            }
            let prev_byte = Self::encode_mat_u8(prev_id);
            let slot = self.alloc_detailed_slot();
            let occ_base = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
            let mat_base = (slot as usize) * MATERIAL_WORDS_PER_BRICK;
            let occ_fill = if Self::is_brickmap_occupied(prev_id) {
                u32::MAX
            } else {
                0
            };
            let mat_fill = u32::from_ne_bytes([prev_byte; 4]);
            self.brick_occupancy[occ_base..occ_base + OCCUPANCY_WORDS_PER_BRICK].fill(occ_fill);
            self.brick_materials[mat_base..mat_base + MATERIAL_WORDS_PER_BRICK].fill(mat_fill);
            self.write_detailed_voxel(slot, local_idx, voxel, mat_byte);
            self.brick_grid[g_idx] = slot + 1;
            return true;
        }

        let mut slot = entry - 1;
        if self.is_shared_non_occluding_slot(slot) {
            if self.read_detailed_voxel(slot, local_idx) == voxel {
                return true;
            }
            // Copy-on-write: clonar el slot compartido antes de mutarlo
            let new_slot = self.alloc_detailed_slot();
            let src_occ = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
            let dst_occ = (new_slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
            self.brick_occupancy
                .copy_within(src_occ..src_occ + OCCUPANCY_WORDS_PER_BRICK, dst_occ);
            let src_mat = (slot as usize) * MATERIAL_WORDS_PER_BRICK;
            let dst_mat = (new_slot as usize) * MATERIAL_WORDS_PER_BRICK;
            self.brick_materials
                .copy_within(src_mat..src_mat + MATERIAL_WORDS_PER_BRICK, dst_mat);
            self.brick_grid[g_idx] = new_slot + 1;
            slot = new_slot;
        }

        self.write_detailed_voxel(slot, local_idx, voxel, mat_byte);

        // Si el brick quedó completamente de aire, colapsarlo a 0 y reciclar su slot detallado.
        if voxel.is_air() && self.is_slot_all_air(slot) {
            self.brick_grid[g_idx] = 0;
            debug_assert!(!self.is_shared_non_occluding_slot(slot));
            self.free_detailed_slots.push(slot);
        }

        true
    }

    /// Muestrea el `VoxelId` exacto almacenado en el Brickmap para `(wx, wy, wz)`.
    /// Devuelve `VoxelId::AIR` si la coordenada está fuera del volumen.
    pub fn sample_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelId {
        let Some((g_idx, local_idx)) = self.world_to_indices(wx, wy, wz) else {
            return VoxelId::AIR;
        };
        let entry = self.brick_grid[g_idx];
        if entry == 0 {
            return VoxelId::AIR;
        }
        if (entry & UNIFORM_BRICK_FLAG) != 0 {
            return VoxelId((entry & 0xFFFF) as u16);
        }
        self.read_detailed_voxel(entry - 1, local_idx)
    }

    /// Consulta el bit de ocupación DDA exacto visto por GPU (`true` = sólido/hojas/emisivo/portal core,
    /// `false` = aire/agua/vidrio/flora cruzada/fuera).
    pub fn is_occupied(&self, wx: i64, wy: i64, wz: i64) -> bool {
        let Some((g_idx, local_idx)) = self.world_to_indices(wx, wy, wz) else {
            return false;
        };
        let entry = self.brick_grid[g_idx];
        if entry == 0 {
            return false;
        }
        if (entry & UNIFORM_BRICK_FLAG) != 0 {
            let mat = VoxelId((entry & 0xFFFF) as u16);
            return Self::is_brickmap_occupied(mat);
        }
        let slot = (entry - 1) as usize;
        let word = self.brick_occupancy[slot * OCCUPANCY_WORDS_PER_BRICK + (local_idx >> 5)];
        (word & (1u32 << (local_idx & 31))) != 0
    }

    /// Devuelve el número de slots detallados activos registrados en el header.
    #[inline]
    pub const fn detailed_brick_count(&self) -> u32 {
        self.header.dims_bricks[3]
    }

    /// Devuelve el número de slots detallados liberados y listos para reciclaje inmediato.
    #[inline]
    pub fn free_detailed_slot_count(&self) -> usize {
        self.free_detailed_slots.len()
    }

    /// Límites en voxels de mundo `(min_inclusive, max_exclusive)` cubiertos por este volumen.
    #[inline]
    pub const fn world_bounds(&self) -> ([i64; 3], [i64; 3]) {
        let min_x = (self.header.origin_bricks[0] as i64) * (BRICK_SIZE as i64);
        let min_y = (self.header.origin_bricks[1] as i64) * (BRICK_SIZE as i64);
        let min_z = (self.header.origin_bricks[2] as i64) * (BRICK_SIZE as i64);
        (
            [min_x, min_y, min_z],
            [
                min_x + (BRICKMAP_W * BRICK_SIZE) as i64,
                min_y + (BRICKMAP_H * BRICK_SIZE) as i64,
                min_z + (BRICKMAP_D * BRICK_SIZE) as i64,
            ],
        )
    }

    #[inline]
    fn origin_from_center(center_world: [i32; 3]) -> [i32; 3] {
        let b = BRICK_SIZE as i32;
        [
            center_world[0].div_euclid(b) - (BRICKMAP_W as i32 / 2),
            center_world[1].div_euclid(b) - (BRICKMAP_H as i32 / 2),
            center_world[2].div_euclid(b) - (BRICKMAP_D as i32 / 2),
        ]
    }

    #[inline]
    fn encode_mat_u8(id: VoxelId) -> u8 {
        if (id.0 as usize) < MAX_GPU_MATERIALS {
            id.0 as u8
        } else {
            VoxelId::STONE.0 as u8
        }
    }

    #[inline]
    fn world_to_indices(&self, wx: i64, wy: i64, wz: i64) -> Option<(usize, usize)> {
        let b = BRICK_SIZE as i64;
        let gx = wx.div_euclid(b) - self.header.origin_bricks[0] as i64;
        let gy = wy.div_euclid(b) - self.header.origin_bricks[1] as i64;
        let gz = wz.div_euclid(b) - self.header.origin_bricks[2] as i64;
        if gx < 0
            || gx >= BRICKMAP_W as i64
            || gy < 0
            || gy >= BRICKMAP_H as i64
            || gz < 0
            || gz >= BRICKMAP_D as i64
        {
            return None;
        }
        let lx = wx.rem_euclid(b) as usize;
        let ly = wy.rem_euclid(b) as usize;
        let lz = wz.rem_euclid(b) as usize;
        Some((
            Self::grid_index(gx as usize, gy as usize, gz as usize),
            Self::local_voxel_index(lx, ly, lz),
        ))
    }

    fn alloc_detailed_slot(&mut self) -> u32 {
        if let Some(slot) = self.free_detailed_slots.pop() {
            let occ_start = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
            let mat_start = (slot as usize) * MATERIAL_WORDS_PER_BRICK;
            self.brick_occupancy[occ_start..occ_start + OCCUPANCY_WORDS_PER_BRICK].fill(0);
            self.brick_materials[mat_start..mat_start + MATERIAL_WORDS_PER_BRICK].fill(0);
            return slot;
        }

        let slot = self.header.dims_bricks[3];
        let occ_start = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
        let occ_end = occ_start + OCCUPANCY_WORDS_PER_BRICK;
        if self.brick_occupancy.len() < occ_end {
            self.brick_occupancy.resize(occ_end, 0);
        } else {
            self.brick_occupancy[occ_start..occ_end].fill(0);
        }

        let mat_start = (slot as usize) * MATERIAL_WORDS_PER_BRICK;
        let mat_end = mat_start + MATERIAL_WORDS_PER_BRICK;
        if self.brick_materials.len() < mat_end {
            self.brick_materials.resize(mat_end, 0);
        } else {
            self.brick_materials[mat_start..mat_end].fill(0);
        }

        self.header.dims_bricks[3] = slot + 1;
        slot
    }

    fn get_or_alloc_shared_non_occluding_slot(&mut self, id: VoxelId) -> u32 {
        if let Some(&(_, slot)) = self
            .shared_non_occluding_slots
            .iter()
            .find(|&&(v, _)| v == id)
        {
            return slot;
        }
        let slot = self.alloc_detailed_slot();
        let mat_base = (slot as usize) * MATERIAL_WORDS_PER_BRICK;
        let fill_word = u32::from_ne_bytes([Self::encode_mat_u8(id); 4]);
        self.brick_materials[mat_base..mat_base + MATERIAL_WORDS_PER_BRICK].fill(fill_word);
        // brick_occupancy permanece en 0 para agua y flora cruzada
        self.shared_non_occluding_slots.push((id, slot));
        slot
    }

    #[inline]
    fn is_shared_non_occluding_slot(&self, slot: u32) -> bool {
        self.shared_non_occluding_slots
            .iter()
            .any(|&(_, s)| s == slot)
    }

    #[inline]
    fn write_detailed_voxel(&mut self, slot: u32, local_idx: usize, voxel: VoxelId, mat_byte: u8) {
        let occ_word = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK + (local_idx >> 5);
        let occ_bit = 1u32 << (local_idx & 31);
        if Self::is_brickmap_occupied(voxel) {
            self.brick_occupancy[occ_word] |= occ_bit;
        } else {
            self.brick_occupancy[occ_word] &= !occ_bit;
        }

        let mat_word = (slot as usize) * MATERIAL_WORDS_PER_BRICK + (local_idx >> 2);
        let shift = (local_idx & 3) * 8;
        let word = self.brick_materials[mat_word];
        self.brick_materials[mat_word] = (word & !(0xFFu32 << shift)) | ((mat_byte as u32) << shift);
    }

    #[inline]
    fn read_detailed_voxel(&self, slot: u32, local_idx: usize) -> VoxelId {
        let mat_word = (slot as usize) * MATERIAL_WORDS_PER_BRICK + (local_idx >> 2);
        let shift = (local_idx & 3) * 8;
        let raw = ((self.brick_materials[mat_word] >> shift) & 0xFF) as u16;
        VoxelId(raw)
    }

    fn is_slot_all_air(&self, slot: u32) -> bool {
        let occ_start = (slot as usize) * OCCUPANCY_WORDS_PER_BRICK;
        if self.brick_occupancy[occ_start..occ_start + OCCUPANCY_WORDS_PER_BRICK]
            .iter()
            .any(|&w| w != 0)
        {
            return false;
        }
        let mat_start = (slot as usize) * MATERIAL_WORDS_PER_BRICK;
        self.brick_materials[mat_start..mat_start + MATERIAL_WORDS_PER_BRICK]
            .iter()
            .all(|&w| w == 0)
    }

    fn ensure_non_empty_pools(&mut self) {
        if self.brick_occupancy.len() < OCCUPANCY_WORDS_PER_BRICK {
            self.brick_occupancy.resize(OCCUPANCY_WORDS_PER_BRICK, 0);
        }
        if self.brick_materials.len() < MATERIAL_WORDS_PER_BRICK {
            self.brick_materials.resize(MATERIAL_WORDS_PER_BRICK, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CHUNK_SIZE;

    #[test]
    fn frozen_gpu_layouts_and_non_empty_buffers() {
        assert_eq!(BRICKMAP_W, 48);
        assert_eq!(BRICKMAP_H, 24);
        assert_eq!(BRICKMAP_D, 48);
        assert_eq!(BRICKMAP_CELLS, 55_296);
        assert_eq!(UNIFORM_BRICK_FLAG, 0x8000_0000);
        assert_eq!(std::mem::size_of::<GpuBrickmapHeader>(), 32);
        assert_eq!(std::mem::size_of::<GpuMaterialEntry>(), 32);

        let empty_chunks = HashMap::new();
        let bm = GpuBrickmapVolume::build_from_chunks([0, 96, 0], &empty_chunks);
        assert_eq!(bm.brick_grid.len(), BRICKMAP_CELLS);
        assert!(bm.brick_occupancy.len() >= OCCUPANCY_WORDS_PER_BRICK);
        assert!(bm.brick_materials.len() >= MATERIAL_WORDS_PER_BRICK);
        assert_eq!(bm.materials_lut.len(), MAX_GPU_MATERIALS);
        assert_eq!(bm.header.dims_bricks, [48, 24, 48, 0]);

        // Verificar banderas de materiales en la LUT
        let stone = bm.materials_lut[VoxelId::STONE.0 as usize];
        assert_eq!(stone.emissive_flags[3], 0.0);
        let leaves = bm.materials_lut[VoxelId::LEAVES_BIRCH.0 as usize];
        assert_eq!(leaves.emissive_flags[3], 1.0);
        let water = bm.materials_lut[VoxelId::WATER.0 as usize];
        assert_eq!(water.emissive_flags[3], 2.0);
        let mushroom = bm.materials_lut[VoxelId::GLOW_MUSHROOM.0 as usize];
        assert!(mushroom.emissive_flags[1] > 1.0);
        assert_eq!(mushroom.emissive_flags[3], 0.0);
        let violet_cap = bm.materials_lut[VoxelId::GLOW_MUSHROOM_MAGENTA.0 as usize];
        assert!(violet_cap.albedo_roughness[2] > violet_cap.albedo_roughness[0]);
        assert!(violet_cap.emissive_flags[2] > 1.0);
    }

    #[test]
    fn bit_for_bit_parity_with_chunk64_including_negative_coords_and_water() {
        let mut chunks = HashMap::new();

        // Chunk en (0, 0, 0) con bricks uniformes (sólido + agua) y bricks detallados mixtos + flora cruzada
        let mut c0 = Chunk64::new_empty(ChunkPos::new(0, 0, 0));
        c0.fill_brick(0, 0, 0, VoxelId::STONE);
        c0.fill_brick(1, 0, 0, VoxelId::WATER);
        c0.fill_brick(2, 0, 0, VoxelId::SWAMP_WATER);
        c0.set(17, 3, 5, VoxelId::GRASS);
        c0.set(17, 4, 5, VoxelId::TALL_GRASS);
        c0.set(18, 3, 5, VoxelId::LEAVES_BIRCH);
        c0.set(18, 4, 5, VoxelId::WILDFLOWER_BLUE);
        c0.set(19, 3, 5, VoxelId::WATER);
        c0.set(19, 4, 5, VoxelId::LILYPAD);
        c0.set(20, 3, 5, VoxelId::GLOW_MUSHROOM);
        c0.set(20, 4, 5, VoxelId::FERN);
        c0.set(21, 7, 7, VoxelId::LAVA_MAGMA);
        c0.set(22, 3, 5, VoxelId::CORAL_PINK);
        c0.set(63, 63, 63, VoxelId::AMETHYST_CRYSTAL);

        // Chunk en coordenadas negativas (-1, 0, -1)
        let mut c_neg = Chunk64::new_empty(ChunkPos::new(-1, 0, -1));
        c_neg.fill_brick(7, 1, 7, VoxelId::BASALT);
        c_neg.set(63, 0, 63, VoxelId::CHALK);
        c_neg.set(62, 0, 63, VoxelId::WATER);
        c_neg.set(62, 1, 63, VoxelId::WILDFLOWER_GOLD);
        c_neg.set(0, 15, 0, VoxelId::LANTERN_WARM);

        chunks.insert(c0.pos, c0);
        chunks.insert(c_neg.pos, c_neg);

        let bm = GpuBrickmapVolume::build_from_chunks([0, 32, 0], &chunks);

        // Comprobar paridad voxel-a-voxel en todo el rango de ambos chunks
        for (&cpos, chunk) in &chunks {
            let base_x = (cpos.0.x as i64) * (CHUNK_SIZE as i64);
            let base_y = (cpos.0.y as i64) * (CHUNK_SIZE as i64);
            let base_z = (cpos.0.z as i64) * (CHUNK_SIZE as i64);

            for y in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    for x in 0..CHUNK_SIZE {
                        let wx = base_x + x as i64;
                        let wy = base_y + y as i64;
                        let wz = base_z + z as i64;
                        let expected = chunk.get(x, y, z);
                        let actual = bm.sample_voxel(wx, wy, wz);
                        assert_eq!(
                            actual, expected,
                            "mismatch at world ({wx}, {wy}, {wz}): got {actual:?}, expected {expected:?}"
                        );
                        assert_eq!(
                            bm.is_occupied(wx, wy, wz),
                            GpuBrickmapVolume::is_brickmap_occupied(expected),
                            "occupancy bit mismatch at ({wx}, {wy}, {wz}) for {expected:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn incremental_patch_voxel_handles_air_uniform_detailed_and_shared_water() {
        let mut chunks = HashMap::new();
        let mut c0 = Chunk64::new_empty(ChunkPos::ZERO);
        c0.fill_brick(0, 0, 0, VoxelId::STONE); // Uniforme sólido
        c0.fill_brick(1, 0, 0, VoxelId::WATER); // Agua uniforme compartida
        c0.fill_brick(2, 0, 0, VoxelId::WATER); // Segundo brick de agua compartida
        chunks.insert(c0.pos, c0);

        let mut bm = GpuBrickmapVolume::build_from_chunks([0, 32, 0], &chunks);

        // 1. Parchear aire -> sólido
        assert!(bm.patch_voxel(40, 20, 40, VoxelId::GLOW_MUSHROOM));
        assert_eq!(bm.sample_voxel(40, 20, 40), VoxelId::GLOW_MUSHROOM);
        assert!(bm.is_occupied(40, 20, 40));
        assert_eq!(bm.sample_voxel(41, 20, 40), VoxelId::AIR);

        // 2. Romper el mismo bloque -> vuelve a aire y colapsa el brick a 0
        assert!(bm.patch_voxel(40, 20, 40, VoxelId::AIR));
        assert_eq!(bm.sample_voxel(40, 20, 40), VoxelId::AIR);
        assert!(!bm.is_occupied(40, 20, 40));

        // 3. Excavar un bloque dentro de un brick sólido uniforme
        assert!(bm.patch_voxel(3, 4, 5, VoxelId::AIR));
        assert_eq!(bm.sample_voxel(3, 4, 5), VoxelId::AIR);
        assert!(!bm.is_occupied(3, 4, 5));
        assert_eq!(bm.sample_voxel(2, 4, 5), VoxelId::STONE);
        assert!(bm.is_occupied(2, 4, 5));

        // 4. Colocar bloque sólido dentro de brick de agua compartida (copy-on-write no debe corromper el otro brick de agua!)
        assert!(bm.patch_voxel(10, 2, 2, VoxelId::RUIN_BRICK));
        assert_eq!(bm.sample_voxel(10, 2, 2), VoxelId::RUIN_BRICK);
        assert!(bm.is_occupied(10, 2, 2));
        assert_eq!(bm.sample_voxel(11, 2, 2), VoxelId::WATER);
        assert!(!bm.is_occupied(11, 2, 2));
        // El brick vecino (2,0,0) en x=16..24 debe seguir siendo 100% WATER
        assert_eq!(bm.sample_voxel(18, 2, 2), VoxelId::WATER);
        assert!(!bm.is_occupied(18, 2, 2));

        // 5. Flora cruzada parcheada NO bloquea rayos DDA (`is_occupied == false`) pero conserva su VoxelId exacto
        for (dx, flora) in [
            (0i64, VoxelId::TALL_GRASS),
            (1, VoxelId::WILDFLOWER_BLUE),
            (2, VoxelId::WILDFLOWER_GOLD),
            (3, VoxelId::FERN),
            (4, VoxelId::LILYPAD),
            (5, VoxelId::CORAL_PINK),
        ] {
            assert!(bm.patch_voxel(30 + dx, 12, 12, flora));
            assert_eq!(bm.sample_voxel(30 + dx, 12, 12), flora);
            assert!(
                !bm.is_occupied(30 + dx, 12, 12),
                "cross flora {flora:?} must not block DDA sun shadow rays"
            );
        }

        // 6. Coordenadas fuera del volumen devuelven false
        assert!(!bm.patch_voxel(100_000, 0, 0, VoxelId::STONE));
        assert_eq!(bm.sample_voxel(100_000, 0, 0), VoxelId::AIR);
    }

    #[test]
    fn brickmap_covers_192m_vertical_monumental_range() {
        let mut chunks = HashMap::new();
        let mut c0 = Chunk64::new_empty(ChunkPos::new(0, 0, 0));
        c0.set(4, 12, 4, VoxelId::STONE);
        let mut c1 = Chunk64::new_empty(ChunkPos::new(0, 1, 0));
        c1.set(4, 32, 4, VoxelId::RUIN_BRICK); // world y = 96
        let mut c2 = Chunk64::new_empty(ChunkPos::new(0, 2, 0));
        c2.set(4, 52, 4, VoxelId::DARK_RUIN_BRICK); // world y = 180
        chunks.insert(c0.pos, c0);
        chunks.insert(c1.pos, c1);
        chunks.insert(c2.pos, c2);

        let bm = GpuBrickmapVolume::build_from_chunks([0, 96, 0], &chunks);
        let (min_w, max_w) = bm.world_bounds();
        assert_eq!(max_w[1] - min_w[1], 192);
        assert_eq!(min_w[1], 0);
        assert_eq!(max_w[1], 192);

        assert_eq!(bm.sample_voxel(4, 12, 4), VoxelId::STONE);
        assert!(bm.is_occupied(4, 12, 4));
        assert_eq!(bm.sample_voxel(4, 96, 4), VoxelId::RUIN_BRICK);
        assert!(bm.is_occupied(4, 96, 4));
        assert_eq!(bm.sample_voxel(4, 180, 4), VoxelId::DARK_RUIN_BRICK);
        assert!(bm.is_occupied(4, 180, 4));
    }

    #[test]
    fn patch_voxel_works_starting_from_empty_brickmap() {
        let mut bm = GpuBrickmapVolume::empty([0, 32, 0]);
        assert_eq!(bm.detailed_brick_count(), 0);
        assert_eq!(bm.brick_occupancy.len(), OCCUPANCY_WORDS_PER_BRICK);
        assert_eq!(bm.brick_materials.len(), MATERIAL_WORDS_PER_BRICK);

        assert!(bm.patch_voxel(5, 10, -7, VoxelId::LANTERN_WARM));
        assert_eq!(bm.detailed_brick_count(), 1);
        assert_eq!(bm.brick_occupancy.len(), OCCUPANCY_WORDS_PER_BRICK);
        assert_eq!(bm.brick_materials.len(), MATERIAL_WORDS_PER_BRICK);
        assert_eq!(bm.sample_voxel(5, 10, -7), VoxelId::LANTERN_WARM);
        assert!(bm.is_occupied(5, 10, -7));

        assert!(bm.patch_voxel(25, 10, -7, VoxelId::BIRCH_LOG));
        assert_eq!(bm.detailed_brick_count(), 2);
        assert_eq!(bm.brick_occupancy.len(), 2 * OCCUPANCY_WORDS_PER_BRICK);
        assert_eq!(bm.brick_materials.len(), 2 * MATERIAL_WORDS_PER_BRICK);
        assert_eq!(bm.sample_voxel(25, 10, -7), VoxelId::BIRCH_LOG);
        assert_eq!(bm.sample_voxel(5, 10, -7), VoxelId::LANTERN_WARM);
    }

    #[test]
    fn patch_voxel_recycles_freed_detailed_brick_slots() {
        let mut bm = GpuBrickmapVolume::empty([0, 32, 0]);

        // Place and break 64 voxels in 64 distinct empty bricks: slot 0 must be recycled every time!
        for i in 0..64i64 {
            let bx = (i % 16) * 8 + 1;
            let bz = (i / 16) * 8 + 2;
            assert!(bm.patch_voxel(bx, 10, bz, VoxelId::STONE));
            assert_eq!(bm.sample_voxel(bx, 10, bz), VoxelId::STONE);
            assert!(bm.is_occupied(bx, 10, bz));
            assert!(bm.patch_voxel(bx, 10, bz, VoxelId::AIR));
            assert_eq!(bm.sample_voxel(bx, 10, bz), VoxelId::AIR);
            assert!(!bm.is_occupied(bx, 10, bz));
        }

        assert_eq!(
            bm.detailed_brick_count(),
            1,
            "repeated place/break cycles must recycle slot 0 instead of growing indefinitely"
        );
        assert_eq!(bm.free_detailed_slot_count(), 1);
        assert_eq!(bm.brick_occupancy.len(), OCCUPANCY_WORDS_PER_BRICK);
        assert_eq!(bm.brick_materials.len(), MATERIAL_WORDS_PER_BRICK);

        // Allocate 2 simultaneous bricks (reusing slot 0 + allocating slot 1), free both, then reuse both cleanly
        assert!(bm.patch_voxel(1, 10, 1, VoxelId::MARBLE));
        assert!(bm.patch_voxel(9, 10, 1, VoxelId::GOLD_BLOCK));
        assert_eq!(bm.detailed_brick_count(), 2);
        assert_eq!(bm.free_detailed_slot_count(), 0);
        assert!(bm.patch_voxel(1, 10, 1, VoxelId::AIR));
        assert!(bm.patch_voxel(9, 10, 1, VoxelId::AIR));
        assert_eq!(bm.free_detailed_slot_count(), 2);

        // Reuse both freed slots in new bricks and ensure zero stale voxels leak from old positions!
        assert!(bm.patch_voxel(17, 18, 25, VoxelId::UMBRA_CRYSTAL));
        assert!(bm.patch_voxel(25, 18, 25, VoxelId::GLOW_RUNE_CYAN));
        assert_eq!(bm.detailed_brick_count(), 2);
        assert_eq!(bm.free_detailed_slot_count(), 0);
        assert_eq!(bm.sample_voxel(17, 18, 25), VoxelId::UMBRA_CRYSTAL);
        assert_eq!(bm.sample_voxel(18, 18, 25), VoxelId::AIR);
        assert_eq!(bm.sample_voxel(25, 18, 25), VoxelId::GLOW_RUNE_CYAN);
        assert_eq!(bm.sample_voxel(1, 10, 1), VoxelId::AIR);
        assert_eq!(bm.sample_voxel(9, 10, 1), VoxelId::AIR);
    }

    #[test]
    fn portal_cores_populate_brickmap_occupancy_and_emissive_materials() {
        let mut chunks = HashMap::new();
        let mut c0 = Chunk64::new_empty(ChunkPos::ZERO);
        // Detailed brick with both portal cores + non-occluding glass/water controls
        c0.set(10, 12, 10, VoxelId::PORTAL_AETHER_CORE);
        c0.set(11, 12, 10, VoxelId::PORTAL_UMBRA_CORE);
        c0.set(12, 12, 10, VoxelId::GLASS);
        c0.set(13, 12, 10, VoxelId::STAINED_GLASS_CYAN);
        // Uniform portal core bricks
        c0.fill_brick(3, 1, 1, VoxelId::PORTAL_AETHER_CORE);
        c0.fill_brick(4, 1, 1, VoxelId::PORTAL_UMBRA_CORE);
        chunks.insert(c0.pos, c0);

        let mut bm = GpuBrickmapVolume::build_from_chunks([0, 32, 0], &chunks);

        // 1. Full build: detailed portal cores MUST set brickmap occupancy & preserve emissive material IDs
        assert!(bm.is_occupied(10, 12, 10));
        assert_eq!(bm.sample_voxel(10, 12, 10), VoxelId::PORTAL_AETHER_CORE);
        assert!(bm.is_occupied(11, 12, 10));
        assert_eq!(bm.sample_voxel(11, 12, 10), VoxelId::PORTAL_UMBRA_CORE);

        // Non-emissive translucent glass MUST remain non-occluding in DDA while preserving material parity
        assert!(!bm.is_occupied(12, 12, 10));
        assert_eq!(bm.sample_voxel(12, 12, 10), VoxelId::GLASS);
        assert!(!bm.is_occupied(13, 12, 10));
        assert_eq!(bm.sample_voxel(13, 12, 10), VoxelId::STAINED_GLASS_CYAN);

        // Uniform portal core bricks MUST also report occupied & preserve material IDs
        assert!(bm.is_occupied(25, 10, 9));
        assert_eq!(bm.sample_voxel(25, 10, 9), VoxelId::PORTAL_AETHER_CORE);
        assert!(bm.is_occupied(33, 10, 9));
        assert_eq!(bm.sample_voxel(33, 10, 9), VoxelId::PORTAL_UMBRA_CORE);

        // 2. Materials LUT MUST carry strong emissive radiance for RTGI probe gathering
        let aether_lut = bm.materials_lut[VoxelId::PORTAL_AETHER_CORE.0 as usize];
        assert!(
            aether_lut.emissive_flags[1] > 1.5 && aether_lut.emissive_flags[2] > 2.0,
            "PORTAL_AETHER_CORE must emit bright cyan-aqua RTGI radiance, got {:?}",
            aether_lut.emissive_flags
        );
        let umbra_lut = bm.materials_lut[VoxelId::PORTAL_UMBRA_CORE.0 as usize];
        assert!(
            umbra_lut.emissive_flags[0] > 1.5 && umbra_lut.emissive_flags[2] > 2.0,
            "PORTAL_UMBRA_CORE must emit bright violet-magenta RTGI radiance, got {:?}",
            umbra_lut.emissive_flags
        );

        // 3. Incremental patch_voxel: placing portal cores into empty air, expanding uniform brick, and clearing back to AIR
        assert!(bm.patch_voxel(42, 14, 18, VoxelId::PORTAL_AETHER_CORE));
        assert!(bm.is_occupied(42, 14, 18));
        assert_eq!(bm.sample_voxel(42, 14, 18), VoxelId::PORTAL_AETHER_CORE);

        assert!(bm.patch_voxel(43, 14, 18, VoxelId::PORTAL_UMBRA_CORE));
        assert!(bm.is_occupied(43, 14, 18));
        assert_eq!(bm.sample_voxel(43, 14, 18), VoxelId::PORTAL_UMBRA_CORE);

        // Expanding a uniform portal core brick preserves occupancy of untouched sibling voxels
        assert!(bm.patch_voxel(25, 10, 9, VoxelId::AIR));
        assert!(!bm.is_occupied(25, 10, 9));
        assert!(bm.is_occupied(26, 10, 9));
        assert_eq!(bm.sample_voxel(26, 10, 9), VoxelId::PORTAL_AETHER_CORE);

        // Removing patched portal cores clears occupancy cleanly
        assert!(bm.patch_voxel(42, 14, 18, VoxelId::AIR));
        assert!(bm.patch_voxel(43, 14, 18, VoxelId::AIR));
        assert!(!bm.is_occupied(42, 14, 18));
        assert!(!bm.is_occupied(43, 14, 18));
    }
}
