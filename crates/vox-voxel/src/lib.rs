//! Estructura de datos voxel de alto rendimiento:
//! - Chunks de `64 × 64 × 64` voxels (262,144 voxels por chunk).
//! - Subdivididos en `8 × 8 × 8` Bricks (512 bricks por chunk, 512 voxels por brick).
//! - Compresión automática: `Empty` (0 B), `Uniform` (2 B), o `Detailed` con
//!   máscara de ocupación `[u64; 8]` (512 bits) + paleta compacta.
//! - Binary Greedy Meshing multihilo con Smooth Ambient Occlusion por vértice.

pub mod mesher;

use serde::{Deserialize, Serialize};
use vox_core::ChunkPos;

pub const CHUNK_SIZE: usize = 64;
pub const BRICK_SIZE: usize = 8;
pub const BRICKS_PER_AXIS: usize = CHUNK_SIZE / BRICK_SIZE; // 8
pub const BRICKS_PER_CHUNK: usize = BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS; // 512
pub const VOXELS_PER_BRICK: usize = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE; // 512

/// Índices de capas dentro del `Texture2DArray` pixel-art 16×16.
pub mod tile {
    pub const STONE: u16 = 0;
    pub const GRASS_TOP: u16 = 1;
    pub const GRASS_SIDE: u16 = 2;
    pub const DIRT: u16 = 3;
    pub const BIRCH_SIDE: u16 = 4;
    pub const BIRCH_TOP: u16 = 5;
    pub const LEAVES_GREEN: u16 = 6;
    pub const LEAVES_GOLD: u16 = 7;
    pub const OAK_SIDE: u16 = 8;
    pub const WATER: u16 = 9;
    pub const GLOW_MUSHROOM: u16 = 10;
    pub const SAND: u16 = 11;
    pub const SLATE: u16 = 12;
    pub const RUIN_BRICK: u16 = 13;
    pub const MOSS_STONE: u16 = 14;
    pub const WILDFLOWER_BLUE: u16 = 15;
    pub const LAYER_COUNT: u32 = 16;
}

/// Identificador compacto de material voxel (hasta 65,535 tipos de bloque).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct VoxelId(pub u16);

impl VoxelId {
    pub const AIR: Self = Self(0);
    pub const STONE: Self = Self(1);
    pub const GRASS: Self = Self(2);
    pub const DIRT: Self = Self(3);
    pub const BIRCH_LOG: Self = Self(4);
    pub const LEAVES: Self = Self(5);
    pub const WATER: Self = Self(6);
    pub const GLOW_MUSHROOM: Self = Self(7);
    pub const LEAVES_GOLD: Self = Self(8);
    pub const OAK_LOG: Self = Self(9);
    pub const SAND: Self = Self(10);
    pub const SLATE: Self = Self(11);
    pub const RUIN_BRICK: Self = Self(12);
    pub const MOSS_STONE: Self = Self(13);
    pub const WILDFLOWER_BLUE: Self = Self(14);

    #[inline]
    pub const fn is_air(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_water(self) -> bool {
        self.0 == Self::WATER.0
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        self.0 != 0 && self.0 != Self::WATER.0
    }

    #[inline]
    pub const fn has_wind_sway(self) -> bool {
        matches!(self.0, 5 | 8 | 14)
    }

    #[inline]
    pub const fn is_emissive(self) -> bool {
        self.0 == Self::GLOW_MUSHROOM.0
    }

    /// Devuelve la capa de textura 16×16 correspondiente a una cara (`face_dir`:
    /// `0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z`).
    #[inline]
    pub const fn tile_for_face(self, face_dir: u8) -> u16 {
        match self.0 {
            1 => tile::STONE,
            2 => match face_dir {
                2 => tile::GRASS_TOP,
                3 => tile::DIRT,
                _ => tile::GRASS_SIDE,
            },
            3 => tile::DIRT,
            4 => match face_dir {
                2 | 3 => tile::BIRCH_TOP,
                _ => tile::BIRCH_SIDE,
            },
            5 => tile::LEAVES_GREEN,
            6 => tile::WATER,
            7 => tile::GLOW_MUSHROOM,
            8 => tile::LEAVES_GOLD,
            9 => match face_dir {
                2 | 3 => tile::BIRCH_TOP,
                _ => tile::OAK_SIDE,
            },
            10 => tile::SAND,
            11 => tile::SLATE,
            12 => tile::RUIN_BRICK,
            13 => tile::MOSS_STONE,
            14 => match face_dir {
                2 => tile::WILDFLOWER_BLUE,
                3 => tile::DIRT,
                _ => tile::GRASS_SIDE,
            },
            _ => tile::STONE,
        }
    }
}

/// Propiedades físicas y de renderizado de un material voxel (texturas pixel-art 16×16 PBR).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialDef {
    pub id: VoxelId,
    pub name: String,
    pub solid: bool,
    pub transparent: bool,
    pub sub_voxel_foliage: bool,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub atlas_tile: u16,
}

/// Brick detallado de 8×8×8 voxels con máscara de ocupación de 512 bits y paleta local.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailedBrick {
    /// 8 palabras de 64 bits = 512 bits (1 bit por voxel). Permite saltar aire en GPU/CPU en O(1).
    pub occupancy: [u64; 8],
    /// Paleta local de materiales presentes en este brick.
    pub palette: Vec<VoxelId>,
    /// Índices dentro de `palette` (almacenados en u8 cuando la paleta <= 256, o fallback u16).
    indices: BrickIndices,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum BrickIndices {
    U8(Box<[u8]>),
    U16(Box<[u16]>),
}

impl DetailedBrick {
    fn from_uniform(fill: VoxelId) -> Self {
        let occupancy = if fill.is_air() { [0; 8] } else { [u64::MAX; 8] };
        Self {
            occupancy,
            palette: vec![fill],
            indices: BrickIndices::U8(vec![0u8; VOXELS_PER_BRICK].into_boxed_slice()),
        }
    }

    #[inline]
    fn voxel_index(x: usize, y: usize, z: usize) -> usize {
        debug_assert!(x < BRICK_SIZE && y < BRICK_SIZE && z < BRICK_SIZE);
        x + (z << 3) + (y << 6)
    }

    #[inline]
    pub fn is_occupied(&self, x: usize, y: usize, z: usize) -> bool {
        let idx = Self::voxel_index(x, y, z);
        (self.occupancy[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> VoxelId {
        let idx = Self::voxel_index(x, y, z);
        let p_idx = match &self.indices {
            BrickIndices::U8(arr) => arr[idx] as usize,
            BrickIndices::U16(arr) => arr[idx] as usize,
        };
        self.palette[p_idx]
    }

    pub fn set(&mut self, x: usize, y: usize, z: usize, voxel: VoxelId) {
        let idx = Self::voxel_index(x, y, z);
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if voxel.is_air() {
            self.occupancy[word] &= !bit;
        } else {
            self.occupancy[word] |= bit;
        }

        let p_idx = if let Some(pos) = self.palette.iter().position(|&v| v == voxel) {
            pos
        } else {
            let pos = self.palette.len();
            self.palette.push(voxel);
            if pos > u8::MAX as usize
                && let BrickIndices::U8(old) = &self.indices
            {
                let upgraded: Box<[u16]> = old.iter().map(|&src| src as u16).collect();
                self.indices = BrickIndices::U16(upgraded);
            }
            pos
        };

        match &mut self.indices {
            BrickIndices::U8(arr) => arr[idx] = p_idx as u8,
            BrickIndices::U16(arr) => arr[idx] = p_idx as u16,
        }
    }

    /// Intenta detectar si todos los voxels son iguales para colapsar el brick a `Empty` o `Uniform`.
    pub fn uniform_voxel(&self) -> Option<VoxelId> {
        let first = self.get(0, 0, 0);
        match &self.indices {
            BrickIndices::U8(arr) => {
                let target = arr[0];
                if arr.iter().all(|&v| v == target) {
                    Some(first)
                } else {
                    None
                }
            }
            BrickIndices::U16(arr) => {
                let target = arr[0];
                if arr.iter().all(|&v| v == target) {
                    Some(first)
                } else {
                    None
                }
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let idx_bytes = match &self.indices {
            BrickIndices::U8(_) => VOXELS_PER_BRICK,
            BrickIndices::U16(_) => VOXELS_PER_BRICK * 2,
        };
        std::mem::size_of::<Self>() + self.palette.capacity() * std::mem::size_of::<VoxelId>() + idx_bytes
    }
}

/// Representación comprimida de un Brick `8×8×8`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum Brick {
    #[default]
    Empty,
    Uniform(VoxelId),
    Detailed(Box<DetailedBrick>),
}

impl Brick {
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> VoxelId {
        match self {
            Self::Empty => VoxelId::AIR,
            Self::Uniform(v) => *v,
            Self::Detailed(b) => b.get(x, y, z),
        }
    }

    pub fn set(&mut self, x: usize, y: usize, z: usize, voxel: VoxelId) {
        match self {
            Self::Empty => {
                if voxel.is_air() {
                    return;
                }
                let mut detailed = DetailedBrick::from_uniform(VoxelId::AIR);
                detailed.set(x, y, z, voxel);
                *self = Self::Detailed(Box::new(detailed));
            }
            Self::Uniform(current) => {
                if *current == voxel {
                    return;
                }
                let mut detailed = DetailedBrick::from_uniform(*current);
                detailed.set(x, y, z, voxel);
                *self = Self::Detailed(Box::new(detailed));
            }
            Self::Detailed(detailed) => {
                detailed.set(x, y, z, voxel);
                if let Some(uniform) = detailed.uniform_voxel() {
                    *self = if uniform.is_air() {
                        Self::Empty
                    } else {
                        Self::Uniform(uniform)
                    };
                }
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::Uniform(_) => 0,
            Self::Detailed(b) => b.memory_bytes(),
        }
    }
}

/// Chunk principal de `64×64×64` voxels compuesto por 512 bricks de `8×8×8`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk64 {
    pub pos: ChunkPos,
    /// Máscara de 512 bits indicando qué bricks (8×8×8) contienen al menos un voxel no-aire.
    pub brick_occupancy: [u64; 8],
    bricks: Vec<Brick>,
    /// Marca el chunk para regenerar su malla de renderizado.
    pub dirty_mesh: bool,
    /// Marca el chunk para invalidar (`stale`) los Light Probes RTGI cercanos.
    pub dirty_probes: bool,
}

impl Chunk64 {
    pub fn new_empty(pos: ChunkPos) -> Self {
        Self {
            pos,
            brick_occupancy: [0; 8],
            bricks: vec![Brick::Empty; BRICKS_PER_CHUNK],
            dirty_mesh: false,
            dirty_probes: false,
        }
    }

    #[inline]
    pub(crate) fn brick_index(bx: usize, by: usize, bz: usize) -> usize {
        debug_assert!(bx < BRICKS_PER_AXIS && by < BRICKS_PER_AXIS && bz < BRICKS_PER_AXIS);
        bx + (bz << 3) + (by << 6)
    }

    #[inline]
    pub fn brick(&self, bx: usize, by: usize, bz: usize) -> &Brick {
        &self.bricks[Self::brick_index(bx, by, bz)]
    }

    #[inline]
    pub fn is_brick_occupied(&self, bx: usize, by: usize, bz: usize) -> bool {
        let idx = Self::brick_index(bx, by, bz);
        (self.brick_occupancy[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> VoxelId {
        debug_assert!(x < CHUNK_SIZE && y < CHUNK_SIZE && z < CHUNK_SIZE);
        let b_idx = Self::brick_index(x >> 3, y >> 3, z >> 3);
        self.bricks[b_idx].get(x & 7, y & 7, z & 7)
    }

    pub fn set(&mut self, x: usize, y: usize, z: usize, voxel: VoxelId) {
        debug_assert!(x < CHUNK_SIZE && y < CHUNK_SIZE && z < CHUNK_SIZE);
        let b_idx = Self::brick_index(x >> 3, y >> 3, z >> 3);
        let brick = &mut self.bricks[b_idx];
        let prev = brick.get(x & 7, y & 7, z & 7);
        if prev == voxel {
            return;
        }
        brick.set(x & 7, y & 7, z & 7, voxel);

        let word = b_idx >> 6;
        let bit = 1u64 << (b_idx & 63);
        if brick.is_empty() {
            self.brick_occupancy[word] &= !bit;
        } else {
            self.brick_occupancy[word] |= bit;
        }

        self.dirty_mesh = true;
        self.dirty_probes = true;
    }

    /// Llena un brick completo en O(1) sin asignar memoria detallada (ideal para worldgen).
    pub fn fill_brick(&mut self, bx: usize, by: usize, bz: usize, voxel: VoxelId) {
        let b_idx = Self::brick_index(bx, by, bz);
        let word = b_idx >> 6;
        let bit = 1u64 << (b_idx & 63);
        if voxel.is_air() {
            self.bricks[b_idx] = Brick::Empty;
            self.brick_occupancy[word] &= !bit;
        } else {
            self.bricks[b_idx] = Brick::Uniform(voxel);
            self.brick_occupancy[word] |= bit;
        }
        self.dirty_mesh = true;
        self.dirty_probes = true;
    }

    pub fn non_empty_brick_count(&self) -> u32 {
        self.brick_occupancy.iter().map(|w| w.count_ones()).sum()
    }

    /// Peso total estimado en RAM (incluyendo bricks detallados asignados en heap).
    pub fn memory_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>() + self.bricks.capacity() * std::mem::size_of::<Brick>();
        let detailed: usize = self.bricks.iter().map(Brick::memory_bytes).sum();
        base + detailed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_chunk_is_tiny_and_air() {
        let chunk = Chunk64::new_empty(ChunkPos::ZERO);
        assert_eq!(chunk.non_empty_brick_count(), 0);
        assert_eq!(chunk.get(0, 0, 0), VoxelId::AIR);
        assert_eq!(chunk.get(63, 63, 63), VoxelId::AIR);
        assert!(chunk.memory_bytes() < 16 * 1024);
    }

    #[test]
    fn set_get_and_auto_compact_to_empty() {
        let mut chunk = Chunk64::new_empty(ChunkPos::new(1, 0, -2));
        chunk.set(10, 20, 30, VoxelId::GLOW_MUSHROOM);
        assert_eq!(chunk.get(10, 20, 30), VoxelId::GLOW_MUSHROOM);
        assert_eq!(chunk.non_empty_brick_count(), 1);
        assert!(chunk.is_brick_occupied(10 >> 3, 20 >> 3, 30 >> 3));
        assert!(chunk.dirty_mesh);
        assert!(chunk.dirty_probes);

        chunk.set(10, 20, 30, VoxelId::AIR);
        assert_eq!(chunk.get(10, 20, 30), VoxelId::AIR);
        assert_eq!(chunk.non_empty_brick_count(), 0);
    }

    #[test]
    fn uniform_fill_uses_zero_heap_per_brick() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        for by in 0..4 {
            for bz in 0..8 {
                for bx in 0..8 {
                    chunk.fill_brick(bx, by, bz, VoxelId::STONE);
                }
            }
        }
        assert_eq!(chunk.non_empty_brick_count(), 256);
        assert_eq!(chunk.get(63, 31, 63), VoxelId::STONE);
        assert_eq!(chunk.get(0, 32, 0), VoxelId::AIR);
        assert!(chunk.memory_bytes() < 16 * 1024);
    }
}
