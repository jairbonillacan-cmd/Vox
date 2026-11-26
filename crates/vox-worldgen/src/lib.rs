//! Generador procedural determinista de mundos para Vox (inspirado en `@jj3maj`):
//! - Biomas por ruido de temperatura y varianza.
//! - Relieve costero con bahías turquesa, acantilados estratificados y arcos rocosos.
//! - Cuevas 3D con hongos bioluminiscentes cian.
//! - Bosques orgánicos densos (abedules altos, copas verdes y doradas de otoño, flores azules)
//!   sin cortes en bordes de chunks.
//! - Monolito/ruina monumental adaptada al terreno.
//! - Nubes voxelizadas macro de `16×16`.

pub mod noise;

use noise::{fbm_2d, hash_f32_2, hash_f32_3, ridged_2d, value_noise_3d};
use serde::{Deserialize, Serialize};
use vox_core::ChunkPos;
use vox_voxel::{BRICKS_PER_AXIS, CHUNK_SIZE, Chunk64, VoxelId};

pub const SEA_LEVEL: i64 = 26;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorldSeed(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BiomeId {
    BirchForest,
    AutumnWoodland,
    CoastalCliffs,
    HighlandRuins,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClimateSample {
    pub temperature: f32,
    pub variance: f32,
    pub continentalness: f32,
}

pub trait WorldGenerator: Send + Sync {
    fn generate_chunk(&self, pos: ChunkPos) -> Chunk64;
}

/// Bloque de nube macro voxelizada (`16×16` en planta, inspirado en `@jj3maj`).
#[derive(Debug, Clone, Copy)]
pub struct CloudVoxel {
    pub origin: [f32; 3],
    pub size: [f32; 3],
}

/// Generador procedural principal de Hito 1+: bosques densos, costas, cuevas emisivas y monolito.
#[derive(Debug, Clone)]
pub struct BaselineGenerator {
    pub seed: WorldSeed,
}

impl BaselineGenerator {
    pub fn new(seed: u64) -> Self {
        Self { seed: WorldSeed(seed) }
    }

    /// Muestrea temperatura y varianza (biomas) en una columna del mundo.
    #[inline]
    pub fn sample_climate(&self, wx: i64, wz: i64) -> ClimateSample {
        let fx = wx as f32;
        let fz = wz as f32;
        let temperature = fbm_2d(fx * 0.0028, fz * 0.0028, self.seed.0 ^ 0xA1B2, 3);
        let variance = fbm_2d(fx * 0.0042 + 71.0, fz * 0.0042 - 39.0, self.seed.0 ^ 0xC3D4, 3);
        let continentalness = fbm_2d(fx * 0.0022 - 19.0, fz * 0.0022 + 53.0, self.seed.0 ^ 0xE5F6, 4);
        ClimateSample {
            temperature,
            variance,
            continentalness,
        }
    }

    /// Altura base del terreno en `(wx, wz)`.
    #[inline]
    pub fn surface_height(&self, wx: i64, wz: i64) -> i64 {
        let fx = wx as f32;
        let fz = wz as f32;

        // Dominio ligeramente deformado para curvas naturales de costas y valles
        let warp_x = fbm_2d(fx * 0.006, fz * 0.006, self.seed.0 ^ 0x1111, 2) * 24.0;
        let warp_z = fbm_2d(fx * 0.006 + 100.0, fz * 0.006 - 80.0, self.seed.0 ^ 0x2222, 2) * 24.0;
        let ux = fx + warp_x;
        let uz = fz + warp_z;

        let cont = fbm_2d(ux * 0.0038, uz * 0.0038, self.seed.0 ^ 0x3333, 4);
        let hills = fbm_2d(ux * 0.011, uz * 0.011, self.seed.0 ^ 0x4444, 4);
        let ridge = ridged_2d(ux * 0.0065, uz * 0.0065, self.seed.0 ^ 0x5555, 3);

        // Bahía escénica hacia el sur-oeste (-X, +Z) y colina boscosa hacia el centro/norte
        let dist_origin = ((fx * fx + fz * fz).sqrt() * 0.006).min(1.0);
        let scenic_bias = (0.28 - (fz - fx) * 0.0025).clamp(-0.35, 0.35) * (1.0 - dist_origin * 0.5);

        let base = SEA_LEVEL as f32 + 6.0 + (cont + scenic_bias) * 28.0 + hills * 11.0;
        let mountain_mask = ((cont + scenic_bias + 0.15) * 1.4).clamp(0.0, 1.0);
        let h = base + ridge * ridge * 34.0 * mountain_mask;

        h.round().clamp(4.0, 114.0) as i64
    }

    /// Determina si `(wx, wy, wz)` forma parte de una cueva o arco natural excavado.
    #[inline]
    fn is_carved_cave(&self, wx: i64, wy: i64, wz: i64, surface_h: i64) -> bool {
        if wy <= 5 || wy > surface_h - 1 {
            return false;
        }
        // Cavernas en colinas y entradas de grutas en laderas
        let fx = wx as f32;
        let fy = wy as f32;
        let fz = wz as f32;
        let c1 = value_noise_3d(fx * 0.042, fy * 0.065, fz * 0.042, self.seed.0 ^ 0x7777);
        let c2 = value_noise_3d(fx * 0.085 + 31.0, fy * 0.095, fz * 0.085 - 17.0, self.seed.0 ^ 0x8888);
        let tunnel = c1.abs() + c2.abs() * 0.6;
        // Permite entradas visibles en acantilados altos y cuevas amplias bajo tierra
        let depth = surface_h - wy;
        let threshold = if depth < 5 && surface_h > SEA_LEVEL + 16 {
            0.20
        } else if depth >= 5 {
            0.26
        } else {
            0.0
        };
        tunnel < threshold
    }

    /// Altura estimada en superficie para colocar cámara inicial con vista panorámica.
    pub fn spawn_height(&self, wx: i64, wz: i64) -> i64 {
        self.surface_height(wx, wz).max(SEA_LEVEL + 2)
    }

    /// Genera nubes voxelizadas macro (`16×16`) sobre la zona visible.
    pub fn generate_clouds(&self, radius_world: i64) -> Vec<CloudVoxel> {
        let step = 16i64;
        let mut clouds = Vec::new();
        let grid_r = radius_world / step;
        for gz in -grid_r..=grid_r {
            for gx in -grid_r..=grid_r {
                let wx = gx * step;
                let wz = gz * step;
                let n = fbm_2d(wx as f32 * 0.0045, wz as f32 * 0.0045, self.seed.0 ^ 0x9999, 3);
                if n > 0.14 {
                    let thick = if n > 0.34 { 10.0 } else { 6.0 };
                    let y = if n > 0.34 { 132.0 } else { 134.0 };
                    clouds.push(CloudVoxel {
                        origin: [wx as f32, y, wz as f32],
                        size: [step as f32, thick, step as f32],
                    });
                }
            }
        }
        clouds
    }

    /// Aplica árboles orgánicos deterministas que pueden cruzar libremente bordes de chunks.
    fn stamp_trees_in_chunk(&self, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
        const CELL: i64 = 7;
        const MARGIN: i64 = 6;
        let min_cx = (base_x - MARGIN).div_euclid(CELL);
        let max_cx = (base_x + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);
        let min_cz = (base_z - MARGIN).div_euclid(CELL);
        let max_cz = (base_z + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let r_spawn = hash_f32_2(cx, cz, self.seed.0 ^ 0x4F12);
                if r_spawn < 0.42 {
                    continue;
                }
                let jx = (hash_f32_2(cx, cz, self.seed.0 ^ 0x51A0) * (CELL - 2) as f32) as i64 + 1;
                let jz = (hash_f32_2(cx, cz, self.seed.0 ^ 0x62B1) * (CELL - 2) as f32) as i64 + 1;
                let tx = cx * CELL + jx;
                let tz = cz * CELL + jz;

                // No plantar encima del monolito central
                if (tx - 56).abs() < 14 && (tz + 44).abs() < 14 {
                    continue;
                }

                let ty = self.surface_height(tx, tz);
                if ty <= SEA_LEVEL + 2 || ty > 88 {
                    continue;
                }
                // Evitar pendientes muy escarpadas
                let slope = (self.surface_height(tx + 2, tz) - ty)
                    .abs()
                    .max((self.surface_height(tx, tz + 2) - ty).abs());
                if slope > 3 {
                    continue;
                }

                let climate = self.sample_climate(tx, tz);
                let is_birch = hash_f32_2(cx, cz, self.seed.0 ^ 0x73C2) > 0.25;
                let is_gold = climate.temperature > 0.08
                    || hash_f32_2(cx, cz, self.seed.0 ^ 0x84D3) > 0.72;

                let trunk_mat = if is_birch {
                    VoxelId::BIRCH_LOG
                } else {
                    VoxelId::OAK_LOG
                };
                let leaf_mat = if is_gold {
                    VoxelId::LEAVES_GOLD
                } else {
                    VoxelId::LEAVES
                };

                let trunk_h = if is_birch {
                    9 + (hash_f32_2(cx, cz, self.seed.0 ^ 0x95E4) * 8.0) as i64
                } else {
                    7 + (hash_f32_2(cx, cz, self.seed.0 ^ 0x95E4) * 5.0) as i64
                };

                // Descarte rápido vertical
                if ty + trunk_h + 5 < base_y || ty > base_y + CHUNK_SIZE as i64 {
                    continue;
                }

                // Tronco alto estilizado
                for dy in 1..=trunk_h {
                    set_if_inside(chunk, base_x, base_y, base_z, tx, ty + dy, tz, trunk_mat);
                }

                // Copa orgánica multi-capa con silueta irregular (estilo `@jj3maj`)
                let canopy_base = ty + trunk_h - 4;
                let canopy_top = ty + trunk_h + 3;
                for wy in canopy_base..=canopy_top {
                    let rel_y = wy - (ty + trunk_h - 1);
                    let max_r: i64 = match rel_y {
                        -3 | -2 => 2,
                        -1..=1 => 3,
                        2 => 2,
                        _ => 1,
                    };
                    for dz in -max_r..=max_r {
                        for dx in -max_r..=max_r {
                            if dx == 0 && dz == 0 && wy <= ty + trunk_h {
                                continue;
                            }
                            let dist2 = (dx * dx + dz * dz) as f32;
                            let jitter = hash_f32_3(tx + dx, wy, tz + dz, self.seed.0 ^ 0xBEEF);
                            let radius = max_r as f32 + (jitter - 0.38) * 1.3;
                            if dist2 <= radius * radius {
                                set_if_inside(chunk, base_x, base_y, base_z, tx + dx, wy, tz + dz, leaf_mat);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Monolito/torre de ruinas monumentales (guiño a "The lift" y "Ruins" de `@jj3maj`).
    fn stamp_monolith(&self, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
        let cx = 56i64;
        let cz = -44i64;
        let half_w = 8i64;

        // Descarte rápido por AABB horizontal
        if base_x + CHUNK_SIZE as i64 <= cx - half_w
            || base_x > cx + half_w
            || base_z + CHUNK_SIZE as i64 <= cz - half_w
            || base_z > cz + half_w
        {
            return;
        }

        let ground = self.surface_height(cx, cz).max(SEA_LEVEL + 4);
        let top = (ground + 46).min(122);

        for wy in (ground - 6)..=top {
            if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
                continue;
            }
            let progress = ((wy - ground).max(0) as f32 / 46.0).clamp(0.0, 1.0);
            let r = (7.0 - progress * 2.5).round() as i64;
            for dz in -r..=r {
                for dx in -r..=r {
                    let edge_x = dx.abs() == r;
                    let edge_z = dz.abs() == r;
                    let is_pillar = dx.abs() >= r - 1 && dz.abs() >= r - 1;
                    let is_floor = (wy - ground) % 12 == 0 && (dx.abs() < r && dz.abs() < r);

                    // Arcos monumentales abiertos en cada piso
                    let arch_open = !is_pillar && ((wy - ground) % 12 > 2 && (wy - ground) % 12 < 10)
                        && (dx.abs() <= 2 || dz.abs() <= 2);

                    let solid_wall = (edge_x || edge_z) && !arch_open;
                    if !solid_wall && !is_floor && !is_pillar {
                        continue;
                    }

                    // Erosión natural en la parte superior
                    let wear = hash_f32_3(cx + dx, wy, cz + dz, self.seed.0 ^ 0xD00D);
                    if progress > 0.72 && wear > (1.15 - progress * 0.65) {
                        continue;
                    }

                    let mat = if wy <= ground + 5 && wear > 0.45 {
                        VoxelId::MOSS_STONE
                    } else if is_pillar && (wy - ground) % 6 == 0 {
                        VoxelId::SLATE
                    } else if is_floor && dx == 0 && dz == 0 {
                        VoxelId::GLOW_MUSHROOM
                    } else {
                        VoxelId::RUIN_BRICK
                    };

                    set_if_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn set_if_inside(
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    wx: i64,
    wy: i64,
    wz: i64,
    voxel: VoxelId,
) {
    let lx = wx - base_x;
    let ly = wy - base_y;
    let lz = wz - base_z;
    if (0..CHUNK_SIZE as i64).contains(&lx)
        && (0..CHUNK_SIZE as i64).contains(&ly)
        && (0..CHUNK_SIZE as i64).contains(&lz)
    {
        chunk.set(lx as usize, ly as usize, lz as usize, voxel);
    }
}

impl WorldGenerator for BaselineGenerator {
    fn generate_chunk(&self, pos: ChunkPos) -> Chunk64 {
        let mut chunk = Chunk64::new_empty(pos);
        let base_x = pos.0.x as i64 * CHUNK_SIZE as i64;
        let base_y = pos.0.y as i64 * CHUNK_SIZE as i64;
        let base_z = pos.0.z as i64 * CHUNK_SIZE as i64;

        // Fast-path: chunks puramente subterráneos o puro cielo
        if base_y + CHUNK_SIZE as i64 <= 0 {
            for by in 0..BRICKS_PER_AXIS {
                for bz in 0..BRICKS_PER_AXIS {
                    for bx in 0..BRICKS_PER_AXIS {
                        chunk.fill_brick(bx, by, bz, VoxelId::STONE);
                    }
                }
            }
            return chunk;
        }
        if base_y >= 128 {
            return chunk;
        }

        // Precalcular mapa de alturas del chunk (64×64) para evitar recalcular por cada Y
        let mut heights = [0i64; CHUNK_SIZE * CHUNK_SIZE];
        for z in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                heights[z * CHUNK_SIZE + x] = self.surface_height(base_x + x as i64, base_z + z as i64);
            }
        }

        for z in 0..CHUNK_SIZE {
            let wz = base_z + z as i64;
            for x in 0..CHUNK_SIZE {
                let wx = base_x + x as i64;
                let h = heights[z * CHUNK_SIZE + x];
                let h_xp = if x + 1 < CHUNK_SIZE {
                    heights[z * CHUNK_SIZE + x + 1]
                } else {
                    self.surface_height(wx + 1, wz)
                };
                let h_zp = if z + 1 < CHUNK_SIZE {
                    heights[(z + 1) * CHUNK_SIZE + x]
                } else {
                    self.surface_height(wx, wz + 1)
                };
                let steep = (h - h_xp).abs().max((h - h_zp).abs()) >= 2;
                let flower_roll = hash_f32_2(wx, wz, self.seed.0 ^ 0xF00D);

                let max_y = h.max(SEA_LEVEL);
                for y in 0..CHUNK_SIZE {
                    let wy = base_y + y as i64;
                    if wy > max_y {
                        continue;
                    }

                    if wy > h {
                        if wy <= SEA_LEVEL {
                            chunk.set(x, y, z, VoxelId::WATER);
                        }
                        continue;
                    }

                    // Cavernas y grutas 3D
                    if self.is_carved_cave(wx, wy, wz, h) {
                        // Hongos bioluminiscentes en el suelo de grutas oscuras
                        let below_solid = !self.is_carved_cave(wx, wy - 1, wz, h);
                        if below_solid
                            && wy > SEA_LEVEL
                            && hash_f32_3(wx, wy, wz, self.seed.0 ^ 0xCAFE) > 0.965
                        {
                            chunk.set(x, y, z, VoxelId::GLOW_MUSHROOM);
                        }
                        continue;
                    }

                    let voxel = if wy == h {
                        if h <= SEA_LEVEL + 2 {
                            VoxelId::SAND
                        } else if steep || h > 72 {
                            if (wy / 4) % 2 == 0 {
                                VoxelId::SLATE
                            } else {
                                VoxelId::STONE
                            }
                        } else if flower_roll > 0.935 {
                            VoxelId::WILDFLOWER_BLUE
                        } else {
                            VoxelId::GRASS
                        }
                    } else if wy > h - 4 {
                        if h <= SEA_LEVEL + 2 {
                            VoxelId::SAND
                        } else if steep {
                            VoxelId::SLATE
                        } else {
                            VoxelId::DIRT
                        }
                    } else if (wy + (wx >> 3)) % 7 == 0 {
                        VoxelId::SLATE
                    } else {
                        VoxelId::STONE
                    };

                    chunk.set(x, y, z, voxel);
                }
            }
        }

        // 2. Bosques orgánicos y ruina monolítica
        self.stamp_trees_in_chunk(&mut chunk, base_x, base_y, base_z);
        self.stamp_monolith(&mut chunk, base_x, base_y, base_z);

        chunk
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_generator_produces_deterministic_terrain() {
        let generator = BaselineGenerator::new(42);
        let a = generator.generate_chunk(ChunkPos::ZERO);
        let b = generator.generate_chunk(ChunkPos::ZERO);
        assert!(a.non_empty_brick_count() > 0);
        assert_eq!(a.brick_occupancy, b.brick_occupancy);
    }

    #[test]
    fn cloud_generator_creates_16x16_macro_clouds() {
        let generator = BaselineGenerator::new(2026);
        let clouds = generator.generate_clouds(256);
        assert!(!clouds.is_empty());
        assert_eq!(clouds[0].size[0], 16.0);
        assert_eq!(clouds[0].size[2], 16.0);
    }
}
