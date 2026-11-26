//! Deterministic 24-biome procedural world generation engine for Vox (inspired by `@jj3maj`):
//! - Rich procedural noise (`noise`): 2D/3D Simplex, FBM, Ridged Multifractal, Worley/Voronoi
//!   cellular `(f1, f2, cell_id)`, domain warping, and geomorphology terrain splines.
//! - 24 distinct art-directed biomes (`biomes`) in continuous 5D climate space with smooth
//!   multi-biome border blending and guaranteed `<5 ms` spiral `locate_biome`.
//! - 15+ cross-chunk organic trees, giant bioluminescent mushrooms, coral reefs, amethyst
//!   crystal spires, glacial ice spires, and groundcover (`flora`).
//! - 5 monumental procedural structures with terrain foundation blending (`structures`).
//! - Infinite async `ChunkStreamer` (`streamer`) with rayon worker pool + frustum priority.

pub mod biomes;
pub mod flora;
pub mod noise;
pub mod streamer;
pub mod structures;

use serde::{Deserialize, Serialize};
pub use vox_core::BiomeId;
use vox_core::ChunkPos;
use vox_voxel::{BRICKS_PER_AXIS, CHUNK_SIZE, Chunk64, VoxelId};

pub use biomes::{
    BiomeBlend, BiomePalette, CaveStyle, Climate5D, ColumnSample, evaluate_column,
    evaluate_surface_height, locate_biome, palette_for_biome, sample_biome, sample_biome_blend,
    sample_climate_5d,
};
pub use streamer::{ChunkStreamer, StreamUpdate, StreamerConfig};

use noise::{fbm_2d, hash_f32_2, hash_f32_3, ridged_3d, simplex_3d, worley_3d};

pub const SEA_LEVEL: i64 = 26;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorldSeed(pub u64);

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClimateSample {
    pub temperature: f32,
    pub variance: f32,
    pub continentalness: f32,
}

pub trait WorldGenerator: Send + Sync {
    fn generate_chunk(&self, pos: ChunkPos) -> Chunk64;
}

/// Macro voxelized cloud block (`16×16` footprint, inspired by `@jj3maj`).
#[derive(Debug, Clone, Copy)]
pub struct CloudVoxel {
    pub origin: [f32; 3],
    pub size: [f32; 3],
}

/// Primary 24-biome procedural world generator (upgraded drop-in successor to Hito 1 baseline).
#[derive(Debug, Clone)]
pub struct BaselineGenerator {
    pub seed: WorldSeed,
}

impl BaselineGenerator {
    pub fn new(seed: u64) -> Self {
        Self {
            seed: WorldSeed(seed),
        }
    }

    /// Samples legacy 3-axis climate summary at world column `(wx, wz)`.
    #[inline]
    pub fn sample_climate(&self, wx: i64, wz: i64) -> ClimateSample {
        let c = sample_climate_5d(self.seed.0, wx, wz);
        ClimateSample {
            temperature: c.temperature,
            variance: c.erosion,
            continentalness: c.continentalness,
        }
    }

    /// Samples the full 5D climate vector (`temperature`, `moisture`, `continentalness`, `erosion`, `weirdness`).
    #[inline]
    pub fn sample_climate_5d(&self, wx: i64, wz: i64) -> Climate5D {
        sample_climate_5d(self.seed.0, wx, wz)
    }

    /// Fast O(1) biome lookup at `(wx, wz)` for HUD display and gameplay systems.
    #[inline]
    pub fn sample_biome(&self, wx: i64, wz: i64) -> BiomeId {
        sample_biome(self.seed.0, wx, wz)
    }

    /// Guaranteed fast (`<5 ms`) spiral search returning world `[wx, wz]` coordinates inside `target`.
    pub fn locate_biome(&self, origin: [i64; 2], target: BiomeId) -> [i64; 2] {
        locate_biome(self.seed.0, origin, target)
    }

    /// Blended surface terrain height at `(wx, wz)` across all 24 biomes.
    #[inline]
    pub fn surface_height(&self, wx: i64, wz: i64) -> i64 {
        evaluate_surface_height(self.seed.0, wx, wz)
    }

    /// Safe surface spawn elevation at `(wx, wz)` (always above sea/magma level).
    pub fn spawn_height(&self, wx: i64, wz: i64) -> i64 {
        let col = evaluate_column(self.seed.0, wx, wz);
        let safe_floor = col.water_level.max(SEA_LEVEL) + 2;
        col.height.max(safe_floor)
    }

    /// Generates macro `16×16` voxelized cloud volumes over the visible radius.
    pub fn generate_clouds(&self, radius_world: i64) -> Vec<CloudVoxel> {
        let step = 16i64;
        let mut clouds = Vec::new();
        let grid_r = radius_world / step;
        for gz in -grid_r..=grid_r {
            for gx in -grid_r..=grid_r {
                let wx = gx * step;
                let wz = gz * step;
                let n = fbm_2d(
                    wx as f32 * 0.0045,
                    wz as f32 * 0.0045,
                    self.seed.0 ^ 0x9999,
                    3,
                );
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

    /// Evaluates a continuous 3D cavern scalar (`< 0.0` = carved void, `>= 0.0` = solid rock)
    /// at world coordinates `(wx, wy, wz)`. Sampled on a `4×4×4` trilinear lattice inside
    /// `generate_chunk` for a ~15× speedup with zero chunk-boundary seams!
    #[inline]
    fn cave_density_at(&self, wx: i64, wy: i64, wz: i64, style: CaveStyle) -> f32 {
        let fx = wx as f32;
        let fy = wy as f32;
        let fz = wz as f32;

        match style {
            CaveStyle::SeaArches => {
                // Sea-level vaulted coastal arches (`arch > 0.30` => negative = carved)
                let arch = if (SEA_LEVEL - 4..=SEA_LEVEL + 18).contains(&wy) {
                    0.30 - simplex_3d(
                        fx * 0.036,
                        (fy - (SEA_LEVEL as f32 + 5.0)) * 0.068,
                        fz * 0.036,
                        self.seed.0 ^ 0x5EA4_0001,
                    )
                } else {
                    1.0
                };
                arch.min(self.standard_cave_scalar(fx, fy, fz))
            }
            CaveStyle::CrystalKarst => {
                let c = simplex_3d(fx * 0.038, fy * 0.055, fz * 0.038, self.seed.0 ^ 0xCA25_0002).abs() - 0.18;
                let r = 0.78 - ridged_3d(fx * 0.055, fy * 0.065, fz * 0.055, self.seed.0 ^ 0xCA25_0003, 2);
                c.min(r)
            }
            CaveStyle::AbyssGrotto => {
                let (wf1, wf2, _) = worley_3d(
                    fx * 0.042,
                    fy * 0.052,
                    fz * 0.042,
                    self.seed.0 ^ 0xAB75_0004,
                );
                let s = simplex_3d(fx * 0.032, fy * 0.042, fz * 0.032, self.seed.0 ^ 0xAB75_0005);
                // Negative when `(wf2 - wf1) > 0.24` AND `s > -0.15`
                (0.24 - (wf2 - wf1)).max(-0.15 - s)
            }
            CaveStyle::Volcanic => {
                let c1 = simplex_3d(fx * 0.040, fy * 0.062, fz * 0.040, self.seed.0 ^ 0x701C_0006).abs();
                let c2 = simplex_3d(
                    fx * 0.075 + 19.0,
                    fy * 0.085,
                    fz * 0.075 - 27.0,
                    self.seed.0 ^ 0x701C_0007,
                )
                .abs();
                c1 + c2 * 0.55 - 0.27
            }
            CaveStyle::Glacial => {
                simplex_3d(fx * 0.045, fy * 0.065, fz * 0.045, self.seed.0 ^ 0x61AC_0008).abs() - 0.16
            }
            CaveStyle::Standard => self.standard_cave_scalar(fx, fy, fz),
        }
    }

    #[inline]
    fn standard_cave_scalar(&self, fx: f32, fy: f32, fz: f32) -> f32 {
        let c1 = simplex_3d(fx * 0.038, fy * 0.060, fz * 0.038, self.seed.0 ^ 0x7777_1001).abs();
        let c2 = simplex_3d(
            fx * 0.078 + 31.0,
            fy * 0.092,
            fz * 0.078 - 17.0,
            self.seed.0 ^ 0x8888_2002,
        )
        .abs();
        c1 + c2 * 0.55 - 0.24
    }

    /// Evaluates natural 3D rock sky-bridges spanning between `ShatteredSkyPillars`.
    #[inline]
    fn is_sky_pillar_bridge(&self, wx: i64, wy: i64, wz: i64, col: &ColumnSample) -> bool {
        if col.biome != BiomeId::ShatteredSkyPillars {
            return false;
        }
        if !(48..=72).contains(&wy) || col.voronoi_edge > 0.17 {
            return false;
        }
        let n = simplex_3d(
            wx as f32 * 0.045,
            wy as f32 * 0.11,
            wz as f32 * 0.045,
            self.seed.0 ^ 0x567B_21D6,
        );
        n > 0.52
    }

    /// Selects the stratified terrain material for solid voxel `(wx, wy, wz)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn select_terrain_voxel(
        &self,
        wx: i64,
        wy: i64,
        wz: i64,
        col: &ColumnSample,
        palette: &BiomePalette,
        steep: bool,
        flower_roll: f32,
    ) -> VoxelId {
        let h = col.height;
        let depth = h - wy;

        // 1. Special iconic stratified canyon bands (`StratifiedRedCanyon`)
        if col.biome == BiomeId::StratifiedRedCanyon {
            let strata_idx = ((wy + ((wx + wz) >> 4)) / 3).rem_euclid(6);
            if depth == 0 && !steep && wy < SEA_LEVEL + 12 {
                return VoxelId::RED_SAND;
            }
            return match strata_idx {
                0 => VoxelId::TERRACOTTA_RED,
                1 => VoxelId::TERRACOTTA_ORANGE,
                2 => VoxelId::TERRACOTTA_OCHRE,
                3 => VoxelId::RED_SANDSTONE,
                4 => VoxelId::TERRACOTTA_BROWN,
                _ => VoxelId::TERRACOTTA_RED,
            };
        }

        // 2. Desert oasis emerald ring inside `GoldenSandDunes`
        if col.biome == BiomeId::GoldenSandDunes
            && col.oasis_factor > 0.45
            && (SEA_LEVEL..=SEA_LEVEL + 4).contains(&h)
        {
            return if depth == 0 {
                VoxelId::GRASS_LUSH
            } else if depth < 3 {
                VoxelId::DIRT
            } else {
                VoxelId::SANDSTONE
            };
        }

        // 3. Underwater bed & shorelines
        if h < col.water_level {
            if depth <= 2 {
                return palette.underwater_bed;
            }
            return palette.deep_stone;
        }
        if h <= col.water_level + 1 && !matches!(
            col.biome,
            BiomeId::SunkenCypressSwamp
                | BiomeId::VolcanicBasaltCaldera
                | BiomeId::ObsidianAshWastes
                | BiomeId::BioluminescentAbyssGrotto
        ) {
            return if depth <= 3 {
                palette.shore
            } else {
                palette.deep_stone
            };
        }

        // 4. Steep exposed cliff faces
        if steep {
            if col.biome == BiomeId::ChalkWhiteCliffs {
                return if wy % 7 == 0 {
                    VoxelId::LIMESTONE
                } else {
                    VoxelId::CHALK
                };
            }
            return if (wy / 4) & 1 == 0 {
                palette.cliff_primary
            } else {
                palette.cliff_secondary
            };
        }

        // 5. Surface cap (`wy == h`)
        if depth == 0 {
            return match col.biome {
                BiomeId::AlpineSnowPeaks => {
                    if wy >= 74 {
                        VoxelId::SNOW
                    } else if wy >= 58 {
                        VoxelId::SNOW_CAP
                    } else {
                        VoxelId::GRASS_TAIGA
                    }
                }
                BiomeId::MistyPineTaiga => {
                    if wy >= 64 {
                        VoxelId::SNOW_CAP
                    } else if flower_roll > 0.72 {
                        VoxelId::PODZOL
                    } else {
                        VoxelId::GRASS_TAIGA
                    }
                }
                BiomeId::LavenderHighlandMeadows => {
                    if flower_roll > 0.66 {
                        VoxelId::LAVENDER_TUFT
                    } else if flower_roll < 0.08 {
                        VoxelId::WILDFLOWER_BLUE
                    } else {
                        VoxelId::GRASS_LAVENDER
                    }
                }
                BiomeId::BirchWhisperForest => {
                    if flower_roll > 0.92 {
                        VoxelId::WILDFLOWER_BLUE
                    } else if flower_roll < 0.03 {
                        VoxelId::WILDFLOWER_GOLD
                    } else {
                        VoxelId::GRASS_LUSH
                    }
                }
                BiomeId::CherryBlossomSanctuary | BiomeId::ChalkWhiteCliffs | BiomeId::AncientAqueductValley => {
                    if flower_roll > 0.91 {
                        VoxelId::WILDFLOWER_BLUE
                    } else if flower_roll < 0.06 {
                        VoxelId::WILDFLOWER_GOLD
                    } else {
                        palette.surface
                    }
                }
                BiomeId::GoldenAutumnWoodland | BiomeId::SunlitSavannaPlateau => {
                    if flower_roll > 0.93 {
                        VoxelId::WILDFLOWER_GOLD
                    } else if flower_roll < 0.18 {
                        palette.surface_alt
                    } else {
                        palette.surface
                    }
                }
                BiomeId::ObsidianAshWastes => {
                    if col.voronoi_edge < 0.10 || flower_roll > 0.78 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::ASH
                    }
                }
                BiomeId::VolcanicBasaltCaldera => {
                    if col.voronoi_edge < 0.07 {
                        VoxelId::OBSIDIAN
                    } else if wy > 56 && flower_roll > 0.62 {
                        VoxelId::ASH
                    } else {
                        VoxelId::BASALT
                    }
                }
                BiomeId::FrozenIceSpires => {
                    if flower_roll > 0.76 {
                        VoxelId::PACKED_ICE
                    } else {
                        VoxelId::SNOW
                    }
                }
                _ => {
                    if flower_roll > 0.82 {
                        palette.surface_alt
                    } else {
                        palette.surface
                    }
                }
            };
        }

        // 6. Subsurface strata (`1 <= depth <= 3`)
        if depth <= 3 {
            return palette.subsurface;
        }

        // 7. Deep stratified bedrock
        if (wy + (wx >> 3)) % 7 == 0 {
            palette.cliff_primary
        } else {
            palette.deep_stone
        }
    }
}

impl WorldGenerator for BaselineGenerator {
    fn generate_chunk(&self, pos: ChunkPos) -> Chunk64 {
        let mut chunk = Chunk64::new_empty(pos);
        let base_x = pos.0.x as i64 * CHUNK_SIZE as i64;
        let base_y = pos.0.y as i64 * CHUNK_SIZE as i64;
        let base_z = pos.0.z as i64 * CHUNK_SIZE as i64;

        // Fast-path: pure deep subterranean or pure open sky above max terrain + trees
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

        // 1. Precompute 64×64 column table (height, biome, voronoi, oasis, climate) once per chunk.
        let mut columns = [ColumnSample {
            height: SEA_LEVEL,
            biome: BiomeId::BirchWhisperForest,
            secondary_biome: BiomeId::BirchWhisperForest,
            primary_weight: 1.0,
            water_level: SEA_LEVEL,
            voronoi_f1: 0.5,
            voronoi_edge: 0.5,
            voronoi_cell: 0,
            oasis_factor: 0.0,
            climate: Climate5D {
                temperature: 0.0,
                moisture: 0.0,
                continentalness: 0.0,
                erosion: 0.0,
                weirdness: 0.0,
            },
        }; CHUNK_SIZE * CHUNK_SIZE];

        let mut max_terrain_y = i64::MIN;
        let mut has_sky_pillars = false;

        for z in 0..CHUNK_SIZE {
            let wz = base_z + z as i64;
            for x in 0..CHUNK_SIZE {
                let wx = base_x + x as i64;
                let col = evaluate_column(self.seed.0, wx, wz);
                let top = col.height.max(col.water_level);
                if top > max_terrain_y {
                    max_terrain_y = top;
                }
                if col.biome == BiomeId::ShatteredSkyPillars {
                    has_sky_pillars = true;
                }
                columns[z * CHUNK_SIZE + x] = col;
            }
        }

        let effective_max_y = if has_sky_pillars {
            max_terrain_y.max(74)
        } else {
            max_terrain_y
        };

        // 2. Fill terrain, water/magma, 3D caves, sea arches, sky bridges, and underground glow colonies.
        if base_y <= effective_max_y {
            // Precompute 4×4×4 trilinear cave density lattice (17×17×17 max = ~3,000 samples vs 262,144!).
            const STEP: usize = 4;
            const GRID: usize = CHUNK_SIZE / STEP + 1; // 17
            let max_gy = ((((effective_max_y - base_y).max(0) as usize) + STEP) / STEP).min(GRID - 1);
            let mut cave_grid = [1.0f32; GRID * GRID * GRID];

            for gz in 0..GRID {
                let lz = (gz * STEP).min(CHUNK_SIZE - 1);
                let wz = base_z + (gz * STEP) as i64;
                for gx in 0..GRID {
                    let lx = (gx * STEP).min(CHUNK_SIZE - 1);
                    let wx = base_x + (gx * STEP) as i64;
                    let col = columns[lz * CHUNK_SIZE + lx];
                    let style = palette_for_biome(col.biome).cave_style;
                    let col_max_gy = ((((col.height - base_y).max(0) as usize) + STEP) / STEP).min(max_gy);
                    for gy in 0..=col_max_gy {
                        let wy = base_y + (gy * STEP) as i64;
                        if wy > 3 {
                            cave_grid[(gy * GRID + gz) * GRID + gx] =
                                self.cave_density_at(wx, wy, wz, style);
                        }
                    }
                }
            }

            #[inline]
            fn sample_cave_trilinear(grid: &[f32; GRID * GRID * GRID], x: usize, y: usize, z: usize) -> f32 {
                let gx = x >> 2;
                let gy = y >> 2;
                let gz = z >> 2;
                let fx = (x & 3) as f32 * 0.25;
                let fy = (y & 3) as f32 * 0.25;
                let fz = (z & 3) as f32 * 0.25;

                let idx000 = (gy * GRID + gz) * GRID + gx;
                let idx100 = idx000 + 1;
                let idx010 = idx000 + GRID * GRID;
                let idx110 = idx010 + 1;
                let idx001 = idx000 + GRID;
                let idx101 = idx001 + 1;
                let idx011 = idx010 + GRID;
                let idx111 = idx011 + 1;

                let x00 = grid[idx000] + (grid[idx100] - grid[idx000]) * fx;
                let x10 = grid[idx010] + (grid[idx110] - grid[idx010]) * fx;
                let x01 = grid[idx001] + (grid[idx101] - grid[idx001]) * fx;
                let x11 = grid[idx011] + (grid[idx111] - grid[idx011]) * fx;

                let y0 = x00 + (x10 - x00) * fy;
                let y1 = x01 + (x11 - x01) * fy;
                y0 + (y1 - y0) * fz
            }

            for z in 0..CHUNK_SIZE {
                let wz = base_z + z as i64;
                for x in 0..CHUNK_SIZE {
                    let wx = base_x + x as i64;
                    let col = columns[z * CHUNK_SIZE + x];
                    let h = col.height;
                    let palette = palette_for_biome(col.biome);

                    let h_xp = if x + 1 < CHUNK_SIZE {
                        columns[z * CHUNK_SIZE + x + 1].height
                    } else {
                        evaluate_surface_height(self.seed.0, wx + 1, wz)
                    };
                    let h_zp = if z + 1 < CHUNK_SIZE {
                        columns[(z + 1) * CHUNK_SIZE + x].height
                    } else {
                        evaluate_surface_height(self.seed.0, wx, wz + 1)
                    };
                    let h_xm = if x > 0 {
                        columns[z * CHUNK_SIZE + x - 1].height
                    } else {
                        h
                    };
                    let h_zm = if z > 0 {
                        columns[(z - 1) * CHUNK_SIZE + x].height
                    } else {
                        h
                    };
                    let min_neighbor_h = h.min(h_xp).min(h_zp).min(h_xm).min(h_zm);
                    let steep = (h - h_xp).abs().max((h - h_zp).abs()) >= 2;
                    let flower_roll = hash_f32_2(wx, wz, self.seed.0 ^ 0xF00D);

                    let col_max_y = if col.biome == BiomeId::ShatteredSkyPillars {
                        h.max(col.water_level).max(74)
                    } else {
                        h.max(col.water_level)
                    };

                    let y_end = ((col_max_y - base_y + 1).clamp(0, CHUNK_SIZE as i64)) as usize;
                    let mut prev_solid = base_y <= 4;

                    for y in 0..y_end {
                        let wy = base_y + y as i64;

                        // Above terrain surface: water, magma, frozen sea ice, or sky pillar bridges
                        if wy > h {
                            if wy <= col.water_level {
                                let fluid = if col.biome == BiomeId::ObsidianAshWastes
                                    && col.voronoi_edge < 0.065
                                {
                                    VoxelId::LAVA_MAGMA
                                } else if col.biome == BiomeId::FrozenIceSpires && wy == SEA_LEVEL {
                                    VoxelId::PACKED_ICE
                                } else {
                                    palette.water
                                };
                                chunk.set(x, y, z, fluid);
                            } else if self.is_sky_pillar_bridge(wx, wy, wz, &col) {
                                let mat = if wy >= 68 {
                                    VoxelId::MOSS_STONE
                                } else {
                                    VoxelId::SLATE
                                };
                                chunk.set(x, y, z, mat);
                            }
                            prev_solid = false;
                            continue;
                        }

                        // 3D Caves, Sea Arches, Karst Caverns & Abyss Grottos (via 4×4×4 trilinear lattice)
                        let depth = h - wy;
                        let cave_eligible = wy > 4
                            && match palette.cave_style {
                                CaveStyle::SeaArches => {
                                    (depth >= 3 && h >= SEA_LEVEL + 10 && (SEA_LEVEL - 2..=SEA_LEVEL + 16).contains(&wy))
                                        || (depth >= 5 && h >= SEA_LEVEL - 1)
                                }
                                CaveStyle::CrystalKarst => (8..=42).contains(&wy) && depth >= 3,
                                CaveStyle::AbyssGrotto => {
                                    (8..=50).contains(&wy) && (depth >= 2 || col.voronoi_f1 < 0.22)
                                }
                                CaveStyle::Volcanic => (7..=36).contains(&wy) && depth >= 3,
                                CaveStyle::Glacial => wy >= 8 && depth >= 4,
                                CaveStyle::Standard => {
                                    if h < SEA_LEVEL - 1 && depth < 6 {
                                        false
                                    } else {
                                        depth >= 5 || (depth >= 1 && h > SEA_LEVEL + 14)
                                    }
                                }
                            };

                        if cave_eligible && sample_cave_trilinear(&cave_grid, x, y, z) < 0.0 {
                            // Flood sea-level coastal arches with crystal water
                            if palette.cave_style == CaveStyle::SeaArches && wy <= SEA_LEVEL {
                                chunk.set(x, y, z, VoxelId::WATER);
                                prev_solid = false;
                                continue;
                            }
                            // Volcanic magma cave floors
                            if palette.cave_style == CaveStyle::Volcanic && wy <= 13 {
                                chunk.set(x, y, z, VoxelId::LAVA_MAGMA);
                                prev_solid = false;
                                continue;
                            }
                            // Subterranean pools in Abyss Grottos
                            if palette.cave_style == CaveStyle::AbyssGrotto && wy <= 13 {
                                chunk.set(x, y, z, VoxelId::WATER);
                                prev_solid = false;
                                continue;
                            }

                            // Glowing cave flora & crystals strictly inside enclosed underground caverns
                            // (never on shallow sunlit cliff pockets or exposed canyon/arch faces).
                            let min_glow_depth = match palette.cave_style {
                                CaveStyle::CrystalKarst | CaveStyle::AbyssGrotto => 6,
                                CaveStyle::Standard
                                | CaveStyle::Volcanic
                                | CaveStyle::Glacial
                                | CaveStyle::SeaArches => 8,
                            };
                            let truly_underground =
                                depth >= min_glow_depth && (min_neighbor_h - wy) >= min_glow_depth;
                            let allow_glow = truly_underground
                                && !(palette.cave_style == CaveStyle::SeaArches
                                    && wy >= SEA_LEVEL - 2);

                            if prev_solid && allow_glow {
                                let glow_roll = hash_f32_3(wx, wy, wz, self.seed.0 ^ 0xCAFE_B101);
                                match palette.cave_style {
                                    CaveStyle::CrystalKarst if glow_roll > 0.90 => {
                                        chunk.set(x, y, z, VoxelId::AMETHYST_CRYSTAL);
                                    }
                                    CaveStyle::AbyssGrotto if glow_roll > 0.87 => {
                                        let m = if glow_roll > 0.96 {
                                            VoxelId::AMETHYST_CRYSTAL
                                        } else if glow_roll > 0.915 {
                                            VoxelId::GLOW_MUSHROOM_CYAN
                                        } else {
                                            VoxelId::GLOW_MUSHROOM_MAGENTA
                                        };
                                        chunk.set(x, y, z, m);
                                    }
                                    _ if glow_roll > 0.962 => {
                                        let m = if wy < 18 && glow_roll > 0.985 {
                                            VoxelId::GLOW_MUSHROOM_MAGENTA
                                        } else {
                                            VoxelId::GLOW_MUSHROOM_CYAN
                                        };
                                        chunk.set(x, y, z, m);
                                    }
                                    _ => {}
                                }
                            }
                            prev_solid = false;
                            continue;
                        }

                        // Solid terrain voxel
                        let voxel =
                            self.select_terrain_voxel(wx, wy, wz, &col, &palette, steep, flower_roll);
                        chunk.set(x, y, z, voxel);
                        prev_solid = true;
                    }
                }
            }
        }

        // 3. Cross-chunk procedural flora (15+ tree/mushroom/coral/crystal/spire types + groundcover)
        flora::stamp_flora_in_chunk(self.seed.0, &mut chunk, base_x, base_y, base_z, &columns);

        // 4. Regional monumental structures (Monolith, Aqueduct, Mossy Ruins, Desert Obelisk, Watchtower)
        structures::stamp_structures_in_chunk(self.seed.0, &mut chunk, base_x, base_y, base_z);

        chunk
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use std::time::Instant;

    #[test]
    fn baseline_generator_produces_deterministic_terrain() {
        let generator = BaselineGenerator::new(42);
        let a = generator.generate_chunk(ChunkPos::ZERO);
        let b = generator.generate_chunk(ChunkPos::ZERO);
        assert!(a.non_empty_brick_count() > 0);
        assert_eq!(a.brick_occupancy, b.brick_occupancy);
        for z in (0..CHUNK_SIZE).step_by(7) {
            for y in (0..CHUNK_SIZE).step_by(7) {
                for x in (0..CHUNK_SIZE).step_by(7) {
                    assert_eq!(a.get(x, y, z), b.get(x, y, z));
                }
            }
        }
    }

    #[test]
    fn cloud_generator_creates_16x16_macro_clouds() {
        let generator = BaselineGenerator::new(2026);
        let clouds = generator.generate_clouds(256);
        assert!(!clouds.is_empty());
        assert_eq!(clouds[0].size[0], 16.0);
        assert_eq!(clouds[0].size[2], 16.0);
    }

    #[test]
    fn noise_primitives_worley_simplex_and_splines_are_valid() {
        for i in -12..12 {
            let x = i as f32 * 0.37;
            let z = i as f32 * -0.53;
            let s2 = noise::simplex_2d(x, z, 2026);
            assert!((-1.0..=1.0).contains(&s2), "simplex_2d out of bounds: {s2}");

            let s3 = noise::simplex_3d(x, z * 0.5, z, 2026);
            assert!((-1.0..=1.0).contains(&s3), "simplex_3d out of bounds: {s3}");

            let (f1, f2, cell) = noise::worley_2d(x, z, 2026);
            assert!(f1 >= 0.0 && f2 >= f1, "invalid worley_2d: f1={f1}, f2={f2}");
            let (f1b, f2b, cell_b) = noise::worley_2d(x, z, 2026);
            assert_eq!((f1, f2, cell), (f1b, f2b, cell_b));

            let (wf1, wf2, _) = noise::worley_3d(x, 0.25, z, 2026);
            assert!(wf1 >= 0.0 && wf2 >= wf1, "invalid worley_3d: f1={wf1}, f2={wf2}");
        }

        // Spline monotonicity & endpoint clamping
        let low = noise::continentalness_to_elevation(-2.0);
        let mid = noise::continentalness_to_elevation(0.0);
        let high = noise::continentalness_to_elevation(2.0);
        assert!(low < mid && mid < high);
    }

    #[test]
    fn all_24_biomes_are_reachable_and_generate_valid_terrain() {
        for &seed in &[2026u64, 42u64] {
            let generator = BaselineGenerator::new(seed);
            let mut max_locate_ms = 0.0f64;

            for biome in BiomeId::ALL {
                let t0 = Instant::now();
                let [wx, wz] = generator.locate_biome([0, 0], biome);
                let locate_ms = t0.elapsed().as_secs_f64() * 1000.0;
                max_locate_ms = max_locate_ms.max(locate_ms);

                let sampled = generator.sample_biome(wx, wz);
                assert_eq!(
                    sampled, biome,
                    "seed {seed}: locate_biome({biome:?}) returned [{wx}, {wz}] which sampled as {sampled:?}"
                );

                // Verify palette exists & matches
                let palette = palette_for_biome(biome);
                assert_eq!(palette.biome, biome);

                // Generate ground + sky chunks at the located biome and verify non-empty valid terrain
                let cx = wx.div_euclid(CHUNK_SIZE as i64) as i32;
                let cz = wz.div_euclid(CHUNK_SIZE as i64) as i32;
                let lower = generator.generate_chunk(ChunkPos::new(cx, 0, cz));
                let upper = generator.generate_chunk(ChunkPos::new(cx, 1, cz));
                assert!(
                    lower.non_empty_brick_count() > 0 || upper.non_empty_brick_count() > 0,
                    "seed {seed}: biome {biome:?} at ({cx}, {cz}) produced completely empty chunks!"
                );

                // Spawn height must stay safely within chunk range
                let sh = generator.spawn_height(wx, wz);
                assert!(
                    (SEA_LEVEL..=120).contains(&sh),
                    "seed {seed}: biome {biome:?} produced unsafe spawn_height {sh}"
                );
            }

            // Ensure locate_biome remains ultra-fast (target < 5 ms per biome).
            assert!(
                max_locate_ms < 5.0,
                "seed {seed}: worst locate_biome took {max_locate_ms:.2} ms (budget < 5.0 ms)"
            );
            println!("seed {seed}: all 24 biomes located & verified (worst locate_biome = {max_locate_ms:.3} ms)");
        }
    }

    #[test]
    fn all_24_biomes_occur_naturally_across_world_grid() {
        let mut counts = [0usize; BiomeId::COUNT];
        // Sample 100×100 grid at 80-block stride (8km × 8km world window)
        for gz in -50..50 {
            for gx in -50..50 {
                let b = sample_biome(2026, gx * 80, gz * 80);
                counts[b.index()] += 1;
            }
        }
        let min_count = counts.iter().copied().min().unwrap_or(0);
        let max_count = counts.iter().copied().max().unwrap_or(0);
        println!("natural 24-biome distribution (10,000 samples): min={min_count}, max={max_count}");
        for biome in BiomeId::ALL {
            assert!(
                counts[biome.index()] >= 25,
                "biome {biome:?} is underrepresented in natural distribution: only {} / 10000 samples",
                counts[biome.index()]
            );
        }
    }

    #[test]
    fn spawn_monolith_and_cross_chunk_trees_generate_cleanly() {
        let generator = BaselineGenerator::new(2026);

        // Spawn Monolith Spire at (56, -44) resides in chunk (0, 0..=1, -1)
        let mono_low = generator.generate_chunk(ChunkPos::new(0, 0, -1));
        let mono_high = generator.generate_chunk(ChunkPos::new(0, 1, -1));
        let mut ruin_voxels = 0usize;
        for chunk in [&mono_low, &mono_high] {
            for y in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    for x in 0..CHUNK_SIZE {
                        let v = chunk.get(x, y, z);
                        if matches!(
                            v,
                            VoxelId::RUIN_BRICK | VoxelId::ANCIENT_PILLAR | VoxelId::DARK_RUIN_BRICK
                        ) {
                            ruin_voxels += 1;
                        }
                    }
                }
            }
        }
        assert!(
            ruin_voxels > 200,
            "Spawn Monolith Spire should stamp substantial masonry (found {ruin_voxels} voxels)"
        );

        // Verify cross-chunk tree foliage continuity across chunk boundary x = 63 | x = 0
        let left = generator.generate_chunk(ChunkPos::new(0, 0, 0));
        let right = generator.generate_chunk(ChunkPos::new(1, 0, 0));
        let mut border_foliage_pairs = 0usize;
        for z in 0..CHUNK_SIZE {
            for y in (SEA_LEVEL as usize + 4)..CHUNK_SIZE {
                if left.get(CHUNK_SIZE - 1, y, z).is_foliage() && right.get(0, y, z).is_foliage() {
                    border_foliage_pairs += 1;
                }
            }
        }
        assert!(
            border_foliage_pairs > 0,
            "Cross-chunk trees in BirchWhisperForest should seamlessly span chunk borders without cutoffs"
        );

        // Measure single-chunk generation latency
        let t0 = Instant::now();
        let _ = generator.generate_chunk(ChunkPos::new(2, 0, 2));
        let single_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("single Chunk64 generation latency (dev opt-level=1): {single_ms:.2} ms | monolith masonry={ruin_voxels} | border foliage pairs={border_foliage_pairs}");
    }

    #[test]
    fn chunk_streamer_sync_core_and_async_streaming_with_unloads() {
        let cfg = StreamerConfig {
            sync_core_radius: 2,
            render_distance_chunks: 4,
            min_chunk_y: 0,
            max_chunk_y: 1,
            max_in_flight: 16,
            frustum_bonus: 3.0,
            unload_margin: 2,
            worker_threads: 0,
        };
        let mut streamer = ChunkStreamer::with_seed(2026, cfg);

        let core_start = Instant::now();
        let core = streamer.generate_sync_core(Vec3::new(0.0, 48.0, 0.0));
        let core_ms = core_start.elapsed().as_secs_f64() * 1000.0;
        println!("ChunkStreamer sync core (50 chunks, r=2): {core_ms:.2} ms");
        assert_eq!(core.len(), 5 * 5 * 2); // 50 chunks
        assert_eq!(streamer.loaded_count(), 50);
        // Verify fast generation (sanity bound for multi-core dev build)
        assert!(core_ms < 2000.0, "sync core took unexpectedly long: {core_ms:.1} ms");

        // Trigger async streaming outward
        let mut total_async_loaded = 0usize;
        for _ in 0..40 {
            let upd = streamer.update(Vec3::new(0.0, 48.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 8);
            total_async_loaded += upd.loaded.len();
            if total_async_loaded >= 8 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            total_async_loaded > 0,
            "async ChunkStreamer should stream additional chunks beyond sync core"
        );

        // Move far away and verify distant chunks are unloaded outside `render_distance + 2`
        let far_update = streamer.update(Vec3::new(1200.0, 48.0, 1200.0), Vec3::new(1.0, 0.0, 0.0), 8);
        assert!(
            !far_update.unloaded.is_empty(),
            "moving far away must report unloaded ChunkPos values"
        );
    }

    #[test]
    fn cave_glow_flora_never_spawns_on_shallow_sunlit_cliffs() {
        let generator = BaselineGenerator::new(2026);
        for biome in [
            BiomeId::StratifiedRedCanyon,
            BiomeId::VolcanicBasaltCaldera,
            BiomeId::CoastalSeaArches,
        ] {
            let [wx, wz] = generator.locate_biome([0, 0], biome);
            let cx = wx.div_euclid(CHUNK_SIZE as i64) as i32;
            let cz = wz.div_euclid(CHUNK_SIZE as i64) as i32;
            for cy in 0..=1 {
                let chunk = generator.generate_chunk(ChunkPos::new(cx, cy, cz));
                let base_x = cx as i64 * CHUNK_SIZE as i64;
                let base_y = cy as i64 * CHUNK_SIZE as i64;
                let base_z = cz as i64 * CHUNK_SIZE as i64;
                for z in 0..CHUNK_SIZE {
                    for x in 0..CHUNK_SIZE {
                        let col = evaluate_column(2026, base_x + x as i64, base_z + z as i64);
                        if matches!(
                            col.biome,
                            BiomeId::BioluminescentMushroomForest | BiomeId::BioluminescentAbyssGrotto
                        ) {
                            continue;
                        }
                        for y in 0..CHUNK_SIZE {
                            let v = chunk.get(x, y, z);
                            if matches!(
                                v,
                                VoxelId::GLOW_MUSHROOM_CYAN | VoxelId::GLOW_MUSHROOM_MAGENTA
                            ) {
                                let wy = base_y + y as i64;
                                let depth = col.height - wy;
                                assert!(
                                    depth >= 8,
                                    "sunlit shallow glow mushroom in {biome:?} at ({}, {wy}, {}), depth={depth}",
                                    base_x + x as i64,
                                    base_z + z as i64
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
