//! Deterministic 24-biome monumental 576m (`Y = -256..+320`, `cy = -4..=4`, `SEA_LEVEL = 44`)
//! procedural world generation engine for Vox v3:
//! - Rich procedural noise (`noise`): 2D/3D Simplex, FBM, Ridged Multifractal, Worley/Voronoi,
//!   domain warping, smooth contour terracing, winding river networks, and elevation splines.
//! - 24 distinct art-directed biomes (`biomes`) in continuous 5D climate space with smooth
//!   multi-biome border blending, `<1 ms` spiral `locate_biome`, hollow coastal sea arches,
//!   offshore sea stacks, 130–248m karst pillars with cliff-top turquoise pools & waterfalls,
//!   contour-terraced crimson badlands, amphitheater crater lakes, and 286m alpine peaks.
//! - Multi-layer 256m subterranean underworld (`-256..0`):
//!   - `0..-64` (`cy=-1`): limestone/slate caves & sparkling amethyst crystal geodes.
//!   - `-64..-160` (`cy=-3..-2`): vast Deep Abyssal Caverns with rock pillars, `-112` lakes & giant glow mushrooms.
//!   - `-160..-256` (`cy=-4..-3`): Deep Mantle Basalt & Magma Chambers with `-224` lava lakes & solid `-256..-252` floor.
//! - True procedural branching organic trees, giant tiered purple/cyan bioluminescent mushrooms,
//!   and dense 3D crossed-quad forest undergrowth (`flora`).
//! - Cathedral-scale monumental structures including the 166m Grand Gothic Citadel Spire ("The Lift"),
//!   Fallen Gothic Pointed-Arch Sandstone Ruins, Multi-Arch Aqueducts, and Badlands Monoliths (`structures`).
//! - Fast `<0.05 ms` empty-sky chunk culling in `cy = 2..=4` + dynamic 3D vertical window `ChunkStreamer` (`streamer`).

pub mod aetherium;
pub mod biomes;
pub mod flora;
pub mod noise;
pub mod streamer;
pub mod structures;
pub mod umbra;

use glam::Vec3;
use serde::{Deserialize, Serialize};
pub use vox_core::{BiomeId, DimensionId};
use vox_core::ChunkPos;
use vox_voxel::{BRICKS_PER_AXIS, CHUNK_SIZE, Chunk64, VoxelId};

pub use biomes::{
    BiomeBlend, BiomePalette, CaveStyle, Climate5D, ColumnSample, SPAWN_CRATER_LAKE_ISLETS,
    SPAWN_CRATER_LAKE_POS, evaluate_column, evaluate_columns_x8, evaluate_surface_height,
    locate_biome, max_possible_biome_y, palette_for_biome, sample_biome, sample_biome_blend,
    sample_climate_5d, sample_climate_5d_x8,
};
pub use flora::{SPAWN_ELDER_BIRCH_POS, SPAWN_ELDER_GROVE_POS};
pub use noise::{fbm_2d_x8, ridged_2d_x8, simplex_2d_x8};
pub use streamer::{ChunkStreamer, StreamUpdate, StreamerConfig};
pub use structures::{SPAWN_ABBEY_POS, SPAWN_MOSSY_ARCH_POS};

use noise::{
    fbm_2d, hash_f32_2, hash_f32_3, lerp, ridged_3d, simplex_2d, simplex_3d, smoothstep,
    worley_2d, worley_3d,
};

pub const SEA_LEVEL: i64 = 44;
pub const WORLD_MIN_Y: i64 = -256;
pub const WORLD_MAX_Y: i64 = 320;
pub const WORLD_MIN_CHUNK_Y: i32 = -4;
pub const WORLD_MAX_CHUNK_Y: i32 = 4;

/// Subterranean Deep Abyssal Cavern lake surface Y (`cy = -2`).
pub const ABYSS_LAKE_LEVEL: i64 = -112;
/// Deep Mantle glowing magma lake surface Y (`cy = -4`).
pub const MANTLE_LAVA_LEVEL: i64 = -224;
/// Solid uncarvable bedrock floor spans `WORLD_MIN_Y..=BEDROCK_CEILING_Y` (`-256..=-252`).
pub const BEDROCK_CEILING_Y: i64 = -252;

/// Re-export of portable 8-lane SIMD `f32x8` for vectorized worldgen noise kernels.
pub use wide::f32x8;

/// 8-lane SIMD linear interpolation helper (`a + (b - a) * t`).
#[inline]
pub fn simd_lerp_f32x8(a: f32x8, b: f32x8, t: f32x8) -> f32x8 {
    a + (b - a) * t
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[test]
    fn wide_f32x8_lerp_smoke() {
        let a = f32x8::splat(2.0);
        let b = f32x8::from([4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]);
        let t = f32x8::splat(0.5);
        let out: [f32; 8] = simd_lerp_f32x8(a, b, t).into();
        assert_eq!(out, [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
    }
}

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

    /// Generates a chunk for a specific playable dimension (defaults to [`WorldGenerator::generate_chunk`]).
    fn generate_chunk_for_dimension(&self, pos: ChunkPos, dim: DimensionId) -> Chunk64 {
        let _ = dim;
        self.generate_chunk(pos)
    }
}

/// Macro voxelized cloud block (`16×16` footprint soaring at `y = 272..282`).
#[derive(Debug, Clone, Copy)]
pub struct CloudVoxel {
    pub origin: [f32; 3],
    pub size: [f32; 3],
}

/// Deterministic coastal sea-arch tunnel descriptor carved cleanly through projecting cliff headlands (Image 4!).
#[derive(Debug, Clone, Copy)]
struct SeaArchSpec {
    cx: f32,
    cz: f32,
    along_x: bool,
    half_len: f32,
    half_width: f32,
    arch_height: f32,
}

impl SeaArchSpec {
    #[inline]
    fn carves(&self, fx: f32, fy: f32, fz: f32, seed: u64) -> bool {
        let (along, across) = if self.along_x {
            ((fx - self.cx).abs(), (fz - self.cz).abs())
        } else {
            ((fz - self.cz).abs(), (fx - self.cx).abs())
        };
        if along > self.half_len || across > self.half_width + 2.5 {
            return false;
        }
        let dy = fy - (SEA_LEVEL as f32 - 3.5);
        if dy < 0.0 || dy > self.arch_height + 2.5 {
            return false;
        }
        let rough = simplex_3d(fx * 0.11, fy * 0.11, fz * 0.11, seed ^ 0x5EA4_A2C9) * 1.45;
        let nx = across / (self.half_width + rough * 0.6).max(2.5);
        let ny = (dy - 3.0).max(0.0) / (self.arch_height - 3.0 + rough).max(4.0);
        let mouth_flair = 1.0 + (along / self.half_len).powi(2) * 0.18;
        nx * nx + ny * ny < mouth_flair * mouth_flair
    }
}

/// Primary 24-biome monumental 576m (`-256..+320`) procedural world generator.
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

    /// Guaranteed fast (`<1 ms`) spiral search returning world `[wx, wz]` coordinates inside `target`.
    pub fn locate_biome(&self, origin: [i64; 2], target: BiomeId) -> [i64; 2] {
        locate_biome(self.seed.0, origin, target)
    }

    /// Blended surface terrain height at `(wx, wz)` across all 24 biomes.
    #[inline]
    pub fn surface_height(&self, wx: i64, wz: i64) -> i64 {
        evaluate_surface_height(self.seed.0, wx, wz)
    }

    /// Safe surface spawn elevation at `(wx, wz)` (always above sea/magma/pool level).
    pub fn spawn_height(&self, wx: i64, wz: i64) -> i64 {
        let col = evaluate_column(self.seed.0, wx, wz);
        let safe_floor = col.water_level.max(col.cliff_pool_level).max(SEA_LEVEL) + 2;
        col.height.max(safe_floor).min(WORLD_MAX_Y - 12)
    }

    /// Generates a deterministic 64³ chunk for any playable dimension (`Overworld`, `Aetherium`, `Umbra`).
    /// Preserves `generate_chunk(&self, pos)` as `DimensionId::Overworld` for 100% backwards compatibility.
    pub fn generate_chunk_for_dimension(&self, pos: ChunkPos, dim: DimensionId) -> Chunk64 {
        match dim {
            DimensionId::Overworld => self.generate_overworld_chunk(pos),
            DimensionId::Aetherium => aetherium::generate_aetherium_chunk(self.seed.0, pos),
            DimensionId::Umbra => umbra::generate_umbra_chunk(self.seed.0, pos),
        }
    }

    /// Returns a guaranteed safe, open, scenic standing position on solid ground for any dimension.
    pub fn find_dimension_spawn(&self, dim: DimensionId) -> Vec3 {
        find_dimension_spawn(self.seed.0, dim)
    }

    /// Generates macro `16×16` voxelized cloud volumes floating high at `y = 272..282`.
    pub fn generate_clouds(&self, radius_world: i64) -> Vec<CloudVoxel> {
        let step = 16i64;
        let mut clouds = Vec::new();
        let grid_r = radius_world / step;
        for gz in -grid_r..=grid_r {
            for gx in -grid_r..=grid_r {
                let wx = gx * step;
                let wz = gz * step;
                let n = fbm_2d(
                    wx as f32 * 0.0042,
                    wz as f32 * 0.0042,
                    self.seed.0 ^ 0x9999,
                    3,
                );
                if n > 0.14 {
                    let thick = if n > 0.34 { 12.0 } else { 7.0 };
                    let y = if n > 0.34 { 272.0 } else { 280.0 };
                    clouds.push(CloudVoxel {
                        origin: [wx as f32, y, wz as f32],
                        size: [step as f32, thick, step as f32],
                    });
                }
            }
        }
        clouds
    }

    /// Collects deterministic hollow 3D sea arches overlapping a coastal chunk (`CoastalSeaArches` / `ChalkWhiteCliffs`).
    fn collect_sea_arches(&self, base_x: i64, base_z: i64) -> Vec<SeaArchSpec> {
        const CELL: i64 = 42;
        const MARGIN: i64 = 30;
        let min_ax = (base_x - MARGIN).div_euclid(CELL);
        let max_ax = (base_x + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);
        let min_az = (base_z - MARGIN).div_euclid(CELL);
        let max_az = (base_z + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);

        let mut arches = Vec::new();
        for az in min_az..=max_az {
            for ax in min_ax..=max_ax {
                if hash_f32_2(ax, az, self.seed.0 ^ 0x5EA4_A2C4) > 0.85 {
                    continue;
                }
                let jx =
                    (hash_f32_2(ax, az, self.seed.0 ^ 0x5EA4_A2C5) * (CELL - 10) as f32) as i64 + 5;
                let jz =
                    (hash_f32_2(ax, az, self.seed.0 ^ 0x5EA4_A2C6) * (CELL - 10) as f32) as i64 + 5;
                let px = ax * CELL + jx;
                let pz = az * CELL + jz;

                let b = sample_biome(self.seed.0, px, pz);
                if !matches!(b, BiomeId::CoastalSeaArches | BiomeId::ChalkWhiteCliffs) {
                    continue;
                }
                let h_center = evaluate_surface_height(self.seed.0, px, pz);
                if !(SEA_LEVEL + 14..=SEA_LEVEL + 66).contains(&h_center) {
                    continue;
                }

                // Check wider 22-block headland reach so every coastal cliff promontory carves a dramatic hollow sea arch!
                let hx_min = evaluate_surface_height(self.seed.0, px - 22, pz)
                    .min(evaluate_surface_height(self.seed.0, px + 22, pz));
                let hz_min = evaluate_surface_height(self.seed.0, px, pz - 22)
                    .min(evaluate_surface_height(self.seed.0, px, pz + 22));

                if hx_min > SEA_LEVEL + 6 && hz_min > SEA_LEVEL + 6 {
                    continue;
                }
                let along_x = hx_min <= hz_min;
                let half_width = 7.0 + hash_f32_2(ax, az, self.seed.0 ^ 0x5EA4_A2C7) * 3.5;
                let arch_height = (17.0 + hash_f32_2(ax, az, self.seed.0 ^ 0x5EA4_A2C8) * 8.0)
                    .min((h_center - SEA_LEVEL - 4) as f32)
                    .max(12.0);

                arches.push(SeaArchSpec {
                    cx: px as f32,
                    cz: pz as f32,
                    along_x,
                    half_len: 28.0,
                    half_width,
                    arch_height,
                });
            }
        }
        arches
    }

    /// Evaluates a continuous 3D cavern scalar (`< 0.0` = carved void, `>= 0.0` = solid rock)
    /// for surface & upper-crust chunks (`wy >= 0`).
    #[inline]
    fn cave_density_at(&self, wx: i64, wy: i64, wz: i64, style: CaveStyle) -> f32 {
        let fx = wx as f32;
        let fy = wy as f32;
        let fz = wz as f32;

        match style {
            CaveStyle::SeaArches => {
                let arch = if (SEA_LEVEL - 5..=SEA_LEVEL + 20).contains(&wy) {
                    0.34 - simplex_3d(
                        fx * 0.032,
                        (fy - (SEA_LEVEL as f32 + 6.0)) * 0.060,
                        fz * 0.032,
                        self.seed.0 ^ 0x5EA4_0001,
                    )
                } else {
                    1.0
                };
                arch.min(self.standard_cave_scalar(fx, fy, fz))
            }
            CaveStyle::CrystalKarst => {
                let c = simplex_3d(
                    fx * 0.036,
                    fy * 0.052,
                    fz * 0.036,
                    self.seed.0 ^ 0xCA25_0002,
                )
                .abs()
                    - 0.18;
                let r = 0.78
                    - ridged_3d(
                        fx * 0.052,
                        fy * 0.062,
                        fz * 0.052,
                        self.seed.0 ^ 0xCA25_0003,
                        2,
                    );
                c.min(r)
            }
            CaveStyle::AbyssGrotto => {
                let (wf1, wf2, _) = worley_3d(
                    fx * 0.038,
                    fy * 0.048,
                    fz * 0.038,
                    self.seed.0 ^ 0xAB75_0004,
                );
                let s = simplex_3d(
                    fx * 0.030,
                    fy * 0.040,
                    fz * 0.030,
                    self.seed.0 ^ 0xAB75_0005,
                );
                (0.24 - (wf2 - wf1)).max(-0.15 - s)
            }
            CaveStyle::Volcanic => {
                let c1 = simplex_3d(
                    fx * 0.038,
                    fy * 0.058,
                    fz * 0.038,
                    self.seed.0 ^ 0x701C_0006,
                )
                .abs();
                let c2 = simplex_3d(
                    fx * 0.072 + 19.0,
                    fy * 0.082,
                    fz * 0.072 - 27.0,
                    self.seed.0 ^ 0x701C_0007,
                )
                .abs();
                c1 + c2 * 0.55 - 0.27
            }
            CaveStyle::Glacial => {
                simplex_3d(
                    fx * 0.042,
                    fy * 0.060,
                    fz * 0.042,
                    self.seed.0 ^ 0x61AC_0008,
                )
                .abs()
                    - 0.16
            }
            CaveStyle::Standard => self.standard_cave_scalar(fx, fy, fz),
        }
    }

    #[inline]
    fn standard_cave_scalar(&self, fx: f32, fy: f32, fz: f32) -> f32 {
        let c1 = simplex_3d(
            fx * 0.036,
            fy * 0.056,
            fz * 0.036,
            self.seed.0 ^ 0x7777_1001,
        )
        .abs();
        let c2 = simplex_3d(
            fx * 0.074 + 31.0,
            fy * 0.088,
            fz * 0.074 - 17.0,
            self.seed.0 ^ 0x8888_2002,
        )
        .abs();
        c1 + c2 * 0.55 - 0.24
    }

    /// Evaluates continuous multi-layer subterranean cavern density (`< 0.0` = open cavern/tunnel,
    /// `>= 0.0` = solid rock) across `-256..0` (`cy = -4..=-1`), plus a geode proximity scalar:
    /// - `0..-64`: limestone/slate tunnels connecting seamlessly to `cy = 0` + sparkling amethyst geodes!
    /// - `-64..-160`: vast Deep Abyssal Caverns with towering sculpted rock pillars & `-112` lakes!
    /// - `-160..-251`: colossal Deep Mantle Basalt & Magma Chambers with `-224` lava lakes!
    /// - `-256..-252`: solid uncarvable obsidian/basalt bedrock floor!
    #[inline]
    fn underground_density_and_geode(&self, wx: i64, wy: i64, wz: i64) -> (f32, f32) {
        if wy <= BEDROCK_CEILING_Y {
            return (1.0, 1.0);
        }
        let fx = wx as f32;
        let fy = wy as f32;
        let fz = wz as f32;

        // 1. Upper crust caves (`0..-64`): matches `standard_cave_scalar` cleanly across y = 0!
        let upper_tunnel = self.standard_cave_scalar(fx, fy, fz);

        // Amethyst crystal geodes concentrated in `-64..-6`
        let geode_f1 = if (-72..=-4).contains(&wy) {
            let (gf1, _, _) = worley_3d(
                fx * 0.022,
                fy * 0.026,
                fz * 0.022,
                self.seed.0 ^ 0xAE74_6E0D,
            );
            gf1
        } else {
            1.0
        };
        let geode_carve = geode_f1 - 0.23; // < 0 inside hollow crystal pocket!
        let layer1_density = upper_tunnel.min(geode_carve);

        if wy >= -52 {
            return (layer1_density, geode_f1);
        }

        // 2. Vast Deep Abyssal Caverns (`-64..-160`): cathedral-scale chambers + sculpted vertical pillars!
        let abyss_chamber = {
            // Broad undulating cavern horizon centered around y = -108 (`±40m` cathedral vaults!)
            let y_center = -108.0 + simplex_2d(fx * 0.008, fz * 0.008, self.seed.0 ^ 0xAB75_1001) * 18.0;
            let half_h = 28.0 + simplex_2d(fx * 0.011 + 41.0, fz * 0.011 - 23.0, self.seed.0 ^ 0xAB75_1002) * 14.0;
            let y_envelope = ((fy - y_center).abs() / half_h.max(14.0)) - 1.0; // < 0 inside cavern band
            let macro_void = simplex_3d(
                fx * 0.016,
                fy * 0.024,
                fz * 0.016,
                self.seed.0 ^ 0xAB75_1003,
            );
            let chamber_raw = y_envelope.max(macro_void - 0.24);

            // Dramatic load-bearing natural rock pillars connecting cavern floor to vaulted ceiling!
            let px = fx + simplex_3d(fx * 0.04, fy * 0.03, fz * 0.04, self.seed.0 ^ 0xAB75_1004) * 5.0;
            let pz = fz + simplex_3d(fx * 0.04 + 29.0, fy * 0.03, fz * 0.04 - 17.0, self.seed.0 ^ 0xAB75_1005) * 5.0;
            let (pf1, _, _) = worley_2d(px * 0.032, pz * 0.032, self.seed.0 ^ 0xAB75_1006);
            let pillar_solid = 0.22 - pf1; // > 0 inside rock pillar core!

            chamber_raw.max(pillar_solid).min(upper_tunnel * 0.9)
        };

        // 3. Deep Mantle Basalt & Magma Chambers (`-160..-251`): colossal glowing lava cathedrals!
        let mantle_chamber = {
            let y_center = -216.0 + simplex_2d(fx * 0.009, fz * 0.009, self.seed.0 ^ 0x3A63_2001) * 14.0;
            let half_h = 26.0 + simplex_2d(fx * 0.012 - 33.0, fz * 0.012 + 51.0, self.seed.0 ^ 0x3A63_2002) * 11.0;
            let y_envelope = ((fy - y_center).abs() / half_h.max(12.0)) - 1.0;
            let magma_void = simplex_3d(
                fx * 0.018,
                fy * 0.025,
                fz * 0.018,
                self.seed.0 ^ 0x3A63_2003,
            );
            // Basalt tectonic arch ribs & pillars rising out of the `-224` lava sea
            let (bf1, _, _) = worley_2d(fx * 0.028, fz * 0.028, self.seed.0 ^ 0x3A63_2004);
            let basalt_pillar = 0.21 - bf1;
            // Solid floor transition right above bedrock (`-251..-245`)
            let bedrock_ramp = (1.0 - smoothstep(-251.0, -242.0, fy)) * 0.85;
            y_envelope
                .max(magma_void - 0.26)
                .max(basalt_pillar)
                .max(bedrock_ramp - 0.15)
                .min(upper_tunnel * 1.05)
        };

        // Smooth depth blending across stratum transitions (`-52..-72` and `-150..-172`)
        let t_abyss = smoothstep(-52.0, -72.0, fy);
        let t_mantle = smoothstep(-150.0, -172.0, fy);
        let d_upper_abyss = lerp(layer1_density, abyss_chamber, t_abyss);
        let density = lerp(d_upper_abyss, mantle_chamber, t_mantle);

        (density, geode_f1)
    }

    /// Blazing-fast dedicated subterranean chunk generator for `cy = -4..=-1` (`Y = -256..0`).
    /// Skips all surface biome/flora/structure evaluation for optimal underground & surface speed!
    fn generate_underground_chunk(
        &self,
        pos: ChunkPos,
        base_x: i64,
        base_y: i64,
        base_z: i64,
    ) -> Chunk64 {
        let mut chunk = Chunk64::new_empty(pos);

        // Precompute 4×4×4 trilinear density + geode lattice (17×17×17 = 4,913 samples vs 262,144!)
        const STEP: usize = 4;
        const GRID: usize = CHUNK_SIZE / STEP + 1;
        let mut cave_grid = [1.0f32; GRID * GRID * GRID];
        let mut geode_grid = [1.0f32; GRID * GRID * GRID];

        for gy in 0..GRID {
            let wy = base_y + (gy * STEP) as i64;
            for gz in 0..GRID {
                let wz = base_z + (gz * STEP) as i64;
                for gx in 0..GRID {
                    let wx = base_x + (gx * STEP) as i64;
                    let (d, g) = self.underground_density_and_geode(wx, wy, wz);
                    let idx = (gy * GRID + gz) * GRID + gx;
                    cave_grid[idx] = d;
                    geode_grid[idx] = g;
                }
            }
        }

        #[inline]
        fn sample_trilinear(
            grid: &[f32; GRID * GRID * GRID],
            x: usize,
            y: usize,
            z: usize,
        ) -> f32 {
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
                let mut prev_solid = true;

                for y in 0..CHUNK_SIZE {
                    let wy = base_y + y as i64;

                    // Solid uncarvable obsidian/basalt bedrock floor at -256..-252
                    if wy <= BEDROCK_CEILING_Y {
                        let mat = if wy <= WORLD_MIN_Y + 1
                            || hash_f32_3(wx, wy, wz, self.seed.0 ^ 0xBED2_0C40) > 0.38
                        {
                            VoxelId::OBSIDIAN
                        } else {
                            VoxelId::BASALT
                        };
                        chunk.set(x, y, z, mat);
                        prev_solid = true;
                        continue;
                    }

                    let d = sample_trilinear(&cave_grid, x, y, z);
                    let gf1 = sample_trilinear(&geode_grid, x, y, z);

                    // Open subterranean cavern / tunnel / geode interior (`d < 0.0`)
                    if d < 0.0 {
                        // Deep Mantle glowing lava lakes at y <= -224
                        if wy <= MANTLE_LAVA_LEVEL {
                            chunk.set(x, y, z, VoxelId::LAVA_MAGMA);
                            prev_solid = false;
                            continue;
                        }
                        // Deep Abyssal subterranean lakes around y = -112 (strictly within abyssal zone -158..-112)
                        if (-158..=ABYSS_LAKE_LEVEL).contains(&wy) {
                            chunk.set(x, y, z, VoxelId::WATER);
                            prev_solid = false;
                            continue;
                        }

                        // Subterranean floor flora & glowing crystals (only directly atop solid cavern floor!)
                        if prev_solid {
                            let roll = hash_f32_3(wx, wy, wz, self.seed.0 ^ 0xDEEB_F102);
                            if (-64..0).contains(&wy) {
                                // Amethyst geode crystals & subtle cyan cave mushrooms
                                if gf1 < 0.25 && roll > 0.72 {
                                    chunk.set(x, y, z, VoxelId::AMETHYST_CRYSTAL);
                                } else if roll > 0.968 {
                                    chunk.set(x, y, z, VoxelId::GLOW_MUSHROOM_CYAN);
                                }
                            } else if (-160..-64).contains(&wy) {
                                // Bioluminescent Abyssal Grotto floor fungi & crystal clusters!
                                if roll > 0.94 {
                                    let m = if roll > 0.985 {
                                        VoxelId::AMETHYST_CRYSTAL
                                    } else if roll > 0.962 {
                                        VoxelId::GLOW_MUSHROOM_CYAN
                                    } else {
                                        VoxelId::GLOW_MUSHROOM_MAGENTA
                                    };
                                    chunk.set(x, y, z, m);
                                }
                            }
                        }

                        prev_solid = false;
                        continue;
                    }

                    // Solid subterranean rock strata by depth layer
                    let rock = if wy >= -64 {
                        // Layer 1 (0..-64): Limestone, slate & granite with amethyst geode shells!
                        if gf1 < 0.275 {
                            VoxelId::AMETHYST_CRYSTAL
                        } else if gf1 < 0.32 {
                            VoxelId::BASALT
                        } else {
                            let band = (wy + ((wx + wz) >> 4)).rem_euclid(11);
                            match band {
                                0..=2 => VoxelId::LIMESTONE,
                                3..=4 => VoxelId::SLATE,
                                5 => VoxelId::GRANITE,
                                _ => VoxelId::STONE,
                            }
                        }
                    } else if wy >= -160 {
                        // Layer 2 (-64..-160): Deep Abyssal slate, moss-slate & basalt strata!
                        let band = (wy + ((wx - wz) >> 4)).rem_euclid(10);
                        match band {
                            0..=4 => VoxelId::SLATE,
                            5..=6 => VoxelId::BASALT,
                            7 if d < 0.08 => VoxelId::MOSS_STONE,
                            _ => VoxelId::STONE,
                        }
                    } else {
                        // Layer 3 (-160..-251): Deep Mantle columnar basalt, obsidian & glowing magma veins!
                        let vein = hash_f32_3(wx, wy, wz, self.seed.0 ^ 0x3A63_7E14);
                        if wy < -204 && d < 0.06 && vein > 0.965 {
                            VoxelId::LAVA_MAGMA
                        } else if wy < -210 && ((wx ^ wz) & 7 == 0 || vein > 0.72) {
                            VoxelId::OBSIDIAN
                        } else if (wy & 3) == 0 && vein < 0.22 {
                            VoxelId::SLATE
                        } else {
                            VoxelId::BASALT
                        }
                    };

                    chunk.set(x, y, z, rock);
                    prev_solid = true;
                }
            }
        }

        // Stamp giant glowing cyan/purple bioluminescent mushrooms inside the Deep Abyssal Caverns (-158..-64)!
        if base_y < -60 && base_y + CHUNK_SIZE as i64 > -160 {
            self.stamp_abyssal_cavern_mushrooms(&mut chunk, base_x, base_y, base_z);
        }

        chunk
    }

    /// Stamps giant glowing royal-purple & cyan bioluminescent mushrooms onto dry cavern floors
    /// inside the `-64..-160` Deep Abyssal Caverns (`cy = -2 / -3`).
    fn stamp_abyssal_cavern_mushrooms(
        &self,
        chunk: &mut Chunk64,
        base_x: i64,
        base_y: i64,
        base_z: i64,
    ) {
        const CELL: i64 = 18;
        const MARGIN: i64 = 7;
        let min_cx = (base_x - MARGIN).div_euclid(CELL);
        let max_cx = (base_x + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);
        let min_cz = (base_z - MARGIN).div_euclid(CELL);
        let max_cz = (base_z + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                if hash_f32_2(cx, cz, self.seed.0 ^ 0xAB75_3054) > 0.62 {
                    continue;
                }
                let tx = cx * CELL
                    + (hash_f32_2(cx, cz, self.seed.0 ^ 0xAB75_3055) * (CELL - 4) as f32) as i64
                    + 2;
                let tz = cz * CELL
                    + (hash_f32_2(cx, cz, self.seed.0 ^ 0xAB75_3056) * (CELL - 4) as f32) as i64
                    + 2;

                // Scan upward from ABYSS_LAKE_LEVEL + 1 (-111) to -76 for a dry solid floor with >= 14m open ceiling!
                let mut floor_y: Option<i64> = None;
                let mut prev_solid = self.underground_density_and_geode(tx, ABYSS_LAKE_LEVEL, tz).0 >= 0.0;
                for wy in (ABYSS_LAKE_LEVEL + 1)..=-78 {
                    let is_solid = self.underground_density_and_geode(tx, wy, tz).0 >= 0.0;
                    if prev_solid && !is_solid {
                        // Verify open vaulted headroom above
                        if self.underground_density_and_geode(tx, wy + 8, tz).0 < 0.0
                            && self.underground_density_and_geode(tx, wy + 13, tz).0 < 0.0
                        {
                            floor_y = Some(wy - 1);
                            break;
                        }
                    }
                    prev_solid = is_solid;
                }

                let Some(ty) = floor_y else {
                    continue;
                };

                let stem_h = 7 + (hash_f32_2(cx, cz, self.seed.0 ^ 0xAB75_3057) * 7.0) as i64;
                if ty + stem_h + 5 < base_y || ty > base_y + CHUNK_SIZE as i64 {
                    continue;
                }

                let cap_r = 4 + (hash_f32_2(cx, cz, self.seed.0 ^ 0xAB75_3058) * 2.5) as i64;
                let is_cyan_top = hash_f32_2(cx, cz, self.seed.0 ^ 0xAB75_3059) > 0.65;

                // Curved pale stem
                let lean_x = if (cx & 1) == 0 { 1 } else { -1 };
                let mut cur_x = tx;
                for dy in 1..=stem_h {
                    if dy == stem_h / 2 {
                        cur_x += lean_x;
                    }
                    let wy = ty + dy;
                    let lx = cur_x - base_x;
                    let ly = wy - base_y;
                    let lz = tz - base_z;
                    if (0..CHUNK_SIZE as i64).contains(&lx)
                        && (0..CHUNK_SIZE as i64).contains(&ly)
                        && (0..CHUNK_SIZE as i64).contains(&lz)
                    {
                        chunk.set(lx as usize, ly as usize, lz as usize, VoxelId::MUSHROOM_STEM);
                    }
                }

                // Glowing domed purple/cyan cap casting luminous 2-bounce RTGI across the abyssal vault!
                let cap_base = ty + stem_h;
                for dy in 0..=3i64 {
                    let wy = cap_base + dy;
                    if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
                        continue;
                    }
                    let r = (cap_r as f32 * (1.0 - dy as f32 * 0.24)).max(1.2);
                    let ir = r.ceil() as i64;
                    for dz in -ir..=ir {
                        let wz = tz + dz;
                        let lz = wz - base_z;
                        if !(0..CHUNK_SIZE as i64).contains(&lz) {
                            continue;
                        }
                        for dx in -ir..=ir {
                            let wx = cur_x + dx;
                            let lx = wx - base_x;
                            if !(0..CHUNK_SIZE as i64).contains(&lx) {
                                continue;
                            }
                            let d = ((dx * dx + dz * dz) as f32).sqrt();
                            if d <= r + 0.2 {
                                let mat = if (dy == 0 && d >= r - 1.1) || is_cyan_top {
                                    VoxelId::GLOW_MUSHROOM_CYAN
                                } else {
                                    VoxelId::GLOW_MUSHROOM_MAGENTA
                                };
                                chunk.set(lx as usize, (wy - base_y) as usize, lz as usize, mat);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Evaluates dramatic natural stone sky-bridges spanning between towering `ShatteredSkyPillars`.
    #[inline]
    fn is_sky_pillar_bridge(&self, wx: i64, wy: i64, wz: i64, col: &ColumnSample) -> bool {
        if col.biome != BiomeId::ShatteredSkyPillars {
            return false;
        }
        if !(104..=142).contains(&wy) {
            return false;
        }
        let n = simplex_3d(
            wx as f32 * 0.042,
            wy as f32 * 0.10,
            wz as f32 * 0.042,
            self.seed.0 ^ 0x567B_21D6,
        );
        n > 0.62
    }

    /// Selects the stratified terrain material for solid voxel `(wx, wy, wz)` (`wy >= 0`).
    /// Strictly returns SOLID opaque terrain blocks at `wy == h` (3D cross-flora sits cleanly at `h + 1`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn select_terrain_voxel(
        &self,
        wx: i64,
        wy: i64,
        wz: i64,
        col: &ColumnSample,
        palette: &BiomePalette,
        slope: i64,
        surface_roll: f32,
    ) -> VoxelId {
        let steep = slope >= 2;
        let h = col.height;
        let depth = h - wy;

        // 1. Sweeping Contour-Terraced Crimson Badlands (`StratifiedRedCanyon` — Image 8!)
        if col.biome == BiomeId::StratifiedRedCanyon {
            let warp = (simplex_2d(
                wx as f32 * 0.007,
                wz as f32 * 0.007,
                self.seed.0 ^ 0xBAD1_572A,
            ) * 3.5) as i64;
            let strata_idx = ((wy + warp) / 3).rem_euclid(8);
            if depth == 0 && !steep {
                return match strata_idx {
                    0 | 1 | 3 | 5 | 6 => VoxelId::TERRACOTTA_RED,
                    2 => VoxelId::RED_SAND,
                    4 => VoxelId::RED_SANDSTONE,
                    _ => VoxelId::TERRACOTTA_ORANGE,
                };
            }
            return match strata_idx {
                0 | 1 | 4 | 6 => VoxelId::TERRACOTTA_RED,
                2 | 5 => VoxelId::RED_SANDSTONE,
                3 => VoxelId::TERRACOTTA_BROWN,
                _ => VoxelId::TERRACOTTA_ORANGE,
            };
        }

        // 2. Stratified Mountain Karst Pillars (`ShatteredSkyPillars` & `CrystalKarstHighlands` — Image 5!)
        if matches!(
            col.biome,
            BiomeId::ShatteredSkyPillars | BiomeId::CrystalKarstHighlands
        ) {
            if col.cliff_pool_level > h && depth <= 2 {
                return if depth == 0 && surface_roll > 0.45 {
                    VoxelId::WHITE_SAND
                } else {
                    VoxelId::LIMESTONE
                };
            }
            if steep || depth >= 2 {
                let warp = (simplex_2d(
                    wx as f32 * 0.012,
                    wz as f32 * 0.012,
                    self.seed.0 ^ 0x4A25_572A,
                ) * 4.5) as i64;
                let band = (wy + warp).rem_euclid(22);
                return match band {
                    0..=3 => VoxelId::SLATE,
                    4..=5 => VoxelId::BASALT,
                    6..=9 => VoxelId::LIMESTONE,
                    10..=12 => VoxelId::SANDSTONE,
                    13..=14 => VoxelId::TERRACOTTA_OCHRE,
                    15..=17 => VoxelId::STONE,
                    18..=19 => VoxelId::CHALK,
                    _ => VoxelId::SLATE,
                };
            }
            if depth == 0 {
                return if surface_roll > 0.72 {
                    VoxelId::MOSS_STONE
                } else if surface_roll > 0.56 {
                    VoxelId::LIMESTONE
                } else {
                    VoxelId::GRASS_TAIGA
                };
            }
        }

        // 3. Stratified Coastal Cliffs & Cylindrical Offshore Sea Stacks (`CoastalSeaArches` / `ChalkWhiteCliffs` — Image 4!)
        if matches!(col.biome, BiomeId::CoastalSeaArches | BiomeId::ChalkWhiteCliffs)
            && h >= col.water_level
            && (steep || col.sea_stack_factor > 0.35 || depth >= 2)
        {
            let warp = (simplex_2d(
                wx as f32 * 0.016,
                wz as f32 * 0.016,
                self.seed.0 ^ 0x5EA4_572A,
            ) * 3.5) as i64;
            let sy = wy + warp;
            if depth == 0 && col.sea_stack_factor > 0.5 && h < SEA_LEVEL + 18 {
                return if surface_roll > 0.3 {
                    VoxelId::CHALK
                } else {
                    VoxelId::LIMESTONE
                };
            }
            let band = (sy - SEA_LEVEL).rem_euclid(24);
            return match band {
                0..=3 | 14..=17 => VoxelId::SLATE,
                4 | 18 => VoxelId::BASALT,
                5..=7 => VoxelId::SANDSTONE,
                8..=13 | 19..=23 => {
                    if (sy & 3) == 0 {
                        VoxelId::LIMESTONE
                    } else {
                        VoxelId::CHALK
                    }
                }
                _ => VoxelId::CHALK,
            };
        }

        // 4. Crater Lake Amphitheater Chalk Promontory & White Beaches (`BioluminescentMushroomForest` — Image 7!)
        if col.biome == BiomeId::BioluminescentMushroomForest {
            if col.crater_cliff_factor > 0.28 && (steep || depth >= 1) {
                return if (wy % 9 == 0) || surface_roll > 0.85 {
                    VoxelId::LIMESTONE
                } else {
                    VoxelId::CHALK
                };
            }
            if h >= col.water_level && h <= col.water_level + 3 && !steep {
                return if depth <= 3 {
                    VoxelId::WHITE_SAND
                } else {
                    VoxelId::LIMESTONE
                };
            }
        }

        // 4b. Forested Amphitheater Crater Lake stepped white-sand shelves, turquoise white-sand shallows & rocky islet rims (Ref Photo 2!)
        if col.lake_shore_factor > 0.22 {
            if h < col.water_level {
                return if depth <= 2 {
                    if h >= col.water_level - 4 {
                        VoxelId::WHITE_SAND
                    } else if h >= col.water_level - 8 {
                        if surface_roll > 0.35 {
                            VoxelId::SAND
                        } else {
                            VoxelId::WHITE_SAND
                        }
                    } else if surface_roll > 0.45 {
                        VoxelId::SLATE
                    } else {
                        VoxelId::SAND
                    }
                } else {
                    palette.deep_stone
                };
            }
            if steep && h >= col.water_level {
                return if surface_roll > 0.45 {
                    VoxelId::MOSS_STONE
                } else {
                    VoxelId::SLATE
                };
            }
            if h <= col.water_level + 3 {
                return if depth <= 3 {
                    if h <= col.water_level + 1 || surface_roll > 0.28 {
                        VoxelId::WHITE_SAND
                    } else {
                        VoxelId::SAND
                    }
                } else {
                    palette.deep_stone
                };
            }
        }

        // 5. Desert oasis emerald ring inside `GoldenSandDunes`
        if col.biome == BiomeId::GoldenSandDunes
            && col.oasis_factor > 0.45
            && (SEA_LEVEL..=SEA_LEVEL + 5).contains(&h)
        {
            return if depth == 0 {
                VoxelId::GRASS_LUSH
            } else if depth < 3 {
                VoxelId::DIRT
            } else {
                VoxelId::SANDSTONE
            };
        }

        // 6. Mossy forest creek bed & weathered stone banks (Image 6!)
        if col.river_factor > 0.24 && h <= col.water_level + 2 {
            if h < col.water_level {
                return if depth <= 1 {
                    if surface_roll > 0.52 {
                        VoxelId::MOSS_STONE
                    } else if surface_roll > 0.24 {
                        VoxelId::STONE
                    } else {
                        VoxelId::SLATE
                    }
                } else {
                    palette.deep_stone
                };
            } else if depth <= 1 && (steep || col.river_factor > 0.38) {
                return if surface_roll > 0.35 {
                    VoxelId::MOSS_STONE
                } else {
                    VoxelId::STONE
                };
            }
        }

        // 7. Underwater bed & natural shorelines
        if h < col.water_level {
            if depth <= 2 {
                return palette.underwater_bed;
            }
            return palette.deep_stone;
        }
        if h <= col.water_level + 1
            && !matches!(
                col.biome,
                BiomeId::SunkenCypressSwamp
                    | BiomeId::VolcanicBasaltCaldera
                    | BiomeId::ObsidianAshWastes
                    | BiomeId::BioluminescentAbyssGrotto
                    | BiomeId::BirchWhisperForest
            )
        {
            return if depth <= 3 {
                palette.shore
            } else {
                palette.deep_stone
            };
        }

        // 7b. Snow-capped Alpine Snow Peaks: blanket ridges, slopes & cliff ledges in crisp
        // SNOW / SNOW_CAP over cool alpine SLATE / LIMESTONE / GLACIER_ICE (no warm brown granite!).
        if col.biome == BiomeId::AlpineSnowPeaks {
            if depth == 0 {
                if wy >= 110 || (wy >= 86 && slope <= 4) {
                    return if wy >= 116 || surface_roll > 0.35 {
                        VoxelId::SNOW
                    } else {
                        VoxelId::SNOW_CAP
                    };
                }
                if wy >= 76 && slope <= 2 {
                    return VoxelId::SNOW_CAP;
                }
                return if slope <= 2 {
                    VoxelId::GRASS_TAIGA
                } else {
                    VoxelId::SLATE
                };
            }
            if depth <= 2 && wy >= 118 && slope <= 4 {
                return VoxelId::SNOW;
            }
            if depth == 1 && wy >= 92 && slope <= 3 {
                return VoxelId::SNOW_CAP;
            }
            let band = (wy + ((wx - wz) >> 4)).rem_euclid(11);
            return if wy >= 146 && band == 0 && surface_roll > 0.50 {
                VoxelId::GLACIER_ICE
            } else if (3..=5).contains(&band) {
                VoxelId::LIMESTONE
            } else {
                VoxelId::SLATE
            };
        }

        // 8. Steep exposed cliff faces
        if steep {
            return if (wy / 5) & 1 == 0 {
                palette.cliff_primary
            } else {
                palette.cliff_secondary
            };
        }

        // 9. Solid opaque surface cap (`wy == h`) — cross-flora sits cleanly on top at `h + 1`!
        if depth == 0 {
            return match col.biome {
                BiomeId::BirchWhisperForest => {
                    // Photos 1, 3, 4: Dappled golden fallen-leaf floor (`GRASS_AUTUMN`, `PODZOL`)
                    // blended organically with rich mossy emerald fern-meadow grass (`GRASS_LUSH`)!
                    let leaf_macro =
                        fbm_2d(wx as f32 * 0.026, wz as f32 * 0.026, self.seed.0 ^ 0xA070_F100, 2)
                            * 0.5
                            + 0.5;
                    let leaf_dapple =
                        simplex_2d(wx as f32 * 0.11, wz as f32 * 0.11, self.seed.0 ^ 0xA070_F101)
                            * 0.5
                            + 0.5;
                    let gold_mix = leaf_macro * 0.68 + leaf_dapple * 0.32;
                    if gold_mix > 0.56 {
                        if surface_roll > 0.80 {
                            VoxelId::PODZOL
                        } else {
                            VoxelId::GRASS_AUTUMN
                        }
                    } else if gold_mix > 0.48 && surface_roll > 0.58 {
                        VoxelId::PODZOL
                    } else if surface_roll > 0.88 {
                        VoxelId::GRASS_TAIGA
                    } else {
                        VoxelId::GRASS_LUSH
                    }
                }
                BiomeId::GoldenAutumnWoodland => {
                    let leaf_macro =
                        fbm_2d(wx as f32 * 0.028, wz as f32 * 0.028, self.seed.0 ^ 0xA070_F200, 2)
                            * 0.5
                            + 0.5;
                    if leaf_macro < 0.28 && surface_roll > 0.38 {
                        VoxelId::GRASS_LUSH
                    } else if surface_roll > 0.74 {
                        VoxelId::PODZOL
                    } else {
                        VoxelId::GRASS_AUTUMN
                    }
                }
                BiomeId::AlpineSnowPeaks => {
                    if wy >= 138 {
                        VoxelId::SNOW
                    } else if wy >= 106 {
                        VoxelId::SNOW_CAP
                    } else {
                        VoxelId::GRASS_TAIGA
                    }
                }
                BiomeId::MistyPineTaiga => {
                    if wy >= 116 {
                        VoxelId::SNOW_CAP
                    } else if surface_roll > 0.70 {
                        VoxelId::PODZOL
                    } else {
                        VoxelId::GRASS_TAIGA
                    }
                }
                BiomeId::LavenderHighlandMeadows => {
                    if surface_roll > 0.78 {
                        VoxelId::GRASS_LUSH
                    } else {
                        VoxelId::GRASS_LAVENDER
                    }
                }
                BiomeId::ObsidianAshWastes => {
                    if col.voronoi_edge < 0.10 || surface_roll > 0.78 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::ASH
                    }
                }
                BiomeId::VolcanicBasaltCaldera => {
                    if col.voronoi_edge < 0.07 {
                        VoxelId::OBSIDIAN
                    } else if wy > 102 && surface_roll > 0.62 {
                        VoxelId::ASH
                    } else {
                        VoxelId::BASALT
                    }
                }
                BiomeId::FrozenIceSpires => {
                    if surface_roll > 0.76 {
                        VoxelId::PACKED_ICE
                    } else {
                        VoxelId::SNOW
                    }
                }
                _ => {
                    if surface_roll > 0.80 {
                        palette.surface_alt
                    } else {
                        palette.surface
                    }
                }
            };
        }

        // 10. Subsurface strata (`1 <= depth <= 3`)
        if depth <= 3 {
            return palette.subsurface;
        }

        // 11. Deep stratified bedrock
        if (wy + (wx >> 3)) % 7 == 0 {
            palette.cliff_primary
        } else {
            palette.deep_stone
        }
    }

    fn generate_overworld_chunk(&self, pos: ChunkPos) -> Chunk64 {
        let base_x = pos.0.x as i64 * CHUNK_SIZE as i64;
        let base_y = pos.0.y as i64 * CHUNK_SIZE as i64;
        let base_z = pos.0.z as i64 * CHUNK_SIZE as i64;

        // Fast-path 1: solid mantle bedrock below WORLD_MIN_Y (-256)
        if base_y + CHUNK_SIZE as i64 <= WORLD_MIN_Y {
            let mut chunk = Chunk64::new_empty(pos);
            for by in 0..BRICKS_PER_AXIS {
                for bz in 0..BRICKS_PER_AXIS {
                    for bx in 0..BRICKS_PER_AXIS {
                        chunk.fill_brick(bx, by, bz, VoxelId::OBSIDIAN);
                    }
                }
            }
            return chunk;
        }

        // Fast-path 2: open sky above WORLD_MAX_Y (+320)
        if base_y >= WORLD_MAX_Y {
            return Chunk64::new_empty(pos);
        }

        // Fast-path 3: dedicated blazing-fast multi-layer subterranean underworld (`cy = -4..=-1`, `Y = -256..0`)
        if base_y < 0 {
            return self.generate_underground_chunk(pos, base_x, base_y, base_z);
        }

        let mut chunk = Chunk64::new_empty(pos);

        // Fast-path 4: ultra-fast `<0.05 ms` empty-sky chunk culling for `cy = 2, 3, 4` (`128..320`)!
        if base_y >= 128
            && !structures::chunk_has_structure_reaching_y(self.seed.0, base_x, base_z, base_y)
        {
            let mut max_biome_cap = 0i64;
            let mut max_coarse_reach = 0i64;
            let mut has_extreme_relief = false;

            for gz in 0..5 {
                let wz = base_z - 16 + gz * 24;
                for gx in 0..5 {
                    let wx = base_x - 16 + gx * 24;
                    let col = evaluate_column(self.seed.0, wx, wz);
                    let cap = max_possible_biome_y(col.biome)
                        .max(max_possible_biome_y(col.secondary_biome));
                    if cap > max_biome_cap {
                        max_biome_cap = cap;
                    }
                    if matches!(
                        col.biome,
                        BiomeId::ShatteredSkyPillars
                            | BiomeId::CrystalKarstHighlands
                            | BiomeId::AlpineSnowPeaks
                    ) {
                        has_extreme_relief = true;
                    }
                    let flora_h = flora::max_flora_height_for_biome(col.biome)
                        .max(flora::max_flora_height_for_biome(col.secondary_biome));
                    let reach = col.height.max(col.cliff_pool_level) + flora_h + 28;
                    if reach > max_coarse_reach {
                        max_coarse_reach = reach;
                    }
                }
            }

            if max_biome_cap < base_y || (!has_extreme_relief && max_coarse_reach < base_y) {
                return chunk;
            }
        }

        // 1. Precompute 64×64 surface column table once per surface chunk (`cy = 0..=4`).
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
            river_factor: 0.0,
            cliff_pool_level: 0,
            waterfall_top: 0,
            sea_stack_factor: 0.0,
            crater_cliff_factor: 0.0,
            lake_shore_factor: 0.0,
            climate: Climate5D {
                temperature: 0.0,
                moisture: 0.0,
                continentalness: 0.0,
                erosion: 0.0,
                weirdness: 0.0,
            },
        }; CHUNK_SIZE * CHUNK_SIZE];

        let mut max_terrain_y = i64::MIN;
        let mut max_flora_reach_y = i64::MIN;
        let mut has_sky_pillars = false;
        let mut has_coastal_arches = false;

        for z in 0..CHUNK_SIZE {
            let wz = base_z + z as i64;
            for lx in (0..CHUNK_SIZE).step_by(8) {
                let batch = biomes::evaluate_columns_x8(self.seed.0, base_x + lx as i64, wz);
                for (lane, col) in batch.into_iter().enumerate() {
                    let top = col
                        .height
                        .max(col.water_level)
                        .max(col.cliff_pool_level)
                        .max(col.waterfall_top);
                    if top > max_terrain_y {
                        max_terrain_y = top;
                    }
                    let f_reach = col.height + flora::max_flora_height_for_biome(col.biome) + 12;
                    if f_reach > max_flora_reach_y {
                        max_flora_reach_y = f_reach;
                    }
                    if col.biome == BiomeId::ShatteredSkyPillars {
                        has_sky_pillars = true;
                    }
                    if matches!(col.biome, BiomeId::CoastalSeaArches | BiomeId::ChalkWhiteCliffs) {
                        has_coastal_arches = true;
                    }
                    columns[z * CHUNK_SIZE + lx + lane] = col;
                }
            }
        }

        let effective_max_y = if has_sky_pillars {
            max_terrain_y.max(142)
        } else {
            max_terrain_y
        };

        // 2. Fill terrain, water/magma, elevated karst pools, waterfalls, hollow sea arches & 3D caves.
        if base_y <= effective_max_y {
            let sea_arches = if has_coastal_arches
                && base_y <= SEA_LEVEL + 32
                && base_y + CHUNK_SIZE as i64 >= SEA_LEVEL - 8
            {
                self.collect_sea_arches(base_x, base_z)
            } else {
                Vec::new()
            };

            const STEP: usize = 4;
            const GRID: usize = CHUNK_SIZE / STEP + 1;
            let max_gy =
                ((((effective_max_y - base_y).max(0) as usize) + STEP) / STEP).min(GRID - 1);
            let mut cave_grid = [1.0f32; GRID * GRID * GRID];

            for gz in 0..GRID {
                let lz = (gz * STEP).min(CHUNK_SIZE - 1);
                let wz = base_z + (gz * STEP) as i64;
                for gx in 0..GRID {
                    let lx = (gx * STEP).min(CHUNK_SIZE - 1);
                    let wx = base_x + (gx * STEP) as i64;
                    let col = columns[lz * CHUNK_SIZE + lx];
                    let style = palette_for_biome(col.biome).cave_style;
                    let col_max_gy =
                        ((((col.height - base_y).max(0) as usize) + STEP) / STEP).min(max_gy);
                    for gy in 0..=col_max_gy {
                        let wy = base_y + (gy * STEP) as i64;
                        cave_grid[(gy * GRID + gz) * GRID + gx] =
                            self.cave_density_at(wx, wy, wz, style);
                    }
                }
            }

            #[inline]
            fn sample_cave_trilinear(
                grid: &[f32; GRID * GRID * GRID],
                x: usize,
                y: usize,
                z: usize,
            ) -> f32 {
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

            // Compute mathematically enclosed cliff-top pool water surface per column via iterative
            // 4-neighbor rim relaxation (`pool_y[c] <= min(neighbor.height.max(neighbor.pool_y))`),
            // guaranteeing ZERO floating vertical water walls anywhere (even at biome/chunk borders)!
            let mut pool_water_y = [0i64; CHUNK_SIZE * CHUNK_SIZE];
            let mut any_cliff_pool = false;
            for i in 0..(CHUNK_SIZE * CHUNK_SIZE) {
                let c = columns[i];
                if c.cliff_pool_level > c.height && (c.cliff_pool_level - c.height) <= 6 {
                    pool_water_y[i] = c.cliff_pool_level;
                    any_cliff_pool = true;
                }
            }
            if any_cliff_pool {
                for _iter in 0..48 {
                    let mut changed = false;
                    for z in 0..CHUNK_SIZE {
                        let wz = base_z + z as i64;
                        for x in 0..CHUNK_SIZE {
                            let idx = z * CHUNK_SIZE + x;
                            let cur = pool_water_y[idx];
                            if cur == 0 {
                                continue;
                            }
                            let wx = base_x + x as i64;
                            let h = columns[idx].height;
                            let wall_xp = if x + 1 < CHUNK_SIZE {
                                columns[idx + 1].height.max(pool_water_y[idx + 1])
                            } else {
                                let nc = evaluate_column(self.seed.0, wx + 1, wz);
                                nc.height.max(nc.cliff_pool_level)
                            };
                            let wall_xm = if x > 0 {
                                columns[idx - 1].height.max(pool_water_y[idx - 1])
                            } else {
                                let nc = evaluate_column(self.seed.0, wx - 1, wz);
                                nc.height.max(nc.cliff_pool_level)
                            };
                            let wall_zp = if z + 1 < CHUNK_SIZE {
                                columns[idx + CHUNK_SIZE].height.max(pool_water_y[idx + CHUNK_SIZE])
                            } else {
                                let nc = evaluate_column(self.seed.0, wx, wz + 1);
                                nc.height.max(nc.cliff_pool_level)
                            };
                            let wall_zm = if z > 0 {
                                columns[idx - CHUNK_SIZE].height.max(pool_water_y[idx - CHUNK_SIZE])
                            } else {
                                let nc = evaluate_column(self.seed.0, wx, wz - 1);
                                nc.height.max(nc.cliff_pool_level)
                            };
                            let max_supported = wall_xp.min(wall_xm).min(wall_zp).min(wall_zm);
                            let next = if max_supported > h {
                                cur.min(max_supported)
                            } else {
                                0
                            };
                            if next != cur {
                                pool_water_y[idx] = next;
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }

            for z in 0..CHUNK_SIZE {
                let wz = base_z + z as i64;
                for x in 0..CHUNK_SIZE {
                    let wx = base_x + x as i64;
                    let col = columns[z * CHUNK_SIZE + x];
                    let h = col.height;
                    let palette = palette_for_biome(col.biome);

                    let col_xp = if x + 1 < CHUNK_SIZE {
                        columns[z * CHUNK_SIZE + x + 1]
                    } else {
                        evaluate_column(self.seed.0, wx + 1, wz)
                    };
                    let col_zp = if z + 1 < CHUNK_SIZE {
                        columns[(z + 1) * CHUNK_SIZE + x]
                    } else {
                        evaluate_column(self.seed.0, wx, wz + 1)
                    };
                    let col_xm = if x > 0 {
                        columns[z * CHUNK_SIZE + x - 1]
                    } else {
                        evaluate_column(self.seed.0, wx - 1, wz)
                    };
                    let col_zm = if z > 0 {
                        columns[(z - 1) * CHUNK_SIZE + x]
                    } else {
                        evaluate_column(self.seed.0, wx, wz - 1)
                    };
                    let h_xp = col_xp.height;
                    let h_zp = col_zp.height;
                    let h_xm = col_xm.height;
                    let h_zm = col_zm.height;
                    let min_neighbor_h = h.min(h_xp).min(h_zp).min(h_xm).min(h_zm);
                    let max_neighbor_h = h_xp.max(h_zp).max(h_xm).max(h_zm);
                    let safe_cliff_pool_level = pool_water_y[z * CHUNK_SIZE + x];
                    // Waterfalls strictly cling directly against a solid cliff rock face (`wy <= max_neighbor_h` & `wy >= 72`)!
                    let safe_waterfall_top = if col.waterfall_top > h + 4 && max_neighbor_h > h + 2 {
                        col.waterfall_top.min(max_neighbor_h)
                    } else {
                        0
                    };
                    let slope = (h - h_xp).abs().max((h - h_zp).abs());
                    let surface_roll = hash_f32_2(wx, wz, self.seed.0 ^ 0xF00D);

                    let col_max_y = {
                        let base_top = h
                            .max(col.water_level)
                            .max(safe_cliff_pool_level)
                            .max(safe_waterfall_top);
                        if col.biome == BiomeId::ShatteredSkyPillars {
                            base_top.max(142)
                        } else {
                            base_top
                        }
                    };

                    let y_end = ((col_max_y - base_y + 1).clamp(0, CHUNK_SIZE as i64)) as usize;
                    let mut prev_solid = true;

                    for y in 0..y_end {
                        let wy = base_y + y as i64;

                        if wy > h {
                            if (safe_cliff_pool_level > h && wy <= safe_cliff_pool_level)
                                || (safe_waterfall_top > h && wy <= safe_waterfall_top && wy >= 72)
                            {
                                chunk.set(x, y, z, VoxelId::WATER);
                            } else if wy <= col.water_level {
                                let fluid = if col.biome == BiomeId::ObsidianAshWastes
                                    && col.voronoi_edge < 0.062
                                {
                                    VoxelId::LAVA_MAGMA
                                } else if col.biome == BiomeId::FrozenIceSpires && wy == SEA_LEVEL {
                                    VoxelId::PACKED_ICE
                                } else {
                                    palette.water
                                };
                                chunk.set(x, y, z, fluid);
                            } else if self.is_sky_pillar_bridge(wx, wy, wz, &col) {
                                let mat = if wy >= 134 {
                                    VoxelId::MOSS_STONE
                                } else {
                                    VoxelId::SLATE
                                };
                                chunk.set(x, y, z, mat);
                            }
                            prev_solid = false;
                            continue;
                        }

                        let depth = h - wy;

                        // Dedicated hollow 3D coastal sea arches carved cleanly right above SEA_LEVEL (Image 4!)
                        if !sea_arches.is_empty()
                            && palette.cave_style == CaveStyle::SeaArches
                            && col.sea_stack_factor < 0.25
                            && depth >= 3
                            && (SEA_LEVEL - 4..=SEA_LEVEL + 26).contains(&wy)
                        {
                            let fx = wx as f32;
                            let fy = wy as f32;
                            let fz = wz as f32;
                            if sea_arches.iter().any(|a| a.carves(fx, fy, fz, self.seed.0)) {
                                if wy <= SEA_LEVEL {
                                    chunk.set(x, y, z, VoxelId::WATER);
                                }
                                prev_solid = false;
                                continue;
                            }
                        }

                        // 3D Caves descending seamlessly through y = 0 into the `-256..0` underworld!
                        let cave_eligible = col.cliff_pool_level == 0
                            && !(col.biome == BiomeId::ShatteredSkyPillars && wy > 68)
                            && match palette.cave_style {
                                CaveStyle::SeaArches => {
                                    (depth >= 4
                                        && h >= SEA_LEVEL + 14
                                        && (SEA_LEVEL - 3..=SEA_LEVEL + 18).contains(&wy))
                                        || (depth >= 7 && h >= SEA_LEVEL - 1 && wy < SEA_LEVEL + 10)
                                }
                                CaveStyle::CrystalKarst => wy <= 68 && depth >= 4,
                                CaveStyle::AbyssGrotto => {
                                    wy <= 72 && (depth >= 3 || col.voronoi_f1 < 0.22)
                                }
                                CaveStyle::Volcanic => wy <= 54 && depth >= 4,
                                CaveStyle::Glacial => depth >= 5,
                                CaveStyle::Standard => {
                                    if h < SEA_LEVEL - 1 && depth < 6 {
                                        false
                                    } else {
                                        depth >= 6 || (depth >= 2 && h > SEA_LEVEL + 24 && wy < 76)
                                    }
                                }
                            };

                        if cave_eligible && sample_cave_trilinear(&cave_grid, x, y, z) < 0.0 {
                            if palette.cave_style == CaveStyle::SeaArches && wy <= SEA_LEVEL {
                                chunk.set(x, y, z, VoxelId::WATER);
                                prev_solid = false;
                                continue;
                            }
                            if palette.cave_style == CaveStyle::Volcanic && wy <= 16 {
                                chunk.set(x, y, z, VoxelId::LAVA_MAGMA);
                                prev_solid = false;
                                continue;
                            }
                            if palette.cave_style == CaveStyle::AbyssGrotto && wy <= 16 {
                                chunk.set(x, y, z, VoxelId::WATER);
                                prev_solid = false;
                                continue;
                            }

                            let min_glow_depth = match palette.cave_style {
                                CaveStyle::CrystalKarst | CaveStyle::AbyssGrotto => 8,
                                CaveStyle::Standard
                                | CaveStyle::Volcanic
                                | CaveStyle::Glacial
                                | CaveStyle::SeaArches => 10,
                            };
                            let truly_underground = depth >= min_glow_depth
                                && (min_neighbor_h - wy) >= min_glow_depth;
                            let allow_glow = truly_underground
                                && !(palette.cave_style == CaveStyle::SeaArches
                                    && wy >= SEA_LEVEL - 3);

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
                                    _ if glow_roll > 0.965 => {
                                        let m = if wy < 22 && glow_roll > 0.985 {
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

                        let voxel = self.select_terrain_voxel(
                            wx,
                            wy,
                            wz,
                            &col,
                            &palette,
                            slope,
                            surface_roll,
                        );
                        chunk.set(x, y, z, voxel);
                        prev_solid = true;
                    }
                }
            }
        }

        // 3. Cross-chunk procedural branching trees, giant tiered mushrooms & dense 3D undergrowth
        if base_y <= max_flora_reach_y {
            flora::stamp_flora_in_chunk(self.seed.0, &mut chunk, base_x, base_y, base_z, &columns);
        }

        // 4. Cathedral-scale monumental structures
        structures::stamp_structures_in_chunk(self.seed.0, &mut chunk, base_x, base_y, base_z);

        chunk
    }
}

impl WorldGenerator for BaselineGenerator {
    fn generate_chunk(&self, pos: ChunkPos) -> Chunk64 {
        self.generate_overworld_chunk(pos)
    }

    fn generate_chunk_for_dimension(&self, pos: ChunkPos, dim: DimensionId) -> Chunk64 {
        BaselineGenerator::generate_chunk_for_dimension(self, pos, dim)
    }
}

/// Returns a guaranteed safe, open, scenic standing spot (`Vec3` at player feet) on solid ground
/// with clear forward sightline and `>= 3` blocks of open headroom for ANY of the 3 dimensions:
/// - `Overworld`: dry valley meadow near `(-34, y, 42)` facing the Citadel Spire, Outpost & valley river.
/// - `Aetherium`: Central Sanctuary Island near `(-10, y, 14)` facing the Golden Sun-Temple & waterfalls.
/// - `Umbra`: Obsidian Sanctuary overlook near `(0, y, 9)` facing the Return Portal & glowing magma canyon.
pub fn find_dimension_spawn(seed: u64, dim: DimensionId) -> Vec3 {
    match dim {
        DimensionId::Overworld => find_overworld_spawn(seed),
        DimensionId::Aetherium => aetherium::find_aetherium_spawn(seed),
        DimensionId::Umbra => umbra::find_umbra_spawn(seed),
    }
}

fn find_overworld_spawn(seed: u64) -> Vec3 {
    let generator = BaselineGenerator::new(seed);
    // Search a compact spiral around the iconic valley vista `(-34, 42)` so we always land
    // on solid dry ground clear of rivers, trees, and structures.
    let origin_x = -34i64;
    let origin_z = 42i64;
    for radius in 0..=16i64 {
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                if dx.abs() != radius && dz.abs() != radius {
                    continue;
                }
                let wx = origin_x + dx;
                let wz = origin_z + dz;
                if structures::is_in_structure_clearing(seed, wx, wz) {
                    continue;
                }
                let col = evaluate_column(seed, wx, wz);
                if col.height <= col.water_level + 1 || col.river_factor > 0.30 {
                    continue;
                }
                let wy_feet = col.height + 1;
                let cx = wx.div_euclid(CHUNK_SIZE as i64) as i32;
                let cy = wy_feet.div_euclid(CHUNK_SIZE as i64) as i32;
                let cz = wz.div_euclid(CHUNK_SIZE as i64) as i32;
                let chunk = generator.generate_overworld_chunk(ChunkPos::new(cx, cy, cz));
                let lx = (wx - cx as i64 * CHUNK_SIZE as i64) as usize;
                let ly = (wy_feet - cy as i64 * CHUNK_SIZE as i64) as usize;
                let lz = (wz - cz as i64 * CHUNK_SIZE as i64) as usize;
                if ly >= 1 && ly + 2 < CHUNK_SIZE {
                    let floor = chunk.get(lx, ly - 1, lz);
                    if floor.is_opaque()
                        && floor != VoxelId::LAVA_MAGMA
                        && !floor.is_foliage()
                        && chunk.get(lx, ly, lz).is_passable()
                        && chunk.get(lx, ly + 1, lz).is_passable()
                        && chunk.get(lx, ly + 2, lz).is_passable()
                    {
                        return Vec3::new(wx as f32 + 0.5, wy_feet as f32, wz as f32 + 0.5);
                    }
                }
            }
        }
    }
    let sy = generator.spawn_height(origin_x, origin_z) + 1;
    Vec3::new(origin_x as f32 + 0.5, sy as f32, origin_z as f32 + 0.5)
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
    fn cloud_generator_creates_high_altitude_16x16_macro_clouds() {
        let generator = BaselineGenerator::new(2026);
        let clouds = generator.generate_clouds(256);
        assert!(!clouds.is_empty());
        assert_eq!(clouds[0].size[0], 16.0);
        assert_eq!(clouds[0].size[2], 16.0);
        assert!(
            (270.0..=286.0).contains(&clouds[0].origin[1]),
            "clouds should float cleanly at y = 272..282 (got {})",
            clouds[0].origin[1]
        );
    }

    #[test]
    fn noise_primitives_worley_simplex_terrace_and_splines_are_valid() {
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

        let t0 = noise::stepped_terrace(50.0, 3.0, 0.40);
        let t1 = noise::stepped_terrace(75.0, 3.0, 0.40);
        assert!(t1 > t0 + 20.0);

        let low = noise::continentalness_to_elevation(-2.0);
        let mid = noise::continentalness_to_elevation(0.0);
        let high = noise::continentalness_to_elevation(2.0);
        assert!(low < mid && mid < high);
    }

    #[test]
    fn all_9_vertical_layers_minus_256_to_plus_320_generate_cleanly() {
        let generator = BaselineGenerator::new(2026);

        // Generate ALL 9 vertical chunks cy = -4..=4 (`-256..+320`) across a 2×2 column sample
        let mut mantle_lava = 0usize;
        let mut abyss_water = 0usize;
        let mut abyss_air = 0usize;
        let mut abyss_glow = 0usize;
        let mut crust_amethyst = 0usize;

        for cz in 0..2 {
            for cx in 0..2 {
                for cy in WORLD_MIN_CHUNK_Y..=WORLD_MAX_CHUNK_Y {
                    let chunk = generator.generate_chunk(ChunkPos::new(cx, cy, cz));
                    let by = cy as i64 * CHUNK_SIZE as i64;

                    if cy == -4 {
                        // Solid impenetrable bedrock floor across wy = -256..-252 (local y = 0..=4)
                        for y in 0..=4 {
                            for z in (0..CHUNK_SIZE).step_by(4) {
                                for x in (0..CHUNK_SIZE).step_by(4) {
                                    let v = chunk.get(x, y, z);
                                    assert!(
                                        matches!(v, VoxelId::OBSIDIAN | VoxelId::BASALT),
                                        "bedrock floor at y={} must be solid obsidian/basalt (got {v:?})",
                                        by + y as i64
                                    );
                                }
                            }
                        }
                        for y in 5..CHUNK_SIZE {
                            for z in (0..CHUNK_SIZE).step_by(2) {
                                for x in (0..CHUNK_SIZE).step_by(2) {
                                    if chunk.get(x, y, z) == VoxelId::LAVA_MAGMA {
                                        mantle_lava += 1;
                                    }
                                }
                            }
                        }
                    } else if cy == -3 || cy == -2 {
                        for y in 0..CHUNK_SIZE {
                            for z in (0..CHUNK_SIZE).step_by(2) {
                                for x in (0..CHUNK_SIZE).step_by(2) {
                                    match chunk.get(x, y, z) {
                                        VoxelId::AIR => abyss_air += 1,
                                        VoxelId::WATER => abyss_water += 1,
                                        VoxelId::GLOW_MUSHROOM_CYAN
                                        | VoxelId::GLOW_MUSHROOM_MAGENTA
                                        | VoxelId::AMETHYST_CRYSTAL => abyss_glow += 1,
                                        _ => {}
                                    }
                                }
                            }
                        }
                    } else if cy == -1 {
                        for y in 0..CHUNK_SIZE {
                            for z in (0..CHUNK_SIZE).step_by(2) {
                                for x in (0..CHUNK_SIZE).step_by(2) {
                                    if chunk.get(x, y, z) == VoxelId::AMETHYST_CRYSTAL {
                                        crust_amethyst += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fast empty sky check at cy = 4 (`+256..+320`) above valley
        let t_sky4 = Instant::now();
        let sky4 = generator.generate_chunk(ChunkPos::new(-4, 4, 4));
        let sky4_ms = t_sky4.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(sky4.non_empty_brick_count(), 0, "valley sky chunk cy=4 must be empty");

        assert!(mantle_lava > 50, "cy=-4 deep mantle should contain glowing lava lakes (found {mantle_lava})");
        assert!(abyss_air > 500, "cy=-3..-2 deep abyss should carve vast open caverns (found {abyss_air})");
        assert!(abyss_water > 50, "cy=-2..-3 deep abyss should contain subterranean -112 lakes (found {abyss_water})");
        assert!(abyss_glow > 10, "deep abyss caverns should contain glowing mushrooms/crystals (found {abyss_glow})");
        assert!(crust_amethyst > 10, "cy=-1 upper crust should contain amethyst crystal geodes (found {crust_amethyst})");

        println!(
            "All 9 layers cy=-4..=4 verified: mantle_lava={mantle_lava}, abyss_air={abyss_air}, abyss_water={abyss_water}, abyss_glow={abyss_glow}, crust_amethyst={crust_amethyst}, sky_cy4={sky4_ms:.3} ms"
        );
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

                let palette = palette_for_biome(biome);
                assert_eq!(palette.biome, biome);

                let cx = wx.div_euclid(CHUNK_SIZE as i64) as i32;
                let cz = wz.div_euclid(CHUNK_SIZE as i64) as i32;
                let mut total_bricks = 0u32;
                for cy in 0..=WORLD_MAX_CHUNK_Y {
                    total_bricks += generator
                        .generate_chunk(ChunkPos::new(cx, cy, cz))
                        .non_empty_brick_count();
                }
                assert!(
                    total_bricks > 0,
                    "seed {seed}: biome {biome:?} at ({cx}, {cz}) produced completely empty 0..320 column!"
                );

                let sh = generator.spawn_height(wx, wz);
                assert!(
                    (SEA_LEVEL..=WORLD_MAX_Y - 8).contains(&sh),
                    "seed {seed}: biome {biome:?} produced unsafe spawn_height {sh}"
                );
            }

            assert!(
                max_locate_ms < 5.0,
                "seed {seed}: worst locate_biome took {max_locate_ms:.2} ms (budget < 5.0 ms)"
            );
            println!(
                "seed {seed}: all 24 biomes located & verified across -256..+320 (worst locate_biome = {max_locate_ms:.3} ms)"
            );
        }
    }

    #[test]
    fn all_24_biomes_occur_naturally_across_world_grid() {
        let mut counts = [0usize; BiomeId::COUNT];
        // Sample 100×100 grid across 18km × 18km world matching wider cohesive continental biome regions
        for gz in -50..50 {
            for gx in -50..50 {
                let b = sample_biome(2026, gx * 180, gz * 180);
                counts[b.index()] += 1;
            }
        }
        let min_count = counts.iter().copied().min().unwrap_or(0);
        let max_count = counts.iter().copied().max().unwrap_or(0);
        println!("natural 24-biome distribution (10,000 samples across 18km): min={min_count}, max={max_count}");
        for biome in BiomeId::ALL {
            assert!(
                counts[biome.index()] >= 25,
                "biome {biome:?} is underrepresented in natural distribution: only {} / 10000 samples",
                counts[biome.index()]
            );
        }
    }

    #[test]
    fn karst_pools_never_form_floating_water_walls_and_spawn_valley_is_cohesive() {
        let generator = BaselineGenerator::new(2026);

        // 1. Spawn & Citadel valley must stay cohesively BirchWhisperForest within ~160m of Citadel [72, -56]
        for &(wx, wz) in &[
            (0i64, 0i64),
            (-24, 34),
            (72, -56),
            (130, -56),
            (72, -130),
            (10, -80),
            (120, 10),
        ] {
            let b = generator.sample_biome(wx, wz);
            assert_eq!(
                b,
                BiomeId::BirchWhisperForest,
                "spawn valley at ({wx}, {wz}) must stay cohesive BirchWhisperForest (got {b:?})"
            );
        }

        // 2. Verify Karst cliff-top pools strictly obey depth <= 6 & ZERO mid-air floating water walls!
        for biome in [BiomeId::ShatteredSkyPillars, BiomeId::CrystalKarstHighlands] {
            let [kx, kz] = generator.locate_biome([0, 0], biome);
            let cx = kx.div_euclid(CHUNK_SIZE as i64) as i32;
            let cz = kz.div_euclid(CHUNK_SIZE as i64) as i32;
            for cy in 1..=3 {
                let chunk = generator.generate_chunk(ChunkPos::new(cx, cy, cz));
                let bx = cx as i64 * CHUNK_SIZE as i64;
                let by = cy as i64 * CHUNK_SIZE as i64;
                let bz = cz as i64 * CHUNK_SIZE as i64;
                for z in 1..(CHUNK_SIZE - 1) {
                    for x in 1..(CHUNK_SIZE - 1) {
                        let col = evaluate_column(2026, bx + x as i64, bz + z as i64);
                        if col.cliff_pool_level > col.height {
                            assert!(
                                col.cliff_pool_level - col.height <= 6,
                                "perched pool depth exceeded 6 blocks at ({}, {})",
                                bx + x as i64,
                                bz + z as i64
                            );
                        }
                        for y in 0..CHUNK_SIZE {
                            let wy = by + y as i64;
                            if wy > SEA_LEVEL + 6 && chunk.get(x, y, z) == VoxelId::WATER {
                                // Every perched water voxel must have at least one solid/water neighbor supporting it
                                let n_xp = chunk.get(x + 1, y, z);
                                let n_xm = chunk.get(x - 1, y, z);
                                let n_zp = chunk.get(x, y, z + 1);
                                let n_zm = chunk.get(x, y, z - 1);
                                let any_solid = n_xp.is_opaque()
                                    || n_xm.is_opaque()
                                    || n_zp.is_opaque()
                                    || n_zm.is_opaque();
                                let all_contained = !n_xp.is_air()
                                    && !n_xm.is_air()
                                    && !n_zp.is_air()
                                    && !n_zm.is_air();
                                assert!(
                                    all_contained || any_solid,
                                    "floating mid-air water detected in {biome:?} at ({}, {wy}, {})!",
                                    bx + x as i64,
                                    bz + z as i64
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn grand_citadel_spire_has_over_15000_blocks_and_cross_chunk_trees_stay_continuous() {
        let generator = BaselineGenerator::new(2026);

        let mut citadel_voxels = 0usize;
        let mut max_citadel_y = 0i64;
        for cy in 0..=WORLD_MAX_CHUNK_Y {
            for cz in -2..=0 {
                for cx in 0..=1 {
                    let chunk = generator.generate_chunk(ChunkPos::new(cx, cy, cz));
                    let by = cy as i64 * CHUNK_SIZE as i64;
                    for y in 0..CHUNK_SIZE {
                        for z in 0..CHUNK_SIZE {
                            for x in 0..CHUNK_SIZE {
                                let v = chunk.get(x, y, z);
                                if matches!(
                                    v,
                                    VoxelId::RUIN_BRICK
                                        | VoxelId::ANCIENT_PILLAR
                                        | VoxelId::DARK_RUIN_BRICK
                                        | VoxelId::LIMESTONE
                                ) {
                                    citadel_voxels += 1;
                                    max_citadel_y = max_citadel_y.max(by + y as i64);
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            citadel_voxels > 15_000,
            "Grand Gothic Citadel Spire must stamp >15,000 masonry voxels (found {citadel_voxels})"
        );
        assert!(
            max_citadel_y >= 200,
            "Grand Gothic Citadel Spire should soar >=200m high (max y = {max_citadel_y})"
        );

        let t_sky = Instant::now();
        let sky = generator.generate_chunk(ChunkPos::new(-4, 3, 4));
        let sky_ms = t_sky.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(sky.non_empty_brick_count(), 0, "open sky chunk cy=3 should be empty");

        let left0 = generator.generate_chunk(ChunkPos::new(0, 0, 0));
        let left1 = generator.generate_chunk(ChunkPos::new(0, 1, 0));
        let right0 = generator.generate_chunk(ChunkPos::new(1, 0, 0));
        let right1 = generator.generate_chunk(ChunkPos::new(1, 1, 0));
        let mut border_foliage_pairs = 0usize;
        for (left, right) in [(&left0, &right0), (&left1, &right1)] {
            for z in 0..CHUNK_SIZE {
                for y in 0..CHUNK_SIZE {
                    if left.get(CHUNK_SIZE - 1, y, z).is_foliage() && right.get(0, y, z).is_foliage() {
                        border_foliage_pairs += 1;
                    }
                }
            }
        }
        assert!(
            border_foliage_pairs > 0,
            "Cross-chunk branching trees in BirchWhisperForest should seamlessly span chunk borders"
        );

        let t0 = Instant::now();
        let _ = generator.generate_chunk(ChunkPos::new(2, 0, 2));
        let single_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "single ground Chunk64={single_ms:.2} ms | empty sky cy=3={sky_ms:.3} ms | Citadel masonry={citadel_voxels} (max_y={max_citadel_y}) | border foliage pairs={border_foliage_pairs}"
        );
    }

    #[test]
    fn monumental_geomorphology_features_span_elevated_ranges() {
        let generator = BaselineGenerator::new(2026);

        let [kx, kz] = generator.locate_biome([0, 0], BiomeId::ShatteredSkyPillars);
        let mut max_karst_h = 0i64;
        let mut pool_cols = 0usize;
        for dz in -64..=64 {
            for dx in -64..=64 {
                let c = evaluate_column(2026, kx + dx, kz + dz);
                max_karst_h = max_karst_h.max(c.height);
                if c.cliff_pool_level > c.height {
                    pool_cols += 1;
                }
            }
        }
        assert!(max_karst_h >= 180, "ShatteredSkyPillars should tower >= 180m (got {max_karst_h})");
        assert!(pool_cols > 20, "ShatteredSkyPillars should form recessed cliff-top pools (got {pool_cols} cols)");

        let [ax, az] = generator.locate_biome([0, 0], BiomeId::AlpineSnowPeaks);
        let mut max_alpine = 0i64;
        for dz in (-96..=96).step_by(4) {
            for dx in (-96..=96).step_by(4) {
                max_alpine = max_alpine.max(evaluate_surface_height(2026, ax + dx, az + dz));
            }
        }
        assert!(max_alpine >= 210, "AlpineSnowPeaks should soar >= 210m toward +320 sky (got {max_alpine})");

        let mut river_water_cols = 0usize;
        for wz in -40..=60 {
            for wx in -40..=100 {
                let c = evaluate_column(2026, wx, wz);
                if c.river_factor > 0.35 && c.height < SEA_LEVEL {
                    river_water_cols += 1;
                }
            }
        }
        assert!(river_water_cols > 150, "Spawn valley must feature a winding river & creek");

        let [cx, cz] = generator.locate_biome([0, 0], BiomeId::CoastalSeaArches);
        let mut max_coast_h = 0i64;
        let mut min_coast_h = i64::MAX;
        let mut stack_cols = 0usize;
        let mut bay_water_cols = 0usize;
        let mut total_coast_cols = 0usize;
        for dz in (-96..=96).step_by(2) {
            for dx in (-96..=96).step_by(2) {
                let c = evaluate_column(2026, cx + dx, cz + dz);
                max_coast_h = max_coast_h.max(c.height);
                min_coast_h = min_coast_h.min(c.height);
                total_coast_cols += 1;
                if c.height < SEA_LEVEL {
                    bay_water_cols += 1;
                }
                if c.sea_stack_factor > 0.5 {
                    stack_cols += 1;
                }
            }
        }
        assert!(
            max_coast_h >= SEA_LEVEL + 25 && min_coast_h < SEA_LEVEL,
            "CoastalSeaArches should contrast sheer cliffs ({max_coast_h}) against ocean ({min_coast_h})"
        );
        assert!(
            bay_water_cols * 100 / total_coast_cols.max(1) >= 20,
            "CoastalSeaArches should feature wide open turquoise ocean bays ({bay_water_cols}/{total_coast_cols})"
        );

        // Verify StratifiedRedCanyon forms sweeping rolling terraced hills (54..124m, NO vertical spikes!)
        let [rx, rz] = generator.locate_biome([0, 0], BiomeId::StratifiedRedCanyon);
        let mut min_red = i64::MAX;
        let mut max_red = 0i64;
        for dz in (-80..=80).step_by(4) {
            for dx in (-80..=80).step_by(4) {
                let c = evaluate_column(2026, rx + dx, rz + dz);
                if c.biome == BiomeId::StratifiedRedCanyon {
                    min_red = min_red.min(c.height);
                    max_red = max_red.max(c.height);
                }
            }
        }
        assert!(
            max_red <= 130 && max_red - min_red >= 18,
            "StratifiedRedCanyon should form sweeping rolling terraced hills (got [{min_red}..{max_red}])"
        );
        println!(
            "Geomorphology check: max_karst={max_karst_h}m (pool_cols={pool_cols}), max_alpine={max_alpine}m, spawn_river_cols={river_water_cols}, coast=[{min_coast_h}..{max_coast_h}] (bay={}% stacks={stack_cols}), red_badlands=[{min_red}..{max_red}]",
            bay_water_cols * 100 / total_coast_cols.max(1)
        );
    }

    #[test]
    fn chunk_streamer_dynamic_3d_vertical_window_zero_surface_overhead_and_abyss_descent() {
        let cfg = StreamerConfig {
            sync_core_radius: 2,
            render_distance_chunks: 4,
            lod4_extra_chunks: 3,
            min_chunk_y: WORLD_MIN_CHUNK_Y,
            max_chunk_y: WORLD_MAX_CHUNK_Y,
            max_in_flight: 24,
            frustum_bonus: 3.0,
            unload_margin: 2,
            worker_threads: 0,
        };
        let mut streamer = ChunkStreamer::with_seed(2026, cfg);
        assert_eq!(streamer.total_stream_radius(), 7);

        // 1. Surface boot (camera_y = 64.0): MUST stream cy=0..=4 (+ cy=-1 only within dist<=2), NEVER cy=-4..-2!
        let core_start = Instant::now();
        let core = streamer.generate_sync_core(Vec3::new(0.0, 64.0, 0.0));
        let core_ms = core_start.elapsed().as_secs_f64() * 1000.0;
        println!(
            "ChunkStreamer dynamic 3D surface sync core ({} chunks, r=2): {core_ms:.2} ms",
            core.len()
        );
        for c in &core {
            assert!(
                c.pos.0.y >= -1,
                "surface sync core must NEVER waste work on deep underground cy={}!",
                c.pos.0.y
            );
            if c.pos.0.y == -1 {
                let d2 = c.pos.0.x * c.pos.0.x + c.pos.0.z * c.pos.0.z;
                assert!(d2 <= 4, "surface cy=-1 must only stream within dist<=2 (got d2={d2})");
            }
        }
        assert!(core_ms < 2500.0, "sync core took unexpectedly long: {core_ms:.1} ms");

        // 2. Async surface streaming continues strictly in cy >= -1
        let mut total_async_loaded = 0usize;
        for _ in 0..40 {
            let upd = streamer.update(Vec3::new(0.0, 64.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 16);
            for c in &upd.loaded {
                assert!(
                    c.pos.0.y >= -1,
                    "surface async streaming must NEVER stream deep cy={}!",
                    c.pos.0.y
                );
            }
            total_async_loaded += upd.loaded.len();
            if total_async_loaded >= 12 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(total_async_loaded > 0);

        // 3. Descend into Deep Abyssal Caverns (camera_y = -112.0, cy = -2):
        //    MUST unload high surface sky (cy = 3, 4) and stream deep underground chunks (cy = -4..-2)!
        let mut unloaded_sky = false;
        let mut loaded_deep = false;
        for _ in 0..60 {
            let upd = streamer.update(Vec3::new(0.0, -112.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 16);
            if upd.unloaded.iter().any(|p| p.0.y >= 3) {
                unloaded_sky = true;
            }
            if upd.loaded.iter().any(|c| c.pos.0.y <= -2) {
                loaded_deep = true;
            }
            if unloaded_sky && loaded_deep {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(unloaded_sky, "descending to y=-112 must unload distant high sky chunks (cy>=3)");
        assert!(loaded_deep, "descending to y=-112 must dynamically stream deep abyss/mantle chunks (cy<=-2)");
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
            for cy in 0..=2 {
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
                                    depth >= 10,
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

    #[test]
    fn simd_2d_noise_matches_scalar_within_1e4_and_beats_scalar_throughput() {
        // 1. Exact numerical parity (< 1e-4) across negative, positive, fractional & large coordinates
        let mut max_simplex_err = 0.0f32;
        let mut max_fbm_err = 0.0f32;
        let mut max_ridged_err = 0.0f32;

        for &seed in &[42u64, 2026u64, 0xDEAD_BEEF_CAFE_BABEu64] {
            for row in -16..16 {
                let z = row as f32 * 0.73 - 12.4;
                let zs = f32x8::splat(z);
                for bx in (-64..64).step_by(8) {
                    let x_arr: [f32; 8] = std::array::from_fn(|i| (bx + i as i32) as f32 * 0.41 + 3.17);
                    let xs = f32x8::new(x_arr);

                    let s_simd = noise::simplex_2d_x8(xs, zs, seed).to_array();
                    let f_simd = noise::fbm_2d_x8(xs, zs, seed, 3).to_array();
                    let r_simd = noise::ridged_2d_x8(xs, zs, seed, 3).to_array();

                    for i in 0..8 {
                        let s_sc = noise::simplex_2d(x_arr[i], z, seed);
                        let f_sc = noise::fbm_2d(x_arr[i], z, seed, 3);
                        let r_sc = noise::ridged_2d(x_arr[i], z, seed, 3);

                        max_simplex_err = max_simplex_err.max((s_simd[i] - s_sc).abs());
                        max_fbm_err = max_fbm_err.max((f_simd[i] - f_sc).abs());
                        max_ridged_err = max_ridged_err.max((r_simd[i] - r_sc).abs());
                    }
                }
            }
        }

        assert!(
            max_simplex_err < 1e-4,
            "simplex_2d_x8 parity error {max_simplex_err} exceeded 1e-4"
        );
        assert!(
            max_fbm_err < 1e-4,
            "fbm_2d_x8 parity error {max_fbm_err} exceeded 1e-4"
        );
        assert!(
            max_ridged_err < 1e-4,
            "ridged_2d_x8 parity error {max_ridged_err} exceeded 1e-4"
        );

        // 2. Column-batch parity between evaluate_column and evaluate_columns_x8
        for &(wx0, wz) in &[(0i64, 0i64), (-128, 64), (512, -320), (-768, -448)] {
            let batch = biomes::evaluate_columns_x8(2026, wx0, wz);
            for (lane, simd_col) in batch.iter().enumerate() {
                let sc_col = evaluate_column(2026, wx0 + lane as i64, wz);
                assert_eq!(simd_col.biome, sc_col.biome, "biome mismatch at ({}, {wz})", wx0 + lane as i64);
                assert!(
                    (simd_col.height - sc_col.height).abs() <= 1,
                    "height mismatch at ({}, {wz}): simd={} scalar={}",
                    wx0 + lane as i64,
                    simd_col.height,
                    sc_col.height
                );
            }
        }

        // 3. Throughput benchmark: best-of-5 interleaved trials so OS preemption during parallel
        //    `cargo test --workspace` never flakes while verifying SIMD 8-wide beats scalar cleanly!
        const ROWS: i32 = 128;
        const COLS: i32 = 256; // 32,768 samples per trial × 5 trials
        const TRIALS: usize = 5;
        let offsets = f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let freq = 0.0173f32;
        let freq_v = f32x8::splat(freq);

        // Warmup
        let mut warm = 0.0f32;
        for z in 0..16 {
            let zv = f32x8::splat(z as f32 * freq);
            for x in (0..64).step_by(8) {
                let xv = (f32x8::splat(x as f32) + offsets) * freq_v;
                warm += noise::fbm_2d_x8(xv, zv, 2026, 3).reduce_add();
            }
        }
        std::hint::black_box(warm);

        let mut scalar_best_ms = f64::MAX;
        let mut simd_best_ms = f64::MAX;

        for trial in 0..TRIALS {
            let seed_t = 2026u64.wrapping_add(trial as u64 * 17);

            let t_scalar = Instant::now();
            let mut sum_scalar = 0.0f32;
            for z in 0..ROWS {
                let fz = z as f32 * freq;
                for x in 0..COLS {
                    let fx = x as f32 * freq;
                    sum_scalar += noise::fbm_2d(fx, fz, seed_t, 3)
                        + noise::ridged_2d(fx * 1.13, fz * 1.13, seed_t ^ 0x5555, 3);
                }
            }
            std::hint::black_box(sum_scalar);
            scalar_best_ms = scalar_best_ms.min(t_scalar.elapsed().as_secs_f64() * 1000.0);

            let t_simd = Instant::now();
            let mut sum_simd = f32x8::ZERO;
            for z in 0..ROWS {
                let fz = f32x8::splat(z as f32 * freq);
                let fz_r = fz * f32x8::splat(1.13);
                for x in (0..COLS).step_by(8) {
                    let fx = (f32x8::splat(x as f32) + offsets) * freq_v;
                    let fx_r = fx * f32x8::splat(1.13);
                    sum_simd += noise::fbm_2d_x8(fx, fz, seed_t, 3)
                        + noise::ridged_2d_x8(fx_r, fz_r, seed_t ^ 0x5555, 3);
                }
            }
            std::hint::black_box(sum_simd.reduce_add());
            simd_best_ms = simd_best_ms.min(t_simd.elapsed().as_secs_f64() * 1000.0);
        }

        let speedup = scalar_best_ms / simd_best_ms.max(1e-6);
        println!(
            "SIMD f32x8 2D noise parity: simplex_err={max_simplex_err:.2e}, fbm_err={max_fbm_err:.2e}, ridged_err={max_ridged_err:.2e} | best-of-{TRIALS} throughput (32k fbm3+ridged3): scalar={scalar_best_ms:.2} ms, simd={simd_best_ms:.2} ms ({speedup:.2}x speedup)"
        );
        assert!(
            simd_best_ms < scalar_best_ms,
            "SIMD 8-wide noise best-of-{TRIALS} ({simd_best_ms:.2} ms) must be faster than scalar ({scalar_best_ms:.2} ms)"
        );
    }

    #[test]
    fn aetherium_floating_islands_sky_gaps_waterfalls_clouds_and_sun_temple_portal() {
        let generator = BaselineGenerator::new(2026);

        // Below-cloud sky (`cy = -1`) must be empty open sky
        let below_sky =
            generator.generate_chunk_for_dimension(ChunkPos::new(0, -1, 0), DimensionId::Aetherium);
        assert_eq!(below_sky.non_empty_brick_count(), 0, "Aetherium cy=-1 should be open sky");

        // Cloud sea bank chunk `cy = 0` must contain CLOUD_SOLID in y=12..=28 AND open sky gaps
        let mut cloud_voxels = 0usize;
        let mut cloud_air_gaps = 0usize;
        for cz in -1..=1 {
            for cx in -1..=1 {
                let c0 = generator
                    .generate_chunk_for_dimension(ChunkPos::new(cx, 0, cz), DimensionId::Aetherium);
                for z in (0..CHUNK_SIZE).step_by(2) {
                    for x in (0..CHUNK_SIZE).step_by(2) {
                        for y in 12..=28 {
                            if c0.get(x, y, z) == VoxelId::CLOUD_SOLID {
                                cloud_voxels += 1;
                            } else if y == 19 && c0.get(x, y, z).is_air() {
                                cloud_air_gaps += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(cloud_voxels > 200, "Aetherium must generate billowing CLOUD_SOLID banks at y=12..28");
        assert!(cloud_air_gaps > 200, "Aetherium cloud sea must retain open sky gaps between banks");

        // Central Sanctuary Island, Golden Sun-Temple, Aetherium Return Portal, Aether Trees & Hero Waterfall Spire
        let mut aether_grass = 0usize;
        let mut aether_stone = 0usize;
        let mut aether_log = 0usize;
        let mut aether_leaves = 0usize;
        let mut amethyst = 0usize;
        let mut glow_gold = 0usize;
        let mut temple_gold_brick = 0usize;
        let mut marble = 0usize;
        let mut stained_cyan = 0usize;
        let mut stained_amber = 0usize;
        let mut portal_frame = 0usize;
        let mut portal_core = 0usize;
        let mut sky_waterfall_water = 0usize;
        let mut island_sky_air = 0usize;

        for cy in 1..=2 {
            for cz in -1..=0 {
                for cx in -1..=1 {
                    let chunk = generator.generate_chunk_for_dimension(
                        ChunkPos::new(cx, cy, cz),
                        DimensionId::Aetherium,
                    );
                    let by = cy as i64 * CHUNK_SIZE as i64;
                    for y in 0..CHUNK_SIZE {
                        let wy = by + y as i64;
                        for z in 0..CHUNK_SIZE {
                            for x in 0..CHUNK_SIZE {
                                match chunk.get(x, y, z) {
                                    VoxelId::AIR => island_sky_air += 1,
                                    VoxelId::AETHER_GRASS => aether_grass += 1,
                                    VoxelId::AETHER_STONE => aether_stone += 1,
                                    VoxelId::AETHER_LOG => aether_log += 1,
                                    VoxelId::AETHER_LEAVES => aether_leaves += 1,
                                    VoxelId::AMETHYST_CRYSTAL => amethyst += 1,
                                    VoxelId::GLOW_RUNE_GOLD => glow_gold += 1,
                                    VoxelId::GOLD_TEMPLE_BRICK => temple_gold_brick += 1,
                                    VoxelId::MARBLE => marble += 1,
                                    VoxelId::STAINED_GLASS_CYAN => stained_cyan += 1,
                                    VoxelId::STAINED_GLASS_AMBER => stained_amber += 1,
                                    VoxelId::PORTAL_AETHER_FRAME => portal_frame += 1,
                                    VoxelId::PORTAL_AETHER_CORE => portal_core += 1,
                                    VoxelId::WATER if wy >= 64 => sky_waterfall_water += 1,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }

        // Verify determinism
        let c_a = generator
            .generate_chunk_for_dimension(ChunkPos::new(0, 1, -1), DimensionId::Aetherium);
        let c_b = generator
            .generate_chunk_for_dimension(ChunkPos::new(0, 1, -1), DimensionId::Aetherium);
        assert_eq!(c_a.brick_occupancy, c_b.brick_occupancy);

        assert!(aether_grass > 500, "Aetherium must feature lush AETHER_GRASS plateaus");
        assert!(aether_stone > 2000, "Aetherium islands must have sculpted AETHER_STONE undersides");
        assert!(aether_log > 40 && aether_leaves > 300, "Aetherium must grow branching Aether trees");
        assert!(amethyst > 40, "Aetherium island undersides must feature hanging AMETHYST_CRYSTAL roots");
        assert!(glow_gold > 10, "Aetherium must feature GLOW_RUNE_GOLD accents");
        assert!(temple_gold_brick > 50 && marble > 200, "Golden Sun-Temple must use MARBLE & GOLD_TEMPLE_BRICK");
        assert!(stained_cyan > 8 && stained_amber > 4, "Golden Sun-Temple must include cyan & amber stained glass");
        assert_eq!(portal_frame, 18, "Aetherium Return Portal 5x6 frame must have exact 18 frame blocks");
        assert_eq!(portal_core, 12, "Aetherium Return Portal 3x4 interior must have exact 12 core blocks");
        assert!(sky_waterfall_water > 80, "Aetherium high islands must cascade sky waterfalls (found {sky_waterfall_water})");
        assert!(island_sky_air > 1_000_000, "Aetherium must preserve dramatic open sky gaps between islands");
    }

    #[test]
    fn umbra_cathedral_void_vaulted_ceiling_lava_crystals_monoliths_and_portal() {
        let generator = BaselineGenerator::new(2026);

        let mut umbra_basalt = 0usize;
        let mut obsidian = 0usize;
        let mut umbra_moss = 0usize;
        let mut umbra_crystal = 0usize;
        let mut lava = 0usize;
        let mut glow_magenta = 0usize;
        let mut glow_cyan = 0usize;
        let mut stained_violet = 0usize;
        let mut rune_cyan = 0usize;
        let mut brazier = 0usize;
        let mut portal_frame = 0usize;
        let mut portal_core = 0usize;
        let mut cathedral_void_air = 0usize;
        let mut vaulted_ceil_solid = 0usize;

        for cy in -2..=2 {
            for cz in -1..=0 {
                for cx in -1..=0 {
                    let chunk = generator.generate_chunk_for_dimension(
                        ChunkPos::new(cx, cy, cz),
                        DimensionId::Umbra,
                    );
                    let by = cy as i64 * CHUNK_SIZE as i64;
                    for y in 0..CHUNK_SIZE {
                        let wy = by + y as i64;
                        for z in 0..CHUNK_SIZE {
                            for x in 0..CHUNK_SIZE {
                                let v = chunk.get(x, y, z);
                                if wy >= 125 && !v.is_air() {
                                    vaulted_ceil_solid += 1;
                                }
                                if (-20..=115).contains(&wy) && v.is_air() {
                                    cathedral_void_air += 1;
                                }
                                match v {
                                    VoxelId::UMBRA_BASALT => umbra_basalt += 1,
                                    VoxelId::OBSIDIAN => obsidian += 1,
                                    VoxelId::UMBRA_MOSS => umbra_moss += 1,
                                    VoxelId::UMBRA_CRYSTAL => umbra_crystal += 1,
                                    VoxelId::LAVA_MAGMA => lava += 1,
                                    VoxelId::GLOW_MUSHROOM_MAGENTA => glow_magenta += 1,
                                    VoxelId::GLOW_MUSHROOM_CYAN => glow_cyan += 1,
                                    VoxelId::STAINED_GLASS_VIOLET => stained_violet += 1,
                                    VoxelId::GLOW_RUNE_CYAN => rune_cyan += 1,
                                    VoxelId::BRAZIER_FIRE => brazier += 1,
                                    VoxelId::PORTAL_UMBRA_FRAME => portal_frame += 1,
                                    VoxelId::PORTAL_UMBRA_CORE => portal_core += 1,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }

        // Solid bedrock floor at y = -128..-124 (`cy = -2`, local y = 0..=4)
        let bed =
            generator.generate_chunk_for_dimension(ChunkPos::new(0, -2, 0), DimensionId::Umbra);
        for y in 0..=4 {
            for z in (0..CHUNK_SIZE).step_by(8) {
                for x in (0..CHUNK_SIZE).step_by(8) {
                    assert!(
                        matches!(bed.get(x, y, z), VoxelId::OBSIDIAN | VoxelId::UMBRA_BASALT),
                        "Umbra bedrock at local y={y} must be solid obsidian/umbra_basalt"
                    );
                }
            }
        }

        assert!(cathedral_void_air > 1_200_000, "Umbra must carve a vast 100m-tall cathedral cavern void");
        assert!(vaulted_ceil_solid > 100_000, "Umbra must have monumental vaulted ceiling arches at y=125..192");
        assert!(umbra_basalt > 50_000 && obsidian > 10_000, "Umbra must feature dark basalt & obsidian");
        assert!(lava > 5_000, "Umbra must contain glowing LAVA_MAGMA rivers & lavafalls");
        assert!(umbra_moss > 200, "Umbra plateaus must feature glowing UMBRA_MOSS");
        assert!(umbra_crystal > 200, "Umbra must contain giant glowing UMBRA_CRYSTAL clusters & ceiling fissures");
        assert!(glow_magenta > 30 && glow_cyan > 30, "Umbra must grow giant bioluminescent mushroom groves");
        assert!(stained_violet > 10 && rune_cyan > 20, "Umbra hovering monoliths & sanctuary must include STAINED_GLASS_VIOLET & GLOW_RUNE_CYAN");
        assert!(brazier >= 4, "Umbra Obsidian Sanctuary must have blazing BRAZIER_FIRE pedestals");
        assert_eq!(portal_frame, 18, "Umbra Return Portal 5x6 frame must have exact 18 frame blocks");
        assert_eq!(portal_core, 12, "Umbra Return Portal 3x4 interior must have exact 12 core blocks");
    }

    #[test]
    fn overworld_portal_shrines_explorers_outpost_and_safe_spawns_all_3_dimensions() {
        let generator = BaselineGenerator::new(2026);

        // Helper to count blocks in a 24x32x24 box centered around a landmark
        let scan_box = |cx: i64, cz: i64| -> std::collections::HashMap<VoxelId, usize> {
            let mut counts = std::collections::HashMap::new();
            let min_ch_x = (cx - 12).div_euclid(CHUNK_SIZE as i64) as i32;
            let max_ch_x = (cx + 12).div_euclid(CHUNK_SIZE as i64) as i32;
            let min_ch_z = (cz - 12).div_euclid(CHUNK_SIZE as i64) as i32;
            let max_ch_z = (cz + 12).div_euclid(CHUNK_SIZE as i64) as i32;
            for chz in min_ch_z..=max_ch_z {
                for chx in min_ch_x..=max_ch_x {
                    for chy in 0..=1 {
                        let chunk = generator.generate_chunk(ChunkPos::new(chx, chy, chz));
                        let bx = chx as i64 * CHUNK_SIZE as i64;
                        let bz = chz as i64 * CHUNK_SIZE as i64;
                        for z in 0..CHUNK_SIZE {
                            let wz = bz + z as i64;
                            if (wz - cz).abs() > 12 {
                                continue;
                            }
                            for x in 0..CHUNK_SIZE {
                                let wx = bx + x as i64;
                                if (wx - cx).abs() > 12 {
                                    continue;
                                }
                                for y in 0..CHUNK_SIZE {
                                    let v = chunk.get(x, y, z);
                                    if !v.is_air() {
                                        *counts.entry(v).or_insert(0) += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            counts
        };

        // 1. Overworld Aetherium Portal Shrine at [-36, -22]
        let aether_shrine = scan_box(
            structures::SPAWN_AETHER_PORTAL_POS[0],
            structures::SPAWN_AETHER_PORTAL_POS[1],
        );
        assert_eq!(aether_shrine.get(&VoxelId::PORTAL_AETHER_FRAME).copied().unwrap_or(0), 18);
        assert_eq!(aether_shrine.get(&VoxelId::PORTAL_AETHER_CORE).copied().unwrap_or(0), 12);
        assert!(aether_shrine.get(&VoxelId::MARBLE).copied().unwrap_or(0) > 50);
        assert!(aether_shrine.get(&VoxelId::GOLD_TEMPLE_BRICK).copied().unwrap_or(0) > 20);
        assert!(aether_shrine.get(&VoxelId::STAINED_GLASS_CYAN).copied().unwrap_or(0) >= 8);
        assert!(aether_shrine.get(&VoxelId::GLOW_RUNE_GOLD).copied().unwrap_or(0) >= 8);

        // 2. Overworld Umbra Portal Shrine at [36, 38]
        let umbra_shrine = scan_box(
            structures::SPAWN_UMBRA_PORTAL_POS[0],
            structures::SPAWN_UMBRA_PORTAL_POS[1],
        );
        assert_eq!(umbra_shrine.get(&VoxelId::PORTAL_UMBRA_FRAME).copied().unwrap_or(0), 18);
        assert_eq!(umbra_shrine.get(&VoxelId::PORTAL_UMBRA_CORE).copied().unwrap_or(0), 12);
        assert!(umbra_shrine.get(&VoxelId::UMBRA_BASALT).copied().unwrap_or(0) > 50);
        assert!(umbra_shrine.get(&VoxelId::UMBRA_CRYSTAL).copied().unwrap_or(0) >= 8);
        assert!(umbra_shrine.get(&VoxelId::BRAZIER_FIRE).copied().unwrap_or(0) >= 4);
        assert!(umbra_shrine.get(&VoxelId::STAINED_GLASS_VIOLET).copied().unwrap_or(0) >= 4);

        // 3. Cozy Explorer's Outpost / Watchtower at [-18, 26] showcasing v4 block palette!
        let outpost = scan_box(structures::SPAWN_OUTPOST_POS[0], structures::SPAWN_OUTPOST_POS[1]);
        for required in [
            VoxelId::OAK_PLANKS,
            VoxelId::BIRCH_PLANKS,
            VoxelId::COBBLESTONE,
            VoxelId::STONE_BRICKS,
            VoxelId::GLASS,
            VoxelId::STAINED_GLASS_AMBER,
            VoxelId::BOOKSHELF,
            VoxelId::WOOD_CRATE,
            VoxelId::CAMPFIRE,
            VoxelId::LANTERN_WARM,
        ] {
            assert!(
                outpost.get(&required).copied().unwrap_or(0) > 0,
                "Explorer's Outpost must showcase v4 block {required:?}"
            );
        }

        // 4. Safe standing spawns verified directly against generated voxels for ALL 3 dimensions!
        for &seed in &[2026u64, 42u64] {
            let g = BaselineGenerator::new(seed);
            for dim in DimensionId::ALL {
                let spawn = find_dimension_spawn(seed, dim);
                let wx = spawn.x.floor() as i64;
                let wy = spawn.y.floor() as i64;
                let wz = spawn.z.floor() as i64;

                let sample = |y: i64| -> VoxelId {
                    let chx = wx.div_euclid(CHUNK_SIZE as i64) as i32;
                    let chy = y.div_euclid(CHUNK_SIZE as i64) as i32;
                    let chz = wz.div_euclid(CHUNK_SIZE as i64) as i32;
                    let chunk = g.generate_chunk_for_dimension(ChunkPos::new(chx, chy, chz), dim);
                    chunk.get(
                        (wx - chx as i64 * CHUNK_SIZE as i64) as usize,
                        (y - chy as i64 * CHUNK_SIZE as i64) as usize,
                        (wz - chz as i64 * CHUNK_SIZE as i64) as usize,
                    )
                };

                let floor = sample(wy - 1);
                let feet = sample(wy);
                let head = sample(wy + 1);
                let above = sample(wy + 2);
                assert!(
                    floor.is_opaque() && floor != VoxelId::LAVA_MAGMA,
                    "seed {seed} {dim:?} spawn {spawn} must stand on solid non-lava floor (got {floor:?})"
                );
                assert!(
                    feet.is_passable() && head.is_passable() && above.is_passable(),
                    "seed {seed} {dim:?} spawn {spawn} must have 3 open headroom blocks (got {feet:?}, {head:?}, {above:?})"
                );
            }
        }
    }

    #[test]
    fn chunk_streamer_dimension_switching_updates_y_bounds_and_generates_dimension_chunks() {
        let cfg = StreamerConfig {
            sync_core_radius: 1,
            render_distance_chunks: 3,
            lod4_extra_chunks: 0,
            ..StreamerConfig::default()
        };
        let mut streamer = ChunkStreamer::with_seed(2026, cfg);
        assert_eq!(streamer.dimension(), DimensionId::Overworld);
        assert_eq!((streamer.config().min_chunk_y, streamer.config().max_chunk_y), (-4, 4));

        let ow_spawn = find_dimension_spawn(2026, DimensionId::Overworld);
        let ow_core = streamer.generate_sync_core(ow_spawn);
        assert!(!ow_core.is_empty());
        assert!(streamer.loaded_count() > 0);

        // Switch to Aetherium
        streamer.set_dimension(DimensionId::Aetherium);
        assert_eq!(streamer.dimension(), DimensionId::Aetherium);
        assert_eq!(streamer.loaded_count(), 0);
        assert_eq!(streamer.in_flight_count(), 0);
        assert_eq!((streamer.config().min_chunk_y, streamer.config().max_chunk_y), (-1, 3));

        let ae_spawn = find_dimension_spawn(2026, DimensionId::Aetherium);
        let ae_core = streamer.generate_sync_core(ae_spawn);
        assert!(!ae_core.is_empty());
        for c in &ae_core {
            assert!((-1..=3).contains(&c.pos.0.y));
        }
        let has_aether_grass = ae_core.iter().any(|c| {
            (0..CHUNK_SIZE).step_by(4).any(|y| {
                (0..CHUNK_SIZE).step_by(4).any(|z| {
                    (0..CHUNK_SIZE)
                        .step_by(4)
                        .any(|x| c.get(x, y, z) == VoxelId::AETHER_GRASS)
                })
            })
        });
        assert!(has_aether_grass, "ChunkStreamer in Aetherium must stream Aetherium floating islands");

        // Switch to Umbra
        streamer.set_dimension(DimensionId::Umbra);
        assert_eq!(streamer.dimension(), DimensionId::Umbra);
        assert_eq!(streamer.loaded_count(), 0);
        assert_eq!((streamer.config().min_chunk_y, streamer.config().max_chunk_y), (-2, 2));

        let um_spawn = find_dimension_spawn(2026, DimensionId::Umbra);
        let um_core = streamer.generate_sync_core(um_spawn);
        assert!(!um_core.is_empty());
        for c in &um_core {
            assert!((-2..=2).contains(&c.pos.0.y));
        }
        let has_umbra_basalt = um_core.iter().any(|c| {
            (0..CHUNK_SIZE).step_by(4).any(|y| {
                (0..CHUNK_SIZE).step_by(4).any(|z| {
                    (0..CHUNK_SIZE)
                        .step_by(4)
                        .any(|x| c.get(x, y, z) == VoxelId::UMBRA_BASALT)
                })
            })
        });
        assert!(has_umbra_basalt, "ChunkStreamer in Umbra must stream Umbra volcanic cathedral chunks");
    }

    #[test]
    fn wave3_perf_culling_outpost_meadow_and_alpine_snow_peaks() {
        let generator = BaselineGenerator::new(2026);

        // 1. Aetherium empty sky Y-band culling (`cy = 3`, y = 192..256 above central island): instant empty!
        let t_ae = Instant::now();
        let ae_sky =
            generator.generate_chunk_for_dimension(ChunkPos::new(0, 3, 0), DimensionId::Aetherium);
        let ae_sky_ms = t_ae.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ae_sky.non_empty_brick_count(), 0, "Aetherium (0,3,0) above central island must be empty");
        assert!(ae_sky_ms < 5.0, "Aetherium Y-band culled sky chunk took {ae_sky_ms:.3} ms");

        // 2. Umbra cy = -2 (`-128..-64`) 17^3 trilinear undercrust speed + scalar column parity!
        let t_um = Instant::now();
        let um_deep =
            generator.generate_chunk_for_dimension(ChunkPos::new(0, -2, 0), DimensionId::Umbra);
        let um_deep_ms = t_um.elapsed().as_secs_f64() * 1000.0;
        assert!(um_deep.non_empty_brick_count() > 400);
        assert!(um_deep_ms < 80.0, "Umbra cy=-2 trilinear chunk should be fast (took {um_deep_ms:.2} ms)");
        let sample_y = umbra::evaluate_umbra_column_y(2026, 4, 2);
        assert!((18..=30).contains(&sample_y), "Umbra sanctuary plateau y={sample_y} out of expected range");

        // 3. Explorer's Outpost grassy meadow clearing: zero overhanging forest leaves over cabin/porch/campfire!
        let ox = structures::SPAWN_OUTPOST_POS[0];
        let oz = structures::SPAWN_OUTPOST_POS[1];
        for dz in -10..=10 {
            for dx in -10..=12 {
                assert!(
                    structures::is_in_structure_clearing(2026, ox + dx, oz + dz),
                    "Explorer's Outpost meadow clearing should suppress trees at ({}, {})",
                    ox + dx,
                    oz + dz
                );
            }
        }
        let mut outpost_encroaching_leaves = 0usize;
        let out_ch = generator.generate_chunk(ChunkPos::new(-1, 0, 0));
        let bx = -64i64;
        for z in 0..CHUNK_SIZE {
            let wz = z as i64;
            if (wz - oz).abs() > 7 {
                continue;
            }
            for x in 0..CHUNK_SIZE {
                let wx = bx + x as i64;
                if wx < ox - 6 || wx > ox + 10 {
                    continue;
                }
                for y in 0..CHUNK_SIZE {
                    if out_ch.get(x, y, z).is_tree_leaves() {
                        outpost_encroaching_leaves += 1;
                    }
                }
            }
        }
        assert_eq!(
            outpost_encroaching_leaves, 0,
            "Zero tree leaves should clip over the Explorer's Outpost roof, porch, or campfire patio"
        );

        // 4. Snow-capped AlpineSnowPeaks: abundant crisp SNOW/SNOW_CAP across slopes & ZERO warm brown GRANITE!
        let [ax, az] = generator.locate_biome([0, 0], BiomeId::AlpineSnowPeaks);
        let acx = ax.div_euclid(CHUNK_SIZE as i64) as i32;
        let acz = az.div_euclid(CHUNK_SIZE as i64) as i32;
        let mut alpine_snow = 0usize;
        let mut alpine_granite = 0usize;
        for cy in 1..=3 {
            let ch = generator.generate_chunk(ChunkPos::new(acx, cy, acz));
            let cbx = acx as i64 * CHUNK_SIZE as i64;
            let cbz = acz as i64 * CHUNK_SIZE as i64;
            for z in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    if generator.sample_biome(cbx + x as i64, cbz + z as i64)
                        != BiomeId::AlpineSnowPeaks
                    {
                        continue;
                    }
                    for y in 0..CHUNK_SIZE {
                        match ch.get(x, y, z) {
                            VoxelId::SNOW | VoxelId::SNOW_CAP => alpine_snow += 1,
                            VoxelId::GRANITE => alpine_granite += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
        assert!(
            alpine_snow > 1500,
            "AlpineSnowPeaks should blanket slopes & peaks in abundant SNOW/SNOW_CAP (found {alpine_snow})"
        );
        assert_eq!(
            alpine_granite, 0,
            "AlpineSnowPeaks cliffs must use cool SLATE/LIMESTONE/GLACIER_ICE instead of warm brown GRANITE"
        );

        println!(
            "Wave 3 audit verified: aetherium_sky_cy3={ae_sky_ms:.3} ms | umbra_cy_m2={um_deep_ms:.2} ms | outpost_leaves={outpost_encroaching_leaves} | alpine_snow={alpine_snow} (granite={alpine_granite})"
        );
    }

    #[test]
    fn umbra_portal_shrine_central_walkway_unblocked_and_outpost_front_patio_visible() {
        for &seed in &[2026u64, 42u64] {
            let generator = BaselineGenerator::new(seed);
            let sample_world = |wx: i64, wy: i64, wz: i64| -> VoxelId {
                let chx = wx.div_euclid(CHUNK_SIZE as i64) as i32;
                let chy = wy.div_euclid(CHUNK_SIZE as i64) as i32;
                let chz = wz.div_euclid(CHUNK_SIZE as i64) as i32;
                let chunk = generator.generate_chunk(ChunkPos::new(chx, chy, chz));
                chunk.get(
                    (wx - chx as i64 * CHUNK_SIZE as i64) as usize,
                    (wy - chy as i64 * CHUNK_SIZE as i64) as usize,
                    (wz - chz as i64 * CHUNK_SIZE as i64) as usize,
                )
            };

            // 1. Overworld Umbra Portal Shrine: central `dx = 0` cyan-rune walkway straight into PORTAL_UMBRA_CORE is clear!
            let ux = structures::SPAWN_UMBRA_PORTAL_POS[0];
            let uz = structures::SPAWN_UMBRA_PORTAL_POS[1];
            let u_ground = biomes::evaluate_surface_height(seed, ux, uz).max(SEA_LEVEL + 3);

            // Central portal core exists at `dx = 0, dz = 0`
            assert_eq!(sample_world(ux, u_ground + 2, uz), VoxelId::PORTAL_UMBRA_CORE);
            assert_eq!(sample_world(ux, u_ground + 3, uz), VoxelId::PORTAL_UMBRA_CORE);

            // Both north (`dz = -7..=-1`) and south (`dz = 1..=7`) approaches along `dx = 0` have 100% unobstructed headroom
            for dz in (-7i64..=-1).chain(1i64..=7) {
                let clear_start_y = if dz.abs() >= 6 { u_ground + 2 } else { u_ground + 1 };
                for wy in clear_start_y..=(u_ground + 5) {
                    let v = sample_world(ux, wy, uz + dz);
                    assert_eq!(
                        v,
                        VoxelId::AIR,
                        "seed {seed}: Umbra Portal Shrine approach blocked at (dx=0, dy={}, dz={dz}) by {v:?}",
                        wy - u_ground
                    );
                }
            }
            // Off-axis crystal pillars cleanly flank the entryways at `(±3, ±6)` and `(±6, 0)`
            for &(qx, qz) in &[(-6, 0), (6, 0), (-3, -6), (3, -6), (-3, 6), (3, 6)] {
                assert_eq!(
                    sample_world(ux + qx, u_ground + 2, uz + qz),
                    VoxelId::UMBRA_CRYSTAL,
                    "seed {seed}: expected UMBRA_CRYSTAL spike at ({qx}, {qz})"
                );
                assert_eq!(
                    sample_world(ux + qx, u_ground + 3, uz + qz),
                    VoxelId::UMBRA_CRYSTAL
                );
            }

            // 2. Explorer's Outpost: outdoor CAMPFIRE, WOOD_CRATE, BOOKSHELF & seating clearly sit on the sunlit front meadow edge!
            let ox = structures::SPAWN_OUTPOST_POS[0];
            let oz = structures::SPAWN_OUTPOST_POS[1];
            let o_ground = biomes::evaluate_surface_height(seed, ox, oz).max(SEA_LEVEL + 2);

            // Campfire sits on the sunlit front-east meadow patio (`dz = +6`, well in front of the `dz = +4` south facade)
            let fire_x = ox + 5;
            let fire_z = oz + 6;
            assert_eq!(sample_world(fire_x, o_ground + 1, fire_z), VoxelId::CAMPFIRE);
            assert!(
                matches!(
                    sample_world(fire_x, o_ground, fire_z),
                    VoxelId::COBBLESTONE | VoxelId::STONE_BRICKS
                ),
                "Outpost campfire must rest solidly on the front stone patio"
            );

            // Direct sunlit sky column above campfire & outdoor seating (no roof overhang or buried slope!)
            for wy in (o_ground + 2)..=(o_ground + 14) {
                assert_eq!(
                    sample_world(fire_x, wy, fire_z),
                    VoxelId::AIR,
                    "seed {seed}: Outpost campfire sky column obstructed at y={wy}"
                );
            }

            // Seating (`OAK_LOG`), outdoor `WOOD_CRATE` & sheltered `BOOKSHELF` are present on the patio
            assert_eq!(sample_world(ox + 6, o_ground + 1, oz + 4), VoxelId::OAK_LOG);
            assert_eq!(sample_world(ox + 7, o_ground + 1, oz + 4), VoxelId::OAK_LOG);
            assert_eq!(sample_world(ox + 3, o_ground + 1, oz + 6), VoxelId::OAK_LOG);
            assert_eq!(sample_world(ox + 6, o_ground + 1, oz + 2), VoxelId::WOOD_CRATE);
            assert_eq!(sample_world(ox - 3, o_ground + 1, oz + 5), VoxelId::WOOD_CRATE);
            assert_eq!(sample_world(ox + 5, o_ground + 1, oz + 3), VoxelId::BOOKSHELF);

            // Front & SE meadow edge immediately facing the campfire (`dx = 4..=8, dz = 7..=9`) MUST NOT be buried in a slope or wall!
            for dz in 7i64..=9 {
                for dx in 4i64..=8 {
                    let v = sample_world(ox + dx, o_ground + 1, oz + dz);
                    assert!(
                        v.is_passable(),
                        "seed {seed}: front meadow sightline to Outpost campfire blocked at (dx={dx}, dz={dz}, y={}) by {v:?}",
                        o_ground + 1
                    );
                }
            }
        }
    }

    #[test]
    fn v5_cathedral_birches_gnarled_elders_crater_lake_abbey_and_mossy_arches() {
        let generator = BaselineGenerator::new(2026);
        let mut chunk_cache: std::collections::HashMap<ChunkPos, Chunk64> =
            std::collections::HashMap::new();
        let mut sample_world = |wx: i64, wy: i64, wz: i64| -> VoxelId {
            let pos = ChunkPos::new(
                wx.div_euclid(CHUNK_SIZE as i64) as i32,
                wy.div_euclid(CHUNK_SIZE as i64) as i32,
                wz.div_euclid(CHUNK_SIZE as i64) as i32,
            );
            let chunk = chunk_cache
                .entry(pos)
                .or_insert_with(|| generator.generate_chunk(pos));
            chunk.get(
                (wx - pos.0.x as i64 * CHUNK_SIZE as i64) as usize,
                (wy - pos.0.y as i64 * CHUNK_SIZE as i64) as usize,
                (wz - pos.0.z as i64 * CHUNK_SIZE as i64) as usize,
            )
        };

        // 1. Tall Slender Cathedral Birches (>= 22 blocks tall + weathered OAK_LOG lower bark base + sunlit plumes!)
        let mut tall_cathedral_birches = 0usize;
        let mut max_birch_trunk_h = 0i64;
        let mut dappled_autumn_floor = 0usize;
        let mut fern_count = 0usize;
        let mut bluebell_count = 0usize;
        for wz in 0i64..64 {
            for wx in 0i64..64 {
                let col = evaluate_column(2026, wx, wz);
                let ground_v = sample_world(wx, col.height, wz);
                if matches!(ground_v, VoxelId::GRASS_AUTUMN | VoxelId::PODZOL) {
                    dappled_autumn_floor += 1;
                }
                match sample_world(wx, col.height + 1, wz) {
                    VoxelId::FERN => fern_count += 1,
                    VoxelId::WILDFLOWER_BLUE => bluebell_count += 1,
                    _ => {}
                }
                // Check for a weathered dark OAK_LOG lower base transitioning upward into tall BIRCH_LOG column!
                if sample_world(wx, col.height + 1, wz) == VoxelId::OAK_LOG
                    && sample_world(wx, col.height + 2, wz) == VoxelId::OAK_LOG
                {
                    let mut top_birch_dy = 0i64;
                    let mut birch_logs = 0usize;
                    for dy in 3i64..=42 {
                        let wy = col.height + dy;
                        let mut found_here = false;
                        for oz in -2i64..=2 {
                            for ox in -2i64..=2 {
                                if sample_world(wx + ox, wy, wz + oz) == VoxelId::BIRCH_LOG {
                                    found_here = true;
                                }
                            }
                        }
                        if found_here {
                            birch_logs += 1;
                            top_birch_dy = dy;
                        }
                    }
                    if birch_logs >= 18 && top_birch_dy >= 22 {
                        tall_cathedral_birches += 1;
                        max_birch_trunk_h = max_birch_trunk_h.max(top_birch_dy);
                    }
                }
            }
        }
        assert!(
            tall_cathedral_birches >= 3,
            "BirchWhisperForest must grow tall >=22m cathedral birches with dark OAK_LOG bases (found {tall_cathedral_birches}, max_h={max_birch_trunk_h})"
        );
        assert!(
            dappled_autumn_floor > 400,
            "BirchWhisperForest floor should feature dappled GRASS_AUTUMN/PODZOL leaf litter (found {dappled_autumn_floor})"
        );
        assert!(
            fern_count > 120 && bluebell_count > 40,
            "BirchWhisperForest should feature rich FERN ({fern_count}) & WILDFLOWER_BLUE ({bluebell_count}) drifts"
        );
        assert!(
            flora::max_flora_height_for_biome(BiomeId::BirchWhisperForest) >= 44
                && flora::max_flora_height_for_biome(BiomeId::GoldenAutumnWoodland) >= 44,
            "max_flora_height_for_biome must cover 22–38m cathedral birches + crowns without vertical chunk clipping"
        );

        // 2. Monumental Gnarled Ancient Oak (`SPAWN_ELDER_GROVE_POS`) & Pale Elder Birch (`SPAWN_ELDER_BIRCH_POS`)
        for &(ex, ez, expected_log, label) in &[
            (SPAWN_ELDER_GROVE_POS[0], SPAWN_ELDER_GROVE_POS[1], VoxelId::OAK_LOG, "Gnarled Ancient Oak"),
            (SPAWN_ELDER_BIRCH_POS[0], SPAWN_ELDER_BIRCH_POS[1], VoxelId::BIRCH_LOG, "Pale Elder Birch"),
        ] {
            let ey = evaluate_surface_height(2026, ex, ez);
            let mut max_bough_radius_sq = 0i64;
            let mut max_bough_y = 0i64;
            let mut bough_voxels = 0usize;
            let mut canopy_leaves = 0usize;
            for dy in 1i64..=28 {
                for dz in -15i64..=15 {
                    for dx in -15i64..=15 {
                        let v = sample_world(ex + dx, ey + dy, ez + dz);
                        if v == expected_log {
                            bough_voxels += 1;
                            if dy >= 6 {
                                max_bough_radius_sq = max_bough_radius_sq.max(dx * dx + dz * dz);
                                max_bough_y = max_bough_y.max(dy);
                            }
                        } else if v.is_tree_leaves() {
                            canopy_leaves += 1;
                        }
                    }
                }
            }
            assert!(
                bough_voxels >= 80 && max_bough_radius_sq >= 49 && max_bough_y >= 11,
                "{label} at ({ex}, {ez}) must have wide arching crooked boughs (voxels={bough_voxels}, max_r={}, max_y={max_bough_y})",
                (max_bough_radius_sq as f32).sqrt()
            );
            assert!(
                canopy_leaves >= 400,
                "{label} at ({ex}, {ez}) must carry a broad airy sunlit canopy (leaves={canopy_leaves})"
            );
        }

        // 3. Forested Amphitheater Crater Lake (`SPAWN_CRATER_LAKE_POS`) + 2 Wooded Islets + Stepped White-Sand Shores + SIMD parity!
        let [lx, lz] = SPAWN_CRATER_LAKE_POS;
        let mut deep_water_cols = 0usize;
        let mut white_sand_shore = 0usize;
        let mut white_sand_bed = 0usize;
        for dz in -44i64..=44 {
            // Verify SIMD evaluate_columns_x8 matches scalar evaluate_column right across the Crater Lake!
            for dx0 in (-40i64..=40).step_by(8) {
                let batch = evaluate_columns_x8(2026, lx + dx0, lz + dz);
                for (lane, simd_col) in batch.iter().enumerate() {
                    let sc = evaluate_column(2026, lx + dx0 + lane as i64, lz + dz);
                    assert_eq!(
                        simd_col.height, sc.height,
                        "Crater Lake SIMD/scalar height parity mismatch at ({}, {})",
                        lx + dx0 + lane as i64,
                        lz + dz
                    );
                }
            }
            for dx in -44i64..=44 {
                let wx = lx + dx;
                let wz = lz + dz;
                let col = evaluate_column(2026, wx, wz);
                if col.height <= SEA_LEVEL - 8 && sample_world(wx, SEA_LEVEL, wz) == VoxelId::WATER {
                    deep_water_cols += 1;
                }
                if col.height < SEA_LEVEL && sample_world(wx, col.height, wz) == VoxelId::WHITE_SAND {
                    white_sand_bed += 1;
                }
                if (SEA_LEVEL..=SEA_LEVEL + 3).contains(&col.height)
                    && matches!(sample_world(wx, col.height, wz), VoxelId::WHITE_SAND | VoxelId::SAND)
                {
                    white_sand_shore += 1;
                }
            }
        }
        assert!(deep_water_cols > 400, "Amphitheater Crater Lake must have a deep sapphire basin (cols={deep_water_cols})");
        assert!(white_sand_bed > 250, "Amphitheater Crater Lake must have luminous WHITE_SAND turquoise shallows (cols={white_sand_bed})");
        assert!(white_sand_shore > 300, "Amphitheater Crater Lake must feature stepped WHITE_SAND/SAND beaches (cols={white_sand_shore})");

        // Verify BOTH wooded islets rise cleanly out of the lake with trees crowning them!
        for (idx, &[ix, iz]) in SPAWN_CRATER_LAKE_ISLETS.iter().enumerate() {
            let ih = evaluate_surface_height(2026, ix, iz);
            assert!(
                ih >= SEA_LEVEL + 2,
                "Crater Lake Islet {} at ({ix}, {iz}) must rise cleanly above SEA_LEVEL (got h={ih})",
                idx + 1
            );
            let mut islet_logs = 0usize;
            for dy in 1i64..=24 {
                for dz in -4i64..=4 {
                    for dx in -4i64..=4 {
                        if matches!(
                            sample_world(ix + dx, ih + dy, iz + dz),
                            VoxelId::BIRCH_LOG | VoxelId::OAK_LOG
                        ) {
                            islet_logs += 1;
                        }
                    }
                }
            }
            assert!(
                islet_logs >= 12,
                "Crater Lake Islet {} at ({ix}, {iz}) must be crowned with woodland trees (logs={islet_logs})",
                idx + 1
            );
        }

        // 4. Grand Lakeside Stone Abbey (`SPAWN_ABBEY_POS`) + Bell Tower + Stained Glass + Pier + Zero Roof Clipping!
        let [ax, az] = SPAWN_ABBEY_POS;
        let a_ground = evaluate_surface_height(2026, ax, az).clamp(SEA_LEVEL + 6, SEA_LEVEL + 20);
        let mut abbey_counts: std::collections::HashMap<VoxelId, usize> =
            std::collections::HashMap::new();
        let mut abbey_max_y = 0i64;
        let mut abbey_clipping_leaves = 0usize;
        for dy in 0i64..=38 {
            let wy = a_ground + dy;
            for dz in -15i64..=14 {
                for dx in -35i64..=15 {
                    let v = sample_world(ax + dx, wy, az + dz);
                    if !v.is_air() {
                        *abbey_counts.entry(v).or_insert(0) += 1;
                        if matches!(
                            v,
                            VoxelId::STONE_BRICKS
                                | VoxelId::SLATE
                                | VoxelId::GOLD_TEMPLE_BRICK
                                | VoxelId::GLOW_RUNE_GOLD
                        ) {
                            abbey_max_y = abbey_max_y.max(wy);
                        }
                        if v.is_tree_leaves() && (-14..=14).contains(&dx) && (-14..=13).contains(&dz) {
                            abbey_clipping_leaves += 1;
                        }
                    }
                }
            }
        }
        for required in [
            VoxelId::STONE_BRICKS,
            VoxelId::CHISELED_STONE,
            VoxelId::CRACKED_BRICKS,
            VoxelId::ANCIENT_PILLAR,
            VoxelId::COBBLESTONE,
            VoxelId::STAINED_GLASS_AMBER,
            VoxelId::STAINED_GLASS_CYAN,
            VoxelId::GLASS,
            VoxelId::SLATE,
            VoxelId::REDWOOD_PLANKS,
            VoxelId::OAK_PLANKS,
            VoxelId::MARBLE,
            VoxelId::BOOKSHELF,
            VoxelId::WOOD_CRATE,
            VoxelId::LANTERN_WARM,
            VoxelId::GOLD_TEMPLE_BRICK,
            VoxelId::GLOW_RUNE_GOLD,
            VoxelId::BRAZIER_FIRE,
            VoxelId::CAMPFIRE,
        ] {
            assert!(
                abbey_counts.get(&required).copied().unwrap_or(0) > 0,
                "Grand Lakeside Stone Abbey must include handcrafted block {required:?}"
            );
        }
        assert!(
            abbey_max_y >= a_ground + 34,
            "Abbey Bell Tower spire must soar >=34 blocks above ground (got +{})",
            abbey_max_y - a_ground
        );
        assert_eq!(
            abbey_clipping_leaves, 0,
            "Zero tree leaves should clip through the Grand Lakeside Stone Abbey roof/cloister"
        );
        // Verify wooden lakeside pier deck sits cleanly over Crater Lake water at `dx = -32`!
        assert!(
            matches!(
                sample_world(ax - 32, SEA_LEVEL + 1, az),
                VoxelId::OAK_PLANKS | VoxelId::BIRCH_PLANKS | VoxelId::REDWOOD_PLANKS
            ),
            "Abbey wooden lakeside pier must extend to the water at (ax-32, SEA_LEVEL+1, az)"
        );
        assert_eq!(
            sample_world(ax - 32, SEA_LEVEL, az),
            VoxelId::WATER,
            "Abbey wooden lakeside pier must hover directly over Crater Lake water"
        );

        // 5. Weathered Mossy Standing-Arch Ruin (`SPAWN_MOSSY_ARCH_POS`)
        let [mx, mz] = SPAWN_MOSSY_ARCH_POS;
        let mg = evaluate_surface_height(2026, mx, mz);
        let mut ruin_stones = 0usize;
        for dy in 1i64..=10 {
            for dz in -4i64..=4 {
                for dx in -4i64..=4 {
                    if matches!(
                        sample_world(mx + dx, mg + dy, mz + dz),
                        VoxelId::RUIN_BRICK
                            | VoxelId::MOSS_STONE
                            | VoxelId::CRACKED_BRICKS
                            | VoxelId::STONE_BRICKS
                            | VoxelId::ANCIENT_PILLAR
                    ) {
                        ruin_stones += 1;
                    }
                }
            }
        }
        assert!(
            ruin_stones >= 35 && sample_world(mx, mg + 2, mz).is_air(),
            "Mossy Standing-Arch Ruin at ({mx}, {mz}) must have weathered stone masonry ({ruin_stones}) with open pointed arch center"
        );
    }
}
