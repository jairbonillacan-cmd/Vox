//! 24 distinct art-directed biomes mapped in a continuous 5D climate space
//! (`temperature`, `moisture`, `continentalness`, `erosion`, `weirdness`)
//! upgraded to monumental `0..256` (`SEA_LEVEL = 44`) non-flat geomorphology:
//! - Winding carved ribbon rivers & intimate mossy forest creeks
//! - Sheer stratified coastal cliffs, hollow sea arches & flat-topped offshore sea stacks
//! - 120–198m stratified karst pillars with recessed cliff-top turquoise pools & waterfalls
//! - Sweeping contour-terraced crimson badlands
//! - Amphitheater crater lakes ringed by white beaches & sheer chalk promontories
//! - Soaring 160–218m alpine snow peaks & glacial ridges

use serde::{Deserialize, Serialize};
use vox_core::BiomeId;
use vox_voxel::VoxelId;
use wide::{CmpLt, f32x8};

use crate::SEA_LEVEL;
use crate::noise::{
    continentalness_to_elevation, domain_warp_2d, domain_warp_2d_x8, erosion_to_roughness, fbm_2d,
    fbm_2d_x8, hash_to_unit_f32, lerp, lerp_x8, peaks_to_spire_factor, ridged_2d, ridged_2d_x8,
    sample_river_network, sample_river_network_x8, simplex_2d, simplex_2d_x8, smoothstep,
    smoothstep_x8, stepped_terrace, worley_2d, worley_2d_vec,
};

/// Scenic Forested Amphitheater Crater Lake center (`~58`-block crescent bay with 2 wooded islets & white-sand shelves).
pub const SPAWN_CRATER_LAKE_POS: [i64; 2] = [-104, 72];
/// Centers of the two picturesque rocky/sandy wooded islets inside the Spawn Amphitheater Crater Lake.
pub const SPAWN_CRATER_LAKE_ISLETS: [[i64; 2]; 2] = [[-96, 67], [-88, 76]];
/// Grand Lakeside Stone Abbey bluff center overlooking the eastern bay of the Amphitheater Crater Lake.
const ABBEY_BLUFF_POS: [f32; 2] = [-46.0, 86.0];

/// 5-dimensional continuous climate vector (all axes in `[-1.0, 1.0]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Climate5D {
    pub temperature: f32,
    pub moisture: f32,
    pub continentalness: f32,
    pub erosion: f32,
    pub weirdness: f32,
}

impl Climate5D {
    #[inline]
    pub const fn as_array(self) -> [f32; 5] {
        [
            self.temperature,
            self.moisture,
            self.continentalness,
            self.erosion,
            self.weirdness,
        ]
    }
}

/// Subterranean cave & cavern carving architecture for each biome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaveStyle {
    /// Winding limestone/slate tunnels with scattered cyan bioluminescent fungi.
    Standard,
    /// Volcanic lava tubes and magma-lined glowing fissures.
    Volcanic,
    /// Open vertical karst sinkholes descending into amethyst crystal vaults.
    CrystalKarst,
    /// Sea-level natural coastal arches and tidal grottos carved through cliffs.
    SeaArches,
    /// Massive angular subterranean cathedral vaults with pools and glowing fungi.
    AbyssGrotto,
    /// Glacial ice caves lined with packed & translucent glacier ice.
    Glacial,
}

/// Complete material, flora density, atmosphere, and cavern definition for a biome.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiomePalette {
    pub biome: BiomeId,
    pub surface: VoxelId,
    pub surface_alt: VoxelId,
    pub subsurface: VoxelId,
    pub cliff_primary: VoxelId,
    pub cliff_secondary: VoxelId,
    pub deep_stone: VoxelId,
    pub underwater_bed: VoxelId,
    pub shore: VoxelId,
    pub water: VoxelId,
    pub tree_density: f32,
    pub flora_density: f32,
    pub ambient_fog_tint: [f32; 3],
    pub cave_style: CaveStyle,
}

/// Top-3 weighted biome blend at a world `(wx, wz)` column for smooth elevation transitions.
#[derive(Debug, Clone, Copy)]
pub struct BiomeBlend {
    pub primary: BiomeId,
    pub biomes: [BiomeId; 3],
    pub weights: [f32; 3],
    pub climate: Climate5D,
}

/// Evaluated column parameters passed into chunk voxel filling & flora placement.
#[derive(Debug, Clone, Copy)]
pub struct ColumnSample {
    pub height: i64,
    pub biome: BiomeId,
    pub secondary_biome: BiomeId,
    pub primary_weight: f32,
    pub water_level: i64,
    pub voronoi_f1: f32,
    pub voronoi_edge: f32,
    pub voronoi_cell: u64,
    pub oasis_factor: f32,
    /// `0.0..=1.0`: river/creek channel carving intensity (`> 0.35` = water bed, `0.05..0.35` = mossy bank).
    pub river_factor: f32,
    /// `> 0`: surface Y of an elevated turquoise cliff-top mountain pool (Karst / Sky Pillars).
    pub cliff_pool_level: i64,
    /// `> 0`: top Y of a cascading sheer-cliff waterfall curtain flowing down from a cliff-top pool.
    pub waterfall_top: i64,
    /// `0.0..=1.0`: cylindrical flat-topped offshore sea stack intensity (`CoastalSeaArches` / `ChalkWhiteCliffs`).
    pub sea_stack_factor: f32,
    /// `0.0..=1.0`: sheer chalk cliff promontory factor around amphitheater crater lakes (`BioluminescentMushroomForest`).
    pub crater_cliff_factor: f32,
    /// `0.0..=1.0`: stepped white-sand beach & turquoise shallow basin factor around the Spawn Amphitheater Crater Lake.
    pub lake_shore_factor: f32,
    pub climate: Climate5D,
}

/// Conservative upper bound on terrain + flora Y height for each biome (used for `<0.05ms` empty-sky chunk culling).
#[inline]
pub const fn max_possible_biome_y(biome: BiomeId) -> i64 {
    match biome {
        BiomeId::AlpineSnowPeaks => 298,
        BiomeId::ShatteredSkyPillars => 268,
        BiomeId::CrystalKarstHighlands => 256,
        BiomeId::AncientRedwoodCanopy => 236,
        BiomeId::MistyPineTaiga => 206,
        BiomeId::VolcanicBasaltCaldera => 186,
        BiomeId::GoldenAutumnWoodland => 184,
        BiomeId::StratifiedRedCanyon => 180,
        BiomeId::LushMossyJungle => 182,
        BiomeId::AncientAqueductValley => 178,
        BiomeId::FrozenIceSpires => 176,
        BiomeId::BirchWhisperForest => 172,
        BiomeId::LavenderHighlandMeadows => 172,
        BiomeId::EmeraldBambooValley => 172,
        BiomeId::BioluminescentMushroomForest => 170,
        BiomeId::BioluminescentAbyssGrotto => 170,
        BiomeId::CherryBlossomSanctuary => 158,
        BiomeId::SunlitSavannaPlateau => 156,
        BiomeId::ChalkWhiteCliffs => 150,
        BiomeId::CoastalSeaArches => 150,
        BiomeId::ObsidianAshWastes => 148,
        BiomeId::GoldenSandDunes => 148,
        BiomeId::SunkenCypressSwamp => 100,
        BiomeId::TurquoiseCoralAtoll => 96,
    }
}

/// Climate centroid + power-diagram radius bias so all 24 biomes stay naturally balanced
/// across every world seed (~2%–7% natural area coverage each).
#[derive(Debug, Clone, Copy)]
struct BiomeCentroid {
    biome: BiomeId,
    /// `[temperature, moisture, continentalness, erosion, weirdness]`
    center: [f32; 5],
    /// Slight power-diagram bias (higher = slightly larger climate territory).
    bias: f32,
}

const BIOME_CENTROIDS: [BiomeCentroid; BiomeId::COUNT] = [
    BiomeCentroid {
        biome: BiomeId::BirchWhisperForest,
        center: [0.06, 0.20, 0.14, 0.42, -0.34],
        bias: 0.04,
    },
    BiomeCentroid {
        biome: BiomeId::GoldenAutumnWoodland,
        center: [-0.20, -0.22, 0.28, 0.46, -0.44],
        bias: 0.06,
    },
    BiomeCentroid {
        biome: BiomeId::AncientRedwoodCanopy,
        center: [-0.26, 0.56, 0.44, 0.04, -0.24],
        bias: 0.09,
    },
    BiomeCentroid {
        biome: BiomeId::MistyPineTaiga,
        center: [-0.58, 0.36, 0.22, 0.22, -0.38],
        bias: 0.09,
    },
    BiomeCentroid {
        biome: BiomeId::CherryBlossomSanctuary,
        center: [0.22, 0.34, 0.16, 0.52, 0.34],
        bias: 0.08,
    },
    BiomeCentroid {
        biome: BiomeId::EmeraldBambooValley,
        center: [0.42, 0.62, 0.26, -0.18, 0.26],
        bias: 0.10,
    },
    BiomeCentroid {
        biome: BiomeId::LushMossyJungle,
        center: [0.64, 0.66, 0.12, -0.06, -0.28],
        bias: 0.14,
    },
    BiomeCentroid {
        biome: BiomeId::LavenderHighlandMeadows,
        center: [0.04, -0.24, 0.58, 0.48, 0.34],
        bias: 0.10,
    },
    BiomeCentroid {
        biome: BiomeId::SunlitSavannaPlateau,
        center: [0.56, -0.26, 0.36, 0.56, -0.24],
        bias: 0.10,
    },
    BiomeCentroid {
        biome: BiomeId::StratifiedRedCanyon,
        center: [0.54, -0.60, 0.42, -0.44, 0.10],
        bias: 0.14,
    },
    BiomeCentroid {
        biome: BiomeId::GoldenSandDunes,
        center: [0.72, -0.64, 0.02, 0.44, -0.12],
        bias: 0.16,
    },
    BiomeCentroid {
        biome: BiomeId::CoastalSeaArches,
        center: [-0.04, 0.16, -0.76, -0.38, -0.08],
        bias: 0.11,
    },
    BiomeCentroid {
        biome: BiomeId::TurquoiseCoralAtoll,
        center: [0.52, 0.38, -0.74, 0.26, 0.12],
        bias: 0.15,
    },
    BiomeCentroid {
        biome: BiomeId::AlpineSnowPeaks,
        center: [-0.66, 0.02, 0.46, -0.50, -0.10],
        bias: 0.13,
    },
    BiomeCentroid {
        biome: BiomeId::FrozenIceSpires,
        center: [-0.74, 0.26, 0.08, 0.34, 0.42],
        bias: 0.14,
    },
    BiomeCentroid {
        biome: BiomeId::VolcanicBasaltCaldera,
        center: [0.56, -0.22, 0.30, -0.34, 0.66],
        bias: 0.14,
    },
    BiomeCentroid {
        biome: BiomeId::ObsidianAshWastes,
        center: [0.34, -0.58, 0.14, 0.24, 0.68],
        bias: 0.14,
    },
    BiomeCentroid {
        biome: BiomeId::BioluminescentMushroomForest,
        center: [-0.18, 0.56, 0.06, 0.26, 0.68],
        bias: 0.14,
    },
    BiomeCentroid {
        biome: BiomeId::CrystalKarstHighlands,
        center: [0.06, 0.02, 0.54, -0.44, 0.64],
        bias: 0.13,
    },
    BiomeCentroid {
        biome: BiomeId::SunkenCypressSwamp,
        center: [0.28, 0.72, -0.30, 0.46, -0.12],
        bias: 0.12,
    },
    BiomeCentroid {
        biome: BiomeId::ChalkWhiteCliffs,
        center: [-0.22, -0.22, -0.72, 0.40, -0.26],
        bias: 0.13,
    },
    BiomeCentroid {
        biome: BiomeId::ShatteredSkyPillars,
        center: [-0.14, -0.22, 0.62, -0.64, 0.12],
        bias: 0.14,
    },
    BiomeCentroid {
        biome: BiomeId::AncientAqueductValley,
        center: [0.24, -0.04, -0.14, 0.16, -0.68],
        bias: 0.08,
    },
    BiomeCentroid {
        biome: BiomeId::BioluminescentAbyssGrotto,
        center: [-0.36, 0.26, 0.14, -0.58, 0.58],
        bias: 0.14,
    },
];

/// Returns the complete art-directed palette for any of the 24 biomes.
pub const fn palette_for_biome(biome: BiomeId) -> BiomePalette {
    match biome {
        BiomeId::BirchWhisperForest => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::GRASS_TAIGA,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::MOSS_STONE,
            shore: VoxelId::MOSS_STONE,
            water: VoxelId::WATER,
            tree_density: 0.68,
            flora_density: 0.30,
            ambient_fog_tint: [0.72, 0.85, 0.96],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::GoldenAutumnWoodland => BiomePalette {
            biome,
            surface: VoxelId::GRASS_AUTUMN,
            surface_alt: VoxelId::PODZOL,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::GRANITE,
            cliff_secondary: VoxelId::STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.70,
            flora_density: 0.26,
            ambient_fog_tint: [0.92, 0.80, 0.64],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::AncientRedwoodCanopy => BiomePalette {
            biome,
            surface: VoxelId::PODZOL,
            surface_alt: VoxelId::GRASS_TAIGA,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::GRANITE,
            cliff_secondary: VoxelId::MOSS_STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::MUD,
            shore: VoxelId::MOSS_STONE,
            water: VoxelId::WATER,
            tree_density: 0.76,
            flora_density: 0.34,
            ambient_fog_tint: [0.58, 0.70, 0.62],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::MistyPineTaiga => BiomePalette {
            biome,
            surface: VoxelId::GRASS_TAIGA,
            surface_alt: VoxelId::PODZOL,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::MOSS_STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::SLATE,
            shore: VoxelId::MOSS_STONE,
            water: VoxelId::WATER,
            tree_density: 0.68,
            flora_density: 0.24,
            ambient_fog_tint: [0.66, 0.76, 0.82],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::CherryBlossomSanctuary => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::GRASS_LUSH,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::MOSS_STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::WHITE_SAND,
            water: VoxelId::WATER,
            tree_density: 0.60,
            flora_density: 0.34,
            ambient_fog_tint: [0.96, 0.84, 0.90],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::EmeraldBambooValley => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::PODZOL,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::MOSS_STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::MOSS_STONE,
            water: VoxelId::WATER,
            tree_density: 0.84,
            flora_density: 0.30,
            ambient_fog_tint: [0.65, 0.86, 0.72],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::LushMossyJungle => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::MOSS_STONE,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::MOSS_STONE,
            cliff_secondary: VoxelId::STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::MUD,
            shore: VoxelId::MOSS_STONE,
            water: VoxelId::WATER,
            tree_density: 0.82,
            flora_density: 0.36,
            ambient_fog_tint: [0.52, 0.78, 0.58],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::LavenderHighlandMeadows => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LAVENDER,
            surface_alt: VoxelId::GRASS_LUSH,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.20,
            flora_density: 0.55,
            ambient_fog_tint: [0.80, 0.74, 0.94],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::SunlitSavannaPlateau => BiomePalette {
            biome,
            surface: VoxelId::GRASS_SAVANNA,
            surface_alt: VoxelId::SANDSTONE,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::TERRACOTTA_OCHRE,
            cliff_secondary: VoxelId::SANDSTONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.30,
            flora_density: 0.20,
            ambient_fog_tint: [0.95, 0.86, 0.66],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::StratifiedRedCanyon => BiomePalette {
            biome,
            surface: VoxelId::TERRACOTTA_RED,
            surface_alt: VoxelId::RED_SAND,
            subsurface: VoxelId::RED_SANDSTONE,
            cliff_primary: VoxelId::TERRACOTTA_RED,
            cliff_secondary: VoxelId::TERRACOTTA_ORANGE,
            deep_stone: VoxelId::RED_SANDSTONE,
            underwater_bed: VoxelId::RED_SAND,
            shore: VoxelId::RED_SAND,
            water: VoxelId::WATER,
            tree_density: 0.05,
            flora_density: 0.06,
            ambient_fog_tint: [0.92, 0.64, 0.46],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::GoldenSandDunes => BiomePalette {
            biome,
            surface: VoxelId::SAND,
            surface_alt: VoxelId::SANDSTONE,
            subsurface: VoxelId::SAND,
            cliff_primary: VoxelId::SANDSTONE,
            cliff_secondary: VoxelId::TERRACOTTA_OCHRE,
            deep_stone: VoxelId::SANDSTONE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.18,
            flora_density: 0.05,
            ambient_fog_tint: [0.96, 0.87, 0.68],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::CoastalSeaArches => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::GRASS_AUTUMN,
            subsurface: VoxelId::LIMESTONE,
            cliff_primary: VoxelId::CHALK,
            cliff_secondary: VoxelId::SLATE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::WHITE_SAND,
            water: VoxelId::WATER,
            tree_density: 0.44,
            flora_density: 0.22,
            ambient_fog_tint: [0.66, 0.80, 0.88],
            cave_style: CaveStyle::SeaArches,
        },
        BiomeId::TurquoiseCoralAtoll => BiomePalette {
            biome,
            surface: VoxelId::WHITE_SAND,
            surface_alt: VoxelId::SAND,
            subsurface: VoxelId::LIMESTONE,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::WHITE_SAND,
            deep_stone: VoxelId::LIMESTONE,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::WHITE_SAND,
            water: VoxelId::WATER,
            tree_density: 0.36,
            flora_density: 0.40,
            ambient_fog_tint: [0.56, 0.88, 0.94],
            cave_style: CaveStyle::SeaArches,
        },
        BiomeId::AlpineSnowPeaks => BiomePalette {
            biome,
            surface: VoxelId::SNOW,
            surface_alt: VoxelId::SNOW_CAP,
            subsurface: VoxelId::SLATE,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::LIMESTONE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::SLATE,
            shore: VoxelId::SNOW,
            water: VoxelId::WATER,
            tree_density: 0.26,
            flora_density: 0.08,
            ambient_fog_tint: [0.80, 0.88, 0.96],
            cave_style: CaveStyle::Glacial,
        },
        BiomeId::FrozenIceSpires => BiomePalette {
            biome,
            surface: VoxelId::SNOW,
            surface_alt: VoxelId::PACKED_ICE,
            subsurface: VoxelId::PACKED_ICE,
            cliff_primary: VoxelId::GLACIER_ICE,
            cliff_secondary: VoxelId::PACKED_ICE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::PACKED_ICE,
            shore: VoxelId::PACKED_ICE,
            water: VoxelId::WATER,
            tree_density: 0.46,
            flora_density: 0.06,
            ambient_fog_tint: [0.74, 0.90, 0.98],
            cave_style: CaveStyle::Glacial,
        },
        BiomeId::VolcanicBasaltCaldera => BiomePalette {
            biome,
            surface: VoxelId::BASALT,
            surface_alt: VoxelId::ASH,
            subsurface: VoxelId::BASALT,
            cliff_primary: VoxelId::BASALT,
            cliff_secondary: VoxelId::OBSIDIAN,
            deep_stone: VoxelId::BASALT,
            underwater_bed: VoxelId::LAVA_MAGMA,
            shore: VoxelId::BASALT,
            water: VoxelId::LAVA_MAGMA,
            tree_density: 0.26,
            flora_density: 0.05,
            ambient_fog_tint: [0.42, 0.24, 0.20],
            cave_style: CaveStyle::Volcanic,
        },
        BiomeId::ObsidianAshWastes => BiomePalette {
            biome,
            surface: VoxelId::ASH,
            surface_alt: VoxelId::OBSIDIAN,
            subsurface: VoxelId::BASALT,
            cliff_primary: VoxelId::OBSIDIAN,
            cliff_secondary: VoxelId::BASALT,
            deep_stone: VoxelId::BASALT,
            underwater_bed: VoxelId::OBSIDIAN,
            shore: VoxelId::ASH,
            water: VoxelId::WATER,
            tree_density: 0.24,
            flora_density: 0.05,
            ambient_fog_tint: [0.28, 0.24, 0.32],
            cave_style: CaveStyle::Volcanic,
        },
        BiomeId::BioluminescentMushroomForest => BiomePalette {
            biome,
            surface: VoxelId::GRASS_SWAMP,
            surface_alt: VoxelId::GRASS_TAIGA,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::CHALK,
            cliff_secondary: VoxelId::LIMESTONE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::WHITE_SAND,
            water: VoxelId::WATER,
            tree_density: 0.72,
            flora_density: 0.34,
            ambient_fog_tint: [0.18, 0.44, 0.56],
            cave_style: CaveStyle::AbyssGrotto,
        },
        BiomeId::CrystalKarstHighlands => BiomePalette {
            biome,
            surface: VoxelId::GRASS_TAIGA,
            surface_alt: VoxelId::MOSS_STONE,
            subsurface: VoxelId::LIMESTONE,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::SLATE,
            deep_stone: VoxelId::LIMESTONE,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::LIMESTONE,
            water: VoxelId::WATER,
            tree_density: 0.42,
            flora_density: 0.20,
            ambient_fog_tint: [0.66, 0.58, 0.84],
            cave_style: CaveStyle::CrystalKarst,
        },
        BiomeId::SunkenCypressSwamp => BiomePalette {
            biome,
            surface: VoxelId::GRASS_SWAMP,
            surface_alt: VoxelId::MUD,
            subsurface: VoxelId::MUD,
            cliff_primary: VoxelId::MOSS_STONE,
            cliff_secondary: VoxelId::MUD,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::MUD,
            shore: VoxelId::MUD,
            water: VoxelId::SWAMP_WATER,
            tree_density: 0.62,
            flora_density: 0.34,
            ambient_fog_tint: [0.44, 0.56, 0.48],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::ChalkWhiteCliffs => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::GRASS_LUSH,
            subsurface: VoxelId::CHALK,
            cliff_primary: VoxelId::CHALK,
            cliff_secondary: VoxelId::SLATE,
            deep_stone: VoxelId::CHALK,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::WHITE_SAND,
            water: VoxelId::WATER,
            tree_density: 0.32,
            flora_density: 0.28,
            ambient_fog_tint: [0.84, 0.90, 0.95],
            cave_style: CaveStyle::SeaArches,
        },
        BiomeId::ShatteredSkyPillars => BiomePalette {
            biome,
            surface: VoxelId::GRASS_TAIGA,
            surface_alt: VoxelId::MOSS_STONE,
            subsurface: VoxelId::LIMESTONE,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::SLATE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::LIMESTONE,
            water: VoxelId::WATER,
            tree_density: 0.42,
            flora_density: 0.18,
            ambient_fog_tint: [0.70, 0.82, 0.92],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::AncientAqueductValley => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::GRASS_AUTUMN,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::MOSS_STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.44,
            flora_density: 0.26,
            ambient_fog_tint: [0.82, 0.86, 0.80],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::BioluminescentAbyssGrotto => BiomePalette {
            biome,
            surface: VoxelId::SLATE,
            surface_alt: VoxelId::MOSS_STONE,
            subsurface: VoxelId::BASALT,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::DARK_RUIN_BRICK,
            deep_stone: VoxelId::BASALT,
            underwater_bed: VoxelId::SLATE,
            shore: VoxelId::SLATE,
            water: VoxelId::WATER,
            tree_density: 0.48,
            flora_density: 0.28,
            ambient_fog_tint: [0.12, 0.34, 0.46],
            cave_style: CaveStyle::AbyssGrotto,
        },
    }
}

/// Stretches raw 2-octave simplex FBM (`[-0.85, 0.85]`) smoothly into `[-1.0, 1.0]`.
#[inline]
fn stretch_climate(raw: f32) -> f32 {
    (raw * 2.25).tanh()
}

/// 8-wide SIMD version of [`stretch_climate`] (`tanh(raw * 2.25)`).
#[inline]
fn stretch_climate_x8(raw: f32x8) -> f32x8 {
    let two_x = (raw * f32x8::splat(4.5))
        .fast_max(f32x8::splat(-12.0))
        .fast_min(f32x8::splat(12.0));
    let e2x = two_x.exp();
    (e2x - f32x8::ONE) / (e2x + f32x8::ONE)
}

/// Samples the continuous 5D climate field at world column `(wx, wz)`.
/// Wide continental macro scale (~450–800m cohesive regions) so every biome sweeps majestically
/// across the horizon while all 24 biomes remain naturally represented & `<1 ms` locatable.
#[inline]
pub fn sample_climate_5d(seed: u64, wx: i64, wz: i64) -> Climate5D {
    let fx = wx as f32;
    let fz = wz as f32;

    // Sweeping continental-scale domain warp for natural organic region borders.
    let warp_x = simplex_2d(fx * 0.000_68, fz * 0.000_68, seed ^ 0x41A3_0001) * 96.0;
    let warp_z = simplex_2d(fx * 0.000_68 + 47.3, fz * 0.000_68 - 61.9, seed ^ 0x5E6F_7A8B) * 96.0;
    let ux = fx + warp_x;
    let uz = fz + warp_z;

    // ~2.25× wider cohesive macro biome regions (~450–800 blocks across!).
    const SCALE_T: f32 = 0.000_74;
    const SCALE_M: f32 = 0.000_78;
    const SCALE_C: f32 = 0.000_70;
    const SCALE_E: f32 = 0.000_82;
    const SCALE_W: f32 = 0.000_85;

    let mut temp = stretch_climate(fbm_2d(
        ux * SCALE_T + 13.7,
        uz * SCALE_T - 29.4,
        seed ^ 0xA1B2_0001,
        2,
    ));
    let mut moist = stretch_climate(fbm_2d(
        ux * SCALE_M - 71.2,
        uz * SCALE_M + 43.8,
        seed ^ 0xB2C3_0002,
        2,
    ));
    let mut cont = stretch_climate(fbm_2d(
        ux * SCALE_C + 109.5,
        uz * SCALE_C + 17.1,
        seed ^ 0xC3D4_0003,
        2,
    ));
    let mut erosion = stretch_climate(fbm_2d(
        ux * SCALE_E - 54.6,
        uz * SCALE_E - 88.3,
        seed ^ 0xD4E5_0004,
        2,
    ));
    let mut weird = stretch_climate(fbm_2d(
        ux * SCALE_W + 37.9,
        uz * SCALE_W - 112.4,
        seed ^ 0xE5F6_0005,
        2,
    ));

    // Wide cohesive spawn BirchWhisperForest river valley framing BOTH origin and the Grand
    // Gothic Citadel Spire ([72, -56]) across a ~380m valley radius (zero crowding from karst/volcanic biomes!).
    let vdx = fx - 40.0;
    let vdz = fz + 28.0;
    let dist_sq = vdx * vdx + vdz * vdz;
    if dist_sq < 420.0 * 420.0 {
        let dist = dist_sq.sqrt();
        let fade = 1.0 - smoothstep(195.0, 420.0, dist);
        temp = lerp(temp, 0.06, fade * 0.94);
        moist = lerp(moist, 0.20, fade * 0.94);
        cont = lerp(cont, 0.14, fade * 0.90);
        erosion = lerp(erosion, 0.42, fade * 0.92);
        weird = lerp(weird, -0.34, fade * 0.94);
    }

    Climate5D {
        temperature: temp,
        moisture: moist,
        continentalness: cont,
        erosion,
        weirdness: weird,
    }
}

/// 8-wide SIMD 5D climate sampler for 8 consecutive columns `(wx0..wx0+8, wz)`.
#[inline]
pub fn sample_climate_5d_x8(seed: u64, wx0: i64, wz: i64) -> [Climate5D; 8] {
    let base_x = wx0 as f32;
    let fx = f32x8::splat(base_x) + f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let fz = f32x8::splat(wz as f32);

    let warp_freq = f32x8::splat(0.000_68);
    let warp_amp = f32x8::splat(96.0);
    let warp_x = simplex_2d_x8(fx * warp_freq, fz * warp_freq, seed ^ 0x41A3_0001) * warp_amp;
    let warp_z = simplex_2d_x8(
        fx * warp_freq + f32x8::splat(47.3),
        fz * warp_freq - f32x8::splat(61.9),
        seed ^ 0x5E6F_7A8B,
    ) * warp_amp;
    let ux = fx + warp_x;
    let uz = fz + warp_z;

    let mut temp = stretch_climate_x8(fbm_2d_x8(
        ux * f32x8::splat(0.000_74) + f32x8::splat(13.7),
        uz * f32x8::splat(0.000_74) - f32x8::splat(29.4),
        seed ^ 0xA1B2_0001,
        2,
    ));
    let mut moist = stretch_climate_x8(fbm_2d_x8(
        ux * f32x8::splat(0.000_78) - f32x8::splat(71.2),
        uz * f32x8::splat(0.000_78) + f32x8::splat(43.8),
        seed ^ 0xB2C3_0002,
        2,
    ));
    let mut cont = stretch_climate_x8(fbm_2d_x8(
        ux * f32x8::splat(0.000_70) + f32x8::splat(109.5),
        uz * f32x8::splat(0.000_70) + f32x8::splat(17.1),
        seed ^ 0xC3D4_0003,
        2,
    ));
    let mut erosion = stretch_climate_x8(fbm_2d_x8(
        ux * f32x8::splat(0.000_82) - f32x8::splat(54.6),
        uz * f32x8::splat(0.000_82) - f32x8::splat(88.3),
        seed ^ 0xD4E5_0004,
        2,
    ));
    let mut weird = stretch_climate_x8(fbm_2d_x8(
        ux * f32x8::splat(0.000_85) + f32x8::splat(37.9),
        uz * f32x8::splat(0.000_85) - f32x8::splat(112.4),
        seed ^ 0xE5F6_0005,
        2,
    ));

    let vdx = fx - f32x8::splat(40.0);
    let vdz = fz + f32x8::splat(28.0);
    let dist_sq = vdx * vdx + vdz * vdz;
    let in_valley = dist_sq.cmp_lt(f32x8::splat(420.0 * 420.0));
    if in_valley.any() {
        let fade = f32x8::ONE - smoothstep_x8(195.0, 420.0, dist_sq.sqrt());
        temp = in_valley.blend(lerp_x8(temp, f32x8::splat(0.06), fade * f32x8::splat(0.94)), temp);
        moist = in_valley.blend(lerp_x8(moist, f32x8::splat(0.20), fade * f32x8::splat(0.94)), moist);
        cont = in_valley.blend(lerp_x8(cont, f32x8::splat(0.14), fade * f32x8::splat(0.90)), cont);
        erosion = in_valley.blend(
            lerp_x8(erosion, f32x8::splat(0.42), fade * f32x8::splat(0.92)),
            erosion,
        );
        weird = in_valley.blend(
            lerp_x8(weird, f32x8::splat(-0.34), fade * f32x8::splat(0.94)),
            weird,
        );
    }

    let t = temp.to_array();
    let m = moist.to_array();
    let c = cont.to_array();
    let e = erosion.to_array();
    let w = weird.to_array();

    std::array::from_fn(|i| Climate5D {
        temperature: t[i],
        moisture: m[i],
        continentalness: c[i],
        erosion: e[i],
        weirdness: w[i],
    })
}

/// Evaluates the top-3 closest biomes and their smooth RBF blend weights from a precomputed [`Climate5D`].
#[inline]
fn blend_from_climate(climate: Climate5D) -> BiomeBlend {
    let c = climate.as_array();

    let mut best_scores = [f32::MAX; 3];
    let mut best_biomes = [BiomeId::BirchWhisperForest; 3];

    for entry in &BIOME_CENTROIDS {
        let dt = c[0] - entry.center[0];
        let dm = c[1] - entry.center[1];
        let dc = c[2] - entry.center[2];
        let de = c[3] - entry.center[3];
        let dw = c[4] - entry.center[4];
        let score = dt * dt + dm * dm + dc * dc + de * de + dw * dw - entry.bias;

        if score < best_scores[0] {
            best_scores[2] = best_scores[1];
            best_biomes[2] = best_biomes[1];
            best_scores[1] = best_scores[0];
            best_biomes[1] = best_biomes[0];
            best_scores[0] = score;
            best_biomes[0] = entry.biome;
        } else if score < best_scores[1] {
            best_scores[2] = best_scores[1];
            best_biomes[2] = best_biomes[1];
            best_scores[1] = score;
            best_biomes[1] = entry.biome;
        } else if score < best_scores[2] {
            best_scores[2] = score;
            best_biomes[2] = entry.biome;
        }
    }

    const INV_TEMP: f32 = 1.0 / 0.065;
    let w0 = 1.0f32;
    let w1 = (-(best_scores[1] - best_scores[0]) * INV_TEMP).exp();
    let w2 = (-(best_scores[2] - best_scores[0]) * INV_TEMP).exp();
    let inv_sum = 1.0 / (w0 + w1 + w2);

    BiomeBlend {
        primary: best_biomes[0],
        biomes: best_biomes,
        weights: [w0 * inv_sum, w1 * inv_sum, w2 * inv_sum],
        climate,
    }
}

/// Evaluates the top-3 closest biomes and their smooth RBF blend weights at `(wx, wz)`.
#[inline]
pub fn sample_biome_blend(seed: u64, wx: i64, wz: i64) -> BiomeBlend {
    blend_from_climate(sample_climate_5d(seed, wx, wz))
}

/// Fast O(1) biome lookup for HUD display, flora placement, and biome blending.
#[inline]
pub fn sample_biome(seed: u64, wx: i64, wz: i64) -> BiomeId {
    sample_biome_blend(seed, wx, wz).primary
}

/// Fast deterministic spiral search guaranteeing coordinates of ANY of the 24 biomes in `<1 ms`.
pub fn locate_biome(seed: u64, origin: [i64; 2], target: BiomeId) -> [i64; 2] {
    if sample_biome(seed, origin[0], origin[1]) == target {
        return origin;
    }

    const STEP: i64 = 128;
    const MAX_RINGS: i64 = 96;

    for ring in 1..=MAX_RINGS {
        let mut best_pos: Option<[i64; 2]> = None;
        let mut best_weight = -1.0f32;

        let mut check = |gx: i64, gz: i64| {
            let wx = origin[0] + gx * STEP;
            let wz = origin[1] + gz * STEP;
            let blend = sample_biome_blend(seed, wx, wz);
            if blend.primary == target && blend.weights[0] > best_weight {
                best_weight = blend.weights[0];
                best_pos = Some([wx, wz]);
            }
        };

        for d in -ring..=ring {
            check(d, -ring);
            check(d, ring);
        }
        for d in (-ring + 1)..ring {
            check(-ring, d);
            check(ring, d);
        }

        if let Some(pos) = best_pos {
            // Refine inside a local 3×3 neighborhood (48-block step) to land squarely in the biome core.
            let mut core = pos;
            let mut core_w = best_weight;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let cx = pos[0] + dx * 48;
                    let cz = pos[1] + dz * 48;
                    let b = sample_biome_blend(seed, cx, cz);
                    if b.primary == target && b.weights[0] > core_w {
                        core_w = b.weights[0];
                        core = [cx, cz];
                    }
                }
            }
            return core;
        }
    }

    const COARSE_STEP: i64 = 320;
    for ring in 1..=120 {
        for d in -ring..=ring {
            for &(gx, gz) in &[(d, -ring), (d, ring), (-ring, d), (ring, d)] {
                let wx = origin[0] + gx * COARSE_STEP;
                let wz = origin[1] + gz * COARSE_STEP;
                if sample_biome(seed, wx, wz) == target {
                    return [wx, wz];
                }
            }
        }
    }

    origin
}

/// Special karst/coastal/crater auxiliary outputs returned alongside biome elevation.
#[derive(Debug, Clone, Copy, Default)]
struct BiomeReliefExtras {
    cliff_pool_level: i64,
    waterfall_top: i64,
    sea_stack_factor: f32,
    crater_cliff_factor: f32,
}

/// Evaluates towering stratified karst pillars with strictly enclosed recessed cliff-top turquoise pools
/// and narrow rock-hugging waterfalls (Image 5 — ZERO floating water walls!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_karst_pillar_relief(
    fx: f32,
    fz: f32,
    hills: f32,
    detail: f32,
    ridge: f32,
    seed: u64,
    is_sky_pillars: bool,
) -> (f32, BiomeReliefExtras) {
    let sea = SEA_LEVEL as f32;
    // Gentle low-frequency warp so karst pillars look naturally sculpted without breaking pool rims.
    let wx = fx + simplex_2d(fx * 0.018, fz * 0.018, seed ^ 0x4A25_1101) * 4.0;
    let wz = fz + simplex_2d(fx * 0.018 + 31.0, fz * 0.018 - 19.0, seed ^ 0x4A25_1102) * 4.0;

    // Broad pillars (~42-block cell spacing) so recessed pools sit safely inside thick >=4-block stone rims!
    let scale = if is_sky_pillars { 0.023 } else { 0.025 };
    let (f1, _f2, cell_id, dx_c, dz_c) = worley_2d_vec(wx * scale, wz * scale, seed ^ 0x567B_AA11);

    let cell_h_roll = hash_to_unit_f32(cell_id);
    let cell_pool_roll = hash_to_unit_f32(cell_id.rotate_left(13));
    let spill_angle = hash_to_unit_f32(cell_id.rotate_left(29)) * std::f32::consts::TAU;

    // Towering 128–232m flat-topped stratified karst towers (constant plateau elevation per cell
    // so every cliff-top pool sits dead-flat inside a thick solid mossy stone rim — Image 5!).
    let base_pillar = if is_sky_pillars {
        128.0 + (cell_h_roll * 102.0).floor()
    } else {
        114.0 + (cell_h_roll * 90.0).floor()
    };
    let plateau_y = base_pillar.clamp(114.0, 232.0);
    let chasm_y = sea + 8.0 + hills * 14.0 + ridge * 16.0 + detail * 2.5;

    // Broad flat plateau out to `f1 = 0.325`, then sheer stratified cliff drop across `0.325..0.385`
    let sheer = 1.0 - smoothstep(0.325, 0.385, f1);
    let lower_skirt = 1.0 - smoothstep(0.37, 0.46, f1);

    let has_pool = cell_pool_roll < 0.58 && plateau_y >= 118.0;
    let has_waterfall = has_pool && cell_pool_roll < 0.22;
    let mut extras = BiomeReliefExtras::default();

    let h = if has_pool {
        let pool_surface = (plateau_y - 1.0).floor();
        let align = (dx_c * spill_angle.cos() + dz_c * spill_angle.sin()) / f1.max(1e-4);

        if f1 < 0.205 {
            // Strictly interior recessed turquoise cliff-top pool (4–5 blocks deep, dead-flat water surface!)
            let bowl_depth = (1.0 - smoothstep(0.11, 0.20, f1)) * 3.8 + 1.2;
            extras.cliff_pool_level = pool_surface as i64;
            pool_surface - bowl_depth + detail * 0.25
        } else if f1 < 0.325 {
            // Guaranteed SOLID >=4-block thick raised stone/mossy plateau rim enclosing the entire pool!
            let rim_arch = smoothstep(0.205, 0.235, f1) * (1.0 - smoothstep(0.29, 0.325, f1));
            plateau_y + 1.6 + rim_arch * 2.4 + detail * 0.45
        } else {
            // Sheer stratified rock cliff dropping into misty canyon;
            // optional narrow 2-block waterfall strip strictly hugging solid rock wall!
            if has_waterfall && align > 0.988 && (0.335..=0.358).contains(&f1) {
                extras.waterfall_top = (pool_surface - 1.0) as i64;
            }
            let raw_drop = lerp(chasm_y, plateau_y, sheer) + lower_skirt * 6.0;
            raw_drop + detail * 1.2
        }
    } else {
        let crown_slope = (1.0 - smoothstep(0.18, 0.34, f1)) * 5.0;
        let spire_top = plateau_y + crown_slope + detail * 2.0;
        lerp(chasm_y, spire_top, sheer) + lower_skirt * 5.0
    };

    (h.clamp(sea - 4.0, 244.0), extras)
}

/// Evaluates wide open turquoise ocean bay, sheer stratified chalk/slate cliff headlands
/// & flat-topped cylindrical offshore sea stacks (Image 4!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_coastal_cliff_relief(
    fx: f32,
    fz: f32,
    hills: f32,
    detail: f32,
    ridge: f32,
    climate: Climate5D,
    seed: u64,
    chalk_style: bool,
) -> (f32, BiomeReliefExtras) {
    let sea = SEA_LEVEL as f32;
    let mut extras = BiomeReliefExtras::default();

    // Sweeping low-frequency bay vs headland contour so ~55% is open turquoise bay and ~45% is sheer cliff headlands!
    let bay_macro = fbm_2d(fx * 0.0046, fz * 0.0046, seed ^ 0xC0A5_1104, 3);
    let headland_finger = fbm_2d(fx * 0.011 + 37.0, fz * 0.011 - 29.0, seed ^ 0xC0A5_2204, 2);
    let coast_signal = if chalk_style {
        bay_macro * 0.85 + headland_finger * 0.35 + climate.continentalness * 0.25 - 0.04
    } else {
        bay_macro * 0.82 + headland_finger * 0.42 + ridge * 0.22 - 0.18
    };

    // Sheer vertical stratified cliff plunge from lush bluff top (y = 78..104) straight into shallow turquoise ocean!
    let cliff_wall = smoothstep(-0.04, 0.10, coast_signal);
    let shallow_seabed =
        sea - 13.5 + smoothstep(-0.62, -0.02, coast_signal) * 10.5 + detail * 1.4;
    let bluff_top = if chalk_style {
        sea + 38.0 + hills * 12.0 + detail * 1.4
    } else {
        sea + 34.0 + hills * 14.0 + ridge * 10.0 + detail * 1.8
    };

    let mut h = lerp(shallow_seabed, bluff_top, cliff_wall);

    // Cylindrical flat-topped offshore sea stacks clustered right inside the turquoise bay shallows!
    if (-0.48..0.0).contains(&coast_signal) {
        let sx = fx + simplex_2d(fx * 0.032, fz * 0.032, seed ^ 0x57AC_0001) * 1.8;
        let sz = fz + simplex_2d(fx * 0.032 + 23.0, fz * 0.032 - 41.0, seed ^ 0x57AC_0002) * 1.8;
        let (f1, _f2, cell_id) = worley_2d(sx * 0.038, sz * 0.038, seed ^ 0x57AC_0003);
        let stack_roll = hash_to_unit_f32(cell_id);
        if stack_roll < 0.48 {
            let stack_r = 0.14 + hash_to_unit_f32(cell_id.rotate_left(11)) * 0.10;
            let mask = 1.0 - smoothstep(stack_r - 0.032, stack_r + 0.012, f1);
            if mask > 0.01 {
                let stack_top = sea + 9.0 + hash_to_unit_f32(cell_id.rotate_left(23)) * 16.0;
                h = h.max(lerp(shallow_seabed, stack_top, mask));
                extras.sea_stack_factor = mask;
            }
        }
    }

    (h, extras)
}

/// Evaluates amphitheater crater lakes ringed by white beaches & sheer chalk cliffs (Image 7!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_crater_mushroom_relief(
    fx: f32,
    fz: f32,
    hills: f32,
    detail: f32,
    ridge: f32,
    seed: u64,
) -> (f32, BiomeReliefExtras) {
    let sea = SEA_LEVEL as f32;
    let mut extras = BiomeReliefExtras::default();

    // Organic domain warp makes circular basins form curving horseshoe / heart-shaped crater bays!
    let wx = fx + fbm_2d(fx * 0.0085, fz * 0.0085, seed ^ 0xC2A7_0001, 2) * 24.0;
    let wz = fz + fbm_2d(fx * 0.0085 + 53.0, fz * 0.0085 - 29.0, seed ^ 0xC2A7_0002, 2) * 24.0;

    let (f1, _f2, cell_id, dx_c, dz_c) = worley_2d_vec(wx * 0.0082, wz * 0.0082, seed ^ 0xC2A7_0003);
    let has_crater = hash_to_unit_f32(cell_id) < 0.72;

    let outer_hills = sea + 24.0 + hills * 26.0 + ridge * 24.0 + detail * 2.5;
    if !has_crater {
        return (outer_hills, extras);
    }

    // Angular chalk cliff promontory jutting into one side of the crater lake (just like Image 7!)
    let cliff_angle = hash_to_unit_f32(cell_id.rotate_left(17)) * std::f32::consts::TAU;
    let align = (dx_c * cliff_angle.cos() + dz_c * cliff_angle.sin()) / f1.max(1e-4);
    let promontory_wedge = smoothstep(0.46, 0.74, align) * smoothstep(0.11, 0.22, f1);

    let lake_bed = sea - 10.0 + smoothstep(0.0, 0.30, f1) * 9.0 + detail * 1.6;
    let beach_rise = smoothstep(0.26, 0.34, f1);
    let amphitheater_rim = smoothstep(0.35, 0.62, f1);
    let rim_h = sea + 2.0 + amphitheater_rim * (36.0 + hills * 18.0 + ridge * 26.0) + detail * 2.0;

    let base_basin = lerp(lake_bed, rim_h, beach_rise);

    // Sheer towering white chalk cliff promontory plunging straight into the turquoise lake!
    let chalk_cliff_mask = promontory_wedge * (1.0 - smoothstep(0.42, 0.56, f1));
    let chalk_cliff_h = sea + 44.0 + ridge * 18.0 + detail * 1.8;
    let h = lerp(base_basin, chalk_cliff_h.max(base_basin), chalk_cliff_mask);
    extras.crater_cliff_factor = chalk_cliff_mask;

    (h, extras)
}

/// Computes the signature surface elevation for a specific biome given shared terrain noise fields.
#[allow(clippy::too_many_arguments)]
#[inline]
fn biome_target_height(
    biome: BiomeId,
    fx: f32,
    fz: f32,
    ux: f32,
    uz: f32,
    hills: f32,
    detail: f32,
    ridge: f32,
    climate: Climate5D,
    voronoi: (f32, f32, u64),
    oasis: f32,
    seed: u64,
) -> (f32, BiomeReliefExtras) {
    let sea = SEA_LEVEL as f32;
    let cont_elev = continentalness_to_elevation(climate.continentalness);
    let rough = erosion_to_roughness(climate.erosion);
    let spire = peaks_to_spire_factor(ridge);
    let none = BiomeReliefExtras::default();

    match biome {
        BiomeId::BirchWhisperForest => {
            // Sweeping grand rolling forested amphitheater hills & wide sunlit river valley around Spawn/Citadel
            let macro_bowl = fbm_2d(ux * 0.0038, uz * 0.0038, seed ^ 0xB12C_0001, 2);
            let mut h = sea
                + 13.5
                + cont_elev * 0.34
                + macro_bowl * 14.0
                + hills * 14.0 * rough
                + spire * 18.0
                + detail * 1.1;
            let vdx = fx - 40.0;
            let vdz = fz + 28.0;
            let d_sq = vdx * vdx + vdz * vdz;
            if d_sq < 320.0 * 320.0 {
                let fade = 1.0 - smoothstep(160.0, 320.0, d_sq.sqrt());
                // Smooth rolling meadow valley around river/Citadel rising gently into grand forested backdrop ridges
                let backdrop_hill = smoothstep(-105.0, -240.0, fz) * 34.0;
                let valley_target = sea + 9.5 + hills * 6.8 + macro_bowl * 4.5 + backdrop_hill + detail * 0.85;
                h = lerp(h, valley_target, fade * 0.82);
            }
            (h, none)
        }
        BiomeId::GoldenAutumnWoodland => {
            let macro_bowl = fbm_2d(ux * 0.0038 + 23.0, uz * 0.0038 - 17.0, seed ^ 0xA070_0002, 2);
            let h = sea
                + 18.0
                + cont_elev * 0.42
                + macro_bowl * 15.0
                + hills * 18.0 * rough
                + spire * 24.0
                + detail * 1.4;
            (h, none)
        }
        BiomeId::AncientRedwoodCanopy => {
            // Soaring misty coastal-mountain ridges where 42–62m redwoods climb toward y ~ 195!
            let h = sea + 20.0 + cont_elev * 0.48 + hills * 24.0 + spire * 34.0 + detail * 2.8;
            (h.clamp(sea + 4.0, 134.0), none)
        }
        BiomeId::MistyPineTaiga => {
            let h = sea + 24.0 + cont_elev * 0.55 + hills * 26.0 * rough + spire * 42.0 + detail * 3.2;
            (h, none)
        }
        BiomeId::CherryBlossomSanctuary => {
            // Graceful multi-tiered hillside terraces & tranquil reflective lotus ponds
            let raw = sea + 16.0 + hills * 26.0 + ridge * 18.0 + detail * 2.0;
            let terraced = stepped_terrace(raw, 4.5, 0.30);
            let h = if raw < sea + 3.0 {
                sea - 3.5 + (raw - (sea + 3.0)) * 0.45
            } else {
                lerp(raw, terraced, 0.68)
            };
            (h, none)
        }
        BiomeId::EmeraldBambooValley => {
            // Towering dramatic stepped emerald karst valleys
            let raw = sea + 20.0 + hills * 30.0 + ridge * 28.0 + detail * 2.2;
            let stepped = stepped_terrace(raw, 5.5, 0.34);
            (lerp(raw, stepped, 0.74), none)
        }
        BiomeId::LushMossyJungle => {
            let h = sea + 16.0 + hills * 26.0 + spire * 38.0 + detail * 4.0;
            (h, none)
        }
        BiomeId::LavenderHighlandMeadows => {
            let h = sea + 30.0 + cont_elev * 0.36 + hills * 22.0 + spire * 18.0 + detail * 2.0;
            (h, none)
        }
        BiomeId::SunlitSavannaPlateau => {
            // Dramatic towering flat-topped mesas leaping 45m above sunlit plains!
            let mesa_mask = smoothstep(-0.08, 0.16, hills + climate.continentalness * 0.25);
            let low = sea + 9.0 + hills * 6.0 + detail * 1.4;
            let plateau = sea + 52.0 + ridge * 16.0 + detail * 1.8;
            (lerp(low, plateau, mesa_mask), none)
        }
        BiomeId::StratifiedRedCanyon => {
            // Image 8: Sweeping rolling contour-terraced crimson badlands (`h ~ 54..118`, NO vertical spikes!)
            // Smooth broad undulating hills + occasional flat-topped stepped crimson buttes -> crisp 2.5-block contour steps!
            let broad_hills = fbm_2d(ux * 0.0040, uz * 0.0040, seed ^ 0xBAD1_A008, 3);
            let rolling_buttes = fbm_2d(ux * 0.0085 + 41.0, uz * 0.0085 - 27.0, seed ^ 0xBAD1_B008, 2);
            let butte_lift = smoothstep(0.32, 0.56, rolling_buttes) * 14.0;
            let raw = (sea + 32.0 + broad_hills * 28.0 + rolling_buttes * 10.0 + butte_lift).clamp(sea + 8.0, 120.0);
            let terraced = stepped_terrace(raw, 2.5, 0.43);
            (terraced + detail * 0.18, none)
        }
        BiomeId::GoldenSandDunes => {
            // Towering sweeping wind-rippled desert erg dunes + deep sunken emerald palm oases
            let wind = (ux * 0.040 + uz * 0.019) + simplex_2d(ux * 0.010, uz * 0.010, seed ^ 0x5A1D) * 2.8;
            let dune_wave = 1.0 - wind.sin().abs();
            let dunes = sea + 14.0 + hills * 18.0 + dune_wave * 15.0 + spire * 18.0 + detail * 1.4;
            let h = if oasis > 0.56 {
                let depth = smoothstep(0.56, 0.80, oasis);
                lerp(dunes, sea - 4.5, depth)
            } else {
                dunes
            };
            (h, none)
        }
        BiomeId::CoastalSeaArches => {
            eval_coastal_cliff_relief(fx, fz, hills, detail, ridge, climate, seed, false)
        }
        BiomeId::ChalkWhiteCliffs => {
            eval_coastal_cliff_relief(fx, fz, hills, detail, ridge, climate, seed, true)
        }
        BiomeId::TurquoiseCoralAtoll => {
            // Sweeping horseshoe/crescent white-sand atoll bars encircling turquoise coral reefs
            let ring = (hills.abs() - 0.28).abs();
            let island_bar = 1.0 - smoothstep(0.0, 0.22, ring);
            let lagoon = sea - 10.5 + detail * 2.4;
            let atoll = sea + 4.5 + ridge * 4.0 + detail * 1.5;
            (lerp(lagoon, atoll, island_bar), none)
        }
        BiomeId::AlpineSnowPeaks => {
            // Soaring 180–284m jagged alpine cordilleras rising toward the cloud deck!
            let base = sea + 42.0 + cont_elev * 0.62 + hills * 28.0;
            let ridge_peaks = spire * 136.0 + ridge * 44.0;
            let sharp_crest = ridged_2d(ux * 0.013, uz * 0.013, seed ^ 0xA19E_2026, 2) * 34.0 * spire;
            ((base + ridge_peaks + sharp_crest + detail * 3.5).min(286.0), none)
        }
        BiomeId::FrozenIceSpires => {
            let h = sea + 14.0 + hills * 16.0 + spire * 28.0 + detail * 2.2;
            (h, none)
        }
        BiomeId::VolcanicBasaltCaldera => {
            // Colossal hexagonal Voronoi stepped basalt walls encircling glowing magma caldera lake!
            let (f1, f2, cell_id) = voronoi;
            let cell_step = (hash_to_unit_f32(cell_id) * 10.0).floor() * 3.5;
            let caldera_rim = smoothstep(-0.20, 0.44, hills + ridge * 0.45);
            let basin = sea - 5.0 + f1 * 5.0;
            let columns = sea + 24.0 + cell_step + spire * 46.0;
            let edge_groove = if (f2 - f1) < 0.055 { -2.5 } else { 0.0 };
            (lerp(basin, columns, caldera_rim) + edge_groove, none)
        }
        BiomeId::ObsidianAshWastes => {
            let (f2_minus_f1, cell_id) = (voronoi.1 - voronoi.0, voronoi.2);
            let plate = sea + 18.0 + hills * 18.0 + hash_to_unit_f32(cell_id) * 6.0 + detail * 2.5;
            let h = if f2_minus_f1 < 0.062 {
                sea - 2.0
            } else {
                plate + spire * 30.0
            };
            (h, none)
        }
        BiomeId::BioluminescentMushroomForest => {
            eval_crater_mushroom_relief(fx, fz, hills, detail, ridge, seed)
        }
        BiomeId::CrystalKarstHighlands => {
            eval_karst_pillar_relief(fx, fz, hills, detail, ridge, seed, false)
        }
        BiomeId::ShatteredSkyPillars => {
            eval_karst_pillar_relief(fx, fz, hills, detail, ridge, seed, true)
        }
        BiomeId::SunkenCypressSwamp => {
            // Flooded atmospheric cypress marshland right around sea level with mossy hummocks
            (sea - 1.8 + hills * 6.5 + detail * 1.5, none)
        }
        BiomeId::AncientAqueductValley => {
            // Deep sweeping canyon valley flanked by dramatic limestone hills for grand multi-arch aqueducts
            let valley = (hills.abs() * 1.45).min(1.0);
            let h = sea - 4.0 + valley * 52.0 + spire * 24.0 + detail * 2.2;
            (h, none)
        }
        BiomeId::BioluminescentAbyssGrotto => {
            // Towering dark slate canyon rim plunging into gaping subterranean crystal-mushroom chasms!
            let (f1, _f2, _cell_id) = voronoi;
            let rim = sea + 36.0 + hills * 22.0 + spire * 34.0;
            let chasm_floor = sea + 4.0 + detail * 2.8;
            let opening = 1.0 - smoothstep(0.18, 0.42, f1);
            (lerp(rim, chasm_floor, opening), none)
        }
    }
}

#[inline]
fn biome_uses_voronoi(biome: BiomeId) -> bool {
    matches!(
        biome,
        BiomeId::VolcanicBasaltCaldera
            | BiomeId::ObsidianAshWastes
            | BiomeId::BioluminescentAbyssGrotto
    )
}

#[inline]
fn voronoi_scale_for_biome(biome: BiomeId) -> f32 {
    match biome {
        BiomeId::VolcanicBasaltCaldera => 0.135,
        BiomeId::ObsidianAshWastes => 0.042,
        BiomeId::BioluminescentAbyssGrotto => 0.032,
        _ => 0.05,
    }
}

/// Whether winding ribbon rivers & mossy creeks carve naturally through this biome.
#[inline]
fn biome_allows_rivers(biome: BiomeId) -> bool {
    matches!(
        biome,
        BiomeId::BirchWhisperForest
            | BiomeId::GoldenAutumnWoodland
            | BiomeId::AncientRedwoodCanopy
            | BiomeId::MistyPineTaiga
            | BiomeId::CherryBlossomSanctuary
            | BiomeId::EmeraldBambooValley
            | BiomeId::LushMossyJungle
            | BiomeId::LavenderHighlandMeadows
            | BiomeId::SunlitSavannaPlateau
            | BiomeId::AncientAqueductValley
    )
}

/// Smooth river attenuation around the Spawn Amphitheater Crater Lake & Lakeside Abbey bluff
/// so random creek grooves never carve under the Abbey nave or disturb the sandy crater cove.
#[inline]
fn spawn_lake_and_abbey_river_damp(fx: f32, fz: f32) -> f32 {
    let ldx = fx - SPAWN_CRATER_LAKE_POS[0] as f32;
    let ldz = fz - SPAWN_CRATER_LAKE_POS[1] as f32;
    let l_dist_sq = ldx * ldx + ldz * ldz;
    let mut keep = 1.0f32;
    if l_dist_sq < 82.0 * 82.0 {
        keep *= smoothstep(56.0, 82.0, l_dist_sq.sqrt());
    }
    let adx = fx - ABBEY_BLUFF_POS[0];
    let adz = fz - ABBEY_BLUFF_POS[1];
    let a_dist_sq = adx * adx + adz * adz;
    if a_dist_sq < 30.0 * 30.0 {
        keep *= smoothstep(18.0, 30.0, a_dist_sq.sqrt());
    }
    keep
}

/// Sculpted Forested Amphitheater Crater Lake (`SPAWN_CRATER_LAKE_POS = [-104, 72]`) with:
/// - `~58`-block irregular crescent-bay turquoise/sapphire lake basin,
/// - Concentric stepped white-sand beach shelves (`WHITE_SAND`, `SAND`),
/// - Sweeping forested amphitheater rim hills + scenic Abbey headland bluff (`[-46, 86]`),
/// - Two picturesque rocky/sandy wooded islets rising cleanly out of the turquoise shallows!
///
/// Called identically from both scalar [`evaluate_column`] and SIMD [`evaluate_columns_x8`].
#[inline]
fn apply_spawn_crater_lake(seed: u64, fx: f32, fz: f32, h_f: f32, detail: f32) -> (f32, f32) {
    let cx = SPAWN_CRATER_LAKE_POS[0] as f32;
    let cz = SPAWN_CRATER_LAKE_POS[1] as f32;
    let dx = fx - cx;
    let dz = fz - cz;
    let dist_sq = dx * dx + dz * dz;
    const OUTER_R: f32 = 94.0;
    if dist_sq >= OUTER_R * OUTER_R {
        return (h_f, 0.0);
    }

    let sea = SEA_LEVEL as f32;
    let dist = dist_sq.sqrt();
    let ang = dz.atan2(dx);

    // Organic domain-warped crescent-bay shoreline (~58 blocks across, sweeping cove toward Abbey pier on the east!)
    let warp_a = simplex_2d(fx * 0.024, fz * 0.024, seed ^ 0x1A4E_C2A7) * 4.6;
    let warp_b = simplex_2d(fx * 0.056 + 17.3, fz * 0.056 - 23.1, seed ^ 0x1A4E_C2A8) * 1.4;
    let bay_shape = 1.0
        + 0.16 * (ang - 0.24).cos()
        - 0.11 * (2.0 * ang + 0.55).sin()
        + 0.07 * (3.0 * ang - 0.70).cos();
    let lake_r = (28.5 * bay_shape + warp_a + warp_b).clamp(20.0, 36.5);
    let shore_d = dist - lake_r;

    // Wide stepped crescent white-sand beaches on the sunny eastern/southern coves (Photo 2!)
    let beach_w = 6.5 + 4.8 * smoothstep(-0.35, 0.80, (ang - 0.48).cos());

    let mut target_h = if shore_d < 0.0 {
        // Crystal turquoise stepped shallow shelf (-8..0) dropping smoothly into deep sapphire basin (-12.5m)
        let shallow_t = smoothstep(0.0, -7.8, shore_d);
        let deep_t = smoothstep(-6.5, -18.5, shore_d);
        let raw_bed = sea - 0.8 - shallow_t * 3.0 - deep_t * 8.6 + detail * 0.55;
        let stepped_shelf = stepped_terrace(raw_bed, 1.0, 0.34);
        lerp(stepped_shelf, raw_bed, deep_t)
    } else if shore_d < beach_w {
        // Concentric stepped white-sand beach shelves rising gracefully above waterline
        let t = shore_d / beach_w;
        let raw_beach = sea + 0.25 + t * 2.55 + detail * 0.28;
        stepped_terrace(raw_beach, 1.0, 0.30)
    } else {
        // Grand smooth forested amphitheater rim encircling the lake
        let rim_d = shore_d - beach_w;
        let rim_rise = smoothstep(0.0, 26.0, rim_d);
        let rim_macro = fbm_2d(fx * 0.011 + 19.0, fz * 0.011 - 31.0, seed ^ 0x1A4E_A394, 2);
        // Slightly taller amphitheater ridge to west/north/south; stately scenic overlook bluff on the east for the Abbey
        let east_bluff_bias = smoothstep(0.15, 0.92, (ang - 0.24).cos());
        let crest_h = lerp(21.0, 12.5, east_bluff_bias) + rim_macro * 5.5;
        sea + 2.7 + rim_rise * crest_h + detail * 0.65
    };

    let mut shore_factor = if shore_d < beach_w {
        1.0
    } else {
        1.0 - smoothstep(beach_w, beach_w + 3.2, shore_d)
    };

    // --- Two Charming Rocky Wooded Islets inside the Crater Lake (Direct tribute to Ref Photo 2!) ---
    // Islet 1: Larger stepped rocky wooded islet at [-96, 67] crowned by slender birches & moss
    let i1x = fx - SPAWN_CRATER_LAKE_ISLETS[0][0] as f32;
    let i1z = fz - SPAWN_CRATER_LAKE_ISLETS[0][1] as f32;
    let r1 = ((i1x / 8.2) * (i1x / 8.2) + (i1z / 6.6) * (i1z / 6.6)).sqrt()
        + warp_b * 0.045;
    if r1 < 1.32 {
        let mask1 = 1.0 - smoothstep(0.68, 1.24, r1);
        let crown1 = 1.0 - smoothstep(0.0, 0.72, r1);
        let raw_i1 = sea - 1.5 + mask1 * 4.2 + crown1 * 3.2 + detail * 0.35;
        let stepped_i1 = stepped_terrace(raw_i1, 1.0, 0.34);
        if stepped_i1 > target_h {
            target_h = stepped_i1;
            // Lower shoreline ring stays sandy/rocky; lush summit (`> sea + 3.0`) grows grass, ferns & trees!
            if target_h > sea + 3.0 {
                shore_factor = 0.0;
            } else {
                shore_factor = shore_factor.max(0.85);
            }
        }
    }

    // Islet 2: Smaller picturesque white-sand spit & rocky islet at [-88, 76] separated by a crystal turquoise channel
    let i2x = fx - SPAWN_CRATER_LAKE_ISLETS[1][0] as f32;
    let i2z = fz - SPAWN_CRATER_LAKE_ISLETS[1][1] as f32;
    let r2 = ((i2x / 5.1) * (i2x / 5.1) + (i2z / 4.3) * (i2z / 4.3)).sqrt()
        + warp_b * 0.04;
    if r2 < 1.28 {
        let mask2 = 1.0 - smoothstep(0.54, 1.20, r2);
        let crown2 = 1.0 - smoothstep(0.0, 0.56, r2);
        let raw_i2 = sea - 1.2 + mask2 * 2.6 + crown2 * 1.9 + detail * 0.22;
        let stepped_i2 = stepped_terrace(raw_i2, 1.0, 0.32);
        if stepped_i2 > target_h {
            target_h = stepped_i2;
            if target_h > sea + 2.3 {
                shore_factor = 0.0;
            } else {
                shore_factor = shore_factor.max(0.95);
            }
        }
    }

    // Gentle Abbey Bluff leveling pad around `[-46, 86]` (`y ≈ SEA_LEVEL + 12 = 56`) overlooking the lake!
    let adx = fx - ABBEY_BLUFF_POS[0];
    let adz = fz - ABBEY_BLUFF_POS[1];
    let adist_sq = adx * adx + adz * adz;
    if adist_sq < 26.0 * 26.0 {
        let pad_t = 1.0 - smoothstep(13.0, 26.0, adist_sq.sqrt());
        let abbey_bluff_h = sea + 12.0 + detail * 0.35;
        target_h = lerp(target_h, abbey_bluff_h, pad_t * 0.85);
        shore_factor *= 1.0 - pad_t;
    }

    let blend = 1.0 - smoothstep(66.0, OUTER_R, dist);
    (lerp(h_f, target_h, blend), shore_factor * blend)
}

/// Evaluates the full 256m terrain column (blended height, biome, rivers, karst pools, sea stacks, craters) at `(wx, wz)`.
pub fn evaluate_column(seed: u64, wx: i64, wz: i64) -> ColumnSample {
    let blend = sample_biome_blend(seed, wx, wz);
    let primary = blend.primary;

    let fx = wx as f32;
    let fz = wz as f32;

    // Shared domain-warped relief fields so adjacent biomes transition seamlessly!
    let (ux, uz) = domain_warp_2d(fx, fz, 0.0048, 28.0, seed ^ 0x1111_2222);
    let hills = fbm_2d(ux * 0.0076, uz * 0.0076, seed ^ 0x3333_4444, 3);
    let detail = simplex_2d(ux * 0.034, uz * 0.034, seed ^ 0x5555_6666);
    let ridge = ridged_2d(ux * 0.0062, uz * 0.0062, seed ^ 0x7777_8888, 3);

    let needs_voronoi = biome_uses_voronoi(blend.biomes[0])
        || (blend.weights[1] > 0.03 && biome_uses_voronoi(blend.biomes[1]))
        || (blend.weights[2] > 0.03 && biome_uses_voronoi(blend.biomes[2]));

    let voronoi = if needs_voronoi {
        let v_scale = voronoi_scale_for_biome(primary);
        worley_2d(fx * v_scale, fz * v_scale, seed ^ 0x9999_AAAA)
    } else {
        (0.5, 1.0, 0)
    };

    let needs_oasis = blend.biomes[0] == BiomeId::GoldenSandDunes
        || (blend.weights[1] > 0.03 && blend.biomes[1] == BiomeId::GoldenSandDunes);
    let oasis = if needs_oasis {
        fbm_2d(fx * 0.011 + 21.0, fz * 0.011 - 37.0, seed ^ 0x0A51_5001, 2) * 0.5 + 0.5
    } else {
        0.0
    };

    let mut blended_h = 0.0f32;
    let mut weight_sum = 0.0f32;
    let mut primary_extras = BiomeReliefExtras::default();

    for i in 0..3 {
        let w = blend.weights[i];
        if i > 0 && w < 0.02 {
            continue;
        }
        let b = blend.biomes[i];
        let v_for_b = if i > 0
            && biome_uses_voronoi(b)
            && voronoi_scale_for_biome(b) != voronoi_scale_for_biome(primary)
        {
            let s = voronoi_scale_for_biome(b);
            worley_2d(fx * s, fz * s, seed ^ 0x9999_AAAA)
        } else {
            voronoi
        };
        let (bh, extras) = biome_target_height(
            b,
            fx,
            fz,
            ux,
            uz,
            hills,
            detail,
            ridge,
            blend.climate,
            v_for_b,
            oasis,
            seed,
        );
        if i == 0 {
            primary_extras = extras;
        }
        blended_h += bh * w;
        weight_sum += w;
    }

    let mut h_f = blended_h / weight_sum.max(1e-5);

    // Carve winding ribbon rivers & intimate mossy forest creeks through forest/valley biomes!
    let mut river_factor = 0.0f32;
    if biome_allows_rivers(primary) {
        let (raw_bed, raw_basin) = sample_river_network(seed, fx, fz);
        let damp = spawn_lake_and_abbey_river_damp(fx, fz);
        let bed = raw_bed * damp;
        let basin = raw_basin * damp;
        if basin > 0.005 {
            // Smooth valley trough slopes gracefully toward sea level so creeks have natural mossy banks
            let sea = SEA_LEVEL as f32;
            let valley_floor = sea + 1.8;
            let eased_basin = basin * (1.0 - smoothstep(105.0, 145.0, h_f));
            h_f = lerp(h_f, h_f.min(valley_floor + (h_f - sea).max(0.0) * 0.18), eased_basin);
            if bed > 0.01 && h_f < sea + 24.0 {
                let bed_target = sea - 2.6;
                h_f = lerp(h_f, bed_target, smoothstep(0.18, 0.82, bed));
            }
            river_factor = bed.max(basin * 0.35);
        }
    }

    let (h_with_lake, lake_shore_factor) = apply_spawn_crater_lake(seed, fx, fz, h_f, detail);
    h_f = h_with_lake;

    let final_h = h_f.round().clamp(4.0, 288.0) as i64;

    // Gate cliff-top pools cleanly inside Karst/SkyPillar cores (`weights[0] > 0.72`) and adjust
    // pool surface to match slight biome-blend lowering while capping depth strictly `<= 6` blocks!
    let pool_surface_est = if primary_extras.cliff_pool_level > 0 {
        let delta = primary_extras.cliff_pool_level - (blended_h / weight_sum.max(1e-5)).round() as i64;
        if (1..=6).contains(&delta) {
            primary_extras.cliff_pool_level
        } else if blend.weights[0] > 0.72 && primary_extras.cliff_pool_level > final_h {
            // If a gentle distant neighbor pulled the plateau down slightly, clamp pool strictly to `final_h + 4`
            // (chunk-level rim relaxation in `lib.rs` then guarantees 100% solid rock containment!).
            (final_h + 4).min(primary_extras.cliff_pool_level)
        } else {
            0
        }
    } else {
        0
    };
    let cliff_pool_level =
        if blend.weights[0] > 0.72 && pool_surface_est > final_h && (pool_surface_est - final_h) <= 6 {
            pool_surface_est.min(244)
        } else {
            0
        };
    let waterfall_top =
        if blend.weights[0] > 0.86 && primary_extras.waterfall_top > final_h + 4 {
            primary_extras.waterfall_top.min(244)
        } else {
            0
        };

    let water_level = match primary {
        BiomeId::VolcanicBasaltCaldera => SEA_LEVEL - 1,
        _ => SEA_LEVEL,
    };

    ColumnSample {
        height: final_h,
        biome: primary,
        secondary_biome: blend.biomes[1],
        primary_weight: blend.weights[0],
        water_level,
        voronoi_f1: voronoi.0,
        voronoi_edge: voronoi.1 - voronoi.0,
        voronoi_cell: voronoi.2,
        oasis_factor: oasis,
        river_factor,
        cliff_pool_level,
        waterfall_top,
        sea_stack_factor: primary_extras.sea_stack_factor * blend.weights[0],
        crater_cliff_factor: primary_extras.crater_cliff_factor * blend.weights[0],
        lake_shore_factor,
        climate: blend.climate,
    }
}

/// Vectorized 8-column batch evaluator (`wx0..wx0+8, wz`) powered by `wide::f32x8` SIMD noise kernels.
/// Computes 5D climate, domain warp, hills FBM, micro detail, ridged spires, oases, and river networks
/// 8 columns at a time with numerical parity against scalar [`evaluate_column`].
pub fn evaluate_columns_x8(seed: u64, wx0: i64, wz: i64) -> [ColumnSample; 8] {
    let climates = sample_climate_5d_x8(seed, wx0, wz);
    let blends: [BiomeBlend; 8] = std::array::from_fn(|i| blend_from_climate(climates[i]));

    let fx_vec =
        f32x8::splat(wx0 as f32) + f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let fz_vec = f32x8::splat(wz as f32);

    let (ux_vec, uz_vec) = domain_warp_2d_x8(fx_vec, fz_vec, 0.0048, 28.0, seed ^ 0x1111_2222);
    let hills_vec = fbm_2d_x8(
        ux_vec * f32x8::splat(0.0076),
        uz_vec * f32x8::splat(0.0076),
        seed ^ 0x3333_4444,
        3,
    );
    let detail_vec = simplex_2d_x8(
        ux_vec * f32x8::splat(0.034),
        uz_vec * f32x8::splat(0.034),
        seed ^ 0x5555_6666,
    );
    let ridge_vec = ridged_2d_x8(
        ux_vec * f32x8::splat(0.0062),
        uz_vec * f32x8::splat(0.0062),
        seed ^ 0x7777_8888,
        3,
    );

    let any_oasis = blends.iter().any(|b| {
        b.biomes[0] == BiomeId::GoldenSandDunes
            || (b.weights[1] > 0.03 && b.biomes[1] == BiomeId::GoldenSandDunes)
    });
    let oasis_arr = if any_oasis {
        (fbm_2d_x8(
            fx_vec * f32x8::splat(0.011) + f32x8::splat(21.0),
            fz_vec * f32x8::splat(0.011) - f32x8::splat(37.0),
            seed ^ 0x0A51_5001,
            2,
        ) * f32x8::HALF
            + f32x8::HALF)
            .to_array()
    } else {
        [0.0; 8]
    };

    let any_rivers = blends.iter().any(|b| biome_allows_rivers(b.primary));
    let (river_bed_arr, river_basin_arr) = if any_rivers {
        let (b, v) = sample_river_network_x8(seed, fx_vec, fz_vec);
        (b.to_array(), v.to_array())
    } else {
        ([0.0; 8], [0.0; 8])
    };

    let fx_arr = fx_vec.to_array();
    let fz = wz as f32;
    let ux_arr = ux_vec.to_array();
    let uz_arr = uz_vec.to_array();
    let hills_arr = hills_vec.to_array();
    let detail_arr = detail_vec.to_array();
    let ridge_arr = ridge_vec.to_array();

    std::array::from_fn(|lane| {
        let blend = blends[lane];
        let primary = blend.primary;
        let fx = fx_arr[lane];
        let ux = ux_arr[lane];
        let uz = uz_arr[lane];
        let hills = hills_arr[lane];
        let detail = detail_arr[lane];
        let ridge = ridge_arr[lane];

        let needs_voronoi = biome_uses_voronoi(blend.biomes[0])
            || (blend.weights[1] > 0.03 && biome_uses_voronoi(blend.biomes[1]))
            || (blend.weights[2] > 0.03 && biome_uses_voronoi(blend.biomes[2]));

        let voronoi = if needs_voronoi {
            let v_scale = voronoi_scale_for_biome(primary);
            worley_2d(fx * v_scale, fz * v_scale, seed ^ 0x9999_AAAA)
        } else {
            (0.5, 1.0, 0)
        };

        let needs_oasis = blend.biomes[0] == BiomeId::GoldenSandDunes
            || (blend.weights[1] > 0.03 && blend.biomes[1] == BiomeId::GoldenSandDunes);
        let oasis = if needs_oasis { oasis_arr[lane] } else { 0.0 };

        let mut blended_h = 0.0f32;
        let mut weight_sum = 0.0f32;
        let mut primary_extras = BiomeReliefExtras::default();

        for i in 0..3 {
            let w = blend.weights[i];
            if i > 0 && w < 0.02 {
                continue;
            }
            let b = blend.biomes[i];
            let v_for_b = if i > 0
                && biome_uses_voronoi(b)
                && voronoi_scale_for_biome(b) != voronoi_scale_for_biome(primary)
            {
                let s = voronoi_scale_for_biome(b);
                worley_2d(fx * s, fz * s, seed ^ 0x9999_AAAA)
            } else {
                voronoi
            };
            let (bh, extras) = biome_target_height(
                b,
                fx,
                fz,
                ux,
                uz,
                hills,
                detail,
                ridge,
                blend.climate,
                v_for_b,
                oasis,
                seed,
            );
            if i == 0 {
                primary_extras = extras;
            }
            blended_h += bh * w;
            weight_sum += w;
        }

        let mut h_f = blended_h / weight_sum.max(1e-5);

        let mut river_factor = 0.0f32;
        if biome_allows_rivers(primary) {
            let damp = spawn_lake_and_abbey_river_damp(fx, fz);
            let bed = river_bed_arr[lane] * damp;
            let basin = river_basin_arr[lane] * damp;
            if basin > 0.005 {
                let sea = SEA_LEVEL as f32;
                let valley_floor = sea + 1.8;
                let eased_basin = basin * (1.0 - smoothstep(105.0, 145.0, h_f));
                h_f = lerp(
                    h_f,
                    h_f.min(valley_floor + (h_f - sea).max(0.0) * 0.18),
                    eased_basin,
                );
                if bed > 0.01 && h_f < sea + 24.0 {
                    let bed_target = sea - 2.6;
                    h_f = lerp(h_f, bed_target, smoothstep(0.18, 0.82, bed));
                }
                river_factor = bed.max(basin * 0.35);
            }
        }

        let (h_with_lake, lake_shore_factor) = apply_spawn_crater_lake(seed, fx, fz, h_f, detail);
        h_f = h_with_lake;

        let final_h = h_f.round().clamp(4.0, 288.0) as i64;

        let pool_surface_est = if primary_extras.cliff_pool_level > 0 {
            let delta = primary_extras.cliff_pool_level
                - (blended_h / weight_sum.max(1e-5)).round() as i64;
            if (1..=6).contains(&delta) {
                primary_extras.cliff_pool_level
            } else if blend.weights[0] > 0.72 && primary_extras.cliff_pool_level > final_h {
                (final_h + 4).min(primary_extras.cliff_pool_level)
            } else {
                0
            }
        } else {
            0
        };
        let cliff_pool_level = if blend.weights[0] > 0.72
            && pool_surface_est > final_h
            && (pool_surface_est - final_h) <= 6
        {
            pool_surface_est.min(244)
        } else {
            0
        };
        let waterfall_top =
            if blend.weights[0] > 0.86 && primary_extras.waterfall_top > final_h + 4 {
                primary_extras.waterfall_top.min(244)
            } else {
                0
            };

        let water_level = match primary {
            BiomeId::VolcanicBasaltCaldera => SEA_LEVEL - 1,
            _ => SEA_LEVEL,
        };

        ColumnSample {
            height: final_h,
            biome: primary,
            secondary_biome: blend.biomes[1],
            primary_weight: blend.weights[0],
            water_level,
            voronoi_f1: voronoi.0,
            voronoi_edge: voronoi.1 - voronoi.0,
            voronoi_cell: voronoi.2,
            oasis_factor: oasis,
            river_factor,
            cliff_pool_level,
            waterfall_top,
            sea_stack_factor: primary_extras.sea_stack_factor * blend.weights[0],
            crater_cliff_factor: primary_extras.crater_cliff_factor * blend.weights[0],
            lake_shore_factor,
            climate: blend.climate,
        }
    })
}

/// Evaluates only the blended surface height at `(wx, wz)`.
#[inline]
pub fn evaluate_surface_height(seed: u64, wx: i64, wz: i64) -> i64 {
    evaluate_column(seed, wx, wz).height
}
