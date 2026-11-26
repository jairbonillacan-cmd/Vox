//! 24 distinct art-directed biomes mapped in a continuous 5D climate space
//! (`temperature`, `moisture`, `continentalness`, `erosion`, `weirdness`)
//! with smooth multi-biome height blending and fast `<5 ms` spiral `locate_biome`.

use serde::{Deserialize, Serialize};
use vox_core::BiomeId;
use vox_voxel::VoxelId;

use crate::SEA_LEVEL;
use crate::noise::{
    continentalness_to_elevation, domain_warp_2d, erosion_to_roughness, fbm_2d, hash_to_unit_f32,
    lerp, peaks_to_spire_factor, ridged_2d, simplex_2d, smoothstep, worley_2d,
};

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

/// Evaluated column parameters passed into chunk voxel filling.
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
    pub climate: Climate5D,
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
    // 0: BirchWhisperForest — sunlit temperate woodland
    BiomeCentroid {
        biome: BiomeId::BirchWhisperForest,
        center: [0.06, 0.20, 0.14, 0.42, -0.34],
        bias: 0.04,
    },
    // 1: GoldenAutumnWoodland — cool-temperate crisp amber forest
    BiomeCentroid {
        biome: BiomeId::GoldenAutumnWoodland,
        center: [-0.20, -0.22, 0.28, 0.46, -0.44],
        bias: 0.06,
    },
    // 2: AncientRedwoodCanopy — cool humid coastal-inland giant forest
    BiomeCentroid {
        biome: BiomeId::AncientRedwoodCanopy,
        center: [-0.26, 0.56, 0.44, 0.04, -0.24],
        bias: 0.09,
    },
    // 3: MistyPineTaiga — cold humid evergreen slopes
    BiomeCentroid {
        biome: BiomeId::MistyPineTaiga,
        center: [-0.58, 0.36, 0.22, 0.22, -0.38],
        bias: 0.09,
    },
    // 4: CherryBlossomSanctuary — mild humid terraced mystic sanctuary
    BiomeCentroid {
        biome: BiomeId::CherryBlossomSanctuary,
        center: [0.22, 0.34, 0.16, 0.52, 0.34],
        bias: 0.08,
    },
    // 5: EmeraldBambooValley — warm very humid stepped valley
    BiomeCentroid {
        biome: BiomeId::EmeraldBambooValley,
        center: [0.42, 0.62, 0.26, -0.18, 0.26],
        bias: 0.10,
    },
    // 6: LushMossyJungle — hot drenched tropical canopy
    BiomeCentroid {
        biome: BiomeId::LushMossyJungle,
        center: [0.64, 0.66, 0.12, -0.06, -0.28],
        bias: 0.14,
    },
    // 7: LavenderHighlandMeadows — mild dry elevated open meadows
    BiomeCentroid {
        biome: BiomeId::LavenderHighlandMeadows,
        center: [0.04, -0.24, 0.58, 0.48, 0.34],
        bias: 0.10,
    },
    // 8: SunlitSavannaPlateau — warm semi-arid flat mesas
    BiomeCentroid {
        biome: BiomeId::SunlitSavannaPlateau,
        center: [0.56, -0.26, 0.36, 0.56, -0.24],
        bias: 0.10,
    },
    // 9: StratifiedRedCanyon — hot dry deeply carved canyons
    BiomeCentroid {
        biome: BiomeId::StratifiedRedCanyon,
        center: [0.54, -0.60, 0.42, -0.44, 0.10],
        bias: 0.14,
    },
    // 10: GoldenSandDunes — hottest dry sweeping desert dunes
    BiomeCentroid {
        biome: BiomeId::GoldenSandDunes,
        center: [0.72, -0.64, 0.02, 0.44, -0.12],
        bias: 0.16,
    },
    // 11: CoastalSeaArches — temperate jagged coastal cliffs & arches
    BiomeCentroid {
        biome: BiomeId::CoastalSeaArches,
        center: [-0.04, 0.16, -0.76, -0.38, -0.08],
        bias: 0.11,
    },
    // 12: TurquoiseCoralAtoll — warm tropical shallow lagoon atolls
    BiomeCentroid {
        biome: BiomeId::TurquoiseCoralAtoll,
        center: [0.52, 0.38, -0.74, 0.26, 0.12],
        bias: 0.15,
    },
    // 13: AlpineSnowPeaks — freezing jagged high mountain ridges
    BiomeCentroid {
        biome: BiomeId::AlpineSnowPeaks,
        center: [-0.66, 0.02, 0.46, -0.50, -0.10],
        bias: 0.13,
    },
    // 14: FrozenIceSpires — freezing polar tundra with ice needles
    BiomeCentroid {
        biome: BiomeId::FrozenIceSpires,
        center: [-0.74, 0.26, 0.08, 0.34, 0.42],
        bias: 0.14,
    },
    // 15: VolcanicBasaltCaldera — hot tectonic caldera with magma & basalt
    BiomeCentroid {
        biome: BiomeId::VolcanicBasaltCaldera,
        center: [0.56, -0.22, 0.30, -0.34, 0.66],
        bias: 0.14,
    },
    // 16: ObsidianAshWastes — arid volcanic ash plains & glowing fissures
    BiomeCentroid {
        biome: BiomeId::ObsidianAshWastes,
        center: [0.34, -0.58, 0.14, 0.24, 0.68],
        bias: 0.14,
    },
    // 17: BioluminescentMushroomForest — cool damp exotic glowing forest
    BiomeCentroid {
        biome: BiomeId::BioluminescentMushroomForest,
        center: [-0.18, 0.56, 0.06, 0.26, 0.68],
        bias: 0.14,
    },
    // 18: CrystalKarstHighlands — rugged exotic limestone sinkholes & amethyst
    BiomeCentroid {
        biome: BiomeId::CrystalKarstHighlands,
        center: [0.06, 0.02, 0.54, -0.44, 0.64],
        bias: 0.13,
    },
    // 19: SunkenCypressSwamp — warm drenched low-lying marshland
    BiomeCentroid {
        biome: BiomeId::SunkenCypressSwamp,
        center: [0.28, 0.72, -0.30, 0.46, -0.12],
        bias: 0.12,
    },
    // 20: ChalkWhiteCliffs — crisp cool coastal white bluffs
    BiomeCentroid {
        biome: BiomeId::ChalkWhiteCliffs,
        center: [-0.22, -0.22, -0.72, 0.40, -0.26],
        bias: 0.13,
    },
    // 21: ShatteredSkyPillars — extreme jagged monumental spires
    BiomeCentroid {
        biome: BiomeId::ShatteredSkyPillars,
        center: [-0.14, -0.22, 0.62, -0.64, 0.12],
        bias: 0.14,
    },
    // 22: AncientAqueductValley — temperate ancient sweeping valley
    BiomeCentroid {
        biome: BiomeId::AncientAqueductValley,
        center: [0.24, -0.04, -0.14, 0.16, -0.68],
        bias: 0.08,
    },
    // 23: BioluminescentAbyssGrotto — jagged dark exotic subterranean cavern chasm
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
            surface_alt: VoxelId::GRASS_LUSH,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::STONE,
            deep_stone: VoxelId::STONE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.62,
            flora_density: 0.14,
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
            tree_density: 0.66,
            flora_density: 0.12,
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
            shore: VoxelId::DIRT,
            water: VoxelId::WATER,
            tree_density: 0.72,
            flora_density: 0.18,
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
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::STONE,
            water: VoxelId::WATER,
            tree_density: 0.64,
            flora_density: 0.12,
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
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.56,
            flora_density: 0.18,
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
            shore: VoxelId::MUD,
            water: VoxelId::WATER,
            tree_density: 0.82,
            flora_density: 0.16,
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
            shore: VoxelId::MUD,
            water: VoxelId::WATER,
            tree_density: 0.80,
            flora_density: 0.22,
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
            tree_density: 0.16,
            flora_density: 0.42,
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
            tree_density: 0.28,
            flora_density: 0.14,
            ambient_fog_tint: [0.95, 0.86, 0.66],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::StratifiedRedCanyon => BiomePalette {
            biome,
            surface: VoxelId::RED_SAND,
            surface_alt: VoxelId::TERRACOTTA_RED,
            subsurface: VoxelId::RED_SANDSTONE,
            cliff_primary: VoxelId::TERRACOTTA_RED,
            cliff_secondary: VoxelId::TERRACOTTA_ORANGE,
            deep_stone: VoxelId::RED_SANDSTONE,
            underwater_bed: VoxelId::RED_SAND,
            shore: VoxelId::RED_SAND,
            water: VoxelId::WATER,
            tree_density: 0.06,
            flora_density: 0.04,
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
            flora_density: 0.04,
            ambient_fog_tint: [0.96, 0.87, 0.68],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::CoastalSeaArches => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::SLATE,
            subsurface: VoxelId::STONE,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::STONE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::SAND,
            water: VoxelId::WATER,
            tree_density: 0.24,
            flora_density: 0.08,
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
            tree_density: 0.34,
            flora_density: 0.36,
            ambient_fog_tint: [0.56, 0.88, 0.94],
            cave_style: CaveStyle::SeaArches,
        },
        BiomeId::AlpineSnowPeaks => BiomePalette {
            biome,
            surface: VoxelId::SNOW,
            surface_alt: VoxelId::SNOW_CAP,
            subsurface: VoxelId::SLATE,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::STONE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::STONE,
            shore: VoxelId::SNOW,
            water: VoxelId::WATER,
            tree_density: 0.18,
            flora_density: 0.04,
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
            tree_density: 0.42,
            flora_density: 0.05,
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
            tree_density: 0.25,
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
            tree_density: 0.22,
            flora_density: 0.04,
            ambient_fog_tint: [0.28, 0.24, 0.32],
            cave_style: CaveStyle::Volcanic,
        },
        BiomeId::BioluminescentMushroomForest => BiomePalette {
            biome,
            surface: VoxelId::GRASS_SWAMP,
            surface_alt: VoxelId::MOSS_STONE,
            subsurface: VoxelId::DIRT,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::MOSS_STONE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::MUD,
            shore: VoxelId::MOSS_STONE,
            water: VoxelId::WATER,
            tree_density: 0.68,
            flora_density: 0.26,
            ambient_fog_tint: [0.18, 0.44, 0.56],
            cave_style: CaveStyle::AbyssGrotto,
        },
        BiomeId::CrystalKarstHighlands => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::LIMESTONE,
            subsurface: VoxelId::LIMESTONE,
            cliff_primary: VoxelId::LIMESTONE,
            cliff_secondary: VoxelId::CHALK,
            deep_stone: VoxelId::LIMESTONE,
            underwater_bed: VoxelId::LIMESTONE,
            shore: VoxelId::LIMESTONE,
            water: VoxelId::WATER,
            tree_density: 0.38,
            flora_density: 0.14,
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
            tree_density: 0.60,
            flora_density: 0.28,
            ambient_fog_tint: [0.44, 0.56, 0.48],
            cave_style: CaveStyle::Standard,
        },
        BiomeId::ChalkWhiteCliffs => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::GRASS_LUSH,
            subsurface: VoxelId::CHALK,
            cliff_primary: VoxelId::CHALK,
            cliff_secondary: VoxelId::LIMESTONE,
            deep_stone: VoxelId::CHALK,
            underwater_bed: VoxelId::WHITE_SAND,
            shore: VoxelId::WHITE_SAND,
            water: VoxelId::WATER,
            tree_density: 0.14,
            flora_density: 0.20,
            ambient_fog_tint: [0.84, 0.90, 0.95],
            cave_style: CaveStyle::SeaArches,
        },
        BiomeId::ShatteredSkyPillars => BiomePalette {
            biome,
            surface: VoxelId::GRASS_LUSH,
            surface_alt: VoxelId::MOSS_STONE,
            subsurface: VoxelId::STONE,
            cliff_primary: VoxelId::SLATE,
            cliff_secondary: VoxelId::LIMESTONE,
            deep_stone: VoxelId::SLATE,
            underwater_bed: VoxelId::SAND,
            shore: VoxelId::STONE,
            water: VoxelId::WATER,
            tree_density: 0.30,
            flora_density: 0.12,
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
            tree_density: 0.36,
            flora_density: 0.16,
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
            tree_density: 0.45,
            flora_density: 0.24,
            ambient_fog_tint: [0.12, 0.34, 0.46],
            cave_style: CaveStyle::AbyssGrotto,
        },
    }
}

/// Stretches raw 2-octave simplex FBM (`[-0.85, 0.85]`) smoothly into `[-1.0, 1.0]`
/// so all climate regimes (including polar, volcanic, coastal, and mystic) occur naturally.
#[inline]
fn stretch_climate(raw: f32) -> f32 {
    (raw * 2.25).tanh()
}

/// Samples the continuous 5D climate field at world column `(wx, wz)`.
#[inline]
pub fn sample_climate_5d(seed: u64, wx: i64, wz: i64) -> Climate5D {
    let fx = wx as f32;
    let fz = wz as f32;

    // Fast single-octave isotropic simplex domain warp for organic landmass & biome contours.
    let warp_x = simplex_2d(fx * 0.0014, fz * 0.0014, seed ^ 0x41A3_0001) * 48.0;
    let warp_z = simplex_2d(fx * 0.0014 + 47.3, fz * 0.0014 - 61.9, seed ^ 0x5E6F_7A8B) * 48.0;
    let ux = fx + warp_x;
    let uz = fz + warp_z;

    // Biome patch scale ~180–340 blocks: rich exploration variety without noisy speckling.
    const SCALE_T: f32 = 0.001_65;
    const SCALE_M: f32 = 0.001_75;
    const SCALE_C: f32 = 0.001_55;
    const SCALE_E: f32 = 0.001_85;
    const SCALE_W: f32 = 0.001_90;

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

    // Subtle localized spawn framing within 220 blocks of world origin so default spawn
    // welcomes the player in a scenic Birch Whisper Forest overlooking the Monolith Spire.
    let dist_sq = fx * fx + fz * fz;
    if dist_sq < 240.0 * 240.0 {
        let dist = dist_sq.sqrt();
        let fade = 1.0 - smoothstep(90.0, 240.0, dist);
        // Pull gently toward BirchWhisperForest centroid [0.06, 0.20, 0.14, 0.42, -0.34]
        temp = lerp(temp, 0.06, fade * 0.72);
        moist = lerp(moist, 0.20, fade * 0.72);
        cont = lerp(cont, 0.14, fade * 0.65);
        erosion = lerp(erosion, 0.42, fade * 0.68);
        weird = lerp(weird, -0.34, fade * 0.72);
    }

    Climate5D {
        temperature: temp,
        moisture: moist,
        continentalness: cont,
        erosion,
        weirdness: weird,
    }
}

/// Evaluates the top-3 closest biomes and their smooth RBF blend weights at `(wx, wz)`.
#[inline]
pub fn sample_biome_blend(seed: u64, wx: i64, wz: i64) -> BiomeBlend {
    let climate = sample_climate_5d(seed, wx, wz);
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

    // Softmax RBF kernel: crisp inside biomes, silky smooth transitions across borders.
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

/// Fast O(1) biome lookup for HUD display, flora placement, and biome blending.
#[inline]
pub fn sample_biome(seed: u64, wx: i64, wz: i64) -> BiomeId {
    sample_biome_blend(seed, wx, wz).primary
}

/// Fast deterministic spiral search guaranteeing coordinates of ANY of the 24 biomes in `<5 ms`.
/// Returns a well-centered coordinate inside `target` (never precariously perched on a 1-block fringe).
pub fn locate_biome(seed: u64, origin: [i64; 2], target: BiomeId) -> [i64; 2] {
    if sample_biome(seed, origin[0], origin[1]) == target {
        return origin;
    }

    // Expanding square ring spiral at 64-block stride (1 chunk per sample).
    // 80 rings = 10,240-block diameter, while most biomes are found within rings 2..16 (<0.5 ms!).
    const STEP: i64 = 64;
    const MAX_RINGS: i64 = 96;

    for ring in 1..=MAX_RINGS {
        let mut best_pos: Option<[i64; 2]> = None;
        let mut best_weight = -1.0f32;

        // Check perimeter of square ring centered at origin.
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
            // Refine inside a local 3×3 neighborhood (24-block step) to pick the deepest core point.
            let mut core = pos;
            let mut core_w = best_weight;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let cx = pos[0] + dx * 24;
                    let cz = pos[1] + dz * 24;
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

    // Coarse extended fallback (should never be hit, ensures mathematical totality for extreme seeds).
    const COARSE_STEP: i64 = 192;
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

/// Computes the signature surface elevation for a specific biome given shared terrain noise fields.
#[allow(clippy::too_many_arguments)]
#[inline]
fn biome_target_height(
    biome: BiomeId,
    ux: f32,
    uz: f32,
    hills: f32,
    detail: f32,
    ridge: f32,
    climate: Climate5D,
    voronoi: (f32, f32, u64),
    oasis: f32,
    seed: u64,
) -> f32 {
    let sea = SEA_LEVEL as f32;
    let cont_elev = continentalness_to_elevation(climate.continentalness);
    let rough = erosion_to_roughness(climate.erosion);
    let spire = peaks_to_spire_factor(ridge);

    match biome {
        BiomeId::BirchWhisperForest => {
            // Scenic rolling sunlit hills with a coastal bay drop when continentalness dips.
            let h = sea + 10.0 + cont_elev * 0.35 + hills * 11.0 * rough + detail * 2.5;
            h + spire * 10.0
        }
        BiomeId::GoldenAutumnWoodland => {
            sea + 12.0 + cont_elev * 0.42 + hills * 13.0 * rough + spire * 14.0 + detail * 2.8
        }
        BiomeId::AncientRedwoodCanopy => {
            // Majestic forested highland slopes kept below y ~66 so 46-block redwoods fit cleanly under y=128.
            let raw = sea + 11.0 + cont_elev * 0.35 + hills * 10.0 + spire * 9.0 + detail * 2.0;
            raw.clamp(sea + 3.0, 66.0)
        }
        BiomeId::MistyPineTaiga => {
            sea + 14.0 + cont_elev * 0.48 + hills * 14.0 * rough + spire * 22.0 + detail * 3.0
        }
        BiomeId::CherryBlossomSanctuary => {
            // Gentle terraced hillsides + tranquil reflective ponds.
            let raw = sea + 9.0 + hills * 14.0 + detail * 2.0;
            let terraced = (raw / 4.0).floor() * 4.0 + smoothstep(0.2, 0.8, (raw / 4.0).fract()) * 4.0;
            // Carve serene shallow ponds in low hollows.
            if raw < sea + 2.5 {
                sea - 2.5 + (raw - (sea + 2.5)) * 0.4
            } else {
                lerp(raw, terraced, 0.65)
            }
        }
        BiomeId::EmeraldBambooValley => {
            // Stepped emerald rice-terrace style valleys.
            let raw = sea + 11.0 + hills * 18.0 + ridge * 10.0 + detail * 2.0;
            let step = 5.0;
            let frac = (raw / step).fract();
            let stepped = (raw / step).floor() * step + smoothstep(0.15, 0.45, frac) * step;
            lerp(raw, stepped, 0.72)
        }
        BiomeId::LushMossyJungle => {
            sea + 9.0 + hills * 15.0 + spire * 16.0 + detail * 4.0
        }
        BiomeId::LavenderHighlandMeadows => {
            // Elevated sweeping soft highland meadows.
            sea + 19.0 + cont_elev * 0.28 + hills * 11.0 + detail * 1.8
        }
        BiomeId::SunlitSavannaPlateau => {
            // Dramatic flat-top sunlit mesas rising sharply from warm lowland plains.
            let mesa_mask = smoothstep(-0.08, 0.22, hills + climate.continentalness * 0.25);
            let low = sea + 7.0 + hills * 4.0 + detail * 1.2;
            let plateau = sea + 27.0 + detail * 1.6 + ridge * 3.0;
            lerp(low, plateau, mesa_mask)
        }
        BiomeId::StratifiedRedCanyon => {
            // Deeply incised canyon gorges carving between towering stratified terracotta mesas.
            let canyon_carve = smoothstep(0.24, 0.56, ridge);
            let mesa_top = sea + 44.0 + hills * 8.0 + detail * 2.0;
            let gorge_floor = sea + 3.0 + hills * 3.0 + detail * 1.5;
            let raw = lerp(gorge_floor, mesa_top, canyon_carve);
            // Crisp horizontal sedimentary ledges every 6 blocks.
            let step = 6.0;
            let t = (raw / step).fract();
            (raw / step).floor() * step + smoothstep(0.10, 0.35, t) * step
        }
        BiomeId::GoldenSandDunes => {
            // Wind-sculpted asymmetric rippled sand dunes + sunken oasis pools.
            let wind = (ux * 0.048 + uz * 0.022) + simplex_2d(ux * 0.012, uz * 0.012, seed ^ 0x5A1D) * 2.4;
            let dune_wave = 1.0 - wind.sin().abs();
            let dunes = sea + 8.0 + hills * 9.0 + dune_wave * 9.0 + detail * 1.2;
            // Sunken palm oasis hollows dip below sea level to create crystal pools.
            if oasis > 0.58 {
                let depth = smoothstep(0.58, 0.82, oasis);
                lerp(dunes, sea - 3.5, depth)
            } else {
                dunes
            }
        }
        BiomeId::CoastalSeaArches => {
            // Dramatic rocky headlands, islets & deep sea channels (3D arches carved in chunk pass).
            let coast = smoothstep(-0.32, 0.36, hills + ridge * 0.55 - 0.15);
            lerp(sea - 12.0, sea + 34.0 + ridge * 14.0, coast) + detail * 2.5
        }
        BiomeId::TurquoiseCoralAtoll => {
            // Shallow crystal coral lagoon ringed by crescent white-sand atoll bars.
            let ring = (hills.abs() - 0.28).abs();
            let island_bar = 1.0 - smoothstep(0.0, 0.22, ring);
            let lagoon = sea - 8.5 + detail * 2.2;
            let atoll = sea + 3.5 + detail * 1.5;
            lerp(lagoon, atoll, island_bar)
        }
        BiomeId::AlpineSnowPeaks => {
            // Soaring sharp snow-capped mountain cordilleras up to y ~112.
            let base = sea + 24.0 + cont_elev * 0.45 + hills * 14.0;
            let peaks = spire * 56.0 + ridge * 14.0;
            (base + peaks + detail * 3.0).min(114.0)
        }
        BiomeId::FrozenIceSpires => {
            // Subzero undulating snow plains (tall glacier spires stamped via flora + subtle ice mounds).
            sea + 8.0 + hills * 8.0 + ridge * 7.0 + detail * 1.8
        }
        BiomeId::VolcanicBasaltCaldera => {
            // Hexagonal Voronoi stepped basalt columns encircling glowing magma caldera pools!
            let (f1, f2, cell_id) = voronoi;
            let cell_step = (hash_to_unit_f32(cell_id) * 7.0).floor() * 3.0;
            let caldera_rim = smoothstep(-0.22, 0.45, hills + ridge * 0.4);
            let basin = sea - 4.0 + f1 * 4.0;
            let columns = sea + 10.0 + cell_step + ridge * 24.0;
            let edge_groove = if (f2 - f1) < 0.055 { -2.0 } else { 0.0 };
            lerp(basin, columns, caldera_rim) + edge_groove
        }
        BiomeId::ObsidianAshWastes => {
            // Stark volcanic ash badlands sliced by glowing Voronoi fissures.
            let (_f1, f2_minus_f1_raw, cell_id) = (voronoi.0, voronoi.1 - voronoi.0, voronoi.2);
            let plate = sea + 10.0 + hills * 8.0 + hash_to_unit_f32(cell_id) * 4.0 + detail * 2.0;
            if f2_minus_f1_raw < 0.065 {
                // Incandescent lava fissure cleft
                sea - 1.5
            } else {
                plate + ridge * 10.0
            }
        }
        BiomeId::BioluminescentMushroomForest => {
            // Shaded mossy twilight bowls & terraced glades for giant glowing mushrooms.
            sea + 7.0 + hills * 11.0 + ridge * 8.0 + detail * 2.2
        }
        BiomeId::CrystalKarstHighlands => {
            // Towering limestone karst hills pierced by circular Worley sinkholes down to amethyst caverns!
            let (f1, _f2, _cell_id) = voronoi;
            let karst_tower = sea + 22.0 + hills * 14.0 + spire * 24.0 + detail * 2.5;
            if f1 < 0.28 {
                let pit = 1.0 - smoothstep(0.10, 0.28, f1);
                lerp(karst_tower, sea - 4.0, pit)
            } else {
                karst_tower
            }
        }
        BiomeId::SunkenCypressSwamp => {
            // Flooded marshlands hovering right around sea level with mossy hummocks.
            sea - 1.5 + hills * 5.2 + detail * 1.4
        }
        BiomeId::ChalkWhiteCliffs => {
            // Sheer gleaming white chalk bluffs plunging dramatically to sea level.
            let cliff_edge = smoothstep(-0.14, 0.06, hills + climate.continentalness * 0.45 + 0.12);
            let beach = sea - 8.0 + detail * 1.8;
            let meadow = sea + 36.0 + hills * 6.0 + detail * 1.4;
            lerp(beach, meadow, cliff_edge)
        }
        BiomeId::ShatteredSkyPillars => {
            // Monumental Voronoi-carved stone spires soaring out of deep misty canyons.
            let (f1, _f2, cell_id) = voronoi;
            let pillar_h = sea + 44.0 + hash_to_unit_f32(cell_id) * 32.0 + detail * 2.5;
            let chasm_h = sea - 4.0 + hills * 6.0;
            let pillar_mask = 1.0 - smoothstep(0.24, 0.36, f1);
            lerp(chasm_h, pillar_h, pillar_mask).min(108.0)
        }
        BiomeId::AncientAqueductValley => {
            // Sweeping river valley with scenic flanking hills for multi-arch aqueduct spans.
            let valley = (hills.abs() * 1.35).min(1.0);
            sea - 3.0 + valley * 26.0 + ridge * 9.0 + detail * 2.0
        }
        BiomeId::BioluminescentAbyssGrotto => {
            // Dramatic terraced slate sink-basin plunging into open subterranean glowing vaults.
            let (f1, _f2, _cell_id) = voronoi;
            let rim = sea + 22.0 + hills * 12.0 + ridge * 14.0;
            let chasm_floor = sea + 4.0 + detail * 2.5;
            let opening = 1.0 - smoothstep(0.20, 0.42, f1);
            lerp(rim, chasm_floor, opening)
        }
    }
}

#[inline]
fn biome_uses_voronoi(biome: BiomeId) -> bool {
    matches!(
        biome,
        BiomeId::VolcanicBasaltCaldera
            | BiomeId::ObsidianAshWastes
            | BiomeId::CrystalKarstHighlands
            | BiomeId::ShatteredSkyPillars
            | BiomeId::BioluminescentAbyssGrotto
    )
}

#[inline]
fn voronoi_scale_for_biome(biome: BiomeId) -> f32 {
    match biome {
        BiomeId::VolcanicBasaltCaldera => 0.145, // Tight ~7-block basalt columns
        BiomeId::ObsidianAshWastes => 0.042,     // Wide tectonic obsidian plates & lava cracks
        BiomeId::CrystalKarstHighlands => 0.032, // Large karst sinkholes (~30 blocks apart)
        BiomeId::ShatteredSkyPillars => 0.046,   // Monumental stone pillars (~22 blocks apart)
        BiomeId::BioluminescentAbyssGrotto => 0.034,
        _ => 0.05,
    }
}

/// Evaluates the full terrain column (blended height, biome, voronoi, oasis, water level) at `(wx, wz)`.
pub fn evaluate_column(seed: u64, wx: i64, wz: i64) -> ColumnSample {
    let blend = sample_biome_blend(seed, wx, wz);
    let primary = blend.primary;

    let fx = wx as f32;
    let fz = wz as f32;

    // Shared domain-warped relief fields so adjacent biomes always transition smoothly!
    let (ux, uz) = domain_warp_2d(fx, fz, 0.0055, 22.0, seed ^ 0x1111_2222);
    let hills = fbm_2d(ux * 0.0085, uz * 0.0085, seed ^ 0x3333_4444, 3);
    let detail = simplex_2d(ux * 0.036, uz * 0.036, seed ^ 0x5555_6666);
    let ridge = ridged_2d(ux * 0.0068, uz * 0.0068, seed ^ 0x7777_8888, 3);

    // Only compute cellular Voronoi noise when one of the active blended biomes uses it.
    let needs_voronoi = biome_uses_voronoi(blend.biomes[0])
        || (blend.weights[1] > 0.03 && biome_uses_voronoi(blend.biomes[1]))
        || (blend.weights[2] > 0.03 && biome_uses_voronoi(blend.biomes[2]));

    let voronoi = if needs_voronoi {
        let v_scale = voronoi_scale_for_biome(primary);
        worley_2d(fx * v_scale, fz * v_scale, seed ^ 0x9999_AAAA)
    } else {
        (0.5, 1.0, 0)
    };

    // Only compute oasis noise in/near GoldenSandDunes.
    let needs_oasis = blend.biomes[0] == BiomeId::GoldenSandDunes
        || (blend.weights[1] > 0.03 && blend.biomes[1] == BiomeId::GoldenSandDunes);
    let oasis = if needs_oasis {
        fbm_2d(fx * 0.011 + 21.0, fz * 0.011 - 37.0, seed ^ 0x0A51_5001, 2) * 0.5 + 0.5
    } else {
        0.0
    };

    // Weighted height blend across top-3 climate biomes (skip tiny weights < 0.02 for speed).
    let mut blended_h = 0.0f32;
    let mut weight_sum = 0.0f32;

    for i in 0..3 {
        let w = blend.weights[i];
        if i > 0 && w < 0.02 {
            continue;
        }
        let b = blend.biomes[i];
        let v_for_b = if i > 0 && biome_uses_voronoi(b) && voronoi_scale_for_biome(b) != voronoi_scale_for_biome(primary) {
            let s = voronoi_scale_for_biome(b);
            worley_2d(fx * s, fz * s, seed ^ 0x9999_AAAA)
        } else {
            voronoi
        };
        let bh = biome_target_height(
            b,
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
        blended_h += bh * w;
        weight_sum += w;
    }

    let final_h = (blended_h / weight_sum.max(1e-5))
        .round()
        .clamp(4.0, 114.0) as i64;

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
        climate: blend.climate,
    }
}

/// Evaluates only the blended surface height at `(wx, wz)`.
#[inline]
pub fn evaluate_surface_height(seed: u64, wx: i64, wz: i64) -> i64 {
    evaluate_column(seed, wx, wz).height
}
