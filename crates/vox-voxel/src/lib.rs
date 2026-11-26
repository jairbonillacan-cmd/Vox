//! Estructura de datos voxel de alto rendimiento:
//! - Chunks de `64 × 64 × 64` voxels (262,144 voxels por chunk).
//! - Subdivididos en `8 × 8 × 8` Bricks (512 bricks por chunk, 512 voxels por brick).
//! - Compresión automática: `Empty` (0 B), `Uniform` (2 B), o `Detailed` con
//!   máscara de ocupación `[u64; 8]` (512 bits) + paleta compacta.
//! - Catálogo congelado de 70 materiales artísticos (71 IDs incluyendo `AIR`) y 83 capas de textura.
//! - Binary Greedy Meshing multihilo con Smooth Ambient Occlusion por vértice, 4 streams
//!   (`opaque`, `foliage`, `flora`, `water`) y generación rápida LOD 2× / LOD 4×.

pub mod brickmap;
pub mod mesher;

use serde::{Deserialize, Serialize};
use vox_core::ChunkPos;

pub const CHUNK_SIZE: usize = 64;
pub const BRICK_SIZE: usize = 8;
pub const BRICKS_PER_AXIS: usize = CHUNK_SIZE / BRICK_SIZE; // 8
pub const BRICKS_PER_CHUNK: usize = BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS; // 512
pub const VOXELS_PER_BRICK: usize = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE; // 512

/// Número total de IDs de material registrados (incluyendo `VoxelId::AIR`).
pub const MATERIAL_COUNT: usize = 71;
/// Capacidad fija de la tabla de materiales en GPU (`GpuBrickmap`).
pub const MAX_GPU_MATERIALS: usize = 128;

/// Índices de capas dentro del `Texture2DArray` pixel-art 16×16 PBR.
pub mod tile {
    // --- Capas base 0..=15 (compatibles con Hito 1) ---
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
    pub const GLOW_MUSHROOM_CYAN: u16 = 10;
    pub const SAND: u16 = 11;
    pub const SLATE: u16 = 12;
    pub const RUIN_BRICK: u16 = 13;
    pub const MOSS_STONE: u16 = 14;
    pub const WILDFLOWER_BLUE: u16 = 15;

    // --- Piedras, estratos y ruinas (16..=30) ---
    pub const GRANITE: u16 = 16;
    pub const LIMESTONE: u16 = 17;
    pub const CHALK: u16 = 18;
    pub const BASALT: u16 = 19;
    pub const BASALT_TOP: u16 = 20;
    pub const OBSIDIAN: u16 = 21;
    pub const TERRACOTTA_RED: u16 = 22;
    pub const TERRACOTTA_ORANGE: u16 = 23;
    pub const TERRACOTTA_OCHRE: u16 = 24;
    pub const TERRACOTTA_BROWN: u16 = 25;
    pub const SANDSTONE: u16 = 26;
    pub const RED_SANDSTONE: u16 = 27;
    pub const DARK_RUIN_BRICK: u16 = 28;
    pub const ANCIENT_PILLAR_SIDE: u16 = 29;
    pub const ANCIENT_PILLAR_TOP: u16 = 30;

    // --- Suelos, pastos de biomas, nieve y hielo (31..=50) ---
    pub const GRASS_AUTUMN_TOP: u16 = 31;
    pub const GRASS_AUTUMN_SIDE: u16 = 32;
    pub const GRASS_TAIGA_TOP: u16 = 33;
    pub const GRASS_TAIGA_SIDE: u16 = 34;
    pub const GRASS_SAVANNA_TOP: u16 = 35;
    pub const GRASS_SAVANNA_SIDE: u16 = 36;
    pub const GRASS_LAVENDER_TOP: u16 = 37;
    pub const GRASS_LAVENDER_SIDE: u16 = 38;
    pub const GRASS_SWAMP_TOP: u16 = 39;
    pub const GRASS_SWAMP_SIDE: u16 = 40;
    pub const PODZOL_TOP: u16 = 41;
    pub const PODZOL_SIDE: u16 = 42;
    pub const MUD: u16 = 43;
    pub const WHITE_SAND: u16 = 44;
    pub const RED_SAND: u16 = 45;
    pub const ASH: u16 = 46;
    pub const SNOW: u16 = 47;
    pub const PACKED_ICE: u16 = 48;
    pub const GLACIER_ICE: u16 = 49;
    pub const SNOW_GRASS_SIDE: u16 = 50;

    // --- Maderas, cortezas y follajes (51..=68) ---
    pub const WOOD_TOP_DARK: u16 = 51;
    pub const WOOD_TOP_REDWOOD: u16 = 52;
    pub const PINE_SIDE: u16 = 53;
    pub const REDWOOD_SIDE: u16 = 54;
    pub const CHERRY_SIDE: u16 = 55;
    pub const ACACIA_SIDE: u16 = 56;
    pub const CYPRESS_SIDE: u16 = 57;
    pub const BAMBOO_SIDE: u16 = 58;
    pub const BAMBOO_TOP: u16 = 59;
    pub const PALM_SIDE: u16 = 60;
    pub const LEAVES_OAK: u16 = 61;
    pub const LEAVES_CRIMSON: u16 = 62;
    pub const LEAVES_PINE: u16 = 63;
    pub const LEAVES_REDWOOD: u16 = 64;
    pub const LEAVES_CHERRY: u16 = 65;
    pub const LEAVES_JUNGLE: u16 = 66;
    pub const LEAVES_ACACIA: u16 = 67;
    pub const LEAVES_PALM: u16 = 68;

    // --- Flora, emisivos y aguas (69..=82) ---
    pub const SWAMP_WATER: u16 = 69;
    pub const LAVA_MAGMA: u16 = 70;
    pub const GLOW_MUSHROOM_MAGENTA: u16 = 71;
    pub const MUSHROOM_STEM: u16 = 72;
    pub const AMETHYST_CRYSTAL: u16 = 73;
    pub const CORAL_BLUE: u16 = 74;
    pub const CORAL_PINK: u16 = 75;
    pub const CORAL_GOLD: u16 = 76;
    pub const LANTERN_WARM: u16 = 77;
    pub const WILDFLOWER_GOLD: u16 = 78;
    pub const LAVENDER_TUFT: u16 = 79;
    pub const TALL_GRASS: u16 = 80;
    pub const FERN: u16 = 81;
    pub const LILYPAD: u16 = 82;

    pub const LAYER_COUNT: u32 = 83;
}

/// Metadatos visuales PBR y de interfaz para cada material voxel.
/// Compartido entre RTGI/LOD (`vox-render`), `GpuBrickmap` (`vox-voxel`) y HUD/Inventario (`vox-ui`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialVisual {
    /// Albedo lineal dominante `[r, g, b]` en `0.0..=1.0` (para rebote GI, LOD y swatches UI).
    pub albedo_rgb: [f32; 3],
    /// Rugosidad PBR (`0.0` espejo .. `1.0` mate).
    pub roughness: f32,
    /// Emisión HDR lineal `[r, g, b]` (`[0.0; 3]` si no emite luz).
    pub emissive_rgb: [f32; 3],
    /// Opacidad (`0.0` aire .. `1.0` completamente sólido).
    pub opacity: f32,
    /// True para hojas y flora orgánica (viento / pasada foliage).
    pub is_foliage: bool,
    /// True para materiales de agua refractiva.
    pub is_water: bool,
    /// Nombre legible para hotbar e inventario.
    pub display_name: &'static str,
    /// Categoría de inventario (`Stone`, `Soil`, `Wood`, `Foliage`, `Flora`, `Water`, `Emissive`, `Ruin`).
    pub category: &'static str,
}

/// Identificador compacto de material voxel (hasta 65,535 tipos de bloque).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct VoxelId(pub u16);

impl VoxelId {
    // --- IDs base 0..=14 (preservados para compatibilidad Hito 1) ---
    pub const AIR: Self = Self(0);
    pub const STONE: Self = Self(1);
    pub const GRASS: Self = Self(2);
    pub const GRASS_LUSH: Self = Self::GRASS;
    pub const DIRT: Self = Self(3);
    pub const BIRCH_LOG: Self = Self(4);
    pub const LEAVES: Self = Self(5);
    pub const LEAVES_BIRCH: Self = Self::LEAVES;
    pub const WATER: Self = Self(6);
    pub const GLOW_MUSHROOM: Self = Self(7);
    pub const GLOW_MUSHROOM_CYAN: Self = Self::GLOW_MUSHROOM;
    pub const LEAVES_GOLD: Self = Self(8);
    pub const OAK_LOG: Self = Self(9);
    pub const SAND: Self = Self(10);
    pub const SLATE: Self = Self(11);
    pub const RUIN_BRICK: Self = Self(12);
    pub const MOSS_STONE: Self = Self(13);
    pub const WILDFLOWER_BLUE: Self = Self(14);

    // --- Piedras, estratos y arquitectura antigua (15..=27) ---
    pub const GRANITE: Self = Self(15);
    pub const LIMESTONE: Self = Self(16);
    pub const CHALK: Self = Self(17);
    pub const BASALT: Self = Self(18);
    pub const OBSIDIAN: Self = Self(19);
    pub const TERRACOTTA_RED: Self = Self(20);
    pub const TERRACOTTA_ORANGE: Self = Self(21);
    pub const TERRACOTTA_OCHRE: Self = Self(22);
    pub const TERRACOTTA_BROWN: Self = Self(23);
    pub const SANDSTONE: Self = Self(24);
    pub const RED_SANDSTONE: Self = Self(25);
    pub const DARK_RUIN_BRICK: Self = Self(26);
    pub const ANCIENT_PILLAR: Self = Self(27);

    // --- Suelos, nieve y hielo (28..=40) ---
    pub const GRASS_AUTUMN: Self = Self(28);
    pub const GRASS_TAIGA: Self = Self(29);
    pub const GRASS_SAVANNA: Self = Self(30);
    pub const GRASS_LAVENDER: Self = Self(31);
    pub const GRASS_SWAMP: Self = Self(32);
    pub const PODZOL: Self = Self(33);
    pub const MUD: Self = Self(34);
    pub const WHITE_SAND: Self = Self(35);
    pub const RED_SAND: Self = Self(36);
    pub const ASH: Self = Self(37);
    pub const SNOW: Self = Self(38);
    pub const PACKED_ICE: Self = Self(39);
    pub const GLACIER_ICE: Self = Self(40);

    // --- Maderas y follajes (41..=55) ---
    pub const PINE_LOG: Self = Self(41);
    pub const REDWOOD_LOG: Self = Self(42);
    pub const CHERRY_LOG: Self = Self(43);
    pub const ACACIA_LOG: Self = Self(44);
    pub const CYPRESS_LOG: Self = Self(45);
    pub const BAMBOO_STALK: Self = Self(46);
    pub const PALM_LOG: Self = Self(47);
    pub const LEAVES_OAK: Self = Self(48);
    pub const LEAVES_CRIMSON: Self = Self(49);
    pub const LEAVES_PINE: Self = Self(50);
    pub const LEAVES_REDWOOD: Self = Self(51);
    pub const LEAVES_CHERRY: Self = Self(52);
    pub const LEAVES_JUNGLE: Self = Self(53);
    pub const LEAVES_ACACIA: Self = Self(54);
    pub const LEAVES_PALM: Self = Self(55);

    // --- Flora, emisivos y aguas (56..=70) ---
    pub const SWAMP_WATER: Self = Self(56);
    pub const LAVA_MAGMA: Self = Self(57);
    pub const GLOW_MUSHROOM_MAGENTA: Self = Self(58);
    pub const MUSHROOM_STEM: Self = Self(59);
    pub const AMETHYST_CRYSTAL: Self = Self(60);
    pub const CORAL_BLUE: Self = Self(61);
    pub const CORAL_PINK: Self = Self(62);
    pub const CORAL_GOLD: Self = Self(63);
    pub const LANTERN_WARM: Self = Self(64);
    pub const WILDFLOWER_GOLD: Self = Self(65);
    pub const LAVENDER_TUFT: Self = Self(66);
    pub const TALL_GRASS: Self = Self(67);
    pub const FERN: Self = Self(68);
    pub const LILYPAD: Self = Self(69);
    pub const SNOW_CAP: Self = Self(70);

    /// Lista completa de los 70 materiales colocables (todos excepto `AIR`).
    pub const ALL_PLACEABLE: &'static [VoxelId] = &[
        Self::STONE,
        Self::GRASS,
        Self::DIRT,
        Self::BIRCH_LOG,
        Self::LEAVES,
        Self::WATER,
        Self::GLOW_MUSHROOM,
        Self::LEAVES_GOLD,
        Self::OAK_LOG,
        Self::SAND,
        Self::SLATE,
        Self::RUIN_BRICK,
        Self::MOSS_STONE,
        Self::WILDFLOWER_BLUE,
        Self::GRANITE,
        Self::LIMESTONE,
        Self::CHALK,
        Self::BASALT,
        Self::OBSIDIAN,
        Self::TERRACOTTA_RED,
        Self::TERRACOTTA_ORANGE,
        Self::TERRACOTTA_OCHRE,
        Self::TERRACOTTA_BROWN,
        Self::SANDSTONE,
        Self::RED_SANDSTONE,
        Self::DARK_RUIN_BRICK,
        Self::ANCIENT_PILLAR,
        Self::GRASS_AUTUMN,
        Self::GRASS_TAIGA,
        Self::GRASS_SAVANNA,
        Self::GRASS_LAVENDER,
        Self::GRASS_SWAMP,
        Self::PODZOL,
        Self::MUD,
        Self::WHITE_SAND,
        Self::RED_SAND,
        Self::ASH,
        Self::SNOW,
        Self::PACKED_ICE,
        Self::GLACIER_ICE,
        Self::PINE_LOG,
        Self::REDWOOD_LOG,
        Self::CHERRY_LOG,
        Self::ACACIA_LOG,
        Self::CYPRESS_LOG,
        Self::BAMBOO_STALK,
        Self::PALM_LOG,
        Self::LEAVES_OAK,
        Self::LEAVES_CRIMSON,
        Self::LEAVES_PINE,
        Self::LEAVES_REDWOOD,
        Self::LEAVES_CHERRY,
        Self::LEAVES_JUNGLE,
        Self::LEAVES_ACACIA,
        Self::LEAVES_PALM,
        Self::SWAMP_WATER,
        Self::LAVA_MAGMA,
        Self::GLOW_MUSHROOM_MAGENTA,
        Self::MUSHROOM_STEM,
        Self::AMETHYST_CRYSTAL,
        Self::CORAL_BLUE,
        Self::CORAL_PINK,
        Self::CORAL_GOLD,
        Self::LANTERN_WARM,
        Self::WILDFLOWER_GOLD,
        Self::LAVENDER_TUFT,
        Self::TALL_GRASS,
        Self::FERN,
        Self::LILYPAD,
        Self::SNOW_CAP,
    ];

    #[inline]
    pub const fn is_air(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_water(self) -> bool {
        matches!(self.0, 6 | 56)
    }

    /// `true` para flora no cúbica 3D (quads cruzados `X`, nenúfares planos y corales)
    /// emitida con `ALPHA_CUTOUT` en `ChunkMesh::flora`.
    /// No ocluye terreno subyacente, no bloquea el paso ni obstruye sombras solares DDA.
    #[inline]
    pub const fn is_cross_flora(self) -> bool {
        matches!(self.0, 14 | 61..=63 | 65..=69)
    }

    /// `true` para hojas de copa de árbol (`LEAVES_*`), que emiten volumen en `foliage`
    /// más flecos plumosos sub-voxel exteriores (`ALPHA_CUTOUT`) en `flora`.
    #[inline]
    pub const fn is_tree_leaves(self) -> bool {
        matches!(self.0, 5 | 8 | 48..=55)
    }

    /// `true` para corales arrecifales sumergidos (`CORAL_BLUE`, `CORAL_PINK`, `CORAL_GOLD`).
    #[inline]
    pub const fn is_submerged_coral(self) -> bool {
        matches!(self.0, 61..=63)
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        self.0 != 0 && !self.is_water() && !self.is_cross_flora()
    }

    #[inline]
    pub const fn is_foliage(self) -> bool {
        matches!(
            self.0,
            5 | 8 | 14 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 65 | 66 | 67 | 68 | 69
        )
    }

    #[inline]
    pub const fn has_wind_sway(self) -> bool {
        self.is_foliage()
    }

    #[inline]
    pub const fn is_emissive(self) -> bool {
        matches!(self.0, 7 | 57 | 58 | 60 | 64)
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
            7 => tile::GLOW_MUSHROOM_CYAN,
            8 => tile::LEAVES_GOLD,
            9 => match face_dir {
                2 | 3 => tile::WOOD_TOP_DARK,
                _ => tile::OAK_SIDE,
            },
            10 => tile::SAND,
            11 => tile::SLATE,
            12 => tile::RUIN_BRICK,
            13 => tile::MOSS_STONE,
            14 => tile::WILDFLOWER_BLUE,
            15 => tile::GRANITE,
            16 => tile::LIMESTONE,
            17 => tile::CHALK,
            18 => match face_dir {
                2 | 3 => tile::BASALT_TOP,
                _ => tile::BASALT,
            },
            19 => tile::OBSIDIAN,
            20 => tile::TERRACOTTA_RED,
            21 => tile::TERRACOTTA_ORANGE,
            22 => tile::TERRACOTTA_OCHRE,
            23 => tile::TERRACOTTA_BROWN,
            24 => tile::SANDSTONE,
            25 => tile::RED_SANDSTONE,
            26 => tile::DARK_RUIN_BRICK,
            27 => match face_dir {
                2 | 3 => tile::ANCIENT_PILLAR_TOP,
                _ => tile::ANCIENT_PILLAR_SIDE,
            },
            28 => match face_dir {
                2 => tile::GRASS_AUTUMN_TOP,
                3 => tile::DIRT,
                _ => tile::GRASS_AUTUMN_SIDE,
            },
            29 => match face_dir {
                2 => tile::GRASS_TAIGA_TOP,
                3 => tile::DIRT,
                _ => tile::GRASS_TAIGA_SIDE,
            },
            30 => match face_dir {
                2 => tile::GRASS_SAVANNA_TOP,
                3 => tile::DIRT,
                _ => tile::GRASS_SAVANNA_SIDE,
            },
            31 => match face_dir {
                2 => tile::GRASS_LAVENDER_TOP,
                3 => tile::DIRT,
                _ => tile::GRASS_LAVENDER_SIDE,
            },
            32 => match face_dir {
                2 => tile::GRASS_SWAMP_TOP,
                3 => tile::MUD,
                _ => tile::GRASS_SWAMP_SIDE,
            },
            33 => match face_dir {
                2 => tile::PODZOL_TOP,
                3 => tile::DIRT,
                _ => tile::PODZOL_SIDE,
            },
            34 => tile::MUD,
            35 => tile::WHITE_SAND,
            36 => tile::RED_SAND,
            37 => tile::ASH,
            38 => tile::SNOW,
            39 => tile::PACKED_ICE,
            40 => tile::GLACIER_ICE,
            41 => match face_dir {
                2 | 3 => tile::WOOD_TOP_DARK,
                _ => tile::PINE_SIDE,
            },
            42 => match face_dir {
                2 | 3 => tile::WOOD_TOP_REDWOOD,
                _ => tile::REDWOOD_SIDE,
            },
            43 => match face_dir {
                2 | 3 => tile::WOOD_TOP_REDWOOD,
                _ => tile::CHERRY_SIDE,
            },
            44 => match face_dir {
                2 | 3 => tile::WOOD_TOP_DARK,
                _ => tile::ACACIA_SIDE,
            },
            45 => match face_dir {
                2 | 3 => tile::WOOD_TOP_DARK,
                _ => tile::CYPRESS_SIDE,
            },
            46 => match face_dir {
                2 | 3 => tile::BAMBOO_TOP,
                _ => tile::BAMBOO_SIDE,
            },
            47 => match face_dir {
                2 | 3 => tile::WOOD_TOP_DARK,
                _ => tile::PALM_SIDE,
            },
            48 => tile::LEAVES_OAK,
            49 => tile::LEAVES_CRIMSON,
            50 => tile::LEAVES_PINE,
            51 => tile::LEAVES_REDWOOD,
            52 => tile::LEAVES_CHERRY,
            53 => tile::LEAVES_JUNGLE,
            54 => tile::LEAVES_ACACIA,
            55 => tile::LEAVES_PALM,
            56 => tile::SWAMP_WATER,
            57 => tile::LAVA_MAGMA,
            58 => {
                if face_dir == 3 {
                    tile::GLOW_MUSHROOM_CYAN
                } else {
                    tile::GLOW_MUSHROOM_MAGENTA
                }
            }
            59 => tile::MUSHROOM_STEM,
            60 => tile::AMETHYST_CRYSTAL,
            61 => tile::CORAL_BLUE,
            62 => tile::CORAL_PINK,
            63 => tile::CORAL_GOLD,
            64 => tile::LANTERN_WARM,
            65 => tile::WILDFLOWER_GOLD,
            66 => tile::LAVENDER_TUFT,
            67 => tile::TALL_GRASS,
            68 => tile::FERN,
            69 => tile::LILYPAD,
            70 => match face_dir {
                2 => tile::SNOW,
                3 => tile::DIRT,
                _ => tile::SNOW_GRASS_SIDE,
            },
            _ => tile::STONE,
        }
    }

    /// Devuelve las propiedades visuales PBR, emisividad y metadatos UI del material.
    pub const fn visual(&self) -> MaterialVisual {
        match self.0 {
            0 => MaterialVisual {
                albedo_rgb: [0.0, 0.0, 0.0],
                roughness: 1.0,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.0,
                is_foliage: false,
                is_water: false,
                display_name: "Air",
                category: "System",
            },
            1 => MaterialVisual {
                albedo_rgb: [0.52, 0.54, 0.56],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Stone",
                category: "Stone",
            },
            2 => MaterialVisual {
                albedo_rgb: [0.35, 0.56, 0.24],
                roughness: 0.90,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Lush Grass",
                category: "Soil",
            },
            3 => MaterialVisual {
                albedo_rgb: [0.45, 0.33, 0.24],
                roughness: 0.92,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Dirt",
                category: "Soil",
            },
            4 => MaterialVisual {
                albedo_rgb: [0.87, 0.85, 0.81],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Birch Log",
                category: "Wood",
            },
            5 => MaterialVisual {
                albedo_rgb: [0.27, 0.52, 0.22],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Birch Leaves",
                category: "Foliage",
            },
            6 => MaterialVisual {
                albedo_rgb: [0.16, 0.54, 0.66],
                roughness: 0.08,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.68,
                is_foliage: false,
                is_water: true,
                display_name: "Crystal Water",
                category: "Water",
            },
            7 => MaterialVisual {
                albedo_rgb: [0.18, 0.90, 0.87],
                roughness: 0.38,
                emissive_rgb: [0.18, 2.20, 2.10],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Cyan Glow Mushroom",
                category: "Emissive",
            },
            8 => MaterialVisual {
                albedo_rgb: [0.80, 0.57, 0.18],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Golden Leaves",
                category: "Foliage",
            },
            9 => MaterialVisual {
                albedo_rgb: [0.37, 0.27, 0.19],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Oak Log",
                category: "Wood",
            },
            10 => MaterialVisual {
                albedo_rgb: [0.84, 0.77, 0.58],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Golden Sand",
                category: "Soil",
            },
            11 => MaterialVisual {
                albedo_rgb: [0.30, 0.33, 0.38],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Slate",
                category: "Stone",
            },
            12 => MaterialVisual {
                albedo_rgb: [0.71, 0.70, 0.66],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Ruin Brick",
                category: "Ruin",
            },
            13 => MaterialVisual {
                albedo_rgb: [0.39, 0.50, 0.37],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Moss Stone",
                category: "Ruin",
            },
            14 => MaterialVisual {
                albedo_rgb: [0.38, 0.64, 0.82],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Blue Wildflower",
                category: "Flora",
            },
            15 => MaterialVisual {
                albedo_rgb: [0.64, 0.50, 0.46],
                roughness: 0.80,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Granite",
                category: "Stone",
            },
            16 => MaterialVisual {
                albedo_rgb: [0.76, 0.74, 0.67],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Limestone",
                category: "Stone",
            },
            17 => MaterialVisual {
                albedo_rgb: [0.91, 0.90, 0.86],
                roughness: 0.92,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Chalk",
                category: "Stone",
            },
            18 => MaterialVisual {
                albedo_rgb: [0.22, 0.23, 0.25],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Basalt",
                category: "Stone",
            },
            19 => MaterialVisual {
                albedo_rgb: [0.11, 0.09, 0.15],
                roughness: 0.28,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Obsidian",
                category: "Stone",
            },
            20 => MaterialVisual {
                albedo_rgb: [0.68, 0.30, 0.22],
                roughness: 0.85,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Red Terracotta",
                category: "Stone",
            },
            21 => MaterialVisual {
                albedo_rgb: [0.78, 0.44, 0.24],
                roughness: 0.85,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Orange Terracotta",
                category: "Stone",
            },
            22 => MaterialVisual {
                albedo_rgb: [0.80, 0.62, 0.32],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Ochre Terracotta",
                category: "Stone",
            },
            23 => MaterialVisual {
                albedo_rgb: [0.47, 0.31, 0.22],
                roughness: 0.87,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Brown Terracotta",
                category: "Stone",
            },
            24 => MaterialVisual {
                albedo_rgb: [0.82, 0.73, 0.52],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Sandstone",
                category: "Stone",
            },
            25 => MaterialVisual {
                albedo_rgb: [0.74, 0.42, 0.27],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Red Sandstone",
                category: "Stone",
            },
            26 => MaterialVisual {
                albedo_rgb: [0.35, 0.36, 0.38],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Dark Ruin Brick",
                category: "Ruin",
            },
            27 => MaterialVisual {
                albedo_rgb: [0.78, 0.76, 0.70],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Ancient Pillar",
                category: "Ruin",
            },
            28 => MaterialVisual {
                albedo_rgb: [0.66, 0.50, 0.22],
                roughness: 0.90,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Autumn Grass",
                category: "Soil",
            },
            29 => MaterialVisual {
                albedo_rgb: [0.26, 0.42, 0.30],
                roughness: 0.90,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Taiga Grass",
                category: "Soil",
            },
            30 => MaterialVisual {
                albedo_rgb: [0.66, 0.62, 0.30],
                roughness: 0.90,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Savanna Grass",
                category: "Soil",
            },
            31 => MaterialVisual {
                albedo_rgb: [0.50, 0.44, 0.64],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Lavender Grass",
                category: "Soil",
            },
            32 => MaterialVisual {
                albedo_rgb: [0.28, 0.39, 0.25],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Swamp Grass",
                category: "Soil",
            },
            33 => MaterialVisual {
                albedo_rgb: [0.42, 0.29, 0.18],
                roughness: 0.94,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Podzol",
                category: "Soil",
            },
            34 => MaterialVisual {
                albedo_rgb: [0.27, 0.22, 0.18],
                roughness: 0.62,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Mud",
                category: "Soil",
            },
            35 => MaterialVisual {
                albedo_rgb: [0.92, 0.90, 0.83],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "White Sand",
                category: "Soil",
            },
            36 => MaterialVisual {
                albedo_rgb: [0.76, 0.42, 0.24],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Red Sand",
                category: "Soil",
            },
            37 => MaterialVisual {
                albedo_rgb: [0.33, 0.33, 0.35],
                roughness: 0.95,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Volcanic Ash",
                category: "Soil",
            },
            38 => MaterialVisual {
                albedo_rgb: [0.94, 0.96, 0.99],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Snow",
                category: "Soil",
            },
            39 => MaterialVisual {
                albedo_rgb: [0.64, 0.82, 0.94],
                roughness: 0.24,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Packed Ice",
                category: "Stone",
            },
            40 => MaterialVisual {
                albedo_rgb: [0.46, 0.76, 0.95],
                roughness: 0.14,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.88,
                is_foliage: false,
                is_water: false,
                display_name: "Glacier Ice",
                category: "Stone",
            },
            41 => MaterialVisual {
                albedo_rgb: [0.31, 0.23, 0.17],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Pine Log",
                category: "Wood",
            },
            42 => MaterialVisual {
                albedo_rgb: [0.46, 0.22, 0.15],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Redwood Log",
                category: "Wood",
            },
            43 => MaterialVisual {
                albedo_rgb: [0.36, 0.22, 0.24],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Cherry Log",
                category: "Wood",
            },
            44 => MaterialVisual {
                albedo_rgb: [0.47, 0.43, 0.37],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Acacia Log",
                category: "Wood",
            },
            45 => MaterialVisual {
                albedo_rgb: [0.34, 0.30, 0.25],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Cypress Log",
                category: "Wood",
            },
            46 => MaterialVisual {
                albedo_rgb: [0.40, 0.65, 0.26],
                roughness: 0.56,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Bamboo Stalk",
                category: "Wood",
            },
            47 => MaterialVisual {
                albedo_rgb: [0.56, 0.44, 0.30],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Palm Log",
                category: "Wood",
            },
            48 => MaterialVisual {
                albedo_rgb: [0.22, 0.46, 0.19],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Oak Leaves",
                category: "Foliage",
            },
            49 => MaterialVisual {
                albedo_rgb: [0.72, 0.22, 0.18],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Crimson Leaves",
                category: "Foliage",
            },
            50 => MaterialVisual {
                albedo_rgb: [0.16, 0.34, 0.24],
                roughness: 0.80,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Pine Needles",
                category: "Foliage",
            },
            51 => MaterialVisual {
                albedo_rgb: [0.18, 0.38, 0.22],
                roughness: 0.80,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Redwood Leaves",
                category: "Foliage",
            },
            52 => MaterialVisual {
                albedo_rgb: [0.94, 0.68, 0.78],
                roughness: 0.72,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Cherry Blossoms",
                category: "Foliage",
            },
            53 => MaterialVisual {
                albedo_rgb: [0.16, 0.50, 0.18],
                roughness: 0.74,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Jungle Leaves",
                category: "Foliage",
            },
            54 => MaterialVisual {
                albedo_rgb: [0.46, 0.55, 0.22],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Acacia Leaves",
                category: "Foliage",
            },
            55 => MaterialVisual {
                albedo_rgb: [0.30, 0.58, 0.22],
                roughness: 0.74,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Palm Fronds",
                category: "Foliage",
            },
            56 => MaterialVisual {
                albedo_rgb: [0.18, 0.30, 0.22],
                roughness: 0.16,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.80,
                is_foliage: false,
                is_water: true,
                display_name: "Swamp Water",
                category: "Water",
            },
            57 => MaterialVisual {
                albedo_rgb: [0.96, 0.36, 0.08],
                roughness: 0.45,
                emissive_rgb: [3.20, 0.95, 0.18],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Lava Magma",
                category: "Emissive",
            },
            58 => MaterialVisual {
                albedo_rgb: [0.34, 0.16, 0.56],
                roughness: 0.44,
                emissive_rgb: [0.88, 0.34, 1.85],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Violet Glow Mushroom",
                category: "Emissive",
            },
            59 => MaterialVisual {
                albedo_rgb: [0.80, 0.78, 0.74],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Mushroom Stem",
                category: "Flora",
            },
            60 => MaterialVisual {
                albedo_rgb: [0.64, 0.34, 0.90],
                roughness: 0.18,
                emissive_rgb: [1.35, 0.45, 2.20],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Amethyst Crystal",
                category: "Emissive",
            },
            61 => MaterialVisual {
                albedo_rgb: [0.22, 0.56, 0.86],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Blue Coral",
                category: "Flora",
            },
            62 => MaterialVisual {
                albedo_rgb: [0.92, 0.42, 0.58],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Pink Coral",
                category: "Flora",
            },
            63 => MaterialVisual {
                albedo_rgb: [0.94, 0.74, 0.24],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Gold Coral",
                category: "Flora",
            },
            64 => MaterialVisual {
                albedo_rgb: [0.98, 0.82, 0.44],
                roughness: 0.32,
                emissive_rgb: [2.60, 1.75, 0.65],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Warm Lantern",
                category: "Emissive",
            },
            65 => MaterialVisual {
                albedo_rgb: [0.88, 0.76, 0.24],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Gold Wildflower",
                category: "Flora",
            },
            66 => MaterialVisual {
                albedo_rgb: [0.62, 0.44, 0.84],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Lavender Tuft",
                category: "Flora",
            },
            67 => MaterialVisual {
                albedo_rgb: [0.36, 0.60, 0.24],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Tall Grass",
                category: "Flora",
            },
            68 => MaterialVisual {
                albedo_rgb: [0.22, 0.48, 0.22],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Forest Fern",
                category: "Flora",
            },
            69 => MaterialVisual {
                albedo_rgb: [0.24, 0.54, 0.24],
                roughness: 0.64,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Lilypad",
                category: "Flora",
            },
            70 => MaterialVisual {
                albedo_rgb: [0.92, 0.95, 0.98],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Snow Cap",
                category: "Soil",
            },
            _ => MaterialVisual {
                albedo_rgb: [0.52, 0.54, 0.56],
                roughness: 0.86,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Unknown Stone",
                category: "Stone",
            },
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
    use std::collections::HashSet;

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

    #[test]
    fn material_catalog_integrity_and_tile_bounds() {
        assert_eq!(VoxelId::ALL_PLACEABLE.len(), MATERIAL_COUNT - 1);
        assert!(VoxelId::ALL_PLACEABLE.len() >= 64);

        let mut seen = HashSet::new();
        for &id in VoxelId::ALL_PLACEABLE {
            assert!(!id.is_air());
            assert!(seen.insert(id), "duplicate VoxelId in ALL_PLACEABLE: {id:?}");
            let vis = id.visual();
            assert!(!vis.display_name.is_empty());
            assert!(!vis.category.is_empty());
            assert_eq!(vis.is_water, id.is_water());
            assert_eq!(vis.is_foliage, id.is_foliage());
            let emissive_sum = vis.emissive_rgb[0] + vis.emissive_rgb[1] + vis.emissive_rgb[2];
            assert_eq!(emissive_sum > 0.0, id.is_emissive());
            assert_eq!(id.is_opaque(), !id.is_water() && !id.is_cross_flora());
            for face in 0..6u8 {
                let layer = id.tile_for_face(face);
                assert!(
                    (layer as u32) < tile::LAYER_COUNT,
                    "tile layer {layer} out of bounds for {id:?} face {face}"
                );
            }
        }

        // Verificar clasificación de flora cruzada, hojas de árbol y seta gigante púrpura/cian
        let cross_ids = [
            VoxelId::WILDFLOWER_BLUE,
            VoxelId::WILDFLOWER_GOLD,
            VoxelId::LAVENDER_TUFT,
            VoxelId::TALL_GRASS,
            VoxelId::FERN,
            VoxelId::LILYPAD,
            VoxelId::CORAL_BLUE,
            VoxelId::CORAL_PINK,
            VoxelId::CORAL_GOLD,
        ];
        for id in cross_ids {
            assert!(id.is_cross_flora(), "{id:?} must be cross flora");
            assert!(!id.is_opaque(), "{id:?} must not occlude terrain/DDA");
            assert!(!id.is_tree_leaves(), "{id:?} must not be tree leaves");
        }
        assert_eq!(
            VoxelId::ALL_PLACEABLE.iter().filter(|id| id.is_cross_flora()).count(),
            cross_ids.len()
        );
        assert_eq!(
            VoxelId::ALL_PLACEABLE.iter().filter(|id| id.is_tree_leaves()).count(),
            10
        );
        assert_eq!(
            VoxelId::GLOW_MUSHROOM_MAGENTA.tile_for_face(2),
            tile::GLOW_MUSHROOM_MAGENTA
        );
        assert_eq!(
            VoxelId::GLOW_MUSHROOM_MAGENTA.tile_for_face(3),
            tile::GLOW_MUSHROOM_CYAN
        );
    }
}
