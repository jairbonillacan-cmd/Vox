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
use vox_core::{ChunkPos, DimensionId};

pub const CHUNK_SIZE: usize = 64;
pub const BRICK_SIZE: usize = 8;
pub const BRICKS_PER_AXIS: usize = CHUNK_SIZE / BRICK_SIZE; // 8
pub const BRICKS_PER_CHUNK: usize = BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS; // 512
pub const VOXELS_PER_BRICK: usize = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE; // 512

/// Número total de IDs de material registrados (incluyendo `VoxelId::AIR`).
pub const MATERIAL_COUNT: usize = 106;
/// Capacidad fija de la tabla de materiales en GPU (`GpuBrickmap`).
pub const MAX_GPU_MATERIALS: usize = 128;

pub use tile::tile_slug;

/// Clasificación acústica de superficie para pasos, ruptura y colocación en `vox-audio`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SurfaceSoundKind {
    #[default]
    Stone = 0,
    Grass = 1,
    Wood = 2,
    Sand = 3,
    Snow = 4,
    Water = 5,
    Crystal = 6,
    Glass = 7,
    Metal = 8,
}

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

    // --- Tablones, decoración interior, mampostería y metales (83..=95) ---
    pub const OAK_PLANKS: u16 = 83;
    pub const BIRCH_PLANKS: u16 = 84;
    pub const REDWOOD_PLANKS: u16 = 85;
    pub const CHERRY_PLANKS: u16 = 86;
    pub const BOOKSHELF_SIDE: u16 = 87;
    pub const WOOD_CRATE: u16 = 88;
    pub const COBBLESTONE: u16 = 89;
    pub const STONE_BRICKS: u16 = 90;
    pub const CHISELED_STONE: u16 = 91;
    pub const CRACKED_BRICKS: u16 = 92;
    pub const MARBLE: u16 = 93;
    pub const COPPER_BLOCK: u16 = 94;
    pub const GOLD_BLOCK: u16 = 95;

    // --- Vidrios translúcidos, iluminación cálida y runas (96..=106) ---
    pub const GLASS: u16 = 96;
    pub const STAINED_GLASS_CYAN: u16 = 97;
    pub const STAINED_GLASS_AMBER: u16 = 98;
    pub const STAINED_GLASS_VIOLET: u16 = 99;
    pub const TORCH_EMISSIVE: u16 = 100;
    pub const BRAZIER_TOP: u16 = 101;
    pub const BRAZIER_SIDE: u16 = 102;
    pub const CAMPFIRE_TOP: u16 = 103;
    pub const CAMPFIRE_SIDE: u16 = 104;
    pub const GLOW_RUNE_GOLD: u16 = 105;
    pub const GLOW_RUNE_CYAN: u16 = 106;

    // --- Set dimensional Aetherium, Umbra y Portales (107..=121) ---
    pub const AETHER_STONE: u16 = 107;
    pub const AETHER_GRASS_TOP: u16 = 108;
    pub const AETHER_GRASS_SIDE: u16 = 109;
    pub const AETHER_LOG_SIDE: u16 = 110;
    pub const AETHER_LOG_TOP: u16 = 111;
    pub const AETHER_LEAVES: u16 = 112;
    pub const CLOUD_SOLID: u16 = 113;
    pub const GOLD_TEMPLE_BRICK: u16 = 114;
    pub const UMBRA_BASALT: u16 = 115;
    pub const UMBRA_MOSS: u16 = 116;
    pub const UMBRA_CRYSTAL: u16 = 117;
    pub const PORTAL_AETHER_FRAME: u16 = 118;
    pub const PORTAL_AETHER_CORE: u16 = 119;
    pub const PORTAL_UMBRA_FRAME: u16 = 120;
    pub const PORTAL_UMBRA_CORE: u16 = 121;

    pub const LAYER_COUNT: u32 = 122;

    /// Devuelve el slug único de archivo (`assets/textures/<slug>.png`) para cada capa del atlas.
    pub const fn tile_slug(layer: u16) -> &'static str {
        match layer {
            0 => "stone",
            1 => "grass_top",
            2 => "grass_side",
            3 => "dirt",
            4 => "birch_side",
            5 => "birch_top",
            6 => "leaves_green",
            7 => "leaves_gold",
            8 => "oak_side",
            9 => "water",
            10 => "glow_mushroom_cyan",
            11 => "sand",
            12 => "slate",
            13 => "ruin_brick",
            14 => "moss_stone",
            15 => "wildflower_blue",
            16 => "granite",
            17 => "limestone",
            18 => "chalk",
            19 => "basalt",
            20 => "basalt_top",
            21 => "obsidian",
            22 => "terracotta_red",
            23 => "terracotta_orange",
            24 => "terracotta_ochre",
            25 => "terracotta_brown",
            26 => "sandstone",
            27 => "red_sandstone",
            28 => "dark_ruin_brick",
            29 => "ancient_pillar_side",
            30 => "ancient_pillar_top",
            31 => "grass_autumn_top",
            32 => "grass_autumn_side",
            33 => "grass_taiga_top",
            34 => "grass_taiga_side",
            35 => "grass_savanna_top",
            36 => "grass_savanna_side",
            37 => "grass_lavender_top",
            38 => "grass_lavender_side",
            39 => "grass_swamp_top",
            40 => "grass_swamp_side",
            41 => "podzol_top",
            42 => "podzol_side",
            43 => "mud",
            44 => "white_sand",
            45 => "red_sand",
            46 => "ash",
            47 => "snow",
            48 => "packed_ice",
            49 => "glacier_ice",
            50 => "snow_grass_side",
            51 => "wood_top_dark",
            52 => "wood_top_redwood",
            53 => "pine_side",
            54 => "redwood_side",
            55 => "cherry_side",
            56 => "acacia_side",
            57 => "cypress_side",
            58 => "bamboo_side",
            59 => "bamboo_top",
            60 => "palm_side",
            61 => "leaves_oak",
            62 => "leaves_crimson",
            63 => "leaves_pine",
            64 => "leaves_redwood",
            65 => "leaves_cherry",
            66 => "leaves_jungle",
            67 => "leaves_acacia",
            68 => "leaves_palm",
            69 => "swamp_water",
            70 => "lava_magma",
            71 => "glow_mushroom_magenta",
            72 => "mushroom_stem",
            73 => "amethyst_crystal",
            74 => "coral_blue",
            75 => "coral_pink",
            76 => "coral_gold",
            77 => "lantern_warm",
            78 => "wildflower_gold",
            79 => "lavender_tuft",
            80 => "tall_grass",
            81 => "fern",
            82 => "lilypad",
            83 => "oak_planks",
            84 => "birch_planks",
            85 => "redwood_planks",
            86 => "cherry_planks",
            87 => "bookshelf_side",
            88 => "wood_crate",
            89 => "cobblestone",
            90 => "stone_bricks",
            91 => "chiseled_stone",
            92 => "cracked_bricks",
            93 => "marble",
            94 => "copper_block",
            95 => "gold_block",
            96 => "glass",
            97 => "stained_glass_cyan",
            98 => "stained_glass_amber",
            99 => "stained_glass_violet",
            100 => "torch_emissive",
            101 => "brazier_top",
            102 => "brazier_side",
            103 => "campfire_top",
            104 => "campfire_side",
            105 => "glow_rune_gold",
            106 => "glow_rune_cyan",
            107 => "aether_stone",
            108 => "aether_grass_top",
            109 => "aether_grass_side",
            110 => "aether_log_side",
            111 => "aether_log_top",
            112 => "aether_leaves",
            113 => "cloud_solid",
            114 => "gold_temple_brick",
            115 => "umbra_basalt",
            116 => "umbra_moss",
            117 => "umbra_crystal",
            118 => "portal_aether_frame",
            119 => "portal_aether_core",
            120 => "portal_umbra_frame",
            121 => "portal_umbra_core",
            _ => "stone",
        }
    }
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

    // --- Tablones de madera y decoración interior (71..=76) ---
    pub const OAK_PLANKS: Self = Self(71);
    pub const BIRCH_PLANKS: Self = Self(72);
    pub const REDWOOD_PLANKS: Self = Self(73);
    pub const CHERRY_PLANKS: Self = Self(74);
    pub const BOOKSHELF: Self = Self(75);
    pub const WOOD_CRATE: Self = Self(76);

    // --- Mampostería arquitectónica y metales (77..=83) ---
    pub const COBBLESTONE: Self = Self(77);
    pub const STONE_BRICKS: Self = Self(78);
    pub const CHISELED_STONE: Self = Self(79);
    pub const CRACKED_BRICKS: Self = Self(80);
    pub const MARBLE: Self = Self(81);
    pub const COPPER_BLOCK: Self = Self(82);
    pub const GOLD_BLOCK: Self = Self(83);

    // --- Vidrios translúcidos (84..=87) ---
    pub const GLASS: Self = Self(84);
    pub const STAINED_GLASS_CYAN: Self = Self(85);
    pub const STAINED_GLASS_AMBER: Self = Self(86);
    pub const STAINED_GLASS_VIOLET: Self = Self(87);

    // --- Iluminación cálida y runas emisivas (88..=92) ---
    pub const TORCH_EMISSIVE: Self = Self(88);
    pub const BRAZIER_FIRE: Self = Self(89);
    pub const CAMPFIRE: Self = Self(90);
    pub const GLOW_RUNE_GOLD: Self = Self(91);
    pub const GLOW_RUNE_CYAN: Self = Self(92);

    // --- Set dimensional Aetherium (93..=98) ---
    pub const AETHER_STONE: Self = Self(93);
    pub const AETHER_GRASS: Self = Self(94);
    pub const AETHER_LOG: Self = Self(95);
    pub const AETHER_LEAVES: Self = Self(96);
    pub const CLOUD_SOLID: Self = Self(97);
    pub const GOLD_TEMPLE_BRICK: Self = Self(98);

    // --- Set dimensional Umbra y Portales (99..=105) ---
    pub const UMBRA_BASALT: Self = Self(99);
    pub const UMBRA_MOSS: Self = Self(100);
    pub const UMBRA_CRYSTAL: Self = Self(101);
    pub const PORTAL_AETHER_FRAME: Self = Self(102);
    pub const PORTAL_AETHER_CORE: Self = Self(103);
    pub const PORTAL_UMBRA_FRAME: Self = Self(104);
    pub const PORTAL_UMBRA_CORE: Self = Self(105);

    /// Lista completa de los 105 materiales colocables (todos excepto `AIR`).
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
        Self::OAK_PLANKS,
        Self::BIRCH_PLANKS,
        Self::REDWOOD_PLANKS,
        Self::CHERRY_PLANKS,
        Self::BOOKSHELF,
        Self::WOOD_CRATE,
        Self::COBBLESTONE,
        Self::STONE_BRICKS,
        Self::CHISELED_STONE,
        Self::CRACKED_BRICKS,
        Self::MARBLE,
        Self::COPPER_BLOCK,
        Self::GOLD_BLOCK,
        Self::GLASS,
        Self::STAINED_GLASS_CYAN,
        Self::STAINED_GLASS_AMBER,
        Self::STAINED_GLASS_VIOLET,
        Self::TORCH_EMISSIVE,
        Self::BRAZIER_FIRE,
        Self::CAMPFIRE,
        Self::GLOW_RUNE_GOLD,
        Self::GLOW_RUNE_CYAN,
        Self::AETHER_STONE,
        Self::AETHER_GRASS,
        Self::AETHER_LOG,
        Self::AETHER_LEAVES,
        Self::CLOUD_SOLID,
        Self::GOLD_TEMPLE_BRICK,
        Self::UMBRA_BASALT,
        Self::UMBRA_MOSS,
        Self::UMBRA_CRYSTAL,
        Self::PORTAL_AETHER_FRAME,
        Self::PORTAL_AETHER_CORE,
        Self::PORTAL_UMBRA_FRAME,
        Self::PORTAL_UMBRA_CORE,
    ];

    #[inline]
    pub const fn is_air(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_water(self) -> bool {
        matches!(self.0, 6 | 56)
    }

    /// `true` para materiales translúcidos (vidrios, vitrales y núcleos de portal).
    #[inline]
    pub const fn is_translucent(self) -> bool {
        matches!(self.0, 84..=87 | 103 | 105)
    }

    /// `true` para núcleos de portal atravesables que transportan entre dimensiones.
    #[inline]
    pub const fn is_portal_core(self) -> bool {
        matches!(self.0, 103 | 105)
    }

    /// Devuelve la dimensión destino si este bloque es un núcleo de portal activo.
    #[inline]
    pub const fn portal_target_dimension(self) -> Option<DimensionId> {
        match self.0 {
            103 => Some(DimensionId::Aetherium),
            105 => Some(DimensionId::Umbra),
            _ => None,
        }
    }

    /// `true` para voxels atravesables por el jugador y entidades (aire, agua, flora cruzada y núcleos de portal).
    #[inline]
    pub const fn is_passable(self) -> bool {
        self.is_air() || self.is_water() || self.is_cross_flora() || self.is_portal_core()
    }

    /// `true` para flora no cúbica 3D (quads cruzados `X`, nenúfares planos y corales)
    /// emitida con `ALPHA_CUTOUT` en `ChunkMesh::flora`.
    /// No ocluye terreno subyacente, no bloquea el paso ni obstruye sombras solares DDA.
    #[inline]
    pub const fn is_cross_flora(self) -> bool {
        matches!(self.0, 14 | 61..=63 | 65..=69)
    }

    /// `true` para hojas de copa de árbol (`LEAVES_*` y `AETHER_LEAVES`), que emiten volumen en `foliage`
    /// más flecos plumosos sub-voxel exteriores (`ALPHA_CUTOUT`) en `flora`.
    #[inline]
    pub const fn is_tree_leaves(self) -> bool {
        matches!(self.0, 5 | 8 | 48..=55 | 96)
    }

    /// `true` para corales arrecifales sumergidos (`CORAL_BLUE`, `CORAL_PINK`, `CORAL_GOLD`).
    #[inline]
    pub const fn is_submerged_coral(self) -> bool {
        matches!(self.0, 61..=63)
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        self.0 != 0 && !self.is_water() && !self.is_cross_flora() && !self.is_translucent()
    }

    #[inline]
    pub const fn is_foliage(self) -> bool {
        matches!(
            self.0,
            5 | 8 | 14 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 65 | 66 | 67 | 68 | 69 | 96
        )
    }

    #[inline]
    pub const fn has_wind_sway(self) -> bool {
        self.is_foliage()
    }

    #[inline]
    pub const fn is_emissive(self) -> bool {
        matches!(
            self.0,
            7 | 57 | 58 | 60 | 64 | 88 | 89 | 90 | 91 | 92 | 100 | 101 | 103 | 105
        )
    }

    /// Clasificación acústica de superficie para pasos, ruptura y colocación en `vox-audio`.
    #[inline]
    pub const fn surface_sound(self) -> SurfaceSoundKind {
        match self.0 {
            6 | 56 => SurfaceSoundKind::Water,
            84..=87 => SurfaceSoundKind::Glass,
            64 | 82 | 83 | 98 => SurfaceSoundKind::Metal,
            39 | 40 | 60 | 101 | 103 | 105 => SurfaceSoundKind::Crystal,
            38 | 70 | 97 => SurfaceSoundKind::Snow,
            3 | 10 | 33..=37 => SurfaceSoundKind::Sand,
            4 | 9 | 41..=47 | 59 | 71..=76 | 90 | 95 => SurfaceSoundKind::Wood,
            2 | 5 | 8 | 14 | 28..=32 | 48..=55 | 61..=63 | 65..=69 | 94 | 96 | 100 => {
                SurfaceSoundKind::Grass
            }
            _ => SurfaceSoundKind::Stone,
        }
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
            71 => tile::OAK_PLANKS,
            72 => tile::BIRCH_PLANKS,
            73 => tile::REDWOOD_PLANKS,
            74 => tile::CHERRY_PLANKS,
            75 => match face_dir {
                2 | 3 => tile::OAK_PLANKS,
                _ => tile::BOOKSHELF_SIDE,
            },
            76 => tile::WOOD_CRATE,
            77 => tile::COBBLESTONE,
            78 => tile::STONE_BRICKS,
            79 => tile::CHISELED_STONE,
            80 => tile::CRACKED_BRICKS,
            81 => tile::MARBLE,
            82 => tile::COPPER_BLOCK,
            83 => tile::GOLD_BLOCK,
            84 => tile::GLASS,
            85 => tile::STAINED_GLASS_CYAN,
            86 => tile::STAINED_GLASS_AMBER,
            87 => tile::STAINED_GLASS_VIOLET,
            88 => tile::TORCH_EMISSIVE,
            89 => match face_dir {
                2 => tile::BRAZIER_TOP,
                3 => tile::BASALT_TOP,
                _ => tile::BRAZIER_SIDE,
            },
            90 => match face_dir {
                2 => tile::CAMPFIRE_TOP,
                3 => tile::OAK_PLANKS,
                _ => tile::CAMPFIRE_SIDE,
            },
            91 => tile::GLOW_RUNE_GOLD,
            92 => tile::GLOW_RUNE_CYAN,
            93 => tile::AETHER_STONE,
            94 => match face_dir {
                2 => tile::AETHER_GRASS_TOP,
                3 => tile::AETHER_STONE,
                _ => tile::AETHER_GRASS_SIDE,
            },
            95 => match face_dir {
                2 | 3 => tile::AETHER_LOG_TOP,
                _ => tile::AETHER_LOG_SIDE,
            },
            96 => tile::AETHER_LEAVES,
            97 => tile::CLOUD_SOLID,
            98 => tile::GOLD_TEMPLE_BRICK,
            99 => tile::UMBRA_BASALT,
            100 => match face_dir {
                3 => tile::UMBRA_BASALT,
                _ => tile::UMBRA_MOSS,
            },
            101 => tile::UMBRA_CRYSTAL,
            102 => tile::PORTAL_AETHER_FRAME,
            103 => tile::PORTAL_AETHER_CORE,
            104 => tile::PORTAL_UMBRA_FRAME,
            105 => tile::PORTAL_UMBRA_CORE,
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
            71 => MaterialVisual {
                albedo_rgb: [0.64, 0.48, 0.30],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Oak Planks",
                category: "Wood",
            },
            72 => MaterialVisual {
                albedo_rgb: [0.82, 0.75, 0.56],
                roughness: 0.76,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Birch Planks",
                category: "Wood",
            },
            73 => MaterialVisual {
                albedo_rgb: [0.54, 0.28, 0.19],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Redwood Planks",
                category: "Wood",
            },
            74 => MaterialVisual {
                albedo_rgb: [0.80, 0.56, 0.58],
                roughness: 0.74,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Cherry Planks",
                category: "Wood",
            },
            75 => MaterialVisual {
                albedo_rgb: [0.58, 0.42, 0.28],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Bookshelf",
                category: "Wood",
            },
            76 => MaterialVisual {
                albedo_rgb: [0.56, 0.41, 0.25],
                roughness: 0.84,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Wood Crate",
                category: "Wood",
            },
            77 => MaterialVisual {
                albedo_rgb: [0.48, 0.50, 0.52],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Cobblestone",
                category: "Stone",
            },
            78 => MaterialVisual {
                albedo_rgb: [0.56, 0.58, 0.60],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Stone Bricks",
                category: "Stone",
            },
            79 => MaterialVisual {
                albedo_rgb: [0.60, 0.61, 0.62],
                roughness: 0.78,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Chiseled Stone",
                category: "Ruin",
            },
            80 => MaterialVisual {
                albedo_rgb: [0.46, 0.47, 0.48],
                roughness: 0.88,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Cracked Bricks",
                category: "Ruin",
            },
            81 => MaterialVisual {
                albedo_rgb: [0.92, 0.91, 0.88],
                roughness: 0.36,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Marble",
                category: "Stone",
            },
            82 => MaterialVisual {
                albedo_rgb: [0.76, 0.45, 0.30],
                roughness: 0.32,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Copper Block",
                category: "Metal",
            },
            83 => MaterialVisual {
                albedo_rgb: [0.94, 0.76, 0.28],
                roughness: 0.24,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Gold Block",
                category: "Metal",
            },
            84 => MaterialVisual {
                albedo_rgb: [0.84, 0.92, 0.96],
                roughness: 0.08,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.30,
                is_foliage: false,
                is_water: false,
                display_name: "Glass",
                category: "Glass",
            },
            85 => MaterialVisual {
                albedo_rgb: [0.28, 0.78, 0.88],
                roughness: 0.10,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.44,
                is_foliage: false,
                is_water: false,
                display_name: "Cyan Stained Glass",
                category: "Glass",
            },
            86 => MaterialVisual {
                albedo_rgb: [0.92, 0.66, 0.22],
                roughness: 0.10,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.44,
                is_foliage: false,
                is_water: false,
                display_name: "Amber Stained Glass",
                category: "Glass",
            },
            87 => MaterialVisual {
                albedo_rgb: [0.64, 0.36, 0.88],
                roughness: 0.10,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 0.44,
                is_foliage: false,
                is_water: false,
                display_name: "Violet Stained Glass",
                category: "Glass",
            },
            88 => MaterialVisual {
                albedo_rgb: [0.98, 0.74, 0.30],
                roughness: 0.48,
                emissive_rgb: [2.80, 1.65, 0.50],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Emissive Torch",
                category: "Emissive",
            },
            89 => MaterialVisual {
                albedo_rgb: [0.94, 0.44, 0.14],
                roughness: 0.54,
                emissive_rgb: [3.10, 1.35, 0.32],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Fire Brazier",
                category: "Emissive",
            },
            90 => MaterialVisual {
                albedo_rgb: [0.82, 0.46, 0.20],
                roughness: 0.72,
                emissive_rgb: [2.75, 1.28, 0.36],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Campfire",
                category: "Emissive",
            },
            91 => MaterialVisual {
                albedo_rgb: [0.94, 0.78, 0.34],
                roughness: 0.36,
                emissive_rgb: [2.40, 1.80, 0.55],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Gold Glow Rune",
                category: "Emissive",
            },
            92 => MaterialVisual {
                albedo_rgb: [0.24, 0.84, 0.94],
                roughness: 0.36,
                emissive_rgb: [0.40, 2.15, 2.50],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Cyan Glow Rune",
                category: "Emissive",
            },
            93 => MaterialVisual {
                albedo_rgb: [0.78, 0.83, 0.90],
                roughness: 0.72,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Aether Stone",
                category: "Stone",
            },
            94 => MaterialVisual {
                albedo_rgb: [0.42, 0.78, 0.74],
                roughness: 0.82,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Aether Grass",
                category: "Soil",
            },
            95 => MaterialVisual {
                albedo_rgb: [0.84, 0.80, 0.72],
                roughness: 0.74,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Aether Log",
                category: "Wood",
            },
            96 => MaterialVisual {
                albedo_rgb: [0.56, 0.86, 0.88],
                roughness: 0.70,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: true,
                is_water: false,
                display_name: "Aether Leaves",
                category: "Foliage",
            },
            97 => MaterialVisual {
                albedo_rgb: [0.96, 0.97, 0.99],
                roughness: 0.92,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Solid Cloud",
                category: "Soil",
            },
            98 => MaterialVisual {
                albedo_rgb: [0.88, 0.74, 0.40],
                roughness: 0.34,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Gold Temple Brick",
                category: "Ruin",
            },
            99 => MaterialVisual {
                albedo_rgb: [0.16, 0.14, 0.20],
                roughness: 0.80,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Umbra Basalt",
                category: "Stone",
            },
            100 => MaterialVisual {
                albedo_rgb: [0.14, 0.44, 0.42],
                roughness: 0.84,
                emissive_rgb: [0.08, 0.55, 0.48],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Umbra Moss",
                category: "Emissive",
            },
            101 => MaterialVisual {
                albedo_rgb: [0.76, 0.26, 0.88],
                roughness: 0.16,
                emissive_rgb: [1.95, 0.42, 2.45],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Umbra Crystal",
                category: "Emissive",
            },
            102 => MaterialVisual {
                albedo_rgb: [0.86, 0.78, 0.52],
                roughness: 0.36,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Aether Portal Frame",
                category: "Portal",
            },
            103 => MaterialVisual {
                albedo_rgb: [0.46, 0.88, 0.98],
                roughness: 0.12,
                emissive_rgb: [0.90, 2.25, 2.80],
                opacity: 0.62,
                is_foliage: false,
                is_water: false,
                display_name: "Aether Portal Core",
                category: "Portal",
            },
            104 => MaterialVisual {
                albedo_rgb: [0.18, 0.12, 0.26],
                roughness: 0.32,
                emissive_rgb: [0.0, 0.0, 0.0],
                opacity: 1.0,
                is_foliage: false,
                is_water: false,
                display_name: "Umbra Portal Frame",
                category: "Portal",
            },
            105 => MaterialVisual {
                albedo_rgb: [0.72, 0.22, 0.92],
                roughness: 0.12,
                emissive_rgb: [2.10, 0.48, 2.95],
                opacity: 0.62,
                is_foliage: false,
                is_water: false,
                display_name: "Umbra Portal Core",
                category: "Portal",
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
            assert_eq!(
                id.is_opaque(),
                !id.is_water() && !id.is_cross_flora() && !id.is_translucent()
            );
            for face in 0..6u8 {
                let layer = id.tile_for_face(face);
                assert!(
                    (layer as u32) < tile::LAYER_COUNT,
                    "tile layer {layer} out of bounds for {id:?} face {face}"
                );
            }
        }

        // Verificar que todos los 122 slugs de capas son únicos y no vacíos
        let mut slugs = HashSet::new();
        for layer in 0..tile::LAYER_COUNT as u16 {
            let slug = tile_slug(layer);
            assert!(!slug.is_empty(), "empty slug for layer {layer}");
            assert!(slugs.insert(slug), "duplicate tile slug '{slug}' at layer {layer}");
        }
        assert_eq!(slugs.len(), tile::LAYER_COUNT as usize);

        // Verificar clasificación de flora cruzada, hojas de árbol, translúcidos y portales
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
            assert!(id.is_passable(), "{id:?} must be passable");
        }
        assert_eq!(
            VoxelId::ALL_PLACEABLE.iter().filter(|id| id.is_cross_flora()).count(),
            cross_ids.len()
        );
        assert_eq!(
            VoxelId::ALL_PLACEABLE.iter().filter(|id| id.is_tree_leaves()).count(),
            11
        );

        let translucent_ids = [
            VoxelId::GLASS,
            VoxelId::STAINED_GLASS_CYAN,
            VoxelId::STAINED_GLASS_AMBER,
            VoxelId::STAINED_GLASS_VIOLET,
            VoxelId::PORTAL_AETHER_CORE,
            VoxelId::PORTAL_UMBRA_CORE,
        ];
        for id in translucent_ids {
            assert!(id.is_translucent(), "{id:?} must be translucent");
            assert!(!id.is_opaque(), "{id:?} must not occlude opaque terrain");
        }
        assert!(!VoxelId::GLASS.is_passable());
        assert!(VoxelId::PORTAL_AETHER_CORE.is_portal_core());
        assert!(VoxelId::PORTAL_AETHER_CORE.is_passable());
        assert_eq!(
            VoxelId::PORTAL_AETHER_CORE.portal_target_dimension(),
            Some(DimensionId::Aetherium)
        );
        assert!(VoxelId::PORTAL_UMBRA_CORE.is_portal_core());
        assert!(VoxelId::PORTAL_UMBRA_CORE.is_passable());
        assert_eq!(
            VoxelId::PORTAL_UMBRA_CORE.portal_target_dimension(),
            Some(DimensionId::Umbra)
        );
        assert_eq!(VoxelId::STONE.portal_target_dimension(), None);
        assert_eq!(VoxelId::GLASS.surface_sound(), SurfaceSoundKind::Glass);
        assert_eq!(VoxelId::GOLD_BLOCK.surface_sound(), SurfaceSoundKind::Metal);
        assert_eq!(VoxelId::UMBRA_CRYSTAL.surface_sound(), SurfaceSoundKind::Crystal);
        assert_eq!(VoxelId::OAK_PLANKS.surface_sound(), SurfaceSoundKind::Wood);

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
