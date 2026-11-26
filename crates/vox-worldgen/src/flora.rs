//! 15+ procedural organic trees, giant mushrooms, coral reefs, crystal spires, ice spires,
//! and biome flora using deterministic jittered grids that check neighbor cells so NO tree
//! or monumental feature is EVER cut off at a `Chunk64` boundary.

use vox_core::BiomeId;
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

use crate::SEA_LEVEL;
use crate::biomes::{ColumnSample, evaluate_column, palette_for_biome};
use crate::noise::{hash_f32_2, hash_f32_3};
use crate::structures::is_in_structure_clearing;

#[inline]
#[allow(clippy::too_many_arguments)]
fn set_solid_inside(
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

/// Places foliage/leaves only into air or water (never carving away trunks or solid stone).
#[inline]
#[allow(clippy::too_many_arguments)]
fn set_leaf_inside(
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
        let existing = chunk.get(lx as usize, ly as usize, lz as usize);
        if existing.is_air() || existing.is_foliage() {
            chunk.set(lx as usize, ly as usize, lz as usize, voxel);
        }
    }
}

/// Places underwater coral only into water or air below sea level.
#[inline]
#[allow(clippy::too_many_arguments)]
fn set_underwater_inside(
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    wx: i64,
    wy: i64,
    wz: i64,
    voxel: VoxelId,
) {
    if wy >= SEA_LEVEL {
        return;
    }
    let lx = wx - base_x;
    let ly = wy - base_y;
    let lz = wz - base_z;
    if (0..CHUNK_SIZE as i64).contains(&lx)
        && (0..CHUNK_SIZE as i64).contains(&ly)
        && (0..CHUNK_SIZE as i64).contains(&lz)
    {
        let existing = chunk.get(lx as usize, ly as usize, lz as usize);
        if existing.is_water() || existing.is_air() {
            chunk.set(lx as usize, ly as usize, lz as usize, voxel);
        }
    }
}

/// Stamps all deterministic cross-chunk trees, giant mushrooms, coral reefs, crystal spires,
/// ice spires, and surface groundcover into `chunk`.
pub fn stamp_flora_in_chunk(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    columns: &[ColumnSample; CHUNK_SIZE * CHUNK_SIZE],
) {
    stamp_standard_grid(seed, chunk, base_x, base_y, base_z);
    stamp_giant_grid(seed, chunk, base_x, base_y, base_z);
    stamp_groundcover(seed, chunk, base_x, base_y, base_z, columns);
}

/// Standard jittered-grid flora pass (cell size 7, margin 6 -> canopies up to radius 5 never clip!).
fn stamp_standard_grid(seed: u64, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
    const CELL: i64 = 7;
    const MARGIN: i64 = 6;
    let min_cx = (base_x - MARGIN).div_euclid(CELL);
    let max_cx = (base_x + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);
    let min_cz = (base_z - MARGIN).div_euclid(CELL);
    let max_cz = (base_z + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);

    for cz in min_cz..=max_cz {
        for cx in min_cx..=max_cx {
            let r_spawn = hash_f32_2(cx, cz, seed ^ 0x4F12_0001);
            let jx = (hash_f32_2(cx, cz, seed ^ 0x51A0_0002) * (CELL - 2) as f32) as i64 + 1;
            let jz = (hash_f32_2(cx, cz, seed ^ 0x62B1_0003) * (CELL - 2) as f32) as i64 + 1;
            let tx = cx * CELL + jx;
            let tz = cz * CELL + jz;

            if is_in_structure_clearing(seed, tx, tz) {
                continue;
            }

            let col = evaluate_column(seed, tx, tz);
            let palette = palette_for_biome(col.biome);

            // Underwater coral reef clusters in TurquoiseCoralAtoll & warm shallows
            if col.height < SEA_LEVEL - 2 {
                if matches!(col.biome, BiomeId::TurquoiseCoralAtoll) && r_spawn < 0.52 {
                    stamp_coral_reef(seed, chunk, base_x, base_y, base_z, tx, col.height, tz, cx, cz);
                } else if col.biome == BiomeId::SunkenCypressSwamp
                    && col.height >= SEA_LEVEL - 4
                    && r_spawn < palette.tree_density
                {
                    stamp_sunken_cypress(seed, chunk, base_x, base_y, base_z, tx, col.height, tz, cx, cz);
                }
                continue;
            }

            if r_spawn > palette.tree_density {
                continue;
            }

            let ty = col.height;
            // Skip steep sheer cliffs for standard trees (except crystal/basalt formations)
            if !matches!(
                col.biome,
                BiomeId::VolcanicBasaltCaldera
                    | BiomeId::ObsidianAshWastes
                    | BiomeId::CrystalKarstHighlands
            ) {
                let h_x = crate::biomes::evaluate_surface_height(seed, tx + 2, tz);
                let h_z = crate::biomes::evaluate_surface_height(seed, tx, tz + 2);
                if (h_x - ty).abs().max((h_z - ty).abs()) > 4 {
                    continue;
                }
            }

            // Skip waterlogged shoreline unless biome specifically grows near water
            let water_ok = matches!(
                col.biome,
                BiomeId::SunkenCypressSwamp
                    | BiomeId::TurquoiseCoralAtoll
                    | BiomeId::GoldenSandDunes
                    | BiomeId::CherryBlossomSanctuary
            );
            if !water_ok && ty <= SEA_LEVEL + 1 {
                continue;
            }
            if ty > 98 {
                continue;
            }

            let variant = hash_f32_2(cx, cz, seed ^ 0x73C2_0004);
            match col.biome {
                BiomeId::BirchWhisperForest => {
                    let gold = variant > 0.78;
                    stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, gold);
                }
                BiomeId::GoldenAutumnWoodland => {
                    stamp_autumn_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant);
                }
                BiomeId::AncientRedwoodCanopy => {
                    // Understory pines & mossy boulders between the colossal 3×3 redwoods
                    if variant < 0.45 {
                        stamp_layered_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else if variant < 0.65 {
                        stamp_mossy_boulder(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::MistyPineTaiga => {
                    if variant < 0.80 {
                        let snowy = ty > 62;
                        stamp_layered_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, snowy);
                    } else {
                        stamp_mossy_boulder(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::CherryBlossomSanctuary => {
                    stamp_cherry_blossom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::EmeraldBambooValley => {
                    if variant < 0.88 {
                        stamp_bamboo_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    } else {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::LushMossyJungle => {
                    if variant < 0.75 {
                        stamp_jungle_understory(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    } else {
                        stamp_bamboo_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::LavenderHighlandMeadows => {
                    if variant < 0.65 {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else {
                        stamp_cherry_blossom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::SunlitSavannaPlateau => {
                    // Smaller bush/acacia shrubs in standard grid; wide flat-tops in giant grid
                    if variant < 0.45 {
                        stamp_savanna_acacia(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::StratifiedRedCanyon => {
                    if ty < SEA_LEVEL + 10 && variant < 0.5 {
                        stamp_savanna_acacia(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::GoldenSandDunes => {
                    // Oasis palms grow right around sunken water oases!
                    if col.oasis_factor > 0.44 && (SEA_LEVEL..=SEA_LEVEL + 7).contains(&ty) {
                        stamp_curved_palm(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::CoastalSeaArches => {
                    if ty > SEA_LEVEL + 6 && variant < 0.7 {
                        stamp_layered_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::TurquoiseCoralAtoll => {
                    if ty > SEA_LEVEL {
                        stamp_curved_palm(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::AlpineSnowPeaks => {
                    if ty < 76 {
                        stamp_layered_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                    }
                }
                BiomeId::FrozenIceSpires => {
                    if variant < 0.45 {
                        stamp_ice_spire(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::VolcanicBasaltCaldera => {
                    if ty > SEA_LEVEL + 1 && variant < 0.55 {
                        stamp_basalt_fumarole(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::ObsidianAshWastes => {
                    if ty > SEA_LEVEL + 1 && variant < 0.60 {
                        stamp_obsidian_shard(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::BioluminescentMushroomForest => {
                    if variant < 0.72 {
                        stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::CrystalKarstHighlands => {
                    if variant < 0.55 {
                        stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else if ty > SEA_LEVEL + 10 {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::SunkenCypressSwamp => {
                    stamp_sunken_cypress(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::ChalkWhiteCliffs => {
                    if ty > SEA_LEVEL + 24 && variant < 0.55 {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::ShatteredSkyPillars => {
                    if ty > SEA_LEVEL + 24 {
                        if variant < 0.6 {
                            stamp_layered_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                        } else {
                            stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                        }
                    }
                }
                BiomeId::AncientAqueductValley => {
                    if variant < 0.55 {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant > 0.35);
                    } else {
                        stamp_autumn_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant);
                    }
                }
                BiomeId::BioluminescentAbyssGrotto => {
                    if variant < 0.55 {
                        stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else {
                        stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
            }
        }
    }
}

/// Giant / Monumental flora grid (cell size 15, margin 10 -> huge redwoods, giant mushrooms,
/// jungle canopy giants, wide acacias, crystal & glacial ice spires never clip at chunk borders!).
fn stamp_giant_grid(seed: u64, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
    const CELL: i64 = 15;
    const MARGIN: i64 = 10;
    let min_cx = (base_x - MARGIN).div_euclid(CELL);
    let max_cx = (base_x + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);
    let min_cz = (base_z - MARGIN).div_euclid(CELL);
    let max_cz = (base_z + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);

    for cz in min_cz..=max_cz {
        for cx in min_cx..=max_cx {
            let r_spawn = hash_f32_2(cx, cz, seed ^ 0x9988_7766);
            let jx = (hash_f32_2(cx, cz, seed ^ 0x1122_3344) * (CELL - 4) as f32) as i64 + 2;
            let jz = (hash_f32_2(cx, cz, seed ^ 0x5566_7788) * (CELL - 4) as f32) as i64 + 2;
            let tx = cx * CELL + jx;
            let tz = cz * CELL + jz;

            if is_in_structure_clearing(seed, tx, tz) {
                continue;
            }

            let col = evaluate_column(seed, tx, tz);
            let ty = col.height;
            if ty <= SEA_LEVEL + 1 || ty > 88 {
                continue;
            }

            match col.biome {
                BiomeId::AncientRedwoodCanopy if r_spawn < 0.78 => {
                    stamp_colossal_redwood(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::LushMossyJungle if r_spawn < 0.74 => {
                    stamp_jungle_giant(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::SunlitSavannaPlateau if r_spawn < 0.65 => {
                    stamp_savanna_acacia(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                BiomeId::BioluminescentMushroomForest if r_spawn < 0.80 => {
                    stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                BiomeId::BioluminescentAbyssGrotto if r_spawn < 0.70 => {
                    if r_spawn < 0.42 {
                        stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                    } else {
                        stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                    }
                }
                BiomeId::CrystalKarstHighlands if r_spawn < 0.68 => {
                    stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                BiomeId::FrozenIceSpires if r_spawn < 0.76 => {
                    stamp_ice_spire(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                _ => {}
            }
        }
    }
}

/// Fast chunk-local groundcover pass (ferns, tall grass accents, swamp lilypads, glowing forest spores).
fn stamp_groundcover(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    columns: &[ColumnSample; CHUNK_SIZE * CHUNK_SIZE],
) {
    for z in 0..CHUNK_SIZE {
        let wz = base_z + z as i64;
        for x in 0..CHUNK_SIZE {
            let wx = base_x + x as i64;
            let col = columns[z * CHUNK_SIZE + x];
            let roll = hash_f32_2(wx, wz, seed ^ 0xF00D_CAFE);

            // Floating lilypads on swamp water & jungle pools
            if col.height < SEA_LEVEL {
                let ly = SEA_LEVEL + 1 - base_y;
                if (0..CHUNK_SIZE as i64).contains(&ly) {
                    let chance = match col.biome {
                        BiomeId::SunkenCypressSwamp => 0.085,
                        BiomeId::LushMossyJungle => 0.025,
                        BiomeId::CherryBlossomSanctuary => 0.035,
                        _ => 0.0,
                    };
                    if chance > 0.0 && roll < chance {
                        let y = ly as usize;
                        if chunk.get(x, y, z).is_air()
                            && (y == 0 || chunk.get(x, y - 1, z).is_water())
                        {
                            chunk.set(x, y, z, VoxelId::LILYPAD);
                        }
                    }
                }
                continue;
            }

            let ly = col.height + 1 - base_y;
            if !(0..CHUNK_SIZE as i64).contains(&ly) {
                continue;
            }
            let y = ly as usize;
            if !chunk.get(x, y, z).is_air() {
                continue;
            }
            // Confirm surface below is still solid (not carved cave entrance)
            if y > 0 && !chunk.get(x, y - 1, z).is_opaque() {
                continue;
            }

            let accent = match col.biome {
                BiomeId::AncientRedwoodCanopy | BiomeId::MistyPineTaiga if roll < 0.055 => {
                    Some(VoxelId::FERN)
                }
                BiomeId::LushMossyJungle | BiomeId::EmeraldBambooValley if roll < 0.070 => {
                    Some(if roll < 0.045 { VoxelId::FERN } else { VoxelId::TALL_GRASS })
                }
                BiomeId::BirchWhisperForest
                | BiomeId::LavenderHighlandMeadows
                | BiomeId::CherryBlossomSanctuary
                | BiomeId::SunlitSavannaPlateau
                | BiomeId::ChalkWhiteCliffs
                    if roll < 0.032 =>
                {
                    Some(VoxelId::TALL_GRASS)
                }
                BiomeId::BioluminescentMushroomForest | BiomeId::BioluminescentAbyssGrotto
                    if roll < 0.022 =>
                {
                    Some(if roll < 0.012 {
                        VoxelId::GLOW_MUSHROOM_CYAN
                    } else {
                        VoxelId::GLOW_MUSHROOM_MAGENTA
                    })
                }
                BiomeId::CrystalKarstHighlands if roll < 0.014 => Some(VoxelId::AMETHYST_CRYSTAL),
                _ => None,
            };

            if let Some(mat) = accent {
                chunk.set(x, y, z, mat);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Tall Slender Birch Tree (`BIRCH_LOG` + `LEAVES_BIRCH` / `LEAVES_GOLD`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_birch_tree(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
    golden: bool,
) {
    let trunk_h = 10 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0001) * 8.0) as i64;
    if ty + trunk_h + 4 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    let leaf_mat = if golden {
        VoxelId::LEAVES_GOLD
    } else {
        VoxelId::LEAVES_BIRCH
    };

    for dy in 1..=trunk_h {
        set_solid_inside(chunk, bx, by, bz, tx, ty + dy, tz, VoxelId::BIRCH_LOG);
    }

    let canopy_base = ty + trunk_h - 4;
    let canopy_top = ty + trunk_h + 3;
    for wy in canopy_base..=canopy_top {
        let rel = wy - (ty + trunk_h - 1);
        let max_r: i64 = match rel {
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
                let jitter = hash_f32_3(tx + dx, wy, tz + dz, seed ^ 0xBEEF_0001);
                let r = max_r as f32 + (jitter - 0.38) * 1.25;
                if (dx * dx + dz * dz) as f32 <= r * r {
                    set_leaf_inside(chunk, bx, by, bz, tx + dx, wy, tz + dz, leaf_mat);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Golden / Crimson Autumn Woodland Tree (`OAK_LOG` + `LEAVES_GOLD`/`CRIMSON`/`OAK`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_autumn_tree(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
    variant: f32,
) {
    let trunk_h = 8 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0002) * 6.0) as i64;
    if ty + trunk_h + 5 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    let leaf_mat = if variant < 0.48 {
        VoxelId::LEAVES_GOLD
    } else if variant < 0.84 {
        VoxelId::LEAVES_CRIMSON
    } else {
        VoxelId::LEAVES_OAK
    };

    for dy in 1..=trunk_h {
        set_solid_inside(chunk, bx, by, bz, tx, ty + dy, tz, VoxelId::OAK_LOG);
    }
    // Small forked upper branch for fuller autumn silhouette
    let bdir_x = if variant < 0.5 { 1 } else { -1 };
    let bdir_z = if (cx + cz) & 1 == 0 { 1 } else { -1 };
    set_solid_inside(chunk, bx, by, bz, tx + bdir_x, ty + trunk_h - 1, tz, VoxelId::OAK_LOG);
    set_solid_inside(chunk, bx, by, bz, tx, ty + trunk_h - 2, tz + bdir_z, VoxelId::OAK_LOG);

    let center_y = ty + trunk_h;
    for dy in -3..=4 {
        let max_r: i64 = match dy {
            -3 => 2,
            -2..=1 => 4,
            2 => 3,
            3 => 2,
            _ => 1,
        };
        let wy = center_y + dy;
        for dz in -max_r..=max_r {
            for dx in -max_r..=max_r {
                let d2 = (dx * dx + dz * dz) as f32;
                let jitter = hash_f32_3(tx + dx, wy, tz + dz, seed ^ 0xA070_0002);
                let r = max_r as f32 + (jitter - 0.42) * 1.15;
                if d2 <= r * r {
                    set_leaf_inside(chunk, bx, by, bz, tx + dx, wy, tz + dz, leaf_mat);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Colossal Ancient Redwood (`REDWOOD_LOG` 3×3 -> 2×2 -> 1×1, 32-48 tall)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_colossal_redwood(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let raw_h = 32 + (hash_f32_2(cx, cz, seed ^ 0x3ED0_0003) * 16.0) as i64;
    let trunk_h = raw_h.min(122 - ty).max(20);
    if ty + trunk_h + 4 < by || ty - 4 > by + CHUNK_SIZE as i64 {
        return;
    }

    // Flared buttress roots gripping uneven terrain
    for &(rx, rz) in &[
        (-2i64, 0i64),
        (2, 0),
        (0, -2),
        (0, 2),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ] {
        for dy in -3..=4 {
            if (rx.abs() + rz.abs() <= 2) || dy <= 1 {
                set_solid_inside(chunk, bx, by, bz, tx + rx, ty + dy, tz + rz, VoxelId::REDWOOD_LOG);
            }
        }
    }

    // Tapered monumental trunk: 3×3 lower third, 2×2 middle half, 1×1 upper spire
    for dy in -2..=trunk_h {
        let wy = ty + dy;
        if wy < by || wy >= by + CHUNK_SIZE as i64 {
            continue;
        }
        let frac = (dy.max(0) as f32) / (trunk_h as f32);
        if frac < 0.34 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    set_solid_inside(chunk, bx, by, bz, tx + dx, wy, tz + dz, VoxelId::REDWOOD_LOG);
                }
            }
        } else if frac < 0.78 {
            for dz in 0..=1 {
                for dx in 0..=1 {
                    set_solid_inside(chunk, bx, by, bz, tx + dx, wy, tz + dz, VoxelId::REDWOOD_LOG);
                }
            }
        } else {
            set_solid_inside(chunk, bx, by, bz, tx, wy, tz, VoxelId::REDWOOD_LOG);
        }
    }

    // Tiered ancient redwood boughs across upper 60% of trunk
    let foliage_start = (trunk_h as f32 * 0.42) as i64;
    for dy in foliage_start..=(trunk_h + 4) {
        let wy = ty + dy;
        if wy < by || wy >= by + CHUNK_SIZE as i64 {
            continue;
        }
        let progress = ((dy - foliage_start) as f32 / (trunk_h + 4 - foliage_start).max(1) as f32).clamp(0.0, 1.0);
        // Alternating thick tiered bough shelves tapering smoothly toward the spire crown
        let tier_wave = if (dy - foliage_start) % 3 == 0 { 1.3 } else { 0.85 };
        let radius = ((1.0 - progress * 0.82) * 6.5 * tier_wave).max(1.2);
        let ir = radius.ceil() as i64;
        for dz in -ir..=ir {
            for dx in -ir..=ir {
                let d2 = (dx * dx + dz * dz) as f32;
                let jitter = hash_f32_3(tx + dx, wy, tz + dz, seed ^ 0x3ED1_0003);
                let r_eff = radius + (jitter - 0.42) * 1.4;
                if d2 <= r_eff * r_eff {
                    set_leaf_inside(chunk, bx, by, bz, tx + dx, wy, tz + dz, VoxelId::LEAVES_REDWOOD);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Layered Mountain Pine (`PINE_LOG` + `LEAVES_PINE` + optional `SNOW`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_layered_pine(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
    snowy: bool,
) {
    let trunk_h = 11 + (hash_f32_2(cx, cz, seed ^ 0x910E_0004) * 9.0) as i64;
    if ty + trunk_h + 4 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    for dy in 1..=trunk_h {
        set_solid_inside(chunk, bx, by, bz, tx, ty + dy, tz, VoxelId::PINE_LOG);
    }

    // Crisp whorled conical layers from dy = 4 up to trunk_h + 2
    let start_y = 4;
    let top_y = trunk_h + 2;
    for dy in start_y..=top_y {
        let wy = ty + dy;
        let progress = (dy - start_y) as f32 / (top_y - start_y).max(1) as f32;
        let tier = (dy - start_y) % 3;
        let base_r = (1.0 - progress) * 3.8 + 0.6;
        let r = match tier {
            0 => base_r * 1.15,
            1 => base_r * 0.78,
            _ => base_r * 0.45,
        };
        let ir = r.ceil() as i64;
        for dz in -ir..=ir {
            for dx in -ir..=ir {
                let d2 = (dx * dx + dz * dz) as f32;
                if d2 <= r * r + 0.15 {
                    let is_snow_cap = snowy && tier == 0 && d2 >= (r - 0.9).max(0.0).powi(2);
                    let mat = if is_snow_cap {
                        VoxelId::SNOW
                    } else {
                        VoxelId::LEAVES_PINE
                    };
                    set_leaf_inside(chunk, bx, by, bz, tx + dx, wy, tz + dz, mat);
                }
            }
        }
    }
    set_leaf_inside(chunk, bx, by, bz, tx, ty + top_y + 1, tz, VoxelId::LEAVES_PINE);
}

// ---------------------------------------------------------------------------
// 5. Arched Cherry Blossom (`CHERRY_LOG` + `LEAVES_CHERRY`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_cherry_blossom(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let trunk_h = 7 + (hash_f32_2(cx, cz, seed ^ 0xC4E2_0005) * 4.0) as i64;
    if ty + trunk_h + 6 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    let lean_x: i64 = if hash_f32_2(cx, cz, seed ^ 0xC4E2_0105) > 0.5 { 1 } else { -1 };
    let lean_z: i64 = if hash_f32_2(cx, cz, seed ^ 0xC4E2_0205) > 0.5 { 1 } else { -1 };

    let mut cur_x = tx;
    let mut cur_z = tz;
    for dy in 1..=trunk_h {
        if dy == trunk_h / 2 {
            cur_x += lean_x;
        }
        if dy == trunk_h - 1 {
            cur_z += lean_z;
        }
        set_solid_inside(chunk, bx, by, bz, cur_x, ty + dy, cur_z, VoxelId::CHERRY_LOG);
    }

    // Two picturesque spreading blossom boughs
    let boughs = [
        (cur_x + lean_x * 2, ty + trunk_h + 1, cur_z, 3.2f32),
        (cur_x - lean_x, ty + trunk_h + 2, cur_z + lean_z * 2, 2.8f32),
        (cur_x, ty + trunk_h + 3, cur_z, 2.4f32),
    ];

    // Connect trunk to bough centers
    set_solid_inside(chunk, bx, by, bz, cur_x + lean_x, ty + trunk_h, cur_z, VoxelId::CHERRY_LOG);
    set_solid_inside(chunk, bx, by, bz, cur_x, ty + trunk_h + 1, cur_z + lean_z, VoxelId::CHERRY_LOG);

    for (ox, oy, oz, rad) in boughs {
        let ir = rad.ceil() as i64;
        for dy in -1..=2 {
            let y_scale = if dy == -1 || dy == 2 { 0.72 } else { 1.0 };
            let r = rad * y_scale;
            for dz in -ir..=ir {
                for dx in -ir..=ir {
                    let d2 = (dx * dx + dz * dz) as f32;
                    let jitter = hash_f32_3(ox + dx, oy + dy, oz + dz, seed ^ 0xC4E2_0305);
                    if d2 <= (r + (jitter - 0.4) * 0.9).powi(2) {
                        set_leaf_inside(chunk, bx, by, bz, ox + dx, oy + dy, oz + dz, VoxelId::LEAVES_CHERRY);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Emerald Bamboo Cluster (`BAMBOO_STALK` + top `LEAVES_JUNGLE` tuft)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_bamboo_cluster(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    if ty + 26 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }
    let culm_count = 3 + (hash_f32_2(cx, cz, seed ^ 0xBA3B_0006) * 4.0) as i64;
    const OFFSETS: [(i64, i64); 6] = [(0, 0), (2, 0), (-1, 2), (1, -2), (-2, -1), (2, 2)];

    for (i, &(ox, oz)) in OFFSETS.iter().enumerate().take(culm_count.min(6) as usize) {
        let sx = tx + ox;
        let sz = tz + oz;
        let h = 13 + (hash_f32_3(sx, i as i64, sz, seed ^ 0xBA3B_0106) * 13.0) as i64;
        for dy in 1..=h {
            set_solid_inside(chunk, bx, by, bz, sx, ty + dy, sz, VoxelId::BAMBOO_STALK);
        }
        // Feathery bamboo leaf tuft at top 3 blocks
        for dy in (h - 2)..=(h + 1) {
            set_leaf_inside(chunk, bx, by, bz, sx, ty + dy, sz, VoxelId::LEAVES_JUNGLE);
            if dy >= h - 1 {
                set_leaf_inside(chunk, bx, by, bz, sx + 1, ty + dy, sz, VoxelId::LEAVES_JUNGLE);
                set_leaf_inside(chunk, bx, by, bz, sx - 1, ty + dy, sz, VoxelId::LEAVES_JUNGLE);
                set_leaf_inside(chunk, bx, by, bz, sx, ty + dy, sz + 1, VoxelId::LEAVES_JUNGLE);
                set_leaf_inside(chunk, bx, by, bz, sx, ty + dy, sz - 1, VoxelId::LEAVES_JUNGLE);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7a. Lush Jungle Canopy Giant (2×2 trunk + wide umbrella + hanging vines)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_jungle_giant(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let trunk_h = 17 + (hash_f32_2(cx, cz, seed ^ 0x4061_0007) * 10.0) as i64;
    if ty + trunk_h + 6 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    let log_mat = if (cx ^ cz) & 1 == 0 {
        VoxelId::OAK_LOG
    } else {
        VoxelId::CYPRESS_LOG
    };

    // 2×2 buttressed trunk
    for dy in -2..=trunk_h {
        for dz in 0..=1 {
            for dx in 0..=1 {
                set_solid_inside(chunk, bx, by, bz, tx + dx, ty + dy, tz + dz, log_mat);
            }
        }
    }

    // Wide spreading tropical umbrella canopy + draping hanging vines
    let top_y = ty + trunk_h;
    let rad = 6i64;
    for dy in -1..=3 {
        let r = match dy {
            -1 => 4.6f32,
            0 | 1 => 6.2f32,
            2 => 4.8f32,
            _ => 2.8f32,
        };
        for dz in -rad..=rad + 1 {
            for dx in -rad..=rad + 1 {
                let fx = dx as f32 - 0.5;
                let fz = dz as f32 - 0.5;
                let d2 = fx * fx + fz * fz;
                let jitter = hash_f32_3(tx + dx, top_y + dy, tz + dz, seed ^ 0x4061_0107);
                if d2 <= (r + (jitter - 0.4) * 1.4).powi(2) {
                    set_leaf_inside(chunk, bx, by, bz, tx + dx, top_y + dy, tz + dz, VoxelId::LEAVES_JUNGLE);
                }
            }
        }
    }

    // Hanging jungle vine curtains around canopy rim
    for dz in -5..=6 {
        for dx in -5..=6 {
            let d2 = dx * dx + dz * dz;
            if (18..=32).contains(&d2) {
                let vroll = hash_f32_2(tx + dx, tz + dz, seed ^ 0x4061_0207);
                if vroll > 0.72 {
                    let vlen = 3 + ((vroll - 0.72) * 24.0) as i64;
                    for vy in 1..=vlen {
                        set_leaf_inside(chunk, bx, by, bz, tx + dx, top_y - 1 - vy, tz + dz, VoxelId::LEAVES_JUNGLE);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7b. Jungle Understory Tree
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_jungle_understory(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let trunk_h = 6 + (hash_f32_2(cx, cz, seed ^ 0x4061_0307) * 5.0) as i64;
    if ty + trunk_h + 4 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }
    for dy in 1..=trunk_h {
        set_solid_inside(chunk, bx, by, bz, tx, ty + dy, tz, VoxelId::OAK_LOG);
    }
    for dy in -1..=2 {
        let r = if dy == 2 { 2 } else { 3 };
        for dz in -r..=r {
            for dx in -r..=r {
                if dx * dx + dz * dz <= r * r + 1 {
                    set_leaf_inside(chunk, bx, by, bz, tx + dx, ty + trunk_h + dy, tz + dz, VoxelId::LEAVES_JUNGLE);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Flat-Top Savanna Acacia (`ACACIA_LOG` + `LEAVES_ACACIA`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_savanna_acacia(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
    large: bool,
) {
    let trunk_h = if large { 9 } else { 6 } + (hash_f32_2(cx, cz, seed ^ 0xACA1_0008) * 4.0) as i64;
    if ty + trunk_h + 5 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    let dir_x = if hash_f32_2(cx, cz, seed ^ 0xACA1_0108) > 0.5 { 1 } else { -1 };
    let dir_z = if hash_f32_2(cx, cz, seed ^ 0xACA1_0208) > 0.5 { 1 } else { -1 };

    // Leaning crooked lower trunk
    let mut cx_pos = tx;
    let cz_pos = tz;
    for dy in 1..=trunk_h {
        if dy > 2 && dy % 2 == 0 {
            cx_pos += dir_x;
        }
        set_solid_inside(chunk, bx, by, bz, cx_pos, ty + dy, cz_pos, VoxelId::ACACIA_LOG);
    }

    // Secondary diverging limb
    let limb_steps = if large { 4 } else { 2 };
    let mut lx_pos = cx_pos;
    let mut lz_pos = cz_pos;
    for s in 1..=limb_steps {
        lx_pos -= dir_x;
        lz_pos += dir_z;
        set_solid_inside(
            chunk,
            bx,
            by,
            bz,
            lx_pos,
            ty + trunk_h - 1 + (s / 2),
            lz_pos,
            VoxelId::ACACIA_LOG,
        );
    }

    // Iconic wide, thin flat-topped acacia umbrellas
    let canopies = if large {
        vec![
            (cx_pos, ty + trunk_h + 1, cz_pos, 4.6f32),
            (lx_pos, ty + trunk_h + (limb_steps / 2), lz_pos, 3.6f32),
        ]
    } else {
        vec![(cx_pos, ty + trunk_h + 1, cz_pos, 3.4f32)]
    };

    for (ox, oy, oz, rad) in canopies {
        let ir = rad.ceil() as i64;
        for dy in 0..=1 {
            let r = if dy == 0 { rad } else { rad * 0.70 };
            for dz in -ir..=ir {
                for dx in -ir..=ir {
                    let d2 = (dx * dx + dz * dz) as f32;
                    let jitter = hash_f32_3(ox + dx, oy + dy, oz + dz, seed ^ 0xACA1_0308);
                    if d2 <= (r + (jitter - 0.45) * 0.8).powi(2) {
                        set_leaf_inside(chunk, bx, by, bz, ox + dx, oy + dy, oz + dz, VoxelId::LEAVES_ACACIA);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Curved Oasis / Atoll Palm (`PALM_LOG` + radiating `LEAVES_PALM` fronds)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_curved_palm(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let trunk_h = 9 + (hash_f32_2(cx, cz, seed ^ 0x9A13_0009) * 6.0) as i64;
    if ty + trunk_h + 5 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    let angle = hash_f32_2(cx, cz, seed ^ 0x9A13_0109) * std::f32::consts::TAU;
    let lean_x = angle.cos();
    let lean_z = angle.sin();

    let mut top_x = tx;
    let mut top_z = tz;
    for dy in 1..=trunk_h {
        let t = dy as f32 / trunk_h as f32;
        let curve = t * t * 2.8;
        top_x = tx + (lean_x * curve).round() as i64;
        top_z = tz + (lean_z * curve).round() as i64;
        set_solid_inside(chunk, bx, by, bz, top_x, ty + dy, top_z, VoxelId::PALM_LOG);
    }

    // Crown & 6 arched radiating palm fronds drooping cleanly at the tips
    let crown_y = ty + trunk_h + 1;
    set_leaf_inside(chunk, bx, by, bz, top_x, crown_y, top_z, VoxelId::LEAVES_PALM);

    const FRONDS: [(f32, f32); 6] = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (0.707, 0.707),
        (-0.707, -0.707),
    ];
    for &(fx, fz) in &FRONDS {
        for step in 1..=4 {
            let px = top_x + (fx * step as f32).round() as i64;
            let pz = top_z + (fz * step as f32).round() as i64;
            let py = match step {
                1 => crown_y,
                2 => crown_y,
                3 => crown_y - 1,
                _ => crown_y - 2,
            };
            set_leaf_inside(chunk, bx, by, bz, px, py, pz, VoxelId::LEAVES_PALM);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Sunken Swamp Cypress (`CYPRESS_LOG` + draped canopy + `LILYPAD` + warm lantern)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_sunken_cypress(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let trunk_h = 10 + (hash_f32_2(cx, cz, seed ^ 0xC99E_0010) * 6.0) as i64;
    let base_y_root = ty.min(SEA_LEVEL - 1);
    let top_y = ty.max(SEA_LEVEL) + trunk_h;
    if top_y + 4 < by || base_y_root - 2 > by + CHUNK_SIZE as i64 {
        return;
    }

    // Wide flared cypress roots rising out of murky swamp water
    for &(rx, rz) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        for wy in (base_y_root - 1)..=(ty.max(SEA_LEVEL) + 2) {
            set_solid_inside(chunk, bx, by, bz, tx + rx, wy, tz + rz, VoxelId::CYPRESS_LOG);
        }
    }
    for wy in (base_y_root - 1)..=top_y {
        set_solid_inside(chunk, bx, by, bz, tx, wy, tz, VoxelId::CYPRESS_LOG);
    }

    // Draped swampy foliage canopy with hanging moss curtains
    for dy in -2..=2 {
        let r: i64 = if dy == 2 { 2 } else { 4 };
        for dz in -r..=r {
            for dx in -r..=r {
                let d2 = (dx * dx + dz * dz) as f32;
                let jitter = hash_f32_3(tx + dx, top_y + dy, tz + dz, seed ^ 0xC99E_0110);
                if d2 <= (r as f32 + (jitter - 0.45) * 1.1).powi(2) {
                    set_leaf_inside(chunk, bx, by, bz, tx + dx, top_y + dy, tz + dz, VoxelId::LEAVES_OAK);
                }
            }
        }
    }
    // Hanging willow/moss tendrils & occasional warm swamp lantern
    for &(vx, vz) in &[(-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2)] {
        let vlen = 2 + (hash_f32_2(tx + vx, tz + vz, seed ^ 0xC99E_0210) * 4.0) as i64;
        for step in 1..=vlen {
            set_leaf_inside(chunk, bx, by, bz, tx + vx, top_y - 2 - step, tz + vz, VoxelId::LEAVES_JUNGLE);
        }
    }
    if hash_f32_2(cx, cz, seed ^ 0xC99E_0310) > 0.72 {
        set_solid_inside(chunk, bx, by, bz, tx + 2, top_y - 3, tz, VoxelId::LANTERN_WARM);
    }
}

// ---------------------------------------------------------------------------
// 11. Giant Bioluminescent Mushroom (`MUSHROOM_STEM` + glowing Cyan/Magenta cap!)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_glow_mushroom(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
    giant: bool,
) {
    let stem_h = if giant {
        11 + (hash_f32_2(cx, cz, seed ^ 0x6103_0011) * 9.0) as i64
    } else {
        5 + (hash_f32_2(cx, cz, seed ^ 0x6103_0011) * 4.0) as i64
    };
    if ty + stem_h + 6 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    let is_cyan = hash_f32_2(cx, cz, seed ^ 0x6103_0111) > 0.42;
    let cap_mat = if is_cyan {
        VoxelId::GLOW_MUSHROOM_CYAN
    } else {
        VoxelId::GLOW_MUSHROOM_MAGENTA
    };

    let curve_x: i64 = if hash_f32_2(cx, cz, seed ^ 0x6103_0211) > 0.5 { 1 } else { -1 };
    let mut cur_x = tx;
    for dy in 1..=stem_h {
        if giant && dy == stem_h / 2 {
            cur_x += curve_x;
        }
        set_solid_inside(chunk, bx, by, bz, cur_x, ty + dy, tz, VoxelId::MUSHROOM_STEM);
        if giant && dy <= stem_h * 2 / 3 {
            set_solid_inside(chunk, bx, by, bz, cur_x + 1, ty + dy, tz, VoxelId::MUSHROOM_STEM);
            set_solid_inside(chunk, bx, by, bz, cur_x, ty + dy, tz + 1, VoxelId::MUSHROOM_STEM);
        }
    }

    // Domed luminescent cap radiating colored RTGI light!
    let cap_base = ty + stem_h;
    let cap_r: i64 = if giant { 5 } else { 3 };
    let cap_h: i64 = if giant { 4 } else { 2 };

    for dy in 0..=cap_h {
        let t = dy as f32 / cap_h.max(1) as f32;
        let outer_r = (cap_r as f32) * (1.0 - t * t * 0.78);
        let inner_r = if dy == 0 { (outer_r - 1.5).max(0.0) } else { (outer_r - 1.6).max(0.0) };
        let ir = outer_r.ceil() as i64;
        for dz in -ir..=ir {
            for dx in -ir..=ir {
                let d = ((dx * dx + dz * dz) as f32).sqrt();
                if d <= outer_r + 0.25 && (dy == cap_h || d >= inner_r) {
                    set_solid_inside(chunk, bx, by, bz, cur_x + dx, cap_base + dy, tz + dz, cap_mat);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 12. Underwater Coral Reef Cluster (`CORAL_BLUE`/`CORAL_PINK`/`CORAL_GOLD`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_coral_reef(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    if ty + 7 < by || ty > by + CHUNK_SIZE as i64 || ty >= SEA_LEVEL - 2 {
        return;
    }

    let roll = hash_f32_2(cx, cz, seed ^ 0xC02A_0012);
    let coral = if roll < 0.36 {
        VoxelId::CORAL_PINK
    } else if roll < 0.72 {
        VoxelId::CORAL_BLUE
    } else {
        VoxelId::CORAL_GOLD
    };

    let max_h = (SEA_LEVEL - 2 - ty).clamp(2, 5);
    // Branching staghorn coral cluster
    for dy in 1..=max_h {
        set_underwater_inside(chunk, bx, by, bz, tx, ty + dy, tz, coral);
    }
    for &(dx, dz) in &[(-1, 0), (1, 0), (0, -1), (0, 1), (-2, 1), (2, -1)] {
        let bh = 1 + (hash_f32_2(tx + dx, tz + dz, seed ^ 0xC02A_0112) * max_h as f32) as i64;
        for dy in 1..=bh {
            set_underwater_inside(chunk, bx, by, bz, tx + dx, ty + dy, tz + dz, coral);
        }
    }
}

// ---------------------------------------------------------------------------
// 13. Glowing Amethyst Crystal Spire Cluster (`AMETHYST_CRYSTAL`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_amethyst_cluster(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
    giant: bool,
) {
    let height = if giant {
        11 + (hash_f32_2(cx, cz, seed ^ 0xA3E7_0013) * 8.0) as i64
    } else {
        5 + (hash_f32_2(cx, cz, seed ^ 0xA3E7_0013) * 4.0) as i64
    };
    if ty + height + 2 < by || ty - 2 > by + CHUNK_SIZE as i64 {
        return;
    }

    let lean_x = (hash_f32_2(cx, cz, seed ^ 0xA3E7_0113) - 0.5) * 0.55;
    let lean_z = (hash_f32_2(cx, cz, seed ^ 0xA3E7_0213) - 0.5) * 0.55;

    // Main faceted slanted crystal prism
    for dy in -1..=height {
        let frac = dy.max(0) as f32 / height as f32;
        let ox = (lean_x * dy as f32).round() as i64;
        let oz = (lean_z * dy as f32).round() as i64;
        let rad: i64 = if giant && frac < 0.45 { 1 } else { 0 };
        for dz in -rad..=rad {
            for dx in -rad..=rad {
                if dx.abs() + dz.abs() <= rad + 1 {
                    set_solid_inside(
                        chunk,
                        bx,
                        by,
                        bz,
                        tx + ox + dx,
                        ty + dy,
                        tz + oz + dz,
                        VoxelId::AMETHYST_CRYSTAL,
                    );
                }
            }
        }
    }

    // 2 flanking secondary crystal shards
    if giant {
        for &(sx, sz, sh) in &[(2, 1, height * 2 / 3), (-2, -1, height / 2)] {
            for dy in 0..=sh {
                let ox = tx + sx + (sx.signum() * dy / 3);
                let oz = tz + sz + (sz.signum() * dy / 3);
                set_solid_inside(chunk, bx, by, bz, ox, ty + dy, oz, VoxelId::AMETHYST_CRYSTAL);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 14. Translucent Glacial Ice Spire (`GLACIER_ICE` + `PACKED_ICE`)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_ice_spire(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
    giant: bool,
) {
    let height = if giant {
        18 + (hash_f32_2(cx, cz, seed ^ 0x1CE5_0014) * 16.0) as i64
    } else {
        8 + (hash_f32_2(cx, cz, seed ^ 0x1CE5_0014) * 7.0) as i64
    };
    if ty + height + 2 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    let base_r: f32 = if giant { 3.4 } else { 1.8 };
    for dy in -2..=height {
        let wy = ty + dy;
        if wy < by || wy >= by + CHUNK_SIZE as i64 {
            continue;
        }
        let t = (dy.max(0) as f32) / (height as f32);
        let r = (base_r * (1.0 - t * 0.92)).max(0.45);
        let ir = r.ceil() as i64;
        for dz in -ir..=ir {
            for dx in -ir..=ir {
                let d = ((dx * dx + dz * dz) as f32).sqrt();
                if d <= r {
                    let mat = if d < r * 0.55 && t < 0.65 {
                        VoxelId::PACKED_ICE
                    } else {
                        VoxelId::GLACIER_ICE
                    };
                    set_solid_inside(chunk, bx, by, bz, tx + dx, wy, tz + dz, mat);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 15. Volcanic Basalt Fumarole, Obsidian Shard & Mossy Boulder
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_basalt_fumarole(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let h = 4 + (hash_f32_2(cx, cz, seed ^ 0xBA5A_0015) * 6.0) as i64;
    if ty + h + 2 < by || ty - 2 > by + CHUNK_SIZE as i64 {
        return;
    }
    for dy in -1..=h {
        for dz in -1i64..=1 {
            for dx in -1i64..=1 {
                if dx == 0 && dz == 0 {
                    let mat = if dy >= h - 1 {
                        VoxelId::LAVA_MAGMA
                    } else {
                        VoxelId::OBSIDIAN
                    };
                    set_solid_inside(chunk, bx, by, bz, tx, ty + dy, tz, mat);
                } else if dx.abs() + dz.abs() <= 1 && dy < h {
                    set_solid_inside(chunk, bx, by, bz, tx + dx, ty + dy, tz + dz, VoxelId::BASALT);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_obsidian_shard(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    let h = 6 + (hash_f32_2(cx, cz, seed ^ 0x0B51_0015) * 9.0) as i64;
    if ty + h + 2 < by || ty - 2 > by + CHUNK_SIZE as i64 {
        return;
    }
    let lean_x: i64 = if (cx & 1) == 0 { 1 } else { -1 };
    for dy in -1..=h {
        let ox = (dy * lean_x) / 3;
        set_solid_inside(chunk, bx, by, bz, tx + ox, ty + dy, tz, VoxelId::OBSIDIAN);
        if dy < h / 2 {
            set_solid_inside(chunk, bx, by, bz, tx + ox + 1, ty + dy, tz, VoxelId::BASALT);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_mossy_boulder(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    cx: i64,
    cz: i64,
) {
    if ty + 4 < by || ty - 1 > by + CHUNK_SIZE as i64 {
        return;
    }
    let rad = 1 + (hash_f32_2(cx, cz, seed ^ 0xB01D_0015) * 1.8) as i64;
    for dy in 0..=rad {
        for dz in -rad..=rad {
            for dx in -rad..=rad {
                if dx * dx + dy * dy + dz * dz <= rad * rad + 1 {
                    let mat = if dy == rad {
                        VoxelId::MOSS_STONE
                    } else {
                        VoxelId::STONE
                    };
                    set_solid_inside(chunk, bx, by, bz, tx + dx, ty + dy, tz + dz, mat);
                }
            }
        }
    }
}
