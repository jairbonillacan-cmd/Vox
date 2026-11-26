//! Procedural botanical branching trees, giant tiered bioluminescent mushrooms,
//! coastal windswept sea-stack trees, coral reefs, crystal/ice spires, and lush
//! 3D crossed-quad undergrowth (`TALL_GRASS`, `WILDFLOWER_BLUE`, `WILDFLOWER_GOLD`,
//! `LAVENDER_TUFT`, `FERN`, `LILYPAD`, `CORAL_*`) placed strictly at `h + 1` above
//! solid terrain with guaranteed zero chunk-boundary clipping.

use vox_core::BiomeId;
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

use crate::SEA_LEVEL;
use crate::biomes::{ColumnSample, evaluate_column, evaluate_surface_height, palette_for_biome};
use crate::noise::{hash_f32_2, hash_f32_3, lerp, simplex_2d};
use crate::structures::is_in_structure_clearing;

/// Conservative maximum flora height above terrain surface for fast empty-sky chunk culling.
#[inline]
pub const fn max_flora_height_for_biome(biome: BiomeId) -> i64 {
    match biome {
        BiomeId::AncientRedwoodCanopy => 68,
        BiomeId::FrozenIceSpires => 54,
        BiomeId::LushMossyJungle => 42,
        BiomeId::MistyPineTaiga | BiomeId::AlpineSnowPeaks | BiomeId::ShatteredSkyPillars => 36,
        BiomeId::BirchWhisperForest
        | BiomeId::GoldenAutumnWoodland
        | BiomeId::AncientAqueductValley => 34,
        BiomeId::BioluminescentMushroomForest | BiomeId::BioluminescentAbyssGrotto => 32,
        BiomeId::EmeraldBambooValley
        | BiomeId::SunkenCypressSwamp
        | BiomeId::CherryBlossomSanctuary => 30,
        _ => 24,
    }
}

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

/// Places foliage/leaves only into air or existing foliage (never carving trunks or stone).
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

// ---------------------------------------------------------------------------
// Core Procedural Botanical Primitives (True Branching Skeletons & Airy Tufts)
// ---------------------------------------------------------------------------

/// Draws a continuous tapered 3D woody branch segment from `start` to `end` with radius `r_start -> r_end`.
#[allow(clippy::too_many_arguments)]
fn draw_branch_segment(
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    start: [f32; 3],
    end: [f32; 3],
    r_start: f32,
    r_end: f32,
    log_mat: VoxelId,
) {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let dz = end[2] - start[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    let max_r = r_start.max(r_end);

    // Quick chunk AABB rejection before stepping
    let min_x = start[0].min(end[0]) - max_r - 1.0;
    let max_x = start[0].max(end[0]) + max_r + 1.0;
    let min_y = start[1].min(end[1]) - max_r - 1.0;
    let max_y = start[1].max(end[1]) + max_r + 1.0;
    let min_z = start[2].min(end[2]) - max_r - 1.0;
    let max_z = start[2].max(end[2]) + max_r + 1.0;
    if max_x < bx as f32
        || min_x >= (bx + CHUNK_SIZE as i64) as f32
        || max_y < by as f32
        || min_y >= (by + CHUNK_SIZE as i64) as f32
        || max_z < bz as f32
        || min_z >= (bz + CHUNK_SIZE as i64) as f32
    {
        return;
    }

    let steps = (len * 1.65).ceil().max(1.0) as i32;
    let inv_steps = 1.0 / steps as f32;

    for s in 0..=steps {
        let t = s as f32 * inv_steps;
        let px = start[0] + dx * t;
        let py = start[1] + dy * t;
        let pz = start[2] + dz * t;
        let r = lerp(r_start, r_end, t);

        if r <= 0.62 {
            set_solid_inside(
                chunk,
                bx,
                by,
                bz,
                px.round() as i64,
                py.round() as i64,
                pz.round() as i64,
                log_mat,
            );
        } else {
            let ir = r.ceil() as i64;
            let cx = px.round() as i64;
            let cy = py.round() as i64;
            let cz = pz.round() as i64;
            let r_sq = r * r + 0.15;
            for oy in -ir..=ir {
                for oz in -ir..=ir {
                    for ox in -ir..=ir {
                        let d_sq = (ox * ox + oy * oy + oz * oz) as f32;
                        if d_sq <= r_sq {
                            set_solid_inside(chunk, bx, by, bz, cx + ox, cy + oy, cz + oz, log_mat);
                        }
                    }
                }
            }
        }
    }
}

/// Stamps flared organic buttress roots gripping downward into sloped terrain.
#[allow(clippy::too_many_arguments)]
fn draw_root_flares(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    tx: i64,
    ty: i64,
    tz: i64,
    count: usize,
    reach: f32,
    height: f32,
    radius: f32,
    log_mat: VoxelId,
) {
    if ty + height as i64 + 2 < by || ty - 6 > by + CHUNK_SIZE as i64 {
        return;
    }
    let base_angle = hash_f32_2(tx, tz, seed ^ 0x2007_F1A2) * std::f32::consts::TAU;
    for i in 0..count {
        let a = base_angle + (i as f32 / count as f32) * std::f32::consts::TAU
            + (hash_f32_3(tx, i as i64, tz, seed ^ 0x2007_A001) - 0.5) * 0.45;
        let dx = a.cos() * reach;
        let dz = a.sin() * reach;
        let start = [tx as f32, ty as f32 + height, tz as f32];
        let mid = [tx as f32 + dx * 0.58, ty as f32 + 0.8, tz as f32 + dz * 0.58];
        let end = [tx as f32 + dx, ty as f32 - 3.0, tz as f32 + dz];
        draw_branch_segment(chunk, bx, by, bz, start, mid, radius, radius * 0.72, log_mat);
        draw_branch_segment(chunk, bx, by, bz, mid, end, radius * 0.72, 0.55, log_mat);
    }
}

/// Places an irregular, dappled, airy multi-voxel foliage cloud around `center` so sunlight
/// pierces organically through tree crowns (NEVER solid blocky cubes or spheres!).
#[allow(clippy::too_many_arguments)]
fn draw_leaf_tuft(
    seed: u64,
    chunk: &mut Chunk64,
    bx: i64,
    by: i64,
    bz: i64,
    center: [f32; 3],
    rx: f32,
    ry: f32,
    rz: f32,
    primary_leaf: VoxelId,
    accent_leaf: Option<(VoxelId, f32)>,
    airiness: f32,
) {
    let irx = rx.ceil() as i64 + 1;
    let iry = ry.ceil() as i64 + 1;
    let irz = rz.ceil() as i64 + 1;
    let cx = center[0].round() as i64;
    let cy = center[1].round() as i64;
    let cz = center[2].round() as i64;

    // Fast chunk AABB rejection
    if cx + irx < bx
        || cx - irx >= bx + CHUNK_SIZE as i64
        || cy + iry < by
        || cy - iry >= by + CHUNK_SIZE as i64
        || cz + irz < bz
        || cz - irz >= bz + CHUNK_SIZE as i64
    {
        return;
    }

    let inv_rx = 1.0 / rx.max(0.75);
    let inv_ry = 1.0 / ry.max(0.75);
    let inv_rz = 1.0 / rz.max(0.75);

    for oy in -iry..=iry {
        let wy = cy + oy;
        if wy < by || wy >= by + CHUNK_SIZE as i64 {
            continue;
        }
        let ny = (wy as f32 - center[1]) * inv_ry;
        let ny2 = ny * ny;
        for oz in -irz..=irz {
            let wz = cz + oz;
            if wz < bz || wz >= bz + CHUNK_SIZE as i64 {
                continue;
            }
            let nz = (wz as f32 - center[2]) * inv_rz;
            let nz2 = nz * nz;
            for ox in -irx..=irx {
                let wx = cx + ox;
                if wx < bx || wx >= bx + CHUNK_SIZE as i64 {
                    continue;
                }
                let nx = (wx as f32 - center[0]) * inv_rx;
                let dist = (nx * nx + ny2 + nz2).sqrt();
                if dist > 1.18 {
                    continue;
                }
                let jitter = hash_f32_3(wx, wy, wz, seed ^ 0x1EAF_70F7);
                // Dense inner twig core, dappled airy outer silhouette letting sun shafts through!
                let threshold = 1.0 + (jitter - 0.52) * 0.42;
                if dist <= threshold {
                    if dist > 0.54 && jitter < airiness * (dist - 0.48) * 1.45 {
                        continue;
                    }
                    let mat = if let Some((acc, prob)) = accent_leaf {
                        if jitter > (1.0 - prob) && (oy >= 0 || dist > 0.55) {
                            acc
                        } else {
                            primary_leaf
                        }
                    } else {
                        primary_leaf
                    };
                    set_leaf_inside(chunk, bx, by, bz, wx, wy, wz, mat);
                }
            }
        }
    }
}

/// Stamps all deterministic cross-chunk trees, giant mushrooms, coral reefs, crystal spires,
/// ice spires, and dense 3D surface undergrowth into `chunk`.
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

/// Standard jittered-grid flora pass (`CELL = 9`, `MARGIN = 11` -> branching limbs up to radius 10 never clip!).
fn stamp_standard_grid(seed: u64, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
    const CELL: i64 = 9;
    const MARGIN: i64 = 11;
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

            // Never spawn trees inside perched cliff-top pools!
            if col.cliff_pool_level > col.height {
                continue;
            }

            // Underwater coral gardens & swamp cypress rising from shallow water
            if col.height < SEA_LEVEL - 1 {
                if matches!(col.biome, BiomeId::TurquoiseCoralAtoll) && r_spawn < 0.62 {
                    stamp_coral_reef(seed, chunk, base_x, base_y, base_z, tx, col.height, tz, cx, cz);
                } else if col.biome == BiomeId::SunkenCypressSwamp
                    && col.height >= SEA_LEVEL - 5
                    && r_spawn < palette.tree_density
                {
                    stamp_sunken_cypress(seed, chunk, base_x, base_y, base_z, tx, col.height, tz, cx, cz);
                }
                continue;
            }

            // Lone dramatic windswept tree perched on flat-topped offshore cylindrical sea stacks (Image 4!)
            if col.sea_stack_factor > 0.68 && col.height >= SEA_LEVEL + 10 {
                if r_spawn < 0.72 {
                    stamp_windswept_coastal_tree(
                        seed,
                        chunk,
                        base_x,
                        base_y,
                        base_z,
                        tx,
                        col.height,
                        tz,
                        cx,
                        cz,
                        false,
                    );
                }
                continue;
            }

            // Keep trees clear of the center of carved river water channels, while allowing lush trees right along creek banks!
            if col.river_factor > 0.42 {
                continue;
            }

            if r_spawn > palette.tree_density {
                continue;
            }

            let ty = col.height;
            // Skip sheer vertical cliff faces for standard trees
            if !matches!(
                col.biome,
                BiomeId::VolcanicBasaltCaldera
                    | BiomeId::ObsidianAshWastes
                    | BiomeId::CrystalKarstHighlands
            ) {
                let h_x = evaluate_surface_height(seed, tx + 2, tz);
                let h_z = evaluate_surface_height(seed, tx, tz + 2);
                if (h_x - ty).abs().max((h_z - ty).abs()) > 5 {
                    continue;
                }
            }

            // Skip bare wet shore unless biome specifically grows right along the water
            let water_ok = matches!(
                col.biome,
                BiomeId::SunkenCypressSwamp
                    | BiomeId::TurquoiseCoralAtoll
                    | BiomeId::GoldenSandDunes
                    | BiomeId::CherryBlossomSanctuary
                    | BiomeId::BirchWhisperForest
                    | BiomeId::BioluminescentMushroomForest
            );
            if !water_ok && ty <= SEA_LEVEL + 1 {
                continue;
            }
            if ty > 256 {
                continue;
            }

            let variant = hash_f32_2(cx, cz, seed ^ 0x73C2_0004);
            match col.biome {
                BiomeId::BirchWhisperForest => {
                    if variant < 0.62 {
                        let gold = variant > 0.48;
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, gold);
                    } else if variant < 0.88 {
                        stamp_woodland_oak(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant);
                    } else {
                        stamp_mossy_boulder(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::GoldenAutumnWoodland => {
                    if variant < 0.88 {
                        stamp_autumn_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant);
                    } else {
                        stamp_mossy_boulder(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::AncientRedwoodCanopy => {
                    if variant < 0.42 {
                        stamp_branching_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else if variant < 0.66 {
                        stamp_mossy_boulder(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::MistyPineTaiga => {
                    if variant < 0.82 {
                        let snowy = ty > 108;
                        stamp_branching_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, snowy);
                    } else {
                        stamp_mossy_boulder(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::CherryBlossomSanctuary => {
                    stamp_cherry_blossom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::EmeraldBambooValley => {
                    if variant < 0.84 {
                        stamp_bamboo_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    } else {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::LushMossyJungle => {
                    if variant < 0.72 {
                        stamp_jungle_understory(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    } else {
                        stamp_bamboo_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::LavenderHighlandMeadows => {
                    if variant < 0.62 {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else {
                        stamp_cherry_blossom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::SunlitSavannaPlateau => {
                    if variant < 0.48 {
                        stamp_savanna_acacia(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::StratifiedRedCanyon => {
                    // Sparse desert scrub & weathered boulders on low flat benches
                    if ty < SEA_LEVEL + 20 && variant < 0.35 {
                        stamp_savanna_acacia(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::GoldenSandDunes => {
                    if col.oasis_factor > 0.44 && (SEA_LEVEL..=SEA_LEVEL + 9).contains(&ty) {
                        stamp_curved_palm(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::CoastalSeaArches => {
                    if ty > SEA_LEVEL + 16 {
                        let autumn_gold = variant > 0.64;
                        stamp_windswept_coastal_tree(
                            seed,
                            chunk,
                            base_x,
                            base_y,
                            base_z,
                            tx,
                            ty,
                            tz,
                            cx,
                            cz,
                            autumn_gold,
                        );
                    }
                }
                BiomeId::ChalkWhiteCliffs => {
                    if ty > SEA_LEVEL + 20 {
                        let autumn_gold = variant > 0.58;
                        stamp_windswept_coastal_tree(
                            seed,
                            chunk,
                            base_x,
                            base_y,
                            base_z,
                            tx,
                            ty,
                            tz,
                            cx,
                            cz,
                            autumn_gold,
                        );
                    }
                }
                BiomeId::TurquoiseCoralAtoll => {
                    if ty > SEA_LEVEL {
                        stamp_curved_palm(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::AlpineSnowPeaks => {
                    if ty < 138 {
                        stamp_branching_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, ty > 105);
                    }
                }
                BiomeId::FrozenIceSpires => {
                    if variant < 0.45 {
                        stamp_ice_spire(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::VolcanicBasaltCaldera => {
                    if ty > SEA_LEVEL + 1 && variant < 0.52 {
                        stamp_basalt_fumarole(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::ObsidianAshWastes => {
                    if ty > SEA_LEVEL + 1 && variant < 0.58 {
                        stamp_obsidian_shard(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::BioluminescentMushroomForest => {
                    // Image 7: clusters of glowing purple/cyan mushrooms mixed with golden & dark-teal branching trees!
                    if col.crater_cliff_factor > 0.35 {
                        continue;
                    }
                    if ty <= SEA_LEVEL + 3 {
                        // White beach edge: occasional golden lakeside tree or mushroom
                        if variant < 0.32 {
                            stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                        } else if variant < 0.52 {
                            stamp_autumn_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, 0.25);
                        }
                    } else if variant < 0.54 {
                        stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else if variant < 0.78 {
                        // Golden autumn trees glowing beside the crater lake (Image 7!)
                        stamp_autumn_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, 0.20);
                    } else {
                        stamp_woodland_oak(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant);
                    }
                }
                BiomeId::CrystalKarstHighlands => {
                    if ty > 102 {
                        // Small picturesque cliff-rim pines framing the turquoise mountain pools (Image 5!)
                        if variant < 0.65 {
                            stamp_karst_rim_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                        }
                    } else if variant < 0.55 {
                        stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::ShatteredSkyPillars => {
                    // Miniature wind-sculpted mountain pines & shrubs ringing cliff-top pools (Image 5!)
                    if ty > 96 {
                        stamp_karst_rim_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    } else if ty > SEA_LEVEL + 6 && variant < 0.55 {
                        stamp_branching_pine(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
                BiomeId::SunkenCypressSwamp => {
                    stamp_sunken_cypress(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::AncientAqueductValley => {
                    if variant < 0.55 {
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant > 0.36);
                    } else {
                        stamp_autumn_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant);
                    }
                }
                BiomeId::BioluminescentAbyssGrotto => {
                    if variant < 0.56 {
                        stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    } else {
                        stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, false);
                    }
                }
            }
        }
    }
}

/// Giant / Monumental flora grid (`CELL = 18`, `MARGIN = 15` -> 60m redwoods, giant tiered mushrooms,
/// jungle canopy giants, wide acacias & glacial spires never clip at chunk borders!).
fn stamp_giant_grid(seed: u64, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
    const CELL: i64 = 18;
    const MARGIN: i64 = 15;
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
            if ty <= SEA_LEVEL + 1 || ty > 188 || col.cliff_pool_level > ty || col.river_factor > 0.35 {
                continue;
            }

            match col.biome {
                BiomeId::AncientRedwoodCanopy if r_spawn < 0.82 => {
                    stamp_colossal_redwood(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::LushMossyJungle if r_spawn < 0.78 => {
                    stamp_jungle_giant(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                }
                BiomeId::SunlitSavannaPlateau if r_spawn < 0.68 => {
                    stamp_savanna_acacia(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                BiomeId::BioluminescentMushroomForest if r_spawn < 0.86 && col.crater_cliff_factor < 0.3 => {
                    stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                BiomeId::BioluminescentAbyssGrotto if r_spawn < 0.74 => {
                    if r_spawn < 0.45 {
                        stamp_glow_mushroom(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                    } else {
                        stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                    }
                }
                BiomeId::CrystalKarstHighlands if r_spawn < 0.68 && ty < 110 => {
                    stamp_amethyst_cluster(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                BiomeId::FrozenIceSpires if r_spawn < 0.78 => {
                    stamp_ice_spire(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                }
                _ => {}
            }
        }
    }
}

/// Lush 3D crossed-quad groundcover pass (`TALL_GRASS`, `WILDFLOWER_BLUE`, `WILDFLOWER_GOLD`,
/// `LAVENDER_TUFT`, `FERN`, `LILYPAD`) placed strictly at `h + 1` above solid ground!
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

            // Floating lilypads on swamp water & tranquil forest/cherry ponds
            if col.height < col.water_level {
                let ly = col.water_level + 1 - base_y;
                if (0..CHUNK_SIZE as i64).contains(&ly) {
                    let chance = match col.biome {
                        BiomeId::SunkenCypressSwamp => 0.095,
                        BiomeId::LushMossyJungle => 0.028,
                        BiomeId::CherryBlossomSanctuary => 0.042,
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

            // Skip submerged perched karst pools
            if col.cliff_pool_level > col.height {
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

            // Confirm surface below is natural grass/soil/moss (never growing grass out of pure snow/sand/ruin brick)
            if y > 0 {
                let below = chunk.get(x, y - 1, z);
                if !below.is_opaque()
                    || matches!(
                        below,
                        VoxelId::SNOW
                            | VoxelId::PACKED_ICE
                            | VoxelId::GLACIER_ICE
                            | VoxelId::SAND
                            | VoxelId::WHITE_SAND
                            | VoxelId::LAVA_MAGMA
                            | VoxelId::RUIN_BRICK
                            | VoxelId::DARK_RUIN_BRICK
                            | VoxelId::ANCIENT_PILLAR
                            | VoxelId::CHALK
                            | VoxelId::OBSIDIAN
                    )
                {
                    continue;
                }
            }

            // Skip sheer vertical cliff faces
            let steep = if x + 1 < CHUNK_SIZE && z + 1 < CHUNK_SIZE {
                let hx = columns[z * CHUNK_SIZE + x + 1].height;
                let hz = columns[(z + 1) * CHUNK_SIZE + x].height;
                (col.height - hx).abs().max((col.height - hz).abs()) >= 2
            } else {
                false
            };
            if steep {
                continue;
            }

            // Smooth organic botanical patch clustering (natural flower drifts instead of uniform static!)
            let patch = simplex_2d(wx as f32 * 0.075, wz as f32 * 0.075, seed ^ 0xF10E_0001) * 0.5 + 0.5;
            let near_creek_bank = col.river_factor > 0.04 && col.height <= SEA_LEVEL + 5;

            let accent = match col.biome {
                BiomeId::BirchWhisperForest | BiomeId::AncientAqueductValley => {
                    // Image 6: Lush 3D grass, daisies (`WILDFLOWER_GOLD`), blue wildflowers & ferns along forest creeks & glades!
                    let density = if near_creek_bank { 0.52 } else { 0.24 + patch * 0.14 };
                    if roll < density {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0002);
                        if near_creek_bank {
                            if sub < 0.24 {
                                Some(VoxelId::WILDFLOWER_GOLD)
                            } else if sub < 0.44 {
                                Some(VoxelId::WILDFLOWER_BLUE)
                            } else if sub < 0.62 {
                                Some(VoxelId::FERN)
                            } else {
                                Some(VoxelId::TALL_GRASS)
                            }
                        } else if patch > 0.62 && sub < 0.36 {
                            Some(if sub < 0.20 {
                                VoxelId::WILDFLOWER_BLUE
                            } else {
                                VoxelId::WILDFLOWER_GOLD
                            })
                        } else if sub < 0.22 {
                            Some(VoxelId::FERN)
                        } else {
                            Some(VoxelId::TALL_GRASS)
                        }
                    } else {
                        None
                    }
                }
                BiomeId::GoldenAutumnWoodland => {
                    let density = if near_creek_bank { 0.44 } else { 0.20 + patch * 0.12 };
                    if roll < density {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0003);
                        if sub < 0.26 {
                            Some(VoxelId::WILDFLOWER_GOLD)
                        } else if sub < 0.45 {
                            Some(VoxelId::FERN)
                        } else {
                            Some(VoxelId::TALL_GRASS)
                        }
                    } else {
                        None
                    }
                }
                BiomeId::LavenderHighlandMeadows => {
                    let density = 0.42 + patch * 0.24;
                    if roll < density {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0004);
                        if sub < 0.66 {
                            Some(VoxelId::LAVENDER_TUFT)
                        } else if sub < 0.80 {
                            Some(VoxelId::WILDFLOWER_BLUE)
                        } else {
                            Some(VoxelId::TALL_GRASS)
                        }
                    } else {
                        None
                    }
                }
                BiomeId::CherryBlossomSanctuary => {
                    let density = 0.26 + patch * 0.16;
                    if roll < density {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0005);
                        if sub < 0.28 {
                            Some(VoxelId::WILDFLOWER_GOLD)
                        } else if sub < 0.48 {
                            Some(VoxelId::WILDFLOWER_BLUE)
                        } else {
                            Some(VoxelId::TALL_GRASS)
                        }
                    } else {
                        None
                    }
                }
                BiomeId::AncientRedwoodCanopy | BiomeId::MistyPineTaiga => {
                    if roll < 0.24 + patch * 0.12 {
                        Some(if roll < 0.18 { VoxelId::FERN } else { VoxelId::TALL_GRASS })
                    } else {
                        None
                    }
                }
                BiomeId::LushMossyJungle | BiomeId::EmeraldBambooValley => {
                    if roll < 0.30 + patch * 0.14 {
                        Some(if roll < 0.22 { VoxelId::FERN } else { VoxelId::TALL_GRASS })
                    } else {
                        None
                    }
                }
                BiomeId::CoastalSeaArches | BiomeId::ChalkWhiteCliffs => {
                    if col.height > SEA_LEVEL + 16 && roll < 0.22 + patch * 0.12 {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0006);
                        if sub < 0.20 {
                            Some(VoxelId::WILDFLOWER_GOLD)
                        } else if sub < 0.32 {
                            Some(VoxelId::WILDFLOWER_BLUE)
                        } else {
                            Some(VoxelId::TALL_GRASS)
                        }
                    } else {
                        None
                    }
                }
                BiomeId::SunlitSavannaPlateau => {
                    if roll < 0.20 + patch * 0.10 {
                        Some(VoxelId::TALL_GRASS)
                    } else {
                        None
                    }
                }
                BiomeId::StratifiedRedCanyon => {
                    // Sparse desert grass tufts hugging flat contour terrace rims (Image 8!)
                    if roll < 0.048 {
                        Some(VoxelId::TALL_GRASS)
                    } else {
                        None
                    }
                }
                BiomeId::BioluminescentMushroomForest | BiomeId::BioluminescentAbyssGrotto => {
                    if roll < 0.20 {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0007);
                        if sub < 0.14 {
                            Some(VoxelId::GLOW_MUSHROOM_CYAN)
                        } else if sub < 0.24 {
                            Some(VoxelId::GLOW_MUSHROOM_MAGENTA)
                        } else if sub < 0.65 {
                            Some(VoxelId::FERN)
                        } else {
                            Some(VoxelId::TALL_GRASS)
                        }
                    } else {
                        None
                    }
                }
                BiomeId::CrystalKarstHighlands | BiomeId::ShatteredSkyPillars => {
                    if roll < 0.16 {
                        Some(if roll < 0.02 && col.biome == BiomeId::CrystalKarstHighlands {
                            VoxelId::AMETHYST_CRYSTAL
                        } else if roll < 0.09 {
                            VoxelId::FERN
                        } else {
                            VoxelId::TALL_GRASS
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some(mat) = accent {
                chunk.set(x, y, z, mat);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Tall Graceful Branching Birch (`BIRCH_LOG` + forked airy multi-tuft crown)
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
    let trunk_h = 16 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0001) * 11.0) as i64;
    if ty + trunk_h + 7 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    let lean_angle = hash_f32_2(cx, cz, seed ^ 0x95E4_0101) * std::f32::consts::TAU;
    let lean_mag = 1.2 + hash_f32_2(cx, cz, seed ^ 0x95E4_0201) * 2.2;
    let mid_x = tx as f32 + lean_angle.cos() * (lean_mag * 0.45);
    let mid_z = tz as f32 + lean_angle.sin() * (lean_mag * 0.45);
    let top_x = tx as f32 + lean_angle.cos() * lean_mag;
    let top_z = tz as f32 + lean_angle.sin() * lean_mag;

    // Gentle flared root base gripping terrain
    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 3, 1.8, 1.6, 0.65, VoxelId::BIRCH_LOG);

    // Graceful curved slender trunk
    let p0 = [tx as f32, ty as f32 - 1.0, tz as f32];
    let p1 = [mid_x, ty as f32 + trunk_h as f32 * 0.52, mid_z];
    let p2 = [top_x, ty as f32 + trunk_h as f32, top_z];
    draw_branch_segment(chunk, bx, by, bz, p0, p1, 0.72, 0.56, VoxelId::BIRCH_LOG);
    draw_branch_segment(chunk, bx, by, bz, p1, p2, 0.56, 0.48, VoxelId::BIRCH_LOG);

    let (primary_leaf, accent) = if golden {
        (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_BIRCH, 0.18)))
    } else {
        (VoxelId::LEAVES_BIRCH, Some((VoxelId::LEAVES_GOLD, 0.10)))
    };

    // 5–7 diverging upward-arching primary limbs with secondary forks and airy leaf tufts
    let branch_count = 5 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0301) * 3.0) as usize;
    let base_az = hash_f32_2(cx, cz, seed ^ 0x95E4_0401) * std::f32::consts::TAU;

    for i in 0..branch_count {
        let frac = 0.50 + (i as f32 / branch_count as f32) * 0.44;
        let bx0 = lerp(p0[0], p2[0], frac);
        let by0 = ty as f32 + trunk_h as f32 * frac;
        let bz0 = lerp(p0[2], p2[2], frac);

        let az = base_az + i as f32 * 2.399_963; // golden angle for natural spiral phyllotaxis!
        let reach = (1.15 - frac * 0.55) * (4.2 + hash_f32_3(cx, i as i64, cz, seed ^ 0x95E4_0501) * 2.2);
        let rise = 2.0 + hash_f32_3(cx, i as i64, cz, seed ^ 0x95E4_0601) * 2.4;

        let tip = [bx0 + az.cos() * reach, by0 + rise, bz0 + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, [bx0, by0, bz0], tip, 0.52, 0.45, VoxelId::BIRCH_LOG);

        // Airy organic foliage tuft at primary limb tip
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 97),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.6, tip[2]],
            3.1,
            1.9,
            3.1,
            primary_leaf,
            accent,
            0.34,
        );

        // Secondary forked sub-twig on lower/mid limbs for dappled multi-cluster silhouette
        if reach > 3.2 {
            let sub_az = az + if i & 1 == 0 { 0.68 } else { -0.68 };
            let mid_b = [lerp(bx0, tip[0], 0.55), lerp(by0, tip[1], 0.55), lerp(bz0, tip[2], 0.55)];
            let sub_tip = [
                mid_b[0] + sub_az.cos() * (reach * 0.55),
                mid_b[1] + 1.6,
                mid_b[2] + sub_az.sin() * (reach * 0.55),
            ];
            draw_branch_segment(chunk, bx, by, bz, mid_b, sub_tip, 0.45, 0.42, VoxelId::BIRCH_LOG);
            draw_leaf_tuft(
                seed.wrapping_add(i as u64 * 193),
                chunk,
                bx,
                by,
                bz,
                [sub_tip[0], sub_tip[1] + 0.5, sub_tip[2]],
                2.5,
                1.6,
                2.5,
                primary_leaf,
                accent,
                0.38,
            );
        }
    }

    // Airy crowning canopy cloud at apex
    draw_leaf_tuft(
        seed ^ 0x95E4_0901,
        chunk,
        bx,
        by,
        bz,
        [p2[0], p2[1] + 1.8, p2[2]],
        3.4,
        2.3,
        3.4,
        primary_leaf,
        accent,
        0.30,
    );
}

// ---------------------------------------------------------------------------
// 1b. Gnarled Woodland Oak (`OAK_LOG` + wide spreading dappled green canopy — Images 1 & 6)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_woodland_oak(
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
    let trunk_h = 13 + (hash_f32_2(cx, cz, seed ^ 0x0A1C_0001) * 9.0) as i64;
    if ty + trunk_h + 7 < by || ty - 4 > by + CHUNK_SIZE as i64 {
        return;
    }

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 4, 2.6, 2.5, 0.85, VoxelId::OAK_LOG);

    let lean_a = variant * std::f32::consts::TAU;
    let mid = [
        tx as f32 + lean_a.cos() * 1.4,
        ty as f32 + trunk_h as f32 * 0.55,
        tz as f32 + lean_a.sin() * 1.4,
    ];
    let fork = [
        tx as f32 + lean_a.cos() * 2.2,
        ty as f32 + trunk_h as f32 * 0.86,
        tz as f32 + lean_a.sin() * 2.2,
    ];
    draw_branch_segment(chunk, bx, by, bz, [tx as f32, ty as f32 - 1.0, tz as f32], mid, 1.15, 0.82, VoxelId::OAK_LOG);
    draw_branch_segment(chunk, bx, by, bz, mid, fork, 0.82, 0.64, VoxelId::OAK_LOG);

    let leaf_primary = if variant > 0.80 { VoxelId::LEAVES_BIRCH } else { VoxelId::LEAVES_OAK };
    let accent = Some((VoxelId::LEAVES_GOLD, 0.08));

    let limbs = 6usize;
    let az0 = hash_f32_2(cx, cz, seed ^ 0x0A1C_0101) * std::f32::consts::TAU;
    for i in 0..limbs {
        let az = az0 + i as f32 * 2.399_963;
        let frac = 0.56 + (i as f32 / limbs as f32) * 0.32;
        let start = [
            lerp(tx as f32, fork[0], frac),
            ty as f32 + trunk_h as f32 * frac,
            lerp(tz as f32, fork[2], frac),
        ];
        let reach = 4.6 + hash_f32_3(cx, i as i64, cz, seed ^ 0x0A1C_0201) * 3.0;
        let rise = 2.4 + hash_f32_3(cx, i as i64, cz, seed ^ 0x0A1C_0301) * 2.5;
        let elbow = [
            start[0] + az.cos() * reach * 0.55,
            start[1] + rise * 0.72,
            start[2] + az.sin() * reach * 0.55,
        ];
        let tip = [start[0] + az.cos() * reach, start[1] + rise, start[2] + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, start, elbow, 0.65, 0.52, VoxelId::OAK_LOG);
        draw_branch_segment(chunk, bx, by, bz, elbow, tip, 0.52, 0.45, VoxelId::OAK_LOG);

        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 131),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.8, tip[2]],
            3.7,
            2.1,
            3.7,
            leaf_primary,
            accent,
            0.30,
        );
    }

    draw_leaf_tuft(
        seed ^ 0x0A1C_0901,
        chunk,
        bx,
        by,
        bz,
        [fork[0], fork[1] + 2.6, fork[2]],
        4.2,
        2.5,
        4.2,
        leaf_primary,
        accent,
        0.26,
    );
}

// ---------------------------------------------------------------------------
// 2. Organic Autumn Woodland Tree (warm ochre-gold, muted rust & olive — NOT neon red!)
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
    let trunk_h = 14 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0002) * 8.0) as i64;
    if ty + trunk_h + 7 < by || ty - 4 > by + CHUNK_SIZE as i64 {
        return;
    }

    // Warm autumn palette: mostly ochre-gold & dappled olive-gold; crimson only muted/blended with gold!
    let (primary_leaf, accent) = if variant < 0.52 {
        (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_OAK, 0.22)))
    } else if variant < 0.78 {
        (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_CRIMSON, 0.34)))
    } else {
        (VoxelId::LEAVES_OAK, Some((VoxelId::LEAVES_GOLD, 0.38)))
    };

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 4, 2.4, 2.2, 0.82, VoxelId::OAK_LOG);

    let lean_a = hash_f32_2(cx, cz, seed ^ 0xA070_0102) * std::f32::consts::TAU;
    let top = [
        tx as f32 + lean_a.cos() * 1.8,
        ty as f32 + trunk_h as f32,
        tz as f32 + lean_a.sin() * 1.8,
    ];
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        top,
        1.05,
        0.58,
        VoxelId::OAK_LOG,
    );

    let limb_count = 6usize;
    let base_az = hash_f32_2(cx, cz, seed ^ 0xA070_0202) * std::f32::consts::TAU;
    for i in 0..limb_count {
        let frac = 0.52 + (i as f32 / limb_count as f32) * 0.42;
        let sx = lerp(tx as f32, top[0], frac);
        let sy = ty as f32 + trunk_h as f32 * frac;
        let sz = lerp(tz as f32, top[2], frac);

        let az = base_az + i as f32 * 2.399_963;
        let reach = 4.2 + hash_f32_3(cx, i as i64, cz, seed ^ 0xA070_0302) * 2.8;
        let rise = 1.8 + hash_f32_3(cx, i as i64, cz, seed ^ 0xA070_0402) * 2.2;
        let tip = [sx + az.cos() * reach, sy + rise, sz + az.sin() * reach];

        draw_branch_segment(chunk, bx, by, bz, [sx, sy, sz], tip, 0.58, 0.45, VoxelId::OAK_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 157),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.7, tip[2]],
            3.5,
            2.0,
            3.5,
            primary_leaf,
            accent,
            0.32,
        );
    }

    draw_leaf_tuft(
        seed ^ 0xA070_0902,
        chunk,
        bx,
        by,
        bz,
        [top[0], top[1] + 2.0, top[2]],
        3.9,
        2.4,
        3.9,
        primary_leaf,
        accent,
        0.28,
    );
}

// ---------------------------------------------------------------------------
// 3. Colossal Ancient Redwood (`REDWOOD_LOG` 40–62m, tiered drooping branch arms — NO cones!)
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
    let raw_h = 40 + (hash_f32_2(cx, cz, seed ^ 0x3ED0_0003) * 22.0) as i64;
    let trunk_h = raw_h.min(308 - ty).max(26);
    if ty + trunk_h + 7 < by || ty - 6 > by + CHUNK_SIZE as i64 {
        return;
    }

    // Massive flared gripping buttress roots
    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 6, 4.6, 6.0, 1.35, VoxelId::REDWOOD_LOG);

    // Monumental gently tapering trunk (r=2.1 base -> r=0.55 apex)
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 3.0, tz as f32],
        [tx as f32, ty as f32 + trunk_h as f32 * 0.45, tz as f32],
        2.15,
        1.35,
        VoxelId::REDWOOD_LOG,
    );
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 + trunk_h as f32 * 0.45, tz as f32],
        [tx as f32, ty as f32 + trunk_h as f32, tz as f32],
        1.35,
        0.52,
        VoxelId::REDWOOD_LOG,
    );

    // Horizontal / gently drooping tiered branch arms with wide open sunlit gaps!
    let foliage_start = (trunk_h as f32 * 0.36) as i64;
    let base_az = hash_f32_2(cx, cz, seed ^ 0x3ED1_0103) * std::f32::consts::TAU;
    let mut tier_idx = 0usize;
    let mut dy = foliage_start;

    while dy < trunk_h {
        let progress = ((dy - foliage_start) as f32 / (trunk_h - foliage_start).max(1) as f32).clamp(0.0, 1.0);
        let arms_in_whorl = if progress > 0.78 { 3 } else { 4 };
        let base_reach = (1.0 - progress * 0.72) * 8.4 + 1.8;

        for a_i in 0..arms_in_whorl {
            let az = base_az
                + tier_idx as f32 * 1.17
                + (a_i as f32 / arms_in_whorl as f32) * std::f32::consts::TAU
                + (hash_f32_3(cx, dy + a_i as i64, cz, seed ^ 0x3ED1_0203) - 0.5) * 0.35;
            let reach = base_reach * (0.78 + hash_f32_3(cx, dy * 7 + a_i as i64, cz, seed ^ 0x3ED1_0303) * 0.38);
            let droop = -1.2 - (1.0 - progress) * 1.4;

            let start = [tx as f32, (ty + dy) as f32, tz as f32];
            let mid = [
                start[0] + az.cos() * reach * 0.58,
                start[1] + droop * 0.35,
                start[2] + az.sin() * reach * 0.58,
            ];
            let tip = [
                start[0] + az.cos() * reach,
                start[1] + droop,
                start[2] + az.sin() * reach,
            ];

            draw_branch_segment(chunk, bx, by, bz, start, mid, 0.72, 0.52, VoxelId::REDWOOD_LOG);
            draw_branch_segment(chunk, bx, by, bz, mid, tip, 0.52, 0.45, VoxelId::REDWOOD_LOG);

            let pad_r = (2.2 + (1.0 - progress) * 1.8).max(1.8);
            draw_leaf_tuft(
                seed.wrapping_add((dy as u64) * 53 + a_i as u64 * 17),
                chunk,
                bx,
                by,
                bz,
                [tip[0], tip[1] + 0.5, tip[2]],
                pad_r,
                1.5,
                pad_r,
                VoxelId::LEAVES_REDWOOD,
                Some((VoxelId::LEAVES_PINE, 0.20)),
                0.28,
            );
            if reach > 5.0 {
                draw_leaf_tuft(
                    seed.wrapping_add((dy as u64) * 71 + a_i as u64 * 31),
                    chunk,
                    bx,
                    by,
                    bz,
                    [mid[0], mid[1] + 0.8, mid[2]],
                    pad_r * 0.85,
                    1.5,
                    pad_r * 0.85,
                    VoxelId::LEAVES_REDWOOD,
                    None,
                    0.30,
                );
            }
        }

        tier_idx += 1;
        dy += if progress > 0.72 { 3 } else { 4 };
    }

    // Airy redwood crown spire tuft
    draw_leaf_tuft(
        seed ^ 0x3ED1_0903,
        chunk,
        bx,
        by,
        bz,
        [tx as f32, (ty + trunk_h + 2) as f32, tz as f32],
        2.8,
        3.2,
        2.8,
        VoxelId::LEAVES_REDWOOD,
        None,
        0.25,
    );
}

// ---------------------------------------------------------------------------
// 4. Organic Branching Mountain Pine (irregular whorled drooping limbs — NO Minecraft cones!)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_branching_pine(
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
    let trunk_h = 16 + (hash_f32_2(cx, cz, seed ^ 0x910E_0004) * 12.0) as i64;
    if ty + trunk_h + 5 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 3, 1.8, 1.5, 0.65, VoxelId::PINE_LOG);
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        [tx as f32, (ty + trunk_h) as f32, tz as f32],
        0.78,
        0.46,
        VoxelId::PINE_LOG,
    );

    let start_dy = (trunk_h / 3).max(5);
    let base_az = hash_f32_2(cx, cz, seed ^ 0x910E_0104) * std::f32::consts::TAU;
    let accent = if snowy {
        Some((VoxelId::SNOW, 0.34))
    } else {
        Some((VoxelId::LEAVES_REDWOOD, 0.14))
    };

    let mut dy = start_dy;
    let mut whorl = 0usize;
    while dy < trunk_h {
        let progress = ((dy - start_dy) as f32 / (trunk_h - start_dy).max(1) as f32).clamp(0.0, 1.0);
        let arms = if progress > 0.72 { 3 } else { 4 };
        let base_reach = (1.0 - progress * 0.78) * 5.2 + 1.2;

        for a_i in 0..arms {
            let az = base_az
                + whorl as f32 * 1.25
                + (a_i as f32 / arms as f32) * std::f32::consts::TAU
                + (hash_f32_3(cx, dy + a_i as i64, cz, seed ^ 0x910E_0204) - 0.5) * 0.4;
            let reach = base_reach * (0.76 + hash_f32_3(cx, dy * 5 + a_i as i64, cz, seed ^ 0x910E_0304) * 0.42);
            let droop = -0.8 - (1.0 - progress) * 0.9;
            let start = [tx as f32, (ty + dy) as f32, tz as f32];
            let tip = [start[0] + az.cos() * reach, start[1] + droop, start[2] + az.sin() * reach];

            if reach > 2.2 {
                draw_branch_segment(chunk, bx, by, bz, start, tip, 0.48, 0.42, VoxelId::PINE_LOG);
            }
            let pad = (1.7 + (1.0 - progress) * 1.35).max(1.4);
            draw_leaf_tuft(
                seed.wrapping_add(dy as u64 * 41 + a_i as u64 * 19),
                chunk,
                bx,
                by,
                bz,
                [tip[0], tip[1] + 0.4, tip[2]],
                pad,
                1.3,
                pad,
                VoxelId::LEAVES_PINE,
                accent,
                0.30,
            );
        }

        whorl += 1;
        dy += 3;
    }

    draw_leaf_tuft(
        seed ^ 0x910E_0904,
        chunk,
        bx,
        by,
        bz,
        [tx as f32, (ty + trunk_h + 1) as f32, tz as f32],
        1.8,
        2.5,
        1.8,
        VoxelId::LEAVES_PINE,
        accent,
        0.22,
    );
}

// ---------------------------------------------------------------------------
// 4b. Sculptural Windswept Coastal & Sea-Stack Umbrella Tree (Image 4!)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_windswept_coastal_tree(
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
    autumn_gold: bool,
) {
    let trunk_h = 10 + (hash_f32_2(cx, cz, seed ^ 0xC0A5_0001) * 7.0) as i64;
    if ty + trunk_h + 6 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    let wind_a = hash_f32_2(cx, cz, seed ^ 0xC0A5_0002) * std::f32::consts::TAU;
    let bend = 2.0 + hash_f32_2(cx, cz, seed ^ 0xC0A5_0003) * 1.8;
    let mid = [
        tx as f32 + wind_a.cos() * bend * 0.4,
        ty as f32 + trunk_h as f32 * 0.55,
        tz as f32 + wind_a.sin() * bend * 0.4,
    ];
    let top = [
        tx as f32 + wind_a.cos() * bend,
        ty as f32 + trunk_h as f32,
        tz as f32 + wind_a.sin() * bend,
    ];

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 3, 2.0, 1.8, 0.72, VoxelId::OAK_LOG);
    draw_branch_segment(chunk, bx, by, bz, [tx as f32, ty as f32 - 1.0, tz as f32], mid, 0.85, 0.62, VoxelId::OAK_LOG);
    draw_branch_segment(chunk, bx, by, bz, mid, top, 0.62, 0.50, VoxelId::OAK_LOG);

    let (leaf_mat, accent) = if autumn_gold {
        (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_CRIMSON, 0.22)))
    } else {
        (VoxelId::LEAVES_OAK, Some((VoxelId::LEAVES_BIRCH, 0.25)))
    };

    // 4 flat windswept spreading umbrella boughs (Image 4!)
    for i in 0..4usize {
        let az = wind_a + (i as f32 - 1.5) * 1.25;
        let reach = 3.4 + hash_f32_3(cx, i as i64, cz, seed ^ 0xC0A5_0004) * 2.2;
        let tip = [top[0] + az.cos() * reach, top[1] + 0.8 + (i & 1) as f32 * 0.7, top[2] + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, [top[0], top[1] - 1.2, top[2]], tip, 0.52, 0.45, VoxelId::OAK_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 107),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.5, tip[2]],
            3.3,
            1.45,
            3.3,
            leaf_mat,
            accent,
            0.28,
        );
    }
    draw_leaf_tuft(
        seed ^ 0xC0A5_0009,
        chunk,
        bx,
        by,
        bz,
        [top[0], top[1] + 1.4, top[2]],
        3.6,
        1.6,
        3.6,
        leaf_mat,
        accent,
        0.26,
    );
}

// ---------------------------------------------------------------------------
// 4c. Compact Gnarled Karst-Rim Cliff Pine (framing turquoise pools — Image 5!)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_karst_rim_pine(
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
    let trunk_h = 7 + (hash_f32_2(cx, cz, seed ^ 0x4A25_7001) * 6.0) as i64;
    if ty + trunk_h + 4 < by || ty - 2 > by + CHUNK_SIZE as i64 {
        return;
    }
    let a = hash_f32_2(cx, cz, seed ^ 0x4A25_7002) * std::f32::consts::TAU;
    let top = [tx as f32 + a.cos() * 1.4, (ty + trunk_h) as f32, tz as f32 + a.sin() * 1.4];
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        top,
        0.58,
        0.44,
        VoxelId::PINE_LOG,
    );
    for i in 0..3usize {
        let az = a + i as f32 * 2.1;
        let by0 = ty as f32 + trunk_h as f32 * (0.55 + i as f32 * 0.18);
        let tip = [tx as f32 + az.cos() * 2.4, by0 + 0.5, tz as f32 + az.sin() * 2.4];
        draw_branch_segment(chunk, bx, by, bz, [tx as f32, by0, tz as f32], tip, 0.44, 0.40, VoxelId::PINE_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 67),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.4, tip[2]],
            2.1,
            1.15,
            2.1,
            VoxelId::LEAVES_PINE,
            None,
            0.30,
        );
    }
    draw_leaf_tuft(
        seed ^ 0x4A25_7009,
        chunk,
        bx,
        by,
        bz,
        [top[0], top[1] + 0.9, top[2]],
        2.3,
        1.3,
        2.3,
        VoxelId::LEAVES_PINE,
        None,
        0.24,
    );
}

// ---------------------------------------------------------------------------
// 5. Branching Arched Cherry Blossom (`CHERRY_LOG` + floating pink blossom clouds)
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
    let trunk_h = 9 + (hash_f32_2(cx, cz, seed ^ 0xC4E2_0005) * 5.0) as i64;
    if ty + trunk_h + 7 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    let lean_a = hash_f32_2(cx, cz, seed ^ 0xC4E2_0105) * std::f32::consts::TAU;
    let fork = [
        tx as f32 + lean_a.cos() * 2.2,
        ty as f32 + trunk_h as f32,
        tz as f32 + lean_a.sin() * 2.2,
    ];
    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 3, 2.0, 1.8, 0.72, VoxelId::CHERRY_LOG);
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        fork,
        0.88,
        0.58,
        VoxelId::CHERRY_LOG,
    );

    for i in 0..5usize {
        let az = lean_a + i as f32 * 2.399_963;
        let reach = 3.8 + hash_f32_3(cx, i as i64, cz, seed ^ 0xC4E2_0205) * 2.6;
        let rise = 1.6 + hash_f32_3(cx, i as i64, cz, seed ^ 0xC4E2_0305) * 2.2;
        let tip = [fork[0] + az.cos() * reach, fork[1] + rise, fork[2] + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, fork, tip, 0.55, 0.44, VoxelId::CHERRY_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 89),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.6, tip[2]],
            3.4,
            1.65,
            3.4,
            VoxelId::LEAVES_CHERRY,
            None,
            0.30,
        );
    }

    draw_leaf_tuft(
        seed ^ 0xC4E2_0905,
        chunk,
        bx,
        by,
        bz,
        [fork[0], fork[1] + 2.4, fork[2]],
        3.2,
        1.7,
        3.2,
        VoxelId::LEAVES_CHERRY,
        None,
        0.26,
    );
}

// ---------------------------------------------------------------------------
// 6. Emerald Bamboo Cluster (`BAMBOO_STALK` + feathery `LEAVES_JUNGLE` plumes)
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
    if ty + 28 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }
    let culm_count = 3 + (hash_f32_2(cx, cz, seed ^ 0xBA3B_0006) * 4.0) as i64;
    const OFFSETS: [(i64, i64); 6] = [(0, 0), (2, 0), (-1, 2), (1, -2), (-2, -1), (2, 2)];

    for (i, &(ox, oz)) in OFFSETS.iter().enumerate().take(culm_count.min(6) as usize) {
        let sx = tx + ox;
        let sz = tz + oz;
        let h = 15 + (hash_f32_3(sx, i as i64, sz, seed ^ 0xBA3B_0106) * 13.0) as i64;
        for dy in 1..=h {
            set_solid_inside(chunk, bx, by, bz, sx, ty + dy, sz, VoxelId::BAMBOO_STALK);
        }
        for dy in (h - 3)..=(h + 1) {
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
// 7a. Branching Lush Jungle Canopy Giant (flared roots + wide spreading limbs + vines)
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
    let trunk_h = 22 + (hash_f32_2(cx, cz, seed ^ 0x4061_0007) * 14.0) as i64;
    if ty + trunk_h + 9 < by || ty - 5 > by + CHUNK_SIZE as i64 {
        return;
    }

    let log_mat = if (cx ^ cz) & 1 == 0 {
        VoxelId::OAK_LOG
    } else {
        VoxelId::CYPRESS_LOG
    };

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 5, 4.0, 5.0, 1.15, log_mat);
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 2.0, tz as f32],
        [tx as f32, (ty + trunk_h) as f32, tz as f32],
        1.55,
        0.85,
        log_mat,
    );

    let top_y = (ty + trunk_h) as f32;
    let base_az = hash_f32_2(cx, cz, seed ^ 0x4061_0107) * std::f32::consts::TAU;
    for i in 0..6usize {
        let az = base_az + i as f32 * 2.399_963;
        let start_y = top_y - 4.0 + (i as f32 * 0.7);
        let reach = 6.5 + hash_f32_3(cx, i as i64, cz, seed ^ 0x4061_0207) * 3.5;
        let tip = [tx as f32 + az.cos() * reach, start_y + 3.2, tz as f32 + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, [tx as f32, start_y, tz as f32], tip, 0.78, 0.50, log_mat);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 113),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.8, tip[2]],
            4.5,
            2.1,
            4.5,
            VoxelId::LEAVES_JUNGLE,
            Some((VoxelId::LEAVES_OAK, 0.16)),
            0.26,
        );

        // Hanging jungle vine curtains from limb tips
        let vx = tip[0].round() as i64;
        let vz = tip[2].round() as i64;
        let vlen = 5 + (hash_f32_2(vx, vz, seed ^ 0x4061_0307) * 7.0) as i64;
        for step in 1..=vlen {
            set_leaf_inside(chunk, bx, by, bz, vx, tip[1].round() as i64 - step, vz, VoxelId::LEAVES_JUNGLE);
        }
    }

    draw_leaf_tuft(
        seed ^ 0x4061_0907,
        chunk,
        bx,
        by,
        bz,
        [tx as f32, top_y + 2.8, tz as f32],
        5.0,
        2.3,
        5.0,
        VoxelId::LEAVES_JUNGLE,
        None,
        0.24,
    );
}

// ---------------------------------------------------------------------------
// 7b. Branching Jungle Understory Tree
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
    let trunk_h = 8 + (hash_f32_2(cx, cz, seed ^ 0x4061_0307) * 5.0) as i64;
    if ty + trunk_h + 5 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }
    let a = hash_f32_2(cx, cz, seed ^ 0x4061_0407) * std::f32::consts::TAU;
    let top = [tx as f32 + a.cos() * 1.4, (ty + trunk_h) as f32, tz as f32 + a.sin() * 1.4];
    draw_branch_segment(chunk, bx, by, bz, [tx as f32, ty as f32, tz as f32], top, 0.62, 0.46, VoxelId::OAK_LOG);
    for i in 0..3usize {
        let az = a + i as f32 * 2.1;
        let tip = [top[0] + az.cos() * 2.8, top[1] + 1.2, top[2] + az.sin() * 2.8];
        draw_branch_segment(chunk, bx, by, bz, top, tip, 0.45, 0.42, VoxelId::OAK_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 43),
            chunk,
            bx,
            by,
            bz,
            tip,
            2.8,
            1.5,
            2.8,
            VoxelId::LEAVES_JUNGLE,
            None,
            0.30,
        );
    }
}

// ---------------------------------------------------------------------------
// 8. Twisted Multi-Fork Flat-Top Savanna Acacia (`ACACIA_LOG` + `LEAVES_ACACIA`)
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
    let trunk_h = if large { 11 } else { 7 } + (hash_f32_2(cx, cz, seed ^ 0xACA1_0008) * 5.0) as i64;
    if ty + trunk_h + 6 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    let lean_a = hash_f32_2(cx, cz, seed ^ 0xACA1_0108) * std::f32::consts::TAU;
    let fork = [
        tx as f32 + lean_a.cos() * 2.6,
        ty as f32 + trunk_h as f32 * 0.72,
        tz as f32 + lean_a.sin() * 2.6,
    ];
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        fork,
        if large { 0.88 } else { 0.64 },
        0.58,
        VoxelId::ACACIA_LOG,
    );

    let limbs = if large { 4 } else { 2 };
    for i in 0..limbs {
        let az = lean_a + (i as f32 / limbs as f32) * std::f32::consts::TAU + 0.4;
        let reach = if large { 5.4 } else { 3.5 };
        let tip = [fork[0] + az.cos() * reach, fork[1] + 2.8 + (i & 1) as f32, fork[2] + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, fork, tip, 0.54, 0.44, VoxelId::ACACIA_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 79),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.5, tip[2]],
            if large { 4.4 } else { 3.2 },
            1.25,
            if large { 4.4 } else { 3.2 },
            VoxelId::LEAVES_ACACIA,
            None,
            0.28,
        );
    }
}

// ---------------------------------------------------------------------------
// 9. Gracefully Curved Oasis / Atoll Palm (`PALM_LOG` + 7 arched fronds)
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
    let trunk_h = 11 + (hash_f32_2(cx, cz, seed ^ 0x9A13_0009) * 6.0) as i64;
    if ty + trunk_h + 6 < by || ty > by + CHUNK_SIZE as i64 {
        return;
    }

    let angle = hash_f32_2(cx, cz, seed ^ 0x9A13_0109) * std::f32::consts::TAU;
    let lean_x = angle.cos();
    let lean_z = angle.sin();

    let mut top_x = tx;
    let mut top_z = tz;
    for dy in 1..=trunk_h {
        let t = dy as f32 / trunk_h as f32;
        let curve = t * t * 3.4;
        top_x = tx + (lean_x * curve).round() as i64;
        top_z = tz + (lean_z * curve).round() as i64;
        set_solid_inside(chunk, bx, by, bz, top_x, ty + dy, top_z, VoxelId::PALM_LOG);
    }

    let crown_y = ty + trunk_h + 1;
    set_leaf_inside(chunk, bx, by, bz, top_x, crown_y, top_z, VoxelId::LEAVES_PALM);

    for i in 0..7usize {
        let fa = angle + (i as f32 / 7.0) * std::f32::consts::TAU;
        let fx = fa.cos();
        let fz = fa.sin();
        for step in 1..=5 {
            let px = top_x + (fx * step as f32).round() as i64;
            let pz = top_z + (fz * step as f32).round() as i64;
            let py = match step {
                1 => crown_y,
                2 => crown_y + 1,
                3 => crown_y,
                4 => crown_y - 1,
                _ => crown_y - 2,
            };
            set_leaf_inside(chunk, bx, by, bz, px, py, pz, VoxelId::LEAVES_PALM);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Branching Sunken Swamp Cypress (`CYPRESS_LOG` + buttress roots + hanging moss)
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
    let trunk_h = 12 + (hash_f32_2(cx, cz, seed ^ 0xC99E_0010) * 7.0) as i64;
    let base_y_root = ty.min(SEA_LEVEL - 1);
    let top_y = ty.max(SEA_LEVEL) + trunk_h;
    if top_y + 6 < by || base_y_root - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    draw_root_flares(
        seed,
        chunk,
        bx,
        by,
        bz,
        tx,
        ty.max(SEA_LEVEL),
        tz,
        5,
        3.0,
        3.2,
        0.92,
        VoxelId::CYPRESS_LOG,
    );
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, (base_y_root - 2) as f32, tz as f32],
        [tx as f32, top_y as f32, tz as f32],
        1.05,
        0.52,
        VoxelId::CYPRESS_LOG,
    );

    let az0 = hash_f32_2(cx, cz, seed ^ 0xC99E_0110) * std::f32::consts::TAU;
    for i in 0..5usize {
        let az = az0 + i as f32 * 2.399_963;
        let reach = 4.2 + hash_f32_3(cx, i as i64, cz, seed ^ 0xC99E_0210) * 2.2;
        let start = [tx as f32, (top_y - 3 + (i as i64 % 3)) as f32, tz as f32];
        let tip = [tx as f32 + az.cos() * reach, top_y as f32 + 1.2, tz as f32 + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, start, tip, 0.55, 0.44, VoxelId::CYPRESS_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 61),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.5, tip[2]],
            3.3,
            1.6,
            3.3,
            VoxelId::LEAVES_OAK,
            Some((VoxelId::LEAVES_JUNGLE, 0.25)),
            0.30,
        );
        // Hanging moss tendrils
        let vx = tip[0].round() as i64;
        let vz = tip[2].round() as i64;
        let vlen = 3 + (hash_f32_2(vx, vz, seed ^ 0xC99E_0310) * 4.0) as i64;
        for step in 1..=vlen {
            set_leaf_inside(chunk, bx, by, bz, vx, tip[1].round() as i64 - step, vz, VoxelId::LEAVES_JUNGLE);
        }
    }

    if hash_f32_2(cx, cz, seed ^ 0xC99E_0410) > 0.72 {
        set_solid_inside(chunk, bx, by, bz, tx + 2, top_y - 3, tz, VoxelId::LANTERN_WARM);
    }
}

// ---------------------------------------------------------------------------
// 11. Giant Tiered Ribbed Bioluminescent Mushroom (Image 7 — Deep Purple Cap + Cyan Gill Rim!)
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
        13 + (hash_f32_2(cx, cz, seed ^ 0x6103_0011) * 10.0) as i64
    } else {
        6 + (hash_f32_2(cx, cz, seed ^ 0x6103_0011) * 5.0) as i64
    };
    let cap_r: f32 = if giant {
        6.2 + hash_f32_2(cx, cz, seed ^ 0x6103_0012) * 2.4
    } else {
        3.2 + hash_f32_2(cx, cz, seed ^ 0x6103_0012) * 1.2
    };
    let cap_h: i64 = if giant { 6 } else { 3 };

    if ty + stem_h + cap_h + 3 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    // Curved graceful pale stem (`MUSHROOM_STEM`)
    let bend_a = hash_f32_2(cx, cz, seed ^ 0x6103_0211) * std::f32::consts::TAU;
    let bend_mag = if giant { 3.0 } else { 1.4 };
    let mid = [
        tx as f32 + bend_a.cos() * bend_mag * 0.65,
        ty as f32 + stem_h as f32 * 0.52,
        tz as f32 + bend_a.sin() * bend_mag * 0.65,
    ];
    let cap_center = [
        tx as f32 + bend_a.cos() * bend_mag,
        (ty + stem_h) as f32,
        tz as f32 + bend_a.sin() * bend_mag,
    ];

    let stem_r0 = if giant { 1.55 } else { 0.85 };
    let stem_r1 = if giant { 1.05 } else { 0.60 };
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, (ty - 2) as f32, tz as f32],
        mid,
        stem_r0,
        stem_r1,
        VoxelId::MUSHROOM_STEM,
    );
    draw_branch_segment(chunk, bx, by, bz, mid, cap_center, stem_r1, stem_r1 * 0.85, VoxelId::MUSHROOM_STEM);

    // Wide tiered ribbed deep-purple/indigo cap (`GLOW_MUSHROOM_MAGENTA` + `AMETHYST_CRYSTAL` ribs)
    // with luminous glowing electric-cyan (`GLOW_MUSHROOM_CYAN`) gill ring underneath! (Image 7!)
    let ccx = cap_center[0].round() as i64;
    let ccy = cap_center[1].round() as i64;
    let ccz = cap_center[2].round() as i64;
    let ir = cap_r.ceil() as i64 + 1;

    // Glowing cyan gill ring right underneath the outer cap skirt
    let gill_y = ccy - 1;
    if gill_y >= by && gill_y < by + CHUNK_SIZE as i64 {
        for dz in -ir..=ir {
            for dx in -ir..=ir {
                let d = ((dx * dx + dz * dz) as f32).sqrt();
                let ang = (dz as f32).atan2(dx as f32);
                let radial_rib = ((ang * if giant { 12.0 } else { 8.0 }).cos()) > 0.35;
                // Luminous outer cyan glow rim + radial cyan gill spokes underneath!
                if (d >= cap_r - 1.55 && d <= cap_r + 0.15) || (d >= 1.5 && d < cap_r - 1.5 && radial_rib) {
                    set_solid_inside(chunk, bx, by, bz, ccx + dx, gill_y, ccz + dz, VoxelId::GLOW_MUSHROOM_CYAN);
                }
            }
        }
    }

    // Concentric stepped fluted dome tiers rising above the cyan gill rim
    for dy in 0..=cap_h {
        let wy = ccy + dy;
        if wy < by || wy >= by + CHUNK_SIZE as i64 {
            continue;
        }
        let t = dy as f32 / cap_h.max(1) as f32;
        // Tiered silhouette: wide lower tier -> stepped mid shelf -> rounded purple boss
        let tier_profile = if t < 0.35 {
            1.0 - t * 0.35
        } else if t < 0.72 {
            0.84 - (t - 0.35) * 0.65
        } else {
            (0.56 - (t - 0.72) * 1.45).max(0.18)
        };
        let outer_r = cap_r * tier_profile;
        let inner_r = if dy == cap_h { 0.0 } else { (outer_r - 1.8).max(0.0) };
        let r_int = outer_r.ceil() as i64 + 1;

        for dz in -r_int..=r_int {
            for dx in -r_int..=r_int {
                let d = ((dx * dx + dz * dz) as f32).sqrt();
                let ang = (dz as f32).atan2(dx as f32);
                // Subtle fluted mushroom cap ribs
                let flute = (ang * if giant { 12.0 } else { 8.0 }).sin() * 0.32;
                let eff_outer = outer_r + flute;

                if d <= eff_outer + 0.2 && (dy == cap_h || d >= inner_r) {
                    let mat = if dy == 0 && d > eff_outer - 0.95 {
                        // Rim tip shows crisp electric-cyan luminous accent edge!
                        VoxelId::GLOW_MUSHROOM_CYAN
                    } else if flute < -0.18 && dy > 0 && dy < cap_h {
                        // Deep indigo-violet rib groove contrast
                        VoxelId::AMETHYST_CRYSTAL
                    } else {
                        // Deep royal-purple bioluminescent cap (with cyan gill tile on -Y underside!)
                        VoxelId::GLOW_MUSHROOM_MAGENTA
                    };
                    set_solid_inside(chunk, bx, by, bz, ccx + dx, wy, ccz + dz, mat);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 12. Underwater Coral Reef Cluster (`CORAL_BLUE`/`CORAL_PINK`/`CORAL_GOLD` 3D cross-flora!)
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
    if ty + 4 < by || ty > by + CHUNK_SIZE as i64 || ty >= SEA_LEVEL - 1 {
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

    // Place 3D crossed coral fan clusters sitting cleanly on the sandy seabed
    for &(dx, dz) in &[(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-2, 1), (2, -1), (1, 2)] {
        if hash_f32_2(tx + dx, tz + dz, seed ^ 0xC02A_0112) > 0.35 {
            set_underwater_inside(chunk, bx, by, bz, tx + dx, ty + 1, tz + dz, coral);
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
        14 + (hash_f32_2(cx, cz, seed ^ 0xA3E7_0013) * 10.0) as i64
    } else {
        6 + (hash_f32_2(cx, cz, seed ^ 0xA3E7_0013) * 5.0) as i64
    };
    if ty + height + 2 < by || ty - 2 > by + CHUNK_SIZE as i64 {
        return;
    }

    let lean_x = (hash_f32_2(cx, cz, seed ^ 0xA3E7_0113) - 0.5) * 0.55;
    let lean_z = (hash_f32_2(cx, cz, seed ^ 0xA3E7_0213) - 0.5) * 0.55;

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
// 14. Towering Translucent Glacial Ice Spire (`GLACIER_ICE` + `PACKED_ICE`, up to 48m!)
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
        26 + (hash_f32_2(cx, cz, seed ^ 0x1CE5_0014) * 24.0) as i64
    } else {
        11 + (hash_f32_2(cx, cz, seed ^ 0x1CE5_0014) * 9.0) as i64
    };
    if ty + height + 2 < by || ty - 4 > by + CHUNK_SIZE as i64 {
        return;
    }

    let base_r: f32 = if giant { 4.2 } else { 2.0 };
    for dy in -3..=height {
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
// 15. Volcanic Basalt Fumarole, Obsidian Shard & Mossy Forest Boulder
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
    let h = 5 + (hash_f32_2(cx, cz, seed ^ 0xBA5A_0015) * 7.0) as i64;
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
    let h = 8 + (hash_f32_2(cx, cz, seed ^ 0x0B51_0015) * 11.0) as i64;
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
    if ty + 4 < by || ty - 2 > by + CHUNK_SIZE as i64 {
        return;
    }
    let rad = 1 + (hash_f32_2(cx, cz, seed ^ 0xB01D_0015) * 1.8) as i64;
    for dy in -1..=rad {
        for dz in -rad..=rad {
            for dx in -rad..=rad {
                if dx * dx + dy * dy + dz * dz <= rad * rad + 1 {
                    let mat = if dy >= rad - 1 {
                        VoxelId::MOSS_STONE
                    } else if (dx + dy + dz) & 1 == 0 {
                        VoxelId::SLATE
                    } else {
                        VoxelId::STONE
                    };
                    set_solid_inside(chunk, bx, by, bz, tx + dx, ty + dy, tz + dz, mat);
                }
            }
        }
    }
}
