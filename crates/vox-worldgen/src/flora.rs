//! Procedural botanical branching trees, giant tiered bioluminescent mushrooms,
//! coastal windswept sea-stack trees, coral reefs, crystal/ice spires, and lush
//! 3D crossed-quad undergrowth (`TALL_GRASS`, `WILDFLOWER_BLUE`, `WILDFLOWER_GOLD`,
//! `LAVENDER_TUFT`, `FERN`, `LILYPAD`, `CORAL_*`) placed strictly at `h + 1` above
//! solid terrain with guaranteed zero chunk-boundary clipping.

use vox_core::BiomeId;
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

use crate::SEA_LEVEL;
use crate::biomes::{
    ColumnSample, SPAWN_CRATER_LAKE_ISLETS, evaluate_column, evaluate_surface_height,
    palette_for_biome,
};
use crate::noise::{fbm_2d, hash_f32_2, hash_f32_3, lerp, simplex_2d};
use crate::structures::is_in_structure_clearing;

/// Guaranteed Hero Gnarled Ancient Oak & lush fern/bluebell clearing near Overworld spawn.
pub const SPAWN_ELDER_GROVE_POS: [i64; 2] = [-54, 46];
/// Companion Hero Pale-Bark Gnarled Elder Birch framing the sunlit fern clearing beside `SPAWN_ELDER_GROVE_POS`.
pub const SPAWN_ELDER_BIRCH_POS: [i64; 2] = [-64, 34];

/// Conservative maximum flora height above terrain surface for fast empty-sky chunk culling.
#[inline]
pub const fn max_flora_height_for_biome(biome: BiomeId) -> i64 {
    match biome {
        BiomeId::AncientRedwoodCanopy => 72,
        BiomeId::FrozenIceSpires => 54,
        BiomeId::LushMossyJungle => 46,
        BiomeId::BirchWhisperForest
        | BiomeId::GoldenAutumnWoodland
        | BiomeId::AncientAqueductValley => 44,
        BiomeId::MistyPineTaiga | BiomeId::AlpineSnowPeaks | BiomeId::ShatteredSkyPillars => 42,
        BiomeId::LavenderHighlandMeadows => 36,
        BiomeId::CherryBlossomSanctuary => 34,
        BiomeId::BioluminescentMushroomForest | BiomeId::BioluminescentAbyssGrotto => 32,
        BiomeId::EmeraldBambooValley | BiomeId::SunkenCypressSwamp => 30,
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
    stamp_guaranteed_scenic_trees(seed, chunk, base_x, base_y, base_z);
    stamp_groundcover(seed, chunk, base_x, base_y, base_z, columns);
}

/// Checks whether `(wx, wz)` falls inside the open fern-clearing halo around the guaranteed Hero
/// Gnarled Ancient Oak / Pale Elder Birch pair or immediate Overworld spawn vista.
#[inline]
fn is_in_hero_clearing(wx: i64, wz: i64) -> bool {
    let dx1 = wx - SPAWN_ELDER_GROVE_POS[0];
    let dz1 = wz - SPAWN_ELDER_GROVE_POS[1];
    if dx1 * dx1 + dz1 * dz1 <= 11 * 11 {
        return true;
    }
    let dx2 = wx - SPAWN_ELDER_BIRCH_POS[0];
    let dz2 = wz - SPAWN_ELDER_BIRCH_POS[1];
    if dx2 * dx2 + dz2 * dz2 <= 10 * 10 {
        return true;
    }
    // Keep immediate spawn standing glade (-34, 42) open for sunlit sightlines
    let sdx = wx + 34;
    let sdz = wz - 42;
    sdx * sdx + sdz * sdz <= 6 * 6
}

/// Stamps guaranteed iconic hero trees in the Spawn Valley:
/// 1. Monumental Gnarled Ancient Oak (`SPAWN_ELDER_GROVE_POS = [-54, 46]`)
/// 2. Companion Pale-Bark Gnarled Elder Birch (`SPAWN_ELDER_BIRCH_POS = [-64, 34]`)
/// 3. Picturesque wooded islet trees crowning the two Amphitheater Crater Lake islets!
fn stamp_guaranteed_scenic_trees(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
) {
    let chunk_max_x = base_x + CHUNK_SIZE as i64;
    let chunk_max_z = base_z + CHUNK_SIZE as i64;

    // 1. Hero Gnarled Ancient Oak (dark oak bark, 6 dramatic bare sweeping boughs, chartreuse-emerald cloud canopy)
    let [ox, oz] = SPAWN_ELDER_GROVE_POS;
    if ox + 20 >= base_x && ox - 20 < chunk_max_x && oz + 20 >= base_z && oz - 20 < chunk_max_z {
        let oy = evaluate_surface_height(seed, ox, oz);
        if oy > SEA_LEVEL + 1 {
            stamp_gnarled_elder_tree(
                seed ^ 0xE1DE_0001,
                chunk,
                base_x,
                base_y,
                base_z,
                ox,
                oy,
                oz,
                ox,
                oz,
                false,
                false,
            );
        }
    }

    // 2. Hero Pale-Bark Gnarled Elder Birch (white curved buttressed trunk & wide bare white boughs — Photo 4!)
    let [bx_p, bz_p] = SPAWN_ELDER_BIRCH_POS;
    if bx_p + 20 >= base_x
        && bx_p - 20 < chunk_max_x
        && bz_p + 20 >= base_z
        && bz_p - 20 < chunk_max_z
    {
        let by_p = evaluate_surface_height(seed, bx_p, bz_p);
        if by_p > SEA_LEVEL + 1 {
            stamp_gnarled_elder_tree(
                seed ^ 0xE1DE_0002,
                chunk,
                base_x,
                base_y,
                base_z,
                bx_p,
                by_p,
                bz_p,
                bx_p,
                bz_p,
                true,
                false,
            );
        }
    }

    // 3. Picturesque Wooded Islet Trees crowning the Amphitheater Crater Lake islets (Photo 2!)
    let [i1x, i1z] = SPAWN_CRATER_LAKE_ISLETS[0];
    let islet1_trees: [(i64, i64, bool); 3] = [
        (i1x - 2, i1z - 1, true),
        (i1x + 2, i1z + 1, false),
        (i1x, i1z - 2, true),
    ];
    for (idx, &(tx, tz, golden)) in islet1_trees.iter().enumerate() {
        if tx + 10 >= base_x && tx - 10 < chunk_max_x && tz + 10 >= base_z && tz - 10 < chunk_max_z
        {
            let ty = evaluate_surface_height(seed, tx, tz);
            if ty >= SEA_LEVEL + 2 {
                stamp_birch_tree(
                    seed ^ (0x151E_0001 + idx as u64 * 17),
                    chunk,
                    base_x,
                    base_y,
                    base_z,
                    tx,
                    ty,
                    tz,
                    tx + idx as i64,
                    tz,
                    golden,
                );
            }
        }
    }

    let [i2x, i2z] = SPAWN_CRATER_LAKE_ISLETS[1];
    if i2x + 10 >= base_x && i2x - 10 < chunk_max_x && i2z + 10 >= base_z && i2z - 10 < chunk_max_z
    {
        let ty = evaluate_surface_height(seed, i2x, i2z);
        if ty > SEA_LEVEL {
            stamp_birch_tree(
                seed ^ 0x151E_0099,
                chunk,
                base_x,
                base_y,
                base_z,
                i2x,
                ty,
                i2z,
                i2x,
                i2z,
                true,
            );
        }
    }
}

/// Standard jittered-grid flora pass (`CELL = 9`, `MARGIN = 12` -> branching limbs up to radius 11 never clip!).
fn stamp_standard_grid(seed: u64, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
    const CELL: i64 = 9;
    const MARGIN: i64 = 12;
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

            if is_in_structure_clearing(seed, tx, tz) || is_in_hero_clearing(tx, tz) {
                continue;
            }

            let col = evaluate_column(seed, tx, tz);
            let palette = palette_for_biome(col.biome);

            // Never spawn trees inside perched cliff-top pools or directly on white-sand Crater Lake beaches!
            if col.cliff_pool_level > col.height || col.lake_shore_factor > 0.38 {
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
            // Organic sunlit forest clearings in Birch/Autumn woodlands so fern & bluebell glades breathe!
            let in_sunlit_glade = matches!(
                col.biome,
                BiomeId::BirchWhisperForest | BiomeId::GoldenAutumnWoodland
            ) && simplex_2d(tx as f32 * 0.024, tz as f32 * 0.024, seed ^ 0xC1EA_2146) > 0.44;
            if in_sunlit_glade && r_spawn > 0.14 {
                continue;
            }

            match col.biome {
                BiomeId::BirchWhisperForest => {
                    if variant < 0.78 {
                        // Mix ~55% golden-chartreuse aspens & ~45% sunlit birch-green plumes (Photos 1 & 3!)
                        let gold = variant > 0.34;
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, gold);
                    } else if variant < 0.91 {
                        stamp_woodland_oak(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, variant);
                    } else {
                        stamp_mossy_boulder(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz);
                    }
                }
                BiomeId::GoldenAutumnWoodland => {
                    if variant < 0.64 {
                        // Soaring golden-plume cathedral aspens & birches (22–38m tall!)
                        stamp_birch_tree(seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, true);
                    } else if variant < 0.90 {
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

/// Giant / Monumental flora grid (`CELL = 20`, `MARGIN = 18` -> 64m redwoods, gnarled ancient oaks
/// & pale elder birches with 13-block sweeping boughs, giant tiered mushrooms & glacial spires
/// NEVER clip across chunk borders!).
fn stamp_giant_grid(seed: u64, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
    const CELL: i64 = 20;
    const MARGIN: i64 = 18;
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

            if is_in_structure_clearing(seed, tx, tz) || is_in_hero_clearing(tx, tz) {
                continue;
            }

            let col = evaluate_column(seed, tx, tz);
            let ty = col.height;
            if ty <= SEA_LEVEL + 1
                || ty > 188
                || col.cliff_pool_level > ty
                || col.river_factor > 0.35
                || col.lake_shore_factor > 0.25
            {
                continue;
            }

            match col.biome {
                BiomeId::BirchWhisperForest if r_spawn < 0.34 => {
                    let pale_birch = hash_f32_2(cx, cz, seed ^ 0xE1DE_B12C) > 0.54;
                    stamp_gnarled_elder_tree(
                        seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, pale_birch, false,
                    );
                }
                BiomeId::GoldenAutumnWoodland if r_spawn < 0.32 => {
                    let pale_birch = hash_f32_2(cx, cz, seed ^ 0xE1DE_A070) > 0.56;
                    stamp_gnarled_elder_tree(
                        seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, pale_birch, true,
                    );
                }
                BiomeId::LavenderHighlandMeadows if r_spawn < 0.26 => {
                    let pale_birch = hash_f32_2(cx, cz, seed ^ 0xE1DE_1A7E) > 0.48;
                    stamp_gnarled_elder_tree(
                        seed, chunk, base_x, base_y, base_z, tx, ty, tz, cx, cz, pale_birch, false,
                    );
                }
                BiomeId::AncientRedwoodCanopy if r_spawn < 0.84 => {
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

            // Smooth organic botanical patch clustering (lush fern carpets & bluebell drifts — Photos 1, 3, 4!)
            let patch = simplex_2d(wx as f32 * 0.075, wz as f32 * 0.075, seed ^ 0xF10E_0001) * 0.5 + 0.5;
            let fern_drift = fbm_2d(wx as f32 * 0.048, wz as f32 * 0.048, seed ^ 0xFE24_D21F, 2) * 0.5 + 0.5;
            let bluebell_drift =
                simplex_2d(wx as f32 * 0.115 + 31.0, wz as f32 * 0.115 - 19.0, seed ^ 0xB10E_BE11) * 0.5 + 0.5;
            let near_creek_bank = col.river_factor > 0.04 && col.height <= SEA_LEVEL + 5;

            let accent = match col.biome {
                BiomeId::BirchWhisperForest | BiomeId::AncientAqueductValley => {
                    // Photos 1, 3, 4: Knee-high lush fern & grass carpets dappled with cobalt bluebell clusters!
                    let elder_dx = wx - SPAWN_ELDER_GROVE_POS[0];
                    let elder_dz = wz - SPAWN_ELDER_GROVE_POS[1];
                    let in_elder_fern_meadow = elder_dx * elder_dx + elder_dz * elder_dz <= 22 * 22;

                    let density = if in_elder_fern_meadow {
                        0.66 + fern_drift * 0.18
                    } else if near_creek_bank {
                        0.58
                    } else {
                        0.34 + fern_drift * 0.28 + patch * 0.10
                    };
                    if roll < density {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0002);
                        if in_elder_fern_meadow {
                            if bluebell_drift > 0.62 && sub < 0.34 {
                                Some(VoxelId::WILDFLOWER_BLUE)
                            } else if sub < 0.62 {
                                Some(VoxelId::FERN)
                            } else {
                                Some(VoxelId::TALL_GRASS)
                            }
                        } else if near_creek_bank {
                            if sub < 0.22 {
                                Some(VoxelId::WILDFLOWER_GOLD)
                            } else if sub < 0.46 {
                                Some(VoxelId::WILDFLOWER_BLUE)
                            } else if sub < 0.72 {
                                Some(VoxelId::FERN)
                            } else {
                                Some(VoxelId::TALL_GRASS)
                            }
                        } else if bluebell_drift > 0.66 && sub < 0.44 {
                            Some(VoxelId::WILDFLOWER_BLUE)
                        } else if fern_drift > 0.48 && sub < 0.58 {
                            Some(VoxelId::FERN)
                        } else if patch > 0.72 && sub < 0.18 {
                            Some(VoxelId::WILDFLOWER_GOLD)
                        } else if sub < 0.32 {
                            Some(VoxelId::FERN)
                        } else {
                            Some(VoxelId::TALL_GRASS)
                        }
                    } else {
                        None
                    }
                }
                BiomeId::GoldenAutumnWoodland => {
                    let density = if near_creek_bank {
                        0.52
                    } else {
                        0.30 + fern_drift * 0.24 + patch * 0.10
                    };
                    if roll < density {
                        let sub = hash_f32_2(wx, wz, seed ^ 0xF10E_0003);
                        if bluebell_drift > 0.68 && sub < 0.38 {
                            Some(VoxelId::WILDFLOWER_BLUE)
                        } else if fern_drift > 0.50 && sub < 0.52 {
                            Some(VoxelId::FERN)
                        } else if sub < 0.22 {
                            Some(VoxelId::WILDFLOWER_GOLD)
                        } else if sub < 0.46 {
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
// 1. Tall Slender Cathedral Birch & Aspen (22–38m, dark OAK_LOG lower bark base,
//    slender 1×1 pale trunk, mid-trunk twig stubs & tall vertical sunlit golden-olive plume! — Photos 1 & 3)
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
    // Soaring 22–38 block tall cathedral birches & aspens creating a sunlit vertical forest colonnade!
    let trunk_h = 22 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0001) * 16.5) as i64;
    if ty + trunk_h + 6 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    // Weathered dark OAK_LOG lower bark base (2–5 blocks at the bottom — exact detail from Ref Photos 1 & 3!)
    let dark_base_h = 2 + (hash_f32_2(cx, cz, seed ^ 0x95E4_00D2) * 3.99) as i64;
    let lean_angle = hash_f32_2(cx, cz, seed ^ 0x95E4_0101) * std::f32::consts::TAU;
    let lean_mag = 0.25 + hash_f32_2(cx, cz, seed ^ 0x95E4_0201) * 1.15;
    let lx_dir = lean_angle.cos();
    let lz_dir = lean_angle.sin();

    // Subtle single root-toe anchor tucked into hillside soil
    let root_ox = lx_dir.round() as i64;
    let root_oz = lz_dir.round() as i64;
    set_solid_inside(chunk, bx, by, bz, tx, ty - 1, tz, VoxelId::OAK_LOG);
    if root_ox != 0 || root_oz != 0 {
        set_solid_inside(chunk, bx, by, bz, tx - root_ox, ty - 1, tz - root_oz, VoxelId::OAK_LOG);
        set_solid_inside(chunk, bx, by, bz, tx - root_ox, ty, tz - root_oz, VoxelId::OAK_LOG);
    }

    // Slender 1×1 trunk: weathered dark OAK_LOG for bottom 2–5 blocks, crisp white BIRCH_LOG soaring upward!
    let mut top_x = tx;
    let mut top_z = tz;
    for dy in 0..=trunk_h {
        let t = dy as f32 / trunk_h as f32;
        let curve = t * t * lean_mag;
        let wx = tx + (lx_dir * curve).round() as i64;
        let wz = tz + (lz_dir * curve).round() as i64;
        top_x = wx;
        top_z = wz;
        let log_mat = if dy <= dark_base_h {
            VoxelId::OAK_LOG
        } else {
            VoxelId::BIRCH_LOG
        };
        set_solid_inside(chunk, bx, by, bz, wx, ty + dy, wz, log_mat);
    }

    // Occasional subtle 1–2 block side twig stubs along the bare mid-trunk (exact silhouette from Photos 1 & 3!)
    let stub_count = 1 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0301) * 2.9) as usize;
    let base_az = hash_f32_2(cx, cz, seed ^ 0x95E4_0401) * std::f32::consts::TAU;
    for s in 0..stub_count {
        let frac = 0.28 + (s as f32 * 0.12) + hash_f32_3(cx, s as i64, cz, seed ^ 0x95E4_0311) * 0.08;
        let dy = (trunk_h as f32 * frac).round() as i64;
        if dy <= dark_base_h + 1 || dy >= trunk_h - 6 {
            continue;
        }
        let t = dy as f32 / trunk_h as f32;
        let sx = tx + (lx_dir * t * t * lean_mag).round() as i64;
        let sz = tz + (lz_dir * t * t * lean_mag).round() as i64;
        let az = base_az + s as f32 * 2.399_963;
        let dir_x = az.cos().round() as i64;
        let dir_z = az.sin().round() as i64;
        if dir_x != 0 || dir_z != 0 {
            set_solid_inside(chunk, bx, by, bz, sx + dir_x, ty + dy, sz + dir_z, VoxelId::BIRCH_LOG);
            if hash_f32_3(cx, s as i64 + 7, cz, seed ^ 0x95E4_0312) > 0.45 {
                set_solid_inside(
                    chunk,
                    bx,
                    by,
                    bz,
                    sx + dir_x * 2,
                    ty + dy + 1,
                    sz + dir_z * 2,
                    VoxelId::BIRCH_LOG,
                );
            }
        }
    }

    // Tall, slender vertical-column sunlit golden-olive-green plume canopy concentrated in upper 45–55%!
    let canopy_frac = 0.46 + hash_f32_2(cx, cz, seed ^ 0x95E4_0499) * 0.08; // upper 46–54%!
    let canopy_start = (trunk_h as f32 * canopy_frac).round() as i64;
    let canopy_span = (trunk_h - canopy_start).max(8) as f32;

    let mut dy = canopy_start;
    let mut tier = 0usize;
    while dy <= trunk_h + 1 {
        let p = ((dy - canopy_start) as f32 / canopy_span).clamp(0.0, 1.0);
        let t = (dy.min(trunk_h) as f32) / (trunk_h as f32);
        let cx_t = tx as f32 + lx_dir * t * t * lean_mag;
        let cz_t = tz as f32 + lz_dir * t * t * lean_mag;

        // Slender vertical plume envelope: fuller mid-lower column, tapering gracefully toward sunlit tip
        let envelope = if p < 0.25 {
            0.72 + p * 1.12
        } else {
            (1.0 - (p - 0.25) * 0.62).max(0.46)
        };
        let rad = (2.15 + hash_f32_3(cx, dy, cz, seed ^ 0x95E4_0501) * 1.15) * envelope;

        // Sunlit golden-olive-green leaf gradient: deeper olive lower core -> chartreuse/gold sunlit upper plume!
        let (primary_leaf, accent) = if golden {
            if p < 0.30 {
                (VoxelId::LEAVES_BIRCH, Some((VoxelId::LEAVES_OAK, 0.36)))
            } else if p < 0.65 {
                (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_BIRCH, 0.38)))
            } else {
                (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_BIRCH, 0.20)))
            }
        } else if p < 0.32 {
            (VoxelId::LEAVES_OAK, Some((VoxelId::LEAVES_BIRCH, 0.45)))
        } else if p < 0.72 {
            (VoxelId::LEAVES_BIRCH, Some((VoxelId::LEAVES_GOLD, 0.24)))
        } else {
            (VoxelId::LEAVES_BIRCH, Some((VoxelId::LEAVES_GOLD, 0.42)))
        };

        // 2 short inner upward branchlets + offset airy foliage plumes for dappled vertical column texture
        let lobes = if p > 0.78 { 1 } else { 2 };
        for lobe in 0..lobes {
            let az = base_az + tier as f32 * 2.399_963 + lobe as f32 * std::f32::consts::PI;
            let off = rad * (0.34 + hash_f32_3(cx, dy + lobe as i64 * 13, cz, seed ^ 0x95E4_0601) * 0.24);
            let px = cx_t + az.cos() * off;
            let pz = cz_t + az.sin() * off;
            let py = (ty + dy) as f32 + 0.5;

            if lobe == 0 && p < 0.80 && off > 0.85 {
                draw_branch_segment(
                    chunk,
                    bx,
                    by,
                    bz,
                    [cx_t, (ty + dy) as f32, cz_t],
                    [px, py + 0.7, pz],
                    0.44,
                    0.42,
                    VoxelId::BIRCH_LOG,
                );
            }

            draw_leaf_tuft(
                seed.wrapping_add(tier as u64 * 97 + lobe as u64 * 31),
                chunk,
                bx,
                by,
                bz,
                [px, py, pz],
                rad,
                2.05,
                rad,
                primary_leaf,
                accent,
                0.38,
            );
        }

        tier += 1;
        dy += 2;
    }

    // Feathered sunlit spire crown tip (`+2..+4` above trunk apex)
    let crown_leaf = if golden { VoxelId::LEAVES_GOLD } else { VoxelId::LEAVES_BIRCH };
    draw_leaf_tuft(
        seed ^ 0x95E4_0901,
        chunk,
        bx,
        by,
        bz,
        [top_x as f32, (ty + trunk_h + 2) as f32, top_z as f32],
        1.85,
        2.35,
        1.85,
        crown_leaf,
        Some((VoxelId::LEAVES_GOLD, 0.35)),
        0.34,
    );
}

// ---------------------------------------------------------------------------
// 1a. Monumental Gnarled Ancient Oak & Pale Elder Birch (Ref Photos 3 & 4!)
//     Root-buttressed 2×2–3×3 curving bole (6–11m) splitting into 4–7 dramatic crooked
//     sweeping bare boughs (outward 6–13m, upward 10–22m) beneath broad airy sunlit
//     chartreuse-emerald cloud canopies with sparse 1–3 block hanging leaf tendrils!
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_gnarled_elder_tree(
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
    pale_birch: bool,
    autumn_tinted: bool,
) {
    let fork_h = 6 + (hash_f32_2(cx, cz, seed ^ 0xE1DE_0010) * 5.2) as i64; // 6–11 blocks to main fork!
    let crown_reach_y = fork_h + 20;
    if ty + crown_reach_y < by || ty - 5 > by + CHUNK_SIZE as i64 {
        return;
    }

    let log_mat = if pale_birch {
        VoxelId::BIRCH_LOG
    } else {
        VoxelId::OAK_LOG
    };
    let root_mat = if pale_birch {
        // Pale Elder Birch grips moss/stone & weathered dark bark collars at its lowest roots (Photo 4 left!)
        VoxelId::BIRCH_LOG
    } else {
        VoxelId::OAK_LOG
    };

    // 1. Bold root-buttressed flare base (`2×2`–`3×3` thick gripping roots)
    let root_count = 5 + (hash_f32_2(cx, cz, seed ^ 0xE1DE_0020) * 2.0) as usize;
    draw_root_flares(
        seed ^ 0xE1DE_0021,
        chunk,
        bx,
        by,
        bz,
        tx,
        ty,
        tz,
        root_count,
        3.8,
        4.2,
        1.15,
        root_mat,
    );
    if pale_birch {
        // Subtle mossy/weathered stone & dark bark ground collar right around pale elder roots
        draw_root_flares(
            seed ^ 0xE1DE_0022,
            chunk,
            bx,
            by,
            bz,
            tx,
            ty - 1,
            tz,
            3,
            2.6,
            1.8,
            0.78,
            VoxelId::OAK_LOG,
        );
    }

    // 2. Slightly curving gnarled main trunk (`r = 1.65 -> 1.15`, rising `6–11` blocks to dramatic fork)
    let lean_a = hash_f32_2(cx, cz, seed ^ 0xE1DE_0030) * std::f32::consts::TAU;
    let curve_mag = 1.2 + hash_f32_2(cx, cz, seed ^ 0xE1DE_0031) * 1.4;
    let p_base = [tx as f32, ty as f32 - 2.0, tz as f32];
    let p_mid = [
        tx as f32 + lean_a.cos() * curve_mag * 0.52,
        ty as f32 + fork_h as f32 * 0.52,
        tz as f32 + lean_a.sin() * curve_mag * 0.52,
    ];
    let p_fork = [
        tx as f32 + lean_a.cos() * curve_mag,
        ty as f32 + fork_h as f32,
        tz as f32 + lean_a.sin() * curve_mag,
    ];
    draw_branch_segment(chunk, bx, by, bz, p_base, p_mid, 1.65, 1.32, log_mat);
    draw_branch_segment(chunk, bx, by, bz, p_mid, p_fork, 1.32, 1.12, log_mat);

    // Optional weathered lower broken stub sticking out of the gnarly bole (Photo 3!)
    let stub_a = lean_a + 1.85;
    let stub_start = [p_mid[0], p_mid[1] + 0.6, p_mid[2]];
    let stub_end = [
        stub_start[0] + stub_a.cos() * 2.8,
        stub_start[1] + 1.1,
        stub_start[2] + stub_a.sin() * 2.8,
    ];
    draw_branch_segment(chunk, bx, by, bz, stub_start, stub_end, 0.66, 0.44, log_mat);

    // Leaf palette: broad airy sunlit chartreuse-emerald cloud canopies with golden-sunlit upper rims!
    let (inner_leaf, outer_leaf, tip_accent) = if autumn_tinted {
        (
            VoxelId::LEAVES_OAK,
            VoxelId::LEAVES_GOLD,
            Some((VoxelId::LEAVES_BIRCH, 0.34)),
        )
    } else if pale_birch {
        (
            VoxelId::LEAVES_BIRCH,
            VoxelId::LEAVES_BIRCH,
            Some((VoxelId::LEAVES_GOLD, 0.24)),
        )
    } else {
        (
            VoxelId::LEAVES_OAK,
            VoxelId::LEAVES_BIRCH,
            Some((VoxelId::LEAVES_GOLD, 0.20)),
        )
    };

    // 3. 5–7 dramatic crooked sweeping BARE boughs reaching outward 6–13m and upward 10–22m!
    let bough_count = 5 + (hash_f32_2(cx, cz, seed ^ 0xE1DE_0040) * 2.8) as usize;
    let az0 = hash_f32_2(cx, cz, seed ^ 0xE1DE_0041) * std::f32::consts::TAU;

    for i in 0..bough_count {
        let az = az0
            + (i as f32 / bough_count as f32) * std::f32::consts::TAU
            + (hash_f32_3(cx, i as i64, cz, seed ^ 0xE1DE_0042) - 0.5) * 0.42;
        let reach = 6.5 + hash_f32_3(cx, i as i64, cz, seed ^ 0xE1DE_0043) * 6.2; // 6.5..12.7 blocks outward!
        let bough_rise = 5.5 + hash_f32_3(cx, i as i64, cz, seed ^ 0xE1DE_0044) * 6.0; // total y = fork_h + 5.5..11.5 (12..22m above ground!)
        let crook = if (i & 1) == 0 { 0.26 } else { -0.26 };

        // Start slightly staggered around the main fork collar so boughs fan organically
        let b_start = [
            p_fork[0] + az.cos() * 0.4,
            p_fork[1] - 0.6 + (i % 3) as f32 * 0.55,
            p_fork[2] + az.sin() * 0.4,
        ];
        // Knee sweeps wide outward first with only a gentle rise (iconic wide bare underside arch — Photo 4!)
        let az_knee = az + crook;
        let knee = [
            b_start[0] + az_knee.cos() * (reach * 0.46),
            b_start[1] + bough_rise * 0.26,
            b_start[2] + az_knee.sin() * (reach * 0.46),
        ];
        // Elbow bends crookedly upward and outward
        let az_elbow = az - crook * 0.45;
        let elbow = [
            b_start[0] + az_elbow.cos() * (reach * 0.78),
            b_start[1] + bough_rise * 0.70,
            b_start[2] + az_elbow.sin() * (reach * 0.78),
        ];
        // Outer crown tip reaches cleanly into the sunlit leaf cloud
        let tip = [
            b_start[0] + az.cos() * reach,
            b_start[1] + bough_rise,
            b_start[2] + az.sin() * reach,
        ];

        draw_branch_segment(chunk, bx, by, bz, b_start, knee, 0.92, 0.68, log_mat);
        draw_branch_segment(chunk, bx, by, bz, knee, elbow, 0.68, 0.54, log_mat);
        draw_branch_segment(chunk, bx, by, bz, elbow, tip, 0.54, 0.44, log_mat);

        // Two bare forked secondary sub-branches splitting upward from knee & elbow (visible wooden forks!)
        for side in [-1.0f32, 1.0f32] {
            let sub_origin = if side < 0.0 { knee } else { elbow };
            let sub_az = az + side * (0.58 + hash_f32_3(cx, i as i64 * 5 + (side as i64), cz, seed ^ 0xE1DE_0050) * 0.28);
            let sub_reach = 3.0 + hash_f32_3(cx, i as i64 * 7 + (side as i64), cz, seed ^ 0xE1DE_0051) * 2.4;
            let sub_tip = [
                sub_origin[0] + sub_az.cos() * sub_reach,
                sub_origin[1] + 2.8 + hash_f32_3(cx, i as i64 * 11, cz, seed ^ 0xE1DE_0052) * 1.8,
                sub_origin[2] + sub_az.sin() * sub_reach,
            ];
            draw_branch_segment(chunk, bx, by, bz, sub_origin, sub_tip, 0.50, 0.42, log_mat);

            // Airy foliage cloud crowning the secondary sub-branch tip
            draw_leaf_tuft(
                seed.wrapping_add(i as u64 * 149 + if side > 0.0 { 41 } else { 13 }),
                chunk,
                bx,
                by,
                bz,
                [sub_tip[0], sub_tip[1] + 1.0, sub_tip[2]],
                3.6,
                1.85,
                3.6,
                outer_leaf,
                tip_accent,
                0.38,
            );
        }

        // Broad airy sunlit cloud pad over the primary bough tip
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 211),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 1.1, tip[2]],
            4.5,
            2.15,
            4.5,
            outer_leaf,
            tip_accent,
            0.35,
        );
        // Subtle inner shadow layer right under outer cloud for rich botanical depth
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 257),
            chunk,
            bx,
            by,
            bz,
            [elbow[0], elbow[1] + 1.4, elbow[2]],
            3.3,
            1.6,
            3.3,
            inner_leaf,
            Some((outer_leaf, 0.45)),
            0.40,
        );

        // Sparse delicate hanging leaf/moss tendrils (1–3 blocks dangling below outer branches — exact Photo 4 detail!)
        for tendril in 0..3i64 {
            let t_ang = az + (tendril as f32 - 1.0) * 0.72;
            let t_rad = 1.6 + hash_f32_3(cx, i as i64 * 17 + tendril, cz, seed ^ 0xE1DE_0080) * 2.2;
            let vx = (tip[0] + t_ang.cos() * t_rad).round() as i64;
            let vz = (tip[2] + t_ang.sin() * t_rad).round() as i64;
            let start_y = tip[1].round() as i64;
            let len = 1 + (hash_f32_3(vx, i as i64, vz, seed ^ 0xE1DE_0081) * 2.95) as i64; // 1..=3 blocks
            let wisp_mat = if tendril == 1 { inner_leaf } else { outer_leaf };
            for step in 1..=len {
                set_leaf_inside(chunk, bx, by, bz, vx, start_y - step, vz, wisp_mat);
            }
        }
    }

    // 4. Central soaring crown leader rising above the main fork into the upper cathedral cloud dome
    let apex = [
        p_fork[0] - lean_a.cos() * 0.8,
        p_fork[1] + 8.5 + hash_f32_2(cx, cz, seed ^ 0xE1DE_0090) * 3.5,
        p_fork[2] - lean_a.sin() * 0.8,
    ];
    draw_branch_segment(chunk, bx, by, bz, p_fork, apex, 0.76, 0.46, log_mat);
    draw_leaf_tuft(
        seed ^ 0xE1DE_0091,
        chunk,
        bx,
        by,
        bz,
        [apex[0], apex[1] + 1.5, apex[2]],
        5.2,
        2.5,
        5.2,
        outer_leaf,
        tip_accent,
        0.32,
    );
    draw_leaf_tuft(
        seed ^ 0xE1DE_0092,
        chunk,
        bx,
        by,
        bz,
        [apex[0], apex[1] + 3.2, apex[2]],
        3.8,
        1.8,
        3.8,
        VoxelId::LEAVES_BIRCH,
        Some((VoxelId::LEAVES_GOLD, 0.34)),
        0.36,
    );
}

// ---------------------------------------------------------------------------
// 1b. Gnarled Woodland Oak (`OAK_LOG` + wide bare forks + airy dappled chartreuse-green crown)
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
    let trunk_h = 15 + (hash_f32_2(cx, cz, seed ^ 0x0A1C_0001) * 9.0) as i64;
    if ty + trunk_h + 8 < by || ty - 4 > by + CHUNK_SIZE as i64 {
        return;
    }

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 4, 2.8, 2.6, 0.90, VoxelId::OAK_LOG);

    let lean_a = variant * std::f32::consts::TAU;
    let mid = [
        tx as f32 + lean_a.cos() * 1.4,
        ty as f32 + trunk_h as f32 * 0.48,
        tz as f32 + lean_a.sin() * 1.4,
    ];
    let fork = [
        tx as f32 + lean_a.cos() * 2.1,
        ty as f32 + trunk_h as f32 * 0.72,
        tz as f32 + lean_a.sin() * 2.1,
    ];
    draw_branch_segment(chunk, bx, by, bz, [tx as f32, ty as f32 - 1.0, tz as f32], mid, 1.22, 0.86, VoxelId::OAK_LOG);
    draw_branch_segment(chunk, bx, by, bz, mid, fork, 0.86, 0.68, VoxelId::OAK_LOG);

    let leaf_primary = if variant > 0.82 { VoxelId::LEAVES_BIRCH } else { VoxelId::LEAVES_OAK };
    let accent = Some((VoxelId::LEAVES_GOLD, 0.14));

    let limbs = 6usize;
    let az0 = hash_f32_2(cx, cz, seed ^ 0x0A1C_0101) * std::f32::consts::TAU;
    for i in 0..limbs {
        let az = az0 + i as f32 * 2.399_963;
        let frac = 0.56 + (i as f32 / limbs as f32) * 0.24;
        let start = [
            lerp(tx as f32, fork[0], frac),
            ty as f32 + trunk_h as f32 * frac,
            lerp(tz as f32, fork[2], frac),
        ];
        let reach = 5.4 + hash_f32_3(cx, i as i64, cz, seed ^ 0x0A1C_0201) * 3.4;
        let rise = 3.2 + hash_f32_3(cx, i as i64, cz, seed ^ 0x0A1C_0301) * 2.8;
        let elbow = [
            start[0] + az.cos() * reach * 0.52,
            start[1] + rise * 0.45,
            start[2] + az.sin() * reach * 0.52,
        ];
        let tip = [start[0] + az.cos() * reach, start[1] + rise, start[2] + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, start, elbow, 0.68, 0.52, VoxelId::OAK_LOG);
        draw_branch_segment(chunk, bx, by, bz, elbow, tip, 0.52, 0.44, VoxelId::OAK_LOG);

        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 131),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.9, tip[2]],
            3.9,
            2.0,
            3.9,
            leaf_primary,
            accent,
            0.34,
        );
        // Subtle 1–2 block hanging leaf wisp on outer oak bough
        let vx = tip[0].round() as i64;
        let vz = tip[2].round() as i64;
        if hash_f32_2(vx, vz, seed ^ 0x0A1C_0777) > 0.45 {
            set_leaf_inside(chunk, bx, by, bz, vx, tip[1].round() as i64 - 1, vz, leaf_primary);
            set_leaf_inside(chunk, bx, by, bz, vx, tip[1].round() as i64 - 2, vz, leaf_primary);
        }
    }

    draw_leaf_tuft(
        seed ^ 0x0A1C_0901,
        chunk,
        bx,
        by,
        bz,
        [fork[0], fork[1] + 4.0, fork[2]],
        4.4,
        2.4,
        4.4,
        VoxelId::LEAVES_BIRCH,
        Some((VoxelId::LEAVES_GOLD, 0.22)),
        0.30,
    );
}

// ---------------------------------------------------------------------------
// 2. Tall Organic Autumn Woodland Oak (warm ochre-gold, muted rust & olive — airy tall crown!)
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
    let trunk_h = 18 + (hash_f32_2(cx, cz, seed ^ 0x95E4_0002) * 9.0) as i64;
    if ty + trunk_h + 8 < by || ty - 4 > by + CHUNK_SIZE as i64 {
        return;
    }

    let (primary_leaf, accent) = if variant < 0.72 {
        (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_BIRCH, 0.26)))
    } else if variant < 0.84 {
        (VoxelId::LEAVES_GOLD, Some((VoxelId::LEAVES_CRIMSON, 0.28)))
    } else {
        (VoxelId::LEAVES_OAK, Some((VoxelId::LEAVES_GOLD, 0.42)))
    };

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 4, 2.6, 2.5, 0.86, VoxelId::OAK_LOG);

    let lean_a = hash_f32_2(cx, cz, seed ^ 0xA070_0102) * std::f32::consts::TAU;
    let top = [
        tx as f32 + lean_a.cos() * 1.9,
        ty as f32 + trunk_h as f32,
        tz as f32 + lean_a.sin() * 1.9,
    ];
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        top,
        1.10,
        0.56,
        VoxelId::OAK_LOG,
    );

    let limb_count = 6usize;
    let base_az = hash_f32_2(cx, cz, seed ^ 0xA070_0202) * std::f32::consts::TAU;
    for i in 0..limb_count {
        let frac = 0.54 + (i as f32 / limb_count as f32) * 0.38;
        let sx = lerp(tx as f32, top[0], frac);
        let sy = ty as f32 + trunk_h as f32 * frac;
        let sz = lerp(tz as f32, top[2], frac);

        let az = base_az + i as f32 * 2.399_963;
        let reach = 4.6 + hash_f32_3(cx, i as i64, cz, seed ^ 0xA070_0302) * 3.0;
        let rise = 2.4 + hash_f32_3(cx, i as i64, cz, seed ^ 0xA070_0402) * 2.5;
        let tip = [sx + az.cos() * reach, sy + rise, sz + az.sin() * reach];

        draw_branch_segment(chunk, bx, by, bz, [sx, sy, sz], tip, 0.58, 0.44, VoxelId::OAK_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 157),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.8, tip[2]],
            3.7,
            2.0,
            3.7,
            primary_leaf,
            accent,
            0.35,
        );
    }

    draw_leaf_tuft(
        seed ^ 0xA070_0902,
        chunk,
        bx,
        by,
        bz,
        [top[0], top[1] + 2.4, top[2]],
        4.1,
        2.5,
        4.1,
        primary_leaf,
        accent,
        0.32,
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
    let raw_h = 44 + (hash_f32_2(cx, cz, seed ^ 0x3ED0_0003) * 22.0) as i64;
    let trunk_h = raw_h.min(308 - ty).max(30);
    if ty + trunk_h + 7 < by || ty - 6 > by + CHUNK_SIZE as i64 {
        return;
    }

    // Massive flared gripping buttress roots
    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 6, 4.8, 6.4, 1.40, VoxelId::REDWOOD_LOG);

    // Monumental gently tapering trunk (r=2.15 base -> r=0.52 apex)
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

    // High airy tiered branch arms starting at 42% height so monumental redwood trunks soar cleanly!
    let foliage_start = (trunk_h as f32 * 0.42) as i64;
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
    let trunk_h = 20 + (hash_f32_2(cx, cz, seed ^ 0x910E_0004) * 15.0) as i64;
    if ty + trunk_h + 6 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 3, 2.0, 1.8, 0.70, VoxelId::PINE_LOG);
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        [tx as f32, (ty + trunk_h) as f32, tz as f32],
        0.82,
        0.44,
        VoxelId::PINE_LOG,
    );

    // Tall bare textured lower trunk (34%) opening airy sightlines through the misty pine forest!
    let start_dy = (trunk_h as f32 * 0.34).round().max(7.0) as i64;
    let base_az = hash_f32_2(cx, cz, seed ^ 0x910E_0104) * std::f32::consts::TAU;
    let accent = if snowy {
        Some((VoxelId::SNOW, 0.34))
    } else {
        Some((VoxelId::LEAVES_REDWOOD, 0.18))
    };

    let mut dy = start_dy;
    let mut whorl = 0usize;
    while dy < trunk_h {
        let progress = ((dy - start_dy) as f32 / (trunk_h - start_dy).max(1) as f32).clamp(0.0, 1.0);
        let arms = if progress > 0.74 { 3 } else { 4 };
        let base_reach = (1.0 - progress * 0.78) * 5.8 + 1.3;

        for a_i in 0..arms {
            let az = base_az
                + whorl as f32 * 1.25
                + (a_i as f32 / arms as f32) * std::f32::consts::TAU
                + (hash_f32_3(cx, dy + a_i as i64, cz, seed ^ 0x910E_0204) - 0.5) * 0.4;
            let reach = base_reach * (0.76 + hash_f32_3(cx, dy * 5 + a_i as i64, cz, seed ^ 0x910E_0304) * 0.42);
            let droop = -0.75 - (1.0 - progress) * 0.85;
            let start = [tx as f32, (ty + dy) as f32, tz as f32];
            let mid = [
                start[0] + az.cos() * reach * 0.58,
                start[1] + droop * 0.8,
                start[2] + az.sin() * reach * 0.58,
            ];
            // Outer pine bough tips sweep subtly upward like real alpine conifers!
            let tip = [
                start[0] + az.cos() * reach,
                start[1] + droop * 0.45 + 0.35,
                start[2] + az.sin() * reach,
            ];

            if reach > 2.2 {
                draw_branch_segment(chunk, bx, by, bz, start, mid, 0.48, 0.42, VoxelId::PINE_LOG);
                draw_branch_segment(chunk, bx, by, bz, mid, tip, 0.42, 0.40, VoxelId::PINE_LOG);
            }
            let pad = (1.8 + (1.0 - progress) * 1.45).max(1.4);
            draw_leaf_tuft(
                seed.wrapping_add(dy as u64 * 41 + a_i as u64 * 19),
                chunk,
                bx,
                by,
                bz,
                [tip[0], tip[1] + 0.5, tip[2]],
                pad,
                1.35,
                pad,
                VoxelId::LEAVES_PINE,
                accent,
                0.34,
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
        [tx as f32, (ty + trunk_h + 2) as f32, tz as f32],
        1.7,
        2.9,
        1.7,
        VoxelId::LEAVES_PINE,
        accent,
        0.26,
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
    let trunk_h = 12 + (hash_f32_2(cx, cz, seed ^ 0xC4E2_0005) * 8.0) as i64;
    if ty + trunk_h + 9 < by || ty - 3 > by + CHUNK_SIZE as i64 {
        return;
    }

    let lean_a = hash_f32_2(cx, cz, seed ^ 0xC4E2_0105) * std::f32::consts::TAU;
    let mid = [
        tx as f32 + lean_a.cos() * 1.5,
        ty as f32 + trunk_h as f32 * 0.50,
        tz as f32 + lean_a.sin() * 1.5,
    ];
    let fork = [
        tx as f32 + lean_a.cos() * 3.0,
        ty as f32 + trunk_h as f32 * 0.84,
        tz as f32 + lean_a.sin() * 3.0,
    ];
    draw_root_flares(seed, chunk, bx, by, bz, tx, ty, tz, 4, 2.4, 2.2, 0.80, VoxelId::CHERRY_LOG);
    draw_branch_segment(
        chunk,
        bx,
        by,
        bz,
        [tx as f32, ty as f32 - 1.0, tz as f32],
        mid,
        0.96,
        0.72,
        VoxelId::CHERRY_LOG,
    );
    draw_branch_segment(chunk, bx, by, bz, mid, fork, 0.72, 0.56, VoxelId::CHERRY_LOG);

    for i in 0..6usize {
        let az = lean_a + i as f32 * 2.399_963;
        let reach = 4.8 + hash_f32_3(cx, i as i64, cz, seed ^ 0xC4E2_0205) * 3.2;
        let rise = 2.4 + hash_f32_3(cx, i as i64, cz, seed ^ 0xC4E2_0305) * 2.6;
        let elbow = [
            fork[0] + az.cos() * reach * 0.56,
            fork[1] + rise * 0.45,
            fork[2] + az.sin() * reach * 0.56,
        ];
        let tip = [fork[0] + az.cos() * reach, fork[1] + rise, fork[2] + az.sin() * reach];
        draw_branch_segment(chunk, bx, by, bz, fork, elbow, 0.56, 0.46, VoxelId::CHERRY_LOG);
        draw_branch_segment(chunk, bx, by, bz, elbow, tip, 0.46, 0.42, VoxelId::CHERRY_LOG);
        draw_leaf_tuft(
            seed.wrapping_add(i as u64 * 89),
            chunk,
            bx,
            by,
            bz,
            [tip[0], tip[1] + 0.8, tip[2]],
            3.9,
            1.75,
            3.9,
            VoxelId::LEAVES_CHERRY,
            None,
            0.34,
        );
        // Delicate 1–2 block hanging cherry blossom wisps beneath arching bough tips
        let vx = tip[0].round() as i64;
        let vz = tip[2].round() as i64;
        if hash_f32_2(vx, vz, seed ^ 0xC4E2_0777) > 0.42 {
            set_leaf_inside(chunk, bx, by, bz, vx, tip[1].round() as i64 - 1, vz, VoxelId::LEAVES_CHERRY);
            set_leaf_inside(chunk, bx, by, bz, vx, tip[1].round() as i64 - 2, vz, VoxelId::LEAVES_CHERRY);
        }
    }

    draw_leaf_tuft(
        seed ^ 0xC4E2_0905,
        chunk,
        bx,
        by,
        bz,
        [fork[0], fork[1] + 3.6, fork[2]],
        3.9,
        1.9,
        3.9,
        VoxelId::LEAVES_CHERRY,
        None,
        0.30,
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
