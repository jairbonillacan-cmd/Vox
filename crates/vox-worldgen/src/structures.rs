//! 5 monumental procedural structures with deterministic regional placement,
//! deep terrain foundation blending, and natural weathering:
//! 1. Monolith Spire ("The Lift" — prominent near spawn + regional in Birch / Aqueduct valleys)
//! 2. Multi-Arch Coastal Aqueduct (`AncientAqueductValley` & `CoastalSeaArches`)
//! 3. Overgrown Mossy Ruins (forests & jungles)
//! 4. Desert Sandstone Obelisk (`GoldenSandDunes` & `StratifiedRedCanyon`)
//! 5. Alpine Watchtower (`AlpineSnowPeaks`, `MistyPineTaiga`, `FrozenIceSpires`)

use vox_core::BiomeId;
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

use crate::SEA_LEVEL;
use crate::biomes::{evaluate_surface_height, sample_biome};
use crate::noise::{hash_f32_2, hash_f32_3};

/// Fixed spawn-area Monolith Spire coordinates (iconic Hito 1 vista!).
pub const SPAWN_MONOLITH_POS: [i64; 2] = [56, -44];

const MONOLITH_CELL: i64 = 384;
const AQUEDUCT_CELL: i64 = 288;
const RUINS_CELL: i64 = 224;
const OBELISK_CELL: i64 = 256;
const WATCHTOWER_CELL: i64 = 256;

#[inline]
#[allow(clippy::too_many_arguments)]
fn set_inside(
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

/// Deterministic center inside a regional grid cell `(rx, rz)`.
#[inline]
fn region_anchor(seed: u64, rx: i64, rz: i64, cell: i64, pad: i64, salt: u64) -> (i64, i64) {
    let span = (cell - pad * 2).max(1) as f32;
    let jx = (hash_f32_2(rx, rz, seed ^ salt) * span) as i64 + pad;
    let jz = (hash_f32_2(rx, rz, seed ^ salt.rotate_left(17)) * span) as i64 + pad;
    (rx * cell + jx, rz * cell + jz)
}

/// Fast O(1) check whether `(wx, wz)` lies inside any structure clearing so trees don't clip through walls.
pub fn is_in_structure_clearing(seed: u64, wx: i64, wz: i64) -> bool {
    // 1. Spawn monolith clearing
    if (wx - SPAWN_MONOLITH_POS[0]).abs() < 13 && (wz - SPAWN_MONOLITH_POS[1]).abs() < 13 {
        return true;
    }

    // 2. Regional monoliths
    let (mrx, mrz) = (wx.div_euclid(MONOLITH_CELL), wz.div_euclid(MONOLITH_CELL));
    let (mx, mz) = region_anchor(seed, mrx, mrz, MONOLITH_CELL, 48, 0x1010_AAA1);
    if (wx - mx).abs() < 12 && (wz - mz).abs() < 12 {
        return true;
    }

    // 3. Regional ruins
    let (rrx, rrz) = (wx.div_euclid(RUINS_CELL), wz.div_euclid(RUINS_CELL));
    let (rx, rz) = region_anchor(seed, rrx, rrz, RUINS_CELL, 36, 0x3030_CCC3);
    if (wx - rx).abs() < 13 && (wz - rz).abs() < 13 {
        return true;
    }

    // 4. Regional obelisk
    let (orx, orz) = (wx.div_euclid(OBELISK_CELL), wz.div_euclid(OBELISK_CELL));
    let (ox, oz) = region_anchor(seed, orx, orz, OBELISK_CELL, 36, 0x4040_DDD4);
    if (wx - ox).abs() < 12 && (wz - oz).abs() < 12 {
        return true;
    }

    // 5. Regional watchtower
    let (wrx, wrz) = (wx.div_euclid(WATCHTOWER_CELL), wz.div_euclid(WATCHTOWER_CELL));
    let (tx, tz) = region_anchor(seed, wrx, wrz, WATCHTOWER_CELL, 36, 0x5050_EEE5);
    (wx - tx).abs() < 10 && (wz - tz).abs() < 10
}

/// Stamps all 5 monumental procedural structure types overlapping `chunk`.
pub fn stamp_structures_in_chunk(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
) {
    // 1a. Iconic spawn-area Monolith Spire ("The Lift")
    stamp_monolith_spire(
        seed,
        chunk,
        base_x,
        base_y,
        base_z,
        SPAWN_MONOLITH_POS[0],
        SPAWN_MONOLITH_POS[1],
    );

    // 1b. Regional Monolith Spires in BirchWhisperForest & AncientAqueductValley
    stamp_regional(seed, base_x, base_z, MONOLITH_CELL, 14, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, MONOLITH_CELL, 48, 0x1010_AAA1);
        if (cx - SPAWN_MONOLITH_POS[0]).abs() < 96 && (cz - SPAWN_MONOLITH_POS[1]).abs() < 96 {
            return;
        }
        if hash_f32_2(rx, rz, seed ^ 0x1010_F001) > 0.45 {
            return;
        }
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::BirchWhisperForest | BiomeId::AncientAqueductValley
        ) {
            stamp_monolith_spire(seed, chunk, base_x, base_y, base_z, cx, cz);
        }
    });

    // 2. Multi-Arch Coastal & Valley Aqueducts
    stamp_regional(seed, base_x, base_z, AQUEDUCT_CELL, 52, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, AQUEDUCT_CELL, 64, 0x2020_BBB2);
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::AncientAqueductValley | BiomeId::CoastalSeaArches
        ) {
            let along_x = (rx ^ rz) & 1 == 0;
            stamp_multi_arch_aqueduct(seed, chunk, base_x, base_y, base_z, cx, cz, along_x);
        }
    });

    // 3. Overgrown Mossy Ruins
    stamp_regional(seed, base_x, base_z, RUINS_CELL, 16, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, RUINS_CELL, 36, 0x3030_CCC3);
        if hash_f32_2(rx, rz, seed ^ 0x3030_F003) > 0.58 {
            return;
        }
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::LushMossyJungle
                | BiomeId::AncientRedwoodCanopy
                | BiomeId::BirchWhisperForest
                | BiomeId::GoldenAutumnWoodland
                | BiomeId::EmeraldBambooValley
        ) {
            stamp_mossy_ruins(seed, chunk, base_x, base_y, base_z, cx, cz);
        }
    });

    // 4. Desert Sandstone Obelisk
    stamp_regional(seed, base_x, base_z, OBELISK_CELL, 14, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, OBELISK_CELL, 36, 0x4040_DDD4);
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::GoldenSandDunes | BiomeId::StratifiedRedCanyon
        ) {
            stamp_desert_obelisk(seed, chunk, base_x, base_y, base_z, cx, cz);
        }
    });

    // 5. Alpine Watchtower
    stamp_regional(seed, base_x, base_z, WATCHTOWER_CELL, 12, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, WATCHTOWER_CELL, 36, 0x5050_EEE5);
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::AlpineSnowPeaks | BiomeId::MistyPineTaiga | BiomeId::FrozenIceSpires
        ) {
            stamp_alpine_watchtower(seed, chunk, base_x, base_y, base_z, cx, cz);
        }
    });
}

#[inline]
fn stamp_regional(
    _seed: u64,
    base_x: i64,
    base_z: i64,
    cell: i64,
    margin: i64,
    mut f: impl FnMut(i64, i64),
) {
    let min_rx = (base_x - margin).div_euclid(cell);
    let max_rx = (base_x + CHUNK_SIZE as i64 + margin).div_euclid(cell);
    let min_rz = (base_z - margin).div_euclid(cell);
    let max_rz = (base_z + CHUNK_SIZE as i64 + margin).div_euclid(cell);
    for rz in min_rz..=max_rz {
        for rx in min_rx..=max_rx {
            f(rx, rz);
        }
    }
}

// ---------------------------------------------------------------------------
// Structure 1: Monolith Spire ("The Lift")
// ---------------------------------------------------------------------------
fn stamp_monolith_spire(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    let half_w = 8i64;
    if base_x + CHUNK_SIZE as i64 <= cx - half_w
        || base_x > cx + half_w
        || base_z + CHUNK_SIZE as i64 <= cz - half_w
        || base_z > cz + half_w
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz).max(SEA_LEVEL + 4);
    let top = (ground + 46).min(123);
    if base_y > top || base_y + CHUNK_SIZE as i64 <= ground - 10 {
        return;
    }

    for wy in (ground - 10)..=top {
        if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
            continue;
        }
        let rel_y = wy - ground;
        let progress = (rel_y.max(0) as f32 / 46.0).clamp(0.0, 1.0);
        let r = (7.0 - progress * 2.5).round() as i64;

        for dz in -r..=r {
            for dx in -r..=r {
                // Solid buried foundation below ground level
                if rel_y < 0 {
                    if dx.abs() <= r && dz.abs() <= r {
                        let mat = if (dx.abs() == r || dz.abs() == r) && (wy & 1 == 0) {
                            VoxelId::MOSS_STONE
                        } else {
                            VoxelId::DARK_RUIN_BRICK
                        };
                        set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
                    }
                    continue;
                }

                let edge_x = dx.abs() == r;
                let edge_z = dz.abs() == r;
                let is_pillar = dx.abs() >= r - 1 && dz.abs() >= r - 1;
                let floor_mod = rel_y % 12;
                let is_floor = floor_mod == 0 && dx.abs() < r && dz.abs() < r;

                // Vaulted monumental arches open on all 4 facades each story
                let arch_open = !is_pillar
                    && (3..=9).contains(&floor_mod)
                    && (dx.abs() <= 2 || dz.abs() <= 2);

                let solid_wall = (edge_x || edge_z) && !arch_open;
                if !solid_wall && !is_floor && !is_pillar {
                    continue;
                }

                // Natural upper-crown weathering & erosion
                let wear = hash_f32_3(cx + dx, wy, cz + dz, seed ^ 0xD00D_0001);
                if progress > 0.72 && wear > (1.16 - progress * 0.68) {
                    continue;
                }

                let mat = if wy <= ground + 5 && wear > 0.44 {
                    VoxelId::MOSS_STONE
                } else if is_pillar && floor_mod % 4 == 0 {
                    VoxelId::ANCIENT_PILLAR
                } else if is_pillar {
                    VoxelId::SLATE
                } else if is_floor && dx == 0 && dz == 0 {
                    if (rel_y / 12) % 2 == 0 {
                        VoxelId::LANTERN_WARM
                    } else {
                        VoxelId::GLOW_MUSHROOM_CYAN
                    }
                } else if wear < 0.18 {
                    VoxelId::DARK_RUIN_BRICK
                } else {
                    VoxelId::RUIN_BRICK
                };

                set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Structure 2: Multi-Arch Coastal / Valley Aqueduct
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_multi_arch_aqueduct(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
    along_x: bool,
) {
    let half_len = 42i64; // 85 blocks long (7 sweeping stone arches!)
    let half_w = 3i64;

    let (min_x, max_x, min_z, max_z) = if along_x {
        (cx - half_len, cx + half_len, cz - half_w, cz + half_w)
    } else {
        (cx - half_w, cx + half_w, cz - half_len, cz + half_len)
    };

    if base_x + CHUNK_SIZE as i64 <= min_x
        || base_x > max_x
        || base_z + CHUNK_SIZE as i64 <= min_z
        || base_z > max_z
    {
        return;
    }

    let center_h = evaluate_surface_height(seed, cx, cz);
    let deck_y = (center_h.max(SEA_LEVEL) + 18).min(94);
    if base_y > deck_y + 4 || base_y + CHUNK_SIZE as i64 <= SEA_LEVEL - 14 {
        return;
    }

    const BAY: i64 = 12; // 12-block arch spacing
    const ARCH_R: f32 = 4.2;

    for s in -half_len..=half_len {
        let local_bay = (s + half_len) % BAY;
        let is_pier = local_bay <= 1 || local_bay >= BAY - 1;
        let arch_dx = (local_bay as f32) - (BAY as f32 * 0.5);

        // Natural weathered collapse near one random outer section
        let span_wear = hash_f32_2(cx + s / 4, cz, seed ^ 0xA00E_0002);
        let ruined_gap = s.abs() > half_len - 7 && span_wear > 0.62;
        if ruined_gap {
            continue;
        }

        for w in -half_w..=half_w {
            let (wx, wz) = if along_x {
                (cx + s, cz + w)
            } else {
                (cx + w, cz + s)
            };

            if wx < base_x
                || wx >= base_x + CHUNK_SIZE as i64
                || wz < base_z
                || wz >= base_z + CHUNK_SIZE as i64
            {
                continue;
            }

            let col_ground = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_ground - 4).max(4);
            let is_outer = w.abs() == half_w;
            let is_channel_wall = w.abs() == 2;
            let is_water_lane = w.abs() <= 1;

            // Piers extend seamlessly all the way down into valley floor or seabed!
            if is_pier && w.abs() <= 2 {
                let start_y = min_y.max(base_y);
                let end_y = (deck_y - 1).min(base_y + CHUNK_SIZE as i64 - 1);
                for wy in start_y..=end_y {
                    let wear = hash_f32_3(wx, wy, wz, seed ^ 0xA00E_0102);
                    let mat = if wy <= SEA_LEVEL + 3 && wear > 0.35 {
                        VoxelId::MOSS_STONE
                    } else if w.abs() == 2 && (wy % 5 == 0) {
                        VoxelId::ANCIENT_PILLAR
                    } else if wear < 0.20 {
                        VoxelId::DARK_RUIN_BRICK
                    } else {
                        VoxelId::RUIN_BRICK
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
            } else if !is_pier && w.abs() <= 2 {
                // Semicircular vaulted arch spandrel right under the aqueduct deck
                let arch_center_y = deck_y - 6;
                let start_y = (arch_center_y).max(base_y);
                let end_y = (deck_y - 1).min(base_y + CHUNK_SIZE as i64 - 1);
                for wy in start_y..=end_y {
                    let dy = (wy - arch_center_y) as f32;
                    let dist = (arch_dx * arch_dx + dy * dy).sqrt();
                    if dist >= ARCH_R {
                        let mat = if dist < ARCH_R + 1.1 {
                            VoxelId::ANCIENT_PILLAR
                        } else {
                            VoxelId::RUIN_BRICK
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                    }
                }
            }

            // Aqueduct upper deck, parapets, flowing water trough, and pier lanterns
            if !is_outer {
                set_inside(chunk, base_x, base_y, base_z, wx, deck_y, wz, VoxelId::RUIN_BRICK);
                if is_channel_wall {
                    let p_wear = hash_f32_3(wx, deck_y + 1, wz, seed ^ 0xA00E_0202);
                    if p_wear > 0.14 {
                        set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 1, wz, VoxelId::RUIN_BRICK);
                    }
                    if p_wear > 0.38 {
                        let top_mat = if p_wear > 0.80 {
                            VoxelId::MOSS_STONE
                        } else {
                            VoxelId::ANCIENT_PILLAR
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 2, wz, top_mat);
                    }
                    if is_pier && local_bay == 0 && (s / BAY) % 2 == 0 {
                        set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 3, wz, VoxelId::LANTERN_WARM);
                    }
                } else if is_water_lane {
                    set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 1, wz, VoxelId::WATER);
                }
            } else if is_pier && local_bay == 0 {
                // Decorative cornice buttress on pier outer edges
                set_inside(chunk, base_x, base_y, base_z, wx, deck_y, wz, VoxelId::ANCIENT_PILLAR);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Structure 3: Overgrown Mossy Ruins (Forest / Jungle Courtyard Temple)
// ---------------------------------------------------------------------------
fn stamp_mossy_ruins(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    let half = 10i64;
    if base_x + CHUNK_SIZE as i64 <= cx - half
        || base_x > cx + half
        || base_z + CHUNK_SIZE as i64 <= cz - half
        || base_z > cz + half
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz);
    if ground <= SEA_LEVEL + 2 || ground > 86 {
        return;
    }
    if base_y > ground + 16 || base_y + CHUNK_SIZE as i64 <= ground - 6 {
        return;
    }

    // Stepped mossy temple plinth blended deeply into terrain
    for dz in -9..=9 {
        for dx in -9..=9 {
            let wx = cx + dx;
            let wz = cz + dz;
            let cheb = dx.abs().max(dz.abs());
            let floor_y = if cheb <= 6 { ground + 1 } else { ground };
            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 3).min(floor_y - 4);
            let wear = hash_f32_2(wx, wz, seed ^ 0x3010_0003);

            for wy in min_y..=floor_y {
                if wy == floor_y && cheb > 7 && wear > 0.65 {
                    continue;
                }
                let mat = if wear > 0.52 {
                    VoxelId::MOSS_STONE
                } else if cheb == 6 || cheb == 9 {
                    VoxelId::DARK_RUIN_BRICK
                } else {
                    VoxelId::RUIN_BRICK
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
        }
    }

    // Fluted ruined colonnade pillars & weathered arch lintels
    let pillar_coords: [(i64, i64); 12] = [
        (-7, -7),
        (-2, -7),
        (2, -7),
        (7, -7),
        (-7, 7),
        (-2, 7),
        (2, 7),
        (7, 7),
        (-7, -2),
        (-7, 2),
        (7, -2),
        (7, 2),
    ];

    for &(px, pz) in &pillar_coords {
        let wx = cx + px;
        let wz = cz + pz;
        let ph = 5 + (hash_f32_2(wx, wz, seed ^ 0x3010_0103) * 8.0) as i64;
        for dy in 1..=ph {
            let mat = if dy == 1 || dy == ph {
                VoxelId::MOSS_STONE
            } else {
                VoxelId::ANCIENT_PILLAR
            };
            set_inside(chunk, base_x, base_y, base_z, wx, ground + 1 + dy, wz, mat);
        }
        // Creeping vine leaf tuft on broken pillar top
        if hash_f32_2(wx, wz, seed ^ 0x3010_0203) > 0.45 {
            set_inside(chunk, base_x, base_y, base_z, wx, ground + 2 + ph, wz, VoxelId::LEAVES_JUNGLE);
        }
    }

    // Surviving north lintel archway
    for dx in -7..=7 {
        let wear = hash_f32_2(cx + dx, cz - 7, seed ^ 0x3010_0303);
        if wear > 0.25 {
            let mat = if wear > 0.72 {
                VoxelId::MOSS_STONE
            } else {
                VoxelId::RUIN_BRICK
            };
            set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 10, cz - 7, mat);
        }
    }

    // Central glowing mossy shrine altar
    for dz in -1..=1 {
        for dx in -1..=1 {
            set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 2, cz + dz, VoxelId::DARK_RUIN_BRICK);
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 3, cz, VoxelId::ANCIENT_PILLAR);
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 4, cz, VoxelId::LANTERN_WARM);
}

// ---------------------------------------------------------------------------
// Structure 4: Desert Sandstone Obelisk (`GoldenSandDunes` / `StratifiedRedCanyon`)
// ---------------------------------------------------------------------------
fn stamp_desert_obelisk(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    let half = 9i64;
    if base_x + CHUNK_SIZE as i64 <= cx - half
        || base_x > cx + half
        || base_z + CHUNK_SIZE as i64 <= cz - half
        || base_z > cz + half
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz);
    if ground <= SEA_LEVEL + 1 || ground > 84 {
        return;
    }
    let obelisk_h = 30i64;
    if base_y > ground + obelisk_h + 4 || base_y + CHUNK_SIZE as i64 <= ground - 8 {
        return;
    }

    let red_variant = sample_biome(seed, cx, cz) == BiomeId::StratifiedRedCanyon;
    let body_mat = if red_variant {
        VoxelId::RED_SANDSTONE
    } else {
        VoxelId::SANDSTONE
    };
    let trim_mat = if red_variant {
        VoxelId::TERRACOTTA_ORANGE
    } else {
        VoxelId::TERRACOTTA_OCHRE
    };

    // Stepped terraced desert plaza with deep foundation
    for dz in -8i64..=8 {
        for dx in -8i64..=8 {
            let cheb = dx.abs().max(dz.abs());
            let top_y = if cheb <= 4 {
                ground + 2
            } else if cheb <= 6 {
                ground + 1
            } else {
                ground
            };
            let wx = cx + dx;
            let wz = cz + dz;
            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 4).min(ground - 4);
            for wy in min_y..=top_y {
                let mat = if wy == top_y && (cheb == 4 || cheb == 6 || cheb == 8) {
                    trim_mat
                } else {
                    body_mat
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
        }
    }

    // 4 flanking desert braziers
    for &(bx, bz) in &[(-6, -6), (6, -6), (-6, 6), (6, 6)] {
        set_inside(chunk, base_x, base_y, base_z, cx + bx, ground + 2, cz + bz, VoxelId::ANCIENT_PILLAR);
        set_inside(chunk, base_x, base_y, base_z, cx + bx, ground + 3, cz + bz, VoxelId::ANCIENT_PILLAR);
        set_inside(chunk, base_x, base_y, base_z, cx + bx, ground + 4, cz + bz, VoxelId::LANTERN_WARM);
    }

    // Sleek tapered 30-block sandstone obelisk shaft + pyramidion tip
    for dy in 1..=obelisk_h {
        let wy = ground + 2 + dy;
        let r: i64 = if dy <= 7 {
            2
        } else if dy <= 24 {
            1
        } else {
            0
        };
        for dz in -r..=r {
            for dx in -r..=r {
                // Slight wind erosion on upper edges
                let wear = hash_f32_3(cx + dx, wy, cz + dz, seed ^ 0x0BE1_0004);
                if dy > 16 && r >= 1 && dx.abs() == r && dz.abs() == r && wear > 0.86 {
                    continue;
                }
                let mat = if dy >= obelisk_h - 2 {
                    VoxelId::LANTERN_WARM
                } else if dy % 6 == 0 {
                    trim_mat
                } else if dy == 1 || dy == 8 {
                    VoxelId::ANCIENT_PILLAR
                } else {
                    body_mat
                };
                set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Structure 5: Alpine Watchtower (`AlpineSnowPeaks` / `MistyPineTaiga` / `FrozenIceSpires`)
// ---------------------------------------------------------------------------
fn stamp_alpine_watchtower(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    let half = 7i64;
    if base_x + CHUNK_SIZE as i64 <= cx - half
        || base_x > cx + half
        || base_z + CHUNK_SIZE as i64 <= cz - half
        || base_z > cz + half
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz);
    if ground <= SEA_LEVEL + 4 || ground > 92 {
        return;
    }
    let tower_h = 24i64;
    if base_y > ground + tower_h + 6 || base_y + CHUNK_SIZE as i64 <= ground - 12 {
        return;
    }

    // Deep fortified foundation anchored into steep mountain slopes
    for dz in -5..=5 {
        for dx in -5..=5 {
            let wx = cx + dx;
            let wz = cz + dz;
            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 4).min(ground - 6);
            for wy in min_y..=ground {
                let mat = if (wx + wz + wy) & 3 == 0 {
                    VoxelId::DARK_RUIN_BRICK
                } else {
                    VoxelId::SLATE
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
        }
    }

    // Main stone keep walls (radius 4) with arrow slits & interior floors
    for dy in 1..=(tower_h - 4) {
        let wy = ground + dy;
        let r = 4i64;
        for dz in -r..=r {
            for dx in -r..=r {
                let is_wall = dx.abs() == r || dz.abs() == r;
                let is_corner = dx.abs() == r && dz.abs() == r;
                let is_floor = dy % 6 == 0 && dx.abs() < r && dz.abs() < r;

                // Narrow arrow slits & doorway at ground floor
                let doorway = dy <= 3 && dz == r && dx.abs() <= 1;
                let slit = !is_corner && (dy % 6 == 3 || dy % 6 == 4) && (dx == 0 || dz == 0);
                if (is_wall && !doorway && !slit) || is_floor {
                    let mat = if is_floor {
                        VoxelId::PINE_LOG
                    } else if is_corner {
                        VoxelId::DARK_RUIN_BRICK
                    } else if hash_f32_3(cx + dx, wy, cz + dz, seed ^ 0xA191_0005) > 0.72 {
                        VoxelId::STONE
                    } else {
                        VoxelId::SLATE
                    };
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
                }
            }
        }
    }

    // Cantilevered timber observation gallery & snow-capped crenellations
    let deck_y = ground + tower_h - 3;
    for dz in -5i64..=5 {
        for dx in -5i64..=5 {
            let cheb = dx.abs().max(dz.abs());
            // Floor of lookout deck
            set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y, cz + dz, VoxelId::PINE_LOG);
            if cheb == 5 {
                // Battlement wall
                set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 1, cz + dz, VoxelId::DARK_RUIN_BRICK);
                // Alternating merlons dusted with alpine snow
                if (dx + dz) & 1 == 0 {
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 2, cz + dz, VoxelId::SLATE);
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 3, cz + dz, VoxelId::SNOW);
                }
            }
        }
    }

    // Blazing alpine signal fire beacon visible across snowy mountain ridges!
    for dz in -1..=1 {
        for dx in -1..=1 {
            set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 1, cz + dz, VoxelId::BASALT);
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, deck_y + 2, cz, VoxelId::LAVA_MAGMA);
    set_inside(chunk, base_x, base_y, base_z, cx, deck_y + 3, cz, VoxelId::LANTERN_WARM);
}
