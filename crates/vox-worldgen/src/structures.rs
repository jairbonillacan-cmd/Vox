//! Cathedral-scale monumental procedural structures with mathematical pointed Gothic arches,
//! deep terrain foundation blending, and natural weathering:
//! 1. Grand Gothic Citadel Spire ("The Lift" — Images 1 & 3): 32×32 tapered 4-tier cathedral spire
//!    rising ~144 blocks high at `[72, -56]` (and regionally), with pointed lancet windows, sloping
//!    buttress wing, shattered ruined crown, protruding lift platform with hanging chains, and fallen
//!    ruined stone tower segments trailing out across the valley floor!
//! 2. Monumental Fallen Gothic Arcade Ruins (Image 2): colossal leaning triple-pointed-arch sandstone
//!    palace facade (`28×24`) + flanking leaning ruined pier in `StratifiedRedCanyon`, `GoldenSandDunes`,
//!    and `AncientAqueductValley`.
//! 3. Grand Multi-Arch Stone Aqueduct spanning canyons & coastal coves with flowing water channel.
//! 4. Badlands Weathered Stone Monolith Pillars (Image 8) standing sentinel across crimson terraces.
//! 5. Overgrown Mossy Courtyard Ruins, Desert Obelisk Complex, and Alpine Signal Watchtower.

use vox_core::BiomeId;
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

use crate::SEA_LEVEL;
use crate::biomes::{SPAWN_CRATER_LAKE_POS, evaluate_surface_height, sample_biome};
use crate::noise::{fbm_2d, hash_f32_2, hash_f32_3, lerp};

/// Fixed spawn-area Grand Gothic Citadel Spire ("The Lift") coordinates beside the valley river.
pub const SPAWN_MONOLITH_POS: [i64; 2] = [72, -56];
/// Alias for [`SPAWN_MONOLITH_POS`].
pub const SPAWN_CITADEL_POS: [i64; 2] = SPAWN_MONOLITH_POS;
/// Spawn-valley scenic Aetherium Dimension Portal Shrine (marble & gold dais).
pub const SPAWN_AETHER_PORTAL_POS: [i64; 2] = [-36, -22];
/// Spawn-valley scenic Umbra Dimension Portal Shrine (sunken obsidian & basalt ring).
pub const SPAWN_UMBRA_PORTAL_POS: [i64; 2] = [36, 38];
/// Cozy Explorer's Outpost / Watchtower showcasing the rich v4 timber, masonry, glass & hearth palette.
pub const SPAWN_OUTPOST_POS: [i64; 2] = [-18, 26];
/// Grand Lakeside Stone Abbey & Arched Causeway/Pier perched on the eastern bluff overlooking the Amphitheater Crater Lake.
pub const SPAWN_ABBEY_POS: [i64; 2] = [-46, 86];
/// Weathered mossy standing-arch ruin nestled in the birch/elder-oak grove on the northern rim of the Crater Lake.
pub const SPAWN_MOSSY_ARCH_POS: [i64; 2] = [-76, 36];

const MONOLITH_CELL: i64 = 512;
const ARCADE_CELL: i64 = 256;
const AQUEDUCT_CELL: i64 = 320;
const BADLANDS_PILLAR_CELL: i64 = 44;
const RUINS_CELL: i64 = 240;
const STANDING_ARCH_CELL: i64 = 112;
const OBELISK_CELL: i64 = 288;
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

/// Exact mathematical Gothic pointed-arch SDF test!
/// Returns `true` when local arch coordinates `(u, v)` (`u` horizontal from arch centerline,
/// `v` height above arch sill) lie strictly inside a crisp pointed lancet arch of width `2 * half_span`,
/// vertical jamb height `spring_h`, and pointed apex height `apex_h`.
#[inline]
pub fn inside_pointed_arch(u: f32, v: f32, half_span: f32, spring_h: f32, apex_h: f32) -> bool {
    if v < 0.0 || v > apex_h {
        return false;
    }
    let au = u.abs();
    if au > half_span {
        return false;
    }
    if v <= spring_h {
        return true;
    }
    let rise = (apex_h - spring_h).max(0.5);
    let r = (half_span * half_span + rise * rise) / (2.0 * half_span.max(0.25));
    let arc_cx = half_span - r;
    let dv = v - spring_h;
    let du = au - arc_cx;
    du * du + dv * dv < r * r
}

/// Deterministic anchor inside a regional grid cell `(rx, rz)`.
#[inline]
fn region_anchor(seed: u64, rx: i64, rz: i64, cell: i64, pad: i64, salt: u64) -> (i64, i64) {
    let span = (cell - pad * 2).max(1) as f32;
    let jx = (hash_f32_2(rx, rz, seed ^ salt) * span) as i64 + pad;
    let jz = (hash_f32_2(rx, rz, seed ^ salt.rotate_left(17)) * span) as i64 + pad;
    (rx * cell + jx, rz * cell + jz)
}

/// Fast O(1) bounding-box query for empty-sky chunk culling (`cy = 2..=3`):
/// returns `true` if ANY monumental structure overlapping `(base_x..base_x+64, base_z..base_z+64)`
/// could place voxels at or above `min_y`.
pub fn chunk_has_structure_reaching_y(seed: u64, base_x: i64, base_z: i64, min_y: i64) -> bool {
    if min_y >= 312 {
        return false;
    }

    // 1a. Spawn Grand Gothic Citadel Spire (reaches y ~ 202, footprint includes -X buttress wing & fallen ruins)
    let cx = SPAWN_MONOLITH_POS[0];
    let cz = SPAWN_MONOLITH_POS[1];
    if base_x + CHUNK_SIZE as i64 > cx - 72
        && base_x <= cx + 22
        && base_z + CHUNK_SIZE as i64 > cz - 22
        && base_z <= cz + 38
    {
        return true;
    }

    // 1a-v5. Grand Lakeside Stone Abbey & Bell Tower Spire (reaches y ~ 95..112)
    if min_y < 140 {
        let abx = SPAWN_ABBEY_POS[0];
        let abz = SPAWN_ABBEY_POS[1];
        if base_x + CHUNK_SIZE as i64 > abx - 36
            && base_x <= abx + 18
            && base_z + CHUNK_SIZE as i64 > abz - 16
            && base_z <= abz + 16
        {
            return true;
        }
    }

    // 1b. Regional Grand Gothic Citadel Spires
    let min_rx = (base_x - 72).div_euclid(MONOLITH_CELL);
    let max_rx = (base_x + CHUNK_SIZE as i64 + 22).div_euclid(MONOLITH_CELL);
    let min_rz = (base_z - 22).div_euclid(MONOLITH_CELL);
    let max_rz = (base_z + CHUNK_SIZE as i64 + 38).div_euclid(MONOLITH_CELL);
    for rz in min_rz..=max_rz {
        for rx in min_rx..=max_rx {
            if hash_f32_2(rx, rz, seed ^ 0x1010_F001) <= 0.45 {
                let (mx, mz) = region_anchor(seed, rx, rz, MONOLITH_CELL, 80, 0x1010_AAA1);
                if base_x + CHUNK_SIZE as i64 > mx - 72
                    && base_x <= mx + 22
                    && base_z + CHUNK_SIZE as i64 > mz - 22
                    && base_z <= mz + 38
                    && matches!(
                        sample_biome(seed, mx, mz),
                        BiomeId::BirchWhisperForest | BiomeId::AncientAqueductValley
                    )
                {
                    return true;
                }
            }
        }
    }

    // 2. Alpine Watchtowers & Desert Obelisks/Arcades on elevated terrain (> 128)
    if min_y < 292 {
        let min_wx = (base_x - 20).div_euclid(WATCHTOWER_CELL);
        let max_wx = (base_x + CHUNK_SIZE as i64 + 20).div_euclid(WATCHTOWER_CELL);
        let min_wz = (base_z - 20).div_euclid(WATCHTOWER_CELL);
        let max_wz = (base_z + CHUNK_SIZE as i64 + 20).div_euclid(WATCHTOWER_CELL);
        for rz in min_wz..=max_wz {
            for rx in min_wx..=max_wx {
                let (tx, tz) = region_anchor(seed, rx, rz, WATCHTOWER_CELL, 36, 0x5050_EEE5);
                if base_x + CHUNK_SIZE as i64 > tx - 10
                    && base_x <= tx + 10
                    && base_z + CHUNK_SIZE as i64 > tz - 10
                    && base_z <= tz + 10
                    && matches!(
                        sample_biome(seed, tx, tz),
                        BiomeId::AlpineSnowPeaks | BiomeId::MistyPineTaiga | BiomeId::FrozenIceSpires
                    )
                {
                    return true;
                }
            }
        }
    }

    if min_y < 192 {
        // Fallen Gothic Arcades & Desert Obelisks & Badlands Pillars on high red mesas (y up to ~175)
        let min_ax = (base_x - 28).div_euclid(ARCADE_CELL);
        let max_ax = (base_x + CHUNK_SIZE as i64 + 28).div_euclid(ARCADE_CELL);
        let min_az = (base_z - 28).div_euclid(ARCADE_CELL);
        let max_az = (base_z + CHUNK_SIZE as i64 + 28).div_euclid(ARCADE_CELL);
        for rz in min_az..=max_az {
            for rx in min_ax..=max_ax {
                let (ax, az) = region_anchor(seed, rx, rz, ARCADE_CELL, 44, 0x6060_FAF6);
                if base_x + CHUNK_SIZE as i64 > ax - 26
                    && base_x <= ax + 26
                    && base_z + CHUNK_SIZE as i64 > az - 20
                    && base_z <= az + 20
                    && matches!(
                        sample_biome(seed, ax, az),
                        BiomeId::StratifiedRedCanyon
                            | BiomeId::GoldenSandDunes
                            | BiomeId::AncientAqueductValley
                    )
                {
                    return true;
                }
            }
        }
    }

    false
}

/// Fast O(1) check whether `(wx, wz)` lies inside any structure clearing so trees never clip through walls.
pub fn is_in_structure_clearing(seed: u64, wx: i64, wz: i64) -> bool {
    // 1. Spawn Grand Gothic Citadel Spire clearing (32×32 tower + -X buttress wing + fallen ruins corridor!)
    let dx0 = wx - SPAWN_MONOLITH_POS[0];
    let dz0 = wz - SPAWN_MONOLITH_POS[1];
    if (-38..=21).contains(&dx0) && (-21..=21).contains(&dz0) {
        return true;
    }
    if (-68..=-18).contains(&dx0) && (6..=34).contains(&dz0) {
        return true;
    }

    // 1b. Spawn-valley Dimension Portal Shrines & Explorer's Outpost clearings (zero trees clipping portals/walls!)
    if (wx - SPAWN_AETHER_PORTAL_POS[0]).abs() <= 10 && (wz - SPAWN_AETHER_PORTAL_POS[1]).abs() <= 10
    {
        return true;
    }
    if (wx - SPAWN_UMBRA_PORTAL_POS[0]).abs() <= 10 && (wz - SPAWN_UMBRA_PORTAL_POS[1]).abs() <= 10
    {
        return true;
    }
    // Generous ~16-block grassy meadow clearing around Explorer's Outpost & campfire patio (`dx = +5..+8`)
    // so the cabin, porch, and front lawn breathe cleanly with zero trees clipping into the roof/patio.
    let odx = wx - (SPAWN_OUTPOST_POS[0] + 2);
    let odz = wz - SPAWN_OUTPOST_POS[1];
    if odx * odx + odz * odz <= 16 * 16 {
        return true;
    }

    // 1c. Grand Lakeside Stone Abbey, Bell Tower, Cloister & Arched Causeway/Pier clearing!
    // Generous scenic abbey lawn halo so sweeping 13m gnarled-oak boughs & 38m birches frame
    // the abbey dramatically without a single leaf ever clipping over the roof, cloister, or pier.
    let abx = wx - SPAWN_ABBEY_POS[0];
    let abz = wz - SPAWN_ABBEY_POS[1];
    if ((-28..=29).contains(&abx) && (-28..=27).contains(&abz))
        || ((-38..=-20).contains(&abx) && (-12..=12).contains(&abz))
    {
        return true;
    }

    // 1d. Weathered Mossy Standing-Arch Ruin clearing at `SPAWN_MOSSY_ARCH_POS`
    if (wx - SPAWN_MOSSY_ARCH_POS[0]).abs() <= 6 && (wz - SPAWN_MOSSY_ARCH_POS[1]).abs() <= 6 {
        return true;
    }

    // 2. Regional Citadel Spires
    let (mrx, mrz) = (wx.div_euclid(MONOLITH_CELL), wz.div_euclid(MONOLITH_CELL));
    let (mx, mz) = region_anchor(seed, mrx, mrz, MONOLITH_CELL, 80, 0x1010_AAA1);
    let mdx = wx - mx;
    let mdz = wz - mz;
    if (-36..=20).contains(&mdx) && (-20..=20).contains(&mdz) {
        return true;
    }

    // 3. Fallen Gothic Arcade Ruins
    let (arx, arz) = (wx.div_euclid(ARCADE_CELL), wz.div_euclid(ARCADE_CELL));
    let (ax, az) = region_anchor(seed, arx, arz, ARCADE_CELL, 44, 0x6060_FAF6);
    if (wx - ax).abs() < 24 && (wz - az).abs() < 16 {
        return true;
    }

    // 4. Regional mossy ruins
    let (rrx, rrz) = (wx.div_euclid(RUINS_CELL), wz.div_euclid(RUINS_CELL));
    let (rx, rz) = region_anchor(seed, rrx, rrz, RUINS_CELL, 36, 0x3030_CCC3);
    if (wx - rx).abs() < 13 && (wz - rz).abs() < 13 {
        return true;
    }

    // 5. Regional obelisk
    let (orx, orz) = (wx.div_euclid(OBELISK_CELL), wz.div_euclid(OBELISK_CELL));
    let (ox, oz) = region_anchor(seed, orx, orz, OBELISK_CELL, 36, 0x4040_DDD4);
    if (wx - ox).abs() < 12 && (wz - oz).abs() < 12 {
        return true;
    }

    // 5b. Regional Weathered Mossy Standing-Arch Ruins
    let (srx, srz) = (
        wx.div_euclid(STANDING_ARCH_CELL),
        wz.div_euclid(STANDING_ARCH_CELL),
    );
    if hash_f32_2(srx, srz, seed ^ 0xA2C4_F055) <= 0.54 {
        let (sx, sz) = region_anchor(seed, srx, srz, STANDING_ARCH_CELL, 18, 0xA2C4_55AA);
        if standing_arch_site_clear(sx, sz) && (wx - sx).abs() <= 5 && (wz - sz).abs() <= 5 {
            return true;
        }
    }

    // 6. Regional watchtower
    let (wrx, wrz) = (wx.div_euclid(WATCHTOWER_CELL), wz.div_euclid(WATCHTOWER_CELL));
    let (tx, tz) = region_anchor(seed, wrx, wrz, WATCHTOWER_CELL, 36, 0x5050_EEE5);
    (wx - tx).abs() < 10 && (wz - tz).abs() < 10
}

/// Ensures regional standing-arch ruins stay cleanly clear of spawn, Outpost, Portals, Citadel, Lake, Abbey & Elder Grove.
#[inline]
fn standing_arch_site_clear(cx: i64, cz: i64) -> bool {
    let checks: [([i64; 2], i64); 8] = [
        ([-34, 42], 24),          // Overworld spawn glade
        (SPAWN_OUTPOST_POS, 26),  // Explorer's Outpost
        (SPAWN_AETHER_PORTAL_POS, 20),
        (SPAWN_UMBRA_PORTAL_POS, 20),
        (SPAWN_MONOLITH_POS, 78), // Grand Gothic Citadel Spire
        (SPAWN_CRATER_LAKE_POS, 64),
        (SPAWN_ABBEY_POS, 38),
        ([-58, 40], 22),          // Hero Elder Oak & Pale Elder Birch clearing
    ];
    for ([lx, lz], min_r) in checks {
        let dx = cx - lx;
        let dz = cz - lz;
        if dx * dx + dz * dz < min_r * min_r {
            return false;
        }
    }
    true
}

/// Stamps all monumental procedural structures overlapping `chunk`.
pub fn stamp_structures_in_chunk(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
) {
    // 1a. Iconic spawn-area Grand Gothic Citadel Spire ("The Lift" — Images 1 & 3!)
    stamp_gothic_citadel_spire(
        seed,
        chunk,
        base_x,
        base_y,
        base_z,
        SPAWN_MONOLITH_POS[0],
        SPAWN_MONOLITH_POS[1],
    );

    // 1a-v4. Overworld Dimension Portal Shrines (Aetherium & Umbra) + Cozy Explorer's Outpost!
    stamp_aetherium_portal_shrine(
        seed,
        chunk,
        base_x,
        base_y,
        base_z,
        SPAWN_AETHER_PORTAL_POS[0],
        SPAWN_AETHER_PORTAL_POS[1],
    );
    stamp_umbra_portal_shrine(
        seed,
        chunk,
        base_x,
        base_y,
        base_z,
        SPAWN_UMBRA_PORTAL_POS[0],
        SPAWN_UMBRA_PORTAL_POS[1],
    );
    stamp_explorers_outpost(
        seed,
        chunk,
        base_x,
        base_y,
        base_z,
        SPAWN_OUTPOST_POS[0],
        SPAWN_OUTPOST_POS[1],
    );

    // 1a-v5. Grand Lakeside Stone Abbey & Pier + Scenic Mossy Standing-Arch Ruin!
    stamp_lakeside_stone_abbey(
        seed,
        chunk,
        base_x,
        base_y,
        base_z,
        SPAWN_ABBEY_POS[0],
        SPAWN_ABBEY_POS[1],
    );
    stamp_standing_arch_ruin(
        seed,
        chunk,
        base_x,
        base_y,
        base_z,
        SPAWN_MOSSY_ARCH_POS[0],
        SPAWN_MOSSY_ARCH_POS[1],
        true,
    );

    // 1b. Regional Grand Gothic Citadel Spires in BirchWhisperForest & AncientAqueductValley
    stamp_regional(base_x, base_z, MONOLITH_CELL, 72, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, MONOLITH_CELL, 80, 0x1010_AAA1);
        if (cx - SPAWN_MONOLITH_POS[0]).abs() < 160 && (cz - SPAWN_MONOLITH_POS[1]).abs() < 160 {
            return;
        }
        if hash_f32_2(rx, rz, seed ^ 0x1010_F001) > 0.45 {
            return;
        }
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::BirchWhisperForest | BiomeId::AncientAqueductValley
        ) {
            stamp_gothic_citadel_spire(seed, chunk, base_x, base_y, base_z, cx, cz);
        }
    });

    // 2. Monumental Fallen Gothic Arcade Ruins (Image 2!)
    stamp_regional(base_x, base_z, ARCADE_CELL, 28, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, ARCADE_CELL, 44, 0x6060_FAF6);
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::StratifiedRedCanyon
                | BiomeId::GoldenSandDunes
                | BiomeId::AncientAqueductValley
        ) {
            stamp_fallen_gothic_arcade(seed, chunk, base_x, base_y, base_z, cx, cz);
        }
    });

    // 3. Grand Multi-Arch Stone Aqueducts
    stamp_regional(base_x, base_z, AQUEDUCT_CELL, 60, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, AQUEDUCT_CELL, 68, 0x2020_BBB2);
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::AncientAqueductValley | BiomeId::CoastalSeaArches
        ) {
            let along_x = (rx ^ rz) & 1 == 0;
            stamp_multi_arch_aqueduct(seed, chunk, base_x, base_y, base_z, cx, cz, along_x);
        }
    });

    // 4. Weathered Badlands Stone Monolith Pillars (Image 8!)
    stamp_regional(base_x, base_z, BADLANDS_PILLAR_CELL, 6, |rx, rz| {
        if hash_f32_2(rx, rz, seed ^ 0xBAD1_7708) > 0.68 {
            return;
        }
        let (cx, cz) = region_anchor(seed, rx, rz, BADLANDS_PILLAR_CELL, 8, 0xBAD1_5508);
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::StratifiedRedCanyon | BiomeId::GoldenSandDunes
        ) {
            stamp_badlands_monolith_pillar(seed, chunk, base_x, base_y, base_z, cx, cz, rx, rz);
        }
    });

    // 5. Overgrown Mossy Ruins
    stamp_regional(base_x, base_z, RUINS_CELL, 16, |rx, rz| {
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

    // 5b. Weathered Mossy Standing-Arch Ruins & Wayshrines across meadows & birch groves (Ref Photo 3!)
    stamp_regional(base_x, base_z, STANDING_ARCH_CELL, 9, |rx, rz| {
        if hash_f32_2(rx, rz, seed ^ 0xA2C4_F055) > 0.54 {
            return;
        }
        let (cx, cz) = region_anchor(seed, rx, rz, STANDING_ARCH_CELL, 18, 0xA2C4_55AA);
        if !standing_arch_site_clear(cx, cz) {
            return;
        }
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::BirchWhisperForest
                | BiomeId::GoldenAutumnWoodland
                | BiomeId::LavenderHighlandMeadows
                | BiomeId::AncientAqueductValley
        ) {
            let along_x = (rx ^ rz) & 1 == 0;
            stamp_standing_arch_ruin(seed, chunk, base_x, base_y, base_z, cx, cz, along_x);
        }
    });

    // 6. Desert Sandstone Obelisk Complex
    stamp_regional(base_x, base_z, OBELISK_CELL, 14, |rx, rz| {
        let (cx, cz) = region_anchor(seed, rx, rz, OBELISK_CELL, 36, 0x4040_DDD4);
        if matches!(
            sample_biome(seed, cx, cz),
            BiomeId::GoldenSandDunes | BiomeId::StratifiedRedCanyon
        ) {
            stamp_desert_obelisk(seed, chunk, base_x, base_y, base_z, cx, cz);
        }
    });

    // 7. Alpine Signal Watchtower
    stamp_regional(base_x, base_z, WATCHTOWER_CELL, 12, |rx, rz| {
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
// Structure 1: Grand Gothic Citadel Spire ("The Lift" — Images 1 & 3!)
// 32×32 base, 4 stepped Gothic tiers rising ~144m high, pointed lancet arches,
// sloping buttress wing, shattered crown + lift crane/chains & fallen trail ruins!
// ---------------------------------------------------------------------------
fn stamp_gothic_citadel_spire(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    // Quick outer XZ bounding check covering tower + -X buttress wing + fallen ruin trail
    if base_x + CHUNK_SIZE as i64 <= cx - 72
        || base_x > cx + 20
        || base_z + CHUNK_SIZE as i64 <= cz - 20
        || base_z > cz + 36
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz).clamp(SEA_LEVEL + 4, 120);
    let total_h = 166i64;
    let top_y = (ground + total_h).min(308);

    if base_y > top_y + 2 || base_y + CHUNK_SIZE as i64 <= ground - 16 {
        return;
    }

    // --- Part A: Main 4-Tier Tapered Gothic Spire (`cx ± 17`, `cz ± 17`) ---
    if base_x + CHUNK_SIZE as i64 > cx - 18
        && base_x <= cx + 18
        && base_z + CHUNK_SIZE as i64 > cz - 18
        && base_z <= cz + 18
    {
        let y_start = (ground - 16).max(base_y);
        let y_end = top_y.min(base_y + CHUNK_SIZE as i64 - 1);

        for wy in y_start..=y_end {
            let rel_y = wy - ground;

            // Buried solid stepped foundation plinth anchored deeply into valley ground
            if rel_y < 0 {
                let foot_r = 16 + ((-rel_y) / 6).min(2);
                for dz in -foot_r..=foot_r {
                    let wz = cz + dz;
                    if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                        continue;
                    }
                    for dx in -foot_r..=foot_r {
                        let wx = cx + dx;
                        if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                            continue;
                        }
                        let outer = dx.abs() == foot_r || dz.abs() == foot_r;
                        let mat = if outer && hash_f32_3(wx, wy, wz, seed ^ 0xC17A_0001) > 0.45 {
                            VoxelId::MOSS_STONE
                        } else if outer {
                            VoxelId::DARK_RUIN_BRICK
                        } else {
                            VoxelId::SLATE
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                    }
                }
                continue;
            }

            // Tier geometry profile (4 monumental stepped Gothic setbacks, rising 166m above valley!):
            // Tier 1: rel_y 0..42   -> half_w = 15 (31×31 core + buttresses to ±16)
            // Tier 2: rel_y 42..88  -> half_w = 12 (25×25 core + pilasters to ±13)
            // Tier 3: rel_y 88..132 -> half_w = 10 (21×21 core + cornice to ±11)
            // Tier 4: rel_y 132..166 -> shattered ruined crown + NW needle pinnacle + crane lift!
            let (half_w, tier) = if rel_y < 42 {
                (15i64, 1u8)
            } else if rel_y < 88 {
                (12i64, 2u8)
            } else if rel_y < 132 {
                (10i64, 3u8)
            } else {
                (10i64, 4u8)
            };

            let is_cornice = matches!(rel_y, 41 | 42 | 87 | 88 | 131 | 132);
            let scan_r = half_w + 2;

            for dz in -scan_r..=scan_r {
                let wz = cz + dz;
                if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                    continue;
                }
                for dx in -scan_r..=scan_r {
                    let wx = cx + dx;
                    if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                        continue;
                    }

                    let adx = dx.abs();
                    let adz = dz.abs();
                    let cheb = adx.max(adz);
                    let minor = adx.min(adz);

                    // --- Tier 4: Shattered Ruined Crown + NW Jagged Pinnacle + Hanging Crane Lift (Image 3!) ---
                    if tier == 4 {
                        let crown_y = rel_y - 132; // 0..=34

                        // Protruding cantilevered stone lift platform at rel_y = 149..150!
                        if (149..=150).contains(&rel_y) && (-5..=3).contains(&dx) && (-5..=2).contains(&dz) {
                            let edge = dx == -5 || dx == 3 || dz == -5 || dz == 2;
                            let mat = if edge { VoxelId::LIMESTONE } else { VoxelId::RUIN_BRICK };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                            continue;
                        }

                        // Twin vertical hanging chains descending from the lift platform!
                        if rel_y < 149 && ((dx == 1 && dz == -1) || (dx == -1 && dz == 1)) {
                            let link = if rel_y % 2 == 0 {
                                VoxelId::DARK_RUIN_BRICK
                            } else {
                                VoxelId::SLATE
                            };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, link);
                            continue;
                        }

                        // Wall shell of shattered crown (`half_w - 1 ..= half_w`)
                        if cheb < half_w - 1 || cheb > half_w {
                            continue;
                        }

                        // Compute asymmetric jagged ruin height around the perimeter:
                        // NW corner (dx < 0, dz < 0) surges up into a sharp jagged pinnacle (up to +34)!
                        // Opposite sides shatter into a rugged ruined bowl (+4..+13)!
                        let nw_bias = ((-dx - dz) as f32 / (2.0 * half_w as f32)).clamp(-1.0, 1.0);
                        let jagged_noise = fbm_2d(wx as f32 * 0.24, wz as f32 * 0.24, seed ^ 0xC17A_4404, 2);
                        let micro_tooth = hash_f32_2(wx, wz, seed ^ 0xC17A_4405);

                        let local_crown_limit = if nw_bias > 0.35 {
                            let needle = ((nw_bias - 0.35) / 0.65).powf(1.35);
                            10.0 + needle * 24.0 + jagged_noise * 4.5 + micro_tooth * 2.0
                        } else {
                            6.0 + (nw_bias + 1.0) * 3.8 + jagged_noise * 4.2 + micro_tooth * 2.8
                        };

                        if (crown_y as f32) <= local_crown_limit {
                            let u = if adx >= adz { dz } else { dx };
                            let upper_slit = nw_bias > 0.45
                                && (3..=12).contains(&crown_y)
                                && ((u.abs() - 4).abs() <= 1)
                                && inside_pointed_arch((u.abs() - 4) as f32, (crown_y - 3) as f32, 1.3, 4.5, 8.5);
                            if upper_slit && cheb == half_w {
                                continue;
                            }
                            let mat = select_citadel_masonry(seed, wx, wy, wz, rel_y, cheb == half_w, false);
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                        }
                        continue;
                    }

                    // --- Hanging twin chains & suspended lift cage inside hollow central shaft ---
                    if cheb < half_w - 2 {
                        // Chains hang all the way from lift deck (149) down to lift cage (36)
                        if (36..149).contains(&rel_y) && ((dx == 1 && dz == -1) || (dx == -1 && dz == 1)) {
                            let mat = if rel_y % 2 == 0 {
                                VoxelId::DARK_RUIN_BRICK
                            } else {
                                VoxelId::SLATE
                            };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                            continue;
                        }
                        // Suspended wooden lift cage inside atrium at rel_y = 34..36
                        if (34..=36).contains(&rel_y) && adx <= 2 && adz <= 2 {
                            if rel_y == 34 {
                                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::OAK_PLANKS);
                            } else if rel_y == 35 && (adx == 2 || adz == 2) {
                                let mat = if adx == 2 && adz == 2 {
                                    VoxelId::LANTERN_WARM
                                } else {
                                    VoxelId::DARK_RUIN_BRICK
                                };
                                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                            } else if rel_y == 35 && dx == 0 && dz == 0 {
                                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::WOOD_CRATE);
                            }
                            continue;
                        }
                        // Interior vaulted gallery walk ledges every 22 blocks
                        if rel_y > 0 && rel_y % 22 == 0 && cheb >= half_w - 4 {
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::RUIN_BRICK);
                        }
                        // Ground cathedral paved floor + subtle explorer camp accents
                        if rel_y == 0 {
                            let floor_mat = if (dx + dz) & 1 == 0 {
                                VoxelId::LIMESTONE
                            } else {
                                VoxelId::RUIN_BRICK
                            };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, floor_mat);
                        } else if rel_y == 1 && dx == -10 && (-10..=-8).contains(&dz) {
                            let decor = if dz == -9 {
                                VoxelId::BOOKSHELF
                            } else {
                                VoxelId::WOOD_CRATE
                            };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, decor);
                        } else if rel_y == 1 && dx == -8 && dz == -9 {
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::CAMPFIRE);
                        }
                        continue;
                    }

                    // --- Projecting Horizontal Cornice Ledges & Dentils between Tiers ---
                    if is_cornice {
                        let cornice_r = half_w + 1;
                        if cheb == cornice_r {
                            let dentil_row = matches!(rel_y, 41 | 87 | 131);
                            if !dentil_row || ((dx + dz) & 1 == 0) {
                                let mat = if dentil_row {
                                    VoxelId::ANCIENT_PILLAR
                                } else {
                                    VoxelId::LIMESTONE
                                };
                                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                            }
                            continue;
                        }
                    }

                    // --- Tier Transition Corner Pinnacles (on top of Tier 1 & Tier 2 setbacks) ---
                    if (43..=52).contains(&rel_y) && adx >= 13 && adz >= 13 && adx <= 15 && adz <= 15 {
                        let pin_h = rel_y - 43;
                        let need = if pin_h < 4 { 13 } else if pin_h < 7 { 14 } else { 15 };
                        if adx >= need && adz >= need {
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::ANCIENT_PILLAR);
                        }
                        continue;
                    }
                    if (89..=97).contains(&rel_y) && adx >= 11 && adz >= 11 && adx <= 12 && adz <= 12 {
                        let pin_h = rel_y - 89;
                        if pin_h < 5 || (adx == 12 && adz == 12) {
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::ANCIENT_PILLAR);
                        }
                        continue;
                    }

                    // --- Heavy Projecting Stepped Corner Buttresses & Vertical Wall Pilasters ---
                    let is_corner_buttress = adx >= half_w - 1 && adz >= half_w - 1 && cheb <= half_w + 1;
                    let is_pilaster = cheb == half_w + 1 && match tier {
                        1 => minor == 7 || minor == 12,
                        2 => minor == 4 || minor == 10,
                        _ => minor == 5 || minor == 9,
                    };

                    if is_corner_buttress {
                        let skip_outer_tip = cheb == half_w + 1 && match tier {
                            1 => rel_y > 36,
                            2 => rel_y > 82,
                            _ => rel_y > 126,
                        };
                        if !skip_outer_tip {
                            let mat = if rel_y % 8 == 0 {
                                VoxelId::ANCIENT_PILLAR
                            } else {
                                select_citadel_masonry(seed, wx, wy, wz, rel_y, true, true)
                            };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                        }
                        continue;
                    }
                    if is_pilaster {
                        let mat = if rel_y % 6 == 0 {
                            VoxelId::LIMESTONE
                        } else {
                            VoxelId::ANCIENT_PILLAR
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                        continue;
                    }

                    // --- Main Wall Shell (`half_w - 2 ..= half_w`, 3 blocks thick for deep Gothic reveals!) ---
                    if cheb < half_w - 2 || cheb > half_w {
                        continue;
                    }

                    let wall_depth = half_w - cheb;
                    let face_u = if adx >= adz { dz } else { dx };

                    // Evaluate architectural Gothic pointed-arch cutouts for each tier!
                    let carved_open = match tier {
                        1 => {
                            let portal_span = 5.4 - wall_depth as f32 * 0.55;
                            let portal = inside_pointed_arch(
                                face_u as f32,
                                rel_y as f32,
                                portal_span,
                                11.5,
                                22.5 - wall_depth as f32 * 0.6,
                            );
                            let side_u = (face_u.abs() - 10) as f32;
                            let side_lancet = wall_depth <= 1
                                && inside_pointed_arch(side_u, (rel_y - 7) as f32, 1.7, 6.5, 12.5);
                            let trif_u = ((face_u + 15).rem_euclid(6) - 3) as f32;
                            let trif_ok = face_u.abs() <= 12
                                && wall_depth <= 1
                                && inside_pointed_arch(trif_u, (rel_y - 27) as f32, 1.8, 5.5, 10.5);
                            portal || side_lancet || trif_ok
                        }
                        2 => {
                            let story_v = if rel_y < 65 { rel_y - 45 } else { rel_y - 67 };
                            let bay_center = if face_u < -3 {
                                -7
                            } else if face_u > 3 {
                                7
                            } else {
                                0
                            };
                            let u_loc = (face_u - bay_center) as f32;
                            let span = 2.6 - wall_depth as f32 * 0.35;
                            face_u.abs() <= 10
                                && inside_pointed_arch(u_loc, story_v as f32, span, 9.5, 17.0 - wall_depth as f32 * 0.5)
                        }
                        _ => {
                            // Tier 3 (Image 3 iconic upper gallery!):
                            // Two stacked rows (`rel_y = 92..109` & `112..128`) of 4 rhythmic tall pointed lancet arches!
                            let story_v = if rel_y < 111 { rel_y - 92 } else { rel_y - 112 };
                            let bay_centers = [-6i64, -2, 2, 6];
                            let mut min_u = 99.0f32;
                            for &bc in &bay_centers {
                                let d = (face_u - bc).abs() as f32;
                                if d < min_u {
                                    min_u = d;
                                }
                            }
                            let span = 1.65 - wall_depth as f32 * 0.25;
                            face_u.abs() <= 8
                                && inside_pointed_arch(min_u, story_v as f32, span, 8.5, 15.0 - wall_depth as f32 * 0.4)
                        }
                    };

                    if carved_open {
                        // Subtle amber stained-glass clerestory tracery high in Tier 2 central lancet peaks!
                        if tier == 2 && wall_depth == 1 && (58..=60).contains(&rel_y) && face_u == 0
                        {
                            set_inside(
                                chunk,
                                base_x,
                                base_y,
                                base_z,
                                wx,
                                wy,
                                wz,
                                VoxelId::STAINED_GLASS_AMBER,
                            );
                        }
                        continue;
                    }

                    if tier == 1 && wall_depth == 2 && rel_y == 10 && face_u.abs() == 6 {
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::LANTERN_WARM);
                        continue;
                    }
                    if tier == 1 && wall_depth == 0 && rel_y == 2 && face_u.abs() == 6 {
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::BRAZIER_FIRE);
                        continue;
                    }

                    let is_stringcourse = matches!(rel_y, 25 | 65 | 110);
                    let mat = if is_stringcourse && wall_depth == 0 {
                        VoxelId::LIMESTONE
                    } else {
                        select_citadel_masonry(seed, wx, wy, wz, rel_y, wall_depth == 0, wall_depth == 2)
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
            }
        }
    }

    // --- Part B: Iconic Sloping Stepped Gothic Buttress Wing (`-X` flank, Image 1!) ---
    if base_x + CHUNK_SIZE as i64 > cx - 36
        && base_x <= cx - 14
        && base_z + CHUNK_SIZE as i64 > cz - 10
        && base_z <= cz + 10
    {
        for dx in -35i64..=-15 {
            let wx = cx + dx;
            if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                continue;
            }
            // Progress from outer foot (0.0) up to tower flank (1.0)
            let t = ((dx + 35) as f32 / 20.0).clamp(0.0, 1.0);
            // Stepped cathedral flying-buttress slope rising from +4 up to +50!
            let wing_top_rel = (4.0 + (t * 6.0).floor() * 7.5 + (t * 46.0 - (t * 6.0).floor() * 7.5).max(0.0) * 0.45) as i64;
            let half_z = (8.0 - (1.0 - t) * 2.5).round() as i64;

            for dz in -half_z..=half_z {
                let wz = cz + dz;
                if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                    continue;
                }
                let col_h = evaluate_surface_height(seed, wx, wz);
                let y0 = (col_h - 4).min(ground - 6).max(base_y);
                let y1 = (ground + wing_top_rel).min(base_y + CHUNK_SIZE as i64 - 1);
                let is_side = dz.abs() == half_z;

                for wy in y0..=y1 {
                    let rel_y = wy - ground;
                    // Pointed Gothic arcade tunnels carved underneath the sloping buttress wing!
                    let bay_u = ((dx + 35).rem_euclid(6) - 3) as f32;
                    let arch_void = !is_side
                        && dz.abs() <= half_z - 2
                        && rel_y >= 1
                        && rel_y < wing_top_rel - 4
                        && inside_pointed_arch(bay_u, (rel_y - 1) as f32, 1.9, 5.0, (wing_top_rel - 6).min(12) as f32);
                    if arch_void {
                        continue;
                    }
                    let mat = select_citadel_masonry(seed, wx, wy, wz, rel_y.max(0), is_side, false);
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
            }
        }
    }

    // --- Part C: Fallen / Collapsed Ruined Stone Tower Segments Trailing Along Valley Floor (Image 1!) ---
    const FALLEN_SEGMENTS: [(i64, i64, i64, i64, i64); 6] = [
        (-24, 10, 5, 4, 7),
        (-33, 14, 6, 4, 8),
        (-42, 17, 5, 5, 6),
        (-50, 21, 6, 4, 7),
        (-58, 25, 5, 4, 6),
        (-65, 28, 4, 3, 5),
    ];

    for (idx, &(ox, oz, hx, hz, seg_h)) in FALLEN_SEGMENTS.iter().enumerate() {
        let sx = cx + ox;
        let sz = cz + oz;
        if base_x + CHUNK_SIZE as i64 <= sx - hx - 2
            || base_x > sx + hx + 2
            || base_z + CHUNK_SIZE as i64 <= sz - hz - 2
            || base_z > sz + hz + 2
        {
            continue;
        }
        let seg_ground = evaluate_surface_height(seed, sx, sz).max(SEA_LEVEL);
        if base_y > seg_ground + seg_h + 3 || base_y + CHUNK_SIZE as i64 <= seg_ground - 4 {
            continue;
        }

        for dz in -hz..=hz {
            let wz = sz + dz;
            if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                continue;
            }
            for dx in -hx..=hx {
                let wx = sx + dx;
                if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                    continue;
                }
                // Slight diagonal tilt like toppled masonry chunks!
                let tilt_y = ((dx + dz) / 3) * if idx & 1 == 0 { 1 } else { -1 };
                let top_seg = seg_ground + seg_h + tilt_y;
                let wear = hash_f32_2(wx, wz, seed ^ 0xFA11_0001);
                let wall = dx.abs() == hx || dz.abs() == hz;

                let y0 = (seg_ground - 3).max(base_y);
                let y1 = top_seg.min(base_y + CHUNK_SIZE as i64 - 1);
                for wy in y0..=y1 {
                    let dy = wy - seg_ground;
                    // Hollow broken arch core inside each tumbled segment
                    if !wall && dy > 1 && dy < seg_h - 1 && dx.abs() < hx - 1 && dz.abs() < hz - 1 {
                        continue;
                    }
                    if wy == top_seg && wear > 0.62 {
                        continue;
                    }
                    let mat = if dy <= 1 && wear > 0.38 {
                        VoxelId::MOSS_STONE
                    } else if wall && (wy % 3 == 0) {
                        VoxelId::LIMESTONE
                    } else if wear < 0.22 {
                        VoxelId::DARK_RUIN_BRICK
                    } else {
                        VoxelId::RUIN_BRICK
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
            }
        }
    }
}

/// Art-directed weathered Gothic masonry material selector for the Grand Citadel Spire.
#[inline]
fn select_citadel_masonry(
    seed: u64,
    wx: i64,
    wy: i64,
    wz: i64,
    rel_y: i64,
    is_outer: bool,
    is_inner: bool,
) -> VoxelId {
    let wear = hash_f32_3(wx, wy, wz, seed ^ 0xC17A_D00D);
    if rel_y <= 10 && wear > (0.42 + rel_y as f32 * 0.045) {
        return VoxelId::MOSS_STONE;
    }
    if is_inner {
        return if wear < 0.45 {
            VoxelId::DARK_RUIN_BRICK
        } else {
            VoxelId::SLATE
        };
    }
    if is_outer {
        if (wy % 9 == 0 && wear > 0.25) || wear > 0.78 {
            if wear > 0.90 {
                VoxelId::CHISELED_STONE
            } else {
                VoxelId::LIMESTONE
            }
        } else if wear < 0.14 {
            VoxelId::DARK_RUIN_BRICK
        } else if wear < 0.20 {
            VoxelId::CRACKED_BRICKS
        } else if wear < 0.28 {
            VoxelId::STONE_BRICKS
        } else {
            VoxelId::RUIN_BRICK
        }
    } else if wear < 0.30 {
        VoxelId::DARK_RUIN_BRICK
    } else {
        VoxelId::RUIN_BRICK
    }
}

// ---------------------------------------------------------------------------
// Structure 2: Monumental Fallen Gothic Arcade Ruins (Image 2!)
// Colossal carved sandstone triple-pointed-arch facade + leaning massive pier!
// ---------------------------------------------------------------------------
fn stamp_fallen_gothic_arcade(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    if base_x + CHUNK_SIZE as i64 <= cx - 26
        || base_x > cx + 26
        || base_z + CHUNK_SIZE as i64 <= cz - 14
        || base_z > cz + 14
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz);
    if ground <= SEA_LEVEL + 2 || ground > 165 {
        return;
    }
    let facade_h = 25i64;
    if base_y > ground + facade_h + 6 || base_y + CHUNK_SIZE as i64 <= ground - 8 {
        return;
    }

    let biome = sample_biome(seed, cx, cz);
    let (body_mat, trim_mat, dark_mat) = match biome {
        BiomeId::StratifiedRedCanyon => (
            VoxelId::RED_SANDSTONE,
            VoxelId::TERRACOTTA_OCHRE,
            VoxelId::TERRACOTTA_BROWN,
        ),
        BiomeId::GoldenSandDunes => (
            VoxelId::SANDSTONE,
            VoxelId::TERRACOTTA_OCHRE,
            VoxelId::TERRACOTTA_BROWN,
        ),
        _ => (
            VoxelId::LIMESTONE,
            VoxelId::ANCIENT_PILLAR,
            VoxelId::DARK_RUIN_BRICK,
        ),
    };

    // --- 2a. Grand Leaning Triple-Pointed-Arch Wall Facade (`u in -14..=14`, `v in 0..=24`, thick 5) ---
    for dy in -6..=facade_h {
        let wy = ground + dy;
        if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
            continue;
        }
        // Subtle monumental fallen tilt (leaning 1 block every 6 vertical blocks!)
        let lean_x = dy.max(0) / 6;

        for u in -14i64..=14 {
            let wx = cx + u + lean_x;
            if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                continue;
            }
            for thick in -2i64..=2 {
                let wz = cz + thick;
                if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                    continue;
                }
                let is_face = thick.abs() == 2;
                let is_mid = thick.abs() == 1;

                // Buried foundation
                if dy < 0 {
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, body_mat);
                    continue;
                }

                // Upper story (`dy = 11..23`): 3 monumental Gothic pointed arches with nested sub-arch tracery!
                if (11..=23).contains(&dy) {
                    let arch_centers = [-9i64, 0, 9];
                    let mut min_au = 99.0f32;
                    for &ac in &arch_centers {
                        let d = (u - ac).abs() as f32;
                        if d < min_au {
                            min_au = d;
                        }
                    }
                    let v = (dy - 11) as f32;
                    let in_outer_arch = inside_pointed_arch(min_au, v, 3.6, 4.5, 11.2);
                    let in_inner_void = inside_pointed_arch(min_au, v, 2.7, 4.0, 9.6);
                    // Nested double sub-arches inside the grand pointed arch (Image 2!)
                    let sub_u = (min_au - 1.35).abs();
                    let in_sub_arch = inside_pointed_arch(sub_u, v, 1.05, 2.2, 4.8);

                    if is_face && in_outer_arch {
                        continue; // Deeply recessed outer archivolt reveal
                    }
                    if is_mid && in_inner_void && !in_sub_arch {
                        // Keep tympanum spandrel solid above sub-arches, carve sub-arch openings!
                        if v < 5.0 {
                            continue;
                        }
                    }
                    if thick == 0 && in_sub_arch {
                        continue; // Daylight right through the nested pointed sub-arches!
                    }
                }

                // Lower story (`dy = 1..9`): deeply recessed ornamental architectural wall panels!
                if (1..=9).contains(&dy) && is_face {
                    let panel_u = (u + 14).rem_euclid(7);
                    let in_panel = (1..=5).contains(&panel_u) && (2..=8).contains(&dy);
                    if in_panel {
                        continue; // Carves recessed shadow panels into the outer facade face!
                    }
                }

                // Projecting mid-wall 3D dentil frieze (`dy = 10`) & top crenellated parapet (`dy = 24..25`)
                if (dy == facade_h && ((u & 1) != 0 || !is_face))
                    || (dy == 10 && is_face && (u & 1) != 0)
                {
                    continue;
                }
                let mat = if dy == 10 || dy == 23 {
                    trim_mat
                } else if (dy % 4 == 0) || (is_mid && (1..=9).contains(&dy)) {
                    dark_mat
                } else {
                    body_mat
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
        }
    }

    // --- 2b. Flanking Leaning Massive Ruined Tower Pier (`cx - 21`, leaning right against the arcade!) ---
    let pier_x = cx - 20;
    let pier_h = 26i64;
    for dy in -5..=pier_h {
        let wy = ground + dy;
        if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
            continue;
        }
        // Pronounced dramatic lean toward the arcade (`+X`) just like Image 2!
        let lean_x = (dy.max(0) * 2) / 7;
        for dz in -4i64..=4 {
            let wz = cz + dz;
            if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                continue;
            }
            for dx in -3i64..=3 {
                let wx = pier_x + dx + lean_x;
                if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                    continue;
                }
                let edge = dx.abs() == 3 || dz.abs() == 4;
                let wear = hash_f32_3(wx, wy, wz, seed ^ 0xFA12_0002);
                if dy > pier_h - 4 && wear > 0.62 {
                    continue;
                }
                // Carved recessed decorative wall bands on pier face
                if edge && dy > 2 && dy % 6 == 3 && dx.abs() <= 1 && dz.abs() <= 2 {
                    continue;
                }
                let mat = if dy % 6 == 0 {
                    trim_mat
                } else if wear < 0.22 {
                    dark_mat
                } else {
                    body_mat
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Structure 3: Grand Multi-Arch Stone Aqueduct (108m span, soaring arches + water channel)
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
    let half_len = 54i64; // 109 blocks long (9 sweeping arches!)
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
    let deck_y = (center_h.max(SEA_LEVEL) + 26).min(156);
    if base_y > deck_y + 4 || base_y + CHUNK_SIZE as i64 <= SEA_LEVEL - 16 {
        return;
    }

    const BAY: i64 = 12;

    for s in -half_len..=half_len {
        let local_bay = (s + half_len) % BAY;
        let is_pier = local_bay <= 1 || local_bay >= BAY - 1;
        let arch_u = (local_bay as f32) - (BAY as f32 * 0.5);

        let span_wear = hash_f32_2(cx + s / 4, cz, seed ^ 0xA00E_0002);
        if s.abs() > half_len - 8 && span_wear > 0.64 {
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

            if is_pier && w.abs() <= 2 {
                let start_y = min_y.max(base_y);
                let end_y = (deck_y - 1).min(base_y + CHUNK_SIZE as i64 - 1);
                for wy in start_y..=end_y {
                    let wear = hash_f32_3(wx, wy, wz, seed ^ 0xA00E_0102);
                    let mat = if wy <= SEA_LEVEL + 4 && wear > 0.35 {
                        VoxelId::MOSS_STONE
                    } else if w.abs() == 2 && (wy % 6 == 0) {
                        VoxelId::ANCIENT_PILLAR
                    } else if wear < 0.20 {
                        VoxelId::DARK_RUIN_BRICK
                    } else {
                        VoxelId::RUIN_BRICK
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
            } else if !is_pier && w.abs() <= 2 {
                // Pointed Gothic/Roman arch spandrel right under the aqueduct deck
                let arch_base_y = deck_y - 11;
                let start_y = arch_base_y.max(base_y);
                let end_y = (deck_y - 1).min(base_y + CHUNK_SIZE as i64 - 1);
                for wy in start_y..=end_y {
                    let v = (wy - arch_base_y) as f32;
                    if !inside_pointed_arch(arch_u, v, 4.3, 3.0, 9.2) {
                        let rim = inside_pointed_arch(arch_u, v, 5.2, 3.0, 10.2);
                        let mat = if rim {
                            VoxelId::ANCIENT_PILLAR
                        } else {
                            VoxelId::RUIN_BRICK
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                    }
                }
            }

            if !is_outer {
                set_inside(chunk, base_x, base_y, base_z, wx, deck_y, wz, VoxelId::RUIN_BRICK);
                if is_channel_wall {
                    let p_wear = hash_f32_3(wx, deck_y + 1, wz, seed ^ 0xA00E_0202);
                    if p_wear > 0.12 {
                        set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 1, wz, VoxelId::RUIN_BRICK);
                    }
                    if p_wear > 0.36 {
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
                set_inside(chunk, base_x, base_y, base_z, wx, deck_y, wz, VoxelId::ANCIENT_PILLAR);
                set_inside(chunk, base_x, base_y, base_z, wx, deck_y - 1, wz, VoxelId::ANCIENT_PILLAR);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Structure 4: Badlands Weathered Dark Stone Monolith Pillars (Image 8!)
// Slender dark basalt/slate sentinel columns on stepped plinths across red terraces!
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_badlands_monolith_pillar(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
    rx: i64,
    rz: i64,
) {
    if base_x + CHUNK_SIZE as i64 <= cx - 3
        || base_x > cx + 3
        || base_z + CHUNK_SIZE as i64 <= cz - 3
        || base_z > cz + 3
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz);
    if ground <= SEA_LEVEL + 2 || ground > 165 {
        return;
    }

    // Prefer flat terrace shelves (not vertical step cliffs)
    let hx = evaluate_surface_height(seed, cx + 2, cz);
    let hz = evaluate_surface_height(seed, cx, cz + 2);
    if (hx - ground).abs().max((hz - ground).abs()) > 2 {
        return;
    }

    let pillar_h = 10 + (hash_f32_2(rx, rz, seed ^ 0xBAD1_9908) * 10.0) as i64;
    if base_y > ground + pillar_h + 2 || base_y + CHUNK_SIZE as i64 <= ground - 4 {
        return;
    }

    let thick_shaft = hash_f32_2(rx, rz, seed ^ 0xBAD1_AA08) > 0.65;

    // Stepped dark stone 3×3 plinth base gripping terrace surface
    for dz in -1i64..=1 {
        for dx in -1i64..=1 {
            let corner = dx.abs() == 1 && dz.abs() == 1;
            let top_plinth = if corner { ground + 1 } else { ground + 2 };
            for wy in (ground - 2)..=top_plinth {
                let mat = if wy == top_plinth {
                    VoxelId::DARK_RUIN_BRICK
                } else {
                    VoxelId::BASALT
                };
                set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
            }
        }
    }

    // Slender weathered monolith column (`2×2` or `1×1`) rising cleanly above the crimson shelf!
    for dy in 3..=pillar_h {
        let wy = ground + dy;
        if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
            continue;
        }
        let mat = if dy == pillar_h || dy % 5 == 0 {
            VoxelId::DARK_RUIN_BRICK
        } else if (dy & 1) == 0 {
            VoxelId::BASALT
        } else {
            VoxelId::SLATE
        };
        if thick_shaft && dy <= pillar_h - 3 {
            for dz in 0..=1 {
                for dx in 0..=1 {
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
                }
            }
        } else {
            set_inside(chunk, base_x, base_y, base_z, cx, wy, cz, mat);
        }
    }
}

// ---------------------------------------------------------------------------
// Structure 5: Overgrown Mossy Courtyard Temple Ruins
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
    if ground <= SEA_LEVEL + 2 || ground > 145 {
        return;
    }
    if base_y > ground + 18 || base_y + CHUNK_SIZE as i64 <= ground - 6 {
        return;
    }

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
                    if wear < 0.28 {
                        VoxelId::CHISELED_STONE
                    } else {
                        VoxelId::DARK_RUIN_BRICK
                    }
                } else if wear < 0.20 {
                    VoxelId::CRACKED_BRICKS
                } else if wear < 0.34 {
                    VoxelId::STONE_BRICKS
                } else {
                    VoxelId::RUIN_BRICK
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
        }
    }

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
        let ph = 6 + (hash_f32_2(wx, wz, seed ^ 0x3010_0103) * 9.0) as i64;
        for dy in 1..=ph {
            let mat = if dy == 1 || dy == ph {
                VoxelId::MOSS_STONE
            } else {
                VoxelId::ANCIENT_PILLAR
            };
            set_inside(chunk, base_x, base_y, base_z, wx, ground + 1 + dy, wz, mat);
        }
        if hash_f32_2(wx, wz, seed ^ 0x3010_0203) > 0.45 {
            set_inside(chunk, base_x, base_y, base_z, wx, ground + 2 + ph, wz, VoxelId::LEAVES_JUNGLE);
        }
    }

    for dx in -7..=7 {
        let wear = hash_f32_2(cx + dx, cz - 7, seed ^ 0x3010_0303);
        if wear > 0.25 {
            let mat = if wear > 0.72 {
                VoxelId::MOSS_STONE
            } else {
                VoxelId::RUIN_BRICK
            };
            set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 11, cz - 7, mat);
        }
    }

    for dz in -1..=1 {
        for dx in -1..=1 {
            set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 2, cz + dz, VoxelId::DARK_RUIN_BRICK);
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 3, cz, VoxelId::CHISELED_STONE);
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 4, cz, VoxelId::BRAZIER_FIRE);
}

// ---------------------------------------------------------------------------
// Structure 6: Desert Sandstone Obelisk Complex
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
    if ground <= SEA_LEVEL + 1 || ground > 165 {
        return;
    }
    let obelisk_h = 38i64;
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

    for &(bx, bz) in &[(-6, -6), (6, -6), (-6, 6), (6, 6)] {
        set_inside(chunk, base_x, base_y, base_z, cx + bx, ground + 2, cz + bz, VoxelId::ANCIENT_PILLAR);
        set_inside(chunk, base_x, base_y, base_z, cx + bx, ground + 3, cz + bz, VoxelId::ANCIENT_PILLAR);
        set_inside(chunk, base_x, base_y, base_z, cx + bx, ground + 4, cz + bz, VoxelId::LANTERN_WARM);
    }

    for dy in 1..=obelisk_h {
        let wy = ground + 2 + dy;
        let r: i64 = if dy <= 9 {
            2
        } else if dy <= 31 {
            1
        } else {
            0
        };
        for dz in -r..=r {
            for dx in -r..=r {
                let wear = hash_f32_3(cx + dx, wy, cz + dz, seed ^ 0x0BE1_0004);
                if dy > 20 && r >= 1 && dx.abs() == r && dz.abs() == r && wear > 0.86 {
                    continue;
                }
                let mat = if dy >= obelisk_h - 2 {
                    VoxelId::LANTERN_WARM
                } else if dy % 7 == 0 {
                    trim_mat
                } else if dy == 1 || dy == 10 {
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
// Structure 7: Alpine Signal Watchtower (up to 195m peaks!)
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
    if ground <= SEA_LEVEL + 6 || ground > 258 {
        return;
    }
    let tower_h = 28i64;
    if base_y > ground + tower_h + 6 || base_y + CHUNK_SIZE as i64 <= ground - 14 {
        return;
    }

    for dz in -5..=5 {
        for dx in -5..=5 {
            let wx = cx + dx;
            let wz = cz + dz;
            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 4).min(ground - 8);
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

    for dy in 1..=(tower_h - 4) {
        let wy = ground + dy;
        let r = 4i64;
        for dz in -r..=r {
            for dx in -r..=r {
                let is_wall = dx.abs() == r || dz.abs() == r;
                let is_corner = dx.abs() == r && dz.abs() == r;
                let is_floor = dy % 7 == 0 && dx.abs() < r && dz.abs() < r;
                let doorway = dy <= 4 && dz == r && inside_pointed_arch(dx as f32, dy as f32, 1.4, 2.0, 4.2);
                let slit = !is_corner && (dy % 7 == 3 || dy % 7 == 4) && (dx == 0 || dz == 0);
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

    let deck_y = ground + tower_h - 3;
    for dz in -5i64..=5 {
        for dx in -5i64..=5 {
            let cheb = dx.abs().max(dz.abs());
            set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y, cz + dz, VoxelId::PINE_LOG);
            if cheb == 5 {
                set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 1, cz + dz, VoxelId::DARK_RUIN_BRICK);
                if (dx + dz) & 1 == 0 {
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 2, cz + dz, VoxelId::SLATE);
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 3, cz + dz, VoxelId::SNOW);
                }
            }
        }
    }

    for dz in -1..=1 {
        for dx in -1..=1 {
            set_inside(chunk, base_x, base_y, base_z, cx + dx, deck_y + 1, cz + dz, VoxelId::BASALT);
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, deck_y + 2, cz, VoxelId::LAVA_MAGMA);
    set_inside(chunk, base_x, base_y, base_z, cx, deck_y + 3, cz, VoxelId::LANTERN_WARM);
}

// ---------------------------------------------------------------------------
// Structure 8: Overworld Aetherium Portal Shrine (`[-36, -22]`)
// Elevated marble & gold dais with cyan stained glass, gold glow runes,
// and an unmistakable 5×6 PORTAL_AETHER_FRAME + PORTAL_AETHER_CORE arch!
// ---------------------------------------------------------------------------
fn stamp_aetherium_portal_shrine(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    if base_x + CHUNK_SIZE as i64 <= cx - 10
        || base_x > cx + 10
        || base_z + CHUNK_SIZE as i64 <= cz - 10
        || base_z > cz + 10
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz).max(SEA_LEVEL + 3);
    if base_y > ground + 14 || base_y + CHUNK_SIZE as i64 <= ground - 10 {
        return;
    }

    // 1. Stepped elevated Marble & Gold Dais (`15×15` outer plinth, `11×11` upper sanctuary deck)
    for dz in -7i64..=7 {
        for dx in -7i64..=7 {
            let cheb = dx.abs().max(dz.abs());
            if dx.abs() + dz.abs() > 11 {
                continue; // Chamfered octagonal shrine dais
            }
            let wx = cx + dx;
            let wz = cz + dz;
            let top_y = if cheb <= 5 { ground + 2 } else { ground + 1 };
            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 4).min(ground - 6);

            for wy in min_y..=top_y {
                let mat = if wy < ground {
                    VoxelId::STONE_BRICKS
                } else if wy == top_y {
                    if cheb == 5 || cheb == 7 {
                        VoxelId::GOLD_TEMPLE_BRICK
                    } else if (dx == 0 || dz == 0) && (2..=4).contains(&cheb) {
                        VoxelId::GLOW_RUNE_GOLD
                    } else if cheb == 4 {
                        VoxelId::CHISELED_STONE
                    } else {
                        VoxelId::MARBLE
                    }
                } else {
                    VoxelId::MARBLE
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }

            // Clear headroom above dais
            for wy in (top_y + 1)..=(ground + 11) {
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
            }
        }
    }

    let deck_y = ground + 2;

    // 2. Four corner sun-pillars with glowing cyan stained-glass finials & warm lanterns
    for &(px, pz) in &[(-4, -4), (4, -4), (-4, 4), (4, 4)] {
        for dy in 1..=5 {
            let mat = match dy {
                1 => VoxelId::CHISELED_STONE,
                4 => VoxelId::STAINED_GLASS_CYAN,
                5 => VoxelId::GOLD_BLOCK,
                _ => VoxelId::ANCIENT_PILLAR,
            };
            set_inside(chunk, base_x, base_y, base_z, cx + px, deck_y + dy, cz + pz, mat);
        }
        set_inside(chunk, base_x, base_y, base_z, cx + px, deck_y + 6, cz + pz, VoxelId::LANTERN_WARM);
    }

    // 3. Flanking cyan stained-glass wings beside the portal arch
    for side in [-3i64, 3i64] {
        set_inside(chunk, base_x, base_y, base_z, cx + side, deck_y + 1, cz, VoxelId::GOLD_TEMPLE_BRICK);
        set_inside(chunk, base_x, base_y, base_z, cx + side, deck_y + 2, cz, VoxelId::STAINED_GLASS_CYAN);
        set_inside(chunk, base_x, base_y, base_z, cx + side, deck_y + 3, cz, VoxelId::STAINED_GLASS_CYAN);
        set_inside(chunk, base_x, base_y, base_z, cx + side, deck_y + 4, cz, VoxelId::MARBLE);
    }

    // 4. Centerpiece `5×6` Aetherium Portal Arch (`PORTAL_AETHER_FRAME` + `3×4` `PORTAL_AETHER_CORE`)
    let portal_base_y = deck_y + 1;
    for dy in 0i64..=5 {
        for dx in -2i64..=2 {
            let is_frame = dy == 0 || dy == 5 || dx.abs() == 2;
            let mat = if is_frame {
                VoxelId::PORTAL_AETHER_FRAME
            } else {
                VoxelId::PORTAL_AETHER_CORE
            };
            set_inside(chunk, base_x, base_y, base_z, cx + dx, portal_base_y + dy, cz, mat);
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, portal_base_y + 6, cz, VoxelId::GLOW_RUNE_GOLD);
    set_inside(chunk, base_x, base_y, base_z, cx - 1, portal_base_y + 6, cz, VoxelId::GOLD_TEMPLE_BRICK);
    set_inside(chunk, base_x, base_y, base_z, cx + 1, portal_base_y + 6, cz, VoxelId::GOLD_TEMPLE_BRICK);
}

// ---------------------------------------------------------------------------
// Structure 9: Overworld Umbra Portal Shrine (`[36, 38]`)
// Sunken obsidian & basalt ceremonial ring with UMBRA_CRYSTAL, BRAZIER_FIRE,
// STAINED_GLASS_VIOLET, and a 5×6 PORTAL_UMBRA_FRAME + PORTAL_UMBRA_CORE arch!
// ---------------------------------------------------------------------------
fn stamp_umbra_portal_shrine(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    if base_x + CHUNK_SIZE as i64 <= cx - 10
        || base_x > cx + 10
        || base_z + CHUNK_SIZE as i64 <= cz - 10
        || base_z > cz + 10
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz).max(SEA_LEVEL + 3);
    if base_y > ground + 14 || base_y + CHUNK_SIZE as i64 <= ground - 10 {
        return;
    }

    // 1. Sunken Obsidian & Umbra Basalt Ceremonial Ring (`radius ~7`, recessed basin at `ground - 1`)
    for dz in -7i64..=7 {
        for dx in -7i64..=7 {
            let d2 = dx * dx + dz * dz;
            if d2 > 54 {
                continue;
            }
            let wx = cx + dx;
            let wz = cz + dz;
            let is_outer_ring = d2 >= 36;
            let floor_y = if is_outer_ring { ground + 1 } else { ground };
            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 4).min(ground - 6);

            for wy in min_y..=floor_y {
                let mat = if wy < ground - 1 {
                    VoxelId::UMBRA_BASALT
                } else if is_outer_ring {
                    if ((wx + wz) & 3) == 0 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::UMBRA_BASALT
                    }
                } else if (dx == 0 || dz == 0) && (4..=25).contains(&d2) {
                    VoxelId::GLOW_RUNE_CYAN
                } else if (dx + dz) & 1 == 0 {
                    VoxelId::OBSIDIAN
                } else {
                    VoxelId::UMBRA_BASALT
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }

            // Clear headroom cleanly inside ceremonial ring
            for wy in (floor_y + 1)..=(ground + 11) {
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
            }
        }
    }

    // 2. Four corner basalt pedestals crowned with blazing `BRAZIER_FIRE` & glowing `UMBRA_CRYSTAL` shards!
    for &(px, pz) in &[(-5, -4), (5, -4), (-5, 4), (5, 4)] {
        set_inside(chunk, base_x, base_y, base_z, cx + px, ground + 2, cz + pz, VoxelId::OBSIDIAN);
        set_inside(chunk, base_x, base_y, base_z, cx + px, ground + 3, cz + pz, VoxelId::CHISELED_STONE);
        set_inside(chunk, base_x, base_y, base_z, cx + px, ground + 4, cz + pz, VoxelId::BRAZIER_FIRE);
    }
    // Flank the X sides (`±6, 0`) and frame the north/south cyan-rune approach off-axis (`±3, ±6`)
    // so the central `dx = 0` walkway straight into `PORTAL_UMBRA_CORE` stays 100% unobstructed!
    for &(qx, qz) in &[(-6, 0), (6, 0), (-3, -6), (3, -6), (-3, 6), (3, 6)] {
        set_inside(chunk, base_x, base_y, base_z, cx + qx, ground + 2, cz + qz, VoxelId::UMBRA_CRYSTAL);
        set_inside(chunk, base_x, base_y, base_z, cx + qx, ground + 3, cz + qz, VoxelId::UMBRA_CRYSTAL);
    }

    // 3. Flanking violet stained-glass obsidian fins
    for side in [-3i64, 3i64] {
        set_inside(chunk, base_x, base_y, base_z, cx + side, ground + 1, cz, VoxelId::OBSIDIAN);
        set_inside(chunk, base_x, base_y, base_z, cx + side, ground + 2, cz, VoxelId::STAINED_GLASS_VIOLET);
        set_inside(chunk, base_x, base_y, base_z, cx + side, ground + 3, cz, VoxelId::STAINED_GLASS_VIOLET);
        set_inside(chunk, base_x, base_y, base_z, cx + side, ground + 4, cz, VoxelId::UMBRA_CRYSTAL);
    }

    // 4. Centerpiece `5×6` Umbra Portal Arch (`PORTAL_UMBRA_FRAME` + `3×4` `PORTAL_UMBRA_CORE`)
    let portal_base_y = ground + 1;
    for dy in 0i64..=5 {
        for dx in -2i64..=2 {
            let is_frame = dy == 0 || dy == 5 || dx.abs() == 2;
            let mat = if is_frame {
                VoxelId::PORTAL_UMBRA_FRAME
            } else {
                VoxelId::PORTAL_UMBRA_CORE
            };
            set_inside(chunk, base_x, base_y, base_z, cx + dx, portal_base_y + dy, cz, mat);
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, portal_base_y + 6, cz, VoxelId::GLOW_RUNE_CYAN);
    set_inside(chunk, base_x, base_y, base_z, cx - 2, portal_base_y + 6, cz, VoxelId::UMBRA_CRYSTAL);
    set_inside(chunk, base_x, base_y, base_z, cx + 2, portal_base_y + 6, cz, VoxelId::UMBRA_CRYSTAL);
}

// ---------------------------------------------------------------------------
// Structure 10: Cozy Explorer's Outpost / Watchtower (`[-18, 26]`)
// Showcases the rich v4 building palette: OAK_PLANKS, BIRCH_PLANKS, COBBLESTONE,
// STONE_BRICKS, GLASS, STAINED_GLASS_AMBER, BOOKSHELF, WOOD_CRATE, CAMPFIRE, LANTERN_WARM!
// ---------------------------------------------------------------------------
fn stamp_explorers_outpost(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    if base_x + CHUNK_SIZE as i64 <= cx - 12
        || base_x > cx + 12
        || base_z + CHUNK_SIZE as i64 <= cz - 12
        || base_z > cz + 12
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz).max(SEA_LEVEL + 2);
    if base_y > ground + 18 || base_y + CHUNK_SIZE as i64 <= ground - 8 {
        return;
    }

    // 1. Stone & Cobblestone Foundation Terrace (`11×11`, `dx, dz in -5..=5`)
    //    + Sunlit Front-East Meadow Patio (`dx = 2..=8, dz = 5..=8` & east corner `dx = 5..=8, dz = 1..=4`)
    //    + Gently graded outer sunlit meadow apron (`dz = 9..=10` / `dx = 9..=10`) so slopes never bury the patio!
    for dz in -5i64..=10 {
        for dx in -5i64..=10 {
            let wx = cx + dx;
            let wz = cz + dz;
            let in_cabin_footprint = (-4..=4).contains(&dx) && (-4..=4).contains(&dz);
            let in_cabin_terrace = (-5..=5).contains(&dx) && (-5..=5).contains(&dz);
            let in_front_patio = (2..=8).contains(&dx) && (5..=8).contains(&dz);
            let in_east_patio = (5..=8).contains(&dx) && (1..=4).contains(&dz);
            let in_campfire_patio = in_front_patio || in_east_patio;

            if in_cabin_terrace || in_campfire_patio {
                let col_h = evaluate_surface_height(seed, wx, wz);
                let min_y = (col_h - 4).min(ground - 5);
                for wy in min_y..=ground {
                    let mat = if wy == ground && in_cabin_footprint {
                        if (dx + dz) & 1 == 0 {
                            VoxelId::OAK_PLANKS
                        } else {
                            VoxelId::BIRCH_PLANKS
                        }
                    } else if wy == ground && in_campfire_patio {
                        if ((wx + wz) & 1) == 0 {
                            VoxelId::COBBLESTONE
                        } else {
                            VoxelId::STONE_BRICKS
                        }
                    } else if (wx + wz + wy) % 5 == 0 {
                        VoxelId::CRACKED_BRICKS
                    } else if (wx + wz) & 1 == 0 {
                        VoxelId::COBBLESTONE
                    } else {
                        VoxelId::STONE_BRICKS
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
                // Clear air cleanly above ground floor & sunlit patio
                for wy in (ground + 1)..=(ground + 15) {
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
                }
            } else if dz >= 1 && dx >= -4 {
                // Smoothly grade any higher hillside right outside the sunlit front/east patio edge
                // so the outdoor campfire, seating & front doorway are never hidden behind a dirt bank.
                let ring_dist = (dx - 8).max(dz - 8).max(0);
                let in_front_approach = (-4..=9).contains(&dx) && (6..=10).contains(&dz);
                let in_east_apron = (9..=10).contains(&dx) && (1..=10).contains(&dz);
                if in_front_approach || in_east_apron {
                    let max_apron_y = ground + ring_dist.saturating_sub(1).min(1);
                    let col_h = evaluate_surface_height(seed, wx, wz);
                    if col_h > max_apron_y {
                        set_inside(chunk, base_x, base_y, base_z, wx, max_apron_y, wz, VoxelId::GRASS_LUSH);
                        for wy in (max_apron_y + 1)..=(col_h.max(ground + 12)) {
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
                        }
                    }
                }
            }
        }
    }

    // 2. Ground Floor Cozy Lodge (`dx, dz in -4..=4`, `dy = 1..=5`)
    for dy in 1i64..=5 {
        let wy = ground + dy;
        for dz in -4i64..=4 {
            for dx in -4i64..=4 {
                let is_wall = dx.abs() == 4 || dz.abs() == 4;
                if !is_wall {
                    continue;
                }
                let is_corner = dx.abs() == 4 && dz.abs() == 4;
                // Open front doorway facing south (+Z) toward spawn path
                let is_door = dz == 4 && dx.abs() <= 1 && dy <= 3;
                if is_door {
                    continue;
                }
                let is_window = !is_corner
                    && (dy == 2 || dy == 3)
                    && ((dz.abs() == 4 && dx.abs() == 2)
                        || (dx.abs() == 4 && dz.abs() <= 1));

                let mat = if is_corner {
                    VoxelId::OAK_LOG
                } else if dy == 1 {
                    if (dx + dz) & 1 == 0 {
                        VoxelId::COBBLESTONE
                    } else {
                        VoxelId::STONE_BRICKS
                    }
                } else if is_window {
                    VoxelId::GLASS
                } else if dy == 5 {
                    VoxelId::OAK_LOG
                } else if dy == 3 {
                    VoxelId::BIRCH_PLANKS
                } else {
                    VoxelId::OAK_PLANKS
                };
                set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
            }
        }
    }

    // Interior furnishings: bookshelves along north wall, supply crates, warm lanterns!
    for dx in -2i64..=2 {
        set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 1, cz - 3, VoxelId::BOOKSHELF);
        set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 2, cz - 3, VoxelId::BOOKSHELF);
    }
    set_inside(chunk, base_x, base_y, base_z, cx - 3, ground + 1, cz - 2, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx - 3, ground + 1, cz - 1, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx - 3, ground + 2, cz - 2, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx + 3, ground + 1, cz - 2, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 4, cz, VoxelId::LANTERN_WARM);
    // Warm porch lanterns flanking the entrance
    set_inside(chunk, base_x, base_y, base_z, cx - 2, ground + 3, cz + 5, VoxelId::LANTERN_WARM);
    set_inside(chunk, base_x, base_y, base_z, cx + 2, ground + 3, cz + 5, VoxelId::LANTERN_WARM);

    // 3. Second Floor Deck (`dy = 5`) & Watchtower Lantern Turret (`dx, dz in -3..=3`, `dy = 6..=10`)
    for dz in -4i64..=4 {
        for dx in -4i64..=4 {
            if dx.abs() < 4 && dz.abs() < 4 {
                set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 5, cz + dz, VoxelId::BIRCH_PLANKS);
            }
        }
    }
    for dy in 6i64..=10 {
        let wy = ground + dy;
        for dz in -3i64..=3 {
            for dx in -3i64..=3 {
                let is_wall = dx.abs() == 3 || dz.abs() == 3;
                if !is_wall {
                    continue;
                }
                let is_corner = dx.abs() == 3 && dz.abs() == 3;
                let is_amber_window = !is_corner && (dy == 7 || dy == 8) && (dx.abs() <= 1 || dz.abs() <= 1);
                let mat = if is_corner {
                    VoxelId::STONE_BRICKS
                } else if is_amber_window {
                    VoxelId::STAINED_GLASS_AMBER
                } else if dy == 6 {
                    VoxelId::CHISELED_STONE
                } else {
                    VoxelId::OAK_PLANKS
                };
                set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
            }
        }
    }
    // Watchtower interior beacon lantern
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 9, cz, VoxelId::LANTERN_WARM);

    // 4. Stepped Pitched Timber Roof (`dy = 11..=14`) crowned with warm signal lantern!
    for step in 0i64..=3 {
        let r = 4 - step;
        let wy = ground + 11 + step;
        for dz in -r..=r {
            for dx in -r..=r {
                if dx.abs() == r || dz.abs() == r || step == 3 {
                    let mat = if (dx + dz) & 1 == 0 {
                        VoxelId::REDWOOD_PLANKS
                    } else {
                        VoxelId::OAK_PLANKS
                    };
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
                }
            }
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 15, cz, VoxelId::LANTERN_WARM);

    // 5. Welcoming Outdoor Campfire Hearth, Log Seating, Sheltered Bookshelf & Supply Crates
    //    positioned clearly on the sunlit front-east meadow edge (`dz = +5..=+8`), never hidden behind walls!
    set_inside(chunk, base_x, base_y, base_z, cx + 5, ground + 1, cz + 6, VoxelId::CAMPFIRE);
    for &(ox, oz) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        set_inside(
            chunk,
            base_x,
            base_y,
            base_z,
            cx + 5 + ox,
            ground,
            cz + 6 + oz,
            VoxelId::COBBLESTONE,
        );
    }
    // Cozy timber seating framing the campfire without obstructing front/SE sightlines
    set_inside(chunk, base_x, base_y, base_z, cx + 6, ground + 1, cz + 4, VoxelId::OAK_LOG);
    set_inside(chunk, base_x, base_y, base_z, cx + 7, ground + 1, cz + 4, VoxelId::OAK_LOG);
    set_inside(chunk, base_x, base_y, base_z, cx + 3, ground + 1, cz + 6, VoxelId::OAK_LOG);
    // Outdoor field-journal bookshelf & supply crates tucked beside the SE wall + front porch
    set_inside(chunk, base_x, base_y, base_z, cx + 5, ground + 1, cz + 3, VoxelId::BOOKSHELF);
    set_inside(chunk, base_x, base_y, base_z, cx + 6, ground + 1, cz + 2, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx + 7, ground + 1, cz + 2, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx + 6, ground + 2, cz + 2, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx - 3, ground + 1, cz + 5, VoxelId::WOOD_CRATE);
    // Warm patio corner torch post on the far eastern edge
    set_inside(chunk, base_x, base_y, base_z, cx + 8, ground + 1, cz + 5, VoxelId::OAK_LOG);
    set_inside(chunk, base_x, base_y, base_z, cx + 8, ground + 2, cz + 5, VoxelId::TORCH_EMISSIVE);
}

// ---------------------------------------------------------------------------
// Structure 11: Grand Lakeside Stone Abbey, Bell Tower & Arched Lakeside Pier (`[-46, 86]`)
// Perched dramatically on the forested eastern bluff overlooking the Amphitheater Crater Lake!
// Features: pointed Gothic stone-brick arches & stepped buttresses, tall stained-glass lancet
// & circular rose windows, steep pitched dark slate + timber roof with exposed rafters, tall
// corner Bell Tower with warm lanterns & GLOW_RUNE_GOLD spire beacon, marble mosaic nave,
// bookshelf library, braziers/campfire cloister, and an arched stone causeway + wooden pier!
// ---------------------------------------------------------------------------
fn stamp_lakeside_stone_abbey(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
) {
    // Fast outer XZ rejection covering nave (`-14..+14`), bell tower (`-14..-6`), cloister (`+8..+13`) & pier (`-35..-13`)
    if base_x + CHUNK_SIZE as i64 <= cx - 36
        || base_x > cx + 16
        || base_z + CHUNK_SIZE as i64 <= cz - 16
        || base_z > cz + 15
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz).clamp(SEA_LEVEL + 6, SEA_LEVEL + 20);
    if base_y > ground + 38 || base_y + CHUNK_SIZE as i64 <= SEA_LEVEL - 14 {
        return;
    }

    #[inline]
    fn abbey_stone(seed: u64, wx: i64, wy: i64, wz: i64, rel_y: i64) -> VoxelId {
        let r = hash_f32_3(wx, wy, wz, seed ^ 0xABBE_5704);
        if rel_y <= 2 && r > 0.72 {
            VoxelId::COBBLESTONE
        } else if rel_y <= 3 && r < 0.14 {
            VoxelId::MOSS_STONE
        } else if r < 0.18 {
            VoxelId::CRACKED_BRICKS
        } else if r > 0.88 {
            VoxelId::CHISELED_STONE
        } else {
            VoxelId::STONE_BRICKS
        }
    }

    // --- 1. Stepped Stone Foundation Terrace, Inlaid Marble Nave Floor & Headroom Clear ---
    for dz in -14i64..=13 {
        let wz = cz + dz;
        if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
            continue;
        }
        for dx in -14i64..=14 {
            let wx = cx + dx;
            if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                continue;
            }
            let in_nave = (-12..=12).contains(&dx) && (-7..=7).contains(&dz);
            let in_terrace = (-14..=14).contains(&dx) && (-9..=9).contains(&dz);
            let in_tower = (5..=11).contains(&dx) && (-13..=-7).contains(&dz);
            let in_cloister = (-9..=9).contains(&dx) && (8..=13).contains(&dz);

            if !(in_terrace || in_tower || in_cloister) {
                continue;
            }

            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 4).min(ground - 6).max(base_y);
            let max_found_y = ground.min(base_y + CHUNK_SIZE as i64 - 1);

            for wy in min_y..=max_found_y {
                let mat = if wy == ground && in_nave && dx.abs() < 12 && dz.abs() < 7 {
                    // Luminous Marble & Chiseled Stone Nave Mosaic + Golden Aisle Runner
                    if dz == 0 && (-10..=9).contains(&dx) {
                        if dx % 3 == 0 {
                            VoxelId::GLOW_RUNE_GOLD
                        } else {
                            VoxelId::GOLD_TEMPLE_BRICK
                        }
                    } else if dz.abs() == 1 && (-10..=9).contains(&dx) {
                        VoxelId::CHISELED_STONE
                    } else if (dx + dz) & 1 == 0 {
                        VoxelId::MARBLE
                    } else {
                        VoxelId::STONE_BRICKS
                    }
                } else if wy == ground && in_cloister {
                    if dz == 13 || dx.abs() == 9 {
                        VoxelId::CHISELED_STONE
                    } else if (dx + dz) & 1 == 0 {
                        VoxelId::MARBLE
                    } else {
                        VoxelId::COBBLESTONE
                    }
                } else if wy == ground {
                    if (dx + dz) & 1 == 0 {
                        VoxelId::STONE_BRICKS
                    } else {
                        VoxelId::COBBLESTONE
                    }
                } else {
                    abbey_stone(seed, wx, wy, wz, (wy - ground).max(0))
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }

            // Clear headroom cleanly so hillside terrain never invades the nave, terrace or cloister
            let clear_top = if in_tower { ground + 34 } else { ground + 21 };
            let cy0 = (ground + 1).max(base_y);
            let cy1 = clear_top.min(base_y + CHUNK_SIZE as i64 - 1);
            for wy in cy0..=cy1 {
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
            }
        }
    }

    // --- 2. Gothic Nave Walls, Stepped Buttresses, Pointed Lancet Windows & West Rose Window ---
    for dy in 1i64..=19 {
        let wy = ground + dy;
        if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
            continue;
        }
        for dz in -9i64..=9 {
            let wz = cz + dz;
            if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                continue;
            }
            for dx in -12i64..=12 {
                let wx = cx + dx;
                if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
                    continue;
                }

                let adx = dx.abs();
                let adz = dz.abs();

                // Stepped external Gothic buttresses every 4 blocks along north & south flanks
                let is_buttress_x = dx % 4 == 0;
                if adz == 8 && is_buttress_x && dy <= 11 {
                    let mat = if dy == 1 || dy == 6 || dy == 11 {
                        VoxelId::CHISELED_STONE
                    } else if dy % 3 == 0 {
                        VoxelId::ANCIENT_PILLAR
                    } else {
                        abbey_stone(seed, wx, wy, wz, dy)
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                    continue;
                }
                if adz == 9 && is_buttress_x && dy <= 6 {
                    let mat = if dy == 6 {
                        VoxelId::CHISELED_STONE
                    } else {
                        VoxelId::COBBLESTONE
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                    continue;
                }

                // Main Nave Perimeter Walls (`dx = ±12` or `dz = ±7`)
                let on_ns_wall = adz == 7 && adx <= 12;
                let on_ew_wall = adx == 12 && adz <= 7;
                if !(on_ns_wall || on_ew_wall) {
                    continue;
                }

                // Gable roof height profile (`dy <= 12` on N/S walls, rising to `20 - adz` on E/W gables)
                let wall_limit = if on_ew_wall { 19 - adz } else { 12 };
                if dy > wall_limit {
                    continue;
                }

                // Corner & bay piers (`ANCIENT_PILLAR`)
                let is_pier = (adx == 12 && adz == 7) || (on_ns_wall && dx % 4 == 0);

                // West Facade (`dx = -12`, facing Amphitheater Crater Lake!):
                // Soaring pointed Gothic portal (`dy = 1..=6`) + Grand Circular Rose Window (`dy = 9..=15`)!
                if dx == -12 {
                    if inside_pointed_arch(dz as f32, (dy - 1) as f32, 2.35, 3.2, 5.8) {
                        continue; // Open pointed West portal!
                    }
                    // Circular Stained-Glass Rose Window centered at (dz=0, dy=12)
                    let r_sq = dz * dz + (dy - 12) * (dy - 12);
                    if r_sq <= 9 {
                        let mat = if r_sq <= 1 {
                            VoxelId::STAINED_GLASS_AMBER
                        } else if dz == 0 || dy == 12 {
                            VoxelId::STAINED_GLASS_CYAN
                        } else if r_sq <= 5 {
                            VoxelId::STAINED_GLASS_AMBER
                        } else {
                            VoxelId::GLASS
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                        continue;
                    }
                    if r_sq <= 13 {
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::CHISELED_STONE);
                        continue;
                    }
                }

                // East Sanctuary Apse (`dx = +12`): Triple Pointed Stained-Glass Lancet Windows!
                if dx == 12 {
                    let in_center_lancet =
                        inside_pointed_arch(dz as f32, (dy - 3) as f32, 1.45, 6.2, 10.2);
                    let in_side_lancet =
                        inside_pointed_arch((adz - 4) as f32, (dy - 3) as f32, 1.15, 4.2, 7.2);
                    if in_center_lancet {
                        let mat = if dz == 0 && (dy % 2 == 0) {
                            VoxelId::STAINED_GLASS_AMBER
                        } else {
                            VoxelId::STAINED_GLASS_CYAN
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                        continue;
                    }
                    if in_side_lancet {
                        let mat = if dy >= 7 {
                            VoxelId::STAINED_GLASS_AMBER
                        } else {
                            VoxelId::GLASS
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                        continue;
                    }
                }

                // South Wall Cloister Arch Doorway (`dz = 7, dx = -1..=1, dy = 1..=4`)
                if dz == 7 && inside_pointed_arch(dx as f32, (dy - 1) as f32, 1.35, 2.2, 4.1) {
                    continue;
                }

                // North & South Nave Pointed Stained-Glass Lancet Windows (`dx` centered at ±2, ±6, ±10)
                if on_ns_wall && !is_pier {
                    // Skip lancets where Bell Tower meets North wall (`dz = -7, dx ∈ 5..=11`)
                    let behind_tower = dz == -7 && (5..=11).contains(&dx);
                    if !behind_tower {
                        let bay_center = ((dx + 12) / 4) * 4 - 10;
                        let u = (dx - bay_center) as f32;
                        if inside_pointed_arch(u, (dy - 3) as f32, 1.25, 4.2, 7.2) {
                            let is_amber = ((bay_center / 4) & 1) == 0;
                            let mat = if dy >= 7 || u.abs() < 0.5 {
                                if is_amber {
                                    VoxelId::STAINED_GLASS_AMBER
                                } else {
                                    VoxelId::STAINED_GLASS_CYAN
                                }
                            } else {
                                VoxelId::GLASS
                            };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                            continue;
                        }
                    }
                }

                let mat = if is_pier {
                    if dy == 1 || dy == 6 || dy == 12 {
                        VoxelId::CHISELED_STONE
                    } else {
                        VoxelId::ANCIENT_PILLAR
                    }
                } else if dy == 1 || dy == 12 {
                    VoxelId::CHISELED_STONE
                } else {
                    abbey_stone(seed, wx, wy, wz, dy)
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
        }
    }

    // --- 3. Steep Pitched Dark Slate & Warm Timber Roof + Exposed Interior Timber Rafters ---
    for dz in -8i64..=8 {
        let adz = dz.abs();
        let roof_dy = 20 - adz; // Steep 45° gable: eaves at dy=12 (adz=8), soaring ridge at dy=20 (dz=0)
        for dx in -13i64..=13 {
            let wx = cx + dx;
            let wz = cz + dz;
            let is_gable_eave = dx.abs() == 13 || adz == 8;
            let is_truss = dx.abs() <= 11 && dx % 4 == 0;
            let roof_mat = if dz == 0 {
                if dx % 4 == 0 {
                    VoxelId::GOLD_TEMPLE_BRICK
                } else {
                    VoxelId::CHISELED_STONE
                }
            } else if is_gable_eave || dx % 4 == 0 || ((dx + dz) & 1 == 0) {
                VoxelId::SLATE
            } else {
                VoxelId::REDWOOD_PLANKS
            };
            set_inside(chunk, base_x, base_y, base_z, wx, ground + roof_dy, wz, roof_mat);

            // Exposed interior timber rafters & tie-beams every 4 blocks inside the vaulted nave!
            if is_truss && adz <= 6 {
                // Horizontal oak tie-beam at dy = 12
                set_inside(chunk, base_x, base_y, base_z, wx, ground + 12, wz, VoxelId::OAK_LOG);
                // Diagonal timber rafter directly under the slate pitch
                if roof_dy > 13 {
                    set_inside(
                        chunk,
                        base_x,
                        base_y,
                        base_z,
                        wx,
                        ground + roof_dy - 1,
                        wz,
                        VoxelId::OAK_PLANKS,
                    );
                }
                // Central king-post & suspended warm nave chandelier lantern!
                if dz == 0 {
                    for ky in 13..roof_dy {
                        set_inside(chunk, base_x, base_y, base_z, wx, ground + ky, wz, VoxelId::OAK_LOG);
                    }
                    set_inside(chunk, base_x, base_y, base_z, wx, ground + 11, wz, VoxelId::OAK_LOG);
                    set_inside(chunk, base_x, base_y, base_z, wx, ground + 10, wz, VoxelId::LANTERN_WARM);
                }
            }
        }
    }
    // West & East roof gable golden cross/spire finials
    for gx in [-13i64, 13i64] {
        set_inside(chunk, base_x, base_y, base_z, cx + gx, ground + 21, cz, VoxelId::CHISELED_STONE);
        set_inside(chunk, base_x, base_y, base_z, cx + gx, ground + 22, cz, VoxelId::GOLD_TEMPLE_BRICK);
        set_inside(chunk, base_x, base_y, base_z, cx + gx, ground + 23, cz, VoxelId::GLOW_RUNE_GOLD);
    }

    // --- 4. Tall Corner Bell Tower (`dx ∈ 5..=11, dz ∈ -13..=-7`, centered at `(cx+8, cz-10)`, 35m tall!) ---
    let tcx = cx + 8;
    let tcz = cz - 10;
    for dy in 1i64..=36 {
        let wy = ground + dy;
        if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
            continue;
        }
        if dy <= 28 {
            // Tower shaft (`1..=21`) + open pointed-arch Belfry (`22..=28`)
            for tz in -3i64..=3 {
                for tx in -3i64..=3 {
                    let atx = tx.abs();
                    let atz = tz.abs();
                    let on_wall = atx == 3 || atz == 3;
                    let is_corner = atx == 3 && atz == 3;
                    let wx = tcx + tx;
                    let wz = tcz + tz;

                    if !on_wall {
                        // Timber landing decks & belfry floor
                        if matches!(dy, 8 | 15 | 22) {
                            let floor_mat = if dy == 22 {
                                VoxelId::STONE_BRICKS
                            } else {
                                VoxelId::OAK_PLANKS
                            };
                            set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, floor_mat);
                        }
                        continue;
                    }

                    // Ground-level arched entry connecting tower into the nave (`tz = 3, tx ∈ -1..=1, dy = 1..=4`)
                    if tz == 3 && inside_pointed_arch(tx as f32, (dy - 1) as f32, 1.25, 2.0, 3.8) {
                        continue;
                    }

                    // Open pointed Gothic belfry arches on all 4 sides (`dy = 23..=27`)
                    if (23..=27).contains(&dy) {
                        let face_u = if atx == 3 { tz } else { tx };
                        if inside_pointed_arch(face_u as f32, (dy - 23) as f32, 1.55, 2.4, 4.6) {
                            continue;
                        }
                    }

                    // Tall stained-glass amber lancet slits on upper tower shaft
                    if !is_corner && (atx == 0 || atz == 0) && ((10..=13).contains(&dy) || (17..=20).contains(&dy)) {
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::STAINED_GLASS_AMBER);
                        continue;
                    }

                    let mat = if dy == 28 {
                        if is_corner || (tx + tz) & 1 == 0 {
                            VoxelId::GOLD_TEMPLE_BRICK
                        } else {
                            VoxelId::CHISELED_STONE
                        }
                    } else if is_corner {
                        if dy % 7 == 0 {
                            VoxelId::CHISELED_STONE
                        } else {
                            VoxelId::ANCIENT_PILLAR
                        }
                    } else if dy == 1 || dy == 14 || dy == 21 {
                        VoxelId::CHISELED_STONE
                    } else {
                        abbey_stone(seed, wx, wy, wz, dy)
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
            }

            // Belfry golden bell, timber yoke & warm corner lanterns (`dy = 23..=27`)
            if dy == 23 {
                for &(lx, lz) in &[(-2, -2), (2, -2), (-2, 2), (2, 2)] {
                    set_inside(chunk, base_x, base_y, base_z, tcx + lx, wy, tcz + lz, VoxelId::LANTERN_WARM);
                }
            } else if dy == 25 {
                for bz in -1i64..=1 {
                    for bx in -1i64..=1 {
                        if bx.abs() + bz.abs() <= 1 {
                            set_inside(chunk, base_x, base_y, base_z, tcx + bx, wy, tcz + bz, VoxelId::GOLD_BLOCK);
                        }
                    }
                }
            } else if dy == 26 {
                set_inside(chunk, base_x, base_y, base_z, tcx, wy, tcz, VoxelId::COPPER_BLOCK);
            } else if dy == 27 {
                for tx in -2..=2 {
                    set_inside(chunk, base_x, base_y, base_z, tcx + tx, wy, tcz, VoxelId::OAK_LOG);
                }
            }
        } else {
            // Steep Pyramidal Dark Slate Spire (`dy = 29..=34`) + Golden Finial & GLOW_RUNE_GOLD Beacon (`35..=36`)!
            let spire_step = dy - 29;
            let rad = match spire_step {
                0 | 1 => 3i64,
                2 | 3 => 2,
                4 | 5 => 1,
                _ => 0,
            };
            if spire_step <= 5 {
                for tz in -rad..=rad {
                    for tx in -rad..=rad {
                        if tx.abs() == rad || tz.abs() == rad || rad == 0 {
                            let is_rib = tx.abs() == rad && tz.abs() == rad;
                            let mat = if is_rib && (spire_step & 1 == 0) {
                                VoxelId::GOLD_TEMPLE_BRICK
                            } else {
                                VoxelId::SLATE
                            };
                            set_inside(chunk, base_x, base_y, base_z, tcx + tx, wy, tcz + tz, mat);
                        }
                    }
                }
            } else if spire_step == 6 {
                set_inside(chunk, base_x, base_y, base_z, tcx, wy, tcz, VoxelId::GOLD_TEMPLE_BRICK);
            } else {
                set_inside(chunk, base_x, base_y, base_z, tcx, wy, tcz, VoxelId::GLOW_RUNE_GOLD);
            }
        }
    }

    // --- 5. South Pointed-Arch Cloister Gallery & Warm Courtyard Hearth (`dx ∈ -8..=8, dz ∈ 8..=12`) ---
    for dy in 1i64..=6 {
        let wy = ground + dy;
        for dx in -8i64..=8 {
            // South cloister arcade wall (`dz = 12`) with rhythmic open pointed arches every 4 blocks
            let is_col = dx % 4 == 0;
            if is_col {
                let mat = if dy == 1 || dy == 6 {
                    VoxelId::CHISELED_STONE
                } else {
                    VoxelId::ANCIENT_PILLAR
                };
                set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + 12, mat);
            } else {
                let bay_c = ((dx + 8) / 4) * 4 - 6;
                let u = (dx - bay_c) as f32;
                if !inside_pointed_arch(u, (dy - 1) as f32, 1.5, 2.6, 4.8) {
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + 12, VoxelId::STONE_BRICKS);
                }
            }
        }
        // West & East cloister return arches (`dx = ±8, dz = 8..=11`)
        for side_x in [-8i64, 8i64] {
            for dz in 8i64..=11 {
                if !inside_pointed_arch(dz as f32 - 9.5, (dy - 1) as f32, 1.4, 2.5, 4.6) {
                    set_inside(chunk, base_x, base_y, base_z, cx + side_x, wy, cz + dz, VoxelId::STONE_BRICKS);
                }
            }
        }
    }
    // Sloped lean-to timber & slate cloister roof (`dz = 8..=12`)
    for dz in 8i64..=12 {
        let roof_dy = if dz <= 9 { 8 } else if dz <= 11 { 7 } else { 6 };
        for dx in -9i64..=9 {
            let mat = if dz == 12 || dx.abs() == 9 || (dx % 4 == 0) {
                VoxelId::SLATE
            } else {
                VoxelId::REDWOOD_PLANKS
            };
            set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + roof_dy, cz + dz, mat);
        }
    }
    // Cloister hearth campfire, warm lanterns & scriptorium bookshelves
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 1, cz + 10, VoxelId::CAMPFIRE);
    for lx in [-6i64, 6i64] {
        set_inside(chunk, base_x, base_y, base_z, cx + lx, ground + 5, cz + 10, VoxelId::LANTERN_WARM);
    }

    // --- 6. Furnished Abbey Nave, Sanctuary Altar, Bookshelf Library Walls & Braziers ---
    // Sanctuary stepped marble altar dais (`dx = 7..=10, dz = -3..=3`)
    for dz in -3i64..=3 {
        for dx in 7i64..=10 {
            let mat = if dx == 9 && dz.abs() <= 1 {
                VoxelId::GOLD_TEMPLE_BRICK
            } else {
                VoxelId::MARBLE
            };
            set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + 1, cz + dz, mat);
        }
    }
    // Ceremonial altar table + flanking blazing braziers
    for dz in -1i64..=1 {
        set_inside(chunk, base_x, base_y, base_z, cx + 9, ground + 2, cz + dz, VoxelId::CHISELED_STONE);
    }
    set_inside(chunk, base_x, base_y, base_z, cx + 9, ground + 3, cz, VoxelId::LANTERN_WARM);
    for bz in [-3i64, 3i64] {
        set_inside(chunk, base_x, base_y, base_z, cx + 8, ground + 2, cz + bz, VoxelId::CHISELED_STONE);
        set_inside(chunk, base_x, base_y, base_z, cx + 8, ground + 3, cz + bz, VoxelId::BRAZIER_FIRE);
    }
    // West portal welcome braziers & warm flanking lanterns overlooking the lake!
    for bz in [-4i64, 4i64] {
        set_inside(chunk, base_x, base_y, base_z, cx - 13, ground + 1, cz + bz, VoxelId::CHISELED_STONE);
        set_inside(chunk, base_x, base_y, base_z, cx - 13, ground + 2, cz + bz, VoxelId::BRAZIER_FIRE);
        set_inside(chunk, base_x, base_y, base_z, cx - 13, ground + 4, cz + bz.signum() * 3, VoxelId::LANTERN_WARM);
    }
    // Abbey library BOOKSHELF walls lining the north nave bays (`dz = -6`)
    for &(bx_s, bx_e) in &[(-9i64, -5i64), (-3, 0), (1, 4)] {
        for dx in bx_s..=bx_e {
            for dy in 1i64..=3 {
                set_inside(chunk, base_x, base_y, base_z, cx + dx, ground + dy, cz - 6, VoxelId::BOOKSHELF);
            }
        }
    }
    // Oak nave pews along both sides of the golden aisle
    for px in [-7i64, -4, -1, 2, 5] {
        for dz in -4i64..=-2 {
            set_inside(chunk, base_x, base_y, base_z, cx + px, ground + 1, cz + dz, VoxelId::OAK_PLANKS);
        }
        for dz in 2i64..=4 {
            set_inside(chunk, base_x, base_y, base_z, cx + px, ground + 1, cz + dz, VoxelId::OAK_PLANKS);
        }
    }
    // Provision supply crates in SW nave alcove & cloister
    set_inside(chunk, base_x, base_y, base_z, cx - 10, ground + 1, cz + 5, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx - 9, ground + 1, cz + 5, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx - 10, ground + 2, cz + 5, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx - 7, ground + 1, cz + 9, VoxelId::WOOD_CRATE);

    // --- 7. Graceful Arched Stone Causeway (`dx = -13..-22`) & Wooden Lakeside Pier (`dx = -23..-34`) ---
    // Descends westward from the Abbey's West Portal straight into the turquoise Amphitheater Crater Lake!
    let pier_y = SEA_LEVEL + 1;
    for dx in -34i64..=-13 {
        let wx = cx + dx;
        if wx < base_x || wx >= base_x + CHUNK_SIZE as i64 {
            continue;
        }
        let is_stone_causeway = dx >= -22;
        let is_dock_head = dx <= -30;
        let half_w = if is_dock_head { 3i64 } else { 2i64 };

        let deck_y = if is_stone_causeway {
            let t = ((-dx - 13) as f32 / 10.0).clamp(0.0, 1.0);
            lerp(ground as f32, pier_y as f32, t).round() as i64
        } else {
            pier_y
        };

        for dz in -half_w..=half_w {
            let wz = cz + dz;
            if wz < base_z || wz >= base_z + CHUNK_SIZE as i64 {
                continue;
            }
            let is_edge = dz.abs() == half_w;
            let col_h = evaluate_surface_height(seed, wx, wz);

            // Clear headroom above causeway/pier deck
            for wy in (deck_y + 1)..=(deck_y + 7) {
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
            }

            if is_stone_causeway {
                // Descending arched stone-brick causeway with a carved pointed Gothic arch underneath!
                let deck_mat = if is_edge {
                    VoxelId::CHISELED_STONE
                } else if (dx + dz) & 1 == 0 {
                    VoxelId::STONE_BRICKS
                } else {
                    VoxelId::COBBLESTONE
                };
                set_inside(chunk, base_x, base_y, base_z, wx, deck_y, wz, deck_mat);

                // Pointed stone arch span centered at dx = -18 (`-20..=-16`)
                let arch_u = (dx + 18) as f32;
                let y0 = (col_h - 3).min(SEA_LEVEL - 2).max(base_y);
                let y1 = (deck_y - 1).min(base_y + CHUNK_SIZE as i64 - 1);
                for wy in y0..=y1 {
                    let v = (wy - (SEA_LEVEL - 1)) as f32;
                    let carved = (-20..=-16).contains(&dx)
                        && dz.abs() <= 1
                        && inside_pointed_arch(arch_u, v, 2.2, 1.8, (deck_y - SEA_LEVEL).max(3) as f32);
                    if !carved {
                        let mat = if is_edge && wy == deck_y - 1 {
                            VoxelId::ANCIENT_PILLAR
                        } else {
                            abbey_stone(seed, wx, wy, wz, (wy - SEA_LEVEL).max(0))
                        };
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                    }
                }

                // Low stone parapet & warm causeway lamp posts
                if is_edge && (dx % 3 == 0) {
                    set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 1, wz, VoxelId::CHISELED_STONE);
                    if dx == -15 || dx == -21 {
                        set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 2, wz, VoxelId::LANTERN_WARM);
                    }
                }
            } else {
                // Graceful wooden lakeside pier floating cleanly above crystal turquoise water!
                let plank_mat = if is_edge || dx == -34 {
                    VoxelId::REDWOOD_PLANKS
                } else if (dx & 1) == 0 {
                    VoxelId::OAK_PLANKS
                } else {
                    VoxelId::BIRCH_PLANKS
                };
                set_inside(chunk, base_x, base_y, base_z, wx, deck_y, wz, plank_mat);

                // Timber OAK_LOG pilings driven solidly into the white-sand lakebed every 3 blocks
                let is_piling = is_edge && (dx == -24 || dx == -27 || dx == -30 || dx == -34);
                if is_piling {
                    let y0 = (col_h - 3).max(base_y);
                    let y1 = (deck_y + 1).min(base_y + CHUNK_SIZE as i64 - 1);
                    for wy in y0..=y1 {
                        set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::OAK_LOG);
                    }
                    if dx == -34 {
                        set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 2, wz, VoxelId::OAK_LOG);
                        set_inside(chunk, base_x, base_y, base_z, wx, deck_y + 3, wz, VoxelId::LANTERN_WARM);
                    }
                }
            }
        }
    }
    // Dockside supply crates waiting on the lakeside landing head
    set_inside(chunk, base_x, base_y, base_z, cx - 32, pier_y + 1, cz + 2, VoxelId::WOOD_CRATE);
    set_inside(chunk, base_x, base_y, base_z, cx - 31, pier_y + 1, cz + 2, VoxelId::WOOD_CRATE);
}

// ---------------------------------------------------------------------------
// Structure 12: Weathered Mossy Standing-Arch Ruin & Wayshrine (Ref Photo 3!)
// Compact overgrown stone pointed-arch silhouette nestled across meadows & birch groves.
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn stamp_standing_arch_ruin(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cx: i64,
    cz: i64,
    along_x: bool,
) {
    if base_x + CHUNK_SIZE as i64 <= cx - 7
        || base_x > cx + 7
        || base_z + CHUNK_SIZE as i64 <= cz - 7
        || base_z > cz + 7
    {
        return;
    }

    let ground = evaluate_surface_height(seed, cx, cz);
    if ground <= SEA_LEVEL + 2 || ground > 148 {
        return;
    }
    let arch_h = 9i64;
    if base_y > ground + arch_h + 4 || base_y + CHUNK_SIZE as i64 <= ground - 5 {
        return;
    }

    // 1. Weathered flagstone hearth / threshold paving (`5×5` worn mossy paving stones)
    for dz in -3i64..=3 {
        for dx in -3i64..=3 {
            if dx.abs() == 3 && dz.abs() == 3 {
                continue;
            }
            let wx = cx + dx;
            let wz = cz + dz;
            let wear = hash_f32_2(wx, wz, seed ^ 0xA2C4_1001);
            if dx.abs().max(dz.abs()) == 3 && wear > 0.52 {
                continue;
            }
            let col_h = evaluate_surface_height(seed, wx, wz);
            let min_y = (col_h - 3).min(ground - 3);
            for wy in min_y..=ground {
                let mat = if wear > 0.56 {
                    VoxelId::MOSS_STONE
                } else if wear < 0.22 {
                    VoxelId::CRACKED_BRICKS
                } else if (wx + wz) & 1 == 0 {
                    VoxelId::RUIN_BRICK
                } else {
                    VoxelId::STONE_BRICKS
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
            // Clear small headroom right inside arch threshold
            for wy in (ground + 1)..=(ground + 7) {
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
            }
        }
    }

    // 2. Standing Pointed Gothic Stone Arch (`u ∈ -3..=3`, thickness `t ∈ -1..=0`, `dy = 1..=9`)
    for u in -3i64..=3 {
        for thick in -1i64..=0 {
            let (wx, wz) = if along_x {
                (cx + u, cz + thick)
            } else {
                (cx + thick, cz + u)
            };
            let top_wear = (hash_f32_2(wx, wz, seed ^ 0xA2C4_2002) * 2.6) as i64;
            let local_top = if u.abs() == 3 {
                arch_h - top_wear
            } else {
                arch_h - (top_wear / 2)
            };
            for dy in 1..=local_top {
                if inside_pointed_arch(u as f32, (dy - 1) as f32, 1.85, 3.0, 5.8) {
                    continue;
                }
                let wy = ground + dy;
                let w = hash_f32_3(wx, wy, wz, seed ^ 0xA2C4_3003);
                // Broken weathered notches along the crumbling crown
                if dy == local_top && u.abs() >= 2 && w > 0.65 {
                    continue;
                }
                let mat = if dy == 1 || (dy == local_top && w > 0.35) {
                    VoxelId::MOSS_STONE
                } else if u.abs() == 3 && (dy == 3 || dy == 5) {
                    VoxelId::ANCIENT_PILLAR
                } else if dy == 6 && u == 0 {
                    VoxelId::CHISELED_STONE
                } else if w < 0.24 {
                    VoxelId::CRACKED_BRICKS
                } else if w < 0.56 {
                    VoxelId::RUIN_BRICK
                } else {
                    VoxelId::STONE_BRICKS
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }
            // Occasional mossy leaf tuft clinging to the ruined arch crown
            if u.abs() <= 1 && thick == 0 && hash_f32_2(wx, wz, seed ^ 0xA2C4_4004) > 0.45 {
                set_inside(chunk, base_x, base_y, base_z, wx, ground + local_top + 1, wz, VoxelId::LEAVES_OAK);
            }
        }
    }

    // 3. Tumbled fallen keystone / mossy stone blocks resting nearby + quiet wayshrine lantern
    let (fx1, fz1) = if along_x { (cx - 4, cz + 2) } else { (cx + 2, cz - 4) };
    let (fx2, fz2) = if along_x { (cx + 4, cz - 2) } else { (cx - 2, cz + 4) };
    set_inside(chunk, base_x, base_y, base_z, fx1, ground + 1, fz1, VoxelId::MOSS_STONE);
    set_inside(chunk, base_x, base_y, base_z, fx1 + 1, ground + 1, fz1, VoxelId::RUIN_BRICK);
    set_inside(chunk, base_x, base_y, base_z, fx2, ground + 1, fz2, VoxelId::CRACKED_BRICKS);
    if hash_f32_2(cx, cz, seed ^ 0xA2C4_5005) > 0.35 {
        let (lx, lz) = if along_x { (cx + 2, cz + 1) } else { (cx + 1, cz + 2) };
        set_inside(chunk, base_x, base_y, base_z, lx, ground + 1, lz, VoxelId::CHISELED_STONE);
        set_inside(chunk, base_x, base_y, base_z, lx, ground + 2, lz, VoxelId::LANTERN_WARM);
    }
}
