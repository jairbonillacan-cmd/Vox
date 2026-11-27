//! Dimension 1: **Aetherium** — Floating Sky Islands (`Y = -64..+256`, `cy = -1..=3`, `gravity_scale = 0.65`).
//!
//! Features:
//! - Multi-tier sculptural floating sky islands (`y = 48..195`) with open sky gaps between them
//!   and a grand central sanctuary island near `(0, 96, 0)` framed by dramatic hero neighbor isles.
//! - Tapered rocky undersides (`AETHER_STONE`, `MARBLE`, `LIMESTONE`) with hanging `AMETHYST_CRYSTAL`
//!   stalactite roots and drifting `GLOW_RUNE_GOLD` accents.
//! - Lush `AETHER_GRASS` plateaus carpeted with wildflowers & slender luminous branching Aether trees
//!   (`AETHER_LOG` + `AETHER_LEAVES` + occasional `LEAVES_GOLD`).
//! - Cascading turquoise sky waterfalls pouring off high island springs straight into the cloud sea.
//! - Graceful billowing `CLOUD_SOLID` banks at `y = 12..28` plus walkable cloud stepping-stone arcs.
//! - Sunlit Golden Sun-Temple (`MARBLE`, `GOLD_TEMPLE_BRICK`, `GOLD_BLOCK`, `CHISELED_STONE`,
//!   `ANCIENT_PILLAR`, `STAINED_GLASS_CYAN`, `STAINED_GLASS_AMBER`, `GLOW_RUNE_GOLD`, `LANTERN_WARM`)
//!   housing an active **Aetherium Return Portal** (`PORTAL_AETHER_FRAME` + `PORTAL_AETHER_CORE`).
//! - Accelerated with 8-column `wide::f32x8` SIMD noise batches (`for lx in (0..64).step_by(8)`).

use glam::Vec3;
use vox_core::ChunkPos;
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};
use wide::f32x8;

use crate::noise::{
    fbm_2d, fbm_2d_x8, hash2, hash_f32_2, hash_f32_3, lerp, ridged_2d, ridged_2d_x8, simplex_2d,
    simplex_2d_x8, smoothstep,
};

pub const AETHERIUM_MIN_Y: i64 = -64;
pub const AETHERIUM_MAX_Y: i64 = 256;

/// Center of the Golden Sun-Temple and Aetherium Return Portal on the Central Sanctuary Island.
pub const AETHERIUM_SUN_TEMPLE_POS: [i64; 2] = [18, -12];
/// Guaranteed scenic spawn horizontal position looking northeast toward the Sun-Temple,
/// floating waterfall spire, and cloud sea.
pub const AETHERIUM_SPAWN_XZ: [i64; 2] = [-10, 14];

const CLOUD_MIN_Y: i64 = 12;
const CLOUD_MAX_Y: i64 = 28;

#[derive(Debug, Clone, Copy)]
struct SkyIsland {
    cx: f32,
    cy: f32,
    cz: f32,
    rx: f32,
    rz: f32,
    top_thick: f32,
    root_depth: f32,
    has_waterfall: bool,
    spill_angle: f32,
    has_shrine: bool,
    is_central: bool,
    id: u64,
}

impl SkyIsland {
    /// Conservative vertical extent check `[min_y, max_y_excl)` including hanging crystal roots,
    /// cascading waterfalls, Aether trees, shrines, and nearby cloud-walk bridges.
    #[inline]
    fn overlaps_y_band(&self, min_y: i64, max_y_excl: i64) -> bool {
        let lo = if self.has_waterfall {
            16
        } else {
            (self.cy - self.root_depth - 42.0).floor() as i64
        };
        let hi = (self.cy + self.top_thick + 28.0).ceil() as i64;
        hi >= min_y && lo < max_y_excl
    }
}

#[derive(Debug, Clone, Copy)]
struct CloudArc {
    start: [f32; 3],
    end: [f32; 3],
    arc_lift: f32,
    stones: usize,
}

const HERO_ISLANDS: [SkyIsland; 6] = [
    // 0. Grand Central Sanctuary Island: lush plateau around y = 96..101 holding Spawn & Sun-Temple!
    SkyIsland {
        cx: 4.0,
        cy: 96.0,
        cz: 0.0,
        rx: 35.0,
        rz: 33.0,
        top_thick: 4.8,
        root_depth: 36.0,
        has_waterfall: false,
        spill_angle: 0.0,
        has_shrine: false,
        is_central: true,
        id: 0xAE74_0000_0001,
    },
    // 1. High Waterfall Spire Isle (NW vista from spawn — turquoise cascade pouring into clouds!)
    SkyIsland {
        cx: -38.0,
        cy: 140.0,
        cz: -46.0,
        rx: 22.0,
        rz: 20.0,
        top_thick: 4.6,
        root_depth: 36.0,
        has_waterfall: true,
        spill_angle: 0.78, // +X, +Z cliff face directly facing spawn!
        has_shrine: false,
        is_central: false,
        id: 0xAE74_0000_0002,
    },
    // 2. Eastern Sunlit Arch Isle (E/NE vista with waterfall + cloud-walk bridge!)
    SkyIsland {
        cx: 66.0,
        cy: 118.0,
        cz: -36.0,
        rx: 24.0,
        rz: 21.0,
        top_thick: 4.5,
        root_depth: 32.0,
        has_waterfall: true,
        spill_angle: 2.55, // -X, +Z cliff face visible from spawn & temple!
        has_shrine: true,
        is_central: false,
        id: 0xAE74_0000_0003,
    },
    // 3. Soaring Crown Spire Isle (far NE high sky silhouette at y ~ 170!)
    SkyIsland {
        cx: 40.0,
        cy: 168.0,
        cz: -82.0,
        rx: 18.0,
        rz: 17.0,
        top_thick: 4.2,
        root_depth: 40.0,
        has_waterfall: true,
        spill_angle: 1.95,
        has_shrine: false,
        is_central: false,
        id: 0xAE74_0000_0004,
    },
    // 4. Southwest Cloud-Walk Isle (linked by walkable cloud stepping stones!)
    SkyIsland {
        cx: -56.0,
        cy: 80.0,
        cz: 34.0,
        rx: 20.0,
        rz: 19.0,
        top_thick: 4.0,
        root_depth: 26.0,
        has_waterfall: false,
        spill_angle: 0.0,
        has_shrine: true,
        is_central: false,
        id: 0xAE74_0000_0005,
    },
    // 5. Southeast Terrace Isle (linked by cloud stepping stones!)
    SkyIsland {
        cx: 54.0,
        cy: 88.0,
        cz: 44.0,
        rx: 20.0,
        rz: 18.0,
        top_thick: 4.0,
        root_depth: 28.0,
        has_waterfall: false,
        spill_angle: 0.0,
        has_shrine: false,
        is_central: false,
        id: 0xAE74_0000_0006,
    },
];

const HERO_CLOUD_ARCS: [CloudArc; 3] = [
    // Central Sanctuary -> SW Cloud-Walk Isle
    CloudArc {
        start: [-26.0, 95.0, 17.0],
        end: [-40.0, 82.0, 26.0],
        arc_lift: 3.5,
        stones: 5,
    },
    // Central Sanctuary -> SE Terrace Isle
    CloudArc {
        start: [26.0, 95.0, 19.0],
        end: [39.0, 90.0, 34.0],
        arc_lift: 3.0,
        stones: 5,
    },
    // Central Sanctuary -> Eastern Sunlit Arch Isle (gentle upward stepping cloud bridge!)
    CloudArc {
        start: [33.0, 97.0, -15.0],
        end: [48.0, 117.0, -27.0],
        arc_lift: 5.5,
        stones: 7,
    },
];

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
        let cur = chunk.get(lx as usize, ly as usize, lz as usize);
        if cur.is_air() || cur.is_foliage() {
            chunk.set(lx as usize, ly as usize, lz as usize, voxel);
        }
    }
}

/// Collects all hero + procedural floating sky islands whose 3D bounding volume
/// (including waterfall spillways, hanging roots & trees) overlaps `[min_x..max_x, min_y..max_y_excl, min_z..max_z]`.
fn collect_islands_for_region(
    seed: u64,
    min_x: i64,
    max_x: i64,
    min_z: i64,
    max_z: i64,
    min_y: i64,
    max_y_excl: i64,
) -> Vec<SkyIsland> {
    let mut islands = Vec::with_capacity(12);

    // 1. Hero central archipelago
    for &isl in &HERO_ISLANDS {
        if !isl.overlaps_y_band(min_y, max_y_excl) {
            continue;
        }
        let pad_x = isl.rx + 10.0;
        let pad_z = isl.rz + 10.0;
        if isl.cx + pad_x >= min_x as f32
            && isl.cx - pad_x <= max_x as f32
            && isl.cz + pad_z >= min_z as f32
            && isl.cz - pad_z <= max_z as f32
        {
            islands.push(isl);
        }
    }

    // 2. Three infinite multi-tier procedural island grids with generous open sky gaps!
    struct TierSpec {
        cell: i64,
        y_min: f32,
        y_span: f32,
        r_min: f32,
        r_span: f32,
        root_min: f32,
        root_span: f32,
        spawn_chance: f32,
        waterfall_chance: f32,
        shrine_chance: f32,
        salt: u64,
    }

    const TIERS: [TierSpec; 3] = [
        // Lower-mid sky tier (y = 56..98)
        TierSpec {
            cell: 88,
            y_min: 56.0,
            y_span: 42.0,
            r_min: 14.0,
            r_span: 13.0,
            root_min: 18.0,
            root_span: 14.0,
            spawn_chance: 0.64,
            waterfall_chance: 0.14,
            shrine_chance: 0.12,
            salt: 0xAE74_1001,
        },
        // Mid-high sky tier (y = 108..154)
        TierSpec {
            cell: 104,
            y_min: 108.0,
            y_span: 46.0,
            r_min: 15.0,
            r_span: 14.0,
            root_min: 24.0,
            root_span: 16.0,
            spawn_chance: 0.58,
            waterfall_chance: 0.42,
            shrine_chance: 0.18,
            salt: 0xAE74_2002,
        },
        // High soaring spire tier (y = 158..190)
        TierSpec {
            cell: 136,
            y_min: 158.0,
            y_span: 32.0,
            r_min: 11.0,
            r_span: 10.0,
            root_min: 26.0,
            root_span: 18.0,
            spawn_chance: 0.48,
            waterfall_chance: 0.55,
            shrine_chance: 0.10,
            salt: 0xAE74_3003,
        },
    ];

    for tier in &TIERS {
        let tier_max_y = (tier.y_min + tier.y_span + 6.0 + 28.0).ceil() as i64;
        let tier_min_y = if tier.waterfall_chance > 0.0 {
            16
        } else {
            (tier.y_min - (tier.root_min + tier.root_span) - 42.0).floor() as i64
        };
        if tier_max_y < min_y || tier_min_y >= max_y_excl {
            continue;
        }

        let margin = (tier.r_min + tier.r_span) as i64 + 12;
        let min_gx = (min_x - margin).div_euclid(tier.cell);
        let max_gx = (max_x + margin).div_euclid(tier.cell);
        let min_gz = (min_z - margin).div_euclid(tier.cell);
        let max_gz = (max_z + margin).div_euclid(tier.cell);

        for gz in min_gz..=max_gz {
            for gx in min_gx..=max_gx {
                let s = seed ^ tier.salt;
                if hash_f32_2(gx, gz, s) > tier.spawn_chance {
                    continue;
                }
                let jx = 0.18 + hash_f32_2(gx, gz, s ^ 0x1111) * 0.64;
                let jz = 0.18 + hash_f32_2(gx, gz, s ^ 0x2222) * 0.64;
                let cx = (gx as f32 + jx) * tier.cell as f32;
                let cz = (gz as f32 + jz) * tier.cell as f32;

                // Keep procedural islands clear of the curated central hero archipelago!
                if cx * cx + cz * cz < 104.0 * 104.0 {
                    continue;
                }

                let rx = tier.r_min + hash_f32_2(gx, gz, s ^ 0x3333) * tier.r_span;
                let aspect = 0.78 + hash_f32_2(gx, gz, s ^ 0x4444) * 0.44;
                let rz = (rx * aspect).clamp(tier.r_min * 0.85, tier.r_min + tier.r_span + 2.0);
                let pad_x = rx + 10.0;
                let pad_z = rz + 10.0;
                if cx + pad_x < min_x as f32
                    || cx - pad_x > max_x as f32
                    || cz + pad_z < min_z as f32
                    || cz - pad_z > max_z as f32
                {
                    continue;
                }

                let cy = tier.y_min + hash_f32_2(gx, gz, s ^ 0x5555) * tier.y_span;
                let root_depth = tier.root_min + hash_f32_2(gx, gz, s ^ 0x6666) * tier.root_span;
                let top_thick = 3.5 + hash_f32_2(gx, gz, s ^ 0x7777) * 2.2;
                let wf_roll = hash_f32_2(gx, gz, s ^ 0x8888);
                let has_waterfall = wf_roll < tier.waterfall_chance && cy >= 112.0;
                let spill_angle = hash_f32_2(gx, gz, s ^ 0x9999) * std::f32::consts::TAU;
                let has_shrine = !has_waterfall
                    && rx >= 20.0
                    && hash_f32_2(gx, gz, s ^ 0xAAAA) < tier.shrine_chance;

                let isl = SkyIsland {
                    cx,
                    cy,
                    cz,
                    rx,
                    rz,
                    top_thick,
                    root_depth,
                    has_waterfall,
                    spill_angle,
                    has_shrine,
                    is_central: false,
                    id: hash2(gx, gz, s),
                };
                if isl.overlaps_y_band(min_y, max_y_excl) {
                    islands.push(isl);
                }
            }
        }
    }

    islands
}

/// Evaluates an island's `(top_y, bottom_y, r_norm, is_waterfall_spring, is_waterfall_drop)` at `(fx, fz)`
/// using precomputed SIMD noise values!
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_island_column(
    isl: &SkyIsland,
    fx: f32,
    fz: f32,
    top_n: f32,
    ridge_n: f32,
    root_n: f32,
) -> Option<(i64, i64, f32, bool, bool)> {
    let dx = fx - isl.cx;
    let dz = fz - isl.cz;
    let nx = dx / isl.rx;
    let nz = dz / isl.rz;
    let raw_r = (nx * nx + nz * nz).sqrt();
    if raw_r > 1.24 {
        return None;
    }

    // Organic craggy rim perturbation (subtler on central sanctuary island for clean plaza edges)
    let rim_warp = if isl.is_central { 0.085 } else { 0.145 };
    let r_norm = raw_r + top_n * rim_warp;

    // Check cascading waterfall curtain pouring just off the island's rim notch!
    let mut is_wf_spring = false;
    let mut is_wf_drop = false;
    if isl.has_waterfall && raw_r > 0.35 && raw_r < 1.18 {
        let dir_x = isl.spill_angle.cos();
        let dir_z = isl.spill_angle.sin();
        let inv_r = 1.0 / raw_r.max(1e-4);
        let align = (nx * dir_x + nz * dir_z) * inv_r;
        if align > 0.968 && (0.94..=1.08).contains(&r_norm) {
            is_wf_drop = true;
        } else if align > 0.92 && (0.58..=0.94).contains(&r_norm) {
            is_wf_spring = true;
        }
    }

    if r_norm >= 1.0 {
        if is_wf_drop {
            let spill_top = isl.cy.round() as i64;
            return Some((spill_top, 18, r_norm, false, true));
        }
        return None;
    }

    let dome = (1.0 - r_norm * r_norm).max(0.0);
    let mut top_f = isl.cy + dome * isl.top_thick + top_n * 2.4;

    // Gently level the central sanctuary's Sun-Temple & Spawn approach plaza so structures sit cleanly!
    if isl.is_central {
        let tdx = fx - AETHERIUM_SUN_TEMPLE_POS[0] as f32;
        let tdz = fz - AETHERIUM_SUN_TEMPLE_POS[1] as f32;
        let t_dist = (tdx * tdx + tdz * tdz).sqrt();
        if t_dist < 18.0 {
            let flat = 1.0 - smoothstep(10.0, 18.0, t_dist);
            top_f = lerp(top_f, isl.cy + 3.0, flat);
        }
        let sdx = fx - AETHERIUM_SPAWN_XZ[0] as f32;
        let sdz = fz - AETHERIUM_SPAWN_XZ[1] as f32;
        let s_dist = (sdx * sdx + sdz * sdz).sqrt();
        if s_dist < 10.0 {
            let flat = 1.0 - smoothstep(4.0, 10.0, s_dist);
            top_f = lerp(top_f, isl.cy + 3.0, flat);
        }
    }

    // Sculpted inverted-cone tapered underside with dramatic craggy stalactite fangs!
    let taper = (1.0 - r_norm).max(0.0).powf(0.68);
    let mut bottom_f =
        isl.cy - 2.0 - taper * isl.root_depth - ridge_n * 11.5 * (1.0 - r_norm) + root_n * 2.8;

    // Hanging stalactite crystal/stone roots under the island belly
    if r_norm < 0.76 && ridge_n > 0.64 {
        let fang = smoothstep(0.64, 0.90, ridge_n) * (1.0 - r_norm / 0.76);
        bottom_f -= fang * 15.0;
    }

    let mut top_y = top_f.round() as i64;
    if is_wf_spring {
        // Shallow spring channel feeding the sky waterfall
        top_y -= 1;
    }
    let bottom_y = (bottom_f.round() as i64).min(top_y - 2).max(AETHERIUM_MIN_Y + 4);
    Some((top_y, bottom_y, r_norm, is_wf_spring, is_wf_drop))
}

/// Evaluates exact central sanctuary island plateau height at `(wx, wz)`.
pub fn central_island_surface_y(seed: u64, wx: i64, wz: i64) -> i64 {
    let fx = wx as f32;
    let fz = wz as f32;
    let top_n = fbm_2d(fx * 0.032, fz * 0.032, seed ^ 0xAE74_0001, 3);
    let ridge_n = ridged_2d(fx * 0.048, fz * 0.048, seed ^ 0xAE74_0002, 2);
    let root_n = simplex_2d(fx * 0.14, fz * 0.14, seed ^ 0xAE74_0003);
    eval_island_column(&HERO_ISLANDS[0], fx, fz, top_n, ridge_n, root_n)
        .map(|(top_y, _, _, _, _)| top_y)
        .unwrap_or(99)
}

#[inline]
fn is_in_temple_or_spawn_clearing(wx: i64, wz: i64) -> bool {
    let tdx = (wx - AETHERIUM_SUN_TEMPLE_POS[0]).abs();
    let tdz = (wz - AETHERIUM_SUN_TEMPLE_POS[1]).abs();
    if tdx <= 12 && tdz <= 12 {
        return true;
    }
    let sdx = (wx - AETHERIUM_SPAWN_XZ[0]).abs();
    let sdz = (wz - AETHERIUM_SPAWN_XZ[1]).abs();
    sdx <= 7 && sdz <= 7
}

/// Generates a deterministic 64³ chunk for **Dimension 1: Aetherium** (`Y = -64..+256`, `cy = -1..=3`)
/// using 8-column `wide::f32x8` SIMD evaluation.
pub fn generate_aetherium_chunk(seed: u64, pos: ChunkPos) -> Chunk64 {
    let base_x = pos.0.x as i64 * CHUNK_SIZE as i64;
    let base_y = pos.0.y as i64 * CHUNK_SIZE as i64;
    let base_z = pos.0.z as i64 * CHUNK_SIZE as i64;
    let mut chunk = Chunk64::new_empty(pos);

    // Fast empty-sky culling outside Aetherium's vertical extent (cy = -1 is open cerulean void below clouds!)
    if base_y + CHUNK_SIZE as i64 <= 0 || base_y >= AETHERIUM_MAX_Y {
        return chunk;
    }

    let islands = collect_islands_for_region(
        seed,
        base_x - 16,
        base_x + CHUNK_SIZE as i64 + 16,
        base_z - 16,
        base_z + CHUNK_SIZE as i64 + 16,
        base_y,
        base_y + CHUNK_SIZE as i64,
    );

    let has_clouds_band =
        base_y <= CLOUD_MAX_Y + 2 && base_y + CHUNK_SIZE as i64 >= CLOUD_MIN_Y - 2;
    let near_hero_bridges = base_x + CHUNK_SIZE as i64 >= -50
        && base_x <= 58
        && base_z + CHUNK_SIZE as i64 >= -36
        && base_z <= 44
        && base_y <= 130
        && base_y + CHUNK_SIZE as i64 >= 72;

    if islands.is_empty() && !has_clouds_band && !near_hero_bridges {
        return chunk;
    }

    let has_islands = !islands.is_empty();

    // Track highest Aether grass surface per column for groundcover flora pass.
    let mut grass_top = [i64::MIN; CHUNK_SIZE * CHUNK_SIZE];

    // 1. 8-column vectorized (`wide::f32x8`) island terrain, waterfalls & billowing cloud sea!
    //    Skip completely when only hero bridges overlap this Y-band, and skip island `top_arr`/
    //    `ridge_arr` SIMD noise when 0 islands overlap the chunk Y-band (e.g. cloud-only `cy = 0`).
    if has_islands || has_clouds_band {
        let lane_offsets = f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        for z in 0..CHUNK_SIZE {
            let wz = base_z + z as i64;
            let fz = wz as f32;
            let fz_vec = f32x8::splat(fz);

            for lx in (0..CHUNK_SIZE).step_by(8) {
                let wx0 = base_x + lx as i64;
                let fx_vec = f32x8::splat(wx0 as f32) + lane_offsets;

                let top_arr = if has_islands {
                    fbm_2d_x8(
                        fx_vec * f32x8::splat(0.032),
                        fz_vec * f32x8::splat(0.032),
                        seed ^ 0xAE74_0001,
                        3,
                    )
                    .to_array()
                } else {
                    [0.0; 8]
                };
                let ridge_arr = if has_islands {
                    ridged_2d_x8(
                        fx_vec * f32x8::splat(0.048),
                        fz_vec * f32x8::splat(0.048),
                        seed ^ 0xAE74_0002,
                        2,
                    )
                    .to_array()
                } else {
                    [0.0; 8]
                };
                let root_arr = simplex_2d_x8(
                    fx_vec * f32x8::splat(0.14),
                    fz_vec * f32x8::splat(0.14),
                    seed ^ 0xAE74_0003,
                )
                .to_array();
                let cloud_arr = if has_clouds_band {
                    fbm_2d_x8(
                        fx_vec * f32x8::splat(0.015),
                        fz_vec * f32x8::splat(0.015),
                        seed ^ 0xAE74_C10D,
                        3,
                    )
                    .to_array()
                } else {
                    [-1.0; 8]
                };

                for lane in 0..8 {
                    let x = lx + lane;
                    let wx = wx0 + lane as i64;
                    let fx = wx as f32;
                    let top_n = top_arr[lane];
                    let ridge_n = ridge_arr[lane];
                    let root_n = root_arr[lane];

                    // 1a. Billowing Cloud-Sea Banks (`y = 12..28`) with open cerulean sky gaps between banks!
                    if has_clouds_band {
                        let cn = cloud_arr[lane];
                        if cn > 0.14 {
                            let puff = smoothstep(0.14, 0.56, cn);
                            let half_t = (1.0 + puff * 5.2).round() as i64;
                            let mid_y = (19.0 + root_n * 2.2).round() as i64;
                            let cy0 = (mid_y - half_t).clamp(CLOUD_MIN_Y, CLOUD_MAX_Y).max(base_y);
                            let cy1 = (mid_y + half_t)
                                .clamp(CLOUD_MIN_Y, CLOUD_MAX_Y)
                                .min(base_y + CHUNK_SIZE as i64 - 1);
                            for wy in cy0..=cy1 {
                                chunk.set(x, (wy - base_y) as usize, z, VoxelId::CLOUD_SOLID);
                            }
                        }
                    }

                    if !has_islands {
                        continue;
                    }

                    // 1b. Sculpted multi-tier floating sky islands & cascading sky waterfalls!
                    for isl in &islands {
                        if (fx - isl.cx).abs() > isl.rx * 1.25 || (fz - isl.cz).abs() > isl.rz * 1.25 {
                            continue;
                        }
                        let Some((top_y, bottom_y, r_norm, is_wf_spring, is_wf_drop)) =
                            eval_island_column(isl, fx, fz, top_n, ridge_n, root_n)
                        else {
                            continue;
                        };

                        if is_wf_drop {
                            // Turquoise cascading sky waterfall pouring cleanly off cliff edge into clouds!
                            let wy0 = bottom_y.max(base_y);
                            let wy1 = top_y.min(base_y + CHUNK_SIZE as i64 - 1);
                            for wy in wy0..=wy1 {
                                let ly = (wy - base_y) as usize;
                                if chunk.get(x, ly, z).is_air() {
                                    chunk.set(x, ly, z, VoxelId::WATER);
                                }
                            }
                            continue;
                        }

                        // Island solid body
                        let wy0 = bottom_y.max(base_y);
                        let wy1 = top_y.min(base_y + CHUNK_SIZE as i64 - 1);
                        if wy0 <= wy1 {
                            for wy in wy0..=wy1 {
                                let depth = top_y - wy;
                                let from_bottom = wy - bottom_y;
                                let vox = if depth == 0 && !is_wf_spring {
                                    VoxelId::AETHER_GRASS
                                } else if depth == 0 && is_wf_spring {
                                    VoxelId::WATER
                                } else if depth <= 2 {
                                    if ((wx + wz) & 3) == 0 {
                                        VoxelId::MARBLE
                                    } else {
                                        VoxelId::LIMESTONE
                                    }
                                } else if from_bottom <= 2 && ridge_n > 0.56 && r_norm < 0.78 {
                                    // Hanging glowing amethyst stalactite crystal tips!
                                    VoxelId::AMETHYST_CRYSTAL
                                } else {
                                    let roll = hash_f32_3(wx, wy, wz, seed ^ 0xAE74_5704);
                                    if from_bottom <= 5 && roll > 0.972 {
                                        // Drifting luminous golden rune nodes embedded in underside stone
                                        VoxelId::GLOW_RUNE_GOLD
                                    } else if (wy + ((wx - wz) >> 3)).rem_euclid(7) == 0 {
                                        VoxelId::MARBLE
                                    } else if roll > 0.76 {
                                        VoxelId::LIMESTONE
                                    } else {
                                        VoxelId::AETHER_STONE
                                    }
                                };
                                chunk.set(x, (wy - base_y) as usize, z, vox);
                            }
                        }

                        // Extra hanging crystal stalactite fang tip below underside!
                        if r_norm < 0.70 && ridge_n > 0.74 {
                            let tip_len = 2 + ((ridge_n - 0.74) * 18.0) as i64;
                            let tip_y0 = (bottom_y - tip_len).max(base_y);
                            let tip_y1 = (bottom_y - 1).min(base_y + CHUNK_SIZE as i64 - 1);
                            for wy in tip_y0..=tip_y1 {
                                let mat = if wy <= bottom_y - tip_len + 2 {
                                    VoxelId::AMETHYST_CRYSTAL
                                } else {
                                    VoxelId::AETHER_STONE
                                };
                                chunk.set(x, (wy - base_y) as usize, z, mat);
                            }
                        }

                        // Water surface above spring basin
                        if is_wf_spring {
                            let surf_y = top_y + 1;
                            if surf_y >= base_y && surf_y < base_y + CHUNK_SIZE as i64 {
                                chunk.set(x, (surf_y - base_y) as usize, z, VoxelId::WATER);
                            }
                        } else if top_y > grass_top[z * CHUNK_SIZE + x] {
                            grass_top[z * CHUNK_SIZE + x] = top_y;
                        }
                    }
                }
            }
        }
    }

    // 2. Walkable Cloud-Walk Stepping-Stone Bridges (`CLOUD_SOLID`) linking islands!
    if has_islands || near_hero_bridges {
        stamp_cloud_walk_bridges(seed, &mut chunk, base_x, base_y, base_z, &islands);
    }

    // 3. Lush surface wildflowers & slender luminous branching Aether trees!
    if has_islands {
        stamp_aether_groundcover(seed, &mut chunk, base_x, base_y, base_z, &grass_top);
        stamp_aether_trees(seed, &mut chunk, base_x, base_y, base_z, &islands);
    }

    // 4. Grand Golden Sun-Temple & Aetherium Return Portal on the Central Sanctuary Island!
    stamp_golden_sun_temple(seed, &mut chunk, base_x, base_y, base_z);

    // 5. Smaller procedural Golden Sun-Shrines on distant featured islands!
    for isl in &islands {
        if isl.has_shrine {
            stamp_mini_sun_shrine(seed, &mut chunk, base_x, base_y, base_z, isl);
        }
    }

    chunk
}

/// Stamps graceful walkable `CLOUD_SOLID` stepping-stone arcs between islands.
fn stamp_cloud_walk_bridges(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    islands: &[SkyIsland],
) {
    let stamp_arc = |chunk: &mut Chunk64, arc: &CloudArc| {
        for s in 0..arc.stones {
            let t = (s as f32 + 0.5) / arc.stones as f32;
            let px = lerp(arc.start[0], arc.end[0], t);
            let pz = lerp(arc.start[2], arc.end[2], t);
            let py = lerp(arc.start[1], arc.end[1], t) + (t * std::f32::consts::PI).sin() * arc.arc_lift;

            let cx = px.round() as i64;
            let cy = py.round() as i64;
            let cz = pz.round() as i64;
            if cx + 4 < base_x
                || cx - 4 >= base_x + CHUNK_SIZE as i64
                || cy + 3 < base_y
                || cy - 3 >= base_y + CHUNK_SIZE as i64
                || cz + 4 < base_z
                || cz - 4 >= base_z + CHUNK_SIZE as i64
            {
                continue;
            }
            for dy in -1i64..=1 {
                let r = if dy == 0 { 3.1f32 } else { 2.1f32 };
                let ir = r.ceil() as i64;
                for dz in -ir..=ir {
                    for dx in -ir..=ir {
                        let d2 = (dx * dx + dz * dz) as f32;
                        if d2 <= r * r {
                            set_inside(
                                chunk,
                                base_x,
                                base_y,
                                base_z,
                                cx + dx,
                                cy + dy,
                                cz + dz,
                                VoxelId::CLOUD_SOLID,
                            );
                        }
                    }
                }
            }
        }
    };

    for arc in &HERO_CLOUD_ARCS {
        stamp_arc(chunk, arc);
    }

    // Procedural stepping-stone arcs linking close pairs of procedural islands
    for i in 0..islands.len() {
        let a = &islands[i];
        if a.is_central {
            continue;
        }
        for b in islands.iter().skip(i + 1) {
            if b.is_central || (a.cy - b.cy).abs() > 24.0 {
                continue;
            }
            let dx = b.cx - a.cx;
            let dz = b.cz - a.cz;
            let dist = (dx * dx + dz * dz).sqrt();
            let gap = dist - a.rx.max(a.rz) - b.rx.max(b.rz);
            if (8.0..=36.0).contains(&gap) {
                let pair_hash = hash2(a.id as i64, b.id as i64, seed ^ 0xAE74_B21D);
                if (pair_hash & 3) == 0 {
                    let nx = dx / dist;
                    let nz = dz / dist;
                    let start = [a.cx + nx * (a.rx * 0.92), a.cy + 1.0, a.cz + nz * (a.rz * 0.92)];
                    let end = [b.cx - nx * (b.rx * 0.92), b.cy + 1.0, b.cz - nz * (b.rz * 0.92)];
                    let stones = ((gap / 5.5).round() as usize).clamp(3, 8);
                    stamp_arc(
                        chunk,
                        &CloudArc {
                            start,
                            end,
                            arc_lift: 3.5,
                            stones,
                        },
                    );
                }
            }
        }
    }
}

/// Carpets `AETHER_GRASS` plateaus with radiant wildflowers, lavender tufts, and tall grass.
fn stamp_aether_groundcover(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    grass_top: &[i64; CHUNK_SIZE * CHUNK_SIZE],
) {
    for z in 0..CHUNK_SIZE {
        let wz = base_z + z as i64;
        for x in 0..CHUNK_SIZE {
            let top_y = grass_top[z * CHUNK_SIZE + x];
            if top_y == i64::MIN {
                continue;
            }
            let ly = top_y + 1 - base_y;
            if !(0..CHUNK_SIZE as i64).contains(&ly) {
                continue;
            }
            let wx = base_x + x as i64;
            if is_in_temple_or_spawn_clearing(wx, wz) {
                continue;
            }
            let y = ly as usize;
            if !chunk.get(x, y, z).is_air() {
                continue;
            }
            let roll = hash_f32_2(wx, wz, seed ^ 0xAE74_F102);
            if roll < 0.28 {
                let sub = hash_f32_2(wx, wz, seed ^ 0xAE74_F103);
                let flora = if sub < 0.22 {
                    VoxelId::WILDFLOWER_BLUE
                } else if sub < 0.42 {
                    VoxelId::WILDFLOWER_GOLD
                } else if sub < 0.60 {
                    VoxelId::LAVENDER_TUFT
                } else {
                    VoxelId::TALL_GRASS
                };
                chunk.set(x, y, z, flora);
            }
        }
    }
}

/// Stamps slender luminous branching Aether Trees (`AETHER_LOG` + `AETHER_LEAVES` + `LEAVES_GOLD`)
/// seamlessly across chunk boundaries.
fn stamp_aether_trees(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    islands: &[SkyIsland],
) {
    if islands.is_empty() {
        return;
    }
    const CELL: i64 = 11;
    const MARGIN: i64 = 9;
    let min_cx = (base_x - MARGIN).div_euclid(CELL);
    let max_cx = (base_x + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);
    let min_cz = (base_z - MARGIN).div_euclid(CELL);
    let max_cz = (base_z + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);

    for cz in min_cz..=max_cz {
        for cx in min_cx..=max_cx {
            if hash_f32_2(cx, cz, seed ^ 0xAE74_72EE) > 0.62 {
                continue;
            }
            let tx = cx * CELL
                + (hash_f32_2(cx, cz, seed ^ 0xAE74_72E1) * (CELL - 2) as f32) as i64
                + 1;
            let tz = cz * CELL
                + (hash_f32_2(cx, cz, seed ^ 0xAE74_72E2) * (CELL - 2) as f32) as i64
                + 1;
            if is_in_temple_or_spawn_clearing(tx, tz) {
                continue;
            }

            let fx = tx as f32;
            let fz = tz as f32;
            let top_n = fbm_2d(fx * 0.032, fz * 0.032, seed ^ 0xAE74_0001, 3);
            let ridge_n = ridged_2d(fx * 0.048, fz * 0.048, seed ^ 0xAE74_0002, 2);
            let root_n = simplex_2d(fx * 0.14, fz * 0.14, seed ^ 0xAE74_0003);

            // Pick highest island containing `(tx, tz)` away from cliff edge & shrines
            let mut best_y: Option<i64> = None;
            for isl in islands {
                if let Some((top_y, _, r_norm, is_spring, is_drop)) =
                    eval_island_column(isl, fx, fz, top_n, ridge_n, root_n)
                    && !is_spring
                    && !is_drop
                    && r_norm < 0.80
                {
                    if isl.has_shrine {
                        let sdx = (fx - isl.cx).abs();
                        let sdz = (fz - isl.cz).abs();
                        if sdx < 7.0 && sdz < 7.0 {
                            continue;
                        }
                    }
                    best_y = Some(best_y.map_or(top_y, |cur| cur.max(top_y)));
                }
            }

            let Some(ty) = best_y else {
                continue;
            };
            let height = 9 + (hash_f32_2(cx, cz, seed ^ 0xAE74_72E3) * 7.0) as i64;
            if ty + height + 6 < base_y || ty > base_y + CHUNK_SIZE as i64 {
                continue;
            }

            // Graceful subtly curved slender trunk
            let lean_x = if hash_f32_2(cx, cz, seed ^ 0xAE74_72E4) > 0.5 { 1 } else { -1 };
            let lean_z = if hash_f32_2(cx, cz, seed ^ 0xAE74_72E5) > 0.5 { 1 } else { -1 };
            let mut cur_x = tx;
            let mut cur_z = tz;
            for dy in 1..=height {
                if dy == height / 2 {
                    cur_x += lean_x;
                }
                if dy == (height * 3) / 4 {
                    cur_z += lean_z;
                }
                set_inside(chunk, base_x, base_y, base_z, cur_x, ty + dy, cur_z, VoxelId::AETHER_LOG);
            }

            // 4 graceful upward-curving luminous branches + airy cyan/gold canopies!
            let crown_y = ty + height;
            let gold_tree = hash_f32_2(cx, cz, seed ^ 0xAE74_601D) > 0.72;
            let base_angle = hash_f32_2(cx, cz, seed ^ 0xAE74_A461) * std::f32::consts::TAU;

            let stamp_tuft = |chunk: &mut Chunk64, ccx: i64, ccy: i64, ccz: i64, rx: f32, ry: f32| {
                let irx = rx.ceil() as i64;
                let iry = ry.ceil() as i64;
                for oy in -iry..=iry {
                    for oz in -irx..=irx {
                        for ox in -irx..=irx {
                            let d = ((ox * ox + oz * oz) as f32 / (rx * rx)
                                + (oy * oy) as f32 / (ry * ry))
                                .sqrt();
                            let j = hash_f32_3(ccx + ox, ccy + oy, ccz + oz, seed ^ 0xAE74_1EAF);
                            if d <= 1.0 + (j - 0.5) * 0.34 {
                                if d > 0.62 && j < 0.24 {
                                    continue;
                                }
                                let leaf = if gold_tree && j > 0.55 || j > 0.86 {
                                    VoxelId::LEAVES_GOLD
                                } else {
                                    VoxelId::AETHER_LEAVES
                                };
                                set_leaf_inside(
                                    chunk,
                                    base_x,
                                    base_y,
                                    base_z,
                                    ccx + ox,
                                    ccy + oy,
                                    ccz + oz,
                                    leaf,
                                );
                            }
                        }
                    }
                }
            };

            // Central crown tuft
            stamp_tuft(chunk, cur_x, crown_y + 2, cur_z, 3.6, 2.2);

            for b in 0..4 {
                let ang = base_angle + b as f32 * std::f32::consts::FRAC_PI_2;
                let reach = 3.0 + hash_f32_3(cx, b, cz, seed ^ 0xAE74_B2A4) * 1.8;
                let bx = cur_x + (ang.cos() * reach).round() as i64;
                let bz = cur_z + (ang.sin() * reach).round() as i64;
                let by_mid = crown_y - 2 + (b & 1);
                // Stepping branch logs
                let mx = (cur_x + bx) / 2;
                let mz = (cur_z + bz) / 2;
                set_inside(chunk, base_x, base_y, base_z, mx, by_mid, mz, VoxelId::AETHER_LOG);
                set_inside(chunk, base_x, base_y, base_z, bx, by_mid + 1, bz, VoxelId::AETHER_LOG);
                stamp_tuft(chunk, bx, by_mid + 2, bz, 2.8, 1.8);
            }
        }
    }
}

/// Stamps the iconic **Golden Sun-Temple** & active **Aetherium Return Portal** at `[18, -12]`
/// on the Grand Central Sanctuary Island.
fn stamp_golden_sun_temple(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
) {
    let cx = AETHERIUM_SUN_TEMPLE_POS[0];
    let cz = AETHERIUM_SUN_TEMPLE_POS[1];
    if base_x + CHUNK_SIZE as i64 <= cx - 12
        || base_x > cx + 12
        || base_z + CHUNK_SIZE as i64 <= cz - 12
        || base_z > cz + 12
    {
        return;
    }

    let ground = central_island_surface_y(seed, cx, cz);
    if base_y > ground + 18 || base_y + CHUNK_SIZE as i64 <= ground - 8 {
        return;
    }

    // 1. Stepped Marble & Gold-Trimmed Sun-Temple Dais (`19×19` outer steps, `15×15` raised floor)
    for dz in -9i64..=9 {
        for dx in -9i64..=9 {
            let cheb = dx.abs().max(dz.abs());
            let top_y = if cheb <= 7 { ground + 1 } else { ground };
            let wx = cx + dx;
            let wz = cz + dz;

            // Anchor foundation cleanly down into the island stone
            for wy in (ground - 5)..=top_y {
                let mat = if wy < ground {
                    VoxelId::AETHER_STONE
                } else if wy == top_y {
                    let is_sun_ray = dx == 0 || dz == 0 || dx.abs() == dz.abs();
                    if cheb == 7 || cheb == 9 {
                        VoxelId::GOLD_TEMPLE_BRICK
                    } else if cheb <= 5 && is_sun_ray && cheb >= 2 {
                        VoxelId::GLOW_RUNE_GOLD
                    } else if cheb == 6 {
                        VoxelId::CHISELED_STONE
                    } else {
                        VoxelId::MARBLE
                    }
                } else {
                    VoxelId::MARBLE
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }

            // Clear interior temple air cleanly above the dais (`ground + 2 ..= ground + 12`)
            if cheb <= 7 {
                for wy in (ground + 2)..=(ground + 12) {
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
                }
            }
        }
    }

    let floor_y = ground + 1;

    // 2. Perimeter Sunlit Colonnade (`±6`), Gold Capitals, Stained-Glass Clerestory & Pergola Roof
    const PILLARS: [(i64, i64); 12] = [
        (-6, -6),
        (-2, -6),
        (2, -6),
        (6, -6),
        (-6, 6),
        (-2, 6),
        (2, 6),
        (6, 6),
        (-6, -2),
        (-6, 2),
        (6, -2),
        (6, 2),
    ];
    for &(px, pz) in &PILLARS {
        let is_corner = px.abs() == 6 && pz.abs() == 6;
        for dy in 1..=9i64 {
            let mat = if dy == 1 {
                VoxelId::CHISELED_STONE
            } else if dy == 9 {
                VoxelId::GOLD_BLOCK
            } else {
                VoxelId::ANCIENT_PILLAR
            };
            set_inside(chunk, base_x, base_y, base_z, cx + px, floor_y + dy, cz + pz, mat);
        }
        if is_corner {
            // Warm glowing temple roof lanterns & golden finials
            set_inside(chunk, base_x, base_y, base_z, cx + px, floor_y + 11, cz + pz, VoxelId::LANTERN_WARM);
            set_inside(chunk, base_x, base_y, base_z, cx + px, floor_y + 12, cz + pz, VoxelId::GOLD_BLOCK);
            // Low entrance brazier plinths
            let bx = cx + px + px.signum();
            let bz = cz + pz + pz.signum();
            set_inside(chunk, base_x, base_y, base_z, bx, floor_y + 1, bz, VoxelId::CHISELED_STONE);
            set_inside(chunk, base_x, base_y, base_z, bx, floor_y + 2, bz, VoxelId::LANTERN_WARM);
        }
    }

    // Carved entablature ring (`dy = 10`), stained glass clerestory (`dy = 7..=8` between outer bays) & open sunburst pergola (`dy = 11`)
    for dz in -6i64..=6 {
        for dx in -6i64..=6 {
            let cheb = dx.abs().max(dz.abs());
            let minor = dx.abs().min(dz.abs());
            if cheb == 6 {
                let ent_mat = if minor % 2 == 0 {
                    VoxelId::GOLD_TEMPLE_BRICK
                } else {
                    VoxelId::MARBLE
                };
                set_inside(chunk, base_x, base_y, base_z, cx + dx, floor_y + 10, cz + dz, ent_mat);

                // Luminous cyan & amber stained glass transom windows along upper colonnade
                if (3..=5).contains(&minor) {
                    let glass = if minor == 4 {
                        VoxelId::STAINED_GLASS_AMBER
                    } else {
                        VoxelId::STAINED_GLASS_CYAN
                    };
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, floor_y + 7, cz + dz, glass);
                    set_inside(chunk, base_x, base_y, base_z, cx + dx, floor_y + 8, cz + dz, glass);
                }
            } else if cheb == 5 && (dx == 0 || dz == 0 || dx.abs() == dz.abs()) {
                set_inside(chunk, base_x, base_y, base_z, cx + dx, floor_y + 11, cz + dz, VoxelId::GOLD_TEMPLE_BRICK);
            } else if cheb <= 4 && (dx.abs() == 2 || dz.abs() == 2) {
                // Sunlit open sky oculus pergola beams framing sky rays over the Return Portal!
                let mat = if dx.abs() == 2 && dz.abs() == 2 {
                    VoxelId::GOLD_BLOCK
                } else {
                    VoxelId::MARBLE
                };
                set_inside(chunk, base_x, base_y, base_z, cx + dx, floor_y + 11, cz + dz, mat);
            }
        }
    }

    // 3. Centerpiece Active **Aetherium Return Portal** (`5×6` arch aligned along X, facing ±Z!)
    let portal_base_y = floor_y + 1;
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
    // Golden sunburst crown directly atop the Return Portal frame
    set_inside(chunk, base_x, base_y, base_z, cx, portal_base_y + 6, cz, VoxelId::GLOW_RUNE_GOLD);
    set_inside(chunk, base_x, base_y, base_z, cx - 1, portal_base_y + 6, cz, VoxelId::GOLD_BLOCK);
    set_inside(chunk, base_x, base_y, base_z, cx + 1, portal_base_y + 6, cz, VoxelId::GOLD_BLOCK);
}

/// Stamps a smaller Golden Sun-Pavilion on distant featured Aetherium islands.
fn stamp_mini_sun_shrine(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    isl: &SkyIsland,
) {
    let cx = isl.cx.round() as i64;
    let cz = isl.cz.round() as i64;
    if base_x + CHUNK_SIZE as i64 <= cx - 6
        || base_x > cx + 6
        || base_z + CHUNK_SIZE as i64 <= cz - 6
        || base_z > cz + 6
    {
        return;
    }

    let top_n = fbm_2d(cx as f32 * 0.032, cz as f32 * 0.032, seed ^ 0xAE74_0001, 3);
    let ridge_n = ridged_2d(cx as f32 * 0.048, cz as f32 * 0.048, seed ^ 0xAE74_0002, 2);
    let root_n = simplex_2d(cx as f32 * 0.14, cz as f32 * 0.14, seed ^ 0xAE74_0003);
    let Some((ground, _, _, _, _)) =
        eval_island_column(isl, cx as f32, cz as f32, top_n, ridge_n, root_n)
    else {
        return;
    };
    if base_y > ground + 10 || base_y + CHUNK_SIZE as i64 <= ground - 4 {
        return;
    }

    for dz in -4i64..=4 {
        for dx in -4i64..=4 {
            let cheb = dx.abs().max(dz.abs());
            let mat = if cheb == 4 {
                VoxelId::GOLD_TEMPLE_BRICK
            } else if dx == 0 && dz == 0 {
                VoxelId::GLOW_RUNE_GOLD
            } else {
                VoxelId::MARBLE
            };
            for wy in (ground - 2)..=ground {
                set_inside(chunk, base_x, base_y, base_z, cx + dx, wy, cz + dz, mat);
            }
        }
    }

    for &(px, pz) in &[(-3, -3), (3, -3), (-3, 3), (3, 3)] {
        for dy in 1..=5 {
            let m = if dy == 5 {
                VoxelId::GOLD_BLOCK
            } else {
                VoxelId::ANCIENT_PILLAR
            };
            set_inside(chunk, base_x, base_y, base_z, cx + px, ground + dy, cz + pz, m);
        }
    }
    for dz in -3i64..=3 {
        for dx in -3i64..=3 {
            if dx.abs() == 3 || dz.abs() == 3 {
                set_inside(
                    chunk,
                    base_x,
                    base_y,
                    base_z,
                    cx + dx,
                    ground + 6,
                    cz + dz,
                    VoxelId::GOLD_TEMPLE_BRICK,
                );
            }
        }
    }
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 1, cz, VoxelId::CHISELED_STONE);
    set_inside(chunk, base_x, base_y, base_z, cx, ground + 2, cz, VoxelId::LANTERN_WARM);
}

/// Guaranteed safe, open, scenic standing position in **Aetherium** on the Central Sanctuary Island
/// looking northeast toward the Golden Sun-Temple, floating islands, waterfalls, and cloud sea.
pub fn find_aetherium_spawn(seed: u64) -> Vec3 {
    let sx = AETHERIUM_SPAWN_XZ[0];
    let sz = AETHERIUM_SPAWN_XZ[1];
    let cx = sx.div_euclid(CHUNK_SIZE as i64) as i32;
    let cz = sz.div_euclid(CHUNK_SIZE as i64) as i32;
    let approx_y = central_island_surface_y(seed, sx, sz);
    let cy = approx_y.div_euclid(CHUNK_SIZE as i64) as i32;
    let chunk = generate_aetherium_chunk(seed, ChunkPos::new(cx, cy, cz));
    let base_x = cx as i64 * CHUNK_SIZE as i64;
    let base_y = cy as i64 * CHUNK_SIZE as i64;
    let base_z = cz as i64 * CHUNK_SIZE as i64;

    let lx = (sx - base_x) as usize;
    let lz = (sz - base_z) as usize;
    for ly in (1..(CHUNK_SIZE - 3)).rev() {
        let floor = chunk.get(lx, ly - 1, lz);
        if floor.is_opaque()
            && chunk.get(lx, ly, lz).is_passable()
            && chunk.get(lx, ly + 1, lz).is_passable()
            && chunk.get(lx, ly + 2, lz).is_passable()
        {
            return Vec3::new(sx as f32 + 0.5, (base_y + ly as i64) as f32, sz as f32 + 0.5);
        }
    }
    Vec3::new(sx as f32 + 0.5, (approx_y + 1) as f32, sz as f32 + 0.5)
}
