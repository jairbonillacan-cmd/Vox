//! Dimension 2: **Umbra** — Obsidian Volcanic & Bioluminescent Underrealm (`Y = -128..+192`, `cy = -2..=2`).
//!
//! Features:
//! - Vast cathedral-scale volcanic & bioluminescent cavern void (`y = -24..+125`) with sweeping
//!   long sightlines (NEVER a cramped tunnel!), crowned by monumental vaulted ribbed obsidian/basalt
//!   ceiling arches (`y = 125..185`) traced with glowing crystal fissures & hanging stalactites.
//! - Lower canyon river floor at `y = -24` filled with glowing `LAVA_MAGMA` rivers & cascading
//!   lavafalls plunging down volcanic cliffs.
//! - Terraced dark volcanic plateaus (`UMBRA_BASALT`, `BASALT`, `OBSIDIAN`, `ASH`) rising from
//!   `y = -18..+64`, blanketed in glowing `UMBRA_MOSS`, giant `UMBRA_CRYSTAL` clusters, and towering
//!   `GLOW_MUSHROOM_MAGENTA` & `GLOW_MUSHROOM_CYAN` bioluminescent mushroom groves.
//! - Hovering shattered obsidian monoliths inlaid with `STAINED_GLASS_VIOLET` & `GLOW_RUNE_CYAN`.
//! - **Umbra Obsidian Sanctuary** on a dramatic overlook near `(0, surface, 0)` housing an active
//!   **Umbra Return Portal** (`PORTAL_UMBRA_FRAME` + `PORTAL_UMBRA_CORE`), blazing `BRAZIER_FIRE`,
//!   and an unobstructed vista across the glowing lava canyon and giant crystal cathedral.
//! - Accelerated with 8-column `wide::f32x8` SIMD terrain & vault evaluation (`for lx in (0..64).step_by(8)`).

use glam::Vec3;
use vox_core::ChunkPos;
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};
use wide::f32x8;

use crate::noise::{
    domain_warp_2d, domain_warp_2d_x8, fbm_2d, fbm_2d_x8, hash_f32_2, hash_f32_3, lerp, ridged_2d,
    ridged_2d_x8, simplex_3d, smoothstep, stepped_terrace, worley_2d,
};

pub const UMBRA_MIN_Y: i64 = -128;
pub const UMBRA_MAX_Y: i64 = 192;
pub const UMBRA_BEDROCK_TOP_Y: i64 = -124;
/// Glowing magma river surface elevation across Umbra's lower canyons.
pub const UMBRA_LAVA_LEVEL: i64 = -24;

/// Center of the Umbra Obsidian Sanctuary overlook terrace.
pub const UMBRA_SANCTUARY_POS: [i64; 2] = [0, 0];
/// Active Umbra Return Portal center on the Sanctuary overlook terrace.
pub const UMBRA_RETURN_PORTAL_POS: [i64; 2] = [10, -4];
/// Guaranteed safe scenic standing spot looking north (`-Z`) past the Return Portal over the lava canyon.
pub const UMBRA_SPAWN_XZ: [i64; 2] = [0, 9];

#[derive(Debug, Clone, Copy)]
struct HoverMonolith {
    cx: i64,
    cy: i64,
    cz: i64,
    half_w: i64,
    height: i64,
    lean_x: i64,
    salt: u64,
}

const HERO_MONOLITHS: [HoverMonolith; 3] = [
    // Floating shattered obsidian spire hovering right over the glowing magma canyon left of vista!
    HoverMonolith {
        cx: -26,
        cy: 52,
        cz: -44,
        half_w: 3,
        height: 24,
        lean_x: 1,
        salt: 0x03B2_7001,
    },
    // Dramatic right-flank floating shard glowing with violet stained glass & cyan runes!
    HoverMonolith {
        cx: 36,
        cy: 46,
        cz: -34,
        half_w: 3,
        height: 22,
        lean_x: -1,
        salt: 0x03B2_7002,
    },
    // Towering deep-canyon sentinel monolith framing the cathedral horizon!
    HoverMonolith {
        cx: 4,
        cy: 68,
        cz: -74,
        half_w: 4,
        height: 28,
        lean_x: 0,
        salt: 0x03B2_7003,
    },
];

/// Hero lavafall coordinates pouring down far canyon basalt cliffs directly visible from spawn!
const HERO_LAVAFALLS: [(i64, i64, i64); 2] = [
    (-22, -68, 36),
    (32, -74, 42),
];

#[derive(Debug, Clone, Copy)]
struct UmbraColumn {
    floor_y: i64,
    ceil_y: i64,
    is_pillar: bool,
    is_fissure_rib: bool,
    stalactite_len: i64,
    moss_val: f32,
}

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

/// Shared per-column Umbra geomorphology & cathedral-vault assembly used identically by both
/// the 8-wide SIMD batch evaluator and the scalar single-column evaluator.
#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_umbra_column(
    seed: u64,
    wx: i64,
    wz: i64,
    canyon: f32,
    plateau_n: f32,
    ridge_n: f32,
    ceil_dome: f32,
    ceil_rib: f32,
    stal_n: f32,
    moss_val: f32,
) -> UmbraColumn {
    let fx = wx as f32;
    let fz = wz as f32;
    let canyon_abs = canyon.abs();

    // 1. Terraced dark volcanic plateaus (`-18..+64`) vs deep magma river canyons (`-34..-25`)!
    let canyon_cut = 1.0 - smoothstep(0.06, 0.25, canyon_abs);
    let raw_plateau = 8.0 + plateau_n * 32.0 + ridge_n * 24.0;
    let terraced = stepped_terrace(raw_plateau, 5.0, 0.36);
    let plateau_h = lerp(raw_plateau, terraced, 0.68).clamp(-18.0, 64.0);
    let river_bed = -33.0 + (1.0 - canyon_cut) * 8.0 + plateau_n * 2.5;
    let mut floor_f = lerp(plateau_h, river_bed, canyon_cut);

    // 2. Monumental vaulted ribbed cathedral ceiling (`y = 125..178`)!
    //    High vaulted domes (`154..176`) crossed by bold obsidian arch ribs dipping to `~126..138`.
    let rib_drop = smoothstep(0.62, 0.92, ceil_rib) * 26.0;
    let mut ceil_f = (156.0 + ceil_dome * 18.0 - rib_drop).clamp(124.0, 178.0);
    let is_fissure_rib = ceil_rib > 0.78;

    // 3. Curated Umbra Sanctuary Overlook & Commanding Lava Canyon Vista around `(0, 0)`!
    let dist_origin_sq = fx * fx + fz * fz;
    let mut protect_pillar = false;
    if dist_origin_sq < 125.0 * 125.0 {
        let d_origin = dist_origin_sq.sqrt();
        // Commanding volcanic overlook promontory around `(4, 2)` (`y = 24`)
        let pdx = fx - 4.0;
        let pdz = fz - 2.0;
        let p_dist = (pdx * pdx + pdz * pdz).sqrt();
        if p_dist < 28.0 {
            let blend = 1.0 - smoothstep(14.0, 28.0, p_dist);
            floor_f = lerp(floor_f, 24.0, blend);
            protect_pillar = true;
        }

        // Sweeping wide glowing magma canyon immediately north (`z in -64..-15`)!
        let canyon_z_center = -40.0 + (fx * 0.035).sin() * 9.0;
        let dz_canyon = (fz - canyon_z_center).abs();
        if dz_canyon < 28.0 && p_dist > 14.0 {
            let c_fade = (1.0 - smoothstep(85.0, 125.0, d_origin))
                * (1.0 - smoothstep(14.0, 28.0, dz_canyon))
                * smoothstep(13.0, 22.0, p_dist);
            floor_f = lerp(floor_f, -32.0, c_fade);
            protect_pillar = true;
        }

        // Dramatic elevated volcanic crystal cliffs rising on far north bank (`z in -92..-66`)
        if (-98.0..-64.0).contains(&fz) && fx.abs() < 68.0 {
            let bank = smoothstep(-64.0, -76.0, fz) * (1.0 - smoothstep(-88.0, -98.0, fz));
            let target_cliff = 38.0 + ridge_n * 18.0;
            floor_f = lerp(floor_f, floor_f.max(target_cliff), bank * 0.85);
        }

        // Guarantee grand 115m+ tall cathedral vault overhead across the spawn vista!
        let vault_open = 1.0 - smoothstep(65.0, 120.0, d_origin);
        ceil_f = lerp(ceil_f, ceil_f.max(146.0 - rib_drop * 0.5), vault_open);
    }

    // 4. Widely spaced colossal cathedral basalt pillars linking floor to vaulted ceiling!
    let mut is_pillar = false;
    if !protect_pillar {
        let (wf1, _, cell_id) = worley_2d(fx * 0.0125, fz * 0.0125, seed ^ 0x03B2_911A);
        let pillar_r = 0.068 + ((cell_id & 15) as f32) * 0.0022;
        if wf1 < pillar_r && (cell_id & 3) != 0 {
            is_pillar = true;
        }
    }

    // 5. Dramatic hanging ceiling stalactites (8..22 blocks long!)
    let stalactite_len = if !is_pillar && stal_n > 0.74 {
        let t = smoothstep(0.74, 0.96, stal_n);
        (4.0 + t * 18.0).round() as i64
    } else {
        0
    };

    UmbraColumn {
        floor_y: floor_f.round().clamp(-36.0, 66.0) as i64,
        ceil_y: ceil_f.round().clamp(124.0, 180.0) as i64,
        is_pillar,
        is_fissure_rib,
        stalactite_len,
        moss_val,
    }
}

/// Scalar single-column Umbra evaluator (avoids wasting 7/8 SIMD lanes on point queries).
#[inline]
fn evaluate_umbra_column(seed: u64, wx: i64, wz: i64) -> UmbraColumn {
    let fx = wx as f32;
    let fz = wz as f32;
    let (ux, uz) = domain_warp_2d(fx, fz, 0.0055, 26.0, seed ^ 0x03B2_0001);
    let canyon = fbm_2d(ux * 0.0044, uz * 0.0044, seed ^ 0x03B2_0002, 3);
    let plateau_n = fbm_2d(ux * 0.0092, uz * 0.0092, seed ^ 0x03B2_0003, 3);
    let ridge_n = ridged_2d(ux * 0.011, uz * 0.011, seed ^ 0x03B2_0004, 3);
    let ceil_dome = fbm_2d(fx * 0.0085, fz * 0.0085, seed ^ 0x03B2_CE11, 3);
    let ceil_rib = ridged_2d(fx * 0.0145, fz * 0.0145, seed ^ 0x03B2_21B5, 2);
    let stal_n = ridged_2d(fx * 0.072, fz * 0.072, seed ^ 0x03B2_57A1, 2);
    let moss_val = fbm_2d(fx * 0.026, fz * 0.026, seed ^ 0x03B2_3055, 2);
    finish_umbra_column(
        seed, wx, wz, canyon, plateau_n, ridge_n, ceil_dome, ceil_rib, stal_n, moss_val,
    )
}

/// Evaluates 8 consecutive Umbra columns `(wx0..wx0+8, wz)` using `wide::f32x8` SIMD noise kernels!
fn evaluate_umbra_columns_x8(seed: u64, wx0: i64, wz: i64) -> [UmbraColumn; 8] {
    let lane_offsets = f32x8::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let fx_vec = f32x8::splat(wx0 as f32) + lane_offsets;
    let fz = wz as f32;
    let fz_vec = f32x8::splat(fz);

    let (ux_vec, uz_vec) = domain_warp_2d_x8(fx_vec, fz_vec, 0.0055, 26.0, seed ^ 0x03B2_0001);
    let canyon_arr = fbm_2d_x8(
        ux_vec * f32x8::splat(0.0044),
        uz_vec * f32x8::splat(0.0044),
        seed ^ 0x03B2_0002,
        3,
    )
    .to_array();
    let plateau_arr = fbm_2d_x8(
        ux_vec * f32x8::splat(0.0092),
        uz_vec * f32x8::splat(0.0092),
        seed ^ 0x03B2_0003,
        3,
    )
    .to_array();
    let ridge_arr = ridged_2d_x8(
        ux_vec * f32x8::splat(0.011),
        uz_vec * f32x8::splat(0.011),
        seed ^ 0x03B2_0004,
        3,
    )
    .to_array();
    let ceil_dome_arr = fbm_2d_x8(
        fx_vec * f32x8::splat(0.0085),
        fz_vec * f32x8::splat(0.0085),
        seed ^ 0x03B2_CE11,
        3,
    )
    .to_array();
    let ceil_rib_arr = ridged_2d_x8(
        fx_vec * f32x8::splat(0.0145),
        fz_vec * f32x8::splat(0.0145),
        seed ^ 0x03B2_21B5,
        2,
    )
    .to_array();
    let stal_arr = ridged_2d_x8(
        fx_vec * f32x8::splat(0.072),
        fz_vec * f32x8::splat(0.072),
        seed ^ 0x03B2_57A1,
        2,
    )
    .to_array();
    let moss_arr = fbm_2d_x8(
        fx_vec * f32x8::splat(0.026),
        fz_vec * f32x8::splat(0.026),
        seed ^ 0x03B2_3055,
        2,
    )
    .to_array();

    std::array::from_fn(|lane| {
        finish_umbra_column(
            seed,
            wx0 + lane as i64,
            wz,
            canyon_arr[lane],
            plateau_arr[lane],
            ridge_arr[lane],
            ceil_dome_arr[lane],
            ceil_rib_arr[lane],
            stal_arr[lane],
            moss_arr[lane],
        )
    })
}

/// Evaluates a single Umbra column's floor height (matching the SIMD batch evaluator).
pub fn evaluate_umbra_column_y(seed: u64, wx: i64, wz: i64) -> i64 {
    evaluate_umbra_column(seed, wx, wz).floor_y
}

#[inline]
fn is_in_sanctuary_clearing(wx: i64, wz: i64) -> bool {
    let dx = wx - 4;
    let dz = wz - 2;
    dx * dx + dz * dz <= 18 * 18
}

/// Generates a deterministic 64³ chunk for **Dimension 2: Umbra** (`Y = -128..+192`, `cy = -2..=2`)
/// using 8-column `wide::f32x8` SIMD terrain & cathedral-vault evaluation.
pub fn generate_umbra_chunk(seed: u64, pos: ChunkPos) -> Chunk64 {
    let base_x = pos.0.x as i64 * CHUNK_SIZE as i64;
    let base_y = pos.0.y as i64 * CHUNK_SIZE as i64;
    let base_z = pos.0.z as i64 * CHUNK_SIZE as i64;
    let mut chunk = Chunk64::new_empty(pos);

    if base_y + CHUNK_SIZE as i64 <= UMBRA_MIN_Y || base_y >= UMBRA_MAX_Y {
        return chunk;
    }

    // Fast path for deep volcanic undercrust (`cy = -2`: `-128..-64`):
    // 4×4×4 trilinear 17³ fissure lattice (4,913 samples vs 245,760 -> ~50× faster!).
    if base_y + CHUNK_SIZE as i64 <= -64 {
        const STEP: usize = 4;
        const GRID: usize = CHUNK_SIZE / STEP + 1;
        let mut fissure_grid = [0.0f32; GRID * GRID * GRID];
        for gy in 0..GRID {
            let fy = (base_y + (gy * STEP) as i64) as f32 * 0.045;
            for gz in 0..GRID {
                let fz = (base_z + (gz * STEP) as i64) as f32 * 0.032;
                for gx in 0..GRID {
                    let fx = (base_x + (gx * STEP) as i64) as f32 * 0.032;
                    fissure_grid[(gy * GRID + gz) * GRID + gx] =
                        simplex_3d(fx, fy, fz, seed ^ 0x03B2_DEE9);
                }
            }
        }

        #[inline]
        fn sample_trilinear(
            grid: &[f32; GRID * GRID * GRID],
            x: usize,
            y: usize,
            z: usize,
        ) -> f32 {
            let gx = x >> 2;
            let gy = y >> 2;
            let gz = z >> 2;
            let fx = (x & 3) as f32 * 0.25;
            let fy = (y & 3) as f32 * 0.25;
            let fz = (z & 3) as f32 * 0.25;

            let idx000 = (gy * GRID + gz) * GRID + gx;
            let idx100 = idx000 + 1;
            let idx010 = idx000 + GRID * GRID;
            let idx110 = idx010 + 1;
            let idx001 = idx000 + GRID;
            let idx101 = idx001 + 1;
            let idx011 = idx010 + GRID;
            let idx111 = idx011 + 1;

            let x00 = grid[idx000] + (grid[idx100] - grid[idx000]) * fx;
            let x10 = grid[idx010] + (grid[idx110] - grid[idx010]) * fx;
            let x01 = grid[idx001] + (grid[idx101] - grid[idx001]) * fx;
            let x11 = grid[idx011] + (grid[idx111] - grid[idx011]) * fx;

            let y0 = x00 + (x10 - x00) * fy;
            let y1 = x01 + (x11 - x01) * fy;
            y0 + (y1 - y0) * fz
        }

        // Process brick-by-brick (`8×8×8` bricks): solid rock & bedrock bricks far from any fissure
        // fill in O(1) via `fill_brick` (0 heap bytes & ~15× faster than per-voxel `set`!).
        const BRICKS: usize = CHUNK_SIZE / 8;
        for by in 0..BRICKS {
            let y_base = by * 8;
            let wy0 = base_y + y_base as i64;
            let has_bedrock = wy0 <= UMBRA_BEDROCK_TOP_Y;
            for bz in 0..BRICKS {
                let z_base = bz * 8;
                for bx in 0..BRICKS {
                    let x_base = bx * 8;
                    // Each 8×8×8 brick spans 3×3×3 lattice points in the 4-step grid (`2*bx..=2*bx+2`).
                    let mut min_n = f32::MAX;
                    for dy in 0..=2 {
                        let gy = by * 2 + dy;
                        for dz in 0..=2 {
                            let gz = bz * 2 + dz;
                            for dx in 0..=2 {
                                let gx = bx * 2 + dx;
                                let v = fissure_grid[(gy * GRID + gz) * GRID + gx];
                                if v < min_n {
                                    min_n = v;
                                }
                            }
                        }
                    }
                    if min_n >= -0.46 {
                        let mat = if has_bedrock {
                            if ((bx ^ bz) & 1) == 0 {
                                VoxelId::OBSIDIAN
                            } else {
                                VoxelId::UMBRA_BASALT
                            }
                        } else {
                            match (bx + by * 3 + bz) & 7 {
                                0 => VoxelId::OBSIDIAN,
                                3 | 6 => VoxelId::BASALT,
                                _ => VoxelId::UMBRA_BASALT,
                            }
                        };
                        chunk.fill_brick(bx, by, bz, mat);
                        continue;
                    }

                    for ly in 0..8 {
                        let y = y_base + ly;
                        let wy = base_y + y as i64;
                        for lz in 0..8 {
                            let z = z_base + lz;
                            let wz = base_z + z as i64;
                            for lx in 0..8 {
                                let x = x_base + lx;
                                let wx = base_x + x as i64;
                                if wy <= UMBRA_BEDROCK_TOP_Y {
                                    let mat = if wy <= UMBRA_MIN_Y + 1 || ((wx ^ wz) & 3) == 0 {
                                        VoxelId::OBSIDIAN
                                    } else {
                                        VoxelId::UMBRA_BASALT
                                    };
                                    chunk.set(x, y, z, mat);
                                    continue;
                                }
                                let n = sample_trilinear(&fissure_grid, x, y, z);
                                if n < -0.58 {
                                    if wy <= -104 {
                                        chunk.set(x, y, z, VoxelId::LAVA_MAGMA);
                                    }
                                    continue;
                                }
                                let roll = hash_f32_3(wx, wy, wz, seed ^ 0x03B2_572A);
                                let mat = if n < -0.50 && roll > 0.78 {
                                    VoxelId::UMBRA_CRYSTAL
                                } else if roll > 0.78 {
                                    VoxelId::OBSIDIAN
                                } else if (wy & 3) == 0 {
                                    VoxelId::BASALT
                                } else {
                                    VoxelId::UMBRA_BASALT
                                };
                                chunk.set(x, y, z, mat);
                            }
                        }
                    }
                }
            }
        }
        return chunk;
    }

    // 1. Precompute 64×64 cathedral floor + vaulted ceiling table via 8-wide SIMD batches!
    let mut cols = [UmbraColumn {
        floor_y: 0,
        ceil_y: 150,
        is_pillar: false,
        is_fissure_rib: false,
        stalactite_len: 0,
        moss_val: 0.0,
    }; CHUNK_SIZE * CHUNK_SIZE];

    for z in 0..CHUNK_SIZE {
        let wz = base_z + z as i64;
        for lx in (0..CHUNK_SIZE).step_by(8) {
            let batch = evaluate_umbra_columns_x8(seed, base_x + lx as i64, wz);
            cols[z * CHUNK_SIZE + lx..z * CHUNK_SIZE + lx + 8].copy_from_slice(&batch);
        }
    }

    // 2. Fill volcanic terraced plateaus, glowing lava rivers, cathedral pillars, vaulted crystal ceiling & stalactites!
    for z in 0..CHUNK_SIZE {
        let wz = base_z + z as i64;
        for x in 0..CHUNK_SIZE {
            let wx = base_x + x as i64;
            let col = cols[z * CHUNK_SIZE + x];
            let stal_tip_y = col.ceil_y - col.stalactite_len;
            let surface_roll = hash_f32_2(wx, wz, seed ^ 0x03B2_F00D);

            // Detect steep volcanic cliff faces for obsidian/basalt banding
            let steep = if x + 1 < CHUNK_SIZE && z + 1 < CHUNK_SIZE {
                let hx = cols[z * CHUNK_SIZE + x + 1].floor_y;
                let hz = cols[(z + 1) * CHUNK_SIZE + x].floor_y;
                (col.floor_y - hx).abs().max((col.floor_y - hz).abs()) >= 2
            } else {
                false
            };

            for y in 0..CHUNK_SIZE {
                let wy = base_y + y as i64;

                // Cathedral structural pillar connecting floor to ceiling
                if col.is_pillar {
                    let mat = if (wy % 14 == 0) && surface_roll > 0.45 {
                        VoxelId::GLOW_RUNE_CYAN
                    } else if ((wx + wz + wy) & 3) == 0 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::UMBRA_BASALT
                    };
                    chunk.set(x, y, z, mat);
                    continue;
                }

                // Monumental vaulted ceiling arches (`wy >= ceil_y`)
                if wy >= col.ceil_y {
                    let from_vault = wy - col.ceil_y;
                    let mat = if from_vault <= 1 && col.is_fissure_rib && surface_roll > 0.34 {
                        // Dramatic glowing crystal & cyan rune fissures tracing cathedral vault ribs!
                        if surface_roll > 0.78 {
                            VoxelId::GLOW_RUNE_CYAN
                        } else {
                            VoxelId::UMBRA_CRYSTAL
                        }
                    } else if from_vault <= 3 && ((wx ^ wz) & 7 == 0 || surface_roll > 0.80) {
                        VoxelId::OBSIDIAN
                    } else if (wy / 4) & 1 == 0 {
                        VoxelId::UMBRA_BASALT
                    } else {
                        VoxelId::BASALT
                    };
                    chunk.set(x, y, z, mat);
                    continue;
                }

                // Hanging jagged stalactites descending from vaulted ceiling (`stal_tip_y <= wy < ceil_y`)
                if col.stalactite_len > 0 && wy >= stal_tip_y {
                    let mat = if wy <= stal_tip_y + 2 {
                        if surface_roll > 0.40 {
                            VoxelId::UMBRA_CRYSTAL
                        } else {
                            VoxelId::AMETHYST_CRYSTAL
                        }
                    } else if (wy & 1) == 0 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::UMBRA_BASALT
                    };
                    chunk.set(x, y, z, mat);
                    continue;
                }

                // Open cathedral cavern void above floor & lava level
                if wy > col.floor_y {
                    if wy <= UMBRA_LAVA_LEVEL {
                        chunk.set(x, y, z, VoxelId::LAVA_MAGMA);
                    }
                    continue;
                }

                // Volcanic terraced floor & deep strata (`wy <= floor_y`)
                let depth = col.floor_y - wy;
                let vox = if depth == 0 && col.floor_y > UMBRA_LAVA_LEVEL && !steep {
                    if col.moss_val > 0.10 {
                        VoxelId::UMBRA_MOSS
                    } else if surface_roll > 0.82 {
                        VoxelId::ASH
                    } else if surface_roll > 0.66 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::UMBRA_BASALT
                    }
                } else if depth == 0 && col.floor_y <= UMBRA_LAVA_LEVEL {
                    // Glowing obsidian magma riverbed
                    if surface_roll > 0.55 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::BASALT
                    }
                } else if steep && (wy % 6 == 0) {
                    VoxelId::OBSIDIAN
                } else if depth <= 3 && surface_roll > 0.72 {
                    VoxelId::BASALT
                } else if (wy + (wx >> 3)) % 9 == 0 {
                    VoxelId::OBSIDIAN
                } else {
                    VoxelId::UMBRA_BASALT
                };
                chunk.set(x, y, z, vox);
            }
        }
    }

    // 3. Cascading volcanic lavafalls pouring down basalt cliffs into the magma river!
    stamp_lavafalls(seed, &mut chunk, base_x, base_y, base_z);

    // 4. Giant glowing `UMBRA_CRYSTAL` clusters, bioluminescent mushroom groves & glowing floor flora!
    stamp_umbra_groves_and_crystals(seed, &mut chunk, base_x, base_y, base_z, &cols);

    // 5. Hovering shattered obsidian monoliths inlaid with `STAINED_GLASS_VIOLET` & `GLOW_RUNE_CYAN`!
    stamp_hovering_monoliths(seed, &mut chunk, base_x, base_y, base_z);

    // 6. Umbra Obsidian Sanctuary Overlook & active Umbra Return Portal near `(0, surface, 0)`!
    stamp_umbra_sanctuary(seed, &mut chunk, base_x, base_y, base_z);

    chunk
}

/// Stamps glowing vertical lavafalls cascading off volcanic canyon cliffs into `UMBRA_LAVA_LEVEL`.
fn stamp_lavafalls(seed: u64, chunk: &mut Chunk64, base_x: i64, base_y: i64, base_z: i64) {
    if base_y > 68 || base_y + CHUNK_SIZE as i64 <= UMBRA_LAVA_LEVEL {
        return;
    }

    let stamp_fall = |chunk: &mut Chunk64, fx: i64, fz: i64, top_y: i64| {
        if fx + 2 < base_x
            || fx - 2 >= base_x + CHUNK_SIZE as i64
            || fz + 2 < base_z
            || fz - 2 >= base_z + CHUNK_SIZE as i64
        {
            return;
        }
        let y0 = (UMBRA_LAVA_LEVEL + 1).max(base_y);
        let y1 = top_y.min(base_y + CHUNK_SIZE as i64 - 1);
        for wy in y0..=y1 {
            for dz in 0..=1i64 {
                for dx in 0..=1i64 {
                    set_inside(chunk, base_x, base_y, base_z, fx + dx, wy, fz + dz, VoxelId::LAVA_MAGMA);
                }
            }
        }
    };

    for &(hx, hz, hy) in &HERO_LAVAFALLS {
        stamp_fall(chunk, hx, hz, hy);
    }

    // Procedural lavafalls scattered along volcanic cliff edges
    const CELL: i64 = 64;
    let min_gx = (base_x - 4).div_euclid(CELL);
    let max_gx = (base_x + CHUNK_SIZE as i64 + 4).div_euclid(CELL);
    let min_gz = (base_z - 4).div_euclid(CELL);
    let max_gz = (base_z + CHUNK_SIZE as i64 + 4).div_euclid(CELL);
    for gz in min_gz..=max_gz {
        for gx in min_gx..=max_gx {
            if hash_f32_2(gx, gz, seed ^ 0x03B2_1A7A) > 0.42 {
                continue;
            }
            let wx = gx * CELL + (hash_f32_2(gx, gz, seed ^ 0x03B2_1A71) * 56.0) as i64 + 4;
            let wz = gz * CELL + (hash_f32_2(gx, gz, seed ^ 0x03B2_1A72) * 56.0) as i64 + 4;
            if is_in_sanctuary_clearing(wx, wz) {
                continue;
            }
            let c0 = evaluate_umbra_column(seed, wx, wz);
            let cn = evaluate_umbra_column(seed, wx, wz + 5);
            if c0.floor_y >= 10 && cn.floor_y <= UMBRA_LAVA_LEVEL + 2 {
                stamp_fall(chunk, wx, wz + 2, c0.floor_y);
            }
        }
    }
}

/// Stamps giant glowing `UMBRA_CRYSTAL` clusters, giant bioluminescent magenta/cyan mushrooms,
/// and floor bioluminescence across volcanic plateaus.
fn stamp_umbra_groves_and_crystals(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
    cols: &[UmbraColumn; CHUNK_SIZE * CHUNK_SIZE],
) {
    if base_y > 96 || base_y + CHUNK_SIZE as i64 <= UMBRA_LAVA_LEVEL {
        return;
    }

    // 1. Small scattered floor crystal buds & glowing mushrooms on mossy plateaus
    for z in 0..CHUNK_SIZE {
        let wz = base_z + z as i64;
        for x in 0..CHUNK_SIZE {
            let col = cols[z * CHUNK_SIZE + x];
            if col.is_pillar || col.floor_y <= UMBRA_LAVA_LEVEL + 1 {
                continue;
            }
            let wx = base_x + x as i64;
            if is_in_sanctuary_clearing(wx, wz) {
                continue;
            }
            let ly = col.floor_y + 1 - base_y;
            if !(0..CHUNK_SIZE as i64).contains(&ly) {
                continue;
            }
            let y = ly as usize;
            if !chunk.get(x, y, z).is_air() {
                continue;
            }
            let roll = hash_f32_2(wx, wz, seed ^ 0x03B2_F102);
            if col.moss_val > 0.14 && roll < 0.045 {
                let mat = if roll < 0.015 {
                    VoxelId::UMBRA_CRYSTAL
                } else if roll < 0.030 {
                    VoxelId::GLOW_MUSHROOM_CYAN
                } else {
                    VoxelId::GLOW_MUSHROOM_MAGENTA
                };
                chunk.set(x, y, z, mat);
            }
        }
    }

    // 2. Giant `UMBRA_CRYSTAL` crystal clusters & giant bioluminescent mushrooms (`CELL = 15`, `MARGIN = 8`)
    const CELL: i64 = 15;
    const MARGIN: i64 = 8;
    let min_cx = (base_x - MARGIN).div_euclid(CELL);
    let max_cx = (base_x + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);
    let min_cz = (base_z - MARGIN).div_euclid(CELL);
    let max_cz = (base_z + CHUNK_SIZE as i64 + MARGIN).div_euclid(CELL);

    for cz in min_cz..=max_cz {
        for cx in min_cx..=max_cx {
            let roll = hash_f32_2(cx, cz, seed ^ 0x03B2_6207);
            if roll > 0.72 {
                continue;
            }
            let tx = cx * CELL
                + (hash_f32_2(cx, cz, seed ^ 0x03B2_6201) * (CELL - 4) as f32) as i64
                + 2;
            let tz = cz * CELL
                + (hash_f32_2(cx, cz, seed ^ 0x03B2_6202) * (CELL - 4) as f32) as i64
                + 2;
            if is_in_sanctuary_clearing(tx, tz) {
                continue;
            }

            let col = evaluate_umbra_column(seed, tx, tz);
            if col.is_pillar || col.floor_y <= UMBRA_LAVA_LEVEL + 2 || col.ceil_y - col.floor_y < 24 {
                continue;
            }
            let ty = col.floor_y;

            if roll < 0.36 {
                // Giant multi-prong glowing `UMBRA_CRYSTAL` spire cluster!
                let main_h = 8 + (hash_f32_2(cx, cz, seed ^ 0x03B2_C275) * 10.0) as i64;
                if ty + main_h + 2 < base_y || ty > base_y + CHUNK_SIZE as i64 {
                    continue;
                }
                let lean_x = if (cx & 1) == 0 { 0.22f32 } else { -0.22f32 };
                let lean_z = if (cz & 1) == 0 { 0.18f32 } else { -0.18f32 };

                // Main crystal spire
                for dy in 0..=main_h {
                    let frac = dy as f32 / main_h as f32;
                    let r = ((1.0 - frac * 0.72) * 2.1).max(0.55);
                    let ir = r.ceil() as i64;
                    let ox_c = (dy as f32 * lean_x).round() as i64;
                    let oz_c = (dy as f32 * lean_z).round() as i64;
                    for dz in -ir..=ir {
                        for dx in -ir..=ir {
                            if (dx * dx + dz * dz) as f32 <= r * r {
                                let mat = if dy == main_h / 2 && dx == 0 && dz == 0 {
                                    VoxelId::GLOW_RUNE_CYAN
                                } else if ((dx + dz + dy) & 7) == 0 {
                                    VoxelId::AMETHYST_CRYSTAL
                                } else {
                                    VoxelId::UMBRA_CRYSTAL
                                };
                                set_inside(
                                    chunk,
                                    base_x,
                                    base_y,
                                    base_z,
                                    tx + ox_c + dx,
                                    ty + dy,
                                    tz + oz_c + dz,
                                    mat,
                                );
                            }
                        }
                    }
                }

                // 2 flanking angled crystal shards
                for side in [-1i64, 1i64] {
                    let sh = main_h * 2 / 3;
                    for dy in 0..=sh {
                        let sx = tx + side * (2 + dy / 3);
                        let sz = tz - side * (1 + dy / 4);
                        set_inside(chunk, base_x, base_y, base_z, sx, ty + dy, sz, VoxelId::UMBRA_CRYSTAL);
                        if dy < sh / 2 {
                            set_inside(chunk, base_x, base_y, base_z, sx + side, ty + dy, sz, VoxelId::UMBRA_CRYSTAL);
                        }
                    }
                }
            } else {
                // Giant Bioluminescent Magenta / Cyan Mushroom!
                let stem_h = 7 + (hash_f32_2(cx, cz, seed ^ 0x03B2_3054) * 8.0) as i64;
                if ty + stem_h + 6 < base_y || ty > base_y + CHUNK_SIZE as i64 {
                    continue;
                }
                let cap_r = 4 + (hash_f32_2(cx, cz, seed ^ 0x03B2_3055) * 2.5) as i64;
                let cyan_primary = hash_f32_2(cx, cz, seed ^ 0x03B2_3056) > 0.52;
                let lean = if (cx ^ cz) & 1 == 0 { 1 } else { -1 };

                let mut cur_x = tx;
                for dy in 1..=stem_h {
                    if dy == stem_h / 2 {
                        cur_x += lean;
                    }
                    set_inside(chunk, base_x, base_y, base_z, cur_x, ty + dy, tz, VoxelId::MUSHROOM_STEM);
                    if dy <= 2 {
                        set_inside(chunk, base_x, base_y, base_z, cur_x + 1, ty + dy, tz, VoxelId::MUSHROOM_STEM);
                    }
                }

                let cap_base = ty + stem_h;
                for dy in 0..=3i64 {
                    let r = (cap_r as f32 * (1.0 - dy as f32 * 0.24)).max(1.2);
                    let ir = r.ceil() as i64;
                    for dz in -ir..=ir {
                        for dx in -ir..=ir {
                            let d = ((dx * dx + dz * dz) as f32).sqrt();
                            if d <= r + 0.15 {
                                // Hollow underside dome so giant glowing gills look sculptural!
                                if dy == 0 && d < r - 1.35 {
                                    continue;
                                }
                                let rim = dy == 0 && d >= r - 1.2;
                                let mat = if (cyan_primary && !rim) || (!cyan_primary && rim) {
                                    VoxelId::GLOW_MUSHROOM_CYAN
                                } else {
                                    VoxelId::GLOW_MUSHROOM_MAGENTA
                                };
                                set_inside(
                                    chunk,
                                    base_x,
                                    base_y,
                                    base_z,
                                    cur_x + dx,
                                    cap_base + dy,
                                    tz + dz,
                                    mat,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Stamps hovering shattered obsidian monoliths inlaid with `STAINED_GLASS_VIOLET` & `GLOW_RUNE_CYAN`.
fn stamp_hovering_monoliths(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
) {
    if base_y > 125 || base_y + CHUNK_SIZE as i64 <= 18 {
        return;
    }

    let stamp_one = |chunk: &mut Chunk64, m: &HoverMonolith| {
        let half_h = m.height / 2;
        if m.cx + m.half_w + 6 < base_x
            || m.cx - m.half_w - 6 >= base_x + CHUNK_SIZE as i64
            || m.cz + m.half_w + 6 < base_z
            || m.cz - m.half_w - 6 >= base_z + CHUNK_SIZE as i64
            || m.cy + half_h + 4 < base_y
            || m.cy - half_h - 4 >= base_y + CHUNK_SIZE as i64
        {
            return;
        }

        for dy in -half_h..=half_h {
            let wy = m.cy + dy;
            if wy < base_y || wy >= base_y + CHUNK_SIZE as i64 {
                continue;
            }
            // Shattered horizontal fracture gap across the middle of the hovering monolith!
            if dy == 1 || dy == 2 {
                continue;
            }
            let frac = (dy.abs() as f32) / (half_h as f32).max(1.0);
            let r = ((1.0 - frac * 0.78) * m.half_w as f32).round().max(1.0) as i64;
            let shift_x = (dy * m.lean_x) / 9;

            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs() == r && dz.abs() == r && r >= 2 {
                        continue; // Chamfered octagonal monolith cross-section
                    }
                    let wx = m.cx + dx + shift_x;
                    let wz = m.cz + dz;
                    let is_edge = dx.abs() == r || dz.abs() == r;
                    let mat = if is_edge && (dx == 0 || dz == 0) && dy.abs() <= half_h - 4 {
                        if dy % 4 == 0 {
                            VoxelId::GLOW_RUNE_CYAN
                        } else {
                            VoxelId::STAINED_GLASS_VIOLET
                        }
                    } else if dy == 0 || dy == 3 {
                        // Glowing shattered fracture face!
                        VoxelId::GLOW_RUNE_CYAN
                    } else if hash_f32_3(wx, wy, wz, seed ^ m.salt) > 0.42 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::UMBRA_BASALT
                    };
                    set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
                }
            }
        }

        // Orbiting tiny shattered obsidian fragments hovering beside the monolith
        for &(ox, oy, oz) in &[(-5, 3, -3), (5, -4, 4), (4, 6, -5)] {
            for fy in 0..=2 {
                let mat = if fy == 1 {
                    VoxelId::UMBRA_CRYSTAL
                } else {
                    VoxelId::OBSIDIAN
                };
                set_inside(
                    chunk,
                    base_x,
                    base_y,
                    base_z,
                    m.cx + ox,
                    m.cy + oy + fy,
                    m.cz + oz,
                    mat,
                );
            }
        }
    };

    for m in &HERO_MONOLITHS {
        stamp_one(chunk, m);
    }

    // Procedural hovering monoliths across the dimension (`CELL = 80`)
    const CELL: i64 = 80;
    let min_gx = (base_x - 10).div_euclid(CELL);
    let max_gx = (base_x + CHUNK_SIZE as i64 + 10).div_euclid(CELL);
    let min_gz = (base_z - 10).div_euclid(CELL);
    let max_gz = (base_z + CHUNK_SIZE as i64 + 10).div_euclid(CELL);

    for gz in min_gz..=max_gz {
        for gx in min_gx..=max_gx {
            if hash_f32_2(gx, gz, seed ^ 0x03B2_7700) > 0.54 {
                continue;
            }
            let cx = gx * CELL + (hash_f32_2(gx, gz, seed ^ 0x03B2_7701) * 60.0) as i64 + 10;
            let cz = gz * CELL + (hash_f32_2(gx, gz, seed ^ 0x03B2_7702) * 60.0) as i64 + 10;
            if cx * cx + cz * cz < 90 * 90 {
                continue;
            }
            let cy = 44 + (hash_f32_2(gx, gz, seed ^ 0x03B2_7703) * 44.0) as i64;
            let height = 18 + (hash_f32_2(gx, gz, seed ^ 0x03B2_7704) * 12.0) as i64;
            let half_w = 2 + (hash_f32_2(gx, gz, seed ^ 0x03B2_7705) * 2.0) as i64;
            let lean_x = if (gx ^ gz) & 1 == 0 { 1 } else { -1 };
            stamp_one(
                chunk,
                &HoverMonolith {
                    cx,
                    cy,
                    cz,
                    half_w,
                    height,
                    lean_x,
                    salt: 0x03B2_7709,
                },
            );
        }
    }
}

/// Stamps the **Umbra Obsidian Sanctuary** overlook near `(0, surface, 0)` with an active
/// **Umbra Return Portal** (`PORTAL_UMBRA_FRAME` + `PORTAL_UMBRA_CORE`), blazing `BRAZIER_FIRE`,
/// `GLOW_RUNE_CYAN`, and a commanding open balcony overlooking the magma canyon.
fn stamp_umbra_sanctuary(
    seed: u64,
    chunk: &mut Chunk64,
    base_x: i64,
    base_y: i64,
    base_z: i64,
) {
    let scx = 4i64;
    let scz = 2i64;
    if base_x + CHUNK_SIZE as i64 <= scx - 16
        || base_x > scx + 16
        || base_z + CHUNK_SIZE as i64 <= scz - 16
        || base_z > scz + 16
    {
        return;
    }

    let ground = evaluate_umbra_column_y(seed, scx, scz).clamp(18, 30);
    if base_y > ground + 18 || base_y + CHUNK_SIZE as i64 <= ground - 16 {
        return;
    }

    // 1. Octagonal Obsidian & Basalt Overlook Terrace (`radius ~13`, anchored deeply into cliff rock!)
    for dz in -13i64..=13 {
        for dx in -13i64..=13 {
            let adx = dx.abs();
            let adz = dz.abs();
            if adx + adz > 19 {
                continue; // Octagonal overlook silhouette
            }
            let wx = scx + dx;
            let wz = scz + dz;
            let is_rim = adx == 13 || adz == 13 || adx + adz == 19;
            let floor_y = ground + 1;

            // Deep stepped obsidian foundation pier plunging down into cliffside
            for wy in (ground - 12)..=floor_y {
                let mat = if wy < ground {
                    if ((wx + wz + wy) & 3) == 0 {
                        VoxelId::OBSIDIAN
                    } else {
                        VoxelId::UMBRA_BASALT
                    }
                } else if is_rim {
                    VoxelId::CHISELED_STONE
                } else if (dx == 0 || dz == 0) && adx.max(adz) <= 10 {
                    VoxelId::GLOW_RUNE_CYAN
                } else if (dx + dz) & 1 == 0 {
                    VoxelId::OBSIDIAN
                } else {
                    VoxelId::DARK_RUIN_BRICK
                };
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, mat);
            }

            // Clear headroom above the sanctuary overlook (`floor_y + 1 ..= floor_y + 12`)
            for wy in (floor_y + 1)..=(floor_y + 12) {
                set_inside(chunk, base_x, base_y, base_z, wx, wy, wz, VoxelId::AIR);
            }

            // Low jagged balcony parapet along the dramatic north canyon rim (leaving vista completely open!)
            if is_rim && ((dx + dz) & 1 == 0) && !(dx.abs() <= 3 && dz == -13) {
                set_inside(chunk, base_x, base_y, base_z, wx, floor_y + 1, wz, VoxelId::UMBRA_BASALT);
            }
        }
    }

    let floor_y = ground + 1;

    // 2. Four Corner Obsidian Pedestals with Blazing `BRAZIER_FIRE` & Glowing Crystal Spires
    for &(bx, bz) in &[(-9, -9), (9, -9), (-9, 9), (9, 9)] {
        let wx = scx + bx;
        let wz = scz + bz;
        set_inside(chunk, base_x, base_y, base_z, wx, floor_y + 1, wz, VoxelId::OBSIDIAN);
        set_inside(chunk, base_x, base_y, base_z, wx, floor_y + 2, wz, VoxelId::CHISELED_STONE);
        set_inside(chunk, base_x, base_y, base_z, wx, floor_y + 3, wz, VoxelId::BRAZIER_FIRE);
        // Subtle flanking rune inlay
        set_inside(
            chunk,
            base_x,
            base_y,
            base_z,
            wx - bx.signum(),
            floor_y,
            wz - bz.signum(),
            VoxelId::GLOW_RUNE_CYAN,
        );
    }

    // 3. Active **Umbra Return Portal** at `[10, -4]` (`5×6` arch of `PORTAL_UMBRA_FRAME` + `PORTAL_UMBRA_CORE`)
    let pcx = UMBRA_RETURN_PORTAL_POS[0];
    let pcz = UMBRA_RETURN_PORTAL_POS[1];
    let portal_base_y = floor_y + 1;
    for dy in 0i64..=5 {
        for dx in -2i64..=2 {
            let is_frame = dy == 0 || dy == 5 || dx.abs() == 2;
            let mat = if is_frame {
                VoxelId::PORTAL_UMBRA_FRAME
            } else {
                VoxelId::PORTAL_UMBRA_CORE
            };
            set_inside(chunk, base_x, base_y, base_z, pcx + dx, portal_base_y + dy, pcz, mat);
        }
    }
    // Crown horns, cyan keystone & flanking violet stained-glass obsidian buttresses!
    set_inside(chunk, base_x, base_y, base_z, pcx, portal_base_y + 6, pcz, VoxelId::GLOW_RUNE_CYAN);
    set_inside(chunk, base_x, base_y, base_z, pcx - 2, portal_base_y + 6, pcz, VoxelId::UMBRA_CRYSTAL);
    set_inside(chunk, base_x, base_y, base_z, pcx + 2, portal_base_y + 6, pcz, VoxelId::UMBRA_CRYSTAL);
    for side in [-3i64, 3i64] {
        set_inside(chunk, base_x, base_y, base_z, pcx + side, portal_base_y, pcz, VoxelId::OBSIDIAN);
        set_inside(
            chunk,
            base_x,
            base_y,
            base_z,
            pcx + side,
            portal_base_y + 1,
            pcz,
            VoxelId::STAINED_GLASS_VIOLET,
        );
        set_inside(
            chunk,
            base_x,
            base_y,
            base_z,
            pcx + side,
            portal_base_y + 2,
            pcz,
            VoxelId::STAINED_GLASS_VIOLET,
        );
        set_inside(
            chunk,
            base_x,
            base_y,
            base_z,
            pcx + side,
            portal_base_y + 3,
            pcz,
            VoxelId::UMBRA_CRYSTAL,
        );
    }
}

/// Guaranteed safe, open, scenic standing position in **Umbra** on the Obsidian Sanctuary overlook
/// with a commanding forward sightline across the Return Portal, blazing braziers, glowing magma canyon,
/// hovering monoliths, and giant crystal cathedral.
pub fn find_umbra_spawn(seed: u64) -> Vec3 {
    let sx = UMBRA_SPAWN_XZ[0];
    let sz = UMBRA_SPAWN_XZ[1];
    let cx = sx.div_euclid(CHUNK_SIZE as i64) as i32;
    let cz = sz.div_euclid(CHUNK_SIZE as i64) as i32;
    let approx_y = evaluate_umbra_column_y(seed, 4, 2).clamp(18, 30) + 1;
    let cy = approx_y.div_euclid(CHUNK_SIZE as i64) as i32;
    let chunk = generate_umbra_chunk(seed, ChunkPos::new(cx, cy, cz));
    let base_x = cx as i64 * CHUNK_SIZE as i64;
    let base_y = cy as i64 * CHUNK_SIZE as i64;
    let base_z = cz as i64 * CHUNK_SIZE as i64;

    let lx = (sx - base_x) as usize;
    let lz = (sz - base_z) as usize;
    for ly in (1..(CHUNK_SIZE - 3)).rev() {
        let floor = chunk.get(lx, ly - 1, lz);
        if floor.is_opaque()
            && floor != VoxelId::LAVA_MAGMA
            && chunk.get(lx, ly, lz).is_passable()
            && chunk.get(lx, ly + 1, lz).is_passable()
            && chunk.get(lx, ly + 2, lz).is_passable()
        {
            return Vec3::new(sx as f32 + 0.5, (base_y + ly as i64) as f32, sz as f32 + 0.5);
        }
    }
    Vec3::new(sx as f32 + 0.5, (approx_y + 1) as f32, sz as f32 + 0.5)
}
