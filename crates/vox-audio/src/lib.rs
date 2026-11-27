//! 3D spatial audio, voxel cave acoustics (12-ray DDA enclosure & reverb estimator),
//! and real-time procedural stereo synthesis & generative ambient music engine.

pub mod engine;
pub mod synth;

use std::f32::consts::TAU;

use cpal::traits::HostTrait;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use vox_physics::{VoxelQuery, raycast_voxels};
use vox_voxel::VoxelId;

pub use engine::{AudioEngine, f32_to_i32_sample};
pub use synth::{
    AudioCommand, COMMAND_QUEUE_CAPACITY, MAX_MUSIC_NOTES, MAX_PLUCKED_STRINGS, MAX_SFX_VOICES,
    SynthState,
};

/// Probes the default OS audio host (WASAPI on Windows) safely without panicking on headless hosts.
pub fn has_audio_output_device() -> bool {
    let host = cpal::default_host();
    host.default_output_device().is_some()
}

/// Number of distributed DDA rays cast to evaluate local acoustic enclosure.
pub const ACOUSTIC_RAY_COUNT: usize = 12;
/// Maximum trace distance per acoustic ray in blocks.
pub const ACOUSTIC_MAX_DISTANCE: f32 = 24.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct AcousticEnvironment {
    /// `0.0` = open sky, `1.0` = tightly enclosed stone cavern with rich echo.
    pub cave_enclosure: f32,
    /// Estimated reverberation decay time (RT60-like tail) in seconds.
    pub reverb_decay_secs: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub master_volume: f32,
    pub enable_voxel_reverb: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            master_volume: 0.8,
            enable_voxel_reverb: true,
        }
    }
}

/// Returns the 12 distributed unit ray directions used by [`measure_cave_enclosure`]:
/// - 1 zenith ray (`+Y`, sky openness check)
/// - 5 upper-hemisphere rays at +42° elevation
/// - 6 horizontal surround rays at 0° elevation (60° spacing)
///
/// Avoiding downward floor rays ensures standing on open terrain reports `0.0` enclosure
/// rather than a false floor echo, while stone caves, canyons, and overhangs register cleanly.
pub fn acoustic_ray_directions() -> [Vec3; ACOUSTIC_RAY_COUNT] {
    let mut dirs = [Vec3::Y; ACOUSTIC_RAY_COUNT];
    // 0: straight up to sky
    dirs[0] = Vec3::Y;

    // 1..=5: 5 upper-hemisphere rays at +42° elevation
    let elev = 42.0_f32.to_radians();
    let (se, ce) = elev.sin_cos();
    for i in 0..5 {
        let az = (i as f32 / 5.0) * TAU + 0.31;
        let (sa, ca) = az.sin_cos();
        dirs[1 + i] = Vec3::new(ca * ce, se, sa * ce).normalize();
    }

    // 6..=11: 6 horizontal surround rays
    for i in 0..6 {
        let az = (i as f32 / 6.0) * TAU;
        let (sa, ca) = az.sin_cos();
        dirs[6 + i] = Vec3::new(ca, 0.0, sa);
    }

    dirs
}

/// Acoustic reflectivity coefficient (`0.0..=1.0`) for a hit voxel material.
/// Dense rock, ruins, ice, and crystal reflect sound strongly; soil absorbs moderately;
/// foliage and snow heavily dampen reverb.
#[inline]
pub fn material_acoustic_reflectivity(voxel: VoxelId) -> f32 {
    if voxel.is_air() || voxel.is_water() {
        return 0.0;
    }
    if voxel.is_foliage() {
        return 0.38;
    }
    match voxel {
        VoxelId::SNOW | VoxelId::SNOW_CAP | VoxelId::ASH | VoxelId::MUD => 0.45,
        VoxelId::DIRT
        | VoxelId::GRASS
        | VoxelId::GRASS_AUTUMN
        | VoxelId::GRASS_TAIGA
        | VoxelId::GRASS_SAVANNA
        | VoxelId::GRASS_LAVENDER
        | VoxelId::GRASS_SWAMP
        | VoxelId::PODZOL
        | VoxelId::SAND
        | VoxelId::WHITE_SAND
        | VoxelId::RED_SAND => 0.68,
        VoxelId::BIRCH_LOG
        | VoxelId::OAK_LOG
        | VoxelId::PINE_LOG
        | VoxelId::REDWOOD_LOG
        | VoxelId::CHERRY_LOG
        | VoxelId::ACACIA_LOG
        | VoxelId::CYPRESS_LOG
        | VoxelId::BAMBOO_STALK
        | VoxelId::PALM_LOG
        | VoxelId::MUSHROOM_STEM => 0.78,
        // Hard stone, basalt, obsidian, terracotta, ruin masonry, ice, amethyst crystal, etc.
        _ => 1.0,
    }
}

/// Casts 12 distributed DDA rays (up to 24 blocks) via `vox_physics::raycast_voxels` to measure
/// local voxel cave enclosure (`0.0` open sky .. `1.0` enclosed stone cavern) and reverb decay.
pub fn measure_cave_enclosure(origin: Vec3, world: &impl VoxelQuery) -> AcousticEnvironment {
    const RAY_WEIGHTS: [f32; ACOUSTIC_RAY_COUNT] = [
        2.0, // zenith sky check
        1.2, 1.2, 1.2, 1.2, 1.2, // upper hemisphere ring
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // horizontal surround ring
    ];

    let dirs = acoustic_ray_directions();
    let mut weighted_enclosure = 0.0f32;
    let mut total_weight = 0.0f32;
    let mut hit_dist_sum = 0.0f32;
    let mut hit_count = 0u32;

    for (dir, weight) in dirs.into_iter().zip(RAY_WEIGHTS) {
        total_weight += weight;
        if let Some(hit) = raycast_voxels(origin, dir, ACOUSTIC_MAX_DISTANCE, world) {
            let norm_dist = (hit.distance / ACOUSTIC_MAX_DISTANCE).clamp(0.0, 1.0);
            let proximity = 1.0 - 0.30 * norm_dist;
            let reflectivity = material_acoustic_reflectivity(hit.voxel_id);
            weighted_enclosure += weight * proximity * reflectivity;
            hit_dist_sum += hit.distance;
            hit_count += 1;
        }
    }

    let cave_enclosure = (weighted_enclosure / total_weight).clamp(0.0, 1.0);
    let reverb_decay_secs = if hit_count == 0 || cave_enclosure < 0.01 {
        0.0
    } else {
        let mean_free_path = hit_dist_sum / (hit_count as f32);
        let chamber_scale = (mean_free_path / 12.0).clamp(0.45, 1.5);
        (0.15 + cave_enclosure * 2.05 * (0.65 + 0.35 * chamber_scale)).clamp(0.0, 3.6)
    };

    AcousticEnvironment {
        cave_enclosure,
        reverb_decay_secs,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use glam::Vec3;
    use vox_core::ChunkPos;
    use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

    use super::*;

    fn set_voxel(
        world: &mut HashMap<ChunkPos, Chunk64>,
        wx: i64,
        wy: i64,
        wz: i64,
        voxel: VoxelId,
    ) {
        let cs = CHUNK_SIZE as i64;
        let cpos = ChunkPos::new(
            wx.div_euclid(cs) as i32,
            wy.div_euclid(cs) as i32,
            wz.div_euclid(cs) as i32,
        );
        let chunk = world
            .entry(cpos)
            .or_insert_with(|| Chunk64::new_empty(cpos));
        chunk.set(
            wx.rem_euclid(cs) as usize,
            wy.rem_euclid(cs) as usize,
            wz.rem_euclid(cs) as usize,
            voxel,
        );
    }

    fn build_hollow_chamber(
        half_extent: i64,
        height: i64,
        wall_material: VoxelId,
    ) -> HashMap<ChunkPos, Chunk64> {
        let mut world = HashMap::new();
        for y in 0..=height {
            for z in -half_extent..=half_extent {
                for x in -half_extent..=half_extent {
                    let is_shell = x.abs() == half_extent
                        || z.abs() == half_extent
                        || y == 0
                        || y == height;
                    if is_shell {
                        set_voxel(&mut world, x, y, z, wall_material);
                    }
                }
            }
        }
        world
    }

    #[test]
    fn open_sky_reports_zero_enclosure_and_reverb() {
        let mut open_field = HashMap::new();
        for x in -20..=20 {
            for z in -20..=20 {
                set_voxel(&mut open_field, x, 0, z, VoxelId::GRASS);
            }
        }

        let env = measure_cave_enclosure(Vec3::new(0.5, 2.6, 0.5), &open_field);
        assert!(
            env.cave_enclosure < 0.01,
            "open field should have ~0 enclosure, got {}",
            env.cave_enclosure
        );
        assert!(
            env.reverb_decay_secs < 0.01,
            "open field should have ~0 reverb, got {}",
            env.reverb_decay_secs
        );
    }

    #[test]
    fn enclosed_stone_chamber_reports_strong_cave_enclosure_and_reverb() {
        let cavern = build_hollow_chamber(5, 6, VoxelId::STONE);
        let cave_env = measure_cave_enclosure(Vec3::new(0.5, 2.6, 0.5), &cavern);

        let empty: HashMap<ChunkPos, Chunk64> = HashMap::new();
        let sky_env = measure_cave_enclosure(Vec3::new(0.5, 2.6, 0.5), &empty);

        assert!(
            cave_env.cave_enclosure > 0.85,
            "stone chamber should be strongly enclosed, got {}",
            cave_env.cave_enclosure
        );
        assert!(
            cave_env.reverb_decay_secs > 1.2,
            "stone chamber should have rich reverb, got {}s",
            cave_env.reverb_decay_secs
        );
        assert!(cave_env.cave_enclosure > sky_env.cave_enclosure + 0.8);
        assert!(cave_env.reverb_decay_secs > sky_env.reverb_decay_secs + 1.0);
    }

    #[test]
    fn stone_cavern_is_more_reflective_than_foliage_canopy_and_canyon_is_intermediate() {
        let stone_room = build_hollow_chamber(5, 6, VoxelId::STONE);
        let leaf_room = build_hollow_chamber(5, 6, VoxelId::LEAVES_BIRCH);
        let origin = Vec3::new(0.5, 2.6, 0.5);

        let stone_env = measure_cave_enclosure(origin, &stone_room);
        let leaf_env = measure_cave_enclosure(origin, &leaf_room);
        assert!(
            stone_env.cave_enclosure > leaf_env.cave_enclosure + 0.4,
            "stone ({}) should enclose acoustics far more than leaves ({})",
            stone_env.cave_enclosure,
            leaf_env.cave_enclosure
        );

        // Open-top canyon (walls on X=±4, open sky above): intermediate enclosure.
        let mut canyon = HashMap::new();
        for y in 0..=10 {
            for z in -16..=16 {
                set_voxel(&mut canyon, -4, y, z, VoxelId::TERRACOTTA_RED);
                set_voxel(&mut canyon, 4, y, z, VoxelId::TERRACOTTA_RED);
            }
        }
        let canyon_env = measure_cave_enclosure(origin, &canyon);
        assert!(
            canyon_env.cave_enclosure > 0.15 && canyon_env.cave_enclosure < 0.75,
            "canyon should have intermediate acoustic enclosure, got {}",
            canyon_env.cave_enclosure
        );
    }

    #[test]
    fn cpal_output_probe_is_safe_on_any_host() {
        let _available = has_audio_output_device();
    }
}
