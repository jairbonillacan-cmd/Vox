//! Native voxel physics: exact 3D DDA raycasting, swept AABB collision with high-speed
//! substepping, automatic 1-block step-up, coyote time, jump buffering, water buoyancy,
//! and momentum-preserving grappling hook swing physics.

pub mod controller;
pub mod feel;
pub mod raycast;
pub mod weather;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vox_core::WorldPos;

pub use controller::{
    AETHERIUM_MIN_SAFE_Y, APEX_HANG_GRAVITY_MULT, APEX_HANG_SPEED_THRESHOLD, COYOTE_TIME_SECS,
    CROUCH_EYE_HEIGHT, CROUCH_LEDGE_MAX_DROP, FALL_GRAVITY_MULT, FOOTSTEP_STRIDE_METERS,
    GRAPPLE_MAX_RANGE, GRAVITY, GrappleState, JUMP_BUFFER_SECS, JUMP_VELOCITY, LAVA_BACKWARD_NUDGE,
    LAVA_BOUNCE_COOLDOWN_SECS, LAVA_BOUNCE_VELOCITY, MANTLE_COOLDOWN_SECS, MANTLE_EXIT_VELOCITY_Y,
    MANTLE_MAX_HEIGHT, MANTLE_MIN_HEIGHT, MAX_FALL_SPEED, MAX_GRAVITY_SCALE, MAX_HEAD_WATER_DEPTH,
    MAX_STEP_HEIGHT, MIN_GRAVITY_SCALE, MovementMode, OVERWORLD_MIN_SAFE_Y, PLAYER_EYE_HEIGHT,
    PLAYER_HALF_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH, PlayerController, PlayerInput,
    SPRINT_JUMP_BOOST, SUBSTEP_SPEED_THRESHOLD, UMBRA_MIN_SAFE_Y, VARIABLE_JUMP_CUT_MULT,
    VARIABLE_JUMP_CUT_SPEED, WATER_EXIT_HOP_VELOCITY, can_place_block, dimension_min_safe_y,
    player_aabb,
};
pub use feel::{
    BlockBreaker, CameraFeel, FRAGILE_TAP_MAX_DURATION_SECS, GRAPPLE_FOV_OFFSET_DEG,
    HAND_SWING_SECS, MAX_STRAFE_ROLL_RAD, OVERWORLD_BEDROCK_CEILING_Y, PORTAL_COOLDOWN_SECS,
    PORTAL_DWELL_SECS, POST_BREAK_COOLDOWN_SECS, PortalTracker, SPRINT_FOV_OFFSET_DEG,
    UMBRA_BEDROCK_CEILING_Y, is_unbreakable, material_break_duration,
};
pub use raycast::{
    FnVoxelQuery, VoxelHit, VoxelQuery, is_solid_voxel, is_targetable_voxel,
    raycast_targetable_voxels, raycast_voxels, raycast_voxels_with,
};
pub use weather::{WeatherController, WeatherTickResult, resolve_weather_for_environment};

/// Axis-aligned bounding box in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    #[inline]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Unit `1×1×1` bounding box for the integer voxel at `pos`.
    #[inline]
    pub fn block(pos: WorldPos) -> Self {
        let min = pos.as_vec3();
        Self {
            min,
            max: min + Vec3::ONE,
        }
    }

    /// Returns `true` if the open interiors of `self` and `other` overlap (touching faces do not).
    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }

    #[inline]
    pub fn translated(&self, offset: Vec3) -> Self {
        Self {
            min: self.min + offset,
            max: self.max + offset,
        }
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use glam::Vec3;
    use vox_core::{ChunkPos, WorldPos};
    use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

    use super::*;

    fn set_world_voxel(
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

    fn flat_floor_world(floor_y: i64, half_extent: i64) -> HashMap<ChunkPos, Chunk64> {
        let mut world = HashMap::new();
        for x in -half_extent..=half_extent {
            for z in -half_extent..=half_extent {
                set_world_voxel(&mut world, x, floor_y, z, VoxelId::STONE);
            }
        }
        world
    }

    #[test]
    fn dda_raycast_hits_exact_face_adjacent_and_distance() {
        let mut world = HashMap::new();
        set_world_voxel(&mut world, 4, 10, 0, VoxelId::STONE);
        set_world_voxel(&mut world, -3, 10, -2, VoxelId::GRANITE);
        // Water in front of a block should be ignored by standard solid raycast.
        set_world_voxel(&mut world, 2, 10, 0, VoxelId::WATER);

        // +X ray from (0.5, 10.5, 0.5) hits -X face of (4, 10, 0) at exact distance 3.5.
        let hit = raycast_voxels(Vec3::new(0.5, 10.5, 0.5), Vec3::X, 16.0, &world)
            .expect("should hit stone block");
        assert_eq!(hit.voxel_pos, WorldPos::new(4, 10, 0));
        assert_eq!(hit.adjacent_pos, WorldPos::new(3, 10, 0));
        assert_eq!(hit.face_normal, [-1, 0, 0]);
        assert_eq!(hit.voxel_id, VoxelId::STONE);
        assert!((hit.distance - 3.5).abs() < 1e-4, "dist={}", hit.distance);

        // Downward -Y ray hits +Y face of (4, 10, 0) (top at y=11.0) from y=14.25 -> dist=3.25.
        let down = raycast_voxels(Vec3::new(4.5, 14.25, 0.5), Vec3::NEG_Y, 8.0, &world)
            .expect("should hit top face");
        assert_eq!(down.voxel_pos, WorldPos::new(4, 10, 0));
        assert_eq!(down.adjacent_pos, WorldPos::new(4, 11, 0));
        assert_eq!(down.face_normal, [0, 1, 0]);
        assert!((down.distance - 3.25).abs() < 1e-4);

        // Negative-coordinate chunk lookup across chunk boundaries (-X, -Z).
        let neg = raycast_voxels(
            Vec3::new(0.5, 10.5, -1.5),
            Vec3::new(-1.0, 0.0, 0.0),
            10.0,
            &world,
        )
        .expect("should hit negative chunk block");
        assert_eq!(neg.voxel_pos, WorldPos::new(-3, 10, -2));
        assert_eq!(neg.adjacent_pos, WorldPos::new(-2, 10, -2));
        assert_eq!(neg.face_normal, [1, 0, 0]);
        assert_eq!(neg.voxel_id, VoxelId::GRANITE);
        assert!((neg.distance - 2.5).abs() < 1e-4);

        // Out-of-range miss returns None.
        assert!(raycast_voxels(Vec3::new(0.5, 10.5, 0.5), Vec3::X, 3.0, &world).is_none());

        // Blanket impl works on &HashMap reference directly as well.
        let map_ref: &HashMap<ChunkPos, Chunk64> = &world;
        assert!(raycast_voxels(Vec3::new(0.5, 10.5, 0.5), Vec3::X, 8.0, &map_ref).is_some());
    }

    #[test]
    fn swept_aabb_stops_on_floor_and_wall_even_at_high_speed() {
        let mut world = flat_floor_world(0, 16);
        // Build a 1-block-thin wall at x = 5, y = 1..=5.
        for y in 1..=5 {
            for z in -4..=4 {
                set_world_voxel(&mut world, 5, y, z, VoxelId::BASALT);
            }
        }

        // Drop player from y = 12 onto floor at y = 0 (top face y = 1.0) at high falling speed.
        let mut player = PlayerController::new(Vec3::new(0.5, 12.0, 0.5));
        player.velocity.y = -35.0;
        let idle = PlayerInput::default();
        for _ in 0..60 {
            player.update(&idle, 1.0 / 60.0, &world);
        }
        assert!(player.on_ground, "player should land cleanly on floor");
        assert!(
            (player.position.y - 1.0).abs() < 1e-3,
            "expected y=1.0, got {}",
            player.position.y
        );
        assert!(player.velocity.y.abs() < 1e-4);

        // Launch player at 38 m/s straight into the 1-block-thick wall at x = 5 -> zero tunneling!
        player.position = Vec3::new(2.0, 1.0, 0.5);
        player.velocity = Vec3::new(38.0, 0.0, 0.0);
        for _ in 0..20 {
            player.update(&idle, 1.0 / 30.0, &world);
        }
        assert!(
            player.position.x + PLAYER_HALF_WIDTH <= 5.0 + 1e-3,
            "player tunneled through wall: x={}",
            player.position.x
        );
        assert!(
            player.position.x > 4.5,
            "player should reach right up to wall: x={}",
            player.position.x
        );
    }

    #[test]
    fn auto_step_climbs_one_block_ledge_and_blocks_two_block_wall() {
        let mut world = flat_floor_world(0, 12);
        // 1-block step at x = 3..=6, y = 1.
        for x in 3..=6 {
            for z in -2..=2 {
                set_world_voxel(&mut world, x, 1, z, VoxelId::GRASS);
            }
        }
        // 2-block wall at x = 7, y = 2..=3 (total height 2 above the step).
        for y in 2..=3 {
            for z in -2..=2 {
                set_world_voxel(&mut world, 7, y, z, VoxelId::STONE);
            }
        }

        let mut player = PlayerController::new(Vec3::new(1.5, 1.0, 0.5)).with_look(0.0, 0.0);
        let walk_fwd = PlayerInput {
            forward: true,
            ..Default::default()
        };

        // Settle on ground first, then walk forward into the 1-block step.
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(player.on_ground);

        for _ in 0..60 {
            player.update(&walk_fwd, 1.0 / 60.0, &world);
        }

        assert!(
            (player.position.y - 2.0).abs() < 1e-3,
            "player should auto-step onto y=2.0 ledge, got y={}",
            player.position.y
        );
        assert!(
            player.position.x > 3.2,
            "player should advance onto ledge, got x={}",
            player.position.x
        );

        // Keep walking into the 2-block wall at x = 7: must NOT climb it.
        for _ in 0..90 {
            player.update(&walk_fwd, 1.0 / 60.0, &world);
        }
        assert!(
            (player.position.y - 2.0).abs() < 1e-3,
            "player must not climb 2-block wall, got y={}",
            player.position.y
        );
        assert!(
            player.position.x + PLAYER_HALF_WIDTH <= 7.0 + 1e-3,
            "player must stop at 2-block wall, got x={}",
            player.position.x
        );
    }

    #[test]
    fn coyote_time_and_jump_buffer_enable_responsive_jumps() {
        let mut world = HashMap::new();
        // Elevated platform at y = 10, x in [0..=2].
        for x in 0..=2 {
            for z in -1..=1 {
                set_world_voxel(&mut world, x, 10, z, VoxelId::STONE);
            }
        }

        let mut player = PlayerController::new(Vec3::new(2.8, 11.0, 0.5)).with_look(0.0, 0.0);
        let walk = PlayerInput {
            forward: true,
            ..Default::default()
        };
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(player.on_ground);

        // Walk off the ledge until airborne, then wait 0.06s (< 0.12s coyote window).
        for _ in 0..15 {
            player.update(&walk, 1.0 / 60.0, &world);
            if !player.on_ground {
                break;
            }
        }
        assert!(!player.on_ground, "player should have walked off the ledge");
        for _ in 0..3 {
            player.update(&walk, 1.0 / 60.0, &world);
        }
        assert!(player.coyote_timer > 0.0);

        // Trigger jump mid-air within coyote window!
        let jump_in = PlayerInput {
            forward: true,
            jump: true,
            jump_pressed: true,
            ..Default::default()
        };
        player.update(&jump_in, 1.0 / 60.0, &world);
        assert!(
            player.velocity.y > 7.5,
            "coyote jump should launch upward, vy={}",
            player.velocity.y
        );

        // Verify jump buffer: press jump slightly before landing on a floor at y = 0.
        let floor = flat_floor_world(0, 8);
        let mut falling = PlayerController::new(Vec3::new(0.5, 1.35, 0.5));
        falling.velocity.y = -6.0;
        falling.update(
            &PlayerInput {
                jump: true,
                jump_pressed: true,
                ..Default::default()
            },
            1.0 / 60.0,
            &floor,
        );
        // Continue falling briefly with jump released; buffered jump fires immediately upon touchdown.
        let mut launched_up = false;
        for _ in 0..10 {
            falling.update(&PlayerInput::default(), 1.0 / 60.0, &floor);
            if falling.velocity.y > 7.0 {
                launched_up = true;
                break;
            }
        }
        assert!(launched_up, "buffered jump should fire immediately on landing");
    }

    #[test]
    fn water_buoyancy_floats_submerged_player_toward_surface() {
        let mut world = flat_floor_world(0, 8);
        // Fill deep water pool y = 1..=8.
        for y in 1..=8 {
            for x in -4..=4 {
                for z in -4..=4 {
                    set_world_voxel(&mut world, x, y, z, VoxelId::WATER);
                }
            }
        }

        // Start fully submerged near the bottom of the pool.
        let mut player = PlayerController::new(Vec3::new(0.5, 2.0, 0.5));
        let start_y = player.position.y;
        let idle = PlayerInput::default();

        for _ in 0..180 {
            player.update(&idle, 1.0 / 60.0, &world);
        }

        assert!(player.in_water, "player should detect water");
        assert!(
            player.position.y > start_y + 3.5,
            "buoyancy should float submerged player upward: start={start_y}, end={}",
            player.position.y
        );
        assert!(
            !player.head_submerged,
            "buoyancy should equilibrate with head near/above water surface: y={}",
            player.position.y
        );
    }

    #[test]
    fn grappling_hook_latches_pulls_and_boosts_on_release() {
        let mut world = flat_floor_world(0, 24);
        // High anchor pillar at (16, 14, 0).
        for y in 1..=16 {
            set_world_voxel(&mut world, 16, y, 0, VoxelId::RUIN_BRICK);
        }

        let mut player = PlayerController::new(Vec3::new(0.5, 1.0, 0.5));
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);

        let eye = player.eye_position();
        let target_dir = (Vec3::new(16.0, 14.5, 0.5) - eye).normalize();
        let hit = player
            .fire_grapple(eye, target_dir, GRAPPLE_MAX_RANGE, &world)
            .expect("grapple should latch onto pillar");
        assert_eq!(hit.voxel_pos, WorldPos::new(16, 14, 0));
        assert!(player.grapple.active);
        assert!(player.grapple_rope_endpoints().is_some());

        let reel_input = PlayerInput {
            grapple_reel: true,
            ..Default::default()
        };
        for _ in 0..50 {
            player.update(&reel_input, 1.0 / 60.0, &world);
        }

        assert!(
            player.position.x > 4.0 && player.position.y > 3.5,
            "grapple should pull player forward and upward: pos={:?}",
            player.position
        );
        assert!(player.speed_mps > 5.0, "speed_mps={}", player.speed_mps);

        let speed_before_release = player.velocity.length();
        player.release_grapple();
        assert!(!player.grapple.active);
        assert!(player.grapple_rope_endpoints().is_none());
        assert!(
            player.velocity.length() > speed_before_release,
            "release should apply momentum boost: before={speed_before_release}, after={}",
            player.velocity.length()
        );
    }

    #[test]
    fn can_place_block_prevents_overlapping_player_aabb() {
        let feet = Vec3::new(0.5, 1.0, 0.5);
        // Voxels occupied by the player's legs (y=1) and head (y=2).
        assert!(!can_place_block(feet, WorldPos::new(0, 1, 0)));
        assert!(!can_place_block(feet, WorldPos::new(0, 2, 0)));

        // Floor directly underneath, ceiling above, and adjacent walls are valid placement sites.
        assert!(can_place_block(feet, WorldPos::new(0, 0, 0)));
        assert!(can_place_block(feet, WorldPos::new(0, 3, 0)));
        assert!(can_place_block(feet, WorldPos::new(1, 1, 0)));
        assert!(can_place_block(feet, WorldPos::new(-1, 1, 0)));
    }

    #[test]
    fn fly_mode_toggles_cleanly_and_moves_in_3d() {
        let world = flat_floor_world(0, 8);
        let mut player = PlayerController::new(Vec3::new(0.5, 1.0, 0.5));
        assert_eq!(player.mode, MovementMode::Walk);
        assert_eq!(player.toggle_mode(), MovementMode::Fly);

        let fly_up = PlayerInput {
            forward: true,
            jump: true,
            sprint: true,
            ..Default::default()
        };
        for _ in 0..30 {
            player.update(&fly_up, 1.0 / 60.0, &world);
        }
        assert!(player.position.y > 10.0);
        assert!(player.position.x > 10.0);
        assert!(player.speed_mps > 20.0);
        assert_eq!(player.toggle_mode(), MovementMode::Walk);
    }

    #[test]
    fn aetherium_gravity_scale_gives_buoyant_jump_and_clamps_safely() {
        let world = flat_floor_world(0, 8);
        let jump_in = PlayerInput {
            jump: true,
            jump_pressed: true,
            ..Default::default()
        };

        let mut earth = PlayerController::new(Vec3::new(0.5, 1.0, 0.5));
        earth.set_dimension_gravity(vox_core::DimensionId::Overworld);
        assert!((earth.gravity_scale - 1.0).abs() < 1e-6);

        let mut aether = PlayerController::new(Vec3::new(0.5, 1.0, 0.5));
        aether.set_dimension_gravity(vox_core::DimensionId::Aetherium);
        assert!((aether.gravity_scale - 0.65).abs() < 1e-6);

        // Settle both on ground, then trigger identical jump.
        earth.step(&PlayerInput::default(), 1.0 / 60.0, &world);
        aether.step(&PlayerInput::default(), 1.0 / 60.0, &world);
        earth.step(&jump_in, 1.0 / 60.0, &world);
        aether.step(&jump_in, 1.0 / 60.0, &world);

        let jump_hold = PlayerInput {
            jump: true,
            ..Default::default()
        };
        let mut earth_peak = 1.0f32;
        let mut aether_peak = 1.0f32;
        for _ in 0..90 {
            earth.step(&jump_hold, 1.0 / 60.0, &world);
            aether.step(&jump_hold, 1.0 / 60.0, &world);
            earth_peak = earth_peak.max(earth.position.y);
            aether_peak = aether_peak.max(aether.position.y);
        }

        // At 0.65× gravity, apex rise should be ~1.54× higher than Overworld!
        assert!(
            aether_peak > earth_peak + 0.6,
            "aether jump should soar noticeably higher: earth={earth_peak}, aether={aether_peak}"
        );

        // Verify clamping and NaN resilience.
        aether.set_gravity_scale(0.01);
        assert!((aether.gravity_scale - MIN_GRAVITY_SCALE).abs() < 1e-6);
        aether.set_gravity_scale(9.0);
        assert!((aether.gravity_scale - MAX_GRAVITY_SCALE).abs() < 1e-6);
        aether.set_gravity_scale(f32::NAN);
        assert!((aether.gravity_scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn landing_impact_and_material_matched_footsteps_trigger() {
        let mut world = HashMap::new();
        for x in -4..=16 {
            for z in -4..=4 {
                set_world_voxel(&mut world, x, 0, z, VoxelId::GRASS);
            }
        }

        // Drop player onto grass floor to verify just_landed_speed & ground_voxel.
        let mut player = PlayerController::new(Vec3::new(0.5, 6.0, 0.5));
        let mut peak_landed_speed = 0.0f32;
        for _ in 0..90 {
            player.step(&PlayerInput::default(), 1.0 / 60.0, &world);
            peak_landed_speed = peak_landed_speed.max(player.just_landed_speed);
            if player.on_ground {
                break;
            }
        }
        assert!(player.on_ground);
        assert!(
            peak_landed_speed > 8.0,
            "expected substantial landing impact speed, got {peak_landed_speed}"
        );
        assert_eq!(player.ground_voxel, VoxelId::GRASS);
        assert_eq!(
            player.ground_voxel.surface_sound(),
            vox_voxel::SurfaceSoundKind::Grass
        );

        // Next idle frame clears just_landed_speed.
        player.step(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert_eq!(player.just_landed_speed, 0.0);

        // Walk forward and count rhythmic footsteps.
        let walk = PlayerInput {
            forward: true,
            ..Default::default()
        };
        let mut footsteps = 0u32;
        for _ in 0..120 {
            player.step(&walk, 1.0 / 60.0, &world);
            if player.footstep_triggered {
                footsteps += 1;
            }
        }
        assert!(
            footsteps >= 4,
            "expected multiple footsteps over ~2s walk, got {footsteps}"
        );
    }

    #[test]
    fn camera_feel_drives_bob_landing_dip_fov_and_swing() {
        let mut feel = CameraFeel::new();

        // Trigger sprint walking & verify view-bob + FOV surge.
        for _ in 0..40 {
            feel.update(1.0 / 60.0, 9.5, true, true, true, false, 0.0);
        }
        assert!(feel.bob_offset.length() > 1e-3);
        assert!(
            feel.fov_offset_deg > 4.5 && feel.fov_offset_deg <= SPRINT_FOV_OFFSET_DEG + 0.05,
            "sprint fov={}",
            feel.fov_offset_deg
        );

        // Grapple surges FOV even higher toward +9.0°.
        for _ in 0..45 {
            feel.update(1.0 / 60.0, 14.0, false, true, false, true, 0.0);
        }
        assert!(
            feel.fov_offset_deg > 8.0 && feel.fov_offset_deg <= GRAPPLE_FOV_OFFSET_DEG + 0.05,
            "grapple fov={}",
            feel.fov_offset_deg
        );

        // Landing triggers downward dip then smoothly rebounds back near 0.
        feel.update(1.0 / 60.0, 0.0, true, true, false, false, 14.0);
        let mut min_dip = feel.landing_dip;
        for _ in 0..6 {
            feel.update(1.0 / 60.0, 0.0, true, true, false, false, 0.0);
            min_dip = min_dip.min(feel.landing_dip);
        }
        assert!(min_dip < -0.02, "expected downward landing dip, got {min_dip}");

        for _ in 0..90 {
            feel.update(1.0 / 60.0, 0.0, true, true, false, false, 0.0);
        }
        assert!(
            feel.landing_dip.abs() < 0.005,
            "landing dip should settle smoothly: {}",
            feel.landing_dip
        );
        assert!(
            feel.fov_offset_deg.abs() < 0.05,
            "fov should settle smoothly: {}",
            feel.fov_offset_deg
        );

        // Hand swing advances smoothly and finishes back at 0.
        feel.trigger_swing();
        assert!(feel.is_swinging());
        feel.update(0.11, 0.0, true, true, false, false, 0.0);
        assert!(feel.swing_progress > 0.35 && feel.swing_progress < 0.75);
        for _ in 0..20 {
            feel.update(1.0 / 60.0, 0.0, true, true, false, false, 0.0);
        }
        assert!(!feel.is_swinging());
        assert_eq!(feel.swing_progress, 0.0);
    }

    #[test]
    fn block_breaker_respects_material_hardness_and_instant_mode() {
        assert!((material_break_duration(VoxelId::LEAVES) - 0.12).abs() < 1e-6);
        assert!((material_break_duration(VoxelId::GLASS) - 0.12).abs() < 1e-6);
        assert!((material_break_duration(VoxelId::DIRT) - 0.22).abs() < 1e-6);
        assert!((material_break_duration(VoxelId::STONE) - 0.38).abs() < 1e-6);
        assert!((material_break_duration(VoxelId::OBSIDIAN) - 0.65).abs() < 1e-6);

        let mut breaker = BlockBreaker::new();
        let target = WorldPos::new(2, 4, -1);

        // Progressive mining of stone (0.38s).
        assert!(breaker.update(0.19, true, Some((target, VoxelId::STONE)), false).is_none());
        let (p, frac) = breaker.active_progress().expect("should report crack progress");
        assert_eq!(p, target);
        assert!((frac - 0.5).abs() < 0.05, "frac={frac}");

        // Switching target resets progress cleanly.
        let other = WorldPos::new(3, 4, -1);
        assert!(breaker.update(0.05, true, Some((other, VoxelId::OBSIDIAN)), false).is_none());
        let (p2, frac2) = breaker.active_progress().expect("new target progress");
        assert_eq!(p2, other);
        assert!(frac2 < 0.15);

        // Finish breaking obsidian over remaining duration.
        let mut broke = None;
        for _ in 0..20 {
            if let Some(hit) = breaker.update(0.05, true, Some((other, VoxelId::OBSIDIAN)), false) {
                broke = Some(hit);
                break;
            }
        }
        assert_eq!(broke, Some((other, VoxelId::OBSIDIAN)));
        assert!(breaker.active_progress().is_none());

        // Instant break completes on the very first tick.
        assert_eq!(
            breaker.update(0.016, true, Some((target, VoxelId::OBSIDIAN)), true),
            Some((target, VoxelId::OBSIDIAN))
        );
    }

    #[test]
    fn portal_tracker_enforces_dwell_return_mapping_and_cooldown() {
        let mut world = HashMap::new();
        set_world_voxel(&mut world, 5, 1, 5, VoxelId::PORTAL_AETHER_CORE);
        set_world_voxel(&mut world, 5, 2, 5, VoxelId::PORTAL_AETHER_CORE);
        set_world_voxel(&mut world, -5, 1, 5, VoxelId::PORTAL_UMBRA_CORE);
        set_world_voxel(&mut world, -5, 2, 5, VoxelId::PORTAL_UMBRA_CORE);

        let mut tracker = PortalTracker::new();
        let aether_feet = Vec3::new(5.5, 1.0, 5.5);

        // Dwelling < 0.65s builds progress without teleporting yet.
        assert_eq!(
            tracker.update(0.20, aether_feet, vox_core::DimensionId::Overworld, &world),
            None
        );
        assert_eq!(
            tracker.update(0.20, aether_feet, vox_core::DimensionId::Overworld, &world),
            None
        );
        assert!(tracker.dwell_progress() > 0.55);

        // Crossing 0.65s triggers transition to Aetherium and engages 4.0s cooldown.
        assert_eq!(
            tracker.update(0.25, aether_feet, vox_core::DimensionId::Overworld, &world),
            Some(vox_core::DimensionId::Aetherium)
        );
        assert!((tracker.cooldown_secs - PORTAL_COOLDOWN_SECS).abs() < 1e-4);

        // Staying inside the destination portal during the 4.0s cooldown MUST NOT ping-pong!
        for _ in 0..20 {
            assert_eq!(
                tracker.update(0.20, aether_feet, vox_core::DimensionId::Aetherium, &world),
                None
            );
        }

        // After cooldown expires, dwelling in Aether portal while in Aetherium returns to Overworld!
        assert_eq!(
            tracker.update(0.20, aether_feet, vox_core::DimensionId::Aetherium, &world),
            None
        );
        let mut returned = None;
        for _ in 0..10 {
            if let Some(dim) =
                tracker.update(0.10, aether_feet, vox_core::DimensionId::Aetherium, &world)
            {
                returned = Some(dim);
                break;
            }
        }
        assert_eq!(returned, Some(vox_core::DimensionId::Overworld));

        // Verify Umbra portal targeting after cooldown reset (center of voxel -5 is -4.5).
        tracker.cooldown_secs = 0.0;
        let umbra_feet = Vec3::new(-4.5, 1.0, 5.5);
        let mut entered_umbra = None;
        for _ in 0..10 {
            if let Some(dim) =
                tracker.update(0.10, umbra_feet, vox_core::DimensionId::Overworld, &world)
            {
                entered_umbra = Some(dim);
                break;
            }
        }
        assert_eq!(entered_umbra, Some(vox_core::DimensionId::Umbra));
    }

    #[test]
    fn weather_controller_transitions_wetness_lightning_and_biome_rules() {
        use vox_core::{BiomeId, DimensionId, WeatherKind};

        // Biome & dimension rules.
        assert_eq!(
            resolve_weather_for_environment(
                WeatherKind::Rain,
                DimensionId::Overworld,
                BiomeId::AlpineSnowPeaks
            ),
            WeatherKind::Snow
        );
        assert_eq!(
            resolve_weather_for_environment(
                WeatherKind::Thunderstorm,
                DimensionId::Overworld,
                BiomeId::GoldenSandDunes
            ),
            WeatherKind::Sandstorm
        );
        assert_eq!(
            resolve_weather_for_environment(
                WeatherKind::Rain,
                DimensionId::Umbra,
                BiomeId::VolcanicBasaltCaldera
            ),
            WeatherKind::Overcast
        );
        assert_eq!(
            resolve_weather_for_environment(
                WeatherKind::Clear,
                DimensionId::Aetherium,
                BiomeId::BirchWhisperForest
            ),
            WeatherKind::Clear
        );

        let mut ctrl = WeatherController::with_seed(42);

        // Rain ramps wetness up over ~12s.
        let mut last = ctrl.update(
            0.25,
            DimensionId::Overworld,
            BiomeId::BirchWhisperForest,
            false,
            Some(WeatherKind::Rain),
        );
        for _ in 0..48 {
            last = ctrl.update(
                0.25,
                DimensionId::Overworld,
                BiomeId::BirchWhisperForest,
                false,
                Some(WeatherKind::Rain),
            );
        }
        assert_eq!(last.state.kind, WeatherKind::Rain);
        assert!(
            last.state.wetness > 0.80,
            "expected soaked wetness after ~12s rain, got {}",
            last.state.wetness
        );

        // Clear sun dries wetness gradually over ~25s.
        let soaked = last.state.wetness;
        for _ in 0..40 {
            last = ctrl.update(
                0.25,
                DimensionId::Overworld,
                BiomeId::BirchWhisperForest,
                false,
                Some(WeatherKind::Clear),
            );
        }
        assert!(
            last.state.wetness < soaked - 0.30 && last.state.wetness > 0.10,
            "expected partial drying after 10s sun, got {}",
            last.state.wetness
        );
        for _ in 0..80 {
            last = ctrl.update(
                0.25,
                DimensionId::Overworld,
                BiomeId::BirchWhisperForest,
                false,
                Some(WeatherKind::Clear),
            );
        }
        assert!(last.state.wetness < 0.02);

        // Thunderstorm triggers procedural lightning + thunder distance and flashes decay smoothly.
        let mut struck = false;
        let mut max_flash = 0.0f32;
        for _ in 0..160 {
            let res = ctrl.update(
                0.25,
                DimensionId::Overworld,
                BiomeId::BirchWhisperForest,
                false,
                Some(WeatherKind::Thunderstorm),
            );
            max_flash = max_flash.max(res.state.lightning_flash);
            if res.lightning_just_struck {
                struck = true;
                assert!(
                    (0.15..=0.95).contains(&res.thunder_distance),
                    "thunder distance out of bounds: {}",
                    res.thunder_distance
                );
            }
        }
        assert!(struck, "thunderstorm should trigger lightning within 40s");
        assert!(max_flash >= 0.55, "lightning flash should spike on strike");
    }

    #[test]
    fn player_controller_guards_against_nan_and_infinite_position_or_velocity() {
        let world = flat_floor_world(0, 8);
        let mut player = PlayerController::new(Vec3::new(0.5, 2.0, 0.5));

        // Infinite & NaN velocity must never hang swept voxel loops and must recover cleanly.
        player.velocity = Vec3::new(f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
        player.yaw = f32::NAN;
        player.pitch = f32::INFINITY;
        player.step(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(player.position.is_finite());
        assert!(player.velocity.is_finite());
        assert!(player.yaw.is_finite() && player.pitch.is_finite());
        assert!(player.speed_mps.is_finite());

        // Extreme finite velocity is clamped safely without runaway sweep iteration.
        player.velocity = Vec3::new(1e9, -1e9, 1e9);
        player.step(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(player.position.is_finite());
        assert!(player.velocity.is_finite());

        // Non-finite position is sanitized without panicking or hanging.
        player.position = Vec3::new(f32::NAN, f32::INFINITY, -f32::INFINITY);
        player.velocity = Vec3::new(10.0, 0.0, 0.0);
        player.step(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(player.position.is_finite());
        assert_eq!(player.velocity, Vec3::ZERO);
        assert_eq!(player.speed_mps, 0.0);
    }

    #[test]
    fn eye_submerged_and_water_depth_work_in_both_walk_and_fly_modes() {
        let mut world = flat_floor_world(0, 6);
        // Clear water column at x=0, z=0 from y=1..=10 (surface at y=11.0).
        for y in 1..=10 {
            set_world_voxel(&mut world, 0, y, 0, VoxelId::WATER);
        }
        // Swamp water column at x=3, z=0 from y=1..=6 (surface at y=7.0).
        for y in 1..=6 {
            set_world_voxel(&mut world, 3, y, 0, VoxelId::SWAMP_WATER);
        }

        // Fly mode diving beneath clear water: feet at y=4.0 -> eye at y=5.6 -> 5.4m depth!
        let mut flyer = PlayerController::new(Vec3::new(0.5, 4.0, 0.5)).with_mode(MovementMode::Fly);
        flyer.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(flyer.head_submerged, "Fly mode must report head_submerged underwater");
        assert_eq!(flyer.head_submerged_voxel, VoxelId::WATER);
        assert_eq!(flyer.underwater_kind(), 1);
        assert!(
            (flyer.head_water_depth - 5.4).abs() < 0.05,
            "expected ~5.4m water depth above eye, got {}",
            flyer.head_water_depth
        );

        // Fly into SWAMP_WATER column: feet at y=3.0 -> eye at y=4.6 -> 2.4m depth, kind=2!
        flyer.position = Vec3::new(3.5, 3.0, 0.5);
        flyer.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(flyer.head_submerged);
        assert_eq!(flyer.head_submerged_voxel, VoxelId::SWAMP_WATER);
        assert_eq!(flyer.underwater_kind(), 2);
        assert!(
            (flyer.head_water_depth - 2.4).abs() < 0.05,
            "expected ~2.4m swamp depth, got {}",
            flyer.head_water_depth
        );

        // Fly above surface: dry air!
        flyer.position = Vec3::new(0.5, 12.0, 0.5);
        flyer.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(!flyer.head_submerged);
        assert_eq!(flyer.head_submerged_voxel, VoxelId::AIR);
        assert_eq!(flyer.underwater_kind(), 0);
        assert_eq!(flyer.head_water_depth, 0.0);

        // Walk mode submerged in clear water reports exact voxel & positive depth too.
        let mut walker = PlayerController::new(Vec3::new(0.5, 4.0, 0.5));
        walker.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(walker.head_submerged);
        assert_eq!(walker.head_submerged_voxel, VoxelId::WATER);
        assert!(walker.head_water_depth > 4.5);
    }

    #[test]
    fn aetherium_void_rescue_triggers_and_clamps_in_walk_mode_only() {
        let empty_void: HashMap<ChunkPos, Chunk64> = HashMap::new();
        let mut player = PlayerController::new(Vec3::new(0.5, -72.0, 0.5));
        player.set_dimension_gravity(vox_core::DimensionId::Aetherium);
        player.set_dimension_bounds(vox_core::DimensionId::Aetherium);
        assert_eq!(player.min_safe_y, AETHERIUM_MIN_SAFE_Y);

        let mut triggered = false;
        for _ in 0..90 {
            player.update(&PlayerInput::default(), 1.0 / 60.0, &empty_void);
            if player.void_rescue_triggered {
                triggered = true;
                break;
            }
        }
        assert!(triggered, "falling below Aetherium -76.0 must trigger void_rescue_triggered");
        assert!(
            player.position.y >= AETHERIUM_MIN_SAFE_Y - 1e-4,
            "void rescue must clamp position instead of plummeting to -inf: y={}",
            player.position.y
        );
        assert!(player.velocity.y >= 0.0);

        // Teleporting back onto an island clears the flag on next step.
        player.teleport(Vec3::new(0.5, 64.0, 0.5));
        player.update(&PlayerInput::default(), 1.0 / 60.0, &empty_void);
        assert!(!player.void_rescue_triggered);

        // Fly mode is allowed below min_safe_y without triggering Walk void rescue.
        player.set_mode(MovementMode::Fly);
        player.position = Vec3::new(0.5, -90.0, 0.5);
        player.update(&PlayerInput::default(), 1.0 / 60.0, &empty_void);
        assert!(!player.void_rescue_triggered);
    }

    #[test]
    fn lava_magma_triggers_updraft_bounce_with_backward_nudge_and_cooldown() {
        let mut world = HashMap::new();
        for x in -4..=4 {
            for z in -4..=4 {
                set_world_voxel(&mut world, x, 0, z, VoxelId::LAVA_MAGMA);
            }
        }

        // Facing +X (yaw=0), standing right above magma surface at y=1.0.
        let mut player = PlayerController::new(Vec3::new(0.5, 1.0, 0.5)).with_look(0.0, 0.0);
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(
            player.just_touched_lava,
            "standing on LAVA_MAGMA must trigger just_touched_lava"
        );
        assert!(
            player.velocity.y >= LAVA_BOUNCE_VELOCITY - 0.1,
            "lava updraft should launch upward: vy={}",
            player.velocity.y
        );
        assert!(
            player.velocity.x < -1.0,
            "lava contact should apply slight backward nudge (-X): vx={}",
            player.velocity.x
        );
        assert!(!player.on_ground);

        // Next tick immediately clears just_touched_lava while cooldown is active and player rises.
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(!player.just_touched_lava);
        assert!(player.position.y > 1.1);
    }

    #[test]
    fn targetable_raycast_hits_cross_flora_and_portal_cores_while_solid_passes_through() {
        let mut world = HashMap::new();
        set_world_voxel(&mut world, 3, 10, 0, VoxelId::TALL_GRASS);
        set_world_voxel(&mut world, 5, 10, 0, VoxelId::PORTAL_AETHER_CORE);
        set_world_voxel(&mut world, 7, 10, 0, VoxelId::STONE);
        set_world_voxel(&mut world, 2, 10, 0, VoxelId::WATER);

        assert!(is_targetable_voxel(VoxelId::TALL_GRASS));
        assert!(is_targetable_voxel(VoxelId::FERN));
        assert!(is_targetable_voxel(VoxelId::WILDFLOWER_BLUE));
        assert!(is_targetable_voxel(VoxelId::LILYPAD));
        assert!(is_targetable_voxel(VoxelId::CORAL_PINK));
        assert!(is_targetable_voxel(VoxelId::PORTAL_AETHER_CORE));
        assert!(is_targetable_voxel(VoxelId::PORTAL_UMBRA_CORE));
        assert!(!is_targetable_voxel(VoxelId::AIR));
        assert!(!is_targetable_voxel(VoxelId::WATER));
        assert!(!is_targetable_voxel(VoxelId::SWAMP_WATER));

        // Solid raycast skips WATER, TALL_GRASS, and PORTAL_AETHER_CORE to hit STONE at x=7.
        let solid_hit = raycast_voxels(Vec3::new(0.5, 10.5, 0.5), Vec3::X, 12.0, &world)
            .expect("solid raycast should pass through flora and hit stone");
        assert_eq!(solid_hit.voxel_pos, WorldPos::new(7, 10, 0));
        assert_eq!(solid_hit.voxel_id, VoxelId::STONE);

        // Targetable raycast skips WATER but hits TALL_GRASS at x=3!
        let flora_hit = raycast_targetable_voxels(Vec3::new(0.5, 10.5, 0.5), Vec3::X, 12.0, &world)
            .expect("targetable raycast should hit TALL_GRASS");
        assert_eq!(flora_hit.voxel_pos, WorldPos::new(3, 10, 0));
        assert_eq!(flora_hit.voxel_id, VoxelId::TALL_GRASS);

        // Removing TALL_GRASS exposes PORTAL_AETHER_CORE at x=5 to targetable raycast!
        set_world_voxel(&mut world, 3, 10, 0, VoxelId::AIR);
        let portal_hit =
            raycast_targetable_voxels(Vec3::new(0.5, 10.5, 0.5), Vec3::X, 12.0, &world)
                .expect("targetable raycast should hit PORTAL_AETHER_CORE");
        assert_eq!(portal_hit.voxel_pos, WorldPos::new(5, 10, 0));
        assert_eq!(portal_hit.voxel_id, VoxelId::PORTAL_AETHER_CORE);
    }

    #[test]
    fn block_breaker_skips_unbreakable_bedrock_supports_tap_break_and_post_break_cooldown() {
        use vox_core::DimensionId;

        // Overworld bedrock floor y <= -252 and Umbra y <= -124 are unbreakable.
        assert!(BlockBreaker::is_unbreakable(
            WorldPos::new(0, -252, 0),
            VoxelId::OBSIDIAN,
            DimensionId::Overworld
        ));
        assert!(BlockBreaker::is_unbreakable(
            WorldPos::new(0, -256, 0),
            VoxelId::STONE,
            DimensionId::Overworld
        ));
        assert!(!BlockBreaker::is_unbreakable(
            WorldPos::new(0, -251, 0),
            VoxelId::OBSIDIAN,
            DimensionId::Overworld
        ));
        assert!(BlockBreaker::is_unbreakable(
            WorldPos::new(0, -124, 0),
            VoxelId::UMBRA_BASALT,
            DimensionId::Umbra
        ));
        assert!(!BlockBreaker::is_unbreakable(
            WorldPos::new(0, -64, 0),
            VoxelId::AETHER_STONE,
            DimensionId::Aetherium
        ));

        // Holding LMB on Overworld bedrock NEVER advances cracks or breaks it.
        let mut breaker = BlockBreaker::new();
        let bedrock = (WorldPos::new(4, -252, 4), VoxelId::OBSIDIAN);
        for _ in 0..40 {
            assert!(
                breaker
                    .update_in_dimension(0.05, true, Some(bedrock), DimensionId::Overworld, false)
                    .is_none()
            );
            assert!(
                breaker.active_progress().is_none(),
                "unbreakable bedrock must never display crack progression"
            );
        }

        // Crisp tap-break breaks fragile cross-flora / glass / portal cores on click!
        let grass = (WorldPos::new(2, 10, 2), VoxelId::TALL_GRASS);
        breaker.on_tap_press();
        assert_eq!(
            breaker.update_in_dimension(0.016, false, Some(grass), DimensionId::Overworld, false),
            Some(grass)
        );
        assert!(
            breaker.post_break_cooldown > 0.10,
            "breaking a block should engage 0.14s post-break cooldown"
        );

        // Portal cores also break crisply on tap-break!
        let portal = (WorldPos::new(5, 10, 0), VoxelId::PORTAL_AETHER_CORE);
        assert_eq!(
            breaker.try_tap_break(Some(portal), DimensionId::Overworld),
            Some(portal)
        );

        // Holding LMB continuously after a break respects post_break_cooldown (0.14s) before
        // starting crack progression on the next block.
        let block_a = (WorldPos::new(1, 5, 1), VoxelId::GLASS);
        let block_b = (WorldPos::new(2, 5, 1), VoxelId::GLASS);
        breaker.reset();
        // Break block_a progressively (0.12s).
        assert!(
            breaker
                .update_in_dimension(0.06, true, Some(block_a), DimensionId::Overworld, false)
                .is_none()
        );
        assert_eq!(
            breaker.update_in_dimension(0.06, true, Some(block_a), DimensionId::Overworld, false),
            Some(block_a)
        );
        // While still holding LMB on block_b during the 0.14s cooldown, no cracks or break occur!
        assert!(
            breaker
                .update_in_dimension(0.06, true, Some(block_b), DimensionId::Overworld, false)
                .is_none()
        );
        assert!(
            breaker.active_progress().is_none(),
            "cooldown should delay next block cracking while holding LMB"
        );
        assert!(
            breaker
                .update_in_dimension(0.08, true, Some(block_b), DimensionId::Overworld, false)
                .is_none()
        );
        // Now cooldown expired -> block_b begins cracking and breaks after its 0.12s duration!
        assert!(
            breaker
                .update_in_dimension(0.06, true, Some(block_b), DimensionId::Overworld, false)
                .is_none()
        );
        assert!(breaker.active_progress().is_some());
        assert_eq!(
            breaker.update_in_dimension(0.06, true, Some(block_b), DimensionId::Overworld, false),
            Some(block_b)
        );
    }

    #[test]
    fn full_jump_clears_two_full_blocks_and_sprint_jump_boosts_momentum() {
        let mut world = flat_floor_world(0, 16);
        // 2-block-tall platform at x = 4..=8, y = 1..=2 (top surface at y = 3.0).
        for x in 4..=8 {
            for y in 1..=2 {
                for z in -2..=2 {
                    set_world_voxel(&mut world, x, y, z, VoxelId::STONE);
                }
            }
        }

        // 1. Standing jump on flat ground must clear >= 2.0 full blocks (peak >= 3.05 from y = 1.0).
        let mut jumper = PlayerController::new(Vec3::new(0.5, 1.0, 0.5)).with_look(0.0, 0.0);
        jumper.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(jumper.on_ground);

        let jump_start = PlayerInput {
            jump: true,
            jump_pressed: true,
            ..Default::default()
        };
        let jump_hold = PlayerInput {
            jump: true,
            ..Default::default()
        };
        jumper.update(&jump_start, 1.0 / 60.0, &world);
        assert!(jumper.just_jumped, "launch tick must set just_jumped");

        let mut peak_y = jumper.position.y;
        for _ in 0..80 {
            jumper.update(&jump_hold, 1.0 / 60.0, &world);
            assert!(!jumper.just_jumped, "just_jumped must clear after takeoff tick");
            peak_y = peak_y.max(jumper.position.y);
        }
        assert!(
            peak_y >= 3.05,
            "full jump from y=1.0 must clear 2 full blocks (>= 3.05), got peak_y={peak_y}"
        );

        // 2. Running jump from y = 1.0 lands cleanly on top of the 2-block platform at y = 3.0!
        let mut climber = PlayerController::new(Vec3::new(1.8, 1.0, 0.5)).with_look(0.0, 0.0);
        climber.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        let run_jump_start = PlayerInput {
            forward: true,
            jump: true,
            jump_pressed: true,
            ..Default::default()
        };
        let run_jump_hold = PlayerInput {
            forward: true,
            jump: true,
            ..Default::default()
        };
        climber.update(&run_jump_start, 1.0 / 60.0, &world);
        for _ in 0..45 {
            climber.update(&run_jump_hold, 1.0 / 60.0, &world);
            if climber.on_ground && climber.position.x > 4.2 {
                break;
            }
        }
        assert!(
            climber.on_ground && (climber.position.y - 3.0).abs() < 1e-3 && climber.position.x > 4.0,
            "running jump should land cleanly on 2-block platform (y=3.0), got pos={:?}, on_ground={}",
            climber.position,
            climber.on_ground
        );

        // 3. Sprint-jump adds forward momentum boost (+1.25 m/s) over plain walk-jump.
        let flat = flat_floor_world(0, 24);
        let mut sprinter = PlayerController::new(Vec3::new(0.5, 1.0, 0.5)).with_look(0.0, 0.0);
        let sprint_run = PlayerInput {
            forward: true,
            sprint: true,
            ..Default::default()
        };
        for _ in 0..30 {
            sprinter.update(&sprint_run, 1.0 / 60.0, &flat);
        }
        let vx_before_jump = sprinter.velocity.x;
        sprinter.update(
            &PlayerInput {
                forward: true,
                sprint: true,
                jump: true,
                jump_pressed: true,
                ..Default::default()
            },
            1.0 / 60.0,
            &flat,
        );
        assert!(
            sprinter.velocity.x > vx_before_jump + 0.9,
            "sprint-jump should add forward impulse: before={vx_before_jump}, after={}",
            sprinter.velocity.x
        );
    }

    #[test]
    fn variable_short_hop_is_measurably_lower_than_full_jump() {
        let world = flat_floor_world(0, 8);
        let jump_start = PlayerInput {
            jump: true,
            jump_pressed: true,
            ..Default::default()
        };
        let jump_hold = PlayerInput {
            jump: true,
            ..Default::default()
        };

        let mut full = PlayerController::new(Vec3::new(0.5, 1.0, 0.5));
        let mut short = PlayerController::new(Vec3::new(0.5, 1.0, 0.5));
        full.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        short.update(&PlayerInput::default(), 1.0 / 60.0, &world);

        full.update(&jump_start, 1.0 / 60.0, &world);
        short.update(&jump_start, 1.0 / 60.0, &world);

        let mut full_peak = 1.0f32;
        let mut short_peak = 1.0f32;
        for tick in 0..80 {
            full.update(&jump_hold, 1.0 / 60.0, &world);
            // Release Space early after 2 ticks (~33ms) for a controlled short-hop.
            let short_in = if tick < 2 {
                jump_hold
            } else {
                PlayerInput::default()
            };
            short.update(&short_in, 1.0 / 60.0, &world);
            full_peak = full_peak.max(full.position.y);
            short_peak = short_peak.max(short.position.y);
        }

        assert!(full_peak >= 3.05, "full jump peak={full_peak}");
        assert!(
            short_peak > 1.70 && short_peak < full_peak - 0.55,
            "short-hop should be measurably lower than full jump: short={short_peak}, full={full_peak}"
        );
    }

    #[test]
    fn asymmetric_gravity_falls_faster_than_ascent_and_apex_hang_softens_peak() {
        let empty: HashMap<ChunkPos, Chunk64> = HashMap::new();
        let dt = 1.0 / 60.0;

        // Ascending gravity (vy = +8.0 -> 1.0× GRAVITY).
        let mut asc = PlayerController::new(Vec3::new(0.5, 20.0, 0.5));
        asc.velocity.y = 8.0;
        asc.update(&PlayerInput::default(), dt, &empty);
        let asc_accel = (8.0 - asc.velocity.y) / dt;

        // Descending gravity (vy = -6.0 -> 1.38× GRAVITY).
        let mut desc = PlayerController::new(Vec3::new(0.5, 20.0, 0.5));
        desc.velocity.y = -6.0;
        desc.update(&PlayerInput::default(), dt, &empty);
        let desc_accel = (-6.0 - desc.velocity.y) / dt;

        // Apex hang-time while holding jump (|vy| < 2.2 -> 0.78× GRAVITY).
        let mut apex = PlayerController::new(Vec3::new(0.5, 20.0, 0.5));
        apex.velocity.y = 1.2;
        let hold_jump = PlayerInput {
            jump: true,
            ..Default::default()
        };
        apex.update(&hold_jump, dt, &empty);
        let apex_accel = (1.2 - apex.velocity.y) / dt;

        assert!(
            (asc_accel - GRAVITY.abs()).abs() < 0.5,
            "asc_accel={asc_accel}, expected ~{}",
            GRAVITY.abs()
        );
        assert!(
            desc_accel > asc_accel * 1.32,
            "falling gravity must accelerate faster than ascent: desc={desc_accel}, asc={asc_accel}"
        );
        assert!(
            apex_accel < asc_accel * 0.84,
            "apex hang should reduce gravity near jump peak: apex={apex_accel}, asc={asc_accel}"
        );
    }

    #[test]
    fn automatic_two_block_ledge_mantle_climbs_wall_and_checks_headroom() {
        let mut world = flat_floor_world(0, 12);
        // 2-block wall at x = 3..=6, y = 1..=2 (standable top at y = 3.0, clear headroom y = 3..=4).
        for x in 3..=6 {
            for y in 1..=2 {
                for z in -2..=2 {
                    set_world_voxel(&mut world, x, y, z, VoxelId::STONE);
                }
            }
        }

        // Player airborne right against the 2-block wall pressing forward (e.g. mid-short-hop).
        let mut player = PlayerController::new(Vec3::new(2.68, 1.05, 0.5)).with_look(0.0, 0.0);
        player.velocity = Vec3::new(3.5, 1.0, 0.0);
        let press_fwd = PlayerInput {
            forward: true,
            ..Default::default()
        };

        let mut mantled = false;
        let mut min_step_offset = 0.0f32;
        for _ in 0..45 {
            player.update(&press_fwd, 1.0 / 60.0, &world);
            if player.just_mantled {
                mantled = true;
                min_step_offset = min_step_offset.min(player.camera_step_offset_y);
            }
        }

        assert!(mantled, "airborne player pressing into 2-block wall should auto-mantle");
        assert!(
            min_step_offset < -0.8,
            "mantle should absorb vertical hoist into camera_step_offset_y, got {min_step_offset}"
        );
        assert!(
            player.position.y >= 2.99 && player.position.x > 3.0,
            "player should land cleanly on top of 2-block ledge, got pos={:?}",
            player.position
        );

        // Low headroom check: seal y = 4 directly above the ledge (only 1 empty block at y = 3).
        for x in 3..=6 {
            for z in -2..=2 {
                set_world_voxel(&mut world, x, 4, z, VoxelId::STONE);
            }
        }
        let mut blocked = PlayerController::new(Vec3::new(2.68, 1.05, 0.5)).with_look(0.0, 0.0);
        blocked.velocity = Vec3::new(3.5, 1.0, 0.0);
        for _ in 0..20 {
            blocked.update(&press_fwd, 1.0 / 60.0, &world);
            assert!(
                !blocked.just_mantled,
                "must NOT mantle into ledge without 2 full blocks of headroom"
            );
        }
        assert!(blocked.position.x + PLAYER_HALF_WIDTH <= 3.0 + 1e-3);
    }

    #[test]
    fn smooth_camera_step_offset_absorbs_auto_step_without_eye_teleport() {
        let mut world = flat_floor_world(0, 12);
        // 1-block step at x = 3..=8, y = 1 (top at y = 2.0).
        for x in 3..=8 {
            for z in -2..=2 {
                set_world_voxel(&mut world, x, 1, z, VoxelId::GRASS);
            }
        }

        let mut player = PlayerController::new(Vec3::new(2.2, 1.0, 0.5)).with_look(0.0, 0.0);
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        let walk = PlayerInput {
            forward: true,
            ..Default::default()
        };

        let mut saw_step = false;
        let mut eye_jump_on_step = 0.0f32;
        let mut offset_on_step = 0.0f32;
        for _ in 0..60 {
            let y_before = player.position.y;
            let eye_before = player.eye_position().y;
            player.update(&walk, 1.0 / 60.0, &world);
            if player.position.y - y_before > 0.5 {
                saw_step = true;
                eye_jump_on_step = (player.eye_position().y - eye_before).abs();
                offset_on_step = player.camera_step_offset_y;
                break;
            }
        }

        assert!(saw_step, "player should auto-step onto 1-block ledge");
        assert!(
            offset_on_step < -0.7,
            "auto-step must absorb +1.0 rise into camera_step_offset_y, got {offset_on_step}"
        );
        assert!(
            eye_jump_on_step < 0.25,
            "eye_position must NOT snap instantaneously on 1-block auto-step: jump={eye_jump_on_step}"
        );

        // Over ~0.5s the offset smoothly decays back to 0.0.
        for _ in 0..35 {
            player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        }
        assert!(
            player.camera_step_offset_y.abs() < 0.02,
            "camera_step_offset_y should decay smoothly to 0, got {}",
            player.camera_step_offset_y
        );
        assert!((player.eye_position().y - (2.0 + PLAYER_EYE_HEIGHT)).abs() < 0.03);
    }

    #[test]
    fn smooth_crouch_eye_height_and_ledge_guard_prevent_cliff_falls() {
        let mut world = HashMap::new();
        // Elevated cliff platform at y = 10, x in [-2..=2], z in [-4..=8] (drop > 10m past x = 2).
        for x in -2..=2 {
            for z in -4..=8 {
                set_world_voxel(&mut world, x, 10, z, VoxelId::STONE);
            }
        }

        let mut player = PlayerController::new(Vec3::new(2.2, 11.0, 0.5)).with_look(0.0, 0.0);
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(player.on_ground);
        assert!((player.current_eye_height - PLAYER_EYE_HEIGHT).abs() < 1e-4);

        // Crouch while walking diagonally (+X toward cliff drop, +Z along the cliff edge).
        let crouch_diag = PlayerInput {
            forward: true,
            right: true,
            crouch: true,
            ..Default::default()
        };
        for _ in 0..90 {
            player.update(&crouch_diag, 1.0 / 60.0, &world);
        }

        assert!(
            player.on_ground && (player.position.y - 11.0).abs() < 1e-3,
            "crouch ledge-guard must stop player from falling off cliff: pos={:?}, on_ground={}",
            player.position,
            player.on_ground
        );
        assert!(
            player.position.z > 2.5,
            "independent X/Z ledge-guard must allow sliding smoothly along cliff edge: z={}",
            player.position.z
        );
        assert!(
            (player.current_eye_height - CROUCH_EYE_HEIGHT).abs() < 0.02,
            "crouch should smoothly lower eye height to ~1.24, got {}",
            player.current_eye_height
        );

        // Overhead clearance check: place low ceiling directly above player at y = 12, then release crouch.
        let px = player.position.x.floor() as i64;
        let pz = player.position.z.floor() as i64;
        for ox in -1..=1 {
            for oz in -1..=1 {
                set_world_voxel(&mut world, px + ox, 12, pz + oz, VoxelId::STONE);
            }
        }
        for _ in 0..30 {
            player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        }
        assert!(
            player.current_eye_height < CROUCH_EYE_HEIGHT + 0.05,
            "low overhead ceiling must keep player crouched: eye_h={}",
            player.current_eye_height
        );

        // Clearing ceiling lets eye height smoothly interpolate back to standing 1.60.
        for ox in -1..=1 {
            for oz in -1..=1 {
                set_world_voxel(&mut world, px + ox, 12, pz + oz, VoxelId::AIR);
            }
        }
        for _ in 0..40 {
            player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        }
        assert!(
            (player.current_eye_height - PLAYER_EYE_HEIGHT).abs() < 0.02,
            "clearing overhead block should smoothly restore standing eye height, got {}",
            player.current_eye_height
        );

        // Safe 1-block stair drop (1.0m <= 1.2m) MUST still be traversable while crouching.
        for x in -2..=2 {
            for z in 9..=12 {
                set_world_voxel(&mut world, x, 9, z, VoxelId::STONE);
            }
        }
        let mut stair = PlayerController::new(Vec3::new(0.5, 11.0, 8.5))
            .with_look(std::f32::consts::FRAC_PI_2, 0.0);
        stair.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        let crouch_fwd = PlayerInput {
            forward: true,
            crouch: true,
            ..Default::default()
        };
        for _ in 0..75 {
            stair.update(&crouch_fwd, 1.0 / 60.0, &world);
        }
        assert!(
            stair.on_ground && (stair.position.y - 10.0).abs() < 1e-3 && stair.position.z > 9.3,
            "crouching should allow stepping down a safe 1-block stair (1.0m <= 1.2m), got pos={:?}",
            stair.position
        );
    }

    #[test]
    fn water_exit_shoreline_hop_clears_bank_and_emits_water_events() {
        let mut world = flat_floor_world(0, 12);
        // Water pool at x = -2..=4, y = 1..=3 (surface y = 4.0).
        for x in -2..=4 {
            for y in 1..=3 {
                for z in -3..=3 {
                    set_world_voxel(&mut world, x, y, z, VoxelId::WATER);
                }
            }
        }
        // Dry shoreline bank at x = 5..=8, y = 1..=3 (bank top y = 4.0, open air above).
        for x in 5..=8 {
            for y in 1..=3 {
                for z in -3..=3 {
                    set_world_voxel(&mut world, x, y, z, VoxelId::GRASS);
                }
            }
        }

        // 1. Drop into pool from above -> just_entered_water + positive water_impact_speed.
        let mut player = PlayerController::new(Vec3::new(3.5, 7.5, 0.5)).with_look(0.0, 0.0);
        let mut entered = false;
        let mut impact_speed = 0.0f32;
        for _ in 0..60 {
            player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
            if player.just_entered_water {
                entered = true;
                impact_speed = player.water_impact_speed;
                break;
            }
        }
        assert!(entered, "dropping into water must trigger just_entered_water");
        assert!(
            impact_speed > 5.0,
            "splash impact speed should reflect fall velocity, got {impact_speed}"
        );

        // Next tick clears just_entered_water & water_impact_speed.
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);
        assert!(!player.just_entered_water);
        assert_eq!(player.water_impact_speed, 0.0);

        // 2. Swim against the shoreline bank pressing forward + jump -> effortless exit onto shore!
        player.position = Vec3::new(4.65, 2.5, 0.5);
        player.velocity = Vec3::ZERO;
        let exit_input = PlayerInput {
            forward: true,
            jump: true,
            ..Default::default()
        };
        let mut exited_water = false;
        let mut peak_vy = 0.0f32;
        for _ in 0..90 {
            player.update(&exit_input, 1.0 / 60.0, &world);
            peak_vy = peak_vy.max(player.velocity.y);
            if player.just_exited_water {
                exited_water = true;
            }
            if !player.in_water && player.position.x > 5.2 && player.position.y >= 3.95 {
                break;
            }
        }
        assert!(
            peak_vy >= 7.0,
            "shoreline hop should boost upward velocity (~7.4 m/s), got peak_vy={peak_vy}"
        );
        assert!(exited_water, "climbing onto bank must emit just_exited_water");
        assert!(
            !player.in_water && player.position.x > 5.0 && player.position.y >= 3.95,
            "player should climb cleanly onto dry shoreline at y=4.0, got pos={:?}, in_water={}",
            player.position,
            player.in_water
        );
    }

    #[test]
    fn lateral_speed_signed_and_camera_feel_v5_roll_jump_kick_and_idle_breath() {
        let world = flat_floor_world(0, 12);
        let mut player = PlayerController::new(Vec3::new(0.5, 1.0, 0.5)).with_look(0.0, 0.0);
        player.update(&PlayerInput::default(), 1.0 / 60.0, &world);

        // Strafing right (yaw=0 -> flat_right=+Z) produces positive lateral_speed_signed.
        let strafe_right = PlayerInput {
            right: true,
            ..Default::default()
        };
        for _ in 0..20 {
            player.update(&strafe_right, 1.0 / 60.0, &world);
        }
        assert!(
            player.lateral_speed_signed > 3.0,
            "strafing right must yield positive lateral_speed_signed, got {}",
            player.lateral_speed_signed
        );

        // Strafing left produces negative lateral_speed_signed.
        let strafe_left = PlayerInput {
            left: true,
            ..Default::default()
        };
        for _ in 0..30 {
            player.update(&strafe_left, 1.0 / 60.0, &world);
        }
        assert!(
            player.lateral_speed_signed < -3.0,
            "strafing left must yield negative lateral_speed_signed, got {}",
            player.lateral_speed_signed
        );

        // CameraFeel::update_v5: strafe roll, jump/mantle kick, and living idle breathing sway.
        let mut feel = CameraFeel::new();
        for _ in 0..30 {
            feel.update_v5(1.0 / 60.0, 5.8, 5.8, true, true, false, false, false, 0.0, false, false);
        }
        assert!(
            feel.roll_rad > 0.008 && feel.roll_rad <= MAX_STRAFE_ROLL_RAD + 1e-5,
            "strafing right should bank roll_rad smoothly within ±0.018 rad, got {}",
            feel.roll_rad
        );

        // Flying mode damps roll cleanly toward 0.
        for _ in 0..45 {
            feel.update_v5(1.0 / 60.0, 20.0, 12.0, false, false, true, false, false, 0.0, false, false);
        }
        assert!(
            feel.roll_rad.abs() < 0.001,
            "roll_rad should damp cleanly to 0 in Fly mode, got {}",
            feel.roll_rad
        );

        // Jump takeoff & mantle hoist trigger tactile jump_kick_y and settle back to 0.
        feel.reset();
        feel.update_v5(1.0 / 60.0, 4.0, 0.0, false, true, false, false, false, 0.0, true, false);
        let mut min_jump_kick = feel.jump_kick_y;
        for _ in 0..6 {
            feel.update_v5(1.0 / 60.0, 4.0, 0.0, false, true, false, false, false, 0.0, false, false);
            min_jump_kick = min_jump_kick.min(feel.jump_kick_y);
        }
        assert!(
            min_jump_kick < -0.01,
            "just_jumped should induce tactile jump_kick_y, got {min_jump_kick}"
        );
        // eye_world_offset includes jump_kick_y.
        let offset_with_kick = feel.eye_world_offset(Vec3::Z);
        assert!(
            (offset_with_kick.y - (feel.bob_offset.y + feel.landing_dip + feel.jump_kick_y)).abs()
                < 1e-6
        );

        // Mantle triggers a stronger hoist kick than a plain jump.
        feel.reset();
        feel.update_v5(1.0 / 60.0, 3.0, 0.0, false, true, false, false, false, 0.0, false, true);
        let mut min_mantle_kick = feel.jump_kick_y;
        for _ in 0..6 {
            feel.update_v5(1.0 / 60.0, 3.0, 0.0, false, true, false, false, false, 0.0, false, false);
            min_mantle_kick = min_mantle_kick.min(feel.jump_kick_y);
        }
        assert!(
            min_mantle_kick < min_jump_kick,
            "mantle hoist kick ({min_mantle_kick}) should be stronger than jump kick ({min_jump_kick})"
        );

        // Idle living breathing sway gently moves viewmodel_bob while bob_offset remains 0.
        feel.reset();
        let mut max_idle_sway = 0.0f32;
        for _ in 0..90 {
            feel.update_v5(1.0 / 60.0, 0.0, 0.0, true, true, false, false, false, 0.0, false, false);
            assert_eq!(feel.bob_offset, glam::Vec2::ZERO);
            max_idle_sway =
                max_idle_sway.max(feel.viewmodel_bob[0].hypot(feel.viewmodel_bob[1]));
        }
        assert!(
            max_idle_sway > 0.002 && max_idle_sway < 0.01,
            "idle breathing should produce subtle living viewmodel sway, got {max_idle_sway}"
        );
    }
}
