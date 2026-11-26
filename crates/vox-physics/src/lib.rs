//! Native voxel physics: exact 3D DDA raycasting, swept AABB collision with high-speed
//! substepping, automatic 1-block step-up, coyote time, jump buffering, water buoyancy,
//! and momentum-preserving grappling hook swing physics.

pub mod controller;
pub mod raycast;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vox_core::WorldPos;

pub use controller::{
    COYOTE_TIME_SECS, GRAPPLE_MAX_RANGE, GRAVITY, GrappleState, JUMP_BUFFER_SECS, JUMP_VELOCITY,
    MAX_FALL_SPEED, MAX_STEP_HEIGHT, MovementMode, PLAYER_EYE_HEIGHT, PLAYER_HALF_WIDTH,
    PLAYER_HEIGHT, PLAYER_WIDTH, PlayerController, PlayerInput, SUBSTEP_SPEED_THRESHOLD,
    can_place_block, player_aabb,
};
pub use raycast::{
    FnVoxelQuery, VoxelHit, VoxelQuery, is_solid_voxel, raycast_voxels, raycast_voxels_with,
};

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
}
