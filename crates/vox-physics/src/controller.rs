//! Fluid voxel player controller: swept AABB axis-by-axis collision with high-speed
//! substepping, 1-block auto-step with velvet-smooth camera smoothing, automatic 2-block
//! ledge mantle/vault, asymmetric athletic gravity with apex hang & variable jump height,
//! crouch eye-height interpolation & cliff ledge-guard, coyote time, jump buffering,
//! water buoyancy + shoreline exit hop, grappling hook pendulum + reel-in physics,
//! and free-fly toggle.

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vox_core::{DimensionId, WorldPos};
use vox_voxel::VoxelId;

use crate::Aabb;
use crate::raycast::{VoxelHit, VoxelQuery, is_solid_voxel, raycast_voxels};

/// Player bounding box width along X and Z (meters / voxels).
pub const PLAYER_WIDTH: f32 = 0.62;
/// Half-width of the player bounding box (`0.31`).
pub const PLAYER_HALF_WIDTH: f32 = PLAYER_WIDTH * 0.5;
/// Player bounding box total height (`1.78`).
pub const PLAYER_HEIGHT: f32 = 1.78;
/// Standing eye offset above feet position (`1.60`).
pub const PLAYER_EYE_HEIGHT: f32 = 1.60;
/// Crouching eye offset above feet position (`1.24`).
pub const CROUCH_EYE_HEIGHT: f32 = 1.24;

/// Ascending gravity acceleration in Walk mode (`m/s²`).
pub const GRAVITY: f32 = -29.0;
/// Heavier downward descent gravity multiplier (`1.38×`) eliminating floaty balloon falls.
pub const FALL_GRAVITY_MULT: f32 = 1.38;
/// Vertical speed threshold (`m/s`) around jump apex where holding jump grants subtle hang-time.
pub const APEX_HANG_SPEED_THRESHOLD: f32 = 2.2;
/// Gravity multiplier applied near jump apex while holding `input.jump` (`0.78×`).
pub const APEX_HANG_GRAVITY_MULT: f32 = 0.78;
/// Minimum upward velocity (`m/s`) eligible for variable jump short-hop cut on Space release.
pub const VARIABLE_JUMP_CUT_SPEED: f32 = 4.2;
/// Upward velocity multiplier applied on Space falling-edge release (`0.58×`).
pub const VARIABLE_JUMP_CUT_MULT: f32 = 0.58;
/// Terminal falling speed (`m/s`).
pub const MAX_FALL_SPEED: f32 = -56.0;
/// Instant vertical jump launch velocity (`m/s`) cleanly clearing 2 full voxel blocks (`~2.2m` peak).
pub const JUMP_VELOCITY: f32 = 11.4;
/// Forward horizontal velocity boost (`m/s`) added when jumping while sprinting.
pub const SPRINT_JUMP_BOOST: f32 = 1.25;
/// Grace period after leaving a ledge where jumping is still allowed (`s`).
pub const COYOTE_TIME_SECS: f32 = 0.12;
/// Input buffer window before landing where a queued jump triggers immediately (`s`).
pub const JUMP_BUFFER_SECS: f32 = 0.12;
/// Maximum step height for automatic 1-voxel ledge climbing (`m`).
pub const MAX_STEP_HEIGHT: f32 = 1.05;
/// Minimum ledge height above feet eligible for automatic airborne ledge mantle (`m`).
pub const MANTLE_MIN_HEIGHT: f32 = 1.1;
/// Maximum ledge height above feet eligible for automatic airborne ledge mantle (`m`).
pub const MANTLE_MAX_HEIGHT: f32 = 2.45;
/// Upward vault velocity (`m/s`) applied upon mantling onto a ledge.
pub const MANTLE_EXIT_VELOCITY_Y: f32 = 3.2;
/// Cooldown between consecutive ledge mantles (`s`).
pub const MANTLE_COOLDOWN_SECS: f32 = 0.35;
/// Maximum safe drop depth (`m`) allowed when crouching near ledges.
pub const CROUCH_LEDGE_MAX_DROP: f32 = 1.2;
/// Upward boost velocity (`m/s`) applied for shoreline water-exit hops.
pub const WATER_EXIT_HOP_VELOCITY: f32 = 7.4;
/// Minimum clamped camera step-up smoothing offset (`m`).
const CAMERA_STEP_MIN_OFFSET: f32 = -1.6;
/// Exponential decay rate (`1/s`) for velvet-smooth camera step/mantle offset recovery.
const CAMERA_STEP_DECAY_RATE: f32 = 15.5;
/// Exponential interpolation rate (`1/s`) for smooth crouch/stand eye height transitions.
const CROUCH_EYE_INTERP_RATE: f32 = 14.0;
/// Speed threshold above which physics subdivides the frame into substeps (`m/s`).
pub const SUBSTEP_SPEED_THRESHOLD: f32 = 12.0;
/// Maximum distance per physics substep when substepping (`m`).
const MAX_SUBSTEP_DISPLACEMENT: f32 = 0.18;

/// Default maximum reach of the grappling hook (`m` / voxels).
pub const GRAPPLE_MAX_RANGE: f32 = 48.0;
/// Maximum grappling swing/reel velocity (`m/s`).
const GRAPPLE_MAX_SPEED: f32 = 42.0;

const WALK_SPEED: f32 = 5.8;
const SPRINT_SPEED: f32 = 9.4;
const CROUCH_SPEED: f32 = 2.8;
const SWIM_SPEED: f32 = 5.0;
const SWIM_SPRINT_SPEED: f32 = 6.8;
const FLY_SPEED: f32 = 24.0;
const FLY_SPRINT_SPEED: f32 = 68.0;

const GROUND_ACCEL: f32 = 42.0;
const GROUND_FRICTION: f32 = 11.5;
const AIR_ACCEL: f32 = 18.0;
const AIR_DRAG: f32 = 0.25;

/// Skin/epsilon inset used during voxel overlap tests to avoid floating-point boundary snagging.
const COLLISION_EPS: f32 = 1e-4;
const PITCH_LIMIT: f32 = 1.54;
/// Hard safety cap on swept displacement per single axis call (prevents runaway voxel loops).
const MAX_SWEEP_DISPLACEMENT: f32 = 32.0;
/// Hard safety cap on per-axis velocity magnitude in meters per second.
const MAX_SAFE_VELOCITY_COMPONENT: f32 = 128.0;
/// Minimum allowed dimension gravity multiplier (`0.2×`).
pub const MIN_GRAVITY_SCALE: f32 = 0.2;
/// Maximum allowed dimension gravity multiplier (`2.0×`).
pub const MAX_GRAVITY_SCALE: f32 = 2.0;
/// Grounded horizontal stride distance (meters) between rhythmic footstep triggers.
pub const FOOTSTEP_STRIDE_METERS: f32 = 2.15;
/// Safe void-rescue floor threshold for Overworld (`16m` below `-256` world min).
pub const OVERWORLD_MIN_SAFE_Y: f32 = -272.0;
/// Safe void-rescue floor threshold for Aetherium (`12m` below `-64` floating island min).
pub const AETHERIUM_MIN_SAFE_Y: f32 = -76.0;
/// Safe void-rescue floor threshold for Umbra (`16m` below `-128` cavern min).
pub const UMBRA_MIN_SAFE_Y: f32 = -144.0;
/// Maximum eye water depth scanned upward above the camera in meters.
pub const MAX_HEAD_WATER_DEPTH: f32 = 16.0;
/// Upward thermal updraft bounce velocity when touching `VoxelId::LAVA_MAGMA` (`m/s`).
pub const LAVA_BOUNCE_VELOCITY: f32 = 10.5;
/// Horizontal backward recoil nudge applied on `VoxelId::LAVA_MAGMA` contact (`m/s`).
pub const LAVA_BACKWARD_NUDGE: f32 = 2.8;
/// Cooldown between consecutive `VoxelId::LAVA_MAGMA` thermal bounces (`s`).
pub const LAVA_BOUNCE_COOLDOWN_SECS: f32 = 0.35;

/// Returns the default void-rescue floor `Y` coordinate for a given dimension.
#[inline]
pub const fn dimension_min_safe_y(dim: DimensionId) -> f32 {
    match dim {
        DimensionId::Overworld => OVERWORLD_MIN_SAFE_Y,
        DimensionId::Aetherium => AETHERIUM_MIN_SAFE_Y,
        DimensionId::Umbra => UMBRA_MIN_SAFE_Y,
    }
}

#[inline]
const fn default_gravity_scale() -> f32 {
    1.0
}

#[inline]
const fn default_min_safe_y() -> f32 {
    OVERWORLD_MIN_SAFE_Y
}

#[inline]
const fn default_eye_height() -> f32 {
    PLAYER_EYE_HEIGHT
}

/// Active locomotion mode of `PlayerController`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MovementMode {
    #[default]
    Walk,
    Fly,
}

/// Per-frame movement input consumed by `PlayerController::update`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerInput {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    /// Space held: jump in Walk, swim upward in water, ascend in Fly.
    pub jump: bool,
    /// Optional explicit rising-edge jump trigger (auto-detected from `jump` if false).
    pub jump_pressed: bool,
    /// Shift held: sneak in Walk, dive in water, descend in Fly.
    pub crouch: bool,
    /// Ctrl held: sprint in Walk/water or turbo speed in Fly.
    pub sprint: bool,
    /// Reel-in input while grappling (e.g. holding grapple key or reeling closer).
    pub grapple_reel: bool,
}

/// Grappling hook state exposed for both physics simulation and 3D rope rendering.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct GrappleState {
    pub active: bool,
    /// Exact world-space anchor point on the hit voxel face.
    pub anchor: Vec3,
    /// Integer voxel coordinate the hook is anchored into.
    pub anchor_voxel: WorldPos,
    /// Current taut rope length constraint (decreases smoothly during reel-in).
    pub rope_length: f32,
    /// Current world-space hand origin of the rope (updated every physics tick for rendering).
    pub hand_pos: Vec3,
}

impl GrappleState {
    /// Returns `(hand_world_pos, anchor_world_pos)` while active for 3D rope rendering.
    #[inline]
    pub fn rope_endpoints(&self) -> Option<(Vec3, Vec3)> {
        self.active.then_some((self.hand_pos, self.anchor))
    }
}

/// Constructs the player's world-space AABB from bottom-center feet coordinates.
#[inline]
pub fn player_aabb(feet_pos: Vec3) -> Aabb {
    Aabb::new(
        Vec3::new(
            feet_pos.x - PLAYER_HALF_WIDTH,
            feet_pos.y,
            feet_pos.z - PLAYER_HALF_WIDTH,
        ),
        Vec3::new(
            feet_pos.x + PLAYER_HALF_WIDTH,
            feet_pos.y + PLAYER_HEIGHT,
            feet_pos.z + PLAYER_HALF_WIDTH,
        ),
    )
}

/// Returns `true` if placing a solid voxel at `target_pos` does NOT overlap the player's AABB.
#[inline]
pub fn can_place_block(player_feet_pos: Vec3, target_pos: WorldPos) -> bool {
    let player_box = player_aabb(player_feet_pos);
    let block_box = Aabb::block(target_pos);
    !player_box.intersects(&block_box)
}

/// Full gameplay physics controller with swept AABB collision, auto-step, water buoyancy,
/// grappling hook momentum, and walk/fly mode toggling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerController {
    /// Bottom-center feet position in world space.
    pub position: Vec3,
    /// Velocity in meters per second.
    pub velocity: Vec3,
    /// Horizontal look angle in radians (matches `DualCamera`: `yaw = 0` looks along `+X`).
    pub yaw: f32,
    /// Vertical look angle in radians (clamped to `±1.54`).
    pub pitch: f32,
    pub mode: MovementMode,
    pub on_ground: bool,
    pub in_water: bool,
    pub head_submerged: bool,
    /// Exact water voxel at the camera eye position (`VoxelId::WATER`, `VoxelId::SWAMP_WATER`,
    /// or `VoxelId::AIR` when dry). Computed in BOTH Walk and Fly modes.
    #[serde(skip)]
    pub head_submerged_voxel: VoxelId,
    /// Approximate meters of continuous water column above the camera eye (`0.0..=16.0`).
    #[serde(skip)]
    pub head_water_depth: f32,
    pub coyote_timer: f32,
    pub jump_buffer_timer: f32,
    pub grapple: GrappleState,
    /// Real current speed (`velocity.length()`) in meters per second.
    pub speed_mps: f32,
    /// Dimension-aware gravity multiplier (`1.0` Overworld/Umbra, `0.65` Aetherium, clamped `0.2..=2.0`).
    #[serde(default = "default_gravity_scale")]
    pub gravity_scale: f32,
    /// Dimension-aware minimum safe Y threshold below which Walk-mode void rescue triggers.
    #[serde(default = "default_min_safe_y")]
    pub min_safe_y: f32,
    /// Set to `true` on the tick Walk-mode position drops below `min_safe_y` (reset each update).
    #[serde(skip)]
    pub void_rescue_triggered: bool,
    /// Set to `true` on the tick the player's feet/body trigger a `VoxelId::LAVA_MAGMA` bounce.
    #[serde(skip)]
    pub just_touched_lava: bool,
    /// Downward impact speed (`m/s`) recorded on the exact frame the player landed (`0.0` otherwise).
    #[serde(skip)]
    pub just_landed_speed: f32,
    /// Accumulated horizontal travel distance (meters) while grounded for footstep cadence.
    #[serde(skip)]
    pub step_distance_accum: f32,
    /// Set to `true` on frames where grounded travel crosses a footstep stride boundary.
    #[serde(skip)]
    pub footstep_triggered: bool,
    /// Surface voxel directly supporting the player's feet (`VoxelId::WATER` when swimming, `VoxelId::AIR` airborne).
    #[serde(skip)]
    pub ground_voxel: VoxelId,
    /// Vertical camera smoothing offset (`-1.6..=0.0` m) absorbing 1-block auto-steps and ledge mantles.
    #[serde(skip)]
    pub camera_step_offset_y: f32,
    /// Smoothly interpolated eye height above feet (`CROUCH_EYE_HEIGHT..=PLAYER_EYE_HEIGHT`).
    #[serde(default = "default_eye_height")]
    pub current_eye_height: f32,
    /// Set to `true` on the tick the player launches a jump (reset at start of `update`).
    #[serde(skip)]
    pub just_jumped: bool,
    /// Set to `true` on the tick the player automatically mantles/vaults onto a ledge (reset at start of `update`).
    #[serde(skip)]
    pub just_mantled: bool,
    /// Set to `true` on the tick the player enters water from dry air/ground (reset at start of `update`).
    #[serde(skip)]
    pub just_entered_water: bool,
    /// Set to `true` on the tick the player leaves water into dry air/ground (reset at start of `update`).
    #[serde(skip)]
    pub just_exited_water: bool,
    /// Impact speed (`m/s`) recorded on the tick the player splashes into water (`0.0` otherwise).
    #[serde(skip)]
    pub water_impact_speed: f32,
    /// Signed lateral speed (`m/s`, dot product of horizontal velocity with `flat_right`) for camera strafe roll.
    #[serde(skip)]
    pub lateral_speed_signed: f32,
    #[serde(skip)]
    mantle_cooldown: f32,
    #[serde(skip)]
    lava_bounce_cooldown: f32,
    #[serde(skip)]
    prev_jump_held: bool,
}

impl PlayerController {
    pub fn new(feet_pos: Vec3) -> Self {
        let mut ctrl = Self {
            position: feet_pos,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            mode: MovementMode::Walk,
            on_ground: false,
            in_water: false,
            head_submerged: false,
            head_submerged_voxel: VoxelId::AIR,
            head_water_depth: 0.0,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            grapple: GrappleState::default(),
            speed_mps: 0.0,
            gravity_scale: 1.0,
            min_safe_y: OVERWORLD_MIN_SAFE_Y,
            void_rescue_triggered: false,
            just_touched_lava: false,
            just_landed_speed: 0.0,
            step_distance_accum: 0.0,
            footstep_triggered: false,
            ground_voxel: VoxelId::AIR,
            camera_step_offset_y: 0.0,
            current_eye_height: PLAYER_EYE_HEIGHT,
            just_jumped: false,
            just_mantled: false,
            just_entered_water: false,
            just_exited_water: false,
            water_impact_speed: 0.0,
            lateral_speed_signed: 0.0,
            mantle_cooldown: 0.0,
            lava_bounce_cooldown: 0.0,
            prev_jump_held: false,
        };
        ctrl.grapple.hand_pos = ctrl.hand_position();
        ctrl
    }

    pub fn with_gravity_scale(mut self, scale: f32) -> Self {
        self.set_gravity_scale(scale);
        self
    }

    /// Sets the gravity multiplier (clamped to `0.2..=2.0`; non-finite resets to `1.0`).
    pub fn set_gravity_scale(&mut self, scale: f32) {
        self.gravity_scale = if scale.is_finite() {
            scale.clamp(MIN_GRAVITY_SCALE, MAX_GRAVITY_SCALE)
        } else {
            1.0
        };
    }

    /// Convenience helper aligning gravity with the active dimension (`Aetherium = 0.65×`).
    pub fn set_dimension_gravity(&mut self, dim: DimensionId) {
        self.set_gravity_scale(dim.gravity_scale());
    }

    /// Configures `min_safe_y` void-rescue bounds for `dim` (`-76` Aetherium, `-272` Overworld, `-144` Umbra).
    pub fn set_dimension_bounds(&mut self, dim: DimensionId) {
        self.min_safe_y = dimension_min_safe_y(dim);
    }

    /// Builder variant configuring dimension void-rescue bounds.
    pub fn with_dimension_bounds(mut self, dim: DimensionId) -> Self {
        self.set_dimension_bounds(dim);
        self
    }

    /// Sets an explicit finite minimum safe Y threshold for void rescue.
    pub fn set_min_safe_y(&mut self, min_y: f32) {
        self.min_safe_y = if min_y.is_finite() {
            min_y
        } else {
            OVERWORLD_MIN_SAFE_Y
        };
    }

    /// Returns the underwater kind code expected by `vox-render`:
    /// `0 = dry`, `1 = clear WATER`, `2 = SWAMP_WATER`.
    #[inline]
    pub const fn underwater_kind(&self) -> u8 {
        if !self.head_submerged {
            0
        } else if self.head_submerged_voxel.0 == VoxelId::SWAMP_WATER.0 {
            2
        } else {
            1
        }
    }

    pub fn with_mode(mut self, mode: MovementMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_look(mut self, yaw: f32, pitch: f32) -> Self {
        self.yaw = yaw;
        self.pitch = pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.grapple.hand_pos = self.hand_position();
        self
    }

    /// World-space eye/camera position (`feet + (0, current_eye_height + camera_step_offset_y, 0)`).
    #[inline]
    pub fn eye_position(&self) -> Vec3 {
        self.position + Vec3::Y * (self.current_eye_height + self.camera_step_offset_y)
    }

    /// World-space hand position used as the 3D grappling rope attachment origin.
    #[inline]
    pub fn hand_position(&self) -> Vec3 {
        let eye = self.eye_position();
        let fwd = self.forward();
        let right = self.flat_right();
        eye + right * 0.34 - Vec3::Y * 0.26 + fwd * 0.40
    }

    /// Unit 3D look direction matching `vox_render::camera::DualCamera::forward_fps`.
    #[inline]
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cy * cp, sp, sy * cp).normalize()
    }

    /// Horizontal unit forward vector projected onto XZ.
    #[inline]
    pub fn flat_forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cy, 0.0, sy)
    }

    /// Horizontal unit right vector (`flat_forward × +Y`).
    #[inline]
    pub fn flat_right(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(-sy, 0.0, cy)
    }

    /// Current player collision AABB.
    #[inline]
    pub fn aabb(&self) -> Aabb {
        player_aabb(self.position)
    }

    /// Returns `true` if a solid block at `target_pos` will not intersect the player's body.
    #[inline]
    pub fn can_place_block(&self, target_pos: WorldPos) -> bool {
        can_place_block(self.position, target_pos)
    }

    /// Applies mouse look delta with sensitivity and optional Y inversion.
    pub fn add_look_delta(&mut self, dx: f32, dy: f32, sensitivity: f32, invert_y: bool) {
        let scale = 0.0024 * sensitivity.max(0.05);
        self.yaw += dx * scale;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        self.pitch = (self.pitch + dy * scale * y_sign).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.grapple.hand_pos = self.hand_position();
    }

    /// Toggles between `MovementMode::Walk` and `MovementMode::Fly`.
    pub fn toggle_mode(&mut self) -> MovementMode {
        let next = match self.mode {
            MovementMode::Walk => MovementMode::Fly,
            MovementMode::Fly => MovementMode::Walk,
        };
        self.set_mode(next);
        next
    }

    /// Sets locomotion mode directly (clears active grapple when entering Fly).
    pub fn set_mode(&mut self, mode: MovementMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        if mode == MovementMode::Fly {
            self.grapple.active = false;
            self.on_ground = false;
            self.coyote_timer = 0.0;
            self.jump_buffer_timer = 0.0;
            self.mantle_cooldown = 0.0;
        }
    }

    /// Instantly teleports the player, clearing momentum and active grapple state.
    pub fn teleport(&mut self, feet_pos: Vec3) {
        self.position = feet_pos;
        self.velocity = Vec3::ZERO;
        self.speed_mps = 0.0;
        self.on_ground = false;
        self.in_water = false;
        self.head_submerged = false;
        self.head_submerged_voxel = VoxelId::AIR;
        self.head_water_depth = 0.0;
        self.coyote_timer = 0.0;
        self.jump_buffer_timer = 0.0;
        self.void_rescue_triggered = false;
        self.just_touched_lava = false;
        self.lava_bounce_cooldown = 0.0;
        self.just_landed_speed = 0.0;
        self.step_distance_accum = 0.0;
        self.footstep_triggered = false;
        self.ground_voxel = VoxelId::AIR;
        self.camera_step_offset_y = 0.0;
        self.current_eye_height = PLAYER_EYE_HEIGHT;
        self.just_jumped = false;
        self.just_mantled = false;
        self.just_entered_water = false;
        self.just_exited_water = false;
        self.water_impact_speed = 0.0;
        self.lateral_speed_signed = 0.0;
        self.mantle_cooldown = 0.0;
        self.grapple.active = false;
        self.grapple.hand_pos = self.hand_position();
    }

    /// Fires the grappling hook from an explicit `(eye, look_dir)` ray up to `max_range`.
    /// Anchors via exact DDA raycast; returns `Some(hit)` on latch.
    pub fn fire_grapple(
        &mut self,
        eye: Vec3,
        look_dir: Vec3,
        max_range: f32,
        world: &impl VoxelQuery,
    ) -> Option<VoxelHit> {
        let hit = raycast_voxels(eye, look_dir, max_range, world)?;
        let unit_dir = look_dir.normalize_or_zero();
        let normal = Vec3::new(
            f32::from(hit.face_normal[0]),
            f32::from(hit.face_normal[1]),
            f32::from(hit.face_normal[2]),
        );
        let anchor = eye + unit_dir * hit.distance + normal * 0.02;
        let attach_origin = self.grapple_attach_point();
        let rope_length = (anchor - attach_origin).length().max(1.5);

        self.mode = MovementMode::Walk;
        self.grapple = GrappleState {
            active: true,
            anchor,
            anchor_voxel: hit.voxel_pos,
            rope_length,
            hand_pos: self.hand_position(),
        };

        // Initial tug off the ground when latching above the player for immediate responsiveness.
        let to_anchor = (anchor - attach_origin).normalize_or_zero();
        if self.on_ground && to_anchor.y > 0.15 {
            self.velocity.y = self.velocity.y.max(3.2);
            self.on_ground = false;
        }
        Some(hit)
    }

    /// Convenience wrapper firing the grapple along the player's current eye & look direction
    /// using `GRAPPLE_MAX_RANGE` (`48.0`).
    pub fn fire_grapple_from_view(&mut self, world: &impl VoxelQuery) -> Option<VoxelHit> {
        self.fire_grapple(
            self.eye_position(),
            self.forward(),
            GRAPPLE_MAX_RANGE,
            world,
        )
    }

    /// Releases an active grapple and applies a smooth momentum boost for expressive swings.
    pub fn release_grapple(&mut self) {
        if !self.grapple.active {
            return;
        }
        self.grapple.active = false;
        let speed = self.velocity.length();
        if speed > 3.0 {
            let boosted = (self.velocity * 1.14).clamp_length_max(GRAPPLE_MAX_SPEED);
            self.velocity = boosted;
            // Subtle upward arc lift on release when moving fast horizontally or upward.
            if self.velocity.y > -4.0 {
                self.velocity.y = (self.velocity.y + 2.4).min(16.0);
            }
        }
        self.speed_mps = self.velocity.length();
    }

    /// Toggles the grappling hook: releases if active, otherwise fires along current view.
    pub fn toggle_grapple(&mut self, world: &impl VoxelQuery) -> bool {
        if self.grapple.active {
            self.release_grapple();
            false
        } else {
            self.fire_grapple_from_view(world).is_some()
        }
    }

    /// Returns `(hand_pos, anchor_pos)` when the grappling hook is attached.
    #[inline]
    pub fn grapple_rope_endpoints(&self) -> Option<(Vec3, Vec3)> {
        self.grapple.rope_endpoints()
    }

    /// Alias for [`Self::update`], advancing player physics by `dt` seconds against `world`.
    #[inline]
    pub fn step(&mut self, input: &PlayerInput, dt: f32, world: &impl VoxelQuery) {
        self.update(input, dt, world);
    }

    /// Advances player physics by `dt` seconds against `world`.
    pub fn update(&mut self, input: &PlayerInput, dt: f32, world: &impl VoxelQuery) {
        self.just_landed_speed = 0.0;
        self.footstep_triggered = false;
        self.void_rescue_triggered = false;
        self.just_touched_lava = false;
        self.just_jumped = false;
        self.just_mantled = false;
        self.just_entered_water = false;
        self.just_exited_water = false;
        self.water_impact_speed = 0.0;
        self.set_gravity_scale(self.gravity_scale);
        if !self.min_safe_y.is_finite() {
            self.min_safe_y = OVERWORLD_MIN_SAFE_Y;
        }
        if !self.camera_step_offset_y.is_finite() {
            self.camera_step_offset_y = 0.0;
        } else {
            self.camera_step_offset_y = self
                .camera_step_offset_y
                .clamp(CAMERA_STEP_MIN_OFFSET, 0.0);
        }
        if !self.current_eye_height.is_finite() || self.current_eye_height <= 0.0 {
            self.current_eye_height = PLAYER_EYE_HEIGHT;
        } else {
            self.current_eye_height = self
                .current_eye_height
                .clamp(CROUCH_EYE_HEIGHT, PLAYER_EYE_HEIGHT);
        }
        if !self.mantle_cooldown.is_finite() {
            self.mantle_cooldown = 0.0;
        }

        // Hard guard against NaN/Inf state so swept voxel loops can never hang or poison position.
        if !self.yaw.is_finite() {
            self.yaw = 0.0;
        }
        if !self.pitch.is_finite() {
            self.pitch = 0.0;
        } else {
            self.pitch = self.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        }
        if !self.velocity.is_finite() {
            self.velocity = Vec3::ZERO;
            self.speed_mps = 0.0;
            self.lateral_speed_signed = 0.0;
        } else {
            self.velocity = self.velocity.clamp(
                Vec3::splat(-MAX_SAFE_VELOCITY_COMPONENT),
                Vec3::splat(MAX_SAFE_VELOCITY_COMPONENT),
            );
        }
        if !self.position.is_finite() {
            self.position = Vec3::new(
                if self.position.x.is_finite() { self.position.x } else { 0.0 },
                if self.position.y.is_finite() { self.position.y } else { 0.0 },
                if self.position.z.is_finite() { self.position.z } else { 0.0 },
            );
            self.velocity = Vec3::ZERO;
            self.speed_mps = 0.0;
            self.lateral_speed_signed = 0.0;
            self.grapple.active = false;
            return;
        }

        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.clamp(0.0001, 0.1);

        let jump_triggered = input.jump_pressed || (input.jump && !self.prev_jump_held);
        let jump_released = self.prev_jump_held && !input.jump;
        self.prev_jump_held = input.jump;

        match self.mode {
            MovementMode::Fly => {
                let was_in_water = self.in_water;
                self.lava_bounce_cooldown = (self.lava_bounce_cooldown - dt).max(0.0);
                self.mantle_cooldown = (self.mantle_cooldown - dt).max(0.0);
                if self.camera_step_offset_y != 0.0 {
                    self.camera_step_offset_y *= (-CAMERA_STEP_DECAY_RATE * dt).exp();
                    if self.camera_step_offset_y.abs() < 1e-4 {
                        self.camera_step_offset_y = 0.0;
                    }
                }
                let eye_blend = (1.0 - (-CROUCH_EYE_INTERP_RATE * dt).exp()).clamp(0.0, 1.0);
                self.current_eye_height +=
                    (PLAYER_EYE_HEIGHT - self.current_eye_height) * eye_blend;
                if (self.current_eye_height - PLAYER_EYE_HEIGHT).abs() < 1e-4 {
                    self.current_eye_height = PLAYER_EYE_HEIGHT;
                }
                self.update_fly(input, dt, world);
                if was_in_water {
                    self.just_exited_water = true;
                }
                self.step_distance_accum = 0.0;
                self.ground_voxel = VoxelId::AIR;
            }
            MovementMode::Walk => {
                let start_pos = self.position;
                if jump_triggered {
                    if self.grapple.active {
                        // Jumping while grappling detaches with a crisp launch boost.
                        self.release_grapple();
                        self.velocity.y = self.velocity.y.max(JUMP_VELOCITY * 0.92);
                        self.on_ground = false;
                        self.coyote_timer = 0.0;
                        self.jump_buffer_timer = 0.0;
                        self.just_jumped = true;
                    } else {
                        self.jump_buffer_timer = JUMP_BUFFER_SECS;
                    }
                }
                // Variable jump height: releasing Space while still rising cuts upward speed cleanly.
                if jump_released
                    && !self.in_water
                    && !self.grapple.active
                    && self.velocity.y > VARIABLE_JUMP_CUT_SPEED
                {
                    self.velocity.y *= VARIABLE_JUMP_CUT_MULT;
                }

                self.update_walk_substepped(input, dt, world);

                // Smooth crouch/stand eye-height interpolation (checking overhead clearance before uncrouching).
                let wants_crouch = input.crouch && !self.in_water;
                let effective_crouch = wants_crouch || !has_standing_clearance(self.position, world);
                let target_eye = if effective_crouch {
                    CROUCH_EYE_HEIGHT
                } else {
                    PLAYER_EYE_HEIGHT
                };
                let eye_blend = (1.0 - (-CROUCH_EYE_INTERP_RATE * dt).exp()).clamp(0.0, 1.0);
                self.current_eye_height += (target_eye - self.current_eye_height) * eye_blend;
                if (self.current_eye_height - target_eye).abs() < 1e-4 {
                    self.current_eye_height = target_eye;
                }

                // Refresh exact eye underwater state after final position & eye height update.
                let (submerged, eye_voxel, water_depth) =
                    sample_eye_water_state(self.eye_position(), world);
                self.head_submerged = submerged;
                self.head_submerged_voxel = eye_voxel;
                self.head_water_depth = water_depth;

                // Sample surface material under feet for audio footsteps & landing response.
                if self.on_ground {
                    self.ground_voxel = sample_ground_voxel(self.position, world);
                } else if self.in_water {
                    self.ground_voxel = VoxelId::WATER;
                } else {
                    self.ground_voxel = VoxelId::AIR;
                }

                // Accumulate grounded stride distance and emit crisp footstep triggers.
                if self.on_ground && !self.in_water && !self.grapple.active {
                    let horiz_dist =
                        (self.position.x - start_pos.x).hypot(self.position.z - start_pos.z);
                    let stride = if effective_crouch {
                        FOOTSTEP_STRIDE_METERS * 0.78
                    } else if input.sprint {
                        FOOTSTEP_STRIDE_METERS * 1.15
                    } else {
                        FOOTSTEP_STRIDE_METERS
                    };
                    self.step_distance_accum += horiz_dist;
                    if self.step_distance_accum >= stride {
                        self.step_distance_accum %= stride;
                        self.footstep_triggered = true;
                    }
                } else {
                    self.step_distance_accum = 0.0;
                }
            }
        }

        self.speed_mps = self.velocity.length();
        let flat_right = self.flat_right();
        self.lateral_speed_signed = self.velocity.x * flat_right.x + self.velocity.z * flat_right.z;
        self.grapple.hand_pos = self.hand_position();
    }

    #[inline]
    fn grapple_attach_point(&self) -> Vec3 {
        self.position + Vec3::new(0.0, PLAYER_HEIGHT * 0.72, 0.0)
    }

    fn update_fly(&mut self, input: &PlayerInput, dt: f32, world: &impl VoxelQuery) {
        let fwd = self.forward();
        let right = self.flat_right();
        let mut wish = Vec3::ZERO;
        if input.forward {
            wish += fwd;
        }
        if input.backward {
            wish -= fwd;
        }
        if input.right {
            wish += right;
        }
        if input.left {
            wish -= right;
        }
        if input.jump {
            wish += Vec3::Y;
        }
        if input.crouch {
            wish -= Vec3::Y;
        }

        let speed = if input.sprint {
            FLY_SPRINT_SPEED
        } else {
            FLY_SPEED
        };
        let target_vel = wish.normalize_or_zero() * speed;
        let blend = (1.0 - (-12.0 * dt).exp()).clamp(0.0, 1.0);
        self.velocity = self.velocity.lerp(target_vel, blend);
        self.position += self.velocity * dt;
        self.on_ground = false;
        self.in_water = false;

        // Compute true eye underwater state in Fly mode too so diving cameras render underwater!
        let (submerged, eye_voxel, water_depth) =
            sample_eye_water_state(self.eye_position(), world);
        self.head_submerged = submerged;
        self.head_submerged_voxel = eye_voxel;
        self.head_water_depth = water_depth;
    }

    fn update_walk_substepped(&mut self, input: &PlayerInput, dt: f32, world: &impl VoxelQuery) {
        // Estimate peak speed including asymmetric fall gravity/grapple impulse to guarantee zero tunneling.
        let effective_gravity = GRAVITY * self.gravity_scale * FALL_GRAVITY_MULT;
        let estimated_speed = self
            .velocity
            .length()
            .max(if self.grapple.active {
                GRAPPLE_MAX_SPEED * 0.5
            } else {
                0.0
            })
            + (effective_gravity.abs() * dt);

        let substeps = if estimated_speed > SUBSTEP_SPEED_THRESHOLD {
            ((estimated_speed * dt / MAX_SUBSTEP_DISPLACEMENT).ceil() as u32).clamp(2, 32)
        } else {
            ((estimated_speed * dt / 0.30).ceil() as u32).clamp(1, 16)
        };

        let sub_dt = dt / (substeps as f32);
        for _ in 0..substeps {
            self.step_walk(input, sub_dt, world);
        }
    }

    fn step_walk(&mut self, input: &PlayerInput, dt: f32, world: &impl VoxelQuery) {
        self.lava_bounce_cooldown = (self.lava_bounce_cooldown - dt).max(0.0);
        self.mantle_cooldown = (self.mantle_cooldown - dt).max(0.0);

        // Smoothly decay previous camera step/mantle offset BEFORE resolving new steps so
        // any step-up or mantle on this tick absorbs its full +dy without an instant eye snap.
        if self.camera_step_offset_y != 0.0 {
            self.camera_step_offset_y *= (-CAMERA_STEP_DECAY_RATE * dt).exp();
            if self.camera_step_offset_y.abs() < 1e-4 {
                self.camera_step_offset_y = 0.0;
            }
        }

        // 1. Sample water submersion across player height and emit enter/exit splash transitions.
        let prev_in_water = self.in_water;
        let pre_water_speed = self.velocity.length();
        let submersion = sample_water_submersion(self.position, world);
        self.in_water = submersion > 0.0;
        if !prev_in_water && self.in_water {
            self.just_entered_water = true;
            self.water_impact_speed = self.water_impact_speed.max(pre_water_speed);
        } else if prev_in_water && !self.in_water {
            self.just_exited_water = true;
        }
        let (submerged, eye_voxel, water_depth) = sample_eye_water_state(self.eye_position(), world);
        self.head_submerged = submerged;
        self.head_submerged_voxel = eye_voxel;
        self.head_water_depth = water_depth;

        // 2. Update coyote time and jump buffer timers.
        if self.on_ground {
            self.coyote_timer = COYOTE_TIME_SECS;
        } else {
            self.coyote_timer = (self.coyote_timer - dt).max(0.0);
        }

        // 3. Compute desired horizontal input direction.
        let fwd = self.flat_forward();
        let right = self.flat_right();
        let mut wish_dir = Vec3::ZERO;
        if input.forward {
            wish_dir += fwd;
        }
        if input.backward {
            wish_dir -= fwd;
        }
        if input.right {
            wish_dir += right;
        }
        if input.left {
            wish_dir -= right;
        }
        wish_dir.y = 0.0;
        let has_wish = wish_dir.length_squared() > 1e-6;
        if has_wish {
            wish_dir = wish_dir.normalize();
        }

        // 4. Horizontal & vertical acceleration depending on water / ground / air.
        let forced_crouch = self.current_eye_height < PLAYER_EYE_HEIGHT - 0.05
            && !has_standing_clearance(self.position, world);
        if self.in_water {
            self.apply_water_forces(input, wish_dir, has_wish, submersion, dt);
        } else {
            self.apply_ground_air_forces(input, forced_crouch, wish_dir, has_wish, dt);
        }

        // 5. Execute buffered jump if within coyote window (with sprint-jump forward momentum boost).
        if self.jump_buffer_timer > 0.0 && self.coyote_timer > 0.0 && !self.in_water {
            self.velocity.y = JUMP_VELOCITY;
            if input.sprint && !input.crouch && !forced_crouch && has_wish {
                self.velocity.x += wish_dir.x * SPRINT_JUMP_BOOST;
                self.velocity.z += wish_dir.z * SPRINT_JUMP_BOOST;
            }
            self.on_ground = false;
            self.coyote_timer = 0.0;
            self.jump_buffer_timer = 0.0;
            self.just_jumped = true;
        }
        self.jump_buffer_timer = (self.jump_buffer_timer - dt).max(0.0);

        // 6. Apply grappling hook pendulum constraint and smooth reel-in tension.
        if self.grapple.active {
            self.apply_grapple_forces(input, dt, world);
        }

        // 7. Swept AABB axis-by-axis collision resolution with crouch ledge-guard,
        // automatic 1-block step-up, 2-block airborne ledge mantle, and shoreline exit hop.
        let was_on_ground = self.on_ground;
        let mut dx = self.velocity.x * dt;
        let mut dz = self.velocity.z * dt;
        let mut dy = self.velocity.y * dt;

        let start_pos = self.position;

        // Crouch ledge-guard: when grounded & holding crouch, test X and Z independently so
        // the player slides smoothly along cliff edges without stepping over a drop > 1.2m.
        if was_on_ground && input.crouch && !self.in_water && !self.grapple.active {
            let (guarded_dx, guarded_dz, blocked_x, blocked_z) =
                apply_crouch_ledge_guard(start_pos, dx, dz, CROUCH_LEDGE_MAX_DROP, world);
            dx = guarded_dx;
            dz = guarded_dz;
            if blocked_x {
                self.velocity.x = 0.0;
            }
            if blocked_z {
                self.velocity.z = 0.0;
            }
        }

        let (normal_pos, hit_x, hit_z) = resolve_horizontal(start_pos, dx, dz, world);

        let mut stepped_up = false;
        let mut mantled = false;
        let horiz_blocked = (hit_x && dx.abs() > 1e-6) || (hit_z && dz.abs() > 1e-6);
        if horiz_blocked
            && (was_on_ground || self.in_water)
            && !self.grapple.active
            && let Some(step_pos) =
                try_step_up(start_pos, normal_pos, dx, dz, MAX_STEP_HEIGHT, world)
        {
            let step_dy = (step_pos.y - start_pos.y).max(0.0);
            if step_dy > 0.0 {
                self.camera_step_offset_y =
                    (self.camera_step_offset_y - step_dy).clamp(CAMERA_STEP_MIN_OFFSET, 0.0);
            }
            self.position = step_pos;
            self.on_ground = true;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
            stepped_up = true;
        }

        // Automatic 2-block ledge mantle / vault when airborne & pressing into a climbable wall.
        if !stepped_up
            && horiz_blocked
            && !was_on_ground
            && !self.in_water
            && !self.grapple.active
            && has_wish
            && self.mantle_cooldown <= 0.0
            && self.velocity.y > -12.0
            && let Some(mantle_pos) = try_ledge_mantle(start_pos, wish_dir, world)
        {
            let mantle_dy = (mantle_pos.y - start_pos.y).max(0.0);
            if mantle_dy > 0.0 {
                self.camera_step_offset_y =
                    (self.camera_step_offset_y - mantle_dy).clamp(CAMERA_STEP_MIN_OFFSET, 0.0);
            }
            self.position = mantle_pos;
            self.velocity.y = MANTLE_EXIT_VELOCITY_Y;
            let fwd_proj = self.velocity.x * wish_dir.x + self.velocity.z * wish_dir.z;
            let min_fwd = 2.6;
            if fwd_proj < min_fwd {
                self.velocity.x += wish_dir.x * (min_fwd - fwd_proj);
                self.velocity.z += wish_dir.z * (min_fwd - fwd_proj);
            }
            self.on_ground = false;
            self.coyote_timer = 0.0;
            self.jump_buffer_timer = 0.0;
            self.just_mantled = true;
            self.mantle_cooldown = MANTLE_COOLDOWN_SECS;
            mantled = true;
        }

        if !stepped_up && !mantled {
            self.position = normal_pos;
            if hit_x {
                self.velocity.x = 0.0;
            }
            if hit_z {
                self.velocity.z = 0.0;
            }

            // Water-exit shoreline hop: crisp upward boost when pressing jump against a dry shore block.
            if horiz_blocked && self.in_water && input.jump && !self.grapple.active {
                let probe_dir = if has_wish {
                    wish_dir
                } else {
                    Vec3::new(dx, 0.0, dz).normalize_or_zero()
                };
                if has_shoreline_exit_clearance(start_pos, probe_dir, world)
                    && self.velocity.y < WATER_EXIT_HOP_VELOCITY
                {
                    self.velocity.y = WATER_EXIT_HOP_VELOCITY;
                    dy = self.velocity.y * dt;
                }
            }
        }

        // Resolve vertical movement (skip redundant downward settle on step-up or mantle hoist).
        if !mantled && (!stepped_up || dy > 0.0) {
            let pre_impact_vy = self.velocity.y;
            let (new_y, hit_y) = resolve_y(self.position, dy, world);
            self.position.y = new_y;
            if hit_y {
                if dy < 0.0 {
                    if !was_on_ground && !self.in_water {
                        self.just_landed_speed =
                            self.just_landed_speed.max((-pre_impact_vy).max(0.0));
                    }
                    self.on_ground = true;
                }
                self.velocity.y = 0.0;
            } else if dy > 0.0 {
                self.on_ground = false;
            } else {
                self.on_ground = was_on_ground && has_ground_support(self.position, world);
            }
        }

        // Re-enforce tight rope constraint after collision resolution so rope never over-stretches.
        if self.grapple.active {
            let attach = self.grapple_attach_point();
            let to_anchor = self.grapple.anchor - attach;
            let dist = to_anchor.length();
            if dist > self.grapple.rope_length && dist > 1e-4 {
                let dir_to_anchor = to_anchor / dist;
                let radial_vel = self.velocity.dot(dir_to_anchor);
                if radial_vel < 0.0 {
                    self.velocity -= dir_to_anchor * radial_vel;
                }
            }
        }

        // 8. LAVA_MAGMA hazard: forgiving thermal updraft bounce + gentle backward nudge so
        // players never stroll casually over magma or get trapped inside Umbra magma canyons.
        if self.lava_bounce_cooldown <= 0.0 && is_touching_lava(self.position, world) {
            self.just_touched_lava = true;
            self.lava_bounce_cooldown = LAVA_BOUNCE_COOLDOWN_SECS;
            self.velocity.y = self.velocity.y.max(LAVA_BOUNCE_VELOCITY);
            let back = -self.flat_forward();
            self.velocity.x += back.x * LAVA_BACKWARD_NUDGE;
            self.velocity.z += back.z * LAVA_BACKWARD_NUDGE;
            self.on_ground = false;
            self.coyote_timer = 0.0;
            self.jump_buffer_timer = 0.0;
        }

        // 9. Dimension void rescue guard (prevents plummeting to -infinity in Aetherium/Overworld/Umbra).
        if self.position.y < self.min_safe_y {
            self.position.y = self.min_safe_y;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
            self.grapple.active = false;
            self.on_ground = false;
            self.void_rescue_triggered = true;
        }
    }

    fn apply_ground_air_forces(
        &mut self,
        input: &PlayerInput,
        forced_crouch: bool,
        wish_dir: Vec3,
        has_wish: bool,
        dt: f32,
    ) {
        let max_speed = if input.crouch || forced_crouch {
            CROUCH_SPEED
        } else if input.sprint {
            SPRINT_SPEED
        } else {
            WALK_SPEED
        };

        let mut horiz = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
        if self.on_ground && !self.grapple.active {
            if has_wish {
                let target = wish_dir * max_speed;
                let delta = target - horiz;
                let max_delta = GROUND_ACCEL * dt;
                if delta.length_squared() <= max_delta * max_delta {
                    horiz = target;
                } else {
                    horiz += delta.normalize() * max_delta;
                }
            } else {
                let damp = (-GROUND_FRICTION * dt).exp();
                horiz *= damp;
                if horiz.length_squared() < 1e-4 {
                    horiz = Vec3::ZERO;
                }
            }
        } else {
            // Quake/Source-style momentum-preserving air control so sprint-jumps & grapple swings stay fluid.
            if has_wish {
                let current_proj = horiz.dot(wish_dir);
                let add_speed = (max_speed - current_proj).max(0.0);
                let accel = (AIR_ACCEL * dt).min(add_speed);
                horiz += wish_dir * accel;
            }
            let drag = (-AIR_DRAG * dt).exp();
            horiz *= drag;
        }

        self.velocity.x = horiz.x;
        self.velocity.z = horiz.z;

        // True asymmetric athletic gravity: crisp ascent, gentle apex hang while holding jump,
        // and heavier 1.38× descent eliminating floaty balloon physics.
        let base_gravity = GRAVITY * self.gravity_scale;
        let gravity_mult = if !self.on_ground
            && !self.grapple.active
            && self.velocity.y.abs() < APEX_HANG_SPEED_THRESHOLD
            && input.jump
        {
            APEX_HANG_GRAVITY_MULT
        } else if self.velocity.y < 0.0 {
            FALL_GRAVITY_MULT
        } else {
            1.0
        };
        let scaled_gravity = base_gravity * gravity_mult;
        let max_fall = MAX_FALL_SPEED * self.gravity_scale.sqrt().clamp(0.70, 1.35);
        self.velocity.y = (self.velocity.y + scaled_gravity * dt).max(max_fall);
    }

    fn apply_water_forces(
        &mut self,
        input: &PlayerInput,
        wish_dir: Vec3,
        has_wish: bool,
        submersion: f32,
        dt: f32,
    ) {
        let max_swim = if input.sprint {
            SWIM_SPRINT_SPEED
        } else {
            SWIM_SPEED
        };

        let mut horiz = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
        if has_wish {
            let target = wish_dir * max_swim;
            let blend = (1.0 - (-8.0 * dt).exp()).clamp(0.0, 1.0);
            horiz = horiz.lerp(target, blend);
        } else {
            horiz *= (-5.5 * dt).exp();
        }
        self.velocity.x = horiz.x;
        self.velocity.z = horiz.z;

        // Buoyancy balances reduced gravity around waist/chest submersion (~0.44)
        // and briskly floats a submerged player back to the surface with eyes clear of water.
        let water_gravity = GRAVITY * self.gravity_scale * 0.24; // -6.96 m/s² at 1.0× gravity
        let buoyancy = submersion * 15.8; // up to +15.8 m/s² when fully submerged
        let swim_vert = if input.jump {
            16.0
        } else if input.crouch {
            -16.5
        } else {
            0.0
        };

        self.velocity.y += (water_gravity + buoyancy + swim_vert) * dt;
        self.velocity.y *= (-3.4 * dt).exp();
        self.velocity.y = self.velocity.y.clamp(-8.5, 7.8);
    }

    fn apply_grapple_forces(&mut self, input: &PlayerInput, dt: f32, world: &impl VoxelQuery) {
        // Release automatically if the anchored voxel was destroyed.
        let anchor_voxel = world.get_voxel_pos(self.grapple.anchor_voxel);
        if !is_solid_voxel(anchor_voxel) {
            self.release_grapple();
            return;
        }

        let attach = self.grapple_attach_point();
        let to_anchor = self.grapple.anchor - attach;
        let dist = to_anchor.length();
        if dist < 0.05 {
            return;
        }
        let dir_to_anchor = to_anchor / dist;

        // Smooth reel-in shortens target rope length and applies steady tension toward the anchor.
        let reel_rate = if input.grapple_reel { 16.0 } else { 5.5 };
        let pull_accel = if input.grapple_reel { 36.0 } else { 22.0 };

        let min_rope = 1.8;
        self.grapple.rope_length = (self.grapple.rope_length - reel_rate * dt)
            .min(dist)
            .max(min_rope);

        // Apply smooth reel-in tension along the rope.
        if dist > min_rope {
            self.velocity += dir_to_anchor * (pull_accel * dt);
        }

        // Pendulum constraint: prevent moving outward past the taut rope length while
        // conserving 100% of tangential swinging momentum.
        if dist >= self.grapple.rope_length {
            let radial_vel = self.velocity.dot(dir_to_anchor);
            if radial_vel < 0.0 {
                self.velocity -= dir_to_anchor * radial_vel;
            }
            let stretch = (dist - self.grapple.rope_length).min(6.0);
            self.velocity += dir_to_anchor * (stretch * 18.0 * dt);
        }

        self.velocity = self.velocity.clamp_length_max(GRAPPLE_MAX_SPEED);
    }
}

/// Samples whether the camera eye sits inside a water voxel, which water voxel (`WATER` vs
/// `SWAMP_WATER`), and approximate depth in meters below the water surface (`0.0..=16.0`).
fn sample_eye_water_state(eye: Vec3, world: &impl VoxelQuery) -> (bool, VoxelId, f32) {
    let ex = eye.x.floor() as i64;
    let ey = eye.y.floor() as i64;
    let ez = eye.z.floor() as i64;
    let eye_voxel = world.get_voxel(ex, ey, ez);
    if !eye_voxel.is_water() {
        return (false, VoxelId::AIR, 0.0);
    }

    let mut depth = ((ey + 1) as f32 - eye.y).clamp(0.0, 1.0);
    for dy in 1..=16 {
        if world.is_water(ex, ey + dy, ez) {
            depth += 1.0;
        } else {
            break;
        }
    }
    (true, eye_voxel, depth.clamp(0.0, MAX_HEAD_WATER_DEPTH))
}

/// Returns `true` if the player's feet stand on or lower body touches `VoxelId::LAVA_MAGMA`.
fn is_touching_lava(feet_pos: Vec3, world: &impl VoxelQuery) -> bool {
    let aabb = player_aabb(feet_pos);

    // 1. Standing directly on top of magma.
    let floor_vy = (feet_pos.y - 0.06).floor() as i64;
    let dist_to_top = feet_pos.y - (floor_vy + 1) as f32;
    if (-0.06..=0.06).contains(&dist_to_top) {
        let min_x = (aabb.min.x + COLLISION_EPS).floor() as i64;
        let max_x = (aabb.max.x - COLLISION_EPS).floor() as i64;
        let min_z = (aabb.min.z + COLLISION_EPS).floor() as i64;
        let max_z = (aabb.max.z - COLLISION_EPS).floor() as i64;
        for vz in min_z..=max_z {
            for vx in min_x..=max_x {
                if world.get_voxel(vx, floor_vy, vz) == VoxelId::LAVA_MAGMA {
                    return true;
                }
            }
        }
    }

    // 2. Brushing against or embedded in magma alongside the lower/mid body.
    const TOUCH_MARGIN: f32 = 0.025;
    let min_x = (aabb.min.x - TOUCH_MARGIN).floor() as i64;
    let max_x = (aabb.max.x + TOUCH_MARGIN).floor() as i64;
    let min_z = (aabb.min.z - TOUCH_MARGIN).floor() as i64;
    let max_z = (aabb.max.z + TOUCH_MARGIN).floor() as i64;
    let min_y = (feet_pos.y + 0.02).floor() as i64;
    let max_y = (feet_pos.y + 1.15).floor() as i64;
    for vy in min_y..=max_y {
        for vz in min_z..=max_z {
            for vx in min_x..=max_x {
                if world.get_voxel(vx, vy, vz) == VoxelId::LAVA_MAGMA {
                    return true;
                }
            }
        }
    }
    false
}

/// Samples what fraction `[0.0..=1.0]` of the player's vertical span is immersed in water.
fn sample_water_submersion(feet_pos: Vec3, world: &impl VoxelQuery) -> f32 {
    const SAMPLE_HEIGHTS: [f32; 8] = [0.10, 0.30, 0.50, 0.70, 0.90, 1.10, 1.30, 1.50];
    let wx = feet_pos.x.floor() as i64;
    let wz = feet_pos.z.floor() as i64;
    let mut hits = 0u32;
    for h in SAMPLE_HEIGHTS {
        let wy = (feet_pos.y + h).floor() as i64;
        if world.is_water(wx, wy, wz) {
            hits += 1;
        }
    }
    hits as f32 / SAMPLE_HEIGHTS.len() as f32
}

/// Returns `true` if any solid voxel intersects the given AABB (inset by `COLLISION_EPS`).
fn aabb_overlaps_solid(aabb: &Aabb, world: &impl VoxelQuery) -> bool {
    let min_x = (aabb.min.x + COLLISION_EPS).floor() as i64;
    let max_x = (aabb.max.x - COLLISION_EPS).floor() as i64;
    let min_y = (aabb.min.y + COLLISION_EPS).floor() as i64;
    let max_y = (aabb.max.y - COLLISION_EPS).floor() as i64;
    let min_z = (aabb.min.z + COLLISION_EPS).floor() as i64;
    let max_z = (aabb.max.z - COLLISION_EPS).floor() as i64;

    for vy in min_y..=max_y {
        for vz in min_z..=max_z {
            for vx in min_x..=max_x {
                if world.is_solid(vx, vy, vz) {
                    return true;
                }
            }
        }
    }
    false
}

/// Checks whether a solid voxel directly supports the player's feet within `0.025` blocks.
fn has_ground_support(feet_pos: Vec3, world: &impl VoxelQuery) -> bool {
    let floor_vy = (feet_pos.y - 0.02).floor() as i64;
    let dist_to_top = feet_pos.y - (floor_vy + 1) as f32;
    if !(-0.01..=0.025).contains(&dist_to_top) {
        return false;
    }

    let aabb = player_aabb(feet_pos);
    let min_x = (aabb.min.x + COLLISION_EPS).floor() as i64;
    let max_x = (aabb.max.x - COLLISION_EPS).floor() as i64;
    let min_z = (aabb.min.z + COLLISION_EPS).floor() as i64;
    let max_z = (aabb.max.z - COLLISION_EPS).floor() as i64;

    for vz in min_z..=max_z {
        for vx in min_x..=max_x {
            if world.is_solid(vx, floor_vy, vz) {
                return true;
            }
        }
    }
    false
}

/// Samples the primary solid voxel directly supporting the player's feet.
fn sample_ground_voxel(feet_pos: Vec3, world: &impl VoxelQuery) -> VoxelId {
    let floor_vy = (feet_pos.y - 0.05).floor() as i64;
    let center_vx = feet_pos.x.floor() as i64;
    let center_vz = feet_pos.z.floor() as i64;
    let center = world.get_voxel(center_vx, floor_vy, center_vz);
    if is_solid_voxel(center) {
        return center;
    }

    let aabb = player_aabb(feet_pos);
    let min_x = (aabb.min.x + COLLISION_EPS).floor() as i64;
    let max_x = (aabb.max.x - COLLISION_EPS).floor() as i64;
    let min_z = (aabb.min.z + COLLISION_EPS).floor() as i64;
    let max_z = (aabb.max.z - COLLISION_EPS).floor() as i64;
    for vz in min_z..=max_z {
        for vx in min_x..=max_x {
            let voxel = world.get_voxel(vx, floor_vy, vz);
            if is_solid_voxel(voxel) {
                return voxel;
            }
        }
    }
    VoxelId::AIR
}

/// Sweeps horizontal motion along X then Z, returning `(new_pos, hit_x, hit_z)`.
fn resolve_horizontal(pos: Vec3, dx: f32, dz: f32, world: &impl VoxelQuery) -> (Vec3, bool, bool) {
    let (nx, hit_x) = resolve_x(pos, dx, world);
    let after_x = Vec3::new(nx, pos.y, pos.z);
    let (nz, hit_z) = resolve_z(after_x, dz, world);
    (Vec3::new(nx, pos.y, nz), hit_x, hit_z)
}

/// Swept single-axis X collision resolver (checks every voxel slice crossed along the travel path).
fn resolve_x(pos: Vec3, dx: f32, world: &impl VoxelQuery) -> (f32, bool) {
    if !pos.is_finite() || !dx.is_finite() || dx.abs() < 1e-8 {
        return (if pos.x.is_finite() { pos.x } else { 0.0 }, false);
    }
    let dx = dx.clamp(-MAX_SWEEP_DISPLACEMENT, MAX_SWEEP_DISPLACEMENT);
    let aabb = player_aabb(pos);
    let min_y = (aabb.min.y + COLLISION_EPS).floor() as i64;
    let max_y = (aabb.max.y - COLLISION_EPS).floor() as i64;
    let min_z = (aabb.min.z + COLLISION_EPS).floor() as i64;
    let max_z = (aabb.max.z - COLLISION_EPS).floor() as i64;

    if dx > 0.0 {
        let first_vx = (aabb.max.x - COLLISION_EPS).floor() as i64 + 1;
        let last_vx = ((aabb.max.x + dx - COLLISION_EPS).floor() as i64).min(first_vx + 64);
        for vx in first_vx..=last_vx {
            for vy in min_y..=max_y {
                for vz in min_z..=max_z {
                    if world.is_solid(vx, vy, vz) {
                        let clamped = (vx as f32 - PLAYER_HALF_WIDTH - COLLISION_EPS).max(pos.x);
                        return (clamped, true);
                    }
                }
            }
        }
    } else {
        let first_vx = (aabb.min.x + COLLISION_EPS).floor() as i64 - 1;
        let last_vx = ((aabb.min.x + dx + COLLISION_EPS).floor() as i64).max(first_vx - 64);
        for vx in (last_vx..=first_vx).rev() {
            for vy in min_y..=max_y {
                for vz in min_z..=max_z {
                    if world.is_solid(vx, vy, vz) {
                        let clamped =
                            ((vx + 1) as f32 + PLAYER_HALF_WIDTH + COLLISION_EPS).min(pos.x);
                        return (clamped, true);
                    }
                }
            }
        }
    }

    (pos.x + dx, false)
}

/// Swept single-axis Z collision resolver.
fn resolve_z(pos: Vec3, dz: f32, world: &impl VoxelQuery) -> (f32, bool) {
    if !pos.is_finite() || !dz.is_finite() || dz.abs() < 1e-8 {
        return (if pos.z.is_finite() { pos.z } else { 0.0 }, false);
    }
    let dz = dz.clamp(-MAX_SWEEP_DISPLACEMENT, MAX_SWEEP_DISPLACEMENT);
    let aabb = player_aabb(pos);
    let min_x = (aabb.min.x + COLLISION_EPS).floor() as i64;
    let max_x = (aabb.max.x - COLLISION_EPS).floor() as i64;
    let min_y = (aabb.min.y + COLLISION_EPS).floor() as i64;
    let max_y = (aabb.max.y - COLLISION_EPS).floor() as i64;

    if dz > 0.0 {
        let first_vz = (aabb.max.z - COLLISION_EPS).floor() as i64 + 1;
        let last_vz = ((aabb.max.z + dz - COLLISION_EPS).floor() as i64).min(first_vz + 64);
        for vz in first_vz..=last_vz {
            for vy in min_y..=max_y {
                for vx in min_x..=max_x {
                    if world.is_solid(vx, vy, vz) {
                        let clamped = (vz as f32 - PLAYER_HALF_WIDTH - COLLISION_EPS).max(pos.z);
                        return (clamped, true);
                    }
                }
            }
        }
    } else {
        let first_vz = (aabb.min.z + COLLISION_EPS).floor() as i64 - 1;
        let last_vz = ((aabb.min.z + dz + COLLISION_EPS).floor() as i64).max(first_vz - 64);
        for vz in (last_vz..=first_vz).rev() {
            for vy in min_y..=max_y {
                for vx in min_x..=max_x {
                    if world.is_solid(vx, vy, vz) {
                        let clamped =
                            ((vz + 1) as f32 + PLAYER_HALF_WIDTH + COLLISION_EPS).min(pos.z);
                        return (clamped, true);
                    }
                }
            }
        }
    }

    (pos.z + dz, false)
}

/// Swept single-axis Y collision resolver.
fn resolve_y(pos: Vec3, dy: f32, world: &impl VoxelQuery) -> (f32, bool) {
    if !pos.is_finite() || !dy.is_finite() || dy.abs() < 1e-8 {
        return (if pos.y.is_finite() { pos.y } else { 0.0 }, false);
    }
    let dy = dy.clamp(-MAX_SWEEP_DISPLACEMENT, MAX_SWEEP_DISPLACEMENT);
    let aabb = player_aabb(pos);
    let min_x = (aabb.min.x + COLLISION_EPS).floor() as i64;
    let max_x = (aabb.max.x - COLLISION_EPS).floor() as i64;
    let min_z = (aabb.min.z + COLLISION_EPS).floor() as i64;
    let max_z = (aabb.max.z - COLLISION_EPS).floor() as i64;

    if dy > 0.0 {
        let first_vy = (aabb.max.y - COLLISION_EPS).floor() as i64 + 1;
        let last_vy = ((aabb.max.y + dy - COLLISION_EPS).floor() as i64).min(first_vy + 64);
        for vy in first_vy..=last_vy {
            for vz in min_z..=max_z {
                for vx in min_x..=max_x {
                    if world.is_solid(vx, vy, vz) {
                        let clamped = (vy as f32 - PLAYER_HEIGHT - COLLISION_EPS).max(pos.y);
                        return (clamped, true);
                    }
                }
            }
        }
    } else {
        let first_vy = (aabb.min.y + COLLISION_EPS).floor() as i64 - 1;
        let last_vy = ((aabb.min.y + dy + COLLISION_EPS).floor() as i64).max(first_vy - 64);
        for vy in (last_vy..=first_vy).rev() {
            for vz in min_z..=max_z {
                for vx in min_x..=max_x {
                    if world.is_solid(vx, vy, vz) {
                        let clamped = ((vy + 1) as f32).min(pos.y);
                        return (clamped, true);
                    }
                }
            }
        }
    }

    (pos.y + dy, false)
}

/// Attempts an automatic 1-block ledge step-up when horizontal motion is obstructed.
fn try_step_up(
    start_pos: Vec3,
    normal_pos: Vec3,
    dx: f32,
    dz: f32,
    max_step: f32,
    world: &impl VoxelQuery,
) -> Option<Vec3> {
    // 1. Lift straight up up to `max_step` (respecting any low ceiling).
    let (lifted_y, _) = resolve_y(start_pos, max_step, world);
    let actual_lift = lifted_y - start_pos.y;
    if actual_lift < 0.1 {
        return None;
    }

    // 2. Try moving horizontally at the lifted elevation.
    let lifted_pos = Vec3::new(start_pos.x, lifted_y, start_pos.z);
    let (moved_pos, _, _) = resolve_horizontal(lifted_pos, dx, dz, world);

    // 3. Settle back down onto the ledge surface.
    let (settled_y, landed) = resolve_y(moved_pos, -actual_lift, world);
    let settled_pos = Vec3::new(moved_pos.x, settled_y, moved_pos.z);

    if !landed {
        return None;
    }

    // Must actually step UP within 1-block limit and gain strictly more horizontal progress.
    let rise = settled_pos.y - start_pos.y;
    if rise <= 0.05 || rise > max_step {
        return None;
    }

    let normal_dist_sq =
        (normal_pos.x - start_pos.x).powi(2) + (normal_pos.z - start_pos.z).powi(2);
    let stepped_dist_sq =
        (settled_pos.x - start_pos.x).powi(2) + (settled_pos.z - start_pos.z).powi(2);
    if stepped_dist_sq <= normal_dist_sq + 1e-6 {
        return None;
    }

    if aabb_overlaps_solid(&player_aabb(settled_pos), world) {
        return None;
    }

    Some(settled_pos)
}

/// Returns `true` if there is unobstructed overhead headroom to stand upright at `feet_pos`.
fn has_standing_clearance(feet_pos: Vec3, world: &impl VoxelQuery) -> bool {
    let head_box = Aabb::new(
        Vec3::new(
            feet_pos.x - PLAYER_HALF_WIDTH,
            feet_pos.y + CROUCH_EYE_HEIGHT,
            feet_pos.z - PLAYER_HALF_WIDTH,
        ),
        Vec3::new(
            feet_pos.x + PLAYER_HALF_WIDTH,
            feet_pos.y + PLAYER_HEIGHT,
            feet_pos.z + PLAYER_HALF_WIDTH,
        ),
    );
    !aabb_overlaps_solid(&head_box, world)
}

/// Returns `true` if `feet_pos` has solid ground within `max_drop` meters below it.
fn has_safe_ledge_floor(feet_pos: Vec3, max_drop: f32, world: &impl VoxelQuery) -> bool {
    let (_, landed) = resolve_y(feet_pos, -max_drop, world);
    landed
}

/// Independently tests X and Z horizontal displacements while crouched on ground so the player
/// never walks off a drop deeper than `max_drop` (`1.2m`), while sliding smoothly along cliff edges.
fn apply_crouch_ledge_guard(
    start_pos: Vec3,
    dx: f32,
    dz: f32,
    max_drop: f32,
    world: &impl VoxelQuery,
) -> (f32, f32, bool, bool) {
    if !has_safe_ledge_floor(start_pos, max_drop, world) {
        return (dx, dz, false, false);
    }

    let mut out_dx = dx;
    let mut blocked_x = false;
    if dx.abs() > 1e-6 {
        let (cand_x, _) = resolve_x(start_pos, dx, world);
        if !has_safe_ledge_floor(Vec3::new(cand_x, start_pos.y, start_pos.z), max_drop, world) {
            let mut safe = start_pos.x;
            let mut unsafe_x = cand_x;
            for _ in 0..5 {
                let mid = 0.5 * (safe + unsafe_x);
                if has_safe_ledge_floor(Vec3::new(mid, start_pos.y, start_pos.z), max_drop, world) {
                    safe = mid;
                } else {
                    unsafe_x = mid;
                }
            }
            out_dx = safe - start_pos.x;
            blocked_x = true;
        }
    }

    let pos_after_x = Vec3::new(start_pos.x + out_dx, start_pos.y, start_pos.z);
    let mut out_dz = dz;
    let mut blocked_z = false;
    if dz.abs() > 1e-6 {
        let (cand_z, _) = resolve_z(pos_after_x, dz, world);
        if !has_safe_ledge_floor(Vec3::new(pos_after_x.x, start_pos.y, cand_z), max_drop, world) {
            let mut safe = pos_after_x.z;
            let mut unsafe_z = cand_z;
            for _ in 0..5 {
                let mid = 0.5 * (safe + unsafe_z);
                if has_safe_ledge_floor(Vec3::new(pos_after_x.x, start_pos.y, mid), max_drop, world)
                {
                    safe = mid;
                } else {
                    unsafe_z = mid;
                }
            }
            out_dz = safe - pos_after_x.z;
            blocked_z = true;
        }
    }

    (out_dx, out_dz, blocked_x, blocked_z)
}

/// Attempts an automatic airborne 2-block ledge mantle/vault when moving into a solid wall
/// whose top lies `MANTLE_MIN_HEIGHT..=MANTLE_MAX_HEIGHT` (`1.1..=2.45m`) above current feet
/// with at least 2 full empty voxel blocks of headroom above the ledge.
fn try_ledge_mantle(start_pos: Vec3, wish_dir: Vec3, world: &impl VoxelQuery) -> Option<Vec3> {
    if wish_dir.length_squared() < 1e-6 {
        return None;
    }

    let min_vy = (start_pos.y + MANTLE_MIN_HEIGHT - 1.0 - 1e-4).ceil() as i64;
    let max_vy = (start_pos.y + MANTLE_MAX_HEIGHT - 1.0 + 1e-4).floor() as i64;
    const LEDGE_NUDGE: f32 = 0.46;

    for vy in min_vy..=max_vy {
        let ledge_top = (vy + 1) as f32;
        let rise = ledge_top - start_pos.y;
        if !(MANTLE_MIN_HEIGHT..=MANTLE_MAX_HEIGHT).contains(&rise) {
            continue;
        }

        // Verify clear vertical headroom above current position up to the ledge height.
        let (lifted_y, _) = resolve_y(start_pos, rise, world);
        if lifted_y < ledge_top - 0.05 {
            continue;
        }

        // Attempt gentle forward nudge onto the ledge at `ledge_top`.
        let lifted_pos = Vec3::new(start_pos.x, ledge_top, start_pos.z);
        let (candidate, _, _) = resolve_horizontal(
            lifted_pos,
            wish_dir.x * LEDGE_NUDGE,
            wish_dir.z * LEDGE_NUDGE,
            world,
        );

        let progress = (candidate.x - start_pos.x) * wish_dir.x
            + (candidate.z - start_pos.z) * wish_dir.z;
        if progress <= 0.08 {
            continue;
        }

        let cand_aabb = player_aabb(candidate);
        if aabb_overlaps_solid(&cand_aabb, world) {
            continue;
        }

        // Confirm standable solid ledge voxel(s) at `vy` with 2 full empty blocks above (`vy+1`, `vy+2`).
        let min_x = (cand_aabb.min.x + COLLISION_EPS).floor() as i64;
        let max_x = (cand_aabb.max.x - COLLISION_EPS).floor() as i64;
        let min_z = (cand_aabb.min.z + COLLISION_EPS).floor() as i64;
        let max_z = (cand_aabb.max.z - COLLISION_EPS).floor() as i64;
        let mut found_ledge = false;
        let mut headroom_clear = true;
        for vz in min_z..=max_z {
            for vx in min_x..=max_x {
                if world.is_solid(vx, vy, vz) {
                    found_ledge = true;
                    if world.is_solid(vx, vy + 1, vz) || world.is_solid(vx, vy + 2, vz) {
                        headroom_clear = false;
                        break;
                    }
                }
            }
            if !headroom_clear {
                break;
            }
        }
        if found_ledge && headroom_clear {
            return Some(candidate);
        }
    }

    None
}

/// Returns `true` if a solid shoreline block immediately ahead along `probe_dir` has open dry air
/// above it, enabling an effortless water-exit hop onto creeks and lake banks.
fn has_shoreline_exit_clearance(
    start_pos: Vec3,
    probe_dir: Vec3,
    world: &impl VoxelQuery,
) -> bool {
    if probe_dir.length_squared() < 1e-6 {
        return false;
    }
    let probe_dist = PLAYER_HALF_WIDTH + 0.25;
    let px = (start_pos.x + probe_dir.x * probe_dist).floor() as i64;
    let pz = (start_pos.z + probe_dir.z * probe_dist).floor() as i64;

    let min_vy = start_pos.y.floor() as i64;
    let max_vy = (start_pos.y + 2.1).floor() as i64;
    for vy in min_vy..=max_vy {
        if world.is_solid(px, vy, pz)
            && !world.is_solid(px, vy + 1, pz)
            && !world.is_water(px, vy + 1, pz)
            && !world.is_solid(px, vy + 2, pz)
        {
            return true;
        }
    }
    false
}
