//! First-person game feel systems for Vox Engine v4:
//! - [`CameraFeel`]: smooth walk view-bobbing, damped landing dip spring, sprint/grapple FOV surge,
//!   and first-person held-block swing + sway offsets.
//! - [`BlockBreaker`]: progressive timed voxel mining with material-specific durations and crack progress.
//! - [`PortalTracker`]: dimension portal dwell detection with anti-ping-pong teleport cooldown.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use vox_core::{DimensionId, WorldPos};
use vox_voxel::VoxelId;

use crate::raycast::VoxelQuery;

/// Duration of a single first-person hand/tool swing cycle in seconds.
pub const HAND_SWING_SECS: f32 = 0.22;
/// Sprint FOV surge in degrees (`+5.5°`).
pub const SPRINT_FOV_OFFSET_DEG: f32 = 5.5;
/// Grappling hook FOV surge in degrees (`+9.0°`).
pub const GRAPPLE_FOV_OFFSET_DEG: f32 = 9.0;

/// Dwell duration inside a portal core before triggering a dimension transition (`0.65s`).
pub const PORTAL_DWELL_SECS: f32 = 0.65;
/// Post-teleport cooldown preventing accidental immediate return ping-pong (`4.0s`).
pub const PORTAL_COOLDOWN_SECS: f32 = 4.0;

/// First-person tactile camera & viewmodel feel state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraFeel {
    /// Camera-local `[horizontal, vertical]` view-bobbing displacement (meters).
    pub bob_offset: Vec2,
    /// Damped vertical spring dip on landing (negative meters, rebounds smoothly to `0.0`).
    pub landing_dip: f32,
    /// Smoothly interpolated dynamic FOV delta in degrees (`+5.5°` sprint, `+9.0°` grapple).
    pub fov_offset_deg: f32,
    /// Normalized swing progress in `0.0..=1.0` (`0.0` at rest; ramps to `1.0` over `0.22s`).
    pub swing_progress: f32,
    /// Held-block viewmodel sway `[x, y]` in camera-local space.
    pub viewmodel_bob: [f32; 2],
    #[serde(skip)]
    bob_phase: f32,
    #[serde(skip)]
    bob_amp: f32,
    #[serde(skip)]
    dip_velocity: f32,
    #[serde(skip)]
    swing_active: bool,
}

impl Default for CameraFeel {
    fn default() -> Self {
        Self::new()
    }
}

impl CameraFeel {
    pub const fn new() -> Self {
        Self {
            bob_offset: Vec2::ZERO,
            landing_dip: 0.0,
            fov_offset_deg: 0.0,
            swing_progress: 0.0,
            viewmodel_bob: [0.0, 0.0],
            bob_phase: 0.0,
            bob_amp: 0.0,
            dip_velocity: 0.0,
            swing_active: false,
        }
    }

    /// Triggers a crisp held-block / hand swing animation (block hit, mine, or place).
    pub fn trigger_swing(&mut self) {
        self.swing_active = true;
        self.swing_progress = 0.001;
    }

    /// Returns `true` while a hand swing animation is currently playing.
    #[inline]
    pub const fn is_swinging(&self) -> bool {
        self.swing_active
    }

    /// Resets transient motion offsets cleanly (e.g. after teleporting or switching dimensions).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Computes the world-space eye displacement (`flat_right * bob.x + Y * (bob.y + landing_dip)`).
    #[inline]
    pub fn eye_world_offset(&self, flat_right: Vec3) -> Vec3 {
        flat_right * self.bob_offset.x + Vec3::Y * (self.bob_offset.y + self.landing_dip)
    }

    /// Advances view-bob, landing dip spring, dynamic FOV offset, and hand swing.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        dt: f32,
        horizontal_speed: f32,
        grounded: bool,
        walk_mode: bool,
        sprinting: bool,
        grappling: bool,
        landed_speed: f32,
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.clamp(0.0001, 0.1);
        let speed = if horizontal_speed.is_finite() {
            horizontal_speed.max(0.0)
        } else {
            0.0
        };
        let impact = if landed_speed.is_finite() {
            landed_speed.max(0.0)
        } else {
            0.0
        };

        // 1. Walk view-bobbing (figure-8 gait when grounded in Walk mode).
        let target_amp = if walk_mode && grounded && !grappling && speed > 0.25 {
            (speed / 8.5).clamp(0.0, 1.15)
        } else {
            0.0
        };
        let amp_blend = (1.0 - (-10.0 * dt).exp()).clamp(0.0, 1.0);
        self.bob_amp += (target_amp - self.bob_amp) * amp_blend;

        if self.bob_amp > 1e-4 {
            let cadence = 5.0 + speed.min(14.0) * 0.72;
            self.bob_phase = (self.bob_phase + dt * cadence).rem_euclid(std::f32::consts::TAU);
            let s = self.bob_phase.sin();
            let c = self.bob_phase.cos();
            let double_s = (self.bob_phase * 2.0).sin();
            self.bob_offset = Vec2::new(
                c * 0.022 * self.bob_amp,
                (double_s.abs() * 0.036 - 0.018) * self.bob_amp,
            );
            self.viewmodel_bob = [
                c * 0.030 * self.bob_amp,
                s.abs() * -0.022 * self.bob_amp,
            ];
        } else {
            self.bob_amp = 0.0;
            self.bob_offset = Vec2::ZERO;
            self.viewmodel_bob = [0.0, 0.0];
        }

        // 2. Critically damped landing dip spring impulse.
        if walk_mode && impact > 2.2 {
            let impulse = ((impact - 2.2) * 0.11).min(2.1);
            self.dip_velocity -= impulse;
        }
        // Substep spring integration for unconditional stability across variable frame rates.
        let substeps = 2;
        let sub_dt = dt / substeps as f32;
        const SPRING_K: f32 = 150.0;
        const SPRING_DAMP: f32 = 24.5; // ~critically damped (2 * sqrt(150) ≈ 24.49)
        for _ in 0..substeps {
            let accel = -SPRING_K * self.landing_dip - SPRING_DAMP * self.dip_velocity;
            self.dip_velocity += accel * sub_dt;
            self.landing_dip = (self.landing_dip + self.dip_velocity * sub_dt).clamp(-0.24, 0.04);
        }
        if self.landing_dip.abs() < 1e-4 && self.dip_velocity.abs() < 1e-4 {
            self.landing_dip = 0.0;
            self.dip_velocity = 0.0;
        }
        // Carry subtle landing weight into the held-block viewmodel.
        self.viewmodel_bob[1] = (self.viewmodel_bob[1] + self.landing_dip * 0.35).clamp(-0.12, 0.04);

        // 3. Smooth dynamic FOV offset (+9.0° grapple, +5.5° sprint).
        let target_fov = if grappling {
            GRAPPLE_FOV_OFFSET_DEG
        } else if sprinting && speed > 1.0 {
            SPRINT_FOV_OFFSET_DEG
        } else {
            0.0
        };
        let fov_blend = (1.0 - (-9.5 * dt).exp()).clamp(0.0, 1.0);
        self.fov_offset_deg += (target_fov - self.fov_offset_deg) * fov_blend;
        if self.fov_offset_deg.abs() < 1e-3 && target_fov == 0.0 {
            self.fov_offset_deg = 0.0;
        }

        // 4. First-person swing progression.
        if self.swing_active {
            self.swing_progress += dt / HAND_SWING_SECS;
            if self.swing_progress >= 1.0 {
                self.swing_progress = 0.0;
                self.swing_active = false;
            }
        }
    }
}

/// Returns the crisp, tactile break duration (seconds) for any voxel material.
///
/// Tiers:
/// - `0.12s`: leaves, flora, glass, snow, clouds, glowing mushrooms, torches, ash
/// - `0.22s`: dirt, grass, sand, podzol, mud, logs, planks, crates, bookshelves
/// - `0.38s`: stone, bricks, marble, terracotta, sandstone, ice, crystal, metals, runes
/// - `0.65s`: obsidian, basalt, Umbra basalt, Umbra portal frames
pub const fn material_break_duration(voxel: VoxelId) -> f32 {
    if voxel.is_air() || voxel.is_water() || voxel.is_portal_core() {
        return 0.0;
    }
    if voxel.is_tree_leaves() || voxel.is_cross_flora() {
        return 0.12;
    }
    match voxel.0 {
        // Fragile / light materials: glass, snow, cloud, glowing mushrooms, ash, torches.
        7 | 37 | 38 | 58 | 70 | 84..=88 | 97 => 0.12,
        // Earth, soils, sands, turf, logs, planks, timber decor.
        2 | 3 | 4 | 9 | 10 | 28..=36 | 41..=47 | 59 | 64 | 71..=76 | 90 | 94 | 95 | 100 => 0.22,
        // Hard volcanic rock & deep obsidian.
        18 | 19 | 99 | 104 => 0.65,
        // Stone, masonry, sandstone, terracotta, ice, crystals, metals, runes, temple stone.
        _ => 0.38,
    }
}

/// Progressive timed voxel mining tracker driving crack overlays and break completion.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BlockBreaker {
    target: Option<(WorldPos, VoxelId)>,
    elapsed: f32,
    duration: f32,
}

impl BlockBreaker {
    pub const fn new() -> Self {
        Self {
            target: None,
            elapsed: 0.0,
            duration: 0.0,
        }
    }

    /// Cancels any active mining progress.
    pub fn reset(&mut self) {
        self.target = None;
        self.elapsed = 0.0;
        self.duration = 0.0;
    }

    /// Returns `(target_pos, normalized_progress_0_to_1)` while actively mining a block.
    pub fn active_progress(&self) -> Option<(WorldPos, f32)> {
        let (pos, _) = self.target?;
        if self.duration <= 0.0 {
            return None;
        }
        Some((pos, (self.elapsed / self.duration).clamp(0.0, 1.0)))
    }

    /// Advances mining state. Returns `Some((pos, voxel))` on the exact tick a block breaks.
    pub fn update(
        &mut self,
        dt: f32,
        holding_mine: bool,
        targeted_voxel: Option<(WorldPos, VoxelId)>,
        instant_break: bool,
    ) -> Option<(WorldPos, VoxelId)> {
        if !holding_mine {
            self.reset();
            return None;
        }
        let Some((pos, voxel)) = targeted_voxel else {
            self.reset();
            return None;
        };
        if voxel.is_air() {
            self.reset();
            return None;
        }

        if instant_break {
            self.reset();
            return Some((pos, voxel));
        }

        let duration = material_break_duration(voxel);
        if duration <= 0.0 {
            self.reset();
            return None;
        }

        if self.target != Some((pos, voxel)) {
            self.target = Some((pos, voxel));
            self.elapsed = 0.0;
            self.duration = duration;
        }

        if dt.is_finite() && dt > 0.0 {
            self.elapsed += dt.clamp(0.0, 0.25);
        }

        if self.elapsed >= self.duration {
            self.reset();
            return Some((pos, voxel));
        }

        None
    }
}

/// Detects overlap with `PORTAL_AETHER_CORE` / `PORTAL_UMBRA_CORE`, enforces dwell time (`0.65s`),
/// and maintains a post-teleport cooldown (`4.0s`) to prevent infinite portal ping-pong.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PortalTracker {
    pub dwell_secs: f32,
    pub cooldown_secs: f32,
    pub active_portal_dim: Option<DimensionId>,
}

impl PortalTracker {
    pub const fn new() -> Self {
        Self {
            dwell_secs: 0.0,
            cooldown_secs: 0.0,
            active_portal_dim: None,
        }
    }

    /// Returns normalized portal charge progress (`0.0..=1.0`) for UI/screen warp feedback.
    #[inline]
    pub fn dwell_progress(&self) -> f32 {
        (self.dwell_secs / PORTAL_DWELL_SECS).clamp(0.0, 1.0)
    }

    /// Arms the anti-ping-pong cooldown immediately (e.g. after manual dimension switching).
    pub fn trigger_cooldown(&mut self) {
        self.cooldown_secs = PORTAL_COOLDOWN_SECS;
        self.dwell_secs = 0.0;
        self.active_portal_dim = None;
    }

    /// Updates portal overlap and dwell timers.
    ///
    /// Returns `Some(target_dim)` when dwell reaches [`PORTAL_DWELL_SECS`], mapping a portal
    /// matching `current_dim` cleanly back to [`DimensionId::Overworld`].
    pub fn update(
        &mut self,
        dt: f32,
        player_feet: Vec3,
        current_dim: DimensionId,
        world: &impl VoxelQuery,
    ) -> Option<DimensionId> {
        if !dt.is_finite() || dt <= 0.0 {
            return None;
        }
        let dt = dt.clamp(0.0, 0.25);

        if self.cooldown_secs > 0.0 {
            self.cooldown_secs = (self.cooldown_secs - dt).max(0.0);
            self.dwell_secs = 0.0;
            self.active_portal_dim = None;
            return None;
        }

        let overlapped = sample_portal_overlap(player_feet, world);
        if let Some(portal_dim) = overlapped {
            let target_dim = if current_dim == portal_dim {
                DimensionId::Overworld
            } else {
                portal_dim
            };

            if self.active_portal_dim == Some(target_dim) {
                self.dwell_secs += dt;
            } else {
                self.active_portal_dim = Some(target_dim);
                self.dwell_secs = dt;
            }

            if self.dwell_secs >= PORTAL_DWELL_SECS {
                self.trigger_cooldown();
                return Some(target_dim);
            }
        } else {
            self.dwell_secs = (self.dwell_secs - dt * 2.5).max(0.0);
            if self.dwell_secs <= 0.0 {
                self.active_portal_dim = None;
            }
        }

        None
    }
}

/// Checks player feet, torso center, and eye level for overlap with a passable portal core.
fn sample_portal_overlap(player_feet: Vec3, world: &impl VoxelQuery) -> Option<DimensionId> {
    const HEIGHTS: [f32; 3] = [0.25, 0.90, 1.50];
    const OFFSETS_XZ: [(f32, f32); 5] = [
        (0.0, 0.0),
        (0.20, 0.0),
        (-0.20, 0.0),
        (0.0, 0.20),
        (0.0, -0.20),
    ];

    for h in HEIGHTS {
        let wy = (player_feet.y + h).floor() as i64;
        for (ox, oz) in OFFSETS_XZ {
            let wx = (player_feet.x + ox).floor() as i64;
            let wz = (player_feet.z + oz).floor() as i64;
            if let Some(dim) = world.get_voxel(wx, wy, wz).portal_target_dimension() {
                return Some(dim);
            }
        }
    }
    None
}
