//! Articulated 7-species voxel wildlife simulation (`MobWorld`) built on `hecs`.
//!
//! Manages up to [`MAX_ACTIVE_MOBS`] (`48`) biome- and dimension-aware mobs around the player
//! with terrain-aware steering (1-block step-up, cliff/water/lava avoidance, strict water
//! containment for [`MobKind::ReefFish`], soaring flight for [`MobKind::SkyBird`], hovering
//! bioluminescence for [`MobKind::AbyssDrifter`]) and outputs GPU-ready [`MobBoxInstance`] parts.
//!
//! ## Coordinate & Rotation Convention (`MobBoxInstance` ↔ `mobs.wgsl`, Contract #111)
//! Matches `vox_physics::PlayerController` (`yaw = 0` faces `+X`, `right = +Z`, `up = +Y`):
//! 1. Scale unit cube `[-1, +1]^3` by `half_extents = [half_fwd, half_up, half_right]`.
//! 2. Pitch around local `+Z`: `x1 = p.x * cp - p.y * sp`, `y1 = p.x * sp + p.y * cp`, `z1 = p.z`.
//! 3. Yaw around `+Y`: `wx = x1 * cy - z1 * sy`, `wy = y1`, `wz = x1 * sy + z1 * cy`.
//! 4. Translate by `center`.
//! - Flapping wings rotate `wing_yaw = body_yaw ± FRAC_PI_2` so local `+X` runs along the wingspan
//!   and `pitch = flap_angle` lifts both wingtips symmetrically in 3D without needing a roll angle.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use glam::{Quat, Vec3};
use hecs::{Entity, World};
use vox_core::{BiomeId, DimensionId};
use vox_physics::VoxelQuery;
use vox_voxel::VoxelId;

use crate::{MobBoxInstance, MobKind, Transform, Velocity};

/// Maximum concurrent active mobs around the player.
pub const MAX_ACTIVE_MOBS: usize = 48;
/// Distance beyond which mobs cleanly despawn around the player (meters).
pub const MOB_DESPAWN_RADIUS: f32 = 110.0;
/// Hard cap matching the GPU `MobBoxInstance` buffer capacity (`4096`).
pub const MAX_RENDER_INSTANCES: usize = 4096;

/// Core identity & visual variation component attached to every mob entity in `hecs::World`.
#[derive(Debug, Clone, Copy)]
pub struct MobIdentity {
    pub kind: MobKind,
    pub dimension: DimensionId,
    pub variant: u8,
    pub scale: f32,
}

/// Steering, wandering, habitat anchor, and behavior timers for a mob entity.
#[derive(Debug, Clone, Copy)]
pub struct MobAi {
    pub yaw: f32,
    pub target_yaw: f32,
    pub home: Vec3,
    pub wander_timer: f32,
    pub pause_timer: f32,
    pub graze_timer: f32,
    pub cruise_altitude: f32,
    pub orbit_radius: f32,
    pub orbit_dir: f32,
    pub orbit_angle: f32,
    pub speed: f32,
    pub climb_pitch: f32,
}

/// Continuous procedural animation channels for articulated voxel limbs, wings, and glow pulses.
#[derive(Debug, Clone, Copy)]
pub struct MobAnim {
    pub walk_phase: f32,
    pub walk_amp: f32,
    pub idle_phase: f32,
    pub head_dip: f32,
    pub wing_phase: f32,
    pub glide_blend: f32,
}

/// Complete ECS-backed mob simulation container for Vox Engine v4.
pub struct MobWorld {
    ecs: World,
    active_dimension: DimensionId,
    spawn_cooldown: f32,
    rng_state: u64,
    despawn_scratch: Vec<Entity>,
}

impl Default for MobWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl MobWorld {
    pub fn new() -> Self {
        Self::with_seed(0x564F_584D_4F42_5334)
    }

    pub fn with_seed(seed: u64) -> Self {
        let seed = if seed == 0 { 0xA076_1D64_78BD_642F } else { seed };
        Self {
            ecs: World::new(),
            active_dimension: DimensionId::Overworld,
            spawn_cooldown: 0.4,
            rng_state: seed,
            despawn_scratch: Vec::with_capacity(MAX_ACTIVE_MOBS),
        }
    }

    /// Read-only access to the underlying `hecs::World`.
    #[inline]
    pub fn ecs(&self) -> &World {
        &self.ecs
    }

    /// Total number of currently active mobs.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.ecs.len() as usize
    }

    /// Counts active mobs matching a specific [`MobKind`].
    pub fn count_by_kind(&self, kind: MobKind) -> usize {
        self.ecs
            .query::<&MobIdentity>()
            .iter()
            .filter(|(_, id)| id.kind == kind)
            .count()
    }

    /// Returns world positions of all active mobs matching `kind` (useful for tests & diagnostics).
    pub fn positions_of_kind(&self, kind: MobKind) -> Vec<Vec3> {
        self.ecs
            .query::<(&MobIdentity, &Transform)>()
            .iter()
            .filter_map(|(_, (id, tr))| (id.kind == kind).then_some(tr.position))
            .collect()
    }

    /// Despawns all mobs and resets spawn cadence cleanly when switching dimensions.
    pub fn clear_for_dimension_switch(&mut self) {
        self.ecs.clear();
        self.spawn_cooldown = 0.25;
        self.despawn_scratch.clear();
    }

    /// Spawns a single articulated mob of `kind` at `pos` facing `yaw`.
    ///
    /// Returns `None` if `MAX_ACTIVE_MOBS` is reached or coordinates are non-finite.
    pub fn spawn_mob(&mut self, kind: MobKind, pos: Vec3, yaw: f32) -> Option<Entity> {
        self.spawn_mob_in_dimension(kind, pos, yaw, self.active_dimension)
    }

    /// Spawns a single articulated mob with explicit dimension styling (e.g. Aetherium marble Golems).
    pub fn spawn_mob_in_dimension(
        &mut self,
        kind: MobKind,
        pos: Vec3,
        yaw: f32,
        dimension: DimensionId,
    ) -> Option<Entity> {
        if self.active_count() >= MAX_ACTIVE_MOBS || !pos.is_finite() || !yaw.is_finite() {
            return None;
        }
        let yaw = wrap_angle(yaw);
        let variant = (self.next_u64() % 3) as u8;
        let scale = 0.94 + self.next_f32() * 0.14;
        let idle_phase = self.next_f32() * TAU;
        let orbit_radius = 16.0 + self.next_f32() * 20.0;
        let orbit_dir = if (self.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let wander_timer = 1.5 + self.next_f32() * 4.5;

        let base_speed = match kind {
            MobKind::MeadowSheep => 1.55,
            MobKind::ForestStag => 2.85,
            MobKind::SkyBird => 8.8,
            MobKind::Firefly => 1.35,
            MobKind::ReefFish => 2.15,
            MobKind::StoneGolem => 1.25,
            MobKind::AbyssDrifter => 1.45,
        };

        let graze_timer = if kind == MobKind::MeadowSheep {
            1.2 + self.next_f32() * 3.0
        } else {
            0.0
        };

        let entity = self.ecs.spawn((
            MobIdentity {
                kind,
                dimension,
                variant,
                scale,
            },
            Transform {
                position: pos,
                rotation: Quat::from_rotation_y(-yaw),
            },
            Velocity(Vec3::ZERO),
            MobAi {
                yaw,
                target_yaw: yaw,
                home: pos,
                wander_timer,
                pause_timer: 0.0,
                graze_timer,
                cruise_altitude: pos.y,
                orbit_radius,
                orbit_dir,
                orbit_angle: yaw,
                speed: base_speed,
                climb_pitch: 0.0,
            },
            MobAnim {
                walk_phase: idle_phase,
                walk_amp: 0.0,
                idle_phase,
                head_dip: 0.0,
                wing_phase: idle_phase,
                glide_blend: 0.0,
            },
        ));
        Some(entity)
    }

    /// Populates vivid, well-placed wildlife around `anchor_pos` tailored for `dim`.
    ///
    /// Scans real terrain, water pockets, and sky clearance through `query_voxel` so zero mobs
    /// spawn embedded in rock, over lava, or outside water (for `ReefFish`).
    /// Returns the number of newly spawned showcase mobs.
    pub fn populate_showcase_for_dimension<W: VoxelQuery>(
        &mut self,
        dim: DimensionId,
        anchor_pos: Vec3,
        query_voxel: &W,
    ) -> usize {
        if !anchor_pos.is_finite() {
            return 0;
        }
        self.active_dimension = dim;
        let before = self.active_count();

        match dim {
            DimensionId::Overworld => {
                // Iconic grazing MeadowSheep flock in the sunlit foreground/midground.
                self.spawn_ground_ring(
                    MobKind::MeadowSheep,
                    dim,
                    anchor_pos,
                    7.0,
                    26.0,
                    5,
                    2,
                    query_voxel,
                );
                // Proud ForestStags patrolling clearings and forest edges.
                self.spawn_ground_ring(
                    MobKind::ForestStag,
                    dim,
                    anchor_pos,
                    12.0,
                    36.0,
                    3,
                    3,
                    query_voxel,
                );
                // Ancient mossy StoneGolem sentinel only on open stone/ruin terraces (never crowded woods).
                self.spawn_ruin_golem_ring(dim, anchor_pos, 16.0, 42.0, 1, query_voxel);
                // Soaring SkyBirds circling overhead.
                self.spawn_sky_flock(dim, anchor_pos, 4, 20.0, 42.0, query_voxel);
                // Luminous Fireflies hovering over meadow flora & creeks.
                self.spawn_firefly_cluster(dim, anchor_pos, 5, 6.0, 24.0, query_voxel);
                // Schooling ReefFish strictly inside nearby water/creeks/lagoons.
                self.spawn_fish_school(dim, anchor_pos, 5, 44.0, query_voxel);
                // Deep Overworld abyss (y < -48): majestic glowing AbyssDrifters.
                if anchor_pos.y < -48.0 {
                    self.spawn_drifter_pod(dim, anchor_pos, 4, 10.0, 34.0, query_voxel);
                }
            }
            DimensionId::Aetherium => {
                // Soaring Aether SkyBirds circling the sunlit islands.
                self.spawn_sky_flock(dim, anchor_pos, 6, 18.0, 46.0, query_voxel);
                // Marble & gold StoneGolem temple guardians.
                self.spawn_ground_ring(
                    MobKind::StoneGolem,
                    dim,
                    anchor_pos,
                    10.0,
                    34.0,
                    2,
                    3,
                    query_voxel,
                );
                // Peaceful MeadowSheep if grassy sanctuary plateaus are available.
                self.spawn_ground_ring(
                    MobKind::MeadowSheep,
                    dim,
                    anchor_pos,
                    8.0,
                    28.0,
                    3,
                    2,
                    query_voxel,
                );
                // Ethereal golden/cyan Fireflies dancing around Aether trees.
                self.spawn_firefly_cluster(dim, anchor_pos, 6, 6.0, 28.0, query_voxel);
            }
            DimensionId::Umbra => {
                // Majestic hovering bioluminescent AbyssDrifters across the volcanic cathedral.
                self.spawn_drifter_pod(dim, anchor_pos, 6, 10.0, 44.0, query_voxel);
                // Ancient StoneGolem sentinels guarding basalt ledges.
                self.spawn_ground_ring(
                    MobKind::StoneGolem,
                    dim,
                    anchor_pos,
                    12.0,
                    38.0,
                    2,
                    3,
                    query_voxel,
                );
                // Glowing ember/cyan Fireflies near crystal clusters.
                self.spawn_firefly_cluster(dim, anchor_pos, 5, 6.0, 26.0, query_voxel);
            }
        }

        self.active_count().saturating_sub(before)
    }

    /// Advances mob spawning, despawning, terrain-aware steering, and articulated animations.
    pub fn update<W: VoxelQuery>(
        &mut self,
        dt: f32,
        player_pos: Vec3,
        dim: DimensionId,
        biome: BiomeId,
        world: &W,
    ) {
        if !dt.is_finite() || dt <= 0.0 || !player_pos.is_finite() {
            return;
        }
        let dt = dt.clamp(0.0001, 0.1);
        self.active_dimension = dim;

        // 1. Despawn mobs beyond `MOB_DESPAWN_RADIUS` (110m) or with invalid positions.
        let despawn_sq = MOB_DESPAWN_RADIUS * MOB_DESPAWN_RADIUS;
        self.despawn_scratch.clear();
        for (entity, tr) in self.ecs.query::<&Transform>().iter() {
            if !tr.position.is_finite()
                || (tr.position - player_pos).length_squared() > despawn_sq
            {
                self.despawn_scratch.push(entity);
            }
        }
        for entity in self.despawn_scratch.drain(..) {
            let _ = self.ecs.despawn(entity);
        }

        // 2. Deterministic biome- & dimension-aware ambient spawning up to `MAX_ACTIVE_MOBS`.
        self.spawn_cooldown -= dt;
        if self.spawn_cooldown <= 0.0 && self.active_count() < MAX_ACTIVE_MOBS {
            self.spawn_cooldown = 0.55;
            self.try_ambient_spawn(player_pos, dim, biome, world);
        }

        // 3. Tick AI steering, terrain step-up/avoidance, and procedural animation per mob.
        let mut local_rng = self.rng_state;
        for (_, (id, tr, vel, ai, anim)) in self
            .ecs
            .query_mut::<(&MobIdentity, &mut Transform, &mut Velocity, &mut MobAi, &mut MobAnim)>()
        {
            anim.idle_phase = (anim.idle_phase + dt * 2.2).rem_euclid(TAU);

            match id.kind {
                MobKind::MeadowSheep | MobKind::ForestStag | MobKind::StoneGolem => {
                    step_ground_mob(
                        id.kind,
                        id.dimension,
                        tr,
                        vel,
                        ai,
                        anim,
                        dt,
                        world,
                        &mut local_rng,
                    );
                }
                MobKind::SkyBird => {
                    step_sky_bird(tr, vel, ai, anim, dt, player_pos, world, &mut local_rng);
                }
                MobKind::Firefly => {
                    step_firefly(tr, vel, ai, anim, dt, world, &mut local_rng);
                }
                MobKind::ReefFish => {
                    step_reef_fish(tr, vel, ai, anim, dt, world, &mut local_rng);
                }
                MobKind::AbyssDrifter => {
                    step_abyss_drifter(tr, vel, ai, anim, dt, world, &mut local_rng);
                }
            }

            if !tr.position.is_finite() {
                tr.position = ai.home;
                vel.0 = Vec3::ZERO;
            }
            tr.rotation = Quat::from_rotation_y(-ai.yaw);
        }
        self.rng_state = local_rng;
    }

    /// Clears `out` and emits all articulated [`MobBoxInstance`] voxel parts for active mobs.
    pub fn collect_render_instances(&self, out: &mut Vec<MobBoxInstance>) {
        out.clear();
        for (_, (id, tr, ai, anim)) in self
            .ecs
            .query::<(&MobIdentity, &Transform, &MobAi, &MobAnim)>()
            .iter()
        {
            if out.len() + 24 > MAX_RENDER_INSTANCES {
                break;
            }
            if !tr.position.is_finite() || !ai.yaw.is_finite() {
                continue;
            }
            match id.kind {
                MobKind::MeadowSheep => emit_meadow_sheep(out, id, tr.position, ai, anim),
                MobKind::ForestStag => emit_forest_stag(out, id, tr.position, ai, anim),
                MobKind::SkyBird => emit_sky_bird(out, id, tr.position, ai, anim),
                MobKind::Firefly => emit_firefly(out, id, tr.position, ai, anim),
                MobKind::ReefFish => emit_reef_fish(out, id, tr.position, ai, anim),
                MobKind::StoneGolem => emit_stone_golem(out, id, tr.position, ai, anim),
                MobKind::AbyssDrifter => emit_abyss_drifter(out, id, tr.position, ai, anim),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_ground_ring<W: VoxelQuery>(
        &mut self,
        kind: MobKind,
        dim: DimensionId,
        anchor: Vec3,
        min_r: f32,
        max_r: f32,
        desired: usize,
        headroom: i64,
        world: &W,
    ) {
        let mut spawned = 0usize;
        let attempts = desired * 12;
        for i in 0..attempts {
            if spawned >= desired || self.active_count() >= MAX_ACTIVE_MOBS {
                break;
            }
            let frac = (i as f32 + self.next_f32()) / attempts as f32;
            let angle = frac * TAU * 2.3 + self.next_f32() * 0.6;
            let radius = min_r + (max_r - min_r) * self.next_f32();
            let sx = (anchor.x + angle.cos() * radius).floor() as i64;
            let sz = (anchor.z + angle.sin() * radius).floor() as i64;
            let base_y = anchor.y.floor() as i64;

            if let Some(surface_y) = find_safe_ground_y(sx, sz, base_y, 20, headroom, world) {
                let pos = Vec3::new(sx as f32 + 0.5, surface_y as f32, sz as f32 + 0.5);
                if self.is_spaced_from_peers(pos, 2.8) {
                    let yaw = self.next_f32() * TAU - PI;
                    if self.spawn_mob_in_dimension(kind, pos, yaw, dim).is_some() {
                        spawned += 1;
                    }
                }
            }
        }
    }

    fn spawn_ruin_golem_ring<W: VoxelQuery>(
        &mut self,
        dim: DimensionId,
        anchor: Vec3,
        min_r: f32,
        max_r: f32,
        desired: usize,
        world: &W,
    ) {
        let mut spawned = 0usize;
        let attempts = desired * 24;
        for i in 0..attempts {
            if spawned >= desired || self.active_count() >= MAX_ACTIVE_MOBS {
                break;
            }
            let frac = (i as f32 + self.next_f32()) / attempts as f32;
            let angle = frac * TAU * 2.3 + self.next_f32() * 0.6;
            let radius = min_r + (max_r - min_r) * self.next_f32();
            let sx = (anchor.x + angle.cos() * radius).floor() as i64;
            let sz = (anchor.z + angle.sin() * radius).floor() as i64;
            let base_y = anchor.y.floor() as i64;

            if let Some(surface_y) = find_safe_ground_y(sx, sz, base_y, 20, 4, world) {
                let floor = world.get_voxel(sx, surface_y - 1, sz);
                if !is_golem_ruin_floor(floor) || has_nearby_tree_canopy(sx, surface_y, sz, world) {
                    continue;
                }
                let pos = Vec3::new(sx as f32 + 0.5, surface_y as f32, sz as f32 + 0.5);
                if self.is_spaced_from_peers(pos, 4.0) {
                    let yaw = self.next_f32() * TAU - PI;
                    if self
                        .spawn_mob_in_dimension(MobKind::StoneGolem, pos, yaw, dim)
                        .is_some()
                    {
                        spawned += 1;
                    }
                }
            }
        }
    }

    fn spawn_sky_flock<W: VoxelQuery>(
        &mut self,
        dim: DimensionId,
        anchor: Vec3,
        desired: usize,
        min_alt: f32,
        max_alt: f32,
        world: &W,
    ) {
        for i in 0..desired {
            if self.active_count() >= MAX_ACTIVE_MOBS {
                break;
            }
            let angle = (i as f32 / desired.max(1) as f32) * TAU + self.next_f32() * 0.4;
            let radius = 14.0 + self.next_f32() * 24.0;
            let alt = min_alt + self.next_f32() * (max_alt - min_alt);
            let pos = Vec3::new(
                anchor.x + angle.cos() * radius,
                anchor.y + alt,
                anchor.z + angle.sin() * radius,
            );
            if is_air_box_clear(pos, 1, world) {
                let yaw = wrap_angle(angle + FRAC_PI_2);
                self.spawn_mob_in_dimension(MobKind::SkyBird, pos, yaw, dim);
            }
        }
    }

    fn spawn_firefly_cluster<W: VoxelQuery>(
        &mut self,
        dim: DimensionId,
        anchor: Vec3,
        desired: usize,
        min_r: f32,
        max_r: f32,
        world: &W,
    ) {
        let mut spawned = 0;
        for _ in 0..(desired * 8) {
            if spawned >= desired || self.active_count() >= MAX_ACTIVE_MOBS {
                break;
            }
            let angle = self.next_f32() * TAU;
            let radius = min_r + self.next_f32() * (max_r - min_r);
            let sx = (anchor.x + angle.cos() * radius).floor() as i64;
            let sz = (anchor.z + angle.sin() * radius).floor() as i64;
            let base_y = anchor.y.floor() as i64;
            let Some(ground_y) = find_safe_ground_y(sx, sz, base_y, 16, 2, world) else {
                continue;
            };
            let y = ground_y as f32 + 1.2 + self.next_f32() * 2.4;
            let pos = Vec3::new(sx as f32 + 0.5, y, sz as f32 + 0.5);
            if !world.is_solid(pos.x.floor() as i64, pos.y.floor() as i64, pos.z.floor() as i64)
                && !world.is_water(pos.x.floor() as i64, pos.y.floor() as i64, pos.z.floor() as i64)
            {
                let yaw = self.next_f32() * TAU - PI;
                if self
                    .spawn_mob_in_dimension(MobKind::Firefly, pos, yaw, dim)
                    .is_some()
                {
                    spawned += 1;
                }
            }
        }
    }

    fn spawn_fish_school<W: VoxelQuery>(
        &mut self,
        dim: DimensionId,
        anchor: Vec3,
        desired: usize,
        search_radius: f32,
        world: &W,
    ) {
        let mut spawned = 0;
        let base_y = anchor.y.floor() as i64;
        for _ in 0..(desired * 18) {
            if spawned >= desired || self.active_count() >= MAX_ACTIVE_MOBS {
                break;
            }
            let angle = self.next_f32() * TAU;
            let radius = 4.0 + self.next_f32() * search_radius;
            let sx = (anchor.x + angle.cos() * radius).floor() as i64;
            let sz = (anchor.z + angle.sin() * radius).floor() as i64;
            if let Some(wy) = find_safe_water_y(sx, sz, base_y, 24, world) {
                let pos = Vec3::new(sx as f32 + 0.5, wy as f32 + 0.5, sz as f32 + 0.5);
                let yaw = self.next_f32() * TAU - PI;
                if self
                    .spawn_mob_in_dimension(MobKind::ReefFish, pos, yaw, dim)
                    .is_some()
                {
                    spawned += 1;
                }
            }
        }
    }

    fn spawn_drifter_pod<W: VoxelQuery>(
        &mut self,
        dim: DimensionId,
        anchor: Vec3,
        desired: usize,
        min_r: f32,
        max_r: f32,
        world: &W,
    ) {
        let mut spawned = 0;
        for _ in 0..(desired * 12) {
            if spawned >= desired || self.active_count() >= MAX_ACTIVE_MOBS {
                break;
            }
            let angle = self.next_f32() * TAU;
            let radius = min_r + self.next_f32() * (max_r - min_r);
            let wx = anchor.x + angle.cos() * radius;
            let wz = anchor.z + angle.sin() * radius;
            let wy = anchor.y + 3.0 + self.next_f32() * 12.0;
            let pos = Vec3::new(wx, wy, wz);
            if is_air_box_clear(pos + Vec3::Y * 1.2, 1, world) && self.is_spaced_from_peers(pos, 6.0)
            {
                let yaw = self.next_f32() * TAU - PI;
                if self
                    .spawn_mob_in_dimension(MobKind::AbyssDrifter, pos, yaw, dim)
                    .is_some()
                {
                    spawned += 1;
                }
            }
        }
    }

    fn try_ambient_spawn<W: VoxelQuery>(
        &mut self,
        player_pos: Vec3,
        dim: DimensionId,
        biome: BiomeId,
        world: &W,
    ) {
        let kind = self.pick_species_for_habitat(dim, biome, player_pos.y);

        // Soft per-species caps so the world feels balanced and varied.
        let kind_cap = match kind {
            MobKind::MeadowSheep => 12,
            MobKind::ForestStag => 8,
            MobKind::SkyBird => 10,
            MobKind::Firefly => 10,
            MobKind::ReefFish => 10,
            MobKind::StoneGolem => 3,
            MobKind::AbyssDrifter => 8,
        };
        if self.count_by_kind(kind) >= kind_cap {
            return;
        }

        match kind {
            MobKind::MeadowSheep => {
                self.spawn_ground_ring(kind, dim, player_pos, 18.0, 74.0, 1, 2, world);
            }
            MobKind::ForestStag => {
                self.spawn_ground_ring(kind, dim, player_pos, 22.0, 80.0, 1, 3, world);
            }
            MobKind::StoneGolem => {
                self.spawn_ground_ring(kind, dim, player_pos, 26.0, 82.0, 1, 3, world);
            }
            MobKind::SkyBird => {
                self.spawn_sky_flock(dim, player_pos, 1, 18.0, 52.0, world);
            }
            MobKind::Firefly => {
                self.spawn_firefly_cluster(dim, player_pos, 1, 12.0, 48.0, world);
            }
            MobKind::ReefFish => {
                self.spawn_fish_school(dim, player_pos, 1, 56.0, world);
            }
            MobKind::AbyssDrifter => {
                self.spawn_drifter_pod(dim, player_pos, 1, 16.0, 68.0, world);
            }
        }
    }

    fn pick_species_for_habitat(&mut self, dim: DimensionId, biome: BiomeId, y: f32) -> MobKind {
        let r = self.next_f32();
        match dim {
            DimensionId::Umbra => {
                if r < 0.56 {
                    MobKind::AbyssDrifter
                } else if r < 0.84 {
                    MobKind::Firefly
                } else {
                    MobKind::StoneGolem
                }
            }
            DimensionId::Aetherium => {
                if r < 0.42 {
                    MobKind::SkyBird
                } else if r < 0.72 {
                    MobKind::Firefly
                } else if r < 0.88 {
                    MobKind::StoneGolem
                } else {
                    MobKind::MeadowSheep
                }
            }
            DimensionId::Overworld => {
                if y < -48.0 || biome == BiomeId::BioluminescentAbyssGrotto {
                    if r < 0.65 {
                        return MobKind::AbyssDrifter;
                    }
                    return MobKind::Firefly;
                }
                match biome {
                    BiomeId::TurquoiseCoralAtoll | BiomeId::CoastalSeaArches => {
                        if r < 0.52 {
                            MobKind::ReefFish
                        } else if r < 0.82 {
                            MobKind::SkyBird
                        } else {
                            MobKind::MeadowSheep
                        }
                    }
                    BiomeId::SunkenCypressSwamp | BiomeId::BioluminescentMushroomForest => {
                        if r < 0.52 {
                            MobKind::Firefly
                        } else if r < 0.78 {
                            MobKind::ReefFish
                        } else {
                            MobKind::ForestStag
                        }
                    }
                    BiomeId::AncientAqueductValley
                    | BiomeId::ShatteredSkyPillars
                    | BiomeId::CrystalKarstHighlands
                    | BiomeId::ChalkWhiteCliffs
                    | BiomeId::AlpineSnowPeaks => {
                        if r < 0.30 {
                            MobKind::MeadowSheep
                        } else if r < 0.55 {
                            MobKind::SkyBird
                        } else if r < 0.78 {
                            MobKind::StoneGolem
                        } else {
                            MobKind::ForestStag
                        }
                    }
                    BiomeId::BirchWhisperForest
                    | BiomeId::GoldenAutumnWoodland
                    | BiomeId::AncientRedwoodCanopy
                    | BiomeId::MistyPineTaiga
                    | BiomeId::CherryBlossomSanctuary => {
                        if r < 0.34 {
                            MobKind::MeadowSheep
                        } else if r < 0.62 {
                            MobKind::ForestStag
                        } else if r < 0.78 {
                            MobKind::SkyBird
                        } else if r < 0.90 {
                            MobKind::Firefly
                        } else {
                            MobKind::ReefFish
                        }
                    }
                    _ => {
                        if r < 0.38 {
                            MobKind::MeadowSheep
                        } else if r < 0.60 {
                            MobKind::ForestStag
                        } else if r < 0.80 {
                            MobKind::SkyBird
                        } else if r < 0.92 {
                            MobKind::Firefly
                        } else {
                            MobKind::ReefFish
                        }
                    }
                }
            }
        }
    }

    fn is_spaced_from_peers(&self, pos: Vec3, min_dist: f32) -> bool {
        let min_sq = min_dist * min_dist;
        self.ecs
            .query::<&Transform>()
            .iter()
            .all(|(_, tr)| (tr.position - pos).length_squared() >= min_sq)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        xorshift64(&mut self.rng_state)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        rand_f32(&mut self.rng_state)
    }
}

// ============================================================================
// Terrain-aware steering & species behaviors
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn step_ground_mob<W: VoxelQuery>(
    kind: MobKind,
    dimension: DimensionId,
    tr: &mut Transform,
    vel: &mut Velocity,
    ai: &mut MobAi,
    anim: &mut MobAnim,
    dt: f32,
    world: &W,
    rng: &mut u64,
) {
    let headroom = match kind {
        MobKind::MeadowSheep => 2,
        _ => 3,
    };

    // Periodic grazing pause for MeadowSheep, brief serene halts for Stag & Golem.
    if ai.pause_timer > 0.0 {
        ai.pause_timer = (ai.pause_timer - dt).max(0.0);
        vel.0 = vel.0.lerp(Vec3::ZERO, (dt * 8.0).min(1.0));
        let target_dip = if kind == MobKind::MeadowSheep && ai.graze_timer > 0.0 {
            ai.graze_timer = (ai.graze_timer - dt).max(0.0);
            1.0
        } else {
            0.0
        };
        anim.head_dip += (target_dip - anim.head_dip) * (dt * 4.5).min(1.0);
        anim.walk_amp += (0.0 - anim.walk_amp) * (dt * 7.0).min(1.0);
        return;
    }

    anim.head_dip += (0.0 - anim.head_dip) * (dt * 5.0).min(1.0);

    // Choose a new gentle wander heading periodically.
    ai.wander_timer -= dt;
    if ai.wander_timer <= 0.0 {
        ai.wander_timer = 2.6 + rand_f32(rng) * 4.8;
        if rand_f32(rng) < 0.34 {
            ai.pause_timer = 1.6 + rand_f32(rng) * 3.0;
            if kind == MobKind::MeadowSheep {
                ai.graze_timer = ai.pause_timer * 0.92;
            }
            return;
        }
        // Gently pull back toward habitat anchor if wandered > 24m away.
        let to_home = ai.home - tr.position;
        let home_dist_xz = to_home.x.hypot(to_home.z);
        if home_dist_xz > 24.0 {
            ai.target_yaw = to_home.z.atan2(to_home.x) + (rand_f32(rng) - 0.5) * 0.8;
        } else {
            ai.target_yaw = wrap_angle(ai.yaw + (rand_f32(rng) - 0.5) * 2.2);
        }
    }

    // Smooth yaw interpolation.
    let turn_rate = match kind {
        MobKind::StoneGolem => 2.2,
        MobKind::ForestStag => 4.2,
        _ => 3.6,
    };
    ai.yaw = lerp_angle(ai.yaw, ai.target_yaw, (dt * turn_rate).min(1.0));

    let fwd = flat_forward(ai.yaw);
    let probe_dist = if kind == MobKind::StoneGolem { 0.95 } else { 0.70 };
    let probe = tr.position + fwd * probe_dist;
    let cur_floor_y = tr.position.y.floor() as i64;
    let px = probe.x.floor() as i64;
    let pz = probe.z.floor() as i64;

    // Evaluate terrain ahead: same level, 1-block step-up, or 1-block step-down.
    let mut target_step_y = evaluate_ground_step(px, pz, cur_floor_y, headroom, world);

    // Extra Aetherium floating-island void guard: check solid ground `y-1..=y-3` on both the
    // immediate next tile and ahead/shoulder ledges so ground mobs NEVER walk off islands!
    if dimension == DimensionId::Aetherium
        && let Some(step_y) = target_step_y
    {
        let move_step = fwd * (ai.speed * dt);
        let next_pos = tr.position + move_step;
        let next_x = next_pos.x.floor() as i64;
        let next_z = next_pos.z.floor() as i64;
        let far_probe = tr.position + fwd * (probe_dist + 0.85);
        let far_x = far_probe.x.floor() as i64;
        let far_z = far_probe.z.floor() as i64;
        let right = flat_right(ai.yaw);
        let left_shoulder = probe - right * 0.38;
        let right_shoulder = probe + right * 0.38;

        let safe_aether_ground = has_solid_ground_within(next_x, step_y, next_z, 3, world)
            && has_solid_ground_within(far_x, step_y, far_z, 3, world)
            && has_solid_ground_within(
                left_shoulder.x.floor() as i64,
                step_y,
                left_shoulder.z.floor() as i64,
                3,
                world,
            )
            && has_solid_ground_within(
                right_shoulder.x.floor() as i64,
                step_y,
                right_shoulder.z.floor() as i64,
                3,
                world,
            );
        if !safe_aether_ground {
            target_step_y = None;
        }
    }

    if let Some(step_y) = target_step_y {
        let move_step = fwd * (ai.speed * dt);
        tr.position.x += move_step.x;
        tr.position.z += move_step.z;

        // Smoothly lift onto 1-block ledges or settle down 1-block slopes.
        let target_y = step_y as f32;
        let dy = target_y - tr.position.y;
        let max_vert = if dy > 0.0 { 6.5 * dt } else { 9.5 * dt };
        if dy.abs() <= max_vert {
            tr.position.y = target_y;
        } else {
            tr.position.y += dy.signum() * max_vert;
        }

        vel.0 = Vec3::new(fwd.x * ai.speed, dy.clamp(-4.0, 4.0), fwd.z * ai.speed);
        let gait_freq = match kind {
            MobKind::StoneGolem => 2.8,
            MobKind::ForestStag => 5.6,
            _ => 4.8,
        };
        anim.walk_phase = (anim.walk_phase + dt * gait_freq).rem_euclid(TAU);
        anim.walk_amp += (1.0 - anim.walk_amp) * (dt * 7.5).min(1.0);
    } else {
        // Blocked by 2+ block wall, water, lava, or steep/void cliff: steer smoothly away!
        if dimension == DimensionId::Aetherium {
            let to_home = ai.home - tr.position;
            if to_home.x.hypot(to_home.z) > 1.0 {
                ai.target_yaw = wrap_angle(to_home.z.atan2(to_home.x) + (rand_f32(rng) - 0.5) * 0.7);
            } else {
                ai.target_yaw = wrap_angle(ai.yaw + PI * 0.85);
            }
        } else {
            let turn_sign = if (xorshift64(rng) & 1) == 0 { 1.0 } else { -1.0 };
            ai.target_yaw = wrap_angle(ai.yaw + turn_sign * (1.2 + rand_f32(rng) * 1.4));
        }
        ai.wander_timer = 1.4 + rand_f32(rng) * 2.0;
        vel.0 = Vec3::ZERO;
        anim.walk_amp += (0.0 - anim.walk_amp) * (dt * 9.0).min(1.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_sky_bird<W: VoxelQuery>(
    tr: &mut Transform,
    vel: &mut Velocity,
    ai: &mut MobAi,
    anim: &mut MobAnim,
    dt: f32,
    player_pos: Vec3,
    world: &W,
    rng: &mut u64,
) {
    // Advance graceful circular/soaring orbit 16..55m above terrain/home.
    let angular_speed = (ai.speed / ai.orbit_radius.max(10.0)) * ai.orbit_dir;
    ai.orbit_angle = wrap_angle(ai.orbit_angle + angular_speed * dt);

    let target_x = ai.home.x + ai.orbit_angle.cos() * ai.orbit_radius;
    let target_z = ai.home.z + ai.orbit_angle.sin() * ai.orbit_radius;
    let min_alt = player_pos.y + 16.0;
    let max_alt = player_pos.y + 55.0;
    let desired_y = (ai.cruise_altitude + (anim.idle_phase * 0.45).sin() * 3.5).clamp(min_alt, max_alt);

    let to_target = Vec3::new(target_x - tr.position.x, desired_y - tr.position.y, target_z - tr.position.z);
    let desired_yaw = to_target.z.atan2(to_target.x);
    ai.yaw = lerp_angle(ai.yaw, desired_yaw, (dt * 3.4).min(1.0));

    // Check clearance ahead & below so birds soar smoothly above peaks/islands.
    let fwd = flat_forward(ai.yaw);
    let ahead = tr.position + fwd * 3.0;
    let mut vert_vel = (desired_y - tr.position.y).clamp(-3.2, 3.2);
    if world.is_solid(
        ahead.x.floor() as i64,
        ahead.y.floor() as i64,
        ahead.z.floor() as i64,
    ) || world.is_solid(
        tr.position.x.floor() as i64,
        (tr.position.y - 3.0).floor() as i64,
        tr.position.z.floor() as i64,
    ) {
        vert_vel = 4.5;
        ai.cruise_altitude = (ai.cruise_altitude + 2.0).min(max_alt);
    }

    let velocity = Vec3::new(fwd.x * ai.speed, vert_vel, fwd.z * ai.speed);
    tr.position += velocity * dt;
    vel.0 = velocity;
    ai.climb_pitch = (vert_vel / ai.speed.max(1.0)).clamp(-0.35, 0.42);

    // Alternate brisk flapping bursts with peaceful outstretched glides.
    ai.wander_timer -= dt;
    if ai.wander_timer <= 0.0 {
        ai.wander_timer = 1.8 + rand_f32(rng) * 2.8;
        ai.pause_timer = if rand_f32(rng) < 0.45 { 1.4 + rand_f32(rng) * 1.8 } else { 0.0 };
    }
    let gliding = ai.pause_timer > 0.0 && vert_vel <= 0.8;
    if ai.pause_timer > 0.0 {
        ai.pause_timer = (ai.pause_timer - dt).max(0.0);
    }
    let target_glide = if gliding { 1.0 } else { 0.0 };
    anim.glide_blend += (target_glide - anim.glide_blend) * (dt * 4.0).min(1.0);
    let flap_rate = if gliding { 2.0 } else { 11.5 };
    anim.wing_phase = (anim.wing_phase + dt * flap_rate).rem_euclid(TAU);
}

fn step_firefly<W: VoxelQuery>(
    tr: &mut Transform,
    vel: &mut Velocity,
    ai: &mut MobAi,
    anim: &mut MobAnim,
    dt: f32,
    world: &W,
    rng: &mut u64,
) {
    ai.wander_timer -= dt;
    if ai.wander_timer <= 0.0 {
        ai.wander_timer = 1.0 + rand_f32(rng) * 2.4;
        let to_home = ai.home - tr.position;
        if to_home.length() > 10.0 {
            ai.target_yaw = to_home.z.atan2(to_home.x);
        } else {
            ai.target_yaw = wrap_angle(ai.yaw + (rand_f32(rng) - 0.5) * 2.8);
        }
    }

    ai.yaw = lerp_angle(ai.yaw, ai.target_yaw, (dt * 4.5).min(1.0));
    let fwd = flat_forward(ai.yaw);
    let bob_y = (anim.idle_phase * 1.9).sin() * 0.65;
    let candidate = tr.position + Vec3::new(fwd.x * ai.speed, bob_y, fwd.z * ai.speed) * dt;

    let cx = candidate.x.floor() as i64;
    let cy = candidate.y.floor() as i64;
    let cz = candidate.z.floor() as i64;
    if !world.is_solid(cx, cy, cz) && !world.is_water(cx, cy, cz) {
        vel.0 = (candidate - tr.position) / dt;
        tr.position = candidate;
    } else {
        ai.target_yaw = wrap_angle(ai.yaw + PI * 0.75);
        vel.0 = Vec3::Y * 0.4;
    }

    anim.wing_phase = (anim.wing_phase + dt * 28.0).rem_euclid(TAU);
}

fn step_reef_fish<W: VoxelQuery>(
    tr: &mut Transform,
    vel: &mut Velocity,
    ai: &mut MobAi,
    anim: &mut MobAnim,
    dt: f32,
    world: &W,
    rng: &mut u64,
) {
    // Ensure current cell is water; if terrain changed, seek immediate adjacent water cell.
    let cur_x = tr.position.x.floor() as i64;
    let cur_y = tr.position.y.floor() as i64;
    let cur_z = tr.position.z.floor() as i64;
    if !world.is_water(cur_x, cur_y, cur_z) {
        if let Some(safe) = find_nearest_water_cell(cur_x, cur_y, cur_z, world) {
            tr.position = safe;
        } else {
            vel.0 = Vec3::ZERO;
            return;
        }
    }

    ai.wander_timer -= dt;
    if ai.wander_timer <= 0.0 {
        ai.wander_timer = 0.9 + rand_f32(rng) * 2.2;
        ai.target_yaw = wrap_angle(ai.yaw + (rand_f32(rng) - 0.5) * 1.9);
    }

    ai.yaw = lerp_angle(ai.yaw, ai.target_yaw, (dt * 5.2).min(1.0));
    let fwd = flat_forward(ai.yaw);
    // Darting swim speed modulation.
    let dart = 0.75 + 0.50 * (anim.idle_phase * 2.1).sin().abs();
    let swim_speed = ai.speed * dart;
    let gentle_y = (anim.idle_phase * 1.3).cos() * 0.35;

    let candidate = tr.position + Vec3::new(fwd.x * swim_speed, gentle_y, fwd.z * swim_speed) * dt;
    let probe = tr.position + fwd * 0.55;

    let cand_in_water = is_strictly_inside_water(candidate, world);
    let probe_in_water = world.is_water(
        probe.x.floor() as i64,
        probe.y.floor() as i64,
        probe.z.floor() as i64,
    );

    if cand_in_water && probe_in_water {
        vel.0 = (candidate - tr.position) / dt;
        tr.position = candidate;
        ai.climb_pitch = (gentle_y / swim_speed.max(0.5)).clamp(-0.28, 0.28);
    } else {
        // Stay strictly submerged: try keeping same Y inside water, else steer smoothly around!
        let flat_cand = Vec3::new(candidate.x, tr.position.y, candidate.z);
        if is_strictly_inside_water(flat_cand, world) && probe_in_water {
            vel.0 = (flat_cand - tr.position) / dt;
            tr.position = flat_cand;
            ai.climb_pitch = 0.0;
        } else {
            // Try gentle turn left or right toward open water.
            let left_dir = flat_forward(ai.yaw + 1.1);
            let right_dir = flat_forward(ai.yaw - 1.1);
            let lp = tr.position + left_dir * 0.75;
            let rp = tr.position + right_dir * 0.75;
            if world.is_water(lp.x.floor() as i64, lp.y.floor() as i64, lp.z.floor() as i64) {
                ai.target_yaw = wrap_angle(ai.yaw + 1.25);
            } else if world.is_water(rp.x.floor() as i64, rp.y.floor() as i64, rp.z.floor() as i64)
            {
                ai.target_yaw = wrap_angle(ai.yaw - 1.25);
            } else {
                ai.target_yaw = wrap_angle(ai.yaw + PI);
            }
            ai.yaw = lerp_angle(ai.yaw, ai.target_yaw, (dt * 9.0).min(1.0));
            vel.0 = Vec3::ZERO;
        }
    }

    anim.walk_phase = (anim.walk_phase + dt * (7.5 + dart * 4.5)).rem_euclid(TAU);
}

fn step_abyss_drifter<W: VoxelQuery>(
    tr: &mut Transform,
    vel: &mut Velocity,
    ai: &mut MobAi,
    anim: &mut MobAnim,
    dt: f32,
    world: &W,
    rng: &mut u64,
) {
    ai.wander_timer -= dt;
    if ai.wander_timer <= 0.0 {
        ai.wander_timer = 3.0 + rand_f32(rng) * 4.5;
        let to_home = ai.home - tr.position;
        if to_home.length() > 28.0 {
            ai.target_yaw = to_home.z.atan2(to_home.x);
        } else {
            ai.target_yaw = wrap_angle(ai.yaw + (rand_f32(rng) - 0.5) * 1.6);
        }
    }

    ai.yaw = lerp_angle(ai.yaw, ai.target_yaw, (dt * 1.4).min(1.0));
    let fwd = flat_forward(ai.yaw);
    let hover_vy = (anim.idle_phase * 0.95).sin() * 0.55;
    let candidate = tr.position + Vec3::new(fwd.x * ai.speed, hover_vy, fwd.z * ai.speed) * dt;

    // Keep bell dome clear of cavern walls, floor, and ceiling.
    if is_air_box_clear(candidate + Vec3::Y * 1.5, 1, world) {
        vel.0 = (candidate - tr.position) / dt;
        tr.position = candidate;
    } else {
        ai.target_yaw = wrap_angle(ai.yaw + PI * 0.65);
        vel.0 = Vec3::ZERO;
    }

    anim.walk_phase = (anim.walk_phase + dt * 2.1).rem_euclid(TAU);
}

// ============================================================================
// Articulated voxel part emission (7 species)
// ============================================================================

#[inline]
fn flat_forward(yaw: f32) -> Vec3 {
    let (sy, cy) = yaw.sin_cos();
    Vec3::new(cy, 0.0, sy)
}

#[inline]
fn flat_right(yaw: f32) -> Vec3 {
    let (sy, cy) = yaw.sin_cos();
    Vec3::new(-sy, 0.0, cy)
}

/// Emits an articulated box pivoted around `joint_local = (fwd, up, right)` by `pitch` around local `+Z`.
#[allow(clippy::too_many_arguments)]
fn emit_pivoted_part(
    out: &mut Vec<MobBoxInstance>,
    root: Vec3,
    yaw: f32,
    scale: f32,
    joint_local: [f32; 3],
    offset_from_joint: [f32; 3],
    half_extents: [f32; 3],
    pitch: f32,
    color_rgb: [f32; 3],
    emissive: f32,
) {
    let fwd = flat_forward(yaw);
    let right = flat_right(yaw);
    let (sp, cp) = pitch.sin_cos();

    let rx = offset_from_joint[0] * cp - offset_from_joint[1] * sp;
    let ry = offset_from_joint[0] * sp + offset_from_joint[1] * cp;
    let rz = offset_from_joint[2];

    let lf = (joint_local[0] + rx) * scale;
    let lu = (joint_local[1] + ry) * scale;
    let lr = (joint_local[2] + rz) * scale;

    let center = root + fwd * lf + Vec3::Y * lu + right * lr;
    out.push(MobBoxInstance {
        center: center.to_array(),
        yaw,
        half_extents: [
            half_extents[0] * scale,
            half_extents[1] * scale,
            half_extents[2] * scale,
        ],
        pitch,
        color_rgb,
        emissive,
    });
}

/// Emits a non-pivoted local part relative to `root` & `yaw`.
#[allow(clippy::too_many_arguments)]
fn emit_part(
    out: &mut Vec<MobBoxInstance>,
    root: Vec3,
    yaw: f32,
    scale: f32,
    local_pos: [f32; 3],
    half_extents: [f32; 3],
    pitch: f32,
    color_rgb: [f32; 3],
    emissive: f32,
) {
    emit_pivoted_part(
        out,
        root,
        yaw,
        scale,
        local_pos,
        [0.0, 0.0, 0.0],
        half_extents,
        pitch,
        color_rgb,
        emissive,
    );
}

/// Emits a wing segment extending along `±right` (`side = +1.0` right wing, `-1.0` left wing),
/// flapping cleanly upward/downward by `flap_angle` radians.
#[allow(clippy::too_many_arguments)]
fn emit_wing_segment(
    out: &mut Vec<MobBoxInstance>,
    root: Vec3,
    body_yaw: f32,
    scale: f32,
    joint_local: [f32; 3],
    side: f32,
    span_len: f32,
    half_thick: f32,
    half_chord: f32,
    flap_angle: f32,
    color_rgb: [f32; 3],
    emissive: f32,
) -> [f32; 3] {
    let wing_yaw = wrap_angle(body_yaw + side * FRAC_PI_2);
    let (sf, cf) = flap_angle.sin_cos();
    let half_span = span_len * 0.5;
    let center_local = [
        joint_local[0],
        joint_local[1] + half_span * sf,
        joint_local[2] + side * half_span * cf,
    ];
    let fwd = flat_forward(body_yaw);
    let right = flat_right(body_yaw);
    let center = root
        + fwd * (center_local[0] * scale)
        + Vec3::Y * (center_local[1] * scale)
        + right * (center_local[2] * scale);

    out.push(MobBoxInstance {
        center: center.to_array(),
        yaw: wing_yaw,
        half_extents: [half_span * scale, half_thick * scale, half_chord * scale],
        pitch: flap_angle,
        color_rgb,
        emissive,
    });

    // Return outer tip joint in body-local coordinates for chained wingtips.
    [
        joint_local[0],
        joint_local[1] + span_len * sf,
        joint_local[2] + side * span_len * cf,
    ]
}

fn emit_meadow_sheep(
    out: &mut Vec<MobBoxInstance>,
    id: &MobIdentity,
    pos: Vec3,
    ai: &MobAi,
    anim: &MobAnim,
) {
    let yaw = ai.yaw;
    let s = id.scale;
    let wool: [f32; 3] = match id.variant {
        0 => [0.95, 0.92, 0.85],
        1 => [0.92, 0.89, 0.81],
        _ => [0.97, 0.95, 0.90],
    };
    let wool_highlight = [
        (wool[0] + 0.03).min(1.0),
        (wool[1] + 0.03).min(1.0),
        (wool[2] + 0.03).min(1.0),
    ];
    let face_brown = [0.42, 0.31, 0.24];
    let muzzle_tan = [0.56, 0.44, 0.35];
    let ear_dark = [0.34, 0.24, 0.19];
    let leg_brown = [0.46, 0.35, 0.27];
    let hoof_dark = [0.17, 0.13, 0.11];
    let eye_black = [0.07, 0.06, 0.06];

    // Gentle body bounce during stride.
    let stride_bob = (anim.walk_phase * 2.0).sin().abs() * 0.035 * anim.walk_amp;

    // Fluffy cream wool torso + upper fleece puff.
    emit_part(out, pos, yaw, s, [0.0, 0.72 + stride_bob, 0.0], [0.46, 0.30, 0.34], 0.0, wool, 0.0);
    emit_part(
        out,
        pos,
        yaw,
        s,
        [-0.02, 1.00 + stride_bob, 0.0],
        [0.37, 0.09, 0.27],
        0.0,
        wool_highlight,
        0.0,
    );

    // Stubby wagging tail.
    let tail_pitch = -0.32 + (anim.idle_phase * 2.6).sin() * 0.10;
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        [-0.44, 0.76 + stride_bob, 0.0],
        [-0.08, -0.02, 0.0],
        [0.10, 0.09, 0.10],
        tail_pitch,
        wool,
        0.0,
    );

    // Articulated grazing head (dips smoothly down with tiny nibble oscillation when grazing).
    let nibble = (anim.idle_phase * 4.5).sin() * 0.07 * anim.head_dip;
    let head_pitch = -0.72 * anim.head_dip + nibble + (anim.idle_phase * 0.9).sin() * 0.03;
    let neck_joint = [0.40, 0.84 + stride_bob, 0.0];

    // Wool head tuft/crown.
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        neck_joint,
        [0.14, 0.14, 0.0],
        [0.16, 0.14, 0.17],
        head_pitch,
        wool_highlight,
        0.0,
    );
    // Warm brown face + lighter snout.
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        neck_joint,
        [0.30, 0.04, 0.0],
        [0.17, 0.13, 0.14],
        head_pitch,
        face_brown,
        0.0,
    );
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        neck_joint,
        [0.44, 0.00, 0.0],
        [0.06, 0.08, 0.10],
        head_pitch,
        muzzle_tan,
        0.0,
    );
    // Eyes and drooping ears (left & right).
    for side in [-1.0f32, 1.0] {
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            neck_joint,
            [0.36, 0.09, side * 0.135],
            [0.032, 0.032, 0.018],
            head_pitch,
            eye_black,
            0.0,
        );
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            neck_joint,
            [0.18, 0.05, side * 0.20],
            [0.055, 0.09, 0.07],
            head_pitch - 0.18,
            ear_dark,
            0.0,
        );
    }

    // 4 articulated dark-hoofed legs in diagonal walking rhythm.
    let swing = anim.walk_phase.sin() * 0.46 * anim.walk_amp;
    let legs = [
        ([0.28, 0.44, 0.19], swing),
        ([0.28, 0.44, -0.19], -swing),
        ([-0.28, 0.44, 0.19], -swing),
        ([-0.28, 0.44, -0.19], swing),
    ];
    for (hip, leg_pitch) in legs {
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            hip,
            [0.0, -0.15, 0.0],
            [0.075, 0.15, 0.075],
            leg_pitch,
            leg_brown,
            0.0,
        );
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            hip,
            [0.0, -0.37, 0.0],
            [0.08, 0.07, 0.08],
            leg_pitch,
            hoof_dark,
            0.0,
        );
    }
}

fn emit_forest_stag(
    out: &mut Vec<MobBoxInstance>,
    id: &MobIdentity,
    pos: Vec3,
    ai: &MobAi,
    anim: &MobAnim,
) {
    let yaw = ai.yaw;
    let s = id.scale;
    let coat = match id.variant {
        0 => [0.62, 0.36, 0.20],
        1 => [0.56, 0.32, 0.18],
        _ => [0.67, 0.41, 0.23],
    };
    let chest_coat = [coat[0] * 0.86, coat[1] * 0.84, coat[2] * 0.86];
    let rump_white = [0.93, 0.90, 0.84];
    let antler_bone = [0.85, 0.79, 0.66];
    let hoof_dark = [0.15, 0.12, 0.10];
    let eye_black = [0.06, 0.05, 0.05];

    let bob = (anim.walk_phase * 2.0).sin().abs() * 0.05 * anim.walk_amp;

    // Slender russet torso, chest, white rump patch & tail.
    emit_part(out, pos, yaw, s, [0.0, 1.08 + bob, 0.0], [0.54, 0.25, 0.23], 0.0, coat, 0.0);
    emit_part(out, pos, yaw, s, [0.42, 1.11 + bob, 0.0], [0.20, 0.24, 0.21], 0.0, chest_coat, 0.0);
    emit_part(out, pos, yaw, s, [-0.52, 1.09 + bob, 0.0], [0.11, 0.18, 0.20], 0.0, rump_white, 0.0);
    emit_part(out, pos, yaw, s, [-0.62, 1.10 + bob, 0.0], [0.09, 0.11, 0.055], -0.45, coat, 0.0);

    // Proud upright neck, head, eyes, ears & branching voxel antlers.
    let head_nod = (anim.idle_phase * 0.85).sin() * 0.06;
    let neck_joint = [0.48, 1.24 + bob, 0.0];
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        neck_joint,
        [0.10, 0.28, 0.0],
        [0.13, 0.32, 0.12],
        head_nod - 0.18,
        chest_coat,
        0.0,
    );
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        neck_joint,
        [0.24, 0.56, 0.0],
        [0.18, 0.13, 0.12],
        head_nod,
        coat,
        0.0,
    );
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        neck_joint,
        [0.44, 0.51, 0.0],
        [0.13, 0.08, 0.08],
        head_nod,
        chest_coat,
        0.0,
    );

    for side in [-1.0f32, 1.0] {
        // Dark alert eye.
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            neck_joint,
            [0.31, 0.60, side * 0.115],
            [0.03, 0.03, 0.018],
            head_nod,
            eye_black,
            0.0,
        );
        // Pointed ear.
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            neck_joint,
            [0.12, 0.69, side * 0.15],
            [0.04, 0.11, 0.04],
            head_nod + 0.15,
            coat,
            0.0,
        );
        // Branching voxel antlers (3 sculpted segments per side!).
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            neck_joint,
            [0.20, 0.84, side * 0.14],
            [0.035, 0.22, 0.035],
            head_nod - 0.12,
            antler_bone,
            0.0,
        );
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            neck_joint,
            [0.14, 1.06, side * 0.28],
            [0.032, 0.17, 0.11],
            head_nod - 0.20,
            antler_bone,
            0.0,
        );
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            neck_joint,
            [0.34, 0.96, side * 0.21],
            [0.12, 0.035, 0.032],
            head_nod + 0.24,
            antler_bone,
            0.0,
        );
    }

    // 4 long articulated trotting legs.
    let swing = anim.walk_phase.sin() * 0.56 * anim.walk_amp;
    let legs = [
        ([0.40, 0.88, 0.16], swing),
        ([0.40, 0.88, -0.16], -swing),
        ([-0.40, 0.88, 0.16], -swing),
        ([-0.40, 0.88, -0.16], swing),
    ];
    for (hip, leg_pitch) in legs {
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            hip,
            [0.0, -0.37, 0.0],
            [0.06, 0.37, 0.06],
            leg_pitch,
            coat,
            0.0,
        );
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            hip,
            [0.0, -0.81, 0.0],
            [0.068, 0.07, 0.068],
            leg_pitch,
            hoof_dark,
            0.0,
        );
    }
}

fn emit_sky_bird(
    out: &mut Vec<MobBoxInstance>,
    id: &MobIdentity,
    pos: Vec3,
    ai: &MobAi,
    anim: &MobAnim,
) {
    let yaw = ai.yaw;
    let s = id.scale;
    let (body_col, wing_col, tip_col, emissive_tip) = if id.dimension == DimensionId::Aetherium {
        match id.variant {
            0 => ([0.95, 0.97, 1.0], [0.46, 0.84, 0.98], [0.96, 0.82, 0.34], 0.35),
            _ => ([0.92, 0.95, 0.98], [0.88, 0.93, 0.98], [0.38, 0.88, 0.98], 0.30),
        }
    } else {
        match id.variant {
            0 => ([0.34, 0.48, 0.66], [0.24, 0.36, 0.54], [0.92, 0.94, 0.96], 0.0),
            1 => ([0.52, 0.36, 0.24], [0.40, 0.26, 0.17], [0.88, 0.78, 0.60], 0.0),
            _ => ([0.88, 0.90, 0.92], [0.74, 0.79, 0.84], [0.24, 0.28, 0.34], 0.0),
        }
    };
    let beak_gold = [0.95, 0.72, 0.20];
    let climb = ai.climb_pitch;

    // Streamlined body, head, golden beak, fanned tail.
    emit_part(out, pos, yaw, s, [0.0, 0.0, 0.0], [0.34, 0.11, 0.12], climb, body_col, 0.0);
    emit_part(out, pos, yaw, s, [0.38, 0.05, 0.0], [0.12, 0.095, 0.095], climb * 0.5, body_col, 0.0);
    emit_part(out, pos, yaw, s, [0.54, 0.03, 0.0], [0.10, 0.035, 0.035], climb * 0.4, beak_gold, 0.0);
    emit_part(out, pos, yaw, s, [-0.46, 0.02, 0.0], [0.21, 0.025, 0.15], climb * 0.7, wing_col, 0.0);

    // Smoothly articulated flapping inner & outer wings (alternating beats & serene glides).
    let flap_amp = 1.0 - anim.glide_blend * 0.82;
    let inner_flap = anim.wing_phase.sin() * 0.46 * flap_amp + 0.08 * anim.glide_blend;
    let outer_flap = (anim.wing_phase - 0.55).sin() * 0.62 * flap_amp + 0.04 * anim.glide_blend;

    for side in [-1.0f32, 1.0] {
        let elbow = emit_wing_segment(
            out,
            pos,
            yaw,
            s,
            [0.04, 0.04, side * 0.11],
            side,
            0.52,
            0.032,
            0.16,
            inner_flap,
            wing_col,
            0.0,
        );
        emit_wing_segment(
            out,
            pos,
            yaw,
            s,
            elbow,
            side,
            0.48,
            0.024,
            0.12,
            outer_flap,
            tip_col,
            emissive_tip,
        );
    }
}

fn emit_firefly(
    out: &mut Vec<MobBoxInstance>,
    id: &MobIdentity,
    pos: Vec3,
    ai: &MobAi,
    anim: &MobAnim,
) {
    let yaw = ai.yaw;
    let s = id.scale;
    let flicker = 0.65 + 0.35 * (anim.idle_phase * 2.8).sin();
    let glow_rgb = match (id.dimension, id.variant) {
        (DimensionId::Aetherium, 0) | (DimensionId::Umbra, 1) => [0.36, 0.96, 1.0],
        (DimensionId::Umbra, 2) => [0.95, 0.42, 0.98],
        _ => [1.0, 0.88, 0.28],
    };
    let wing_col = [0.95, 0.96, 0.88];
    let thorax = [0.14, 0.14, 0.16];

    // Dark thorax + HDR emissive glowing lantern abdomen.
    emit_part(out, pos, yaw, s, [0.04, 0.0, 0.0], [0.045, 0.035, 0.035], 0.0, thorax, 0.0);
    emit_part(
        out,
        pos,
        yaw,
        s,
        [-0.05, -0.01, 0.0],
        [0.068, 0.055, 0.055],
        0.0,
        glow_rgb,
        2.4 + 2.0 * flicker,
    );

    // Delicate flickering wings.
    let wing_flap = anim.wing_phase.sin() * 0.72 + 0.22;
    for side in [-1.0f32, 1.0] {
        emit_wing_segment(
            out,
            pos,
            yaw,
            s,
            [0.02, 0.03, side * 0.03],
            side,
            0.15,
            0.010,
            0.035,
            wing_flap,
            wing_col,
            0.45,
        );
    }
}

fn emit_reef_fish(
    out: &mut Vec<MobBoxInstance>,
    id: &MobIdentity,
    pos: Vec3,
    ai: &MobAi,
    anim: &MobAnim,
) {
    let yaw = ai.yaw;
    let s = id.scale;
    // Vivid coral-gold & turquoise reef palettes so schooling fish pop crisply underwater.
    let (body_col, stripe_col, fin_col) = match id.variant {
        0 => ([0.10, 0.86, 0.94], [0.98, 0.94, 0.78], [1.0, 0.74, 0.14]), // Electric turquoise & gold tang
        1 => ([0.99, 0.44, 0.16], [0.99, 0.98, 0.94], [1.0, 0.78, 0.20]), // Vivid coral-gold clownfish
        _ => ([0.98, 0.78, 0.14], [0.10, 0.62, 0.88], [0.16, 0.90, 0.94]), // Sunlit reef gold & turquoise
    };
    let pitch = ai.climb_pitch;

    // Larger readable streamlined body (~0.47-0.54m body length), bold contrast band & alert dark eyes.
    emit_part(out, pos, yaw, s, [0.0, 0.0, 0.0], [0.25, 0.15, 0.085], pitch, body_col, 0.0);
    emit_part(out, pos, yaw, s, [0.02, 0.0, 0.0], [0.085, 0.158, 0.092], pitch, stripe_col, 0.0);
    emit_part(
        out,
        pos,
        yaw,
        s,
        [0.16, 0.035, 0.0],
        [0.034, 0.036, 0.092],
        pitch,
        [0.05, 0.05, 0.06],
        0.0,
    );

    // Articulated sweeping dorsal fin (undulates gently with swimming phase).
    let dorsal_wave = (anim.walk_phase * 0.8).sin() * 0.08;
    emit_pivoted_part(
        out,
        pos,
        yaw,
        s,
        [0.04, 0.14, 0.0],
        [-0.08, 0.06, 0.0],
        [0.16, 0.082, 0.022],
        pitch - 0.18 + dorsal_wave,
        fin_col,
        0.0,
    );

    // Pair of fluttering pectoral side fins for unmistakable underwater fish silhouette.
    let pec_flutter = (anim.walk_phase * 1.4).cos() * 0.22;
    for side in [-1.0f32, 1.0] {
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            [0.06, -0.04, side * 0.088],
            [-0.04, -0.02, side * 0.04],
            [0.075, 0.032, 0.042],
            pitch - 0.15 + pec_flutter * side,
            fin_col,
            0.0,
        );
    }

    // Articulated forked / fanned swishing tail fin (upper & lower lobes).
    let tail_swish = anim.walk_phase.sin() * 0.48;
    let tail_yaw = wrap_angle(yaw + tail_swish);
    let tail_pivot = pos + flat_forward(yaw) * (-0.24 * s);
    let tail_fwd = flat_forward(tail_yaw);
    for lobe_sign in [-1.0f32, 1.0] {
        let lobe_center = tail_pivot + tail_fwd * (-0.12 * s) + Vec3::Y * (lobe_sign * 0.068 * s);
        out.push(MobBoxInstance {
            center: lobe_center.to_array(),
            yaw: tail_yaw,
            half_extents: [0.125 * s, 0.068 * s, 0.022 * s],
            pitch: pitch + lobe_sign * 0.34,
            color_rgb: fin_col,
            emissive: 0.0,
        });
    }
}

fn emit_stone_golem(
    out: &mut Vec<MobBoxInstance>,
    id: &MobIdentity,
    pos: Vec3,
    ai: &MobAi,
    anim: &MobAnim,
) {
    let yaw = ai.yaw;
    let s = id.scale;
    let (stone_main, stone_dark, trim_col, rune_col) = match id.dimension {
        DimensionId::Aetherium => (
            [0.88, 0.89, 0.92], // Crisp sunlit temple marble
            [0.46, 0.50, 0.58], // Deeper sculpted slate-marble joints for bold 3D contrast
            [0.94, 0.74, 0.22], // Heroic radiant temple gold trim
            [0.28, 0.94, 1.0],  // Luminous cyan runes
        ),
        DimensionId::Umbra => (
            [0.26, 0.24, 0.34], // Carved volcanic basalt
            [0.14, 0.12, 0.20],
            [0.60, 0.26, 0.84], // Royal amethyst inlay
            [0.35, 0.96, 0.92], // Bioluminescent cyan runes
        ),
        DimensionId::Overworld => (
            [0.50, 0.52, 0.48], // Ancient weathered temple stone
            [0.31, 0.33, 0.32], // Deep carved shadow joints
            [0.25, 0.50, 0.23], // Overgrown moss crest & trim
            [1.0, 0.78, 0.26],  // Warm golden runes
        ),
    };

    // Calibrated so `emissive * 2.85` in `mobs.wgsl` lands around ~1.4-1.8 HDR (mean ~1.6),
    // preserving rich golden/cyan rune hue without clipping to pure white #FFFFFF.
    let pulse = 0.50 + 0.14 * (anim.idle_phase * 1.4).sin().abs();
    let stomp_bob = (anim.walk_phase * 2.0).sin().abs() * 0.06 * anim.walk_amp;
    let leg_swing = anim.walk_phase.sin() * 0.34 * anim.walk_amp;
    let arm_swing = -anim.walk_phase.sin() * 0.44 * anim.walk_amp;

    // Rhythmic stomping pillar legs.
    for (side, swing) in [(1.0f32, leg_swing), (-1.0, -leg_swing)] {
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            [0.0, 1.06 + stomp_bob * 0.3, side * 0.30],
            [0.0, -0.53, 0.0],
            [0.24, 0.53, 0.23],
            swing,
            stone_dark,
            0.0,
        );
    }

    // Waist with bold golden/moss/amethyst girdle, broad carved chest, shoulder crest & pauldrons.
    emit_part(out, pos, yaw, s, [0.0, 1.14 + stomp_bob, 0.0], [0.32, 0.20, 0.44], 0.0, stone_dark, 0.0);
    emit_part(out, pos, yaw, s, [0.0, 1.28 + stomp_bob, 0.0], [0.36, 0.075, 0.48], 0.0, trim_col, 0.0);
    emit_part(out, pos, yaw, s, [0.0, 1.78 + stomp_bob, 0.0], [0.42, 0.50, 0.62], 0.0, stone_main, 0.0);
    emit_part(out, pos, yaw, s, [-0.04, 2.30 + stomp_bob, 0.0], [0.36, 0.08, 0.54], 0.0, trim_col, 0.0);
    for side in [-1.0f32, 1.0] {
        emit_part(
            out,
            pos,
            yaw,
            s,
            [0.0, 2.16 + stomp_bob, side * 0.76],
            [0.34, 0.22, 0.24],
            0.0,
            stone_main,
            0.0,
        );
        // Sculpted golden/trim pauldron cap for unmistakable heroic silhouette.
        emit_part(
            out,
            pos,
            yaw,
            s,
            [0.0, 2.39 + stomp_bob, side * 0.76],
            [0.36, 0.075, 0.26],
            0.0,
            trim_col,
            0.0,
        );
    }

    // Glowing HDR rune chest core!
    emit_part(
        out,
        pos,
        yaw,
        s,
        [0.40, 1.80 + stomp_bob, 0.0],
        [0.09, 0.22, 0.22],
        0.0,
        rune_col,
        pulse,
    );

    // Carved stone head + glowing HDR eyes.
    let head_yaw = wrap_angle(yaw + (anim.idle_phase * 0.6).sin() * 0.10);
    emit_part(out, pos, head_yaw, s, [0.06, 2.56 + stomp_bob, 0.0], [0.28, 0.29, 0.28], 0.0, stone_main, 0.0);
    for side in [-1.0f32, 1.0] {
        emit_part(
            out,
            pos,
            head_yaw,
            s,
            [0.33, 2.60 + stomp_bob, side * 0.11],
            [0.05, 0.055, 0.06],
            0.0,
            rune_col,
            pulse * 0.95,
        );
    }

    // Heavy swinging articulated arms (dark marble upper arm + trim bracer cuff + massive stone fist).
    for (side, swing) in [(1.0f32, arm_swing), (-1.0, -arm_swing)] {
        let shoulder = [0.0, 2.04 + stomp_bob, side * 0.80];
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            shoulder,
            [0.0, -0.44, 0.0],
            [0.21, 0.44, 0.21],
            swing,
            stone_dark,
            0.0,
        );
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            shoulder,
            [0.04, -0.78, 0.0],
            [0.26, 0.09, 0.25],
            swing * 1.08,
            trim_col,
            0.0,
        );
        emit_pivoted_part(
            out,
            pos,
            yaw,
            s,
            shoulder,
            [0.05, -1.10, 0.0],
            [0.25, 0.30, 0.24],
            swing * 1.15,
            stone_main,
            0.0,
        );
    }
}

fn emit_abyss_drifter(
    out: &mut Vec<MobBoxInstance>,
    id: &MobIdentity,
    pos: Vec3,
    ai: &MobAi,
    anim: &MobAnim,
) {
    let yaw = ai.yaw;
    let s = id.scale;
    let bell_deep = [0.32, 0.16, 0.56];
    let bell_mid = [0.46, 0.22, 0.74];
    let rim_violet = [0.78, 0.36, 0.98];
    let nucleus_cyan = match id.variant {
        0 => [0.34, 0.95, 1.0],
        1 => [0.88, 0.42, 1.0],
        _ => [0.38, 1.0, 0.84],
    };

    let pulse = (anim.walk_phase).sin();
    let rad_scale = 1.0 + 0.08 * pulse;
    let bob = (anim.idle_phase * 0.9).sin() * 0.16;

    // Upper bell crown, wide dome, glowing violet scalloped rim & radiant inner nucleus.
    emit_part(
        out,
        pos,
        yaw,
        s,
        [0.0, 2.22 + bob, 0.0],
        [0.56 * rad_scale, 0.22, 0.56 * rad_scale],
        0.0,
        bell_deep,
        0.35,
    );
    emit_part(
        out,
        pos,
        yaw,
        s,
        [0.0, 1.84 + bob, 0.0],
        [0.82 * rad_scale, 0.28, 0.82 * rad_scale],
        0.0,
        bell_mid,
        0.65,
    );
    emit_part(
        out,
        pos,
        yaw,
        s,
        [0.0, 1.56 + bob, 0.0],
        [0.88 * rad_scale, 0.09, 0.88 * rad_scale],
        0.0,
        rim_violet,
        1.55 + 0.35 * pulse.abs(),
    );
    emit_part(
        out,
        pos,
        yaw,
        s,
        [0.0, 1.48 + bob, 0.0],
        [0.35, 0.30, 0.35],
        0.0,
        nucleus_cyan,
        3.2 + 1.1 * (anim.idle_phase * 1.4).sin().abs(),
    );

    // 4 gracefully undulating two-segment articulated tentacles radiating around the bell.
    let fwd = flat_forward(yaw);
    let right = flat_right(yaw);
    for i in 0..4 {
        let local_angle = (i as f32) * FRAC_PI_2 + FRAC_PI_4;
        let tentacle_yaw = wrap_angle(yaw + local_angle);
        let (sa, ca) = local_angle.sin_cos();
        let anchor_local = Vec3::new(ca * 0.52 * rad_scale, 1.42 + bob, sa * 0.52 * rad_scale);
        let anchor_world = pos
            + fwd * (anchor_local.x * s)
            + Vec3::Y * (anchor_local.y * s)
            + right * (anchor_local.z * s);

        let wave_upper = (anim.walk_phase + (i as f32) * 1.45).sin() * 0.34;
        let wave_lower = (anim.walk_phase + (i as f32) * 1.45 - 0.95).sin() * 0.46;

        // Upper segment (0.68m long, hanging downward from anchor).
        let seg1_len = 0.68;
        emit_pivoted_part(
            out,
            anchor_world,
            tentacle_yaw,
            s,
            [0.0, 0.0, 0.0],
            [0.0, -seg1_len * 0.5, 0.0],
            [0.085, seg1_len * 0.5, 0.085],
            wave_upper,
            rim_violet,
            1.15,
        );

        // Compute exact lower joint world position at bottom tip of upper segment.
        let (su, cu) = wave_upper.sin_cos();
        let t_fwd = flat_forward(tentacle_yaw);
        let tip_joint = anchor_world
            + t_fwd * (seg1_len * su * s)
            + Vec3::Y * (-seg1_len * cu * s);

        let seg2_len = 0.68;
        emit_pivoted_part(
            out,
            tip_joint,
            tentacle_yaw,
            s,
            [0.0, 0.0, 0.0],
            [0.0, -seg2_len * 0.5, 0.0],
            [0.062, seg2_len * 0.5, 0.062],
            wave_lower,
            nucleus_cyan,
            2.15,
        );
    }
}

// ============================================================================
// Terrain & spatial safety queries
// ============================================================================

#[inline]
fn is_hazard_voxel(voxel: VoxelId) -> bool {
    voxel.is_water() || voxel == VoxelId::LAVA_MAGMA
}

/// Returns `true` for masonry, temple stone, and rocky highland terraces favored by Overworld `StoneGolem`s.
#[inline]
fn is_golem_ruin_floor(voxel: VoxelId) -> bool {
    matches!(
        voxel,
        VoxelId::STONE
            | VoxelId::SLATE
            | VoxelId::RUIN_BRICK
            | VoxelId::MOSS_STONE
            | VoxelId::GRANITE
            | VoxelId::LIMESTONE
            | VoxelId::CHALK
            | VoxelId::DARK_RUIN_BRICK
            | VoxelId::ANCIENT_PILLAR
            | VoxelId::COBBLESTONE
            | VoxelId::STONE_BRICKS
            | VoxelId::CHISELED_STONE
            | VoxelId::CRACKED_BRICKS
            | VoxelId::MARBLE
            | VoxelId::AETHER_STONE
            | VoxelId::GOLD_TEMPLE_BRICK
            | VoxelId::UMBRA_BASALT
    )
}

/// Returns `true` if tree leaves/trunks crowd the immediate airspace above `(wx, surface_y, wz)`.
fn has_nearby_tree_canopy<W: VoxelQuery>(wx: i64, surface_y: i64, wz: i64, world: &W) -> bool {
    for dy in 1..=5 {
        for dz in -1..=1 {
            for dx in -1..=1 {
                let v = world.get_voxel(wx + dx, surface_y + dy, wz + dz);
                if v.is_tree_leaves() {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` if any solid, non-hazard voxel exists in `(wx, feet_y - max_drop ..= feet_y - 1, wz)`.
/// Used to keep ground mobs on Aetherium floating islands from stepping off ledges into the void.
fn has_solid_ground_within<W: VoxelQuery>(
    wx: i64,
    feet_y: i64,
    wz: i64,
    max_drop: i64,
    world: &W,
) -> bool {
    for depth in 1..=max_drop {
        let v = world.get_voxel(wx, feet_y - depth, wz);
        if !v.is_passable() && !is_hazard_voxel(v) {
            return true;
        }
    }
    false
}

/// Evaluates whether a ground mob can walk to column `(px, pz)` from `cur_floor_y`.
/// Supports flat ground, smooth 1-block step-up, and 1-block step-down while avoiding cliffs, water, and lava.
fn evaluate_ground_step<W: VoxelQuery>(
    px: i64,
    pz: i64,
    cur_floor_y: i64,
    headroom: i64,
    world: &W,
) -> Option<i64> {
    // Check same elevation, +1 ledge step-up, then -1 gentle step-down.
    for dy in [0i64, 1, -1] {
        let feet_y = cur_floor_y + dy;
        let floor_voxel = world.get_voxel(px, feet_y - 1, pz);
        if floor_voxel.is_passable() || is_hazard_voxel(floor_voxel) {
            continue;
        }
        let mut clear = true;
        for h in 0..headroom {
            let v = world.get_voxel(px, feet_y + h, pz);
            if !v.is_passable() || is_hazard_voxel(v) {
                clear = false;
                break;
            }
        }
        if clear {
            return Some(feet_y);
        }
    }
    None
}

/// Scans vertically near `base_y` for a safe non-hazard solid floor with `headroom` clear passable blocks above.
fn find_safe_ground_y<W: VoxelQuery>(
    wx: i64,
    wz: i64,
    base_y: i64,
    search_span: i64,
    headroom: i64,
    world: &W,
) -> Option<i64> {
    for offset in 0..=search_span {
        let candidates = if offset == 0 {
            [base_y, base_y]
        } else {
            [base_y + offset, base_y - offset]
        };
        let count = if offset == 0 { 1 } else { 2 };
        for &feet_y in &candidates[..count] {
            let floor = world.get_voxel(wx, feet_y - 1, wz);
            if floor.is_passable() || is_hazard_voxel(floor) {
                continue;
            }
            let mut clear = true;
            for h in 0..headroom {
                let v = world.get_voxel(wx, feet_y + h, wz);
                if !v.is_passable() || is_hazard_voxel(v) {
                    clear = false;
                    break;
                }
            }
            if clear {
                return Some(feet_y);
            }
        }
    }
    None
}

/// Scans vertically near `base_y` for a submerged water voxel suitable for `ReefFish`.
fn find_safe_water_y<W: VoxelQuery>(
    wx: i64,
    wz: i64,
    base_y: i64,
    search_span: i64,
    world: &W,
) -> Option<i64> {
    for offset in 0..=search_span {
        let candidates = if offset == 0 {
            [base_y, base_y]
        } else {
            [base_y - offset, base_y + offset]
        };
        let count = if offset == 0 { 1 } else { 2 };
        for &wy in &candidates[..count] {
            if world.is_water(wx, wy, wz) {
                // Prefer 1 block below surface when deep enough.
                if world.is_water(wx, wy - 1, wz) && !world.is_water(wx, wy + 1, wz) {
                    return Some(wy - 1);
                }
                return Some(wy);
            }
        }
    }
    None
}

fn is_strictly_inside_water<W: VoxelQuery>(pos: Vec3, world: &W) -> bool {
    let wx = pos.x.floor() as i64;
    let wy = pos.y.floor() as i64;
    let wz = pos.z.floor() as i64;
    if !world.is_water(wx, wy, wz) {
        return false;
    }
    // Keep fish slightly beneath the water surface if the cell above is air.
    let frac_y = pos.y - (wy as f32);
    !(frac_y > 0.78 && !world.is_water(wx, wy + 1, wz))
}

fn find_nearest_water_cell<W: VoxelQuery>(
    wx: i64,
    wy: i64,
    wz: i64,
    world: &W,
) -> Option<Vec3> {
    for dy in [-1i64, 0, 1] {
        for dz in [-1i64, 0, 1] {
            for dx in [-1i64, 0, 1] {
                if world.is_water(wx + dx, wy + dy, wz + dz) {
                    return Some(Vec3::new(
                        (wx + dx) as f32 + 0.5,
                        (wy + dy) as f32 + 0.45,
                        (wz + dz) as f32 + 0.5,
                    ));
                }
            }
        }
    }
    None
}

fn is_air_box_clear<W: VoxelQuery>(center: Vec3, radius: i64, world: &W) -> bool {
    let cx = center.x.floor() as i64;
    let cy = center.y.floor() as i64;
    let cz = center.z.floor() as i64;
    for dy in -radius..=radius {
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let v = world.get_voxel(cx + dx, cy + dy, cz + dz);
                if !v.is_passable() || is_hazard_voxel(v) {
                    return false;
                }
            }
        }
    }
    true
}

// ============================================================================
// Math & deterministic PRNG helpers
// ============================================================================

#[inline]
fn wrap_angle(angle: f32) -> f32 {
    let a = (angle + PI).rem_euclid(TAU) - PI;
    if a.is_finite() { a } else { 0.0 }
}

#[inline]
fn lerp_angle(current: f32, target: f32, t: f32) -> f32 {
    let delta = wrap_angle(target - current);
    wrap_angle(current + delta * t.clamp(0.0, 1.0))
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rand_f32(state: &mut u64) -> f32 {
    ((xorshift64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}
