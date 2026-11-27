//! Contenedor ECS ligero sobre `hecs` para entidades, jugador, fauna voxel articulada y partículas GPU.

pub mod mobs;
pub mod particles;

use glam::{Quat, Vec3};
pub use hecs::{Entity, World};
use serde::{Deserialize, Serialize};

pub use mobs::{
    MAX_ACTIVE_MOBS, MAX_RENDER_INSTANCES, MOB_DESPAWN_RADIUS, MobAi, MobAnim, MobIdentity,
    MobWorld,
};
pub use particles::{
    MAX_BURST_PARTICLES, MAX_TOTAL_PARTICLES, MAX_WEATHER_PARTICLES, ParticleSystem,
    WEATHER_BOX_HALF_XZ, WEATHER_BOX_HALF_Y,
};

#[derive(Debug, Clone, Copy, Default)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Velocity(pub Vec3);

#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerTag;

/// Catálogo congelado de fauna y entidades autónomas de Vox Engine v4.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MobKind {
    #[default]
    MeadowSheep = 0,
    ForestStag = 1,
    SkyBird = 2,
    Firefly = 3,
    ReefFish = 4,
    StoneGolem = 5,
    AbyssDrifter = 6,
}

impl MobKind {
    pub const COUNT: usize = 7;

    pub const ALL: [MobKind; 7] = [
        Self::MeadowSheep,
        Self::ForestStag,
        Self::SkyBird,
        Self::Firefly,
        Self::ReefFish,
        Self::StoneGolem,
        Self::AbyssDrifter,
    ];

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::MeadowSheep => "Meadow Sheep",
            Self::ForestStag => "Forest Stag",
            Self::SkyBird => "Sky Bird",
            Self::Firefly => "Firefly",
            Self::ReefFish => "Reef Fish",
            Self::StoneGolem => "Stone Golem",
            Self::AbyssDrifter => "Abyss Drifter",
        }
    }
}

/// Constantes de tipo para [`ParticleInstance::kind`].
pub mod particle_kind {
    pub const RAIN: u32 = 0;
    pub const SNOW: u32 = 1;
    pub const SAND: u32 = 2;
    pub const DEBRIS: u32 = 3;
    pub const FIREFLY: u32 = 4;
    pub const PORTAL_WISP: u32 = 5;
}

/// Instancia GPU de 48 bytes representando cualquier parte articulada de un mob voxel
/// (torso, cabeza, patas, astas, alas, runas emisivas) o ítem sostenido en mano.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MobBoxInstance {
    pub center: [f32; 3],
    pub yaw: f32,
    pub half_extents: [f32; 3],
    pub pitch: f32,
    pub color_rgb: [f32; 3],
    pub emissive: f32,
}

/// Instancia GPU de 48 bytes para el sistema unificado de partículas climáticas y ambientales.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ParticleInstance {
    pub pos: [f32; 3],
    pub size: f32,
    pub vel: [f32; 3],
    /// `0=rain`, `1=snow`, `2=sand`, `3=debris`, `4=firefly/spark`, `5=portal_wisp`.
    pub kind: u32,
    pub color_rgba: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_core::{BiomeId, DimensionId, WeatherKind, WeatherState};
    use vox_physics::{FnVoxelQuery, VoxelQuery};
    use vox_voxel::VoxelId;

    fn assert_mob_box_finite(inst: &MobBoxInstance) {
        assert!(inst.center.iter().all(|v| v.is_finite()), "non-finite center: {inst:?}");
        assert!(inst.half_extents.iter().all(|v| v.is_finite() && *v > 0.0), "bad extents: {inst:?}");
        assert!(inst.yaw.is_finite() && inst.pitch.is_finite(), "non-finite angle: {inst:?}");
        assert!(inst.color_rgb.iter().all(|v| v.is_finite()), "non-finite color: {inst:?}");
        assert!(inst.emissive.is_finite() && inst.emissive >= 0.0, "bad emissive: {inst:?}");
    }

    fn assert_particle_finite(inst: &ParticleInstance) {
        assert!(inst.pos.iter().all(|v| v.is_finite()), "non-finite pos: {inst:?}");
        assert!(inst.vel.iter().all(|v| v.is_finite()), "non-finite vel: {inst:?}");
        assert!(inst.size.is_finite() && inst.size > 0.0, "bad size: {inst:?}");
        assert!(inst.color_rgba.iter().all(|v| v.is_finite()), "non-finite color: {inst:?}");
    }

    #[test]
    fn gpu_instance_layouts_are_48_bytes_pod() {
        assert_eq!(std::mem::size_of::<MobBoxInstance>(), 48);
        assert_eq!(std::mem::size_of::<ParticleInstance>(), 48);

        let mob = MobBoxInstance {
            center: [1.0, 2.0, 3.0],
            yaw: 0.5,
            half_extents: [0.4, 0.5, 0.6],
            pitch: -0.1,
            color_rgb: [0.9, 0.85, 0.8],
            emissive: 0.0,
        };
        assert_eq!(bytemuck::bytes_of(&mob).len(), 48);

        let particle = ParticleInstance {
            pos: [0.0, 10.0, 0.0],
            size: 0.15,
            vel: [0.0, -9.0, 0.2],
            kind: particle_kind::RAIN,
            color_rgba: [0.7, 0.8, 1.0, 0.65],
        };
        assert_eq!(bytemuck::bytes_of(&particle).len(), 48);
    }

    #[test]
    fn mob_kind_catalog_is_complete() {
        assert_eq!(MobKind::ALL.len(), 7);
        assert_eq!(MobKind::COUNT, 7);
        for (i, kind) in MobKind::ALL.into_iter().enumerate() {
            assert_eq!(kind as usize, i);
            assert!(!kind.display_name().is_empty());
        }
    }

    #[test]
    fn all_seven_species_emit_rich_finite_articulated_boxes_and_animate() {
        let flat_grass = FnVoxelQuery(|_x, y, _z| {
            if y < 0 {
                VoxelId::STONE
            } else if y == 0 {
                VoxelId::GRASS
            } else {
                VoxelId::AIR
            }
        });

        let mut world = MobWorld::with_seed(1337);
        for (i, kind) in MobKind::ALL.into_iter().enumerate() {
            let y = match kind {
                MobKind::SkyBird => 24.0,
                MobKind::Firefly => 3.0,
                MobKind::AbyssDrifter => 6.0,
                _ => 1.0,
            };
            assert!(
                world
                    .spawn_mob(kind, Vec3::new(i as f32 * 6.0, y, 0.0), 0.35 * i as f32)
                    .is_some()
            );
        }
        assert_eq!(world.active_count(), 7);

        let mut frame_a = Vec::new();
        world.collect_render_instances(&mut frame_a);
        assert!(
            frame_a.len() >= 70,
            "all 7 articulated species should emit rich multi-part boxes, got {}",
            frame_a.len()
        );
        for inst in &frame_a {
            assert_mob_box_finite(inst);
        }
        // Emissive species (Firefly, StoneGolem runes, AbyssDrifter) must emit HDR glow > 1.0.
        assert!(
            frame_a.iter().any(|b| b.emissive > 2.0),
            "expected glowing HDR emissive parts"
        );

        // Advance simulation and verify articulated parts oscillate/move cleanly with zero NaN.
        for _ in 0..45 {
            world.update(
                1.0 / 30.0,
                Vec3::new(12.0, 2.0, 0.0),
                DimensionId::Overworld,
                BiomeId::BirchWhisperForest,
                &flat_grass,
            );
        }
        let mut frame_b = Vec::new();
        world.collect_render_instances(&mut frame_b);
        assert!(!frame_b.is_empty());
        for inst in &frame_b {
            assert_mob_box_finite(inst);
        }

        // Verify motion/animation changed box transforms between frames.
        let moved = frame_a
            .iter()
            .zip(frame_b.iter())
            .any(|(a, b)| (Vec3::from_array(a.center) - Vec3::from_array(b.center)).length() > 0.05 || (a.pitch - b.pitch).abs() > 0.02);
        assert!(moved, "articulated mobs should move and oscillate limbs/wings over time");
    }

    #[test]
    fn reef_fish_stays_strictly_inside_water_voxels() {
        // Bounded water lagoon: x in [-4..=4], z in [-4..=4], y in [1..=4], surrounded by stone.
        let lagoon = FnVoxelQuery(|x, y, z| {
            if y <= 0 {
                VoxelId::SAND
            } else if (-4..=4).contains(&x) && (-4..=4).contains(&z) && (1..=4).contains(&y) {
                VoxelId::WATER
            } else if y <= 4 {
                VoxelId::STONE
            } else {
                VoxelId::AIR
            }
        });

        let mut world = MobWorld::with_seed(99);
        for i in 0..6 {
            let pos = Vec3::new((i % 3) as f32 - 1.0 + 0.5, 2.5, (i / 3) as f32 + 0.5);
            world.spawn_mob(MobKind::ReefFish, pos, i as f32 * 0.9);
        }

        for _ in 0..240 {
            world.update(
                1.0 / 30.0,
                Vec3::new(0.5, 6.0, 0.5),
                DimensionId::Overworld,
                BiomeId::TurquoiseCoralAtoll,
                &lagoon,
            );
            for pos in world.positions_of_kind(MobKind::ReefFish) {
                let wx = pos.x.floor() as i64;
                let wy = pos.y.floor() as i64;
                let wz = pos.z.floor() as i64;
                assert!(
                    lagoon.get_voxel(wx, wy, wz).is_water(),
                    "ReefFish escaped water at {pos:?} (voxel=({wx},{wy},{wz}))"
                );
            }
        }
    }

    #[test]
    fn showcase_population_despawn_and_dimension_switch_cleanup() {
        let meadow_with_pond = FnVoxelQuery(|x, y, z| {
            if y < 0 {
                VoxelId::STONE
            } else if y == 0 {
                if (6..=16).contains(&x) && (6..=16).contains(&z) {
                    VoxelId::WATER
                } else {
                    VoxelId::GRASS
                }
            } else if y == 1 && (6..=16).contains(&x) && (6..=16).contains(&z) {
                VoxelId::WATER
            } else {
                VoxelId::AIR
            }
        });

        let mut world = MobWorld::with_seed(2026);
        let spawned_ow = world.populate_showcase_for_dimension(
            DimensionId::Overworld,
            Vec3::new(0.5, 1.0, 0.5),
            &meadow_with_pond,
        );
        assert!(spawned_ow >= 10, "Overworld showcase should spawn rich wildlife, got {spawned_ow}");
        assert!(world.count_by_kind(MobKind::MeadowSheep) >= 1);
        assert!(world.count_by_kind(MobKind::SkyBird) >= 1);
        assert!(world.count_by_kind(MobKind::ReefFish) >= 1);

        // Moving player > 110m away cleanly despawns distant mobs.
        world.update(
            0.05,
            Vec3::new(250.0, 1.0, 250.0),
            DimensionId::Overworld,
            BiomeId::BirchWhisperForest,
            &meadow_with_pond,
        );
        assert_eq!(world.active_count(), 0, "mobs > 110m away should despawn");

        // Dimension switch cleanup + Aetherium & Umbra showcases.
        let open_sky = FnVoxelQuery(|_x, y, _z| if y == 64 { VoxelId::AETHER_GRASS } else { VoxelId::AIR });
        let spawned_aether = world.populate_showcase_for_dimension(
            DimensionId::Aetherium,
            Vec3::new(0.5, 65.0, 0.5),
            &open_sky,
        );
        assert!(spawned_aether >= 6);
        assert!(world.count_by_kind(MobKind::SkyBird) >= 1);

        world.clear_for_dimension_switch();
        assert_eq!(world.active_count(), 0);

        let umbra_cavern = FnVoxelQuery(|_x, y, _z| if y == 0 { VoxelId::UMBRA_BASALT } else { VoxelId::AIR });
        let spawned_umbra = world.populate_showcase_for_dimension(
            DimensionId::Umbra,
            Vec3::new(0.5, 1.0, 0.5),
            &umbra_cavern,
        );
        assert!(spawned_umbra >= 6);
        assert!(world.count_by_kind(MobKind::AbyssDrifter) >= 1);
    }

    #[test]
    fn ground_mobs_step_up_one_block_ledge_and_avoid_lava_and_cliffs() {
        // Corridor along +X: floor at y=0 for x<=2, 1-block ledge at y=1 for x in [3..=5],
        // and lava hazard pit at x>=6.
        let terrain = FnVoxelQuery(|x: i64, y: i64, z: i64| {
            if z.abs() > 3 {
                return VoxelId::AIR; // steep cliff outside corridor
            }
            if x >= 6 {
                if y == 0 {
                    VoxelId::LAVA_MAGMA
                } else {
                    VoxelId::AIR
                }
            } else if (3..=5).contains(&x) {
                if y <= 1 { VoxelId::GRASS } else { VoxelId::AIR }
            } else if (-4..=2).contains(&x) {
                if y <= 0 { VoxelId::GRASS } else { VoxelId::AIR }
            } else {
                VoxelId::AIR
            }
        });

        let mut world = MobWorld::with_seed(7);
        // Spawn sheep facing directly toward the 1-block ledge (+X, yaw=0).
        world.spawn_mob(MobKind::MeadowSheep, Vec3::new(1.5, 1.0, 0.5), 0.0);

        let mut max_y = 1.0f32;
        for _ in 0..180 {
            world.update(
                1.0 / 30.0,
                Vec3::new(2.0, 2.0, 0.5),
                DimensionId::Overworld,
                BiomeId::LavenderHighlandMeadows,
                &terrain,
            );
            for pos in world.positions_of_kind(MobKind::MeadowSheep) {
                max_y = max_y.max(pos.y);
                assert!(
                    pos.x < 6.0,
                    "ground mob must avoid stepping into lava hazard: pos={pos:?}"
                );
                assert!(
                    pos.z.abs() <= 4.0,
                    "ground mob must avoid walking off steep cliffs: pos={pos:?}"
                );
            }
        }
        assert!(
            max_y >= 1.85,
            "ground mob should smoothly step up 1-block ledge onto y=2.0, max_y={max_y}"
        );
    }

    #[test]
    fn mob_box_transforms_align_with_locked_contract_rotation() {
        // Exact mirror of locked MobBoxInstance contract (#111):
        // pitch around local +Z, then yaw around +Y (`yaw=0` faces `+X`, `right=+Z`, `up=+Y`).
        fn rotate_contract(p: Vec3, pitch: f32, yaw: f32) -> Vec3 {
            let (sp, cp) = pitch.sin_cos();
            let x1 = p.x * cp - p.y * sp;
            let y1 = p.x * sp + p.y * cp;
            let z1 = p.z;
            let (sy, cy) = yaw.sin_cos();
            Vec3::new(x1 * cy - z1 * sy, y1, x1 * sy + z1 * cy)
        }

        // Spawn a SkyBird facing +X (yaw = 0) and verify its body local +X points along +X
        // and its wings extend symmetrically along ±Z (left/right) with matching vertical flap!
        let mut world = MobWorld::with_seed(123);
        world.spawn_mob(MobKind::SkyBird, Vec3::new(0.0, 20.0, 0.0), 0.0);
        let mut boxes = Vec::new();
        world.collect_render_instances(&mut boxes);
        assert_eq!(boxes.len(), 8);

        // Box 0 is the streamlined body: local +X tip must point along +X!
        let body = boxes[0];
        let body_fwd = rotate_contract(Vec3::X, body.pitch, body.yaw);
        assert!(
            body_fwd.x > 0.99 && body_fwd.z.abs() < 1e-4,
            "body forward should align with +X for yaw=0, got {body_fwd:?}"
        );
        // Body length (half_extents.x) must be greater than body width (half_extents.z).
        assert!(body.half_extents[0] > body.half_extents[2] * 2.0);

        // Box 4 (left inner wing) and Box 6 (right inner wing) extend along -Z and +Z!
        let left_wing = boxes[4];
        let right_wing = boxes[6];
        let left_tip_dir = rotate_contract(Vec3::X, left_wing.pitch, left_wing.yaw);
        let right_tip_dir = rotate_contract(Vec3::X, right_wing.pitch, right_wing.yaw);
        assert!(left_tip_dir.z < -0.5, "left wing must extend toward -Z, got {left_tip_dir:?}");
        assert!(right_tip_dir.z > 0.5, "right wing must extend toward +Z, got {right_tip_dir:?}");
        // Both wings flap symmetrically (equal vertical Y lift!).
        assert!(
            (left_tip_dir.y - right_tip_dir.y).abs() < 1e-4,
            "wings should flap symmetrically: left={left_tip_dir:?}, right={right_tip_dir:?}"
        );
    }

    #[test]
    fn particle_system_wraps_weather_scales_quality_and_handles_bursts_without_realloc() {
        let floor = FnVoxelQuery(|_x, y, _z| if y <= 0 { VoxelId::STONE } else { VoxelId::AIR });
        let mut ps = ParticleSystem::new();
        let initial_ptr = ps.instances().as_ptr();

        let storm = WeatherState {
            kind: WeatherKind::Thunderstorm,
            intensity: 1.0,
            wetness: 0.9,
            lightning_flash: 0.7,
            wind_strength: 1.6,
            fog_density: 0.6,
        };

        // Low quality scales particle count down cleanly vs High.
        ps.set_quality_scale(0.35);
        ps.update_weather(1.0 / 60.0, Vec3::new(10.0, 20.0, -5.0), storm, DimensionId::Overworld);
        let low_count = ps.active_count();

        ps.set_quality_scale(1.0);
        ps.update_weather(1.0 / 60.0, Vec3::new(10.0, 20.0, -5.0), storm, DimensionId::Overworld);
        let high_count = ps.active_count();
        assert!(
            high_count > low_count * 2,
            "quality_scale should smoothly scale weather density: low={low_count}, high={high_count}"
        );

        // Spawn block break debris, place puff, and portal burst, then tick over floor.
        ps.spawn_block_break_burst(Vec3::new(10.5, 1.8, -5.5), [0.5, 0.52, 0.55], 18);
        ps.spawn_block_place_puff(Vec3::new(11.5, 1.5, -5.5), [0.35, 0.65, 0.28]);
        ps.spawn_portal_burst(Vec3::new(12.5, 2.0, -5.5), DimensionId::Aetherium);
        assert!(ps.burst_count() >= 60);

        // Move camera far away and verify seamless wrapping inside 36×24×36m box + zero reallocation!
        let cam = Vec3::new(120.0, 45.0, -80.0);
        for _ in 0..20 {
            ps.update_with_world(1.0 / 30.0, cam, storm, DimensionId::Overworld, Some(&floor));
        }
        assert_eq!(
            ps.instances().as_ptr(),
            initial_ptr,
            "ParticleSystem output buffer must never reallocate per frame"
        );

        let mut rain_seen = 0usize;
        for inst in ps.instances() {
            assert_particle_finite(inst);
            if inst.kind == particle_kind::RAIN {
                rain_seen += 1;
                assert!((inst.pos[0] - cam.x).abs() <= WEATHER_BOX_HALF_XZ + 0.01);
                assert!((inst.pos[1] - cam.y).abs() <= WEATHER_BOX_HALF_Y + 0.01);
                assert!((inst.pos[2] - cam.z).abs() <= WEATHER_BOX_HALF_XZ + 0.01);
            }
        }
        assert!(rain_seen > 500, "expected dense wrapped rain inside camera box");

        // Verify Snow, Sandstorm, Aetherium & Umbra ambient particles are all finite & non-empty.
        for (kind, dim) in [
            (WeatherKind::Snow, DimensionId::Overworld),
            (WeatherKind::Sandstorm, DimensionId::Overworld),
            (WeatherKind::Clear, DimensionId::Aetherium),
            (WeatherKind::Overcast, DimensionId::Umbra),
        ] {
            let state = WeatherState {
                kind,
                intensity: 0.85,
                wind_strength: 1.1,
                ..Default::default()
            };
            ps.update_weather(0.05, cam, state, dim);
            assert!(ps.active_count() > 50, "expected active particles for {kind:?} in {dim:?}");
            for inst in ps.instances() {
                assert_particle_finite(inst);
            }
        }
    }

    #[test]
    fn particle_system_clear_prevents_cam_pos_drift_across_ten_dimension_switches() {
        let mut ps = ParticleSystem::new();
        let initial_ptr = ps.instances().as_ptr();
        let storm = WeatherState {
            kind: WeatherKind::Thunderstorm,
            intensity: 1.0,
            wetness: 0.8,
            lightning_flash: 0.2,
            wind_strength: 1.4,
            fog_density: 0.5,
        };

        // Simulate 10 dimension switches at large world coordinates, alternating low and high density
        // so previously inactive weather slots would have drifted by N * cam_pos without re-seeding.
        for i in 0..10 {
            let dim = DimensionId::ALL[i % DimensionId::COUNT];
            let cam = Vec3::new(
                50_000.0 + (i as f32) * 12_500.0,
                140.0 + (i as f32) * 15.0,
                -45_000.0 - (i as f32) * 9_000.0,
            );
            ps.clear();
            ps.set_quality_scale(if i % 2 == 0 { 0.25 } else { 1.25 });
            ps.update_weather(1.0 / 60.0, cam, storm, dim);
            assert_eq!(ps.instances().as_ptr(), initial_ptr);
            assert!(ps.active_count() > 200);
            for inst in ps.instances() {
                assert_particle_finite(inst);
                assert!(
                    (inst.pos[0] - cam.x).abs() <= WEATHER_BOX_HALF_XZ + 0.05,
                    "x drifted outside wrap box after switch #{i}: pos={:?}, cam={cam:?}",
                    inst.pos
                );
                assert!(
                    (inst.pos[1] - cam.y).abs() <= WEATHER_BOX_HALF_Y + 0.05,
                    "y drifted outside wrap box after switch #{i}: pos={:?}, cam={cam:?}",
                    inst.pos
                );
                assert!(
                    (inst.pos[2] - cam.z).abs() <= WEATHER_BOX_HALF_XZ + 0.05,
                    "z drifted outside wrap box after switch #{i}: pos={:?}, cam={cam:?}",
                    inst.pos
                );
            }
        }
    }

    #[test]
    fn fireflies_never_spawn_in_midair_sky_and_aetherium_golem_has_gold_trim() {
        // Terrain at y=0 while camera/anchor is high in the sky at y=95: zero sky fireflies!
        let low_floor = FnVoxelQuery(|_x, y, _z| if y <= 0 { VoxelId::GRASS } else { VoxelId::AIR });
        let mut world = MobWorld::with_seed(404);
        world.populate_showcase_for_dimension(
            DimensionId::Overworld,
            Vec3::new(0.5, 95.0, 0.5),
            &low_floor,
        );
        for _ in 0..40 {
            world.update(
                0.2,
                Vec3::new(0.5, 95.0, 0.5),
                DimensionId::Overworld,
                BiomeId::SunkenCypressSwamp,
                &low_floor,
            );
        }
        assert_eq!(
            world.count_by_kind(MobKind::Firefly),
            0,
            "Fireflies must never spawn in empty sky without ground within search span"
        );

        // Verify Aetherium StoneGolem emits bold sculpted parts including golden trim & dark marble joints.
        world.clear_for_dimension_switch();
        world.spawn_mob_in_dimension(
            MobKind::StoneGolem,
            Vec3::new(0.0, 64.0, 0.0),
            0.0,
            DimensionId::Aetherium,
        );
        let mut boxes = Vec::new();
        world.collect_render_instances(&mut boxes);
        assert_eq!(boxes.len(), 20, "StoneGolem should emit 20 sculpted parts including gold trim");
        assert!(
            boxes.iter().any(|b| b.color_rgb[0] > 0.90 && b.color_rgb[1] > 0.70 && b.color_rgb[2] < 0.30),
            "Aetherium StoneGolem should include radiant golden trim"
        );
        assert!(
            boxes.iter().any(|b| b.color_rgb[0] < 0.55 && b.color_rgb[2] > 0.50),
            "Aetherium StoneGolem should include darker slate-marble joints for contrast"
        );

        // StoneGolem chest rune emissive must stay calibrated (~0.50..0.64 -> ~1.6 HDR after 2.85x shader scale)
        // so cyan/gold runes never clip to pure white #FFFFFF!
        let emissive_parts: Vec<&MobBoxInstance> =
            boxes.iter().filter(|b| b.emissive > 0.01).collect();
        assert_eq!(emissive_parts.len(), 3, "StoneGolem should have chest rune + 2 glowing eyes");
        for part in emissive_parts {
            assert!(
                (0.40..=0.72).contains(&part.emissive),
                "StoneGolem emissive ({}) should target ~1.6 HDR after shader scale without blowing out",
                part.emissive
            );
        }
    }

    #[test]
    fn reef_fish_is_larger_with_articulated_dorsal_and_forked_tail_fins() {
        let mut world = MobWorld::with_seed(77);
        world.spawn_mob(MobKind::ReefFish, Vec3::new(0.5, 2.5, 0.5), 0.0);
        let mut boxes = Vec::new();
        world.collect_render_instances(&mut boxes);

        // Body + stripe + eyes + dorsal fin + 2 pectoral fins + 2 forked tail lobes = 8 parts.
        assert_eq!(
            boxes.len(),
            8,
            "ReefFish should emit 8 vivid articulated parts, got {}",
            boxes.len()
        );
        let body_len = boxes[0].half_extents[0] * 2.0;
        assert!(
            (0.42..=0.56).contains(&body_len),
            "ReefFish body length should be 0.42..=0.56m for underwater readability, got {body_len}"
        );
        for inst in &boxes {
            assert_mob_box_finite(inst);
        }
    }

    #[test]
    fn aetherium_ground_mobs_never_walk_off_floating_island_ledges() {
        // Small floating Aetherium island: x in [-4..=4], z in [-4..=4], solid only at y=63..=64,
        // surrounded on all sides by endless empty sky void!
        let floating_island = FnVoxelQuery(|x: i64, y: i64, z: i64| {
            if (-4..=4).contains(&x) && (-4..=4).contains(&z) {
                if y == 64 {
                    VoxelId::AETHER_GRASS
                } else if y == 63 {
                    VoxelId::AETHER_STONE
                } else {
                    VoxelId::AIR
                }
            } else {
                VoxelId::AIR
            }
        });

        let mut world = MobWorld::with_seed(31415);
        // Aim both a MeadowSheep and StoneGolem straight toward the +X island void dropoff!
        world.spawn_mob_in_dimension(
            MobKind::MeadowSheep,
            Vec3::new(2.5, 65.0, 0.5),
            0.0,
            DimensionId::Aetherium,
        );
        world.spawn_mob_in_dimension(
            MobKind::StoneGolem,
            Vec3::new(0.5, 65.0, 2.5),
            std::f32::consts::FRAC_PI_2,
            DimensionId::Aetherium,
        );

        for _ in 0..300 {
            world.update(
                1.0 / 30.0,
                Vec3::new(0.5, 66.0, 0.5),
                DimensionId::Aetherium,
                BiomeId::BirchWhisperForest,
                &floating_island,
            );
            for kind in [MobKind::MeadowSheep, MobKind::StoneGolem] {
                for pos in world.positions_of_kind(kind) {
                    assert!(
                        pos.x >= -4.0 && pos.x <= 5.0 && pos.z >= -4.0 && pos.z <= 5.0,
                        "{kind:?} walked off Aetherium floating island into void: pos={pos:?}"
                    );
                    assert!(
                        pos.y >= 64.5,
                        "{kind:?} fell off Aetherium island: pos={pos:?}"
                    );
                }
            }
        }
    }
}
