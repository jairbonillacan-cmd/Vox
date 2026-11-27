//! Exact 3D DDA (Amanatides & Woo) voxel raycasting and `VoxelQuery` abstraction.

use std::collections::HashMap;
use std::hash::BuildHasher;

use glam::Vec3;
use vox_core::{ChunkPos, WorldPos};
use vox_voxel::{CHUNK_SIZE, Chunk64, VoxelId};

/// Read-only spatial query interface over a voxel world.
pub trait VoxelQuery {
    fn get_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelId;

    #[inline]
    fn get_voxel_pos(&self, pos: WorldPos) -> VoxelId {
        self.get_voxel(pos.x, pos.y, pos.z)
    }

    #[inline]
    fn is_solid(&self, wx: i64, wy: i64, wz: i64) -> bool {
        is_solid_voxel(self.get_voxel(wx, wy, wz))
    }

    #[inline]
    fn is_water(&self, wx: i64, wy: i64, wz: i64) -> bool {
        self.get_voxel(wx, wy, wz).is_water()
    }
}

/// Returns `true` for collidable / solid voxels (opaque blocks and solid translucent glass;
/// excludes air, water, cross-flora, and passable portal cores).
#[inline]
pub const fn is_solid_voxel(voxel: VoxelId) -> bool {
    !voxel.is_passable()
}

/// Returns `true` for any voxel that can be targeted and broken by the player's crosshair raycast
/// (solid blocks, glass, cross-flora such as tall grass/ferns/wildflowers/lilypads/corals, and
/// dimension portal cores — excludes air and water).
#[inline]
pub const fn is_targetable_voxel(voxel: VoxelId) -> bool {
    !voxel.is_air() && !voxel.is_water()
}

impl<T: VoxelQuery + ?Sized> VoxelQuery for &T {
    #[inline]
    fn get_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelId {
        (**self).get_voxel(wx, wy, wz)
    }
}

impl<S: BuildHasher> VoxelQuery for HashMap<ChunkPos, Chunk64, S> {
    #[inline]
    fn get_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelId {
        let cs = CHUNK_SIZE as i64;
        let chunk_pos = ChunkPos::new(
            wx.div_euclid(cs) as i32,
            wy.div_euclid(cs) as i32,
            wz.div_euclid(cs) as i32,
        );
        let Some(chunk) = self.get(&chunk_pos) else {
            return VoxelId::AIR;
        };
        let lx = wx.rem_euclid(cs) as usize;
        let ly = wy.rem_euclid(cs) as usize;
        let lz = wz.rem_euclid(cs) as usize;
        chunk.get(lx, ly, lz)
    }
}

/// Adapter allowing any closure `Fn(i64, i64, i64) -> VoxelId` to act as a `VoxelQuery`.
#[derive(Debug, Clone, Copy)]
pub struct FnVoxelQuery<F>(pub F);

impl<F> VoxelQuery for FnVoxelQuery<F>
where
    F: Fn(i64, i64, i64) -> VoxelId,
{
    #[inline]
    fn get_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelId {
        (self.0)(wx, wy, wz)
    }
}

/// Result of an exact 3D DDA voxel raycast.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoxelHit {
    /// World coordinates of the solid voxel that was hit.
    pub voxel_pos: WorldPos,
    /// Exact adjacent empty voxel along `face_normal` (ideal placement target).
    pub adjacent_pos: WorldPos,
    /// Outward unit face normal of the hit voxel face (`[±1, 0, 0]`, `[0, ±1, 0]`, or `[0, 0, ±1]`).
    pub face_normal: [i8; 3],
    /// Distance in world units (blocks) from the ray origin to the exact face intersection point.
    pub distance: f32,
    /// Material ID of the hit voxel.
    pub voxel_id: VoxelId,
}

impl VoxelHit {
    /// Computes the world-space intersection point on the hit face for a given ray.
    #[inline]
    pub fn hit_point(&self, origin: Vec3, dir: Vec3) -> Vec3 {
        let unit_dir = dir.normalize_or_zero();
        origin + unit_dir * self.distance
    }
}

/// Casts an exact Amanatides & Woo 3D DDA ray through the voxel grid, hitting the first solid
/// (non-air, non-water, non-passable) voxel within `max_dist` blocks.
pub fn raycast_voxels(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    world: &impl VoxelQuery,
) -> Option<VoxelHit> {
    raycast_voxels_with(origin, dir, max_dist, world, is_solid_voxel)
}

/// Casts an exact Amanatides & Woo 3D DDA ray through the voxel grid, hitting the first
/// targetable (non-air, non-water) voxel within `max_dist` blocks — including cross-flora
/// (`TALL_GRASS`, `FERN`, `WILDFLOWER_*`, `LILYPAD`, `CORAL_*`) and `PORTAL_*_CORE`.
pub fn raycast_targetable_voxels(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    world: &impl VoxelQuery,
) -> Option<VoxelHit> {
    raycast_voxels_with(origin, dir, max_dist, world, is_targetable_voxel)
}

/// Generalized 3D DDA raycast accepting a custom voxel hit predicate.
pub fn raycast_voxels_with<W, P>(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    world: &W,
    mut should_hit: P,
) -> Option<VoxelHit>
where
    W: VoxelQuery + ?Sized,
    P: FnMut(VoxelId) -> bool,
{
    if max_dist <= 0.0 || !max_dist.is_finite() || !origin.is_finite() || !dir.is_finite() {
        return None;
    }

    let len_sq = dir.length_squared();
    if len_sq < 1e-12 {
        return None;
    }
    let inv_len = 1.0 / (len_sq as f64).sqrt();
    let dx = (dir.x as f64) * inv_len;
    let dy = (dir.y as f64) * inv_len;
    let dz = (dir.z as f64) * inv_len;

    let ox = origin.x as f64;
    let oy = origin.y as f64;
    let oz = origin.z as f64;

    let mut vx = ox.floor() as i64;
    let mut vy = oy.floor() as i64;
    let mut vz = oz.floor() as i64;

    // Handle the degenerate case where the ray origin is already inside a matching voxel.
    let start_voxel = world.get_voxel(vx, vy, vz);
    if should_hit(start_voxel) {
        let face_normal = dominant_opposite_normal(dx, dy, dz);
        let voxel_pos = WorldPos::new(vx, vy, vz);
        let adjacent_pos = WorldPos::new(
            vx + i64::from(face_normal[0]),
            vy + i64::from(face_normal[1]),
            vz + i64::from(face_normal[2]),
        );
        return Some(VoxelHit {
            voxel_pos,
            adjacent_pos,
            face_normal,
            distance: 0.0,
            voxel_id: start_voxel,
        });
    }

    let (step_x, mut t_max_x, t_delta_x) = axis_dda(ox, dx, vx);
    let (step_y, mut t_max_y, t_delta_y) = axis_dda(oy, dy, vy);
    let (step_z, mut t_max_z, t_delta_z) = axis_dda(oz, dz, vz);

    let max_dist_f64 = max_dist as f64;
    let max_steps = ((max_dist.ceil() as usize).saturating_mul(3)).saturating_add(16);

    for _ in 0..max_steps {
        let (t_hit, face_normal) = if t_max_x <= t_max_y && t_max_x <= t_max_z {
            let t = t_max_x;
            if t > max_dist_f64 {
                return None;
            }
            vx += step_x;
            t_max_x += t_delta_x;
            (t, [-(step_x as i8), 0, 0])
        } else if t_max_y <= t_max_z {
            let t = t_max_y;
            if t > max_dist_f64 {
                return None;
            }
            vy += step_y;
            t_max_y += t_delta_y;
            (t, [0, -(step_y as i8), 0])
        } else {
            let t = t_max_z;
            if t > max_dist_f64 {
                return None;
            }
            vz += step_z;
            t_max_z += t_delta_z;
            (t, [0, 0, -(step_z as i8)])
        };

        let voxel_id = world.get_voxel(vx, vy, vz);
        if should_hit(voxel_id) {
            let voxel_pos = WorldPos::new(vx, vy, vz);
            let adjacent_pos = WorldPos::new(
                vx + i64::from(face_normal[0]),
                vy + i64::from(face_normal[1]),
                vz + i64::from(face_normal[2]),
            );
            return Some(VoxelHit {
                voxel_pos,
                adjacent_pos,
                face_normal,
                distance: t_hit.max(0.0) as f32,
                voxel_id,
            });
        }
    }

    None
}

#[inline]
fn axis_dda(origin: f64, dir: f64, voxel: i64) -> (i64, f64, f64) {
    if dir > 1e-10 {
        let next_boundary = (voxel + 1) as f64;
        (1, ((next_boundary - origin) / dir).max(0.0), 1.0 / dir)
    } else if dir < -1e-10 {
        let next_boundary = voxel as f64;
        (-1, ((next_boundary - origin) / dir).max(0.0), -1.0 / dir)
    } else {
        (0, f64::INFINITY, f64::INFINITY)
    }
}

#[inline]
fn dominant_opposite_normal(dx: f64, dy: f64, dz: f64) -> [i8; 3] {
    let ax = dx.abs();
    let ay = dy.abs();
    let az = dz.abs();
    if ax >= ay && ax >= az {
        [if dx >= 0.0 { -1 } else { 1 }, 0, 0]
    } else if ay >= az {
        [0, if dy >= 0.0 { -1 } else { 1 }, 0]
    } else {
        [0, 0, if dz >= 0.0 { -1 } else { 1 }]
    }
}
