//! Físicas nativas para mundos voxel: colisiones swept AABB, raycasts rápidos
//! y mecánicas de movilidad avanzada (gancho de agarre / momentum).

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vox_core::WorldPos;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }
}

/// Estado del gancho de agarre (grappling hook) para desplazamiento fluido.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct GrappleState {
    pub active: bool,
    pub anchor: Vec3,
    pub rope_length: f32,
}

/// Resultado de un raycast DDA contra la grilla voxel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelHit {
    pub voxel_pos: WorldPos,
    pub face_normal: [i8; 3],
}
