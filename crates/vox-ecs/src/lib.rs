//! Contenedor ECS ligero sobre `hecs` para entidades, jugador, fauna voxel articulada y partículas GPU.

use glam::{Quat, Vec3};
pub use hecs::{Entity, World};
use serde::{Deserialize, Serialize};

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
}
