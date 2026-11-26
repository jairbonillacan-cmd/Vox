//! Contenedor ECS ligero sobre `hecs` para entidades, jugador, fauna y partículas.

use glam::{Quat, Vec3};
pub use hecs::{Entity, World};

#[derive(Debug, Clone, Copy, Default)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Velocity(pub Vec3);

#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerTag;
