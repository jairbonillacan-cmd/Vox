use std::path::{Path, PathBuf};

use glam::{IVec3, Vec3};
use serde::{Deserialize, Serialize};

/// Coordenada global de voxel en 64 bits para soportar mundos gigantescos
/// sin pérdida de precisión flotante.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct WorldPos {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl WorldPos {
    pub const ZERO: Self = Self { x: 0, y: 0, z: 0 };

    #[inline]
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn as_vec3(self) -> Vec3 {
        Vec3::new(self.x as f32, self.y as f32, self.z as f32)
    }
}

/// Coordenada de chunk (cada chunk cubre 64×64×64 voxels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ChunkPos(pub IVec3);

impl ChunkPos {
    pub const ZERO: Self = Self(IVec3::ZERO);

    #[inline]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self(IVec3::new(x, y, z))
    }

    #[inline]
    pub fn from_world_pos(pos: WorldPos, chunk_size: i64) -> Self {
        Self::new(
            pos.x.div_euclid(chunk_size) as i32,
            pos.y.div_euclid(chunk_size) as i32,
            pos.z.div_euclid(chunk_size) as i32,
        )
    }
}

/// Rutas de datos portables del juego (evita dispersar archivos en %APPDATA% durante desarrollo).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortablePaths {
    pub root: PathBuf,
    pub saves: PathBuf,
    pub logs: PathBuf,
    pub config: PathBuf,
    pub packs: PathBuf,
}

impl PortablePaths {
    pub fn from_root(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref().to_path_buf();
        Self {
            saves: root.join("saves"),
            logs: root.join("logs"),
            config: root.join("config"),
            packs: root.join("packs"),
            root,
        }
    }

    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.root)?;
        std::fs::create_dir_all(&self.saves)?;
        std::fs::create_dir_all(&self.logs)?;
        std::fs::create_dir_all(&self.config)?;
        std::fs::create_dir_all(&self.packs)?;
        Ok(())
    }
}

/// Configuración de simulación y rendimiento del motor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub tick_rate_hz: u32,
    pub render_distance_chunks: u32,
    pub lod_distance_km: f32,
    pub worker_threads: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            tick_rate_hz: 60,
            render_distance_chunks: 16,
            lod_distance_km: 4.0,
            worker_threads: 0, // 0 = auto (todos los hilos lógicos disponibles)
        }
    }
}
