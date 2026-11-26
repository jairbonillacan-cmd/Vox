//! Motor de audio espacial 3D con oclusión acústica por voxels (eco dinámico en cuevas).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct AcousticEnvironment {
    /// 0.0 = cielo abierto, 1.0 = cueva cerrada con alto eco.
    pub cave_enclosure: f32,
    pub reverb_decay_secs: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub master_volume: f32,
    pub enable_voxel_reverb: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            master_volume: 0.8,
            enable_voxel_reverb: true,
        }
    }
}
