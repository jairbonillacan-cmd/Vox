//! Sistema de packs de datos y mods data-driven (RON/TOML), extensible a WASM.

use serde::{Deserialize, Serialize};
use thiserror::Error;
use vox_voxel::MaterialDef;

#[derive(Debug, Error)]
pub enum PackError {
    #[error("error al leer archivo de pack: {0}")]
    Io(#[from] std::io::Error),
    #[error("error al parsear RON: {0}")]
    Ron(#[from] ron::error::SpannedError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentPack {
    pub id: String,
    pub version: String,
    pub materials: Vec<MaterialDef>,
}

pub fn load_pack_from_str(source: &str) -> Result<ContentPack, PackError> {
    Ok(ron::from_str(source)?)
}
