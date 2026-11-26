//! Escaneo, creación y eliminación directa de mundos guardados en `.vox-data/saves/`
//! sin acoplar `vox-launcher` a `vox-storage`.

use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use vox_core::BiomeId;

use crate::disk_audit::measure_dir;

/// Metadatos de `.vox-data/saves/<mundo>/world.toml`, compatibles con `vox-storage::WorldMetadata`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldMeta {
    pub name: String,
    pub seed: u64,
    #[allow(dead_code)]
    pub player_pos: [f32; 3],
    #[allow(dead_code)]
    pub player_yaw: f32,
    #[allow(dead_code)]
    pub player_pitch: f32,
    #[allow(dead_code)]
    pub time_of_day: f32,
    #[allow(dead_code)]
    pub walk_mode: bool,
    #[allow(dead_code)]
    pub modified_chunks: usize,
    pub start_biome: Option<BiomeId>,
}

impl Default for WorldMeta {
    fn default() -> Self {
        Self {
            name: "vox-world".to_string(),
            seed: 2026,
            player_pos: [0.0, 64.0, 0.0],
            player_yaw: -0.65,
            player_pitch: -0.18,
            time_of_day: 7.5,
            walk_mode: true,
            modified_chunks: 0,
            start_biome: None,
        }
    }
}

/// Resumen de un mundo guardado detectado en disco.
#[derive(Debug, Clone)]
pub struct SavedWorldEntry {
    pub folder_name: String,
    pub path: PathBuf,
    pub meta: WorldMeta,
    pub size_bytes: u64,
    #[allow(dead_code)]
    pub chunk_files: usize,
}

/// Normaliza el nombre de un mundo para crear una carpeta segura en Windows.
pub fn sanitize_world_folder_name(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else if c.is_whitespace() {
                '-'
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(['-', '_', '.']);
    if trimmed.is_empty() {
        "vox-world".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

/// Escanea todos los mundos guardados dentro de `.vox-data/saves/`.
pub fn scan_worlds(saves_dir: &Path) -> Vec<SavedWorldEntry> {
    let Ok(read_dir) = std::fs::read_dir(saves_dir) else {
        return Vec::new();
    };

    let mut worlds = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let folder_name = entry.file_name().to_string_lossy().to_string();
        let meta_path = path.join("world.toml");
        let mut meta = std::fs::read_to_string(&meta_path)
            .ok()
            .and_then(|raw| toml::from_str::<WorldMeta>(&raw).ok())
            .unwrap_or_else(|| WorldMeta {
                name: folder_name.clone(),
                ..WorldMeta::default()
            });
        if meta.name.trim().is_empty() {
            meta.name = folder_name.clone();
        }

        let (_, size_bytes, _) = measure_dir(&path);
        let chunk_files = count_chunk_files(&path);

        worlds.push(SavedWorldEntry {
            folder_name,
            path,
            meta,
            size_bytes,
            chunk_files,
        });
    }

    worlds.sort_by(|a, b| {
        a.meta
            .name
            .to_ascii_lowercase()
            .cmp(&b.meta.name.to_ascii_lowercase())
    });
    worlds
}

/// Crea un nuevo mundo inicializando `.vox-data/saves/<nombre>/world.toml`.
pub fn create_world(
    saves_dir: &Path,
    display_name: &str,
    seed: u64,
    start_biome: Option<BiomeId>,
) -> io::Result<SavedWorldEntry> {
    std::fs::create_dir_all(saves_dir)?;
    let folder_name = sanitize_world_folder_name(display_name);
    let world_dir = saves_dir.join(&folder_name);
    std::fs::create_dir_all(world_dir.join("chunks"))?;

    let meta = WorldMeta {
        name: if display_name.trim().is_empty() {
            folder_name.clone()
        } else {
            display_name.trim().to_string()
        },
        seed,
        start_biome,
        ..WorldMeta::default()
    };

    let serialized = toml::to_string_pretty(&meta).map_err(io::Error::other)?;
    std::fs::write(world_dir.join("world.toml"), serialized)?;

    let (_, size_bytes, _) = measure_dir(&world_dir);
    Ok(SavedWorldEntry {
        folder_name,
        path: world_dir,
        meta,
        size_bytes,
        chunk_files: 0,
    })
}

/// Elimina de forma segura un mundo dentro de `saves_dir`.
pub fn delete_world(saves_dir: &Path, folder_name: &str) -> io::Result<()> {
    if folder_name.is_empty()
        || folder_name.contains("..")
        || folder_name.contains('/')
        || folder_name.contains('\\')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Nombre de carpeta de mundo inválido",
        ));
    }
    let target = saves_dir.join(folder_name);
    if target.exists() {
        std::fs::remove_dir_all(&target)?;
    }
    Ok(())
}

fn count_chunk_files(world_dir: &Path) -> usize {
    let mut count = 0usize;
    for sub in ["chunks", "regions"] {
        let dir = world_dir.join(sub);
        if let Ok(rd) = std::fs::read_dir(dir) {
            count += rd
                .flatten()
                .filter(|e| e.metadata().map(|m| m.is_file()).unwrap_or(false))
                .count();
        }
    }
    count
}
