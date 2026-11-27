//! Escaneo, creación y eliminación segura de mundos guardados en `.vox-data/saves/`
//! sin acoplar `vox-launcher` a `vox-storage`, con validación endurecida para Windows.

use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use vox_core::{BiomeId, DimensionId};

use crate::disk_audit::{
    is_symlink_or_reparse_point, measure_dir, meta_is_symlink_or_reparse_point,
};

/// Límite máximo de tamaño (`64 KiB`) al leer archivos TOML de configuración o metadatos de mundo.
pub const MAX_TOML_BYTES: u64 = 64 * 1024;

/// Lee un archivo TOML en texto UTF-8 acotado estrictamente a `max_bytes` y rechazando
/// enlaces simbólicos o NTFS reparse points.
pub fn read_bounded_toml_string(path: &Path, max_bytes: u64) -> io::Result<String> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta_is_symlink_or_reparse_point(&meta) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Se rechazó leer un enlace simbólico o junction como archivo TOML.",
        ));
    }
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "La ruta TOML no es un archivo regular.",
        ));
    }
    if meta.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Archivo TOML excede el límite seguro de {max_bytes} bytes."),
        ));
    }
    let file = std::fs::File::open(path)?;
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes) as usize);
    file.take(max_bytes.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Archivo TOML excede el límite seguro de {max_bytes} bytes."),
        ));
    }
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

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
    pub start_dimension: DimensionId,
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
            start_dimension: DimensionId::Overworld,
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

/// Comprueba si un nombre corresponde a un dispositivo reservado de Windows (`CON`, `NUL`,
/// `PRN`, `AUX`, `COM1..9`, `LPT1..9`, incluyendo variantes con espacios/extensión como `CON .txt`).
pub fn is_windows_reserved_name(name: &str) -> bool {
    let trimmed = name.trim().trim_end_matches(['.', ' ']);
    if trimmed.is_empty() {
        return false;
    }
    let stem = trimmed.split('.').next().unwrap_or(trimmed).trim();
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM0"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT0"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Valida estrictamente un nombre de carpeta de mundo contra inyección de flags (`-`),
/// traversal (`..`), separadores, caracteres de control, puntos/espacios finales y
/// dispositivos reservados de Windows.
pub fn validate_world_name(raw: &str) -> Result<&str, String> {
    if raw.is_empty() || raw.trim().is_empty() {
        return Err("El nombre del mundo no puede estar vacío.".to_string());
    }
    if raw.chars().any(char::is_control) {
        return Err("El nombre del mundo contiene caracteres de control no permitidos.".to_string());
    }
    if raw.ends_with('.') || raw.ends_with(' ') {
        return Err("El nombre del mundo no puede terminar en punto ni espacio.".to_string());
    }
    let trimmed = raw.trim();
    if trimmed.starts_with('-') {
        return Err("El nombre del mundo no puede comenzar con '-'.".to_string());
    }
    if trimmed.chars().count() > 64 {
        return Err("El nombre del mundo supera el límite de 64 caracteres.".to_string());
    }
    if trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|'])
    {
        return Err("El nombre del mundo contiene caracteres o rutas no permitidas.".to_string());
    }
    if is_windows_reserved_name(trimmed) {
        return Err(format!(
            "'{trimmed}' es un nombre reservado del sistema Windows."
        ));
    }
    Ok(trimmed)
}

/// Normaliza el nombre de un mundo para crear una carpeta segura en Windows.
pub fn sanitize_world_folder_name(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| !c.is_control())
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
        return "vox-world".to_string();
    }
    let candidate: String = trimmed.chars().take(48).collect();
    if is_windows_reserved_name(&candidate) {
        format!("world-{candidate}")
    } else {
        candidate
    }
}

/// Escanea todos los mundos guardados dentro de `.vox-data/saves/`.
pub fn scan_worlds(saves_dir: &Path) -> Vec<SavedWorldEntry> {
    if is_symlink_or_reparse_point(saves_dir) {
        return Vec::new();
    }
    let Ok(read_dir) = std::fs::read_dir(saves_dir) else {
        return Vec::new();
    };

    let mut worlds = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta_is_symlink_or_reparse_point(&meta) || !meta.is_dir() {
            continue;
        }
        let folder_name = entry.file_name().to_string_lossy().to_string();
        if validate_world_name(&folder_name).is_err() {
            continue;
        }
        let meta_path = path.join("world.toml");
        let mut meta = read_bounded_toml_string(&meta_path, MAX_TOML_BYTES)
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

/// Crea un nuevo mundo inicializando `.vox-data/saves/<nombre>/world.toml` con validación estricta.
pub fn create_world(
    saves_dir: &Path,
    display_name: &str,
    seed: u64,
    start_biome: Option<BiomeId>,
    start_dimension: DimensionId,
) -> io::Result<SavedWorldEntry> {
    // Rechazar intentos explícitos de inyección de flags, path traversal, caracteres de control o nombres reservados
    let raw_trimmed = display_name.trim();
    if display_name.chars().any(char::is_control)
        || raw_trimmed.starts_with('-')
        || raw_trimmed.contains("..")
        || raw_trimmed.contains(['/', '\\'])
        || is_windows_reserved_name(raw_trimmed)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Nombre de mundo inválido o reservado por el sistema.",
        ));
    }

    if is_symlink_or_reparse_point(saves_dir) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Se rechazó operar sobre un enlace simbólico o junction en saves/.",
        ));
    }
    std::fs::create_dir_all(saves_dir)?;
    let canon_saves = std::fs::canonicalize(saves_dir)?;

    let folder_name = sanitize_world_folder_name(display_name);
    validate_world_name(&folder_name)
        .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;

    let raw_world_dir = saves_dir.join(&folder_name);
    let world_dir = canon_saves.join(&folder_name);
    let chunks_dir = world_dir.join("chunks");
    let toml_path = world_dir.join("world.toml");
    // Rechazar symlinks y NTFS Directory Junctions ANTES de crear directorios o escribir archivos
    if is_symlink_or_reparse_point(&raw_world_dir)
        || is_symlink_or_reparse_point(&world_dir)
        || is_symlink_or_reparse_point(&chunks_dir)
        || is_symlink_or_reparse_point(&toml_path)
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Se rechazó escribir dentro de un enlace simbólico o NTFS junction.",
        ));
    }

    std::fs::create_dir_all(&chunks_dir)?;
    let canon_world = std::fs::canonicalize(&world_dir)?;
    let expected_world = canon_saves.join(&folder_name);
    if canon_world != expected_world
        || canon_world.parent() != Some(canon_saves.as_path())
        || !canon_world.starts_with(&canon_saves)
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Ruta de mundo fuera del directorio de partidas guardadas.",
        ));
    }

    let meta = WorldMeta {
        name: if raw_trimmed.is_empty() {
            folder_name.clone()
        } else {
            raw_trimmed.to_string()
        },
        seed,
        start_biome,
        start_dimension,
        ..WorldMeta::default()
    };

    let serialized = toml::to_string_pretty(&meta).map_err(io::Error::other)?;
    std::fs::write(&toml_path, serialized)?;

    let (_, size_bytes, _) = measure_dir(&world_dir);
    Ok(SavedWorldEntry {
        folder_name,
        path: saves_dir.join(
            world_dir
                .file_name()
                .unwrap_or_else(|| std::ffi::OsStr::new("vox-world")),
        ),
        meta,
        size_bytes,
        chunk_files: 0,
    })
}

/// Elimina de forma segura un mundo dentro de `saves_dir` validando nombre, symlinks,
/// NTFS Directory Junctions y confinamiento canónico estricto.
pub fn delete_world(saves_dir: &Path, folder_name: &str) -> io::Result<()> {
    let valid_name = validate_world_name(folder_name)
        .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;
    if !saves_dir.exists() {
        return Ok(());
    }
    if is_symlink_or_reparse_point(saves_dir) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Se rechazó eliminar desde un enlace simbólico o junction en saves/.",
        ));
    }
    let canon_saves = std::fs::canonicalize(saves_dir)?;
    let target = saves_dir.join(valid_name);
    let meta = match std::fs::symlink_metadata(&target) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    if meta_is_symlink_or_reparse_point(&meta) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Se rechazó eliminar un enlace simbólico o NTFS junction en saves/.",
        ));
    }
    let canon_target = std::fs::canonicalize(&target)?;
    let expected_target = canon_saves.join(valid_name);
    if canon_target != expected_target
        || canon_target == canon_saves
        || canon_target.parent() != Some(canon_saves.as_path())
        || !canon_target.starts_with(&canon_saves)
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Ruta de eliminación fuera de saves/.",
        ));
    }
    std::fs::remove_dir_all(&canon_target)?;
    Ok(())
}

fn count_chunk_files(world_dir: &Path) -> usize {
    let mut count = 0usize;
    for sub in ["chunks", "regions"] {
        let dir = world_dir.join(sub);
        if is_symlink_or_reparse_point(&dir) {
            continue;
        }
        if let Ok(rd) = std::fs::read_dir(dir) {
            count += rd
                .flatten()
                .filter(|e| {
                    std::fs::symlink_metadata(e.path())
                        .map(|m| !meta_is_symlink_or_reparse_point(&m) && m.is_file())
                        .unwrap_or(false)
                })
                .count();
        }
    }
    count
}
