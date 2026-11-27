//! Auditoría visual del espacio en disco del entorno aislado `C:\VoxRust\` y `.vox-data`.

use std::io;
use std::path::{Path, PathBuf};

use egui::Color32;

/// Categoría de componente auditado en disco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditCategory {
    IsolatedRust,
    VoxData,
    HygieneLeak,
}

/// Resultado de inspección de un directorio específico.
#[derive(Debug, Clone)]
pub struct DiskEntry {
    pub label: String,
    pub path: PathBuf,
    pub category: AuditCategory,
    pub exists: bool,
    pub bytes: u64,
    pub files: u64,
    pub color: Color32,
}

/// Informe completo de almacenamiento e higiene del toolchain Rust.
#[derive(Debug, Clone)]
pub struct DiskAuditReport {
    pub rust_root: PathBuf,
    pub entries: Vec<DiskEntry>,
    pub total_rust_bytes: u64,
    pub total_vox_data_bytes: u64,
    pub hygiene_clean: bool,
}

impl DiskAuditReport {
    pub fn target_bytes(&self) -> u64 {
        self.entries
            .iter()
            .find(|e| e.path == self.rust_root.join("target"))
            .map(|e| e.bytes)
            .unwrap_or(0)
    }
}

/// Ejecuta una auditoría completa de `C:\VoxRust\*`, `.vox-data` y posibles fugas en `%USERPROFILE%`.
pub fn run_disk_audit(rust_root: &Path, project_root: &Path) -> DiskAuditReport {
    let user_profile = std::env::var_os("USERPROFILE").map(PathBuf::from);
    let mut specs: Vec<(&str, PathBuf, AuditCategory, Color32)> = vec![
        (
            "Compilaciones (target/)",
            rust_root.join("target"),
            AuditCategory::IsolatedRust,
            Color32::from_rgb(235, 178, 66),
        ),
        (
            "Caché de Crates (cargo/)",
            rust_root.join("cargo"),
            AuditCategory::IsolatedRust,
            Color32::from_rgb(92, 189, 76),
        ),
        (
            "Toolchain Rust (rustup/)",
            rust_root.join("rustup"),
            AuditCategory::IsolatedRust,
            Color32::from_rgb(102, 176, 224),
        ),
        (
            "Linker Portable (llvm-mingw/)",
            rust_root.join("llvm-mingw"),
            AuditCategory::IsolatedRust,
            Color32::from_rgb(196, 126, 72),
        ),
        (
            "Datos Portables (.vox-data/)",
            project_root.join(".vox-data"),
            AuditCategory::VoxData,
            Color32::from_rgb(78, 196, 176),
        ),
    ];

    if let Some(profile) = user_profile {
        specs.push((
            "Higiene: %USERPROFILE%\\.cargo",
            profile.join(".cargo"),
            AuditCategory::HygieneLeak,
            Color32::from_rgb(217, 92, 78),
        ));
        specs.push((
            "Higiene: %USERPROFILE%\\.rustup",
            profile.join(".rustup"),
            AuditCategory::HygieneLeak,
            Color32::from_rgb(217, 92, 78),
        ));
    }

    specs.push((
        "Higiene: Vox\\target local",
        project_root.join("target"),
        AuditCategory::HygieneLeak,
        Color32::from_rgb(217, 92, 78),
    ));

    let mut entries = Vec::with_capacity(specs.len());
    let mut total_rust_bytes = 0u64;
    let mut total_vox_data_bytes = 0u64;
    let mut hygiene_clean = true;

    for (label, path, category, color) in specs {
        let (exists, bytes, files) = measure_dir(&path);
        match category {
            AuditCategory::IsolatedRust => total_rust_bytes = total_rust_bytes.saturating_add(bytes),
            AuditCategory::VoxData => {
                total_vox_data_bytes = total_vox_data_bytes.saturating_add(bytes)
            }
            AuditCategory::HygieneLeak => {
                if exists {
                    hygiene_clean = false;
                }
            }
        }
        entries.push(DiskEntry {
            label: label.to_string(),
            path,
            category,
            exists,
            bytes,
            files,
            color,
        });
    }

    DiskAuditReport {
        rust_root: rust_root.to_path_buf(),
        entries,
        total_rust_bytes,
        total_vox_data_bytes,
        hygiene_clean,
    }
}

#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Devuelve `true` si la metadata corresponde a un enlace simbólico o a un punto de reanálisis NTFS
/// (incluyendo NTFS Directory Junctions en Windows mediante `FILE_ATTRIBUTE_REPARSE_POINT`).
pub fn meta_is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Comprueba mediante `symlink_metadata` (sin seguir enlaces) si `path` es un enlace simbólico
/// o un NTFS Directory Junction / reparse point.
pub fn is_symlink_or_reparse_point(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|meta| meta_is_symlink_or_reparse_point(&meta))
        .unwrap_or(false)
}

/// Mide recursivamente tamaño en bytes y número de archivos sin recursión profunda de pila
/// y sin descender nunca en symlinks ni NTFS Directory Junctions.
pub fn measure_dir(root: &Path) -> (bool, u64, u64) {
    let Ok(root_meta) = std::fs::symlink_metadata(root) else {
        return (false, 0, 0);
    };
    if meta_is_symlink_or_reparse_point(&root_meta) {
        return (true, 0, 0);
    }
    if root_meta.is_file() {
        return (true, root_meta.len(), 1);
    }
    let mut total_bytes = 0u64;
    let mut total_files = 0u64;
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let Ok(read_dir) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in read_dir.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta_is_symlink_or_reparse_point(&meta) {
                continue;
            }
            if meta.is_file() {
                total_bytes = total_bytes.saturating_add(meta.len());
                total_files = total_files.saturating_add(1);
            } else if meta.is_dir() {
                stack.push(path);
            }
        }
    }

    (true, total_bytes, total_files)
}

/// Resultado detallado de la limpieza segura de `<rust_root>\target`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CleanTargetResult {
    pub freed_bytes: u64,
    pub preserved_bins: u64,
    pub skipped_locked: u64,
}

/// Limpia de forma segura los artefactos intermedios de `<rust_root>\target` (`deps/`,
/// `incremental/`, `build/`, `.fingerprint/`, etc.) preservando el ejecutable actual
/// (`current_exe()`) y los binarios `vox-launcher.exe` / `vox-client.exe` para evitar
/// bloqueos de archivo en Windows y mantener el juego listo para lanzar.
pub fn clean_target_dir(rust_root: &Path) -> io::Result<CleanTargetResult> {
    let mut preserve = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        preserve.push(exe);
    }
    clean_target_dir_preserving(rust_root, &preserve)
}

/// Variante parametrizable de [`clean_target_dir`] que preserva rutas adicionales
/// (útil para preservar el ejecutable en curso y para pruebas unitarias).
pub fn clean_target_dir_preserving(
    rust_root: &Path,
    extra_preserve: &[PathBuf],
) -> io::Result<CleanTargetResult> {
    let target_dir = rust_root.join("target");
    if target_dir.file_name().and_then(|n| n.to_str()) != Some("target") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Ruta de target inválida",
        ));
    }
    let target_meta = match std::fs::symlink_metadata(&target_dir) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Ok(CleanTargetResult::default());
        }
        Err(err) => return Err(err),
    };
    if meta_is_symlink_or_reparse_point(&target_meta) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Se rechazó limpiar un enlace simbólico o NTFS junction en target/.",
        ));
    }

    let mut preserved_set = std::collections::HashSet::new();
    for profile in ["release", "debug"] {
        for bin in ["vox-launcher.exe", "vox-client.exe"] {
            let candidate = target_dir.join(profile).join(bin);
            if candidate.exists() && !is_symlink_or_reparse_point(&candidate) {
                preserved_set.insert(normalize_path_key(&candidate));
            }
        }
    }
    for path in extra_preserve {
        if path.exists() && !is_symlink_or_reparse_point(path) {
            preserved_set.insert(normalize_path_key(path));
        }
    }

    let (_, before_bytes, _) = measure_dir(&target_dir);
    let mut preserved_bins = 0u64;
    let mut skipped_locked = 0u64;

    // Recorrido post-orden iterativo para borrar archivos intermedios primero y
    // directorios vacíos después, sin descender jamás en symlinks ni NTFS junctions.
    let mut stack: Vec<(PathBuf, bool)> = vec![(target_dir.clone(), false)];
    while let Some((dir, visited)) = stack.pop() {
        if visited {
            if dir != target_dir {
                let _ = std::fs::remove_dir(&dir);
            }
            continue;
        }
        stack.push((dir.clone(), true));

        let Ok(read_dir) = std::fs::read_dir(&dir) else {
            skipped_locked = skipped_locked.saturating_add(1);
            continue;
        };
        for entry in read_dir.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                skipped_locked = skipped_locked.saturating_add(1);
                continue;
            };
            if meta_is_symlink_or_reparse_point(&meta) {
                skipped_locked = skipped_locked.saturating_add(1);
                continue;
            }
            if meta.is_dir() {
                stack.push((path, false));
            } else {
                let key = normalize_path_key(&path);
                if preserved_set.contains(&key) {
                    preserved_bins = preserved_bins.saturating_add(1);
                    continue;
                }
                if std::fs::remove_file(&path).is_err() {
                    skipped_locked = skipped_locked.saturating_add(1);
                }
            }
        }
    }

    let (_, after_bytes, _) = measure_dir(&target_dir);
    Ok(CleanTargetResult {
        freed_bytes: before_bytes.saturating_sub(after_bytes),
        preserved_bins,
        skipped_locked,
    })
}

fn normalize_path_key(path: &Path) -> String {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    resolved.to_string_lossy().to_ascii_lowercase()
}

/// Formatea un tamaño en bytes en una cadena compacta (`B`, `KB`, `MB`, `GB`).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}
