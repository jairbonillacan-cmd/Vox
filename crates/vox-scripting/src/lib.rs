//! Sistema de packs de datos y mods data-driven (RON/TOML), extensible a WASM,
//! con contención estricta de rutas y límites de tamaño contra packs maliciosos.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use vox_voxel::MaterialDef;

/// Maximum permitted byte size for a single content pack or manifest file (1 MiB).
pub const MAX_PACK_BYTES: usize = 1_048_576;

const MAX_PACK_ID_BYTES: usize = 64;

#[derive(Debug, Error)]
pub enum PackError {
    #[error("error al leer archivo de pack: {0}")]
    Io(#[from] std::io::Error),
    #[error("error al parsear RON: {0}")]
    Ron(#[from] ron::error::SpannedError),
    #[error("el tamaño del pack ({size} B) excede el límite máximo permitido ({max} B)")]
    PackTooLarge { size: u64, max: usize },
    #[error("ID de pack inválido: {0}")]
    InvalidPackId(String),
    #[error("ruta de pack fuera del directorio base permitido: {0}")]
    PathEscape(String),
    #[error("codificación UTF-8 inválida en archivo de pack: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
}

/// Single texture override mapping a voxel atlas tile slug (e.g. `"stone"`, `"grass_top"`)
/// to a pack-relative asset file path (e.g. `"textures/stone.png"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureOverrideEntry {
    pub tile_slug: String,
    pub relative_path: String,
}

/// Manifest declaring custom pixel-art texture overrides provided by a content pack.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextureOverrideManifest {
    pub pack_id: String,
    pub resolution: u32,
    pub overrides: Vec<TextureOverrideEntry>,
}

impl TextureOverrideManifest {
    /// Validates `pack_id` (if non-empty) and ensures all override relative paths stay strictly
    /// inside the pack directory without traversal or absolute prefixes.
    pub fn validate(&self) -> Result<(), PackError> {
        if !self.pack_id.is_empty() {
            validate_pack_id(&self.pack_id)?;
        }
        for entry in &self.overrides {
            if entry.tile_slug.is_empty()
                || entry.tile_slug.len() > 64
                || !entry
                    .tile_slug
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            {
                return Err(PackError::InvalidPackId(format!(
                    "invalid texture tile slug '{}'",
                    entry.tile_slug
                )));
            }
            validate_relative_subpath(Path::new(&entry.relative_path))?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentPack {
    pub id: String,
    pub version: String,
    pub materials: Vec<MaterialDef>,
    #[serde(default)]
    pub texture_overrides: Option<TextureOverrideManifest>,
}

/// Validates a content pack identifier (e.g. `"vox.core"`, `"aether-mod_1"`).
///
/// Rejects empty IDs, IDs longer than 64 bytes, control characters, path separators,
/// consecutive/leading/trailing dots, uppercase/whitespace, and Windows reserved device names.
pub fn validate_pack_id(id: &str) -> Result<&str, PackError> {
    if id.is_empty() || id.len() > MAX_PACK_ID_BYTES {
        return Err(PackError::InvalidPackId(id.to_string()));
    }
    if id.starts_with('.') || id.ends_with('.') || id.contains("..") {
        return Err(PackError::InvalidPackId(id.to_string()));
    }
    let first = id.as_bytes()[0];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return Err(PackError::InvalidPackId(id.to_string()));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(PackError::InvalidPackId(id.to_string()));
    }
    let stem = id.split('.').next().unwrap_or("");
    if is_windows_reserved_name(stem) {
        return Err(PackError::InvalidPackId(id.to_string()));
    }
    Ok(id)
}

/// Parses a [`ContentPack`] from an in-memory RON string, enforcing [`MAX_PACK_BYTES`]
/// and validating the pack ID and any embedded texture override manifest.
pub fn load_pack_from_str(source: &str) -> Result<ContentPack, PackError> {
    if source.len() > MAX_PACK_BYTES {
        return Err(PackError::PackTooLarge {
            size: source.len() as u64,
            max: MAX_PACK_BYTES,
        });
    }
    let pack: ContentPack = ron::from_str(source)?;
    validate_pack_id(&pack.id)?;
    if let Some(manifest) = &pack.texture_overrides {
        manifest.validate()?;
    }
    Ok(pack)
}

/// Safely loads a [`ContentPack`] from `base_dir.join(relative_path)`.
///
/// Enforces:
/// 1. `relative_path` must be strictly relative with no `..`, root, or drive prefix components.
/// 2. Canonical path containment: the resolved canonical path (following symlinks/junctions)
///    MUST reside strictly inside canonicalized `base_dir`.
/// 3. File size cap: strictly bounded to [`MAX_PACK_BYTES`] (checked on metadata AND bounded read).
/// 4. Valid pack ID & texture override manifest paths.
pub fn load_pack_from_file_safe(
    base_dir: &Path,
    relative_path: &Path,
) -> Result<ContentPack, PackError> {
    validate_relative_subpath(relative_path)?;

    let canonical_base = fs::canonicalize(base_dir)?;
    let candidate = canonical_base.join(relative_path);
    let canonical_target = fs::canonicalize(&candidate)?;

    if !canonical_target.starts_with(&canonical_base) || canonical_target == canonical_base {
        return Err(PackError::PathEscape(relative_path.display().to_string()));
    }

    let meta = fs::metadata(&canonical_target)?;
    if !meta.is_file() {
        return Err(PackError::PathEscape(format!(
            "target is not a regular file: {}",
            relative_path.display()
        )));
    }
    if meta.len() > MAX_PACK_BYTES as u64 {
        return Err(PackError::PackTooLarge {
            size: meta.len(),
            max: MAX_PACK_BYTES,
        });
    }

    let file = File::open(&canonical_target)?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_PACK_BYTES));
    file.take((MAX_PACK_BYTES as u64) + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_PACK_BYTES {
        return Err(PackError::PackTooLarge {
            size: bytes.len() as u64,
            max: MAX_PACK_BYTES,
        });
    }

    let text = String::from_utf8(bytes)?;
    load_pack_from_str(&text)
}

fn validate_relative_subpath(relative_path: &Path) -> Result<(), PackError> {
    if relative_path.as_os_str().is_empty() || relative_path.is_absolute() {
        return Err(PackError::PathEscape(relative_path.display().to_string()));
    }
    let mut has_normal = false;
    for comp in relative_path.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s.is_empty() || s.contains('\0') {
                    return Err(PackError::PathEscape(relative_path.display().to_string()));
                }
                has_normal = true;
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(PackError::PathEscape(relative_path.display().to_string()));
            }
        }
    }
    if !has_normal {
        return Err(PackError::PathEscape(relative_path.display().to_string()));
    }
    Ok(())
}

fn is_windows_reserved_name(stem: &str) -> bool {
    let upper = stem.trim().to_ascii_uppercase();
    matches!(
        upper.as_str(),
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "vox_scripting_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    const SAMPLE_PACK_RON: &str = r#"ContentPack(
    id: "vox.test_pack-1",
    version: "1.0.0",
    materials: [],
    texture_overrides: Some(TextureOverrideManifest(
        pack_id: "vox.test_pack-1",
        resolution: 16,
        overrides: [
            TextureOverrideEntry(
                tile_slug: "stone",
                relative_path: "textures/stone.png",
            ),
        ],
    )),
)"#;

    #[test]
    fn validate_pack_id_accepts_valid_and_rejects_malicious_ids() {
        assert_eq!(validate_pack_id("vox.core").unwrap(), "vox.core");
        assert_eq!(validate_pack_id("aether-pack_01").unwrap(), "aether-pack_01");

        for bad in [
            "",
            ".hidden",
            "trailing.",
            "a..b",
            "../escape",
            "dir/pack",
            "dir\\pack",
            "UpperCase",
            "has space",
            "bad\0null",
            "-leading-dash",
            "con",
            "nul.core",
            "com0",
            "com0.pack",
            "com1",
            "lpt0",
            "lpt9.pack",
            &"a".repeat(65),
        ] {
            assert!(
                validate_pack_id(bad).is_err(),
                "expected invalid pack id to be rejected: {bad:?}"
            );
        }
    }

    #[test]
    fn load_pack_from_file_safe_loads_valid_nested_pack() {
        let root = temp_test_dir("valid");
        let sub = root.join("packs");
        fs::create_dir_all(&sub).expect("mkdir");
        fs::write(sub.join("sample.ron"), SAMPLE_PACK_RON).expect("write pack");

        let pack =
            load_pack_from_file_safe(&root, Path::new("packs/sample.ron")).expect("load safe pack");
        assert_eq!(pack.id, "vox.test_pack-1");
        assert_eq!(pack.version, "1.0.0");
        let manifest = pack.texture_overrides.expect("manifest");
        assert_eq!(manifest.resolution, 16);
        assert_eq!(manifest.overrides.len(), 1);
        assert_eq!(manifest.overrides[0].tile_slug, "stone");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn load_pack_from_file_safe_blocks_traversal_absolute_oversized_and_escape() {
        let outer = temp_test_dir("security");
        let base = outer.join("packs_root");
        fs::create_dir_all(&base).expect("mkdir base");

        let secret = outer.join("secret.ron");
        fs::write(&secret, SAMPLE_PACK_RON).expect("write outside pack");

        // 1. Direct parent traversal blocked
        assert!(matches!(
            load_pack_from_file_safe(&base, Path::new("../secret.ron")),
            Err(PackError::PathEscape(_))
        ));

        // 2. Nested parent traversal blocked
        assert!(matches!(
            load_pack_from_file_safe(&base, Path::new("sub/../../secret.ron")),
            Err(PackError::PathEscape(_))
        ));

        // 3. Absolute path blocked
        assert!(matches!(
            load_pack_from_file_safe(&base, &secret),
            Err(PackError::PathEscape(_))
        ));

        // 4. Current directory (not a regular file) blocked
        assert!(matches!(
            load_pack_from_file_safe(&base, Path::new(".")),
            Err(PackError::PathEscape(_))
        ));

        // 5. Oversized pack (> MAX_PACK_BYTES) blocked before parsing
        let oversized_path = base.join("huge.ron");
        let huge_payload = vec![b' '; MAX_PACK_BYTES + 128];
        fs::write(&oversized_path, &huge_payload).expect("write huge");
        assert!(matches!(
            load_pack_from_file_safe(&base, Path::new("huge.ron")),
            Err(PackError::PackTooLarge { .. })
        ));

        // 6. Malicious texture override traversal inside RON rejected
        let evil_override = r#"ContentPack(
            id: "vox.evil",
            version: "1.0.0",
            materials: [],
            texture_overrides: Some(TextureOverrideManifest(
                pack_id: "vox.evil",
                resolution: 16,
                overrides: [
                    TextureOverrideEntry(
                        tile_slug: "stone",
                        relative_path: "../../windows/system32/evil.png",
                    ),
                ],
            )),
        )"#;
        fs::write(base.join("evil_manifest.ron"), evil_override).expect("write evil");
        assert!(matches!(
            load_pack_from_file_safe(&base, Path::new("evil_manifest.ron")),
            Err(PackError::PathEscape(_))
        ));

        // 7. Symlink / junction escape outside base_dir blocked when OS allows link creation
        #[cfg(windows)]
        {
            let link_path = base.join("symlink_secret.ron");
            if std::os::windows::fs::symlink_file(&secret, &link_path).is_ok() {
                assert!(matches!(
                    load_pack_from_file_safe(&base, Path::new("symlink_secret.ron")),
                    Err(PackError::PathEscape(_))
                ));
            }
        }
        #[cfg(unix)]
        {
            let link_path = base.join("symlink_secret.ron");
            if std::os::unix::fs::symlink(&secret, &link_path).is_ok() {
                assert!(matches!(
                    load_pack_from_file_safe(&base, Path::new("symlink_secret.ron")),
                    Err(PackError::PathEscape(_))
                ));
            }
        }

        let _ = fs::remove_dir_all(&outer);
    }

    #[test]
    fn loads_workspace_core_ron_pack_compatibly() {
        let workspace_core = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/materials");
        let pack = load_pack_from_file_safe(&workspace_core, Path::new("core.ron"))
            .expect("load workspace assets/materials/core.ron");
        assert_eq!(pack.id, "vox.core");
        assert!(!pack.materials.is_empty());
    }
}
