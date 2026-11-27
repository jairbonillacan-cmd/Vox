//! Delta world persistence, packed `16×16` multi-dimension `.voxr` region containers
//! (`VOXREG02`), and LZ4-compressed binary `Chunk64` storage (100% Pure Rust).
//!
//! Layout on disk under `<saves_dir>/<world>/`:
//! - `world.toml`: [`WorldMetadata`] (seed, player transform, time of day, walk mode,
//!   active dimension, weather kind, modified count)
//! - `dimensions/<dim.slug()>/regions/r_<rx>_<rz>.voxr`: packed `16×16` chunk-column binary
//!   region container with `VOXREG02` header, per-chunk CRC32 integrity checksums, bounded
//!   in-memory index caching, seek-based chunk reads, and bounded LZ4.
//! - `chunks/c_<x>_<y>_<z>.voxc`: legacy per-chunk delta files (transparently read as fallback
//!   for [`DimensionId::Overworld`] and migratable via [`WorldStorage::migrate_legacy_chunks_to_regions`]).

pub mod region;

use std::collections::{BTreeMap, HashSet};
use std::f32::consts::TAU;
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use vox_core::{ChunkPos, DimensionId, WeatherKind};
use vox_voxel::{BRICK_SIZE, BRICKS_PER_AXIS, Brick, Chunk64, VOXELS_PER_BRICK, VoxelId};

pub use region::{
    MAX_CACHED_REGION_INDICES, PACKED_REGION_ENTRY_BYTES, PACKED_REGION_HEADER_BYTES,
    PACKED_REGION_MAGIC, PACKED_REGION_VERSION, RegionEntry, parse_region_index,
    read_chunk_from_region_bytes, region_coords,
};

use region::{
    RegionIndexCache, atomic_write_bytes, count_region_entries_in_file,
    parse_region_index_from_file, read_chunk_entry_from_file, read_file_bounded,
    upsert_chunks_in_region_file,
};

pub const REGION_MAGIC: [u8; 4] = *b"VOXR";
pub const REGION_FORMAT_VERSION: u16 = 1;

/// Maximum uncompressed chunk brick payload allowed during decompression (1 MiB, blocks zip-bombs).
pub const MAX_CHUNK_UNCOMPRESSED_BYTES: usize = 1_048_576;
/// Maximum allowed `.voxr` packed region container size on disk (64 MiB).
pub const MAX_REGION_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum indexed chunks allowed in a single `16×16` `.voxr` region file.
pub const MAX_REGION_ENTRIES: usize = 4096;
/// Horizontal chunk span per `.voxr` region file (`16×16` chunk columns).
pub const REGION_SIZE_CHUNKS: i32 = 16;
/// Maximum allowed `world.toml` file size on disk (64 KiB).
pub const MAX_METADATA_FILE_BYTES: usize = 64 * 1024;

const MAX_WORLD_NAME_BYTES: usize = 64;
const MAX_LEGACY_CHUNK_FILE_BYTES: usize = MAX_CHUNK_UNCOMPRESSED_BYTES + 65_536;
const MAX_DIRECTORY_WALK_NODES: usize = 65_536;

const CHUNK_HEADER_LEN: usize = 4 + 2 + 12; // magic (4) + version (2) + ChunkPos (3 * i32)
const BRICK_TAG_EMPTY: u8 = 0;
const BRICK_TAG_UNIFORM: u8 = 1;
const BRICK_TAG_DETAILED: u8 = 2;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("LZ4 decompression error: {0}")]
    Decompress(#[from] lz4_flex::block::DecompressError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("TOML serialization error: {0}")]
    TomlSerialize(#[from] toml::ser::Error),
    #[error("TOML deserialization error: {0}")]
    TomlDeserialize(#[from] toml::de::Error),
    #[error("invalid voxel storage format: {0}")]
    InvalidFormat(String),
    #[error("invalid world name: {0}")]
    InvalidWorldName(String),
    #[error("storage size limit exceeded: {0}")]
    LimitExceeded(String),
    #[error("CRC32 checksum mismatch: expected {expected:#010x}, actual {actual:#010x}")]
    ChecksumMismatch { expected: u32, actual: u32 },
}

/// Returns `true` if `meta` describes a symbolic link or (on Windows) an NTFS reparse point
/// such as a directory junction or mount point.
pub(crate) fn metadata_is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// Returns `true` if `path` exists as a symbolic link or (on Windows) an NTFS reparse point
/// (directory junction / symlink / mount point).
pub fn is_symlink_or_reparse_point(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    metadata_is_symlink_or_reparse(&meta)
}

/// Computes a hardware-accelerated CRC32 (IEEE) checksum for packed `.voxr` region integrity.
#[inline]
pub fn checksum_crc32(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

/// Compresses an arbitrary raw byte slice with prepended uncompressed length using LZ4.
pub fn compress_block(raw: &[u8]) -> Vec<u8> {
    lz4_flex::compress_prepend_size(raw)
}

/// Decompresses a slice produced by [`compress_block`], inspecting the 4-byte LE prepended
/// uncompressed length in O(1) BEFORE invoking `lz4_flex` so zip-bombs claiming huge output
/// sizes are rejected with zero allocation.
pub fn decompress_block_bounded(compressed: &[u8], max_len: usize) -> Result<Vec<u8>, StorageError> {
    if compressed.len() < 4 {
        return Err(StorageError::InvalidFormat(format!(
            "compressed block too short for 4-byte length prefix ({} bytes)",
            compressed.len()
        )));
    }
    let declared_len = u32::from_le_bytes([
        compressed[0],
        compressed[1],
        compressed[2],
        compressed[3],
    ]) as usize;

    if declared_len > max_len {
        return Err(StorageError::LimitExceeded(format!(
            "declared uncompressed size ({declared_len} B) exceeds maximum allowed ({max_len} B)"
        )));
    }

    let decoded = lz4_flex::block::decompress(&compressed[4..], declared_len)?;
    if decoded.len() != declared_len {
        return Err(StorageError::InvalidFormat(format!(
            "decompressed length mismatch: expected {declared_len}, got {}",
            decoded.len()
        )));
    }
    Ok(decoded)
}

/// Decompresses a slice produced by [`compress_block`] bounded by [`MAX_CHUNK_UNCOMPRESSED_BYTES`].
pub fn decompress_block(compressed: &[u8]) -> Result<Vec<u8>, StorageError> {
    decompress_block_bounded(compressed, MAX_CHUNK_UNCOMPRESSED_BYTES)
}

/// Persistent world metadata serialized to `.vox-data/saves/<world>/world.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldMetadata {
    pub name: String,
    pub seed: u64,
    pub player_pos: [f32; 3],
    pub player_yaw: f32,
    pub player_pitch: f32,
    pub time_of_day: f32,
    pub walk_mode: bool,
    pub modified_chunks: usize,
    #[serde(default, alias = "start_dimension")]
    pub active_dimension: DimensionId,
    #[serde(default)]
    pub weather_kind: WeatherKind,
}

impl Default for WorldMetadata {
    fn default() -> Self {
        Self {
            name: "vox-world".to_string(),
            seed: 2026,
            player_pos: [0.0, 48.0, 0.0],
            player_yaw: -0.65,
            player_pitch: -0.18,
            time_of_day: 7.5,
            walk_mode: true,
            modified_chunks: 0,
            active_dimension: DimensionId::Overworld,
            weather_kind: WeatherKind::Clear,
        }
    }
}

impl WorldMetadata {
    /// Clamps and sanitizes all floating-point fields against `NaN`, `±Inf`, and out-of-range
    /// values so corrupted or hand-edited `world.toml` files can never break physics or rendering.
    pub fn sanitized(mut self) -> Self {
        let def = Self::default();
        self.player_pos[0] = sanitize_f32(self.player_pos[0], def.player_pos[0], -10_000_000.0, 10_000_000.0);
        self.player_pos[1] = sanitize_f32(self.player_pos[1], def.player_pos[1], -4096.0, 4096.0);
        self.player_pos[2] = sanitize_f32(self.player_pos[2], def.player_pos[2], -10_000_000.0, 10_000_000.0);
        self.player_yaw = if self.player_yaw.is_finite() {
            if self.player_yaw.abs() > TAU {
                self.player_yaw.rem_euclid(TAU)
            } else {
                self.player_yaw
            }
        } else {
            def.player_yaw
        };
        self.player_pitch = sanitize_f32(self.player_pitch, def.player_pitch, -1.56, 1.56);
        self.time_of_day = if self.time_of_day.is_finite() {
            self.time_of_day.rem_euclid(24.0)
        } else {
            def.time_of_day
        };
        self
    }
}

#[inline]
fn sanitize_f32(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

/// Summary of a saved world discovered inside `.vox-data/saves/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldSummary {
    pub folder_name: String,
    pub path: PathBuf,
    pub metadata: WorldMetadata,
    pub disk_size_bytes: u64,
    /// Total saved chunks across legacy `.voxc` files and packed `.voxr` region containers.
    pub chunk_file_count: usize,
    /// Total packed `.voxr` region files across all dimensions.
    #[serde(default)]
    pub region_file_count: usize,
}

fn is_windows_reserved_device_name(name: &str) -> bool {
    let base = name.split('.').next().unwrap_or("").trim();
    let upper = base.to_ascii_uppercase();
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

/// Validates a world folder name against path traversal, CLI flag injection (leading `-`),
/// control characters, length limits, trailing dots/spaces, illegal filesystem characters,
/// and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM0..9`, `LPT0..9`).
pub fn validate_world_name(world_name: &str) -> Result<&str, StorageError> {
    if world_name.is_empty()
        || world_name.len() > MAX_WORLD_NAME_BYTES
        || world_name.starts_with(char::is_whitespace)
        || world_name.starts_with('-')
        || world_name.ends_with(['.', ' '])
        || world_name.chars().any(char::is_control)
        || world_name == "."
        || world_name == ".."
        || world_name.contains("..")
        || world_name.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|', '\0'])
        || is_windows_reserved_device_name(world_name)
    {
        return Err(StorageError::InvalidWorldName(world_name.to_string()));
    }
    Ok(world_name)
}

/// Converts arbitrary user input into a filesystem-safe world directory name that is guaranteed
/// to pass [`validate_world_name`].
pub fn sanitize_world_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|c| !c.is_control())
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();

    let mut trimmed: String = cleaned
        .trim()
        .trim_start_matches(['-', '.', ' '])
        .trim_end_matches(['.', ' '])
        .chars()
        .take(MAX_WORLD_NAME_BYTES)
        .collect();
    trimmed = trimmed.trim_end_matches(['.', ' ']).to_string();

    while trimmed.contains("..") {
        trimmed = trimmed.replace("..", "_");
    }

    if trimmed.is_empty() || trimmed == "." {
        return "vox-world".to_string();
    }

    if is_windows_reserved_device_name(&trimmed) {
        let prefixed = format!("world_{trimmed}");
        trimmed = prefixed.chars().take(MAX_WORLD_NAME_BYTES).collect();
        trimmed = trimmed.trim_end_matches(['.', ' ']).to_string();
    }

    if validate_world_name(&trimmed).is_ok() {
        trimmed
    } else {
        "vox-world".to_string()
    }
}

pub(crate) fn encode_brick_payload(chunk: &Chunk64) -> Vec<u8> {
    let mut payload = Vec::with_capacity(2048);

    for by in 0..BRICKS_PER_AXIS {
        for bz in 0..BRICKS_PER_AXIS {
            for bx in 0..BRICKS_PER_AXIS {
                match chunk.brick(bx, by, bz) {
                    Brick::Empty => {
                        payload.push(BRICK_TAG_EMPTY);
                    }
                    Brick::Uniform(voxel) => {
                        payload.push(BRICK_TAG_UNIFORM);
                        payload.extend_from_slice(&voxel.0.to_le_bytes());
                    }
                    Brick::Detailed(detailed) => {
                        // Build a clean deduplicated palette for only the voxels currently present.
                        let mut palette: Vec<VoxelId> = Vec::with_capacity(detailed.palette.len());
                        let mut indices = [0u16; VOXELS_PER_BRICK];
                        let mut cursor = 0usize;
                        for ly in 0..BRICK_SIZE {
                            for lz in 0..BRICK_SIZE {
                                for lx in 0..BRICK_SIZE {
                                    let voxel = detailed.get(lx, ly, lz);
                                    let p_idx =
                                        if let Some(i) = palette.iter().position(|&v| v == voxel) {
                                            i
                                        } else {
                                            let i = palette.len();
                                            palette.push(voxel);
                                            i
                                        };
                                    indices[cursor] = p_idx as u16;
                                    cursor += 1;
                                }
                            }
                        }

                        if palette.len() == 1 {
                            let sole = palette[0];
                            if sole.is_air() {
                                payload.push(BRICK_TAG_EMPTY);
                            } else {
                                payload.push(BRICK_TAG_UNIFORM);
                                payload.extend_from_slice(&sole.0.to_le_bytes());
                            }
                            continue;
                        }

                        payload.push(BRICK_TAG_DETAILED);
                        payload.extend_from_slice(&(palette.len() as u16).to_le_bytes());
                        for voxel in &palette {
                            payload.extend_from_slice(&voxel.0.to_le_bytes());
                        }
                        if palette.len() <= 256 {
                            for &idx in &indices {
                                payload.push(idx as u8);
                            }
                        } else {
                            for &idx in &indices {
                                payload.extend_from_slice(&idx.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
    }

    payload
}

pub(crate) fn decode_brick_payload(pos: ChunkPos, payload: &[u8]) -> Result<Chunk64, StorageError> {
    let mut reader = ByteReader::new(payload);
    let mut chunk = Chunk64::new_empty(pos);

    for by in 0..BRICKS_PER_AXIS {
        for bz in 0..BRICKS_PER_AXIS {
            for bx in 0..BRICKS_PER_AXIS {
                let tag = reader.read_u8()?;
                match tag {
                    BRICK_TAG_EMPTY => {}
                    BRICK_TAG_UNIFORM => {
                        let voxel = VoxelId(reader.read_u16()?);
                        chunk.fill_brick(bx, by, bz, voxel);
                    }
                    BRICK_TAG_DETAILED => {
                        let palette_len = usize::from(reader.read_u16()?);
                        if palette_len == 0 || palette_len > VOXELS_PER_BRICK {
                            return Err(StorageError::InvalidFormat(format!(
                                "invalid brick palette length {palette_len}"
                            )));
                        }
                        let mut palette = Vec::with_capacity(palette_len);
                        for _ in 0..palette_len {
                            palette.push(VoxelId(reader.read_u16()?));
                        }

                        let wide_indices = palette_len > 256;
                        for ly in 0..BRICK_SIZE {
                            for lz in 0..BRICK_SIZE {
                                for lx in 0..BRICK_SIZE {
                                    let p_idx = if wide_indices {
                                        usize::from(reader.read_u16()?)
                                    } else {
                                        usize::from(reader.read_u8()?)
                                    };
                                    let voxel = *palette.get(p_idx).ok_or_else(|| {
                                        StorageError::InvalidFormat(format!(
                                            "palette index {p_idx} out of bounds (len {palette_len})"
                                        ))
                                    })?;
                                    if !voxel.is_air() {
                                        chunk.set(
                                            (bx << 3) + lx,
                                            (by << 3) + ly,
                                            (bz << 3) + lz,
                                            voxel,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    other => {
                        return Err(StorageError::InvalidFormat(format!(
                            "unknown brick tag {other}"
                        )));
                    }
                }
            }
        }
    }

    if reader.remaining() != 0 {
        return Err(StorageError::InvalidFormat(format!(
            "unexpected {} trailing bytes in chunk payload",
            reader.remaining()
        )));
    }

    Ok(chunk)
}

/// Encodes a [`Chunk64`] into compact binary brick format with `VOXR` magic, format version,
/// chunk coordinates, and LZ4 compression.
pub fn encode_chunk(pos: ChunkPos, chunk: &Chunk64) -> Vec<u8> {
    let payload = encode_brick_payload(chunk);
    let compressed = compress_block(&payload);
    let mut out = Vec::with_capacity(CHUNK_HEADER_LEN + compressed.len());
    out.extend_from_slice(&REGION_MAGIC);
    out.extend_from_slice(&REGION_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&pos.0.x.to_le_bytes());
    out.extend_from_slice(&pos.0.y.to_le_bytes());
    out.extend_from_slice(&pos.0.z.to_le_bytes());
    out.extend_from_slice(&compressed);
    out
}

/// Decodes a [`Chunk64`] previously produced by [`encode_chunk`], enforcing bounded LZ4
/// decompression and rejecting corrupted or truncated buffers without panicking.
pub fn decode_chunk(bytes: &[u8]) -> Result<Chunk64, StorageError> {
    if bytes.len() < CHUNK_HEADER_LEN {
        return Err(StorageError::InvalidFormat(format!(
            "chunk buffer too short ({} bytes)",
            bytes.len()
        )));
    }
    if bytes[0..4] != REGION_MAGIC {
        return Err(StorageError::InvalidFormat(
            "invalid VOXR magic header".to_string(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != REGION_FORMAT_VERSION {
        return Err(StorageError::InvalidFormat(format!(
            "unsupported chunk format version {version}"
        )));
    }

    let cx = i32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]);
    let cy = i32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);
    let cz = i32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    let pos = ChunkPos::new(cx, cy, cz);

    let payload = decompress_block(&bytes[CHUNK_HEADER_LEN..])?;
    decode_brick_payload(pos, &payload)
}

/// Manages delta persistence and multi-dimension packed `16×16` `.voxr` regions for a single
/// saved world directory under `.vox-data/saves/<world>/`.
#[derive(Debug, Clone)]
pub struct WorldStorage {
    world_dir: PathBuf,
    chunks_dir: PathBuf,
    region_index_cache: Arc<Mutex<RegionIndexCache>>,
}

/// Alias matching Vox Engine v4 naming conventions (`WorldStore` == [`WorldStorage`]).
pub type WorldStore = WorldStorage;

impl WorldStorage {
    /// Opens (or initializes) a world directory under `saves_dir/<world_name>`, enforcing
    /// symlink/reparse-point rejection and canonical containment BEFORE creating directories.
    pub fn open(saves_dir: impl AsRef<Path>, world_name: &str) -> Result<Self, StorageError> {
        let valid_name = validate_world_name(world_name)?;
        let saves_dir = saves_dir.as_ref();

        if is_symlink_or_reparse_point(saves_dir) {
            return Err(StorageError::InvalidWorldName(format!(
                "saves directory '{}' is a symlink/reparse point",
                saves_dir.display()
            )));
        }
        fs::create_dir_all(saves_dir)?;
        let canon_saves = fs::canonicalize(saves_dir)?;

        let world_dir = saves_dir.join(valid_name);
        match fs::symlink_metadata(&world_dir) {
            Ok(meta) => {
                if metadata_is_symlink_or_reparse(&meta) || !meta.is_dir() {
                    return Err(StorageError::InvalidWorldName(format!(
                        "refusing to open symlink/reparse point or non-directory '{valid_name}'"
                    )));
                }
                let canon_world = fs::canonicalize(&world_dir)?;
                if canon_world != canon_saves.join(valid_name) {
                    return Err(StorageError::InvalidWorldName(format!(
                        "world path '{valid_name}' escapes saves directory"
                    )));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }

        let chunks_dir = world_dir.join("chunks");
        if is_symlink_or_reparse_point(&chunks_dir) {
            return Err(StorageError::InvalidWorldName(format!(
                "refusing to open symlink/reparse chunks directory for '{valid_name}'"
            )));
        }

        fs::create_dir_all(&chunks_dir)?;

        // Re-verify canonical containment after creation.
        if is_symlink_or_reparse_point(&world_dir)
            || fs::canonicalize(&world_dir)? != canon_saves.join(valid_name)
        {
            return Err(StorageError::InvalidWorldName(format!(
                "world path '{valid_name}' failed post-open canonical containment check"
            )));
        }

        Ok(Self {
            world_dir,
            chunks_dir,
            region_index_cache: Arc::new(Mutex::new(RegionIndexCache::default())),
        })
    }

    /// Creates a handle directly from an existing or target world directory path.
    pub fn from_world_dir(world_dir: impl AsRef<Path>) -> Self {
        let world_dir = world_dir.as_ref().to_path_buf();
        let chunks_dir = world_dir.join("chunks");
        Self {
            world_dir,
            chunks_dir,
            region_index_cache: Arc::new(Mutex::new(RegionIndexCache::default())),
        }
    }

    #[inline]
    pub fn world_dir(&self) -> &Path {
        &self.world_dir
    }

    #[inline]
    pub fn chunks_dir(&self) -> &Path {
        &self.chunks_dir
    }

    #[inline]
    pub fn metadata_path(&self) -> PathBuf {
        self.world_dir.join("world.toml")
    }

    /// Returns `.vox-data/saves/<world>/chunks/c_<x>_<y>_<z>.voxc`.
    #[inline]
    pub fn chunk_path(&self, pos: ChunkPos) -> PathBuf {
        self.chunks_dir
            .join(format!("c_{}_{}_{}.voxc", pos.0.x, pos.0.y, pos.0.z))
    }

    /// Returns `.vox-data/saves/<world>/dimensions/<dim.slug()>/regions`.
    #[inline]
    pub fn dimension_regions_dir(&self, dim: DimensionId) -> PathBuf {
        self.world_dir
            .join("dimensions")
            .join(dim.slug())
            .join("regions")
    }

    /// Returns `.vox-data/saves/<world>/dimensions/<dim.slug()>/regions/r_<rx>_<rz>.voxr`.
    #[inline]
    pub fn region_path(&self, dim: DimensionId, rx: i32, rz: i32) -> PathBuf {
        self.dimension_regions_dir(dim)
            .join(format!("r_{rx}_{rz}.voxr"))
    }

    /// Saves `world.toml` atomically for this world.
    pub fn save_metadata(&self, metadata: &WorldMetadata) -> Result<(), StorageError> {
        fs::create_dir_all(&self.world_dir)?;
        let serialized = toml::to_string_pretty(metadata)?;
        atomic_write_bytes(&self.metadata_path(), serialized.as_bytes())?;
        Ok(())
    }

    /// Loads `world.toml` for this world with a strict `64 KiB` file size cap and
    /// sanitizes all float fields against `NaN`/`±Inf`/out-of-range values.
    pub fn load_metadata(&self) -> Result<WorldMetadata, StorageError> {
        let bytes = read_file_bounded(&self.metadata_path(), MAX_METADATA_FILE_BYTES)?;
        let raw = String::from_utf8(bytes).map_err(|e| {
            StorageError::InvalidFormat(format!("world.toml is not valid UTF-8: {e}"))
        })?;
        let parsed: WorldMetadata = toml::from_str(&raw)?;
        Ok(parsed.sanitized())
    }

    /// Loads `world.toml` if present and valid, otherwise returns default metadata with the
    /// provided fallback name and seed.
    pub fn load_metadata_or_default(&self, fallback_name: &str, fallback_seed: u64) -> WorldMetadata {
        self.load_metadata().unwrap_or_else(|_| WorldMetadata {
            name: fallback_name.to_string(),
            seed: fallback_seed,
            ..WorldMetadata::default()
        })
    }

    /// Persists a player-modified `Chunk64` delta to legacy `chunks/c_<x>_<y>_<z>.voxc` atomically.
    pub fn save_chunk_delta(&self, pos: ChunkPos, chunk: &Chunk64) -> Result<(), StorageError> {
        fs::create_dir_all(&self.chunks_dir)?;
        let encoded = encode_chunk(pos, chunk);
        atomic_write_bytes(&self.chunk_path(pos), &encoded)?;
        Ok(())
    }

    /// Loads a legacy `Chunk64` delta if present on disk; returns `Ok(None)` if absent.
    pub fn load_chunk_delta(&self, pos: ChunkPos) -> Result<Option<Chunk64>, StorageError> {
        let path = self.chunk_path(pos);
        if !path.exists() {
            return Ok(None);
        }
        let bytes = read_file_bounded(&path, MAX_LEGACY_CHUNK_FILE_BYTES)?;
        let chunk = decode_chunk(&bytes)?;
        if chunk.pos != pos {
            return Err(StorageError::InvalidFormat(format!(
                "chunk coordinate mismatch: expected {:?}, file header has {:?}",
                pos, chunk.pos
            )));
        }
        Ok(Some(chunk))
    }

    /// Saves a single modified `Chunk64` into its dimension's packed `16×16` `.voxr` region container.
    pub fn save_chunk_in_dimension(
        &self,
        dim: DimensionId,
        pos: ChunkPos,
        chunk: &Chunk64,
    ) -> Result<(), StorageError> {
        self.save_chunks_batch_in_dimension(dim, &[(pos, chunk)])
    }

    /// Saves a batch of modified `Chunk64` chunks into their dimension's packed `16×16` `.voxr`
    /// region containers, coalescing updates per region file with atomic writes and invalidating
    /// the bounded in-memory region index cache.
    pub fn save_chunks_batch_in_dimension(
        &self,
        dim: DimensionId,
        chunks: &[(ChunkPos, &Chunk64)],
    ) -> Result<(), StorageError> {
        if chunks.is_empty() {
            return Ok(());
        }

        let regions_dir = self.dimension_regions_dir(dim);
        fs::create_dir_all(&regions_dir)?;

        let mut grouped: BTreeMap<(i32, i32), Vec<(ChunkPos, &Chunk64)>> = BTreeMap::new();
        for &(pos, chunk) in chunks {
            let (rx, rz) = region_coords(pos);
            grouped.entry((rx, rz)).or_default().push((pos, chunk));
        }

        for ((rx, rz), region_updates) in grouped {
            let path = self.region_path(dim, rx, rz);
            upsert_chunks_in_region_file(&path, rx, rz, &region_updates)?;
            let mut cache = self
                .region_index_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.invalidate((dim, rx, rz));
        }

        Ok(())
    }

    /// Loads a `Chunk64` for `dim` from its packed `.voxr` region container using the bounded
    /// in-memory region index cache and a seek-read of ONLY the requested chunk's compressed slice.
    ///
    /// For [`DimensionId::Overworld`], transparently falls back to legacy `chunks/c_*.voxc`
    /// if the chunk is not yet stored in a `.voxr` region file.
    pub fn load_chunk_in_dimension(
        &self,
        dim: DimensionId,
        pos: ChunkPos,
    ) -> Result<Option<Chunk64>, StorageError> {
        let (rx, rz) = region_coords(pos);
        let path = self.region_path(dim, rx, rz);

        match fs::symlink_metadata(&path) {
            Ok(sym_meta) => {
                if metadata_is_symlink_or_reparse(&sym_meta) {
                    return Err(StorageError::InvalidFormat(format!(
                        "refusing to read symlink/reparse region file '{}'",
                        path.display()
                    )));
                }
                if sym_meta.is_file() {
                    let mut file = File::open(&path)?;
                    let meta = file.metadata()?;
                    let file_len = meta.len();
                    if file_len > MAX_REGION_FILE_BYTES as u64 {
                        return Err(StorageError::LimitExceeded(format!(
                            "region file '{}' size ({file_len} B) exceeds MAX_REGION_FILE_BYTES ({MAX_REGION_FILE_BYTES} B)",
                            path.display()
                        )));
                    }
                    let modified = meta.modified().ok();
                    let cache_key = (dim, rx, rz);

                    let entry_opt = {
                        let mut cache = self
                            .region_index_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        cache.get_entry(cache_key, file_len, modified, pos)
                    };

                    let maybe_entry = match entry_opt {
                        Some(found) => found,
                        None => {
                            let entries = parse_region_index_from_file(&mut file, file_len)?;
                            let found = entries
                                .iter()
                                .copied()
                                .find(|e| e.cx == pos.0.x && e.cy == pos.0.y && e.cz == pos.0.z);
                            let mut cache = self
                                .region_index_cache
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            cache.insert(cache_key, file_len, modified, &entries);
                            found
                        }
                    };

                    if let Some(entry) = maybe_entry {
                        let chunk = read_chunk_entry_from_file(&mut file, file_len, entry)?;
                        return Ok(Some(chunk));
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }

        if dim == DimensionId::Overworld {
            return self.load_chunk_delta(pos);
        }

        Ok(None)
    }

    /// Lists all `ChunkPos` coordinates stored across all `.voxr` packed region files for `dim`
    /// by reading ONLY each region's 14-byte header + entry table (never reading chunk payloads).
    pub fn list_region_chunk_positions(&self, dim: DimensionId) -> Result<Vec<ChunkPos>, StorageError> {
        let regions_dir = self.dimension_regions_dir(dim);
        match fs::symlink_metadata(&regions_dir) {
            Ok(meta) => {
                if metadata_is_symlink_or_reparse(&meta) || !meta.is_dir() {
                    return Err(StorageError::InvalidFormat(format!(
                        "regions directory '{}' is a symlink/reparse point or not a directory",
                        regions_dir.display()
                    )));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        }

        let mut positions = Vec::new();
        for entry in fs::read_dir(&regions_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("voxr") {
                continue;
            }
            let Ok(sym_meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata_is_symlink_or_reparse(&sym_meta) || !sym_meta.is_file() {
                continue;
            }
            let mut file = File::open(&path)?;
            let file_len = file.metadata()?.len();
            if file_len > MAX_REGION_FILE_BYTES as u64 {
                return Err(StorageError::LimitExceeded(format!(
                    "region file '{}' size ({file_len} B) exceeds MAX_REGION_FILE_BYTES ({MAX_REGION_FILE_BYTES} B)",
                    path.display()
                )));
            }
            let index = parse_region_index_from_file(&mut file, file_len)?;
            positions.extend(index.into_iter().map(RegionEntry::chunk_pos));
        }

        positions.sort_by_key(|p| (p.0.x, p.0.y, p.0.z));
        positions.dedup();
        Ok(positions)
    }

    /// Migrates all legacy `chunks/c_*.voxc` files into packed `Overworld` `.voxr` regions,
    /// preserving any newer chunk already present in `.voxr` and removing migrated `.voxc` files
    /// only after the atomic region writes succeed. Returns the number of migrated legacy files.
    pub fn migrate_legacy_chunks_to_regions(&self) -> Result<usize, StorageError> {
        let positions = self.list_saved_chunk_positions()?;
        if positions.is_empty() {
            return Ok(0);
        }

        // Check which coordinates are already packed into Overworld `.voxr` regions (header-only!)
        // so we never overwrite newer packed region data with stale legacy `.voxc` files.
        let already_packed: HashSet<ChunkPos> = self
            .list_region_chunk_positions(DimensionId::Overworld)?
            .into_iter()
            .collect();

        let mut to_pack: Vec<(ChunkPos, Chunk64)> = Vec::new();
        for &pos in &positions {
            if already_packed.contains(&pos) {
                continue;
            }
            if let Some(chunk) = self.load_chunk_delta(pos)? {
                to_pack.push((pos, chunk));
            }
        }

        if !to_pack.is_empty() {
            let batch_refs: Vec<(ChunkPos, &Chunk64)> =
                to_pack.iter().map(|(p, c)| (*p, c)).collect();
            self.save_chunks_batch_in_dimension(DimensionId::Overworld, &batch_refs)?;
        }

        // Remove legacy `.voxc` files only after all atomic `.voxr` writes have succeeded.
        for &pos in &positions {
            let legacy_path = self.chunk_path(pos);
            if legacy_path.is_file() && !is_symlink_or_reparse_point(&legacy_path) {
                fs::remove_file(legacy_path)?;
            }
        }

        Ok(positions.len())
    }

    /// Returns `true` if a legacy `.voxc` delta file exists for `pos`.
    pub fn has_chunk_delta(&self, pos: ChunkPos) -> bool {
        let path = self.chunk_path(pos);
        !is_symlink_or_reparse_point(&path) && path.is_file()
    }

    /// Counts all saved chunks across legacy `.voxc` files and packed `.voxr` regions.
    pub fn count_saved_chunks(&self) -> usize {
        let legacy = count_chunk_files(&self.chunks_dir);
        let (packed_chunks, _region_files) = count_packed_regions(&self.world_dir);
        legacy.saturating_add(packed_chunks)
    }

    /// Counts packed `.voxr` region files across all dimensions of this world.
    pub fn count_region_files(&self) -> usize {
        let (_packed_chunks, region_files) = count_packed_regions(&self.world_dir);
        region_files
    }

    /// Clears all cached `.voxr` region header indices in memory so subsequent reads inspect
    /// current disk state cleanly (for example after external file deletion or seed regeneration).
    pub fn clear_region_index_cache(&self) {
        let mut cache = self
            .region_index_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.clear();
    }

    /// Safely removes all saved `.voxr` packed region files across every dimension and all legacy
    /// `.voxc` chunk delta files in this world, and clears the in-memory `region_index_cache`.
    /// Preserves `world.toml` metadata and refuses to traverse symlinks or NTFS reparse points.
    pub fn clear_saved_chunks(&self) -> Result<(), StorageError> {
        self.clear_region_index_cache();

        // 1. Remove legacy `chunks/*.voxc` files safely (rejecting symlinked chunks dir).
        match fs::symlink_metadata(&self.chunks_dir) {
            Ok(meta) => {
                if metadata_is_symlink_or_reparse(&meta) || !meta.is_dir() {
                    return Err(StorageError::InvalidFormat(format!(
                        "refusing to clear chunks inside symlink/reparse or non-directory '{}'",
                        self.chunks_dir.display()
                    )));
                }
                for entry in fs::read_dir(&self.chunks_dir)? {
                    let path = entry?.path();
                    if path.extension().and_then(|s| s.to_str()) != Some("voxc") {
                        continue;
                    }
                    let Ok(file_meta) = fs::symlink_metadata(&path) else {
                        continue;
                    };
                    if metadata_is_symlink_or_reparse(&file_meta) || !file_meta.is_file() {
                        continue;
                    }
                    match fs::remove_file(&path) {
                        Ok(()) => {}
                        Err(e) if e.kind() == ErrorKind::NotFound => {}
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }

        // 2. Remove packed `dimensions/<dim>/regions/*.voxr` files across all dimensions safely.
        let dims_root = self.world_dir.join("dimensions");
        if is_symlink_or_reparse_point(&dims_root) {
            return Err(StorageError::InvalidFormat(format!(
                "refusing to clear regions inside symlink/reparse directory '{}'",
                dims_root.display()
            )));
        }

        for dim in DimensionId::ALL {
            let dim_dir = dims_root.join(dim.slug());
            if is_symlink_or_reparse_point(&dim_dir) {
                return Err(StorageError::InvalidFormat(format!(
                    "refusing to clear regions inside symlink/reparse directory '{}'",
                    dim_dir.display()
                )));
            }
            let regions_dir = self.dimension_regions_dir(dim);
            match fs::symlink_metadata(&regions_dir) {
                Ok(meta) => {
                    if metadata_is_symlink_or_reparse(&meta) || !meta.is_dir() {
                        return Err(StorageError::InvalidFormat(format!(
                            "refusing to clear regions inside symlink/reparse or non-directory '{}'",
                            regions_dir.display()
                        )));
                    }
                    for entry in fs::read_dir(&regions_dir)? {
                        let path = entry?.path();
                        if path.extension().and_then(|s| s.to_str()) != Some("voxr") {
                            continue;
                        }
                        let Ok(file_meta) = fs::symlink_metadata(&path) else {
                            continue;
                        };
                        if metadata_is_symlink_or_reparse(&file_meta) || !file_meta.is_file() {
                            continue;
                        }
                        match fs::remove_file(&path) {
                            Ok(()) => {}
                            Err(e) if e.kind() == ErrorKind::NotFound => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }

        self.clear_region_index_cache();
        Ok(())
    }

    /// Lists all `ChunkPos` coordinates saved as legacy `.voxc` files in this world.
    pub fn list_saved_chunk_positions(&self) -> Result<Vec<ChunkPos>, StorageError> {
        if !self.chunks_dir.exists() || is_symlink_or_reparse_point(&self.chunks_dir) {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.chunks_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("voxc") {
                continue;
            }
            if is_symlink_or_reparse_point(&path) {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && let Some(pos) = parse_chunk_filename_stem(stem)
            {
                out.push(pos);
            }
        }
        out.sort_by_key(|p| (p.0.x, p.0.y, p.0.z));
        Ok(out)
    }

    /// Scans `saves_dir` and returns summaries for all saved worlds (including disk usage in bytes).
    pub fn list_worlds(saves_dir: impl AsRef<Path>) -> Vec<WorldSummary> {
        list_worlds(saves_dir)
    }

    /// Permanently deletes a saved world directory inside `saves_dir`.
    pub fn delete_world(
        saves_dir: impl AsRef<Path>,
        world_name: &str,
    ) -> Result<(), StorageError> {
        delete_world(saves_dir, world_name)
    }
}

/// Lists all saved worlds in `saves_dir`, skipping symlinks/reparse points and invalid folder names,
/// reading sanitized `world.toml`, counting both `.voxr` regions and `.voxc`/packed chunks, and
/// computing exact disk size iteratively without following symlinks.
pub fn list_worlds(saves_dir: impl AsRef<Path>) -> Vec<WorldSummary> {
    let saves_dir = saves_dir.as_ref();
    if is_symlink_or_reparse_point(saves_dir) {
        return Vec::new();
    }
    let Ok(canon_saves) = fs::canonicalize(saves_dir) else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(saves_dir) else {
        return Vec::new();
    };

    let mut summaries = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(sym_meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata_is_symlink_or_reparse(&sym_meta) || !sym_meta.is_dir() {
            continue;
        }
        let Some(folder_name) = path.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
            continue;
        };
        if validate_world_name(&folder_name).is_err() {
            continue;
        }
        let Ok(canon_entry) = fs::canonicalize(&path) else {
            continue;
        };
        if canon_entry != canon_saves.join(&folder_name) {
            continue;
        }

        let storage = WorldStorage::from_world_dir(&path);
        let chunk_file_count = storage.count_saved_chunks();
        let region_file_count = storage.count_region_files();
        let mut metadata = storage.load_metadata().unwrap_or_else(|_| WorldMetadata {
            name: folder_name.clone(),
            modified_chunks: chunk_file_count,
            ..WorldMetadata::default()
        });
        if metadata.modified_chunks == 0 && chunk_file_count > 0 {
            metadata.modified_chunks = chunk_file_count;
        }

        let disk_size_bytes = directory_size_bytes(&path);
        summaries.push(WorldSummary {
            folder_name,
            path,
            metadata,
            disk_size_bytes,
            chunk_file_count,
            region_file_count,
        });
    }

    summaries.sort_by(|a, b| a.folder_name.cmp(&b.folder_name));
    summaries
}

/// Permanently deletes `saves_dir/<world_name>` after validating the world name, rejecting
/// symlinks/NTFS reparse points, and verifying strict canonical containment inside `saves_dir`.
pub fn delete_world(saves_dir: impl AsRef<Path>, world_name: &str) -> Result<(), StorageError> {
    let valid_name = validate_world_name(world_name)?;
    let saves_dir = saves_dir.as_ref();
    if is_symlink_or_reparse_point(saves_dir) {
        return Err(StorageError::InvalidWorldName(format!(
            "refusing to delete inside symlink/reparse saves dir '{}'",
            saves_dir.display()
        )));
    }
    if !saves_dir.exists() {
        return Ok(());
    }
    let canon_saves = fs::canonicalize(saves_dir)?;
    let target = saves_dir.join(valid_name);

    let sym_meta = match fs::symlink_metadata(&target) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    if metadata_is_symlink_or_reparse(&sym_meta) {
        return Err(StorageError::InvalidWorldName(format!(
            "refusing to delete symlink/reparse point '{valid_name}'"
        )));
    }
    if !sym_meta.is_dir() {
        return Err(StorageError::InvalidWorldName(format!(
            "target '{valid_name}' is not a world directory"
        )));
    }

    let canon_target = fs::canonicalize(&target)?;
    if canon_target != canon_saves.join(valid_name) {
        return Err(StorageError::InvalidWorldName(format!(
            "world path '{valid_name}' escapes saves directory"
        )));
    }

    fs::remove_dir_all(&canon_target)?;
    Ok(())
}

fn parse_chunk_filename_stem(stem: &str) -> Option<ChunkPos> {
    let rest = stem.strip_prefix("c_")?;
    let mut parts = rest.split('_');
    let x = parts.next()?.parse::<i32>().ok()?;
    let y = parts.next()?.parse::<i32>().ok()?;
    let z = parts.next()?.parse::<i32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(ChunkPos::new(x, y, z))
}

fn count_chunk_files(chunks_dir: &Path) -> usize {
    if is_symlink_or_reparse_point(chunks_dir) {
        return 0;
    }
    let Ok(entries) = fs::read_dir(chunks_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let p = e.path();
            let Ok(meta) = fs::symlink_metadata(&p) else {
                return false;
            };
            !metadata_is_symlink_or_reparse(&meta)
                && meta.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("voxc")
        })
        .count()
}

/// Counts `(total_indexed_chunks, total_voxr_region_files)` across `<world>/dimensions/*/regions/*.voxr`,
/// skipping any symlinks or NTFS reparse points.
fn count_packed_regions(world_dir: &Path) -> (usize, usize) {
    let dims_dir = world_dir.join("dimensions");
    if is_symlink_or_reparse_point(&dims_dir) {
        return (0, 0);
    }
    let Ok(dim_entries) = fs::read_dir(dims_dir) else {
        return (0, 0);
    };
    let mut total_chunks = 0usize;
    let mut total_regions = 0usize;
    for dim_entry in dim_entries.flatten() {
        let dim_path = dim_entry.path();
        if is_symlink_or_reparse_point(&dim_path) {
            continue;
        }
        let regions_dir = dim_path.join("regions");
        if is_symlink_or_reparse_point(&regions_dir) {
            continue;
        }
        let Ok(reg_entries) = fs::read_dir(regions_dir) else {
            continue;
        };
        for reg_entry in reg_entries.flatten() {
            let p = reg_entry.path();
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if !metadata_is_symlink_or_reparse(&meta)
                && meta.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("voxr")
            {
                total_regions = total_regions.saturating_add(1);
                total_chunks = total_chunks.saturating_add(count_region_entries_in_file(&p));
            }
        }
    }
    (total_chunks, total_regions)
}

/// Iteratively computes the disk size of `root` in bytes without recursion (preventing stack
/// overflow on deeply nested trees) and without descending into symlinks or NTFS reparse points.
fn directory_size_bytes(root: &Path) -> u64 {
    let Ok(root_meta) = fs::symlink_metadata(root) else {
        return 0;
    };
    if metadata_is_symlink_or_reparse(&root_meta) || !root_meta.is_dir() {
        return 0;
    }

    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    let mut visited = 0usize;

    while let Some(dir) = stack.pop() {
        visited += 1;
        if visited > MAX_DIRECTORY_WALK_NODES {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata_is_symlink_or_reparse(&meta) {
                continue;
            }
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                stack.push(path);
            }
        }
    }
    total
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, StorageError> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| StorageError::InvalidFormat("unexpected EOF reading u8".to_string()))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, StorageError> {
        if self.remaining() < 2 {
            return Err(StorageError::InvalidFormat(
                "unexpected EOF reading u16".to_string(),
            ));
        }
        let val = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        Ok(val)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use vox_voxel::CHUNK_SIZE;

    use super::*;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_saves_dir(tag: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "vox_storage_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp saves dir");
        dir
    }

    fn sample_chunk(pos: ChunkPos, mat: VoxelId) -> Chunk64 {
        let mut c = Chunk64::new_empty(pos);
        c.fill_brick(0, 0, 0, mat);
        c.set(17, 23, 41, VoxelId::AMETHYST_CRYSTAL);
        c.set(63, 63, 63, VoxelId::GOLD_TEMPLE_BRICK);
        c
    }

    #[test]
    fn lz4_roundtrip_compresses_repetitive_voxel_data() {
        let raw = vec![1u8; 64 * 64];
        let compressed = compress_block(&raw);
        assert!(compressed.len() < raw.len() / 10);
        let decoded = decompress_block(&compressed).unwrap();
        assert_eq!(decoded, raw);

        // Empty slice roundtrip also works cleanly.
        let empty_comp = compress_block(&[]);
        assert_eq!(decompress_block(&empty_comp).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn world_metadata_save_load_list_and_delete_roundtrip() {
        let saves = temp_saves_dir("meta");
        let storage = WorldStorage::open(&saves, "amber_valley").expect("open world");

        let meta = WorldMetadata {
            name: "Amber Valley".to_string(),
            seed: 987_654_321,
            player_pos: [12.5, 64.0, -38.25],
            player_yaw: 1.25,
            player_pitch: -0.35,
            time_of_day: 16.5,
            walk_mode: true,
            modified_chunks: 3,
            active_dimension: DimensionId::Aetherium,
            weather_kind: WeatherKind::Rain,
        };
        storage.save_metadata(&meta).expect("save world.toml");
        let loaded = storage.load_metadata().expect("load world.toml");
        assert_eq!(loaded, meta);

        // Create a second world and verify listing + disk sizes.
        let storage2 = WorldStorage::open(&saves, "crystal_depths").expect("open second world");
        let meta2 = WorldMetadata {
            name: "Crystal Depths".to_string(),
            seed: 42,
            walk_mode: false,
            ..WorldMetadata::default()
        };
        storage2.save_metadata(&meta2).expect("save second meta");

        let worlds = list_worlds(&saves);
        assert_eq!(worlds.len(), 2);
        assert_eq!(worlds[0].folder_name, "amber_valley");
        assert_eq!(worlds[0].metadata, meta);
        assert!(worlds[0].disk_size_bytes > 0);
        assert_eq!(worlds[1].folder_name, "crystal_depths");
        assert_eq!(worlds[1].metadata, meta2);

        // Delete first world and verify removal; also reject path traversal.
        assert!(delete_world(&saves, "../escape").is_err());
        delete_world(&saves, "amber_valley").expect("delete world");
        let after = list_worlds(&saves);
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].folder_name, "crystal_depths");

        let _ = fs::remove_dir_all(&saves);
    }

    #[test]
    fn legacy_world_toml_without_v4_fields_deserializes_with_defaults() {
        let legacy_toml = r#"
name = "Old Realm"
seed = 1337
player_pos = [1.0, 2.0, 3.0]
player_yaw = 0.0
player_pitch = 0.0
time_of_day = 9.0
walk_mode = true
modified_chunks = 2
"#;
        let parsed: WorldMetadata = toml::from_str(legacy_toml).expect("parse legacy world.toml");
        assert_eq!(parsed.active_dimension, DimensionId::Overworld);
        assert_eq!(parsed.weather_kind, WeatherKind::Clear);
    }

    #[test]
    fn world_metadata_sanitizes_non_finite_floats_and_caps_oversized_toml() {
        let dirty = WorldMetadata {
            player_pos: [f32::NAN, f32::INFINITY, -99_000_000.0],
            player_yaw: f32::NEG_INFINITY,
            player_pitch: 9.0,
            time_of_day: 29.5,
            ..WorldMetadata::default()
        }
        .sanitized();

        let def = WorldMetadata::default();
        assert_eq!(dirty.player_pos[0], def.player_pos[0]);
        assert_eq!(dirty.player_pos[1], def.player_pos[1]);
        assert_eq!(dirty.player_pos[2], -10_000_000.0);
        assert_eq!(dirty.player_yaw, def.player_yaw);
        assert_eq!(dirty.player_pitch, 1.56);
        assert!((dirty.time_of_day - 5.5).abs() < 1e-5);

        let saves = temp_saves_dir("meta_cap");
        let storage = WorldStorage::open(&saves, "safe_meta").expect("open world");

        // NaN/Inf in world.toml gets sanitized automatically by load_metadata().
        let nan_toml = r#"
name = "Corrupted Floats"
seed = 77
player_pos = [nan, inf, -inf]
player_yaw = nan
player_pitch = inf
time_of_day = nan
"#;
        fs::write(storage.metadata_path(), nan_toml).expect("write nan toml");
        let loaded = storage.load_metadata().expect("load sanitized");
        assert!(loaded.player_pos.iter().all(|v| v.is_finite()));
        assert!(loaded.player_yaw.is_finite());
        assert!(loaded.player_pitch.is_finite());
        assert!(loaded.time_of_day.is_finite());

        // Oversized world.toml (> 64 KiB) is rejected cleanly before parsing.
        let huge = format!("name = \"{}\"\n", "a".repeat(MAX_METADATA_FILE_BYTES + 128));
        fs::write(storage.metadata_path(), huge).expect("write huge toml");
        assert!(matches!(
            storage.load_metadata(),
            Err(StorageError::LimitExceeded(_))
        ));

        let _ = fs::remove_dir_all(&saves);
    }

    #[test]
    fn chunk64_delta_save_and_load_preserves_every_voxel_bit_for_bit() {
        let saves = temp_saves_dir("chunk_parity");
        let storage = WorldStorage::open(&saves, "parity_world").expect("open world");
        let pos = ChunkPos::new(-3, 1, 7);

        let mut original = Chunk64::new_empty(pos);
        for by in 0..3 {
            for bz in 0..8 {
                for bx in 0..8 {
                    original.fill_brick(bx, by, bz, VoxelId::STONE);
                }
            }
        }
        let materials = VoxelId::ALL_PLACEABLE;
        for y in 24..40 {
            for z in 0..24 {
                for x in 0..24 {
                    if (x + y + z) % 3 == 0 {
                        let mat = materials[(x * 7 + y * 13 + z * 5) % materials.len()];
                        original.set(x, y, z, mat);
                    }
                }
            }
        }
        original.set(2, 2, 2, VoxelId::AIR);
        original.set(3, 2, 2, VoxelId::GLOW_MUSHROOM_CYAN);
        for idx in 0..300usize {
            let lx = idx & 7;
            let lz = (idx >> 3) & 7;
            let ly = (idx >> 6) & 7;
            original.set(56 + lx, 56 + ly, 56 + lz, VoxelId((idx + 1) as u16));
        }

        assert!(
            storage
                .load_chunk_delta(ChunkPos::new(99, 0, 0))
                .expect("missing chunk query")
                .is_none()
        );

        storage
            .save_chunk_delta(pos, &original)
            .expect("save chunk delta");
        assert!(storage.has_chunk_delta(pos));
        assert_eq!(storage.count_saved_chunks(), 1);
        assert_eq!(
            storage.list_saved_chunk_positions().expect("list positions"),
            vec![pos]
        );

        let expected_path = storage.chunks_dir().join("c_-3_1_7.voxc");
        assert!(expected_path.is_file());
        let raw_bytes = fs::read(&expected_path).expect("read .voxc");
        assert_eq!(&raw_bytes[0..4], &REGION_MAGIC);

        let loaded = storage
            .load_chunk_delta(pos)
            .expect("load chunk delta")
            .expect("chunk must exist");
        assert_eq!(loaded.pos, original.pos);
        assert_eq!(loaded.brick_occupancy, original.brick_occupancy);

        for y in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    assert_eq!(
                        loaded.get(x, y, z),
                        original.get(x, y, z),
                        "voxel mismatch at ({x}, {y}, {z})"
                    );
                }
            }
        }

        let _ = fs::remove_dir_all(&saves);
    }

    #[test]
    fn corrupt_chunk_header_returns_error() {
        assert!(decode_chunk(b"NOPE").is_err());
        let mut bad_ver = Vec::from(REGION_MAGIC);
        bad_ver.extend_from_slice(&99u16.to_le_bytes());
        bad_ver.extend_from_slice(&[0u8; 16]);
        assert!(decode_chunk(&bad_ver).is_err());
    }

    #[test]
    fn crc32_checksum_matches_standard_ieee_vector() {
        assert_eq!(checksum_crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(checksum_crc32(b"VOXR"), checksum_crc32(b"VOXR"));
        assert_ne!(checksum_crc32(b"VOXR"), checksum_crc32(b"VOXC"));
    }

    #[test]
    fn security_rejects_lz4_zip_bomb_in_o1_without_allocation() {
        let mut zip_bomb = Vec::new();
        zip_bomb.extend_from_slice(&(2u32 * 1024 * 1024 * 1024).to_le_bytes());
        zip_bomb.extend_from_slice(&[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77]);

        assert!(matches!(
            decompress_block(&zip_bomb),
            Err(StorageError::LimitExceeded(_))
        ));
        assert!(matches!(
            decompress_block_bounded(&zip_bomb, MAX_CHUNK_UNCOMPRESSED_BYTES),
            Err(StorageError::LimitExceeded(_))
        ));

        let mut chunk_bomb = Vec::new();
        chunk_bomb.extend_from_slice(&REGION_MAGIC);
        chunk_bomb.extend_from_slice(&REGION_FORMAT_VERSION.to_le_bytes());
        chunk_bomb.extend_from_slice(&0i32.to_le_bytes());
        chunk_bomb.extend_from_slice(&0i32.to_le_bytes());
        chunk_bomb.extend_from_slice(&0i32.to_le_bytes());
        chunk_bomb.extend_from_slice(&((MAX_CHUNK_UNCOMPRESSED_BYTES + 1) as u32).to_le_bytes());
        chunk_bomb.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            decode_chunk(&chunk_bomb),
            Err(StorageError::LimitExceeded(_))
        ));
    }

    #[test]
    fn security_rejects_windows_reserved_names_leading_dash_traversal_control_chars_and_overlong() {
        let bad_names = [
            "",
            ".",
            "..",
            "../escape",
            "foo/bar",
            "foo\\bar",
            "-world",
            "--seed",
            "trailing_dot.",
            "trailing_space ",
            " leading_space",
            "ctrl\x07bell",
            "line\nbreak",
            "null\0byte",
            "CON",
            "con",
            "PrN",
            "aux.txt",
            "nul.txt",
            "NUL.tar.gz",
            "CON .txt",
            "com0",
            "COM0.vox",
            "com1",
            "COM9.vox",
            "lpt0",
            "LPT0.save",
            "lpt1",
            "LPT9.save",
            &"x".repeat(65),
        ];

        for name in bad_names {
            assert!(
                validate_world_name(name).is_err(),
                "expected validate_world_name to reject {name:?}"
            );
            let sanitized = sanitize_world_name(name);
            assert!(
                validate_world_name(&sanitized).is_ok(),
                "sanitize_world_name({name:?}) -> {sanitized:?} failed validation"
            );
        }

        assert_eq!(validate_world_name("amber_valley").unwrap(), "amber_valley");
        assert_eq!(validate_world_name("ConsoleWorld").unwrap(), "ConsoleWorld");
        assert_eq!(validate_world_name("My World 2026").unwrap(), "My World 2026");
    }

    #[test]
    fn multi_dimension_packed_regions_roundtrip_legacy_fallback_and_migration() {
        let saves = temp_saves_dir("regions");
        let store = WorldStore::open(&saves, "multidim_world").expect("open store");

        let ow_pos = ChunkPos::new(-1, 0, -17); // region (-1, -2)
        let ow_pos2 = ChunkPos::new(-15, 1, -18); // same region (-1, -2)
        let ae_pos = ChunkPos::new(16, 2, 0); // region (1, 0)
        let um_pos = ChunkPos::new(0, -1, 31); // region (0, 1)

        let ow_chunk = sample_chunk(ow_pos, VoxelId::GRASS);
        let ow_chunk2 = sample_chunk(ow_pos2, VoxelId::STONE_BRICKS);
        let ae_chunk = sample_chunk(ae_pos, VoxelId::AETHER_STONE);
        let um_chunk = sample_chunk(um_pos, VoxelId::UMBRA_BASALT);

        store
            .save_chunks_batch_in_dimension(
                DimensionId::Overworld,
                &[(ow_pos, &ow_chunk), (ow_pos2, &ow_chunk2)],
            )
            .expect("save overworld batch");
        store
            .save_chunk_in_dimension(DimensionId::Aetherium, ae_pos, &ae_chunk)
            .expect("save aetherium chunk");
        store
            .save_chunk_in_dimension(DimensionId::Umbra, um_pos, &um_chunk)
            .expect("save umbra chunk");

        let ow_region_file = store.region_path(DimensionId::Overworld, -1, -2);
        let ae_region_file = store.region_path(DimensionId::Aetherium, 1, 0);
        let um_region_file = store.region_path(DimensionId::Umbra, 0, 1);
        assert!(ow_region_file.is_file());
        assert!(ae_region_file.is_file());
        assert!(um_region_file.is_file());

        // Header-only region position lister returns exact per-dimension coordinates.
        assert_eq!(
            store
                .list_region_chunk_positions(DimensionId::Overworld)
                .expect("list ow"),
            vec![ow_pos2, ow_pos]
        );
        assert_eq!(
            store
                .list_region_chunk_positions(DimensionId::Aetherium)
                .expect("list ae"),
            vec![ae_pos]
        );
        assert_eq!(
            store
                .list_region_chunk_positions(DimensionId::Umbra)
                .expect("list um"),
            vec![um_pos]
        );

        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Aetherium, ow_pos)
                .expect("cross-dim query")
                .is_none()
        );
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Umbra, ae_pos)
                .expect("cross-dim query")
                .is_none()
        );

        let loaded_ow = store
            .load_chunk_in_dimension(DimensionId::Overworld, ow_pos)
            .expect("load ow")
            .expect("present");
        assert_eq!(loaded_ow.get(0, 0, 0), VoxelId::GRASS);
        assert_eq!(loaded_ow.get(17, 23, 41), VoxelId::AMETHYST_CRYSTAL);

        // Second read hits bounded region index cache and still returns exact data.
        let loaded_ow2 = store
            .load_chunk_in_dimension(DimensionId::Overworld, ow_pos2)
            .expect("load ow2")
            .expect("present");
        assert_eq!(loaded_ow2.get(0, 0, 0), VoxelId::STONE_BRICKS);

        // Updating an already-cached chunk invalidates the index cache cleanly.
        let ow_chunk_updated = sample_chunk(ow_pos, VoxelId::OBSIDIAN);
        store
            .save_chunk_in_dimension(DimensionId::Overworld, ow_pos, &ow_chunk_updated)
            .expect("overwrite cached chunk");
        let reloaded_ow = store
            .load_chunk_in_dimension(DimensionId::Overworld, ow_pos)
            .expect("reload updated ow")
            .expect("present");
        assert_eq!(reloaded_ow.get(0, 0, 0), VoxelId::OBSIDIAN);

        let loaded_ae = store
            .load_chunk_in_dimension(DimensionId::Aetherium, ae_pos)
            .expect("load ae")
            .expect("present");
        assert_eq!(loaded_ae.get(0, 0, 0), VoxelId::AETHER_STONE);

        let loaded_um = store
            .load_chunk_in_dimension(DimensionId::Umbra, um_pos)
            .expect("load um")
            .expect("present");
        assert_eq!(loaded_um.get(0, 0, 0), VoxelId::UMBRA_BASALT);

        // Legacy `.voxc` fallback for Overworld only.
        let legacy_pos = ChunkPos::new(5, 0, 5);
        let legacy_chunk = sample_chunk(legacy_pos, VoxelId::COPPER_BLOCK);
        store
            .save_chunk_delta(legacy_pos, &legacy_chunk)
            .expect("save legacy .voxc");

        let fallback = store
            .load_chunk_in_dimension(DimensionId::Overworld, legacy_pos)
            .expect("fallback load")
            .expect("legacy chunk returned via Overworld fallback");
        assert_eq!(fallback.get(0, 0, 0), VoxelId::COPPER_BLOCK);
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Umbra, legacy_pos)
                .expect("non-overworld does not read legacy")
                .is_none()
        );

        let summaries = list_worlds(&saves);
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].region_file_count, 3);
        assert_eq!(summaries[0].chunk_file_count, 5);

        let migrated = store
            .migrate_legacy_chunks_to_regions()
            .expect("migrate legacy chunks");
        assert_eq!(migrated, 1);
        assert!(!store.has_chunk_delta(legacy_pos));
        assert_eq!(store.migrate_legacy_chunks_to_regions().unwrap(), 0);

        let after_mig = store
            .load_chunk_in_dimension(DimensionId::Overworld, legacy_pos)
            .expect("load migrated")
            .expect("still present in .voxr");
        assert_eq!(after_mig.get(0, 0, 0), VoxelId::COPPER_BLOCK);

        let summaries_after = list_worlds(&saves);
        assert_eq!(summaries_after[0].region_file_count, 4);
        assert_eq!(summaries_after[0].chunk_file_count, 5);

        let _ = fs::remove_dir_all(&saves);
    }

    #[test]
    fn region_index_cache_enforces_bounded_lru_cap() {
        let saves = temp_saves_dir("region_cache_cap");
        let store = WorldStore::open(&saves, "cache_world").expect("open store");

        // Create 72 distinct regions (> MAX_CACHED_REGION_INDICES = 64) and load each once.
        let total = MAX_CACHED_REGION_INDICES + 8;
        for i in 0..total {
            let pos = ChunkPos::new((i as i32) * REGION_SIZE_CHUNKS, 0, 0);
            let chunk = sample_chunk(pos, VoxelId::MARBLE);
            store
                .save_chunk_in_dimension(DimensionId::Overworld, pos, &chunk)
                .expect("save region");
        }
        for i in 0..total {
            let pos = ChunkPos::new((i as i32) * REGION_SIZE_CHUNKS, 0, 0);
            let loaded = store
                .load_chunk_in_dimension(DimensionId::Overworld, pos)
                .expect("load region")
                .expect("chunk present");
            assert_eq!(loaded.get(0, 0, 0), VoxelId::MARBLE);
        }

        let cache_len = store
            .region_index_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        assert_eq!(cache_len, MAX_CACHED_REGION_INDICES);

        let listed = store
            .list_region_chunk_positions(DimensionId::Overworld)
            .expect("list all 72 positions");
        assert_eq!(listed.len(), total);

        let _ = fs::remove_dir_all(&saves);
    }

    #[test]
    fn security_rejects_ntfs_junction_or_symlink_escape_in_open_list_and_delete() {
        let root = temp_saves_dir("junction_sec");
        let saves = root.join("saves");
        let victim = root.join("victim_dir");
        fs::create_dir_all(&saves).expect("mkdir saves");
        fs::create_dir_all(&victim).expect("mkdir victim");
        let victim_file = victim.join("precious.txt");
        fs::write(&victim_file, b"do-not-delete").expect("write victim");

        // Also place an invalid-named folder inside saves/ to verify list_worlds skips it.
        fs::create_dir_all(saves.join("-invalid_flag_dir")).expect("mkdir invalid");

        let link_path = saves.join("linked_world");
        let link_created = {
            #[cfg(windows)]
            {
                // Directory junction (`mklink /J`) works without Administrator / Developer Mode on Windows.
                std::process::Command::new("cmd")
                    .args(["/C", "mklink", "/J"])
                    .arg(&link_path)
                    .arg(&victim)
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false)
            }
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&victim, &link_path).is_ok()
            }
        };

        if link_created {
            assert!(is_symlink_or_reparse_point(&link_path));
            assert!(WorldStorage::open(&saves, "linked_world").is_err());
            assert!(delete_world(&saves, "linked_world").is_err());
            // Victim contents MUST remain completely intact!
            assert!(victim_file.is_file());
            // list_worlds MUST skip both the junction and the leading-dash directory.
            assert!(list_worlds(&saves).is_empty());
            // Clean up junction safely before remove_dir_all.
            let _ = fs::remove_dir(&link_path);
        } else {
            // Even if link creation wasn't supported, invalid folder names are skipped.
            assert!(list_worlds(&saves).is_empty());
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn security_rejects_crc32_corruption_truncated_header_and_oob_offsets() {
        let saves = temp_saves_dir("region_security");
        let store = WorldStore::open(&saves, "sec_world").expect("open store");
        let pos = ChunkPos::new(2, 0, 3);
        let chunk = sample_chunk(pos, VoxelId::MARBLE);
        store
            .save_chunk_in_dimension(DimensionId::Overworld, pos, &chunk)
            .expect("save valid region");

        let reg_path = store.region_path(DimensionId::Overworld, 0, 0);
        let valid_bytes = fs::read(&reg_path).expect("read region");

        // 1. Bit-flip inside compressed payload -> CRC32 mismatch error!
        let mut corrupted = valid_bytes.clone();
        let last_idx = corrupted.len() - 1;
        corrupted[last_idx] ^= 0x5A;
        assert!(matches!(
            read_chunk_from_region_bytes(&corrupted, pos),
            Err(StorageError::ChecksumMismatch { .. })
        ));

        // 2. Truncated header -> InvalidFormat error (no panic)
        assert!(matches!(
            parse_region_index(&valid_bytes[..8]),
            Err(StorageError::InvalidFormat(_))
        ));

        // 3. Truncated entry table -> InvalidFormat error
        assert!(matches!(
            parse_region_index(&valid_bytes[..PACKED_REGION_HEADER_BYTES + 10]),
            Err(StorageError::InvalidFormat(_))
        ));

        // 4. Out-of-bounds offset in entry table -> InvalidFormat error
        let mut oob = valid_bytes.clone();
        oob[26..30].copy_from_slice(&999_999u32.to_le_bytes());
        assert!(matches!(
            parse_region_index(&oob),
            Err(StorageError::InvalidFormat(_))
        ));

        // 5. Offset overlapping header/table -> InvalidFormat error
        let mut overlap = valid_bytes.clone();
        overlap[26..30].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            parse_region_index(&overlap),
            Err(StorageError::InvalidFormat(_))
        ));

        // 6. Entry count > MAX_REGION_ENTRIES -> LimitExceeded error
        let mut huge_count = Vec::new();
        huge_count.extend_from_slice(&PACKED_REGION_MAGIC);
        huge_count.extend_from_slice(&PACKED_REGION_VERSION.to_le_bytes());
        huge_count.extend_from_slice(&((MAX_REGION_ENTRIES + 1) as u32).to_le_bytes());
        assert!(matches!(
            parse_region_index(&huge_count),
            Err(StorageError::LimitExceeded(_))
        ));

        // 7. Declared uncompressed_len > MAX_CHUNK_UNCOMPRESSED_BYTES -> LimitExceeded error
        let mut huge_uncomp = valid_bytes.clone();
        huge_uncomp[34..38].copy_from_slice(&((MAX_CHUNK_UNCOMPRESSED_BYTES + 1) as u32).to_le_bytes());
        assert!(matches!(
            parse_region_index(&huge_uncomp),
            Err(StorageError::LimitExceeded(_))
        ));

        let _ = fs::remove_dir_all(&saves);
    }

    #[test]
    fn world_metadata_deserializes_legacy_launcher_start_dimension_alias() {
        let aether_toml = r#"
name = "Sky Citadel"
seed = 2026
start_dimension = "Aetherium"
"#;
        let parsed_ae: WorldMetadata =
            toml::from_str(aether_toml).expect("parse start_dimension=Aetherium");
        assert_eq!(parsed_ae.name, "Sky Citadel");
        assert_eq!(parsed_ae.seed, 2026);
        assert_eq!(parsed_ae.active_dimension, DimensionId::Aetherium);

        let umbra_toml = r#"
name = "Obsidian Vault"
seed = 777
start_dimension = "Umbra"
"#;
        let parsed_um: WorldMetadata =
            toml::from_str(umbra_toml).expect("parse start_dimension=Umbra");
        assert_eq!(parsed_um.active_dimension, DimensionId::Umbra);

        // Canonical `active_dimension` continues to work and roundtrip identically.
        let canonical = toml::to_string_pretty(&parsed_um).expect("serialize metadata");
        assert!(canonical.contains("active_dimension = \"Umbra\""));
        let roundtrip: WorldMetadata =
            toml::from_str(&canonical).expect("roundtrip active_dimension");
        assert_eq!(roundtrip.active_dimension, DimensionId::Umbra);
    }

    #[test]
    fn clear_region_index_cache_and_clear_saved_chunks_invalidate_stale_entries() {
        let saves = temp_saves_dir("clear_cache");
        let store = WorldStore::open(&saves, "regen_world").expect("open store");

        let meta = WorldMetadata {
            name: "Regen World".to_string(),
            seed: 101,
            active_dimension: DimensionId::Aetherium,
            ..WorldMetadata::default()
        };
        store.save_metadata(&meta).expect("save metadata");

        let ow_pos = ChunkPos::new(1, 0, 2);
        let ae_pos = ChunkPos::new(0, 1, 0);
        let um_pos = ChunkPos::new(-1, 0, 1);
        let legacy_pos = ChunkPos::new(4, 0, 4);

        let ow_chunk = sample_chunk(ow_pos, VoxelId::MARBLE);
        let ae_chunk = sample_chunk(ae_pos, VoxelId::AETHER_STONE);
        let um_chunk = sample_chunk(um_pos, VoxelId::UMBRA_BASALT);
        let legacy_chunk = sample_chunk(legacy_pos, VoxelId::COPPER_BLOCK);

        store
            .save_chunk_in_dimension(DimensionId::Overworld, ow_pos, &ow_chunk)
            .expect("save ow");
        store
            .save_chunk_in_dimension(DimensionId::Aetherium, ae_pos, &ae_chunk)
            .expect("save ae");
        store
            .save_chunk_in_dimension(DimensionId::Umbra, um_pos, &um_chunk)
            .expect("save um");
        store
            .save_chunk_delta(legacy_pos, &legacy_chunk)
            .expect("save legacy .voxc");

        // Populate region_index_cache across all 3 dimensions.
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Overworld, ow_pos)
                .expect("load ow")
                .is_some()
        );
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Aetherium, ae_pos)
                .expect("load ae")
                .is_some()
        );
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Umbra, um_pos)
                .expect("load um")
                .is_some()
        );
        assert_eq!(
            store
                .region_index_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            3
        );

        // Direct cache invalidation empties the in-memory index cache cleanly.
        store.clear_region_index_cache();
        assert_eq!(
            store
                .region_index_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            0
        );

        // Reload once to repopulate cache, then clear_saved_chunks() must remove ALL `.voxr` & `.voxc`
        // files AND wipe `region_index_cache` while preserving `world.toml`.
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Overworld, ow_pos)
                .expect("repopulate cache")
                .is_some()
        );
        assert_eq!(
            store
                .region_index_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            1
        );

        store.clear_saved_chunks().expect("clear saved chunks");

        assert_eq!(
            store
                .region_index_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            0
        );
        assert_eq!(store.count_saved_chunks(), 0);
        assert_eq!(store.count_region_files(), 0);
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Overworld, ow_pos)
                .expect("post-clear ow")
                .is_none()
        );
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Aetherium, ae_pos)
                .expect("post-clear ae")
                .is_none()
        );
        assert!(
            store
                .load_chunk_in_dimension(DimensionId::Umbra, um_pos)
                .expect("post-clear um")
                .is_none()
        );
        assert!(
            store
                .load_chunk_delta(legacy_pos)
                .expect("post-clear legacy")
                .is_none()
        );

        // `world.toml` metadata remains intact.
        assert_eq!(store.load_metadata().expect("metadata intact"), meta);

        let _ = fs::remove_dir_all(&saves);
    }
}
