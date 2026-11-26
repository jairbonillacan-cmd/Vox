//! Delta world persistence and LZ4-compressed binary `Chunk64` storage (100% Pure Rust).
//!
//! Layout on disk under `<saves_dir>/<world>/`:
//! - `world.toml`: [`WorldMetadata`] (seed, player transform, time of day, walk mode, modified count)
//! - `chunks/c_<x>_<y>_<z>.voxc`: compact binary brick encoding wrapped in `VOXR` magic + version +
//!   chunk coordinates + `lz4_flex` compression.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use vox_core::ChunkPos;
use vox_voxel::{BRICK_SIZE, BRICKS_PER_AXIS, Brick, Chunk64, VOXELS_PER_BRICK, VoxelId};

pub const REGION_MAGIC: [u8; 4] = *b"VOXR";
pub const REGION_FORMAT_VERSION: u16 = 1;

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

/// Decompresses a slice produced by [`compress_block`].
pub fn decompress_block(compressed: &[u8]) -> Result<Vec<u8>, StorageError> {
    Ok(lz4_flex::decompress_size_prepended(compressed)?)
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
        }
    }
}

/// Summary of a saved world discovered inside `.vox-data/saves/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldSummary {
    pub folder_name: String,
    pub path: PathBuf,
    pub metadata: WorldMetadata,
    pub disk_size_bytes: u64,
    pub chunk_file_count: usize,
}

/// Validates a world folder name against path traversal and illegal filesystem characters.
pub fn validate_world_name(world_name: &str) -> Result<&str, StorageError> {
    let trimmed = world_name.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|', '\0'])
        || trimmed.contains("..")
    {
        return Err(StorageError::InvalidWorldName(world_name.to_string()));
    }
    Ok(trimmed)
}

/// Converts arbitrary user input into a filesystem-safe world directory name.
pub fn sanitize_world_name(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "vox-world".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Encodes a [`Chunk64`] into compact binary brick format with `VOXR` magic, format version,
/// chunk coordinates, and LZ4 compression.
pub fn encode_chunk(pos: ChunkPos, chunk: &Chunk64) -> Vec<u8> {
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

/// Decodes a [`Chunk64`] previously produced by [`encode_chunk`].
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
    let mut reader = ByteReader::new(&payload);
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

/// Manages delta persistence for a single saved world directory under `.vox-data/saves/<world>/`.
#[derive(Debug, Clone)]
pub struct WorldStorage {
    world_dir: PathBuf,
    chunks_dir: PathBuf,
}

impl WorldStorage {
    /// Opens (or initializes) a world directory under `saves_dir/<world_name>`.
    pub fn open(saves_dir: impl AsRef<Path>, world_name: &str) -> Result<Self, StorageError> {
        let valid_name = validate_world_name(world_name)?;
        let world_dir = saves_dir.as_ref().join(valid_name);
        let chunks_dir = world_dir.join("chunks");
        fs::create_dir_all(&chunks_dir)?;
        Ok(Self {
            world_dir,
            chunks_dir,
        })
    }

    /// Creates a handle directly from an existing or target world directory path.
    pub fn from_world_dir(world_dir: impl AsRef<Path>) -> Self {
        let world_dir = world_dir.as_ref().to_path_buf();
        let chunks_dir = world_dir.join("chunks");
        Self {
            world_dir,
            chunks_dir,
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

    /// Saves `world.toml` for this world.
    pub fn save_metadata(&self, metadata: &WorldMetadata) -> Result<(), StorageError> {
        fs::create_dir_all(&self.world_dir)?;
        let serialized = toml::to_string_pretty(metadata)?;
        fs::write(self.metadata_path(), serialized)?;
        Ok(())
    }

    /// Loads `world.toml` for this world.
    pub fn load_metadata(&self) -> Result<WorldMetadata, StorageError> {
        let raw = fs::read_to_string(self.metadata_path())?;
        Ok(toml::from_str(&raw)?)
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

    /// Persists a player-modified `Chunk64` delta to `chunks/c_<x>_<y>_<z>.voxc`.
    pub fn save_chunk_delta(&self, pos: ChunkPos, chunk: &Chunk64) -> Result<(), StorageError> {
        fs::create_dir_all(&self.chunks_dir)?;
        let encoded = encode_chunk(pos, chunk);
        fs::write(self.chunk_path(pos), encoded)?;
        Ok(())
    }

    /// Loads a player-modified `Chunk64` delta if present on disk; returns `Ok(None)` if this
    /// chunk has never been modified.
    pub fn load_chunk_delta(&self, pos: ChunkPos) -> Result<Option<Chunk64>, StorageError> {
        let path = self.chunk_path(pos);
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        let chunk = decode_chunk(&bytes)?;
        if chunk.pos != pos {
            return Err(StorageError::InvalidFormat(format!(
                "chunk coordinate mismatch: expected {:?}, file header has {:?}",
                pos, chunk.pos
            )));
        }
        Ok(Some(chunk))
    }

    /// Returns `true` if a saved delta file exists for `pos`.
    pub fn has_chunk_delta(&self, pos: ChunkPos) -> bool {
        self.chunk_path(pos).is_file()
    }

    /// Counts `.voxc` delta files stored in this world's `chunks/` directory.
    pub fn count_saved_chunks(&self) -> usize {
        count_chunk_files(&self.chunks_dir)
    }

    /// Lists all `ChunkPos` coordinates saved as `.voxc` files in this world.
    pub fn list_saved_chunk_positions(&self) -> Result<Vec<ChunkPos>, StorageError> {
        if !self.chunks_dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.chunks_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("voxc") {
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

/// Lists all saved worlds in `saves_dir`, reading `world.toml` and computing exact disk size in bytes.
pub fn list_worlds(saves_dir: impl AsRef<Path>) -> Vec<WorldSummary> {
    let saves_dir = saves_dir.as_ref();
    let Ok(entries) = fs::read_dir(saves_dir) else {
        return Vec::new();
    };

    let mut summaries = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(folder_name) = path.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
            continue;
        };

        let storage = WorldStorage::from_world_dir(&path);
        let chunk_file_count = storage.count_saved_chunks();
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
        });
    }

    summaries.sort_by(|a, b| a.folder_name.cmp(&b.folder_name));
    summaries
}

/// Permanently deletes `saves_dir/<world_name>` after validating the world name.
pub fn delete_world(saves_dir: impl AsRef<Path>, world_name: &str) -> Result<(), StorageError> {
    let valid_name = validate_world_name(world_name)?;
    let target = saves_dir.as_ref().join(valid_name);
    if target.exists() {
        fs::remove_dir_all(target)?;
    }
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
    let Ok(entries) = fs::read_dir(chunks_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let p = e.path();
            p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("voxc")
        })
        .count()
}

fn directory_size_bytes(root: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(root) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                total = total.saturating_add(directory_size_bytes(&path));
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

    #[test]
    fn lz4_roundtrip_compresses_repetitive_voxel_data() {
        let raw = vec![1u8; 64 * 64];
        let compressed = compress_block(&raw);
        assert!(compressed.len() < raw.len() / 10);
        let decoded = decompress_block(&compressed).unwrap();
        assert_eq!(decoded, raw);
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
    fn chunk64_delta_save_and_load_preserves_every_voxel_bit_for_bit() {
        let saves = temp_saves_dir("chunk_parity");
        let storage = WorldStorage::open(&saves, "parity_world").expect("open world");
        let pos = ChunkPos::new(-3, 1, 7);

        let mut original = Chunk64::new_empty(pos);
        // 1. Uniform solid bricks in lower half.
        for by in 0..3 {
            for bz in 0..8 {
                for bx in 0..8 {
                    original.fill_brick(bx, by, bz, VoxelId::STONE);
                }
            }
        }
        // 2. Detailed mixed bricks with many materials across the 70-material catalog.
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
        // 3. Carve an air pocket inside a previously uniform brick.
        original.set(2, 2, 2, VoxelId::AIR);
        original.set(3, 2, 2, VoxelId::GLOW_MUSHROOM_CYAN);
        // 4. Stress the >256-entry wide-index palette path inside a single brick (brick 7,7,7).
        for idx in 0..300usize {
            let lx = idx & 7;
            let lz = (idx >> 3) & 7;
            let ly = (idx >> 6) & 7;
            original.set(56 + lx, 56 + ly, 56 + lz, VoxelId((idx + 1) as u16));
        }

        // Missing chunk returns Ok(None).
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

        // Verify exact on-disk naming convention and magic header.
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
}
