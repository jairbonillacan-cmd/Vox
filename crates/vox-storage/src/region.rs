//! Packed `16×16` chunk-column binary region container (`VOXREG02`) with CRC32 verification,
//! bounded header-only index parsing, seek-based single-chunk reads, and atomic sibling writes.
//!
//! Layout on disk:
//! `<saves>/<world>/dimensions/<dim.slug()>/regions/r_<rx>_<rz>.voxr`
//! where `rx = cx.div_euclid(16)` and `rz = cz.div_euclid(16)`.
//!
//! Binary layout (all integers little-endian):
//! - Header (14 bytes):
//!   - `[0..8]`: Magic `b"VOXREG02"`
//!   - `[8..10]`: Version `u16` (`2`)
//!   - `[10..14]`: `entry_count: u32` (`<= MAX_REGION_ENTRIES`)
//! - Entry table (`entry_count * 28` bytes):
//!   - `cx: i32`, `cy: i32`, `cz: i32`
//!   - `offset: u32` (byte offset from start of file to compressed chunk payload)
//!   - `compressed_len: u32`
//!   - `uncompressed_len: u32` (`<= MAX_CHUNK_UNCOMPRESSED_BYTES`)
//!   - `crc32: u32` (IEEE CRC32 of the compressed payload slice)
//! - Payload region: concatenated LZ4 size-prepended brick payloads.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use vox_core::{ChunkPos, DimensionId};
use vox_voxel::Chunk64;

use crate::{
    MAX_CHUNK_UNCOMPRESSED_BYTES, MAX_REGION_ENTRIES, MAX_REGION_FILE_BYTES, REGION_SIZE_CHUNKS,
    StorageError, checksum_crc32, compress_block, decode_brick_payload, decompress_block_bounded,
    encode_brick_payload, is_symlink_or_reparse_point,
};

/// 8-byte magic header for packed `16×16` `.voxr` region containers.
pub const PACKED_REGION_MAGIC: [u8; 8] = *b"VOXREG02";
/// Format version for `VOXREG02` region containers.
pub const PACKED_REGION_VERSION: u16 = 2;
/// Fixed header size in bytes: magic (8) + version (2) + entry_count (4).
pub const PACKED_REGION_HEADER_BYTES: usize = 14;
/// Fixed entry table record size in bytes: `cx, cy, cz, offset, compressed_len, uncompressed_len, crc32`.
pub const PACKED_REGION_ENTRY_BYTES: usize = 28;
/// Maximum number of `.voxr` region indices kept in the in-memory LRU cache per [`crate::WorldStorage`].
pub const MAX_CACHED_REGION_INDICES: usize = 64;

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Decoded index entry from a `VOXREG02` region file header table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionEntry {
    pub cx: i32,
    pub cy: i32,
    pub cz: i32,
    pub offset: u32,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
    pub crc32: u32,
}

impl RegionEntry {
    #[inline]
    pub const fn chunk_pos(self) -> ChunkPos {
        ChunkPos::new(self.cx, self.cy, self.cz)
    }
}

/// Maps a chunk coordinate `(cx, cy, cz)` to its `16×16` horizontal region coordinates `(rx, rz)`.
#[inline]
pub const fn region_coords(pos: ChunkPos) -> (i32, i32) {
    (
        pos.0.x.div_euclid(REGION_SIZE_CHUNKS),
        pos.0.z.div_euclid(REGION_SIZE_CHUNKS),
    )
}

#[derive(Debug)]
struct CachedRegionIndex {
    file_len: u64,
    modified: Option<SystemTime>,
    entries: HashMap<(i32, i32, i32), RegionEntry>,
    last_used: u64,
}

/// Bounded LRU cache of parsed `VOXREG02` region entry tables (at most [`MAX_CACHED_REGION_INDICES`] entries).
#[derive(Debug, Default)]
pub(crate) struct RegionIndexCache {
    clock: u64,
    regions: HashMap<(DimensionId, i32, i32), CachedRegionIndex>,
}

impl RegionIndexCache {
    pub(crate) fn get_entry(
        &mut self,
        key: (DimensionId, i32, i32),
        file_len: u64,
        modified: Option<SystemTime>,
        pos: ChunkPos,
    ) -> Option<Option<RegionEntry>> {
        let cached = self.regions.get_mut(&key)?;
        if cached.file_len != file_len || cached.modified != modified {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        cached.last_used = self.clock;
        Some(cached.entries.get(&(pos.0.x, pos.0.y, pos.0.z)).copied())
    }

    pub(crate) fn insert(
        &mut self,
        key: (DimensionId, i32, i32),
        file_len: u64,
        modified: Option<SystemTime>,
        entries: &[RegionEntry],
    ) {
        if !self.regions.contains_key(&key)
            && self.regions.len() >= MAX_CACHED_REGION_INDICES
            && let Some((&evict_key, _)) = self.regions.iter().min_by_key(|(_, v)| v.last_used)
        {
            self.regions.remove(&evict_key);
        }

        let mut map = HashMap::with_capacity(entries.len());
        for &entry in entries {
            map.insert((entry.cx, entry.cy, entry.cz), entry);
        }
        self.clock = self.clock.wrapping_add(1);
        self.regions.insert(
            key,
            CachedRegionIndex {
                file_len,
                modified,
                entries: map,
                last_used: self.clock,
            },
        );
    }

    pub(crate) fn invalidate(&mut self, key: (DimensionId, i32, i32)) {
        self.regions.remove(&key);
    }

    pub(crate) fn clear(&mut self) {
        self.regions.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.regions.len()
    }
}

/// Reads a file into memory with a strict byte ceiling, checking symlink/reparse status,
/// metadata length, and a bounded reader.
pub(crate) fn read_file_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>, StorageError> {
    if is_symlink_or_reparse_point(path) {
        return Err(StorageError::InvalidFormat(format!(
            "refusing to read symlink/reparse point '{}'",
            path.display()
        )));
    }
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(StorageError::InvalidFormat(format!(
            "path '{}' is not a regular file",
            path.display()
        )));
    }
    let meta_len = meta.len();
    if meta_len > max_bytes as u64 {
        return Err(StorageError::LimitExceeded(format!(
            "file '{}' size ({meta_len} B) exceeds limit ({max_bytes} B)",
            path.display()
        )));
    }
    let cap = (meta_len as usize).min(max_bytes);
    let mut buf = Vec::with_capacity(cap);
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(StorageError::LimitExceeded(format!(
            "file '{}' exceeded limit ({max_bytes} B) during read",
            path.display()
        )));
    }
    Ok(buf)
}

/// Atomically writes `bytes` to `target_path` using a unique sibling temporary file,
/// `sync_all`, and rename/replace so interrupted writes never corrupt existing data.
pub(crate) fn atomic_write_bytes(target_path: &Path, bytes: &[u8]) -> Result<(), StorageError> {
    let parent = target_path.parent().ok_or_else(|| {
        StorageError::InvalidFormat(format!(
            "cannot resolve parent directory for '{}'",
            target_path.display()
        ))
    })?;
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)?;
    }
    if is_symlink_or_reparse_point(target_path) {
        return Err(StorageError::InvalidFormat(format!(
            "refusing to overwrite symlink/reparse point '{}'",
            target_path.display()
        )));
    }

    let file_name = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("vox_file");
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_result = (|| -> Result<(), StorageError> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, target_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

fn validate_header_and_table_bounds(
    header: &[u8; PACKED_REGION_HEADER_BYTES],
    total_file_len: usize,
) -> Result<(usize, usize, usize), StorageError> {
    if header[0..8] != PACKED_REGION_MAGIC {
        return Err(StorageError::InvalidFormat(
            "invalid VOXREG02 magic header".to_string(),
        ));
    }
    let version = u16::from_le_bytes([header[8], header[9]]);
    if version != PACKED_REGION_VERSION {
        return Err(StorageError::InvalidFormat(format!(
            "unsupported VOXREG02 version {version}"
        )));
    }
    let entry_count = u32::from_le_bytes([header[10], header[11], header[12], header[13]]) as usize;
    if entry_count > MAX_REGION_ENTRIES {
        return Err(StorageError::LimitExceeded(format!(
            "region entry count ({entry_count}) exceeds MAX_REGION_ENTRIES ({MAX_REGION_ENTRIES})"
        )));
    }

    let table_bytes = entry_count
        .checked_mul(PACKED_REGION_ENTRY_BYTES)
        .ok_or_else(|| StorageError::InvalidFormat("entry table size overflow".to_string()))?;
    let table_end = PACKED_REGION_HEADER_BYTES
        .checked_add(table_bytes)
        .ok_or_else(|| StorageError::InvalidFormat("header + table size overflow".to_string()))?;
    if total_file_len < table_end {
        return Err(StorageError::InvalidFormat(format!(
            "truncated VOXREG02 entry table: need {table_end} bytes, got {total_file_len}"
        )));
    }
    Ok((entry_count, table_bytes, table_end))
}

fn parse_entry_table(
    table_slice: &[u8],
    entry_count: usize,
    table_end: usize,
    total_file_len: usize,
) -> Result<Vec<RegionEntry>, StorageError> {
    let mut entries = Vec::with_capacity(entry_count);
    let mut seen_coords = HashSet::with_capacity(entry_count);

    for i in 0..entry_count {
        let base = i * PACKED_REGION_ENTRY_BYTES;
        let rec = &table_slice[base..base + PACKED_REGION_ENTRY_BYTES];
        let cx = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let cy = i32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
        let cz = i32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
        let offset = u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]);
        let compressed_len = u32::from_le_bytes([rec[16], rec[17], rec[18], rec[19]]);
        let uncompressed_len = u32::from_le_bytes([rec[20], rec[21], rec[22], rec[23]]);
        let crc32 = u32::from_le_bytes([rec[24], rec[25], rec[26], rec[27]]);

        if !seen_coords.insert((cx, cy, cz)) {
            return Err(StorageError::InvalidFormat(format!(
                "duplicate chunk coordinate ({cx}, {cy}, {cz}) in region index"
            )));
        }

        let start = offset as usize;
        if start < table_end {
            return Err(StorageError::InvalidFormat(format!(
                "entry ({cx}, {cy}, {cz}) offset {start} overlaps region index table (end {table_end})"
            )));
        }
        let end = start
            .checked_add(compressed_len as usize)
            .ok_or_else(|| StorageError::InvalidFormat("entry payload range overflow".to_string()))?;
        if end > total_file_len {
            return Err(StorageError::InvalidFormat(format!(
                "entry ({cx}, {cy}, {cz}) payload range {start}..{end} exceeds file length {total_file_len}"
            )));
        }
        if (uncompressed_len as usize) > MAX_CHUNK_UNCOMPRESSED_BYTES {
            return Err(StorageError::LimitExceeded(format!(
                "entry ({cx}, {cy}, {cz}) declares {uncompressed_len} uncompressed bytes > {MAX_CHUNK_UNCOMPRESSED_BYTES}"
            )));
        }

        entries.push(RegionEntry {
            cx,
            cy,
            cz,
            offset,
            compressed_len,
            uncompressed_len,
            crc32,
        });
    }

    Ok(entries)
}

/// Parses and strictly validates the header and entry table of a `VOXREG02` region buffer.
/// Never panics on truncated, corrupted, oversized, or maliciously crafted byte slices.
pub fn parse_region_index(bytes: &[u8]) -> Result<Vec<RegionEntry>, StorageError> {
    if bytes.len() > MAX_REGION_FILE_BYTES {
        return Err(StorageError::LimitExceeded(format!(
            "region buffer ({} B) exceeds MAX_REGION_FILE_BYTES ({MAX_REGION_FILE_BYTES} B)",
            bytes.len()
        )));
    }
    if bytes.len() < PACKED_REGION_HEADER_BYTES {
        return Err(StorageError::InvalidFormat(format!(
            "truncated VOXREG02 header ({} bytes)",
            bytes.len()
        )));
    }
    let mut header = [0u8; PACKED_REGION_HEADER_BYTES];
    header.copy_from_slice(&bytes[..PACKED_REGION_HEADER_BYTES]);
    let (entry_count, table_bytes, table_end) =
        validate_header_and_table_bounds(&header, bytes.len())?;
    parse_entry_table(
        &bytes[PACKED_REGION_HEADER_BYTES..PACKED_REGION_HEADER_BYTES + table_bytes],
        entry_count,
        table_end,
        bytes.len(),
    )
}

/// Reads ONLY the 14-byte header + entry table from an open `.voxr` file (never reading chunk payloads).
pub(crate) fn parse_region_index_from_file(
    file: &mut File,
    file_len: u64,
) -> Result<Vec<RegionEntry>, StorageError> {
    if file_len > MAX_REGION_FILE_BYTES as u64 {
        return Err(StorageError::LimitExceeded(format!(
            "region file ({file_len} B) exceeds MAX_REGION_FILE_BYTES ({MAX_REGION_FILE_BYTES} B)"
        )));
    }
    let total_len = file_len as usize;
    if total_len < PACKED_REGION_HEADER_BYTES {
        return Err(StorageError::InvalidFormat(format!(
            "truncated VOXREG02 header ({total_len} bytes)"
        )));
    }

    file.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; PACKED_REGION_HEADER_BYTES];
    file.read_exact(&mut header)?;
    let (entry_count, table_bytes, table_end) =
        validate_header_and_table_bounds(&header, total_len)?;

    let mut table_buf = vec![0u8; table_bytes];
    if table_bytes > 0 {
        file.read_exact(&mut table_buf)?;
    }

    parse_entry_table(&table_buf, entry_count, table_end, total_len)
}

/// Seeks to `entry.offset` in an open `.voxr` file, reads ONLY `entry.compressed_len` bytes,
/// verifies CRC32, performs bounded LZ4 decompression, and decodes the [`Chunk64`].
pub(crate) fn read_chunk_entry_from_file(
    file: &mut File,
    file_len: u64,
    entry: RegionEntry,
) -> Result<Chunk64, StorageError> {
    let start = u64::from(entry.offset);
    let len = entry.compressed_len as usize;
    let end = start
        .checked_add(len as u64)
        .ok_or_else(|| StorageError::InvalidFormat("entry payload offset overflow".to_string()))?;
    if end > file_len || len > MAX_REGION_FILE_BYTES {
        return Err(StorageError::InvalidFormat(format!(
            "entry ({}, {}, {}) payload range {start}..{end} exceeds file length {file_len}",
            entry.cx, entry.cy, entry.cz
        )));
    }

    file.seek(SeekFrom::Start(start))?;
    let mut compressed = vec![0u8; len];
    file.read_exact(&mut compressed)?;

    let actual_crc = checksum_crc32(&compressed);
    if actual_crc != entry.crc32 {
        return Err(StorageError::ChecksumMismatch {
            expected: entry.crc32,
            actual: actual_crc,
        });
    }

    let raw = decompress_block_bounded(&compressed, MAX_CHUNK_UNCOMPRESSED_BYTES)?;
    if raw.len() != entry.uncompressed_len as usize {
        return Err(StorageError::InvalidFormat(format!(
            "decompressed chunk size mismatch: header declared {}, got {}",
            entry.uncompressed_len,
            raw.len()
        )));
    }

    decode_brick_payload(entry.chunk_pos(), &raw)
}

/// Reads and verifies a single [`Chunk64`] from an in-memory `VOXREG02` region byte buffer.
pub fn read_chunk_from_region_bytes(
    bytes: &[u8],
    pos: ChunkPos,
) -> Result<Option<Chunk64>, StorageError> {
    let entries = parse_region_index(bytes)?;
    let Some(entry) = entries
        .into_iter()
        .find(|e| e.cx == pos.0.x && e.cy == pos.0.y && e.cz == pos.0.z)
    else {
        return Ok(None);
    };

    let start = entry.offset as usize;
    let end = start + (entry.compressed_len as usize);
    let compressed = &bytes[start..end];

    let actual_crc = checksum_crc32(compressed);
    if actual_crc != entry.crc32 {
        return Err(StorageError::ChecksumMismatch {
            expected: entry.crc32,
            actual: actual_crc,
        });
    }

    let raw = decompress_block_bounded(compressed, MAX_CHUNK_UNCOMPRESSED_BYTES)?;
    if raw.len() != entry.uncompressed_len as usize {
        return Err(StorageError::InvalidFormat(format!(
            "decompressed chunk size mismatch: header declared {}, got {}",
            entry.uncompressed_len,
            raw.len()
        )));
    }

    let chunk = decode_brick_payload(pos, &raw)?;
    Ok(Some(chunk))
}

/// Reads only the 14-byte `VOXREG02` header of a `.voxr` file to count indexed chunks in O(1).
/// Returns `0` cleanly if the file is missing, a symlink/reparse point, or malformed.
pub(crate) fn count_region_entries_in_file(path: &Path) -> usize {
    if is_symlink_or_reparse_point(path) {
        return 0;
    }
    let Ok(mut file) = File::open(path) else {
        return 0;
    };
    let mut header = [0u8; PACKED_REGION_HEADER_BYTES];
    if file.read_exact(&mut header).is_err() {
        return 0;
    }
    if header[0..8] != PACKED_REGION_MAGIC {
        return 0;
    }
    let version = u16::from_le_bytes([header[8], header[9]]);
    if version != PACKED_REGION_VERSION {
        return 0;
    }
    let count = u32::from_le_bytes([header[10], header[11], header[12], header[13]]) as usize;
    if count > MAX_REGION_ENTRIES {
        return 0;
    }
    count
}

struct StoredRegionChunk {
    compressed: Vec<u8>,
    uncompressed_len: u32,
    crc32: u32,
}

/// Reads, updates, validates, and atomically writes a single `VOXREG02` region file on disk.
pub(crate) fn upsert_chunks_in_region_file(
    region_path: &Path,
    expected_rx: i32,
    expected_rz: i32,
    updates: &[(ChunkPos, &Chunk64)],
) -> Result<(), StorageError> {
    if updates.is_empty() {
        return Ok(());
    }

    let mut entries: BTreeMap<(i32, i32, i32), StoredRegionChunk> = BTreeMap::new();

    // Load & verify existing entries if the region file already exists.
    if region_path.exists() {
        let existing_bytes = read_file_bounded(region_path, MAX_REGION_FILE_BYTES)?;
        let index = parse_region_index(&existing_bytes)?;
        for entry in index {
            let start = entry.offset as usize;
            let end = start + (entry.compressed_len as usize);
            let slice = &existing_bytes[start..end];
            let actual_crc = checksum_crc32(slice);
            if actual_crc != entry.crc32 {
                return Err(StorageError::ChecksumMismatch {
                    expected: entry.crc32,
                    actual: actual_crc,
                });
            }
            entries.insert(
                (entry.cx, entry.cy, entry.cz),
                StoredRegionChunk {
                    compressed: slice.to_vec(),
                    uncompressed_len: entry.uncompressed_len,
                    crc32: entry.crc32,
                },
            );
        }
    }

    // Encode and insert/replace all updated chunks for this region.
    for &(pos, chunk) in updates {
        let (rx, rz) = region_coords(pos);
        if rx != expected_rx || rz != expected_rz {
            return Err(StorageError::InvalidFormat(format!(
                "chunk {:?} belongs to region ({rx}, {rz}), not ({expected_rx}, {expected_rz})",
                pos
            )));
        }
        let raw_payload = encode_brick_payload(chunk);
        if raw_payload.len() > MAX_CHUNK_UNCOMPRESSED_BYTES {
            return Err(StorageError::LimitExceeded(format!(
                "encoded chunk {:?} payload ({} B) exceeds MAX_CHUNK_UNCOMPRESSED_BYTES ({MAX_CHUNK_UNCOMPRESSED_BYTES} B)",
                pos,
                raw_payload.len()
            )));
        }
        let compressed = compress_block(&raw_payload);
        let crc32 = checksum_crc32(&compressed);
        let uncompressed_len = u32::try_from(raw_payload.len()).map_err(|_| {
            StorageError::LimitExceeded("uncompressed chunk length overflow".to_string())
        })?;
        entries.insert(
            (pos.0.x, pos.0.y, pos.0.z),
            StoredRegionChunk {
                compressed,
                uncompressed_len,
                crc32,
            },
        );
    }

    if entries.len() > MAX_REGION_ENTRIES {
        return Err(StorageError::LimitExceeded(format!(
            "region ({expected_rx}, {expected_rz}) entry count ({}) exceeds MAX_REGION_ENTRIES ({MAX_REGION_ENTRIES})",
            entries.len()
        )));
    }

    // Compute exact serialized byte layout and check MAX_REGION_FILE_BYTES before allocating.
    let table_end = PACKED_REGION_HEADER_BYTES
        .checked_add(
            entries
                .len()
                .checked_mul(PACKED_REGION_ENTRY_BYTES)
                .ok_or_else(|| StorageError::LimitExceeded("region table size overflow".to_string()))?,
        )
        .ok_or_else(|| StorageError::LimitExceeded("region header size overflow".to_string()))?;

    let mut total_size = table_end;
    for chunk in entries.values() {
        total_size = total_size
            .checked_add(chunk.compressed.len())
            .ok_or_else(|| StorageError::LimitExceeded("region file size overflow".to_string()))?;
    }
    if total_size > MAX_REGION_FILE_BYTES {
        return Err(StorageError::LimitExceeded(format!(
            "region ({expected_rx}, {expected_rz}) serialized size ({total_size} B) exceeds MAX_REGION_FILE_BYTES ({MAX_REGION_FILE_BYTES} B)"
        )));
    }

    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&PACKED_REGION_MAGIC);
    out.extend_from_slice(&PACKED_REGION_VERSION.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());

    let mut cursor = table_end;
    for (&(cx, cy, cz), data) in &entries {
        let offset_u32 = u32::try_from(cursor).map_err(|_| {
            StorageError::LimitExceeded("region payload offset exceeds u32".to_string())
        })?;
        let comp_len_u32 = u32::try_from(data.compressed.len()).map_err(|_| {
            StorageError::LimitExceeded("compressed chunk length exceeds u32".to_string())
        })?;
        out.extend_from_slice(&cx.to_le_bytes());
        out.extend_from_slice(&cy.to_le_bytes());
        out.extend_from_slice(&cz.to_le_bytes());
        out.extend_from_slice(&offset_u32.to_le_bytes());
        out.extend_from_slice(&comp_len_u32.to_le_bytes());
        out.extend_from_slice(&data.uncompressed_len.to_le_bytes());
        out.extend_from_slice(&data.crc32.to_le_bytes());
        cursor += data.compressed.len();
    }

    for data in entries.values() {
        out.extend_from_slice(&data.compressed);
    }

    atomic_write_bytes(region_path, &out)
}
