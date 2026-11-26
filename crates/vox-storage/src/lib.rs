//! Persistencia binaria de regiones y chunks comprimidos con LZ4 (100% Pure Rust).

use thiserror::Error;

pub const REGION_MAGIC: [u8; 4] = *b"VOXR";
pub const REGION_FORMAT_VERSION: u16 = 1;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("error de descompresión LZ4: {0}")]
    Decompress(#[from] lz4_flex::block::DecompressError),
    #[error("error de E/S: {0}")]
    Io(#[from] std::io::Error),
}

pub fn compress_block(raw: &[u8]) -> Vec<u8> {
    lz4_flex::compress_prepend_size(raw)
}

pub fn decompress_block(compressed: &[u8]) -> Result<Vec<u8>, StorageError> {
    Ok(lz4_flex::decompress_size_prepended(compressed)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_roundtrip_compresses_repetitive_voxel_data() {
        let raw = vec![1u8; 64 * 64];
        let compressed = compress_block(&raw);
        assert!(compressed.len() < raw.len() / 10);
        let decoded = decompress_block(&compressed).unwrap();
        assert_eq!(decoded, raw);
    }
}
