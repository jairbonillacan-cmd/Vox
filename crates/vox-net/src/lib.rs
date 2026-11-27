//! Arquitectura Cliente-Servidor desde el Día 1.
//! En modo Singleplayer usa canales en memoria *zero-copy*; en Multijugador
//! intercambiará el transporte a QUIC sin modificar la lógica del cliente ni del servidor.

use crossbeam_channel::{Receiver, Sender, unbounded};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use vox_core::{ChunkPos, DimensionId, WeatherState, WorldPos};
use vox_voxel::VoxelId;

/// Hard security cap on a single length-prefixed network packet payload (4 MiB).
pub const MAX_PACKET_BYTES: usize = 4 * 1024 * 1024;

/// Length-prefix header size in bytes (little-endian `u32`).
pub const FRAME_HEADER_BYTES: usize = 4;

#[derive(Debug, Error)]
pub enum NetError {
    #[error("packet size {size} bytes exceeds maximum allowed {max} bytes")]
    PacketTooLarge { size: usize, max: usize },
    #[error("truncated packet frame: expected at least {expected} bytes, got {actual}")]
    TruncatedFrame { expected: usize, actual: usize },
    #[error("invalid packet frame: {0}")]
    InvalidFrame(String),
    #[error("packet payload is not valid UTF-8: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),
    #[error("packet serialization error: {0}")]
    Serialize(#[from] ron::Error),
    #[error("packet deserialization error: {0}")]
    Deserialize(#[from] ron::error::SpannedError),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ClientMessage {
    Handshake { protocol_version: u32, player_name: String },
    RequestChunk(ChunkPos),
    EditVoxel { pos: WorldPos, voxel: VoxelId },
    Disconnect,
    DimensionChange(DimensionId),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ServerMessage {
    Welcome { tick_rate_hz: u32, world_seed: u64 },
    ChunkReady { pos: ChunkPos, non_empty_bricks: u32 },
    VoxelUpdated { pos: WorldPos, voxel: VoxelId },
    DimensionChange(DimensionId),
    WeatherSync(WeatherState),
    MobSnapshot { dimension: DimensionId, active_mobs: u16 },
}

pub struct ClientEndpoint {
    pub tx: Sender<ClientMessage>,
    pub rx: Receiver<ServerMessage>,
}

pub struct ServerEndpoint {
    pub tx: Sender<ServerMessage>,
    pub rx: Receiver<ClientMessage>,
}

/// Crea un par cliente-servidor local en memoria para Singleplayer integrado.
pub fn create_local_transport() -> (ClientEndpoint, ServerEndpoint) {
    let (c_tx, s_rx) = unbounded();
    let (s_tx, c_rx) = unbounded();
    (
        ClientEndpoint { tx: c_tx, rx: c_rx },
        ServerEndpoint { tx: s_tx, rx: s_rx },
    )
}

/// Encodes any serializable protocol message into a compact length-prefixed frame:
/// `[payload_len: u32 LE][payload bytes]`, rejecting payloads exceeding [`MAX_PACKET_BYTES`].
pub fn encode_message<T: Serialize>(msg: &T) -> Result<Vec<u8>, NetError> {
    let payload = ron::to_string(msg)?;
    let bytes = payload.as_bytes();
    if bytes.is_empty() {
        return Err(NetError::InvalidFrame("serialized payload is empty".to_string()));
    }
    if bytes.len() > MAX_PACKET_BYTES {
        return Err(NetError::PacketTooLarge {
            size: bytes.len(),
            max: MAX_PACKET_BYTES,
        });
    }
    let len_u32 = u32::try_from(bytes.len()).map_err(|_| NetError::PacketTooLarge {
        size: bytes.len(),
        max: MAX_PACKET_BYTES,
    })?;
    let mut frame = Vec::with_capacity(FRAME_HEADER_BYTES + bytes.len());
    frame.extend_from_slice(&len_u32.to_le_bytes());
    frame.extend_from_slice(bytes);
    Ok(frame)
}

/// Decodes a single length-prefixed frame from the front of `bytes`, returning the decoded
/// message and the total number of bytes consumed (`4 + payload_len`).
/// Never panics on truncated, oversized, or corrupted untrusted bytes.
pub fn decode_message_prefix<T: DeserializeOwned>(bytes: &[u8]) -> Result<(T, usize), NetError> {
    if bytes.len() < FRAME_HEADER_BYTES {
        return Err(NetError::TruncatedFrame {
            expected: FRAME_HEADER_BYTES,
            actual: bytes.len(),
        });
    }
    let payload_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if payload_len == 0 {
        return Err(NetError::InvalidFrame("zero-length packet frame".to_string()));
    }
    if payload_len > MAX_PACKET_BYTES {
        return Err(NetError::PacketTooLarge {
            size: payload_len,
            max: MAX_PACKET_BYTES,
        });
    }
    let total_len = FRAME_HEADER_BYTES
        .checked_add(payload_len)
        .ok_or_else(|| NetError::InvalidFrame("frame length overflow".to_string()))?;
    if bytes.len() < total_len {
        return Err(NetError::TruncatedFrame {
            expected: total_len,
            actual: bytes.len(),
        });
    }
    let payload = &bytes[FRAME_HEADER_BYTES..total_len];
    let text = std::str::from_utf8(payload)?;
    let msg: T = ron::from_str(text)?;
    Ok((msg, total_len))
}

/// Decodes an exact length-prefixed packet frame (rejecting truncated frames, oversized headers,
/// corrupt payloads, and unexpected trailing bytes) without panicking.
pub fn decode_message<T: DeserializeOwned>(frame: &[u8]) -> Result<T, NetError> {
    let (msg, consumed) = decode_message_prefix::<T>(frame)?;
    if consumed != frame.len() {
        return Err(NetError::InvalidFrame(format!(
            "unexpected {} trailing bytes after framed packet",
            frame.len() - consumed
        )));
    }
    Ok(msg)
}

#[cfg(test)]
mod tests {
    use vox_core::WeatherKind;

    use super::*;

    #[test]
    fn framing_roundtrips_all_client_and_server_messages() {
        let client_msgs = vec![
            ClientMessage::Handshake {
                protocol_version: 4,
                player_name: "Explorer".to_string(),
            },
            ClientMessage::RequestChunk(ChunkPos::new(-2, 1, 5)),
            ClientMessage::EditVoxel {
                pos: WorldPos::new(128, 64, -32),
                voxel: VoxelId::PORTAL_AETHER_CORE,
            },
            ClientMessage::DimensionChange(DimensionId::Aetherium),
            ClientMessage::Disconnect,
        ];

        for msg in client_msgs {
            let encoded = encode_message(&msg).expect("encode client message");
            let decoded: ClientMessage = decode_message(&encoded).expect("decode client message");
            assert_eq!(decoded, msg);
        }

        let server_msgs = vec![
            ServerMessage::Welcome {
                tick_rate_hz: 60,
                world_seed: 2026,
            },
            ServerMessage::ChunkReady {
                pos: ChunkPos::new(0, 0, 0),
                non_empty_bricks: 128,
            },
            ServerMessage::VoxelUpdated {
                pos: WorldPos::new(1, 2, 3),
                voxel: VoxelId::UMBRA_CRYSTAL,
            },
            ServerMessage::DimensionChange(DimensionId::Umbra),
            ServerMessage::WeatherSync(WeatherState {
                kind: WeatherKind::Thunderstorm,
                intensity: 0.85,
                wetness: 0.72,
                lightning_flash: 0.4,
                wind_strength: 1.3,
                fog_density: 0.45,
            }),
            ServerMessage::MobSnapshot {
                dimension: DimensionId::Overworld,
                active_mobs: 24,
            },
        ];

        for msg in server_msgs {
            let encoded = encode_message(&msg).expect("encode server message");
            let decoded: ServerMessage = decode_message(&encoded).expect("decode server message");
            assert_eq!(decoded, msg);
        }
    }

    #[test]
    fn framing_rejects_oversized_truncated_and_corrupt_frames_safely() {
        // Empty / short header
        assert!(matches!(
            decode_message::<ClientMessage>(&[]),
            Err(NetError::TruncatedFrame { expected: 4, actual: 0 })
        ));
        assert!(matches!(
            decode_message::<ClientMessage>(&[1, 2]),
            Err(NetError::TruncatedFrame { expected: 4, actual: 2 })
        ));

        // Zero-length payload
        assert!(matches!(
            decode_message::<ClientMessage>(&0u32.to_le_bytes()),
            Err(NetError::InvalidFrame(_))
        ));

        // Oversized header (> MAX_PACKET_BYTES) rejected before allocation
        let huge_len = ((MAX_PACKET_BYTES + 1) as u32).to_le_bytes();
        assert!(matches!(
            decode_message::<ServerMessage>(&huge_len),
            Err(NetError::PacketTooLarge { .. })
        ));
        assert!(matches!(
            decode_message::<ServerMessage>(&u32::MAX.to_le_bytes()),
            Err(NetError::PacketTooLarge { .. })
        ));

        // Truncated body
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&50u32.to_le_bytes());
        trunc.extend_from_slice(b"short");
        assert!(matches!(
            decode_message::<ClientMessage>(&trunc),
            Err(NetError::TruncatedFrame { .. })
        ));

        // Invalid UTF-8 payload
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(&4u32.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
        assert!(matches!(
            decode_message::<ClientMessage>(&bad_utf8),
            Err(NetError::InvalidUtf8(_))
        ));

        // Corrupt RON syntax
        let mut bad_ron = Vec::new();
        let garbage = b"(((not_valid_ron";
        bad_ron.extend_from_slice(&(garbage.len() as u32).to_le_bytes());
        bad_ron.extend_from_slice(garbage);
        assert!(matches!(
            decode_message::<ServerMessage>(&bad_ron),
            Err(NetError::Deserialize(_))
        ));

        // Trailing bytes rejected by strict decode_message, allowed by decode_message_prefix
        let mut frame = encode_message(&ClientMessage::Disconnect).expect("encode");
        let exact_len = frame.len();
        frame.extend_from_slice(b"extra");
        assert!(matches!(
            decode_message::<ClientMessage>(&frame),
            Err(NetError::InvalidFrame(_))
        ));
        let (decoded, consumed) =
            decode_message_prefix::<ClientMessage>(&frame).expect("prefix decode");
        assert_eq!(decoded, ClientMessage::Disconnect);
        assert_eq!(consumed, exact_len);

        // Encoding oversized payload fails cleanly
        let huge_msg = ClientMessage::Handshake {
            protocol_version: 4,
            player_name: "A".repeat(MAX_PACKET_BYTES + 16),
        };
        assert!(matches!(
            encode_message(&huge_msg),
            Err(NetError::PacketTooLarge { .. })
        ));
    }
}
