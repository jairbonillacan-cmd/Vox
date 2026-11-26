//! Arquitectura Cliente-Servidor desde el Día 1.
//! En modo Singleplayer usa canales en memoria *zero-copy*; en Multijugador
//! intercambiará el transporte a QUIC sin modificar la lógica del cliente ni del servidor.

use crossbeam_channel::{Receiver, Sender, unbounded};
use serde::{Deserialize, Serialize};
use vox_core::{ChunkPos, WorldPos};
use vox_voxel::VoxelId;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ClientMessage {
    Handshake { protocol_version: u32, player_name: String },
    RequestChunk(ChunkPos),
    EditVoxel { pos: WorldPos, voxel: VoxelId },
    Disconnect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ServerMessage {
    Welcome { tick_rate_hz: u32, world_seed: u64 },
    ChunkReady { pos: ChunkPos, non_empty_bricks: u32 },
    VoxelUpdated { pos: WorldPos, voxel: VoxelId },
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
