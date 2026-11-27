#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::time::Instant;

use rayon::prelude::*;
use vox_core::{ChunkPos, DimensionId, EngineConfig, WeatherKind, WeatherState, WorldPos};
use vox_ecs::{MobWorld, PlayerTag, Transform, Velocity, World};
use vox_net::{ClientMessage, ServerMessage, decode_message, encode_message};
use vox_storage::{WorldStorage, compress_block};
use vox_voxel::VoxelId;
use vox_worldgen::BaselineGenerator;

fn main() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cfg = EngineConfig::default();
    let generator = BaselineGenerator::new(2026);
    let mut ecs = World::new();
    ecs.spawn((Transform::default(), Velocity::default(), PlayerTag));
    let mobs = MobWorld::with_seed(2026);

    // 1. Benchmark de generación paralela SIMD en las 3 dimensiones (Overworld, Aetherium, Umbra)
    let mut dim_summaries = Vec::with_capacity(DimensionId::COUNT);
    let mut first_chunks = Vec::with_capacity(DimensionId::COUNT);

    for dim in DimensionId::ALL {
        let sample_cy = match dim {
            DimensionId::Overworld => 0,
            DimensionId::Aetherium => 1,
            DimensionId::Umbra => 0,
        };
        let coords: Vec<ChunkPos> = (-1..=1)
            .flat_map(|x| (-1..=1).map(move |z| ChunkPos::new(x, sample_cy, z)))
            .collect();

        let start = Instant::now();
        let chunks: Vec<_> = coords
            .par_iter()
            .map(|&p| generator.generate_chunk_for_dimension(p, dim))
            .collect();
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let total_kb: f64 = chunks.iter().map(|c| c.memory_bytes() as f64 / 1024.0).sum();
        dim_summaries.push(format!(
            "{}: {} chunks en {:.2} ms ({:.1} KB)",
            dim.display_name(),
            chunks.len(),
            elapsed_ms,
            total_kb
        ));
        if let Some(first) = chunks.into_iter().next() {
            first_chunks.push((dim, first));
        }
    }

    // 2. Smoke de almacenamiento empaquetado 16×16 `.voxr` por dimensión (VOXREG02 + CRC32 + LZ4)
    let smoke_dir = std::env::temp_dir().join(format!("vox_server_v4_smoke_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&smoke_dir);
    let mut region_ok_dims = 0usize;
    let mut region_files = 0usize;

    if let Ok(storage) = WorldStorage::open(&smoke_dir, "dedicated_smoke") {
        for (dim, mut chunk) in first_chunks {
            let pos = chunk.pos;
            chunk.set(5, 12, 5, VoxelId::GLOW_RUNE_CYAN);
            if storage.save_chunks_batch_in_dimension(dim, &[(pos, &chunk)]).is_ok()
                && let Ok(Some(reloaded)) = storage.load_chunk_in_dimension(dim, pos)
                && reloaded.get(5, 12, 5) == VoxelId::GLOW_RUNE_CYAN
            {
                region_ok_dims += 1;
            }
        }
        region_files = storage.count_region_files();
    }
    let _ = std::fs::remove_dir_all(&smoke_dir);

    // 3. Smoke de framing compacto `vox-net` (ClientMessage + ServerMessage v4)
    let client_msg = ClientMessage::DimensionChange(DimensionId::Aetherium);
    let server_msg = ServerMessage::WeatherSync(WeatherState {
        kind: WeatherKind::Rain,
        intensity: 0.75,
        wetness: 0.80,
        lightning_flash: 0.0,
        wind_strength: 0.95,
        fog_density: 0.32,
    });
    let edit_msg = ClientMessage::EditVoxel {
        pos: WorldPos::new(12, 68, -4),
        voxel: VoxelId::PORTAL_AETHER_CORE,
    };
    let net_ok = encode_message(&client_msg)
        .and_then(|b| decode_message::<ClientMessage>(&b))
        .is_ok_and(|d| d == client_msg)
        && encode_message(&server_msg)
            .and_then(|b| decode_message::<ServerMessage>(&b))
            .is_ok_and(|d| d == server_msg)
        && encode_message(&edit_msg)
            .and_then(|b| decode_message::<ClientMessage>(&b))
            .is_ok_and(|d| d == edit_msg);
    let net_bytes = encode_message(&server_msg).map(|b| b.len()).unwrap_or(0);

    let sample_payload = vec![1u8; 4096];
    let compressed = compress_block(&sample_payload);

    tracing::info!(
        "Vox Dedicated Server v4 (headless, sin GPU) | Tick {} Hz | ECS: {} | Mobs: {} | {}",
        cfg.tick_rate_hz,
        ecs.len(),
        mobs.active_count(),
        dim_summaries.join(" | ")
    );
    tracing::info!(
        "Vox Server v4 Subsystems | .voxr Regions: {}/3 dims OK ({} files) | vox-net Framing: {} ({} B WeatherSync) | LZ4: {} B -> {} B",
        region_ok_dims,
        region_files,
        if net_ok { "OK" } else { "FAIL" },
        net_bytes,
        sample_payload.len(),
        compressed.len()
    );
}
