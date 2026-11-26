#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use rayon::prelude::*;
use std::time::Instant;
use vox_core::{ChunkPos, EngineConfig};
use vox_ecs::{PlayerTag, Transform, Velocity, World};
use vox_storage::compress_block;
use vox_worldgen::{BaselineGenerator, WorldGenerator};

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env().add_directive("info".parse().unwrap()))
        .init();

    let cfg = EngineConfig::default();
    let generator = BaselineGenerator::new(2026);
    let mut ecs = World::new();
    ecs.spawn((Transform::default(), Velocity::default(), PlayerTag));

    // Benchmark rápido de generación paralela de 3×3 chunks 64³ (2.35 millones de voxels)
    let coords: Vec<ChunkPos> = (-1..=1)
        .flat_map(|x| (-1..=1).map(move |z| ChunkPos::new(x, 0, z)))
        .collect();

    let start = Instant::now();
    let chunks: Vec<_> = coords.par_iter().map(|&p| generator.generate_chunk(p)).collect();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let total_kb: f64 = chunks.iter().map(|c| c.memory_bytes() as f64 / 1024.0).sum();

    let sample_payload = vec![1u8; 4096];
    let compressed = compress_block(&sample_payload);

    tracing::info!(
        "Vox Dedicated Server (headless, sin GPU) | Tick {} Hz | Entidades ECS: {} | {} chunks 64³ en {:.2} ms ({:.1} KB RAM) | LZ4: {} B -> {} B",
        cfg.tick_rate_hz,
        ecs.len(),
        chunks.len(),
        elapsed_ms,
        total_kb,
        sample_payload.len(),
        compressed.len()
    );
}
