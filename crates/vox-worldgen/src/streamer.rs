//! Fast infinite asynchronous `ChunkStreamer` powered by `rayon` worker threads
//! and `crossbeam_channel`:
//! - Instant startup via parallel sync core (`sync_core_radius = 2`, <150 ms).
//! - Continuous background streaming up to `render_distance_chunks` sorted by
//!   `(distance - frustum_bonus)` so chunks in front of the camera always load first.
//! - Automatic unloading of distant chunks outside `render_distance + unload_margin`.
//! - Epoch cancellation on world reset / biome teleport so stale tasks drop in O(1).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crossbeam_channel::{Receiver, Sender, unbounded};
use glam::Vec3;
use rayon::prelude::*;
use vox_core::ChunkPos;
use vox_voxel::{CHUNK_SIZE, Chunk64};

use crate::{BaselineGenerator, WorldGenerator};

/// Configuration for `ChunkStreamer`.
#[derive(Debug, Clone)]
pub struct StreamerConfig {
    /// Horizontal chunk radius synchronously generated on boot/teleport (`2` = 5×5×2 = 50 chunks).
    pub sync_core_radius: i32,
    /// Horizontal streaming render distance in chunks (`4..=14`).
    pub render_distance_chunks: i32,
    /// Minimum vertical chunk coordinate (inclusive, default `0` -> y = 0).
    pub min_chunk_y: i32,
    /// Maximum vertical chunk coordinate (inclusive, default `1` -> y = 128).
    pub max_chunk_y: i32,
    /// Maximum concurrent background chunk generation tasks in flight.
    pub max_in_flight: usize,
    /// Priority bonus (in chunk units) applied to chunks directly ahead of camera look direction.
    pub frustum_bonus: f32,
    /// Extra ring margin beyond `render_distance_chunks` before unloading a chunk (default `2`).
    pub unload_margin: i32,
    /// Number of background worker threads (`0` = auto based on CPU cores).
    pub worker_threads: usize,
}

impl Default for StreamerConfig {
    fn default() -> Self {
        Self {
            sync_core_radius: 2,
            render_distance_chunks: 8,
            min_chunk_y: 0,
            max_chunk_y: 1,
            max_in_flight: 24,
            frustum_bonus: 3.5,
            unload_margin: 2,
            worker_threads: 0,
        }
    }
}

/// Per-frame streaming delta returned by [`ChunkStreamer::update`].
#[derive(Debug, Default)]
pub struct StreamUpdate {
    /// Newly generated chunks ready to insert into the world map & mesh.
    pub loaded: Vec<Chunk64>,
    /// Chunk coordinates outside `render_distance + unload_margin` that should be unloaded from CPU & GPU.
    pub unloaded: Vec<ChunkPos>,
}

/// Infinite background chunk streamer backed by a dedicated `rayon` thread pool and `crossbeam_channel`.
pub struct ChunkStreamer {
    generator: Arc<dyn WorldGenerator>,
    config: StreamerConfig,
    pool: rayon::ThreadPool,
    tx: Sender<(u64, Chunk64)>,
    rx: Receiver<(u64, Chunk64)>,
    epoch: Arc<AtomicU64>,
    loaded: HashSet<ChunkPos>,
    in_flight: HashSet<ChunkPos>,
}

impl ChunkStreamer {
    /// Creates a new streamer backed by any `WorldGenerator`.
    pub fn new(generator: Arc<dyn WorldGenerator>, config: StreamerConfig) -> Self {
        let threads = if config.worker_threads > 0 {
            config.worker_threads
        } else {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            // Reserve 1 core for main/render thread while keeping at least 2 workers.
            avail.saturating_sub(1).max(2)
        };

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("vox-worldgen-{i}"))
            .build()
            .expect("build rayon chunk streamer thread pool");

        let (tx, rx) = unbounded();

        Self {
            generator,
            config,
            pool,
            tx,
            rx,
            epoch: Arc::new(AtomicU64::new(1)),
            loaded: HashSet::new(),
            in_flight: HashSet::new(),
        }
    }

    /// Convenience constructor using the upgraded 24-biome [`BaselineGenerator`].
    pub fn with_seed(seed: u64, config: StreamerConfig) -> Self {
        Self::new(Arc::new(BaselineGenerator::new(seed)), config)
    }

    #[inline]
    pub fn config(&self) -> &StreamerConfig {
        &self.config
    }

    #[inline]
    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    #[inline]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    #[inline]
    pub fn is_loaded(&self, pos: ChunkPos) -> bool {
        self.loaded.contains(&pos)
    }

    /// Updates horizontal render distance dynamically (e.g., from in-game ESC Settings).
    pub fn set_render_distance(&mut self, render_distance_chunks: i32) {
        self.config.render_distance_chunks = render_distance_chunks.clamp(2, 16);
    }

    /// Cancels all in-flight work, clears loaded tracking, and switches to a new world generator
    /// (e.g., on seed regeneration).
    pub fn reset(&mut self, generator: Arc<dyn WorldGenerator>) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.generator = generator;
        self.loaded.clear();
        self.in_flight.clear();
        while self.rx.try_recv().is_ok() {}
    }

    /// Synchronously generates the immediate core around `center_world` (`sync_core_radius`, default 2)
    /// in parallel on the worker pool so the client can render the first playable frame in `<150 ms`.
    pub fn generate_sync_core(&mut self, center_world: Vec3) -> Vec<Chunk64> {
        let center_cx = (center_world.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (center_world.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let r = self.config.sync_core_radius.max(0);

        let mut coords = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                for cy in self.config.min_chunk_y..=self.config.max_chunk_y {
                    let pos = ChunkPos::new(center_cx + dx, cy, center_cz + dz);
                    if !self.loaded.contains(&pos) {
                        coords.push(pos);
                    }
                }
            }
        }

        // Order nearest-first before returning so caller meshes center chunks immediately.
        coords.sort_by_key(|p| {
            let dx = p.0.x - center_cx;
            let dz = p.0.z - center_cz;
            (dx * dx + dz * dz, p.0.y)
        });

        let generator = Arc::clone(&self.generator);
        let chunks: Vec<Chunk64> = self.pool.install(|| {
            coords
                .par_iter()
                .map(|&pos| generator.generate_chunk(pos))
                .collect()
        });

        for c in &chunks {
            self.in_flight.remove(&c.pos);
            self.loaded.insert(c.pos);
        }

        chunks
    }

    /// Advances async streaming for the current frame:
    /// 1. Collects up to `max_completed_per_frame` finished chunks from worker threads (0 = unlimited).
    /// 2. Unloads all chunks outside `render_distance_chunks + unload_margin`.
    /// 3. Dispatches the highest-priority missing chunks sorted by `(distance - frustum_bonus)`.
    pub fn update(
        &mut self,
        camera_pos: Vec3,
        camera_forward: Vec3,
        max_completed_per_frame: usize,
    ) -> StreamUpdate {
        let mut update = StreamUpdate::default();

        let center_cx = (camera_pos.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (camera_pos.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let current_epoch = self.epoch.load(Ordering::Acquire);
        let unload_radius = (self.config.render_distance_chunks + self.config.unload_margin) as f32;
        let unload_radius_sq = unload_radius * unload_radius;

        // 1. Drain completed chunks from background workers (bounded per frame for zero stutter).
        let limit = if max_completed_per_frame == 0 {
            usize::MAX
        } else {
            max_completed_per_frame
        };

        while update.loaded.len() < limit {
            match self.rx.try_recv() {
                Ok((chunk_epoch, chunk)) => {
                    if chunk_epoch != current_epoch {
                        continue;
                    }
                    let pos = chunk.pos;
                    self.in_flight.remove(&pos);
                    // Skip if camera already moved far past unload range while this chunk was generating.
                    let dx = (pos.0.x - center_cx) as f32;
                    let dz = (pos.0.z - center_cz) as f32;
                    if dx * dx + dz * dz > unload_radius_sq {
                        continue;
                    }
                    if self.loaded.insert(pos) {
                        update.loaded.push(chunk);
                    }
                }
                Err(_) => break,
            }
        }

        // 2. Unload distant chunks beyond `render_distance_chunks + unload_margin`.
        let mut to_unload = Vec::new();
        for &pos in &self.loaded {
            let dx = (pos.0.x - center_cx) as f32;
            let dz = (pos.0.z - center_cz) as f32;
            if dx * dx + dz * dz > unload_radius_sq {
                to_unload.push(pos);
            }
        }
        for pos in to_unload {
            self.loaded.remove(&pos);
            update.unloaded.push(pos);
        }

        // 3. Schedule highest-priority missing chunks up to `max_in_flight`.
        let available_slots = self.config.max_in_flight.saturating_sub(self.in_flight.len());
        if available_slots == 0 {
            return update;
        }

        let fwd_xz = Vec3::new(camera_forward.x, 0.0, camera_forward.z);
        let fwd_dir = if fwd_xz.length_squared() > 1e-5 {
            fwd_xz.normalize()
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };

        let r = self.config.render_distance_chunks.max(1);
        let r_sq = (r as f32 + 0.5) * (r as f32 + 0.5);
        let frustum_bonus = self.config.frustum_bonus;

        let mut candidates: Vec<(f32, ChunkPos)> = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let d_sq = (dx * dx + dz * dz) as f32;
                if d_sq > r_sq {
                    continue;
                }
                let dist = d_sq.sqrt();
                let align = if dist > 0.01 {
                    ((dx as f32 * fwd_dir.x + dz as f32 * fwd_dir.z) / dist).max(0.0)
                } else {
                    1.0
                };
                // Prioritize chunks directly ahead of camera frustum (`distance - frustum_bonus`).
                let base_priority = dist - frustum_bonus * align;

                for cy in self.config.min_chunk_y..=self.config.max_chunk_y {
                    let pos = ChunkPos::new(center_cx + dx, cy, center_cz + dz);
                    if self.loaded.contains(&pos) || self.in_flight.contains(&pos) {
                        continue;
                    }
                    // Slight preference for lower terrain layer (cy == 0) so ground appears first.
                    let y_bias = (cy - self.config.min_chunk_y) as f32 * 0.15;
                    candidates.push((base_priority + y_bias, pos));
                }
            }
        }

        if candidates.is_empty() {
            return update;
        }

        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        for &(_, pos) in candidates.iter().take(available_slots) {
            self.in_flight.insert(pos);
            let generator = Arc::clone(&self.generator);
            let tx = self.tx.clone();
            let epoch_ref = Arc::clone(&self.epoch);
            let task_epoch = current_epoch;

            self.pool.spawn(move || {
                if epoch_ref.load(Ordering::Relaxed) != task_epoch {
                    return;
                }
                let chunk = generator.generate_chunk(pos);
                if epoch_ref.load(Ordering::Relaxed) == task_epoch {
                    let _ = tx.send((task_epoch, chunk));
                }
            });
        }

        update
    }
}
