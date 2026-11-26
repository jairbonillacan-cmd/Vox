//! Fast infinite asynchronous `ChunkStreamer` powered by `rayon` worker threads
//! and `crossbeam_channel`:
//! - Instant startup via parallel sync core (`sync_core_radius = 2`, <150 ms).
//! - Continuous background streaming up to `render_distance_chunks` sorted by
//!   `(distance - frustum_bonus)` so chunks in front of the camera always load first.
//! - Automatic unloading of distant chunks outside `render_distance + unload_margin`.
//! - Early worker-side out-of-range pruning during fast flight and O(1) epoch cancellation
//!   on world reset / biome teleport so stale tasks never waste CPU.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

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

/// Shared live camera bounds so worker threads can drop queued chunks left far behind during fast flight.
struct StreamBounds {
    center_cx: AtomicI32,
    center_cz: AtomicI32,
    unload_radius_sq: AtomicI32,
}

impl StreamBounds {
    fn new(unload_radius: i32) -> Self {
        Self {
            center_cx: AtomicI32::new(0),
            center_cz: AtomicI32::new(0),
            unload_radius_sq: AtomicI32::new(unload_radius * unload_radius),
        }
    }

    #[inline]
    fn update(&self, cx: i32, cz: i32, unload_radius: i32) {
        self.center_cx.store(cx, Ordering::Relaxed);
        self.center_cz.store(cz, Ordering::Relaxed);
        self.unload_radius_sq
            .store(unload_radius * unload_radius, Ordering::Relaxed);
    }

    #[inline]
    fn is_within_unload_range(&self, pos: ChunkPos) -> bool {
        let dx = pos.0.x - self.center_cx.load(Ordering::Relaxed);
        let dz = pos.0.z - self.center_cz.load(Ordering::Relaxed);
        let r_sq = self.unload_radius_sq.load(Ordering::Relaxed);
        dx * dx + dz * dz <= r_sq
    }
}

/// Infinite background chunk streamer backed by a dedicated `rayon` thread pool and `crossbeam_channel`.
pub struct ChunkStreamer {
    generator: Arc<dyn WorldGenerator>,
    config: StreamerConfig,
    pool: rayon::ThreadPool,
    tx: Sender<(u64, ChunkPos, Option<Chunk64>)>,
    rx: Receiver<(u64, ChunkPos, Option<Chunk64>)>,
    epoch: Arc<AtomicU64>,
    bounds: Arc<StreamBounds>,
    loaded: HashSet<ChunkPos>,
    in_flight: HashSet<ChunkPos>,
    /// Reusable scratch buffer to avoid per-frame allocations during candidate discovery.
    candidates_buf: Vec<(f32, ChunkPos)>,
    /// Cached `(center_cx, center_cz, render_distance)` of the last unload pass.
    last_unload_key: Option<(i32, i32, i32)>,
    /// Cached `(center_cx, center_cz, render_distance)` once every chunk in range is loaded/in-flight.
    settled_key: Option<(i32, i32, i32)>,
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
            // Friendly scaling from dual-core laptops (1 worker) up to high-core desktops (max 8).
            match avail {
                0..=2 => 1,
                3..=4 => 2,
                5..=8 => avail - 2,
                _ => (avail - 2).min(8),
            }
        };

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("vox-worldgen-{i}"))
            .build()
            .expect("build rayon chunk streamer thread pool");

        let (tx, rx) = unbounded();
        let unload_r = config.render_distance_chunks + config.unload_margin;

        Self {
            generator,
            config,
            pool,
            tx,
            rx,
            epoch: Arc::new(AtomicU64::new(1)),
            bounds: Arc::new(StreamBounds::new(unload_r)),
            loaded: HashSet::new(),
            in_flight: HashSet::new(),
            candidates_buf: Vec::with_capacity(512),
            last_unload_key: None,
            settled_key: None,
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
        let clamped = render_distance_chunks.clamp(2, 16);
        if self.config.render_distance_chunks != clamped {
            self.config.render_distance_chunks = clamped;
            self.last_unload_key = None;
            self.settled_key = None;
        }
    }

    /// Cancels all in-flight work, clears loaded tracking, and switches to a new world generator
    /// (e.g., on seed regeneration).
    pub fn reset(&mut self, generator: Arc<dyn WorldGenerator>) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.generator = generator;
        self.loaded.clear();
        self.in_flight.clear();
        self.last_unload_key = None;
        self.settled_key = None;
        while self.rx.try_recv().is_ok() {}
    }

    /// Synchronously generates the immediate core around `center_world` (`sync_core_radius`, default 2)
    /// in parallel on the worker pool so the client can render the first playable frame in `<150 ms`.
    pub fn generate_sync_core(&mut self, center_world: Vec3) -> Vec<Chunk64> {
        let center_cx = (center_world.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (center_world.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let r = self.config.sync_core_radius.max(0);
        let unload_r = self.config.render_distance_chunks + self.config.unload_margin;
        self.bounds.update(center_cx, center_cz, unload_r);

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
        self.last_unload_key = None;
        self.settled_key = None;

        chunks
    }

    /// Advances async streaming for the current frame:
    /// 1. Collects up to `max_completed_per_frame` finished chunks from worker threads (0 = unlimited).
    /// 2. Unloads all chunks outside `render_distance_chunks + unload_margin` when the camera cell changes.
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
        let rd = self.config.render_distance_chunks;
        let key = (center_cx, center_cz, rd);
        let current_epoch = self.epoch.load(Ordering::Acquire);
        let unload_radius = rd + self.config.unload_margin;
        let unload_radius_sq = unload_radius * unload_radius;
        self.bounds.update(center_cx, center_cz, unload_radius);

        // 1. Drain completed chunks from background workers (bounded per frame for zero stutter).
        let limit = if max_completed_per_frame == 0 {
            usize::MAX
        } else {
            max_completed_per_frame
        };

        let mut pruned_any_in_flight = false;
        while update.loaded.len() < limit {
            match self.rx.try_recv() {
                Ok((chunk_epoch, pos, maybe_chunk)) => {
                    if chunk_epoch != current_epoch {
                        continue;
                    }
                    self.in_flight.remove(&pos);
                    let Some(chunk) = maybe_chunk else {
                        // Dropped early by worker because camera flew past unload range.
                        pruned_any_in_flight = true;
                        continue;
                    };
                    // Skip if camera moved past unload range while this chunk was generating.
                    let dx = pos.0.x - center_cx;
                    let dz = pos.0.z - center_cz;
                    if dx * dx + dz * dz > unload_radius_sq {
                        pruned_any_in_flight = true;
                        continue;
                    }
                    if self.loaded.insert(pos) {
                        update.loaded.push(chunk);
                    }
                }
                Err(_) => break,
            }
        }
        if pruned_any_in_flight {
            self.settled_key = None;
        }

        // 2. Unload distant chunks beyond `render_distance_chunks + unload_margin`
        //    (only scans `self.loaded` when the camera chunk or render distance changed).
        if self.last_unload_key != Some(key) {
            self.last_unload_key = Some(key);
            self.loaded.retain(|&pos| {
                let dx = pos.0.x - center_cx;
                let dz = pos.0.z - center_cz;
                if dx * dx + dz * dz > unload_radius_sq {
                    update.unloaded.push(pos);
                    false
                } else {
                    true
                }
            });
            if !update.unloaded.is_empty() {
                self.settled_key = None;
            }
        }

        // Fast path: all chunks within render distance at this cell are already loaded/in-flight.
        if self.settled_key == Some(key) {
            return update;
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

        let r = rd.max(1);
        let r_sq = (r as f32 + 0.5) * (r as f32 + 0.5);
        let frustum_bonus = self.config.frustum_bonus;

        self.candidates_buf.clear();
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
                    self.candidates_buf.push((base_priority + y_bias, pos));
                }
            }
        }

        if self.candidates_buf.is_empty() {
            self.settled_key = Some(key);
            return update;
        }

        if self.candidates_buf.len() > available_slots {
            self.candidates_buf
                .select_nth_unstable_by(available_slots, |a, b| a.0.total_cmp(&b.0));
            self.candidates_buf.truncate(available_slots);
        }
        self.candidates_buf
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        for &(_, pos) in &self.candidates_buf {
            self.in_flight.insert(pos);
            let generator = Arc::clone(&self.generator);
            let tx = self.tx.clone();
            let epoch_ref = Arc::clone(&self.epoch);
            let bounds_ref = Arc::clone(&self.bounds);
            let task_epoch = current_epoch;

            self.pool.spawn(move || {
                if epoch_ref.load(Ordering::Relaxed) != task_epoch {
                    return;
                }
                if !bounds_ref.is_within_unload_range(pos) {
                    let _ = tx.send((task_epoch, pos, None));
                    return;
                }
                let chunk = generator.generate_chunk(pos);
                if epoch_ref.load(Ordering::Relaxed) == task_epoch {
                    let _ = tx.send((task_epoch, pos, Some(chunk)));
                }
            });
        }

        update
    }
}
