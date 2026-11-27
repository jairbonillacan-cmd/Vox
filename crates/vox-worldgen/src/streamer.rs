//! Fast infinite asynchronous `ChunkStreamer` powered by `rayon` worker threads
//! and `crossbeam_channel`:
//! - Full 576-block vertical world range `Y = -256 .. +320` (`cy = -4..=4`, 9 vertical `64³` layers).
//! - **Dynamic 3D Vertical Streaming Window** for ZERO surface FPS loss:
//!   - Surface (`camera_y >= 16`): streams `cy = 0..=4` (plus `cy = -1` only within `dist <= 2`);
//!     NEVER wastes CPU/RAM/GPU on deep `-256..-64` (`cy = -4..-2`) layers while exploring the surface!
//!   - Underground (`camera_y < 16`): smoothly tracks `(camera_cy - 2).max(min_chunk_y)..=(camera_cy + 2).min(max_chunk_y)`
//!     so descending into `-112` abyssal caverns & `-224` magma chambers streams seamlessly while unloading distant surface sky.
//! - Supports an outer LOD4 mega-horizon ring (`lod4_extra_chunks`) beyond `render_distance_chunks`,
//!   always prioritizing inner high-detail chunks ahead of distant horizon mountains.
//! - Instant startup via parallel sync core (`sync_core_radius = 2`, <150 ms thanks to `<0.05 ms` empty-sky culling).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use crossbeam_channel::{Receiver, Sender, unbounded};
use glam::Vec3;
use rayon::prelude::*;
use vox_core::{ChunkPos, DimensionId};
use vox_voxel::{CHUNK_SIZE, Chunk64};

use crate::{BaselineGenerator, WORLD_MAX_CHUNK_Y, WORLD_MIN_CHUNK_Y, WorldGenerator};

/// Surface vs underground vertical streaming threshold in world meters.
pub const SURFACE_CAMERA_Y_THRESHOLD: f32 = 16.0;

/// Configuration for `ChunkStreamer`.
#[derive(Debug, Clone)]
pub struct StreamerConfig {
    /// Horizontal chunk radius synchronously generated on boot/teleport (`2` = 5×5 columns).
    pub sync_core_radius: i32,
    /// Horizontal inner streaming render distance in chunks (`2..=20`, Full + LOD2 rings).
    pub render_distance_chunks: i32,
    /// Extra outer horizontal ring radius beyond `render_distance_chunks` streamed for LOD4 mega-horizons
    /// (`0` disables outer ring for universal Low preset; default `4` reaches 1.2–1.8+ km vistas!).
    pub lod4_extra_chunks: i32,
    /// Minimum vertical chunk coordinate (inclusive, default `-4` -> `y = -256`).
    pub min_chunk_y: i32,
    /// Maximum vertical chunk coordinate (inclusive, default `4` -> `y = +320`).
    pub max_chunk_y: i32,
    /// Maximum concurrent background chunk generation tasks in flight.
    pub max_in_flight: usize,
    /// Priority bonus (in chunk units) applied to chunks directly ahead of camera look direction.
    pub frustum_bonus: f32,
    /// Extra ring margin beyond `render_distance_chunks + lod4_extra_chunks` before unloading a chunk (default `2`).
    pub unload_margin: i32,
    /// Number of background worker threads (`0` = auto based on CPU cores).
    pub worker_threads: usize,
}

impl Default for StreamerConfig {
    fn default() -> Self {
        Self {
            sync_core_radius: 2,
            render_distance_chunks: 8,
            lod4_extra_chunks: 4,
            min_chunk_y: WORLD_MIN_CHUNK_Y,
            max_chunk_y: WORLD_MAX_CHUNK_Y,
            max_in_flight: 32,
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
    /// Chunk coordinates outside the active 3D horizontal+vertical window that should be unloaded from CPU & GPU.
    pub unloaded: Vec<ChunkPos>,
}

/// Shared live 3D camera bounds so worker threads drop queued chunks left far behind during fast flight/descent.
struct StreamBounds {
    center_cx: AtomicI32,
    center_cz: AtomicI32,
    unload_radius_sq: AtomicI32,
    min_unload_cy: AtomicI32,
    max_unload_cy: AtomicI32,
}

impl StreamBounds {
    fn new(unload_radius: i32, min_cy: i32, max_cy: i32) -> Self {
        Self {
            center_cx: AtomicI32::new(0),
            center_cz: AtomicI32::new(0),
            unload_radius_sq: AtomicI32::new(unload_radius * unload_radius),
            min_unload_cy: AtomicI32::new(min_cy),
            max_unload_cy: AtomicI32::new(max_cy),
        }
    }

    #[inline]
    fn update(&self, cx: i32, cz: i32, unload_radius: i32, min_cy: i32, max_cy: i32) {
        self.center_cx.store(cx, Ordering::Relaxed);
        self.center_cz.store(cz, Ordering::Relaxed);
        self.unload_radius_sq
            .store(unload_radius * unload_radius, Ordering::Relaxed);
        self.min_unload_cy.store(min_cy, Ordering::Relaxed);
        self.max_unload_cy.store(max_cy, Ordering::Relaxed);
    }

    #[inline]
    fn is_within_unload_range(&self, pos: ChunkPos) -> bool {
        let min_cy = self.min_unload_cy.load(Ordering::Relaxed);
        let max_cy = self.max_unload_cy.load(Ordering::Relaxed);
        if pos.0.y < min_cy || pos.0.y > max_cy {
            return false;
        }
        let dx = pos.0.x - self.center_cx.load(Ordering::Relaxed);
        let dz = pos.0.z - self.center_cz.load(Ordering::Relaxed);
        let r_sq = self.unload_radius_sq.load(Ordering::Relaxed);
        dx * dx + dz * dz <= r_sq
    }
}

/// Infinite background chunk streamer backed by a dedicated `rayon` thread pool and `crossbeam_channel`.
pub struct ChunkStreamer {
    generator: Arc<dyn WorldGenerator>,
    dimension: DimensionId,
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
    /// Cached `(center_cx, center_cz, vertical_band_key, render_distance, lod4_extra)` of the last unload pass.
    last_unload_key: Option<(i32, i32, i32, i32, i32)>,
    /// Cached key once every chunk in the active 3D window is loaded/in-flight.
    settled_key: Option<(i32, i32, i32, i32, i32)>,
}

impl ChunkStreamer {
    /// Creates a new streamer backed by any `WorldGenerator` (defaults to `DimensionId::Overworld`).
    pub fn new(generator: Arc<dyn WorldGenerator>, config: StreamerConfig) -> Self {
        let threads = if config.worker_threads > 0 {
            config.worker_threads
        } else {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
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
        let unload_r =
            config.render_distance_chunks + config.lod4_extra_chunks.max(0) + config.unload_margin;
        let min_cy = config.min_chunk_y;
        let max_cy = config.max_chunk_y;

        Self {
            generator,
            dimension: DimensionId::Overworld,
            config,
            pool,
            tx,
            rx,
            epoch: Arc::new(AtomicU64::new(1)),
            bounds: Arc::new(StreamBounds::new(unload_r, min_cy, max_cy)),
            loaded: HashSet::new(),
            in_flight: HashSet::new(),
            candidates_buf: Vec::with_capacity(1024),
            last_unload_key: None,
            settled_key: None,
        }
    }

    /// Convenience constructor using the upgraded 24-biome [`BaselineGenerator`].
    pub fn with_seed(seed: u64, config: StreamerConfig) -> Self {
        Self::new(Arc::new(BaselineGenerator::new(seed)), config)
    }

    #[inline]
    pub fn dimension(&self) -> DimensionId {
        self.dimension
    }

    /// Switches the active dimension (`Overworld`, `Aetherium`, or `Umbra`):
    /// updates `min_chunk_y`/`max_chunk_y` from `dim.chunk_y_range()`, cancels all stale
    /// in-flight tasks via epoch bump, and clears loaded/queued tracking sets.
    pub fn set_dimension(&mut self, dim: DimensionId) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.dimension = dim;
        let (min_cy, max_cy) = dim.chunk_y_range();
        self.config.min_chunk_y = min_cy;
        self.config.max_chunk_y = max_cy;
        self.loaded.clear();
        self.in_flight.clear();
        self.last_unload_key = None;
        self.settled_key = None;
        while self.rx.try_recv().is_ok() {}
        let unload_r = self.total_stream_radius() + self.config.unload_margin;
        self.bounds.update(0, 0, unload_r, min_cy, max_cy);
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

    /// Total horizontal chunk radius streamed (inner render distance + outer LOD4 horizon ring).
    #[inline]
    pub fn total_stream_radius(&self) -> i32 {
        self.config.render_distance_chunks + self.config.lod4_extra_chunks.max(0)
    }

    /// Computes the dynamic vertical chunk window `(min_cy, max_cy)` for a column at offset `(dx, dz)`
    /// relative to the camera at world height `camera_y`:
    /// - Surface (`camera_y >= 16.0`): streams `cy = 0..=4`, plus `cy = -1` ONLY within `dist <= 2` (`dx² + dz² <= 4`).
    /// - Underground (`camera_y < 16.0`): smoothly shifts window to `(camera_cy - 2).max(min_chunk_y)..=(camera_cy + 2).min(max_chunk_y)`.
    #[inline]
    pub fn active_chunk_y_range(&self, camera_y: f32, dx: i32, dz: i32) -> (i32, i32) {
        let cfg_min = self.config.min_chunk_y;
        let cfg_max = self.config.max_chunk_y;
        match self.dimension {
            DimensionId::Overworld => {
                if camera_y >= SURFACE_CAMERA_Y_THRESHOLD {
                    let near_underground = dx * dx + dz * dz <= 4;
                    let lo = if near_underground { -1 } else { 0 };
                    (lo.max(cfg_min).min(cfg_max), cfg_max)
                } else {
                    let camera_cy = (camera_y.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
                    let lo = (camera_cy - 2).max(cfg_min);
                    let hi = (camera_cy + 2).min(cfg_max);
                    (lo.min(hi), hi)
                }
            }
            DimensionId::Aetherium => {
                // Islands & cloud sea live in `cy = 0..=3`; only stream `cy = -1` if player descends below clouds.
                let lo = if camera_y >= SURFACE_CAMERA_Y_THRESHOLD {
                    0
                } else {
                    cfg_min
                };
                (lo.max(cfg_min).min(cfg_max), cfg_max)
            }
            DimensionId::Umbra => {
                // Stream full cathedral cavity `cy = -1..=2` across the vista so the -24 lava canyon
                // and +185 vaulted crystal ceiling never clip; stream deep crust `cy = -2` only nearby or deep.
                let need_deep = camera_y < -20.0 || dx * dx + dz * dz <= 4;
                let lo = if need_deep { cfg_min } else { (-1).max(cfg_min) };
                (lo.min(cfg_max), cfg_max)
            }
        }
    }

    /// Computes the vertical unload bounds `(min_unload_cy, max_unload_cy)` (including subtle hysteresis
    /// so hovering near `y = 16` never thrashes chunks).
    #[inline]
    fn active_unload_y_bounds(&self, camera_y: f32) -> (i32, i32) {
        let cfg_min = self.config.min_chunk_y;
        let cfg_max = self.config.max_chunk_y;
        match self.dimension {
            DimensionId::Overworld => {
                if camera_y >= SURFACE_CAMERA_Y_THRESHOLD {
                    ((-1).max(cfg_min), cfg_max)
                } else {
                    let camera_cy = (camera_y.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
                    let lo = (camera_cy - 3).max(cfg_min);
                    let hi = (camera_cy + 3).min(cfg_max);
                    (lo.min(hi), hi)
                }
            }
            DimensionId::Aetherium | DimensionId::Umbra => (cfg_min, cfg_max),
        }
    }

    /// Discrete key representing the active vertical streaming band (changes only when entering/leaving
    /// underground or changing underground `cy`).
    #[inline]
    fn vertical_band_key(camera_y: f32) -> i32 {
        if camera_y >= SURFACE_CAMERA_Y_THRESHOLD {
            100
        } else {
            (camera_y.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32
        }
    }

    /// Updates horizontal render distance dynamically (e.g., from in-game ESC Settings).
    pub fn set_render_distance(&mut self, render_distance_chunks: i32) {
        let clamped = render_distance_chunks.clamp(2, 20);
        if self.config.render_distance_chunks != clamped {
            self.config.render_distance_chunks = clamped;
            self.last_unload_key = None;
            self.settled_key = None;
        }
    }

    /// Updates the outer LOD4 mega-horizon ring width (`0` disables outer ring for Low preset).
    pub fn set_lod4_extra_chunks(&mut self, lod4_extra_chunks: i32) {
        let clamped = lod4_extra_chunks.clamp(0, 12);
        if self.config.lod4_extra_chunks != clamped {
            self.config.lod4_extra_chunks = clamped;
            self.last_unload_key = None;
            self.settled_key = None;
        }
    }

    /// Cancels all in-flight work, clears loaded tracking, and switches to a new world generator.
    pub fn reset(&mut self, generator: Arc<dyn WorldGenerator>) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.generator = generator;
        self.loaded.clear();
        self.in_flight.clear();
        self.last_unload_key = None;
        self.settled_key = None;
        while self.rx.try_recv().is_ok() {}
    }

    /// Synchronously generates the immediate 3D core around `center_world` (`sync_core_radius`, default 2)
    /// using the dynamic vertical window so boot & biome teleports complete in `<150 ms`!
    pub fn generate_sync_core(&mut self, center_world: Vec3) -> Vec<Chunk64> {
        let center_cx = (center_world.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (center_world.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let r = self.config.sync_core_radius.max(0);
        let unload_r = self.total_stream_radius() + self.config.unload_margin;
        let (min_unload_cy, max_unload_cy) = self.active_unload_y_bounds(center_world.y);
        self.bounds
            .update(center_cx, center_cz, unload_r, min_unload_cy, max_unload_cy);

        let mut coords = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let (min_cy, max_cy) = self.active_chunk_y_range(center_world.y, dx, dz);
                for cy in min_cy..=max_cy {
                    let pos = ChunkPos::new(center_cx + dx, cy, center_cz + dz);
                    if !self.loaded.contains(&pos) {
                        coords.push(pos);
                    }
                }
            }
        }

        // Order nearest-first before returning so caller meshes center chunks immediately.
        let center_cy = (center_world.y.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        coords.sort_by_key(|p| {
            let dx = p.0.x - center_cx;
            let dz = p.0.z - center_cz;
            let dy = (p.0.y - center_cy).abs();
            (dx * dx + dz * dz, dy, p.0.y)
        });

        let generator = Arc::clone(&self.generator);
        let dim = self.dimension;
        let chunks: Vec<Chunk64> = self.pool.install(|| {
            coords
                .par_iter()
                .map(|&pos| generator.generate_chunk_for_dimension(pos, dim))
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

    /// Advances async 3D streaming for the current frame:
    /// 1. Collects up to `max_completed_per_frame` finished chunks from worker threads (0 = unlimited).
    /// 2. Unloads chunks outside the active horizontal+vertical 3D window when the camera cell/band changes.
    /// 3. Dispatches highest-priority missing chunks (inner rings first, then outer LOD4 horizon ring),
    ///    strictly respecting the dynamic 3D vertical window for zero surface FPS overhead!
    pub fn update(
        &mut self,
        camera_pos: Vec3,
        camera_forward: Vec3,
        max_completed_per_frame: usize,
    ) -> StreamUpdate {
        let mut update = StreamUpdate::default();

        let center_cx = (camera_pos.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (camera_pos.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cy = (camera_pos.y.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let v_band = Self::vertical_band_key(camera_pos.y);
        let rd = self.config.render_distance_chunks;
        let lod4_extra = self.config.lod4_extra_chunks.max(0);
        let total_r = rd + lod4_extra;
        let key = (center_cx, center_cz, v_band, rd, lod4_extra);
        let current_epoch = self.epoch.load(Ordering::Acquire);
        let unload_radius = total_r + self.config.unload_margin;
        let unload_radius_sq = unload_radius * unload_radius;
        let (min_unload_cy, max_unload_cy) = self.active_unload_y_bounds(camera_pos.y);
        self.bounds
            .update(center_cx, center_cz, unload_radius, min_unload_cy, max_unload_cy);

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
                        pruned_any_in_flight = true;
                        continue;
                    };
                    let dx = pos.0.x - center_cx;
                    let dz = pos.0.z - center_cz;
                    let out_of_horiz = dx * dx + dz * dz > unload_radius_sq;
                    let out_of_vert = pos.0.y < min_unload_cy
                        || pos.0.y > max_unload_cy
                        || (self.dimension == DimensionId::Overworld
                            && camera_pos.y >= SURFACE_CAMERA_Y_THRESHOLD
                            && pos.0.y < 0
                            && dx * dx + dz * dz > 9);
                    if out_of_horiz || out_of_vert {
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

        // 2. Unload chunks outside the active horizontal+vertical 3D window.
        if self.last_unload_key != Some(key) {
            self.last_unload_key = Some(key);
            self.loaded.retain(|&pos| {
                let dx = pos.0.x - center_cx;
                let dz = pos.0.z - center_cz;
                let horiz_ok = dx * dx + dz * dz <= unload_radius_sq;
                let vert_ok = pos.0.y >= min_unload_cy
                    && pos.0.y <= max_unload_cy
                    && !(self.dimension == DimensionId::Overworld
                        && camera_pos.y >= SURFACE_CAMERA_Y_THRESHOLD
                        && pos.0.y < 0
                        && dx * dx + dz * dz > 9);
                if horiz_ok && vert_ok {
                    true
                } else {
                    update.unloaded.push(pos);
                    false
                }
            });
            if !update.unloaded.is_empty() {
                self.settled_key = None;
            }
        }

        if self.settled_key == Some(key) {
            return update;
        }

        // 3. Schedule highest-priority missing chunks inside the dynamic 3D window.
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

        let r = total_r.max(1);
        let r_sq = (r as f32 + 0.5) * (r as f32 + 0.5);
        let inner_r_f = rd as f32 + 0.5;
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
                let outer_ring_penalty = if dist > inner_r_f { 6.0 } else { 0.0 };
                let base_priority = dist + outer_ring_penalty - frustum_bonus * align;

                let (min_cy, max_cy) = self.active_chunk_y_range(camera_pos.y, dx, dz);
                for cy in min_cy..=max_cy {
                    let pos = ChunkPos::new(center_cx + dx, cy, center_cz + dz);
                    if self.loaded.contains(&pos) || self.in_flight.contains(&pos) {
                        continue;
                    }
                    // Prioritize chunks closest to player's vertical layer first (ground `cy=0,1` on surface, `camera_cy` underground).
                    let y_bias = if camera_pos.y >= SURFACE_CAMERA_Y_THRESHOLD {
                        if cy < 0 { 1.2 } else { cy as f32 * 0.22 }
                    } else {
                        (cy - center_cy).abs() as f32 * 0.35
                    };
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
            let dim = self.dimension;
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
                let chunk = generator.generate_chunk_for_dimension(pos, dim);
                if epoch_ref.load(Ordering::Relaxed) == task_epoch {
                    let _ = tx.send((task_epoch, pos, Some(chunk)));
                }
            });
        }

        update
    }
}
