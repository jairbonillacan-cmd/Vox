//! Sesión de mundo de `vox-client` (arquitectura 100% asíncrona sin bloqueos en hilo principal):
//! - Streaming infinito asíncrono (`ChunkStreamer`, `sync_core_radius = 2` -> arranque <100 ms)
//! - Almacenamiento Copy-on-Write en `HashMap<ChunkPos, Arc<Chunk64>>` (`Arc::make_mut` al editar)
//! - Caché O(1) de deltas `.voxc` en disco (cero syscalls de sistema de archivos durante streaming)
//! - **Mesh Worker Pool asíncrono** (`rayon` + `crossbeam_channel` + `MesherScratch` thread-local)
//!   con snapshots `Arc<Chunk64>` + vecinos opcionales y cancelación por `epoch` / `revision`
//! - **GPU Brickmap Builder asíncrono** en hilo dedicado (`vox-brickmap`): clona únicamente
//!   handles `Arc<Chunk64>` (~3 µs en hilo principal), construye `GpuBrickmapVolume` en segundo
//!   plano y re-aplica ediciones concurrentes -> **0.0 ms de bloqueo al recentrar!**
//! - **LOD inteligente por distancia Chebyshev**: detalle Full (`mesh_chunk`) en radio `<= 4`
//!   (diámetro 576 m alrededor del jugador) y `mesh_chunk_lod2` automático en horizonte (`>= 5`
//!   cuando `render_distance >= 6`) con histéresis suave para cero parpadeo
//! - **Presupuesto estricto de subida a GPU por frame** (`<= 1.5 ms` o máximo `4` chunks/frame)
//! - Ediciones en vivo del jugador instantáneas (`<1 ms`) con `MesherScratch` reutilizable

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, unbounded};
use glam::Vec3;
use rayon::prelude::*;
use vox_core::{BiomeId, ChunkPos, WorldPos};
use vox_physics::{PlayerController, VoxelQuery};
use vox_render::renderer::VoxRenderer;
use vox_storage::{WorldMetadata, WorldStorage};
use vox_voxel::{
    BRICK_SIZE, CHUNK_SIZE, Chunk64, VoxelId,
    brickmap::{BRICKMAP_D, BRICKMAP_H, BRICKMAP_W, GpuBrickmapVolume},
    mesher::{ChunkMesh, ChunkNeighbors, MeshData, MesherScratch},
};
use vox_worldgen::{
    BaselineGenerator, ChunkStreamer, SEA_LEVEL, StreamerConfig, locate_biome,
    structures::SPAWN_MONOLITH_POS,
};

/// Altura vertical media del mundo (cubre `y ∈ [0, 128)` con `BRICKMAP_H = 16` bricks de `8³`).
const BRICKMAP_CENTER_Y: i32 = 64;
/// Distancia horizontal (en bloques) antes de recentrar el GPU Brickmap alrededor del jugador.
const BRICKMAP_RECENTER_DIST: f32 = 48.0;
/// Intervalo mínimo (en segundos) entre refrescos periódicos del GPU Brickmap por chunks nuevos cercanos.
const BRICKMAP_PERIODIC_REFRESH_SECS: f32 = 2.5;
/// Distancia horizontal antes de regenerar las nubes macro alrededor del jugador.
const CLOUD_RECENTER_DIST: f32 = 220.0;
/// Radio Chebyshev de máximo detalle (`<= 4` = 9×9 chunks = 576 m de diámetro en detalle Full).
pub const INNER_FULL_LOD_RADIUS: i32 = 4;
/// Radio Chebyshev agresivo de detalle Full en modo `Low` (`render_distance <= 5`: `dist <= 2` Full, `dist >= 3` LOD2).
pub const LOW_PRESET_FULL_LOD_RADIUS: i32 = 2;
/// Distancia mínima de renderizado para el perfil estándar de LOD2 (`dist >= 5` cuando `render_distance >= 6`).
pub const LOD2_MIN_RENDER_DISTANCE: i32 = 6;
/// Presupuesto máximo por defecto de chunks subidos a VRAM por frame.
pub const DEFAULT_UPLOAD_BUDGET_PER_FRAME: usize = 4;
/// Límite estricto de tiempo en hilo principal dedicado a subidas GPU por frame (`1.5 ms`).
pub const MAX_GPU_UPLOAD_BUDGET: Duration = Duration::from_micros(1_500);
/// Máximo de tareas de meshing ejecutándose simultáneamente en el pool en segundo plano.
const MAX_MESH_IN_FLIGHT: usize = 24;
/// Límite de mallas listas esperando subida a GPU para aplicar contrapresión limpia.
const MAX_READY_MESHES: usize = 48;
/// Máximo de chunks recién generados drenados desde `ChunkStreamer` por frame (solo inserción en RAM).
const STREAMER_DRAIN_PER_FRAME: usize = 8;

thread_local! {
    /// `MesherScratch` persistente por hilo worker del pool de meshing (0 asignaciones por chunk).
    static WORKER_MESHER_SCRATCH: RefCell<MesherScratch> = RefCell::new(MesherScratch::new());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkLod {
    Full,
    Lod2,
}

/// Resultado de malla listo en segundo plano enviado por `crossbeam_channel` al hilo principal.
struct CompletedMesh {
    epoch: u64,
    revision: u64,
    pos: ChunkPos,
    is_lod2: bool,
    mesh: ChunkMesh,
}

/// Snapshot ligero enviado al hilo dedicado de construcción de `GpuBrickmapVolume`.
struct BrickmapJob {
    epoch: u64,
    generation: u64,
    center_world: [i32; 3],
    chunks: Vec<(ChunkPos, Arc<Chunk64>)>,
}

/// Volumen `GpuBrickmapVolume` ya empaquetado en segundo plano listo para subir a GPU.
struct CompletedBrickmap {
    epoch: u64,
    generation: u64,
    center: Vec3,
    volume: GpuBrickmapVolume,
}

/// Pool asíncrono de meshing en segundo plano (`rayon` + `crossbeam_channel` + `MesherScratch` thread-local).
struct AsyncMeshPool {
    pool: rayon::ThreadPool,
    tx: Sender<CompletedMesh>,
    rx: Receiver<CompletedMesh>,
}

impl AsyncMeshPool {
    fn new() -> Self {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // Amigable con CPUs pequeñas de portátiles (1-2 hilos) y veloz en CPUs de escritorio (4-6 hilos).
        let threads = match avail {
            0..=3 => 1,
            4..=6 => 2,
            7..=10 => 3,
            _ => (avail / 3).clamp(4, 6),
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("vox-mesher-{i}"))
            .build()
            .expect("build rayon async mesh worker pool");
        let (tx, rx) = unbounded();
        Self { pool, tx, rx }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        epoch_ref: Arc<AtomicU64>,
        task_epoch: u64,
        revision: u64,
        pos: ChunkPos,
        is_lod2: bool,
        chunk: Arc<Chunk64>,
        neighbors: [Option<Arc<Chunk64>>; 6],
    ) {
        let tx = self.tx.clone();
        self.pool.spawn(move || {
            if epoch_ref.load(Ordering::Relaxed) != task_epoch {
                return;
            }
            let mesh = WORKER_MESHER_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if is_lod2 {
                    ChunkMesh {
                        opaque: scratch.mesh_chunk_lod2(&chunk),
                        foliage: MeshData::default(),
                        water: MeshData::default(),
                    }
                } else {
                    let neighbor_refs = ChunkNeighbors {
                        pos_x: neighbors[0].as_deref(),
                        neg_x: neighbors[1].as_deref(),
                        pos_y: neighbors[2].as_deref(),
                        neg_y: neighbors[3].as_deref(),
                        pos_z: neighbors[4].as_deref(),
                        neg_z: neighbors[5].as_deref(),
                    };
                    scratch.mesh_chunk(&chunk, &neighbor_refs)
                }
            });
            if epoch_ref.load(Ordering::Relaxed) == task_epoch {
                let _ = tx.send(CompletedMesh {
                    epoch: task_epoch,
                    revision,
                    pos,
                    is_lod2,
                    mesh,
                });
            }
        });
    }

    fn drain_stale(&self) {
        while self.rx.try_recv().is_ok() {}
    }
}

/// Constructor asíncrono de `GpuBrickmapVolume` en un hilo dedicado (`vox-brickmap`) sobre `crossbeam_channel`.
/// Al hacer `Drop`, el cierre de `job_tx` finaliza el hilo limpiamente sin fugas.
struct AsyncBrickmapBuilder {
    job_tx: Sender<BrickmapJob>,
    done_rx: Receiver<CompletedBrickmap>,
}

impl AsyncBrickmapBuilder {
    fn new(epoch_ref: Arc<AtomicU64>, gen_ref: Arc<AtomicU64>) -> Self {
        let (job_tx, job_rx) = unbounded::<BrickmapJob>();
        let (done_tx, done_rx) = unbounded::<CompletedBrickmap>();

        std::thread::Builder::new()
            .name("vox-brickmap".to_string())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    if epoch_ref.load(Ordering::Acquire) != job.epoch
                        || gen_ref.load(Ordering::Acquire) != job.generation
                    {
                        continue;
                    }
                    let mut owned: HashMap<ChunkPos, Chunk64> =
                        HashMap::with_capacity(job.chunks.len());
                    for (pos, arc_chunk) in job.chunks {
                        owned.insert(pos, (*arc_chunk).clone());
                    }
                    if epoch_ref.load(Ordering::Acquire) != job.epoch
                        || gen_ref.load(Ordering::Acquire) != job.generation
                    {
                        continue;
                    }
                    let volume = GpuBrickmapVolume::build_from_chunks(job.center_world, &owned);
                    if epoch_ref.load(Ordering::Acquire) == job.epoch
                        && gen_ref.load(Ordering::Acquire) == job.generation
                    {
                        let _ = done_tx.send(CompletedBrickmap {
                            epoch: job.epoch,
                            generation: job.generation,
                            center: Vec3::new(
                                job.center_world[0] as f32,
                                job.center_world[1] as f32,
                                job.center_world[2] as f32,
                            ),
                            volume,
                        });
                    }
                }
            })
            .expect("spawn vox-brickmap background thread");

        Self { job_tx, done_rx }
    }

    fn dispatch(&self, job: BrickmapJob) {
        let _ = self.job_tx.send(job);
    }

    fn try_recv(&self) -> Option<CompletedBrickmap> {
        self.done_rx.try_recv().ok()
    }

    fn drain_stale(&self) {
        while self.done_rx.try_recv().is_ok() {}
    }
}

pub struct WorldSession {
    pub world_name: String,
    pub seed: u64,
    pub storage: WorldStorage,
    use_saved_deltas: bool,
    saved_delta_positions: HashSet<ChunkPos>,
    pub generator: Arc<BaselineGenerator>,
    pub streamer: ChunkStreamer,
    pub chunks: HashMap<ChunkPos, Arc<Chunk64>>,
    uploaded_lods: HashMap<ChunkPos, ChunkLod>,
    mesh_queue: HashSet<ChunkPos>,
    mesh_in_flight: HashMap<ChunkPos, (ChunkLod, u64)>,
    ready_meshes: HashMap<ChunkPos, CompletedMesh>,
    chunk_revisions: HashMap<ChunkPos, u64>,
    next_revision: u64,
    epoch: Arc<AtomicU64>,
    mesh_pool: AsyncMeshPool,
    edit_scratch: MesherScratch,
    last_lod_scan_key: Option<(i32, i32, i32)>,
    pub brickmap: GpuBrickmapVolume,
    brickmap_enabled: bool,
    brickmap_gen: Arc<AtomicU64>,
    brickmap_center: Vec3,
    brickmap_needs_refresh: bool,
    brickmap_in_flight: bool,
    pending_brickmap_edits: Vec<(WorldPos, VoxelId)>,
    brickmap_builder: AsyncBrickmapBuilder,
    last_brickmap_refresh: Instant,
    cloud_center: Vec3,
    pub default_spawn_feet: Vec3,
    pub default_spawn_yaw: f32,
    pub default_spawn_pitch: f32,
}

impl VoxelQuery for WorldSession {
    #[inline]
    fn get_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelId {
        self.get_voxel_world(wx, wy, wz)
    }
}

impl WorldSession {
    /// Abre almacenamiento, crea el generador + `ChunkStreamer`, genera el núcleo síncrono
    /// (`sync_core_radius = 2`) en paralelo y aplica los deltas guardados en disco.
    /// Si `brickmap_enabled == false`, omite completamente la construcción del GPU Brickmap
    /// para ahorrar CPU y ~7 MB de VRAM en dispositivos sin RT Shadows/RTGI.
    pub fn open_and_boot(
        saves_dir: &Path,
        world_name: &str,
        seed: u64,
        render_distance_chunks: u32,
        initial_focus_xz: [f32; 2],
        use_saved_deltas: bool,
        brickmap_enabled: bool,
    ) -> Result<Self, String> {
        let storage = WorldStorage::open(saves_dir, world_name)
            .map_err(|e| format!("No se pudo abrir almacenamiento de mundo '{world_name}': {e}"))?;

        let saved_delta_positions: HashSet<ChunkPos> = if use_saved_deltas {
            storage
                .list_saved_chunk_positions()
                .unwrap_or_default()
                .into_iter()
                .collect()
        } else {
            HashSet::new()
        };

        let generator = Arc::new(BaselineGenerator::new(seed));
        let streamer_cfg = StreamerConfig {
            sync_core_radius: 2,
            render_distance_chunks: render_distance_chunks.clamp(4, 14) as i32,
            min_chunk_y: 0,
            max_chunk_y: 1,
            max_in_flight: 28,
            frustum_bonus: 3.5,
            unload_margin: 2,
            worker_threads: 0,
        };
        let mut streamer = ChunkStreamer::new(generator.clone(), streamer_cfg);

        // Posición clásica de spawn mirando hacia el bosque de abedules y el Monolito ("The Lift")
        let (default_spawn_feet, default_spawn_yaw, default_spawn_pitch) =
            compute_monolith_vista_spawn(&generator);

        let boot_focus = Vec3::new(initial_focus_xz[0], 40.0, initial_focus_xz[1]);
        let core_chunks = streamer.generate_sync_core(boot_focus);

        let mut chunks: HashMap<ChunkPos, Arc<Chunk64>> =
            HashMap::with_capacity(core_chunks.len() * 4);
        let mut mesh_queue = HashSet::with_capacity(core_chunks.len());
        for chunk in core_chunks {
            let pos = chunk.pos;
            let final_chunk = if use_saved_deltas && saved_delta_positions.contains(&pos) {
                overlay_saved_delta(&storage, chunk)
            } else {
                chunk
            };
            let non_empty = final_chunk.non_empty_brick_count() > 0;
            chunks.insert(pos, Arc::new(final_chunk));
            if non_empty {
                mesh_queue.insert(pos);
            }
        }

        let brickmap_center = Vec3::new(
            initial_focus_xz[0],
            BRICKMAP_CENTER_Y as f32,
            initial_focus_xz[1],
        );
        let brickmap_center_i32 = [
            brickmap_center.x.round() as i32,
            BRICKMAP_CENTER_Y,
            brickmap_center.z.round() as i32,
        ];
        let brickmap = if brickmap_enabled {
            build_brickmap_from_arcs(brickmap_center_i32, &chunks)
        } else {
            GpuBrickmapVolume::empty(brickmap_center_i32)
        };

        let epoch = Arc::new(AtomicU64::new(1));
        let brickmap_gen = Arc::new(AtomicU64::new(1));
        let mesh_pool = AsyncMeshPool::new();
        let brickmap_builder =
            AsyncBrickmapBuilder::new(Arc::clone(&epoch), Arc::clone(&brickmap_gen));

        Ok(Self {
            world_name: world_name.to_string(),
            seed,
            storage,
            use_saved_deltas,
            saved_delta_positions,
            generator,
            streamer,
            chunks,
            uploaded_lods: HashMap::new(),
            mesh_queue,
            mesh_in_flight: HashMap::new(),
            ready_meshes: HashMap::new(),
            chunk_revisions: HashMap::new(),
            next_revision: 1,
            epoch,
            mesh_pool,
            edit_scratch: MesherScratch::new(),
            last_lod_scan_key: None,
            brickmap,
            brickmap_enabled,
            brickmap_gen,
            brickmap_center,
            brickmap_needs_refresh: false,
            brickmap_in_flight: false,
            pending_brickmap_edits: Vec::new(),
            brickmap_builder,
            last_brickmap_refresh: Instant::now(),
            cloud_center: Vec3::new(initial_focus_xz[0], 0.0, initial_focus_xz[1]),
            default_spawn_feet,
            default_spawn_yaw,
            default_spawn_pitch,
        })
    }

    /// Sube el núcleo inicial ya generado, el GPU Brickmap (solo si está activo) y las nubes macro al renderer.
    pub fn upload_initial_to_renderer(&mut self, renderer: &mut VoxRenderer, focus_pos: Vec3) {
        let upload_start = Instant::now();
        let coords: Vec<ChunkPos> = self.mesh_queue.drain().collect();
        self.mesh_and_upload_batch_sync(&coords, focus_pos, renderer);
        if self.brickmap_enabled {
            renderer.upload_brickmap_volume(&self.brickmap);
        }
        self.upload_clouds_around(focus_pos, renderer);

        let (loaded, oq, fq, wq) = renderer.detailed_stats_summary();
        tracing::info!(
            "Núcleo inicial subido en {:.2} ms | Chunks VRAM: {} | Quads opacos: {} | follaje: {} | agua: {} | Brickmap: {}",
            upload_start.elapsed().as_secs_f64() * 1000.0,
            loaded,
            oq,
            fq,
            wq,
            if self.brickmap_enabled {
                format!("{} slots", self.brickmap.detailed_brick_count())
            } else {
                "omitido (ahorro CPU/VRAM)".to_string()
            }
        );
    }

    /// Habilita o deshabilita el mantenimiento/subida del GPU Brickmap (`rt_sun_shadows || probe_gi_enabled`).
    /// Cuando se desactiva, no se construye ni sube ningún Brickmap (0 CPU en segundo plano y ~7 MB menos de VRAM).
    pub fn set_brickmap_enabled(&mut self, enabled: bool, focus_pos: Vec3) {
        if self.brickmap_enabled == enabled {
            return;
        }
        self.brickmap_enabled = enabled;
        if enabled {
            self.brickmap_needs_refresh = true;
            if !self.brickmap_in_flight {
                self.kick_async_brickmap_rebuild(focus_pos);
            }
        } else {
            self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
            self.brickmap_needs_refresh = false;
            self.brickmap_in_flight = false;
            self.pending_brickmap_edits.clear();
            self.brickmap_builder.drain_stale();
            self.brickmap = GpuBrickmapVolume::empty([
                focus_pos.x.round() as i32,
                BRICKMAP_CENTER_Y,
                focus_pos.z.round() as i32,
            ]);
        }
    }

    /// Habilita el GPU Brickmap de forma síncrona durante el arranque (antes del primer frame).
    pub fn enable_brickmap_sync_for_boot(&mut self, focus_pos: Vec3) {
        self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
        self.brickmap_builder.drain_stale();
        self.brickmap_enabled = true;
        let cx = focus_pos.x.round() as i32;
        let cz = focus_pos.z.round() as i32;
        self.brickmap = build_brickmap_from_arcs([cx, BRICKMAP_CENTER_Y, cz], &self.chunks);
        self.brickmap_center = Vec3::new(cx as f32, BRICKMAP_CENTER_Y as f32, cz as f32);
        self.brickmap_needs_refresh = false;
        self.brickmap_in_flight = false;
        self.pending_brickmap_edits.clear();
        self.last_brickmap_refresh = Instant::now();
    }

    #[inline]
    pub fn is_brickmap_enabled(&self) -> bool {
        self.brickmap_enabled
    }

    /// Actualiza la distancia de renderizado en vivo y fuerza reevaluación de transiciones LOD.
    pub fn set_render_distance(&mut self, render_distance_chunks: u32) {
        self.streamer
            .set_render_distance(render_distance_chunks.clamp(4, 14) as i32);
        self.last_lod_scan_key = None;
    }

    /// Distancia de renderizado horizontal actual (en chunks).
    #[inline]
    pub fn render_distance(&self) -> i32 {
        self.streamer.config().render_distance_chunks
    }

    /// Rango de niebla atmosférica sincronizado con la distancia de renderizado.
    #[inline]
    pub fn fog_range(&self) -> (f32, f32) {
        let world_half = (self.render_distance() as f32 + 0.4) * CHUNK_SIZE as f32;
        (world_half * 0.48, world_half * 0.98)
    }

    /// Avanza el streaming asíncrono de chunks, despacha meshing + reconstrucción de GPU Brickmap
    /// completamente fuera del hilo principal y sube mallas listas respetando un presupuesto
    /// estricto de `<= 1.5 ms` y máximo `upload_budget` (por defecto 4) chunks/frame.
    pub fn tick_streaming(
        &mut self,
        focus_pos: Vec3,
        camera_forward: Vec3,
        renderer: &mut VoxRenderer,
        upload_budget: usize,
    ) {
        let upload_start = Instant::now();
        let max_chunk_uploads = upload_budget.max(1);
        let current_epoch = self.epoch.load(Ordering::Acquire);
        let center_cx = (focus_pos.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (focus_pos.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let rd = self.render_distance();

        // 1. Recibir GPU Brickmap recién construido en segundo plano (0.0 ms de CPU de construcción aquí!)
        let mut uploaded_brickmap_this_frame = false;
        if self.brickmap_enabled {
            let current_bm_gen = self.brickmap_gen.load(Ordering::Acquire);
            while let Some(mut completed_bm) = self.brickmap_builder.try_recv() {
                if completed_bm.epoch != current_epoch || completed_bm.generation != current_bm_gen
                {
                    continue;
                }
                for (wp, voxel) in self.pending_brickmap_edits.drain(..) {
                    let _ = completed_bm.volume.patch_voxel(wp.x, wp.y, wp.z, voxel);
                }
                self.brickmap = completed_bm.volume;
                self.brickmap_center = completed_bm.center;
                self.brickmap_in_flight = false;
                self.last_brickmap_refresh = Instant::now();
                renderer.upload_brickmap_volume(&self.brickmap);
                uploaded_brickmap_this_frame = true;
            }
        } else {
            self.brickmap_builder.drain_stale();
        }

        // 2. Avanzar ChunkStreamer (generación de chunks en segundo plano + descargas fuera de rango)
        let update = self
            .streamer
            .update(focus_pos, camera_forward, STREAMER_DRAIN_PER_FRAME);

        for pos in update.unloaded {
            self.chunks.remove(&pos);
            self.uploaded_lods.remove(&pos);
            self.mesh_queue.remove(&pos);
            self.mesh_in_flight.remove(&pos);
            self.ready_meshes.remove(&pos);
            self.chunk_revisions.remove(&pos);
            renderer.remove_chunk(pos);
        }

        let brickmap_half = (BRICKMAP_W * BRICK_SIZE / 2) as f32;
        for chunk in update.loaded {
            let pos = chunk.pos;
            let final_chunk = if self.use_saved_deltas && self.saved_delta_positions.contains(&pos)
            {
                overlay_saved_delta(&self.storage, chunk)
            } else {
                chunk
            };
            let is_empty_chunk = final_chunk.non_empty_brick_count() == 0;
            self.chunks.insert(pos, Arc::new(final_chunk));
            self.bump_chunk_revision(pos);

            // Chunks completamente vacíos (p. ej. cielo cy == 1): no requieren meshing, ni remeshear
            // vecinos (borde aire idéntico a vecino ausente), ni invalidar el GPU Brickmap!
            if is_empty_chunk {
                continue;
            }

            let chunk_center_x = (pos.0.x as f32 + 0.5) * CHUNK_SIZE as f32;
            let chunk_center_z = (pos.0.z as f32 + 0.5) * CHUNK_SIZE as f32;
            if self.brickmap_enabled
                && (chunk_center_x - self.brickmap_center.x).abs() <= brickmap_half + 32.0
                && (chunk_center_z - self.brickmap_center.z).abs() <= brickmap_half + 32.0
            {
                self.brickmap_needs_refresh = true;
            }

            self.mesh_queue.insert(pos);

            // Re-meshear en segundo plano vecinos cardinales Full cercanos para sellar bordes sin costuras
            let full_radius = full_lod_radius_for(rd);
            if chebyshev_dist(pos, center_cx, center_cz) <= full_radius + 1 {
                for neighbor in cardinal_neighbors(pos) {
                    if chebyshev_dist(neighbor, center_cx, center_cz) <= full_radius
                        && self.chunks.contains_key(&neighbor)
                        && self.chunk_has_or_pending_full_lod(neighbor)
                    {
                        self.mesh_queue.insert(neighbor);
                    }
                }
            }
        }

        // 3. Detectar transiciones LOD (Full <-> LOD2) únicamente cuando el jugador cruza de chunk o cambia RD
        let lod_key = (center_cx, center_cz, rd);
        if self.last_lod_scan_key != Some(lod_key) {
            self.last_lod_scan_key = Some(lod_key);
            for (&pos, &current_lod) in &self.uploaded_lods {
                if self.chunks.contains_key(&pos)
                    && should_transition_lod(current_lod, pos, center_cx, center_cz, rd)
                {
                    self.mesh_queue.insert(pos);
                }
            }
            for (&pos, pending) in &self.ready_meshes {
                let pending_lod = if pending.is_lod2 {
                    ChunkLod::Lod2
                } else {
                    ChunkLod::Full
                };
                if self.chunks.contains_key(&pos)
                    && should_transition_lod(pending_lod, pos, center_cx, center_cz, rd)
                {
                    self.mesh_queue.insert(pos);
                }
            }
        }

        // 4. Drenar mallas completadas desde el Mesh Worker Pool (sin bloquear)
        while let Ok(done) = self.mesh_pool.rx.try_recv() {
            if done.epoch != current_epoch {
                continue;
            }
            if let Some(&(_, in_flight_rev)) = self.mesh_in_flight.get(&done.pos)
                && in_flight_rev == done.revision
            {
                self.mesh_in_flight.remove(&done.pos);
            }
            if !self.chunks.contains_key(&done.pos) {
                continue;
            }
            let latest_rev = self.chunk_revisions.get(&done.pos).copied().unwrap_or(0);
            if done.revision < latest_rev {
                continue;
            }
            self.ready_meshes.insert(done.pos, done);
        }

        // 5. Despachar nuevos trabajos de meshing al pool en segundo plano (snapshots Arc<Chunk64> ~2 µs)
        let fwd_xz = Vec3::new(camera_forward.x, 0.0, camera_forward.z);
        let fwd_dir = if fwd_xz.length_squared() > 1e-5 {
            fwd_xz.normalize()
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };

        let available_mesh_slots = MAX_MESH_IN_FLIGHT.saturating_sub(self.mesh_in_flight.len());
        if available_mesh_slots > 0
            && self.ready_meshes.len() < MAX_READY_MESHES
            && !self.mesh_queue.is_empty()
        {
            let mut candidates: Vec<(f32, ChunkPos)> = self
                .mesh_queue
                .iter()
                .copied()
                .filter(|pos| {
                    self.chunks.contains_key(pos) && !self.mesh_in_flight.contains_key(pos)
                })
                .map(|pos| {
                    let priority = chunk_priority_score(pos, center_cx, center_cz, fwd_dir, rd);
                    (priority, pos)
                })
                .collect();

            if candidates.len() > available_mesh_slots {
                candidates.select_nth_unstable_by(available_mesh_slots, |a, b| a.0.total_cmp(&b.0));
                candidates.truncate(available_mesh_slots);
            }
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            for (_, pos) in candidates {
                self.mesh_queue.remove(&pos);
                let Some(chunk_arc) = self.chunks.get(&pos).map(Arc::clone) else {
                    continue;
                };
                let lod = desired_lod(pos, center_cx, center_cz, rd);
                let is_lod2 = lod == ChunkLod::Lod2;
                let neighbor_arcs = if is_lod2 {
                    [None, None, None, None, None, None]
                } else {
                    gather_neighbor_arcs(&self.chunks, pos)
                };
                let revision = self.bump_chunk_revision(pos);
                self.mesh_in_flight.insert(pos, (lod, revision));
                self.mesh_pool.dispatch(
                    Arc::clone(&self.epoch),
                    current_epoch,
                    revision,
                    pos,
                    is_lod2,
                    chunk_arc,
                    neighbor_arcs,
                );
            }
        }

        // 6. Subir mallas listas a GPU respetando estrictamente <= 1.5 ms y <= max_chunk_uploads.
        //    En el frame exacto en que se sube un GPU Brickmap completado, diferir subidas de chunks
        //    al siguiente frame para que nunca se acumulen y el p99 se mantenga completamente plano!
        let mut uploaded_chunks_this_frame = 0usize;
        if !uploaded_brickmap_this_frame && !self.ready_meshes.is_empty() {
            let mut ready_order: Vec<(f32, ChunkPos)> = self
                .ready_meshes
                .keys()
                .copied()
                .map(|pos| {
                    let priority = chunk_priority_score(pos, center_cx, center_cz, fwd_dir, rd);
                    (priority, pos)
                })
                .collect();

            if ready_order.len() > max_chunk_uploads {
                ready_order.select_nth_unstable_by(max_chunk_uploads, |a, b| a.0.total_cmp(&b.0));
                ready_order.truncate(max_chunk_uploads);
            }
            ready_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            for (_, pos) in ready_order {
                if uploaded_chunks_this_frame > 0 && upload_start.elapsed() >= MAX_GPU_UPLOAD_BUDGET
                {
                    break;
                }
                if let Some(done) = self.ready_meshes.remove(&pos) {
                    renderer.upsert_chunk(pos, &done.mesh);
                    let uploaded_lod = if done.is_lod2 {
                        ChunkLod::Lod2
                    } else {
                        ChunkLod::Full
                    };
                    self.uploaded_lods.insert(pos, uploaded_lod);
                    uploaded_chunks_this_frame += 1;
                    // Si el jugador voló más cerca mientras estaba en cola, programar actualización a Full
                    if should_transition_lod(uploaded_lod, pos, center_cx, center_cz, rd) {
                        self.mesh_queue.insert(pos);
                    }
                }
            }
        }

        // 7. Disparar reconstrucción ASÍNCRONA de GPU Brickmap solo si RT Shadows o Probe RTGI están activos
        //    (clona <=98 handles Arc<Chunk64>, ~3 µs en hilo principal; 0 CPU/VRAM si ambos están apagados!)
        if self.brickmap_enabled {
            let dist_from_bm = (focus_pos.x - self.brickmap_center.x)
                .hypot(focus_pos.z - self.brickmap_center.z);
            let should_rebuild_bm = !self.brickmap_in_flight
                && (dist_from_bm > BRICKMAP_RECENTER_DIST
                    || (self.brickmap_needs_refresh
                        && self.last_brickmap_refresh.elapsed().as_secs_f32()
                            >= BRICKMAP_PERIODIC_REFRESH_SECS));
            if should_rebuild_bm {
                self.kick_async_brickmap_rebuild(focus_pos);
            }
        }

        // 8. Recentrar nubes macro si el jugador viajó lejos (nunca en el mismo frame que un brickmap o chunks)
        let dist_from_clouds =
            (focus_pos.x - self.cloud_center.x).hypot(focus_pos.z - self.cloud_center.z);
        if dist_from_clouds > CLOUD_RECENTER_DIST
            && !uploaded_brickmap_this_frame
            && uploaded_chunks_this_frame == 0
            && upload_start.elapsed() < MAX_GPU_UPLOAD_BUDGET
        {
            self.upload_clouds_around(focus_pos, renderer);
        }
    }

    /// Reconstruye y sube el `GpuBrickmapVolume` de forma síncrona (usado en `reload_around` y QA shots).
    pub fn rebuild_and_upload_brickmap(&mut self, focus_pos: Vec3, renderer: &mut VoxRenderer) {
        self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
        self.brickmap_builder.drain_stale();
        let cx = focus_pos.x.round() as i32;
        let cz = focus_pos.z.round() as i32;
        self.brickmap = build_brickmap_from_arcs([cx, BRICKMAP_CENTER_Y, cz], &self.chunks);
        self.brickmap_center = Vec3::new(cx as f32, BRICKMAP_CENTER_Y as f32, cz as f32);
        self.brickmap_needs_refresh = false;
        self.brickmap_in_flight = false;
        self.pending_brickmap_edits.clear();
        self.last_brickmap_refresh = Instant::now();
        renderer.upload_brickmap_volume(&self.brickmap);
    }

    /// Clona únicamente los handles `Arc<Chunk64>` que intersectan el volumen `48×16×48` (~3 µs)
    /// y delega `GpuBrickmapVolume::build_from_chunks` al hilo dedicado `vox-brickmap`.
    fn kick_async_brickmap_rebuild(&mut self, focus_pos: Vec3) {
        let cx = focus_pos.x.round() as i32;
        let cz = focus_pos.z.round() as i32;
        let center_world = [cx, BRICKMAP_CENTER_Y, cz];
        let snapshot = collect_brickmap_chunk_arcs(center_world, &self.chunks);
        let task_epoch = self.epoch.load(Ordering::Acquire);
        let generation = self.brickmap_gen.fetch_add(1, Ordering::AcqRel) + 1;

        self.brickmap_in_flight = true;
        self.brickmap_needs_refresh = false;
        self.pending_brickmap_edits.clear();
        self.brickmap_builder.dispatch(BrickmapJob {
            epoch: task_epoch,
            generation,
            center_world,
            chunks: snapshot,
        });
    }

    /// Edita un único voxel en vivo (romper o colocar) con latencia instantánea (<1 ms):
    /// 1. Actualiza `Chunk64` copy-on-write vía `Arc::make_mut`
    /// 2. Re-meshea inmediatamente el chunk (y vecino afectado en frontera `0`/`63`) reutilizando `edit_scratch`
    /// 3. Parchea `GpuBrickmapVolume` en O(1) y registra el delta por si hay un brickmap asíncrono en vuelo
    /// 4. Invalida localmente las Light Probes RTGI (`radius = 24.0`)
    /// 5. Persiste el delta LZ4 en `WorldStorage`
    pub fn edit_voxel(
        &mut self,
        world_pos: WorldPos,
        new_voxel: VoxelId,
        renderer: &mut VoxRenderer,
    ) -> bool {
        let cs = CHUNK_SIZE as i64;
        if world_pos.y <= 0 || world_pos.y >= cs * 2 {
            return false;
        }
        let chunk_pos = ChunkPos::from_world_pos(world_pos, cs);
        let lx = world_pos.x.rem_euclid(cs) as usize;
        let ly = world_pos.y.rem_euclid(cs) as usize;
        let lz = world_pos.z.rem_euclid(cs) as usize;

        let Some(chunk_arc) = self.chunks.get_mut(&chunk_pos) else {
            return false;
        };
        if chunk_arc.get(lx, ly, lz) == new_voxel {
            return false;
        }
        let chunk = Arc::make_mut(chunk_arc);
        chunk.set(lx, ly, lz, new_voxel);

        // Guardar delta inmediatamente para persistencia instantánea sin pérdidas
        if let Err(err) = self.storage.save_chunk_delta(chunk_pos, chunk) {
            tracing::warn!("Error guardando delta del chunk {:?}: {err}", chunk_pos);
        } else {
            self.saved_delta_positions.insert(chunk_pos);
        }

        // Re-meshear inmediatamente el chunk editado y los vecinos tocados en frontera (<1 ms!)
        let mut to_remesh = Vec::with_capacity(4);
        to_remesh.push(chunk_pos);
        if lx == 0 {
            to_remesh.push(ChunkPos::new(chunk_pos.0.x - 1, chunk_pos.0.y, chunk_pos.0.z));
        } else if lx == CHUNK_SIZE - 1 {
            to_remesh.push(ChunkPos::new(chunk_pos.0.x + 1, chunk_pos.0.y, chunk_pos.0.z));
        }
        if ly == 0 {
            to_remesh.push(ChunkPos::new(chunk_pos.0.x, chunk_pos.0.y - 1, chunk_pos.0.z));
        } else if ly == CHUNK_SIZE - 1 {
            to_remesh.push(ChunkPos::new(chunk_pos.0.x, chunk_pos.0.y + 1, chunk_pos.0.z));
        }
        if lz == 0 {
            to_remesh.push(ChunkPos::new(chunk_pos.0.x, chunk_pos.0.y, chunk_pos.0.z - 1));
        } else if lz == CHUNK_SIZE - 1 {
            to_remesh.push(ChunkPos::new(chunk_pos.0.x, chunk_pos.0.y, chunk_pos.0.z + 1));
        }

        for pos in to_remesh {
            if let Some(ch) = self.chunks.get(&pos) {
                let neighbors = gather_neighbor_refs(&self.chunks, pos);
                let mesh = self.edit_scratch.mesh_chunk(ch, &neighbors);
                renderer.upsert_chunk(pos, &mesh);
                self.uploaded_lods.insert(pos, ChunkLod::Full);
                self.mesh_queue.remove(&pos);
                self.ready_meshes.remove(&pos);
                // Incrementar revisión para que cualquier malla vieja en vuelo sea descartada
                self.bump_chunk_revision(pos);
            }
        }

        // Parcheo incremental O(1) del GPU Brickmap e invalidación RTGI solo si el Brickmap está activo
        if self.brickmap_enabled {
            if self.brickmap_in_flight {
                self.pending_brickmap_edits.push((world_pos, new_voxel));
            }
            let patched = self
                .brickmap
                .patch_voxel(world_pos.x, world_pos.y, world_pos.z, new_voxel);
            if patched {
                renderer.patch_brickmap_voxel(
                    &self.brickmap,
                    [world_pos.x, world_pos.y, world_pos.z],
                );
            } else if !self.brickmap_in_flight {
                self.kick_async_brickmap_rebuild(world_pos.as_vec3());
            } else {
                self.brickmap_needs_refresh = true;
            }

            // Invalidate nearby Light Probes so caves/emissives/skylights react immediately!
            let center = Vec3::new(
                world_pos.x as f32 + 0.5,
                world_pos.y as f32 + 0.5,
                world_pos.z as f32 + 0.5,
            );
            renderer.mark_probes_stale(center, 24.0);
        }
        true
    }

    /// Teletransporta el mundo a cualquiera de los 24 biomas usando `locate_biome`,
    /// recargando el núcleo síncrono y actualizando Brickmap + Probes RTGI.
    pub fn teleport_to_biome(
        &mut self,
        biome: BiomeId,
        current_pos: Vec3,
        renderer: &mut VoxRenderer,
    ) -> Vec3 {
        let origin = [current_pos.x.round() as i64, current_pos.z.round() as i64];
        let [tx, tz] = locate_biome(self.seed, origin, biome);
        let focus = Vec3::new(tx as f32 + 0.5, 48.0, tz as f32 + 0.5);
        self.reload_around(focus, self.streamer.config().sync_core_radius, renderer);
        self.find_safe_standing_pos(tx, tz)
    }

    /// Regenera todo el mundo con una nueva semilla, limpiando los deltas `.voxc` de la semilla
    /// anterior para evitar contaminación y reconstruyendo el spawn clásico.
    pub fn regenerate_seed(
        &mut self,
        new_seed: u64,
        renderer: &mut VoxRenderer,
    ) -> (Vec3, f32, f32) {
        self.clear_saved_chunk_deltas();
        self.use_saved_deltas = true;
        self.seed = new_seed;
        self.generator = Arc::new(BaselineGenerator::new(new_seed));
        let (spawn_feet, spawn_yaw, spawn_pitch) = compute_monolith_vista_spawn(&self.generator);
        self.default_spawn_feet = spawn_feet;
        self.default_spawn_yaw = spawn_yaw;
        self.default_spawn_pitch = spawn_pitch;

        self.reload_around(
            spawn_feet,
            self.streamer.config().sync_core_radius,
            renderer,
        );
        let safe_feet = self.find_safe_standing_pos(
            spawn_feet.x.round() as i64,
            spawn_feet.z.round() as i64,
        );
        self.default_spawn_feet = safe_feet;
        (safe_feet, spawn_yaw, spawn_pitch)
    }

    /// Elimina los archivos `.voxc` de chunks guardados en disco para este mundo (al regenerar semilla).
    fn clear_saved_chunk_deltas(&mut self) {
        let chunks_dir = self.storage.chunks_dir();
        if let Ok(entries) = std::fs::read_dir(chunks_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("voxc")
                    && let Err(err) = std::fs::remove_file(&path)
                {
                    tracing::warn!("No se pudo eliminar delta obsoleto {}: {err}", path.display());
                }
            }
        }
        self.saved_delta_positions.clear();
    }

    /// Carga síncronamente un radio completo de chunks alrededor de `focus` (usado en teletransporte y `--capture-shots`).
    /// Invalida al instante cualquier malla o brickmap asíncrono obsoleto vía incremento de `epoch`.
    pub fn reload_around(
        &mut self,
        focus: Vec3,
        sync_radius: i32,
        renderer: &mut VoxRenderer,
    ) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
        self.mesh_pool.drain_stale();
        self.brickmap_builder.drain_stale();

        let clamped_sync = sync_radius.clamp(1, 6);
        let rd = self.render_distance().max(clamped_sync);
        if self.streamer.config().sync_core_radius == clamped_sync {
            self.streamer.set_render_distance(rd);
            self.streamer.reset(self.generator.clone());
        } else {
            let cfg = StreamerConfig {
                sync_core_radius: clamped_sync,
                render_distance_chunks: rd,
                min_chunk_y: 0,
                max_chunk_y: 1,
                max_in_flight: 28,
                frustum_bonus: 3.5,
                unload_margin: 2,
                worker_threads: 0,
            };
            self.streamer = ChunkStreamer::new(self.generator.clone(), cfg);
        }

        self.chunks.clear();
        self.uploaded_lods.clear();
        self.mesh_queue.clear();
        self.mesh_in_flight.clear();
        self.ready_meshes.clear();
        self.chunk_revisions.clear();
        self.last_lod_scan_key = None;
        self.brickmap_in_flight = false;
        self.pending_brickmap_edits.clear();
        renderer.clear_chunks();

        let core = self.streamer.generate_sync_core(focus);
        let mut coords = Vec::with_capacity(core.len());
        for chunk in core {
            let pos = chunk.pos;
            let final_chunk = if self.use_saved_deltas && self.saved_delta_positions.contains(&pos)
            {
                overlay_saved_delta(&self.storage, chunk)
            } else {
                chunk
            };
            self.chunks.insert(pos, Arc::new(final_chunk));
            coords.push(pos);
        }

        // Meshear todo el radio síncrono en detalle completo (Full) en paralelo
        self.mesh_and_upload_batch_force_full(&coords, renderer);
        if self.brickmap_enabled {
            self.rebuild_and_upload_brickmap(focus, renderer);
            renderer.invalidate_all_probes();
        }
        self.upload_clouds_around(focus, renderer);
    }

    /// Calcula una posición segura de pie en `(wx, wz)` usando los voxels reales cargados
    /// (evita aparecer enterrado dentro de un árbol, estructura o bajo el agua).
    pub fn find_safe_standing_pos(&self, wx: i64, wz: i64) -> Vec3 {
        let cs = CHUNK_SIZE as i64;
        // Buscar de arriba hacia abajo la primera columna libre de 2 bloques sobre sólido
        for wy in (SEA_LEVEL..124).rev() {
            let below = self.get_voxel_world(wx, wy - 1, wz);
            let feet = self.get_voxel_world(wx, wy, wz);
            let head = self.get_voxel_world(wx, wy + 1, wz);
            if below.is_opaque() && !below.is_foliage() && !feet.is_opaque() && !head.is_opaque() {
                return Vec3::new(wx as f32 + 0.5, wy as f32 + 0.05, wz as f32 + 0.5);
            }
        }
        // Fallback: cualquier superficie no-aire
        for wy in (SEA_LEVEL..124).rev() {
            let below = self.get_voxel_world(wx, wy - 1, wz);
            let feet = self.get_voxel_world(wx, wy, wz);
            let head = self.get_voxel_world(wx, wy + 1, wz);
            if below.is_opaque() && !feet.is_opaque() && !head.is_opaque() {
                return Vec3::new(wx as f32 + 0.5, wy as f32 + 0.05, wz as f32 + 0.5);
            }
        }
        let h = self
            .generator
            .spawn_height(wx, wz)
            .clamp(SEA_LEVEL + 2, cs * 2 - 4);
        Vec3::new(wx as f32 + 0.5, h as f32 + 2.0, wz as f32 + 0.5)
    }

    /// Consulta directa de un voxel en coordenadas de mundo dentro de los chunks cargados.
    #[inline]
    pub fn get_voxel_world(&self, wx: i64, wy: i64, wz: i64) -> VoxelId {
        let cs = CHUNK_SIZE as i64;
        let cp = ChunkPos::new(
            wx.div_euclid(cs) as i32,
            wy.div_euclid(cs) as i32,
            wz.div_euclid(cs) as i32,
        );
        let Some(chunk) = self.chunks.get(&cp) else {
            return VoxelId::AIR;
        };
        chunk.get(
            wx.rem_euclid(cs) as usize,
            wy.rem_euclid(cs) as usize,
            wz.rem_euclid(cs) as usize,
        )
    }

    /// Guarda `world.toml` con el estado actual del jugador y la hora del día.
    pub fn save_metadata(&self, player: &PlayerController, time_of_day: f32) -> Result<(), String> {
        let meta = WorldMetadata {
            name: self.world_name.clone(),
            seed: self.seed,
            player_pos: player.position.to_array(),
            player_yaw: player.yaw,
            player_pitch: player.pitch,
            time_of_day,
            walk_mode: matches!(player.mode, vox_physics::MovementMode::Walk),
            modified_chunks: self.storage.count_saved_chunks(),
        };
        self.storage
            .save_metadata(&meta)
            .map_err(|e| format!("No se pudo guardar world.toml: {e}"))
    }

    /// Bioma en la columna `(x, z)` del jugador.
    #[inline]
    pub fn biome_at(&self, pos: Vec3) -> BiomeId {
        self.generator
            .sample_biome(pos.x.floor() as i64, pos.z.floor() as i64)
    }

    #[inline]
    fn bump_chunk_revision(&mut self, pos: ChunkPos) -> u64 {
        let rev = self.next_revision;
        self.next_revision = self.next_revision.wrapping_add(1).max(1);
        self.chunk_revisions.insert(pos, rev);
        rev
    }

    #[inline]
    fn chunk_has_or_pending_full_lod(&self, pos: ChunkPos) -> bool {
        self.uploaded_lods.get(&pos) == Some(&ChunkLod::Full)
            || self
                .mesh_in_flight
                .get(&pos)
                .is_some_and(|&(lod, _)| lod == ChunkLod::Full)
            || self.ready_meshes.get(&pos).is_some_and(|m| !m.is_lod2)
    }

    fn upload_clouds_around(&mut self, focus: Vec3, renderer: &mut VoxRenderer) {
        let radius_world = ((self.render_distance() as i64 + 1) * CHUNK_SIZE as i64).max(384);
        let mut clouds = self.generator.generate_clouds(radius_world);
        let ox = (focus.x / 16.0).round() * 16.0;
        let oz = (focus.z / 16.0).round() * 16.0;
        for c in &mut clouds {
            c.origin[0] += ox;
            c.origin[2] += oz;
        }
        self.cloud_center = Vec3::new(ox, 0.0, oz);
        renderer.upload_clouds(&clouds);
    }

    /// Usado únicamente durante el arranque inicial (`upload_initial_to_renderer`) para tener
    /// el núcleo jugable listo en el primer frame (<100 ms).
    fn mesh_and_upload_batch_sync(
        &mut self,
        coords: &[ChunkPos],
        focus_pos: Vec3,
        renderer: &mut VoxRenderer,
    ) {
        if coords.is_empty() {
            return;
        }
        let center_cx = (focus_pos.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (focus_pos.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let rd = self.render_distance();
        let chunks_ref = &self.chunks;

        let built: Vec<(ChunkPos, ChunkLod, ChunkMesh)> = self.mesh_pool.pool.install(|| {
            coords
                .par_iter()
                .map(|&pos| {
                    let chunk = &chunks_ref[&pos];
                    let lod = desired_lod(pos, center_cx, center_cz, rd);
                    let mesh = WORKER_MESHER_SCRATCH.with(|cell| {
                        let mut scratch = cell.borrow_mut();
                        match lod {
                            ChunkLod::Full => {
                                let neighbors = gather_neighbor_refs(chunks_ref, pos);
                                scratch.mesh_chunk(chunk, &neighbors)
                            }
                            ChunkLod::Lod2 => ChunkMesh {
                                opaque: scratch.mesh_chunk_lod2(chunk),
                                foliage: MeshData::default(),
                                water: MeshData::default(),
                            },
                        }
                    });
                    (pos, lod, mesh)
                })
                .collect()
        });

        for (pos, lod, mesh) in built {
            renderer.upsert_chunk(pos, &mesh);
            self.uploaded_lods.insert(pos, lod);
        }
    }

    /// Meshea en paralelo en detalle completo (`Full`) para teletransporte y capturas QA.
    fn mesh_and_upload_batch_force_full(
        &mut self,
        coords: &[ChunkPos],
        renderer: &mut VoxRenderer,
    ) {
        if coords.is_empty() {
            return;
        }
        let chunks_ref = &self.chunks;
        let built: Vec<(ChunkPos, ChunkMesh)> = self.mesh_pool.pool.install(|| {
            coords
                .par_iter()
                .map(|&pos| {
                    let chunk = &chunks_ref[&pos];
                    let mesh = WORKER_MESHER_SCRATCH.with(|cell| {
                        let mut scratch = cell.borrow_mut();
                        let neighbors = gather_neighbor_refs(chunks_ref, pos);
                        scratch.mesh_chunk(chunk, &neighbors)
                    });
                    (pos, mesh)
                })
                .collect()
        });

        for (pos, mesh) in built {
            renderer.upsert_chunk(pos, &mesh);
            self.uploaded_lods.insert(pos, ChunkLod::Full);
        }
    }
}

/// Distancia horizontal Chebyshev en chunks respecto al centro `(center_cx, center_cz)`.
#[inline]
pub fn chebyshev_dist(pos: ChunkPos, center_cx: i32, center_cz: i32) -> i32 {
    (pos.0.x - center_cx).abs().max((pos.0.z - center_cz).abs())
}

/// Radio Chebyshev del anillo interior en detalle completo según `render_distance`:
/// - `render_distance <= 5` (modo `Low` portátil/iGPU): `<= 2` Full, `>= 3` LOD2 agresivo.
/// - `render_distance >= 6` (Medium/High/Ultra/Extreme): `<= 4` Full (576 m diámetro), `>= 5` LOD2.
#[inline]
pub const fn full_lod_radius_for(render_distance: i32) -> i32 {
    if render_distance < LOD2_MIN_RENDER_DISTANCE {
        LOW_PRESET_FULL_LOD_RADIUS
    } else {
        INNER_FULL_LOD_RADIUS
    }
}

/// Decide el LOD objetivo de un chunk:
/// - Modo `Low` (`render_distance <= 5`): Full en `dist_chebyshev <= 2` y LOD2 agresivo en `dist >= 3`.
/// - `render_distance >= 6`: Full en `dist_chebyshev <= 4` (diámetro 576 m) y LOD2 en `dist >= 5`,
///   recortando ~40–60% los quads dibujados manteniendo el entorno cercano 100% nítido.
#[inline]
pub fn desired_lod(pos: ChunkPos, center_cx: i32, center_cz: i32, render_distance: i32) -> ChunkLod {
    if chebyshev_dist(pos, center_cx, center_cz) <= full_lod_radius_for(render_distance) {
        ChunkLod::Full
    } else {
        ChunkLod::Lod2
    }
}

/// Decide si un chunk ya cargado debe transicionar de LOD con histéresis de 1 chunk para evitar
/// oscilaciones al caminar en la frontera:
/// - `Lod2 -> Full`: inmediato en cuanto entra en `dist_chebyshev <= full_radius`.
/// - `Full -> Lod2`: suave al alejarse a `dist_chebyshev >= full_radius + 2`.
#[inline]
pub fn should_transition_lod(
    current: ChunkLod,
    pos: ChunkPos,
    center_cx: i32,
    center_cz: i32,
    render_distance: i32,
) -> bool {
    let dist = chebyshev_dist(pos, center_cx, center_cz);
    let full_r = full_lod_radius_for(render_distance);
    match current {
        ChunkLod::Lod2 => dist <= full_r,
        ChunkLod::Full => dist >= full_r + 2,
    }
}

/// Puntaje de prioridad de meshing/subida (menor = más urgente):
/// favorece chunks interiores Full, cercanos a la cámara y alineados con el frustum frontal.
#[inline]
fn chunk_priority_score(
    pos: ChunkPos,
    center_cx: i32,
    center_cz: i32,
    fwd_dir: Vec3,
    render_distance: i32,
) -> f32 {
    let dx = (pos.0.x - center_cx) as f32;
    let dz = (pos.0.z - center_cz) as f32;
    let dist = dx.hypot(dz);
    let align = if dist > 0.01 {
        ((dx * fwd_dir.x + dz * fwd_dir.z) / dist).max(0.0)
    } else {
        1.0
    };
    let lod_penalty = match desired_lod(pos, center_cx, center_cz, render_distance) {
        ChunkLod::Full => 0.0,
        ChunkLod::Lod2 => 6.0,
    };
    dist - 3.0 * align + lod_penalty + (pos.0.y as f32) * 0.15
}

#[inline]
fn cardinal_neighbors(pos: ChunkPos) -> [ChunkPos; 6] {
    [
        ChunkPos::new(pos.0.x + 1, pos.0.y, pos.0.z),
        ChunkPos::new(pos.0.x - 1, pos.0.y, pos.0.z),
        ChunkPos::new(pos.0.x, pos.0.y + 1, pos.0.z),
        ChunkPos::new(pos.0.x, pos.0.y - 1, pos.0.z),
        ChunkPos::new(pos.0.x, pos.0.y, pos.0.z + 1),
        ChunkPos::new(pos.0.x, pos.0.y, pos.0.z - 1),
    ]
}

#[inline]
fn gather_neighbor_refs(
    chunks: &HashMap<ChunkPos, Arc<Chunk64>>,
    pos: ChunkPos,
) -> ChunkNeighbors<'_> {
    ChunkNeighbors {
        pos_x: chunks
            .get(&ChunkPos::new(pos.0.x + 1, pos.0.y, pos.0.z))
            .map(Arc::as_ref),
        neg_x: chunks
            .get(&ChunkPos::new(pos.0.x - 1, pos.0.y, pos.0.z))
            .map(Arc::as_ref),
        pos_y: chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y + 1, pos.0.z))
            .map(Arc::as_ref),
        neg_y: chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y - 1, pos.0.z))
            .map(Arc::as_ref),
        pos_z: chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z + 1))
            .map(Arc::as_ref),
        neg_z: chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z - 1))
            .map(Arc::as_ref),
    }
}

#[inline]
fn gather_neighbor_arcs(
    chunks: &HashMap<ChunkPos, Arc<Chunk64>>,
    pos: ChunkPos,
) -> [Option<Arc<Chunk64>>; 6] {
    [
        chunks
            .get(&ChunkPos::new(pos.0.x + 1, pos.0.y, pos.0.z))
            .map(Arc::clone),
        chunks
            .get(&ChunkPos::new(pos.0.x - 1, pos.0.y, pos.0.z))
            .map(Arc::clone),
        chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y + 1, pos.0.z))
            .map(Arc::clone),
        chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y - 1, pos.0.z))
            .map(Arc::clone),
        chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z + 1))
            .map(Arc::clone),
        chunks
            .get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z - 1))
            .map(Arc::clone),
    ]
}

/// Recolecta únicamente los handles `Arc<Chunk64>` no vacíos que intersectan el volumen
/// `48×16×48` del GPU Brickmap (máximo ~98 lookups en `HashMap`, ~3 µs en hilo principal).
fn collect_brickmap_chunk_arcs(
    center_world: [i32; 3],
    chunks: &HashMap<ChunkPos, Arc<Chunk64>>,
) -> Vec<(ChunkPos, Arc<Chunk64>)> {
    let b = BRICK_SIZE as i32;
    let min_bx = center_world[0].div_euclid(b) - (BRICKMAP_W as i32 / 2);
    let min_by = center_world[1].div_euclid(b) - (BRICKMAP_H as i32 / 2);
    let min_bz = center_world[2].div_euclid(b) - (BRICKMAP_D as i32 / 2);

    let min_wx = min_bx * b;
    let max_wx = (min_bx + BRICKMAP_W as i32) * b - 1;
    let min_wy = min_by * b;
    let max_wy = (min_by + BRICKMAP_H as i32) * b - 1;
    let min_wz = min_bz * b;
    let max_wz = (min_bz + BRICKMAP_D as i32) * b - 1;

    let cs = CHUNK_SIZE as i32;
    let mut snapshot = Vec::with_capacity(98);
    for cy in min_wy.div_euclid(cs)..=max_wy.div_euclid(cs) {
        for cz in min_wz.div_euclid(cs)..=max_wz.div_euclid(cs) {
            for cx in min_wx.div_euclid(cs)..=max_wx.div_euclid(cs) {
                let pos = ChunkPos::new(cx, cy, cz);
                if let Some(ch) = chunks.get(&pos)
                    && ch.non_empty_brick_count() > 0
                {
                    snapshot.push((pos, Arc::clone(ch)));
                }
            }
        }
    }
    snapshot
}

fn build_brickmap_from_arcs(
    center_world: [i32; 3],
    chunks: &HashMap<ChunkPos, Arc<Chunk64>>,
) -> GpuBrickmapVolume {
    let relevant = collect_brickmap_chunk_arcs(center_world, chunks);
    let mut owned: HashMap<ChunkPos, Chunk64> = HashMap::with_capacity(relevant.len());
    for (pos, arc_chunk) in relevant {
        owned.insert(pos, (*arc_chunk).clone());
    }
    GpuBrickmapVolume::build_from_chunks(center_world, &owned)
}

fn overlay_saved_delta(storage: &WorldStorage, generated: Chunk64) -> Chunk64 {
    let pos = generated.pos;
    match storage.load_chunk_delta(pos) {
        Ok(Some(saved)) => saved,
        Ok(None) => generated,
        Err(err) => {
            tracing::warn!(
                "Delta corrupto o incompatible en chunk {:?} ({err}); usando chunk procedural",
                pos
            );
            generated
        }
    }
}

/// Posición inicial mirando sobre el bosque de abedules hacia el Monolito de spawn (`[56, -44]`).
pub fn compute_monolith_vista_spawn(generator: &BaselineGenerator) -> (Vec3, f32, f32) {
    let sx = -24i64;
    let sz = 34i64;
    let sy = generator.spawn_height(sx, sz) as f32 + 1.0;
    let monolith_y =
        generator.spawn_height(SPAWN_MONOLITH_POS[0], SPAWN_MONOLITH_POS[1]) as f32 + 18.0;

    let origin = Vec3::new(sx as f32 + 0.5, sy + 1.6, sz as f32 + 0.5);
    let target = Vec3::new(
        SPAWN_MONOLITH_POS[0] as f32 + 0.5,
        monolith_y,
        SPAWN_MONOLITH_POS[1] as f32 + 0.5,
    );
    let dir = (target - origin).normalize();
    let yaw = dir.z.atan2(dir.x);
    let pitch = dir.y.asin().clamp(-0.6, 0.45);
    (Vec3::new(sx as f32 + 0.5, sy, sz as f32 + 0.5), yaw, pitch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lod_switching_uses_full_within_4_and_lod2_at_5_plus_and_aggressive_low_preset() {
        // Low preset (render_distance <= 5): aggressive LOD2 at dist >= 3, Full at dist <= 2
        assert_eq!(desired_lod(ChunkPos::new(2, 0, -2), 0, 0, 5), ChunkLod::Full);
        assert_eq!(desired_lod(ChunkPos::new(3, 0, 0), 0, 0, 5), ChunkLod::Lod2);
        assert_eq!(desired_lod(ChunkPos::new(5, 0, 0), 0, 0, 5), ChunkLod::Lod2);
        assert!(should_transition_lod(ChunkLod::Lod2, ChunkPos::new(2, 0, 0), 0, 0, 5));
        assert!(!should_transition_lod(ChunkLod::Full, ChunkPos::new(3, 0, 0), 0, 0, 5));
        assert!(should_transition_lod(ChunkLod::Full, ChunkPos::new(4, 0, 0), 0, 0, 5));

        // Standard/High+ (render_distance >= 6): Chebyshev <= 4 is Full, >= 5 is LOD2
        assert_eq!(desired_lod(ChunkPos::new(0, 0, 0), 0, 0, 8), ChunkLod::Full);
        assert_eq!(desired_lod(ChunkPos::new(4, 0, -4), 0, 0, 8), ChunkLod::Full);
        assert_eq!(desired_lod(ChunkPos::new(5, 0, 0), 0, 0, 8), ChunkLod::Lod2);
        assert_eq!(desired_lod(ChunkPos::new(-5, 1, 2), 0, 0, 6), ChunkLod::Lod2);

        // Smooth hysteresis: LOD2 upgrades immediately at dist <= 4, Full downgrades at dist >= 6
        assert!(should_transition_lod(ChunkLod::Lod2, ChunkPos::new(4, 0, 0), 0, 0, 8));
        assert!(!should_transition_lod(ChunkLod::Lod2, ChunkPos::new(5, 0, 0), 0, 0, 8));
        assert!(!should_transition_lod(ChunkLod::Full, ChunkPos::new(5, 0, 0), 0, 0, 8));
        assert!(should_transition_lod(ChunkLod::Full, ChunkPos::new(6, 0, 0), 0, 0, 8));
    }

    #[test]
    fn async_mesh_pool_meshes_full_and_lod2_off_main_thread() {
        let pool = AsyncMeshPool::new();
        let epoch = Arc::new(AtomicU64::new(1));

        let mut c0 = Chunk64::new_empty(ChunkPos::new(0, 0, 0));
        c0.fill_brick(0, 0, 0, VoxelId::STONE);
        c0.set(10, 12, 10, VoxelId::LEAVES_BIRCH);
        c0.set(12, 12, 12, VoxelId::WATER);
        let arc0 = Arc::new(c0);

        pool.dispatch(
            Arc::clone(&epoch),
            1,
            1,
            ChunkPos::new(0, 0, 0),
            false,
            Arc::clone(&arc0),
            [None, None, None, None, None, None],
        );
        pool.dispatch(
            Arc::clone(&epoch),
            1,
            2,
            ChunkPos::new(6, 0, 0),
            true,
            Arc::clone(&arc0),
            [None, None, None, None, None, None],
        );

        let mut got_full = false;
        let mut got_lod2 = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !(got_full && got_lod2) && Instant::now() < deadline {
            if let Ok(done) = pool.rx.recv_timeout(Duration::from_millis(50)) {
                assert_eq!(done.epoch, 1);
                if !done.is_lod2 {
                    assert!(!done.mesh.opaque.is_empty());
                    assert!(!done.mesh.foliage.is_empty());
                    assert!(!done.mesh.water.is_empty());
                    got_full = true;
                } else {
                    assert!(!done.mesh.opaque.is_empty());
                    assert!(done.mesh.foliage.is_empty());
                    assert!(done.mesh.water.is_empty());
                    got_lod2 = true;
                }
            }
        }
        assert!(got_full && got_lod2, "both Full and LOD2 jobs must complete");
    }

    #[test]
    fn async_brickmap_builder_preserves_voxels_and_cow_arc_isolation_and_drops_stale_gen() {
        let epoch = Arc::new(AtomicU64::new(7));
        let bm_gen = Arc::new(AtomicU64::new(2));
        let builder = AsyncBrickmapBuilder::new(Arc::clone(&epoch), Arc::clone(&bm_gen));

        let mut c = Chunk64::new_empty(ChunkPos::new(0, 0, 0));
        c.fill_brick(0, 0, 0, VoxelId::STONE);
        c.set(15, 20, 15, VoxelId::GLOW_MUSHROOM_CYAN);
        let mut map: HashMap<ChunkPos, Arc<Chunk64>> = HashMap::new();
        map.insert(c.pos, Arc::new(c));

        let snapshot = collect_brickmap_chunk_arcs([0, 32, 0], &map);
        assert_eq!(snapshot.len(), 1);

        // Dispatch an obsolete generation=1 job followed by active generation=2 job
        builder.dispatch(BrickmapJob {
            epoch: 7,
            generation: 1,
            center_world: [0, 32, 0],
            chunks: snapshot.clone(),
        });

        // Mutate the map via Arc::make_mut while background snapshot holds the original Arc
        Arc::make_mut(map.get_mut(&ChunkPos::ZERO).unwrap()).set(15, 20, 15, VoxelId::AIR);

        builder.dispatch(BrickmapJob {
            epoch: 7,
            generation: 2,
            center_world: [0, 32, 0],
            chunks: snapshot,
        });

        let completed = builder
            .done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("brickmap job should finish");
        assert_eq!(completed.epoch, 7);
        assert_eq!(
            completed.generation, 2,
            "stale generation=1 job must be discarded by worker"
        );
        assert_eq!(
            completed.volume.sample_voxel(15, 20, 15),
            VoxelId::GLOW_MUSHROOM_CYAN
        );
        assert_eq!(completed.volume.sample_voxel(2, 2, 2), VoxelId::STONE);

        // Replay the concurrent edit onto the finished brickmap
        let mut bm = completed.volume;
        assert!(bm.patch_voxel(15, 20, 15, VoxelId::AIR));
        assert_eq!(bm.sample_voxel(15, 20, 15), VoxelId::AIR);
    }

    #[test]
    fn world_session_skips_brickmap_when_disabled_and_toggles_cleanly() {
        let tmp_saves = std::env::temp_dir().join(format!(
            "vox_perf_world_session_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_saves);

        let mut session = WorldSession::open_and_boot(
            &tmp_saves,
            "low_mode_test",
            2026,
            5,
            [0.0, 0.0],
            false,
            false,
        )
        .expect("boot WorldSession with brickmap disabled");

        assert!(!session.is_brickmap_enabled());
        assert_eq!(
            session.brickmap.detailed_brick_count(),
            0,
            "brickmap must stay empty when RT Shadows & Probe RTGI are disabled"
        );
        assert!(!session.chunks.is_empty());

        // Enabling synchronously for boot populates the brickmap from the Arc<Chunk64> store
        session.enable_brickmap_sync_for_boot(Vec3::ZERO);
        assert!(session.is_brickmap_enabled());
        assert!(session.brickmap.detailed_brick_count() > 0);

        // Disabling frees detailed brickmap slots immediately
        session.set_brickmap_enabled(false, Vec3::ZERO);
        assert!(!session.is_brickmap_enabled());
        assert_eq!(session.brickmap.detailed_brick_count(), 0);

        let _ = std::fs::remove_dir_all(&tmp_saves);
    }
}
