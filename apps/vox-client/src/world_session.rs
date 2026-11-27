//! Sesión de mundo de `vox-client` (arquitectura v4 100% asíncrona multi-dimensión):
//! - **3 Dimensiones jugables**:
//!   - **Overworld**: `576 m` (`Y = -256..+320`, `cy = -4..=4`), 24 biomas, Ciudadela Gótica,
//!     Puesto del Explorador y Santuarios de Portal (Aetherium y Umbra)
//!   - **Aetherium**: `320 m` (`Y = -64..+256`, `cy = -1..=3`), islas flotantes, cascadas celestes,
//!     mar de nubes y Templo del Sol Dorado con Portal de Retorno
//!   - **Umbra**: `320 m` (`Y = -128..+192`, `cy = -2..=2`), catedral volcánica abovedada, ríos de
//!     magma, cristales bioluminiscentes y Santuario de Obsidiana con Portal de Retorno
//! - Almacenamiento Copy-on-Write en `HashMap<ChunkPos, Arc<Chunk64>>` (`Arc::make_mut` al editar)
//! - Persistencia empaquetada `16×16` `.voxr` (`VOXREG02` + CRC32 + LZ4 acotado) por dimensión con
//!   caché O(1) de posiciones guardadas y respaldo transparente de deltas `.voxc` heredados
//! - **Mesh Worker Pool asíncrono de 3 niveles (Full / LOD2 / LOD4)** incluyendo stream `translucent`
//!   (cristales, vitrales y núcleos de portales) con cancelación por `epoch` / `revision`
//! - **GPU Brickmap Builder asíncrono** en hilo dedicado (`vox-brickmap`) adaptado al rango Y de
//!   cada dimensión, omitido al 100% en modo universal `Low`

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, unbounded};
use glam::Vec3;
use rayon::prelude::*;
use vox_core::{BiomeId, ChunkPos, DimensionId, WeatherKind, WorldPos};
use vox_physics::{PlayerController, VoxelQuery};
use vox_render::renderer::VoxRenderer;
use vox_storage::{WorldMetadata, WorldStorage};
use vox_voxel::{
    BRICK_SIZE, CHUNK_SIZE, Chunk64, VoxelId,
    brickmap::{BRICKMAP_D, BRICKMAP_H, BRICKMAP_W, GpuBrickmapVolume},
    mesher::{ChunkMesh, ChunkNeighbors, MeshData, MesherScratch},
};
use vox_worldgen::{
    BEDROCK_CEILING_Y, BaselineGenerator, ChunkStreamer, SEA_LEVEL, StreamerConfig,
    WORLD_MAX_CHUNK_Y, WORLD_MAX_Y,
    aetherium::{AETHERIUM_MAX_Y, AETHERIUM_MIN_Y, AETHERIUM_SUN_TEMPLE_POS},
    find_dimension_spawn, locate_biome,
    structures::SPAWN_CITADEL_POS,
    umbra::{UMBRA_BEDROCK_TOP_Y, UMBRA_LAVA_LEVEL, UMBRA_MAX_Y, UMBRA_RETURN_PORTAL_POS},
};

/// Distancia horizontal (en bloques) antes de recentrar el GPU Brickmap alrededor del jugador.
const BRICKMAP_RECENTER_DIST: f32 = 48.0;
/// Distancia vertical (en bloques) antes de deslizar el GPU Brickmap verticalmente (3 bricks = 24 m).
const BRICKMAP_RECENTER_Y_DIST: f32 = 24.0;
/// Intervalo mínimo (en segundos) entre refrescos periódicos del GPU Brickmap por chunks nuevos cercanos.
const BRICKMAP_PERIODIC_REFRESH_SECS: f32 = 2.5;
/// Distancia horizontal antes de regenerar las nubes macro alrededor del jugador.
const CLOUD_RECENTER_DIST: f32 = 220.0;
/// Radio Chebyshev de máximo detalle (`<= 4` = 9×9 chunks = 576 m de diámetro en detalle Full + flora 3D).
pub const INNER_FULL_LOD_RADIUS: i32 = 4;
/// Radio Chebyshev agresivo de detalle Full en modo `Low` (`render_distance <= 5`: `dist <= 2` Full, `dist >= 3` LOD2).
pub const LOW_PRESET_FULL_LOD_RADIUS: i32 = 2;
/// Radio Chebyshev máximo del anillo medio LOD2 en perfiles Medium/High/Ultra/Extreme (`dist 5..=7` LOD2, `>= 8` LOD4).
pub const MID_LOD2_MAX_RADIUS: i32 = 7;
/// Radio Chebyshev máximo del anillo medio LOD2 en modo `Low` (`render_distance <= 5`, sin anillo extra LOD4).
pub const LOW_PRESET_LOD2_MAX_RADIUS: i32 = 5;
/// Distancia mínima de renderizado para habilitar el anillo estándar de LOD2 + horizonte extendido LOD4.
pub const LOD2_MIN_RENDER_DISTANCE: i32 = 6;
/// Chunks adicionales en el anillo horizonte LOD4 (`render_distance + 4`, alcanzando 1.2–2.2+ km).
pub const DEFAULT_LOD4_EXTRA_CHUNKS: i32 = 4;
/// Presupuesto máximo por defecto de chunks subidos a VRAM por frame.
pub const DEFAULT_UPLOAD_BUDGET_PER_FRAME: usize = 4;
/// Límite estricto de tiempo en hilo principal dedicado a subidas GPU por frame (`1.5 ms`).
pub const MAX_GPU_UPLOAD_BUDGET: Duration = Duration::from_micros(1_500);
/// Máximo de tareas de meshing ejecutándose simultáneamente en el pool en segundo plano.
const MAX_MESH_IN_FLIGHT: usize = 32;
/// Límite de mallas listas esperando subida a GPU para aplicar contrapresión limpia.
const MAX_READY_MESHES: usize = 64;
/// Máximo de chunks recién generados drenados desde `ChunkStreamer` por frame.
const STREAMER_DRAIN_PER_FRAME: usize = 16;

/// Coordenada horizontal por defecto del punto de spawn mirando el valle y la Ciudadela Gótica (`[72, -56]`).
pub const DEFAULT_SPAWN_XZ: [f32; 2] = [-34.0, 42.0];

thread_local! {
    /// `MesherScratch` persistente por hilo worker del pool de meshing (0 asignaciones por chunk).
    static WORKER_MESHER_SCRATCH: RefCell<MesherScratch> = RefCell::new(MesherScratch::new());
}

/// Métricas CPU en microsegundos devueltas por `WorldSession::tick_streaming` para el HUD F3.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamingTimings {
    pub chunk_stream_us: u32,
    pub brickmap_us: u32,
}

/// Nivel de detalle geométrico de un chunk en el sistema 3-tier de Vox v4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkLod {
    /// Detalle completo `1×1×1` (opaco + follaje + flora cruzada 3D + agua + translúcido).
    Full,
    /// Horizonte medio `2×2×2` greedy rápido.
    Lod2,
    /// Mega-horizonte lejano `4×4×4` greedy (~1/32 triángulos para vistas de 1.2–2.2+ km).
    Lod4,
}

/// Resultado de malla listo en segundo plano enviado por `crossbeam_channel` al hilo principal.
struct CompletedMesh {
    epoch: u64,
    revision: u64,
    pos: ChunkPos,
    lod: ChunkLod,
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
        lod: ChunkLod,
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
                match lod {
                    ChunkLod::Full => {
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
                    ChunkLod::Lod2 => ChunkMesh {
                        opaque: scratch.mesh_chunk_lod2(&chunk),
                        foliage: MeshData::default(),
                        flora: MeshData::default(),
                        water: MeshData::default(),
                        translucent: MeshData::default(),
                    },
                    ChunkLod::Lod4 => ChunkMesh {
                        opaque: scratch.mesh_chunk_lod4(&chunk),
                        foliage: MeshData::default(),
                        flora: MeshData::default(),
                        water: MeshData::default(),
                        translucent: MeshData::default(),
                    },
                }
            });
            if epoch_ref.load(Ordering::Relaxed) == task_epoch {
                let _ = tx.send(CompletedMesh {
                    epoch: task_epoch,
                    revision,
                    pos,
                    lod,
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
    pub active_dimension: DimensionId,
    pub storage: WorldStorage,
    use_saved_deltas: bool,
    saved_delta_positions: HashSet<ChunkPos>,
    dirty_chunks: HashSet<ChunkPos>,
    /// Respaldo en memoria de chunks editados cuyo volcado `.voxr` falló antes de cambiar de zona/dimensión.
    deferred_dirty_chunks: HashMap<(DimensionId, ChunkPos), Arc<Chunk64>>,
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
    /// Abre almacenamiento, crea el generador + `ChunkStreamer` en Overworld y genera el núcleo síncrono.
    #[allow(dead_code)]
    pub fn open_and_boot(
        saves_dir: &Path,
        world_name: &str,
        seed: u64,
        render_distance_chunks: u32,
        initial_focus_xz: [f32; 2],
        use_saved_deltas: bool,
        brickmap_enabled: bool,
    ) -> Result<Self, String> {
        Self::open_and_boot_in_dimension(
            saves_dir,
            world_name,
            seed,
            DimensionId::Overworld,
            render_distance_chunks,
            initial_focus_xz,
            None,
            use_saved_deltas,
            brickmap_enabled,
        )
    }

    /// Variante de arranque con altura inicial opcional en Overworld.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn open_and_boot_at(
        saves_dir: &Path,
        world_name: &str,
        seed: u64,
        render_distance_chunks: u32,
        initial_focus_xz: [f32; 2],
        initial_focus_y: Option<f32>,
        use_saved_deltas: bool,
        brickmap_enabled: bool,
    ) -> Result<Self, String> {
        Self::open_and_boot_in_dimension(
            saves_dir,
            world_name,
            seed,
            DimensionId::Overworld,
            render_distance_chunks,
            initial_focus_xz,
            initial_focus_y,
            use_saved_deltas,
            brickmap_enabled,
        )
    }

    /// Variante completa v4 de arranque en cualquier `DimensionId` (`Overworld`, `Aetherium`, `Umbra`),
    /// leyendo regiones `.voxr` (y deltas `.voxc` heredados en Overworld) sin syscalls por chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn open_and_boot_in_dimension(
        saves_dir: &Path,
        world_name: &str,
        seed: u64,
        active_dimension: DimensionId,
        render_distance_chunks: u32,
        initial_focus_xz: [f32; 2],
        initial_focus_y: Option<f32>,
        use_saved_deltas: bool,
        brickmap_enabled: bool,
    ) -> Result<Self, String> {
        let storage = WorldStorage::open(saves_dir, world_name)
            .map_err(|e| format!("No se pudo abrir almacenamiento de mundo '{world_name}': {e}"))?;

        let saved_delta_positions: HashSet<ChunkPos> = if use_saved_deltas {
            list_saved_positions_for_dimension(&storage, active_dimension)
        } else {
            HashSet::new()
        };

        let generator = Arc::new(BaselineGenerator::new(seed));
        let rd = render_distance_chunks.clamp(4, 14) as i32;
        let (min_cy, max_cy) = active_dimension.chunk_y_range();
        let streamer_cfg = StreamerConfig {
            sync_core_radius: 2,
            render_distance_chunks: rd,
            lod4_extra_chunks: lod4_extra_chunks_for(rd),
            min_chunk_y: min_cy,
            max_chunk_y: max_cy,
            max_in_flight: 32,
            frustum_bonus: 3.5,
            unload_margin: 2,
            worker_threads: 0,
        };
        let mut streamer = ChunkStreamer::new(generator.clone(), streamer_cfg);
        streamer.set_dimension(active_dimension);

        let (default_spawn_feet, default_spawn_yaw, default_spawn_pitch) =
            compute_spawn_for_dimension(&generator, active_dimension);

        let focus_y = initial_focus_y.unwrap_or_else(|| match active_dimension {
            DimensionId::Overworld => {
                generator.spawn_height(
                    initial_focus_xz[0].round() as i64,
                    initial_focus_xz[1].round() as i64,
                ) as f32
                    + 2.0
            }
            DimensionId::Aetherium | DimensionId::Umbra => default_spawn_feet.y + 1.6,
        });
        let boot_focus = Vec3::new(initial_focus_xz[0], focus_y, initial_focus_xz[1]);
        let core_chunks = streamer.generate_sync_core(boot_focus);

        let mut chunks: HashMap<ChunkPos, Arc<Chunk64>> =
            HashMap::with_capacity(core_chunks.len() * 4);
        let mut mesh_queue = HashSet::with_capacity(core_chunks.len());
        for chunk in core_chunks {
            let pos = chunk.pos;
            let final_chunk = if use_saved_deltas && saved_delta_positions.contains(&pos) {
                overlay_saved_chunk_in_dimension(&storage, active_dimension, chunk)
            } else {
                chunk
            };
            let non_empty = final_chunk.non_empty_brick_count() > 0;
            chunks.insert(pos, Arc::new(final_chunk));
            if non_empty {
                mesh_queue.insert(pos);
            }
        }

        let bm_cy = compute_brickmap_center_y_in_dimension(focus_y, active_dimension);
        let brickmap_center = Vec3::new(initial_focus_xz[0], bm_cy as f32, initial_focus_xz[1]);
        let brickmap_center_i32 = [
            brickmap_center.x.round() as i32,
            bm_cy,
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
            active_dimension,
            storage,
            use_saved_deltas,
            saved_delta_positions,
            dirty_chunks: HashSet::new(),
            deferred_dirty_chunks: HashMap::new(),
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
        renderer.set_dimension(self.active_dimension);
        let coords: Vec<ChunkPos> = self.mesh_queue.drain().collect();
        self.mesh_and_upload_batch_sync(&coords, focus_pos, renderer);
        if self.brickmap_enabled {
            renderer.upload_brickmap_volume(&self.brickmap);
        }
        self.upload_clouds_around(focus_pos, renderer);

        let (loaded, oq, fq, wq) = renderer.detailed_stats_summary();
        tracing::info!(
            "Núcleo inicial ({}) subido en {:.2} ms | Chunks VRAM: {} | Quads opacos+translúcidos: {} | follaje+flora: {} | agua: {} | Brickmap: {}",
            self.active_dimension.display_name(),
            upload_start.elapsed().as_secs_f64() * 1000.0,
            loaded,
            oq,
            fq,
            wq,
            if self.brickmap_enabled {
                format!(
                    "{} slots (Y-center {:.0})",
                    self.brickmap.detailed_brick_count(),
                    self.brickmap_center.y
                )
            } else {
                "omitido (ahorro CPU/VRAM)".to_string()
            }
        );
    }

    /// Número de chunks modificados en memoria pendientes de volcar a regiones `.voxr`.
    #[inline]
    pub fn dirty_chunk_count(&self) -> usize {
        self.dirty_chunks.len() + self.deferred_dirty_chunks.len()
    }

    /// Conserva en `deferred_dirty_chunks` cualquier chunk sucio que no haya podido volcarse a disco
    /// antes de limpiar `self.chunks` (evitando pérdida de ediciones ante errores transitorios de I/O).
    fn preserve_unsaved_dirty_chunks(&mut self) {
        if self.dirty_chunks.is_empty() {
            return;
        }
        let dim = self.active_dimension;
        for pos in self.dirty_chunks.drain() {
            if let Some(chunk) = self.chunks.get(&pos) {
                self.deferred_dirty_chunks
                    .insert((dim, pos), Arc::clone(chunk));
            }
        }
    }

    /// Vuelca en lote todos los chunks modificados (activos y diferidos tras fallos de I/O) a regiones
    /// empaquetadas `16×16` `.voxr` (`save_chunks_batch_in_dimension`) de forma atómica.
    /// Nunca descarta la marca sucia de un chunk si el guardado falla.
    pub fn flush_dirty_chunks(&mut self) -> Result<usize, String> {
        if self.dirty_chunks.is_empty() && self.deferred_dirty_chunks.is_empty() {
            return Ok(0);
        }

        let mut total_flushed = 0usize;
        let mut first_err: Option<String> = None;

        // 1. Reintentar cualquier chunk sucio diferido de dimensiones o recargas previas
        if !self.deferred_dirty_chunks.is_empty() {
            let mut by_dim: HashMap<DimensionId, Vec<ChunkPos>> = HashMap::new();
            for &(dim, pos) in self.deferred_dirty_chunks.keys() {
                by_dim.entry(dim).or_default().push(pos);
            }
            for (dim, positions) in by_dim {
                let batch: Vec<(ChunkPos, &Chunk64)> = positions
                    .iter()
                    .filter_map(|&pos| {
                        self.deferred_dirty_chunks
                            .get(&(dim, pos))
                            .map(|ch| (pos, ch.as_ref()))
                    })
                    .collect();
                let count = batch.len();
                if count > 0 {
                    match self.storage.save_chunks_batch_in_dimension(dim, &batch) {
                        Ok(()) => {
                            for pos in positions {
                                self.deferred_dirty_chunks.remove(&(dim, pos));
                            }
                            total_flushed += count;
                        }
                        Err(e) => {
                            let msg = format!(
                                "Error guardando {} chunks diferidos en regiones .voxr de {}: {e}",
                                count,
                                dim.slug()
                            );
                            if first_err.is_none() {
                                first_err = Some(msg);
                            } else {
                                tracing::warn!("{msg}");
                            }
                        }
                    }
                }
            }
        }

        // 2. Volcar chunks sucios de la dimensión activa (limpiando `dirty_chunks` SOLO si tuvo éxito)
        if !self.dirty_chunks.is_empty() {
            let mut batch: Vec<(ChunkPos, &Chunk64)> = Vec::with_capacity(self.dirty_chunks.len());
            for &pos in &self.dirty_chunks {
                if let Some(chunk) = self.chunks.get(&pos) {
                    batch.push((pos, chunk.as_ref()));
                }
            }
            let count = batch.len();
            if count > 0 {
                match self
                    .storage
                    .save_chunks_batch_in_dimension(self.active_dimension, &batch)
                {
                    Ok(()) => {
                        self.dirty_chunks.clear();
                        total_flushed += count;
                    }
                    Err(e) => {
                        let msg = format!(
                            "Error guardando {} chunks en regiones .voxr de {}: {e}",
                            count,
                            self.active_dimension.slug()
                        );
                        if first_err.is_none() {
                            first_err = Some(msg);
                        } else {
                            tracing::warn!("{msg}");
                        }
                    }
                }
            } else {
                self.dirty_chunks.clear();
            }
        }

        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(total_flushed)
        }
    }

    /// Cambia la dimensión activa (`Overworld` ↔ `Aetherium` ↔ `Umbra`) de forma limpia y sin fugas:
    /// 1. Vuelca todos los chunks modificados de la dimensión saliente a regiones `.voxr` (reteniéndolos si falla I/O).
    /// 2. Incrementa `epoch` y `brickmap_gen` para descartar tareas obsoletas en segundo plano.
    /// 3. Limpia mapas de chunks/mallas y llama `renderer.clear_world_chunks()` + `renderer.set_dimension(target_dim)`.
    /// 4. Reconfigura `ChunkStreamer::set_dimension(target_dim)`, genera el núcleo síncrono del destino
    ///    y devuelve `(spawn_feet, spawn_yaw, spawn_pitch)` seguro respetando ediciones `.voxr` en las 3 dimensiones.
    pub fn switch_dimension_world(
        &mut self,
        target_dim: DimensionId,
        renderer: &mut VoxRenderer,
    ) -> (Vec3, f32, f32) {
        if let Err(err) = self.flush_dirty_chunks() {
            tracing::warn!(
                "{err} (conservando {} chunks sucios en respaldo de memoria para reintento)",
                self.dirty_chunk_count()
            );
            self.preserve_unsaved_dirty_chunks();
        }

        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
        self.mesh_pool.drain_stale();
        self.brickmap_builder.drain_stale();

        self.active_dimension = target_dim;
        self.streamer.set_dimension(target_dim);
        self.saved_delta_positions = if self.use_saved_deltas {
            list_saved_positions_for_dimension(&self.storage, target_dim)
        } else {
            HashSet::new()
        };

        self.chunks.clear();
        self.uploaded_lods.clear();
        self.mesh_queue.clear();
        self.mesh_in_flight.clear();
        self.ready_meshes.clear();
        self.chunk_revisions.clear();
        self.last_lod_scan_key = None;
        self.brickmap_in_flight = false;
        self.pending_brickmap_edits.clear();

        renderer.clear_world_chunks();
        renderer.set_dimension(target_dim);

        let (spawn_feet, spawn_yaw, spawn_pitch) =
            compute_spawn_for_dimension(&self.generator, target_dim);
        self.default_spawn_feet = spawn_feet;
        self.default_spawn_yaw = spawn_yaw;
        self.default_spawn_pitch = spawn_pitch;

        let core = self.streamer.generate_sync_core(spawn_feet);
        let mut coords = Vec::with_capacity(core.len());
        for chunk in core {
            let pos = chunk.pos;
            let final_arc = if let Some(deferred) = self.deferred_dirty_chunks.remove(&(target_dim, pos)) {
                self.dirty_chunks.insert(pos);
                deferred
            } else if self.use_saved_deltas && self.saved_delta_positions.contains(&pos) {
                Arc::new(overlay_saved_chunk_in_dimension(
                    &self.storage,
                    target_dim,
                    chunk,
                ))
            } else {
                Arc::new(chunk)
            };
            let non_empty = final_arc.non_empty_brick_count() > 0;
            self.chunks.insert(pos, final_arc);
            if non_empty {
                coords.push(pos);
            }
        }

        self.mesh_and_upload_batch_force_full(&coords, renderer);
        if self.brickmap_enabled {
            self.rebuild_and_upload_brickmap(spawn_feet, renderer);
            renderer.invalidate_all_probes();
        }
        self.upload_clouds_around(spawn_feet, renderer);

        let safe_feet = self.find_safe_standing_pos(
            spawn_feet.x.round() as i64,
            spawn_feet.z.round() as i64,
        );
        self.default_spawn_feet = safe_feet;
        (safe_feet, spawn_yaw, spawn_pitch)
    }

    /// Cambia la dimensión activa y carga síncronamente una vista panorámica 3-tier LOD para QA.
    pub fn switch_dimension_for_qa(
        &mut self,
        target_dim: DimensionId,
        focus: Vec3,
        full_radius: i32,
        lod2_radius: i32,
        lod4_radius: i32,
        renderer: &mut VoxRenderer,
    ) {
        self.dirty_chunks.clear();
        self.deferred_dirty_chunks.clear();
        self.active_dimension = target_dim;
        self.streamer.set_dimension(target_dim);
        renderer.clear_world_chunks();
        renderer.set_dimension(target_dim);
        self.reload_around_with_lod(focus, full_radius, lod2_radius, lod4_radius, renderer);
    }

    /// Habilita o deshabilita el mantenimiento/subida del GPU Brickmap (`rt_sun_shadows || probe_gi_enabled`).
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
                compute_brickmap_center_y_in_dimension(focus_pos.y, self.active_dimension),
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
        let cy = compute_brickmap_center_y_in_dimension(focus_pos.y, self.active_dimension);
        let cz = focus_pos.z.round() as i32;
        self.brickmap = build_brickmap_from_arcs([cx, cy, cz], &self.chunks);
        self.brickmap_center = Vec3::new(cx as f32, cy as f32, cz as f32);
        self.brickmap_needs_refresh = false;
        self.brickmap_in_flight = false;
        self.pending_brickmap_edits.clear();
        self.last_brickmap_refresh = Instant::now();
    }

    #[inline]
    pub fn is_brickmap_enabled(&self) -> bool {
        self.brickmap_enabled
    }

    /// Actualiza la distancia de renderizado y el anillo horizonte LOD4 en vivo y fuerza reevaluación de LOD.
    pub fn set_render_distance(&mut self, render_distance_chunks: u32) {
        let rd = render_distance_chunks.clamp(4, 14) as i32;
        self.streamer.set_render_distance(rd);
        self.streamer
            .set_lod4_extra_chunks(lod4_extra_chunks_for(rd));
        self.last_lod_scan_key = None;
    }

    /// Distancia de renderizado horizontal interior actual (en chunks).
    #[inline]
    pub fn render_distance(&self) -> i32 {
        self.streamer.config().render_distance_chunks
    }

    /// Radio total horizontal en streaming (interior + anillo horizonte LOD4).
    #[inline]
    pub fn total_stream_radius(&self) -> i32 {
        self.streamer.total_stream_radius()
    }

    /// Rango de niebla atmosférica sincronizado con el horizonte total (`render_distance + lod4_extra`).
    #[inline]
    pub fn fog_range(&self) -> (f32, f32) {
        let (start, end) = fog_range_for_radius(self.streamer.total_stream_radius());
        match self.active_dimension {
            DimensionId::Overworld => (start, end),
            DimensionId::Aetherium => (start * 1.15, end * 1.20),
            DimensionId::Umbra => (start * 0.42, end * 0.65),
        }
    }

    /// Avanza el streaming asíncrono 3D de chunks, despacha meshing 3-tier (Full / LOD2 / LOD4) +
    /// reconstrucción de GPU Brickmap completamente fuera del hilo principal y devuelve tiempos CPU (µs).
    pub fn tick_streaming(
        &mut self,
        focus_pos: Vec3,
        camera_forward: Vec3,
        renderer: &mut VoxRenderer,
        upload_budget: usize,
    ) -> StreamingTimings {
        let total_start = Instant::now();
        let upload_start = total_start;
        let max_chunk_uploads = upload_budget.max(1);
        let current_epoch = self.epoch.load(Ordering::Acquire);
        let center_cx = (focus_pos.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (focus_pos.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let rd = self.render_distance();
        let mut brickmap_us: u32 = 0;

        // 1. Recibir GPU Brickmap recién construido en segundo plano
        let bm_recv_start = Instant::now();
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
        brickmap_us = brickmap_us.saturating_add(bm_recv_start.elapsed().as_micros() as u32);

        // 2. Avanzar ChunkStreamer (generación de chunks 3D en segundo plano + descargas fuera de rango)
        let update = self
            .streamer
            .update(focus_pos, camera_forward, STREAMER_DRAIN_PER_FRAME);

        for pos in update.unloaded {
            if self.dirty_chunks.contains(&pos) {
                if let Some(chunk) = self.chunks.get(&pos) {
                    match self
                        .storage
                        .save_chunk_in_dimension(self.active_dimension, pos, chunk)
                    {
                        Ok(()) => {
                            self.dirty_chunks.remove(&pos);
                        }
                        Err(err) => {
                            tracing::warn!(
                                "Error guardando chunk {:?} ({}) antes de descargar; conservando en memoria para reintento: {err}",
                                pos,
                                self.active_dimension.slug()
                            );
                            // Liberar mallas GPU pero preservar el chunk y su marca sucia en memoria hasta que el guardado tenga éxito.
                            self.uploaded_lods.remove(&pos);
                            self.mesh_queue.remove(&pos);
                            self.mesh_in_flight.remove(&pos);
                            self.ready_meshes.remove(&pos);
                            self.chunk_revisions.remove(&pos);
                            renderer.remove_chunk(pos);
                            continue;
                        }
                    }
                } else {
                    self.dirty_chunks.remove(&pos);
                }
            }
            self.chunks.remove(&pos);
            self.uploaded_lods.remove(&pos);
            self.mesh_queue.remove(&pos);
            self.mesh_in_flight.remove(&pos);
            self.ready_meshes.remove(&pos);
            self.chunk_revisions.remove(&pos);
            renderer.remove_chunk(pos);
        }

        let brickmap_half_xz = (BRICKMAP_W * BRICK_SIZE / 2) as f32;
        let brickmap_half_y = (BRICKMAP_H * BRICK_SIZE / 2) as f32;
        for chunk in update.loaded {
            let pos = chunk.pos;
            let final_arc = if self.dirty_chunks.contains(&pos)
                && let Some(unsaved) = self.chunks.get(&pos)
            {
                // Preservar ediciones aún no volcadas a disco si el streamer vuelve a cargar este chunk.
                Arc::clone(unsaved)
            } else if let Some(deferred) = self
                .deferred_dirty_chunks
                .remove(&(self.active_dimension, pos))
            {
                self.dirty_chunks.insert(pos);
                deferred
            } else if self.use_saved_deltas && self.saved_delta_positions.contains(&pos) {
                Arc::new(overlay_saved_chunk_in_dimension(
                    &self.storage,
                    self.active_dimension,
                    chunk,
                ))
            } else {
                Arc::new(chunk)
            };
            let is_empty_chunk = final_arc.non_empty_brick_count() == 0;
            self.chunks.insert(pos, final_arc);
            self.bump_chunk_revision(pos);

            if is_empty_chunk {
                continue;
            }

            let chunk_center_x = (pos.0.x as f32 + 0.5) * CHUNK_SIZE as f32;
            let chunk_center_y = (pos.0.y as f32 + 0.5) * CHUNK_SIZE as f32;
            let chunk_center_z = (pos.0.z as f32 + 0.5) * CHUNK_SIZE as f32;
            if self.brickmap_enabled
                && (chunk_center_x - self.brickmap_center.x).abs() <= brickmap_half_xz + 32.0
                && (chunk_center_y - self.brickmap_center.y).abs() <= brickmap_half_y + 32.0
                && (chunk_center_z - self.brickmap_center.z).abs() <= brickmap_half_xz + 32.0
            {
                self.brickmap_needs_refresh = true;
            }

            self.mesh_queue.insert(pos);

            let full_radius = full_lod_radius_for(rd);
            if chebyshev_dist(pos, center_cx, center_cz) <= full_radius + 1 {
                for neighbor in cardinal_neighbors(pos) {
                    if chebyshev_dist(neighbor, center_cx, center_cz) <= full_radius
                        && self
                            .chunks
                            .get(&neighbor)
                            .is_some_and(|c| c.non_empty_brick_count() > 0)
                        && self.chunk_has_or_pending_full_lod(neighbor)
                    {
                        self.mesh_queue.insert(neighbor);
                    }
                }
            }
        }

        // 3. Detectar transiciones LOD (Full <-> LOD2 <-> LOD4)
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
                if self.chunks.contains_key(&pos)
                    && should_transition_lod(pending.lod, pos, center_cx, center_cz, rd)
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

        // 5. Despachar nuevos trabajos de meshing al pool en segundo plano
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
                candidates
                    .select_nth_unstable_by(available_mesh_slots, |a, b| a.0.total_cmp(&b.0));
                candidates.truncate(available_mesh_slots);
            }
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            for (_, pos) in candidates {
                self.mesh_queue.remove(&pos);
                let Some(chunk_arc) = self.chunks.get(&pos).map(Arc::clone) else {
                    continue;
                };
                if chunk_arc.non_empty_brick_count() == 0 {
                    continue;
                }
                let lod = desired_lod(pos, center_cx, center_cz, rd);
                let neighbor_arcs = if lod == ChunkLod::Full {
                    gather_neighbor_arcs(&self.chunks, pos)
                } else {
                    [None, None, None, None, None, None]
                };
                let revision = self.bump_chunk_revision(pos);
                self.mesh_in_flight.insert(pos, (lod, revision));
                self.mesh_pool.dispatch(
                    Arc::clone(&self.epoch),
                    current_epoch,
                    revision,
                    pos,
                    lod,
                    chunk_arc,
                    neighbor_arcs,
                );
            }
        }

        // 6. Subir mallas listas a GPU (incluyendo `mesh.translucent` vía `upsert_chunk`)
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
                    self.uploaded_lods.insert(pos, done.lod);
                    uploaded_chunks_this_frame += 1;
                    if should_transition_lod(done.lod, pos, center_cx, center_cz, rd) {
                        self.mesh_queue.insert(pos);
                    }
                }
            }
        }

        // 7. Disparar reconstrucción ASÍNCRONA de GPU Brickmap
        let bm_kick_start = Instant::now();
        if self.brickmap_enabled {
            let dist_from_bm_xz = (focus_pos.x - self.brickmap_center.x)
                .hypot(focus_pos.z - self.brickmap_center.z);
            let desired_bm_cy =
                compute_brickmap_center_y_in_dimension(focus_pos.y, self.active_dimension) as f32;
            let dist_from_bm_y = (desired_bm_cy - self.brickmap_center.y).abs();
            let should_rebuild_bm = !self.brickmap_in_flight
                && (dist_from_bm_xz > BRICKMAP_RECENTER_DIST
                    || dist_from_bm_y >= BRICKMAP_RECENTER_Y_DIST
                    || (self.brickmap_needs_refresh
                        && self.last_brickmap_refresh.elapsed().as_secs_f32()
                            >= BRICKMAP_PERIODIC_REFRESH_SECS));
            if should_rebuild_bm {
                self.kick_async_brickmap_rebuild(focus_pos);
            }
        }
        brickmap_us = brickmap_us.saturating_add(bm_kick_start.elapsed().as_micros() as u32);

        // 8. Recentrar nubes macro si el jugador viajó lejos
        let dist_from_clouds =
            (focus_pos.x - self.cloud_center.x).hypot(focus_pos.z - self.cloud_center.z);
        if self.active_dimension != DimensionId::Umbra
            && dist_from_clouds > CLOUD_RECENTER_DIST
            && !uploaded_brickmap_this_frame
            && uploaded_chunks_this_frame == 0
            && upload_start.elapsed() < MAX_GPU_UPLOAD_BUDGET
        {
            self.upload_clouds_around(focus_pos, renderer);
        }

        let total_us = total_start.elapsed().as_micros() as u32;
        StreamingTimings {
            chunk_stream_us: total_us.saturating_sub(brickmap_us),
            brickmap_us,
        }
    }

    /// Reconstruye y sube el `GpuBrickmapVolume` de forma síncrona (usado en `reload_around` y QA shots).
    pub fn rebuild_and_upload_brickmap(&mut self, focus_pos: Vec3, renderer: &mut VoxRenderer) {
        self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
        self.brickmap_builder.drain_stale();
        let cx = focus_pos.x.round() as i32;
        let cy = compute_brickmap_center_y_in_dimension(focus_pos.y, self.active_dimension);
        let cz = focus_pos.z.round() as i32;
        self.brickmap = build_brickmap_from_arcs([cx, cy, cz], &self.chunks);
        self.brickmap_center = Vec3::new(cx as f32, cy as f32, cz as f32);
        self.brickmap_needs_refresh = false;
        self.brickmap_in_flight = false;
        self.pending_brickmap_edits.clear();
        self.last_brickmap_refresh = Instant::now();
        renderer.upload_brickmap_volume(&self.brickmap);
    }

    /// Clona únicamente los handles `Arc<Chunk64>` que intersectan el volumen `48×24×48` (~5 µs).
    fn kick_async_brickmap_rebuild(&mut self, focus_pos: Vec3) {
        let cx = focus_pos.x.round() as i32;
        let cy = compute_brickmap_center_y_in_dimension(focus_pos.y, self.active_dimension);
        let cz = focus_pos.z.round() as i32;
        let center_world = [cx, cy, cz];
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

    /// Edita un único voxel en vivo (romper o colocar) con latencia instantánea (<1 ms)
    /// y marca el chunk para persistencia atómica en regiones empaquetadas `.voxr`.
    pub fn edit_voxel(
        &mut self,
        world_pos: WorldPos,
        new_voxel: VoxelId,
        renderer: &mut VoxRenderer,
    ) -> bool {
        let cs = CHUNK_SIZE as i64;
        let (min_y_exclusive, max_y_exclusive) = match self.active_dimension {
            DimensionId::Overworld => (BEDROCK_CEILING_Y, WORLD_MAX_Y),
            DimensionId::Aetherium => (AETHERIUM_MIN_Y - 1, AETHERIUM_MAX_Y),
            DimensionId::Umbra => (UMBRA_BEDROCK_TOP_Y, UMBRA_MAX_Y),
        };
        if world_pos.y <= min_y_exclusive || world_pos.y >= max_y_exclusive {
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

        self.dirty_chunks.insert(chunk_pos);
        self.saved_delta_positions.insert(chunk_pos);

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

            let center = Vec3::new(
                world_pos.x as f32 + 0.5,
                world_pos.y as f32 + 0.5,
                world_pos.z as f32 + 0.5,
            );
            renderer.mark_probes_stale(center, 24.0);
        }
        true
    }

    /// Teletransporta el mundo a cualquiera de los 24 biomas de Overworld usando `locate_biome`.
    /// Si el jugador estaba en Aetherium o Umbra, vuelca chunks modificados y vuelve limpiamente a Overworld.
    pub fn teleport_to_biome(
        &mut self,
        biome: BiomeId,
        current_pos: Vec3,
        renderer: &mut VoxRenderer,
    ) -> Vec3 {
        if self.active_dimension != DimensionId::Overworld {
            if let Err(err) = self.flush_dirty_chunks() {
                tracing::warn!("{err}");
                self.preserve_unsaved_dirty_chunks();
            }
            self.active_dimension = DimensionId::Overworld;
            self.streamer.set_dimension(DimensionId::Overworld);
            self.saved_delta_positions = if self.use_saved_deltas {
                list_saved_positions_for_dimension(&self.storage, DimensionId::Overworld)
            } else {
                HashSet::new()
            };
            renderer.clear_world_chunks();
            renderer.set_dimension(DimensionId::Overworld);
            let (def_feet, def_yaw, def_pitch) =
                compute_spawn_for_dimension(&self.generator, DimensionId::Overworld);
            self.default_spawn_feet = def_feet;
            self.default_spawn_yaw = def_yaw;
            self.default_spawn_pitch = def_pitch;
        }
        let origin = [current_pos.x.round() as i64, current_pos.z.round() as i64];
        let [tx, tz] = locate_biome(self.seed, origin, biome);
        let focus_y = self.generator.spawn_height(tx, tz) as f32 + 4.0;
        let focus = Vec3::new(tx as f32 + 0.5, focus_y, tz as f32 + 0.5);
        self.reload_around(focus, self.streamer.config().sync_core_radius, renderer);
        self.find_safe_standing_pos(tx, tz)
    }

    /// Regenera todo el mundo con una nueva semilla, limpiando regiones `.voxr` y deltas `.voxc`
    /// anteriores para evitar contaminación y reconstruyendo el spawn clásico de Overworld.
    pub fn regenerate_seed(
        &mut self,
        new_seed: u64,
        renderer: &mut VoxRenderer,
    ) -> (Vec3, f32, f32) {
        self.clear_saved_chunk_deltas();
        self.dirty_chunks.clear();
        self.use_saved_deltas = true;
        self.seed = new_seed;
        self.active_dimension = DimensionId::Overworld;
        self.generator = Arc::new(BaselineGenerator::new(new_seed));
        self.streamer.set_dimension(DimensionId::Overworld);
        renderer.clear_world_chunks();
        renderer.set_dimension(DimensionId::Overworld);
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

    /// Elimina archivos `.voxc` heredados y regiones `.voxr` de todas las dimensiones (al regenerar semilla)
    /// e invalida la caché en memoria `region_index_cache` de `WorldStorage`.
    fn clear_saved_chunk_deltas(&mut self) {
        if let Err(err) = self.storage.clear_saved_chunks() {
            tracing::warn!("No se pudieron limpiar los chunks guardados anteriores: {err}");
            self.storage.clear_region_index_cache();
        }
        self.saved_delta_positions.clear();
        self.dirty_chunks.clear();
        self.deferred_dirty_chunks.clear();
    }

    /// Carga síncronamente un radio completo de chunks alrededor de `focus` (preservando `active_dimension`).
    pub fn reload_around(
        &mut self,
        focus: Vec3,
        sync_radius: i32,
        renderer: &mut VoxRenderer,
    ) {
        if let Err(err) = self.flush_dirty_chunks() {
            tracing::warn!("{err}");
            self.preserve_unsaved_dirty_chunks();
        }

        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
        self.mesh_pool.drain_stale();
        self.brickmap_builder.drain_stale();

        let clamped_sync = sync_radius.clamp(1, 6);
        let rd = self.render_distance().max(clamped_sync);
        let (min_cy, max_cy) = self.active_dimension.chunk_y_range();
        if self.streamer.config().sync_core_radius == clamped_sync {
            self.streamer.set_render_distance(rd);
            self.streamer
                .set_lod4_extra_chunks(lod4_extra_chunks_for(rd));
            self.streamer.reset(self.generator.clone());
            self.streamer.set_dimension(self.active_dimension);
        } else {
            let cfg = StreamerConfig {
                sync_core_radius: clamped_sync,
                render_distance_chunks: rd,
                lod4_extra_chunks: lod4_extra_chunks_for(rd),
                min_chunk_y: min_cy,
                max_chunk_y: max_cy,
                max_in_flight: 32,
                frustum_bonus: 3.5,
                unload_margin: 2,
                worker_threads: 0,
            };
            self.streamer = ChunkStreamer::new(self.generator.clone(), cfg);
            self.streamer.set_dimension(self.active_dimension);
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
        renderer.set_dimension(self.active_dimension);

        let core = self.streamer.generate_sync_core(focus);
        let mut coords = Vec::with_capacity(core.len());
        let dim = self.active_dimension;
        for chunk in core {
            let pos = chunk.pos;
            let final_arc = if let Some(deferred) = self.deferred_dirty_chunks.remove(&(dim, pos)) {
                self.dirty_chunks.insert(pos);
                deferred
            } else if self.use_saved_deltas && self.saved_delta_positions.contains(&pos) {
                Arc::new(overlay_saved_chunk_in_dimension(&self.storage, dim, chunk))
            } else {
                Arc::new(chunk)
            };
            let non_empty = final_arc.non_empty_brick_count() > 0;
            self.chunks.insert(pos, final_arc);
            if non_empty {
                coords.push(pos);
            }
        }

        self.mesh_and_upload_batch_force_full(&coords, renderer);
        if self.brickmap_enabled {
            self.rebuild_and_upload_brickmap(focus, renderer);
            renderer.invalidate_all_probes();
        }
        self.upload_clouds_around(focus, renderer);
    }

    /// Carga síncronamente una vista panorámica de 3 niveles (Full interior + LOD2 medio + LOD4 horizonte)
    /// para la suite de capturas QA (`--capture-shots`) en la dimensión activa (`Overworld`/`Aetherium`/`Umbra`).
    pub fn reload_around_with_lod(
        &mut self,
        focus: Vec3,
        full_radius: i32,
        lod2_radius: i32,
        lod4_radius: i32,
        renderer: &mut VoxRenderer,
    ) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.brickmap_gen.fetch_add(1, Ordering::AcqRel);
        self.mesh_pool.drain_stale();
        self.brickmap_builder.drain_stale();

        let full_r = full_radius.clamp(1, 6);
        let lod2_r = lod2_radius.max(full_r).min(10);
        let lod4_r = lod4_radius.max(lod2_r).min(14);
        let rd = self.render_distance().max(lod2_r);
        self.streamer.set_render_distance(rd);
        self.streamer
            .set_lod4_extra_chunks((lod4_r - rd).max(lod4_extra_chunks_for(rd)));
        self.streamer.reset(self.generator.clone());
        self.streamer.set_dimension(self.active_dimension);

        self.chunks.clear();
        self.uploaded_lods.clear();
        self.mesh_queue.clear();
        self.mesh_in_flight.clear();
        self.ready_meshes.clear();
        self.chunk_revisions.clear();
        self.dirty_chunks.clear();
        self.last_lod_scan_key = None;
        self.brickmap_in_flight = false;
        self.pending_brickmap_edits.clear();
        renderer.clear_chunks();
        renderer.set_dimension(self.active_dimension);

        let center_cx = (focus.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (focus.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let active_dim = self.active_dimension;

        let mut coords_with_lod: Vec<(ChunkPos, ChunkLod)> = Vec::new();
        for dz in -lod4_r..=lod4_r {
            for dx in -lod4_r..=lod4_r {
                let cheb = dx.abs().max(dz.abs());
                let lod = if cheb <= full_r {
                    ChunkLod::Full
                } else if cheb <= lod2_r {
                    ChunkLod::Lod2
                } else {
                    ChunkLod::Lod4
                };
                let (min_cy, max_cy) =
                    if active_dim == DimensionId::Overworld && focus.y >= 16.0 && cheb > 2 {
                        (0, WORLD_MAX_CHUNK_Y)
                    } else {
                        self.streamer.active_chunk_y_range(focus.y, dx, dz)
                    };
                for cy in min_cy..=max_cy {
                    coords_with_lod.push((ChunkPos::new(center_cx + dx, cy, center_cz + dz), lod));
                }
            }
        }

        let generator = Arc::clone(&self.generator);
        let generated: Vec<(ChunkLod, Chunk64)> = self.mesh_pool.pool.install(|| {
            coords_with_lod
                .par_iter()
                .map(|&(pos, lod)| (lod, generator.generate_chunk_for_dimension(pos, active_dim)))
                .collect()
        });

        let mut to_mesh: Vec<(ChunkPos, ChunkLod)> = Vec::with_capacity(generated.len());
        for (lod, chunk) in generated {
            let pos = chunk.pos;
            let non_empty = chunk.non_empty_brick_count() > 0;
            self.chunks.insert(pos, Arc::new(chunk));
            if non_empty {
                to_mesh.push((pos, lod));
            }
        }

        let chunks_ref = &self.chunks;
        let built: Vec<(ChunkPos, ChunkLod, ChunkMesh)> = self.mesh_pool.pool.install(|| {
            to_mesh
                .par_iter()
                .map(|&(pos, lod)| {
                    let chunk = &chunks_ref[&pos];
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
                                flora: MeshData::default(),
                                water: MeshData::default(),
                                translucent: MeshData::default(),
                            },
                            ChunkLod::Lod4 => ChunkMesh {
                                opaque: scratch.mesh_chunk_lod4(chunk),
                                foliage: MeshData::default(),
                                flora: MeshData::default(),
                                water: MeshData::default(),
                                translucent: MeshData::default(),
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

        if self.brickmap_enabled {
            self.rebuild_and_upload_brickmap(focus, renderer);
            renderer.invalidate_all_probes();
        }
        self.upload_clouds_around(focus, renderer);
    }

    /// Calcula una posición segura de pie en `(wx, wz)` respetando la geometría vertical de la dimensión activa.
    pub fn find_safe_standing_pos(&self, wx: i64, wz: i64) -> Vec3 {
        match self.active_dimension {
            DimensionId::Overworld => {
                let top_y = WORLD_MAX_Y - 4;
                for wy in (SEA_LEVEL..top_y).rev() {
                    let below = self.get_voxel_world(wx, wy - 1, wz);
                    let feet = self.get_voxel_world(wx, wy, wz);
                    let head = self.get_voxel_world(wx, wy + 1, wz);
                    if !below.is_passable()
                        && !below.is_foliage()
                        && below != VoxelId::LAVA_MAGMA
                        && feet.is_passable()
                        && !feet.is_water()
                        && head.is_passable()
                        && !head.is_water()
                    {
                        return Vec3::new(wx as f32 + 0.5, wy as f32 + 0.05, wz as f32 + 0.5);
                    }
                }
                for wy in (SEA_LEVEL..top_y).rev() {
                    let below = self.get_voxel_world(wx, wy - 1, wz);
                    let feet = self.get_voxel_world(wx, wy, wz);
                    let head = self.get_voxel_world(wx, wy + 1, wz);
                    if !below.is_passable()
                        && below != VoxelId::LAVA_MAGMA
                        && feet.is_passable()
                        && head.is_passable()
                    {
                        return Vec3::new(wx as f32 + 0.5, wy as f32 + 0.05, wz as f32 + 0.5);
                    }
                }
                let h = self
                    .generator
                    .spawn_height(wx, wz)
                    .clamp(SEA_LEVEL + 2, top_y);
                Vec3::new(wx as f32 + 0.5, h as f32 + 2.0, wz as f32 + 0.5)
            }
            DimensionId::Aetherium => {
                for wy in (24..(AETHERIUM_MAX_Y - 4)).rev() {
                    let below = self.get_voxel_world(wx, wy - 1, wz);
                    let feet = self.get_voxel_world(wx, wy, wz);
                    let head = self.get_voxel_world(wx, wy + 1, wz);
                    if !below.is_passable()
                        && !below.is_foliage()
                        && below != VoxelId::LAVA_MAGMA
                        && feet.is_passable()
                        && !feet.is_water()
                        && head.is_passable()
                        && !head.is_water()
                    {
                        return Vec3::new(wx as f32 + 0.5, wy as f32 + 0.05, wz as f32 + 0.5);
                    }
                }
                find_dimension_spawn(self.seed, DimensionId::Aetherium)
            }
            DimensionId::Umbra => {
                // Buscar de abajo hacia arriba dentro de la caverna catedralicia (evita el techo abovedado y lava).
                for wy in (UMBRA_LAVA_LEVEL + 2)..116 {
                    let below = self.get_voxel_world(wx, wy - 1, wz);
                    let feet = self.get_voxel_world(wx, wy, wz);
                    let head = self.get_voxel_world(wx, wy + 1, wz);
                    if !below.is_passable()
                        && !below.is_foliage()
                        && below != VoxelId::LAVA_MAGMA
                        && feet.is_passable()
                        && !feet.is_water()
                        && head.is_passable()
                        && !head.is_water()
                    {
                        return Vec3::new(wx as f32 + 0.5, wy as f32 + 0.05, wz as f32 + 0.5);
                    }
                }
                find_dimension_spawn(self.seed, DimensionId::Umbra)
            }
        }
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

    /// Vuelca los chunks modificados a regiones `.voxr` y guarda `world.toml` con el estado completo v4
    /// (posición del jugador segura dentro de límites dimensionales, hora, modo de movimiento, dimensión activa y clima).
    pub fn save_metadata(
        &mut self,
        player: &PlayerController,
        time_of_day: f32,
        weather_kind: WeatherKind,
    ) -> Result<(), String> {
        if let Err(err) = self.flush_dirty_chunks() {
            tracing::warn!("{err}");
        }
        // Nunca persistir una coordenada Y en el vacío (p. ej. tras caer bajo Aetherium `y < -76`).
        let min_safe_y = vox_physics::dimension_min_safe_y(self.active_dimension);
        let safe_pos = if player.position.is_finite() && player.position.y >= min_safe_y {
            player.position
        } else {
            self.find_safe_standing_pos(
                self.default_spawn_feet.x.round() as i64,
                self.default_spawn_feet.z.round() as i64,
            )
        };
        let meta = WorldMetadata {
            name: self.world_name.clone(),
            seed: self.seed,
            player_pos: safe_pos.to_array(),
            player_yaw: player.yaw,
            player_pitch: player.pitch,
            time_of_day,
            walk_mode: matches!(player.mode, vox_physics::MovementMode::Walk),
            modified_chunks: self.storage.count_saved_chunks(),
            active_dimension: self.active_dimension,
            weather_kind,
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
            || self
                .ready_meshes
                .get(&pos)
                .is_some_and(|m| m.lod == ChunkLod::Full)
    }

    fn upload_clouds_around(&mut self, focus: Vec3, renderer: &mut VoxRenderer) {
        if self.active_dimension == DimensionId::Umbra {
            renderer.upload_clouds(&[]);
            return;
        }
        let radius_world =
            ((self.streamer.total_stream_radius() as i64 + 1) * CHUNK_SIZE as i64).max(512);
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

    /// Usado únicamente durante el arranque inicial (`upload_initial_to_renderer`).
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
                                flora: MeshData::default(),
                                water: MeshData::default(),
                                translucent: MeshData::default(),
                            },
                            ChunkLod::Lod4 => ChunkMesh {
                                opaque: scratch.mesh_chunk_lod4(chunk),
                                foliage: MeshData::default(),
                                flora: MeshData::default(),
                                water: MeshData::default(),
                                translucent: MeshData::default(),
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

    /// Meshea en paralelo en detalle completo (`Full`) para teletransporte, cambio dimensional y respawn.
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

/// Rango de niebla atmosférica `(start, end)` en metros para un radio horizontal de chunks cargado.
#[inline]
pub fn fog_range_for_radius(radius_chunks: i32) -> (f32, f32) {
    let world_half = (radius_chunks.max(4) as f32 + 0.4) * CHUNK_SIZE as f32;
    (world_half * 0.42, world_half * 0.98)
}

/// Calcula el centro vertical inteligente `center_world[1]` del GPU Brickmap (`BRICKMAP_H = 24` = 192 m)
/// para Overworld `Y ∈ [-256, +320]`.
#[allow(dead_code)]
#[inline]
pub fn compute_brickmap_center_y(focus_y: f32) -> i32 {
    compute_brickmap_center_y_in_dimension(focus_y, DimensionId::Overworld)
}

/// Calcula el centro vertical inteligente `center_world[1]` del GPU Brickmap adaptado al rango Y
/// de la dimensión activa (`Overworld [-256, 320]`, `Aetherium [-64, 256]`, `Umbra [-128, 192]`).
#[inline]
pub fn compute_brickmap_center_y_in_dimension(focus_y: f32, dim: DimensionId) -> i32 {
    let b = BRICK_SIZE as i32;
    let half_bricks = (BRICKMAP_H as i32) / 2; // 12 -> 96 m por debajo y 96 m por encima
    let (dim_min_y, dim_max_y) = dim.y_range();
    let min_origin_by = (dim_min_y as i32).div_euclid(b);
    let max_origin_by = (dim_max_y as i32).div_euclid(b) - BRICKMAP_H as i32;

    let origin_by = match dim {
        DimensionId::Overworld => {
            if focus_y >= 16.0 {
                let base_by = (focus_y / b as f32).floor() as i32;
                (base_by - 5).clamp(0, max_origin_by)
            } else {
                let base_by = (focus_y / b as f32).floor() as i32;
                (base_by - half_bricks).clamp(min_origin_by, max_origin_by)
            }
        }
        DimensionId::Aetherium => {
            let base_by = (focus_y / b as f32).floor() as i32;
            (base_by - 8).clamp(min_origin_by, max_origin_by)
        }
        DimensionId::Umbra => {
            // Cubre simultáneamente el río de magma (-24), los mesetas (+20..+64) y los arcos del techo (+125..+160)
            let base_by = (focus_y / b as f32).floor() as i32;
            (base_by - 8).clamp(min_origin_by, max_origin_by)
        }
    };
    (origin_by + half_bricks) * b
}

/// Ancho del anillo extra de horizonte LOD4 según `render_distance`.
#[inline]
pub const fn lod4_extra_chunks_for(render_distance: i32) -> i32 {
    if render_distance < LOD2_MIN_RENDER_DISTANCE {
        0
    } else {
        DEFAULT_LOD4_EXTRA_CHUNKS
    }
}

/// Distancia horizontal Chebyshev en chunks respecto al centro `(center_cx, center_cz)`.
#[inline]
pub fn chebyshev_dist(pos: ChunkPos, center_cx: i32, center_cz: i32) -> i32 {
    (pos.0.x - center_cx).abs().max((pos.0.z - center_cz).abs())
}

#[inline]
pub const fn full_lod_radius_for(render_distance: i32) -> i32 {
    if render_distance < LOD2_MIN_RENDER_DISTANCE {
        LOW_PRESET_FULL_LOD_RADIUS
    } else {
        INNER_FULL_LOD_RADIUS
    }
}

#[inline]
pub const fn lod2_max_radius_for(render_distance: i32) -> i32 {
    if render_distance < LOD2_MIN_RENDER_DISTANCE {
        LOW_PRESET_LOD2_MAX_RADIUS
    } else {
        MID_LOD2_MAX_RADIUS
    }
}

#[inline]
pub fn desired_lod(pos: ChunkPos, center_cx: i32, center_cz: i32, render_distance: i32) -> ChunkLod {
    let dist = chebyshev_dist(pos, center_cx, center_cz);
    if dist <= full_lod_radius_for(render_distance) {
        ChunkLod::Full
    } else if dist <= lod2_max_radius_for(render_distance) {
        ChunkLod::Lod2
    } else {
        ChunkLod::Lod4
    }
}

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
    let lod2_r = lod2_max_radius_for(render_distance);
    match current {
        ChunkLod::Full => dist >= full_r + 2,
        ChunkLod::Lod2 => dist <= full_r || dist >= lod2_r + 2,
        ChunkLod::Lod4 => dist <= lod2_r,
    }
}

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
        ChunkLod::Lod4 => 14.0,
    };
    dist - 3.0 * align + lod_penalty + (pos.0.y.abs() as f32) * 0.12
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
    let mut snapshot = Vec::with_capacity(196);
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

/// Construye en arranque o al cambiar de dimensión el conjunto O(1) de posiciones guardadas
/// usando lectura acotada solo-cabecera de regiones `.voxr` (cero cargas de archivo completo a RAM)
/// más respaldo transparente de `.voxc` heredados en Overworld.
fn list_saved_positions_for_dimension(storage: &WorldStorage, dim: DimensionId) -> HashSet<ChunkPos> {
    let mut out = HashSet::new();
    if let Ok(packed) = storage.list_region_chunk_positions(dim) {
        out.extend(packed);
    }
    if dim == DimensionId::Overworld
        && let Ok(legacy) = storage.list_saved_chunk_positions()
    {
        out.extend(legacy);
    }
    out
}

fn overlay_saved_chunk_in_dimension(
    storage: &WorldStorage,
    dim: DimensionId,
    generated: Chunk64,
) -> Chunk64 {
    let pos = generated.pos;
    match storage.load_chunk_in_dimension(dim, pos) {
        Ok(Some(saved)) => saved,
        Ok(None) => generated,
        Err(err) => {
            tracing::warn!(
                "Chunk guardado corrupto o incompatible {:?} en {} ({err}); usando procedural",
                pos,
                dim.slug()
            );
            generated
        }
    }
}

/// Posición inicial mirando sobre el bosque de abedules/otoño y el río hacia la
/// Gran Ciudadela Gótica ("The Lift") en `[72, -56]`.
pub fn compute_monolith_vista_spawn(generator: &BaselineGenerator) -> (Vec3, f32, f32) {
    let sx = DEFAULT_SPAWN_XZ[0].round() as i64;
    let sz = DEFAULT_SPAWN_XZ[1].round() as i64;
    let sy = generator.spawn_height(sx, sz) as f32 + 1.0;
    let citadel_y =
        generator.spawn_height(SPAWN_CITADEL_POS[0], SPAWN_CITADEL_POS[1]) as f32 + 64.0;

    let origin = Vec3::new(sx as f32 + 0.5, sy + 1.6, sz as f32 + 0.5);
    let target = Vec3::new(
        SPAWN_CITADEL_POS[0] as f32 + 0.5,
        citadel_y,
        SPAWN_CITADEL_POS[1] as f32 + 0.5,
    );
    let dir = (target - origin).normalize();
    let yaw = dir.z.atan2(dir.x);
    let pitch = dir.y.asin().clamp(-0.6, 0.55);
    (Vec3::new(sx as f32 + 0.5, sy, sz as f32 + 0.5), yaw, pitch)
}

/// Calcula el punto de llegada seguro y ángulo panorámico inicial para cualquier dimensión v4.
pub fn compute_spawn_for_dimension(
    generator: &BaselineGenerator,
    dim: DimensionId,
) -> (Vec3, f32, f32) {
    match dim {
        DimensionId::Overworld => compute_monolith_vista_spawn(generator),
        DimensionId::Aetherium => {
            let feet = find_dimension_spawn(generator.seed.0, DimensionId::Aetherium);
            let origin = feet + Vec3::new(0.0, 1.6, 0.0);
            let target = Vec3::new(
                AETHERIUM_SUN_TEMPLE_POS[0] as f32 + 0.5,
                feet.y + 4.5,
                AETHERIUM_SUN_TEMPLE_POS[1] as f32 + 0.5,
            );
            let dir = (target - origin).normalize_or_zero();
            let yaw = dir.z.atan2(dir.x);
            let pitch = dir.y.asin().clamp(-0.35, 0.35);
            (feet, yaw, pitch)
        }
        DimensionId::Umbra => {
            let feet = find_dimension_spawn(generator.seed.0, DimensionId::Umbra);
            let origin = feet + Vec3::new(0.0, 1.6, 0.0);
            let target = Vec3::new(
                UMBRA_RETURN_PORTAL_POS[0] as f32 * 0.4,
                feet.y + 2.0,
                -42.0,
            );
            let dir = (target - origin).normalize_or_zero();
            let yaw = dir.z.atan2(dir.x);
            let pitch = dir.y.asin().clamp(-0.35, 0.35);
            (feet, yaw, pitch)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_tier_lod_switching_and_hysteresis_cover_low_and_high_presets() {
        assert_eq!(lod4_extra_chunks_for(5), 0);
        assert_eq!(desired_lod(ChunkPos::new(2, 0, -2), 0, 0, 5), ChunkLod::Full);
        assert_eq!(desired_lod(ChunkPos::new(3, 0, 0), 0, 0, 5), ChunkLod::Lod2);
        assert_eq!(desired_lod(ChunkPos::new(5, 0, 0), 0, 0, 5), ChunkLod::Lod2);
        assert!(should_transition_lod(ChunkLod::Lod2, ChunkPos::new(2, 0, 0), 0, 0, 5));
        assert!(!should_transition_lod(ChunkLod::Full, ChunkPos::new(3, 0, 0), 0, 0, 5));
        assert!(should_transition_lod(ChunkLod::Full, ChunkPos::new(4, 0, 0), 0, 0, 5));

        assert_eq!(lod4_extra_chunks_for(9), DEFAULT_LOD4_EXTRA_CHUNKS);
        assert_eq!(desired_lod(ChunkPos::new(0, 0, 0), 0, 0, 9), ChunkLod::Full);
        assert_eq!(desired_lod(ChunkPos::new(4, 0, -4), 0, 0, 9), ChunkLod::Full);
        assert_eq!(desired_lod(ChunkPos::new(5, 0, 0), 0, 0, 9), ChunkLod::Lod2);
        assert_eq!(desired_lod(ChunkPos::new(7, 2, -6), 0, 0, 9), ChunkLod::Lod2);
        assert_eq!(desired_lod(ChunkPos::new(8, 0, 0), 0, 0, 9), ChunkLod::Lod4);
        assert_eq!(desired_lod(ChunkPos::new(-13, 1, 9), 0, 0, 9), ChunkLod::Lod4);

        assert!(should_transition_lod(ChunkLod::Lod2, ChunkPos::new(4, 0, 0), 0, 0, 9));
        assert!(!should_transition_lod(ChunkLod::Lod2, ChunkPos::new(5, 0, 0), 0, 0, 9));
        assert!(!should_transition_lod(ChunkLod::Full, ChunkPos::new(5, 0, 0), 0, 0, 9));
        assert!(should_transition_lod(ChunkLod::Full, ChunkPos::new(6, 0, 0), 0, 0, 9));

        assert!(should_transition_lod(ChunkLod::Lod4, ChunkPos::new(7, 0, 0), 0, 0, 9));
        assert!(!should_transition_lod(ChunkLod::Lod4, ChunkPos::new(8, 0, 0), 0, 0, 9));
        assert!(!should_transition_lod(ChunkLod::Lod2, ChunkPos::new(8, 0, 0), 0, 0, 9));
        assert!(should_transition_lod(ChunkLod::Lod2, ChunkPos::new(9, 0, 0), 0, 0, 9));
    }

    #[test]
    fn brickmap_vertical_sliding_spans_all_three_dimensions() {
        let half = (BRICKMAP_H * BRICK_SIZE / 2) as i32; // 96

        let cy_magma = compute_brickmap_center_y(-224.0);
        assert_eq!(cy_magma - half, -256);
        assert_eq!(cy_magma + half, -64);

        let cy_abyss = compute_brickmap_center_y(-112.0);
        assert!(cy_abyss - half <= -180 && cy_abyss + half >= -32);

        let cy_valley = compute_brickmap_center_y(56.0);
        assert!(cy_valley - half <= 32 && cy_valley + half >= 200);

        let cy_vista = compute_brickmap_center_y(88.0);
        assert!(cy_vista - half <= 48 && cy_vista + half >= 232);

        let cy_alpine = compute_brickmap_center_y(250.0);
        assert_eq!(cy_alpine + half, 320);
        assert_eq!(cy_alpine - half, 128);

        // Aetherium [-64, 256]
        let cy_aether = compute_brickmap_center_y_in_dimension(102.0, DimensionId::Aetherium);
        assert!(cy_aether - half >= -64 && cy_aether + half <= 256);

        // Umbra [-128, 192]
        let cy_umbra = compute_brickmap_center_y_in_dimension(24.0, DimensionId::Umbra);
        assert!(cy_umbra - half >= -128 && cy_umbra + half <= 192);
    }

    #[test]
    fn async_mesh_pool_meshes_full_with_translucent_lod2_and_lod4_off_main_thread() {
        let pool = AsyncMeshPool::new();
        let epoch = Arc::new(AtomicU64::new(1));

        let mut c0 = Chunk64::new_empty(ChunkPos::new(0, 0, 0));
        c0.fill_brick(0, 0, 0, VoxelId::STONE);
        c0.set(10, 12, 10, VoxelId::LEAVES_BIRCH);
        c0.set(4, 8, 4, VoxelId::TALL_GRASS);
        c0.set(12, 12, 12, VoxelId::WATER);
        c0.set(14, 12, 14, VoxelId::STAINED_GLASS_CYAN);
        let arc0 = Arc::new(c0);

        pool.dispatch(
            Arc::clone(&epoch),
            1,
            1,
            ChunkPos::new(0, 0, 0),
            ChunkLod::Full,
            Arc::clone(&arc0),
            [None, None, None, None, None, None],
        );
        pool.dispatch(
            Arc::clone(&epoch),
            1,
            2,
            ChunkPos::new(6, 0, 0),
            ChunkLod::Lod2,
            Arc::clone(&arc0),
            [None, None, None, None, None, None],
        );
        pool.dispatch(
            Arc::clone(&epoch),
            1,
            3,
            ChunkPos::new(10, 0, 0),
            ChunkLod::Lod4,
            Arc::clone(&arc0),
            [None, None, None, None, None, None],
        );

        let mut got_full = false;
        let mut got_lod2 = false;
        let mut got_lod4 = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !(got_full && got_lod2 && got_lod4) && Instant::now() < deadline {
            if let Ok(done) = pool.rx.recv_timeout(Duration::from_millis(50)) {
                assert_eq!(done.epoch, 1);
                match done.lod {
                    ChunkLod::Full => {
                        assert!(!done.mesh.opaque.is_empty());
                        assert!(!done.mesh.foliage.is_empty());
                        assert!(!done.mesh.flora.is_empty());
                        assert!(!done.mesh.water.is_empty());
                        assert!(!done.mesh.translucent.is_empty());
                        got_full = true;
                    }
                    ChunkLod::Lod2 => {
                        assert!(!done.mesh.opaque.is_empty());
                        assert!(done.mesh.foliage.is_empty());
                        assert!(done.mesh.flora.is_empty());
                        assert!(done.mesh.water.is_empty());
                        assert!(done.mesh.translucent.is_empty());
                        got_lod2 = true;
                    }
                    ChunkLod::Lod4 => {
                        assert!(!done.mesh.opaque.is_empty());
                        assert!(done.mesh.foliage.is_empty());
                        assert!(done.mesh.flora.is_empty());
                        assert!(done.mesh.water.is_empty());
                        assert!(done.mesh.translucent.is_empty());
                        got_lod4 = true;
                    }
                }
            }
        }
        assert!(
            got_full && got_lod2 && got_lod4,
            "Full, LOD2, and LOD4 jobs must all complete"
        );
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

        let snapshot = collect_brickmap_chunk_arcs([0, 96, 0], &map);
        assert_eq!(snapshot.len(), 1);

        builder.dispatch(BrickmapJob {
            epoch: 7,
            generation: 1,
            center_world: [0, 96, 0],
            chunks: snapshot.clone(),
        });

        Arc::make_mut(map.get_mut(&ChunkPos::ZERO).unwrap()).set(15, 20, 15, VoxelId::AIR);

        builder.dispatch(BrickmapJob {
            epoch: 7,
            generation: 2,
            center_world: [0, 96, 0],
            chunks: snapshot,
        });

        let completed = builder
            .done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("brickmap job should finish");
        assert_eq!(completed.epoch, 7);
        assert_eq!(completed.generation, 2);
        assert_eq!(
            completed.volume.sample_voxel(15, 20, 15),
            VoxelId::GLOW_MUSHROOM_CYAN
        );
        assert_eq!(completed.volume.sample_voxel(2, 2, 2), VoxelId::STONE);

        let mut bm = completed.volume;
        assert!(bm.patch_voxel(15, 20, 15, VoxelId::AIR));
        assert_eq!(bm.sample_voxel(15, 20, 15), VoxelId::AIR);
    }

    #[test]
    fn world_session_skips_brickmap_when_disabled_and_flushes_packed_regions_per_dimension() {
        let tmp_saves = std::env::temp_dir().join(format!(
            "vox_perf_world_session_v4_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_saves);

        let mut session = WorldSession::open_and_boot(
            &tmp_saves,
            "low_mode_test",
            2026,
            5,
            [0.0, 0.0],
            true,
            false,
        )
        .expect("boot WorldSession with brickmap disabled");

        assert!(!session.is_brickmap_enabled());
        assert_eq!(session.active_dimension, DimensionId::Overworld);
        assert_eq!(session.brickmap.detailed_brick_count(), 0);
        assert!(!session.chunks.is_empty());
        assert!(session.chunks.keys().all(|p| p.0.y >= -1));
        assert_eq!(session.total_stream_radius(), 5);

        // Mutate a chunk and flush to packed `.voxr` region in Overworld
        let edit_pos = ChunkPos::new(0, 0, 0);
        if let Some(ch) = session.chunks.get_mut(&edit_pos) {
            Arc::make_mut(ch).set(7, 45, 7, VoxelId::GOLD_BLOCK);
            session.dirty_chunks.insert(edit_pos);
        }
        let flushed = session.flush_dirty_chunks().expect("flush dirty chunks");
        assert_eq!(flushed, 1);
        assert_eq!(session.dirty_chunk_count(), 0);
        assert!(session.storage.count_region_files() >= 1);

        let loaded = session
            .storage
            .load_chunk_in_dimension(DimensionId::Overworld, edit_pos)
            .expect("load chunk from .voxr")
            .expect("chunk must exist in .voxr");
        assert_eq!(loaded.get(7, 45, 7), VoxelId::GOLD_BLOCK);
        assert!(
            session
                .storage
                .load_chunk_in_dimension(DimensionId::Aetherium, edit_pos)
                .expect("aetherium region check")
                .is_none(),
            "Overworld edits must stay isolated from Aetherium"
        );

        // Booting directly into Aetherium & Umbra works cleanly with dimension-specific chunks
        let aether = WorldSession::open_and_boot_in_dimension(
            &tmp_saves,
            "aether_boot_test",
            2026,
            DimensionId::Aetherium,
            5,
            [0.0, 0.0],
            None,
            false,
            false,
        )
        .expect("boot Aetherium session");
        assert_eq!(aether.active_dimension, DimensionId::Aetherium);
        assert!(!aether.chunks.is_empty());

        let umbra = WorldSession::open_and_boot_in_dimension(
            &tmp_saves,
            "umbra_boot_test",
            2026,
            DimensionId::Umbra,
            5,
            [0.0, 0.0],
            None,
            false,
            false,
        )
        .expect("boot Umbra session");
        assert_eq!(umbra.active_dimension, DimensionId::Umbra);
        assert!(!umbra.chunks.is_empty());

        session.enable_brickmap_sync_for_boot(Vec3::new(0.0, 56.0, 0.0));
        assert!(session.is_brickmap_enabled());
        assert!(session.brickmap.detailed_brick_count() > 0);
        session.set_brickmap_enabled(false, Vec3::new(0.0, 56.0, 0.0));
        assert!(!session.is_brickmap_enabled());
        assert_eq!(session.brickmap.detailed_brick_count(), 0);

        let _ = std::fs::remove_dir_all(&tmp_saves);
    }

    #[test]
    fn save_metadata_never_persists_out_of_bounds_void_y_and_safe_standing_handles_builds() {
        let tmp_saves = std::env::temp_dir().join(format!(
            "vox_void_safe_meta_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_saves);

        let mut aether = WorldSession::open_and_boot_in_dimension(
            &tmp_saves,
            "aether_void_guard",
            2026,
            DimensionId::Aetherium,
            5,
            [0.0, 0.0],
            None,
            true,
            false,
        )
        .expect("boot Aetherium session");

        // Simular jugador cayendo al vacío bajo AETHERIUM_MIN_SAFE_Y (-76)
        let mut fallen_player =
            PlayerController::new(Vec3::new(0.0, -140.0, 0.0)).with_dimension_bounds(DimensionId::Aetherium);
        fallen_player.yaw = 0.5;
        fallen_player.pitch = -0.2;
        aether
            .save_metadata(&fallen_player, 10.5, WeatherKind::Clear)
            .expect("save metadata safely");

        let loaded_meta = aether
            .storage
            .load_metadata()
            .expect("load world.toml after void guard");
        assert!(
            loaded_meta.player_pos[1] >= vox_physics::dimension_min_safe_y(DimensionId::Aetherium),
            "world.toml must never save void Y coordinate (got {:?})",
            loaded_meta.player_pos
        );

        // Construir bloques sólidos directamente sobre el spawn de Aetherium: find_safe_standing_pos debe elevar al jugador
        let sx = aether.default_spawn_feet.x.floor() as i64;
        let sy = aether.default_spawn_feet.y.floor() as i64;
        let sz = aether.default_spawn_feet.z.floor() as i64;
        for dy in 0..=4 {
            let wp = WorldPos::new(sx, sy + dy, sz);
            let cpos = ChunkPos::from_world_pos(wp, CHUNK_SIZE as i64);
            if let Some(ch) = aether.chunks.get_mut(&cpos) {
                Arc::make_mut(ch).set(
                    wp.x.rem_euclid(CHUNK_SIZE as i64) as usize,
                    wp.y.rem_euclid(CHUNK_SIZE as i64) as usize,
                    wp.z.rem_euclid(CHUNK_SIZE as i64) as usize,
                    VoxelId::MARBLE,
                );
            }
        }
        let safe = aether.find_safe_standing_pos(sx, sz);
        assert!(
            safe.y >= (sy + 5) as f32,
            "Aetherium find_safe_standing_pos must stand above saved blocks over spawn (got {safe:?}, base sy={sy})"
        );
        assert!(
            aether
                .get_voxel_world(sx, safe.y.floor() as i64, sz)
                .is_passable()
                && aether
                    .get_voxel_world(sx, safe.y.floor() as i64 + 1, sz)
                    .is_passable(),
            "Safe standing pos must have clear headroom"
        );

        // Verificar que preserve_unsaved_dirty_chunks + flush_dirty_chunks retienen ediciones diferidas
        let edit_pos = ChunkPos::new(0, 1, 0);
        if let Some(ch) = aether.chunks.get_mut(&edit_pos) {
            Arc::make_mut(ch).set(4, 4, 4, VoxelId::GOLD_BLOCK);
            aether.dirty_chunks.insert(edit_pos);
        }
        assert_eq!(aether.dirty_chunk_count(), 1);
        aether.preserve_unsaved_dirty_chunks();
        assert_eq!(aether.dirty_chunk_count(), 1);
        let flushed = aether
            .flush_dirty_chunks()
            .expect("flush deferred dirty chunks");
        assert_eq!(flushed, 1);
        assert_eq!(aether.dirty_chunk_count(), 0);

        let _ = std::fs::remove_dir_all(&tmp_saves);
    }
}
