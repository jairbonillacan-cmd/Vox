//! Sesión de mundo de `vox-client`:
//! - Streaming infinito asíncrono (`ChunkStreamer`, `sync_core_radius = 2` -> arranque <100 ms)
//! - Overlay de deltas persistidos por el jugador (`WorldStorage`)
//! - Meshing paralelo con `rayon` + `MesherScratch` (`mesh_chunk` para detalle completo y
//!   `mesh_chunk_lod2` para anillo exterior cuando `render_distance >= 7`)
//! - Subida incremental limitada por presupuesto (~6 chunks/frame) para cero tirones
//! - Mantenimiento y parcheo instantáneo de `GpuBrickmapVolume` + invalidación local de probes RTGI

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use rayon::prelude::*;
use vox_core::{BiomeId, ChunkPos, WorldPos};
use vox_physics::PlayerController;
use vox_render::renderer::VoxRenderer;
use vox_storage::{WorldMetadata, WorldStorage};
use vox_voxel::{
    CHUNK_SIZE, Chunk64, VoxelId,
    brickmap::GpuBrickmapVolume,
    mesher::{ChunkMesh, ChunkNeighbors, MeshData, MesherScratch},
};
use vox_worldgen::{
    BaselineGenerator, ChunkStreamer, SEA_LEVEL, StreamerConfig, locate_biome,
    structures::SPAWN_MONOLITH_POS,
};

/// Altura vertical media del mundo (cubre `y ∈ [0, 128)` con `BRICKMAP_H = 16` bricks de `8³`).
const BRICKMAP_CENTER_Y: i32 = 64;
/// Distancia horizontal (en bloques) antes de recentrar el GPU Brickmap alrededor del jugador.
const BRICKMAP_RECENTER_DIST: f32 = 40.0;
/// Distancia horizontal antes de regenerar las nubes macro alrededor del jugador.
const CLOUD_RECENTER_DIST: f32 = 220.0;
/// Presupuesto por defecto de subidas a VRAM por frame para mantener frametimes planos sin tirones.
pub const DEFAULT_UPLOAD_BUDGET_PER_FRAME: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkLod {
    Full,
    Lod2,
}

enum BuiltMesh {
    Full(ChunkMesh),
    Lod2(MeshData),
}

pub struct WorldSession {
    pub world_name: String,
    pub seed: u64,
    pub storage: WorldStorage,
    use_saved_deltas: bool,
    pub generator: Arc<BaselineGenerator>,
    pub streamer: ChunkStreamer,
    pub chunks: HashMap<ChunkPos, Chunk64>,
    uploaded_lods: HashMap<ChunkPos, ChunkLod>,
    mesh_queue: HashSet<ChunkPos>,
    pub brickmap: GpuBrickmapVolume,
    brickmap_center: Vec3,
    brickmap_needs_refresh: bool,
    last_brickmap_refresh: Instant,
    cloud_center: Vec3,
    pub default_spawn_feet: Vec3,
    pub default_spawn_yaw: f32,
    pub default_spawn_pitch: f32,
}

impl WorldSession {
    /// Abre almacenamiento, crea el generador + `ChunkStreamer`, genera el núcleo síncrono
    /// (`sync_core_radius = 2`) en paralelo y aplica los deltas guardados en disco.
    pub fn open_and_boot(
        saves_dir: &Path,
        world_name: &str,
        seed: u64,
        render_distance_chunks: u32,
        initial_focus_xz: [f32; 2],
        use_saved_deltas: bool,
    ) -> Result<Self, String> {
        let storage = WorldStorage::open(saves_dir, world_name)
            .map_err(|e| format!("No se pudo abrir almacenamiento de mundo '{world_name}': {e}"))?;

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

        let mut chunks = HashMap::with_capacity(core_chunks.len() * 4);
        let mut mesh_queue = HashSet::with_capacity(core_chunks.len());
        for chunk in core_chunks {
            let pos = chunk.pos;
            let final_chunk = if use_saved_deltas {
                overlay_saved_delta(&storage, chunk)
            } else {
                chunk
            };
            chunks.insert(pos, final_chunk);
            mesh_queue.insert(pos);
        }

        let brickmap_center = Vec3::new(initial_focus_xz[0], BRICKMAP_CENTER_Y as f32, initial_focus_xz[1]);
        let brickmap = GpuBrickmapVolume::build_from_chunks(
            [
                brickmap_center.x.round() as i32,
                BRICKMAP_CENTER_Y,
                brickmap_center.z.round() as i32,
            ],
            &chunks,
        );

        Ok(Self {
            world_name: world_name.to_string(),
            seed,
            storage,
            use_saved_deltas,
            generator,
            streamer,
            chunks,
            uploaded_lods: HashMap::new(),
            mesh_queue,
            brickmap,
            brickmap_center,
            brickmap_needs_refresh: false,
            last_brickmap_refresh: Instant::now(),
            cloud_center: Vec3::new(initial_focus_xz[0], 0.0, initial_focus_xz[1]),
            default_spawn_feet,
            default_spawn_yaw,
            default_spawn_pitch,
        })
    }

    /// Sube el núcleo inicial ya generado, el GPU Brickmap y las nubes macro al renderer.
    pub fn upload_initial_to_renderer(&mut self, renderer: &mut VoxRenderer, focus_pos: Vec3) {
        let upload_start = Instant::now();
        let coords: Vec<ChunkPos> = self.mesh_queue.drain().collect();
        self.mesh_and_upload_batch(&coords, focus_pos, renderer);
        renderer.upload_brickmap_volume(&self.brickmap);
        self.upload_clouds_around(focus_pos, renderer);

        let (loaded, oq, fq, wq) = renderer.detailed_stats_summary();
        tracing::info!(
            "Núcleo inicial subido en {:.2} ms | Chunks VRAM: {} | Quads opacos: {} | follaje: {} | agua: {} | Brickmap slots: {}",
            upload_start.elapsed().as_secs_f64() * 1000.0,
            loaded,
            oq,
            fq,
            wq,
            self.brickmap.detailed_brick_count()
        );
    }

    /// Actualiza la distancia de renderizado en vivo y recalcula transiciones LOD.
    pub fn set_render_distance(&mut self, render_distance_chunks: u32) {
        self.streamer
            .set_render_distance(render_distance_chunks.clamp(4, 14) as i32);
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

    /// Avanza el streaming asíncrono de chunks, descarga chunks lejanos, meshea en paralelo
    /// hasta `upload_budget` chunks/frame y mantiene el GPU Brickmap centrado en la cámara.
    pub fn tick_streaming(
        &mut self,
        focus_pos: Vec3,
        camera_forward: Vec3,
        renderer: &mut VoxRenderer,
        upload_budget: usize,
    ) {
        let budget = upload_budget.max(1);
        let update = self.streamer.update(focus_pos, camera_forward, budget);

        // 1. Descargar chunks fuera del rango de memoria
        for pos in update.unloaded {
            self.chunks.remove(&pos);
            self.uploaded_lods.remove(&pos);
            self.mesh_queue.remove(&pos);
            renderer.remove_chunk(pos);
        }

        // 2. Insertar chunks recién generados (aplicando deltas guardados del jugador)
        let center_cx = (focus_pos.x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let center_cz = (focus_pos.z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let brickmap_half = 192.0_f32;
        for chunk in update.loaded {
            let pos = chunk.pos;
            let final_chunk = if self.use_saved_deltas {
                overlay_saved_delta(&self.storage, chunk)
            } else {
                chunk
            };
            let chunk_center_x = (pos.0.x as f32 + 0.5) * CHUNK_SIZE as f32;
            let chunk_center_z = (pos.0.z as f32 + 0.5) * CHUNK_SIZE as f32;
            if (chunk_center_x - self.brickmap_center.x).abs() <= brickmap_half + 32.0
                && (chunk_center_z - self.brickmap_center.z).abs() <= brickmap_half + 32.0
            {
                self.brickmap_needs_refresh = true;
            }

            self.chunks.insert(pos, final_chunk);
            self.mesh_queue.insert(pos);

            // Re-meshear vecinos cardinales Full cercanos para sellar bordes sin saturar el streaming
            let d2_center = (pos.0.x - center_cx).pow(2) + (pos.0.z - center_cz).pow(2);
            if d2_center <= 20 {
                for neighbor in cardinal_neighbors(pos) {
                    if self.uploaded_lods.get(&neighbor) == Some(&ChunkLod::Full) {
                        self.mesh_queue.insert(neighbor);
                    }
                }
            }
        }

        // 3. Detectar transiciones LOD (Full <-> LOD2) para chunks ya cargados
        let rd = self.render_distance();
        for (&pos, &current_lod) in &self.uploaded_lods {
            let desired = desired_lod(pos, center_cx, center_cz, rd);
            if desired != current_lod {
                self.mesh_queue.insert(pos);
            }
        }

        // 4. Seleccionar hasta `budget` chunks más cercanos para meshear en paralelo y subir a GPU
        if !self.mesh_queue.is_empty() {
            let mut candidates: Vec<(i32, ChunkPos)> = self
                .mesh_queue
                .iter()
                .filter(|pos| self.chunks.contains_key(pos))
                .map(|&pos| {
                    let dx = pos.0.x - center_cx;
                    let dz = pos.0.z - center_cz;
                    (dx * dx + dz * dz, pos)
                })
                .collect();

            if candidates.len() > budget {
                candidates.select_nth_unstable_by_key(budget, |&(d2, _)| d2);
                candidates.truncate(budget);
            }

            let batch: Vec<ChunkPos> = candidates.into_iter().map(|(_, p)| p).collect();
            for &pos in &batch {
                self.mesh_queue.remove(&pos);
            }
            self.mesh_and_upload_batch(&batch, focus_pos, renderer);
        }

        // 5. Recentrar GPU Brickmap suavemente cuando el jugador avanza >32 bloques o llegan chunks cercanos
        let dist_from_bm = (focus_pos.x - self.brickmap_center.x)
            .hypot(focus_pos.z - self.brickmap_center.z);
        let should_rebuild_bm = dist_from_bm > BRICKMAP_RECENTER_DIST
            || (self.brickmap_needs_refresh && self.last_brickmap_refresh.elapsed().as_secs_f32() >= 1.25);
        if should_rebuild_bm {
            self.rebuild_and_upload_brickmap(focus_pos, renderer);
        }

        // 6. Recentrar nubes macro si el jugador viajó lejos
        let dist_from_clouds =
            (focus_pos.x - self.cloud_center.x).hypot(focus_pos.z - self.cloud_center.z);
        if dist_from_clouds > CLOUD_RECENTER_DIST {
            self.upload_clouds_around(focus_pos, renderer);
        }
    }

    /// Reconstruye y sube el `GpuBrickmapVolume` centrado horizontalmente en `focus_pos` (Y=0..128).
    pub fn rebuild_and_upload_brickmap(&mut self, focus_pos: Vec3, renderer: &mut VoxRenderer) {
        let cx = focus_pos.x.round() as i32;
        let cz = focus_pos.z.round() as i32;
        self.brickmap =
            GpuBrickmapVolume::build_from_chunks([cx, BRICKMAP_CENTER_Y, cz], &self.chunks);
        self.brickmap_center = Vec3::new(cx as f32, BRICKMAP_CENTER_Y as f32, cz as f32);
        self.brickmap_needs_refresh = false;
        self.last_brickmap_refresh = Instant::now();
        renderer.upload_brickmap_volume(&self.brickmap);
    }

    /// Edita un único voxel en vivo (romper o colocar):
    /// 1. Actualiza `Chunk64`
    /// 2. Re-meshea el chunk (y el vecino afectado si cae en frontera `0` o `63`) en <1 ms
    /// 3. Parchea `GpuBrickmapVolume` y sube a GPU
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

        let Some(chunk) = self.chunks.get_mut(&chunk_pos) else {
            return false;
        };
        if chunk.get(lx, ly, lz) == new_voxel {
            return false;
        }
        chunk.set(lx, ly, lz, new_voxel);

        // Guardar delta inmediatamente para persistencia instantánea sin pérdidas
        if let Err(err) = self.storage.save_chunk_delta(chunk_pos, chunk) {
            tracing::warn!("Error guardando delta del chunk {:?}: {err}", chunk_pos);
        }

        // Re-meshear inmediatamente el chunk editado y los vecinos tocados en frontera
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

        let mut scratch = MesherScratch::new();
        for pos in to_remesh {
            if let Some(ch) = self.chunks.get(&pos) {
                let neighbors = gather_neighbors(&self.chunks, pos);
                let mesh = scratch.mesh_chunk(ch, &neighbors);
                renderer.upsert_chunk(pos, &mesh);
                self.uploaded_lods.insert(pos, ChunkLod::Full);
                self.mesh_queue.remove(&pos);
            }
        }

        // Parcheo incremental O(1) del GPU Brickmap + subida
        let patched = self
            .brickmap
            .patch_voxel(world_pos.x, world_pos.y, world_pos.z, new_voxel);
        if patched {
            renderer.upload_brickmap_volume(&self.brickmap);
        } else {
            self.rebuild_and_upload_brickmap(world_pos.as_vec3(), renderer);
        }

        // Invalidate nearby Light Probes so caves/emissives/skylights react immediately!
        let center = Vec3::new(
            world_pos.x as f32 + 0.5,
            world_pos.y as f32 + 0.5,
            world_pos.z as f32 + 0.5,
        );
        renderer.mark_probes_stale(center, 24.0);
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

        self.reload_around(spawn_feet, self.streamer.config().sync_core_radius, renderer);
        let safe_feet =
            self.find_safe_standing_pos(spawn_feet.x.round() as i64, spawn_feet.z.round() as i64);
        self.default_spawn_feet = safe_feet;
        (safe_feet, spawn_yaw, spawn_pitch)
    }

    /// Elimina los archivos `.voxc` de chunks guardados en disco para este mundo (al regenerar semilla).
    fn clear_saved_chunk_deltas(&self) {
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
    }

    /// Carga síncronamente un radio completo de chunks alrededor de `focus` (usado en teletransporte y `--capture-shots`).
    /// Reutiliza el pool `rayon` existente vía `ChunkStreamer::reset` siempre que `sync_radius` no cambie.
    pub fn reload_around(
        &mut self,
        focus: Vec3,
        sync_radius: i32,
        renderer: &mut VoxRenderer,
    ) {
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
        renderer.clear_chunks();

        let core = self.streamer.generate_sync_core(focus);
        let mut coords = Vec::with_capacity(core.len());
        for chunk in core {
            let pos = chunk.pos;
            let final_chunk = if self.use_saved_deltas {
                overlay_saved_delta(&self.storage, chunk)
            } else {
                chunk
            };
            self.chunks.insert(pos, final_chunk);
            coords.push(pos);
        }

        // Meshear todo el radio síncrono en detalle completo (Full) en paralelo
        self.mesh_and_upload_batch_force_full(&coords, renderer);
        self.rebuild_and_upload_brickmap(focus, renderer);
        renderer.invalidate_all_probes();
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
        let h = self.generator.spawn_height(wx, wz).clamp(SEA_LEVEL + 2, cs * 2 - 4);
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

    fn mesh_and_upload_batch(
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

        let built: Vec<(ChunkPos, ChunkLod, BuiltMesh)> = coords
            .par_iter()
            .map_init(MesherScratch::new, |scratch, &pos| {
                let chunk = &chunks_ref[&pos];
                let lod = desired_lod(pos, center_cx, center_cz, rd);
                let mesh = match lod {
                    ChunkLod::Full => {
                        let neighbors = gather_neighbors(chunks_ref, pos);
                        BuiltMesh::Full(scratch.mesh_chunk(chunk, &neighbors))
                    }
                    ChunkLod::Lod2 => BuiltMesh::Lod2(scratch.mesh_chunk_lod2(chunk)),
                };
                (pos, lod, mesh)
            })
            .collect();

        for (pos, lod, built_mesh) in built {
            match built_mesh {
                BuiltMesh::Full(mesh) => renderer.upsert_chunk(pos, &mesh),
                BuiltMesh::Lod2(lod_mesh) => renderer.upsert_chunk_slices(
                    pos,
                    &lod_mesh.vertices,
                    &lod_mesh.indices,
                    &[],
                    &[],
                    &[],
                    &[],
                ),
            }
            self.uploaded_lods.insert(pos, lod);
        }
    }

    fn mesh_and_upload_batch_force_full(
        &mut self,
        coords: &[ChunkPos],
        renderer: &mut VoxRenderer,
    ) {
        if coords.is_empty() {
            return;
        }
        let chunks_ref = &self.chunks;
        let built: Vec<(ChunkPos, ChunkMesh)> = coords
            .par_iter()
            .map_init(MesherScratch::new, |scratch, &pos| {
                let chunk = &chunks_ref[&pos];
                let neighbors = gather_neighbors(chunks_ref, pos);
                (pos, scratch.mesh_chunk(chunk, &neighbors))
            })
            .collect();

        for (pos, mesh) in built {
            renderer.upsert_chunk(pos, &mesh);
            self.uploaded_lods.insert(pos, ChunkLod::Full);
        }
    }
}

/// Decide si un chunk debe meshearse en detalle completo o LOD 2× (`dist_chunks > rd - 2` cuando `rd >= 7`).
#[inline]
fn desired_lod(pos: ChunkPos, center_cx: i32, center_cz: i32, render_distance: i32) -> ChunkLod {
    if render_distance < 7 {
        return ChunkLod::Full;
    }
    let dx = (pos.0.x - center_cx) as f32;
    let dz = (pos.0.z - center_cz) as f32;
    let dist = dx.hypot(dz);
    if dist > (render_distance - 2) as f32 {
        ChunkLod::Lod2
    } else {
        ChunkLod::Full
    }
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
fn gather_neighbors(chunks: &HashMap<ChunkPos, Chunk64>, pos: ChunkPos) -> ChunkNeighbors<'_> {
    ChunkNeighbors {
        pos_x: chunks.get(&ChunkPos::new(pos.0.x + 1, pos.0.y, pos.0.z)),
        neg_x: chunks.get(&ChunkPos::new(pos.0.x - 1, pos.0.y, pos.0.z)),
        pos_y: chunks.get(&ChunkPos::new(pos.0.x, pos.0.y + 1, pos.0.z)),
        neg_y: chunks.get(&ChunkPos::new(pos.0.x, pos.0.y - 1, pos.0.z)),
        pos_z: chunks.get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z + 1)),
        neg_z: chunks.get(&ChunkPos::new(pos.0.x, pos.0.y, pos.0.z - 1)),
    }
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
    let monolith_y = generator.spawn_height(SPAWN_MONOLITH_POS[0], SPAWN_MONOLITH_POS[1]) as f32 + 18.0;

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
