//! Binary Greedy Meshing de alto rendimiento para `Chunk64` (64×64×64).
//!
//! Características:
//! - Culling por operaciones de bits de 64 bits (`col & !(col >> 1)`) en los 3 ejes.
//! - Culling sin costuras entre chunks vecinos (`ChunkNeighbors`).
//! - Winding CCW estrictamente hacia afuera en las 6 direcciones (`+X, -X, +Y, -Y, +Z, -Z`).
//! - Fusión 2D Greedy por plano combinando `(VoxelId, AO de 4 esquinas, anclaje de viento)`.
//! - Smooth Vertex Ambient Occlusion (4 niveles) con flip de diagonal anti-artefactos.
//! - Amortiguación automática de `WIND_SWAY` en vértices de follaje adyacentes a sólidos rígidos
//!   (troncos, rocas, suelo) para evitar al 100% grietas parpadeantes hacia el cielo.
//! - Separación limpia en 4 flujos: `opaque`, `foliage`, `flora` (`ALPHA_CUTOUT` 3D cruzada + flecos
//!   plumosos sub-voxel en copas) y `water` (con caras laterales contra aire).
//! - Generadores rápidos **LOD 2×** (`mesh_chunk_lod2`, `64³ -> 32³`) y **LOD 4×** (`mesh_chunk_lod4`,
//!   `64³ -> 16³` mega-horizonte) compatibles con el mismo formato compacto `PackedVoxelVertex` de 8 bytes.

use vox_core::ChunkPos;

use crate::{BRICK_SIZE, BRICKS_PER_AXIS, Brick, CHUNK_SIZE, Chunk64, MATERIAL_COUNT, VoxelId};

const PADDED: usize = CHUNK_SIZE + 2; // 66 (1 voxel de borde por lado para vecinos y AO)
const LOD2_SIZE: usize = CHUNK_SIZE / 2; // 32
const LOD4_SIZE: usize = CHUNK_SIZE / 4; // 16

/// Flags de material empaquetados en los bits 26..32 de `PackedVoxelVertex::packed_pos`.
pub mod vertex_flags {
    pub const WIND_SWAY: u32 = 1 << 0;
    pub const EMISSIVE: u32 = 1 << 1;
    pub const WATER: u32 = 1 << 2;
    /// Geometría recortada por alfa (`cull_mode: None`, discard `alpha < 0.45`):
    /// flora 3D cruzada (`X`-quads), nenúfares planos y flecos plumosos exteriores de copas.
    pub const ALPHA_CUTOUT: u32 = 1 << 3;
    /// Bloques translúcidos con alpha-blending (vidrios, vitrales y núcleos de portal).
    pub const TRANSLUCENT: u32 = 1 << 4;
    /// Flora volumétrica estrellada de 3 planos (`0°`, `60°`, `120°`) para `FERN`, `TALL_GRASS` y
    /// `WILDFLOWER_BLUE`: `face_dir ∈ {2, 6, 7}` selecciona el plano y `voxel.wgsl::vs_main` aplica
    /// altura determinista (`0.72m..1.25m`), inclinación suave y apertura exterior de frondas en helechos.
    pub const FLORA_STAR: u32 = 1 << 5;
}

/// Vértice ultracompacto de 8 bytes por vértice (32 bytes por quad).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PackedVoxelVertex {
    /// - bits  0..7 : `x` local (`0..=64`)
    /// - bits  7..14: `y` local (`0..=64`)
    /// - bits 14..21: `z` local (`0..=64`)
    /// - bits 21..24: `face_dir` (`0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z`)
    /// - bits 24..26: `ao` (`0..=3`, donde `3` = sin oclusión)
    /// - bits 26..32: `flags` (`WIND_SWAY | EMISSIVE | WATER | ALPHA_CUTOUT`)
    pub packed_pos: u32,
    /// - bits  0..16: `tex_layer` (índice en `Texture2DArray` 16×16)
    /// - bits 16..24: `tile_u` (`0..=64`, repetición greedy U)
    /// - bits 24..32: `tile_v` (`0..=64`, repetición greedy V)
    pub packed_tex: u32,
}

impl PackedVoxelVertex {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        x: u32,
        y: u32,
        z: u32,
        face_dir: u8,
        ao: u8,
        flags: u32,
        tex_layer: u16,
        tile_u: u32,
        tile_v: u32,
    ) -> Self {
        let packed_pos = (x & 0x7F)
            | ((y & 0x7F) << 7)
            | ((z & 0x7F) << 14)
            | (((face_dir as u32) & 0x7) << 21)
            | (((ao as u32) & 0x3) << 24)
            | ((flags & 0x3F) << 26);
        let packed_tex = (tex_layer as u32) | ((tile_u & 0xFF) << 16) | ((tile_v & 0xFF) << 24);
        Self {
            packed_pos,
            packed_tex,
        }
    }

    /// Decodifica la posición local `[x, y, z]` en `0..=64`.
    #[inline]
    pub const fn decode_pos(self) -> [u32; 3] {
        [
            self.packed_pos & 0x7F,
            (self.packed_pos >> 7) & 0x7F,
            (self.packed_pos >> 14) & 0x7F,
        ]
    }

    /// Decodifica la dirección de cara (`0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z`).
    #[inline]
    pub const fn decode_face_dir(self) -> u8 {
        ((self.packed_pos >> 21) & 0x7) as u8
    }

    /// Decodifica el nivel de oclusión ambiental (`0..=3`).
    #[inline]
    pub const fn decode_ao(self) -> u8 {
        ((self.packed_pos >> 24) & 0x3) as u8
    }

    /// Decodifica la máscara de flags (`vertex_flags`).
    #[inline]
    pub const fn decode_flags(self) -> u32 {
        (self.packed_pos >> 26) & 0x3F
    }

    /// Decodifica el índice de capa en `Texture2DArray`.
    #[inline]
    pub const fn decode_tex_layer(self) -> u16 {
        (self.packed_tex & 0xFFFF) as u16
    }

    /// Decodifica las coordenadas UV greedy `[tile_u, tile_v]`.
    #[inline]
    pub const fn decode_uv(self) -> [u32; 2] {
        [(self.packed_tex >> 16) & 0xFF, (self.packed_tex >> 24) & 0xFF]
    }
}

/// Malla compacta lista para subir a GPU.
#[derive(Debug, Clone, Default)]
pub struct MeshData {
    pub vertices: Vec<PackedVoxelVertex>,
    pub indices: Vec<u32>,
}

impl MeshData {
    #[inline]
    pub fn quad_count(&self) -> usize {
        self.indices.len() / 6
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }
}

/// Alias ergonómico para un flujo de vértices/índices dentro de [`ChunkMesh`].
pub type MeshStream = MeshData;

/// Resultado completo del meshing de un `Chunk64`, separado en 5 pasadas limpias.
#[derive(Debug, Clone, Default)]
pub struct ChunkMesh {
    /// Terreno sólido, rocas, troncos, arquitectura y emisivos no-follaje.
    pub opaque: MeshData,
    /// Volumen interior de copas de árboles (`LEAVES_*`) con anclaje anti-grietas contra sólidos rígidos.
    pub foliage: MeshData,
    /// Flora 3D cruzada (`TALL_GRASS`, `WILDFLOWER_*`, `LAVENDER_TUFT`, `FERN`, `LILYPAD`, `CORAL_*`)
    /// y flecos plumosos sub-voxel exteriores de copas (`ALPHA_CUTOUT`, doble cara).
    pub flora: MeshData,
    /// Agua cristalina y pantanosa (superficie superior y bordes laterales/inferiores contra aire).
    pub water: MeshData,
    /// Vidrios, vitrales y cortinas emisivas de portal (`ALPHA_BLEND`).
    pub translucent: MeshStream,
}

impl ChunkMesh {
    #[inline]
    pub fn total_quads(&self) -> usize {
        self.opaque.quad_count()
            + self.foliage.quad_count()
            + self.flora.quad_count()
            + self.water.quad_count()
            + self.translucent.quad_count()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty()
            && self.foliage.is_empty()
            && self.flora.is_empty()
            && self.water.is_empty()
            && self.translucent.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.foliage.clear();
        self.flora.clear();
        self.water.clear();
        self.translucent.clear();
    }
}

/// Referencias opcionales a los 6 vecinos cardinales para culling perfecto en bordes.
#[derive(Default, Clone, Copy)]
pub struct ChunkNeighbors<'a> {
    pub pos_x: Option<&'a Chunk64>,
    pub neg_x: Option<&'a Chunk64>,
    pub pos_y: Option<&'a Chunk64>,
    pub neg_y: Option<&'a Chunk64>,
    pub pos_z: Option<&'a Chunk64>,
    pub neg_z: Option<&'a Chunk64>,
}

/// Buffer reutilizable por hilo worker para evitar asignaciones al meshear muchos chunks.
pub struct MesherScratch {
    voxels: Vec<VoxelId>,
    /// Máscara de ocupación opaca a lo largo de X (`[y][z]`, bit `x` en 0..64)
    opaque_x: Vec<u64>,
    /// Máscara de ocupación opaca a lo largo de Y (`[x][z]`, bit `y` en 0..64)
    opaque_y: Vec<u64>,
    /// Máscara de ocupación opaca a lo largo de Z (`[x][y]`, bit `z` en 0..64)
    opaque_z: Vec<u64>,
    /// Máscara de ocupación de agua a lo largo de X (`[y][z]`, bit `x` en 0..64)
    water_x: Vec<u64>,
    /// Máscara de ocupación de agua a lo largo de Y (`[x][z]`, bit `y` en 0..64)
    water_y: Vec<u64>,
    /// Máscara de ocupación de agua a lo largo de Z (`[x][y]`, bit `z` en 0..64)
    water_z: Vec<u64>,
    /// Máscara de ocupación translúcida (vidrios/portales) a lo largo de X (`[y][z]`, bit `x` en 0..64)
    translucent_x: Vec<u64>,
    /// Máscara de ocupación translúcida a lo largo de Y (`[x][z]`, bit `y` en 0..64)
    translucent_y: Vec<u64>,
    /// Máscara de ocupación translúcida a lo largo de Z (`[x][y]`, bit `z` en 0..64)
    translucent_z: Vec<u64>,
    has_water: bool,
    has_translucent: bool,
    has_coral: bool,
    has_tree_leaves: bool,
    /// Voxels de flora 3D cruzada / nenúfares / corales recopilados durante `load_chunk`.
    cross_flora: Vec<(u8, u8, u8, VoxelId)>,
    /// Coordenadas locales empaquetadas (`x | (y << 6) | (z << 12)`) de hojas de árbol del chunk.
    tree_leaf_cells: Vec<u32>,
    /// Celdas de aire interiores en frontera adyacentes a hojas de chunks vecinos.
    border_leaf_air: Vec<u32>,
    /// Bitset reutilizable (`[y * 64 + z]`, bit `x`) para deduplicar celdas de aire de flecos de copa.
    tuft_seen: Vec<u64>,
    /// Celdas de aire candidatas deduplicadas para emitir flecos plumosos exteriores.
    tuft_candidates: Vec<u32>,
    /// Planos de caras visibles reutilizables (`[slice][row]` bit col) para evitar grandes arrays en stack.
    pos_planes: Vec<u64>,
    neg_planes: Vec<u64>,
    /// Clave de fusión 2D por plano (`64×64`): 0 = sin cara visible.
    slice_mask: Vec<u32>,
    /// Buffers reutilizables para meshing rápido LOD 2× (`32³`).
    lod_voxels: Vec<VoxelId>,
    lod_occ_x: Vec<u32>,
    lod_occ_y: Vec<u32>,
    lod_occ_z: Vec<u32>,
    lod_pos_planes: Vec<u32>,
    lod_neg_planes: Vec<u32>,
    lod_slice_mask: Vec<u32>,
    /// Buffers reutilizables para meshing mega-horizonte LOD 4× (`16³`).
    lod4_voxels: Vec<VoxelId>,
    lod4_occ_x: Vec<u16>,
    lod4_occ_y: Vec<u16>,
    lod4_occ_z: Vec<u16>,
    lod4_pos_planes: Vec<u16>,
    lod4_neg_planes: Vec<u16>,
    lod4_slice_mask: Vec<u32>,
}

impl Default for MesherScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl MesherScratch {
    pub fn new() -> Self {
        Self {
            voxels: vec![VoxelId::AIR; PADDED * PADDED * PADDED],
            opaque_x: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            opaque_y: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            opaque_z: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            water_x: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            water_y: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            water_z: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            translucent_x: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            translucent_y: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            translucent_z: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            has_water: false,
            has_translucent: false,
            has_coral: false,
            has_tree_leaves: false,
            cross_flora: Vec::with_capacity(512),
            tree_leaf_cells: Vec::with_capacity(2048),
            border_leaf_air: Vec::with_capacity(128),
            tuft_seen: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            tuft_candidates: Vec::with_capacity(2048),
            pos_planes: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            neg_planes: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            slice_mask: vec![0; CHUNK_SIZE * CHUNK_SIZE],
            lod_voxels: vec![VoxelId::AIR; LOD2_SIZE * LOD2_SIZE * LOD2_SIZE],
            lod_occ_x: vec![0; LOD2_SIZE * LOD2_SIZE],
            lod_occ_y: vec![0; LOD2_SIZE * LOD2_SIZE],
            lod_occ_z: vec![0; LOD2_SIZE * LOD2_SIZE],
            lod_pos_planes: vec![0; LOD2_SIZE * LOD2_SIZE],
            lod_neg_planes: vec![0; LOD2_SIZE * LOD2_SIZE],
            lod_slice_mask: vec![0; LOD2_SIZE * LOD2_SIZE],
            lod4_voxels: vec![VoxelId::AIR; LOD4_SIZE * LOD4_SIZE * LOD4_SIZE],
            lod4_occ_x: vec![0; LOD4_SIZE * LOD4_SIZE],
            lod4_occ_y: vec![0; LOD4_SIZE * LOD4_SIZE],
            lod4_occ_z: vec![0; LOD4_SIZE * LOD4_SIZE],
            lod4_pos_planes: vec![0; LOD4_SIZE * LOD4_SIZE],
            lod4_neg_planes: vec![0; LOD4_SIZE * LOD4_SIZE],
            lod4_slice_mask: vec![0; LOD4_SIZE * LOD4_SIZE],
        }
    }

    #[inline]
    fn pad_idx(px: usize, py: usize, pz: usize) -> usize {
        px + pz * PADDED + py * PADDED * PADDED
    }

    #[inline]
    fn lod_idx(x: usize, y: usize, z: usize) -> usize {
        x + z * LOD2_SIZE + y * LOD2_SIZE * LOD2_SIZE
    }

    #[inline]
    fn lod4_idx(x: usize, y: usize, z: usize) -> usize {
        x + z * LOD4_SIZE + y * LOD4_SIZE * LOD4_SIZE
    }

    #[inline]
    fn get_padded(&self, px: usize, py: usize, pz: usize) -> VoxelId {
        self.voxels[Self::pad_idx(px, py, pz)]
    }

    #[inline]
    fn is_opaque_padded(&self, px: usize, py: usize, pz: usize) -> bool {
        self.voxels[Self::pad_idx(px, py, pz)].is_opaque()
    }

    /// Devuelve `true` si el vértice de grilla `(vx, vy, vz)` (en coordenadas padded `1..=65`)
    /// toca cualquiera de los 8 voxels vecinos que sea un sólido rígido no-follaje (p. ej. troncos, piedra, suelo).
    #[inline]
    fn vertex_touches_rigid_solid(&self, vx: usize, vy: usize, vz: usize) -> bool {
        for dy in 0..=1 {
            let py = vy - 1 + dy;
            for dz in 0..=1 {
                let pz = vz - 1 + dz;
                let base = Self::pad_idx(vx - 1, py, pz);
                let v0 = self.voxels[base];
                if v0.is_opaque() && !v0.is_foliage() {
                    return true;
                }
                let v1 = self.voxels[base + 1];
                if v1.is_opaque() && !v1.is_foliage() {
                    return true;
                }
            }
        }
        false
    }

    /// Calcula la máscara de 4 bits de viento para las 4 esquinas `(0,0), (1,0), (1,1), (0,1)`
    /// en el espacio `(u, v)` de la cara. Bit `1` = libre para ondear; bit `0` = anclado a sólido rígido.
    #[inline]
    fn compute_face_wind_mask(&self, px: usize, py: usize, pz: usize, face_dir: u8, id: VoxelId) -> u8 {
        if !id.has_wind_sway() {
            return 0;
        }
        let corners: [(usize, usize, usize); 4] = match face_dir {
            0 => [
                (px + 1, py, pz),
                (px + 1, py, pz + 1),
                (px + 1, py + 1, pz + 1),
                (px + 1, py + 1, pz),
            ],
            1 => [
                (px, py, pz),
                (px, py, pz + 1),
                (px, py + 1, pz + 1),
                (px, py + 1, pz),
            ],
            2 => [
                (px, py + 1, pz),
                (px + 1, py + 1, pz),
                (px + 1, py + 1, pz + 1),
                (px, py + 1, pz + 1),
            ],
            3 => [
                (px, py, pz),
                (px + 1, py, pz),
                (px + 1, py, pz + 1),
                (px, py, pz + 1),
            ],
            4 => [
                (px, py, pz + 1),
                (px + 1, py, pz + 1),
                (px + 1, py + 1, pz + 1),
                (px, py + 1, pz + 1),
            ],
            _ => [
                (px, py, pz),
                (px + 1, py, pz),
                (px + 1, py + 1, pz),
                (px, py + 1, pz),
            ],
        };

        let mut mask = 0u8;
        for (i, &(vx, vy, vz)) in corners.iter().enumerate() {
            if !self.vertex_touches_rigid_solid(vx, vy, vz) {
                mask |= 1u8 << i;
            }
        }
        mask
    }

    fn load_chunk(&mut self, chunk: &Chunk64, neighbors: &ChunkNeighbors<'_>) {
        self.voxels.fill(VoxelId::AIR);
        self.opaque_x.fill(0);
        self.opaque_y.fill(0);
        self.opaque_z.fill(0);
        self.water_x.fill(0);
        self.water_y.fill(0);
        self.water_z.fill(0);
        self.translucent_x.fill(0);
        self.translucent_y.fill(0);
        self.translucent_z.fill(0);
        self.has_water = false;
        self.has_translucent = false;
        self.has_coral = false;
        self.has_tree_leaves = false;
        self.cross_flora.clear();
        self.tree_leaf_cells.clear();
        self.border_leaf_air.clear();

        // 1. Desempaquetar centro saltando bricks vacíos en O(1)
        for by in 0..BRICKS_PER_AXIS {
            for bz in 0..BRICKS_PER_AXIS {
                for bx in 0..BRICKS_PER_AXIS {
                    if !chunk.is_brick_occupied(bx, by, bz) {
                        continue;
                    }
                    let ox = bx * BRICK_SIZE;
                    let oy = by * BRICK_SIZE;
                    let oz = bz * BRICK_SIZE;
                    match chunk.brick(bx, by, bz) {
                        Brick::Empty => {}
                        Brick::Uniform(id) => {
                            let is_op = id.is_opaque();
                            let is_wat = id.is_water();
                            let is_trans = id.is_translucent();
                            let is_cross = id.is_cross_flora();
                            let is_leaf = id.is_tree_leaves();
                            if is_wat {
                                self.has_water = true;
                            }
                            if is_trans {
                                self.has_translucent = true;
                            }
                            if is_cross && id.is_submerged_coral() {
                                self.has_coral = true;
                            }
                            if is_leaf {
                                self.has_tree_leaves = true;
                            }
                            for ly in 0..BRICK_SIZE {
                                let y = oy + ly;
                                let y_shell = ly == 0 || ly == BRICK_SIZE - 1;
                                for lz in 0..BRICK_SIZE {
                                    let z = oz + lz;
                                    let z_shell = lz == 0 || lz == BRICK_SIZE - 1;
                                    let row_start = Self::pad_idx(ox + 1, y + 1, z + 1);
                                    self.voxels[row_start..row_start + BRICK_SIZE].fill(*id);
                                    if is_op {
                                        self.opaque_x[y * CHUNK_SIZE + z] |= 0xFFu64 << ox;
                                        for lx in 0..BRICK_SIZE {
                                            let x = ox + lx;
                                            self.opaque_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.opaque_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                            if is_leaf
                                                && (y_shell
                                                    || z_shell
                                                    || lx == 0
                                                    || lx == BRICK_SIZE - 1)
                                            {
                                                self.tree_leaf_cells
                                                    .push(pack_local_xyz(x, y, z));
                                            }
                                        }
                                    } else if is_wat {
                                        self.water_x[y * CHUNK_SIZE + z] |= 0xFFu64 << ox;
                                        for lx in 0..BRICK_SIZE {
                                            let x = ox + lx;
                                            self.water_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.water_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                        }
                                    } else if is_trans {
                                        self.translucent_x[y * CHUNK_SIZE + z] |= 0xFFu64 << ox;
                                        for lx in 0..BRICK_SIZE {
                                            let x = ox + lx;
                                            self.translucent_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.translucent_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                        }
                                    } else if is_cross {
                                        for lx in 0..BRICK_SIZE {
                                            self.cross_flora.push((
                                                (ox + lx) as u8,
                                                y as u8,
                                                z as u8,
                                                *id,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        Brick::Detailed(brick) => {
                            for ly in 0..BRICK_SIZE {
                                let y = oy + ly;
                                for lz in 0..BRICK_SIZE {
                                    let z = oz + lz;
                                    for lx in 0..BRICK_SIZE {
                                        let id = brick.get(lx, ly, lz);
                                        if id.is_air() {
                                            continue;
                                        }
                                        let x = ox + lx;
                                        self.voxels[Self::pad_idx(x + 1, y + 1, z + 1)] = id;
                                        if id.is_opaque() {
                                            self.opaque_x[y * CHUNK_SIZE + z] |= 1u64 << x;
                                            self.opaque_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.opaque_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                            if id.is_tree_leaves() {
                                                self.has_tree_leaves = true;
                                                self.tree_leaf_cells
                                                    .push(pack_local_xyz(x, y, z));
                                            }
                                        } else if id.is_water() {
                                            self.has_water = true;
                                            self.water_x[y * CHUNK_SIZE + z] |= 1u64 << x;
                                            self.water_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.water_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                        } else if id.is_translucent() {
                                            self.has_translucent = true;
                                            self.translucent_x[y * CHUNK_SIZE + z] |= 1u64 << x;
                                            self.translucent_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.translucent_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                        } else if id.is_cross_flora() {
                                            if id.is_submerged_coral() {
                                                self.has_coral = true;
                                            }
                                            self.cross_flora
                                                .push((x as u8, y as u8, z as u8, id));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Copiar 1 voxel de borde desde los 6 vecinos cardinales (culling + flecos sin costuras)
        if let Some(n) = neighbors.neg_x {
            for y in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let nid = n.get(CHUNK_SIZE - 1, y, z);
                    self.voxels[Self::pad_idx(0, y + 1, z + 1)] = nid;
                    if nid.is_tree_leaves() && self.get_padded(1, y + 1, z + 1).is_air() {
                        self.has_tree_leaves = true;
                        self.border_leaf_air.push(pack_local_xyz(0, y, z));
                    }
                }
            }
        }
        if let Some(n) = neighbors.pos_x {
            for y in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let nid = n.get(0, y, z);
                    self.voxels[Self::pad_idx(CHUNK_SIZE + 1, y + 1, z + 1)] = nid;
                    if nid.is_tree_leaves() && self.get_padded(CHUNK_SIZE, y + 1, z + 1).is_air() {
                        self.has_tree_leaves = true;
                        self.border_leaf_air
                            .push(pack_local_xyz(CHUNK_SIZE - 1, y, z));
                    }
                }
            }
        }
        if let Some(n) = neighbors.neg_y {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let nid = n.get(x, CHUNK_SIZE - 1, z);
                    self.voxels[Self::pad_idx(x + 1, 0, z + 1)] = nid;
                    if nid.is_tree_leaves() && self.get_padded(x + 1, 1, z + 1).is_air() {
                        self.has_tree_leaves = true;
                        self.border_leaf_air.push(pack_local_xyz(x, 0, z));
                    }
                }
            }
        }
        if let Some(n) = neighbors.pos_y {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let nid = n.get(x, 0, z);
                    self.voxels[Self::pad_idx(x + 1, CHUNK_SIZE + 1, z + 1)] = nid;
                    if nid.is_tree_leaves() && self.get_padded(x + 1, CHUNK_SIZE, z + 1).is_air() {
                        self.has_tree_leaves = true;
                        self.border_leaf_air
                            .push(pack_local_xyz(x, CHUNK_SIZE - 1, z));
                    }
                }
            }
        }
        if let Some(n) = neighbors.neg_z {
            for x in 0..CHUNK_SIZE {
                for y in 0..CHUNK_SIZE {
                    let nid = n.get(x, y, CHUNK_SIZE - 1);
                    self.voxels[Self::pad_idx(x + 1, y + 1, 0)] = nid;
                    if nid.is_tree_leaves() && self.get_padded(x + 1, y + 1, 1).is_air() {
                        self.has_tree_leaves = true;
                        self.border_leaf_air.push(pack_local_xyz(x, y, 0));
                    }
                }
            }
        }
        if let Some(n) = neighbors.pos_z {
            for x in 0..CHUNK_SIZE {
                for y in 0..CHUNK_SIZE {
                    let nid = n.get(x, y, 0);
                    self.voxels[Self::pad_idx(x + 1, y + 1, CHUNK_SIZE + 1)] = nid;
                    if nid.is_tree_leaves() && self.get_padded(x + 1, y + 1, CHUNK_SIZE).is_air() {
                        self.has_tree_leaves = true;
                        self.border_leaf_air
                            .push(pack_local_xyz(x, y, CHUNK_SIZE - 1));
                    }
                }
            }
        }
    }

    #[inline]
    fn corner_ao(&self, side1: bool, side2: bool, corner: bool) -> u8 {
        if side1 && side2 {
            0
        } else {
            3 - (side1 as u8 + side2 as u8 + corner as u8)
        }
    }

    /// Calcula los 4 niveles de AO (esquinas `(0,0), (1,0), (1,1), (0,1)` en espacio `(u,v)` de la cara).
    #[inline]
    fn compute_face_ao(&self, px: usize, py: usize, pz: usize, face_dir: u8) -> [u8; 4] {
        // Posición del voxel de aire frente a la cara
        let (ax, ay, az) = match face_dir {
            0 => (px + 1, py, pz),
            1 => (px - 1, py, pz),
            2 => (px, py + 1, pz),
            3 => (px, py - 1, pz),
            4 => (px, py, pz + 1),
            _ => (px, py, pz - 1),
        };
        // Ejes tangentes (du, dv) alineados con el plano 2D del greedy mesher
        let (du, dv): ([isize; 3], [isize; 3]) = match face_dir {
            0 | 1 => ([0, 0, 1], [0, 1, 0]), // u=z, v=y
            2 | 3 => ([1, 0, 0], [0, 0, 1]), // u=x, v=z
            _ => ([1, 0, 0], [0, 1, 0]),     // u=x, v=y
        };

        let sample = |su: isize, sv: isize| -> bool {
            let sx = (ax as isize + du[0] * su + dv[0] * sv) as usize;
            let sy = (ay as isize + du[1] * su + dv[1] * sv) as usize;
            let sz = (az as isize + du[2] * su + dv[2] * sv) as usize;
            self.is_opaque_padded(sx, sy, sz)
        };

        let n_u = sample(-1, 0);
        let p_u = sample(1, 0);
        let n_v = sample(0, -1);
        let p_v = sample(0, 1);

        let ao00 = self.corner_ao(n_u, n_v, sample(-1, -1));
        let ao10 = self.corner_ao(p_u, n_v, sample(1, -1));
        let ao11 = self.corner_ao(p_u, p_v, sample(1, 1));
        let ao01 = self.corner_ao(n_u, p_v, sample(-1, 1));
        [ao00, ao10, ao11, ao01]
    }

    /// Genera la malla binaria + greedy para un chunk completo separada en `opaque`, `foliage`,
    /// `flora` (`ALPHA_CUTOUT` 3D cruzada + flecos plumosos exteriores de copas) y `water`.
    pub fn mesh_chunk(&mut self, chunk: &Chunk64, neighbors: &ChunkNeighbors<'_>) -> ChunkMesh {
        let mut out = ChunkMesh::default();
        if chunk.non_empty_brick_count() == 0 {
            return out;
        }
        self.load_chunk(chunk, neighbors);

        // --- 1. Geometría OPACA y FOLLAJE en las 6 direcciones mediante Bitwise Culling + Greedy 2D ---
        // +X (0) y -X (1): planos en x, coordenadas (u=z, v=y)
        self.mesh_axis_x(&mut out.opaque, &mut out.foliage);
        // +Y (2) y -Y (3): planos en y, coordenadas (u=x, v=z)
        self.mesh_axis_y(&mut out.opaque, &mut out.foliage);
        // +Z (4) y -Z (5): planos en z, coordenadas (u=x, v=y)
        self.mesh_axis_z(&mut out.opaque, &mut out.foliage);

        // --- 2. FLORA 3D CRUZADA (pastos, flores, helechos, nenúfares, corales) y FLECOS PLUMOSOS DE COPA ---
        if !self.cross_flora.is_empty() {
            self.mesh_cross_flora(chunk.pos, &mut out.flora);
        }
        if self.has_tree_leaves {
            self.mesh_canopy_tufts(chunk.pos, &mut out.flora);
        }

        // --- 3. AGUA en las 6 direcciones donde limita con aire (superficie + cascadas/bordes costeros) ---
        if self.has_water {
            self.mesh_water(&mut out.water);
        }

        // --- 4. TRANSLÚCIDOS (vidrios, vitrales y núcleos de portal) con culling entre bloques idénticos ---
        if self.has_translucent {
            self.mesh_translucent(&mut out.translucent);
        }

        out
    }

    /// Mesher rápido **LOD 2×**: downsamplea `64³ -> 32³` eligiendo el material dominante no-aire
    /// (omitiendo flora cruzada fina) por celda `2×2×2` y realiza greedy meshing a escala 2× (paso 2).
    pub fn mesh_chunk_lod2(&mut self, chunk: &Chunk64) -> MeshData {
        let mut out = MeshData::default();
        if chunk.non_empty_brick_count() == 0 {
            return out;
        }

        self.lod_voxels.fill(VoxelId::AIR);
        self.lod_occ_x.fill(0);
        self.lod_occ_y.fill(0);
        self.lod_occ_z.fill(0);

        // 1. Downsampling 64³ -> 32³ saltando bricks vacíos en O(1)
        const CELLS_PER_BRICK: usize = BRICK_SIZE / 2; // 4
        for by in 0..BRICKS_PER_AXIS {
            let cy_base = by * CELLS_PER_BRICK;
            for bz in 0..BRICKS_PER_AXIS {
                let cz_base = bz * CELLS_PER_BRICK;
                for bx in 0..BRICKS_PER_AXIS {
                    if !chunk.is_brick_occupied(bx, by, bz) {
                        continue;
                    }
                    let cx_base = bx * CELLS_PER_BRICK;
                    match chunk.brick(bx, by, bz) {
                        Brick::Empty => {}
                        Brick::Uniform(id) => {
                            if id.is_air() || id.is_cross_flora() {
                                continue;
                            }
                            for ly in 0..CELLS_PER_BRICK {
                                let cy = cy_base + ly;
                                for lz in 0..CELLS_PER_BRICK {
                                    let cz = cz_base + lz;
                                    let row_start = Self::lod_idx(cx_base, cy, cz);
                                    self.lod_voxels[row_start..row_start + CELLS_PER_BRICK]
                                        .fill(*id);
                                    self.lod_occ_x[cy * LOD2_SIZE + cz] |= 0xFu32 << cx_base;
                                    for lx in 0..CELLS_PER_BRICK {
                                        let cx = cx_base + lx;
                                        self.lod_occ_y[cx * LOD2_SIZE + cz] |= 1u32 << cy;
                                        self.lod_occ_z[cx * LOD2_SIZE + cy] |= 1u32 << cz;
                                    }
                                }
                            }
                        }
                        Brick::Detailed(brick) => {
                            for ly in 0..CELLS_PER_BRICK {
                                let cy = cy_base + ly;
                                let sy = ly * 2;
                                for lz in 0..CELLS_PER_BRICK {
                                    let cz = cz_base + lz;
                                    let sz = lz * 2;
                                    for lx in 0..CELLS_PER_BRICK {
                                        let sx = lx * 2;
                                        // Capa superior (sy + 1) primero para que grass/snow/water ganen empates 4 vs 4
                                        let samples = [
                                            brick.get(sx, sy + 1, sz),
                                            brick.get(sx + 1, sy + 1, sz),
                                            brick.get(sx, sy + 1, sz + 1),
                                            brick.get(sx + 1, sy + 1, sz + 1),
                                            brick.get(sx, sy, sz),
                                            brick.get(sx + 1, sy, sz),
                                            brick.get(sx, sy, sz + 1),
                                            brick.get(sx + 1, sy, sz + 1),
                                        ];
                                        let dom = pick_dominant_non_air(samples);
                                        if dom.is_air() {
                                            continue;
                                        }
                                        let cx = cx_base + lx;
                                        self.lod_voxels[Self::lod_idx(cx, cy, cz)] = dom;
                                        self.lod_occ_x[cy * LOD2_SIZE + cz] |= 1u32 << cx;
                                        self.lod_occ_y[cx * LOD2_SIZE + cz] |= 1u32 << cy;
                                        self.lod_occ_z[cx * LOD2_SIZE + cy] |= 1u32 << cz;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Binary Culling 32-bit + Greedy 2D en los 3 ejes a escala 2×
        self.mesh_lod2_axis_x(&mut out);
        self.mesh_lod2_axis_y(&mut out);
        self.mesh_lod2_axis_z(&mut out);

        out
    }

    /// Mesher mega-horizonte **LOD 4×**: downsamplea `64³ -> 16³` eligiendo el material sólido/agua
    /// dominante ponderado por superficie superior por celda `4×4×4` (omitiendo flora cruzada) y
    /// emite coordenadas en `0..=64` paso 4 compatibles 1:1 con `PackedVoxelVertex`.
    pub fn mesh_chunk_lod4(&mut self, chunk: &Chunk64) -> MeshData {
        let mut out = MeshData::default();
        if chunk.non_empty_brick_count() == 0 {
            return out;
        }

        self.lod4_voxels.fill(VoxelId::AIR);
        self.lod4_occ_x.fill(0);
        self.lod4_occ_y.fill(0);
        self.lod4_occ_z.fill(0);

        const CELLS_PER_BRICK: usize = BRICK_SIZE / 4; // 2
        for by in 0..BRICKS_PER_AXIS {
            let cy_base = by * CELLS_PER_BRICK;
            for bz in 0..BRICKS_PER_AXIS {
                let cz_base = bz * CELLS_PER_BRICK;
                for bx in 0..BRICKS_PER_AXIS {
                    if !chunk.is_brick_occupied(bx, by, bz) {
                        continue;
                    }
                    let cx_base = bx * CELLS_PER_BRICK;
                    match chunk.brick(bx, by, bz) {
                        Brick::Empty => {}
                        Brick::Uniform(id) => {
                            if id.is_air() || id.is_cross_flora() {
                                continue;
                            }
                            for ly in 0..CELLS_PER_BRICK {
                                let cy = cy_base + ly;
                                for lz in 0..CELLS_PER_BRICK {
                                    let cz = cz_base + lz;
                                    let row_start = Self::lod4_idx(cx_base, cy, cz);
                                    self.lod4_voxels[row_start..row_start + CELLS_PER_BRICK]
                                        .fill(*id);
                                    self.lod4_occ_x[cy * LOD4_SIZE + cz] |= 0x3u16 << cx_base;
                                    for lx in 0..CELLS_PER_BRICK {
                                        let cx = cx_base + lx;
                                        self.lod4_occ_y[cx * LOD4_SIZE + cz] |= 1u16 << cy;
                                        self.lod4_occ_z[cx * LOD4_SIZE + cy] |= 1u16 << cz;
                                    }
                                }
                            }
                        }
                        Brick::Detailed(brick) => {
                            for ly in 0..CELLS_PER_BRICK {
                                let cy = cy_base + ly;
                                let sy = ly * 4;
                                for lz in 0..CELLS_PER_BRICK {
                                    let cz = cz_base + lz;
                                    let sz = lz * 4;
                                    for lx in 0..CELLS_PER_BRICK {
                                        let sx = lx * 4;
                                        let dom = pick_dominant_lod4_cell(brick, sx, sy, sz);
                                        if dom.is_air() {
                                            continue;
                                        }
                                        let cx = cx_base + lx;
                                        self.lod4_voxels[Self::lod4_idx(cx, cy, cz)] = dom;
                                        self.lod4_occ_x[cy * LOD4_SIZE + cz] |= 1u16 << cx;
                                        self.lod4_occ_y[cx * LOD4_SIZE + cz] |= 1u16 << cy;
                                        self.lod4_occ_z[cx * LOD4_SIZE + cy] |= 1u16 << cz;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self.mesh_lod4_axis_x(&mut out);
        self.mesh_lod4_axis_y(&mut out);
        self.mesh_lod4_axis_z(&mut out);

        out
    }

    /// Emite flora 3D cruzada (`X`-quads) y nenúfares horizontales en `out.flora` (`ALPHA_CUTOUT`).
    fn mesh_cross_flora(&self, chunk_pos: ChunkPos, flora: &mut MeshData) {
        let base_wx = (chunk_pos.0.x as i64) * (CHUNK_SIZE as i64);
        let base_wy = (chunk_pos.0.y as i64) * (CHUNK_SIZE as i64);
        let base_wz = (chunk_pos.0.z as i64) * (CHUNK_SIZE as i64);

        for &(x, y, z, id) in &self.cross_flora {
            let x0 = x as u32;
            let y0 = y as u32;
            let z0 = z as u32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let z1 = z0 + 1;

            let h = hash_world_xyz(base_wx + x as i64, base_wy + y as i64, base_wz + z as i64);
            let tile = id.tile_for_face(2);

            if id == VoxelId::LILYPAD {
                let flags = vertex_flags::ALPHA_CUTOUT | vertex_flags::WIND_SWAY;
                let uvs = match h & 3 {
                    0 => [(0, 0), (0, 1), (1, 1), (1, 0)],
                    1 => [(0, 1), (1, 1), (1, 0), (0, 0)],
                    2 => [(1, 1), (1, 0), (0, 0), (0, 1)],
                    _ => [(1, 0), (0, 0), (0, 1), (1, 1)],
                };
                emit_flora_quad(
                    flora,
                    [
                        (x0, y0, z0),
                        (x0, y0, z1),
                        (x1, y0, z1),
                        (x1, y0, z0),
                    ],
                    uvs,
                    2,
                    [3, 3, 3, 3],
                    [flags; 4],
                    tile,
                );
                continue;
            }

            // Sotobosque volumétrico estrellado de 3 planos (`0°`, `60°`, `120°`) para helechos, pasto alto
            // y campanillas azules (`FERN`, `TALL_GRASS`, `WILDFLOWER_BLUE`):
            // - Bit `FLORA_STAR` (1<<5) habilita expansión sub-voxel determinista en `voxel.wgsl::vs_main`
            //   (altura `0.72m..1.25m`, jitter `±0.14m`, inclinación natural y apertura de frondas en `FERN`).
            // - `face_dir` codifica el plano (`2` = 0°, `6` = 60°, `7` = 120°; todos decodifican normal `+Y`).
            // - Las coordenadas enteras `0..=64` siguen formando 3 planos válidos no degenerados dentro de la celda
            //   y permiten reconstruir la celda exacta `(x0, y0, z0)` por vértice sin alterar los 8 B de `PackedVoxelVertex`.
            if matches!(
                id,
                VoxelId::FERN | VoxelId::TALL_GRASS | VoxelId::WILDFLOWER_BLUE
            ) {
                let bot_flag = vertex_flags::ALPHA_CUTOUT | vertex_flags::FLORA_STAR;
                let top_flag =
                    vertex_flags::ALPHA_CUTOUT | vertex_flags::WIND_SWAY | vertex_flags::FLORA_STAR;
                let uvs = [(0, 1), (1, 1), (1, 0), (0, 0)];

                // Plano 0 (0°, face_dir = 2): cx = lx - u, cz = lz - u
                emit_flora_quad(
                    flora,
                    [(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)],
                    uvs,
                    2,
                    [2, 2, 3, 3],
                    [bot_flag, bot_flag, top_flag, top_flag],
                    tile,
                );

                // Plano 1 (60°, face_dir = 6): cx = lx - (1 - u), cz = lz - u
                emit_flora_quad(
                    flora,
                    [(x1, y0, z0), (x0, y0, z1), (x0, y1, z1), (x1, y1, z0)],
                    uvs,
                    6,
                    [2, 2, 3, 3],
                    [bot_flag, bot_flag, top_flag, top_flag],
                    tile,
                );

                // Plano 2 (120°, face_dir = 7): cx = lx - u, cz = lz - is_top
                emit_flora_quad(
                    flora,
                    [(x0, y0, z0), (x1, y0, z0), (x1, y1, z1), (x0, y1, z1)],
                    uvs,
                    7,
                    [2, 2, 3, 3],
                    [bot_flag, bot_flag, top_flag, top_flag],
                    tile,
                );
                continue;
            }

            // Otras plantas terrestres y corales: 2 quads diagonales verticales formando una X 3D nítida.
            // Normal `+Y` (face_dir = 2) para iluminación solar/SSS uniforme sin costura oscura en cruz.
            // Base (y0) anclada al suelo (`ao = 2`, sin WIND_SWAY), puntas (y1) libres (`ao = 3`, WIND_SWAY).
            let bot_flag = vertex_flags::ALPHA_CUTOUT;
            let top_flag = vertex_flags::ALPHA_CUTOUT | vertex_flags::WIND_SWAY;
            let flip_a = (h & 1) != 0;
            let flip_b = ((h >> 1) & 1) != 0;
            let (ua0, ua1) = if flip_a { (1, 0) } else { (0, 1) };
            let (ub0, ub1) = if flip_b { (1, 0) } else { (0, 1) };

            emit_flora_quad(
                flora,
                [
                    (x0, y0, z0),
                    (x1, y0, z1),
                    (x1, y1, z1),
                    (x0, y1, z0),
                ],
                [(ua0, 1), (ua1, 1), (ua1, 0), (ua0, 0)],
                2,
                [2, 2, 3, 3],
                [bot_flag, bot_flag, top_flag, top_flag],
                tile,
            );

            emit_flora_quad(
                flora,
                [
                    (x1, y0, z0),
                    (x0, y0, z1),
                    (x0, y1, z1),
                    (x1, y1, z0),
                ],
                [(ub0, 1), (ub1, 1), (ub1, 0), (ub0, 0)],
                2,
                [2, 2, 3, 3],
                [bot_flag, bot_flag, top_flag, top_flag],
                tile,
            );
        }
    }

    /// Emite flecos plumosos sub-voxel (`ALPHA_CUTOUT | WIND_SWAY`) en celdas de aire adyacentes
    /// al contorno exterior de copas `LEAVES_*` para romper siluetas cúbicas en copas orgánicas.
    fn mesh_canopy_tufts(&mut self, chunk_pos: ChunkPos, flora: &mut MeshData) {
        self.tuft_candidates.clear();

        // 1. Encolar celdas de aire fronterizas que tocan hojas de chunks vecinos
        for i in 0..self.border_leaf_air.len() {
            let packed = self.border_leaf_air[i];
            let (ax, ay, az) = unpack_local_xyz(packed);
            let word = &mut self.tuft_seen[ay * CHUNK_SIZE + az];
            let bit = 1u64 << ax;
            if (*word & bit) == 0 {
                *word |= bit;
                self.tuft_candidates.push(packed);
            }
        }

        // 2. Encolar celdas de aire vecinas de hojas internas del chunk (deduplicadas vía `tuft_seen`)
        for i in 0..self.tree_leaf_cells.len() {
            let (lx, ly, lz) = unpack_local_xyz(self.tree_leaf_cells[i]);
            let offsets: [(isize, isize, isize); 6] = [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ];
            for (dx, dy, dz) in offsets {
                let nx = lx as isize + dx;
                let ny = ly as isize + dy;
                let nz = lz as isize + dz;
                if nx < 0
                    || nx >= CHUNK_SIZE as isize
                    || ny < 0
                    || ny >= CHUNK_SIZE as isize
                    || nz < 0
                    || nz >= CHUNK_SIZE as isize
                {
                    continue;
                }
                let ax = nx as usize;
                let ay = ny as usize;
                let az = nz as usize;
                if !self.get_padded(ax + 1, ay + 1, az + 1).is_air() {
                    continue;
                }
                let word = &mut self.tuft_seen[ay * CHUNK_SIZE + az];
                let bit = 1u64 << ax;
                if (*word & bit) == 0 {
                    *word |= bit;
                    self.tuft_candidates.push(pack_local_xyz(ax, ay, az));
                }
            }
        }

        let base_wx = (chunk_pos.0.x as i64) * (CHUNK_SIZE as i64);
        let base_wy = (chunk_pos.0.y as i64) * (CHUNK_SIZE as i64);
        let base_wz = (chunk_pos.0.z as i64) * (CHUNK_SIZE as i64);

        // 3. Evaluar cada celda de aire adyacente y limpiar `tuft_seen` en O(candidatos)
        for i in 0..self.tuft_candidates.len() {
            let (ax, ay, az) = unpack_local_xyz(self.tuft_candidates[i]);
            self.tuft_seen[ay * CHUNK_SIZE + az] &= !(1u64 << ax);

            let px = ax + 1;
            let py = ay + 1;
            let pz = az + 1;

            // Revisar 6 vecinos cardinales priorizando +Y (copa), luego laterales, luego -Y (envés)
            let checks: [(usize, usize, usize, u8); 6] = [
                (px, py - 1, pz, 2), // hoja debajo -> fleco superior (+Y)
                (px - 1, py, pz, 0), // hoja en -X -> fleco lateral (+X)
                (px + 1, py, pz, 1), // hoja en +X -> fleco lateral (-X)
                (px, py, pz - 1, 4), // hoja en -Z -> fleco lateral (+Z)
                (px, py, pz + 1, 5), // hoja en +Z -> fleco lateral (-Z)
                (px, py + 1, pz, 3), // hoja arriba -> fleco colgante (-Y)
            ];

            let mut leaf_adj = 0u8;
            let mut primary_leaf = VoxelId::AIR;
            let mut normal_dir = 2u8;
            for (nx, ny, nz, out_dir) in checks {
                let nid = self.get_padded(nx, ny, nz);
                if nid.is_tree_leaves() {
                    if leaf_adj == 0 {
                        primary_leaf = nid;
                        normal_dir = out_dir;
                    }
                    leaf_adj += 1;
                }
            }
            if leaf_adj == 0 {
                continue;
            }

            let h = hash_world_xyz(
                base_wx + ax as i64,
                base_wy + ay as i64,
                base_wz + az as i64,
            );
            // Escalonamientos cóncavos (`leaf_adj >= 2`): ~81% para suavizar escaleras cúbicas;
            // caras planas exteriores (`leaf_adj == 1`): ~37.5% para silueta ligera y orgánica.
            let keep = if leaf_adj >= 2 {
                (h & 15) < 13
            } else {
                (h & 15) < 6
            };
            if !keep {
                continue;
            }

            let x0 = ax as u32;
            let y0 = ay as u32;
            let z0 = az as u32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let z1 = z0 + 1;

            let tile = primary_leaf.tile_for_face(2);
            let ao = if normal_dir == 3 {
                [2, 2, 2, 2]
            } else {
                [2, 2, 3, 3]
            };

            let corner_flag = |cx: u32, cy: u32, cz: u32| -> u32 {
                let vx = cx as usize + 1;
                let vy = cy as usize + 1;
                let vz = cz as usize + 1;
                if self.vertex_touches_rigid_solid(vx, vy, vz) {
                    vertex_flags::ALPHA_CUTOUT
                } else {
                    vertex_flags::ALPHA_CUTOUT | vertex_flags::WIND_SWAY
                }
            };

            let (ua0, ua1) = if (h & 16) != 0 { (1, 0) } else { (0, 1) };
            let (ub0, ub1) = if (h & 32) != 0 { (1, 0) } else { (0, 1) };

            let pa = [(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)];
            let fa = [
                corner_flag(pa[0].0, pa[0].1, pa[0].2),
                corner_flag(pa[1].0, pa[1].1, pa[1].2),
                corner_flag(pa[2].0, pa[2].1, pa[2].2),
                corner_flag(pa[3].0, pa[3].1, pa[3].2),
            ];
            emit_flora_quad(
                flora,
                pa,
                [(ua0, 1), (ua1, 1), (ua1, 0), (ua0, 0)],
                normal_dir,
                ao,
                fa,
                tile,
            );

            let pb = [(x1, y0, z0), (x0, y0, z1), (x0, y1, z1), (x1, y1, z0)];
            let fb = [
                corner_flag(pb[0].0, pb[0].1, pb[0].2),
                corner_flag(pb[1].0, pb[1].1, pb[1].2),
                corner_flag(pb[2].0, pb[2].1, pb[2].2),
                corner_flag(pb[3].0, pb[3].1, pb[3].2),
            ];
            emit_flora_quad(
                flora,
                pb,
                [(ub0, 1), (ub1, 1), (ub1, 0), (ub0, 0)],
                normal_dir,
                ao,
                fb,
                tile,
            );
        }

        self.tuft_candidates.clear();
        self.border_leaf_air.clear();
    }

    fn mesh_axis_x(&mut self, opaque: &mut MeshData, foliage: &mut MeshData) {
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);

        for y in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let col = self.opaque_x[y * CHUNK_SIZE + z];
                if col == 0 {
                    continue;
                }
                let neighbor_pos =
                    (self.is_opaque_padded(CHUNK_SIZE + 1, y + 1, z + 1) as u64) << 63;
                let neighbor_neg = self.is_opaque_padded(0, y + 1, z + 1) as u64;

                let mut pos_faces = col & !((col >> 1) | neighbor_pos);
                let mut neg_faces = col & !((col << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let x = pos_faces.trailing_zeros() as usize;
                    self.pos_planes[x * CHUNK_SIZE + y] |= 1u64 << z;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let x = neg_faces.trailing_zeros() as usize;
                    self.neg_planes[x * CHUNK_SIZE + y] |= 1u64 << z;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(0u8, true), (1u8, false)] {
            for x in 0..CHUNK_SIZE {
                let plane_start = x * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for y in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + y]
                    } else {
                        self.neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let z = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        let ao = self.compute_face_ao(x + 1, y + 1, z + 1, face_dir);
                        let wind = self.compute_face_wind_mask(x + 1, y + 1, z + 1, face_dir, id);
                        self.slice_mask[y * CHUNK_SIZE + z] = pack_merge_key(id, ao, wind);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_split(opaque, foliage, face_dir, x as u32);
            }
        }
    }

    fn mesh_axis_y(&mut self, opaque: &mut MeshData, foliage: &mut MeshData) {
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);

        for x in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let col = self.opaque_y[x * CHUNK_SIZE + z];
                if col == 0 {
                    continue;
                }
                let neighbor_pos =
                    (self.is_opaque_padded(x + 1, CHUNK_SIZE + 1, z + 1) as u64) << 63;
                let neighbor_neg = self.is_opaque_padded(x + 1, 0, z + 1) as u64;

                let mut pos_faces = col & !((col >> 1) | neighbor_pos);
                let mut neg_faces = col & !((col << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let y = pos_faces.trailing_zeros() as usize;
                    self.pos_planes[y * CHUNK_SIZE + z] |= 1u64 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let y = neg_faces.trailing_zeros() as usize;
                    self.neg_planes[y * CHUNK_SIZE + z] |= 1u64 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(2u8, true), (3u8, false)] {
            for y in 0..CHUNK_SIZE {
                let plane_start = y * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for z in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + z]
                    } else {
                        self.neg_planes[plane_start + z]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        let ao = self.compute_face_ao(x + 1, y + 1, z + 1, face_dir);
                        let wind = self.compute_face_wind_mask(x + 1, y + 1, z + 1, face_dir, id);
                        self.slice_mask[z * CHUNK_SIZE + x] = pack_merge_key(id, ao, wind);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_split(opaque, foliage, face_dir, y as u32);
            }
        }
    }

    fn mesh_axis_z(&mut self, opaque: &mut MeshData, foliage: &mut MeshData) {
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);

        for x in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                let col = self.opaque_z[x * CHUNK_SIZE + y];
                if col == 0 {
                    continue;
                }
                let neighbor_pos =
                    (self.is_opaque_padded(x + 1, y + 1, CHUNK_SIZE + 1) as u64) << 63;
                let neighbor_neg = self.is_opaque_padded(x + 1, y + 1, 0) as u64;

                let mut pos_faces = col & !((col >> 1) | neighbor_pos);
                let mut neg_faces = col & !((col << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let z = pos_faces.trailing_zeros() as usize;
                    self.pos_planes[z * CHUNK_SIZE + y] |= 1u64 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let z = neg_faces.trailing_zeros() as usize;
                    self.neg_planes[z * CHUNK_SIZE + y] |= 1u64 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(4u8, true), (5u8, false)] {
            for z in 0..CHUNK_SIZE {
                let plane_start = z * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for y in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + y]
                    } else {
                        self.neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        let ao = self.compute_face_ao(x + 1, y + 1, z + 1, face_dir);
                        let wind = self.compute_face_wind_mask(x + 1, y + 1, z + 1, face_dir, id);
                        self.slice_mask[y * CHUNK_SIZE + x] = pack_merge_key(id, ao, wind);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_split(opaque, foliage, face_dir, z as u32);
            }
        }
    }

    /// Emite caras de agua en los 3 ejes donde el agua limita con aire o flora terrestre
    /// (`+Y`, lados de cascadas/costas y `-Y`), sin generar paredes interiores contra corales sumergidos.
    fn mesh_water(&mut self, water: &mut MeshData) {
        let check_coral = self.has_coral;

        // --- Eje X (+X / -X) ---
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);
        for y in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let w_col = self.water_x[y * CHUNK_SIZE + z];
                if w_col == 0 {
                    continue;
                }
                let non_air = w_col | self.opaque_x[y * CHUNK_SIZE + z];
                let neighbor_pos =
                    (water_blocks_water_face(self.get_padded(CHUNK_SIZE + 1, y + 1, z + 1)) as u64)
                        << 63;
                let neighbor_neg =
                    water_blocks_water_face(self.get_padded(0, y + 1, z + 1)) as u64;

                let mut pos_faces = w_col & !((non_air >> 1) | neighbor_pos);
                let mut neg_faces = w_col & !((non_air << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let x = pos_faces.trailing_zeros() as usize;
                    if !check_coral
                        || !self.get_padded(x + 2, y + 1, z + 1).is_submerged_coral()
                    {
                        self.pos_planes[x * CHUNK_SIZE + y] |= 1u64 << z;
                    }
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let x = neg_faces.trailing_zeros() as usize;
                    if !check_coral || !self.get_padded(x, y + 1, z + 1).is_submerged_coral() {
                        self.neg_planes[x * CHUNK_SIZE + y] |= 1u64 << z;
                    }
                    neg_faces &= neg_faces - 1;
                }
            }
        }
        for (face_dir, use_pos) in [(0u8, true), (1u8, false)] {
            for x in 0..CHUNK_SIZE {
                let plane_start = x * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for y in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + y]
                    } else {
                        self.neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let z = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        self.slice_mask[y * CHUNK_SIZE + z] = pack_merge_key(id, [3, 3, 3, 3], 0);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_single(water, face_dir, x as u32);
            }
        }

        // --- Eje Y (+Y / -Y) ---
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);
        for x in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let w_col = self.water_y[x * CHUNK_SIZE + z];
                if w_col == 0 {
                    continue;
                }
                let non_air = w_col | self.opaque_y[x * CHUNK_SIZE + z];
                let neighbor_pos =
                    (water_blocks_water_face(self.get_padded(x + 1, CHUNK_SIZE + 1, z + 1)) as u64)
                        << 63;
                let neighbor_neg =
                    water_blocks_water_face(self.get_padded(x + 1, 0, z + 1)) as u64;

                let mut pos_faces = w_col & !((non_air >> 1) | neighbor_pos);
                let mut neg_faces = w_col & !((non_air << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let y = pos_faces.trailing_zeros() as usize;
                    if !check_coral
                        || !self.get_padded(x + 1, y + 2, z + 1).is_submerged_coral()
                    {
                        self.pos_planes[y * CHUNK_SIZE + z] |= 1u64 << x;
                    }
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let y = neg_faces.trailing_zeros() as usize;
                    if !check_coral || !self.get_padded(x + 1, y, z + 1).is_submerged_coral() {
                        self.neg_planes[y * CHUNK_SIZE + z] |= 1u64 << x;
                    }
                    neg_faces &= neg_faces - 1;
                }
            }
        }
        for (face_dir, use_pos) in [(2u8, true), (3u8, false)] {
            for y in 0..CHUNK_SIZE {
                let plane_start = y * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for z in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + z]
                    } else {
                        self.neg_planes[plane_start + z]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        self.slice_mask[z * CHUNK_SIZE + x] = pack_merge_key(id, [3, 3, 3, 3], 0);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_single(water, face_dir, y as u32);
            }
        }

        // --- Eje Z (+Z / -Z) ---
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);
        for x in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                let w_col = self.water_z[x * CHUNK_SIZE + y];
                if w_col == 0 {
                    continue;
                }
                let non_air = w_col | self.opaque_z[x * CHUNK_SIZE + y];
                let neighbor_pos =
                    (water_blocks_water_face(self.get_padded(x + 1, y + 1, CHUNK_SIZE + 1)) as u64)
                        << 63;
                let neighbor_neg =
                    water_blocks_water_face(self.get_padded(x + 1, y + 1, 0)) as u64;

                let mut pos_faces = w_col & !((non_air >> 1) | neighbor_pos);
                let mut neg_faces = w_col & !((non_air << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let z = pos_faces.trailing_zeros() as usize;
                    if !check_coral
                        || !self.get_padded(x + 1, y + 1, z + 2).is_submerged_coral()
                    {
                        self.pos_planes[z * CHUNK_SIZE + y] |= 1u64 << x;
                    }
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let z = neg_faces.trailing_zeros() as usize;
                    if !check_coral || !self.get_padded(x + 1, y + 1, z).is_submerged_coral() {
                        self.neg_planes[z * CHUNK_SIZE + y] |= 1u64 << x;
                    }
                    neg_faces &= neg_faces - 1;
                }
            }
        }
        for (face_dir, use_pos) in [(4u8, true), (5u8, false)] {
            for z in 0..CHUNK_SIZE {
                let plane_start = z * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for y in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + y]
                    } else {
                        self.neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        self.slice_mask[y * CHUNK_SIZE + x] = pack_merge_key(id, [3, 3, 3, 3], 0);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_single(water, face_dir, z as u32);
            }
        }
    }

    /// Emite caras de bloques translúcidos (vidrios, vitrales y cortinas de portal) en los 3 ejes.
    /// Oculta caras únicamente entre bloques translúcidos idénticos o contra bloques opacos
    /// (evitando caras internas en ventanas/portales y Z-fighting contra marcos sólidos).
    fn mesh_translucent(&mut self, translucent: &mut MeshData) {
        // --- Eje X (+X / -X) ---
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);
        for y in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let mut col = self.translucent_x[y * CHUNK_SIZE + z];
                while col != 0 {
                    let x = col.trailing_zeros() as usize;
                    let id = self.get_padded(x + 1, y + 1, z + 1);
                    let n_pos = self.get_padded(x + 2, y + 1, z + 1);
                    if n_pos != id && !n_pos.is_opaque() {
                        self.pos_planes[x * CHUNK_SIZE + y] |= 1u64 << z;
                    }
                    let n_neg = self.get_padded(x, y + 1, z + 1);
                    if n_neg != id && !n_neg.is_opaque() {
                        self.neg_planes[x * CHUNK_SIZE + y] |= 1u64 << z;
                    }
                    col &= col - 1;
                }
            }
        }
        for (face_dir, use_pos) in [(0u8, true), (1u8, false)] {
            for x in 0..CHUNK_SIZE {
                let plane_start = x * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for y in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + y]
                    } else {
                        self.neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let z = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        self.slice_mask[y * CHUNK_SIZE + z] = pack_merge_key(id, [3, 3, 3, 3], 0);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_single(translucent, face_dir, x as u32);
            }
        }

        // --- Eje Y (+Y / -Y) ---
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);
        for x in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let mut col = self.translucent_y[x * CHUNK_SIZE + z];
                while col != 0 {
                    let y = col.trailing_zeros() as usize;
                    let id = self.get_padded(x + 1, y + 1, z + 1);
                    let n_pos = self.get_padded(x + 1, y + 2, z + 1);
                    if n_pos != id && !n_pos.is_opaque() {
                        self.pos_planes[y * CHUNK_SIZE + z] |= 1u64 << x;
                    }
                    let n_neg = self.get_padded(x + 1, y, z + 1);
                    if n_neg != id && !n_neg.is_opaque() {
                        self.neg_planes[y * CHUNK_SIZE + z] |= 1u64 << x;
                    }
                    col &= col - 1;
                }
            }
        }
        for (face_dir, use_pos) in [(2u8, true), (3u8, false)] {
            for y in 0..CHUNK_SIZE {
                let plane_start = y * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for z in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + z]
                    } else {
                        self.neg_planes[plane_start + z]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        self.slice_mask[z * CHUNK_SIZE + x] = pack_merge_key(id, [3, 3, 3, 3], 0);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_single(translucent, face_dir, y as u32);
            }
        }

        // --- Eje Z (+Z / -Z) ---
        self.pos_planes.fill(0);
        self.neg_planes.fill(0);
        for x in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                let mut col = self.translucent_z[x * CHUNK_SIZE + y];
                while col != 0 {
                    let z = col.trailing_zeros() as usize;
                    let id = self.get_padded(x + 1, y + 1, z + 1);
                    let n_pos = self.get_padded(x + 1, y + 1, z + 2);
                    if n_pos != id && !n_pos.is_opaque() {
                        self.pos_planes[z * CHUNK_SIZE + y] |= 1u64 << x;
                    }
                    let n_neg = self.get_padded(x + 1, y + 1, z);
                    if n_neg != id && !n_neg.is_opaque() {
                        self.neg_planes[z * CHUNK_SIZE + y] |= 1u64 << x;
                    }
                    col &= col - 1;
                }
            }
        }
        for (face_dir, use_pos) in [(4u8, true), (5u8, false)] {
            for z in 0..CHUNK_SIZE {
                let plane_start = z * CHUNK_SIZE;
                let any = if use_pos {
                    self.pos_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.neg_planes[plane_start..plane_start + CHUNK_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.slice_mask.fill(0);
                for y in 0..CHUNK_SIZE {
                    let mut bits = if use_pos {
                        self.pos_planes[plane_start + y]
                    } else {
                        self.neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        self.slice_mask[y * CHUNK_SIZE + x] = pack_merge_key(id, [3, 3, 3, 3], 0);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_single(translucent, face_dir, z as u32);
            }
        }
    }

    fn mesh_lod2_axis_x(&mut self, out: &mut MeshData) {
        self.lod_pos_planes.fill(0);
        self.lod_neg_planes.fill(0);

        for y in 0..LOD2_SIZE {
            for z in 0..LOD2_SIZE {
                let col = self.lod_occ_x[y * LOD2_SIZE + z];
                if col == 0 {
                    continue;
                }
                let mut pos_faces = col & !(col >> 1);
                let mut neg_faces = col & !(col << 1);
                while pos_faces != 0 {
                    let x = pos_faces.trailing_zeros() as usize;
                    self.lod_pos_planes[x * LOD2_SIZE + y] |= 1u32 << z;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let x = neg_faces.trailing_zeros() as usize;
                    self.lod_neg_planes[x * LOD2_SIZE + y] |= 1u32 << z;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(0u8, true), (1u8, false)] {
            for x in 0..LOD2_SIZE {
                let plane_start = x * LOD2_SIZE;
                let any = if use_pos {
                    self.lod_pos_planes[plane_start..plane_start + LOD2_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.lod_neg_planes[plane_start..plane_start + LOD2_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.lod_slice_mask.fill(0);
                for y in 0..LOD2_SIZE {
                    let mut bits = if use_pos {
                        self.lod_pos_planes[plane_start + y]
                    } else {
                        self.lod_neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let z = bits.trailing_zeros() as usize;
                        let id = self.lod_voxels[Self::lod_idx(x, y, z)];
                        self.lod_slice_mask[y * LOD2_SIZE + z] = id.0 as u32;
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_lod2_slice(out, face_dir, x as u32);
            }
        }
    }

    fn mesh_lod2_axis_y(&mut self, out: &mut MeshData) {
        self.lod_pos_planes.fill(0);
        self.lod_neg_planes.fill(0);

        for x in 0..LOD2_SIZE {
            for z in 0..LOD2_SIZE {
                let col = self.lod_occ_y[x * LOD2_SIZE + z];
                if col == 0 {
                    continue;
                }
                let mut pos_faces = col & !(col >> 1);
                let mut neg_faces = col & !(col << 1);
                while pos_faces != 0 {
                    let y = pos_faces.trailing_zeros() as usize;
                    self.lod_pos_planes[y * LOD2_SIZE + z] |= 1u32 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let y = neg_faces.trailing_zeros() as usize;
                    self.lod_neg_planes[y * LOD2_SIZE + z] |= 1u32 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(2u8, true), (3u8, false)] {
            for y in 0..LOD2_SIZE {
                let plane_start = y * LOD2_SIZE;
                let any = if use_pos {
                    self.lod_pos_planes[plane_start..plane_start + LOD2_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.lod_neg_planes[plane_start..plane_start + LOD2_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.lod_slice_mask.fill(0);
                for z in 0..LOD2_SIZE {
                    let mut bits = if use_pos {
                        self.lod_pos_planes[plane_start + z]
                    } else {
                        self.lod_neg_planes[plane_start + z]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.lod_voxels[Self::lod_idx(x, y, z)];
                        self.lod_slice_mask[z * LOD2_SIZE + x] = id.0 as u32;
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_lod2_slice(out, face_dir, y as u32);
            }
        }
    }

    fn mesh_lod2_axis_z(&mut self, out: &mut MeshData) {
        self.lod_pos_planes.fill(0);
        self.lod_neg_planes.fill(0);

        for x in 0..LOD2_SIZE {
            for y in 0..LOD2_SIZE {
                let col = self.lod_occ_z[x * LOD2_SIZE + y];
                if col == 0 {
                    continue;
                }
                let mut pos_faces = col & !(col >> 1);
                let mut neg_faces = col & !(col << 1);
                while pos_faces != 0 {
                    let z = pos_faces.trailing_zeros() as usize;
                    self.lod_pos_planes[z * LOD2_SIZE + y] |= 1u32 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let z = neg_faces.trailing_zeros() as usize;
                    self.lod_neg_planes[z * LOD2_SIZE + y] |= 1u32 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(4u8, true), (5u8, false)] {
            for z in 0..LOD2_SIZE {
                let plane_start = z * LOD2_SIZE;
                let any = if use_pos {
                    self.lod_pos_planes[plane_start..plane_start + LOD2_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.lod_neg_planes[plane_start..plane_start + LOD2_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.lod_slice_mask.fill(0);
                for y in 0..LOD2_SIZE {
                    let mut bits = if use_pos {
                        self.lod_pos_planes[plane_start + y]
                    } else {
                        self.lod_neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.lod_voxels[Self::lod_idx(x, y, z)];
                        self.lod_slice_mask[y * LOD2_SIZE + x] = id.0 as u32;
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_lod2_slice(out, face_dir, z as u32);
            }
        }
    }

    fn mesh_lod4_axis_x(&mut self, out: &mut MeshData) {
        self.lod4_pos_planes.fill(0);
        self.lod4_neg_planes.fill(0);

        for y in 0..LOD4_SIZE {
            for z in 0..LOD4_SIZE {
                let col = self.lod4_occ_x[y * LOD4_SIZE + z];
                if col == 0 {
                    continue;
                }
                let mut pos_faces = col & !(col >> 1);
                let mut neg_faces = col & !(col << 1);
                while pos_faces != 0 {
                    let x = pos_faces.trailing_zeros() as usize;
                    self.lod4_pos_planes[x * LOD4_SIZE + y] |= 1u16 << z;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let x = neg_faces.trailing_zeros() as usize;
                    self.lod4_neg_planes[x * LOD4_SIZE + y] |= 1u16 << z;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(0u8, true), (1u8, false)] {
            for x in 0..LOD4_SIZE {
                let plane_start = x * LOD4_SIZE;
                let any = if use_pos {
                    self.lod4_pos_planes[plane_start..plane_start + LOD4_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.lod4_neg_planes[plane_start..plane_start + LOD4_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.lod4_slice_mask.fill(0);
                for y in 0..LOD4_SIZE {
                    let mut bits = if use_pos {
                        self.lod4_pos_planes[plane_start + y]
                    } else {
                        self.lod4_neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let z = bits.trailing_zeros() as usize;
                        let id = self.lod4_voxels[Self::lod4_idx(x, y, z)];
                        self.lod4_slice_mask[y * LOD4_SIZE + z] = id.0 as u32;
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_lod4_slice(out, face_dir, x as u32);
            }
        }
    }

    fn mesh_lod4_axis_y(&mut self, out: &mut MeshData) {
        self.lod4_pos_planes.fill(0);
        self.lod4_neg_planes.fill(0);

        for x in 0..LOD4_SIZE {
            for z in 0..LOD4_SIZE {
                let col = self.lod4_occ_y[x * LOD4_SIZE + z];
                if col == 0 {
                    continue;
                }
                let mut pos_faces = col & !(col >> 1);
                let mut neg_faces = col & !(col << 1);
                while pos_faces != 0 {
                    let y = pos_faces.trailing_zeros() as usize;
                    self.lod4_pos_planes[y * LOD4_SIZE + z] |= 1u16 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let y = neg_faces.trailing_zeros() as usize;
                    self.lod4_neg_planes[y * LOD4_SIZE + z] |= 1u16 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(2u8, true), (3u8, false)] {
            for y in 0..LOD4_SIZE {
                let plane_start = y * LOD4_SIZE;
                let any = if use_pos {
                    self.lod4_pos_planes[plane_start..plane_start + LOD4_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.lod4_neg_planes[plane_start..plane_start + LOD4_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.lod4_slice_mask.fill(0);
                for z in 0..LOD4_SIZE {
                    let mut bits = if use_pos {
                        self.lod4_pos_planes[plane_start + z]
                    } else {
                        self.lod4_neg_planes[plane_start + z]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.lod4_voxels[Self::lod4_idx(x, y, z)];
                        self.lod4_slice_mask[z * LOD4_SIZE + x] = id.0 as u32;
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_lod4_slice(out, face_dir, y as u32);
            }
        }
    }

    fn mesh_lod4_axis_z(&mut self, out: &mut MeshData) {
        self.lod4_pos_planes.fill(0);
        self.lod4_neg_planes.fill(0);

        for x in 0..LOD4_SIZE {
            for y in 0..LOD4_SIZE {
                let col = self.lod4_occ_z[x * LOD4_SIZE + y];
                if col == 0 {
                    continue;
                }
                let mut pos_faces = col & !(col >> 1);
                let mut neg_faces = col & !(col << 1);
                while pos_faces != 0 {
                    let z = pos_faces.trailing_zeros() as usize;
                    self.lod4_pos_planes[z * LOD4_SIZE + y] |= 1u16 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let z = neg_faces.trailing_zeros() as usize;
                    self.lod4_neg_planes[z * LOD4_SIZE + y] |= 1u16 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, use_pos) in [(4u8, true), (5u8, false)] {
            for z in 0..LOD4_SIZE {
                let plane_start = z * LOD4_SIZE;
                let any = if use_pos {
                    self.lod4_pos_planes[plane_start..plane_start + LOD4_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                } else {
                    self.lod4_neg_planes[plane_start..plane_start + LOD4_SIZE]
                        .iter()
                        .any(|&m| m != 0)
                };
                if !any {
                    continue;
                }
                self.lod4_slice_mask.fill(0);
                for y in 0..LOD4_SIZE {
                    let mut bits = if use_pos {
                        self.lod4_pos_planes[plane_start + y]
                    } else {
                        self.lod4_neg_planes[plane_start + y]
                    };
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.lod4_voxels[Self::lod4_idx(x, y, z)];
                        self.lod4_slice_mask[y * LOD4_SIZE + x] = id.0 as u32;
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_lod4_slice(out, face_dir, z as u32);
            }
        }
    }

    /// Fusión 2D Greedy estándar sobre `self.slice_mask[v * 64 + u]`, enrutando follaje a `foliage` y sólidos a `opaque`.
    fn greedy_emit_slice_split(
        &mut self,
        opaque: &mut MeshData,
        foliage: &mut MeshData,
        face_dir: u8,
        d: u32,
    ) {
        for v in 0..CHUNK_SIZE {
            let mut u = 0;
            while u < CHUNK_SIZE {
                let key = self.slice_mask[v * CHUNK_SIZE + u];
                if key == 0 {
                    u += 1;
                    continue;
                }

                // Expandir ancho W en eje U
                let mut w = 1;
                while u + w < CHUNK_SIZE && self.slice_mask[v * CHUNK_SIZE + u + w] == key {
                    w += 1;
                }

                // Expandir alto H en eje V
                let mut h = 1;
                'expand_h: while v + h < CHUNK_SIZE {
                    let row_offset = (v + h) * CHUNK_SIZE;
                    for du in 0..w {
                        if self.slice_mask[row_offset + u + du] != key {
                            break 'expand_h;
                        }
                    }
                    h += 1;
                }

                // Limpiar región consumida
                for dv in 0..h {
                    let row_offset = (v + dv) * CHUNK_SIZE;
                    self.slice_mask[row_offset + u..row_offset + u + w].fill(0);
                }

                let (voxel_id, ao, wind_mask) = unpack_merge_key(key);
                let target: &mut MeshData = if voxel_id.is_foliage() {
                    &mut *foliage
                } else {
                    &mut *opaque
                };
                emit_quad_scaled(
                    target,
                    face_dir,
                    d,
                    u as u32,
                    v as u32,
                    w as u32,
                    h as u32,
                    1,
                    voxel_id,
                    ao,
                    wind_mask,
                );
                u += w;
            }
        }
    }

    /// Fusión 2D Greedy sobre `self.slice_mask[v * 64 + u]` hacia un único destino (p. ej. `water`).
    fn greedy_emit_slice_single(&mut self, mesh: &mut MeshData, face_dir: u8, d: u32) {
        for v in 0..CHUNK_SIZE {
            let mut u = 0;
            while u < CHUNK_SIZE {
                let key = self.slice_mask[v * CHUNK_SIZE + u];
                if key == 0 {
                    u += 1;
                    continue;
                }

                let mut w = 1;
                while u + w < CHUNK_SIZE && self.slice_mask[v * CHUNK_SIZE + u + w] == key {
                    w += 1;
                }

                let mut h = 1;
                'expand_h: while v + h < CHUNK_SIZE {
                    let row_offset = (v + h) * CHUNK_SIZE;
                    for du in 0..w {
                        if self.slice_mask[row_offset + u + du] != key {
                            break 'expand_h;
                        }
                    }
                    h += 1;
                }

                for dv in 0..h {
                    let row_offset = (v + dv) * CHUNK_SIZE;
                    self.slice_mask[row_offset + u..row_offset + u + w].fill(0);
                }

                let (voxel_id, ao, wind_mask) = unpack_merge_key(key);
                emit_quad_scaled(
                    mesh,
                    face_dir,
                    d,
                    u as u32,
                    v as u32,
                    w as u32,
                    h as u32,
                    1,
                    voxel_id,
                    ao,
                    wind_mask,
                );
                u += w;
            }
        }
    }

    /// Fusión 2D Greedy para LOD 2× sobre `self.lod_slice_mask[v * 32 + u]` emitiendo coordenadas paso 2 (`0..=64`).
    fn greedy_emit_lod2_slice(&mut self, mesh: &mut MeshData, face_dir: u8, d: u32) {
        for v in 0..LOD2_SIZE {
            let mut u = 0;
            while u < LOD2_SIZE {
                let key = self.lod_slice_mask[v * LOD2_SIZE + u];
                if key == 0 {
                    u += 1;
                    continue;
                }

                let mut w = 1;
                while u + w < LOD2_SIZE && self.lod_slice_mask[v * LOD2_SIZE + u + w] == key {
                    w += 1;
                }

                let mut h = 1;
                'expand_h: while v + h < LOD2_SIZE {
                    let row_offset = (v + h) * LOD2_SIZE;
                    for du in 0..w {
                        if self.lod_slice_mask[row_offset + u + du] != key {
                            break 'expand_h;
                        }
                    }
                    h += 1;
                }

                for dv in 0..h {
                    let row_offset = (v + dv) * LOD2_SIZE;
                    self.lod_slice_mask[row_offset + u..row_offset + u + w].fill(0);
                }

                let voxel_id = VoxelId(key as u16);
                emit_quad_scaled(
                    mesh,
                    face_dir,
                    d,
                    u as u32,
                    v as u32,
                    w as u32,
                    h as u32,
                    2,
                    voxel_id,
                    [3, 3, 3, 3],
                    0,
                );
                u += w;
            }
        }
    }

    /// Fusión 2D Greedy para LOD 4× sobre `self.lod4_slice_mask[v * 16 + u]` emitiendo coordenadas paso 4 (`0..=64`).
    fn greedy_emit_lod4_slice(&mut self, mesh: &mut MeshData, face_dir: u8, d: u32) {
        for v in 0..LOD4_SIZE {
            let mut u = 0;
            while u < LOD4_SIZE {
                let key = self.lod4_slice_mask[v * LOD4_SIZE + u];
                if key == 0 {
                    u += 1;
                    continue;
                }

                let mut w = 1;
                while u + w < LOD4_SIZE && self.lod4_slice_mask[v * LOD4_SIZE + u + w] == key {
                    w += 1;
                }

                let mut h = 1;
                'expand_h: while v + h < LOD4_SIZE {
                    let row_offset = (v + h) * LOD4_SIZE;
                    for du in 0..w {
                        if self.lod4_slice_mask[row_offset + u + du] != key {
                            break 'expand_h;
                        }
                    }
                    h += 1;
                }

                for dv in 0..h {
                    let row_offset = (v + dv) * LOD4_SIZE;
                    self.lod4_slice_mask[row_offset + u..row_offset + u + w].fill(0);
                }

                let voxel_id = VoxelId(key as u16);
                emit_quad_scaled(
                    mesh,
                    face_dir,
                    d,
                    u as u32,
                    v as u32,
                    w as u32,
                    h as u32,
                    4,
                    voxel_id,
                    [3, 3, 3, 3],
                    0,
                );
                u += w;
            }
        }
    }
}

#[inline]
const fn water_blocks_water_face(id: VoxelId) -> bool {
    id.is_water() || id.is_opaque() || id.is_submerged_coral()
}

#[inline]
const fn pack_local_xyz(x: usize, y: usize, z: usize) -> u32 {
    (x as u32) | ((y as u32) << 6) | ((z as u32) << 12)
}

#[inline]
const fn unpack_local_xyz(packed: u32) -> (usize, usize, usize) {
    (
        (packed & 0x3F) as usize,
        ((packed >> 6) & 0x3F) as usize,
        ((packed >> 12) & 0x3F) as usize,
    )
}

#[inline]
fn hash_world_xyz(wx: i64, wy: i64, wz: i64) -> u32 {
    let mut h = (wx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (wy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (wz as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (h ^ (h >> 31)) as u32
}

#[inline]
fn pick_dominant_non_air(samples: [VoxelId; 8]) -> VoxelId {
    let mut counts: [(VoxelId, u8); 8] = [(VoxelId::AIR, 0); 8];
    let mut unique = 0usize;
    let mut best_id = VoxelId::AIR;
    let mut best_count = 0u8;

    for id in samples {
        if id.is_air() || id.is_cross_flora() {
            continue;
        }
        let mut found = false;
        for entry in counts.iter_mut().take(unique) {
            if entry.0 == id {
                entry.1 += 1;
                if entry.1 > best_count {
                    best_count = entry.1;
                    best_id = id;
                }
                found = true;
                break;
            }
        }
        if !found {
            counts[unique] = (id, 1);
            unique += 1;
            if 1 > best_count {
                best_count = 1;
                best_id = id;
            }
        }
    }

    best_id
}

/// Elige el material dominante de una celda `4×4×4` en LOD 4× ponderando ×4 el primer voxel visible
/// desde arriba en cada columna `(dx, dz)` para conservar pasto/nieve/agua sobre tierra/piedra.
fn pick_dominant_lod4_cell(
    brick: &crate::DetailedBrick,
    sx: usize,
    sy: usize,
    sz: usize,
) -> VoxelId {
    let mut weights = [0u16; MATERIAL_COUNT];
    let mut best_id = VoxelId::AIR;
    let mut best_weight = 0u16;

    for dz in 0..4 {
        let vz = sz + dz;
        for dx in 0..4 {
            let vx = sx + dx;
            let mut exposed_top = true;
            for dy in (0..4).rev() {
                let id = brick.get(vx, sy + dy, vz);
                if id.is_air() || id.is_cross_flora() {
                    continue;
                }
                let w: u16 = if exposed_top { 4 } else { 1 };
                exposed_top = false;
                let idx = id.0 as usize;
                if idx < MATERIAL_COUNT {
                    let new_w = weights[idx].saturating_add(w);
                    weights[idx] = new_w;
                    if new_w > best_weight {
                        best_weight = new_w;
                        best_id = id;
                    }
                }
            }
        }
    }

    best_id
}

/// Emite un quad de flora `ALPHA_CUTOUT` eligiendo como provoking vertex (primer índice de ambos
/// triángulos) un vértice con `WIND_SWAY` cuando existe, preservando el winding CCW del quad.
#[inline]
fn emit_flora_quad(
    mesh: &mut MeshData,
    pos: [(u32, u32, u32); 4],
    uv: [(u32, u32); 4],
    face_dir: u8,
    ao: [u8; 4],
    flags: [u32; 4],
    tile: u16,
) {
    let base = mesh.vertices.len() as u32;
    for i in 0..4 {
        mesh.vertices.push(PackedVoxelVertex::new(
            pos[i].0, pos[i].1, pos[i].2, face_dir, ao[i], flags[i], tile, uv[i].0, uv[i].1,
        ));
    }

    let provoking = [2usize, 3, 0, 1]
        .into_iter()
        .find(|&idx| (flags[idx] & vertex_flags::WIND_SWAY) != 0)
        .unwrap_or(2);

    match provoking {
        0 => mesh.indices.extend_from_slice(&[
            base,
            base + 1,
            base + 2,
            base,
            base + 2,
            base + 3,
        ]),
        1 => mesh.indices.extend_from_slice(&[
            base + 1,
            base + 2,
            base + 3,
            base + 1,
            base + 3,
            base,
        ]),
        2 => mesh.indices.extend_from_slice(&[
            base + 2,
            base + 3,
            base,
            base + 2,
            base,
            base + 1,
        ]),
        _ => mesh.indices.extend_from_slice(&[
            base + 3,
            base,
            base + 1,
            base + 3,
            base + 1,
            base + 2,
        ]),
    }
}

#[inline]
fn pack_merge_key(id: VoxelId, ao: [u8; 4], wind_mask: u8) -> u32 {
    ((id.0 as u32) << 12)
        | ((ao[0] as u32) << 10)
        | ((ao[1] as u32) << 8)
        | ((ao[2] as u32) << 6)
        | ((ao[3] as u32) << 4)
        | ((wind_mask as u32) & 0xF)
}

#[inline]
fn unpack_merge_key(key: u32) -> (VoxelId, [u8; 4], u8) {
    let id = VoxelId((key >> 12) as u16);
    let ao = [
        ((key >> 10) & 3) as u8,
        ((key >> 8) & 3) as u8,
        ((key >> 6) & 3) as u8,
        ((key >> 4) & 3) as u8,
    ];
    let wind_mask = (key & 0xF) as u8;
    (id, ao, wind_mask)
}

#[allow(clippy::too_many_arguments)]
fn emit_quad_scaled(
    mesh: &mut MeshData,
    face_dir: u8,
    d: u32,
    u: u32,
    v: u32,
    w: u32,
    h: u32,
    step: u32,
    id: VoxelId,
    ao: [u8; 4],
    wind_mask: u8,
) {
    let tile = id.tile_for_face(face_dir);
    let mut base_flags = 0u32;
    if id.is_emissive() {
        base_flags |= vertex_flags::EMISSIVE;
    }
    if id.is_water() {
        base_flags |= vertex_flags::WATER;
    }
    if id.is_translucent() {
        base_flags |= vertex_flags::TRANSLUCENT;
    }

    let ds = d * step;
    let d_pos = ds + step;
    let us = u * step;
    let vs = v * step;
    let ws = w * step;
    let hs = h * step;

    let wind_bits = [
        (wind_mask & 1) != 0,
        (wind_mask & 2) != 0,
        (wind_mask & 4) != 0,
        (wind_mask & 8) != 0,
    ];

    // 4 esquinas en coordenadas (u, v): c0=(0,0), c1=(w,0), c2=(w,h), c3=(0,h).
    // TODAS las 6 direcciones emiten winding CCW estricto hacia afuera (`(p1 - p0) x (p2 - p0) = +normal`),
    // UVs verticales rectas (`v = 0` arriba en y = vs + hs para que el pasto cuelgue desde arriba),
    // y mapeo exacto de AO + viento por esquina.
    let (p0, p1, p2, p3, uv0, uv1, uv2, uv3, corner_order) = match face_dir {
        // +X: x = d_pos, u = z, v = y. Normal (+1, 0, 0).
        // Mirando desde +X: izquierda = +Z (us+ws), derecha = -Z (us), arriba = +Y (vs+hs).
        // CCW: (z+w, y) -> (z, y) -> (z, y+h) -> (z+w, y+h)
        0 => (
            (d_pos, vs, us + ws),
            (d_pos, vs, us),
            (d_pos, vs + hs, us),
            (d_pos, vs + hs, us + ws),
            (0, hs),
            (ws, hs),
            (ws, 0),
            (0, 0),
            [1usize, 0, 3, 2],
        ),
        // -X: x = ds, u = z, v = y. Normal (-1, 0, 0).
        // Mirando desde -X: izquierda = -Z (us), derecha = +Z (us+ws), arriba = +Y (vs+hs).
        // CCW: (z, y) -> (z+w, y) -> (z+w, y+h) -> (z, y+h)
        1 => (
            (ds, vs, us),
            (ds, vs, us + ws),
            (ds, vs + hs, us + ws),
            (ds, vs + hs, us),
            (0, hs),
            (ws, hs),
            (ws, 0),
            (0, 0),
            [0usize, 1, 2, 3],
        ),
        // +Y: y = d_pos, u = x, v = z. Normal (0, +1, 0).
        // CCW: (x, z) -> (x, z+h) -> (x+w, z+h) -> (x+w, z)
        2 => (
            (us, d_pos, vs),
            (us, d_pos, vs + hs),
            (us + ws, d_pos, vs + hs),
            (us + ws, d_pos, vs),
            (0, 0),
            (0, hs),
            (ws, hs),
            (ws, 0),
            [0usize, 3, 2, 1],
        ),
        // -Y: y = ds, u = x, v = z. Normal (0, -1, 0).
        // CCW: (x, z) -> (x+w, z) -> (x+w, z+h) -> (x, z+h)
        3 => (
            (us, ds, vs),
            (us + ws, ds, vs),
            (us + ws, ds, vs + hs),
            (us, ds, vs + hs),
            (0, 0),
            (ws, 0),
            (ws, hs),
            (0, hs),
            [0usize, 1, 2, 3],
        ),
        // +Z: z = d_pos, u = x, v = y. Normal (0, 0, +1).
        // CCW: (x, y) -> (x+w, y) -> (x+w, y+h) -> (x, y+h)
        4 => (
            (us, vs, d_pos),
            (us + ws, vs, d_pos),
            (us + ws, vs + hs, d_pos),
            (us, vs + hs, d_pos),
            (0, hs),
            (ws, hs),
            (ws, 0),
            (0, 0),
            [0usize, 1, 2, 3],
        ),
        // -Z: z = ds, u = x, v = y. Normal (0, 0, -1).
        // CCW: (x+w, y) -> (x, y) -> (x, y+h) -> (x+w, y+h)
        _ => (
            (us + ws, vs, ds),
            (us, vs, ds),
            (us, vs + hs, ds),
            (us + ws, vs + hs, ds),
            (0, hs),
            (ws, hs),
            (ws, 0),
            (0, 0),
            [1usize, 0, 3, 2],
        ),
    };

    let q_ao = [
        ao[corner_order[0]],
        ao[corner_order[1]],
        ao[corner_order[2]],
        ao[corner_order[3]],
    ];
    let q_flags = [
        base_flags | if wind_bits[corner_order[0]] { vertex_flags::WIND_SWAY } else { 0 },
        base_flags | if wind_bits[corner_order[1]] { vertex_flags::WIND_SWAY } else { 0 },
        base_flags | if wind_bits[corner_order[2]] { vertex_flags::WIND_SWAY } else { 0 },
        base_flags | if wind_bits[corner_order[3]] { vertex_flags::WIND_SWAY } else { 0 },
    ];

    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(PackedVoxelVertex::new(
        p0.0, p0.1, p0.2, face_dir, q_ao[0], q_flags[0], tile, uv0.0, uv0.1,
    ));
    mesh.vertices.push(PackedVoxelVertex::new(
        p1.0, p1.1, p1.2, face_dir, q_ao[1], q_flags[1], tile, uv1.0, uv1.1,
    ));
    mesh.vertices.push(PackedVoxelVertex::new(
        p2.0, p2.1, p2.2, face_dir, q_ao[2], q_flags[2], tile, uv2.0, uv2.1,
    ));
    mesh.vertices.push(PackedVoxelVertex::new(
        p3.0, p3.1, p3.2, face_dir, q_ao[3], q_flags[3], tile, uv3.0, uv3.1,
    ));

    // Flip de diagonal para eliminar anisotropía de AO en esquinas cóncavas
    if q_ao[0] + q_ao[2] > q_ao[1] + q_ao[3] {
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    } else {
        mesh.indices
            .extend_from_slice(&[base + 1, base + 2, base + 3, base + 1, base + 3, base]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_core::ChunkPos;

    fn expected_normal(face_dir: u8) -> [i32; 3] {
        match face_dir {
            0 => [1, 0, 0],
            1 => [-1, 0, 0],
            2 => [0, 1, 0],
            3 => [0, -1, 0],
            4 => [0, 0, 1],
            5 => [0, 0, -1],
            other => panic!("invalid face_dir: {other}"),
        }
    }

    fn cross_i32(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn sub_pos(a: [u32; 3], b: [u32; 3]) -> [i32; 3] {
        [
            a[0] as i32 - b[0] as i32,
            a[1] as i32 - b[1] as i32,
            a[2] as i32 - b[2] as i32,
        ]
    }

    fn dot_i32(a: [i32; 3], b: [i32; 3]) -> i32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn assert_all_quads_outward_ccw(mesh: &MeshData) {
        assert_eq!(mesh.vertices.len() % 4, 0);
        assert_eq!(mesh.indices.len() % 6, 0);
        let quad_count = mesh.quad_count();
        assert_eq!(mesh.vertices.len(), quad_count * 4);

        for q in 0..quad_count {
            let v0 = mesh.vertices[q * 4];
            let v1 = mesh.vertices[q * 4 + 1];
            let v2 = mesh.vertices[q * 4 + 2];
            let v3 = mesh.vertices[q * 4 + 3];

            let dir = v0.decode_face_dir();
            assert_eq!(v1.decode_face_dir(), dir);
            assert_eq!(v2.decode_face_dir(), dir);
            assert_eq!(v3.decode_face_dir(), dir);

            let exp = expected_normal(dir);

            // 1. Verificar (p1 - p0) x (p2 - p0) directamente en el quad
            let p0 = v0.decode_pos();
            let p1 = v1.decode_pos();
            let p2 = v2.decode_pos();
            let quad_n = cross_i32(sub_pos(p1, p0), sub_pos(p2, p0));
            assert!(
                dot_i32(quad_n, exp) > 0,
                "face_dir {dir} quad normal {quad_n:?} does not point along outward normal {exp:?}"
            );
            // Verificar que los ejes ortogonales sean 0 (estrictamente alineado con la normal)
            for axis in 0..3 {
                if exp[axis] == 0 {
                    assert_eq!(quad_n[axis], 0, "face_dir {dir} non-planar normal {quad_n:?}");
                }
            }

            // 2. Verificar ambos triángulos emitidos según los índices reales (incluyendo diagonal flip)
            for tri in 0..2 {
                let ia = mesh.indices[q * 6 + tri * 3] as usize;
                let ib = mesh.indices[q * 6 + tri * 3 + 1] as usize;
                let ic = mesh.indices[q * 6 + tri * 3 + 2] as usize;
                let pa = mesh.vertices[ia].decode_pos();
                let pb = mesh.vertices[ib].decode_pos();
                let pc = mesh.vertices[ic].decode_pos();
                let tri_n = cross_i32(sub_pos(pb, pa), sub_pos(pc, pa));
                assert!(
                    dot_i32(tri_n, exp) > 0,
                    "face_dir {dir} triangle {tri} normal {tri_n:?} does not match outward {exp:?}"
                );
            }

            // 3. Verificar UVs verticales rectas en las 4 caras laterales (+X, -X, +Z, -Z):
            // v == 0 arriba (max Y), v > 0 abajo (min Y) para que el pasto cuelgue desde arriba.
            if matches!(dir, 0 | 1 | 4 | 5) {
                let verts = [v0, v1, v2, v3];
                let min_y = verts.iter().map(|v| v.decode_pos()[1]).min().unwrap();
                let max_y = verts.iter().map(|v| v.decode_pos()[1]).max().unwrap();
                for vert in verts {
                    let y = vert.decode_pos()[1];
                    let uv = vert.decode_uv();
                    if y == max_y {
                        assert_eq!(uv[1], 0, "side face {dir} top vertex must have v=0, got {uv:?}");
                    } else if y == min_y {
                        assert_eq!(
                            uv[1],
                            max_y - min_y,
                            "side face {dir} bottom vertex must have v=h, got {uv:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn all_six_faces_have_outward_ccw_winding() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        chunk.set(10, 10, 10, VoxelId::GRASS);
        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        assert_eq!(mesh.opaque.quad_count(), 6);
        assert_all_quads_outward_ccw(&mesh.opaque);

        let mut seen_dirs = [false; 6];
        for q in 0..6 {
            let dir = mesh.opaque.vertices[q * 4].decode_face_dir() as usize;
            seen_dirs[dir] = true;
        }
        assert_eq!(seen_dirs, [true; 6], "all 6 face directions must be emitted");
    }

    #[test]
    fn x_faces_ao_corners_match_exact_occluders() {
        // Probar AO en una esquina específica de cara +X (0) y cara -X (1)
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        chunk.set(10, 10, 10, VoxelId::STONE);
        // Oclusor en (+X, -Y, -Z) respecto al bloque -> debe oscurecer SOLO la esquina (11, 10, 10) de la cara +X
        chunk.set(11, 9, 9, VoxelId::STONE);
        // Oclusor en (-X, -Y, -Z) respecto al bloque -> debe oscurecer SOLO la esquina (10, 10, 10) de la cara -X
        chunk.set(9, 9, 9, VoxelId::STONE);

        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());
        assert_all_quads_outward_ccw(&mesh.opaque);

        // Inspeccionar los quads del voxel central (10, 10, 10) en +X (x=11) y -X (x=10)
        let mut found_pos_x = false;
        let mut found_neg_x = false;
        for q in 0..mesh.opaque.quad_count() {
            let verts = &mesh.opaque.vertices[q * 4..q * 4 + 4];
            let dir = verts[0].decode_face_dir();
            if dir == 0 && verts.iter().all(|v| v.decode_pos()[0] == 11 && v.decode_pos()[1] >= 10)
            {
                found_pos_x = true;
                for v in verts {
                    let p = v.decode_pos();
                    let expected_ao = if p == [11, 10, 10] { 2 } else { 3 };
                    assert_eq!(v.decode_ao(), expected_ao, "+X AO mismatch at vertex {p:?}");
                }
            }
            if dir == 1 && verts.iter().all(|v| v.decode_pos()[0] == 10 && v.decode_pos()[1] >= 10)
            {
                found_neg_x = true;
                for v in verts {
                    let p = v.decode_pos();
                    let expected_ao = if p == [10, 10, 10] { 2 } else { 3 };
                    assert_eq!(v.decode_ao(), expected_ao, "-X AO mismatch at vertex {p:?}");
                }
            }
        }
        assert!(found_pos_x && found_neg_x);
    }

    #[test]
    fn single_voxel_emits_6_quads() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        chunk.set(10, 10, 10, VoxelId::STONE);
        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());
        assert_eq!(mesh.opaque.quad_count(), 6);
        assert_eq!(mesh.opaque.vertices.len(), 24);
        assert!(mesh.foliage.is_empty());
        assert!(mesh.water.is_empty());
    }

    #[test]
    fn uniform_8x8x8_brick_greedy_merges_to_6_quads() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        chunk.fill_brick(2, 2, 2, VoxelId::STONE);
        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());
        // Sin greedy meshing serían 384 quads; con Binary Greedy Meshing colapsa a solo 6 quads!
        assert_eq!(mesh.opaque.quad_count(), 6);
        assert_all_quads_outward_ccw(&mesh.opaque);
    }

    #[test]
    fn neighbor_culling_eliminates_shared_border_faces() {
        let mut left = Chunk64::new_empty(ChunkPos::new(0, 0, 0));
        let mut right = Chunk64::new_empty(ChunkPos::new(1, 0, 0));
        left.set(63, 10, 10, VoxelId::STONE);
        right.set(0, 10, 10, VoxelId::STONE);

        let mut scratch = MesherScratch::new();
        let neighbors = ChunkNeighbors {
            pos_x: Some(&right),
            ..Default::default()
        };
        let mesh = scratch.mesh_chunk(&left, &neighbors);
        // La cara +X se oculta por el chunk vecino => solo 5 caras visibles
        assert_eq!(mesh.opaque.quad_count(), 5);
    }

    #[test]
    fn foliage_stream_separated_and_wind_anchored_to_rigid_trunk() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        // Tronco rígido en (10, 10, 10) y hoja adyacente en (11, 10, 10)
        chunk.set(10, 10, 10, VoxelId::BIRCH_LOG);
        chunk.set(11, 10, 10, VoxelId::LEAVES_BIRCH);

        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        // El tronco va en opaque (5 caras visibles), la hoja en foliage (5 caras visibles: lado compartido limpio)
        assert_eq!(mesh.opaque.quad_count(), 5);
        assert_eq!(mesh.foliage.quad_count(), 5);
        assert!(mesh.water.is_empty());
        assert_all_quads_outward_ccw(&mesh.opaque);
        assert_all_quads_outward_ccw(&mesh.foliage);

        // Ningún vértice de `opaque` debe tener WIND_SWAY
        for v in &mesh.opaque.vertices {
            assert_eq!(v.decode_flags() & vertex_flags::WIND_SWAY, 0);
        }

        // En `foliage`, todo vértice en x == 11 toca el tronco en (10, 10, 10) => WIND_SWAY = 0 (anclado!)
        // Todo vértice en x == 12 NO toca ningún sólido rígido => WIND_SWAY != 0 (ondea libremente!)
        let mut anchored_count = 0;
        let mut swaying_count = 0;
        for v in &mesh.foliage.vertices {
            let p = v.decode_pos();
            let has_wind = (v.decode_flags() & vertex_flags::WIND_SWAY) != 0;
            if p[0] == 11 {
                assert!(!has_wind, "foliage vertex {p:?} touching trunk must have WIND_SWAY cleared");
                anchored_count += 1;
            } else {
                assert_eq!(p[0], 12);
                assert!(has_wind, "outer foliage vertex {p:?} should sway with wind");
                swaying_count += 1;
            }
        }
        assert!(anchored_count > 0 && swaying_count > 0);
    }

    #[test]
    fn water_emits_top_and_side_faces_bordering_air_only() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        // Suelo de piedra debajo de un cubo de agua 2×1×1 elevado (cascada/borde costero)
        chunk.set(10, 9, 10, VoxelId::STONE);
        chunk.set(11, 9, 10, VoxelId::STONE);
        chunk.set(10, 10, 10, VoxelId::WATER);
        chunk.set(11, 10, 10, VoxelId::WATER);

        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        // Agua 2×1×1 sobre piedra:
        // - Cara superior +Y (1 quad greedy 2×1)
        // - 4 caras laterales contra aire: +X (1), -X (1), +Z (1 greedy 2×1), -Z (1 greedy 2×1)
        // - Cara inferior -Y oculta contra la piedra => 0 quads
        // Total = 5 quads de agua con winding CCW correcto!
        assert_eq!(mesh.water.quad_count(), 5);
        assert_all_quads_outward_ccw(&mesh.water);
        for v in &mesh.water.vertices {
            assert_ne!(v.decode_flags() & vertex_flags::WATER, 0);
        }
    }

    #[test]
    fn lod2_mesher_downsamples_dominant_material_at_2x_scale() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        // Rellenar una celda LOD 2×2×2 en (20..22, 10..12, 30..32) con 4 GRASS arriba y 4 DIRT abajo
        for z in 30..32 {
            for x in 20..22 {
                chunk.set(x, 10, z, VoxelId::DIRT);
                chunk.set(x, 11, z, VoxelId::GRASS);
            }
        }
        // Segunda celda adyacente (22..24, 10..12, 30..32) con mayoría STONE (5 STONE, 3 AIR)
        chunk.set(22, 10, 30, VoxelId::STONE);
        chunk.set(23, 10, 30, VoxelId::STONE);
        chunk.set(22, 10, 31, VoxelId::STONE);
        chunk.set(23, 10, 31, VoxelId::STONE);
        chunk.set(22, 11, 30, VoxelId::STONE);

        let mut scratch = MesherScratch::new();
        let lod = scratch.mesh_chunk_lod2(&chunk);

        // 2 celdas LOD adyacentes => 10 caras exteriores (cada una 6 - 1 compartida)
        assert_eq!(lod.quad_count(), 10);
        assert_all_quads_outward_ccw(&lod);

        // Todas las coordenadas LOD2 deben ser pares en 0..=64
        for v in &lod.vertices {
            let p = v.decode_pos();
            assert!(p[0] <= 64 && p[1] <= 64 && p[2] <= 64);
            assert_eq!(p[0] % 2, 0, "LOD2 x must be step 2, got {p:?}");
            assert_eq!(p[1] % 2, 0, "LOD2 y must be step 2, got {p:?}");
            assert_eq!(p[2] % 2, 0, "LOD2 z must be step 2, got {p:?}");
        }

        // La celda (20..22) con 4 GRASS arriba vs 4 DIRT abajo debe elegir GRASS (cara +Y usa GRASS_TOP)
        let has_grass_top = lod.vertices.iter().any(|v| {
            v.decode_face_dir() == 2
                && v.decode_tex_layer() == crate::tile::GRASS_TOP
                && v.decode_pos()[0] <= 22
        });
        assert!(has_grass_top, "LOD2 tie-break should preserve top surface GRASS");

        // Un chunk uniforme 8×8×8 en LOD2 debe fusionarse en exactamente 6 quads de tamaño 8×8
        let mut uniform_chunk = Chunk64::new_empty(ChunkPos::ZERO);
        uniform_chunk.fill_brick(1, 1, 1, VoxelId::SLATE);
        let uniform_lod = scratch.mesh_chunk_lod2(&uniform_chunk);
        assert_eq!(uniform_lod.quad_count(), 6);
        assert_all_quads_outward_ccw(&uniform_lod);
    }

    #[test]
    fn cross_flora_emits_x_quads_without_occluding_terrain_below() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        let plants = [
            (VoxelId::TALL_GRASS, crate::tile::TALL_GRASS),
            (VoxelId::WILDFLOWER_BLUE, crate::tile::WILDFLOWER_BLUE),
            (VoxelId::WILDFLOWER_GOLD, crate::tile::WILDFLOWER_GOLD),
            (VoxelId::LAVENDER_TUFT, crate::tile::LAVENDER_TUFT),
            (VoxelId::FERN, crate::tile::FERN),
        ];

        for (i, &(plant, _)) in plants.iter().enumerate() {
            let x = 10 + i;
            chunk.set(x, 10, 10, VoxelId::GRASS);
            chunk.set(x, 11, 10, plant);
        }

        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        // La fila de 5 GRASS se fusiona en 6 caras exteriores incluyendo la cara superior +Y intacta
        // (las plantas cruzadas NO deben ocluir el terreno debajo ni emitir cubos sólidos).
        assert_eq!(mesh.opaque.quad_count(), 6);
        assert!(mesh.foliage.is_empty());
        assert!(mesh.water.is_empty());
        assert_all_quads_outward_ccw(&mesh.opaque);

        let has_top_grass = mesh.opaque.vertices.iter().any(|v| {
            v.decode_face_dir() == 2
                && v.decode_tex_layer() == crate::tile::GRASS_TOP
                && v.decode_pos()[1] == 11
        });
        assert!(has_top_grass, "terrain beneath cross-flora must remain unoccluded");

        // 3 plantas estrelladas de 3 planos (`TALL_GRASS`, `WILDFLOWER_BLUE`, `FERN`) × 3 = 9 quads
        // + 2 plantas en cruz (`WILDFLOWER_GOLD`, `LAVENDER_TUFT`) × 2 = 4 quads => 13 quads totales!
        let expected_quad_tiles: Vec<(u16, bool)> = plants
            .iter()
            .flat_map(|&(plant, tile)| {
                let is_star = matches!(
                    plant,
                    VoxelId::FERN | VoxelId::TALL_GRASS | VoxelId::WILDFLOWER_BLUE
                );
                let count = if is_star { 3 } else { 2 };
                std::iter::repeat_n((tile, is_star), count)
            })
            .collect();
        assert_eq!(mesh.flora.quad_count(), expected_quad_tiles.len());
        assert_eq!(mesh.flora.vertices.len(), expected_quad_tiles.len() * 4);

        for (q, &(expected_tile, is_star)) in expected_quad_tiles.iter().enumerate() {
            let verts = &mesh.flora.vertices[q * 4..q * 4 + 4];
            for v in verts {
                let p = v.decode_pos();
                let flags = v.decode_flags();
                let uv = v.decode_uv();
                let dir = v.decode_face_dir();
                assert!(p[0] <= 64 && p[1] <= 64 && p[2] <= 64);
                assert_eq!(v.decode_tex_layer(), expected_tile);
                if is_star {
                    assert!(
                        matches!(dir, 2 | 6 | 7),
                        "3-plane star flora face_dir must be 2/6/7 (got {dir})"
                    );
                    assert_ne!(flags & vertex_flags::FLORA_STAR, 0);
                } else {
                    assert_eq!(dir, 2);
                    assert_eq!(flags & vertex_flags::FLORA_STAR, 0);
                }
                assert_ne!(flags & vertex_flags::ALPHA_CUTOUT, 0);
                if p[1] == 11 {
                    assert_eq!(flags & vertex_flags::WIND_SWAY, 0, "plant roots must stay anchored");
                    assert_eq!(uv[1], 1, "bottom of flora quad must sample v=1");
                } else {
                    assert_eq!(p[1], 12);
                    assert_ne!(flags & vertex_flags::WIND_SWAY, 0, "plant tips must sway");
                    assert_eq!(uv[1], 0, "top of flora quad must sample v=0");
                }
            }
            // Provoking vertex (primer índice de ambos triángulos) debe llevar ALPHA_CUTOUT | WIND_SWAY
            for tri in 0..2 {
                let prov = mesh.flora.vertices[mesh.flora.indices[q * 6 + tri * 3] as usize];
                let p_flags = prov.decode_flags();
                assert_ne!(p_flags & vertex_flags::ALPHA_CUTOUT, 0);
                assert_ne!(p_flags & vertex_flags::WIND_SWAY, 0);
            }
        }
    }

    #[test]
    fn star_fan_undergrowth_emits_three_planes_with_exact_cell_reconstruction() {
        let mut scratch = MesherScratch::new();
        for (plant, expected_tile) in [
            (VoxelId::FERN, crate::tile::FERN),
            (VoxelId::TALL_GRASS, crate::tile::TALL_GRASS),
            (VoxelId::WILDFLOWER_BLUE, crate::tile::WILDFLOWER_BLUE),
        ] {
            let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
            let (tx, ty, tz) = (17usize, 23usize, 31usize);
            chunk.set(tx, ty - 1, tz, VoxelId::GRASS_AUTUMN);
            chunk.set(tx, ty, tz, plant);

            let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());
            assert_eq!(
                mesh.flora.quad_count(),
                3,
                "{plant:?} must emit exactly 3 star/fan planes"
            );
            assert_eq!(mesh.flora.vertices.len(), 12);
            assert_eq!(mesh.flora.indices.len(), 18);

            let mut seen_dirs = [false; 3];
            for q in 0..3 {
                let verts = &mesh.flora.vertices[q * 4..q * 4 + 4];
                let dir = verts[0].decode_face_dir();
                match dir {
                    2 => seen_dirs[0] = true,
                    6 => seen_dirs[1] = true,
                    7 => seen_dirs[2] = true,
                    other => panic!("unexpected star-flora plane face_dir={other}"),
                }

                for v in verts {
                    let p = v.decode_pos();
                    let uv = v.decode_uv();
                    let flags = v.decode_flags();
                    assert_eq!(v.decode_face_dir(), dir);
                    assert_eq!(v.decode_tex_layer(), expected_tile);
                    assert_ne!(flags & vertex_flags::ALPHA_CUTOUT, 0);
                    assert_ne!(flags & vertex_flags::FLORA_STAR, 0);

                    // Exact voxel.wgsl::vs_main cell reconstruction parity!
                    let u = uv[0] as i32;
                    let is_top = if (flags & vertex_flags::WIND_SWAY) != 0 { 1i32 } else { 0 };
                    let (cx, cz) = match dir {
                        6 => (p[0] as i32 - (1 - u), p[2] as i32 - u),
                        7 => (p[0] as i32 - u, p[2] as i32 - is_top),
                        _ => (p[0] as i32 - u, p[2] as i32 - u),
                    };
                    let cy = p[1] as i32 - is_top;
                    assert_eq!(
                        (cx, cy, cz),
                        (tx as i32, ty as i32, tz as i32),
                        "{plant:?} plane face_dir={dir} vertex {p:?} uv={uv:?} failed exact cell reconstruction"
                    );
                }
            }
            assert_eq!(
                seen_dirs,
                [true, true, true],
                "{plant:?} must emit all 3 star planes (0°=dir2, 60°=dir6, 120°=dir7)"
            );
        }
    }

    #[test]
    fn lilypad_emits_flat_horizontal_quad_and_preserves_water_surface() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        chunk.set(12, 10, 12, VoxelId::WATER);
        chunk.set(12, 11, 12, VoxelId::LILYPAD);

        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        assert!(mesh.opaque.is_empty());
        assert!(mesh.foliage.is_empty());
        // El agua conserva todas sus 6 caras contra aire/nenúfar, incluyendo +Y en y=11
        assert_eq!(mesh.water.quad_count(), 6);
        assert_all_quads_outward_ccw(&mesh.water);

        // El nenúfar emite exactamente 1 quad horizontal +Y en y=11 con ALPHA_CUTOUT | WIND_SWAY
        assert_eq!(mesh.flora.quad_count(), 1);
        assert_all_quads_outward_ccw(&mesh.flora);
        for v in &mesh.flora.vertices {
            assert_eq!(v.decode_pos()[1], 11);
            assert_eq!(v.decode_face_dir(), 2);
            assert_eq!(v.decode_tex_layer(), crate::tile::LILYPAD);
            assert_ne!(v.decode_flags() & vertex_flags::ALPHA_CUTOUT, 0);
            assert_ne!(v.decode_flags() & vertex_flags::WIND_SWAY, 0);
        }
    }

    #[test]
    fn submerged_coral_emits_cross_flora_without_interior_water_walls() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        for y in 9..=11 {
            for z in 9..=11 {
                for x in 9..=11 {
                    chunk.set(x, y, z, VoxelId::WATER);
                }
            }
        }
        chunk.set(10, 10, 10, VoxelId::CORAL_PINK);

        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        // El bloque 3×3×3 de agua solo emite sus 6 caras exteriores (0 paredes interiores contra coral!)
        assert_eq!(mesh.water.quad_count(), 6);
        assert_all_quads_outward_ccw(&mesh.water);
        // El coral sumergido emite 2 quads cruzados 3D en `mesh.flora`
        assert_eq!(mesh.flora.quad_count(), 2);
        for v in &mesh.flora.vertices {
            assert_eq!(v.decode_tex_layer(), crate::tile::CORAL_PINK);
            assert_ne!(v.decode_flags() & vertex_flags::ALPHA_CUTOUT, 0);
        }
    }

    #[test]
    fn tree_canopy_emits_dense_foliage_plus_feathery_outer_tufts() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        for y in 8..12 {
            chunk.set(20, y, 20, VoxelId::OAK_LOG);
        }
        for y in 12..15 {
            for z in 18..=22 {
                for x in 18..=22 {
                    chunk.set(x, y, z, VoxelId::LEAVES_OAK);
                }
            }
        }

        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        assert!(!mesh.opaque.is_empty());
        assert!(!mesh.foliage.is_empty());
        assert!(!mesh.flora.is_empty(), "exposed tree canopy must emit feathery leaf tufts");
        assert_all_quads_outward_ccw(&mesh.opaque);
        assert_all_quads_outward_ccw(&mesh.foliage);

        // Todos los flecos exteriores llevan ALPHA_CUTOUT, textura LEAVES_OAK y coordenadas en 0..=64
        for v in &mesh.flora.vertices {
            let p = v.decode_pos();
            assert!(p[0] <= 64 && p[1] <= 64 && p[2] <= 64);
            assert_eq!(v.decode_tex_layer(), crate::tile::LEAVES_OAK);
            assert_ne!(v.decode_flags() & vertex_flags::ALPHA_CUTOUT, 0);
        }
    }

    #[test]
    fn lod4_mesher_downsamples_step4_outward_ccw_and_skips_cross_flora() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        // Colina escalonada 32×32 con capa de piedra/tierra debajo de GRASS + flora cruzada encima
        for z in 8..40 {
            for x in 8..40 {
                let h = 11 + ((x + z) / 8) % 4;
                for y in 0..h {
                    let mat = if y + 1 == h {
                        VoxelId::GRASS
                    } else if y + 2 == h {
                        VoxelId::DIRT
                    } else {
                        VoxelId::STONE
                    };
                    chunk.set(x, y, z, mat);
                }
                chunk.set(x, h, z, VoxelId::TALL_GRASS);
                if (x + z) % 3 == 0 {
                    chunk.set(x, h + 1, z, VoxelId::WILDFLOWER_BLUE);
                }
            }
        }
        // Isla flotante únicamente de flora cruzada en otra zona: LOD4 debe ignorarla por completo
        for z in 52..56 {
            for x in 52..56 {
                chunk.set(x, 40, z, VoxelId::FERN);
            }
        }

        let mut scratch = MesherScratch::new();
        let full = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());
        let lod4 = scratch.mesh_chunk_lod4(&chunk);

        assert!(!lod4.is_empty());
        assert_all_quads_outward_ccw(&lod4);
        assert!(
            lod4.quad_count() * 4 < full.opaque.quad_count() + full.flora.quad_count(),
            "LOD4 should dramatically reduce quad count (lod4={} vs full opaque={} + flora={})",
            lod4.quad_count(),
            full.opaque.quad_count(),
            full.flora.quad_count(),
        );

        let mut saw_grass_top = false;
        for v in &lod4.vertices {
            let p = v.decode_pos();
            assert!(p[0] <= 64 && p[1] <= 64 && p[2] <= 64);
            assert_eq!(p[0] % 4, 0, "LOD4 x must be step 4, got {p:?}");
            assert_eq!(p[1] % 4, 0, "LOD4 y must be step 4, got {p:?}");
            assert_eq!(p[2] % 4, 0, "LOD4 z must be step 4, got {p:?}");
            assert_ne!(
                v.decode_tex_layer(),
                crate::tile::FERN,
                "LOD4 must skip cross-flora"
            );
            assert_ne!(
                v.decode_tex_layer(),
                crate::tile::TALL_GRASS,
                "LOD4 must skip cross-flora"
            );
            if v.decode_face_dir() == 2 && v.decode_tex_layer() == crate::tile::GRASS_TOP {
                saw_grass_top = true;
            }
        }
        assert!(
            saw_grass_top,
            "LOD4 surface-weighted dominant picker must preserve GRASS on hilltops"
        );

        // Un brick uniforme 8×8×8 en LOD4 colapsa en exactamente 6 quads
        let mut uniform_chunk = Chunk64::new_empty(ChunkPos::ZERO);
        uniform_chunk.fill_brick(2, 2, 2, VoxelId::RUIN_BRICK);
        let uniform_lod4 = scratch.mesh_chunk_lod4(&uniform_chunk);
        assert_eq!(uniform_lod4.quad_count(), 6);
        assert_all_quads_outward_ccw(&uniform_lod4);
    }

    #[test]
    fn translucent_glass_and_portals_cull_identical_neighbors_without_occluding_stone() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        // Bloque de piedra detrás de un panel de vidrio 2×2×1
        chunk.set(10, 10, 9, VoxelId::STONE);
        chunk.set(10, 10, 10, VoxelId::GLASS);
        chunk.set(11, 10, 10, VoxelId::GLASS);
        chunk.set(10, 11, 10, VoxelId::GLASS);
        chunk.set(11, 11, 10, VoxelId::GLASS);
        // Vitral distinto junto al vidrio transparente -> debe conservar cara divisoria entre ambos
        chunk.set(12, 10, 10, VoxelId::STAINED_GLASS_CYAN);

        let mut scratch = MesherScratch::new();
        let mut mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());

        // La piedra conserva sus 6 caras visibles (el vidrio NO ocluye terreno opaco!)
        assert_eq!(mesh.opaque.quad_count(), 6);
        assert!(!mesh.translucent.is_empty());
        assert_all_quads_outward_ccw(&mesh.translucent);
        for v in &mesh.translucent.vertices {
            assert_ne!(v.decode_flags() & vertex_flags::TRANSLUCENT, 0);
        }

        // Verificar cortina de portal 2×3 dentro de marco opaco
        let mut portal_chunk = Chunk64::new_empty(ChunkPos::ZERO);
        for y in 10..15 {
            for x in 10..14 {
                let border = x == 10 || x == 13 || y == 10 || y == 14;
                let mat = if border {
                    VoxelId::PORTAL_AETHER_FRAME
                } else {
                    VoxelId::PORTAL_AETHER_CORE
                };
                portal_chunk.set(x, y, 10, mat);
            }
        }
        let portal_mesh = scratch.mesh_chunk(&portal_chunk, &ChunkNeighbors::default());
        // La cortina interior 2×3 solo emite 2 quads greedy (+Z y -Z), sin caras internas ni Z-fighting contra el marco!
        assert_eq!(portal_mesh.translucent.quad_count(), 2);
        assert_all_quads_outward_ccw(&portal_mesh.translucent);
        for v in &portal_mesh.translucent.vertices {
            let flags = v.decode_flags();
            assert_ne!(flags & vertex_flags::TRANSLUCENT, 0);
            assert_ne!(flags & vertex_flags::EMISSIVE, 0);
        }

        // Helpers total_quads / is_empty / clear
        assert_eq!(
            mesh.total_quads(),
            mesh.opaque.quad_count()
                + mesh.foliage.quad_count()
                + mesh.flora.quad_count()
                + mesh.water.quad_count()
                + mesh.translucent.quad_count()
        );
        assert!(!mesh.is_empty());
        mesh.clear();
        assert!(mesh.is_empty());
        assert_eq!(mesh.total_quads(), 0);
    }
}
