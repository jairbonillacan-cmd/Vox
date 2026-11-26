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
//! - Separación limpia en 3 flujos: `opaque`, `foliage` y `water` (con caras laterales contra aire).
//! - Generador rápido **LOD 2×** (`mesh_chunk_lod2`) downsampleado `64³ -> 32³` compatible con el
//!   mismo formato de vértice compacto de 8 bytes (`PackedVoxelVertex`).

use crate::{BRICK_SIZE, BRICKS_PER_AXIS, Brick, CHUNK_SIZE, Chunk64, VoxelId};

const PADDED: usize = CHUNK_SIZE + 2; // 66 (1 voxel de borde por lado para vecinos y AO)
const LOD2_SIZE: usize = CHUNK_SIZE / 2; // 32

/// Flags de material empaquetados en los bits 26..32 de `PackedVoxelVertex::packed_pos`.
pub mod vertex_flags {
    pub const WIND_SWAY: u32 = 1 << 0;
    pub const EMISSIVE: u32 = 1 << 1;
    pub const WATER: u32 = 1 << 2;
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
    /// - bits 26..32: `flags` (`WIND_SWAY | EMISSIVE | WATER`)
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
}

/// Resultado completo del meshing de un `Chunk64`, separado en 3 pasadas limpias.
#[derive(Debug, Clone, Default)]
pub struct ChunkMesh {
    /// Terreno sólido, rocas, troncos, arquitectura y emisivos no-follaje.
    pub opaque: MeshData,
    /// Hojas y flora (`VoxelId::is_foliage()`) con anclaje anti-grietas contra sólidos rígidos.
    pub foliage: MeshData,
    /// Agua cristalina y pantanosa (superficie superior y bordes laterales/inferiores contra aire).
    pub water: MeshData,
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
    has_water: bool,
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
            has_water: false,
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
        self.has_water = false;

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
                            if is_wat {
                                self.has_water = true;
                            }
                            for ly in 0..BRICK_SIZE {
                                let y = oy + ly;
                                for lz in 0..BRICK_SIZE {
                                    let z = oz + lz;
                                    let row_start = Self::pad_idx(ox + 1, y + 1, z + 1);
                                    self.voxels[row_start..row_start + BRICK_SIZE].fill(*id);
                                    if is_op {
                                        self.opaque_x[y * CHUNK_SIZE + z] |= 0xFFu64 << ox;
                                        for lx in 0..BRICK_SIZE {
                                            let x = ox + lx;
                                            self.opaque_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.opaque_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                        }
                                    } else if is_wat {
                                        self.water_x[y * CHUNK_SIZE + z] |= 0xFFu64 << ox;
                                        for lx in 0..BRICK_SIZE {
                                            let x = ox + lx;
                                            self.water_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.water_z[x * CHUNK_SIZE + y] |= 1u64 << z;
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
                                        } else if id.is_water() {
                                            self.has_water = true;
                                            self.water_x[y * CHUNK_SIZE + z] |= 1u64 << x;
                                            self.water_y[x * CHUNK_SIZE + z] |= 1u64 << y;
                                            self.water_z[x * CHUNK_SIZE + y] |= 1u64 << z;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Copiar 1 voxel de borde desde los 6 vecinos cardinales (culling sin costuras)
        if let Some(n) = neighbors.neg_x {
            for y in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    self.voxels[Self::pad_idx(0, y + 1, z + 1)] = n.get(CHUNK_SIZE - 1, y, z);
                }
            }
        }
        if let Some(n) = neighbors.pos_x {
            for y in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    self.voxels[Self::pad_idx(CHUNK_SIZE + 1, y + 1, z + 1)] = n.get(0, y, z);
                }
            }
        }
        if let Some(n) = neighbors.neg_y {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    self.voxels[Self::pad_idx(x + 1, 0, z + 1)] = n.get(x, CHUNK_SIZE - 1, z);
                }
            }
        }
        if let Some(n) = neighbors.pos_y {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    self.voxels[Self::pad_idx(x + 1, CHUNK_SIZE + 1, z + 1)] = n.get(x, 0, z);
                }
            }
        }
        if let Some(n) = neighbors.neg_z {
            for x in 0..CHUNK_SIZE {
                for y in 0..CHUNK_SIZE {
                    self.voxels[Self::pad_idx(x + 1, y + 1, 0)] = n.get(x, y, CHUNK_SIZE - 1);
                }
            }
        }
        if let Some(n) = neighbors.pos_z {
            for x in 0..CHUNK_SIZE {
                for y in 0..CHUNK_SIZE {
                    self.voxels[Self::pad_idx(x + 1, y + 1, CHUNK_SIZE + 1)] = n.get(x, y, 0);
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

    /// Genera la malla binaria + greedy para un chunk completo separada en `opaque`, `foliage` y `water`.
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

        // --- 2. AGUA en las 6 direcciones donde limita con aire (superficie + cascadas/bordes costeros) ---
        if self.has_water {
            self.mesh_water(&mut out.water);
        }

        out
    }

    /// Mesher rápido **LOD 2×**: downsamplea `64³ -> 32³` eligiendo el material dominante no-aire
    /// por celda `2×2×2` y realiza greedy meshing a escala 2× (coordenadas en `0..=64` paso 2).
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
                            if id.is_air() {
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

    /// Emite caras de agua en los 3 ejes donde el agua limita con aire (`+Y`, lados de cascadas/costas y `-Y`).
    fn mesh_water(&mut self, water: &mut MeshData) {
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
                    ((!self.get_padded(CHUNK_SIZE + 1, y + 1, z + 1).is_air()) as u64) << 63;
                let neighbor_neg = (!self.get_padded(0, y + 1, z + 1).is_air()) as u64;

                let mut pos_faces = w_col & !((non_air >> 1) | neighbor_pos);
                let mut neg_faces = w_col & !((non_air << 1) | neighbor_neg);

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
                    ((!self.get_padded(x + 1, CHUNK_SIZE + 1, z + 1).is_air()) as u64) << 63;
                let neighbor_neg = (!self.get_padded(x + 1, 0, z + 1).is_air()) as u64;

                let mut pos_faces = w_col & !((non_air >> 1) | neighbor_pos);
                let mut neg_faces = w_col & !((non_air << 1) | neighbor_neg);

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
                    ((!self.get_padded(x + 1, y + 1, CHUNK_SIZE + 1).is_air()) as u64) << 63;
                let neighbor_neg = (!self.get_padded(x + 1, y + 1, 0).is_air()) as u64;

                let mut pos_faces = w_col & !((non_air >> 1) | neighbor_pos);
                let mut neg_faces = w_col & !((non_air << 1) | neighbor_neg);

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
                        self.slice_mask[y * CHUNK_SIZE + x] = pack_merge_key(id, [3, 3, 3, 3], 0);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice_single(water, face_dir, z as u32);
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
}

#[inline]
fn pick_dominant_non_air(samples: [VoxelId; 8]) -> VoxelId {
    let mut counts: [(VoxelId, u8); 8] = [(VoxelId::AIR, 0); 8];
    let mut unique = 0usize;
    let mut best_id = VoxelId::AIR;
    let mut best_count = 0u8;

    for id in samples {
        if id.is_air() {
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
}
