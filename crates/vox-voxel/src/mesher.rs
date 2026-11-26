//! Binary Greedy Meshing de alto rendimiento para `Chunk64` (64×64×64).
//!
//! Características:
//! - Culling por operaciones de bits de 64 bits (`col & !(col >> 1)`) en los 3 ejes.
//! - Culling sin costuras entre chunks vecinos (`ChunkNeighbors`).
//! - Fusión 2D Greedy por plano combinando `(VoxelId, AO de 4 esquinas)`.
//! - Smooth Vertex Ambient Occlusion (4 niveles) con flip de diagonal anti-artefactos.
//! - Vértice ultracompacto de **8 bytes** (`PackedVoxelVertex`) listo para GPU.
//! - Separación automática entre geometría opaca y superficie de agua translúcida.

use crate::{BRICK_SIZE, BRICKS_PER_AXIS, Brick, CHUNK_SIZE, Chunk64, VoxelId};

const PADDED: usize = CHUNK_SIZE + 2; // 66 (1 voxel de borde por lado para vecinos y AO)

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
        Self { packed_pos, packed_tex }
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

/// Resultado completo del meshing de un `Chunk64`.
#[derive(Debug, Clone, Default)]
pub struct ChunkMesh {
    pub opaque: MeshData,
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
    /// Clave de fusión 2D por plano (`64×64`): 0 = sin cara visible.
    slice_mask: Vec<u32>,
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
            slice_mask: vec![0; CHUNK_SIZE * CHUNK_SIZE],
        }
    }

    #[inline]
    fn pad_idx(px: usize, py: usize, pz: usize) -> usize {
        px + pz * PADDED + py * PADDED * PADDED
    }

    #[inline]
    fn get_padded(&self, px: usize, py: usize, pz: usize) -> VoxelId {
        self.voxels[Self::pad_idx(px, py, pz)]
    }

    #[inline]
    fn is_opaque_padded(&self, px: usize, py: usize, pz: usize) -> bool {
        self.voxels[Self::pad_idx(px, py, pz)].is_opaque()
    }

    fn load_chunk(&mut self, chunk: &Chunk64, neighbors: &ChunkNeighbors<'_>) {
        self.voxels.fill(VoxelId::AIR);
        self.opaque_x.fill(0);
        self.opaque_y.fill(0);
        self.opaque_z.fill(0);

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

    /// Genera la malla binaria + greedy para un chunk completo.
    pub fn mesh_chunk(&mut self, chunk: &Chunk64, neighbors: &ChunkNeighbors<'_>) -> ChunkMesh {
        let mut out = ChunkMesh::default();
        if chunk.non_empty_brick_count() == 0 {
            return out;
        }
        self.load_chunk(chunk, neighbors);

        // --- 1. Geometría OPACA en las 6 direcciones mediante Bitwise Culling + Greedy 2D ---
        // +X (0) y -X (1): planos en x, coordenadas (u=z, v=y)
        self.mesh_axis_x(&mut out.opaque);
        // +Y (2) y -Y (3): planos en y, coordenadas (u=x, v=z)
        self.mesh_axis_y(&mut out.opaque);
        // +Z (4) y -Z (5): planos en z, coordenadas (u=x, v=y)
        self.mesh_axis_z(&mut out.opaque);

        // --- 2. Superficie de AGUA (solo cara superior +Y contra aire para limpieza y FPS máximos) ---
        self.mesh_water_surface(&mut out.water);

        out
    }

    fn mesh_axis_x(&mut self, mesh: &mut MeshData) {
        // Guardamos máscaras de caras visibles por plano X usando culling binario de 64 bits
        let mut pos_planes = [[0u64; CHUNK_SIZE]; CHUNK_SIZE]; // [x][y] bit z
        let mut neg_planes = [[0u64; CHUNK_SIZE]; CHUNK_SIZE];

        for y in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let col = self.opaque_x[y * CHUNK_SIZE + z];
                if col == 0 {
                    continue;
                }
                let neighbor_pos = (self.is_opaque_padded(CHUNK_SIZE + 1, y + 1, z + 1) as u64) << 63;
                let neighbor_neg = self.is_opaque_padded(0, y + 1, z + 1) as u64;

                let mut pos_faces = col & !((col >> 1) | neighbor_pos);
                let mut neg_faces = col & !((col << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let x = pos_faces.trailing_zeros() as usize;
                    pos_planes[x][y] |= 1u64 << z;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let x = neg_faces.trailing_zeros() as usize;
                    neg_planes[x][y] |= 1u64 << z;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, planes) in [(0u8, &pos_planes), (1u8, &neg_planes)] {
            for (x, plane) in planes.iter().enumerate() {
                if plane.iter().all(|&m| m == 0) {
                    continue;
                }
                self.slice_mask.fill(0);
                for (y, &row_bits) in plane.iter().enumerate() {
                    let mut bits = row_bits;
                    while bits != 0 {
                        let z = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        let ao = self.compute_face_ao(x + 1, y + 1, z + 1, face_dir);
                        self.slice_mask[y * CHUNK_SIZE + z] = pack_merge_key(id, ao);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice(mesh, face_dir, x as u32);
            }
        }
    }

    fn mesh_axis_y(&mut self, mesh: &mut MeshData) {
        let mut pos_planes = [[0u64; CHUNK_SIZE]; CHUNK_SIZE]; // [y][z] bit x
        let mut neg_planes = [[0u64; CHUNK_SIZE]; CHUNK_SIZE];

        for x in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                let col = self.opaque_y[x * CHUNK_SIZE + z];
                if col == 0 {
                    continue;
                }
                let neighbor_pos = (self.is_opaque_padded(x + 1, CHUNK_SIZE + 1, z + 1) as u64) << 63;
                let neighbor_neg = self.is_opaque_padded(x + 1, 0, z + 1) as u64;

                let mut pos_faces = col & !((col >> 1) | neighbor_pos);
                let mut neg_faces = col & !((col << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let y = pos_faces.trailing_zeros() as usize;
                    pos_planes[y][z] |= 1u64 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let y = neg_faces.trailing_zeros() as usize;
                    neg_planes[y][z] |= 1u64 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, planes) in [(2u8, &pos_planes), (3u8, &neg_planes)] {
            for (y, plane) in planes.iter().enumerate() {
                if plane.iter().all(|&m| m == 0) {
                    continue;
                }
                self.slice_mask.fill(0);
                for (z, &row_bits) in plane.iter().enumerate() {
                    let mut bits = row_bits;
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        let ao = self.compute_face_ao(x + 1, y + 1, z + 1, face_dir);
                        self.slice_mask[z * CHUNK_SIZE + x] = pack_merge_key(id, ao);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice(mesh, face_dir, y as u32);
            }
        }
    }

    fn mesh_axis_z(&mut self, mesh: &mut MeshData) {
        let mut pos_planes = [[0u64; CHUNK_SIZE]; CHUNK_SIZE]; // [z][y] bit x
        let mut neg_planes = [[0u64; CHUNK_SIZE]; CHUNK_SIZE];

        for x in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                let col = self.opaque_z[x * CHUNK_SIZE + y];
                if col == 0 {
                    continue;
                }
                let neighbor_pos = (self.is_opaque_padded(x + 1, y + 1, CHUNK_SIZE + 1) as u64) << 63;
                let neighbor_neg = self.is_opaque_padded(x + 1, y + 1, 0) as u64;

                let mut pos_faces = col & !((col >> 1) | neighbor_pos);
                let mut neg_faces = col & !((col << 1) | neighbor_neg);

                while pos_faces != 0 {
                    let z = pos_faces.trailing_zeros() as usize;
                    pos_planes[z][y] |= 1u64 << x;
                    pos_faces &= pos_faces - 1;
                }
                while neg_faces != 0 {
                    let z = neg_faces.trailing_zeros() as usize;
                    neg_planes[z][y] |= 1u64 << x;
                    neg_faces &= neg_faces - 1;
                }
            }
        }

        for (face_dir, planes) in [(4u8, &pos_planes), (5u8, &neg_planes)] {
            for (z, plane) in planes.iter().enumerate() {
                if plane.iter().all(|&m| m == 0) {
                    continue;
                }
                self.slice_mask.fill(0);
                for (y, &row_bits) in plane.iter().enumerate() {
                    let mut bits = row_bits;
                    while bits != 0 {
                        let x = bits.trailing_zeros() as usize;
                        let id = self.get_padded(x + 1, y + 1, z + 1);
                        let ao = self.compute_face_ao(x + 1, y + 1, z + 1, face_dir);
                        self.slice_mask[y * CHUNK_SIZE + x] = pack_merge_key(id, ao);
                        bits &= bits - 1;
                    }
                }
                self.greedy_emit_slice(mesh, face_dir, z as u32);
            }
        }
    }

    fn mesh_water_surface(&mut self, mesh: &mut MeshData) {
        for y in 0..CHUNK_SIZE {
            let mut any_water = false;
            self.slice_mask.fill(0);
            for z in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let id = self.get_padded(x + 1, y + 1, z + 1);
                    if id.is_water() && self.get_padded(x + 1, y + 2, z + 1).is_air() {
                        self.slice_mask[z * CHUNK_SIZE + x] = pack_merge_key(id, [3, 3, 3, 3]);
                        any_water = true;
                    }
                }
            }
            if any_water {
                self.greedy_emit_slice(mesh, 2, y as u32);
            }
        }
    }

    /// Fusión 2D Greedy estándar sobre `self.slice_mask[v * 64 + u]`.
    fn greedy_emit_slice(&mut self, mesh: &mut MeshData, face_dir: u8, d: u32) {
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

                let (voxel_id, ao) = unpack_merge_key(key);
                emit_quad(mesh, face_dir, d, u as u32, v as u32, w as u32, h as u32, voxel_id, ao);
                u += w;
            }
        }
    }
}

#[inline]
fn pack_merge_key(id: VoxelId, ao: [u8; 4]) -> u32 {
    ((id.0 as u32) << 8)
        | ((ao[0] as u32) << 6)
        | ((ao[1] as u32) << 4)
        | ((ao[2] as u32) << 2)
        | (ao[3] as u32)
}

#[inline]
fn unpack_merge_key(key: u32) -> (VoxelId, [u8; 4]) {
    let id = VoxelId((key >> 8) as u16);
    let ao = [
        ((key >> 6) & 3) as u8,
        ((key >> 4) & 3) as u8,
        ((key >> 2) & 3) as u8,
        (key & 3) as u8,
    ];
    (id, ao)
}

#[allow(clippy::too_many_arguments)]
fn emit_quad(
    mesh: &mut MeshData,
    face_dir: u8,
    d: u32,
    u: u32,
    v: u32,
    w: u32,
    h: u32,
    id: VoxelId,
    ao: [u8; 4],
) {
    let tile = id.tile_for_face(face_dir);
    let mut flags = 0u32;
    if id.has_wind_sway() {
        flags |= vertex_flags::WIND_SWAY;
    }
    if id.is_emissive() {
        flags |= vertex_flags::EMISSIVE;
    }
    if id.is_water() {
        flags |= vertex_flags::WATER;
    }

    // 4 esquinas en coordenadas (u, v): c0=(0,0), c1=(w,0), c2=(w,h), c3=(0,h)
    // Con winding CCW (front-face hacia afuera de cada dirección).
    let (p0, p1, p2, p3, uv0, uv1, uv2, uv3, q_ao) = match face_dir {
        // +X: x = d + 1, u = z, v = y. Normal (+1, 0, 0) => CCW: (z+w,y), (z+w,y+h), (z,y+h), (z,y)
        0 => (
            (d + 1, v, u + w),
            (d + 1, v + h, u + w),
            (d + 1, v + h, u),
            (d + 1, v, u),
            (0, h),
            (0, 0),
            (w, 0),
            (w, h),
            [ao[1], ao[2], ao[3], ao[0]],
        ),
        // -X: x = d, u = z, v = y. Normal (-1, 0, 0) => CCW: (z,y), (z,y+h), (z+w,y+h), (z+w,y)
        1 => (
            (d, v, u),
            (d, v + h, u),
            (d, v + h, u + w),
            (d, v, u + w),
            (0, h),
            (0, 0),
            (w, 0),
            (w, h),
            [ao[0], ao[3], ao[2], ao[1]],
        ),
        // +Y: y = d + 1, u = x, v = z. Normal (0, +1, 0) => CCW: (x,z), (x,z+h), (x+w,z+h), (x+w,z)
        2 => (
            (u, d + 1, v),
            (u, d + 1, v + h),
            (u + w, d + 1, v + h),
            (u + w, d + 1, v),
            (0, 0),
            (0, h),
            (w, h),
            (w, 0),
            [ao[0], ao[3], ao[2], ao[1]],
        ),
        // -Y: y = d, u = x, v = z. Normal (0, -1, 0) => CCW: (x,z), (x+w,z), (x+w,z+h), (x,z+h)
        3 => (
            (u, d, v),
            (u + w, d, v),
            (u + w, d, v + h),
            (u, d, v + h),
            (0, 0),
            (w, 0),
            (w, h),
            (0, h),
            [ao[0], ao[1], ao[2], ao[3]],
        ),
        // +Z: z = d + 1, u = x, v = y. Normal (0, 0, +1) => CCW: (x,y), (x+w,y), (x+w,y+h), (x,y+h)
        4 => (
            (u, v, d + 1),
            (u + w, v, d + 1),
            (u + w, v + h, d + 1),
            (u, v + h, d + 1),
            (0, h),
            (w, h),
            (w, 0),
            (0, 0),
            [ao[0], ao[1], ao[2], ao[3]],
        ),
        // -Z: z = d, u = x, v = y. Normal (0, 0, -1) => CCW: (x+w,y), (x,y), (x,y+h), (x+w,y+h)
        _ => (
            (u + w, v, d),
            (u, v, d),
            (u, v + h, d),
            (u + w, v + h, d),
            (0, h),
            (w, h),
            (w, 0),
            (0, 0),
            [ao[1], ao[0], ao[3], ao[2]],
        ),
    };

    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(PackedVoxelVertex::new(
        p0.0, p0.1, p0.2, face_dir, q_ao[0], flags, tile, uv0.0, uv0.1,
    ));
    mesh.vertices.push(PackedVoxelVertex::new(
        p1.0, p1.1, p1.2, face_dir, q_ao[1], flags, tile, uv1.0, uv1.1,
    ));
    mesh.vertices.push(PackedVoxelVertex::new(
        p2.0, p2.1, p2.2, face_dir, q_ao[2], flags, tile, uv2.0, uv2.1,
    ));
    mesh.vertices.push(PackedVoxelVertex::new(
        p3.0, p3.1, p3.2, face_dir, q_ao[3], flags, tile, uv3.0, uv3.1,
    ));

    // Flip de diagonal para eliminar anisotropía de AO en esquinas cóncavas
    if q_ao[0] + q_ao[2] > q_ao[1] + q_ao[3] {
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    } else {
        mesh.indices
            .extend_from_slice(&[base + 1, base + 2, base + 3, base + 1, base + 3, base]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_core::ChunkPos;

    #[test]
    fn single_voxel_emits_6_quads() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        chunk.set(10, 10, 10, VoxelId::STONE);
        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());
        assert_eq!(mesh.opaque.quad_count(), 6);
        assert_eq!(mesh.opaque.vertices.len(), 24);
    }

    #[test]
    fn uniform_8x8x8_brick_greedy_merges_to_6_quads() {
        let mut chunk = Chunk64::new_empty(ChunkPos::ZERO);
        chunk.fill_brick(2, 2, 2, VoxelId::STONE);
        let mut scratch = MesherScratch::new();
        let mesh = scratch.mesh_chunk(&chunk, &ChunkNeighbors::default());
        // Sin greedy meshing serían 384 quads; con Binary Greedy Meshing colapsa a solo 6 quads!
        assert_eq!(mesh.opaque.quad_count(), 6);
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
}
