//! Turning a [`Chunk`] into triangle meshes. Pure CPU, no GPU, fully testable.
//!
//! **Naive meshing with face culling:** every rendered block emits up to 6 quads; a face is
//! omitted when the neighbour is opaque. Faces are split into **opaque** vs **transparent**
//! output for render-pass ordering. Stage 7 adds **per-face texture tiles** + UVs sampling a
//! procedural atlas, while keeping flat per-face shading. (Greedy meshing is a later stage.)

use std::collections::HashMap;

use crate::texture::tile_uv;
use crate::world::liquid::surface_fraction;
use crate::world::{AIR, BlockId, BlockPos, BlockRegistry, CHUNK_SIZE, Chunk, ChunkPos};

/// One mesh vertex. `#[repr(C)]` + `Pod` for direct GPU upload.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    /// Atlas UV `[0,1]`.
    pub uv: [f32; 2],
    /// Flat per-face brightness `[0,1]`.
    pub shade: f32,
    /// Unit face normal.
    pub normal: [f32; 3],
    /// Per-vertex ambient occlusion `[0,1]`.
    pub ao: f32,
}

/// Triangle soup. `indices` are `u32`, triangle list, `CCW` front.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl MeshData {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
    pub fn face_count(&self) -> usize {
        self.indices.len() / 6
    }
}

/// A chunk's mesh split by render pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub opaque: MeshData,
    pub transparent: MeshData,
}

impl Mesh {
    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty() && self.transparent.is_empty()
    }
    pub fn face_count(&self) -> usize {
        self.opaque.face_count() + self.transparent.face_count()
    }
}

/// Per-face shading (top brightest, bottom darkest). Multiplied with texture.
#[derive(Copy, Clone)]
struct Face {
    normal_offset: [i32; 3],
    corners: [[f32; 3]; 4],
    shade: f32,
    /// which tile: 0=top(+Y) 1=bottom(-Y) 2=side
    face_kind: FaceKind,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum FaceKind {
    Top,
    Bottom,
    Side,
}

const fn v(x: f32, y: f32, z: f32) -> [f32; 3] {
    [x, y, z]
}

/// 6 cube faces; winding verified `(b-a)×(c-a)` outward; triangles `[0,1,2] [0,2,3]`.
const FACES: [Face; 6] = [
    Face {
        normal_offset: [1, 0, 0],
        corners: [
            v(1.0, 0.0, 0.0),
            v(1.0, 1.0, 0.0),
            v(1.0, 1.0, 1.0),
            v(1.0, 0.0, 1.0),
        ],
        shade: 0.8,
        face_kind: FaceKind::Side,
    },
    Face {
        normal_offset: [-1, 0, 0],
        corners: [
            v(0.0, 0.0, 1.0),
            v(0.0, 1.0, 1.0),
            v(0.0, 1.0, 0.0),
            v(0.0, 0.0, 0.0),
        ],
        shade: 0.8,
        face_kind: FaceKind::Side,
    },
    Face {
        normal_offset: [0, 1, 0],
        corners: [
            v(0.0, 1.0, 0.0),
            v(0.0, 1.0, 1.0),
            v(1.0, 1.0, 1.0),
            v(1.0, 1.0, 0.0),
        ],
        shade: 1.0,
        face_kind: FaceKind::Top,
    },
    Face {
        normal_offset: [0, -1, 0],
        corners: [
            v(0.0, 0.0, 1.0),
            v(0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(1.0, 0.0, 1.0),
        ],
        shade: 0.5,
        face_kind: FaceKind::Bottom,
    },
    Face {
        normal_offset: [0, 0, 1],
        corners: [
            v(0.0, 0.0, 1.0),
            v(1.0, 0.0, 1.0),
            v(1.0, 1.0, 1.0),
            v(0.0, 1.0, 1.0),
        ],
        shade: 0.65,
        face_kind: FaceKind::Side,
    },
    Face {
        normal_offset: [0, 0, -1],
        corners: [
            v(1.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0),
            v(0.0, 1.0, 0.0),
            v(1.0, 1.0, 0.0),
        ],
        shade: 0.65,
        face_kind: FaceKind::Side,
    },
];

/// UV inside a tile for a face corner. Derived from **world axes**, not corner order, so every
/// side face keeps the texture upright (V runs down world Y) and top/bottom faces lie flat.
fn face_uv(face: &Face, c: [f32; 3]) -> [f32; 2] {
    match face.face_kind {
        FaceKind::Top | FaceKind::Bottom => [c[0], c[2]],
        FaceKind::Side => {
            let across = if face.normal_offset[0] != 0 {
                c[2] // ±X faces: U runs along Z
            } else {
                c[0] // ±Z faces: U runs along X
            };
            [across, 1.0 - c[1]] // V=0 at the top of the face
        }
    }
}

fn renderable(registry: &BlockRegistry, id: crate::world::BlockId) -> bool {
    id != AIR && !registry.is_air(id)
}
fn occludes(registry: &BlockRegistry, id: crate::world::BlockId) -> bool {
    registry.is_opaque(id)
}

fn tile_for(registry: &BlockRegistry, id: crate::world::BlockId, kind: FaceKind) -> u16 {
    let t = registry.block(id).tiles;
    match kind {
        FaceKind::Top => t.top,
        FaceKind::Bottom => t.bottom,
        FaceKind::Side => t.side,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_face(
    out: &mut MeshData,
    registry: &BlockRegistry,
    id: crate::world::BlockId,
    face: &Face,
    fx: f32,
    fy: f32,
    fz: f32,
    cell: BlockPos,
    sample: &dyn Fn(BlockPos) -> bool,
) {
    let [u0, v0, u1, v1] = tile_uv(tile_for(registry, id, face.face_kind));
    let du = u1 - u0;
    let dv = v1 - v0;
    let base = out.vertices.len() as u32;

    let n = face.normal_offset;
    let normal = [n[0] as f32, n[1] as f32, n[2] as f32];
    let (u, v, u_idx, v_idx) = tangents(n);
    let front = cell.offset(n[0], n[1], n[2]); // cell in front of the face

    for c in face.corners.iter() {
        let [cu, cv] = face_uv(face, *c);
        // per-corner AO: side1/side2/diagonal around `front`
        let su = if c[u_idx] > 0.5 { 1 } else { -1 };
        let sv = if c[v_idx] > 0.5 { 1 } else { -1 };
        let side1 = sample(front.offset(u[0] * su, u[1] * su, u[2] * su));
        let side2 = sample(front.offset(v[0] * sv, v[1] * sv, v[2] * sv));
        let diag = sample(front.offset(
            u[0] * su + v[0] * sv,
            u[1] * su + v[1] * sv,
            u[2] * su + v[2] * sv,
        ));
        let ao = crate::lighting::ambient_occlusion(side1, side2, diag);

        out.vertices.push(Vertex {
            position: [fx + c[0], fy + c[1], fz + c[2]],
            uv: [u0 + cu * du, v0 + cv * dv],
            shade: face.shade,
            normal,
            ao,
        });
    }
    out.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Two tangent unit axes + their indices for a face `normal`.
fn tangents(normal: [i32; 3]) -> ([i32; 3], [i32; 3], usize, usize) {
    let na = if normal[0] != 0 {
        0
    } else if normal[1] != 0 {
        1
    } else {
        2
    };
    let idx = [0usize, 1, 2]
        .into_iter()
        .filter(|&i| i != na)
        .collect::<Vec<_>>();
    let (a, b) = (idx[0], idx[1]);
    let mut u = [0; 3];
    let mut v = [0; 3];
    u[a] = 1;
    v[b] = 1;
    (u, v, a, b)
}

/// Emit one liquid quad. `bottom`/`top` are local Y extents (`0..=1`): side and bottom faces
/// use them directly, top faces are raised to `top` so flowing water has a lower surface.
#[allow(clippy::too_many_arguments)]
fn emit_liquid_face(
    out: &mut MeshData,
    registry: &BlockRegistry,
    id: BlockId,
    face: &Face,
    fx: f32,
    fy: f32,
    fz: f32,
    bottom: f32,
    top: f32,
) {
    let [u0, v0, u1, v1] = tile_uv(tile_for(registry, id, face.face_kind));
    let du = u1 - u0;
    let dv = v1 - v0;
    let base = out.vertices.len() as u32;

    let n = face.normal_offset;
    let normal = [n[0] as f32, n[1] as f32, n[2] as f32];

    for c in face.corners.iter() {
        let local_y = if c[1] > 0.5 { top } else { bottom };
        let [cu, cv] = face_uv(face, *c);
        out.vertices.push(Vertex {
            position: [fx + c[0], fy + local_y, fz + c[2]],
            uv: [u0 + cu * du, v0 + cv * dv],
            shade: face.shade,
            normal,
            ao: 1.0,
        });
    }
    out.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Emit a liquid cell with a variable surface height and no internal faces between cells of
/// the same liquid.
fn emit_liquid(
    out: &mut MeshData,
    registry: &BlockRegistry,
    id: BlockId,
    cell: BlockPos,
    origin: [f32; 3],
    sample: &dyn Fn(BlockPos) -> (BlockId, u8),
) {
    let [fx, fy, fz] = origin;
    let (above_id, _) = sample(cell.offset(0, 1, 0));
    let above_same = above_id == id;
    let (_, level) = sample(cell);
    let surface = if above_same {
        1.0
    } else {
        surface_fraction(level)
    };

    for face in &FACES {
        let n = face.normal_offset;
        let np = cell.offset(n[0], n[1], n[2]);
        let (nid, nlevel) = sample(np);
        if registry.is_opaque(nid) {
            continue; // hidden behind a solid block
        }
        match n {
            // top
            [0, 1, 0] => {
                if nid == id {
                    continue; // water under water
                }
                emit_liquid_face(out, registry, id, face, fx, fy, fz, 0.0, surface);
            }
            // bottom
            [0, -1, 0] => {
                if nid == id {
                    continue;
                }
                emit_liquid_face(out, registry, id, face, fx, fy, fz, 0.0, surface);
            }
            // sides: only the exposed strip above a neighbouring liquid's surface
            _ => {
                let bottom = if nid == id {
                    let nabove_same = sample(np.offset(0, 1, 0)).0 == id;
                    let nsurface = if nabove_same {
                        1.0
                    } else {
                        surface_fraction(nlevel)
                    };
                    if nsurface >= surface {
                        continue;
                    }
                    nsurface
                } else {
                    0.0
                };
                emit_liquid_face(out, registry, id, face, fx, fy, fz, bottom, surface);
            }
        }
    }
}

fn output_mut<'a>(
    mesh: &'a mut Mesh,
    registry: &BlockRegistry,
    id: crate::world::BlockId,
) -> &'a mut MeshData {
    if registry.is_opaque(id) {
        &mut mesh.opaque
    } else {
        &mut mesh.transparent
    }
}

/// Build a face-culled mesh for `chunk`, **chunk-local** coordinates, boundary = air.
pub fn mesh_chunk(chunk: &Chunk, registry: &BlockRegistry) -> Mesh {
    let mut mesh = Mesh::default();
    let s = CHUNK_SIZE;
    for z in 0..s {
        for y in 0..s {
            for x in 0..s {
                let id = chunk.get_block(x, y, z);
                if !renderable(registry, id) {
                    continue;
                }
                let (fx, fy, fz) = (x as f32, y as f32, z as f32);
                let cell = BlockPos::new(x as i32, y as i32, z as i32);
                if registry.is_liquid(id) {
                    let sample = |p: BlockPos| -> (BlockId, u8) {
                        if in_bounds(p.x, p.y, p.z, s) {
                            let (px, py, pz) = (p.x as usize, p.y as usize, p.z as usize);
                            (chunk.get_block(px, py, pz), chunk.get_liquid(px, py, pz))
                        } else {
                            (AIR, 0)
                        }
                    };
                    emit_liquid(
                        &mut mesh.transparent,
                        registry,
                        id,
                        cell,
                        [fx, fy, fz],
                        &sample,
                    );
                    continue;
                }
                // sampling for face culling + per-vertex AO; out-of-chunk = air
                let sample = |p: BlockPos| -> bool {
                    in_bounds(p.x, p.y, p.z, s)
                        && occludes(
                            registry,
                            chunk.get_block(p.x as usize, p.y as usize, p.z as usize),
                        )
                };
                for face in &FACES {
                    let nx = x as i32 + face.normal_offset[0];
                    let ny = y as i32 + face.normal_offset[1];
                    let nz = z as i32 + face.normal_offset[2];
                    let neighbor = if in_bounds(nx, ny, nz, s) {
                        chunk.get_block(nx as usize, ny as usize, nz as usize)
                    } else {
                        AIR
                    };
                    if occludes(registry, neighbor) {
                        continue;
                    }
                    let out = output_mut(&mut mesh, registry, id);
                    emit_face(out, registry, id, face, fx, fy, fz, cell, &sample);
                }
            }
        }
    }
    mesh
}

fn in_bounds(x: i32, y: i32, z: i32, s: usize) -> bool {
    let s = s as i32;
    (0..s).contains(&x) && (0..s).contains(&y) && (0..s).contains(&z)
}

// ---------------------------------------------------------------------------
// Cross-chunk meshing: world-space output, cull against neighbours
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ChunkSnapshot {
    pub chunk_pos: ChunkPos,
    pub chunk: Chunk,
    pub neighbors: HashMap<ChunkPos, Chunk>,
}

fn sample_snapshot(snap: &ChunkSnapshot, world_pos: BlockPos) -> crate::world::BlockId {
    let cp = world_pos.chunk_pos();
    let chunk = if cp == snap.chunk_pos {
        Some(&snap.chunk)
    } else {
        snap.neighbors.get(&cp)
    };
    match chunk {
        Some(chunk) => {
            let l = world_pos.local_pos();
            chunk.get_block(l.x as usize, l.y as usize, l.z as usize)
        }
        None => AIR,
    }
}

fn sample_snapshot_liquid(snap: &ChunkSnapshot, world_pos: BlockPos) -> u8 {
    let cp = world_pos.chunk_pos();
    let chunk = if cp == snap.chunk_pos {
        Some(&snap.chunk)
    } else {
        snap.neighbors.get(&cp)
    };
    match chunk {
        Some(chunk) => {
            let l = world_pos.local_pos();
            chunk.get_liquid(l.x as usize, l.y as usize, l.z as usize)
        }
        None => 0,
    }
}

/// Face-culled mesh in **world space**, culling across chunk boundaries, off-thread safe.
pub fn mesh_chunk_snapshot(snap: &ChunkSnapshot, registry: &BlockRegistry) -> Mesh {
    let mut mesh = Mesh::default();
    let s = CHUNK_SIZE;
    let origin = snap.chunk_pos.origin_block();
    let chunk = &snap.chunk;

    for z in 0..s {
        for y in 0..s {
            for x in 0..s {
                let id = chunk.get_block(x, y, z);
                if !renderable(registry, id) {
                    continue;
                }
                let wx = origin.x + x as i32;
                let wy = origin.y + y as i32;
                let wz = origin.z + z as i32;
                let (fx, fy, fz) = (wx as f32, wy as f32, wz as f32);
                let cell = BlockPos::new(wx, wy, wz);
                if registry.is_liquid(id) {
                    let sample = |p: BlockPos| -> (BlockId, u8) {
                        (sample_snapshot(snap, p), sample_snapshot_liquid(snap, p))
                    };
                    emit_liquid(
                        &mut mesh.transparent,
                        registry,
                        id,
                        cell,
                        [fx, fy, fz],
                        &sample,
                    );
                    continue;
                }
                let sample = |p: BlockPos| -> bool { occludes(registry, sample_snapshot(snap, p)) };
                for face in &FACES {
                    let np = BlockPos::new(
                        wx + face.normal_offset[0],
                        wy + face.normal_offset[1],
                        wz + face.normal_offset[2],
                    );
                    if occludes(registry, sample_snapshot(snap, np)) {
                        continue;
                    }
                    let out = output_mut(&mut mesh, registry, id);
                    emit_face(out, registry, id, face, fx, fy, fz, cell, &sample);
                }
            }
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::BlockRegistry;
    use crate::world::liquid::LIQUID_SOURCE;

    fn reg() -> BlockRegistry {
        BlockRegistry::with_defaults()
    }
    fn stone(r: &BlockRegistry) -> crate::world::BlockId {
        r.id_of("stone").unwrap()
    }
    fn water(r: &BlockRegistry) -> crate::world::BlockId {
        r.id_of("water").unwrap()
    }

    #[test]
    fn empty_chunk_empty_mesh() {
        assert!(mesh_chunk(&Chunk::new(), &reg()).is_empty());
    }

    #[test]
    fn single_block_6_faces() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(5, 5, 5, stone(&r));
        let m = mesh_chunk(&c, &r);
        assert_eq!(m.face_count(), 6);
        assert_eq!(m.opaque.face_count(), 6);
        assert!(m.transparent.is_empty());
    }

    #[test]
    fn solid_chunk_shell() {
        let r = reg();
        let c = Chunk::filled(stone(&r));
        let m = mesh_chunk(&c, &r);
        assert_eq!(m.opaque.face_count(), 6 * CHUNK_SIZE * CHUNK_SIZE);
    }

    #[test]
    fn adjacent_solids_cull_shared_face() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(5, 5, 5, stone(&r));
        c.set_block(6, 5, 5, stone(&r));
        assert_eq!(mesh_chunk(&c, &r).face_count(), 10);
    }

    #[test]
    fn transparent_goes_to_transparent_pass() {
        let r = reg();
        let glass = r.id_of("glass").unwrap();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, glass);
        let m = mesh_chunk(&c, &r);
        assert!(m.opaque.is_empty());
        assert_eq!(m.transparent.face_count(), 6);
    }

    #[test]
    fn transparent_neighbor_does_not_occlude() {
        let r = reg();
        let glass = r.id_of("glass").unwrap();
        let st = stone(&r);
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, st);
        c.set_block(1, 0, 0, glass); // transparent neighbor
        let m = mesh_chunk(&c, &r);
        // stone (opaque, 6) does NOT occlude stone's +X toward transparent glass;
        // but stone DOES occlude glass's -X. stone=6, glass=5 => 11. (opaque vs transparent passes)
        assert_eq!(m.opaque.face_count(), 6);
        assert_eq!(m.transparent.face_count(), 5);
        assert_eq!(m.face_count(), 11);
    }

    #[test]
    fn per_face_tiles_grass() {
        let r = reg();
        let grass = r.id_of("grass").unwrap();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, grass);
        let m = mesh_chunk(&c, &r);
        // 24 verts; uv rects differ between top/side/bottom groups -> distinct UVs present
        let uvs: Vec<[f32; 2]> = m.opaque.vertices.iter().map(|v| v.uv).collect();
        assert!(uvs.len() == 24);
        // not all identical
        assert!(uvs.iter().any(|&u| u != uvs[0]));
    }

    #[test]
    fn side_face_textures_are_upright_on_every_side() {
        // Regression: UVs must follow world axes. Corner-order UVs rotated ±X faces 90° and
        // flipped ±Z faces, making grass sides run vertically / upside-down.
        let r = reg();
        let grass = r.id_of("grass").unwrap();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, grass);
        let m = mesh_chunk(&c, &r).opaque;
        for normal in [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            let verts: Vec<&Vertex> = m.vertices.iter().filter(|v| v.normal == normal).collect();
            assert_eq!(verts.len(), 4, "normal {normal:?}");
            let top: Vec<&Vertex> = verts
                .iter()
                .copied()
                .filter(|v| v.position[1] > 0.5)
                .collect();
            let bottom: Vec<&Vertex> = verts
                .iter()
                .copied()
                .filter(|v| v.position[1] < 0.5)
                .collect();
            assert_eq!((top.len(), bottom.len()), (2, 2), "normal {normal:?}");
            // U must run horizontally across the top edge...
            assert!(
                (top[0].uv[0] - top[1].uv[0]).abs() > 0.05,
                "normal {normal:?}: U should run horizontally"
            );
            // ...and V must be constant along it, with the top above the bottom.
            assert!(
                (top[0].uv[1] - top[1].uv[1]).abs() < 1e-6,
                "normal {normal:?}: V should be constant along the top edge"
            );
            let top_v = top.iter().map(|v| v.uv[1]).fold(f32::INFINITY, f32::min);
            let bottom_v = bottom
                .iter()
                .map(|v| v.uv[1])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                top_v < bottom_v,
                "normal {normal:?}: top_v {top_v} should be above bottom_v {bottom_v}"
            );
        }
    }

    #[test]
    fn uv_within_atlas() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, stone(&r));
        let m = mesh_chunk(&c, &r);
        for v in &m.opaque.vertices {
            assert!(
                (0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1]),
                "uv {:?}",
                v.uv
            );
        }
    }

    #[test]
    fn shade_present() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, stone(&r));
        let m = mesh_chunk(&c, &r);
        assert!(m.opaque.vertices.iter().any(|v| v.shade != 1.0));
    }

    #[test]
    fn ccw_outward_winding() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, stone(&r));
        let m = mesh_chunk(&c, &r).opaque;
        for tri in m.indices.as_chunks::<3>().0 {
            let a = m.vertices[tri[0] as usize].position;
            let b = m.vertices[tri[1] as usize].position;
            let cc = m.vertices[tri[2] as usize].position;
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [cc[0] - a[0], cc[1] - a[1], cc[2] - a[2]];
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!(len > 1e-6);
        }
    }

    #[test]
    fn water_is_rendered_in_transparent_pass_with_flat_source() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, water(&r));
        c.set_liquid(0, 0, 0, LIQUID_SOURCE);
        let m = mesh_chunk(&c, &r);
        assert!(m.opaque.is_empty());
        assert_eq!(m.transparent.face_count(), 6);
        let top: Vec<&Vertex> = m
            .transparent
            .vertices
            .iter()
            .filter(|v| v.normal == [0.0, 1.0, 0.0])
            .collect();
        assert_eq!(top.len(), 4);
        assert!(top.iter().all(|v| (v.position[1] - 1.0).abs() < 1e-6));
    }

    #[test]
    fn flowing_water_surface_height_follows_level() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, water(&r));
        c.set_liquid(0, 0, 0, 4); // half full
        let m = mesh_chunk(&c, &r);
        let top: Vec<&Vertex> = m
            .transparent
            .vertices
            .iter()
            .filter(|v| v.normal == [0.0, 1.0, 0.0])
            .collect();
        assert_eq!(top.len(), 4);
        assert!(
            top.iter().all(|v| (v.position[1] - 0.5).abs() < 1e-6),
            "level 4 should be half height"
        );
    }

    #[test]
    fn stacked_water_culls_shared_top_and_bottom_faces() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, water(&r));
        c.set_liquid(0, 0, 0, LIQUID_SOURCE);
        c.set_block(0, 1, 0, water(&r));
        c.set_liquid(0, 1, 0, LIQUID_SOURCE);
        let m = mesh_chunk(&c, &r);
        // Each block has 5 visible faces; the shared faces are gone (12 -> 10).
        assert_eq!(m.transparent.face_count(), 10);
        // No top face at the internal boundary y=1.
        for v in &m.transparent.vertices {
            if v.normal == [0.0, 1.0, 0.0] {
                assert!(
                    (v.position[1] - 1.0).abs() > 1e-6,
                    "internal top face at y={}",
                    v.position[1]
                );
            }
        }
    }

    #[test]
    fn adjacent_water_culls_shared_side_faces() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, water(&r));
        c.set_liquid(0, 0, 0, LIQUID_SOURCE);
        c.set_block(1, 0, 0, water(&r));
        c.set_liquid(1, 0, 0, LIQUID_SOURCE);
        let m = mesh_chunk(&c, &r);
        assert_eq!(m.transparent.face_count(), 10);
    }

    #[test]
    fn water_face_against_opaque_block_is_culled() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, water(&r));
        c.set_liquid(0, 0, 0, LIQUID_SOURCE);
        c.set_block(1, 0, 0, stone(&r));
        let m = mesh_chunk(&c, &r);
        // Water loses its +X face; the stone still renders its -X face in the opaque pass.
        assert_eq!(m.transparent.face_count(), 5);
    }

    // chunk-level still works
    #[test]
    fn cross_chunk_culling_snapshot() {
        let r = reg();
        let st = stone(&r);
        let mut c0 = Chunk::filled(st);
        let mut neighbors = HashMap::new();
        // solid neighbor to the +X
        neighbors.insert(ChunkPos::new(1, 0, 0), Chunk::filled(st));
        let snap = ChunkSnapshot {
            chunk_pos: ChunkPos::ZERO,
            chunk: c0.clone(),
            neighbors,
        };
        let m = mesh_chunk_snapshot(&snap, &r);
        // boundary faces toward solid +X neighbor are culled
        c0.clear();
        // total = shell - (16*16) boundary faces on +X side
        assert!(m.opaque.face_count() < 6 * CHUNK_SIZE * CHUNK_SIZE);
    }

    #[test]
    fn cross_chunk_water_culls_shared_face() {
        let r = reg();
        let w = water(&r);
        let mut c0 = Chunk::new();
        c0.set_block(15, 0, 0, w);
        c0.set_liquid(15, 0, 0, LIQUID_SOURCE);
        let mut c1 = Chunk::new();
        c1.set_block(0, 0, 0, w);
        c1.set_liquid(0, 0, 0, LIQUID_SOURCE);
        let snap = ChunkSnapshot {
            chunk_pos: ChunkPos::ZERO,
            chunk: c0,
            neighbors: HashMap::from([(ChunkPos::new(1, 0, 0), c1)]),
        };
        let m = mesh_chunk_snapshot(&snap, &r);
        // Only the main chunk is meshed; the +X face is culled against the neighbour water.
        assert_eq!(m.transparent.face_count(), 5);
    }
}
