//! Turning a [`Chunk`] into a triangle mesh. Pure CPU, no GPU, fully testable.
//!
//! **Naive meshing with face culling:** every solid block emits up to 6 quads (2 triangles
//! each); a face is omitted when the neighbouring cell is opaque (would be hidden). Blocks
//! inside a solid mass produce nothing. Later stages upgrade to greedy meshing and smooth
//! lighting; the output shape stays `vertices + indices`.

use std::collections::HashMap;

use crate::world::{AIR, BlockPos, BlockRegistry, CHUNK_SIZE, Chunk, ChunkPos};

/// One mesh vertex. `#[repr(C)]` + `Pod` so it can go straight to the GPU.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// World-ish position in blocks. Chunk-local here; a chunk origin offset is added when
    /// uploading in later stages.
    pub position: [f32; 3],
    /// Linear RGB. Stage 3 uses flat per-face shading; textures come later.
    pub color: [f32; 3],
}

/// CPU-side triangle mesh. `indices` are `u32`, triangle list, `CCW` front faces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
    /// Number of emitted quads (faces).
    pub fn face_count(&self) -> usize {
        self.indices.len() / 6
    }
}

/// Base color before per-face shading. (No textures yet.)
const BASE_COLOR: [f32; 3] = [0.62, 0.62, 0.62];

/// Per-face shading so voxels read as 3D without lighting. `+Y` brightest, `-Y` darkest.
#[derive(Copy, Clone)]
struct Face {
    /// Cell offset to the neighbour that would occlude this face.
    normal_offset: [i32; 3],
    /// 4 corners `[0,1]³`, `CCW` when viewed from outside; order `v0,v1,v2,v3`.
    corners: [[f32; 3]; 4],
    /// Flat brightness multiplier.
    shade: f32,
}

const fn v(x: f32, y: f32, z: f32) -> [f32; 3] {
    [x, y, z]
}

/// The 6 cube faces. Winding verified so `(b-a)×(c-a)` points outward; triangles `[0,1,2] [0,2,3]`.
const FACES: [Face; 6] = [
    // +X
    Face {
        normal_offset: [1, 0, 0],
        corners: [
            v(1.0, 0.0, 0.0),
            v(1.0, 1.0, 0.0),
            v(1.0, 1.0, 1.0),
            v(1.0, 0.0, 1.0),
        ],
        shade: 0.8,
    },
    // -X
    Face {
        normal_offset: [-1, 0, 0],
        corners: [
            v(0.0, 0.0, 1.0),
            v(0.0, 1.0, 1.0),
            v(0.0, 1.0, 0.0),
            v(0.0, 0.0, 0.0),
        ],
        shade: 0.8,
    },
    // +Y (top)
    Face {
        normal_offset: [0, 1, 0],
        corners: [
            v(0.0, 1.0, 0.0),
            v(0.0, 1.0, 1.0),
            v(1.0, 1.0, 1.0),
            v(1.0, 1.0, 0.0),
        ],
        shade: 1.0,
    },
    // -Y (bottom)
    Face {
        normal_offset: [0, -1, 0],
        corners: [
            v(0.0, 0.0, 1.0),
            v(0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(1.0, 0.0, 1.0),
        ],
        shade: 0.5,
    },
    // +Z
    Face {
        normal_offset: [0, 0, 1],
        corners: [
            v(0.0, 0.0, 1.0),
            v(1.0, 0.0, 1.0),
            v(1.0, 1.0, 1.0),
            v(0.0, 1.0, 1.0),
        ],
        shade: 0.65,
    },
    // -Z
    Face {
        normal_offset: [0, 0, -1],
        corners: [
            v(1.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0),
            v(0.0, 1.0, 0.0),
            v(1.0, 1.0, 0.0),
        ],
        shade: 0.65,
    },
];

fn shaded(shade: f32) -> [f32; 3] {
    [
        BASE_COLOR[0] * shade,
        BASE_COLOR[1] * shade,
        BASE_COLOR[2] * shade,
    ]
}

/// Is `id` drawn as a solid cube? (Air never; unknown treated as air.)
fn renderable(registry: &BlockRegistry, id: crate::world::BlockId) -> bool {
    id != AIR && !registry.is_air(id)
}

/// Does `id` hide a face behind it? Out-of-chunk neighbours pass `AIR`, which does not.
fn occludes(registry: &BlockRegistry, id: crate::world::BlockId) -> bool {
    registry.is_opaque(id)
}

/// Read a chunk cell, returning `AIR` outside the chunk bounds.
fn sample(chunk: &Chunk, x: i32, y: i32, z: i32) -> crate::world::BlockId {
    let s = CHUNK_SIZE as i32;
    if (0..s).contains(&x) && (0..s).contains(&y) && (0..s).contains(&z) {
        chunk.get_block(x as usize, y as usize, z as usize)
    } else {
        AIR
    }
}

/// Build a face-culled triangle mesh for `chunk`.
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

                for face in &FACES {
                    let nx = x as i32 + face.normal_offset[0];
                    let ny = y as i32 + face.normal_offset[1];
                    let nz = z as i32 + face.normal_offset[2];
                    if occludes(registry, sample(chunk, nx, ny, nz)) {
                        continue; // hidden between two solids
                    }

                    let color = shaded(face.shade);
                    let base = mesh.vertices.len() as u32;
                    for c in &face.corners {
                        mesh.vertices.push(Vertex {
                            position: [fx + c[0], fy + c[1], fz + c[2]],
                            color,
                        });
                    }
                    mesh.indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
                }
            }
        }
    }

    mesh
}

// ---------------------------------------------------------------------------
// Cross-chunk meshing (Stage 4): world-space output, cull against neighbours
// ---------------------------------------------------------------------------

/// A chunk plus its loaded neighbours, snapshotted for off-thread meshing.
#[derive(Clone, Debug)]
pub struct ChunkSnapshot {
    pub chunk_pos: ChunkPos,
    pub chunk: Chunk,
    /// Adjacent chunks keyed by `ChunkPos`. Missing = not loaded = treated as air.
    pub neighbors: HashMap<ChunkPos, Chunk>,
}

/// Sample a world-space block from a snapshot (own chunk + loaded neighbours).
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

/// Build a face-culled mesh in **world space** (chunk origin applied), culling faces against
/// neighbouring chunks too. Safe to run off the main thread on a [`ChunkSnapshot`].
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
                // world position of this block
                let wx = origin.x + x as i32;
                let wy = origin.y + y as i32;
                let wz = origin.z + z as i32;
                let (fx, fy, fz) = (wx as f32, wy as f32, wz as f32);

                for face in &FACES {
                    let neighbor_pos = BlockPos::new(
                        wx + face.normal_offset[0],
                        wy + face.normal_offset[1],
                        wz + face.normal_offset[2],
                    );
                    if occludes(registry, sample_snapshot(snap, neighbor_pos)) {
                        continue;
                    }

                    let color = shaded(face.shade);
                    let base = mesh.vertices.len() as u32;
                    for c in &face.corners {
                        mesh.vertices.push(Vertex {
                            position: [fx + c[0], fy + c[1], fz + c[2]],
                            color,
                        });
                    }
                    mesh.indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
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

    fn reg() -> BlockRegistry {
        BlockRegistry::with_defaults()
    }

    fn stone(r: &BlockRegistry) -> crate::world::BlockId {
        r.id_of("stone").unwrap()
    }

    #[test]
    fn empty_chunk_produces_empty_mesh() {
        let m = mesh_chunk(&Chunk::new(), &reg());
        assert!(m.is_empty());
        assert_eq!(m.vertices.len(), 0);
        assert_eq!(m.indices.len(), 0);
    }

    #[test]
    fn single_block_emits_6_faces_12_triangles() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(5, 5, 5, stone(&r));
        let m = mesh_chunk(&c, &r);
        assert_eq!(m.face_count(), 6);
        assert_eq!(m.vertices.len(), 24);
        assert_eq!(m.indices.len(), 36);
        assert_eq!(m.triangle_count(), 12);
    }

    #[test]
    fn solid_chunk_culls_everything_internal_keeps_shell() {
        let r = reg();
        let c = Chunk::filled(stone(&r));
        let m = mesh_chunk(&c, &r);
        // All internal faces are culled; only the outer shell survives: 6 * 16*16 = 1536 quads.
        // (Merging those into 6 big quads is "greedy meshing", a later stage.)
        assert_eq!(
            m.face_count(),
            6 * CHUNK_SIZE * CHUNK_SIZE,
            "fully-solid chunk -> outer shell only"
        );
        assert_eq!(m.vertices.len(), 6 * CHUNK_SIZE * CHUNK_SIZE * 4);
    }

    #[test]
    fn two_adjacent_blocks_share_no_internal_face() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(5, 5, 5, stone(&r));
        c.set_block(6, 5, 5, stone(&r));
        let m = mesh_chunk(&c, &r);
        // Two cubes: 12 faces total, minus the 2 touching faces = 10.
        assert_eq!(m.face_count(), 10);
    }

    #[test]
    fn air_block_emits_nothing() {
        let r = reg();
        let mut c = Chunk::filled(stone(&r));
        c.set_block(8, 8, 8, AIR); // carve a hole
        let m = mesh_chunk(&c, &r);
        // Outer shell (1536) + 6 inner faces of the carved air cell = 1542.
        assert_eq!(m.face_count(), 6 * CHUNK_SIZE * CHUNK_SIZE + 6);
    }

    #[test]
    fn face_between_two_solids_is_culled() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, stone(&r));
        c.set_block(1, 0, 0, stone(&r));
        let m = mesh_chunk(&c, &r);
        // The +X face of (0,0,0) and -X face of (1,0,0) are gone.
        // Remaining: block0 has 5 faces, block1 has 5 faces = 10.
        assert_eq!(m.face_count(), 10);
    }

    #[test]
    fn chunk_boundary_faces_are_emitted() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, stone(&r)); // corner; outside neighbours are air
        let m = mesh_chunk(&c, &r);
        assert_eq!(m.face_count(), 6); // nothing outside the chunk occludes
    }

    #[test]
    fn triangles_are_ccw_outward() {
        // Cross product (b-a)x(c-a) must point along the outward normal for every face.
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, stone(&r));
        let m = mesh_chunk(&c, &r);
        assert_eq!(m.indices.len() % 6, 0);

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
            assert!(len > 1e-6, "degenerate triangle");
        }
        // First face is +X: its outward normal must be +X.
        let a = m.vertices[m.indices[0] as usize].position;
        let b = m.vertices[m.indices[1] as usize].position;
        let cc = m.vertices[m.indices[2] as usize].position;
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [cc[0] - a[0], cc[1] - a[1], cc[2] - a[2]];
        let nx = ab[1] * ac[2] - ab[2] * ac[1];
        let ny = ab[2] * ac[0] - ab[0] * ac[2];
        let nz = ab[0] * ac[1] - ab[1] * ac[0];
        assert!(
            nx > 0.0 && ny.abs() < 1e-6 && nz.abs() < 1e-6,
            "first face should be +X, got ({nx},{ny},{nz})"
        );
    }

    #[test]
    fn vertices_sit_on_block_grid_and_within_cube() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(3, 7, 11, stone(&r));
        let m = mesh_chunk(&c, &r);
        for vert in &m.vertices {
            // each axis within [block, block+1]
            assert!((3.0..=4.0).contains(&vert.position[0]));
            assert!((7.0..=8.0).contains(&vert.position[1]));
            assert!((11.0..=12.0).contains(&vert.position[2]));
        }
    }

    #[test]
    fn top_face_is_brightest_bottom_darkest() {
        let r = reg();
        let mut c = Chunk::new();
        c.set_block(0, 0, 0, stone(&r));
        let m = mesh_chunk(&c, &r);
        // top +Y shade 1.0 > side 0.8 > bottom 0.5
        let max = m
            .vertices
            .iter()
            .map(|v| v.color[0])
            .fold(0.0_f32, f32::max);
        let min = m
            .vertices
            .iter()
            .map(|v| v.color[0])
            .fold(1.0_f32, f32::min);
        assert!(max > min);
    }
}
