//! [`ChunkManager`]: streaming + async meshing.
//!
//! Keeps a ring of chunks loaded around a viewer, generates terrain on the main thread, and
//! meshes **off the main thread** on a worker via channels. Unloads chunks that fall out of
//! range. `set_block` marks affected chunks (and neighbours) dirty for remeshing.
//!
//! The main thread calls [`update`](ChunkManager::update) once per frame, then reads
//! [`meshes`](ChunkManager::meshes) (or drains changed results) to upload to the GPU.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;

use crate::mesh::{ChunkSnapshot, Mesh, mesh_chunk_snapshot};
use crate::world::fluid::Fluids;
use crate::world::liquid::{LIQUID_SOURCE, NO_LIQUID};
use crate::world::{BlockId, BlockPos, BlockRegistry, Chunk, ChunkPos};
use crate::worldgen::generate_chunk;

/// Vertical chunks in the (finite) world: `y in 0..WORLD_HEIGHT_CHUNKS`. Horizontal is infinite.
pub const WORLD_HEIGHT_CHUNKS: i32 = 4;

const NEIGHBOR_OFFSETS: [(i32, i32, i32); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

struct MeshJob {
    snapshot: ChunkSnapshot,
}

struct MeshResult {
    chunk_pos: ChunkPos,
    mesh: Mesh,
}

pub struct ChunkManager {
    world: crate::world::World,
    registry: Arc<BlockRegistry>,
    seed: u64,
    radius: i32,
    loaded: HashSet<ChunkPos>,
    /// chunks edited via `set_block`; not unloaded + saved by `save_modified`.
    modified: HashSet<ChunkPos>,
    meshes: HashMap<ChunkPos, Mesh>,
    pending_mesh: HashSet<ChunkPos>,
    job_tx: Option<Sender<MeshJob>>,
    done_rx: Receiver<MeshResult>,
    worker: Option<JoinHandle<()>>,
    last_viewer_chunk: Option<ChunkPos>,
    /// Chunks changed in `meshes` since the last `drain_changed`.
    changed: HashSet<ChunkPos>,
    /// Set when `meshes` lost entries since last `drain_changed`.
    removed_any: bool,
    /// Liquid flow state (queue + timer).
    fluids: Fluids,
}

impl ChunkManager {
    pub fn new(registry: BlockRegistry, seed: u64, radius: i32) -> Self {
        let registry = Arc::new(registry);
        let (job_tx, job_rx) = mpsc::channel::<MeshJob>();
        let (done_tx, done_rx) = mpsc::channel::<MeshResult>();

        let worker_registry = Arc::clone(&registry);
        let worker = std::thread::Builder::new()
            .name("rustcraft-mesher".to_string())
            .spawn(move || worker_loop(job_rx, done_tx, worker_registry))
            .expect("spawn meshing thread");

        Self {
            world: crate::world::World::new(),
            registry,
            seed,
            radius: radius.max(0),
            loaded: HashSet::new(),
            modified: HashSet::new(),
            meshes: HashMap::new(),
            pending_mesh: HashSet::new(),
            job_tx: Some(job_tx),
            done_rx,
            worker: Some(worker),
            last_viewer_chunk: None,
            changed: HashSet::new(),
            removed_any: false,
            fluids: Fluids::new(),
        }
    }

    pub fn world(&self) -> &crate::world::World {
        &self.world
    }

    pub fn registry(&self) -> &BlockRegistry {
        &self.registry
    }

    /// World seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn meshes(&self) -> &HashMap<ChunkPos, Mesh> {
        &self.meshes
    }

    pub fn loaded_chunk_count(&self) -> usize {
        self.loaded.len()
    }

    pub fn pending_mesh_count(&self) -> usize {
        self.pending_mesh.len()
    }

    /// Ready-to-render meshes that changed since the last call; second flag = anything removed.
    pub fn drain_changed(&mut self) -> (Vec<(ChunkPos, Mesh)>, bool) {
        let mut out = Vec::new();
        for pos in self.changed.drain() {
            if let Some(m) = self.meshes.get(&pos) {
                out.push((pos, m.clone()));
            }
        }
        let removed = self.removed_any;
        self.removed_any = false;
        (out, removed)
    }

    /// Per-frame update: pull finished meshes, stream chunks around `viewer`, unload far ones.
    pub fn update(&mut self, viewer: BlockPos) {
        self.drain_results();

        let viewer_chunk = viewer.chunk_pos();
        let vc = ChunkPos::new(viewer_chunk.x, 0, viewer_chunk.z);

        // Only re-scan loading when the viewer crosses a chunk boundary or first run.
        if self.last_viewer_chunk != Some(vc) {
            self.stream_around(vc);
            self.last_viewer_chunk = Some(vc);
        }

        self.drain_results();
    }

    fn stream_around(&mut self, center: ChunkPos) {
        let r = self.radius;

        // --- load needed chunks ---
        let mut needed: HashSet<ChunkPos> = HashSet::new();
        for dz in -r..=r {
            for dx in -r..=r {
                for cy in 0..WORLD_HEIGHT_CHUNKS {
                    let pos = ChunkPos::new(center.x + dx, cy, center.z + dz);
                    needed.insert(pos);
                    if !self.loaded.contains(&pos) {
                        self.load_chunk(pos);
                    }
                }
            }
        }

        // --- remesh loaded chunks now that neighbours may exist ---
        let to_schedule: Vec<ChunkPos> = needed.iter().copied().collect();
        for pos in to_schedule {
            self.schedule_mesh(pos);
        }

        // --- unload chunks outside keep range (radius + 1 margin) ---
        let keep_r = r + 1;
        let loaded_snapshot: Vec<ChunkPos> = self.loaded.iter().copied().collect();
        for pos in loaded_snapshot {
            let dx = (pos.x - center.x).abs();
            let dz = (pos.z - center.z).abs();
            let in_vertical = (0..WORLD_HEIGHT_CHUNKS).contains(&pos.y);
            if dx > keep_r || dz > keep_r || !in_vertical {
                self.unload_chunk(pos);
            }
        }
    }

    fn load_chunk(&mut self, pos: ChunkPos) {
        let chunk = generate_chunk(pos, self.seed, &self.registry);
        self.world.insert_chunk(pos, chunk);
        self.loaded.insert(pos);
    }

    fn unload_chunk(&mut self, pos: ChunkPos) {
        // keep edited chunks loaded (and persistable); only unload untouched generated ones
        if self.modified.contains(&pos) {
            return;
        }
        self.loaded.remove(&pos);
        self.world.remove_chunk(pos);
        if self.meshes.remove(&pos).is_some() {
            self.removed_any = true;
        }
        self.pending_mesh.remove(&pos);
        self.changed.remove(&pos);
    }

    /// Queue a mesh job for `pos` if its chunk is loaded and not already pending.
    fn schedule_mesh(&mut self, pos: ChunkPos) {
        if !self.loaded.contains(&pos) {
            return;
        }
        if !self.pending_mesh.insert(pos) {
            return; // already queued
        }
        let snapshot = self.snapshot(pos);
        let sent = match &self.job_tx {
            Some(tx) => tx.send(MeshJob { snapshot }).is_ok(),
            None => false,
        };
        if !sent {
            self.pending_mesh.remove(&pos); // worker gone
        }
    }

    fn snapshot(&self, pos: ChunkPos) -> ChunkSnapshot {
        let chunk = self.world.chunk(pos).cloned().unwrap_or_else(Chunk::new);
        let mut neighbors = HashMap::new();
        for (dx, dy, dz) in NEIGHBOR_OFFSETS {
            let npos = ChunkPos::new(pos.x + dx, pos.y + dy, pos.z + dz);
            if let Some(c) = self.world.chunk(npos) {
                neighbors.insert(npos, c.clone());
            }
        }
        ChunkSnapshot {
            chunk_pos: pos,
            chunk,
            neighbors,
        }
    }

    fn drain_results(&mut self) {
        while let Ok(res) = self.done_rx.try_recv() {
            self.pending_mesh.remove(&res.chunk_pos);
            // Only keep meshes for still-loaded chunks.
            if self.loaded.contains(&res.chunk_pos) {
                self.meshes.insert(res.chunk_pos, res.mesh);
                self.changed.insert(res.chunk_pos);
            }
        }
    }

    /// Set a block in world space and remesh the affected chunk + neighbours.
    ///
    /// Placing a liquid creates a **source**; placing anything else clears the cell's liquid
    /// level. Liquid neighbours are marked so water can flow into/out of the edited cell.
    pub fn set_block(&mut self, pos: BlockPos, block: BlockId) -> bool {
        if !self.world.set_block(pos, block) {
            return false;
        }
        if self.registry.is_liquid(block) {
            self.world.set_liquid(pos, LIQUID_SOURCE);
        } else {
            self.world.set_liquid(pos, NO_LIQUID);
        }
        self.mark_dirty(pos);
        self.fluids.wake(&self.world, &self.registry, pos);
        self.drain_results();
        true
    }

    pub fn get_block(&self, pos: BlockPos) -> BlockId {
        self.world.get_block(pos)
    }

    /// Liquid level at `pos` (`0` = none). See [`crate::world::liquid`].
    pub fn get_liquid(&self, pos: BlockPos) -> u8 {
        self.world.get_liquid(pos)
    }

    /// Run the liquid simulation for `dt` seconds. Changed cells schedule remeshes; call once
    /// per frame after streaming and player edits.
    pub fn update_fluids(&mut self, dt: f32) {
        let changed = self.fluids.update(&mut self.world, &self.registry, dt);
        if changed.is_empty() {
            return;
        }
        for pos in changed {
            self.mark_dirty(pos);
        }
        self.drain_results();
    }

    /// Run liquid flow to completion. **Test/helper only.**
    pub fn settle_fluids(&mut self, max_passes: usize) {
        let changed = self
            .fluids
            .settle(&mut self.world, &self.registry, max_passes);
        for pos in changed {
            self.mark_dirty(pos);
        }
        self.drain_results();
    }

    /// Mark chunks touched by a cell change as modified + dirty for remeshing.
    fn mark_dirty(&mut self, pos: BlockPos) {
        let cp = pos.chunk_pos();
        self.modified.insert(cp);
        self.schedule_mesh(cp);
        // Only a border cell can affect a neighbouring chunk's face culling.
        let l = pos.local_pos();
        let border = [
            (l.x == 0, (-1, 0, 0)),
            (l.x as usize == crate::world::CHUNK_SIZE - 1, (1, 0, 0)),
            (l.y == 0, (0, -1, 0)),
            (l.y as usize == crate::world::CHUNK_SIZE - 1, (0, 1, 0)),
            (l.z == 0, (0, 0, -1)),
            (l.z as usize == crate::world::CHUNK_SIZE - 1, (0, 0, 1)),
        ];
        for (at_border, (dx, dy, dz)) in border {
            if at_border {
                self.schedule_mesh(ChunkPos::new(cp.x + dx, cp.y + dy, cp.z + dz));
            }
        }
    }

    /// Chunks edited since load.
    pub fn modified_chunks(&self) -> &HashSet<ChunkPos> {
        &self.modified
    }

    /// Save **all** loaded chunks + seed (atomic, versioned). See [`crate::save`].
    pub fn save_world(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        crate::save::save_world(&self.world, self.seed, path)
    }

    /// Save **only edited** chunks + seed. Unmodified terrain regenerates from seed on load.
    pub fn save_modified(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        let mut world = crate::world::World::new();
        for pos in &self.modified {
            if let Some(chunk) = self.world.chunk(*pos) {
                world.insert_chunk(*pos, chunk.clone());
            }
        }
        crate::save::save_world(&world, self.seed, path)
    }

    /// Load a saved world (seed + chunks) into a fresh manager. Saved chunks override
    /// generated ones; `update` won't regenerate loaded ones.
    pub fn load_saved(
        path: impl AsRef<std::path::Path>,
        registry: BlockRegistry,
        radius: i32,
    ) -> std::io::Result<Self> {
        let loaded = crate::save::load_world(path)?;
        let mut mgr = Self::new(registry, loaded.seed, radius);
        for (pos, chunk) in loaded.world.loaded_chunks() {
            let mut chunk = chunk.clone();
            // Older saves (and any stale data) get liquid levels normalized to sources.
            chunk.normalize_liquids(|id| mgr.registry.is_liquid(id));
            mgr.world.insert_chunk(pos, chunk);
            mgr.loaded.insert(pos);
            mgr.modified.insert(pos); // remember to keep + re-save
        }
        Ok(mgr)
    }

    /// Block until no mesh jobs are pending. **Test/helper only**; don't call per frame.
    pub fn wait_for_meshes(&mut self, timeout: std::time::Duration) {
        let start = std::time::Instant::now();
        while !self.pending_mesh.is_empty() {
            self.drain_results();
            if start.elapsed() > timeout {
                break;
            }
            std::thread::yield_now();
        }
        self.drain_results();
    }
}

impl Drop for ChunkManager {
    fn drop(&mut self) {
        // Close the job channel; the worker's `recv()` returns `Err` and it exits. Then join it.
        self.job_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(rx: Receiver<MeshJob>, tx: Sender<MeshResult>, registry: Arc<BlockRegistry>) {
    while let Ok(job) = rx.recv() {
        let mesh = mesh_chunk_snapshot(&job.snapshot, &registry);
        if tx
            .send(MeshResult {
                chunk_pos: job.snapshot.chunk_pos,
                mesh,
            })
            .is_err()
        {
            break; // receiver dropped
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn manager(radius: i32) -> ChunkManager {
        ChunkManager::new(BlockRegistry::with_defaults(), 1234, radius)
    }

    #[test]
    fn loads_chunks_around_viewer() {
        let mut m = manager(1);
        m.update(BlockPos::new(0, 0, 0));
        // (2*1+1)^2 horizontal * WORLD_HEIGHT_CHUNKS vertical = 9 * 4 = 36
        assert_eq!(m.loaded_chunk_count(), 9 * WORLD_HEIGHT_CHUNKS as usize);
    }

    #[test]
    fn meshes_are_produced_off_thread() {
        let mut m = manager(0);
        m.update(BlockPos::new(0, 0, 0));
        m.wait_for_meshes(Duration::from_secs(10));
        // some chunks have non-empty meshes; nothing pending
        assert_eq!(m.pending_mesh_count(), 0);
        assert!(!m.meshes().is_empty());
    }

    #[test]
    fn unloads_chunks_when_viewer_moves_away() {
        let mut m = manager(1);
        m.update(BlockPos::new(0, 0, 0));
        let before = m.loaded_chunk_count();
        assert!(before > 0);
        // move far away in +x; triggers re-scan
        m.update(BlockPos::new(10_000, 0, 0));
        m.wait_for_meshes(Duration::from_secs(5));
        // chunks near origin should be unloaded; only a ring around the new center remains
        assert!(!m.world().contains_chunk(ChunkPos::new(0, 0, 0)));
        assert!(m.world().contains_chunk(ChunkPos::new(625, 0, 0))); // 10000/16 = 625
    }

    #[test]
    fn terrain_is_renderable_solid_below_air_above() {
        let mut m = manager(1);
        m.update(BlockPos::new(0, 0, 0));
        m.wait_for_meshes(Duration::from_secs(10));
        // ground chunk produces triangles
        let total_tris: usize = m.meshes().values().map(|m| m.opaque.triangle_count()).sum();
        assert!(total_tris > 0, "streamed terrain should produce geometry");
    }

    #[test]
    fn set_block_remeshes() {
        let mut m = manager(0);
        m.update(BlockPos::new(0, 0, 0));
        m.wait_for_meshes(Duration::from_secs(10));

        let stone = m.registry().id_of("stone").unwrap();
        // find a loaded chunk; place a block in air high up
        let any_loaded = m.world().loaded_chunks().next().map(|(p, _)| p).unwrap();
        let target = BlockPos::new(
            any_loaded.x * 16 + 1,
            any_loaded.y * 16 + 15,
            any_loaded.z * 16 + 1,
        );
        let ok = m.set_block(target, stone);
        assert!(ok);
        m.wait_for_meshes(Duration::from_secs(10));
        assert_eq!(m.get_block(target), stone);
    }

    #[test]
    fn deterministic_world() {
        let mut a = manager(1);
        let mut b = manager(1);
        a.update(BlockPos::new(0, 0, 0));
        b.update(BlockPos::new(0, 0, 0));
        a.wait_for_meshes(Duration::from_secs(10));
        b.wait_for_meshes(Duration::from_secs(10));
        assert_eq!(a.meshes().len(), b.meshes().len());
    }

    #[test]
    fn save_and_load_modified_roundtrip() {
        let mut m = manager(1);
        m.update(BlockPos::new(0, 0, 0));
        m.wait_for_meshes(Duration::from_secs(10));
        let stone = m.registry().id_of("stone").unwrap();
        let target = BlockPos::new(1, 1, 1);
        assert!(m.set_block(target, stone));
        assert!(m.modified_chunks().contains(&ChunkPos::new(0, 0, 0)));

        let path =
            std::env::temp_dir().join(format!("rustcraft_stream_save_{}.dat", std::process::id()));
        m.save_modified(&path).unwrap();

        let mut m2 = ChunkManager::load_saved(&path, BlockRegistry::with_defaults(), 1).unwrap();
        let _ = std::fs::remove_file(&path);
        m2.update(target);
        m2.wait_for_meshes(Duration::from_secs(10));
        // saved edit survives; chunk not regenerated
        assert_eq!(m2.get_block(target), stone);
    }

    #[test]
    fn placing_liquid_sets_a_source_and_marks_chunk_modified() {
        let mut m = manager(0);
        m.update(BlockPos::new(0, 0, 0));
        let water = m.registry().id_of("water").unwrap();
        let p = BlockPos::new(2, 2, 2);
        assert!(m.set_block(p, water));
        assert_eq!(m.get_liquid(p), LIQUID_SOURCE);
        assert!(m.modified_chunks().contains(&ChunkPos::ZERO));
        // The simulation is allowed to run without panicking; it may flow into neighbours.
        m.settle_fluids(200);
    }

    #[test]
    fn placing_non_liquid_clears_the_liquid_level() {
        let mut m = manager(0);
        m.update(BlockPos::new(0, 0, 0));
        let water = m.registry().id_of("water").unwrap();
        let stone = m.registry().id_of("stone").unwrap();
        let p = BlockPos::new(2, 2, 2);
        assert!(m.set_block(p, water));
        assert_eq!(m.get_liquid(p), LIQUID_SOURCE);
        assert!(m.set_block(p, stone));
        assert_eq!(m.get_liquid(p), NO_LIQUID);
    }

    #[test]
    fn save_load_preserves_liquid_levels() {
        let mut m = manager(0);
        m.update(BlockPos::new(0, 0, 0));
        let water = m.registry().id_of("water").unwrap();
        let p = BlockPos::new(3, 3, 3);
        assert!(m.set_block(p, water));
        assert_eq!(m.get_liquid(p), LIQUID_SOURCE);

        let path =
            std::env::temp_dir().join(format!("rustcraft_liquid_{}.dat", std::process::id()));
        m.save_modified(&path).unwrap();
        let mut m2 = ChunkManager::load_saved(&path, BlockRegistry::with_defaults(), 0).unwrap();
        let _ = std::fs::remove_file(&path);
        m2.update(p);
        assert_eq!(m2.get_liquid(p), LIQUID_SOURCE, "source level must survive");
    }

    #[test]
    fn modified_chunk_is_not_unloaded() {
        let mut m = manager(1);
        m.update(BlockPos::new(0, 0, 0));
        m.wait_for_meshes(Duration::from_secs(5));
        let stone = m.registry().id_of("stone").unwrap();
        let target = BlockPos::new(1, 1, 1);
        m.set_block(target, stone);
        // move far away -> streaming would normally unload chunk 0,0,0
        m.update(BlockPos::new(10000, 0, 0));
        m.wait_for_meshes(Duration::from_secs(5));
        assert_eq!(
            m.get_block(target),
            stone,
            "edited chunk must not be unloaded"
        );
    }
}
