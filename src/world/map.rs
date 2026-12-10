//! [`World`]: a map of loaded chunks, addressed in world space.
//!
//! No streaming logic here — see [`crate::world::stream`]. No rendering. Blocks in unloaded
//! chunks read as [`AIR`]; writes to unloaded chunks are ignored (the streamer controls what
//! is loaded).

use std::collections::HashMap;

use super::block::{AIR, BlockId};
use super::chunk::Chunk;
use super::coords::{BlockPos, ChunkPos};

#[derive(Default, Clone, Debug)]
pub struct World {
    chunks: HashMap<ChunkPos, Chunk>,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a chunk.
    pub fn insert_chunk(&mut self, pos: ChunkPos, chunk: Chunk) {
        self.chunks.insert(pos, chunk);
    }

    /// Remove and return a chunk.
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> Option<Chunk> {
        self.chunks.remove(&pos)
    }

    pub fn chunk(&self, pos: ChunkPos) -> Option<&Chunk> {
        self.chunks.get(&pos)
    }

    pub fn chunk_mut(&mut self, pos: ChunkPos) -> Option<&mut Chunk> {
        self.chunks.get_mut(&pos)
    }

    pub fn contains_chunk(&self, pos: ChunkPos) -> bool {
        self.chunks.contains_key(&pos)
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn loaded_chunks(&self) -> impl Iterator<Item = (ChunkPos, &Chunk)> {
        self.chunks.iter().map(|(p, c)| (*p, c))
    }

    /// Read a block in world space. Unloaded chunks read as `AIR`.
    pub fn get_block(&self, pos: BlockPos) -> BlockId {
        let chunk_pos = pos.chunk_pos();
        match self.chunks.get(&chunk_pos) {
            Some(chunk) => {
                let l = pos.local_pos();
                chunk.get_block(l.x as usize, l.y as usize, l.z as usize)
            }
            None => AIR,
        }
    }

    /// Write a block in world space. Returns `false` if the chunk isn't loaded.
    pub fn set_block(&mut self, pos: BlockPos, block: BlockId) -> bool {
        let chunk_pos = pos.chunk_pos();
        match self.chunks.get_mut(&chunk_pos) {
            Some(chunk) => {
                let l = pos.local_pos();
                chunk.set_block(l.x as usize, l.y as usize, l.z as usize, block);
                true
            }
            None => false,
        }
    }

    /// Read a liquid level in world space. Unloaded chunks / non-liquid cells read `0`.
    pub fn get_liquid(&self, pos: BlockPos) -> u8 {
        let chunk_pos = pos.chunk_pos();
        match self.chunks.get(&chunk_pos) {
            Some(chunk) => {
                let l = pos.local_pos();
                chunk.get_liquid(l.x as usize, l.y as usize, l.z as usize)
            }
            None => 0,
        }
    }

    /// Write a liquid level in world space. Returns `false` if the chunk isn't loaded.
    pub fn set_liquid(&mut self, pos: BlockPos, level: u8) -> bool {
        let chunk_pos = pos.chunk_pos();
        match self.chunks.get_mut(&chunk_pos) {
            Some(chunk) => {
                let l = pos.local_pos();
                chunk.set_liquid(l.x as usize, l.y as usize, l.z as usize, level);
                true
            }
            None => false,
        }
    }

    /// Which chunk `pos` is in. Convenience.
    pub fn chunk_pos_of(pos: BlockPos) -> ChunkPos {
        pos.chunk_pos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::CHUNK_SIZE;

    #[test]
    fn empty_world_reads_air() {
        let w = World::new();
        assert_eq!(w.get_block(BlockPos::new(1, 2, 3)), AIR);
        assert_eq!(w.chunk_count(), 0);
    }

    #[test]
    fn insert_get_set_block_roundtrip() {
        let mut w = World::new();
        let cp = ChunkPos::new(0, 0, 0);
        w.insert_chunk(cp, Chunk::new());
        assert!(w.contains_chunk(cp));
        assert!(w.set_block(BlockPos::new(3, 4, 5), 9));
        assert_eq!(w.get_block(BlockPos::new(3, 4, 5)), 9);
    }

    #[test]
    fn blocks_in_neighboring_chunks() {
        let mut w = World::new();
        w.insert_chunk(ChunkPos::new(0, 0, 0), Chunk::new());
        w.insert_chunk(ChunkPos::new(1, 0, 0), Chunk::new());
        // block at x=16 lives in chunk (1,0,0), local x=0
        assert!(w.set_block(BlockPos::new(CHUNK_SIZE as i32, 0, 0), 5));
        assert_eq!(w.get_block(BlockPos::new(CHUNK_SIZE as i32, 0, 0)), 5);
        assert_eq!(
            w.chunk(ChunkPos::new(1, 0, 0)).unwrap().get_block(0, 0, 0),
            5
        );
        // chunk 0 unaffected
        assert_eq!(w.get_block(BlockPos::new(0, 0, 0)), AIR);
    }

    #[test]
    fn negative_world_coords() {
        let mut w = World::new();
        w.insert_chunk(ChunkPos::new(-1, 0, 0), Chunk::new());
        assert!(w.set_block(BlockPos::new(-1, 0, 0), 3));
        assert_eq!(w.get_block(BlockPos::new(-1, 0, 0)), 3);
        assert_eq!(
            w.chunk(ChunkPos::new(-1, 0, 0))
                .unwrap()
                .get_block(15, 0, 0),
            3
        );
    }

    #[test]
    fn set_block_unloaded_returns_false() {
        let mut w = World::new();
        assert!(!w.set_block(BlockPos::new(0, 0, 0), 1));
    }

    #[test]
    fn liquid_get_set_roundtrip_and_unloaded_default() {
        let mut w = World::new();
        let p = BlockPos::new(3, 4, 5);
        assert_eq!(w.get_liquid(p), 0);
        assert!(!w.set_liquid(p, 7));
        w.insert_chunk(ChunkPos::new(0, 0, 0), Chunk::new());
        assert!(w.set_liquid(p, 7));
        assert_eq!(w.get_liquid(p), 7);
        assert_eq!(w.get_liquid(BlockPos::new(3, 4, 6)), 0);
    }

    #[test]
    fn remove_chunk() {
        let mut w = World::new();
        w.insert_chunk(ChunkPos::new(0, 0, 0), Chunk::filled(2));
        assert!(w.remove_chunk(ChunkPos::new(0, 0, 0)).is_some());
        assert_eq!(w.chunk_count(), 0);
        assert_eq!(w.get_block(BlockPos::new(0, 0, 0)), AIR);
    }
}
