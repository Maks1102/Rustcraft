//! [`Chunk`]: a fixed 16×16×16 grid of blocks.

use super::block::{AIR, BlockId};
use super::coords::{CHUNK_SIZE, CHUNK_VOLUME, LocalPos};
use super::liquid::{LIQUID_SOURCE, NO_LIQUID};

/// A cubic 16×16×16 voxel grid. Stores block ids plus a per-cell **liquid level**; its world
/// location (a [`crate::world::ChunkPos`]) is owned by the world, not the chunk.
///
/// Indexing is [`LocalPos::index`]: `x + y*16 + z*16*16`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    blocks: Box<[BlockId; CHUNK_VOLUME]>,
    /// Liquid level per cell; meaningful only where the block is a liquid. See
    /// [`crate::world::liquid`].
    liquids: Box<[u8; CHUNK_VOLUME]>,
}

impl Chunk {
    /// A chunk full of `AIR`.
    pub fn new() -> Self {
        Self {
            blocks: Box::new([AIR; CHUNK_VOLUME]),
            liquids: Box::new([NO_LIQUID; CHUNK_VOLUME]),
        }
    }

    /// A chunk full of a single block kind (with no liquid levels).
    pub fn filled(block: BlockId) -> Self {
        Self {
            blocks: Box::new([block; CHUNK_VOLUME]),
            liquids: Box::new([NO_LIQUID; CHUNK_VOLUME]),
        }
    }

    /// Build a chunk from a full `CHUNK_VOLUME` array of block ids (`LocalPos::index` order).
    pub fn from_blocks(blocks: [BlockId; CHUNK_VOLUME]) -> Self {
        Self {
            blocks: Box::new(blocks),
            liquids: Box::new([NO_LIQUID; CHUNK_VOLUME]),
        }
    }

    /// Build a chunk from block ids **and** their liquid levels.
    pub fn from_blocks_and_liquids(
        blocks: [BlockId; CHUNK_VOLUME],
        liquids: [u8; CHUNK_VOLUME],
    ) -> Self {
        Self {
            blocks: Box::new(blocks),
            liquids: Box::new(liquids),
        }
    }

    /// Read the block at local `(x, y, z)`, each in `0..CHUNK_SIZE`.
    ///
    /// # Panics
    /// If any coordinate is `>= CHUNK_SIZE`.
    pub fn get_block(&self, x: usize, y: usize, z: usize) -> BlockId {
        self.blocks[Self::index(x, y, z)]
    }

    /// Write the block at local `(x, y, z)`, each in `0..CHUNK_SIZE`. `AIR` clears.
    ///
    /// # Panics
    /// If any coordinate is `>= CHUNK_SIZE`.
    pub fn set_block(&mut self, x: usize, y: usize, z: usize, block: BlockId) {
        let i = Self::index(x, y, z);
        self.blocks[i] = block;
    }

    /// Read at a [`LocalPos`]. Same as [`get_block`](Self::get_block).
    pub fn get_local(&self, local: LocalPos) -> BlockId {
        self.blocks[local.index()]
    }

    /// Write at a [`LocalPos`]. Same as [`set_block`](Self::set_block).
    pub fn set_local(&mut self, local: LocalPos, block: BlockId) {
        self.blocks[local.index()] = block;
    }

    /// Non-panicking read; `None` if out of bounds.
    pub fn try_get_block(&self, x: usize, y: usize, z: usize) -> Option<BlockId> {
        self.blocks.get(Self::index_opt(x, y, z)?).copied()
    }

    /// Non-panicking write; `false` if out of bounds.
    pub fn try_set_block(&mut self, x: usize, y: usize, z: usize, block: BlockId) -> bool {
        match Self::index_opt(x, y, z) {
            Some(i) => {
                self.blocks[i] = block;
                true
            }
            None => false,
        }
    }

    /// Liquid level at local `(x, y, z)`. `0` = no liquid. See [`crate::world::liquid`].
    ///
    /// # Panics
    /// If any coordinate is `>= CHUNK_SIZE`.
    pub fn get_liquid(&self, x: usize, y: usize, z: usize) -> u8 {
        self.liquids[Self::index(x, y, z)]
    }

    /// Write the liquid level at local `(x, y, z)`.
    ///
    /// # Panics
    /// If any coordinate is `>= CHUNK_SIZE`.
    pub fn set_liquid(&mut self, x: usize, y: usize, z: usize, level: u8) {
        let i = Self::index(x, y, z);
        self.liquids[i] = level;
    }

    /// Non-panicking liquid read; `None` if out of bounds.
    pub fn try_get_liquid(&self, x: usize, y: usize, z: usize) -> Option<u8> {
        self.liquids.get(Self::index_opt(x, y, z)?).copied()
    }

    /// Non-panicking liquid write; `false` if out of bounds.
    pub fn try_set_liquid(&mut self, x: usize, y: usize, z: usize, level: u8) -> bool {
        match Self::index_opt(x, y, z) {
            Some(i) => {
                self.liquids[i] = level;
                true
            }
            None => false,
        }
    }

    /// Make legacy/loaded liquid data consistent: liquid blocks with level `0` become sources,
    /// non-liquid blocks get level `0`.
    pub fn normalize_liquids(&mut self, is_liquid: impl Fn(BlockId) -> bool) {
        for i in 0..CHUNK_VOLUME {
            if is_liquid(self.blocks[i]) {
                if self.liquids[i] == NO_LIQUID {
                    self.liquids[i] = LIQUID_SOURCE;
                }
            } else {
                self.liquids[i] = NO_LIQUID;
            }
        }
    }

    /// Is the whole chunk `AIR`?
    pub fn is_empty(&self) -> bool {
        self.blocks.iter().all(|&b| b == AIR)
    }

    /// Is every cell `block`?
    pub fn is_full_of(&self, block: BlockId) -> bool {
        self.blocks.iter().all(|&b| b == block)
    }

    /// Raw block array, in [`LocalPos::index`] order. `CHUNK_VOLUME` entries.
    pub fn blocks(&self) -> &[BlockId] {
        &self.blocks[..]
    }

    /// Raw liquid-level array, in [`LocalPos::index`] order. `CHUNK_VOLUME` entries.
    pub fn liquids(&self) -> &[u8] {
        &self.liquids[..]
    }

    /// Set every cell to `AIR` (and clear liquid levels).
    pub fn clear(&mut self) {
        self.blocks.fill(AIR);
        self.liquids.fill(NO_LIQUID);
    }

    /// Set every cell to `block` (and clear liquid levels).
    pub fn fill(&mut self, block: BlockId) {
        self.blocks.fill(block);
        self.liquids.fill(NO_LIQUID);
    }

    fn index(x: usize, y: usize, z: usize) -> usize {
        Self::index_opt(x, y, z)
            .unwrap_or_else(|| panic!("chunk-local coordinate out of bounds: ({x}, {y}, {z})"))
    }

    fn index_opt(x: usize, y: usize, z: usize) -> Option<usize> {
        if x < CHUNK_SIZE && y < CHUNK_SIZE && z < CHUNK_SIZE {
            Some(x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE)
        } else {
            None
        }
    }
}

impl Default for Chunk {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_chunk_is_all_air() {
        let c = Chunk::new();
        assert!(c.is_empty());
        assert_eq!(c.blocks().len(), CHUNK_VOLUME);
        assert!(c.blocks().iter().all(|&b| b == AIR));
    }

    #[test]
    fn filled_chunk() {
        let c = Chunk::filled(7);
        assert!(!c.is_empty());
        assert!(c.is_full_of(7));
        assert_eq!(c.get_block(0, 0, 0), 7);
        assert_eq!(c.get_block(15, 15, 15), 7);
    }

    #[test]
    fn set_then_get_roundtrip() {
        let mut c = Chunk::new();
        assert_eq!(c.get_block(3, 4, 5), AIR);
        c.set_block(3, 4, 5, 42);
        assert_eq!(c.get_block(3, 4, 5), 42);
        assert!(!c.is_empty());
        // neighbours untouched
        assert_eq!(c.get_block(2, 4, 5), AIR);
        assert_eq!(c.get_block(4, 4, 5), AIR);
        assert_eq!(c.get_block(3, 3, 5), AIR);
        assert_eq!(c.get_block(3, 5, 5), AIR);
    }

    #[test]
    fn set_air_clears() {
        let mut c = Chunk::filled(3);
        c.set_block(1, 1, 1, AIR);
        assert_eq!(c.get_block(1, 1, 1), AIR);
        assert!(!c.is_empty()); // rest still full
    }

    #[test]
    fn boundary_coordinates() {
        let mut c = Chunk::new();
        // all 8 corners
        let corners = [
            (0, 0, 0),
            (15, 0, 0),
            (0, 15, 0),
            (0, 0, 15),
            (15, 15, 0),
            (15, 0, 15),
            (0, 15, 15),
            (15, 15, 15),
        ];
        for (i, &(x, y, z)) in corners.iter().enumerate() {
            c.set_block(x, y, z, i as BlockId + 1);
        }
        for (i, &(x, y, z)) in corners.iter().enumerate() {
            assert_eq!(c.get_block(x, y, z), i as BlockId + 1, "corner {x},{y},{z}");
        }
    }

    #[test]
    fn every_cell_addressable_and_independent() {
        let mut c = Chunk::new();
        // write a unique id to every cell
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    c.set_block(x, y, z, (x + y + z) as BlockId % 200 + 1);
                }
            }
        }
        // snapshot, then verify
        let snapshot = c.blocks().to_vec();
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let i = x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE;
                    assert_eq!(c.get_block(x, y, z), snapshot[i]);
                    assert_eq!(snapshot[i], (x + y + z) as BlockId % 200 + 1);
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn get_block_out_of_bounds_panics() {
        let c = Chunk::new();
        let _ = c.get_block(CHUNK_SIZE, 0, 0);
    }

    #[test]
    #[should_panic]
    fn set_block_out_of_bounds_panics() {
        let mut c = Chunk::new();
        c.set_block(0, CHUNK_SIZE, 0, 1);
    }

    #[test]
    fn try_access_is_non_panicking() {
        let mut c = Chunk::new();
        assert!(c.try_get_block(16, 0, 0).is_none());
        assert!(c.try_get_block(0, 0, 0).is_some());
        assert!(!c.try_set_block(0, 0, 99, 1));
        assert!(c.try_set_block(0, 0, 0, 1));
        assert_eq!(c.try_get_block(0, 0, 0), Some(1));
    }

    #[test]
    fn get_set_local_matches_get_set_block() {
        let mut c = Chunk::new();
        let lp = LocalPos::new_unchecked(7, 8, 9);
        c.set_local(lp, 5);
        assert_eq!(c.get_local(lp), 5);
        assert_eq!(c.get_block(7, 8, 9), 5);
    }

    #[test]
    fn clear_and_fill() {
        let mut c = Chunk::filled(9);
        c.clear();
        assert!(c.is_empty());
        c.fill(4);
        assert!(c.is_full_of(4));
    }

    #[test]
    fn chunk_is_clonable() {
        let mut c = Chunk::new();
        c.set_block(1, 2, 3, 9);
        let copy = c.clone();
        assert_eq!(copy.get_block(1, 2, 3), 9);
    }

    #[test]
    fn liquid_levels_roundtrip_and_are_independent() {
        let mut c = Chunk::new();
        assert_eq!(c.get_liquid(1, 2, 3), NO_LIQUID);
        c.set_liquid(1, 2, 3, 7);
        assert_eq!(c.get_liquid(1, 2, 3), 7);
        assert_eq!(c.get_liquid(1, 2, 4), NO_LIQUID);
        assert_eq!(c.liquids().len(), CHUNK_VOLUME);
        assert!(c.try_set_liquid(0, 0, 0, 3));
        assert_eq!(c.try_get_liquid(0, 0, 0), Some(3));
        assert!(!c.try_set_liquid(0, 0, 99, 3));
    }

    #[test]
    fn from_blocks_and_liquids_keeps_both() {
        let mut blocks = [AIR; CHUNK_VOLUME];
        let mut liquids = [NO_LIQUID; CHUNK_VOLUME];
        blocks[0] = 5;
        liquids[0] = 8;
        let c = Chunk::from_blocks_and_liquids(blocks, liquids);
        assert_eq!(c.get_block(0, 0, 0), 5);
        assert_eq!(c.get_liquid(0, 0, 0), 8);
    }

    #[test]
    fn normalize_liquids_fills_sources_and_clears_solids() {
        let mut blocks = [AIR; CHUNK_VOLUME];
        let mut liquids = [NO_LIQUID; CHUNK_VOLUME];
        blocks[0] = 5; // "water"
        liquids[0] = NO_LIQUID; // legacy: unspecified
        blocks[1] = 9; // "stone"
        liquids[1] = 4; // stale level should be cleared
        let mut c = Chunk::from_blocks_and_liquids(blocks, liquids);
        c.normalize_liquids(|id| id == 5);
        assert_eq!(c.get_liquid(0, 0, 0), LIQUID_SOURCE);
        assert_eq!(c.get_liquid(1, 0, 0), NO_LIQUID);
    }

    #[test]
    fn clear_clears_liquids_too() {
        let mut c = Chunk::new();
        c.set_liquid(2, 2, 2, 6);
        c.clear();
        assert_eq!(c.get_liquid(2, 2, 2), NO_LIQUID);
    }
}
