//! Voxel coordinate types and conversions.
//!
//! Two families:
//! - **World space**, in whole blocks: [`BlockPos`] (any `i32`) and [`ChunkPos`] (chunk grid).
//! - **Chunk-local**, inside one chunk: [`LocalPos`] (`0..CHUNK_SIZE`).
//!
//! Negative world coordinates are first-class. We use *floor* division
//! (`div_euclid`/`rem_euclid`), so `BlockPos(-1, *, *)` maps to chunk `-1`, local `15` — not
//! chunk `0`. This is the classic Minecraft-clone off-by-one; it's tested.

/// Edge length of a cubic chunk, in blocks. 16 matches Minecraft.
pub const CHUNK_SIZE: usize = 16;

/// Number of blocks in a chunk: `CHUNK_SIZE³`.
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;

const CHUNK_SIZE_I32: i32 = CHUNK_SIZE as i32;

/// A block in world space, in whole blocks.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl BlockPos {
    pub const ZERO: BlockPos = BlockPos::new(0, 0, 0);

    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// Which chunk this block lives in. Floor division (correct for negatives).
    pub fn chunk_pos(self) -> ChunkPos {
        ChunkPos::new(
            self.x.div_euclid(CHUNK_SIZE_I32),
            self.y.div_euclid(CHUNK_SIZE_I32),
            self.z.div_euclid(CHUNK_SIZE_I32),
        )
    }

    /// Position within its chunk. Floor remainder (correct for negatives).
    pub fn local_pos(self) -> LocalPos {
        LocalPos::new_unchecked(
            self.x.rem_euclid(CHUNK_SIZE_I32) as u8,
            self.y.rem_euclid(CHUNK_SIZE_I32) as u8,
            self.z.rem_euclid(CHUNK_SIZE_I32) as u8,
        )
    }

    /// Reconstruct a `BlockPos` from a chunk + local position.
    pub fn from_chunk_local(chunk: ChunkPos, local: LocalPos) -> BlockPos {
        chunk.block_at(local)
    }

    /// `self + (dx, dy, dz)`.
    pub fn offset(self, dx: i32, dy: i32, dz: i32) -> BlockPos {
        BlockPos::new(self.x + dx, self.y + dy, self.z + dz)
    }
}

/// A chunk in chunk space. One chunk covers blocks `[origin, origin + CHUNK_SIZE)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl ChunkPos {
    pub const ZERO: ChunkPos = ChunkPos::new(0, 0, 0);

    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// Block position of this chunk's `(0,0,0)` corner.
    pub fn origin_block(self) -> BlockPos {
        BlockPos::new(
            self.x * CHUNK_SIZE_I32,
            self.y * CHUNK_SIZE_I32,
            self.z * CHUNK_SIZE_I32,
        )
    }

    /// World `BlockPos` for a chunk-local position.
    pub fn block_at(self, local: LocalPos) -> BlockPos {
        let o = self.origin_block();
        BlockPos::new(
            o.x + local.x as i32,
            o.y + local.y as i32,
            o.z + local.z as i32,
        )
    }
}

/// A position inside a chunk: each axis in `0..CHUNK_SIZE`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LocalPos {
    pub x: u8,
    pub y: u8,
    pub z: u8,
}

impl LocalPos {
    /// `None` if any axis is `>= CHUNK_SIZE`.
    pub fn new(x: usize, y: usize, z: usize) -> Option<Self> {
        if x < CHUNK_SIZE && y < CHUNK_SIZE && z < CHUNK_SIZE {
            Some(Self::new_unchecked(x as u8, y as u8, z as u8))
        } else {
            None
        }
    }

    /// Construct without range checking. Caller guarantees `< CHUNK_SIZE`.
    pub const fn new_unchecked(x: u8, y: u8, z: u8) -> Self {
        Self { x, y, z }
    }

    /// Flat index into a `CHUNK_VOLUME` array. `x` fastest, then `y`, then `z`.
    pub fn index(self) -> usize {
        self.x as usize + self.y as usize * CHUNK_SIZE + self.z as usize * CHUNK_SIZE * CHUNK_SIZE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_size_is_16_and_volume_is_4096() {
        assert_eq!(CHUNK_SIZE, 16);
        assert_eq!(CHUNK_VOLUME, 16 * 16 * 16);
        assert_eq!(CHUNK_VOLUME, 4096);
    }

    // --- chunk_pos / local_pos, especially negatives ---

    #[test]
    fn chunk_pos_positive() {
        assert_eq!(BlockPos::new(0, 0, 0).chunk_pos(), ChunkPos::ZERO);
        assert_eq!(BlockPos::new(15, 15, 15).chunk_pos(), ChunkPos::ZERO);
        assert_eq!(BlockPos::new(16, 0, 0).chunk_pos(), ChunkPos::new(1, 0, 0));
        assert_eq!(BlockPos::new(0, 16, 0).chunk_pos(), ChunkPos::new(0, 1, 0));
        assert_eq!(BlockPos::new(0, 0, 32).chunk_pos(), ChunkPos::new(0, 0, 2));
        assert_eq!(
            BlockPos::new(33, 47, 63).chunk_pos(),
            ChunkPos::new(2, 2, 3)
        );
    }

    #[test]
    fn chunk_pos_negative_floors() {
        // The classic off-by-one: -1 belongs to chunk -1, not chunk 0.
        assert_eq!(BlockPos::new(-1, 0, 0).chunk_pos(), ChunkPos::new(-1, 0, 0));
        assert_eq!(BlockPos::new(0, -1, 0).chunk_pos(), ChunkPos::new(0, -1, 0));
        assert_eq!(
            BlockPos::new(-16, 0, 0).chunk_pos(),
            ChunkPos::new(-1, 0, 0)
        );
        assert_eq!(
            BlockPos::new(-17, 0, 0).chunk_pos(),
            ChunkPos::new(-2, 0, 0)
        );
        assert_eq!(
            BlockPos::new(-15, -15, -15).chunk_pos(),
            ChunkPos::new(-1, -1, -1)
        );
    }

    #[test]
    fn local_pos_positive() {
        assert_eq!(
            BlockPos::new(0, 0, 0).local_pos(),
            LocalPos::new_unchecked(0, 0, 0)
        );
        assert_eq!(
            BlockPos::new(15, 15, 15).local_pos(),
            LocalPos::new_unchecked(15, 15, 15)
        );
        assert_eq!(
            BlockPos::new(16, 0, 0).local_pos(),
            LocalPos::new_unchecked(0, 0, 0)
        );
        assert_eq!(
            BlockPos::new(17, 0, 0).local_pos(),
            LocalPos::new_unchecked(1, 0, 0)
        );
    }

    #[test]
    fn local_pos_negative_wraps_within_chunk() {
        assert_eq!(
            BlockPos::new(-1, 0, 0).local_pos(),
            LocalPos::new_unchecked(15, 0, 0)
        );
        assert_eq!(
            BlockPos::new(-16, 0, 0).local_pos(),
            LocalPos::new_unchecked(0, 0, 0)
        );
        assert_eq!(
            BlockPos::new(-17, 0, 0).local_pos(),
            LocalPos::new_unchecked(15, 0, 0)
        );
        assert_eq!(
            BlockPos::new(0, -1, 0).local_pos(),
            LocalPos::new_unchecked(0, 15, 0)
        );
    }

    #[test]
    fn chunk_and_local_are_consistent() {
        // local + chunk*16 == world
        for &(x, y, z) in &[
            (0, 0, 0),
            (5, 9, 13),
            (-1, -1, -1),
            (-17, 33, -48),
            (1000, -1000, 7),
        ] {
            let p = BlockPos::new(x, y, z);
            let c = p.chunk_pos();
            let l = p.local_pos();
            assert_eq!(
                BlockPos::from_chunk_local(c, l),
                p,
                "roundtrip failed for {p:?}"
            );
            let o = c.origin_block();
            assert_eq!(
                (o.x + l.x as i32, o.y + l.y as i32, o.z + l.z as i32),
                (x, y, z)
            );
        }
    }

    #[test]
    fn local_pos_always_in_range() {
        for x in [-100, -17, -16, -1, 0, 1, 15, 16, 17, 1000] {
            let l = BlockPos::new(x, x, x).local_pos();
            assert!((l.x as usize) < CHUNK_SIZE);
            assert!((l.y as usize) < CHUNK_SIZE);
            assert!((l.z as usize) < CHUNK_SIZE);
        }
    }

    // --- ChunkPos ---

    #[test]
    fn origin_block() {
        assert_eq!(ChunkPos::ZERO.origin_block(), BlockPos::ZERO);
        assert_eq!(
            ChunkPos::new(1, 0, 0).origin_block(),
            BlockPos::new(16, 0, 0)
        );
        assert_eq!(
            ChunkPos::new(-1, -1, -1).origin_block(),
            BlockPos::new(-16, -16, -16)
        );
        assert_eq!(
            ChunkPos::new(2, 3, 4).origin_block(),
            BlockPos::new(32, 48, 64)
        );
    }

    #[test]
    fn block_at_adds_local_offset() {
        let c = ChunkPos::new(1, 1, 1);
        assert_eq!(
            c.block_at(LocalPos::new_unchecked(0, 0, 0)),
            BlockPos::new(16, 16, 16)
        );
        assert_eq!(
            c.block_at(LocalPos::new_unchecked(15, 15, 15)),
            BlockPos::new(31, 31, 31)
        );
    }

    // --- LocalPos ---

    #[test]
    fn local_pos_new_bounds() {
        assert!(LocalPos::new(0, 0, 0).is_some());
        assert!(LocalPos::new(15, 15, 15).is_some());
        assert!(LocalPos::new(16, 0, 0).is_none());
        assert!(LocalPos::new(0, 16, 0).is_none());
        assert!(LocalPos::new(0, 0, 16).is_none());
        assert!(LocalPos::new(999, 0, 0).is_none());
    }

    #[test]
    fn local_index_is_unique_and_dense() {
        let mut seen = vec![false; CHUNK_VOLUME];
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let i = LocalPos::new_unchecked(x as u8, y as u8, z as u8).index();
                    assert!(i < CHUNK_VOLUME, "index {i} out of range");
                    assert!(!seen[i], "duplicate index {i}");
                    seen[i] = true;
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "not every slot hit exactly once");
    }

    #[test]
    fn local_index_known_values() {
        assert_eq!(LocalPos::new_unchecked(0, 0, 0).index(), 0);
        assert_eq!(LocalPos::new_unchecked(1, 0, 0).index(), 1);
        assert_eq!(LocalPos::new_unchecked(15, 0, 0).index(), 15);
        assert_eq!(LocalPos::new_unchecked(0, 1, 0).index(), 16);
        assert_eq!(LocalPos::new_unchecked(0, 0, 1).index(), 256);
        assert_eq!(
            LocalPos::new_unchecked(15, 15, 15).index(),
            CHUNK_VOLUME - 1
        );
    }

    // --- BlockPos::offset ---

    #[test]
    fn offset_moves() {
        let p = BlockPos::new(1, 2, 3);
        assert_eq!(p.offset(1, 0, 0), BlockPos::new(2, 2, 3));
        assert_eq!(p.offset(-1, -1, -1), BlockPos::new(0, 1, 2));
        assert_eq!(p.offset(10, 20, 30), BlockPos::new(11, 22, 33));
    }
}
