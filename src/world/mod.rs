//! The voxel world model: blocks, chunks, and coordinates.
//!
//! Pure data — no rendering, no GPU. The renderer reads from here; nothing here reads back.
//!
//! - [`block`]: what a block *is* (`BlockId`, `Block`, `AIR`).
//! - [`registry`]: maps ids <-> blocks, one registry per world.
//! - [`coords`]: `BlockPos` / `ChunkPos` / `LocalPos` and conversions.
//! - [`chunk`]: `Chunk`, a fixed 16×16×16 grid of `BlockId`s.

pub mod block;
pub mod chunk;
pub mod coords;
pub mod fluid;
pub mod liquid;
pub mod map;
pub mod registry;
pub mod stream;

pub use block::{AIR, Block, BlockId};
pub use chunk::Chunk;
pub use coords::{BlockPos, CHUNK_SIZE, CHUNK_VOLUME, ChunkPos, LocalPos};
pub use fluid::Fluids;
pub use map::World;
pub use registry::BlockRegistry;
pub use stream::ChunkManager;
