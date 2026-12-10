//! The [`BlockRegistry`]: assigns stable [`BlockId`]s to [`Block`]s.

use std::collections::HashMap;

use super::block::{AIR, Block, BlockId};

/// Owns all known block kinds. One per world; ids are indices into `blocks`.
///
/// `AIR` (id `0`) is always registered first, so `id == AIR` iff it is air.
#[derive(Clone)]
pub struct BlockRegistry {
    blocks: Vec<Block>,
    by_name: HashMap<String, BlockId>,
}

impl BlockRegistry {
    /// A registry containing only `AIR`. Blocks are added with [`register`](Self::register).
    pub fn new() -> Self {
        let mut registry = Self {
            blocks: Vec::new(),
            by_name: HashMap::new(),
        };
        let id = registry.register(Block::air());
        debug_assert_eq!(id, AIR, "AIR must be registered first with id 0");
        registry
    }

    /// A registry pre-populated with `AIR` plus common vanilla-style blocks.
    ///
    /// `tiles` reference procedural-atlas tile indices (see `crate::texture`). Grass uses
    /// distinct top/side/bottom tiles (per-face textures).
    pub fn with_defaults() -> Self {
        let mut r = Self::new();
        // helper closure can't move r; just construct blocks explicitly.
        let mk = |name: &str, solid, opaque, replaceable, color, tiles| Block {
            name: name.to_string(),
            solid,
            opaque,
            replaceable,
            liquid: false,
            color,
            tiles,
            drop: None,
        };
        use super::block::FaceTextures as FT;
        use crate::texture::tile;

        // tile order matches `crate::texture::tile`; see texture.rs
        r.register(mk(
            "stone",
            true,
            true,
            false,
            [0.5, 0.5, 0.5],
            FT::all(tile::STONE),
        ));
        r.register(mk(
            "dirt",
            true,
            true,
            false,
            [0.45, 0.32, 0.22],
            FT::all(tile::DIRT),
        ));
        // grass: green top, dirt bottom, grassy side  (per-face textures)
        r.register(mk(
            "grass",
            true,
            true,
            false,
            [0.36, 0.55, 0.28],
            FT::new(tile::GRASS_TOP, tile::DIRT, tile::GRASS_SIDE),
        ));
        r.register(mk(
            "sand",
            true,
            true,
            false,
            [0.82, 0.78, 0.55],
            FT::all(tile::SAND),
        ));
        r.register(mk(
            "gravel",
            true,
            true,
            false,
            [0.45, 0.43, 0.42],
            FT::all(tile::GRAVEL),
        ));
        r.register(mk(
            "bedrock",
            true,
            true,
            false,
            [0.1, 0.1, 0.1],
            FT::all(tile::BEDROCK),
        ));
        r.register(mk(
            "wood",
            true,
            true,
            false,
            [0.4, 0.28, 0.16],
            FT::new(tile::WOOD_TOP, tile::WOOD_TOP, tile::WOOD),
        ));
        // transparent (rendered in the transparent pass)
        r.register(mk(
            "leaves",
            true,
            false,
            false,
            [0.25, 0.45, 0.2],
            FT::all(tile::LEAVES),
        ));
        r.register(mk(
            "glass",
            true,
            false,
            false,
            [0.8, 0.9, 0.95],
            FT::all(tile::GLASS),
        ));
        r.register(Block {
            name: "water".to_string(),
            solid: false,
            opaque: false,
            replaceable: true,
            liquid: true,
            color: [0.2, 0.4, 0.8],
            tiles: FT::all(tile::WATER),
            drop: None,
        });
        r
    }

    /// Register a block, returning its id. Names should be unique; a duplicate name
    /// re-points `id_of` at the new id.
    pub fn register(&mut self, block: Block) -> BlockId {
        let id = BlockId::try_from(self.blocks.len())
            .expect("too many blocks registered (max u16::MAX + 1)");
        self.by_name.insert(block.name.clone(), id);
        self.blocks.push(block);
        id
    }

    /// Look up a block by id.
    pub fn get(&self, id: BlockId) -> Option<&Block> {
        self.blocks.get(id as usize)
    }

    /// Look up a block by id, panicking if the id is unknown.
    pub fn block(&self, id: BlockId) -> &Block {
        self.get(id)
            .unwrap_or_else(|| panic!("unknown block id {id}"))
    }

    /// Reverse lookup: id for a block name.
    pub fn id_of(&self, name: &str) -> Option<BlockId> {
        self.by_name.get(name).copied()
    }

    /// Is this id `AIR`? (Air is always id `0`.)
    /// What breaking `id` drops. Air drops nothing; `None` override -> itself.
    pub fn drop_of(&self, id: BlockId) -> Option<BlockId> {
        if id == AIR {
            return None;
        }
        self.get(id).and_then(|b| b.drop).or(Some(id))
    }

    pub fn is_air(&self, id: BlockId) -> bool {
        id == AIR
    }

    /// Is this block solid (collides)? Unknown ids are treated as non-solid.
    pub fn is_solid(&self, id: BlockId) -> bool {
        self.get(id).is_some_and(|b| b.solid)
    }

    /// Does this block fully hide neighbours? Unknown ids are treated as non-opaque.
    pub fn is_opaque(&self, id: BlockId) -> bool {
        self.get(id).is_some_and(|b| b.opaque)
    }

    /// Is this block a flowing fluid (water/lava)? Unknown ids are not liquids.
    pub fn is_liquid(&self, id: BlockId) -> bool {
        self.get(id).is_some_and(|b| b.liquid)
    }

    /// Number of registered blocks (including air).
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Always false in practice (air is always registered); present for clippy.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Iterate over `(id, block)`.
    pub fn iter(&self) -> impl Iterator<Item = (BlockId, &Block)> {
        self.blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (BlockId::try_from(i).unwrap_or(BlockId::MAX), b))
    }
}

impl Default for BlockRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_is_always_id_zero() {
        let r = BlockRegistry::new();
        assert_eq!(r.len(), 1);
        assert!(r.is_air(AIR));
        assert_eq!(r.id_of("air"), Some(AIR));
        let air = r.block(AIR);
        assert!(!air.solid && !air.opaque);
    }

    #[test]
    fn register_assigns_increasing_ids_and_roundtrips() {
        let mut r = BlockRegistry::new();
        let stone = r.register(Block::new("stone"));
        let dirt = r.register(Block::new("dirt"));
        assert_eq!(stone, 1);
        assert_eq!(dirt, 2);
        assert_eq!(r.block(stone).name, "stone");
        assert_eq!(r.block(dirt).name, "dirt");
        assert_eq!(r.id_of("stone"), Some(stone));
        assert_eq!(r.id_of("dirt"), Some(dirt));
        assert_eq!(r.len(), 3);
    }

    #[test]
    fn unknown_name_and_id() {
        let r = BlockRegistry::new();
        assert_eq!(r.id_of("nope"), None);
        assert!(r.get(999).is_none());
        assert!(!r.is_solid(999)); // unknown id -> not solid
        assert!(!r.is_opaque(999));
    }

    #[test]
    fn solid_and_opaque_queries() {
        let r = BlockRegistry::with_defaults();
        let stone = r.id_of("stone").unwrap();
        let water = r.id_of("water").unwrap();
        let glass = r.id_of("glass").unwrap();
        let leaves = r.id_of("leaves").unwrap();
        assert!(r.is_solid(stone) && r.is_opaque(stone));
        assert!(!r.is_solid(water) && !r.is_opaque(water));
        assert!(r.is_solid(glass) && !r.is_opaque(glass));
        assert!(r.is_solid(leaves) && !r.is_opaque(leaves));
        assert!(!r.is_solid(AIR) && !r.is_opaque(AIR));
        // Only the fluid block is a liquid.
        assert!(r.is_liquid(water));
        assert!(!r.is_liquid(stone) && !r.is_liquid(AIR) && !r.is_liquid(glass));
        assert!(!r.is_liquid(999));
    }

    #[test]
    fn with_defaults_has_air_plus_vanilla() {
        let r = BlockRegistry::with_defaults();
        for name in [
            "stone", "dirt", "grass", "sand", "water", "leaves", "glass", "bedrock",
        ] {
            assert!(r.id_of(name).is_some(), "missing default block {name}");
        }
        assert_eq!(r.id_of("air"), Some(AIR));
    }

    #[test]
    fn iter_covers_every_block() {
        let r = BlockRegistry::with_defaults();
        let collected: Vec<_> = r.iter().collect();
        assert_eq!(collected.len(), r.len());
        assert_eq!(collected[0].0, AIR);
    }

    #[test]
    fn default_is_with_defaults() {
        assert_eq!(
            BlockRegistry::default().len(),
            BlockRegistry::with_defaults().len()
        );
    }
}
