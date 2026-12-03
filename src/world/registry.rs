//! The [`BlockRegistry`]: assigns stable [`BlockId`]s to [`Block`]s.

use std::collections::HashMap;

use super::block::{AIR, Block, BlockId};

/// Owns all known block kinds. One per world; ids are indices into `blocks`.
///
/// `AIR` (id `0`) is always registered first, so `id == AIR` iff it is air.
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
    pub fn with_defaults() -> Self {
        let mut r = Self::new();
        // (name, solid, opaque)
        let defaults: &[(&str, bool, bool)] = &[
            ("stone", true, true),
            ("dirt", true, true),
            ("grass", true, true),
            ("sand", true, true),
            ("gravel", true, true),
            ("bedrock", true, true),
            ("wood", true, true),
            ("leaves", true, false),
            ("glass", true, false),
            ("water", false, false),
        ];
        for &(name, solid, opaque) in defaults {
            r.register(Block {
                name: name.to_string(),
                solid,
                opaque,
                replaceable: name == "water",
            });
        }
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
