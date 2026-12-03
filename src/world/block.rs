//! Block identity and properties.

/// Identifies a kind of block. Indexes into a [`crate::world::BlockRegistry`].
///
/// `u16` is plenty for a voxel game and halves chunk memory vs `u32`.
pub type BlockId = u16;

/// The empty block. Always id `0`, always present, never solid/opaque.
pub const AIR: BlockId = 0;

/// A kind of block. Registered in a [`crate::world::BlockRegistry`] to get its [`BlockId`].
///
/// Deliberately data, not behaviour: gameplay code asks the registry, it doesn't `match`
/// on specific blocks. Properties grow here (textures, hardness, drop, light) without
/// touching call sites.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// Unique name, e.g. `"minecraft:stone"` / `"stone"`. Looked up with
    /// [`crate::world::BlockRegistry::id_of`].
    pub name: String,
    /// Does it collide with the player / block movement? Air & water are not solid.
    pub solid: bool,
    /// Does it fully hide the face of a neighbouring block? Used by meshing later.
    /// Transparent blocks (glass, water, leaves, air) are not opaque.
    pub opaque: bool,
    /// Can placing a block replace this one (without breaking it first)? Air/water/foliage.
    pub replaceable: bool,
}

impl Block {
    /// A solid, opaque, non-replaceable block with the given name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            solid: true,
            opaque: true,
            replaceable: false,
        }
    }

    /// The empty `AIR` block.
    pub fn air() -> Self {
        Self {
            name: "air".to_string(),
            solid: false,
            opaque: false,
            replaceable: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_block_is_solid_opaque_not_replaceable() {
        let b = Block::new("stone");
        assert_eq!(b.name, "stone");
        assert!(b.solid);
        assert!(b.opaque);
        assert!(!b.replaceable);
    }

    #[test]
    fn air_is_empty_and_replaceable() {
        let air = Block::air();
        assert_eq!(air.name, "air");
        assert!(!air.solid);
        assert!(!air.opaque);
        assert!(air.replaceable);
    }

    #[test]
    fn air_constant_is_zero() {
        assert_eq!(AIR, 0);
    }
}
