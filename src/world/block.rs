//! Block identity and properties.

/// Identifies a kind of block. Indexes into a [`crate::world::BlockRegistry`].
///
/// `u16` is plenty for a voxel game and halves chunk memory vs `u32`.
pub type BlockId = u16;

/// The empty block. Always id `0`, always present, never solid/opaque.
pub const AIR: BlockId = 0;

/// Per-face texture-atlas tile indices. `top`=+Y, `bottom`=-Y, `side`=±X/±Z.
/// Defaults to all-same; e.g. grass uses a green top, dirt bottom, grassy side.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FaceTextures {
    pub top: u16,
    pub bottom: u16,
    pub side: u16,
}

impl FaceTextures {
    /// Same tile on every face.
    pub fn all(tile: u16) -> Self {
        Self {
            top: tile,
            bottom: tile,
            side: tile,
        }
    }

    /// Distinct top/bottom/side tiles.
    pub fn new(top: u16, bottom: u16, side: u16) -> Self {
        Self { top, bottom, side }
    }
}

/// A kind of block. Registered in a [`crate::world::BlockRegistry`] to get its [`BlockId`].
///
/// Deliberately data, not behaviour: gameplay code asks the registry, it doesn't `match`
/// on specific blocks. Properties grow here (hardness, drop, light) without touching call sites.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// Unique name, e.g. `"minecraft:stone"` / `"stone"`. Looked up with
    /// [`crate::world::BlockRegistry::id_of`].
    pub name: String,
    /// Does it collide with the player / block movement? Air & water are not solid.
    pub solid: bool,
    /// Does it fully hide the face of a neighbouring block? Used by meshing.
    /// Transparent blocks (glass, water, leaves, air) are not opaque.
    pub opaque: bool,
    /// Can placing a block replace this one (without breaking it first)? Air/water/foliage.
    pub replaceable: bool,
    /// Is this a fluid? Fluids flow, do not collide, render with a variable surface height and
    /// use the per-cell liquid level array (see [`crate::world::liquid`]).
    pub liquid: bool,
    /// What breaking this block drops. `None` = default (itself); air drops nothing.
    pub drop: Option<BlockId>,
    /// Flat fallback colour (linear RGB), and basis for the procedural atlas tile.
    pub color: [f32; 3],
    /// Texture-atlas tile per face.
    pub tiles: FaceTextures,
}

impl Block {
    /// A solid, opaque, non-replaceable block with the given name. Grey; assign `color`/`tiles`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            solid: true,
            opaque: true,
            replaceable: false,
            liquid: false,
            color: [0.62, 0.62, 0.62],
            tiles: FaceTextures::all(0),
            drop: None,
        }
    }

    /// The empty `AIR` block.
    pub fn air() -> Self {
        Self {
            name: "air".to_string(),
            solid: false,
            opaque: false,
            replaceable: true,
            liquid: false,
            color: [1.0, 1.0, 1.0],
            tiles: FaceTextures::all(0),
            drop: None,
        }
    }

    /// Builder: set linear-RGB color.
    pub fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Builder: set per-face atlas tiles.
    pub fn with_tiles(mut self, tiles: FaceTextures) -> Self {
        self.tiles = tiles;
        self
    }

    /// Is this block rendered in the transparent pass? (not opaque + not air)
    pub fn transparent(&self) -> bool {
        !self.opaque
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

    #[test]
    fn face_textures_all_and_distinct() {
        assert_eq!(FaceTextures::all(3), FaceTextures::new(3, 3, 3));
        let g = FaceTextures::new(1, 0, 2);
        assert_eq!((g.top, g.bottom, g.side), (1, 0, 2));
    }

    #[test]
    fn builders() {
        let b = Block::new("x")
            .with_color([1.0, 0.0, 0.0])
            .with_tiles(FaceTextures::new(1, 2, 3));
        assert_eq!(b.color, [1.0, 0.0, 0.0]);
        assert_eq!(b.tiles, FaceTextures::new(1, 2, 3));
    }

    #[test]
    fn transparent_is_not_opaque() {
        assert!(!Block::new("stone").transparent());
        assert!(Block::air().transparent());
    }
}
