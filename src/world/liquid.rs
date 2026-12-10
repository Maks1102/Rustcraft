//! Liquid levels and surface math.
//!
//! A liquid cell stores one byte. The **block id** says *which* liquid (water, later lava);
//! this level says *how much* is there and how it is flowing:
//!
//! | level            | meaning                                              |
//! |------------------|------------------------------------------------------|
//! | [`NO_LIQUID`]    | no liquid (the block is not liquid)                  |
//! | `1..=7`          | flowing; distance/amount left from a source          |
//! | [`LIQUID_SOURCE`]| source block: never dries up                         |
//! | [`LIQUID_FALLING`]| full column cell fed from a liquid directly above   |
//!
//! Levels 1..7 also drive the rendered surface height: a level-4 cell is half full. Sources
//! and falling columns render as full blocks.
//!
//! This module is pure data/math and has no dependency on the simulation in
//! [`crate::world::fluid`].

/// No liquid in this cell.
pub const NO_LIQUID: u8 = 0;
/// The smallest flowing level (surface height `1/8`).
pub const LIQUID_MIN: u8 = 1;
/// The largest flow level before it becomes a source.
pub const LIQUID_FLOW_MAX: u8 = 7;
/// Source block: permanent, spreads in every direction.
pub const LIQUID_SOURCE: u8 = 8;
/// Full column cell that is fed by a liquid directly above it (a waterfall).
pub const LIQUID_FALLING: u8 = 9;

/// Is `level` a flowing (non-source, non-falling) level?
pub fn is_flowing(level: u8) -> bool {
    (LIQUID_MIN..=LIQUID_FLOW_MAX).contains(&level)
}

/// Interpret a stored level. Legacy/unspecified liquid cells (level `0`) are treated as
/// sources; always gate on the block actually being a liquid before using this.
pub fn effective_level(level: u8) -> u8 {
    if level == NO_LIQUID {
        LIQUID_SOURCE
    } else {
        level
    }
}

/// Surface height as a fraction of a block, `0..=1`. Sources and falling columns are full.
pub fn surface_fraction(level: u8) -> f32 {
    if level == NO_LIQUID || level >= LIQUID_SOURCE {
        // level 0 is treated as a source for legacy/unspecified data.
        1.0
    } else {
        (level as f32 / LIQUID_SOURCE as f32).clamp(1.0 / LIQUID_SOURCE as f32, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flowing_range_is_1_to_7() {
        assert!(!is_flowing(NO_LIQUID));
        assert!(is_flowing(1));
        assert!(is_flowing(7));
        assert!(!is_flowing(LIQUID_SOURCE));
        assert!(!is_flowing(LIQUID_FALLING));
    }

    #[test]
    fn effective_zero_is_source() {
        assert_eq!(effective_level(NO_LIQUID), LIQUID_SOURCE);
        assert_eq!(effective_level(3), 3);
    }

    #[test]
    fn surface_fraction_steps() {
        assert!((surface_fraction(1) - 1.0 / 8.0).abs() < 1e-6);
        assert!((surface_fraction(4) - 0.5).abs() < 1e-6);
        assert!((surface_fraction(7) - 7.0 / 8.0).abs() < 1e-6);
        assert_eq!(surface_fraction(LIQUID_SOURCE), 1.0);
        assert_eq!(surface_fraction(LIQUID_FALLING), 1.0);
        // legacy/unspecified liquids render full, never zero-height.
        assert_eq!(surface_fraction(NO_LIQUID), 1.0);
    }
}
