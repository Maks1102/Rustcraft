//! A simple hotbar: `N` slots of placeable blocks + a selected index.
//!
//! Pure logic. Selection via number keys / scroll. The selected block is what right-click
//! places. (Rendering a HUD is a later stage; `name()` can label it.)

use crate::world::{AIR, BlockId, BlockRegistry};

/// Number of hotbar slots.
pub const HOTBAR_SLOTS: usize = 9;

#[derive(Clone, Debug)]
pub struct Hotbar {
    slots: Vec<BlockId>,
    selected: usize,
}

impl Hotbar {
    pub fn new(slots: Vec<BlockId>) -> Self {
        let slots = if slots.is_empty() { vec![AIR] } else { slots };
        Self { slots, selected: 0 }
    }

    /// A hotbar of common placeable blocks from `registry`.
    pub fn from_registry(registry: &BlockRegistry) -> Self {
        const NAMES: &[&str] = &[
            "stone", "dirt", "grass", "sand", "gravel", "wood", "leaves", "glass", "bedrock",
        ];
        let mut slots: Vec<BlockId> = NAMES.iter().filter_map(|n| registry.id_of(n)).collect();
        if slots.is_empty() {
            slots.push(AIR);
        }
        slots.truncate(HOTBAR_SLOTS);
        Self::new(slots)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn slots(&self) -> &[BlockId] {
        &self.slots
    }

    pub fn selected_index(&self) -> usize {
        self.selected
    }

    /// Currently selected block id.
    pub fn selected_block(&self) -> BlockId {
        self.slots[self.selected]
    }

    /// Select slot `index`. Out-of-range is ignored.
    pub fn select(&mut self, index: usize) {
        if index < self.slots.len() {
            self.selected = index;
        }
    }

    /// Scroll selection. `delta` `+1` = next, `-1` = prev; wraps around.
    pub fn scroll(&mut self, delta: i32) {
        let n = self.slots.len() as i32;
        self.selected = (self.selected as i32 + delta).rem_euclid(n) as usize;
    }

    /// Display name of the selected block.
    pub fn selected_name<'a>(&self, registry: &'a BlockRegistry) -> &'a str {
        registry.block(self.selected_block()).name.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_defaults_first_selected() {
        let h = Hotbar::new(vec![1, 2, 3]);
        assert_eq!(h.selected_index(), 0);
        assert_eq!(h.selected_block(), 1);
        assert_eq!(h.len(), 3);
    }

    #[test]
    fn empty_becomes_air_single() {
        let h = Hotbar::new(vec![]);
        assert_eq!(h.len(), 1);
        assert_eq!(h.selected_block(), AIR);
    }

    #[test]
    fn select_in_range() {
        let mut h = Hotbar::new(vec![1, 2, 3]);
        h.select(2);
        assert_eq!(h.selected_block(), 3);
        h.select(99); // ignored
        assert_eq!(h.selected_block(), 3);
    }

    #[test]
    fn scroll_wraps() {
        let mut h = Hotbar::new(vec![1, 2, 3]);
        h.scroll(1);
        assert_eq!(h.selected_index(), 1);
        h.scroll(1);
        assert_eq!(h.selected_index(), 2);
        h.scroll(1); // wraps to 0
        assert_eq!(h.selected_index(), 0);
        h.scroll(-1); // wraps to last
        assert_eq!(h.selected_index(), 2);
    }

    #[test]
    fn from_registry_has_real_blocks() {
        let r = BlockRegistry::with_defaults();
        let h = Hotbar::from_registry(&r);
        assert!(!h.is_empty());
        assert!(h.slots().iter().all(|&id| !r.is_air(id)));
        let stone = r.id_of("stone").unwrap();
        assert!(h.slots().contains(&stone));
        assert_eq!(h.selected_name(&r), "stone");
    }
}
