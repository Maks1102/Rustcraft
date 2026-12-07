//! Hotbar **selection** state.
//!
//! The hotbar shows inventory slots `0..HOTBAR_SLOTS`; this type only tracks which slot is
//! selected. Item contents live in [`crate::inventory::Inventory`], so the HUD hotbar and the
//! inventory screen's hotbar row always agree.
//!
//! Pure logic. Selection via number keys / scroll. The selected slot's item is what right-click
//! places.

/// Number of hotbar slots (the first inventory slots).
pub const HOTBAR_SLOTS: usize = 9;

#[derive(Clone, Debug, Default)]
pub struct Hotbar {
    selected: usize,
}

impl Hotbar {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        HOTBAR_SLOTS
    }

    /// Always false: the hotbar has a fixed number of slots.
    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn selected_index(&self) -> usize {
        self.selected
    }

    /// Select slot `index`. Out-of-range is ignored.
    pub fn select(&mut self, index: usize) {
        if index < HOTBAR_SLOTS {
            self.selected = index;
        }
    }

    /// Scroll selection. `delta` `+1` = next, `-1` = prev; wraps around.
    pub fn scroll(&mut self, delta: i32) {
        let n = HOTBAR_SLOTS as i32;
        self.selected = (self.selected as i32 + delta).rem_euclid(n) as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_on_first_slot() {
        let h = Hotbar::new();
        assert_eq!(h.selected_index(), 0);
        assert_eq!(h.len(), HOTBAR_SLOTS);
        assert!(!h.is_empty());
    }

    #[test]
    fn select_in_range() {
        let mut h = Hotbar::new();
        h.select(2);
        assert_eq!(h.selected_index(), 2);
        h.select(99); // ignored
        assert_eq!(h.selected_index(), 2);
    }

    #[test]
    fn scroll_wraps() {
        let mut h = Hotbar::new();
        h.scroll(1);
        assert_eq!(h.selected_index(), 1);
        h.scroll(-2); // wraps to last
        assert_eq!(h.selected_index(), HOTBAR_SLOTS - 1);
        h.scroll(1); // wraps to 0
        assert_eq!(h.selected_index(), 0);
    }
}
