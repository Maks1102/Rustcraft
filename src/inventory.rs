//! Inventory & item stacks. Pure data + logic, no rendering.
//!
//! An inventory is `N` slots, each empty or an [`ItemStack`]. Items reference blocks
//! ([`BlockId`]); `max_stack` per kind. `add` merges into existing partial stacks first, then
//! fills empty slots. Crafting lives in [`crate::crafting`].

use crate::world::BlockId;

/// Max items per stack.
pub const MAX_STACK: u8 = 64;

/// `block` + `count`. `count >= 1`, `count <= MAX_STACK`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ItemStack {
    pub block: BlockId,
    pub count: u8,
}

impl ItemStack {
    pub fn new(block: BlockId, count: u8) -> Self {
        Self {
            block,
            count: count.clamp(1, MAX_STACK),
        }
    }

    /// Single item.
    pub fn one(block: BlockId) -> Self {
        Self { block, count: 1 }
    }

    /// Room left in this stack.
    pub fn space(&self) -> u8 {
        MAX_STACK - self.count
    }

    pub fn is_full(&self) -> bool {
        self.count >= MAX_STACK
    }

    /// Try to merge `other` into `self` (same block). Returns leftover count that didn't fit.
    pub fn merge(&mut self, other_count: u8) -> u8 {
        let space = self.space();
        let take = other_count.min(space);
        self.count += take;
        other_count - take
    }
}

/// `N` slots.
#[derive(Clone, Debug)]
pub struct Inventory {
    slots: Vec<Option<ItemStack>>,
}

impl Inventory {
    pub fn new(slots: usize) -> Self {
        Self {
            slots: vec![None; slots],
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub fn slots(&self) -> &[Option<ItemStack>] {
        &self.slots
    }

    pub fn get(&self, index: usize) -> Option<ItemStack> {
        self.slots.get(index).copied().flatten()
    }

    pub fn set(&mut self, index: usize, item: Option<ItemStack>) {
        if index < self.slots.len() {
            self.slots[index] = item;
        }
    }

    /// Add `count` of `block`. Merge into existing partial stacks, then empty slots.
    /// Returns leftover `count` that didn't fit.
    pub fn add(&mut self, block: BlockId, mut count: u8) -> u8 {
        // merge into existing partial stacks of same block
        for slot in self.slots.iter_mut().flatten() {
            if slot.block == block {
                count = slot.merge(count);
                if count == 0 {
                    return 0;
                }
            }
        }
        // then fill empty slots
        for slot in &mut self.slots {
            if slot.is_none() {
                let take = count.min(MAX_STACK);
                *slot = Some(ItemStack::new(block, take));
                count -= take;
                if count == 0 {
                    return 0;
                }
            }
        }
        count
    }

    /// Remove `count` of `block`. Returns how many were actually removed.
    pub fn remove(&mut self, block: BlockId, mut count: u8) -> u8 {
        let mut removed = 0u8;
        // drain from end
        for slot in self.slots.iter_mut().rev() {
            if let Some(stack) = slot
                && stack.block == block
            {
                let take = count.min(stack.count);
                stack.count -= take;
                removed += take;
                count -= take;
                if stack.count == 0 {
                    *slot = None;
                }
                if count == 0 {
                    break;
                }
            }
        }
        removed
    }

    /// Total count of `block` across all slots.
    pub fn count_of(&self, block: BlockId) -> u32 {
        self.slots
            .iter()
            .flatten()
            .filter(|s| s.block == block)
            .map(|s| s.count as u32)
            .sum()
    }

    pub fn contains(&self, block: BlockId, count: u8) -> bool {
        self.count_of(block) >= count as u32
    }

    pub fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
    }

    /// Take `count` of `block` out, returning what was taken. (alias of `remove`.)
    pub fn take(&mut self, block: BlockId, count: u8) -> u8 {
        self.remove(block, count)
    }

    /// Take up to `count` items from **exactly** slot `index` (used by the UI cursor).
    /// Returns the taken stack, or `None` when the slot is empty.
    pub fn take_from(&mut self, index: usize, count: u8) -> Option<ItemStack> {
        let slot = self.slots.get_mut(index)?;
        let stack = slot.as_mut()?;
        let block = stack.block;
        let take = count.min(stack.count);
        if take == 0 {
            return None;
        }
        stack.count -= take;
        if stack.count == 0 {
            *slot = None;
        }
        Some(ItemStack::new(block, take))
    }

    /// Add `stack` into only the slots in `range`, merging into partial stacks first and then
    /// filling empty slots. Returns the leftover that didn't fit (`None` when everything fit).
    /// Out-of-range indices are ignored.
    pub fn add_to_range(
        &mut self,
        stack: ItemStack,
        range: std::ops::Range<usize>,
    ) -> Option<ItemStack> {
        let mut count = stack.count;
        let start = range.start.min(self.slots.len());
        let end = range.end.min(self.slots.len());

        for slot in &mut self.slots[start..end] {
            if let Some(s) = slot
                && s.block == stack.block
            {
                count = s.merge(count);
                if count == 0 {
                    return None;
                }
            }
        }
        for slot in &mut self.slots[start..end] {
            if slot.is_none() {
                let take = count.min(MAX_STACK);
                *slot = Some(ItemStack::new(stack.block, take));
                count -= take;
                if count == 0 {
                    return None;
                }
            }
        }
        Some(ItemStack::new(stack.block, count))
    }
}

/// **Inventory screen** state: open/closed + cursor. (Rendering reads this.)
#[derive(Clone, Debug, Default)]
pub struct InventoryScreen {
    pub open: bool,
    /// slot under the cursor / selected.
    pub cursor_slot: usize,
    /// item currently held by the cursor (dragging).
    pub cursor_item: Option<ItemStack>,
}

impl InventoryScreen {
    pub fn toggle(&mut self) {
        self.open = !self.open;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STONE: BlockId = 1;
    const DIRT: BlockId = 2;

    #[test]
    fn item_stack_clamps() {
        assert_eq!(ItemStack::new(STONE, 0).count, 1);
        assert_eq!(ItemStack::new(STONE, 255).count, MAX_STACK);
        assert_eq!(ItemStack::one(STONE).count, 1);
    }

    #[test]
    fn new_inventory_empty() {
        let inv = Inventory::new(9);
        assert_eq!(inv.len(), 9);
        assert!(inv.is_empty());
        assert_eq!(inv.count_of(STONE), 0);
    }

    #[test]
    fn add_fills_and_merges() {
        let mut inv = Inventory::new(2);
        assert_eq!(inv.add(STONE, 10), 0);
        assert_eq!(inv.count_of(STONE), 10);
        assert_eq!(inv.get(0), Some(ItemStack::new(STONE, 10)));
        // merge into existing partial
        assert_eq!(inv.add(STONE, 5), 0);
        assert_eq!(inv.count_of(STONE), 15);
        // different block -> next empty slot
        assert_eq!(inv.add(DIRT, 3), 0);
        assert_eq!(inv.count_of(DIRT), 3);
    }

    #[test]
    fn add_caps_at_max_stack_and_uses_next_slot() {
        let mut inv = Inventory::new(2);
        // 100 of stone -> slot0 64, slot1 36, no leftover
        assert_eq!(inv.add(STONE, 100), 0);
        assert_eq!(inv.count_of(STONE), 100);
        assert_eq!(inv.get(0).unwrap().count, 64);
        assert_eq!(inv.get(1).unwrap().count, 36);
    }

    #[test]
    fn add_overflow_returns_leftover() {
        let mut inv = Inventory::new(1);
        // 1 slot, max 64
        assert_eq!(inv.add(STONE, 100), 36);
        assert_eq!(inv.count_of(STONE), 64);
    }

    #[test]
    fn add_to_full_returns_all() {
        let mut inv = Inventory::new(1);
        inv.add(STONE, 64);
        assert_eq!(inv.add(STONE, 5), 5);
    }

    #[test]
    fn merge_respects_capacity() {
        let mut s = ItemStack::new(STONE, 60);
        assert_eq!(s.merge(10), 6); // 4 fit, 6 leftover
        assert_eq!(s.count, 64);
        assert!(s.is_full());
    }

    #[test]
    fn remove_takes_what_exists() {
        let mut inv = Inventory::new(9);
        inv.add(STONE, 10);
        assert_eq!(inv.remove(STONE, 4), 4);
        assert_eq!(inv.count_of(STONE), 6);
        assert_eq!(inv.remove(STONE, 100), 6); // only 6 there
        assert_eq!(inv.count_of(STONE), 0);
        assert!(!inv.contains(STONE, 1));
    }

    #[test]
    fn remove_clears_empty_slots() {
        let mut inv = Inventory::new(1);
        inv.add(STONE, 1);
        inv.remove(STONE, 1);
        assert!(inv.is_empty());
        assert_eq!(inv.get(0), None);
    }

    #[test]
    fn count_of_and_contains() {
        let mut inv = Inventory::new(9);
        inv.add(STONE, 5);
        inv.add(DIRT, 3);
        assert_eq!(inv.count_of(STONE), 5);
        assert!(inv.contains(STONE, 5));
        assert!(!inv.contains(STONE, 6));
    }

    #[test]
    fn clear_empties() {
        let mut inv = Inventory::new(9);
        inv.add(STONE, 5);
        inv.clear();
        assert!(inv.is_empty());
    }

    #[test]
    fn set_and_get_slot() {
        let mut inv = Inventory::new(4);
        inv.set(2, Some(ItemStack::new(STONE, 7)));
        assert_eq!(inv.get(2), Some(ItemStack::new(STONE, 7)));
        inv.set(99, Some(ItemStack::one(DIRT))); // ignored
        assert!(inv.get(99).is_none());
    }

    #[test]
    fn screen_toggle() {
        let mut s = InventoryScreen::default();
        assert!(!s.open);
        s.toggle();
        assert!(s.open);
    }

    #[test]
    fn take_from_exact_slot() {
        let mut inv = Inventory::new(4);
        inv.add(STONE, 10);
        inv.add(DIRT, 5);
        let taken = inv.take_from(0, 4).unwrap();
        assert_eq!(taken, ItemStack::new(STONE, 4));
        assert_eq!(inv.get(0).unwrap().count, 6);
        // taking everything clears the slot
        assert_eq!(inv.take_from(0, 64).unwrap().count, 6);
        assert!(inv.get(0).is_none());
        // empty slot -> None
        assert!(inv.take_from(0, 1).is_none());
        // out of range -> None
        assert!(inv.take_from(99, 1).is_none());
    }

    #[test]
    fn add_to_range_merges_then_fills_only_that_range() {
        let mut inv = Inventory::new(6);
        inv.add(DIRT, 3); // slot 0
        // partial stacks merge first
        assert!(inv.add_to_range(ItemStack::new(STONE, 10), 1..3).is_none());
        assert!(inv.add_to_range(ItemStack::new(STONE, 60), 1..3).is_none());
        assert_eq!(inv.get(1).unwrap().count, 64);
        assert_eq!(inv.get(2).unwrap().count, 6);
        assert!(inv.get(0).unwrap().block == DIRT, "slot 0 untouched");
        // fill the last slot, then overflow
        assert!(inv.add_to_range(ItemStack::new(STONE, 64), 1..4).is_none());
        assert_eq!(inv.get(3).unwrap().count, 6);
        let left = inv.add_to_range(ItemStack::new(STONE, 64), 1..4).unwrap();
        assert_eq!(left.count, 6); // 58 merged into slot 3, 6 left over
        // out-of-range clamps safely
        let left = inv.add_to_range(ItemStack::new(STONE, 1), 99..120);
        assert_eq!(left.unwrap().count, 1);
    }
}
