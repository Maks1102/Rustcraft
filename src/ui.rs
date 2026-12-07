//! Screen-space UI **layout** and **inventory interaction**. Pure logic: no GPU, no window.
//!
//! Coordinates are physical pixels with a **top-left** origin. The binary converts them to NDC
//! when building vertices, which keeps aspect-ratio correction in one place (here) and makes the
//! layout easy to unit test.
//!
//! The hotbar is the first [`HOTBAR_SLOTS`] inventory slots. The inventory panel shows those
//! slots again as its bottom row, plus 27 main slots and a 2×2 crafting grid.

use crate::crafting::{CraftingGrid, RecipeBook};
use crate::inventory::{Inventory, InventoryScreen, ItemStack, MAX_STACK};

/// Hotbar slots (first inventory slots).
pub const HOTBAR_SLOTS: usize = 9;
/// Main inventory slots.
pub const MAIN_SLOTS: usize = 27;
/// Total inventory slots (hotbar + main).
pub const INVENTORY_SLOTS: usize = HOTBAR_SLOTS + MAIN_SLOTS;

/// A rectangle in physical pixels (top-left origin).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn contains(&self, p: [f32; 2]) -> bool {
        p[0] >= self.x && p[0] < self.x + self.w && p[1] >= self.y && p[1] < self.y + self.h
    }

    pub fn inset(&self, margin: f32) -> Self {
        Self {
            x: self.x + margin,
            y: self.y + margin,
            w: (self.w - 2.0 * margin).max(0.0),
            h: (self.h - 2.0 * margin).max(0.0),
        }
    }

    pub fn center(&self) -> [f32; 2] {
        [self.x + self.w * 0.5, self.y + self.h * 0.5]
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
}

/// A clickable slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlotId {
    /// Inventory slot `0..INVENTORY_SLOTS` (0..9 = hotbar).
    Inv(usize),
    /// Crafting-grid cell `0..4`.
    Craft(usize),
    /// Crafting result.
    Result,
}

/// Mouse button semantics for slot interaction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Click {
    Primary,
    Secondary,
}

/// All screen-space rectangles for the HUD hotbar and the inventory panel.
#[derive(Clone, Debug)]
pub struct UiLayout {
    pub screen: [f32; 2],
    /// UI scale (1.0 at 720p, clamped for very small/large windows).
    pub scale: f32,
    /// Slot edge length, pixels.
    pub slot_size: f32,
    /// HUD hotbar slots (bottom centre).
    pub hotbar: Vec<Rect>,
    /// Inventory panel.
    pub panel: Rect,
    /// Inventory slots: `0..9` is the hotbar row, `9..36` the main grid.
    pub slots: Vec<Rect>,
    /// 2×2 crafting cells (row-major).
    pub craft: Vec<Rect>,
    /// Crafting output slot.
    pub result: Rect,
    pub title: [f32; 2],
    pub craft_title: [f32; 2],
    pub hint: [f32; 2],
}

impl UiLayout {
    pub fn new(width: f32, height: f32) -> Self {
        let w = width.max(1.0);
        let h = height.max(1.0);
        // Keep the whole inventory panel on screen; 1000px is its natural width at scale 1.
        let scale = (h / 720.0).min(w / 1000.0).clamp(0.5, 2.5);
        let slot = 40.0 * scale;
        let gap = 14.0 * scale;
        let pad = 12.0 * scale;

        // --- HUD hotbar (bottom centre) ---
        let bar_w = HOTBAR_SLOTS as f32 * slot + 2.0 * pad;
        let bar_x = (w - bar_w) * 0.5;
        let bar_y = h - slot - gap;
        let hotbar = (0..HOTBAR_SLOTS)
            .map(|i| Rect::new(bar_x + pad + i as f32 * slot, bar_y, slot, slot))
            .collect();

        // --- inventory panel (centred) ---
        let panel = Rect::new(
            (w - 600.0 * scale) * 0.5,
            (h - 300.0 * scale) * 0.5,
            600.0 * scale,
            300.0 * scale,
        );
        let gx = panel.x + 20.0 * scale;
        let gy = panel.y + 56.0 * scale;

        let mut slots = vec![Rect::default(); INVENTORY_SLOTS];
        // main grid 9×3
        for row in 0..3 {
            for col in 0..9 {
                let i = HOTBAR_SLOTS + row * 9 + col;
                slots[i] = Rect::new(gx + col as f32 * slot, gy + row as f32 * slot, slot, slot);
            }
        }
        // hotbar row (inventory slots 0..9)
        let hb_y = gy + 3.0 * slot + gap;
        for (col, slot_rect) in slots.iter_mut().take(HOTBAR_SLOTS).enumerate() {
            *slot_rect = Rect::new(gx + col as f32 * slot, hb_y, slot, slot);
        }

        // --- crafting section (right) ---
        let cx = gx + 9.0 * slot + 28.0 * scale;
        let cy = gy + 12.0 * scale;
        let craft = (0..4)
            .map(|i| {
                let col = i % 2;
                let row = i / 2;
                Rect::new(cx + col as f32 * slot, cy + row as f32 * slot, slot, slot)
            })
            .collect();
        let result = Rect::new(
            cx + 2.0 * slot + 28.0 * scale,
            cy + slot * 0.5,
            48.0 * scale,
            48.0 * scale,
        );

        Self {
            screen: [w, h],
            scale,
            slot_size: slot,
            hotbar,
            panel,
            slots,
            craft,
            result,
            title: [panel.x + 20.0 * scale, panel.y + 18.0 * scale],
            craft_title: [cx, panel.y + 36.0 * scale],
            hint: [panel.x + panel.w * 0.5, panel.y + panel.h - 24.0 * scale],
        }
    }

    /// Slot under `p` in the inventory panel (ignored when closed).
    pub fn hit_test(&self, p: [f32; 2]) -> Option<SlotId> {
        for (i, r) in self.slots.iter().enumerate() {
            if r.contains(p) {
                return Some(SlotId::Inv(i));
            }
        }
        for (i, r) in self.craft.iter().enumerate() {
            if r.contains(p) {
                return Some(SlotId::Craft(i));
            }
        }
        self.result.contains(p).then_some(SlotId::Result)
    }

    /// Hotbar slot under `p` (HUD, when the inventory is closed).
    pub fn hotbar_hit(&self, p: [f32; 2]) -> Option<usize> {
        self.hotbar.iter().position(|r| r.contains(p))
    }
}

/// Handle one click on an inventory/crafting slot.
pub fn click_slot(
    inventory: &mut Inventory,
    screen: &mut InventoryScreen,
    grid: &mut CraftingGrid,
    recipes: &RecipeBook,
    slot: SlotId,
    click: Click,
    shift: bool,
) {
    match slot {
        SlotId::Inv(i) => {
            if shift {
                quick_move(inventory, i);
            } else {
                click_inventory_slot(inventory, screen, i, click);
            }
        }
        SlotId::Craft(i) => click_craft_slot(screen, grid, i),
        SlotId::Result => click_result(inventory, screen, grid, recipes, shift),
    }
}

/// Left click takes/places/swaps a whole stack; right click takes half or places one.
fn click_inventory_slot(
    inventory: &mut Inventory,
    screen: &mut InventoryScreen,
    index: usize,
    click: Click,
) {
    match (screen.cursor_item, inventory.get(index)) {
        // pick up
        (None, Some(stack)) => {
            let take = if click == Click::Secondary {
                stack.count.div_ceil(2)
            } else {
                stack.count
            };
            screen.cursor_item = inventory.take_from(index, take);
        }
        // put down
        (Some(cursor), None) => {
            let place = if click == Click::Secondary {
                1
            } else {
                cursor.count
            };
            inventory.set(index, Some(ItemStack::new(cursor.block, place)));
            screen.cursor_item =
                (cursor.count > place).then(|| ItemStack::new(cursor.block, cursor.count - place));
        }
        // merge into a partial stack of the same block
        (Some(cursor), Some(stack)) if cursor.block == stack.block => {
            let room = MAX_STACK - stack.count;
            let place = if click == Click::Secondary {
                room.min(1)
            } else {
                room.min(cursor.count)
            };
            if place > 0 {
                inventory.set(
                    index,
                    Some(ItemStack {
                        block: stack.block,
                        count: stack.count + place,
                    }),
                );
                screen.cursor_item = (cursor.count > place)
                    .then(|| ItemStack::new(cursor.block, cursor.count - place));
            }
        }
        // different block: left click swaps, right click leaves it alone
        (Some(cursor), Some(stack)) => {
            if click == Click::Primary {
                inventory.set(index, Some(cursor));
                screen.cursor_item = Some(stack);
            }
        }
        (None, None) => {}
    }
}

/// Crafting cells hold one item each. Click with an empty cursor to take it, or with a stack to
/// place one item.
fn click_craft_slot(screen: &mut InventoryScreen, grid: &mut CraftingGrid, index: usize) {
    let size = grid.size();
    let (x, y) = (index % size, index / size);
    match (screen.cursor_item, grid.get(x, y)) {
        (None, Some(block)) => {
            grid.set(x, y, None);
            screen.cursor_item = Some(ItemStack::one(block));
        }
        (Some(cursor), None) => {
            grid.set(x, y, Some(cursor.block));
            screen.cursor_item =
                (cursor.count > 1).then(|| ItemStack::new(cursor.block, cursor.count - 1));
        }
        // take the same item back into the cursor
        (Some(cursor), Some(block)) if cursor.block == block && cursor.count < MAX_STACK => {
            grid.set(x, y, None);
            screen.cursor_item = Some(ItemStack::new(block, cursor.count + 1));
        }
        _ => {} // occupied by a different item: leave unchanged
    }
}

/// Clicking the result crafts one recipe. Shift-click crafts as many as fit in the inventory.
fn click_result(
    inventory: &mut Inventory,
    screen: &mut InventoryScreen,
    grid: &mut CraftingGrid,
    recipes: &RecipeBook,
    shift: bool,
) {
    let Some(recipe) = recipes.find_match(grid).cloned() else {
        return;
    };
    let out = recipe.result();

    if shift {
        // Keep crafting while the grid still matches and a full output stack fits.
        while grid.matches(&recipe) {
            let mut trial = inventory.clone();
            if trial.add(out.block, out.count) != 0 {
                break;
            }
            *inventory = trial;
            grid.consume(&recipe);
        }
        return;
    }

    match screen.cursor_item {
        None if grid.consume(&recipe) => {
            screen.cursor_item = Some(out);
        }
        Some(cursor)
            if cursor.block == out.block
                && cursor.count as u16 + out.count as u16 <= MAX_STACK as u16
                && grid.consume(&recipe) =>
        {
            screen.cursor_item = Some(ItemStack {
                block: out.block,
                count: cursor.count + out.count,
            });
        }
        _ => {}
    }
}

/// Shift-click: move a stack between the hotbar and the main inventory.
fn quick_move(inventory: &mut Inventory, index: usize) {
    let Some(stack) = inventory.get(index) else {
        return;
    };
    let range = if index < HOTBAR_SLOTS {
        HOTBAR_SLOTS..INVENTORY_SLOTS
    } else {
        0..HOTBAR_SLOTS
    };
    let Some(taken) = inventory.take_from(index, stack.count) else {
        return;
    };
    if let Some(leftover) = inventory.add_to_range(taken, range) {
        inventory.set(index, Some(leftover));
    }
}

/// Return the cursor stack to the inventory (called when the screen closes). Anything that does
/// not fit stays on the cursor so it isn't lost.
pub fn return_cursor(inventory: &mut Inventory, screen: &mut InventoryScreen) {
    if let Some(cursor) = screen.cursor_item.take() {
        let leftover = inventory.add(cursor.block, cursor.count);
        if leftover > 0 {
            screen.cursor_item = Some(ItemStack::new(cursor.block, leftover));
        }
    }
}

/// Return crafting-grid contents to the inventory. Cells that don't fit stay put.
pub fn return_crafting(inventory: &mut Inventory, grid: &mut CraftingGrid) {
    let size = grid.size();
    for y in 0..size {
        for x in 0..size {
            if let Some(block) = grid.get(x, y)
                && inventory.add(block, 1) == 0
            {
                grid.set(x, y, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crafting::Recipe;

    const STONE: u16 = 1;
    const DIRT: u16 = 2;

    fn layout() -> UiLayout {
        UiLayout::new(1280.0, 720.0)
    }

    #[test]
    fn layout_has_all_slots_and_they_are_inside_the_panel() {
        let l = layout();
        assert_eq!(l.hotbar.len(), HOTBAR_SLOTS);
        assert_eq!(l.slots.len(), INVENTORY_SLOTS);
        assert_eq!(l.craft.len(), 4);
        for r in l.slots.iter().chain(l.craft.iter()).chain([&l.result]) {
            assert!(
                r.x >= l.panel.x && r.y >= l.panel.y,
                "slot outside panel: {r:?}"
            );
            assert!(r.right() <= l.panel.right() + 0.01);
            assert!(r.bottom() <= l.panel.bottom() + 0.01);
        }
    }

    #[test]
    fn hit_test_maps_slots() {
        let l = layout();
        assert_eq!(l.hit_test(l.slots[0].center()), Some(SlotId::Inv(0)));
        assert_eq!(l.hit_test(l.slots[20].center()), Some(SlotId::Inv(20)));
        assert_eq!(l.hit_test(l.craft[3].center()), Some(SlotId::Craft(3)));
        assert_eq!(l.hit_test(l.result.center()), Some(SlotId::Result));
        assert_eq!(l.hit_test([-100.0, -100.0]), None);
    }

    #[test]
    fn hotbar_hit_test() {
        let l = layout();
        assert_eq!(l.hotbar_hit(l.hotbar[4].center()), Some(4));
        assert_eq!(l.hotbar_hit(l.hotbar[0].center()), Some(0));
        assert_eq!(l.hotbar_hit([1.0, 1.0]), None);
    }

    #[test]
    fn primary_pick_up_and_place() {
        let mut inv = Inventory::new(36);
        inv.add(STONE, 10);
        let mut screen = InventoryScreen::default();
        let mut grid = CraftingGrid::new(2);
        let book = RecipeBook::new();

        // pick up whole stack
        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Inv(0),
            Click::Primary,
            false,
        );
        assert_eq!(screen.cursor_item, Some(ItemStack::new(STONE, 10)));
        assert!(inv.get(0).is_none());

        // put it into another slot
        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Inv(20),
            Click::Primary,
            false,
        );
        assert!(screen.cursor_item.is_none());
        assert_eq!(inv.get(20), Some(ItemStack::new(STONE, 10)));
    }

    #[test]
    fn right_click_takes_half_and_places_one() {
        let mut inv = Inventory::new(36);
        inv.add(STONE, 11);
        let mut screen = InventoryScreen::default();
        let mut grid = CraftingGrid::new(2);
        let book = RecipeBook::new();

        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Inv(0),
            Click::Secondary,
            false,
        );
        assert_eq!(screen.cursor_item.unwrap().count, 6);
        assert_eq!(inv.get(0).unwrap().count, 5);

        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Inv(1),
            Click::Secondary,
            false,
        );
        assert_eq!(inv.get(1).unwrap().count, 1);
        assert_eq!(screen.cursor_item.unwrap().count, 5);
    }

    #[test]
    fn shift_click_quick_moves_between_hotbar_and_main() {
        let mut inv = Inventory::new(36);
        inv.add(STONE, 10); // slot 0 (hotbar)
        let mut screen = InventoryScreen::default();
        let mut grid = CraftingGrid::new(2);
        let book = RecipeBook::new();

        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Inv(0),
            Click::Primary,
            true,
        );
        assert!(inv.get(0).is_none());
        assert_eq!(inv.get(9), Some(ItemStack::new(STONE, 10)));
    }

    #[test]
    fn crafting_cells_take_and_place_one() {
        let mut inv = Inventory::new(36);
        inv.add(STONE, 3);
        let mut screen = InventoryScreen::default();
        let mut grid = CraftingGrid::new(2);
        let book = RecipeBook::new();

        // pick up 3
        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Inv(0),
            Click::Primary,
            false,
        );
        // place one in craft cell
        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Craft(0),
            Click::Primary,
            false,
        );
        assert_eq!(grid.get(0, 0), Some(STONE));
        assert_eq!(screen.cursor_item.unwrap().count, 2);
        // take it back
        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Craft(0),
            Click::Primary,
            false,
        );
        assert_eq!(grid.get(0, 0), None);
        assert_eq!(screen.cursor_item.unwrap().count, 3);
    }

    #[test]
    fn result_crafts_into_cursor_and_consumes() {
        let mut inv = Inventory::new(36);
        let mut screen = InventoryScreen::default();
        let mut grid = CraftingGrid::new(2);
        grid.set(0, 0, Some(STONE));
        grid.set(1, 1, Some(STONE));
        let mut book = RecipeBook::new();
        book.add(Recipe::shapeless(vec![STONE, STONE], DIRT, 2));

        click_slot(
            &mut inv,
            &mut screen,
            &mut grid,
            &book,
            SlotId::Result,
            Click::Primary,
            false,
        );
        assert_eq!(screen.cursor_item, Some(ItemStack::new(DIRT, 2)));
        assert!(grid.is_empty());
    }

    #[test]
    fn closing_returns_cursor_and_crafting() {
        let mut inv = Inventory::new(36);
        let mut screen = InventoryScreen {
            cursor_item: Some(ItemStack::new(STONE, 5)),
            ..Default::default()
        };
        let mut grid = CraftingGrid::new(2);
        grid.set(0, 0, Some(DIRT));

        return_cursor(&mut inv, &mut screen);
        return_crafting(&mut inv, &mut grid);

        assert!(screen.cursor_item.is_none());
        assert!(grid.is_empty());
        assert_eq!(inv.count_of(STONE), 5);
        assert_eq!(inv.count_of(DIRT), 1);
    }
}
