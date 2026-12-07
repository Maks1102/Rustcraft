//! Crafting recipes + a crafting grid. Pure logic, no rendering.
//!
//! [`Recipe::Shaped`] matches an exact pattern in an N×N grid (with optional trimming of
//! empty border); [`Recipe::Shapeless`] matches ingredients in any arrangement.
//! `CraftingGrid::craft` consumes ingredients and produces the result.

use crate::inventory::ItemStack;
use crate::world::BlockId;

/// A recipe producing `result` (block + count).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Recipe {
    /// Exact pattern. `pattern` len == `width*height`, `None` = empty cell. `width`/`height`
    /// describe the pattern; it's matched anywhere in a larger grid. `result` count returned.
    Shaped {
        width: usize,
        height: usize,
        pattern: Vec<Option<BlockId>>,
        result: ItemStack,
    },
    /// Ingredients in any order/cells (empties ignored).
    Shapeless {
        ingredients: Vec<BlockId>,
        result: ItemStack,
    },
}

impl Recipe {
    pub fn shaped(
        width: usize,
        height: usize,
        pattern: Vec<Option<BlockId>>,
        result: BlockId,
        count: u8,
    ) -> Self {
        Recipe::Shaped {
            width,
            height,
            pattern,
            result: ItemStack::new(result, count),
        }
    }
    pub fn shapeless(ingredients: Vec<BlockId>, result: BlockId, count: u8) -> Self {
        Recipe::Shapeless {
            ingredients,
            result: ItemStack::new(result, count),
        }
    }
    pub fn result(&self) -> ItemStack {
        match self {
            Recipe::Shaped { result, .. } => *result,
            Recipe::Shapeless { result, .. } => *result,
        }
    }
}

/// N×N crafting grid of optional blocks.
#[derive(Clone, Debug)]
pub struct CraftingGrid {
    size: usize,
    cells: Vec<Option<BlockId>>,
}

impl CraftingGrid {
    pub fn new(size: usize) -> Self {
        Self {
            size,
            cells: vec![None; size * size],
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn get(&self, x: usize, y: usize) -> Option<BlockId> {
        self.cells.get(y * self.size + x).copied().flatten()
    }

    pub fn set(&mut self, x: usize, y: usize, block: Option<BlockId>) {
        if x < self.size && y < self.size {
            self.cells[y * self.size + x] = block;
        }
    }

    pub fn clear(&mut self) {
        self.cells.iter_mut().for_each(|c| *c = None);
    }

    pub fn is_empty(&self) -> bool {
        self.cells.iter().all(Option::is_none)
    }

    /// Non-empty cells as a sorted list (for shapeless matching).
    fn filled(&self) -> Vec<BlockId> {
        self.cells.iter().flatten().copied().collect()
    }

    /// Does this grid satisfy `recipe`?
    pub fn matches(&self, recipe: &Recipe) -> bool {
        match recipe {
            Recipe::Shapeless { ingredients, .. } => {
                let mut want = ingredients.clone();
                let mut have = self.filled();
                want.sort_unstable();
                have.sort_unstable();
                want == have
            }
            Recipe::Shaped {
                width,
                height,
                pattern,
                ..
            } => {
                // pattern bounding box must fit; match at every offset in the grid
                if *width > self.size || *height > self.size {
                    return false;
                }
                // find bounding box of the actual placed cells
                for off_y in 0..=(self.size - height) {
                    for off_x in 0..=(self.size - width) {
                        if self.matches_shaped_at(*width, *height, pattern, off_x, off_y) {
                            // and no extra cells outside the pattern region
                            if self.no_extra_outside(*width, *height, off_x, off_y) {
                                return true;
                            }
                        }
                    }
                }
                false
            }
        }
    }

    fn matches_shaped_at(
        &self,
        w: usize,
        h: usize,
        pattern: &[Option<BlockId>],
        off_x: usize,
        off_y: usize,
    ) -> bool {
        for py in 0..h {
            for px in 0..w {
                let want = pattern[py * w + px];
                let got = self.get(off_x + px, off_y + py);
                if want != got {
                    return false;
                }
            }
        }
        true
    }

    fn no_extra_outside(&self, w: usize, h: usize, off_x: usize, off_y: usize) -> bool {
        for y in 0..self.size {
            for x in 0..self.size {
                let inside = x >= off_x && x < off_x + w && y >= off_y && y < off_y + h;
                if !inside && self.get(x, y).is_some() {
                    return false;
                }
            }
        }
        true
    }

    /// If `recipe` matches, produce output; **caller** removes ingredients (see `consume`).
    pub fn output(&self, recipe: &Recipe) -> Option<ItemStack> {
        self.matches(recipe).then(|| recipe.result())
    }

    /// Consume one set of ingredients from the grid for `recipe` (shaped removes the matched
    /// cells; shapeless removes one of each ingredient). No-op if it doesn't match.
    pub fn consume(&mut self, recipe: &Recipe) -> bool {
        if !self.matches(recipe) {
            return false;
        }
        match recipe {
            Recipe::Shaped {
                width,
                height,
                pattern,
                ..
            } => {
                // remove matched cells wherever they are (find offset again)
                for off_y in 0..=(self.size - height) {
                    for off_x in 0..=(self.size - width) {
                        if self.matches_shaped_at(*width, *height, pattern, off_x, off_y)
                            && self.no_extra_outside(*width, *height, off_x, off_y)
                        {
                            for py in 0..*height {
                                for px in 0..*width {
                                    if pattern[py * width + px].is_some() {
                                        self.set(off_x + px, off_y + py, None);
                                    }
                                }
                            }
                            return true;
                        }
                    }
                }
                false
            }
            Recipe::Shapeless { ingredients, .. } => {
                // remove one of each ingredient
                for &ing in ingredients {
                    for cell in &mut self.cells {
                        if *cell == Some(ing) {
                            *cell = None;
                            break;
                        }
                    }
                }
                true
            }
        }
    }

    /// `output` + `consume`. Returns produced stack.
    pub fn craft(&mut self, recipe: &Recipe) -> Option<ItemStack> {
        let out = self.output(recipe)?;
        self.consume(recipe);
        Some(out)
    }
}

/// A small recipe book.
#[derive(Default, Clone, Debug)]
pub struct RecipeBook {
    recipes: Vec<Recipe>,
}

impl RecipeBook {
    pub fn new() -> Self {
        Self::default()
    }

    /// A recipe book pre-loaded from a [`crate::world::BlockRegistry`].
    /// Adds simple recipes using the default blocks. (Add custom ones with `add`.)
    pub fn for_registry(registry: &crate::world::BlockRegistry) -> Self {
        let mut b = Self::new();
        let id = |n: &str| registry.id_of(n);

        // 2×2 sand -> glass.
        if let (Some(sand), Some(glass)) = (id("sand"), id("glass")) {
            b.add(Recipe::shaped(2, 2, vec![Some(sand); 4], glass, 1));
        }
        // 2 dirt + 2 gravel -> stone.
        if let (Some(dirt), Some(gravel), Some(stone)) = (id("dirt"), id("gravel"), id("stone")) {
            b.add(Recipe::shapeless(
                vec![dirt, dirt, gravel, gravel],
                stone,
                1,
            ));
        }
        // dirt + leaves -> grass.
        if let (Some(dirt), Some(leaves), Some(grass)) = (id("dirt"), id("leaves"), id("grass")) {
            b.add(Recipe::shapeless(vec![dirt, leaves], grass, 1));
        }
        b
    }

    pub fn add(&mut self, recipe: Recipe) {
        self.recipes.push(recipe);
    }
    pub fn len(&self) -> usize {
        self.recipes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.recipes.is_empty()
    }
    pub fn find_match(&self, grid: &CraftingGrid) -> Option<&Recipe> {
        self.recipes.iter().find(|r| grid.matches(r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: BlockId = 1;
    const B: BlockId = 2;
    const C: BlockId = 3;

    #[test]
    fn shapeless_any_order() {
        let recipe = Recipe::shapeless(vec![A, B], C, 1);
        let mut g = CraftingGrid::new(2);
        g.set(0, 0, Some(A));
        g.set(1, 1, Some(B));
        assert!(g.matches(&recipe));
        // swapped cells
        let mut g2 = CraftingGrid::new(2);
        g2.set(1, 1, Some(A));
        g2.set(0, 0, Some(B));
        assert!(g2.matches(&recipe));
        // wrong ingredient
        let mut g3 = CraftingGrid::new(2);
        g3.set(0, 0, Some(A));
        g3.set(1, 1, Some(C));
        assert!(!g3.matches(&recipe));
    }

    #[test]
    fn shapeless_extra_cell_fails() {
        let recipe = Recipe::shapeless(vec![A, B], C, 1);
        let mut g = CraftingGrid::new(2);
        g.set(0, 0, Some(A));
        g.set(1, 1, Some(B));
        g.set(0, 1, Some(A)); // extra
        assert!(!g.matches(&recipe));
    }

    #[test]
    fn shaped_exact_pattern() {
        // 2x2 of A -> C
        let recipe = Recipe::shaped(2, 2, vec![Some(A), Some(A), Some(A), Some(A)], C, 1);
        let mut g = CraftingGrid::new(2);
        for x in 0..2 {
            for y in 0..2 {
                g.set(x, y, Some(A));
            }
        }
        assert!(g.matches(&recipe));
        assert_eq!(g.output(&recipe), Some(ItemStack::one(C)));
        // missing one
        let mut g2 = CraftingGrid::new(2);
        g2.set(0, 0, Some(A));
        g2.set(1, 0, Some(A));
        g2.set(0, 1, Some(A));
        assert!(!g2.matches(&recipe));
    }

    #[test]
    fn shaped_with_none_cells() {
        // L-shape
        let recipe = Recipe::shaped(2, 2, vec![Some(A), None, Some(A), Some(A)], C, 1);
        let mut g = CraftingGrid::new(2);
        g.set(0, 0, Some(A));
        g.set(0, 1, Some(A));
        g.set(1, 1, Some(A));
        assert!(g.matches(&recipe));
        g.set(1, 0, Some(A)); // extra where None required
        assert!(!g.matches(&recipe));
    }

    #[test]
    fn shaped_offset_in_big_grid() {
        let recipe = Recipe::shaped(1, 1, vec![Some(A)], C, 1);
        let mut g = CraftingGrid::new(3);
        g.set(2, 2, Some(A));
        assert!(g.matches(&recipe));
    }

    #[test]
    fn craft_consumes_and_returns() {
        let recipe = Recipe::shapeless(vec![A, A], B, 1); // 2 A -> B
        let mut g = CraftingGrid::new(2);
        g.set(0, 0, Some(A));
        g.set(1, 1, Some(A));
        let out = g.craft(&recipe).unwrap();
        assert_eq!(out, ItemStack::one(B));
        assert!(g.is_empty(), "ingredients consumed");
    }

    #[test]
    fn shaped_consume_clears_matched() {
        let recipe = Recipe::shaped(2, 1, vec![Some(A), Some(A)], B, 1);
        let mut g = CraftingGrid::new(2);
        g.set(0, 0, Some(A));
        g.set(1, 0, Some(A));
        assert!(g.craft(&recipe).is_some());
        assert!(g.is_empty());
    }

    #[test]
    fn recipe_book_find_match() {
        let mut book = RecipeBook::new();
        book.add(Recipe::shapeless(vec![A], B, 1));
        let mut g = CraftingGrid::new(1);
        g.set(0, 0, Some(A));
        assert!(book.find_match(&g).is_some());
        assert!(book.find_match(&CraftingGrid::new(1)).is_none());
    }

    #[test]
    fn empty_grid_no_match() {
        let recipe = Recipe::shapeless(vec![A], B, 1);
        assert!(!CraftingGrid::new(2).matches(&recipe));
    }

    #[test]
    fn registry_recipes_are_craftable() {
        use crate::world::BlockRegistry;
        let r = BlockRegistry::with_defaults();
        let book = RecipeBook::for_registry(&r);
        assert!(!book.is_empty());

        let sand = r.id_of("sand").unwrap();
        let glass = r.id_of("glass").unwrap();
        let mut g = CraftingGrid::new(2);
        for x in 0..2 {
            for y in 0..2 {
                g.set(x, y, Some(sand));
            }
        }
        assert_eq!(
            book.find_match(&g).map(|recipe| recipe.result()),
            Some(ItemStack::one(glass))
        );
    }
}
