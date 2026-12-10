//! Queue-driven liquid flow simulation.
//!
//! This is a small cellular automaton over the voxel [`World`]: liquid flows **down** first, and
//! otherwise spreads **horizontally** with a level one lower than its upstream cell. Sources
//! ([`LIQUID_SOURCE`]) never dry up; flowing cells are kept alive only by a stronger upstream
//! neighbour, so removing a source makes the whole flow recede.
//!
//! Only cells that were explicitly marked (a block was placed/broken) or that changed are
//! processed, so a static ocean costs nothing per frame. The main thread calls [`Fluids::update`]
//! once per frame; the returned positions are the cells that changed and need remeshing.

use std::collections::{HashSet, VecDeque};

use super::block::{AIR, BlockId};
use super::coords::BlockPos;
use super::liquid::{LIQUID_FALLING, LIQUID_FLOW_MAX, LIQUID_SOURCE, NO_LIQUID};
use super::map::World;
use super::registry::BlockRegistry;

/// Seconds between flow passes. Each pass advances the flow front by at most one block, so this
/// is also the time water takes to move one cell (falling or spreading).
pub const FLOW_INTERVAL_SECS: f32 = 0.20;
/// Maximum number of cells processed per pass (keeps one edit from stalling a frame). Cells
/// queued *during* a pass wait for the next pass, so the front moves one step per tick.
pub const CELLS_PER_TICK: usize = 512;

const HORIZONTAL: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const NEIGHBORS6: [(i32, i32, i32); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

/// Liquid flow state: the work queue plus the flow timer.
#[derive(Default)]
pub struct Fluids {
    queue: VecDeque<BlockPos>,
    queued: HashSet<BlockPos>,
    acc: f32,
}

impl Fluids {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark one cell for re-evaluation next flow pass.
    pub fn mark(&mut self, pos: BlockPos) {
        if self.queued.insert(pos) {
            self.queue.push_back(pos);
        }
    }

    /// Queue a cell and any adjacent liquid cells for re-evaluation after a change.
    ///
    /// Crucially, **air neighbours are not queued**: a cell that the liquid is about to flow
    /// into must wait for the next tick, so the flow front advances one block per tick instead
    /// of cascading through the whole reach in a single tick.
    pub fn wake(&mut self, world: &World, registry: &BlockRegistry, pos: BlockPos) {
        self.mark(pos);
        for (dx, dy, dz) in NEIGHBORS6 {
            let n = pos.offset(dx, dy, dz);
            if registry.is_liquid(world.get_block(n)) {
                self.mark(n);
            }
        }
    }

    pub fn is_idle(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn pending(&self) -> usize {
        self.queue.len()
    }

    /// Advance by `dt` seconds. Returns the cells whose block/liquid changed (for remeshing).
    pub fn update(
        &mut self,
        world: &mut World,
        registry: &BlockRegistry,
        dt: f32,
    ) -> Vec<BlockPos> {
        let mut changed = Vec::new();
        if dt > 0.0 {
            self.acc += dt.min(1.0);
        }
        let mut passes = 0;
        while self.acc >= FLOW_INTERVAL_SECS && !self.queue.is_empty() && passes < 8 {
            self.acc -= FLOW_INTERVAL_SECS;
            self.step(world, registry, CELLS_PER_TICK, &mut changed);
            passes += 1;
        }
        if self.queue.is_empty() {
            self.acc = 0.0;
        }
        changed
    }

    /// Process up to `budget` cells that were already queued when this pass started.
    ///
    /// Cells queued *during* the pass (by a cell that spreads/falls) are deliberately left for
    /// the next pass. That makes the liquid front advance at most one block per tick instead of
    /// cascading across the whole reach in a single tick.
    pub fn step(
        &mut self,
        world: &mut World,
        registry: &BlockRegistry,
        budget: usize,
        changed: &mut Vec<BlockPos>,
    ) {
        let batch = self.queue.len().min(budget);
        for _ in 0..batch {
            let Some(pos) = self.queue.pop_front() else {
                break;
            };
            self.queued.remove(&pos);
            self.update_cell(world, registry, pos, changed);
        }
    }

    /// Run passes until the queue is empty (or `max_passes` is reached). **Test/helper only.**
    pub fn settle(
        &mut self,
        world: &mut World,
        registry: &BlockRegistry,
        max_passes: usize,
    ) -> Vec<BlockPos> {
        let mut changed = Vec::new();
        for _ in 0..max_passes {
            if self.queue.is_empty() {
                break;
            }
            self.step(world, registry, CELLS_PER_TICK, &mut changed);
        }
        changed
    }

    fn update_cell(
        &mut self,
        world: &mut World,
        registry: &BlockRegistry,
        pos: BlockPos,
        changed: &mut Vec<BlockPos>,
    ) {
        let block = world.get_block(pos);
        if !registry.is_liquid(block) {
            // An edit queued a non-liquid cell: wake any adjacent liquid so it can flow into the
            // newly opened space. Without this, breaking a block next to water would do nothing
            // until something else touched the source.
            for (dx, dy, dz) in NEIGHBORS6 {
                let n = pos.offset(dx, dy, dz);
                if registry.is_liquid(world.get_block(n)) {
                    self.mark(n);
                }
            }
            return;
        }

        let stored = super::liquid::effective_level(world.get_liquid(pos));
        let above_same = world.get_block(pos.offset(0, 1, 0)) == block;

        // --- 1. Is this cell still supported? ---
        let mut level = stored;
        if stored != LIQUID_SOURCE {
            if above_same {
                // Fed from above: a full waterfall cell.
                if stored != LIQUID_FALLING {
                    self.set_level(world, registry, pos, LIQUID_FALLING, changed);
                }
                level = LIQUID_FALLING;
            } else {
                // Keep flowing only while a stronger upstream cell exists.
                let upstream = upstream_level(world, pos, block);
                let desired = if upstream <= 1 {
                    NO_LIQUID
                } else {
                    (upstream - 1).min(LIQUID_FLOW_MAX)
                };
                if desired == NO_LIQUID {
                    self.remove(world, registry, pos, changed);
                    return;
                }
                if desired != stored {
                    self.set_level(world, registry, pos, desired, changed);
                }
                level = desired;
            }
        }

        // --- 2. Down first. ---
        let below = pos.offset(0, -1, 0);
        let below_block = world.get_block(below);
        if below_block == block {
            // Column continues. Make sure the cell below is marked as a falling cell.
            let below_level = super::liquid::effective_level(world.get_liquid(below));
            if below_level != LIQUID_FALLING && below_level != LIQUID_SOURCE {
                self.set_level(world, registry, below, LIQUID_FALLING, changed);
            }
            return;
        }
        if is_open(world, registry, below, block) {
            self.flow_into(world, registry, below, block, LIQUID_FALLING, changed);
            return;
        }

        // --- 3. Otherwise spread sideways over the solid floor. ---
        let spread = match level {
            LIQUID_SOURCE | LIQUID_FALLING => LIQUID_FLOW_MAX,
            l => l.saturating_sub(1),
        };
        if spread == 0 {
            return;
        }
        for (dx, dz) in HORIZONTAL {
            let neighbor = pos.offset(dx, 0, dz);
            let nb = world.get_block(neighbor);
            if nb == block {
                let nl = super::liquid::effective_level(world.get_liquid(neighbor));
                // Raise an equal/lower flow, but never demote a source or falling cell.
                if nl != LIQUID_SOURCE && nl < spread {
                    self.set_level(world, registry, neighbor, spread, changed);
                }
            } else if is_open(world, registry, neighbor, block) {
                self.flow_into(world, registry, neighbor, block, spread, changed);
            }
        }
    }

    fn set_level(
        &mut self,
        world: &mut World,
        registry: &BlockRegistry,
        pos: BlockPos,
        level: u8,
        changed: &mut Vec<BlockPos>,
    ) {
        if world.get_liquid(pos) == level {
            return;
        }
        if world.set_liquid(pos, level) {
            changed.push(pos);
            self.wake(world, registry, pos);
        }
    }

    fn flow_into(
        &mut self,
        world: &mut World,
        registry: &BlockRegistry,
        pos: BlockPos,
        block: BlockId,
        level: u8,
        changed: &mut Vec<BlockPos>,
    ) {
        if world.get_block(pos) == block
            && super::liquid::effective_level(world.get_liquid(pos)) == level
        {
            return;
        }
        if world.set_block(pos, block) {
            world.set_liquid(pos, level);
            changed.push(pos);
            self.wake(world, registry, pos);
        }
    }

    fn remove(
        &mut self,
        world: &mut World,
        registry: &BlockRegistry,
        pos: BlockPos,
        changed: &mut Vec<BlockPos>,
    ) {
        if world.get_block(pos) == AIR {
            return;
        }
        if world.set_block(pos, AIR) {
            world.set_liquid(pos, NO_LIQUID);
            changed.push(pos);
            self.wake(world, registry, pos);
        }
    }
}

/// The strongest same-liquid neighbour in the four horizontal directions.
fn upstream_level(world: &World, pos: BlockPos, block: BlockId) -> u8 {
    HORIZONTAL
        .iter()
        .filter_map(|&(dx, dz)| {
            let n = pos.offset(dx, 0, dz);
            if world.get_block(n) == block {
                Some(super::liquid::effective_level(world.get_liquid(n)))
            } else {
                None
            }
        })
        .max()
        .unwrap_or(NO_LIQUID)
}

/// Can `block` flow into the cell at `pos`? Air and replaceable non-liquid blocks are open.
fn is_open(world: &World, registry: &BlockRegistry, pos: BlockPos, block: BlockId) -> bool {
    let target = world.get_block(pos);
    if target == block {
        return false;
    }
    target == AIR || registry.get(target).is_some_and(|b| b.replaceable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{CHUNK_SIZE, Chunk, ChunkPos};

    fn registry() -> BlockRegistry {
        BlockRegistry::with_defaults()
    }

    /// One chunk with a solid floor at local y=7.
    fn flat_world(registry: &BlockRegistry) -> World {
        let stone = registry.id_of("stone").unwrap();
        let mut chunk = Chunk::new();
        for z in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                chunk.set_block(x, 7, z, stone);
            }
        }
        let mut world = World::new();
        world.insert_chunk(ChunkPos::ZERO, chunk);
        world
    }

    fn put_source(fluids: &mut Fluids, world: &mut World, registry: &BlockRegistry, pos: BlockPos) {
        let water = registry.id_of("water").unwrap();
        assert!(world.set_block(pos, water));
        assert!(world.set_liquid(pos, LIQUID_SOURCE));
        fluids.wake(world, registry, pos);
    }

    fn settle(fluids: &mut Fluids, world: &mut World, registry: &BlockRegistry) {
        fluids.settle(world, registry, 10_000);
        assert!(fluids.is_idle(), "fluid simulation did not settle");
    }

    fn is_water(world: &World, registry: &BlockRegistry, pos: BlockPos) -> bool {
        let water = registry.id_of("water").unwrap();
        world.get_block(pos) == water
    }

    #[test]
    fn flow_front_advances_one_tick_at_a_time() {
        let r = registry();
        let mut world = flat_world(&r);
        let mut fluids = Fluids::new();
        put_source(&mut fluids, &mut world, &r, BlockPos::new(8, 8, 8));

        // One tick wets only the direct neighbours; cells queued during the tick wait.
        let mut changed = Vec::new();
        fluids.step(&mut world, &r, CELLS_PER_TICK, &mut changed);
        assert_eq!(world.get_liquid(BlockPos::new(9, 8, 8)), 7);
        assert!(
            !is_water(&world, &r, BlockPos::new(10, 8, 8)),
            "water should not reach two cells in a single tick"
        );

        // A second tick advances the front by exactly one more cell.
        fluids.step(&mut world, &r, CELLS_PER_TICK, &mut changed);
        assert_eq!(world.get_liquid(BlockPos::new(10, 8, 8)), 6);
        assert!(!is_water(&world, &r, BlockPos::new(11, 8, 8)));
    }

    #[test]
    fn source_spreads_seven_blocks_and_stops() {
        let r = registry();
        let mut world = flat_world(&r);
        let mut fluids = Fluids::new();
        put_source(&mut fluids, &mut world, &r, BlockPos::new(8, 8, 8));
        settle(&mut fluids, &mut world, &r);

        // Directly next to the source is level 7, then 6, ... down to level 1 at distance 7.
        assert_eq!(world.get_liquid(BlockPos::new(9, 8, 8)), 7);
        assert_eq!(world.get_liquid(BlockPos::new(10, 8, 8)), 6);
        assert_eq!(world.get_liquid(BlockPos::new(15, 8, 8)), 1);
        // Distance 8 is out of reach.
        assert!(!is_water(&world, &r, BlockPos::new(0, 8, 8)));
        // And water does not climb.
        assert!(!is_water(&world, &r, BlockPos::new(8, 9, 8)));
        // The source itself stays a source.
        assert_eq!(world.get_liquid(BlockPos::new(8, 8, 8)), LIQUID_SOURCE);
    }

    #[test]
    fn water_falls_down_and_pools() {
        let r = registry();
        let mut world = flat_world(&r);
        let mut fluids = Fluids::new();
        put_source(&mut fluids, &mut world, &r, BlockPos::new(8, 15, 8));
        settle(&mut fluids, &mut world, &r);

        // The column below the source is falling...
        assert!(is_water(&world, &r, BlockPos::new(8, 14, 8)));
        assert_eq!(world.get_liquid(BlockPos::new(8, 14, 8)), LIQUID_FALLING);
        assert!(is_water(&world, &r, BlockPos::new(8, 8, 8)));
        // ...and it pools sideways when it hits the floor.
        assert!(is_water(&world, &r, BlockPos::new(9, 8, 8)));
        assert_eq!(world.get_liquid(BlockPos::new(9, 8, 8)), 7);
    }

    #[test]
    fn removing_source_drains_the_flow() {
        let r = registry();
        let mut world = flat_world(&r);
        let mut fluids = Fluids::new();
        let source = BlockPos::new(8, 8, 8);
        put_source(&mut fluids, &mut world, &r, source);
        settle(&mut fluids, &mut world, &r);
        assert!(is_water(&world, &r, BlockPos::new(15, 8, 8)));

        // Break the source: every flowing cell must recede.
        assert!(world.set_block(source, AIR));
        assert!(world.set_liquid(source, NO_LIQUID));
        fluids.wake(&world, &r, source);
        settle(&mut fluids, &mut world, &r);

        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    assert!(
                        !is_water(&world, &r, BlockPos::new(x as i32, y as i32, z as i32)),
                        "water left at {x},{y},{z}"
                    );
                }
            }
        }
    }

    #[test]
    fn flowing_water_fills_a_hole() {
        let r = registry();
        let mut world = flat_world(&r);
        let water = r.id_of("water").unwrap();
        // A source pool on the floor to the left of a one-block hole.
        for x in 4..8 {
            for z in 6..11 {
                let p = BlockPos::new(x, 8, z);
                assert!(world.set_block(p, water));
                assert!(world.set_liquid(p, LIQUID_SOURCE));
            }
        }
        // Let the pool flow up to the hole site first (as it would in play).
        let mut fluids = Fluids::new();
        fluids.wake(&world, &r, BlockPos::new(7, 8, 8));
        settle(&mut fluids, &mut world, &r);
        assert!(is_water(&world, &r, BlockPos::new(8, 8, 8)));

        // Dig a hole next to the pool; adjacent water must fall into it.
        let hole = BlockPos::new(8, 7, 8);
        assert!(world.set_block(hole, AIR));
        fluids.wake(&world, &r, hole);
        settle(&mut fluids, &mut world, &r);

        assert!(is_water(&world, &r, hole), "water should fill the hole");
        assert_eq!(world.get_liquid(hole), LIQUID_FALLING);
    }

    #[test]
    fn static_sources_are_queued_but_do_not_churn() {
        let r = registry();
        let mut world = flat_world(&r);
        let water = r.id_of("water").unwrap();
        let p = BlockPos::new(8, 8, 8);
        assert!(world.set_block(p, water));
        assert!(world.set_liquid(p, LIQUID_SOURCE));
        let mut fluids = Fluids::new();
        fluids.mark(p);
        settle(&mut fluids, &mut world, &r);
        // A lone source with nothing to flow into settles to an idle queue.
        assert!(fluids.is_idle());
    }
}
