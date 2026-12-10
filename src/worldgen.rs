//! Procedural terrain. **Deterministic**: same `seed` + same `ChunkPos` -> same `Chunk`,
//! with no global state. No GPU.
//!
//! Simple 2D **value noise + fractal Brownian motion** for a heightmap; columns are filled
//! solid below `height`, with grass on top, dirt just under it, stone below, bedrock at `y=0`.
//! Valleys below [`SEA_LEVEL`] are filled with source water. No caves/trees yet — those can
//! layer on top later without changing this contract.

use crate::world::liquid::LIQUID_SOURCE;
use crate::world::{AIR, BlockId, BlockRegistry, CHUNK_SIZE, Chunk, ChunkPos};

/// Base surface height (in blocks).
pub const BASE_HEIGHT: i32 = 48;
/// Terrain amplitude around `BASE_HEIGHT`.
pub const HEIGHT_AMPLITUDE: f32 = 14.0;
/// Noise scale: larger = smoother hills.
pub const NOISE_SCALE: f32 = 48.0;
/// FBM octaves.
pub const OCTAVES: u32 = 4;
/// Water fills every air cell below this world height. Low valleys become lakes/sea.
pub const SEA_LEVEL: i32 = 43;

// ---------------------------------------------------------------------------
// Deterministic value noise
// ---------------------------------------------------------------------------

/// Hash an integer lattice point + seed to `[0,1)`. Deterministic, platform-independent.
fn hash2(x: i32, z: i32, seed: u64) -> f32 {
    // integer mixing (SplitMix64-style)
    let mut h = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (z as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 32;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 29;
    // top 24 bits -> [0,1)
    ((h >> 40) & 0xFF_FFFF) as f32 / 16_777_216.0
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Smooth value noise at `(x, z)`. Returns `[0,1)`.
fn value_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let x0 = x.floor() as i32;
    let z0 = z.floor() as i32;
    let fx = smoothstep(x - x0 as f32);
    let fz = smoothstep(z - z0 as f32);

    let n00 = hash2(x0, z0, seed);
    let n10 = hash2(x0 + 1, z0, seed);
    let n01 = hash2(x0, z0 + 1, seed);
    let n11 = hash2(x0 + 1, z0 + 1, seed);

    let nx0 = lerp(n00, n10, fx);
    let nx1 = lerp(n01, n11, fx);
    lerp(nx0, nx1, fz)
}

/// Fractal Brownian motion: sum of octaves, normalized to `[0,1)`.
fn fbm(x: f32, z: f32, seed: u64) -> f32 {
    let mut total = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for octave in 0..OCTAVES {
        // offset seed per octave so octaves aren't correlated
        total += amp
            * value_noise_2d(
                x * freq,
                z * freq,
                seed.wrapping_add(octave as u64 * 0x9E37),
            );
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    total / norm
}

// ---------------------------------------------------------------------------
// Terrain
// ---------------------------------------------------------------------------

/// World-space surface height at `(world_x, world_z)`. Deterministic.
pub fn terrain_height(world_x: i32, world_z: i32, seed: u64) -> i32 {
    let nx = world_x as f32 / NOISE_SCALE;
    let nz = world_z as f32 / NOISE_SCALE;
    let h = BASE_HEIGHT as f32 + (fbm(nx, nz, seed) - 0.5) * 2.0 * HEIGHT_AMPLITUDE;
    h.round() as i32
}

fn pick(name: &str, registry: &BlockRegistry) -> BlockId {
    registry.id_of(name).unwrap_or(AIR)
}

/// Generate a full 16³ chunk at `chunk_pos` for `seed`.
pub fn generate_chunk(chunk_pos: ChunkPos, seed: u64, registry: &BlockRegistry) -> Chunk {
    let origin = chunk_pos.origin_block();
    let stone = pick("stone", registry);
    let dirt = pick("dirt", registry);
    let grass = pick("grass", registry);
    let bedrock = pick("bedrock", registry);
    let water = pick("water", registry);
    let size = CHUNK_SIZE as i32;

    let mut chunk = Chunk::new();

    for lz in 0..CHUNK_SIZE {
        for lx in 0..CHUNK_SIZE {
            let world_x = origin.x + lx as i32;
            let world_z = origin.z + lz as i32;
            let height = terrain_height(world_x, world_z, seed);

            for ly in 0..CHUNK_SIZE {
                let world_y = origin.y + ly as i32;
                let block = column_block(world_y, height, stone, dirt, grass, bedrock);
                if block != AIR {
                    chunk.set_block(lx, ly, lz, block);
                } else if world_y < SEA_LEVEL {
                    // Below sea level and above the terrain: source water (stable).
                    chunk.set_block(lx, ly, lz, water);
                    chunk.set_liquid(lx, ly, lz, LIQUID_SOURCE);
                }
            }
        }
    }

    // If this chunk is entirely above terrain it stays empty; entirely below stays solid.
    let _ = size;
    chunk
}

fn column_block(
    world_y: i32,
    height: i32,
    stone: BlockId,
    dirt: BlockId,
    grass: BlockId,
    bedrock: BlockId,
) -> BlockId {
    if world_y >= height {
        AIR
    } else if world_y == 0 {
        bedrock
    } else if world_y == height - 1 {
        grass // top
    } else if world_y >= height - 3 {
        dirt
    } else {
        stone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reg() -> BlockRegistry {
        BlockRegistry::with_defaults()
    }

    #[test]
    fn deterministic_same_seed_same_output() {
        let r = reg();
        let p = ChunkPos::new(1, 0, -2);
        let a = generate_chunk(p, 12345, &r);
        let b = generate_chunk(p, 12345, &r);
        assert_eq!(a, b);
    }

    #[test]
    fn different_seed_different_terrain() {
        let r = reg();
        // terrain height differs between seeds somewhere
        let mut any_height_diff = false;
        for x in 0..64 {
            if terrain_height(x, x * 3, 1) != terrain_height(x, x * 3, 2) {
                any_height_diff = true;
            }
        }
        assert!(
            any_height_diff,
            "different seeds should change terrain height"
        );

        // and chunk contents differ on surface chunks (scan a few; not every chunk differs)
        let mut any_chunk_diff = false;
        for x in 0..4 {
            for z in 0..4 {
                let p = ChunkPos::new(x, 2, z); // world y 32..47, where the ~48 surface lives
                if generate_chunk(p, 1, &r) != generate_chunk(p, 2, &r) {
                    any_chunk_diff = true;
                }
            }
        }
        assert!(
            any_chunk_diff,
            "different seeds should produce different surface terrain"
        );
    }

    #[test]
    fn terrain_height_is_deterministic_and_bounded() {
        for x in -100..100 {
            let h1 = terrain_height(x, x * 3, 99);
            let h2 = terrain_height(x, x * 3, 99);
            assert_eq!(h1, h2);
            // within a sane band
            assert!(
                (BASE_HEIGHT - 100..=BASE_HEIGHT + 100).contains(&h1),
                "height {h1} out of band"
            );
        }
    }

    #[test]
    fn value_noise_in_unit_range() {
        for i in 0..1000 {
            let v = value_noise_2d(i as f32 * 0.13, i as f32 * 0.07, 5);
            assert!((0.0..1.0).contains(&v), "value noise {v} out of [0,1)");
        }
    }

    #[test]
    fn fbm_in_unit_range() {
        for i in 0..1000 {
            let v = fbm(i as f32 * 0.01, i as f32 * 0.013, 5);
            assert!((0.0..1.0).contains(&v), "fbm {v} out of [0,1)");
        }
    }

    #[test]
    fn chunk_at_sea_floor_has_bedrock_at_world_y0() {
        // chunk containing world y=0
        let r = reg();
        let c = generate_chunk(ChunkPos::new(0, 0, 0), 7, &r);
        let bedrock = r.id_of("bedrock").unwrap();
        // bottom layer (ly=0 => world_y=0) should be bedrock where solid
        let mut saw_bedrock = false;
        for lz in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                if c.get_block(lx, 0, lz) == bedrock {
                    saw_bedrock = true;
                }
            }
        }
        assert!(saw_bedrock, "world y=0 layer should contain bedrock");
    }

    #[test]
    fn high_chunk_above_terrain_is_empty() {
        let r = reg();
        // far above any terrain
        let c = generate_chunk(ChunkPos::new(0, 100, 0), 7, &r);
        assert!(c.is_empty());
    }

    #[test]
    fn grass_on_top_dirt_then_stone() {
        let r = reg();
        let grass = r.id_of("grass").unwrap();
        let dirt = r.id_of("dirt").unwrap();
        let stone = r.id_of("stone").unwrap();
        // find a column with a surface in this chunk and check layering
        let p = ChunkPos::new(0, 2, 0); // world y 32..47 -> contains the ~48 surface
        let c = generate_chunk(p, 123, &r);
        let origin = p.origin_block();

        // scan columns; find one where topmost solid is grass
        let mut verified = false;
        'cols: for lz in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                let world_x = origin.x + lx as i32;
                let world_z = origin.z + lz as i32;
                let height = terrain_height(world_x, world_z, 123);
                let top_ly = height - 1 - origin.y;
                // top block within this chunk?
                if (0..CHUNK_SIZE as i32).contains(&top_ly) {
                    let ly = top_ly as usize;
                    assert_eq!(c.get_block(lx, ly, lz), grass, "top should be grass");
                    verified = true;
                    break 'cols;
                }
            }
        }
        assert!(verified, "no surface column found in chunk");

        // grass top (h-1), dirt (h-2,h-3), stone (<=h-4) — check via column_block unit
        assert_eq!(column_block(40, 50, stone, dirt, grass, 0), stone); // deep
        assert_eq!(column_block(46, 50, stone, dirt, grass, 0), stone); // height-4
        assert_eq!(column_block(47, 50, stone, dirt, grass, 0), dirt); // height-3
        assert_eq!(column_block(48, 50, stone, dirt, grass, 0), dirt); // height-2
        assert_eq!(column_block(49, 50, stone, dirt, grass, 0), grass); // height-1
        assert_eq!(column_block(50, 50, stone, dirt, grass, 0), AIR); // >= height
    }

    #[test]
    fn chunk_layout_matches_terrain_height() {
        let r = reg();
        let p = ChunkPos::new(2, 0, 3);
        let c = generate_chunk(p, 555, &r);
        let origin = p.origin_block();
        let water = r.id_of("water").unwrap();
        // a column: solid below height, then water up to sea level, then air
        let lx = 4;
        let lz = 9;
        let height = terrain_height(origin.x + lx as i32, origin.z + lz as i32, 555);
        for ly in 0..CHUNK_SIZE {
            let world_y = origin.y + ly as i32;
            let block = c.get_block(lx, ly, lz);
            if world_y < height {
                assert_ne!(
                    block, AIR,
                    "solid below height at y={world_y} height={height}"
                );
            } else if world_y < SEA_LEVEL {
                assert_eq!(
                    block, water,
                    "water above terrain below sea level at y={world_y} height={height}"
                );
                assert_eq!(c.get_liquid(lx, ly, lz), LIQUID_SOURCE);
            } else {
                assert_eq!(
                    block, AIR,
                    "air above sea level at y={world_y} height={height}"
                );
            }
        }
    }

    #[test]
    fn valleys_below_sea_level_are_filled_with_source_water() {
        let r = reg();
        let water = r.id_of("water").unwrap();
        let seed = 123;
        // World y 32..47 straddles the sea; scan a few chunks to find a valley.
        let mut found = None;
        'search: for cz in 0..4 {
            for cx in 0..4 {
                let p = ChunkPos::new(cx, 2, cz);
                let c = generate_chunk(p, seed, &r);
                let origin = p.origin_block();
                for lz in 0..CHUNK_SIZE {
                    for lx in 0..CHUNK_SIZE {
                        let height =
                            terrain_height(origin.x + lx as i32, origin.z + lz as i32, seed);
                        if height < SEA_LEVEL {
                            found = Some((p, c));
                            break 'search;
                        }
                    }
                }
            }
        }
        let (p, c) = found.expect("expected at least one low valley near the origin");
        let origin = p.origin_block();

        let mut saw_water = false;
        for lz in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                let height = terrain_height(origin.x + lx as i32, origin.z + lz as i32, seed);
                for ly in 0..CHUNK_SIZE {
                    let world_y = origin.y + ly as i32;
                    if world_y >= height && world_y < SEA_LEVEL {
                        assert_eq!(c.get_block(lx, ly, lz), water);
                        assert_eq!(
                            c.get_liquid(lx, ly, lz),
                            LIQUID_SOURCE,
                            "generated water must be a stable source"
                        );
                        saw_water = true;
                    } else if world_y >= SEA_LEVEL {
                        assert_ne!(c.get_block(lx, ly, lz), water);
                    }
                }
            }
        }
        assert!(saw_water, "low chunk should contain sea water");
    }
}
