//! **Procedural texture atlas.** No external image files, no `image` dependency.
//!
//! We generate a small RGBA8 atlas in memory: one `TILE_SIZE`×`TILE_SIZE` tile per
//! `tile::*` constant, filled from a base color with subtle deterministic pixel variation
//! (and an outline on some tiles). Tiles are referenced by index in `Block::tiles`.
//! NEAREST filtering. Rendered sRGB (`Rgba8UnormSrgb`).

use crate::world::BlockRegistry;

/// Texels per tile edge.
pub const TILE_SIZE: u32 = 16;
/// Tiles per atlas row.
pub const TILES_PER_ROW: u32 = 8;

/// Atlas tile indices. Keep in sync with `BlockRegistry::with_defaults`.
pub mod tile {
    pub const EMPTY: u16 = 0;
    pub const STONE: u16 = 1;
    pub const DIRT: u16 = 2;
    pub const GRASS_TOP: u16 = 3;
    pub const GRASS_SIDE: u16 = 4;
    pub const SAND: u16 = 5;
    pub const GRAVEL: u16 = 6;
    pub const BEDROCK: u16 = 7;
    pub const WOOD: u16 = 8;
    pub const LEAVES: u16 = 9;
    pub const GLASS: u16 = 10;
    pub const WATER: u16 = 11;
    /// total tiles allocated in the atlas
    pub const COUNT: u16 = 16;
}

/// Base linear-ish color per tile (indexed by `tile::*`).
fn tile_color(t: u16) -> [f32; 3] {
    match t {
        tile::STONE => [0.5, 0.5, 0.5],
        tile::DIRT => [0.45, 0.32, 0.22],
        tile::GRASS_TOP => [0.36, 0.55, 0.28],
        tile::GRASS_SIDE => [0.42, 0.40, 0.24],
        tile::SAND => [0.82, 0.78, 0.55],
        tile::GRAVEL => [0.45, 0.43, 0.42],
        tile::BEDROCK => [0.1, 0.1, 0.1],
        tile::WOOD => [0.4, 0.28, 0.16],
        tile::LEAVES => [0.25, 0.45, 0.2],
        tile::GLASS => [0.8, 0.9, 0.95],
        tile::WATER => [0.2, 0.4, 0.8],
        _ => [1.0, 0.0, 1.0], // magenta = missing texture
    }
}

/// A built atlas ready for upload.
pub struct Atlas {
    /// RGBA8, `width*height*4`, row-major, top-left origin.
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

fn tile_px(tile_idx: u16, local_x: u32, local_y: u32) -> [u8; 4] {
    let base = tile_color(tile_idx);
    // deterministic subtle variation per texel
    let n = hash3(tile_idx as u32, local_x, local_y);
    let var = (n - 0.5) * 0.08; // +/-4%
    let shade = 1.0 + var;
    let mut rgba = [
        to_u8(base[0] * shade),
        to_u8(base[1] * shade),
        to_u8(base[2] * shade),
        255,
    ];

    match tile_idx {
        // glass: transparent body + opaque border
        tile::GLASS => {
            let border = local_x == 0
                || local_y == 0
                || local_x == TILE_SIZE - 1
                || local_y == TILE_SIZE - 1;
            rgba[3] = if border { 255 } else { 90 };
        }
        // water: semi-transparent
        tile::WATER => rgba[3] = 150,
        // leaves: speckled holes
        tile::LEAVES => {
            if hash3(tile_idx as u32 + 99, local_x, local_y) < 0.18 {
                rgba[3] = 0;
            }
        }
        // wood: vertical grain
        tile::WOOD => {
            let grain = (local_x + (local_y / 4)).is_multiple_of(4) as i32 as f32 * -0.08;
            rgba[0] = to_u8(base[0] * (1.0 + grain));
            rgba[1] = to_u8(base[1] * (1.0 + grain));
            rgba[2] = to_u8(base[2] * (1.0 + grain));
        }
        _ => {}
    }
    rgba
}

/// Build the procedural atlas. (`registry` is accepted for future per-block tiles; tiles
/// currently use built-in colors.)
pub fn build_atlas(_registry: &BlockRegistry) -> Atlas {
    let cols = TILES_PER_ROW;
    let count = tile::COUNT as u32;
    let rows = count.div_ceil(cols);
    let width = cols * TILE_SIZE;
    let height = rows * TILE_SIZE;
    let mut data = vec![0u8; (width * height * 4) as usize];

    for t in 0..tile::COUNT {
        let t32 = t as u32;
        let tile_col = (t32 % cols) * TILE_SIZE;
        let tile_row = (t32 / cols) * TILE_SIZE;
        for py in 0..TILE_SIZE {
            for px in 0..TILE_SIZE {
                let rgba = tile_px(t, px, py);
                let x = tile_col + px;
                let y = tile_row + py;
                let i = ((y * width + x) * 4) as usize;
                data[i..i + 4].copy_from_slice(&rgba);
            }
        }
    }

    Atlas {
        data,
        width,
        height,
    }
}

/// UV rect `(u0, v0, u1, v1)` for a tile index, in atlas `[0,1]`. `v0` top, `v1` bottom.
pub fn tile_uv(tile_idx: u16) -> [f32; 4] {
    let cols = TILES_PER_ROW;
    let rows = (tile::COUNT as u32).div_ceil(cols);
    let idx = tile_idx as u32;
    let cx = (idx % cols) as f32;
    let cy = (idx / cols) as f32;
    let w = cols as f32;
    let h = rows as f32;
    let du = 1.0 / w;
    let dv = 1.0 / h;
    // inset half-texel to avoid bleeding at edges
    let inset_u = 0.5 / (w * TILE_SIZE as f32);
    let inset_v = 0.5 / (h * TILE_SIZE as f32);
    [
        cx * du + inset_u,
        cy * dv + inset_v,
        (cx + 1.0) * du - inset_u,
        (cy + 1.0) * dv - inset_v,
    ]
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn hash3(a: u32, b: u32, c: u32) -> f32 {
    let mut h =
        a.wrapping_mul(0x9E37_79B9) ^ b.wrapping_mul(0x85EB_CA6B) ^ c.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    (h & 0xFF_FFFF) as f32 / 16_777_216.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_size_and_nonempty() {
        let r = BlockRegistry::with_defaults();
        let a = build_atlas(&r);
        assert!(a.width > 0 && a.height > 0);
        assert_eq!(a.data.len() as u32, a.width * a.height * 4);
        assert!(a.data.iter().any(|&b| b != 0));
    }

    #[test]
    fn tile_uv_within_unit_and_ordered() {
        for t in 0..tile::COUNT {
            let [u0, v0, u1, v1] = tile_uv(t);
            assert!((0.0..=1.0).contains(&u0) && (0.0..=1.0).contains(&v0));
            assert!((0.0..=1.0).contains(&u1) && (0.0..=1.0).contains(&v1));
            assert!(u0 < u1 && v0 < v1, "tile {t}: {u0},{v0},{u1},{v1}");
        }
    }

    #[test]
    fn distinct_tiles_distinct_uv() {
        assert_ne!(tile_uv(tile::STONE), tile_uv(tile::DIRT));
        assert_ne!(tile_uv(tile::GRASS_TOP), tile_uv(tile::GRASS_SIDE));
    }

    #[test]
    fn glass_and_water_have_alpha() {
        let r = BlockRegistry::with_defaults();
        let a = build_atlas(&r);
        // find any non-255 alpha texel
        assert!(a.data.as_chunks::<4>().0.iter().any(|p| p[3] != 255));
    }

    #[test]
    fn known_tile_colors_present() {
        // stone tile ~gray, grass_top ~green-ish, dirt ~brown; just sanity
        assert!(tile_color(tile::STONE)[0] > 0.4);
        assert!(tile_color(tile::GRASS_TOP)[1] > tile_color(tile::GRASS_TOP)[0]);
        assert!(tile_color(tile::DIRT)[0] > tile_color(tile::DIRT)[2]);
    }
}
