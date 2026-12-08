//! **Procedural texture atlas.** No external image files, no `image` dependency.
//!
//! We generate a small RGBA8 atlas in memory: one `TILE_SIZE`×`TILE_SIZE` tile per
//! `tile::*` constant. Each tile is drawn from a base color plus deterministic,
//! hand-tuned patterns (grain, pebbles, cracks, bark, leaves, glass, waves) so blocks read
//! as materials rather than flat noise. Tiles are referenced by index in `Block::tiles`.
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
    /// Bark / log side.
    pub const WOOD: u16 = 8;
    pub const LEAVES: u16 = 9;
    pub const GLASS: u16 = 10;
    pub const WATER: u16 = 11;
    /// Log end-grain (rings), used for the top/bottom of wooden blocks.
    pub const WOOD_TOP: u16 = 12;
    /// total tiles allocated in the atlas
    pub const COUNT: u16 = 13;
}

/// Base linear-ish color per tile (indexed by `tile::*`).
fn tile_color(t: u16) -> [f32; 3] {
    match t {
        tile::STONE => [0.5, 0.5, 0.52],
        tile::DIRT => [0.43, 0.30, 0.20],
        tile::GRASS_TOP => [0.33, 0.55, 0.24],
        tile::GRASS_SIDE => [0.40, 0.39, 0.23],
        tile::SAND => [0.83, 0.78, 0.55],
        tile::GRAVEL => [0.45, 0.44, 0.43],
        tile::BEDROCK => [0.12, 0.12, 0.13],
        tile::WOOD => [0.38, 0.25, 0.14],
        tile::WOOD_TOP => [0.44, 0.30, 0.17],
        tile::LEAVES => [0.25, 0.46, 0.20],
        tile::GLASS => [0.80, 0.91, 0.98],
        tile::WATER => [0.16, 0.38, 0.74],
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

/// Color of one texel of `tile_idx`. Alpha is straight (non-premultiplied).
fn tile_px(tile_idx: u16, x: u32, y: u32) -> [u8; 4] {
    let n = hash3(tile_idx as u32, x, y);
    let [r, g, b, a] = match tile_idx {
        tile::STONE => stone_px(x, y, n),
        tile::DIRT => dirt_px(x, y, n),
        tile::GRASS_TOP => grass_top_px(x, y, n),
        tile::GRASS_SIDE => grass_side_px(x, y, n),
        tile::SAND => sand_px(x, y, n),
        tile::GRAVEL => gravel_px(x, y, n),
        tile::BEDROCK => bedrock_px(x, y, n),
        tile::WOOD => bark_px(x, y, n),
        tile::WOOD_TOP => wood_top_px(x, y, n),
        tile::LEAVES => leaves_px(x, y, n),
        tile::GLASS => glass_px(x, y),
        tile::WATER => water_px(x, y, n),
        _ => {
            let base = tile_color(tile_idx);
            let v = 1.0 + (n - 0.5) * 0.08;
            [base[0] * v, base[1] * v, base[2] * v, 1.0]
        }
    };
    [to_u8(r), to_u8(g), to_u8(b), to_u8(a)]
}

fn stone_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    // Mottled gray with a few darker cracks and lighter flecks.
    let coarse = hash3(100, x / 4, y / 4);
    let v = 0.50 + (n - 0.5) * 0.10 + (coarse - 0.5) * 0.06;
    let mut c = [v, v, v + 0.015];
    if hash3(101, x / 2, y / 2) < 0.10 {
        c = shade(c, 0.78);
    }
    if n > 0.965 {
        c = shade(c, 1.10);
    }
    // A shallow diagonal crack.
    if (x + y * 3).is_multiple_of(17) {
        c = shade(c, 0.84);
    }
    [c[0], c[1], c[2], 1.0]
}

fn dirt_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    let v = (n - 0.5) * 0.14;
    let clump = hash3(201, x / 2, y / 2);
    let c = if clump < 0.12 {
        // pebble / root
        [0.29, 0.19, 0.11]
    } else if clump > 0.90 {
        // lighter clod
        [0.53, 0.39, 0.26]
    } else {
        [0.43 + v, 0.30 + v, 0.20 + v * 0.8]
    };
    [c[0], c[1], c[2], 1.0]
}

fn grass_top_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    let v = (n - 0.5) * 0.16;
    let blade = hash3(301, x / 2, y);
    let mut c = [0.30 + v, 0.54 + v, 0.23 + v * 0.7];
    if blade < 0.14 {
        c = shade(c, 0.80);
    } else if n > 0.94 {
        c = [0.42, 0.67, 0.29];
    }
    [c[0], c[1], c[2], 1.0]
}

fn grass_side_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    // Grass overhangs a dirt body with a ragged top edge.
    let depth = 3 + (hash3(401, x, 0) * 3.0) as u32; // 3..=5 texels
    let v = (n - 0.5) * 0.12;
    let c = if y < depth {
        [0.29 + v, 0.53 + v, 0.22 + v * 0.7]
    } else if y == depth {
        // shaded transition
        [0.23, 0.37, 0.15]
    } else {
        let clump = hash3(402, x / 2, y / 2);
        if clump < 0.12 {
            [0.29, 0.19, 0.11]
        } else {
            [0.43 + v, 0.30 + v, 0.20 + v * 0.8]
        }
    };
    [c[0], c[1], c[2], 1.0]
}

fn sand_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    let ripple = ((x as f32 * 0.7 + y as f32 * 2.1).sin() * 0.5 + 0.5) * 0.035;
    let v = (n - 0.5) * 0.07 - ripple;
    let mut c = [0.84 + v, 0.79 + v, 0.56 + v * 0.6];
    if n > 0.975 {
        c = shade(c, 0.90);
    }
    [c[0], c[1], c[2], 1.0]
}

fn gravel_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    // 4×4 pebble cells with darker gaps and a lit top-left corner.
    let h = hash3(601, x / 4, y / 4);
    let v = (n - 0.5) * 0.08;
    let base = 0.34 + h * 0.26;
    let mut c = [base + v, base + v, base + v * 0.9 + 0.01];
    if x.is_multiple_of(4) || y.is_multiple_of(4) {
        c = shade(c, 0.72);
    } else if x % 4 == 1 && y % 4 == 1 {
        c = shade(c, 1.14);
    }
    [c[0], c[1], c[2], 1.0]
}

fn bedrock_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    let chunk = hash3(701, x / 3, y / 3);
    let v = (n - 0.5) * 0.04;
    let base = if chunk < 0.28 {
        0.06
    } else if chunk > 0.78 {
        0.21
    } else {
        0.13
    };
    let mut c = [base + v, base + v, base + v + 0.01];
    if (x * 2 + y).is_multiple_of(9) {
        c = shade(c, 0.70);
    }
    [c[0], c[1], c[2], 1.0]
}

fn bark_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    // Vertical bark grooves: variation is primarily per column.
    let grain = hash3(801, x, 0);
    let knot = hash3(802, x / 3, y / 3);
    let v = (grain - 0.5) * 0.16 + (n - 0.5) * 0.05;
    let mut c = [0.38 + v, 0.25 + v * 0.8, 0.14 + v * 0.6];
    if grain < 0.18 {
        c = shade(c, 0.70);
    } else if grain > 0.86 {
        c = shade(c, 1.12);
    }
    if knot > 0.91 {
        c = shade(c, 0.78);
    }
    [c[0], c[1], c[2], 1.0]
}

fn wood_top_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    // Concentric rings around the tile centre, bark ring at the edge.
    let dx = x as f32 - 7.5;
    let dy = y as f32 - 7.5;
    let r = (dx * dx + dy * dy).sqrt();
    let ring = (r * 2.1 + (hash3(901, 0, 0) - 0.5) * 1.4).sin() * 0.5 + 0.5;
    let v = (n - 0.5) * 0.05;
    let mut c = [
        0.44 + ring * 0.07 + v,
        0.30 + ring * 0.05 + v,
        0.17 + ring * 0.03 + v,
    ];
    if r < 1.6 {
        c = shade(c, 0.80);
    }
    if r > 6.8 {
        c = [0.34, 0.22, 0.12];
    }
    [c[0], c[1], c[2], 1.0]
}

fn leaves_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    let cluster = hash3(1001, x / 2, y / 2);
    let v = (n - 0.5) * 0.18;
    let mut c = [
        0.20 + v + cluster * 0.08,
        0.42 + v + cluster * 0.10,
        0.16 + v * 0.6,
    ];
    if cluster > 0.85 {
        c = shade(c, 1.18);
    } else if cluster < 0.16 {
        c = shade(c, 0.78);
    }
    // Irregular gaps so leaves read as foliage, not a solid cube.
    let a = if hash3(1002, x, y) < 0.14 { 0.0 } else { 1.0 };
    [c[0], c[1], c[2], a]
}

fn glass_px(x: u32, y: u32) -> [f32; 4] {
    let border = x == 0 || y == 0 || x == TILE_SIZE - 1 || y == TILE_SIZE - 1;
    let shine = x.abs_diff(y) <= 1 && (3..=12).contains(&x);
    let mut c = [0.78, 0.90, 0.98];
    let a;
    if border {
        c = [0.63, 0.80, 0.92];
        a = 0.88;
    } else if shine {
        a = 0.34;
    } else {
        a = 0.10;
    }
    // Tiny bright corner reflections.
    if (x == 1 && y == 1) || (x == 14 && y == 14) {
        c = [0.96, 0.99, 1.0];
    }
    [c[0], c[1], c[2], a]
}

fn water_px(x: u32, y: u32, n: f32) -> [f32; 4] {
    let phase = hash3(1101, x / 4, 0) * 6.0;
    let wave = (x as f32 * 0.8 + y as f32 * 1.7 + phase).sin() * 0.5 + 0.5;
    let v = (n - 0.5) * 0.05;
    let deep = 0.06 + wave * 0.05;
    let mut c = [
        0.10 + deep + v,
        0.30 + deep * 1.6 + v,
        0.62 + deep * 1.4 + v,
    ];
    if wave > 0.88 {
        c = [0.44, 0.66, 0.90]; // crest highlight
    }
    [c[0], c[1], c[2], 0.62]
}

fn shade(c: [f32; 3], f: f32) -> [f32; 3] {
    [c[0] * f, c[1] * f, c[2] * f]
}

/// Build the procedural atlas.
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

    fn tile_pixels(t: u16) -> Vec<[u8; 4]> {
        let mut out = Vec::new();
        for y in 0..TILE_SIZE {
            for x in 0..TILE_SIZE {
                out.push(tile_px(t, x, y));
            }
        }
        out
    }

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
        assert_ne!(tile_uv(tile::WOOD), tile_uv(tile::WOOD_TOP));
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

    #[test]
    fn textured_tiles_have_many_shades() {
        // Real patterns, not flat fill: several distinct colors per tile.
        for t in [
            tile::STONE,
            tile::DIRT,
            tile::SAND,
            tile::GRAVEL,
            tile::WOOD,
        ] {
            let colors: std::collections::HashSet<[u8; 4]> = tile_pixels(t).into_iter().collect();
            assert!(
                colors.len() >= 8,
                "tile {t} has only {} colors",
                colors.len()
            );
        }
    }

    #[test]
    fn grass_side_green_on_top_brown_below() {
        let top = tile_px(tile::GRASS_SIDE, 8, 0);
        let bottom = tile_px(tile::GRASS_SIDE, 8, TILE_SIZE - 1);
        assert!(top[1] > top[0], "top should be green: {top:?}");
        assert!(bottom[0] > bottom[2], "bottom should be brown: {bottom:?}");
    }

    #[test]
    fn leaves_have_holes_and_solid_pixels() {
        let px = tile_pixels(tile::LEAVES);
        assert!(px.iter().any(|p| p[3] == 0), "leaves need transparent gaps");
        assert!(px.iter().filter(|p| p[3] == 255).count() > 100);
    }

    #[test]
    fn glass_is_transparent_center_opaque_frame() {
        let center = tile_px(tile::GLASS, TILE_SIZE / 2 + 3, TILE_SIZE / 2);
        let frame = tile_px(tile::GLASS, 0, TILE_SIZE / 2);
        assert!(
            center[3] < 64,
            "glass center should be see-through: {center:?}"
        );
        assert!(frame[3] > 200, "glass frame should be solid: {frame:?}");
    }

    #[test]
    fn wood_top_has_rings_and_bark_ring() {
        let center = tile_px(tile::WOOD_TOP, TILE_SIZE / 2, TILE_SIZE / 2);
        let edge = tile_px(tile::WOOD_TOP, 0, TILE_SIZE / 2);
        assert_ne!(center, edge);
        // Edge is the dark bark ring.
        assert!(edge[0] < 100, "bark ring should be dark: {edge:?}");
    }
}
