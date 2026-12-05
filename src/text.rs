//! Tiny **3×5 bitmap font** rendered as rects in my screen-space UI. No font files, no text
//! pipeline. Enough for hotbar/inventory **counts**, pause-menu text, labels.
//!
//! Glyphs: digits `0-9`, uppercase `A-Z`, space, `-`, `.`, `!`, `:`, `+`. Unknown -> blank.
//! Each glyph is `[[u8;3];5]`, row-major, `1`=filled.

/// Pixel rect callback type.
pub type EmitRect<'a> = dyn FnMut(f32, f32, f32, f32, [f32; 3]) + 'a;

const W: u8 = 1;

fn d(rows: [u8; 5]) -> [[u8; 3]; 5] {
    // decode 5 rows of 3-bit (value 0..7) into [[u8;3];5]
    let mut out = [[0; 3]; 5];
    for (y, &r) in rows.iter().enumerate() {
        out[y] = [(r >> 2) & 1, (r >> 1) & 1, r & 1];
    }
    out
}

/// 5 rows of 3-bit.
fn glyph(c: char) -> [[u8; 3]; 5] {
    match c {
        '0' => d([0b111, 0b101, 0b101, 0b101, 0b111]),
        '1' => d([0b010, 0b110, 0b010, 0b010, 0b111]),
        '2' => d([0b111, 0b001, 0b111, 0b100, 0b111]),
        '3' => d([0b111, 0b001, 0b111, 0b001, 0b111]),
        '4' => d([0b101, 0b101, 0b111, 0b001, 0b001]),
        '5' => d([0b111, 0b100, 0b111, 0b001, 0b111]),
        '6' => d([0b111, 0b100, 0b111, 0b101, 0b111]),
        '7' => d([0b111, 0b001, 0b001, 0b010, 0b010]),
        '8' => d([0b111, 0b101, 0b111, 0b101, 0b111]),
        '9' => d([0b111, 0b101, 0b111, 0b001, 0b111]),
        'A' => d([0b010, 0b101, 0b111, 0b101, 0b101]),
        'B' => d([0b110, 0b101, 0b110, 0b101, 0b110]),
        'C' => d([0b011, 0b100, 0b100, 0b100, 0b011]),
        'D' => d([0b110, 0b101, 0b101, 0b101, 0b110]),
        'E' => d([0b111, 0b100, 0b110, 0b100, 0b111]),
        'F' => d([0b111, 0b100, 0b110, 0b100, 0b100]),
        'G' => d([0b011, 0b100, 0b101, 0b101, 0b011]),
        'H' => d([0b101, 0b101, 0b111, 0b101, 0b101]),
        'I' => d([0b111, 0b010, 0b010, 0b010, 0b111]),
        'J' => d([0b001, 0b001, 0b001, 0b101, 0b010]),
        'K' => d([0b101, 0b101, 0b110, 0b101, 0b101]),
        'L' => d([0b100, 0b100, 0b100, 0b100, 0b111]),
        'M' => d([0b101, 0b111, 0b111, 0b101, 0b101]),
        'N' => d([0b101, 0b111, 0b111, 0b111, 0b101]),
        'O' => d([0b010, 0b101, 0b101, 0b101, 0b010]),
        'P' => d([0b110, 0b101, 0b110, 0b100, 0b100]),
        'Q' => d([0b010, 0b101, 0b101, 0b010, 0b001]),
        'R' => d([0b110, 0b101, 0b110, 0b101, 0b101]),
        'S' => d([0b011, 0b100, 0b010, 0b001, 0b110]),
        'T' => d([0b111, 0b010, 0b010, 0b010, 0b010]),
        'U' => d([0b101, 0b101, 0b101, 0b101, 0b111]),
        'V' => d([0b101, 0b101, 0b101, 0b101, 0b010]),
        'W' => d([0b101, 0b101, 0b111, 0b111, 0b101]),
        'X' => d([0b101, 0b101, 0b010, 0b101, 0b101]),
        'Y' => d([0b101, 0b101, 0b010, 0b010, 0b010]),
        'Z' => d([0b111, 0b001, 0b010, 0b100, 0b111]),
        '-' => d([0b000, 0b000, 0b111, 0b000, 0b000]),
        '.' => d([0b000, 0b000, 0b000, 0b000, 0b010]),
        '!' => d([0b010, 0b010, 0b010, 0b000, 0b010]),
        ':' => d([0b000, 0b010, 0b000, 0b010, 0b000]),
        '+' => d([0b000, 0b010, 0b111, 0b010, 0b000]),
        _ => d([0b000, 0b000, 0b000, 0b000, 0b000]), // space + unknown
    }
}

/// Emit rects for `text` at `(x, y)`, pixel `px`, color. Returns total advance width.
pub fn emit_text(text: &str, x: f32, y: f32, px: f32, color: [f32; 3], emit: &mut EmitRect) -> f32 {
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph(ch.to_ascii_uppercase());
        for (row, line) in g.iter().enumerate() {
            for (col, &on) in line.iter().enumerate() {
                if on == W {
                    emit(cx + col as f32 * px, y + row as f32 * px, px, px, color);
                }
            }
        }
        cx += 4.0 * px; // 3px glyph + 1px gap
    }
    cx - x
}

/// Width `text` would occupy at pixel `px`.
pub fn text_width(text: &str, px: f32) -> f32 {
    text.chars().count() as f32 * 4.0 * px
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_render() {
        let mut rects = 0;
        emit_text(
            "0123456789",
            0.0,
            0.0,
            0.01,
            [1.0, 1.0, 1.0],
            &mut |_, _, _, _, _| rects += 1,
        );
        assert!(rects > 0);
    }

    #[test]
    fn space_is_blank() {
        let mut rects = 0;
        emit_text(
            " ",
            0.0,
            0.0,
            0.01,
            [1.0, 1.0, 1.0],
            &mut |_, _, _, _, _| rects += 1,
        );
        assert_eq!(rects, 0);
    }

    #[test]
    fn text_width_scales() {
        assert_eq!(text_width("AB", 0.01), 8.0 * 0.01);
        assert_eq!(text_width("", 0.01), 0.0);
    }

    #[test]
    fn lowercase_uppercased() {
        // 'a' renders same as 'A'
        let mut a = 0;
        let mut b = 0;
        emit_text("a", 0.0, 0.0, 0.01, [1.0; 3], &mut |_, _, _, _, _| a += 1);
        emit_text("A", 0.0, 0.0, 0.01, [1.0; 3], &mut |_, _, _, _, _| b += 1);
        assert_eq!(a, b);
    }
}
