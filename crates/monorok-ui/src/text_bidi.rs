//! Unicode `BiDi` (`UAX #9`) directional text run shaping & font fallback chains (`TXT-001`),
//! Lite-tier nine-slice sprite expansion (`REN-L01`), and CLDR pluralization (`A11Y-001`).

use monorok_core::{Vec2, Vec4};

use crate::{ComputedRect, Sprite, StringTable};

// ============================================================================
// Unicode BiDi (`UAX #9`) Run Shaper & Font Fallback Chain (`TXT-001`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextDirection {
    Ltr,
    Rtl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontFallbackChain {
    pub primary_latin: u16,
    pub arabic_hebrew: u16,
    pub cjk_ideographs: u16,
    pub symbols_emoji: u16,
}

impl Default for FontFallbackChain {
    fn default() -> Self {
        Self {
            primary_latin: 0,
            arabic_hebrew: 1,
            cjk_ideographs: 2,
            symbols_emoji: 3,
        }
    }
}

impl FontFallbackChain {
    #[must_use]
    pub fn select_font_for_char(&self, ch: char) -> u16 {
        let cp = ch as u32;
        if (0x0590..=0x08FF).contains(&cp) || (0xFB50..=0xFEFF).contains(&cp) {
            self.arabic_hebrew
        } else if (0x3000..=0x9FFF).contains(&cp) || (0xAC00..=0xD7AF).contains(&cp) {
            self.cjk_ideographs
        } else if cp >= 0x1F000 {
            self.symbols_emoji
        } else {
            self.primary_latin
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapedTextRun {
    pub visual_text: String,
    pub direction: TextDirection,
    pub font_slot: u16,
}

fn is_strong_rtl(ch: char) -> bool {
    let cp = ch as u32;
    (0x0590..=0x08FF).contains(&cp) || (0xFB1D..=0xFEFC).contains(&cp)
}

fn is_strong_ltr(ch: char) -> bool {
    ch.is_alphabetic() && !is_strong_rtl(ch)
}

fn mirror_rtl_glyph(ch: char) -> char {
    match ch {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        other => other,
    }
}

/// Segments `logical_text` into directional/font-matched runs and applies UAX #9 visual ordering (`TXT-001`).
#[must_use]
pub fn shape_bidi_runs(
    logical_text: &str,
    base_dir: TextDirection,
    fonts: &FontFallbackChain,
) -> Vec<ShapedTextRun> {
    if logical_text.is_empty() {
        return Vec::new();
    }
    let mut current_dir = base_dir;
    let mut logical_runs: Vec<(String, TextDirection, u16)> = Vec::new();

    for ch in logical_text.chars() {
        if is_strong_rtl(ch) {
            current_dir = TextDirection::Rtl;
        } else if is_strong_ltr(ch) {
            current_dir = TextDirection::Ltr;
        }
        let font = fonts.select_font_for_char(ch);
        if let Some(last) = logical_runs.last_mut() {
            if last.1 == current_dir && last.2 == font {
                last.0.push(ch);
                continue;
            }
        }
        logical_runs.push((ch.to_string(), current_dir, font));
    }

    let mut visual_runs: Vec<ShapedTextRun> = logical_runs
        .into_iter()
        .map(|(raw, direction, font_slot)| {
            let visual_text = if direction == TextDirection::Rtl {
                raw.chars().rev().map(mirror_rtl_glyph).collect()
            } else {
                raw
            };
            ShapedTextRun {
                visual_text,
                direction,
                font_slot,
            }
        })
        .collect();

    if base_dir == TextDirection::Rtl {
        visual_runs.reverse();
    }
    visual_runs
}

// ============================================================================
// Lite-Tier Nine-Slice Scalable UI / Sprite Builder (`REN-L01`)
// ============================================================================

/// Expands `rect` into 9 [`Sprite`] quads preserving unstretched `border_px` corners (`REN-L01`).
#[must_use]
pub fn expand_nine_slice_sprites(
    rect: ComputedRect,
    border_px: f32,
    border_uv: f32,
    tint: Vec4,
    layer: i16,
    z_order: i32,
    atlas_texture_id: u32,
) -> [Sprite; 9] {
    let bx = border_px.clamp(0.0, rect.width * 0.5);
    let by = border_px.clamp(0.0, rect.height * 0.5);
    let bu = border_uv.clamp(0.0, 0.49);

    let xs = [
        rect.x,
        rect.x + bx,
        rect.x + rect.width - bx,
        rect.x + rect.width,
    ];
    let ys = [
        rect.y,
        rect.y + by,
        rect.y + rect.height - by,
        rect.y + rect.height,
    ];
    let us = [0.0, bu, 1.0 - bu, 1.0];
    let vs = [0.0, bu, 1.0 - bu, 1.0];

    let mut out = [Sprite {
        position: Vec2::ZERO,
        size: Vec2::ZERO,
        uv_min: Vec2::ZERO,
        uv_max: Vec2::ZERO,
        tint,
        layer,
        z_order,
        atlas_texture_id,
        rotation_rad: 0.0,
        uv_turn: 0,
        additive: false,
        circular_clip: false,
    }; 9];

    for row in 0..3 {
        for col in 0..3 {
            let idx = row * 3 + col;
            out[idx] = Sprite {
                position: Vec2::new(xs[col], ys[row]),
                size: Vec2::new(
                    (xs[col + 1] - xs[col]).max(0.0),
                    (ys[row + 1] - ys[row]).max(0.0),
                ),
                uv_min: Vec2::new(us[col], vs[row]),
                uv_max: Vec2::new(us[col + 1], vs[row + 1]),
                tint,
                layer,
                z_order,
                atlas_texture_id,
                rotation_rad: 0.0,
                uv_turn: 0,
                additive: false,
                circular_clip: false,
            };
        }
    }
    out
}

// ============================================================================
// CLDR-Style Pluralization Rules (`A11Y-001`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PluralCategory {
    Zero,
    One,
    Two,
    Few,
    Many,
    Other,
}

impl PluralCategory {
    #[must_use]
    pub fn select(locale: &str, count: u64) -> Self {
        let lang = locale.split('-').next().unwrap_or("en");
        match lang {
            "ar" => match count {
                0 => Self::Zero,
                1 => Self::One,
                2 => Self::Two,
                n if (3..=10).contains(&(n % 100)) => Self::Few,
                n if (11..=99).contains(&(n % 100)) => Self::Many,
                _ => Self::Other,
            },
            "pl" | "ru" | "uk" => {
                let mod10 = count % 10;
                let mod100 = count % 100;
                if mod10 == 1 && mod100 != 11 {
                    Self::One
                } else if (2..=4).contains(&mod10) && !(12..=14).contains(&mod100) {
                    Self::Few
                } else {
                    Self::Many
                }
            }
            "ja" | "zh" | "ko" => Self::Other,
            _ => {
                if count == 1 {
                    Self::One
                } else {
                    Self::Other
                }
            }
        }
    }

    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::One => "one",
            Self::Two => "two",
            Self::Few => "few",
            Self::Many => "many",
            Self::Other => "other",
        }
    }
}

impl StringTable {
    /// Formats `<base_key>.<plural_category>` (falling back to `<base_key>.other`) with `{count}` (`A11Y-001`).
    #[must_use]
    pub fn format_plural(&self, base_key: &str, count: u64) -> String {
        let cat = PluralCategory::select(&self.active_locale, count);
        let specific_key = format!("{base_key}.{}", cat.suffix());
        let fallback_key = format!("{base_key}.other");
        let chosen_key = if self.get(&specific_key).is_some() {
            specific_key
        } else {
            fallback_key
        };
        let count_str = count.to_string();
        self.format(&chosen_key, &[("count", &count_str)])
    }
}
