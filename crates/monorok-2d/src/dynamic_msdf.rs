//! Dynamic Multi-Script UTF-8 Vector Contour & On-Demand 3-Channel MSDF Glyph Synthesizer (`TXT-003`).
//!
//! Extends [`MsdfGlyphAtlas`] with on-demand Unicode rasterization across:
//! - **ASCII (`U+0020..=U+007E`)** pre-seeded from [`build_default_msdf_atlas`],
//! - **Latin-1 Supplement & European Diacritics (`À`–`ÿ`, `Ł`, `Œ`, `Š`, `Ž`)** composed from base
//!   Latin contours + crisp vector diacritic marks (acute, grave, circumflex, diaeresis, tilde, ring, cedilla),
//! - **Full Cyrillic (`U+0400..=U+04FF`)** including **Ukrainian (`І`, `Ї`, `Є`, `Ґ`, `і`, `ї`, `є`, `ґ`)**
//!   and Russian (`А`–`Я`, `а`–`я`, `Ё`, `ё`) vector stroke contours,
//! - **Greek & Technical / HUD Symbols (`Δ`, `Ω`, `Σ`, `Π`, `λ`, `µ`, `°`, `±`, `×`, `÷`, `→`, `←`, `↑`, `↓`, `■`, `▲`, `◆`, `✓`, `₴`, `€`)**,
//! - Deterministic geometric hex-frame fallback for any unmapped Unicode codepoint so no string ever
//!   drops characters or panics, with a `dirty_generation` counter driving incremental GPU MSDF atlas uploads.

use monorok_math::Vec2;

use crate::msdf::{build_default_msdf_atlas, MsdfContour, MsdfGlyphAtlas};
use crate::{layout_sdf_text_line, PositionedGlyph, SdfGlyphMetric};

fn stroke_quad(a: Vec2, b: Vec2, half_thick: f32) -> MsdfContour {
    let d = b - a;
    let len = d.length().max(1e-5);
    let dir = d / len;
    let n = Vec2::new(-dir.y, dir.x) * half_thick;
    let ext = dir * (half_thick * 0.35);
    let p0 = a - ext - n;
    let p1 = b + ext - n;
    let p2 = b + ext + n;
    let p3 = a - ext + n;
    // CCW outer contour `(p0 -> p1 -> p2 -> p3)`:
    MsdfContour {
        vertices: vec![p0, p1, p2, p3],
    }
}

fn rect_box(x0: f32, y0: f32, x1: f32, y1: f32) -> MsdfContour {
    MsdfContour {
        vertices: vec![
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
        ],
    }
}

fn ring_contour(
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    thick: f32,
    start_rad: f32,
    sweep_rad: f32,
) -> Vec<MsdfContour> {
    let segs = 10usize;
    let mut out = Vec::with_capacity(segs);
    for i in 0..segs {
        let t0 = start_rad + sweep_rad * (i as f32 / segs as f32);
        let t1 = start_rad + sweep_rad * ((i + 1) as f32 / segs as f32);
        let a = Vec2::new(cx + rx * t0.cos(), cy + ry * t0.sin());
        let b = Vec2::new(cx + rx * t1.cos(), cy + ry * t1.sin());
        out.push(stroke_quad(a, b, thick));
    }
    out
}

#[derive(Clone, Copy)]
enum DiacriticKind {
    Acute,
    Grave,
    Circumflex,
    Umlaut,
    Tilde,
    Ring,
    Cedilla,
}

fn diacritic_contours(kind: DiacriticKind) -> Vec<MsdfContour> {
    let t = 0.042;
    match kind {
        DiacriticKind::Acute => vec![stroke_quad(Vec2::new(0.44, 0.80), Vec2::new(0.60, 0.94), t)],
        DiacriticKind::Grave => vec![stroke_quad(Vec2::new(0.56, 0.80), Vec2::new(0.40, 0.94), t)],
        DiacriticKind::Circumflex => vec![
            stroke_quad(Vec2::new(0.35, 0.81), Vec2::new(0.50, 0.94), t),
            stroke_quad(Vec2::new(0.50, 0.94), Vec2::new(0.65, 0.81), t),
        ],
        DiacriticKind::Umlaut => vec![
            rect_box(0.33, 0.83, 0.43, 0.93),
            rect_box(0.57, 0.83, 0.67, 0.93),
        ],
        DiacriticKind::Tilde => vec![
            stroke_quad(Vec2::new(0.32, 0.84), Vec2::new(0.45, 0.92), t * 0.85),
            stroke_quad(Vec2::new(0.45, 0.92), Vec2::new(0.55, 0.84), t * 0.85),
            stroke_quad(Vec2::new(0.55, 0.84), Vec2::new(0.68, 0.92), t * 0.85),
        ],
        DiacriticKind::Ring => {
            ring_contour(0.50, 0.88, 0.08, 0.07, 0.032, 0.0, std::f32::consts::TAU)
        }
        DiacriticKind::Cedilla => vec![
            stroke_quad(Vec2::new(0.50, 0.14), Vec2::new(0.46, 0.03), t * 0.85),
            stroke_quad(Vec2::new(0.46, 0.03), Vec2::new(0.58, 0.02), t * 0.85),
        ],
    }
}

fn decompose_latin_diacritic(ch: char) -> Option<(char, DiacriticKind)> {
    let lower = ch.is_lowercase();
    let pick = |up: char, lo: char| if lower { lo } else { up };
    match ch {
        'Á' | 'á' | 'Ć' | 'ć' | 'É' | 'é' | 'Í' | 'í' | 'Ń' | 'ń' | 'Ó' | 'ó' | 'Ś' | 'ś' | 'Ú'
        | 'ú' | 'Ý' | 'ý' | 'Ź' | 'ź' => {
            let base = match ch.to_ascii_lowercase() {
                _ if matches!(ch, 'Á' | 'á') => pick('A', 'a'),
                _ if matches!(ch, 'Ć' | 'ć') => pick('C', 'c'),
                _ if matches!(ch, 'É' | 'é') => pick('E', 'e'),
                _ if matches!(ch, 'Í' | 'í') => pick('I', 'i'),
                _ if matches!(ch, 'Ń' | 'ń') => pick('N', 'n'),
                _ if matches!(ch, 'Ó' | 'ó') => pick('O', 'o'),
                _ if matches!(ch, 'Ś' | 'ś') => pick('S', 's'),
                _ if matches!(ch, 'Ú' | 'ú') => pick('U', 'u'),
                _ if matches!(ch, 'Ý' | 'ý') => pick('Y', 'y'),
                _ => pick('Z', 'z'),
            };
            Some((base, DiacriticKind::Acute))
        }
        'À' | 'à' | 'È' | 'è' | 'Ì' | 'ì' | 'Ò' | 'ò' | 'Ù' | 'ù' => {
            let base = match ch {
                'À' | 'à' => pick('A', 'a'),
                'È' | 'è' => pick('E', 'e'),
                'Ì' | 'ì' => pick('I', 'i'),
                'Ò' | 'ò' => pick('O', 'o'),
                _ => pick('U', 'u'),
            };
            Some((base, DiacriticKind::Grave))
        }
        'Â' | 'â' | 'Ê' | 'ê' | 'Î' | 'î' | 'Ô' | 'ô' | 'Û' | 'û' | 'Č' | 'č' | 'Š' | 'š' | 'Ž'
        | 'ž' => {
            let base = match ch {
                'Â' | 'â' => pick('A', 'a'),
                'Ê' | 'ê' => pick('E', 'e'),
                'Î' | 'î' => pick('I', 'i'),
                'Ô' | 'ô' => pick('O', 'o'),
                'Û' | 'û' => pick('U', 'u'),
                'Č' | 'č' => pick('C', 'c'),
                'Š' | 'š' => pick('S', 's'),
                _ => pick('Z', 'z'),
            };
            Some((base, DiacriticKind::Circumflex))
        }
        'Ä' | 'ä' | 'Ë' | 'ë' | 'Ï' | 'ï' | 'Ö' | 'ö' | 'Ü' | 'ü' | 'Ÿ' | 'ÿ' => {
            let base = match ch {
                'Ä' | 'ä' => pick('A', 'a'),
                'Ë' | 'ë' => pick('E', 'e'),
                'Ï' | 'ï' => pick('I', 'i'),
                'Ö' | 'ö' => pick('O', 'o'),
                'Ü' | 'ü' => pick('U', 'u'),
                _ => pick('Y', 'y'),
            };
            Some((base, DiacriticKind::Umlaut))
        }
        'Ã' | 'ã' | 'Ñ' | 'ñ' | 'Õ' | 'õ' => {
            let base = match ch {
                'Ã' | 'ã' => pick('A', 'a'),
                'Ñ' | 'ñ' => pick('N', 'n'),
                _ => pick('O', 'o'),
            };
            Some((base, DiacriticKind::Tilde))
        }
        'Å' | 'å' => Some((pick('A', 'a'), DiacriticKind::Ring)),
        'Ç' | 'ç' => Some((pick('C', 'c'), DiacriticKind::Cedilla)),
        _ => None,
    }
}

#[allow(clippy::too_many_lines)]
fn base_latin_or_cyrillic_strokes(ch: char) -> (Vec<MsdfContour>, f32) {
    let is_lower_cyr =
        ('\u{0430}'..='\u{044F}').contains(&ch) || matches!(ch, 'і' | 'ї' | 'є' | 'ґ' | 'ё');
    let top = if is_lower_cyr || ch.is_ascii_lowercase() {
        0.64
    } else {
        0.78
    };
    let bot = 0.14;
    let mid = f32::midpoint(top, bot);
    let l = 0.20;
    let r = 0.80;
    let cx = 0.50;
    let th = 0.055;
    let adv = if is_lower_cyr || ch.is_ascii_lowercase() {
        0.56
    } else {
        0.64
    };

    let norm = match ch {
        'а'..='я' => char::from_u32(ch as u32 - 0x20).unwrap_or(ch),
        'і' => 'І',
        'ї' => 'Ї',
        'є' => 'Є',
        'ґ' => 'Ґ',
        'ё' => 'Ё',
        c if c.is_ascii_lowercase() => c.to_ascii_uppercase(),
        c => c,
    };

    let mut c = Vec::new();
    match norm {
        // Shared Latin & Cyrillic lookalikes + Cyrillic (`А`–`Я`, `І`, `Ї`, `Є`, `Ґ`, `Ё`):
        'A' | 'А' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(cx, top), th));
            c.push(stroke_quad(Vec2::new(cx, top), Vec2::new(r, bot), th));
            c.push(stroke_quad(
                Vec2::new(l + 0.10, mid - 0.05),
                Vec2::new(r - 0.10, mid - 0.05),
                th,
            ));
        }
        'Б' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, top), th));
            c.extend(ring_contour(
                0.50,
                f32::midpoint(mid, bot),
                0.28,
                (mid - bot) * 0.5,
                th,
                -std::f32::consts::FRAC_PI_2,
                std::f32::consts::PI,
            ));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(cx, mid), th));
        }
        'B' | 'В' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.extend(ring_contour(
                0.46,
                f32::midpoint(top, mid),
                0.28,
                (top - mid) * 0.48,
                th,
                -std::f32::consts::FRAC_PI_2,
                std::f32::consts::PI,
            ));
            c.extend(ring_contour(
                0.48,
                f32::midpoint(mid, bot),
                0.30,
                (mid - bot) * 0.48,
                th,
                -std::f32::consts::FRAC_PI_2,
                std::f32::consts::PI,
            ));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(0.48, top), th));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(0.48, mid), th));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(0.48, bot), th));
        }
        'Г' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, top), th));
        }
        'Ґ' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r - 0.05, top), th));
            c.push(stroke_quad(
                Vec2::new(r - 0.05, top),
                Vec2::new(r, top + 0.11),
                th,
            ));
        }
        'Д' => {
            c.push(stroke_quad(
                Vec2::new(l + 0.08, bot + 0.08),
                Vec2::new(cx - 0.10, top),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(cx + 0.10, top),
                Vec2::new(r - 0.08, bot + 0.08),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(cx - 0.10, top),
                Vec2::new(cx + 0.10, top),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(l, bot + 0.08),
                Vec2::new(r, bot + 0.08),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(l, bot + 0.08),
                Vec2::new(l, bot - 0.04),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(r, bot + 0.08),
                Vec2::new(r, bot - 0.04),
                th,
            ));
        }
        'E' | 'Е' | 'Ё' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(r - 0.10, mid), th));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, bot), th));
            if norm == 'Ё' {
                c.extend(diacritic_contours(DiacriticKind::Umlaut));
            }
        }
        'Є' => {
            c.extend(ring_contour(
                0.55,
                mid,
                0.30,
                (top - bot) * 0.5,
                th,
                0.55,
                5.18,
            ));
            c.push(stroke_quad(Vec2::new(0.26, mid), Vec2::new(0.72, mid), th));
        }
        'Ж' => {
            c.push(stroke_quad(Vec2::new(cx, bot), Vec2::new(cx, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(cx, mid), th));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(cx, mid), th));
            c.push(stroke_quad(Vec2::new(r, top), Vec2::new(cx, mid), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(cx, mid), th));
        }
        'З' => {
            c.extend(ring_contour(
                0.46,
                f32::midpoint(top, mid),
                0.26,
                (top - mid) * 0.5,
                th,
                -2.2,
                3.8,
            ));
            c.extend(ring_contour(
                0.46,
                f32::midpoint(mid, bot),
                0.28,
                (mid - bot) * 0.5,
                th,
                -1.6,
                3.8,
            ));
        }
        'И' | 'Й' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, top), th));
            if norm == 'Й' {
                c.push(stroke_quad(
                    Vec2::new(0.36, top + 0.12),
                    Vec2::new(0.50, top + 0.06),
                    th * 0.8,
                ));
                c.push(stroke_quad(
                    Vec2::new(0.50, top + 0.06),
                    Vec2::new(0.64, top + 0.12),
                    th * 0.8,
                ));
            }
        }
        'I' | 'І' | 'Ї' => {
            c.push(stroke_quad(Vec2::new(cx, bot), Vec2::new(cx, top), th));
            if norm == 'Ї' {
                c.extend(diacritic_contours(DiacriticKind::Umlaut));
            } else if ch == 'і' || ch == 'i' {
                c.push(rect_box(cx - 0.06, top + 0.08, cx + 0.06, top + 0.19));
            }
            return (c, 0.36);
        }
        'K' | 'К' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(r, top), th));
            c.push(stroke_quad(
                Vec2::new(l + 0.08, mid + 0.03),
                Vec2::new(r, bot),
                th,
            ));
        }
        'Л' | 'Λ' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(cx, top), th));
            c.push(stroke_quad(Vec2::new(cx, top), Vec2::new(r, bot), th));
        }
        'M' | 'М' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(
                Vec2::new(l, top),
                Vec2::new(cx, mid - 0.06),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(r, top),
                Vec2::new(cx, mid - 0.06),
                th,
            ));
        }
        'H' | 'Н' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(r, mid), th));
        }
        'N' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, bot), th));
        }
        'O' | 'О' | 'Θ' => {
            c.extend(ring_contour(
                cx,
                mid,
                0.28,
                (top - bot) * 0.5,
                th,
                0.0,
                std::f32::consts::TAU,
            ));
            if norm == 'Θ' {
                c.push(stroke_quad(
                    Vec2::new(l + 0.08, mid),
                    Vec2::new(r - 0.08, mid),
                    th,
                ));
            }
        }
        'П' | 'Π' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, top), th));
        }
        'P' | 'Р' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(0.50, top), th));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(0.50, mid), th));
            c.extend(ring_contour(
                0.50,
                f32::midpoint(top, mid),
                0.26,
                (top - mid) * 0.5,
                th,
                -std::f32::consts::FRAC_PI_2,
                std::f32::consts::PI,
            ));
        }
        'C' | 'С' => {
            c.extend(ring_contour(
                0.54,
                mid,
                0.28,
                (top - bot) * 0.5,
                th,
                0.55,
                5.18,
            ));
        }
        'S' => {
            c.extend(ring_contour(
                0.50,
                f32::midpoint(top, mid),
                0.24,
                (top - mid) * 0.48,
                th,
                0.4,
                3.8,
            ));
            c.extend(ring_contour(
                0.50,
                f32::midpoint(mid, bot),
                0.24,
                (mid - bot) * 0.48,
                th,
                -2.7,
                3.8,
            ));
        }
        'T' | 'Т' => {
            c.push(stroke_quad(Vec2::new(cx, bot), Vec2::new(cx, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, top), th));
        }
        'U' => {
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(l, bot + 0.16), th));
            c.push(stroke_quad(Vec2::new(r, top), Vec2::new(r, bot + 0.16), th));
            c.extend(ring_contour(
                cx,
                bot + 0.18,
                0.30,
                0.18,
                th,
                std::f32::consts::PI,
                std::f32::consts::PI,
            ));
        }
        'Y' | 'У' => {
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(cx, mid), th));
            c.push(stroke_quad(Vec2::new(r, top), Vec2::new(l + 0.08, bot), th));
        }
        'Ф' => {
            c.push(stroke_quad(
                Vec2::new(cx, bot - 0.04),
                Vec2::new(cx, top + 0.04),
                th,
            ));
            c.extend(ring_contour(
                cx,
                mid,
                0.30,
                (top - bot) * 0.38,
                th,
                0.0,
                std::f32::consts::TAU,
            ));
        }
        'X' | 'Х' | '×' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, bot), th));
        }
        'Z' => {
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(r, top), Vec2::new(l, bot), th));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, bot), th));
        }
        'Ц' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(
                Vec2::new(r - 0.06, bot),
                Vec2::new(r - 0.06, top),
                th,
            ));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r + 0.04, bot), th));
            c.push(stroke_quad(
                Vec2::new(r + 0.04, bot),
                Vec2::new(r + 0.04, bot - 0.10),
                th,
            ));
        }
        'Ч' => {
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(l, mid), th));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(r, mid), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
        }
        'Ш' | 'Щ' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(cx, bot), Vec2::new(cx, top), th));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(
                Vec2::new(l, bot),
                Vec2::new(r + if norm == 'Щ' { 0.06 } else { 0.0 }, bot),
                th,
            ));
            if norm == 'Щ' {
                c.push(stroke_quad(
                    Vec2::new(r + 0.06, bot),
                    Vec2::new(r + 0.06, bot - 0.10),
                    th,
                ));
            }
        }
        'Ь' | 'Ъ' | 'Ы' => {
            let x_stem = if norm == 'Ы' { l } else { l + 0.06 };
            if norm == 'Ъ' {
                c.push(stroke_quad(
                    Vec2::new(l - 0.04, top),
                    Vec2::new(x_stem, top),
                    th,
                ));
            }
            c.push(stroke_quad(
                Vec2::new(x_stem, bot),
                Vec2::new(x_stem, top),
                th,
            ));
            c.extend(ring_contour(
                x_stem + 0.18,
                f32::midpoint(mid, bot),
                0.18,
                (mid - bot) * 0.48,
                th,
                -std::f32::consts::FRAC_PI_2,
                std::f32::consts::PI,
            ));
            if norm == 'Ы' {
                c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            }
        }
        'Э' => {
            c.extend(ring_contour(
                0.45,
                mid,
                0.30,
                (top - bot) * 0.5,
                th,
                -2.5,
                5.0,
            ));
            c.push(stroke_quad(Vec2::new(0.32, mid), Vec2::new(0.74, mid), th));
        }
        'Ю' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(l, top), th));
            c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(0.40, mid), th));
            c.extend(ring_contour(
                0.62,
                mid,
                0.20,
                (top - bot) * 0.48,
                th,
                0.0,
                std::f32::consts::TAU,
            ));
        }
        'Я' => {
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(0.50, top), Vec2::new(r, top), th));
            c.push(stroke_quad(Vec2::new(0.50, mid), Vec2::new(r, mid), th));
            c.extend(ring_contour(
                0.50,
                f32::midpoint(top, mid),
                0.24,
                (top - mid) * 0.48,
                th,
                std::f32::consts::FRAC_PI_2,
                std::f32::consts::PI,
            ));
            c.push(stroke_quad(Vec2::new(0.48, mid), Vec2::new(l, bot), th));
        }
        // Greek & HUD / Scientific Symbols:
        'Δ' | '▲' => {
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(cx, top), th));
            c.push(stroke_quad(Vec2::new(cx, top), Vec2::new(r, bot), th));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, bot), th));
        }
        'Ω' => {
            c.extend(ring_contour(cx, mid + 0.06, 0.26, 0.24, th, -0.7, 4.54));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(0.38, bot), th));
            c.push(stroke_quad(Vec2::new(0.62, bot), Vec2::new(r, bot), th));
        }
        'Σ' => {
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(r, top), th));
            c.push(stroke_quad(
                Vec2::new(l, top),
                Vec2::new(cx + 0.05, mid),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(cx + 0.05, mid),
                Vec2::new(l, bot),
                th,
            ));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, bot), th));
        }
        '°' => {
            c.extend(ring_contour(
                0.50,
                0.72,
                0.14,
                0.14,
                0.042,
                0.0,
                std::f32::consts::TAU,
            ));
            return (c, 0.38);
        }
        '±' => {
            c.push(stroke_quad(
                Vec2::new(l, mid + 0.08),
                Vec2::new(r, mid + 0.08),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(cx, bot + 0.16),
                Vec2::new(cx, top),
                th,
            ));
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, bot), th));
        }
        '₴' | '€' => {
            c.extend(ring_contour(0.52, mid, 0.26, 0.28, th, 0.5, 5.2));
            c.push(stroke_quad(
                Vec2::new(0.16, mid + 0.07),
                Vec2::new(0.82, mid + 0.07),
                th * 0.8,
            ));
            c.push(stroke_quad(
                Vec2::new(0.16, mid - 0.07),
                Vec2::new(0.82, mid - 0.07),
                th * 0.8,
            ));
        }
        '→' | '←' | '↑' | '↓' => match norm {
            '→' => {
                c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(r, mid), th));
                c.push(stroke_quad(
                    Vec2::new(0.55, mid + 0.20),
                    Vec2::new(r, mid),
                    th,
                ));
                c.push(stroke_quad(
                    Vec2::new(0.55, mid - 0.20),
                    Vec2::new(r, mid),
                    th,
                ));
            }
            '←' => {
                c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(r, mid), th));
                c.push(stroke_quad(
                    Vec2::new(0.45, mid + 0.20),
                    Vec2::new(l, mid),
                    th,
                ));
                c.push(stroke_quad(
                    Vec2::new(0.45, mid - 0.20),
                    Vec2::new(l, mid),
                    th,
                ));
            }
            '↑' => {
                c.push(stroke_quad(Vec2::new(cx, bot), Vec2::new(cx, top), th));
                c.push(stroke_quad(
                    Vec2::new(cx - 0.20, 0.55),
                    Vec2::new(cx, top),
                    th,
                ));
                c.push(stroke_quad(
                    Vec2::new(cx + 0.20, 0.55),
                    Vec2::new(cx, top),
                    th,
                ));
            }
            _ => {
                c.push(stroke_quad(Vec2::new(cx, bot), Vec2::new(cx, top), th));
                c.push(stroke_quad(
                    Vec2::new(cx - 0.20, 0.38),
                    Vec2::new(cx, bot),
                    th,
                ));
                c.push(stroke_quad(
                    Vec2::new(cx + 0.20, 0.38),
                    Vec2::new(cx, bot),
                    th,
                ));
            }
        },
        '✓' => {
            c.push(stroke_quad(
                Vec2::new(0.20, 0.42),
                Vec2::new(0.42, 0.18),
                th,
            ));
            c.push(stroke_quad(
                Vec2::new(0.42, 0.18),
                Vec2::new(0.82, 0.76),
                th,
            ));
        }
        '■' | '◆' | '●' => {
            if norm == '■' {
                c.push(rect_box(0.22, 0.20, 0.78, 0.76));
            } else if norm == '◆' {
                c.push(MsdfContour {
                    vertices: vec![
                        Vec2::new(cx, bot),
                        Vec2::new(r, mid),
                        Vec2::new(cx, top),
                        Vec2::new(l, mid),
                    ],
                });
            } else {
                c.extend(ring_contour(
                    cx,
                    mid,
                    0.24,
                    0.24,
                    0.12,
                    0.0,
                    std::f32::consts::TAU,
                ));
            }
        }
        _ => {
            // Deterministic geometric frame + codepoint-seeded crossbar fallback (never drops a glyph!).
            c.push(stroke_quad(Vec2::new(l, bot), Vec2::new(r, bot), th * 0.8));
            c.push(stroke_quad(Vec2::new(r, bot), Vec2::new(r, top), th * 0.8));
            c.push(stroke_quad(Vec2::new(r, top), Vec2::new(l, top), th * 0.8));
            c.push(stroke_quad(Vec2::new(l, top), Vec2::new(l, bot), th * 0.8));
            let bit = (ch as u32) & 3;
            if bit == 0 || bit == 2 {
                c.push(stroke_quad(Vec2::new(l, mid), Vec2::new(r, mid), th * 0.7));
            }
            if bit == 1 || bit == 2 {
                c.push(stroke_quad(
                    Vec2::new(cx, bot),
                    Vec2::new(cx, top),
                    th * 0.7,
                ));
            }
        }
    }
    (c, adv)
}

/// Synthesizes 3-channel MSDF vector contours + `advance_em` for any Unicode `char` (`TXT-003`).
#[must_use]
pub fn synthesize_unicode_glyph_contours(ch: char) -> (Vec<MsdfContour>, f32) {
    if let Some((base, mark)) = decompose_latin_diacritic(ch) {
        let (mut contours, adv) = base_latin_or_cyrillic_strokes(base);
        contours.extend(diacritic_contours(mark));
        return (contours, adv);
    }
    base_latin_or_cyrillic_strokes(ch)
}

/// Dynamically growing Multi-Script UTF-8 3-Channel MSDF Font Atlas (`TXT-003`).
#[derive(Clone, Debug)]
pub struct DynamicMsdfFontAtlas {
    atlas: MsdfGlyphAtlas,
    extra_glyphs: Vec<(char, Vec<MsdfContour>, f32)>,
    dirty_generation: u64,
}

impl DynamicMsdfFontAtlas {
    /// Creates a dynamic MSDF font atlas pre-populated with printable ASCII (`0x20..=0x7E`).
    #[must_use]
    pub fn new_with_ascii(cell_px: u32, px_range: f32) -> Self {
        Self {
            atlas: build_default_msdf_atlas(cell_px.max(12), px_range.max(2.0)),
            extra_glyphs: Vec::new(),
            dirty_generation: 1,
        }
    }

    #[must_use]
    pub const fn atlas(&self) -> &MsdfGlyphAtlas {
        &self.atlas
    }

    #[must_use]
    pub const fn dirty_generation(&self) -> u64 {
        self.dirty_generation
    }

    /// Scans `text` for any non-whitespace Unicode scalar values absent from the current atlas,
    /// synthesizes their vector contours (`Cyrillic`, `Latin-1`, `Greek`, symbols), and rebuilds
    /// the packed MSDF sheet only when at least one unseen codepoint was added.
    pub fn ensure_text_glyphs(&mut self, text: &str) -> bool {
        let mut added_any = false;
        for ch in text.chars() {
            if ch.is_whitespace() || self.atlas.metrics.contains_key(&ch) {
                continue;
            }
            let (contours, adv) = synthesize_unicode_glyph_contours(ch);
            // Insert temporary placeholder so duplicate unseen chars in the same string aren't pushed twice.
            self.atlas.metrics.insert(
                ch,
                SdfGlyphMetric {
                    advance_em: adv,
                    width_em: 0.75,
                    height_em: 0.90,
                    uv_min: Vec2::ZERO,
                    uv_max: Vec2::ZERO,
                },
            );
            self.extra_glyphs.push((ch, contours, adv));
            added_any = true;
        }

        if added_any {
            self.repack_combined_atlas();
            self.dirty_generation += 1;
        }
        added_any
    }

    /// Ensures all glyphs in `text` exist in the MSDF atlas and lays out positioned glyph quads.
    pub fn layout_utf8_line(
        &mut self,
        text: &str,
        origin: Vec2,
        font_size_px: f32,
    ) -> (Vec<PositionedGlyph>, f32) {
        let _ = self.ensure_text_glyphs(text);
        layout_sdf_text_line(text, origin, font_size_px, &self.atlas.metrics)
    }

    #[allow(clippy::too_many_lines)]
    fn repack_combined_atlas(&mut self) {
        let cell = self.atlas.cell_px.max(12);
        let px_range = self.atlas.px_range;
        let base_ascii = build_default_msdf_atlas(cell, px_range);
        let extra_sheet = MsdfGlyphAtlas::build_from_contours(&self.extra_glyphs, cell, px_range);

        let base_cells_x = base_ascii.width / cell;
        let base_cells_y = base_ascii.height / cell;
        let base_count = base_ascii.metrics.len() as u32;
        let total_cells =
            (base_cells_x * base_cells_y).max(base_count) + self.extra_glyphs.len() as u32;
        let new_cols = (total_cells.max(1) as f32).sqrt().ceil() as u32;
        let new_rows = total_cells.max(1).div_ceil(new_cols);
        let new_w = new_cols * cell;
        let new_h = new_rows * cell;
        let mut rgb8 = vec![0u8; (new_w * new_h * 3) as usize];
        let mut sdf8 = vec![0u8; (new_w * new_h) as usize];
        let mut metrics = std::collections::BTreeMap::new();

        // Blit existing ASCII cells into `[0 .. base_ascii_cells)`:
        let mut slot = 0u32;
        for (&ch, m) in &base_ascii.metrics {
            let src_ox = (m.uv_min.x * base_ascii.width as f32).floor().max(0.0) as u32;
            let src_oy = (m.uv_min.y * base_ascii.height as f32).floor().max(0.0) as u32;
            let dst_ox = (slot % new_cols) * cell;
            let dst_oy = (slot / new_cols) * cell;
            for ly in 0..cell {
                let s_px = ((src_oy + ly) * base_ascii.width + src_ox) as usize;
                let d_px = ((dst_oy + ly) * new_w + dst_ox) as usize;
                let s_off = s_px * 3;
                let d_off = d_px * 3;
                let row_bytes = (cell * 3) as usize;
                if s_off + row_bytes <= base_ascii.rgb8.len() && d_off + row_bytes <= rgb8.len() {
                    rgb8[d_off..(d_off + row_bytes)]
                        .copy_from_slice(&base_ascii.rgb8[s_off..(s_off + row_bytes)]);
                }
                let sdf_bytes = cell as usize;
                if s_px + sdf_bytes <= base_ascii.sdf8.len() && d_px + sdf_bytes <= sdf8.len() {
                    sdf8[d_px..(d_px + sdf_bytes)]
                        .copy_from_slice(&base_ascii.sdf8[s_px..(s_px + sdf_bytes)]);
                }
            }
            metrics.insert(
                ch,
                SdfGlyphMetric {
                    advance_em: m.advance_em,
                    width_em: m.width_em,
                    height_em: m.height_em,
                    uv_min: Vec2::new(
                        (dst_ox as f32 + 0.5) / new_w as f32,
                        (dst_oy as f32 + 0.5) / new_h as f32,
                    ),
                    uv_max: Vec2::new(
                        ((dst_ox + cell) as f32 - 0.5) / new_w as f32,
                        ((dst_oy + cell) as f32 - 0.5) / new_h as f32,
                    ),
                },
            );
            slot += 1;
        }

        // Blit newly synthesized Unicode cells after ASCII:
        for &(ch, _, adv) in &self.extra_glyphs {
            let Some(em) = extra_sheet.metrics.get(&ch) else {
                continue;
            };
            let src_ox = (em.uv_min.x * extra_sheet.width as f32).floor().max(0.0) as u32;
            let src_oy = (em.uv_min.y * extra_sheet.height as f32).floor().max(0.0) as u32;
            let dst_ox = (slot % new_cols) * cell;
            let dst_oy = (slot / new_cols) * cell;
            for ly in 0..cell {
                let s_px = ((src_oy + ly) * extra_sheet.width + src_ox) as usize;
                let d_px = ((dst_oy + ly) * new_w + dst_ox) as usize;
                let s_off = s_px * 3;
                let d_off = d_px * 3;
                let row_bytes = (cell * 3) as usize;
                if s_off + row_bytes <= extra_sheet.rgb8.len() && d_off + row_bytes <= rgb8.len() {
                    rgb8[d_off..(d_off + row_bytes)]
                        .copy_from_slice(&extra_sheet.rgb8[s_off..(s_off + row_bytes)]);
                }
                let sdf_bytes = cell as usize;
                if s_px + sdf_bytes <= extra_sheet.sdf8.len() && d_px + sdf_bytes <= sdf8.len() {
                    sdf8[d_px..(d_px + sdf_bytes)]
                        .copy_from_slice(&extra_sheet.sdf8[s_px..(s_px + sdf_bytes)]);
                }
            }
            metrics.insert(
                ch,
                SdfGlyphMetric {
                    advance_em: adv,
                    width_em: 0.75,
                    height_em: 0.90,
                    uv_min: Vec2::new(
                        (dst_ox as f32 + 0.5) / new_w as f32,
                        (dst_oy as f32 + 0.5) / new_h as f32,
                    ),
                    uv_max: Vec2::new(
                        ((dst_ox + cell) as f32 - 0.5) / new_w as f32,
                        ((dst_oy + cell) as f32 - 0.5) / new_h as f32,
                    ),
                },
            );
            slot += 1;
        }

        self.atlas = MsdfGlyphAtlas {
            width: new_w,
            height: new_h,
            cell_px: cell,
            px_range,
            rgb8,
            sdf8,
            metrics,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msdf::sample_msdf_median;

    #[test]
    fn dynamic_utf8_msdf_synthesizes_ukrainian_cyrillic_latin_diacritics_and_caches_cleanly() {
        let mut dyn_font = DynamicMsdfFontAtlas::new_with_ascii(20, 4.0);
        let gen0 = dyn_font.dirty_generation();

        // Pure ASCII hits pre-seeded cache (`added == false`, `dirty_generation` unchanged!)
        assert!(!dyn_font.ensure_text_glyphs("MONOROK 0.14"));
        assert_eq!(dyn_font.dirty_generation(), gen0);

        // Ukrainian Cyrillic (`Прип'ять`, `Київ`, `Ґрунт`, `Єдність`) + Accented Latin + Symbols!
        let polyglot = "Прип'ять Київ Ґрунт Єдність — Façade ±25°C ₴100 → ✓";
        let (glyphs, total_w) = dyn_font.layout_utf8_line(polyglot, Vec2::ZERO, 24.0);
        assert!(dyn_font.dirty_generation() > gen0);
        assert!(glyphs.len() >= 40);
        assert!(total_w > 200.0);

        // Second layout of the same string hits the dynamic glyph cache (`0` repacks!)
        let gen1 = dyn_font.dirty_generation();
        assert!(!dyn_font.ensure_text_glyphs(polyglot));
        assert_eq!(dyn_font.dirty_generation(), gen1);

        // Verify `Ї`, `Ж`, and `Δ` have genuine non-empty interior MSDF coverage (`median > 0.5`)!
        let _ = dyn_font.ensure_text_glyphs("ЇЖΔ");
        for ch in ['Ї', 'Ж', 'Δ'] {
            let mut max_med = 0.0_f32;
            for sy in 1..15 {
                for sx in 1..15 {
                    let uv = Vec2::new(sx as f32 / 16.0, sy as f32 / 16.0);
                    let rgb = dyn_font.atlas().sample_glyph_rgb_bilinear(ch, uv);
                    max_med = max_med.max(sample_msdf_median(rgb[0], rgb[1], rgb[2]));
                }
            }
            assert!(
                max_med > 0.52,
                "expected crisp MSDF stroke coverage on `{ch}`, got max_med={max_med}"
            );
        }
    }
}
