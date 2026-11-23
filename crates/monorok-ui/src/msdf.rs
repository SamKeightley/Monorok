//! Analytical 3-channel Multi-channel Signed Distance Field (`MSDF`) glyph generator, edge
//! colorer, and `median(r, g, b)` screen-space evaluator preserving sharp corners at arbitrary
//! magnification (`SPEC.md TXT-002`).

use std::collections::BTreeMap;

use monorok_core::Vec2;

use crate::SdfGlyphMetric;

/// Channel bitmask flags for Chlumsky-style MSDF edge coloring (`TXT-002`).
pub const MSDF_RED: u8 = 0b001;
pub const MSDF_GREEN: u8 = 0b010;
pub const MSDF_BLUE: u8 = 0b100;
pub const MSDF_YELLOW: u8 = MSDF_RED | MSDF_GREEN;
pub const MSDF_CYAN: u8 = MSDF_GREEN | MSDF_BLUE;
pub const MSDF_MAGENTA: u8 = MSDF_RED | MSDF_BLUE;
pub const MSDF_WHITE: u8 = MSDF_RED | MSDF_GREEN | MSDF_BLUE;

/// Directed linear contour edge with assigned RGB channel bitmask and per-endpoint corner flags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsdfSegment {
    pub p0: Vec2,
    pub p1: Vec2,
    pub color_mask: u8,
    pub prev_mask: u8,
    pub next_mask: u8,
}

/// Closed polygonal contour in normalized `[0, 1] x [0, 1]` glyph space (CCW = outer, CW = hole).
#[derive(Clone, Debug, PartialEq)]
pub struct MsdfContour {
    pub vertices: Vec<Vec2>,
}

/// Evaluates the exact 3-channel MSDF median `max(min(r, g), min(max(r, g), b))` (`TXT-002`).
#[must_use]
pub fn sample_msdf_median(r: f32, g: f32, b: f32) -> f32 {
    r.min(g).max(r.max(g).min(b))
}

/// Assigns distinct 2-channel colors (`YELLOW`, `CYAN`, `MAGENTA`) across sharp contour corners so
/// adjacent non-collinear edges never share identical channel masks (`TXT-002`).
#[must_use]
pub fn color_contour_edges(contour: &MsdfContour) -> Vec<MsdfSegment> {
    let n = contour.vertices.len();
    if n < 2 {
        return Vec::new();
    }
    let mut raw_edges: Vec<(Vec2, Vec2)> = (0..n)
        .map(|i| (contour.vertices[i], contour.vertices[(i + 1) % n]))
        .filter(|(a, b)| (*b - *a).length_sq() > 1e-10)
        .collect();

    if raw_edges.is_empty() {
        return Vec::new();
    }
    // A 3-edge sharp triangle needs 3 distinct 2-channel colors (`YELLOW`, `CYAN`, `MAGENTA`);
    // if `m == 1`, use `WHITE`; for any `m >= 2`, pick a valid non-repeating cycle.
    if raw_edges.len() == 1 {
        let (p0, p1) = raw_edges[0];
        return vec![MsdfSegment {
            p0,
            p1,
            color_mask: MSDF_WHITE,
            prev_mask: MSDF_WHITE,
            next_mask: MSDF_WHITE,
        }];
    }

    let palette = [MSDF_YELLOW, MSDF_CYAN, MSDF_MAGENTA];
    let m = raw_edges.len();
    let mut masks = Vec::with_capacity(m);
    for i in 0..m {
        if m % 3 == 1 && i == m - 1 {
            // Avoid matching `masks[0] == MSDF_YELLOW` and `masks[m-2] == MSDF_MAGENTA`:
            // split the last edge at its midpoint so `m + 1` edges cleanly alternate!
        }
        masks.push(palette[i % 3]);
    }
    if m % 3 == 1 {
        let (a, b) = raw_edges.pop().unwrap_or((Vec2::ZERO, Vec2::ZERO));
        let mid = (a + b) * 0.5;
        raw_edges.push((a, mid));
        raw_edges.push((mid, b));
        masks.pop();
        masks.push(MSDF_CYAN);
        masks.push(MSDF_MAGENTA);
    }

    let count = raw_edges.len();
    (0..count)
        .map(|i| MsdfSegment {
            p0: raw_edges[i].0,
            p1: raw_edges[i].1,
            color_mask: masks[i],
            prev_mask: masks[(i + count - 1) % count],
            next_mask: masks[(i + 1) % count],
        })
        .collect()
}

fn eval_channel_distance(segments: &[MsdfSegment], pt: Vec2, channel_bit: u8) -> f32 {
    let mut best_euclid = f32::INFINITY;
    let mut best_ortho = -1.0f32;
    let mut best_seg: Option<MsdfSegment> = None;

    for seg in segments {
        if (seg.color_mask & channel_bit) == 0 {
            continue;
        }
        let ab = seg.p1 - seg.p0;
        let len_sq = ab.length_sq().max(1e-12);
        let len = len_sq.sqrt();
        let dir = ab / len;
        let t = (pt - seg.p0).dot(dir).clamp(0.0, len);
        let closest = seg.p0 + dir * t;
        let diff = pt - closest;
        let euclid = diff.length();
        let ortho = if euclid > 1e-6 {
            (dir.x * diff.y - dir.y * diff.x).abs() / euclid
        } else {
            1.0
        };
        let is_closer = (euclid - best_euclid).abs() > 1e-6 && euclid < best_euclid;
        let is_tie_more_ortho = (euclid - best_euclid).abs() <= 1e-6 && ortho > best_ortho;
        if is_closer || is_tie_more_ortho {
            best_euclid = euclid;
            best_ortho = ortho;
            best_seg = Some(*seg);
        }
    }

    let Some(seg) = best_seg else {
        return -1.0;
    };
    let ab = seg.p1 - seg.p0;
    let len = ab.length().max(1e-6);
    let dir = ab / len;
    // CCW outer contour -> inward normal is `(-dir.y, dir.x)`.
    let n_in = Vec2::new(-dir.y, dir.x);
    let ap = pt - seg.p0;
    let d_perp = ap.dot(n_in);
    let along = ap.dot(dir);
    let sign = if d_perp >= 0.0 { 1.0 } else { -1.0 };

    if along < 0.0 {
        // Extend tangent past `p0` iff `prev_mask` does NOT share `channel_bit` (Chlumsky §4.4).
        if (seg.prev_mask & channel_bit) == 0 {
            d_perp
        } else {
            sign * best_euclid
        }
    } else if along > len {
        // Extend tangent past `p1` iff `next_mask` does NOT share `channel_bit`.
        if (seg.next_mask & channel_bit) == 0 {
            d_perp
        } else {
            sign * best_euclid
        }
    } else {
        d_perp
    }
}

/// 3-channel RGB8 Multi-channel Signed Distance Field glyph atlas (`TXT-002`).
#[derive(Clone, Debug)]
pub struct MsdfGlyphAtlas {
    pub width: u32,
    pub height: u32,
    pub cell_px: u32,
    pub px_range: f32,
    /// Packed 3-byte `[R, G, B]` texels (`width * height * 3`), where `128` (`0.5`) is on-contour.
    pub rgb8: Vec<u8>,
    pub metrics: BTreeMap<char, SdfGlyphMetric>,
}

impl MsdfGlyphAtlas {
    /// Rasterizes polygonal glyph contours into a 3-channel RGB8 MSDF atlas (`TXT-002`).
    #[must_use]
    pub fn build_from_contours(
        glyphs: &[(char, Vec<MsdfContour>, f32)],
        cell_px: u32,
        px_range: f32,
    ) -> Self {
        let cell = cell_px.max(8);
        let cols = (glyphs.len().max(1) as f32).sqrt().ceil() as u32;
        let rows = (glyphs.len().max(1) as u32).div_ceil(cols);
        let width = cols * cell;
        let height = rows * cell;
        let mut rgb8 = vec![0u8; (width * height * 3) as usize];
        let mut metrics = BTreeMap::new();
        // Normalized distance range corresponding to `px_range` texels.
        let norm_range = (px_range.max(1.0) / (cell as f32)).max(0.05);

        for (idx, (ch, contours, advance_em)) in glyphs.iter().enumerate() {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;
            let ox = col * cell;
            let oy = row * cell;

            let mut all_segs = Vec::new();
            for c in contours {
                all_segs.extend(color_contour_edges(c));
            }

            for ly in 0..cell {
                for lx in 0..cell {
                    // `y` in contour space increases upward (`0` bottom, `1` top).
                    let u = (lx as f32 + 0.5) / (cell as f32);
                    let v = 1.0 - (ly as f32 + 0.5) / (cell as f32);
                    let pt = Vec2::new(u, v);

                    let dr = eval_channel_distance(&all_segs, pt, MSDF_RED);
                    let dg = eval_channel_distance(&all_segs, pt, MSDF_GREEN);
                    let db = eval_channel_distance(&all_segs, pt, MSDF_BLUE);

                    let to_u8 = |d: f32| -> u8 {
                        (((d / norm_range) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
                    };
                    let dst = (((oy + ly) * width + (ox + lx)) * 3) as usize;
                    rgb8[dst] = to_u8(dr);
                    rgb8[dst + 1] = to_u8(dg);
                    rgb8[dst + 2] = to_u8(db);
                }
            }

            metrics.insert(
                *ch,
                SdfGlyphMetric {
                    advance_em: *advance_em,
                    width_em: 0.75,
                    height_em: 0.90,
                    uv_min: Vec2::new(ox as f32 / width as f32, oy as f32 / height as f32),
                    uv_max: Vec2::new(
                        (ox + cell) as f32 / width as f32,
                        (oy + cell) as f32 / height as f32,
                    ),
                },
            );
        }

        Self {
            width,
            height,
            cell_px: cell,
            px_range,
            rgb8,
            metrics,
        }
    }

    fn fetch_rgb(&self, x: u32, y: u32) -> [f32; 3] {
        let cx = x.min(self.width.saturating_sub(1));
        let cy = y.min(self.height.saturating_sub(1));
        let off = ((cy * self.width + cx) * 3) as usize;
        [
            f32::from(self.rgb8[off]) / 255.0,
            f32::from(self.rgb8[off + 1]) / 255.0,
            f32::from(self.rgb8[off + 2]) / 255.0,
        ]
    }

    /// Bilinearly samples the 3-channel MSDF atlas at `uv` (`[0, 1]^2` inside `codepoint`'s cell)
    /// and returns `[r, g, b]` in `[0.0, 1.0]` (`0.5` = exact contour boundary).
    #[must_use]
    pub fn sample_glyph_rgb_bilinear(&self, codepoint: char, glyph_uv: Vec2) -> [f32; 3] {
        let Some(m) = self.metrics.get(&codepoint) else {
            return [0.0; 3];
        };
        let u = m.uv_min.x + glyph_uv.x.clamp(0.0, 1.0) * (m.uv_max.x - m.uv_min.x);
        let v = m.uv_min.y + glyph_uv.y.clamp(0.0, 1.0) * (m.uv_max.y - m.uv_min.y);
        let fx = (u * self.width as f32 - 0.5).max(0.0);
        let fy = (v * self.height as f32 - 0.5).max(0.0);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = self.fetch_rgb(x0, y0);
        let c10 = self.fetch_rgb(x0 + 1, y0);
        let c01 = self.fetch_rgb(x0, y0 + 1);
        let c11 = self.fetch_rgb(x0 + 1, y0 + 1);

        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let top = c00[i] * (1.0 - tx) + c10[i] * tx;
            let bot = c01[i] * (1.0 - tx) + c11[i] * tx;
            out[i] = top * (1.0 - ty) + bot * ty;
        }
        out
    }

    /// Evaluates screen-space anti-aliased glyph opacity `[0.0, 1.0]` via `median(r, g, b)` (`TXT-002`).
    #[must_use]
    pub fn sample_coverage(&self, codepoint: char, glyph_uv: Vec2, screen_px_range: f32) -> f32 {
        let [r, g, b] = self.sample_glyph_rgb_bilinear(codepoint, glyph_uv);
        let sd = sample_msdf_median(r, g, b) - 0.5;
        (sd * screen_px_range.max(1.0) + 0.5).clamp(0.0, 1.0)
    }
}

/// Builds a default crisp polygonal MSDF vector font atlas (`'L'`, `'I'`, `'T'`, `'V'`, `'O'`) (`TXT-002`).
#[must_use]
pub fn build_default_msdf_atlas(cell_px: u32, px_range: f32) -> MsdfGlyphAtlas {
    let v = Vec2::new;
    let glyphs = vec![
        (
            'L',
            vec![MsdfContour {
                vertices: vec![
                    v(0.15, 0.15),
                    v(0.75, 0.15),
                    v(0.75, 0.35),
                    v(0.35, 0.35),
                    v(0.35, 0.85),
                    v(0.15, 0.85),
                ],
            }],
            0.62,
        ),
        (
            'I',
            vec![MsdfContour {
                vertices: vec![v(0.35, 0.15), v(0.65, 0.15), v(0.65, 0.85), v(0.35, 0.85)],
            }],
            0.45,
        ),
        (
            'T',
            vec![MsdfContour {
                vertices: vec![
                    v(0.40, 0.15),
                    v(0.60, 0.15),
                    v(0.60, 0.70),
                    v(0.85, 0.70),
                    v(0.85, 0.85),
                    v(0.15, 0.85),
                    v(0.15, 0.70),
                    v(0.40, 0.70),
                ],
            }],
            0.68,
        ),
        (
            'V',
            vec![MsdfContour {
                vertices: vec![
                    v(0.44, 0.15),
                    v(0.56, 0.15),
                    v(0.85, 0.85),
                    v(0.67, 0.85),
                    v(0.50, 0.40),
                    v(0.33, 0.85),
                    v(0.15, 0.85),
                ],
            }],
            0.68,
        ),
        (
            'O',
            vec![MsdfContour {
                vertices: vec![v(0.18, 0.15), v(0.82, 0.15), v(0.82, 0.85), v(0.18, 0.85)],
            }],
            0.70,
        ),
        (
            'P',
            vec![MsdfContour {
                vertices: vec![
                    v(0.18, 0.15),
                    v(0.38, 0.15),
                    v(0.38, 0.48),
                    v(0.78, 0.48),
                    v(0.78, 0.85),
                    v(0.18, 0.85),
                ],
            }],
            0.66,
        ),
        (
            'E',
            vec![MsdfContour {
                vertices: vec![
                    v(0.18, 0.15),
                    v(0.80, 0.15),
                    v(0.80, 0.32),
                    v(0.38, 0.32),
                    v(0.38, 0.68),
                    v(0.80, 0.68),
                    v(0.80, 0.85),
                    v(0.18, 0.85),
                ],
            }],
            0.66,
        ),
    ];
    MsdfGlyphAtlas::build_from_contours(&glyphs, cell_px, px_range)
}
