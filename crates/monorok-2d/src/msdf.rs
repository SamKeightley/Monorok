//! Analytical 3-channel Multi-channel Signed Distance Field (`MSDF`) glyph generator, edge
//! colorer, and `median(r, g, b)` screen-space evaluator preserving sharp corners at arbitrary
//! magnification (`SPEC.md TXT-002`).

use std::collections::BTreeMap;

use monorok_math::Vec2;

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

fn polygon_signed_area(verts: &[Vec2]) -> f32 {
    let n = verts.len();
    if n < 3 {
        return 0.0;
    }
    let mut area2 = 0.0_f32;
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        area2 += a.x * b.y - b.x * a.y;
    }
    area2 * 0.5
}

fn point_in_polygon(verts: &[Vec2], pt: Vec2) -> bool {
    let n = verts.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let vi = verts[i];
        let vj = verts[j];
        if ((vi.y > pt.y) != (vj.y > pt.y))
            && (pt.x < (vj.x - vi.x) * (pt.y - vi.y) / (vj.y - vi.y) + vi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn polygon_signed_distance(verts: &[Vec2], pt: Vec2) -> f32 {
    let n = verts.len();
    if n < 2 {
        return -1.0;
    }
    let mut min_d2 = f32::INFINITY;
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        let ab = b - a;
        let len_sq = ab.length_sq();
        let closest = if len_sq > 1e-12 {
            a + ab * ((pt - a).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            a
        };
        min_d2 = min_d2.min((pt - closest).length_sq());
    }
    let d = min_d2.sqrt();
    if point_in_polygon(verts, pt) {
        d
    } else {
        -d
    }
}

/// Exact analytical Euclidean signed distance to the CSG union of CCW outer contours minus CW holes.
fn eval_true_csg_signed_distance(contours: &[MsdfContour], pt: Vec2) -> f32 {
    let mut solid_sd = f32::NEG_INFINITY;
    let mut has_solid = false;
    for c in contours {
        if c.vertices.len() < 3 {
            continue;
        }
        if polygon_signed_area(&c.vertices) >= -1e-7 {
            solid_sd = solid_sd.max(polygon_signed_distance(&c.vertices, pt));
            has_solid = true;
        }
    }
    if !has_solid {
        return -1.0;
    }
    for c in contours {
        if c.vertices.len() >= 3 && polygon_signed_area(&c.vertices) < -1e-7 {
            let hole_sd = polygon_signed_distance(&c.vertices, pt);
            solid_sd = solid_sd.min(-hole_sd);
        }
    }
    solid_sd
}

/// 4-channel Multi-channel + True Signed Distance Field (`MTSDF`) glyph atlas (`TXT-002`).
/// Stores Chlumsky §4.5 bilinear-error-corrected `[R, G, B]` directional distances in `rgb8` and
/// exact CSG Euclidean signed distance in `sdf8` (uploaded in `Alpha`), preserving razor-sharp 90°
/// corners while mathematically eliminating stray bilinear interpolation specks around text!
#[derive(Clone, Debug)]
pub struct MsdfGlyphAtlas {
    pub width: u32,
    pub height: u32,
    pub cell_px: u32,
    pub px_range: f32,
    /// Packed 3-byte `[R, G, B]` MSDF texels (`width * height * 3`), where `128` (`0.5`) is on-contour.
    pub rgb8: Vec<u8>,
    /// Exact 1-byte Euclidean signed distance texels (`width * height`), packed into `Alpha` for `MTSDF`.
    pub sdf8: Vec<u8>,
    pub metrics: BTreeMap<char, SdfGlyphMetric>,
}

impl MsdfGlyphAtlas {
    /// Rasterizes polygonal glyph contours into an error-corrected 4-channel `MTSDF` atlas (`TXT-002`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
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
        let mut sdf8 = vec![0u8; (width * height) as usize];
        let mut metrics = BTreeMap::new();
        // Normalized distance range corresponding to `px_range` texels.
        let norm_range = (px_range.max(1.0) / (cell as f32)).max(0.05);

        let cell_usize = cell as usize;
        let mut cell_rgb = vec![[0.0_f32; 3]; cell_usize * cell_usize];
        let mut cell_sdf = vec![0.0_f32; cell_usize * cell_usize];
        let mut collapse = vec![false; cell_usize * cell_usize];

        for (idx, (ch, contours, advance_em)) in glyphs.iter().enumerate() {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;
            let ox = col * cell;
            let oy = row * cell;

            let contour_segs: Vec<Vec<MsdfSegment>> =
                contours.iter().map(color_contour_edges).collect();

            collapse.fill(false);

            for ly in 0..cell {
                for lx in 0..cell {
                    // Keep outermost 1-texel border strictly outside (`0.0`) as an inter-cell guard!
                    let u = (lx as f32 + 0.5) / (cell as f32);
                    let v = 1.0 - (ly as f32 + 0.5) / (cell as f32);
                    let pt = Vec2::new(u, v);

                    let true_sd = eval_true_csg_signed_distance(contours, pt);
                    let norm_sdf = ((true_sd / norm_range) * 0.5 + 0.5).clamp(0.0, 1.0);

                    let mut best_med = f32::NEG_INFINITY;
                    let (mut dr, mut dg, mut db) = (-1.0_f32, -1.0_f32, -1.0_f32);
                    for segs in &contour_segs {
                        let cr = eval_channel_distance(segs, pt, MSDF_RED);
                        let cg = eval_channel_distance(segs, pt, MSDF_GREEN);
                        let cb = eval_channel_distance(segs, pt, MSDF_BLUE);
                        let med = sample_msdf_median(cr, cg, cb);
                        if med > best_med {
                            best_med = med;
                            dr = cr;
                            dg = cg;
                            db = cb;
                        }
                    }

                    let to_norm = |d: f32| ((d / norm_range) * 0.5 + 0.5).clamp(0.0, 1.0);
                    let mut rgb_n = [to_norm(dr), to_norm(dg), to_norm(db)];
                    let med_n = sample_msdf_median(rgb_n[0], rgb_n[1], rgb_n[2]);
                    // Single-texel Chlumsky divergence guard (strips concave miter horns & overlap seams):
                    if (med_n - norm_sdf).abs() > 0.045
                        || lx == 0
                        || ly == 0
                        || lx + 1 == cell
                        || ly + 1 == cell
                    {
                        rgb_n = [norm_sdf; 3];
                    }

                    let slot = (ly as usize) * cell_usize + (lx as usize);
                    cell_rgb[slot] = rgb_n;
                    cell_sdf[slot] = norm_sdf;
                }
            }

            // Chlumsky §4.5 2x2 sub-texel bilinear interpolation error correction:
            // Detects adjacent texel pairs where distinct positive RGB channels cross over under
            // GPU linear filtering (`median(lerp(A, B))` phantom specks) and collapses them to `true_sdf`.
            for ly in 0..(cell_usize.saturating_sub(1)) {
                for lx in 0..(cell_usize.saturating_sub(1)) {
                    let i00 = ly * cell_usize + lx;
                    let i10 = i00 + 1;
                    let i01 = i00 + cell_usize;
                    let i11 = i01 + 1;
                    let c00 = cell_rgb[i00];
                    let c10 = cell_rgb[i10];
                    let c01 = cell_rgb[i01];
                    let c11 = cell_rgb[i11];
                    let s00 = cell_sdf[i00];
                    let s10 = cell_sdf[i10];
                    let s01 = cell_sdf[i01];
                    let s11 = cell_sdf[i11];

                    for (tx, ty) in [
                        (0.5_f32, 0.0_f32),
                        (0.0, 0.5),
                        (1.0, 0.5),
                        (0.5, 1.0),
                        (0.5, 0.5),
                    ] {
                        let bilerp_c = |ch: usize| {
                            let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
                            let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
                            top * (1.0 - ty) + bot * ty
                        };
                        let med_bi = sample_msdf_median(bilerp_c(0), bilerp_c(1), bilerp_c(2));
                        let sdf_bi = (s00 * (1.0 - tx) + s10 * tx) * (1.0 - ty)
                            + (s01 * (1.0 - tx) + s11 * tx) * ty;
                        if (med_bi - sdf_bi).abs() > 0.035 {
                            collapse[i00] = true;
                            collapse[i10] = true;
                            collapse[i01] = true;
                            collapse[i11] = true;
                            break;
                        }
                    }
                }
            }

            let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            for ly in 0..cell {
                for lx in 0..cell {
                    let is_border = lx == 0 || ly == 0 || lx + 1 == cell || ly + 1 == cell;
                    let slot = (ly as usize) * cell_usize + (lx as usize);
                    let s = if is_border { 0.0 } else { cell_sdf[slot] };
                    let rgb_n = if is_border || collapse[slot] {
                        [s; 3]
                    } else {
                        cell_rgb[slot]
                    };
                    let px_idx = ((oy + ly) * width + (ox + lx)) as usize;
                    let dst = px_idx * 3;
                    rgb8[dst] = to_u8(rgb_n[0]);
                    rgb8[dst + 1] = to_u8(rgb_n[1]);
                    rgb8[dst + 2] = to_u8(rgb_n[2]);
                    sdf8[px_idx] = to_u8(s);
                }
            }

            // Half-texel UV inset (`+0.5`..`-0.5`) so `gLinearSampler` never bleeds across cell borders!
            metrics.insert(
                *ch,
                SdfGlyphMetric {
                    advance_em: *advance_em,
                    width_em: 0.75,
                    height_em: 0.90,
                    uv_min: Vec2::new(
                        (ox as f32 + 0.5) / width as f32,
                        (oy as f32 + 0.5) / height as f32,
                    ),
                    uv_max: Vec2::new(
                        ((ox + cell) as f32 - 0.5) / width as f32,
                        ((oy + cell) as f32 - 0.5) / height as f32,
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
            sdf8,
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

fn rect_c(x0: f32, y0: f32, x1: f32, y1: f32) -> MsdfContour {
    MsdfContour {
        vertices: vec![
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
        ],
    }
}

fn diag_c(x0: f32, y0: f32, x1: f32, y1: f32, half_w: f32) -> MsdfContour {
    let p0 = Vec2::new(x0, y0);
    let p1 = Vec2::new(x1, y1);
    let dir = (p1 - p0).normalize_or_zero();
    let n = Vec2::new(-dir.y, dir.x) * half_w;
    MsdfContour {
        vertices: vec![p0 - n, p1 - n, p1 + n, p0 + n],
    }
}

/// Builds a crisp polygonal MSDF vector font atlas covering `A`..=`Z`, `0`..=`9`, and HUD symbols (`TXT-002`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_default_msdf_atlas(cell_px: u32, px_range: f32) -> MsdfGlyphAtlas {
    let v = Vec2::new;
    let l_stem = || rect_c(0.16, 0.15, 0.33, 0.85);
    let r_stem = || rect_c(0.67, 0.15, 0.84, 0.85);
    let top_b = || rect_c(0.16, 0.70, 0.84, 0.85);
    let mid_b = || rect_c(0.18, 0.43, 0.80, 0.57);
    let bot_b = || rect_c(0.16, 0.15, 0.84, 0.30);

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
            0.44,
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
            0.66,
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
            'A',
            vec![
                diag_c(0.18, 0.15, 0.48, 0.85, 0.085),
                diag_c(0.82, 0.15, 0.52, 0.85, 0.085),
                rect_c(0.26, 0.34, 0.74, 0.48),
            ],
            0.68,
        ),
        (
            'B',
            vec![
                l_stem(),
                rect_c(0.16, 0.70, 0.78, 0.85),
                rect_c(0.16, 0.43, 0.76, 0.57),
                rect_c(0.16, 0.15, 0.80, 0.30),
                rect_c(0.63, 0.50, 0.80, 0.85),
                rect_c(0.65, 0.15, 0.82, 0.50),
            ],
            0.66,
        ),
        ('C', vec![l_stem(), top_b(), bot_b()], 0.65),
        (
            'D',
            vec![
                l_stem(),
                rect_c(0.16, 0.70, 0.74, 0.85),
                rect_c(0.16, 0.15, 0.74, 0.30),
                rect_c(0.65, 0.22, 0.83, 0.78),
            ],
            0.67,
        ),
        (
            'E',
            vec![l_stem(), top_b(), rect_c(0.16, 0.43, 0.74, 0.57), bot_b()],
            0.64,
        ),
        (
            'F',
            vec![l_stem(), top_b(), rect_c(0.16, 0.43, 0.74, 0.57)],
            0.62,
        ),
        (
            'G',
            vec![
                l_stem(),
                top_b(),
                bot_b(),
                rect_c(0.67, 0.15, 0.84, 0.52),
                rect_c(0.48, 0.40, 0.84, 0.54),
            ],
            0.68,
        ),
        ('H', vec![l_stem(), r_stem(), mid_b()], 0.68),
        (
            'J',
            vec![
                rect_c(0.62, 0.15, 0.80, 0.85),
                rect_c(0.18, 0.15, 0.80, 0.30),
                rect_c(0.18, 0.15, 0.35, 0.42),
            ],
            0.62,
        ),
        (
            'K',
            vec![
                l_stem(),
                diag_c(0.30, 0.48, 0.82, 0.85, 0.08),
                diag_c(0.30, 0.54, 0.82, 0.15, 0.08),
            ],
            0.66,
        ),
        (
            'M',
            vec![
                l_stem(),
                r_stem(),
                diag_c(0.22, 0.82, 0.50, 0.42, 0.075),
                diag_c(0.78, 0.82, 0.50, 0.42, 0.075),
            ],
            0.72,
        ),
        (
            'N',
            vec![l_stem(), r_stem(), diag_c(0.24, 0.82, 0.76, 0.18, 0.08)],
            0.68,
        ),
        ('O', vec![l_stem(), r_stem(), top_b(), bot_b()], 0.68),
        (
            'P',
            vec![
                l_stem(),
                rect_c(0.16, 0.70, 0.82, 0.85),
                rect_c(0.16, 0.44, 0.82, 0.58),
                rect_c(0.65, 0.44, 0.82, 0.85),
            ],
            0.65,
        ),
        (
            'Q',
            vec![
                l_stem(),
                r_stem(),
                top_b(),
                bot_b(),
                diag_c(0.52, 0.34, 0.86, 0.10, 0.075),
            ],
            0.70,
        ),
        (
            'R',
            vec![
                l_stem(),
                rect_c(0.16, 0.70, 0.82, 0.85),
                rect_c(0.16, 0.44, 0.80, 0.58),
                rect_c(0.65, 0.44, 0.82, 0.85),
                diag_c(0.48, 0.48, 0.82, 0.15, 0.08),
            ],
            0.67,
        ),
        (
            'S',
            vec![
                top_b(),
                mid_b(),
                bot_b(),
                rect_c(0.16, 0.43, 0.33, 0.85),
                rect_c(0.67, 0.15, 0.84, 0.57),
            ],
            0.65,
        ),
        ('U', vec![l_stem(), r_stem(), bot_b()], 0.68),
        (
            'W',
            vec![
                l_stem(),
                r_stem(),
                diag_c(0.24, 0.18, 0.50, 0.56, 0.075),
                diag_c(0.76, 0.18, 0.50, 0.56, 0.075),
            ],
            0.74,
        ),
        (
            'X',
            vec![
                diag_c(0.18, 0.16, 0.82, 0.84, 0.08),
                diag_c(0.18, 0.84, 0.82, 0.16, 0.08),
            ],
            0.66,
        ),
        (
            'Y',
            vec![
                diag_c(0.18, 0.85, 0.50, 0.48, 0.08),
                diag_c(0.82, 0.85, 0.50, 0.48, 0.08),
                rect_c(0.41, 0.15, 0.59, 0.52),
            ],
            0.66,
        ),
        (
            'Z',
            vec![top_b(), bot_b(), diag_c(0.22, 0.22, 0.78, 0.78, 0.08)],
            0.65,
        ),
        (
            '0',
            vec![
                l_stem(),
                r_stem(),
                top_b(),
                bot_b(),
                diag_c(0.24, 0.22, 0.76, 0.78, 0.06),
            ],
            0.66,
        ),
        (
            '1',
            vec![
                rect_c(0.42, 0.15, 0.60, 0.85),
                rect_c(0.26, 0.15, 0.74, 0.29),
                diag_c(0.26, 0.68, 0.52, 0.84, 0.065),
            ],
            0.56,
        ),
        (
            '2',
            vec![
                top_b(),
                mid_b(),
                bot_b(),
                rect_c(0.67, 0.43, 0.84, 0.85),
                rect_c(0.16, 0.15, 0.33, 0.57),
            ],
            0.65,
        ),
        ('3', vec![top_b(), mid_b(), bot_b(), r_stem()], 0.65),
        (
            '4',
            vec![
                rect_c(0.16, 0.44, 0.33, 0.85),
                rect_c(0.16, 0.42, 0.84, 0.56),
                r_stem(),
            ],
            0.66,
        ),
        (
            '5',
            vec![
                top_b(),
                mid_b(),
                bot_b(),
                rect_c(0.16, 0.43, 0.33, 0.85),
                rect_c(0.67, 0.15, 0.84, 0.57),
            ],
            0.65,
        ),
        (
            '6',
            vec![
                l_stem(),
                top_b(),
                mid_b(),
                bot_b(),
                rect_c(0.67, 0.15, 0.84, 0.57),
            ],
            0.65,
        ),
        (
            '7',
            vec![top_b(), diag_c(0.76, 0.78, 0.36, 0.15, 0.085)],
            0.64,
        ),
        (
            '8',
            vec![l_stem(), r_stem(), top_b(), mid_b(), bot_b()],
            0.66,
        ),
        (
            '9',
            vec![
                r_stem(),
                top_b(),
                mid_b(),
                bot_b(),
                rect_c(0.16, 0.43, 0.33, 0.85),
            ],
            0.65,
        ),
        (
            ':',
            vec![
                rect_c(0.40, 0.58, 0.60, 0.74),
                rect_c(0.40, 0.24, 0.60, 0.40),
            ],
            0.38,
        ),
        ('.', vec![rect_c(0.38, 0.15, 0.60, 0.33)], 0.36),
        ('-', vec![rect_c(0.22, 0.43, 0.78, 0.57)], 0.54),
        (
            '+',
            vec![
                rect_c(0.20, 0.43, 0.80, 0.57),
                rect_c(0.43, 0.20, 0.57, 0.80),
            ],
            0.60,
        ),
        ('/', vec![diag_c(0.22, 0.15, 0.78, 0.85, 0.075)], 0.54),
        (
            '%',
            vec![
                diag_c(0.20, 0.16, 0.80, 0.84, 0.065),
                rect_c(0.18, 0.62, 0.40, 0.84),
                rect_c(0.60, 0.16, 0.82, 0.38),
            ],
            0.68,
        ),
        (
            '(',
            vec![
                rect_c(0.36, 0.22, 0.54, 0.78),
                diag_c(0.42, 0.74, 0.66, 0.86, 0.07),
                diag_c(0.42, 0.26, 0.66, 0.14, 0.07),
            ],
            0.46,
        ),
        (
            ')',
            vec![
                rect_c(0.46, 0.22, 0.64, 0.78),
                diag_c(0.58, 0.74, 0.34, 0.86, 0.07),
                diag_c(0.58, 0.26, 0.34, 0.14, 0.07),
            ],
            0.46,
        ),
        (
            '<',
            vec![
                diag_c(0.72, 0.80, 0.26, 0.50, 0.075),
                diag_c(0.26, 0.50, 0.72, 0.20, 0.075),
            ],
            0.56,
        ),
        (
            '>',
            vec![
                diag_c(0.28, 0.80, 0.74, 0.50, 0.075),
                diag_c(0.74, 0.50, 0.28, 0.20, 0.075),
            ],
            0.56,
        ),
        ('|', vec![rect_c(0.43, 0.12, 0.57, 0.88)], 0.38),
        (
            '&',
            vec![
                l_stem(),
                top_b(),
                mid_b(),
                bot_b(),
                diag_c(0.32, 0.56, 0.84, 0.15, 0.075),
            ],
            0.68,
        ),
        ('_', vec![rect_c(0.14, 0.10, 0.86, 0.22)], 0.62),
        (
            '[',
            vec![
                rect_c(0.28, 0.12, 0.44, 0.88),
                rect_c(0.28, 0.75, 0.68, 0.88),
                rect_c(0.28, 0.12, 0.68, 0.25),
            ],
            0.46,
        ),
        (
            ']',
            vec![
                rect_c(0.56, 0.12, 0.72, 0.88),
                rect_c(0.32, 0.75, 0.72, 0.88),
                rect_c(0.32, 0.12, 0.72, 0.25),
            ],
            0.46,
        ),
        (
            '=',
            vec![
                rect_c(0.20, 0.56, 0.80, 0.68),
                rect_c(0.20, 0.32, 0.80, 0.44),
            ],
            0.58,
        ),
        (
            '*',
            vec![
                rect_c(0.44, 0.26, 0.56, 0.78),
                diag_c(0.24, 0.34, 0.76, 0.70, 0.06),
                diag_c(0.24, 0.70, 0.76, 0.34, 0.06),
            ],
            0.56,
        ),
        (
            '#',
            vec![
                rect_c(0.28, 0.16, 0.40, 0.84),
                rect_c(0.60, 0.16, 0.72, 0.84),
                rect_c(0.16, 0.56, 0.84, 0.67),
                rect_c(0.16, 0.33, 0.84, 0.44),
            ],
            0.66,
        ),
        (
            ',',
            vec![
                rect_c(0.40, 0.20, 0.58, 0.34),
                diag_c(0.50, 0.24, 0.38, 0.11, 0.055),
            ],
            0.36,
        ),
        (
            '!',
            vec![
                rect_c(0.42, 0.38, 0.58, 0.86),
                rect_c(0.41, 0.14, 0.59, 0.29),
            ],
            0.38,
        ),
        (
            '?',
            vec![
                top_b(),
                rect_c(0.66, 0.50, 0.84, 0.85),
                rect_c(0.42, 0.44, 0.84, 0.57),
                rect_c(0.42, 0.34, 0.58, 0.56),
                rect_c(0.41, 0.14, 0.59, 0.28),
            ],
            0.62,
        ),
    ];
    MsdfGlyphAtlas::build_from_contours(&glyphs, cell_px, px_range)
}
