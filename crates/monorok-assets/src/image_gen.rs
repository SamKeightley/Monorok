//! Zero-dependency procedural `RGBA8` image generators and fluent CPU pixel filters (`AST-001`).

use monorok_core::{Color, Vec2};

/// CPU-side `RGBA8` image buffer with procedural constructors and chainable pixel transforms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProceduralImage {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

impl ProceduralImage {
    /// Creates a solid-color `width × height` image.
    #[must_use]
    pub fn solid(width: u32, height: u32, color: Color) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let px = color.to_rgba8();
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            rgba8.extend_from_slice(&px);
        }
        Self {
            width: w,
            height: h,
            rgba8,
        }
    }

    /// Generates a crisp `checks_x × checks_y` two-tone checkerboard pattern.
    #[must_use]
    pub fn checkerboard(
        width: u32,
        height: u32,
        checks_x: u32,
        checks_y: u32,
        c0: Color,
        c1: Color,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let cell_w = (w / checks_x.max(1)).max(1);
        let cell_h = (h / checks_y.max(1)).max(1);
        let p0 = c0.to_rgba8();
        let p1 = c1.to_rgba8();
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let odd = ((x / cell_w) + (y / cell_h)) & 1 == 1;
                rgba8.extend_from_slice(if odd { &p1 } else { &p0 });
            }
        }
        Self {
            width: w,
            height: h,
            rgba8,
        }
    }

    /// Generates a vertical (`horizontal == false`) or horizontal (`horizontal == true`) linear gradient.
    #[must_use]
    pub fn linear_gradient(
        width: u32,
        height: u32,
        horizontal: bool,
        start: Color,
        end: Color,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let t = if horizontal {
                    (x as f32) / ((w - 1).max(1) as f32)
                } else {
                    (y as f32) / ((h - 1).max(1) as f32)
                };
                rgba8.extend_from_slice(&start.lerp(end, t).to_rgba8());
            }
        }
        Self {
            width: w,
            height: h,
            rgba8,
        }
    }

    /// Generates a smooth radial glow/vignette gradient from `inner` at center to `outer` at edges.
    #[must_use]
    pub fn radial_gradient(
        width: u32,
        height: u32,
        sharpness: f32,
        inner: Color,
        outer: Color,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let cx = (w as f32) * 0.5;
        let cy = (h as f32) * 0.5;
        let radius = cx.min(cy).max(1.0);
        let exp = sharpness.clamp(0.2, 6.0);
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let d = Vec2::new((x as f32 + 0.5) - cx, (y as f32 + 0.5) - cy).length() / radius;
                let t = d.clamp(0.0, 1.0).powf(exp);
                rgba8.extend_from_slice(&inner.lerp(outer, t).to_rgba8());
            }
        }
        Self {
            width: w,
            height: h,
            rgba8,
        }
    }

    /// Generates a tileable cellular Voronoi distance texture (`cell_px` average cell size).
    #[must_use]
    pub fn voronoi_cellular(width: u32, height: u32, cell_px: u32, seed: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let step = cell_px.max(4);
        let cols = (w / step).max(1) as i32;
        let rows = (h / step).max(1) as i32;

        let site_for = |gx: i32, gy: i32| -> Vec2 {
            let wx = gx.rem_euclid(cols) as u32;
            let wy = gy.rem_euclid(rows) as u32;
            let mut hsh = seed ^ wx.wrapping_mul(0x9E37_79B9) ^ wy.wrapping_mul(0x85EB_CA6B);
            hsh ^= hsh >> 16;
            hsh = hsh.wrapping_mul(0x7FEB_352D);
            let jx = (hsh & 0xFFFF) as f32 / 65535.0;
            let jy = ((hsh >> 16) & 0xFFFF) as f32 / 65535.0;
            Vec2::new(
                (gx as f32 + jx) * (step as f32),
                (gy as f32 + jy) * (step as f32),
            )
        };

        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        let norm_d = (step as f32) * 1.05;
        for y in 0..h {
            let gy = (y / step) as i32;
            for x in 0..w {
                let gx = (x / step) as i32;
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let mut best_d2 = f32::INFINITY;
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let d2 = (p - site_for(gx + ox, gy + oy)).length_sq();
                        best_d2 = best_d2.min(d2);
                    }
                }
                let v = ((best_d2.sqrt() / norm_d).clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba8.extend_from_slice(&[v, v, v, 255]);
            }
        }
        Self {
            width: w,
            height: h,
            rgba8,
        }
    }

    /// Generates deterministic white/speckle noise with `density` in `[0.0, 1.0]`.
    #[must_use]
    pub fn white_noise(width: u32, height: u32, density: f32, seed: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let thresh = ((1.0 - density.clamp(0.0, 1.0)) * 65535.0) as u32;
        let mut s = seed ^ 0xA341_316C;
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let v = if (s & 0xFFFF) >= thresh {
                ((s >> 16) & 0xFF) as u8
            } else {
                18
            };
            rgba8.extend_from_slice(&[v, v, v, 255]);
        }
        Self {
            width: w,
            height: h,
            rgba8,
        }
    }

    /// Multiplies every pixel by `tint` (chainable).
    #[must_use]
    pub fn tinted(mut self, tint: Color) -> Self {
        let [tr, tg, tb, ta] = tint.to_rgba8();
        for px in self.rgba8.chunks_exact_mut(4) {
            px[0] = ((u16::from(px[0]) * u16::from(tr)) / 255) as u8;
            px[1] = ((u16::from(px[1]) * u16::from(tg)) / 255) as u8;
            px[2] = ((u16::from(px[2]) * u16::from(tb)) / 255) as u8;
            px[3] = ((u16::from(px[3]) * u16::from(ta)) / 255) as u8;
        }
        self
    }

    /// Converts RGB channels to perceptual Rec.709 luminance grayscale (chainable).
    #[must_use]
    pub fn grayscaled(mut self) -> Self {
        for px in self.rgba8.chunks_exact_mut(4) {
            let luma =
                (0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2]))
                    .round()
                    .clamp(0.0, 255.0) as u8;
            px[0] = luma;
            px[1] = luma;
            px[2] = luma;
        }
        self
    }

    /// Inverts RGB channels `(255 - c)` preserving alpha (chainable).
    #[must_use]
    pub fn inverted(mut self) -> Self {
        for px in self.rgba8.chunks_exact_mut(4) {
            px[0] = 255 - px[0];
            px[1] = 255 - px[1];
            px[2] = 255 - px[2];
        }
        self
    }

    /// Applies a separable `(2*radius + 1)` box blur across the image (chainable).
    #[must_use]
    pub fn box_blurred(mut self, radius: u32) -> Self {
        let r = radius.clamp(0, 8) as i32;
        if r == 0 {
            return self;
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let src = self.rgba8.clone();
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0u32; 4];
                let mut cnt = 0u32;
                for dy in -r..=r {
                    let sy = (y + dy).clamp(0, h - 1);
                    for dx in -r..=r {
                        let sx = (x + dx).clamp(0, w - 1);
                        let idx = ((sy * w + sx) * 4) as usize;
                        for c in 0..4 {
                            acc[c] += u32::from(src[idx + c]);
                        }
                        cnt += 1;
                    }
                }
                let dst = ((y * w + x) * 4) as usize;
                for c in 0..4 {
                    self.rgba8[dst + c] = (acc[c] / cnt) as u8;
                }
            }
        }
        self
    }
}
