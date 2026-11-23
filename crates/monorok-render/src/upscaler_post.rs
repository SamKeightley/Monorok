//! Pluggable `Modern`-tier temporal upscaler (`TemporalUpscaler`, `FsrTemporalUpscaler` with
//! `EASU` + `YCoCg` 3x3 variance clipping + `RCAS`) and full `PostProcessStack` (thin-lens bokeh
//! Depth of Field, velocity-guided Motion Blur, Dual-Kawase HDR Bloom, and trilinear `16x16x16`
//! 3D Color-Grading LUT) (`SPEC.md REN-M06`, `REN-M07`).

use monorok_core::{Vec2, Vec3};

use crate::{apply_tonemap, TonemapOperator};

#[inline]
fn luma(c: Vec3) -> f32 {
    c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722
}

#[inline]
fn rgb_to_ycocg(c: Vec3) -> Vec3 {
    Vec3::new(
        0.25 * c.x + 0.5 * c.y + 0.25 * c.z,
        0.5 * c.x - 0.5 * c.z,
        -0.25 * c.x + 0.5 * c.y - 0.25 * c.z,
    )
}

#[inline]
fn ycocg_to_rgb(ycc: Vec3) -> Vec3 {
    let tmp = ycc.x - ycc.z;
    Vec3::new(
        (tmp + ycc.y).max(0.0),
        (ycc.x + ycc.z).max(0.0),
        (tmp - ycc.y).max(0.0),
    )
}

fn fetch_clamped(buf: &[Vec3], w: u32, h: u32, x: i32, y: i32) -> Vec3 {
    if buf.is_empty() || w == 0 || h == 0 {
        return Vec3::ZERO;
    }
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    buf[cy * (w as usize) + cx]
}

fn sample_bilinear(buf: &[Vec3], w: u32, h: u32, uv: Vec2) -> Vec3 {
    let fx = uv.x.clamp(0.0, 1.0) * (w as f32) - 0.5;
    let fy = uv.y.clamp(0.0, 1.0) * (h as f32) - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);

    let c00 = fetch_clamped(buf, w, h, x0, y0);
    let c10 = fetch_clamped(buf, w, h, x0 + 1, y0);
    let c01 = fetch_clamped(buf, w, h, x0, y0 + 1);
    let c11 = fetch_clamped(buf, w, h, x0 + 1, y0 + 1);

    c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
}

// ============================================================================
// Pluggable Temporal Upscaler & Clean-Room `FsrTemporalUpscaler` (`REN-M06`)
// ============================================================================

/// Per-frame jittered low-resolution HDR and motion-vector inputs for [`TemporalUpscaler`] (`REN-M06`).
#[derive(Clone, Copy, Debug)]
pub struct UpscaleInput<'a> {
    pub render_width: u32,
    pub render_height: u32,
    pub linear_hdr: &'a [Vec3],
    pub motion_vectors_uv: &'a [Vec2],
    pub jitter_offset_px: Vec2,
    pub reset_history: bool,
}

/// Pluggable temporal super-resolution interface (`FSR 2/3`, `DLSS`, `XeSS`, `TAAU`) (`REN-M06`).
pub trait TemporalUpscaler {
    fn name(&self) -> &'static str;
    fn output_resolution(&self) -> (u32, u32);
    fn upscale_frame(&mut self, input: &UpscaleInput<'_>) -> Vec<Vec3>;
}

/// Clean-room FidelityFX-style temporal super-resolution upscaler (`EASU` directional spatial
/// reconstruction + `YCoCg` 3x3 variance AABB history clipping + `RCAS` sharpening) (`REN-M06`).
#[derive(Clone, Debug)]
pub struct FsrTemporalUpscaler {
    pub display_width: u32,
    pub display_height: u32,
    /// Contrast-adaptive sharpening attenuation in stops (`0.0` = sharpest, `2.0` = subtle).
    pub sharpness_stops: f32,
    /// Exponential blend factor for current jittered sample (`0.08` default).
    pub current_frame_weight: f32,
    history_hdr: Vec<Vec3>,
    has_history: bool,
}

impl FsrTemporalUpscaler {
    #[must_use]
    pub fn new(display_width: u32, display_height: u32) -> Self {
        let dw = display_width.max(1);
        let dh = display_height.max(1);
        Self {
            display_width: dw,
            display_height: dh,
            sharpness_stops: 0.25,
            current_frame_weight: 0.12,
            history_hdr: vec![Vec3::ZERO; (dw * dh) as usize],
            has_history: false,
        }
    }

    fn easu_sample(inp: &UpscaleInput<'_>, rx: f32, ry: f32) -> Vec3 {
        let rw = inp.render_width;
        let rh = inp.render_height;
        let ix = rx.floor() as i32;
        let iy = ry.floor() as i32;

        // Estimate local luminance edge direction `(dir_x, dir_y)` from central cross.
        let l_w = luma(fetch_clamped(inp.linear_hdr, rw, rh, ix - 1, iy));
        let l_e = luma(fetch_clamped(inp.linear_hdr, rw, rh, ix + 1, iy));
        let l_n = luma(fetch_clamped(inp.linear_hdr, rw, rh, ix, iy - 1));
        let l_s = luma(fetch_clamped(inp.linear_hdr, rw, rh, ix, iy + 1));
        let grad = Vec2::new(l_e - l_w, l_s - l_n);
        let edge_len = grad.length();
        // Tangent runs perpendicular to gradient; stretch kernel slightly along edge, tighten across gradient.
        let dir = if edge_len > 1e-4 {
            Vec2::new(-grad.y / edge_len, grad.x / edge_len)
        } else {
            Vec2::new(1.0, 0.0)
        };
        let aniso = (1.0 + edge_len * 2.0).clamp(1.0, 2.0);

        let mut accum = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        let mut box_min = Vec3::splat(f32::INFINITY);
        let mut box_max = Vec3::splat(f32::NEG_INFINITY);

        // 12-tap (4x4 minus outer 4 corners) anisotropic Lanczos2 approximation.
        for dy in -1i32..=2 {
            for dx in -1i32..=2 {
                if (dx == -1 || dx == 2) && (dy == -1 || dy == 2) {
                    continue;
                }
                let sx = ix + dx;
                let sy = iy + dy;
                let c = fetch_clamped(inp.linear_hdr, rw, rh, sx, sy);
                if (0..=1).contains(&dx) && (0..=1).contains(&dy) {
                    box_min = box_min.min(c);
                    box_max = box_max.max(c);
                }
                let delta = Vec2::new((sx as f32) - rx, (sy as f32) - ry);
                let along = delta.dot(dir) / aniso;
                let across = (delta.x * dir.y - delta.y * dir.x) * aniso;
                let d2 = along * along + across * across;
                if d2 < 4.0 {
                    // Smooth windowed cubic lobe `(1 - d^2/4)^2 * (1 - 0.65 * d^2)`.
                    let win = 1.0 - d2 * 0.25;
                    let w = (1.0 - 0.65 * d2) * win * win;
                    accum += c * w;
                    w_sum += w;
                }
            }
        }

        if w_sum.abs() > 1e-5 {
            // Ringing suppression: clamp reconstructed sample to 2x2 texel AABB.
            (accum / w_sum).max(box_min).min(box_max)
        } else {
            fetch_clamped(inp.linear_hdr, rw, rh, ix, iy)
        }
    }

    fn ycocg_variance_bounds(inp: &UpscaleInput<'_>, cx: i32, cy: i32) -> (Vec3, Vec3) {
        let mut m1 = Vec3::ZERO;
        let mut m2 = Vec3::ZERO;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let ycc = rgb_to_ycocg(fetch_clamped(
                    inp.linear_hdr,
                    inp.render_width,
                    inp.render_height,
                    cx + dx,
                    cy + dy,
                ));
                m1 += ycc;
                m2 += ycc.component_mul(ycc);
            }
        }
        let mu = m1 / 9.0;
        let var = (m2 / 9.0 - mu.component_mul(mu)).max(Vec3::ZERO);
        let sigma = Vec3::new(var.x.sqrt(), var.y.sqrt(), var.z.sqrt());
        let gamma = 1.25;
        (mu - sigma * gamma, mu + sigma * gamma)
    }

    fn apply_rcas(&self, buf: &[Vec3]) -> Vec<Vec3> {
        let w = self.display_width;
        let h = self.display_height;
        let sharp_scale = 2.0_f32.powf(-self.sharpness_stops.clamp(0.0, 4.0));
        let mut out = Vec::with_capacity(buf.len());

        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let c = fetch_clamped(buf, w, h, x, y);
                let n = fetch_clamped(buf, w, h, x, y - 1);
                let s = fetch_clamped(buf, w, h, x, y + 1);
                let e = fetch_clamped(buf, w, h, x + 1, y);
                let west = fetch_clamped(buf, w, h, x - 1, y);

                let lc = luma(c);
                let ln = luma(n);
                let ls = luma(s);
                let le = luma(e);
                let lw = luma(west);

                let min_l = lc.min(ln.min(ls).min(le.min(lw)));
                let max_l = lc.max(ln.max(ls).max(le.max(lw))).max(1e-4);
                let contrast = (max_l - min_l) / max_l;
                // Attenuate sharpening near extreme contrast edges to prevent halos.
                let lobe = (-0.18 * (1.0 - contrast) * sharp_scale).clamp(-0.22, 0.0);
                let denom = (1.0 + 4.0 * lobe).max(0.2);
                let sharpened = ((n + s + e + west) * lobe + c) / denom;
                out.push(sharpened.max(Vec3::ZERO));
            }
        }
        out
    }
}

impl TemporalUpscaler for FsrTemporalUpscaler {
    fn name(&self) -> &'static str {
        "FsrTemporalUpscaler (EASU + YCoCg TAAU + RCAS)"
    }

    fn output_resolution(&self) -> (u32, u32) {
        (self.display_width, self.display_height)
    }

    fn upscale_frame(&mut self, input: &UpscaleInput<'_>) -> Vec<Vec3> {
        let dw = self.display_width;
        let dh = self.display_height;
        let rw = input.render_width.max(1);
        let rh = input.render_height.max(1);
        let out_count = (dw * dh) as usize;
        if self.history_hdr.len() != out_count {
            self.history_hdr.assign_or_resize(out_count);
            self.has_history = false;
        }
        if input.reset_history {
            self.has_history = false;
        }

        let mut temporal_resolved = Vec::with_capacity(out_count);
        for oy in 0..dh {
            for ox in 0..dw {
                let uv = Vec2::new(
                    ((ox as f32) + 0.5) / (dw as f32),
                    ((oy as f32) + 0.5) / (dh as f32),
                );
                let rx = uv.x * (rw as f32) - 0.5 - input.jitter_offset_px.x;
                let ry = uv.y * (rh as f32) - 0.5 - input.jitter_offset_px.y;
                let spatial = Self::easu_sample(input, rx, ry);

                let mv_x = (uv.x * (rw as f32)).floor().clamp(0.0, (rw - 1) as f32) as usize;
                let mv_y = (uv.y * (rh as f32)).floor().clamp(0.0, (rh - 1) as f32) as usize;
                let mv = input
                    .motion_vectors_uv
                    .get(mv_y * (rw as usize) + mv_x)
                    .copied()
                    .unwrap_or(Vec2::ZERO);
                let prev_uv = uv + mv;
                let in_bounds =
                    (0.0..=1.0).contains(&prev_uv.x) && (0.0..=1.0).contains(&prev_uv.y);

                let resolved = if self.has_history && in_bounds {
                    let hist_rgb = sample_bilinear(&self.history_hdr, dw, dh, prev_uv);
                    let (ycc_min, ycc_max) =
                        Self::ycocg_variance_bounds(input, mv_x as i32, mv_y as i32);
                    let clamped_hist =
                        ycocg_to_rgb(rgb_to_ycocg(hist_rgb).max(ycc_min).min(ycc_max));

                    // Karis Reinhard-luma HDR weighting prevents subpixel firefly flicker.
                    let w_cur = self.current_frame_weight / (1.0 + luma(spatial));
                    let w_his = (1.0 - self.current_frame_weight) / (1.0 + luma(clamped_hist));
                    (spatial * w_cur + clamped_hist * w_his) / (w_cur + w_his).max(1e-6)
                } else {
                    spatial
                };
                temporal_resolved.push(resolved);
            }
        }

        self.history_hdr.clone_from(&temporal_resolved);
        self.has_history = true;
        self.apply_rcas(&temporal_resolved)
    }
}

trait VecResizeExt {
    fn assign_or_resize(&mut self, len: usize);
}

impl VecResizeExt for Vec<Vec3> {
    fn assign_or_resize(&mut self, len: usize) {
        self.clear();
        self.resize(len, Vec3::ZERO);
    }
}

// ============================================================================
// Post-Processing Stack: Bokeh DoF, Motion Blur, Bloom & 3D LUT (`REN-M07`)
// ============================================================================

/// `16 x 16 x 16` trilinear 3D color-grading lookup table (`REN-M07`).
#[derive(Clone, Debug)]
pub struct ColorGradingLut3D {
    pub dim: usize,
    pub voxels: Vec<Vec3>,
}

impl Default for ColorGradingLut3D {
    fn default() -> Self {
        Self::identity()
    }
}

impl ColorGradingLut3D {
    pub const DEFAULT_DIM: usize = 16;

    /// Neutral 1:1 identity `16x16x16` 3D LUT.
    #[must_use]
    pub fn identity() -> Self {
        let d = Self::DEFAULT_DIM;
        let mut voxels = Vec::with_capacity(d * d * d);
        let denom = (d - 1) as f32;
        for b in 0..d {
            for g in 0..d {
                for r in 0..d {
                    voxels.push(Vec3::new(
                        (r as f32) / denom,
                        (g as f32) / denom,
                        (b as f32) / denom,
                    ));
                }
            }
        }
        Self { dim: d, voxels }
    }

    /// Builds a stylized S-curve contrast + warm highlight / cool shadow 3D LUT (`REN-M07`).
    #[must_use]
    pub fn cinematic_warm_contrast(contrast: f32, warmth: f32) -> Self {
        let mut lut = Self::identity();
        let k = contrast.clamp(0.5, 2.5);
        for v in &mut lut.voxels {
            let curve = |x: f32| ((x - 0.5) * k + 0.5).clamp(0.0, 1.0);
            let lum = luma(*v);
            v.x = (curve(v.x) + warmth * lum * 0.08).clamp(0.0, 1.0);
            v.y = curve(v.y);
            v.z = (curve(v.z) - warmth * (1.0 - lum) * 0.06).clamp(0.0, 1.0);
        }
        lut
    }

    fn at(&self, r: usize, g: usize, b: usize) -> Vec3 {
        let d = self.dim;
        self.voxels[(b * d + g) * d + r]
    }

    /// Evaluates 8-corner trilinear interpolation across the 3D LUT (`REN-M07`).
    #[must_use]
    pub fn sample_trilinear(&self, rgb_01: Vec3) -> Vec3 {
        let max_i = (self.dim - 1) as f32;
        let rx = rgb_01.x.clamp(0.0, 1.0) * max_i;
        let gy = rgb_01.y.clamp(0.0, 1.0) * max_i;
        let bz = rgb_01.z.clamp(0.0, 1.0) * max_i;

        let r0 = (rx.floor() as usize).min(self.dim - 1);
        let g0 = (gy.floor() as usize).min(self.dim - 1);
        let b0 = (bz.floor() as usize).min(self.dim - 1);
        let r1 = (r0 + 1).min(self.dim - 1);
        let g1 = (g0 + 1).min(self.dim - 1);
        let b1 = (b0 + 1).min(self.dim - 1);

        let tr = rx - (r0 as f32);
        let tg = gy - (g0 as f32);
        let tb = bz - (b0 as f32);

        let c000 = self.at(r0, g0, b0);
        let c100 = self.at(r1, g0, b0);
        let c010 = self.at(r0, g1, b0);
        let c110 = self.at(r1, g1, b0);
        let c001 = self.at(r0, g0, b1);
        let c101 = self.at(r1, g0, b1);
        let c011 = self.at(r0, g1, b1);
        let c111 = self.at(r1, g1, b1);

        let z0 = c000.lerp(c100, tr).lerp(c010.lerp(c110, tr), tg);
        let z1 = c001.lerp(c101, tr).lerp(c011.lerp(c111, tr), tg);
        z0.lerp(z1, tb)
    }
}

/// Physical camera & artistic post-processing parameters (`REN-M07`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostProcessSettings {
    pub bloom_enabled: bool,
    pub bloom_threshold: f32,
    pub bloom_intensity: f32,
    pub bloom_levels: usize,
    pub dof_enabled: bool,
    pub focus_distance_m: f32,
    pub aperture_f_stops: f32,
    pub focal_length_mm: f32,
    pub max_coc_px: f32,
    pub motion_blur_enabled: bool,
    pub shutter_scale: f32,
    pub motion_blur_taps: usize,
    pub exposure_ev100: f32,
    pub tonemap: TonemapOperator,
}

impl Default for PostProcessSettings {
    fn default() -> Self {
        Self {
            bloom_enabled: true,
            bloom_threshold: 1.0,
            bloom_intensity: 0.08,
            bloom_levels: 3,
            dof_enabled: false,
            focus_distance_m: 8.0,
            aperture_f_stops: 2.8,
            focal_length_mm: 50.0,
            max_coc_px: 6.0,
            motion_blur_enabled: false,
            shutter_scale: 0.5,
            motion_blur_taps: 5,
            exposure_ev100: 0.0,
            tonemap: TonemapOperator::AgX,
        }
    }
}

/// Computes the signed physical thin-lens Circle of Confusion (`CoC`) radius in pixels (`REN-M07`).
#[must_use]
pub fn compute_coc_radius_px(depth_m: f32, settings: &PostProcessSettings) -> f32 {
    let z = depth_m.max(0.05);
    let focus = settings.focus_distance_m.max(0.1);
    let f_m = settings.focal_length_mm.max(1.0) * 0.001;
    let aperture_d = f_m / settings.aperture_f_stops.max(0.7);
    let defocus = (z - focus).abs() / z;
    let sensor_coc = aperture_d * (f_m / (focus - f_m).max(0.01)) * defocus;
    // Full-frame 24 mm sensor height at 1080p -> `1080 / 0.024 = 45,000` pixels per metre.
    (sensor_coc * 45_000.0).clamp(0.0, settings.max_coc_px.max(0.0))
}

/// Complete `Modern` & `HighEnd` post-processing pipeline (`DoF -> MotionBlur -> Bloom -> AgX -> 3D LUT`) (`REN-M07`).
#[derive(Clone, Debug, Default)]
pub struct PostProcessStack {
    pub settings: PostProcessSettings,
    pub lut: ColorGradingLut3D,
}

impl PostProcessStack {
    #[must_use]
    pub fn new(settings: PostProcessSettings, lut: ColorGradingLut3D) -> Self {
        Self { settings, lut }
    }

    fn pass_bokeh_dof(&self, hdr: &[Vec3], depths: &[f32], w: u32, h: u32) -> Vec<Vec3> {
        let n = (w * h) as usize;
        let cocs: Vec<f32> = depths
            .iter()
            .take(n)
            .map(|&z| compute_coc_radius_px(z, &self.settings))
            .collect();
        let golden_angle = 2.399_963_1_f32;
        let samples = 8usize;
        let mut out = Vec::with_capacity(n);

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let center_coc = cocs.get(idx).copied().unwrap_or(0.0);
                if center_coc < 0.35 {
                    out.push(hdr[idx]);
                    continue;
                }
                let mut accum = hdr[idx];
                let mut w_sum = 1.0f32;
                for i in 1..=samples {
                    let r = ((i as f32) / (samples as f32)).sqrt() * center_coc;
                    let theta = (i as f32) * golden_angle;
                    let sx = (x as f32 + theta.cos() * r).round() as i32;
                    let sy = (y as f32 + theta.sin() * r).round() as i32;
                    let c_s = fetch_clamped(hdr, w, h, sx, sy);
                    let qx = sx.clamp(0, w as i32 - 1) as usize;
                    let qy = sy.clamp(0, h as i32 - 1) as usize;
                    let sample_coc = cocs.get(qy * (w as usize) + qx).copied().unwrap_or(0.0);
                    // Prevent sharp in-focus foreground pixels from bleeding into background blur.
                    let weight = if depths.get(qy * (w as usize) + qx).copied().unwrap_or(0.0)
                        < depths.get(idx).copied().unwrap_or(0.0)
                    {
                        (sample_coc / center_coc.max(1e-4)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    accum += c_s * weight;
                    w_sum += weight;
                }
                out.push(accum / w_sum);
            }
        }
        out
    }

    fn pass_motion_blur(&self, hdr: &[Vec3], mvs: &[Vec2], w: u32, h: u32) -> Vec<Vec3> {
        let taps = self.settings.motion_blur_taps.max(3) | 1;
        let half = (taps / 2) as i32;
        let mut out = Vec::with_capacity((w * h) as usize);

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let raw_v =
                    mvs.get(idx).copied().unwrap_or(Vec2::ZERO) * self.settings.shutter_scale;
                let v_len = raw_v.length();
                if v_len < 1e-4 {
                    out.push(hdr[idx]);
                    continue;
                }
                let vel = if v_len > 0.08 {
                    raw_v * (0.08 / v_len)
                } else {
                    raw_v
                };
                let base_uv = Vec2::new(
                    ((x as f32) + 0.5) / (w as f32),
                    ((y as f32) + 0.5) / (h as f32),
                );
                let mut sum = Vec3::ZERO;
                for t in -half..=half {
                    let frac = (t as f32) / (half.max(1) as f32) * 0.5;
                    sum += sample_bilinear(hdr, w, h, base_uv + vel * frac);
                }
                out.push(sum / (taps as f32));
            }
        }
        out
    }

    fn pass_dual_kawase_bloom(&self, hdr: &[Vec3], w: u32, h: u32) -> Vec<Vec3> {
        let thresh = self.settings.bloom_threshold.max(0.0);
        let mut mips: Vec<(u32, u32, Vec<Vec3>)> = Vec::new();
        let bright: Vec<Vec3> = hdr
            .iter()
            .map(|&c| {
                let l = luma(c);
                if l <= thresh {
                    Vec3::ZERO
                } else {
                    c * ((l - thresh) / l.max(1e-4))
                }
            })
            .collect();
        mips.push((w, h, bright));

        let levels = self.settings.bloom_levels.clamp(1, 5);
        for _ in 0..levels {
            let (pw, ph, ref prev) = *mips.last().expect("at least 1 mip");
            let nw = (pw / 2).max(1);
            let nh = (ph / 2).max(1);
            let mut down = Vec::with_capacity((nw * nh) as usize);
            for y in 0..nh {
                for x in 0..nw {
                    let u = ((x as f32) + 0.5) / (nw as f32);
                    let v = ((y as f32) + 0.5) / (nh as f32);
                    let du = 0.5 / (pw as f32);
                    let dv = 0.5 / (ph as f32);
                    // 5-tap Dual-Kawase downsample (`center * 0.5 + 4 corners * 0.125`).
                    let c = sample_bilinear(prev, pw, ph, Vec2::new(u, v)) * 0.5
                        + (sample_bilinear(prev, pw, ph, Vec2::new(u - du, v - dv))
                            + sample_bilinear(prev, pw, ph, Vec2::new(u + du, v - dv))
                            + sample_bilinear(prev, pw, ph, Vec2::new(u - du, v + dv))
                            + sample_bilinear(prev, pw, ph, Vec2::new(u + du, v + dv)))
                            * 0.125;
                    down.push(c);
                }
            }
            mips.push((nw, nh, down));
        }

        while mips.len() > 1 {
            let (sw, sh, small) = mips.pop().expect("non-empty");
            let (lw, lh, ref mut large) = *mips.last_mut().expect("non-empty");
            let du = 1.0 / (sw as f32);
            let dv = 1.0 / (sh as f32);
            for y in 0..lh {
                for x in 0..lw {
                    let u = ((x as f32) + 0.5) / (lw as f32);
                    let v = ((y as f32) + 0.5) / (lh as f32);
                    let up = (sample_bilinear(&small, sw, sh, Vec2::new(u - du, v))
                        + sample_bilinear(&small, sw, sh, Vec2::new(u + du, v))
                        + sample_bilinear(&small, sw, sh, Vec2::new(u, v - dv))
                        + sample_bilinear(&small, sw, sh, Vec2::new(u, v + dv)))
                        * (1.0 / 6.0)
                        + (sample_bilinear(&small, sw, sh, Vec2::new(u - du, v - dv))
                            + sample_bilinear(&small, sw, sh, Vec2::new(u + du, v - dv))
                            + sample_bilinear(&small, sw, sh, Vec2::new(u - du, v + dv))
                            + sample_bilinear(&small, sw, sh, Vec2::new(u + du, v + dv)))
                            * (1.0 / 12.0);
                    large[(y * lw + x) as usize] += up;
                }
            }
        }
        mips.pop().map_or_else(Vec::new, |(_, _, b)| b)
    }

    /// Executes the enabled post-processing stages (`DoF`, `Motion Blur`, `Dual-Kawase Bloom`,
    /// `EV100 Exposure`, `AgX` / `ACES` tonemapping, and `16x16x16` 3D LUT grading) (`REN-M07`).
    #[must_use]
    pub fn evaluate(
        &self,
        width: u32,
        height: u32,
        linear_hdr: &[Vec3],
        linear_depths: &[f32],
        motion_vectors_uv: &[Vec2],
    ) -> Vec<Vec3> {
        let count = (width * height) as usize;
        if linear_hdr.len() < count || count == 0 {
            return Vec::new();
        }
        let mut working = if self.settings.dof_enabled && linear_depths.len() >= count {
            self.pass_bokeh_dof(linear_hdr, linear_depths, width, height)
        } else {
            linear_hdr[..count].to_vec()
        };

        if self.settings.motion_blur_enabled && motion_vectors_uv.len() >= count {
            working = self.pass_motion_blur(&working, motion_vectors_uv, width, height);
        }

        if self.settings.bloom_enabled && self.settings.bloom_intensity > 0.0 {
            let bloom = self.pass_dual_kawase_bloom(&working, width, height);
            let mix_t = self.settings.bloom_intensity.clamp(0.0, 1.0);
            for (px, b) in working.iter_mut().zip(bloom) {
                *px = px.lerp(b, mix_t);
            }
        }

        working
            .into_iter()
            .map(|hdr| {
                let mapped =
                    apply_tonemap(hdr, self.settings.exposure_ev100, self.settings.tonemap);
                self.lut.sample_trilinear(mapped)
            })
            .collect()
    }
}
