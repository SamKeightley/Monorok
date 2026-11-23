//! Spatiotemporal Variance-Guided Filtering (`SVGF`) denoiser (`SPEC.md REN-H06`, `D-014`
//! Bevy Solari replacement).
//!
//! Combines temporal luminance moment accumulation `(mu1, mu2)` with disocclusion rejection and
//! multi-scale 5×5 edge-stopping `à-trous` wavelet passes weighted by surface normal, linear
//! Reverse-Z depth, and local luminance variance.

use monorok_core::Vec3;

/// Per-pixel noisy 1-spp ray-traced radiance + G-Buffer guide attributes (`REN-H06`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvgfPixelSample {
    pub radiance: Vec3,
    pub linear_depth: f32,
    pub normal: Vec3,
    pub roughness: f32,
}

#[inline]
fn luminance(rgb: Vec3) -> f32 {
    rgb.x * 0.2126 + rgb.y * 0.7152 + rgb.z * 0.0722
}

/// Spatiotemporal Variance-Guided Filtering (`SVGF`) history & wavelet denoiser (`REN-H06`).
#[derive(Clone, Debug)]
pub struct SvgfDenoiser {
    pub width: u32,
    pub height: u32,
    pub alpha_color: f32,
    pub alpha_moments: f32,
    pub phi_color: f32,
    pub phi_normal: f32,
    pub phi_depth: f32,
    history_radiance: Vec<Vec3>,
    history_normals: Vec<Vec3>,
    history_depths: Vec<f32>,
    moments: Vec<(f32, f32, u16)>,
}

impl SvgfDenoiser {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width.max(1) as usize) * (height.max(1) as usize);
        Self {
            width: width.max(1),
            height: height.max(1),
            alpha_color: 0.2,
            alpha_moments: 0.2,
            phi_color: 4.0,
            phi_normal: 128.0,
            phi_depth: 1.0,
            history_radiance: vec![Vec3::ZERO; len],
            history_normals: vec![Vec3::Z; len],
            history_depths: vec![0.0; len],
            moments: vec![(0.0, 0.0, 0); len],
        }
    }

    /// Accumulates temporal color and `(mu1, mu2)` luminance moments with normal/depth disocclusion checks.
    pub fn accumulate_temporal(&mut self, current: &[SvgfPixelSample]) -> Vec<(Vec3, f32)> {
        let count = (self.width as usize) * (self.height as usize);
        let mut out = Vec::with_capacity(count);

        for idx in 0..count.min(current.len()) {
            let s = current[idx];
            let luma = luminance(s.radiance);
            let (_, _, hist_len) = self.moments[idx];
            let prev_d = self.history_depths[idx];
            let depth_tol = 0.10 * s.linear_depth.abs().max(0.1);
            let valid_history = hist_len > 0
                && s.normal.dot(self.history_normals[idx]) >= 0.85
                && (s.linear_depth - prev_d).abs() <= depth_tol;

            let (accum_rad, mu1, mu2, next_len) = if valid_history {
                let next_n = hist_len.saturating_add(1).min(32);
                let a_col = self.alpha_color.max(1.0 / f32::from(next_n));
                let a_mom = self.alpha_moments.max(1.0 / f32::from(next_n));
                let rad = self.history_radiance[idx].lerp(s.radiance, a_col);
                let (pm1, pm2, _) = self.moments[idx];
                let m1 = pm1 + (luma - pm1) * a_mom;
                let m2 = pm2 + (luma * luma - pm2) * a_mom;
                (rad, m1, m2, next_n)
            } else {
                (s.radiance, luma, luma * luma, 1)
            };

            let variance = (mu2 - mu1 * mu1).max(0.0);
            self.history_radiance[idx] = accum_rad;
            self.history_normals[idx] = s.normal;
            self.history_depths[idx] = s.linear_depth;
            self.moments[idx] = (mu1, mu2, next_len);
            out.push((accum_rad, variance));
        }

        // Schied et al. 2017 §4.2: when temporal history < 4 frames, estimate variance spatially
        // over a 3x3 normal/depth-guided neighborhood so 1-spp noise is smoothed on frame 1.
        let w = self.width as usize;
        let h = self.height as usize;
        if out.len() == count {
            for py in 0..h {
                for px in 0..w {
                    let idx = py * w + px;
                    if self.moments[idx].2 >= 4 {
                        continue;
                    }
                    let g_p = current[idx];
                    let mut sum_w = 0.0_f32;
                    let mut sum_m1 = 0.0_f32;
                    let mut sum_m2 = 0.0_f32;
                    for dy in -1isize..=1 {
                        let ny = (py as isize + dy).clamp(0, h as isize - 1) as usize;
                        for dx in -1isize..=1 {
                            let nx = (px as isize + dx).clamp(0, w as isize - 1) as usize;
                            let q = ny * w + nx;
                            let g_q = current[q];
                            let wn = g_p.normal.dot(g_q.normal).max(0.0).powf(self.phi_normal);
                            let wz = (-(g_p.linear_depth - g_q.linear_depth).abs()
                                / (self.phi_depth + 1e-4))
                                .exp();
                            let wt = wn * wz;
                            let (qm1, qm2, _) = self.moments[q];
                            sum_w += wt;
                            sum_m1 += qm1 * wt;
                            sum_m2 += qm2 * wt;
                        }
                    }
                    if sum_w > 1e-5 {
                        let sm1 = sum_m1 / sum_w;
                        let sm2 = sum_m2 / sum_w;
                        out[idx].1 = (sm2 - sm1 * sm1).max(0.0);
                    }
                }
            }
        }
        out
    }

    /// Executes one 5×5 B3-spline edge-stopping `à-trous` wavelet pass with stride `step_size`.
    #[must_use]
    pub fn atrous_wavelet_pass(
        &self,
        color_var: &[(Vec3, f32)],
        gbuffer: &[SvgfPixelSample],
        step_size: usize,
    ) -> Vec<(Vec3, f32)> {
        const KERNEL_1D: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
        let w = self.width as usize;
        let h = self.height as usize;
        let n = w * h;
        if color_var.len() < n || gbuffer.len() < n {
            return color_var.to_vec();
        }

        let step = step_size.max(1) as isize;
        let mut filtered = Vec::with_capacity(n);

        for py in 0..h {
            for px in 0..w {
                let p_idx = py * w + px;
                let (c_center, var_center) = color_var[p_idx];
                let g_center = gbuffer[p_idx];
                let luma_center = luminance(c_center);
                let luma_denom = self.phi_color * (var_center + 1e-4).sqrt() + 1e-4;
                let depth_denom = self.phi_depth * (step_size.max(1) as f32) + 1e-4;

                let mut sum_w = 0.0_f32;
                let mut sum_c = Vec3::ZERO;
                let mut sum_var = 0.0_f32;

                for (ky_i, &wy) in KERNEL_1D.iter().enumerate() {
                    let ny = (py as isize + (ky_i as isize - 2) * step).clamp(0, h as isize - 1)
                        as usize;
                    for (kx_i, &wx) in KERNEL_1D.iter().enumerate() {
                        let nx = (px as isize + (kx_i as isize - 2) * step).clamp(0, w as isize - 1)
                            as usize;
                        let q_idx = ny * w + nx;
                        let (c_q, var_q) = color_var[q_idx];
                        let g_q = gbuffer[q_idx];

                        let w_n = g_center
                            .normal
                            .dot(g_q.normal)
                            .max(0.0)
                            .powf(self.phi_normal);
                        let w_z =
                            (-(g_center.linear_depth - g_q.linear_depth).abs() / depth_denom).exp();
                        let w_l = (-(luma_center - luminance(c_q)).abs() / luma_denom).exp();
                        let weight = (wx * wy) * w_n * w_z * w_l;

                        sum_w += weight;
                        sum_c += c_q * weight;
                        sum_var += var_q * (weight * weight);
                    }
                }

                if sum_w > 1e-6 {
                    filtered.push((sum_c / sum_w, sum_var / (sum_w * sum_w)));
                } else {
                    filtered.push((c_center, var_center));
                }
            }
        }
        filtered
    }

    /// Runs temporal accumulation followed by `wavelet_iterations` (`step = 1, 2, 4, ...`) `à-trous` passes.
    pub fn denoise_frame(
        &mut self,
        noisy_input: &[SvgfPixelSample],
        wavelet_iterations: usize,
    ) -> Vec<Vec3> {
        let mut buf = self.accumulate_temporal(noisy_input);
        for iter in 0..wavelet_iterations {
            let step = 1usize << iter;
            buf = self.atrous_wavelet_pass(&buf, noisy_input, step);
        }
        buf.into_iter().map(|(c, _)| c).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svgf_denoiser_crushes_salt_and_pepper_noise_while_preserving_depth_edges() {
        let mut denoiser = SvgfDenoiser::new(8, 8);
        let mut frame = Vec::with_capacity(64);
        for y in 0..8 {
            for x in 0..8 {
                let right_half = x >= 4;
                let noisy_spike = if (x + y) % 2 == 0 { 1.8 } else { 0.2 };
                frame.push(SvgfPixelSample {
                    radiance: if right_half {
                        Vec3::ZERO
                    } else {
                        Vec3::splat(noisy_spike)
                    },
                    linear_depth: if right_half { 25.0 } else { 2.0 },
                    normal: if right_half { Vec3::X } else { Vec3::Z },
                    roughness: 0.5,
                });
            }
        }

        let clean = denoiser.denoise_frame(&frame, 3);
        // Left plane (`x=1, y=4`) smooths alternating `[0.2, 1.8]` checkerboard toward `1.0`.
        let left_val = clean[4 * 8 + 1].x;
        assert!((left_val - 1.0).abs() < 0.35);
        // Right plane (`x=5, y=4`, across normal + depth discontinuity) stays uncontaminated at `0.0`!
        let right_val = clean[4 * 8 + 5].x;
        assert!(right_val < 1e-4);
    }
}
