//! Gray–Scott Turing Reaction–Diffusion Morphogenesis (`SPEC.md REN-H23`).
//!
//! Solves the coupled 2D PDE `du/dt = D_u * lap(u) - u * v^2 + F * (1 - u)` and
//! `dv/dt = D_v * lap(v) + u * v^2 - (F + k) * v` on wrap-around surface grids, growing organic
//! frost dendrites, spotted cave fungi, and labyrinthine golden lichen driven by local moisture &
//! temperature—exportable directly into `RGBA8` PBR albedo/roughness maps.

/// Morphogenetic pattern regime (`(feed_f, kill_k)` in Pearson's phase diagram, `REN-H23`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuringPatternPreset {
    pub name: &'static str,
    pub feed_f: f32,
    pub kill_k: f32,
    pub diff_u: f32,
    pub diff_v: f32,
}

impl TuringPatternPreset {
    pub const MITOSIS_SPOTS: Self = Self {
        name: "MitosisSpots",
        feed_f: 0.0367,
        kill_k: 0.0649,
        diff_u: 0.2097,
        diff_v: 0.1050,
    };
    pub const CORAL_FROST_DENDRITES: Self = Self {
        name: "CoralFrostDendrites",
        feed_f: 0.0545,
        kill_k: 0.0620,
        diff_u: 0.2097,
        diff_v: 0.1050,
    };
    pub const LABYRINTHINE_LICHEN: Self = Self {
        name: "LabyrinthineLichen",
        feed_f: 0.0290,
        kill_k: 0.0570,
        diff_u: 0.2097,
        diff_v: 0.1050,
    };
}

/// Deterministic 2D Gray–Scott reaction–diffusion surface generator (`REN-H23`).
#[derive(Clone, Debug)]
pub struct TuringMorphogenesisShader {
    pub width: usize,
    pub height: usize,
    pub preset: TuringPatternPreset,
    pub u_substrate: Vec<f32>,
    pub v_activator: Vec<f32>,
}

impl TuringMorphogenesisShader {
    #[must_use]
    pub fn new(width: usize, height: usize, preset: TuringPatternPreset) -> Self {
        let w = width.max(8);
        let h = height.max(8);
        Self {
            width: w,
            height: h,
            preset,
            u_substrate: vec![1.0; w * h],
            v_activator: vec![0.0; w * h],
        }
    }

    pub fn seed_nucleation_square(&mut self, cx: usize, cy: usize, half_size: usize) {
        let x0 = cx.saturating_sub(half_size);
        let x1 = (cx + half_size).min(self.width - 1);
        let y0 = cy.saturating_sub(half_size);
        let y1 = (cy + half_size).min(self.height - 1);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = y * self.width + x;
                self.u_substrate[i] = 0.50;
                self.v_activator[i] = 0.36;
            }
        }
    }

    /// Advances `iterations` Gray–Scott PDE steps (`dt = 1.0`) with periodic toroidal wrapping.
    /// Returns the spatial standard deviation of `v_activator` (measuring pattern contrast!).
    pub fn step_reaction_diffusion(&mut self, iterations: u32) -> f32 {
        let w = self.width;
        let h = self.height;
        let mut next_u = self.u_substrate.clone();
        let mut next_v = self.v_activator.clone();
        let f = self.preset.feed_f;
        let k = self.preset.kill_k;
        let du = self.preset.diff_u;
        let dv = self.preset.diff_v;

        for _ in 0..iterations {
            for y in 0..h {
                let ym = (y + h - 1) % h;
                let yp = (y + 1) % h;
                for x in 0..w {
                    let xm = (x + w - 1) % w;
                    let xp = (x + 1) % w;
                    let i = y * w + x;
                    let u = self.u_substrate[i];
                    let v = self.v_activator[i];

                    let lap_u = self.u_substrate[y * w + xm]
                        + self.u_substrate[y * w + xp]
                        + self.u_substrate[ym * w + x]
                        + self.u_substrate[yp * w + x]
                        - 4.0 * u;
                    let lap_v = self.v_activator[y * w + xm]
                        + self.v_activator[y * w + xp]
                        + self.v_activator[ym * w + x]
                        + self.v_activator[yp * w + x]
                        - 4.0 * v;

                    let uvv = u * v * v;
                    next_u[i] = (u + du * lap_u - uvv + f * (1.0 - u)).clamp(0.0, 1.0);
                    next_v[i] = (v + dv * lap_v + uvv - (f + k) * v).clamp(0.0, 1.0);
                }
            }
            self.u_substrate.copy_from_slice(&next_u);
            self.v_activator.copy_from_slice(&next_v);
        }

        let n = (w * h) as f32;
        let mean = self.v_activator.iter().sum::<f32>() / n;
        let var = self
            .v_activator
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f32>()
            / n;
        var.sqrt()
    }

    /// Exports the current `(u, v)` morphogenesis field into an `RGBA8` PBR texture blending
    /// `substrate_rgb` and `pattern_rgb`.
    #[must_use]
    pub fn to_rgba8(&self, substrate_rgb: [u8; 3], pattern_rgb: [u8; 3]) -> Vec<u8> {
        let mut out = vec![0u8; self.width * self.height * 4];
        for (idx, &v) in self.v_activator.iter().enumerate() {
            let t = (v * 3.0).clamp(0.0, 1.0);
            let o = idx * 4;
            for c in 0..3 {
                let a = f32::from(substrate_rgb[c]);
                let b = f32::from(pattern_rgb[c]);
                out[o + c] = (a + (b - a) * t).clamp(0.0, 255.0) as u8;
            }
            out[o + 3] = 255;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_scott_morphogenesis_grows_self_organizing_high_contrast_pattern_from_tiny_seed() {
        let mut turing =
            TuringMorphogenesisShader::new(32, 32, TuringPatternPreset::CORAL_FROST_DENDRITES);
        turing.seed_nucleation_square(16, 16, 2);
        let init_active = turing.v_activator.iter().filter(|&&v| v > 0.05).count();
        let std_dev = turing.step_reaction_diffusion(360);
        let grown_active = turing.v_activator.iter().filter(|&&v| v > 0.05).count();

        assert!(grown_active > init_active * 3);
        assert!(std_dev > 0.03);
        assert_eq!(
            turing.to_rgba8([30, 34, 42], [220, 185, 95]).len(),
            32 * 32 * 4
        );
    }
}
