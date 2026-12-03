//! Active Chromatophore / Chameleon Bandwidth & Mutual-Information Camouflage (`SPEC.md AI-018`, `REN-H24`).
//!
//! Models biological octopoid chromatophores and powered metamaterial stealth suits:
//! - Matches background RGB & spatial-frequency contrast with finite **slew time constant `tau_s`**;
//! - Stationary agents converge to near-zero Kullback–Leibler salience (`< 0.03`), whereas sprinting
//!   across high-frequency coursed stone/tile induces **phase-lag shimmer** proportional to `v * f_spatial * tau_s`!
//! - Losing electrical power (`available_watts < required_watts`) collapses active camo cleanly.

use monorok_core::Vec3;

/// Instantaneous visibility & shimmer Dual-Signifiers of an active-camouflage surface (`AI-018`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamouflageEvaluation {
    pub adapted_rgb: Vec3,
    pub kl_salience_01: f32,
    pub motion_shimmer_01: f32,
    pub powered_online: bool,
}

/// Stateful active-camouflage chromatophore controller (`AI-018`, `REN-H24`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErgodicInformationCamouflage {
    pub natural_unpowered_rgb: Vec3,
    pub current_skin_rgb: Vec3,
    /// Chromatophore adaptation time constant (`seconds`, e.g. `0.45 s`).
    pub adaptation_tau_s: f32,
    pub required_watts: f32,
}

impl Default for ErgodicInformationCamouflage {
    fn default() -> Self {
        Self {
            natural_unpowered_rgb: Vec3::new(0.65, 0.25, 0.20),
            current_skin_rgb: Vec3::new(0.65, 0.25, 0.20),
            adaptation_tau_s: 0.45,
            required_watts: 85.0,
        }
    }
}

impl ErgodicInformationCamouflage {
    /// Steps chromatophore background matching across `background_rgb`, `bg_spatial_freq_cycles_m`,
    /// agent `speed_mps`, and `supplied_watts` (`KirchhoffGridSolver`).
    pub fn step_camouflage(
        &mut self,
        background_rgb: Vec3,
        bg_spatial_freq_cycles_m: f32,
        speed_mps: f32,
        supplied_watts: f32,
        dt_sec: f32,
    ) -> CamouflageEvaluation {
        let powered = supplied_watts >= self.required_watts;
        let target = if powered {
            background_rgb
        } else {
            self.natural_unpowered_rgb
        };

        let tau = self.adaptation_tau_s.max(0.02);
        let alpha = (1.0 - (-dt_sec.max(0.0) / tau).exp()).clamp(0.0, 1.0);
        self.current_skin_rgb = self.current_skin_rgb.lerp(target, alpha);

        // Motion across spatial patterns at `speed_mps * freq` exceeds chromatophore slew bandwidth:
        let temporal_pattern_hz = speed_mps.abs() * bg_spatial_freq_cycles_m.max(0.0);
        let bandwidth_hz = 1.0 / (std::f32::consts::TAU * tau);
        let shimmer = if powered {
            (temporal_pattern_hz / (temporal_pattern_hz + bandwidth_hz)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let color_err = (self.current_skin_rgb - background_rgb).length();
        let kl_salience = (color_err * 1.35 + shimmer * 0.85).clamp(0.0, 1.0);

        CamouflageEvaluation {
            adapted_rgb: self.current_skin_rgb,
            kl_salience_01: kl_salience,
            motion_shimmer_01: shimmer,
            powered_online: powered,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_camo_vanishes_sprinting_across_tile_shimmers_and_power_cut_exposes_suit() {
        let mut suit = ErgodicInformationCamouflage::default();
        let slate_bg = Vec3::new(0.18, 0.20, 0.25);

        // Stand still on slate for 3.0 s with 120 W power -> invisibly matched (< 0.03 salience):
        let mut still = suit.step_camouflage(slate_bg, 4.0, 0.0, 120.0, 0.5);
        for _ in 0..6 {
            still = suit.step_camouflage(slate_bg, 4.0, 0.0, 120.0, 0.5);
        }
        assert!(still.powered_online);
        assert!(still.kl_salience_01 < 0.03);

        // Sprint at 6.5 m/s across 4 cycles/m tile -> phase-lag shimmer betrays silhouette!
        let sprint = suit.step_camouflage(slate_bg, 4.0, 6.5, 120.0, 0.1);
        assert!(sprint.motion_shimmer_01 > 0.75);
        assert!(sprint.kl_salience_01 > 0.60);

        // Breaker trips (`0 W` < `85 W`) -> reverts to natural high-contrast suit color!
        let mut unpowered = sprint;
        for _ in 0..6 {
            unpowered = suit.step_camouflage(slate_bg, 4.0, 0.0, 0.0, 0.5);
        }
        assert!(!unpowered.powered_online);
        assert!(unpowered.kl_salience_01 > 0.50);
    }
}
