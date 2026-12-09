//! Brewster Photoelastic Stress-Optic Birefringence & Kaiser/Voight Acoustic Forewarning (`SPEC.md REN-H20`, `AUD-016`).
//!
//! Couples structural principal shear stress `sigma_1 - sigma_2` (`MPa`) to:
//! 1. **Michel-Lévy RGB Isochromatic Stress Fringes** (`I(lambda) = sin^2(pi * C * dSigma * d / lambda)`),
//!    giving players a pre-attentive rainbow visual warning inside stressed glass, ice, and crystals;
//! 2. **Kaiser-Effect Memory + Voight's Law (`dOmega/dt = A * Omega^alpha`)** micro-fracture creak rate,
//!    giving players an accelerating 3D acoustic forewarning seconds before catastrophic rupture.

use std::f32::consts::PI;

/// Stress-optic & Kaiser acoustic emission material profile (`REN-H20`, `AUD-016`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StressOpticProfile {
    pub name: &'static str,
    /// Stress-optic coefficient `C` in Brewsters (`10^-12 Pa^-1`).
    pub brewster_coeff: f32,
    /// Optical path thickness `d` (`metres`).
    pub sample_thickness_m: f32,
    /// Ultimate tensile / shear rupture threshold (`MPa`).
    pub rupture_stress_mpa: f32,
    /// Voight power-law acceleration exponent `alpha` (`~1.8..2.2` for brittle rock/glass/ice).
    pub voight_exponent: f32,
}

impl StressOpticProfile {
    pub const TEMPERED_GLASS_SPAN: Self = Self {
        name: "TemperedGlassSpan",
        brewster_coeff: 2.7,
        sample_thickness_m: 0.024,
        rupture_stress_mpa: 120.0,
        voight_exponent: 2.0,
    };

    pub const GLACIAL_ICE_SHEET: Self = Self {
        name: "GlacialIceSheet",
        brewster_coeff: 1.9,
        sample_thickness_m: 0.065,
        rupture_stress_mpa: 3.2,
        voight_exponent: 1.85,
    };

    pub const BATHYSCAPHE_ACRYLIC_VIEWPORT: Self = Self {
        name: "BathyscapheAcrylicViewport",
        brewster_coeff: 4.2,
        sample_thickness_m: 0.080,
        rupture_stress_mpa: 75.0,
        voight_exponent: 1.95,
    };
}

/// Dual-Signifier optical birefringence + 3D acoustic creak evaluation (`REN-H20`, `AUD-016`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotoelasticEvaluation {
    pub stress_ratio_01: f32,
    pub optical_retardation_nm: f32,
    pub isochromatic_fringe_rgb: [f32; 3],
    pub kaiser_exceeded: bool,
    pub voight_creak_rate_hz: f32,
    pub ruptured: bool,
}

/// Stateful element tracking Kaiser historical stress memory and photoelastic optics (`REN-H20`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotoelasticStressOptics {
    pub profile: StressOpticProfile,
    pub peak_historical_stress_mpa: f32,
    pub ruptured: bool,
}

impl PhotoelasticStressOptics {
    #[must_use]
    pub fn new(profile: StressOpticProfile) -> Self {
        Self {
            profile,
            peak_historical_stress_mpa: 0.0,
            ruptured: false,
        }
    }

    /// Evaluates Michel-Lévy RGB fringes (`[650 nm, 550 nm, 450 nm]`) and Kaiser/Voight creak rate
    /// for principal stress difference `principal_shear_mpa` (`|sigma_1 - sigma_2|`).
    pub fn evaluate_stress(&mut self, principal_shear_mpa: f32) -> PhotoelasticEvaluation {
        let sigma = principal_shear_mpa.max(0.0);
        let crit = self.profile.rupture_stress_mpa.max(0.1);
        let ratio = (sigma / crit).clamp(0.0, 1.5);
        if sigma >= crit {
            self.ruptured = true;
        }

        // Optical path retardation in nanometres:
        // `Delta_nm = C (10^-12 Pa^-1) * sigma (10^6 Pa) * d (m) * 10^9 nm/m = C * sigma * d * 1000`
        let retard_nm =
            self.profile.brewster_coeff * sigma * self.profile.sample_thickness_m * 1_000.0;
        let wavelengths_nm = [650.0_f32, 550.0, 450.0];
        let mut fringe_rgb = [0.0_f32; 3];
        for (ch, &wl) in wavelengths_nm.iter().enumerate() {
            let s = (PI * retard_nm / wl).sin();
            fringe_rgb[ch] = (s * s).clamp(0.0, 1.0);
        }

        // Kaiser effect: micro-fracture acoustic emissions fire only above `peak_historical_stress_mpa`
        // once entering the damage-onset regime (`ratio >= 0.45`):
        let kaiser_exceeded =
            !self.ruptured && ratio >= 0.45 && sigma > self.peak_historical_stress_mpa;
        if sigma > self.peak_historical_stress_mpa {
            self.peak_historical_stress_mpa = sigma;
        }

        // Voight's hyperbolic acceleration law (`rate ~ (1 / (1 - ratio))^alpha`) near rupture:
        let creak_rate_hz = if self.ruptured {
            0.0
        } else if kaiser_exceeded {
            let margin = (1.02 - ratio.min(0.995)).max(0.025);
            (0.18 / margin.powf(self.profile.voight_exponent * 0.55)).clamp(0.25, 28.0)
        } else {
            0.0
        };

        PhotoelasticEvaluation {
            stress_ratio_01: ratio.min(1.0),
            optical_retardation_nm: retard_nm,
            isochromatic_fringe_rgb: fringe_rgb,
            kaiser_exceeded,
            voight_creak_rate_hz: creak_rate_hz,
            ruptured: self.ruptured,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brewster_fringes_kaiser_memory_and_voight_creak_acceleration() {
        let mut span = PhotoelasticStressOptics::new(StressOpticProfile::TEMPERED_GLASS_SPAN);
        let unloaded = span.evaluate_stress(0.0);
        assert_eq!(unloaded.optical_retardation_nm, 0.0);
        assert_eq!(unloaded.voight_creak_rate_hz, 0.0);

        // Load to 70 MPa (58% rupture) -> colorful fringes + Kaiser acoustic creaks:
        let mid = span.evaluate_stress(70.0);
        assert!(mid.optical_retardation_nm > 100.0);
        assert!(mid.kaiser_exceeded);
        assert!(mid.voight_creak_rate_hz > 0.4);

        // Unload to 60 MPa (below historical 70 MPa peak) -> Kaiser effect keeps element silent!
        let reload_below = span.evaluate_stress(60.0);
        assert!(!reload_below.kaiser_exceeded);
        assert_eq!(reload_below.voight_creak_rate_hz, 0.0);

        // Push to 114 MPa (95% rupture) -> Voight creak rate accelerates sharply before 120 MPa rupture!
        let critical = span.evaluate_stress(114.0);
        assert!(critical.voight_creak_rate_hz > mid.voight_creak_rate_hz * 3.0);
        assert!(!critical.ruptured);

        let snapped = span.evaluate_stress(125.0);
        assert!(snapped.ruptured);
    }
}
