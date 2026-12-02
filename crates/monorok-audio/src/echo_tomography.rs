//! Time-of-Flight Acoustic-Impedance Biosonar & Blind-Predator Tomography (`SPEC.md AUD-017`, `AI-014`).
//!
//! Evaluates multi-ray spherical wavefront echolocation returns classified by `PhysicalSubstance`
//! specific acoustic impedance `Z = rho * c_L` (`Rayls`, `kg / (m^2 * s)`), enabling players and
//! blind subterranean AI to distinguish soft snow/moss, hollow timber, water, basalt stone, and
//! hard forged steel in total darkness (`0 lux`).

use monorok_core::{PhysicalSubstance, Vec3};

/// Characteristic specific acoustic impedance of dry `20 °C` air (`~413 Rayls`).
pub const AIR_ACOUSTIC_IMPEDANCE_RAYLS: f32 = 413.0;

/// Semantic material timbre class decoded from acoustic impedance & absorption (`AUD-017`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiosonarMaterialClass {
    PorousAbsorber,
    ResonantOrganicOrTimber,
    LiquidSurface,
    DenseStoneMasonry,
    HighImpedanceMetal,
}

impl BiosonarMaterialClass {
    /// Pre-attentive false-color RGB contour tint for pitch-black biosonar visualization.
    #[must_use]
    pub const fn contour_rgb(self) -> [f32; 3] {
        match self {
            Self::PorousAbsorber => [0.28, 0.34, 0.68],
            Self::ResonantOrganicOrTimber => [0.94, 0.64, 0.24],
            Self::LiquidSurface => [0.22, 0.68, 0.96],
            Self::DenseStoneMasonry => [0.62, 0.78, 0.86],
            Self::HighImpedanceMetal => [1.0, 0.88, 0.42],
        }
    }
}

/// Reflector patch sampled by [`ChronoAcousticEchoTomography`] (`AUD-017`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticReflectorSample {
    pub position: Vec3,
    pub normal: Vec3,
    pub substance: PhysicalSubstance,
}

/// Decoded time-of-flight echo return with Dual-Signifier contour color & audible timbre (`AUD-017`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoTomographyReturn {
    pub hit_position: Vec3,
    pub round_trip_delay_s: f32,
    pub specific_impedance_rayls: f32,
    pub echo_amplitude_01: f32,
    pub material_class: BiosonarMaterialClass,
    pub contour_rgb: [f32; 3],
}

/// Biosonar & echolocation time-of-flight impedance classifier (`AUD-017`, `AI-014`).
#[derive(Clone, Copy, Debug)]
pub struct ChronoAcousticEchoTomography {
    pub speed_of_sound_mps: f32,
    pub max_range_m: f32,
}

impl Default for ChronoAcousticEchoTomography {
    fn default() -> Self {
        Self {
            speed_of_sound_mps: 343.0,
            max_range_m: 40.0,
        }
    }
}

impl ChronoAcousticEchoTomography {
    /// Computes specific acoustic impedance `Z = rho * c_L` (`Rayls`) from [`PhysicalSubstance`].
    #[must_use]
    pub fn substance_impedance_rayls(sub: &PhysicalSubstance) -> f32 {
        let mech = sub.derive_mechanical_props();
        mech.density_kg_m3 * mech.longitudinal_wave_speed_mps
    }

    /// Classifies `PhysicalSubstance` into a pre-attentive [`BiosonarMaterialClass`].
    #[must_use]
    pub fn classify_substance(sub: &PhysicalSubstance) -> BiosonarMaterialClass {
        let z = Self::substance_impedance_rayls(sub);
        if sub.acoustic_porosity >= 0.55 || z < 2.5e5 {
            BiosonarMaterialClass::PorousAbsorber
        } else if sub.opacity < 0.65 && sub.youngs_modulus_gpa < 5.0 {
            BiosonarMaterialClass::LiquidSurface
        } else if z >= 2.2e7 {
            BiosonarMaterialClass::HighImpedanceMetal
        } else if z >= 5.0e6 {
            BiosonarMaterialClass::DenseStoneMasonry
        } else {
            BiosonarMaterialClass::ResonantOrganicOrTimber
        }
    }

    /// Evaluates sorted time-of-flight biosonar returns from `emitter_pos` at emission strength `source_gain_01`.
    #[must_use]
    pub fn pulse_scan(
        &self,
        emitter_pos: Vec3,
        source_gain_01: f32,
        reflectors: &[AcousticReflectorSample],
    ) -> Vec<EchoTomographyReturn> {
        let mut returns = Vec::with_capacity(reflectors.len());
        let c = self.speed_of_sound_mps.max(50.0);

        for r in reflectors {
            let to_hit = r.position - emitter_pos;
            let dist = to_hit.length();
            if dist <= 1.0e-3 || dist > self.max_range_m {
                continue;
            }
            let dir = to_hit / dist;
            let retro = (-dir).dot(r.normal.normalize_or_zero()).max(0.08);
            let z = Self::substance_impedance_rayls(&r.substance);
            let z_refl =
                ((z - AIR_ACOUSTIC_IMPEDANCE_RAYLS) / (z + AIR_ACOUSTIC_IMPEDANCE_RAYLS)).abs();
            let pore_keep = (1.0 - r.substance.acoustic_porosity).clamp(0.04, 1.0);
            let inv_spread = 1.0 / (1.0 + 0.06 * dist * dist);
            let amp = (source_gain_01 * z_refl * pore_keep * retro * inv_spread).clamp(0.0, 1.0);
            if amp < 0.005 {
                continue;
            }
            let class = Self::classify_substance(&r.substance);
            returns.push(EchoTomographyReturn {
                hit_position: r.position,
                round_trip_delay_s: (2.0 * dist) / c,
                specific_impedance_rayls: z,
                echo_amplitude_01: amp,
                material_class: class,
                contour_rgb: class.contour_rgb(),
            });
        }

        returns.sort_by(|a, b| a.round_trip_delay_s.total_cmp(&b.round_trip_delay_s));
        returns
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biosonar_distinguishes_snow_muffling_oak_timber_and_steel_bulkhead_by_impedance() {
        let scanner = ChronoAcousticEchoTomography::default();
        let targets = [
            AcousticReflectorSample {
                position: Vec3::new(0.0, 0.0, -6.0),
                normal: Vec3::Z,
                substance: PhysicalSubstance::FRESH_SNOW,
            },
            AcousticReflectorSample {
                position: Vec3::new(-3.6, 0.0, -4.8),
                normal: Vec3::new(0.6, 0.0, 0.8),
                substance: PhysicalSubstance::SEASONED_OAK,
            },
            AcousticReflectorSample {
                position: Vec3::new(3.6, 0.0, -4.8),
                normal: Vec3::new(-0.6, 0.0, 0.8),
                substance: PhysicalSubstance::STRUCTURAL_STEEL,
            },
        ];

        let echoes = scanner.pulse_scan(Vec3::ZERO, 1.0, &targets);
        assert_eq!(echoes.len(), 3);
        let snow_echo = echoes
            .iter()
            .find(|e| e.material_class == BiosonarMaterialClass::PorousAbsorber)
            .unwrap();
        let oak_echo = echoes
            .iter()
            .find(|e| e.material_class == BiosonarMaterialClass::ResonantOrganicOrTimber)
            .unwrap();
        let steel_echo = echoes
            .iter()
            .find(|e| e.material_class == BiosonarMaterialClass::HighImpedanceMetal)
            .unwrap();

        // Steel reflects far more strongly than porous snow at equal range, and round-trip delay ~ 35 ms!
        assert!(steel_echo.echo_amplitude_01 > snow_echo.echo_amplitude_01 * 4.0);
        assert!(steel_echo.specific_impedance_rayls > oak_echo.specific_impedance_rayls * 5.0);
        assert!((snow_echo.round_trip_delay_s - (12.0 / 343.0)).abs() < 1.0e-3);
    }
}
