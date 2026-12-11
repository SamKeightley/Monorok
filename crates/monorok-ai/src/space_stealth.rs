//! Cryogenic Bolometric Space IR Stealth, Wien Peak & Directional Heat Beaming (`SPEC.md ASTRO-006`, `AI-019`).
//!
//! Evaluates passive infrared detection range in deep space against `2.725 K` CMB background:
//! - **Wien's Displacement Law (`lambda_max_um = 2897.8 / T_K`)**;
//! - **Directional Cryo-Shielding**: boiling open-loop liquid `H2` (`22 K`) on a forward shadow
//!   shield drops nose-on bolometric flux by `> 10,000×` while beaming hot waste heat aft away from
//!   the enemy sensor bore-sight!

use monorok_core::Vec3;
use monorok_sim::{COSMIC_BACKGROUND_KELVIN, STEFAN_BOLTZMANN_W_M2_K4};

/// Passive IR sensor evaluation of a spacecraft target (`ASTRO-006`, `AI-019`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceIrSignatureReport {
    pub apparent_hull_kelvin: f32,
    pub wien_peak_wavelength_um: f32,
    pub radiant_intensity_w_sr: f32,
    pub max_detection_range_km: f32,
    pub detected_at_current_range: bool,
}

/// Spacecraft directional thermal stealth & passive IR sensor model (`ASTRO-006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CryoBolometricSpaceStealth {
    /// Cooled forward shadow-shield temperature (`e.g. 24 K` with LH2 boil-off, `310 K` normal).
    pub forward_shield_kelvin: f32,
    /// Hot aft radiator/exhaust temperature (`e.g. 920 K`).
    pub aft_radiator_kelvin: f32,
    pub cross_section_m2: f32,
    /// Minimum detectable flux at enemy cooled-mercury-cadmium-telluride IR telescope (`W / m^2`).
    pub sensor_noise_floor_w_m2: f32,
}

impl Default for CryoBolometricSpaceStealth {
    fn default() -> Self {
        Self {
            forward_shield_kelvin: 24.0,
            aft_radiator_kelvin: 920.0,
            cross_section_m2: 45.0,
            sensor_noise_floor_w_m2: 1.0e-11,
        }
    }
}

impl CryoBolometricSpaceStealth {
    /// Evaluates IR signature for a ship facing `ship_forward` observed from `ship_to_sensor_vec`
    /// (`solar_glare_mask_01`: `1.0` when ship transits near solar disc / hot gas-giant limb).
    #[must_use]
    pub fn evaluate_ir_detection(
        &self,
        ship_forward: Vec3,
        ship_to_sensor_vec_km: Vec3,
        solar_glare_mask_01: f32,
    ) -> SpaceIrSignatureReport {
        let range_km = ship_to_sensor_vec_km.length().max(0.001);
        let to_sensor = ship_to_sensor_vec_km / range_km;
        let aspect = ship_forward
            .normalize_or_zero()
            .dot(to_sensor)
            .clamp(-1.0, 1.0);

        // `aspect == +1.0` -> sensor looks dead nose-on at cold LH2 shield!
        // `aspect <= 0.0` -> sensor sees glowing 920 K aft radiators & drive cone!
        let shield_mask = ((aspect - 0.35) / 0.65).clamp(0.0, 1.0);
        let t_eff = self.aft_radiator_kelvin
            + (self.forward_shield_kelvin - self.aft_radiator_kelvin) * shield_mask;

        let wien_um = 2_897.77 / t_eff.max(2.73);
        let net_exitance =
            STEFAN_BOLTZMANN_W_M2_K4 * (t_eff.powi(4) - COSMIC_BACKGROUND_KELVIN.powi(4)).max(0.0);
        let intensity_w_sr = (net_exitance * self.cross_section_m2) / std::f32::consts::PI;

        let eff_noise =
            self.sensor_noise_floor_w_m2 * (1.0 + solar_glare_mask_01.clamp(0.0, 1.0) * 250.0);
        let max_range_m = (intensity_w_sr / eff_noise.max(1.0e-18)).sqrt();
        let max_range_km = max_range_m * 0.001;

        SpaceIrSignatureReport {
            apparent_hull_kelvin: t_eff,
            wien_peak_wavelength_um: wien_um,
            radiant_intensity_w_sr: intensity_w_sr,
            max_detection_range_km: max_range_km,
            detected_at_current_range: range_km <= max_range_km,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cryo_lh2_forward_baffle_slashes_detection_range_by_1000x_compared_to_exposed_aft_radiators()
    {
        let stealth = CryoBolometricSpaceStealth::default();
        // Enemy sensor 500 km ahead (nose-on to 24 K LH2 cryo baffle) vs 500 km behind (920 K radiators):
        let nose_on = stealth.evaluate_ir_detection(Vec3::NEG_Z, Vec3::new(0.0, 0.0, -500.0), 0.0);
        let tail_on = stealth.evaluate_ir_detection(Vec3::NEG_Z, Vec3::new(0.0, 0.0, 500.0), 0.0);

        assert!(!nose_on.detected_at_current_range);
        assert!(tail_on.detected_at_current_range);
        assert!(tail_on.max_detection_range_km > nose_on.max_detection_range_km * 800.0);
        assert!(nose_on.wien_peak_wavelength_um > 100.0); // Far-IR terahertz!
    }
}
