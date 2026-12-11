//! Solar / Beamed-Laser Photon Sail Momentum & Pitted-Mirror Meltdown (`SPEC.md ASTRO-011`, `PHY-034`).
//!
//! Couples Maxwell Poynting radiation pressure (`F = P / c * (1 + R_refl) * cos^2(theta)`) with
//! two-sided Stefan–Boltzmann sail cooling. Dropping mirror reflectivity from `99.8%` to `94%`
//! multiplies absorbed laser power by `30×`. On the default sail a `5 GW` beam stays under the
//! melt limit there; further pitting to `72%` pushes the equilibrium past `1,650 K` and the
//! sail vaporizes.

use monorok_math::Vec3;

use crate::{
    COSMIC_BACKGROUND_KELVIN, SOLAR_CONSTANT_1AU_W_M2, STEFAN_BOLTZMANN_W_M2_K4,
    VACUUM_LIGHT_SPEED_MPS,
};

/// Thrust & thermal-survival evaluation of a [`PhotonSailRadiationPressure`] (`ASTRO-011`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotonSailEvaluation {
    pub incident_power_mw: f32,
    pub absorbed_power_mw: f32,
    pub radiation_thrust_n: Vec3,
    pub acceleration_m_s2: f32,
    pub equilibrium_sail_kelvin: f32,
    pub sail_vaporized_meltdown: bool,
}

/// Dielectric / metallic ultra-thin photon sail (`ASTRO-011`, `PHY-034`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotonSailRadiationPressure {
    pub sail_area_m2: f32,
    pub total_craft_mass_kg: f32,
    /// Specular mirror reflectance `R_refl` in `[0.0, 0.9999]` (`0.9985` pristine dielectric Bragg sail).
    pub mirror_reflectivity: f32,
    pub thermal_emissivity_both_sides: f32,
    pub melt_limit_kelvin: f32,
}

impl Default for PhotonSailRadiationPressure {
    fn default() -> Self {
        Self {
            // ~32 m square. A 316 m sail radiates a 5 GW beam away before it can melt;
            // this area is the one on which a 72% pitted mirror exceeds 1,650 K.
            sail_area_m2: 1_000.0,
            total_craft_mass_kg: 250.0,
            mirror_reflectivity: 0.998,
            thermal_emissivity_both_sides: 0.85,
            melt_limit_kelvin: 1_650.0,
        }
    }
}

impl PhotonSailRadiationPressure {
    /// Evaluates radiation thrust & equilibrium sail Kelvin under solar flux at `heliocentric_au`
    /// plus optional phased-array pushing laser `beamed_laser_watts` along `beam_dir`.
    #[must_use]
    pub fn evaluate_propulsion(
        &self,
        sail_normal: Vec3,
        beam_dir: Vec3,
        heliocentric_au: f32,
        beamed_laser_watts: f32,
    ) -> PhotonSailEvaluation {
        let n = sail_normal.normalize_or_zero();
        let b = beam_dir.normalize_or_zero();
        let cos_inc = b.dot(n).abs().clamp(0.0, 1.0);

        let r_au = heliocentric_au.max(0.05);
        let solar_w = (SOLAR_CONSTANT_1AU_W_M2 / (r_au * r_au)) * self.sail_area_m2 * cos_inc;
        let p_inc = solar_w + beamed_laser_watts.max(0.0) * cos_inc;

        let refl = self.mirror_reflectivity.clamp(0.0, 0.999_95);
        let p_abs = p_inc * (1.0 - refl);

        // Specular reflection pushes along `sail_normal` (`2 * R * cos`), absorbed along `beam_dir`:
        let f_spec = n.copysign_to(b) * ((2.0 * refl * p_inc * cos_inc) / VACUUM_LIGHT_SPEED_MPS);
        let f_abs = b * (p_abs / VACUUM_LIGHT_SPEED_MPS);
        let thrust = f_spec + f_abs;

        // Two-sided radiative cooling `P_abs = 2 * eps * sigma * A * (T^4 - T_cmb^4)`:
        let denom = (2.0
            * self.thermal_emissivity_both_sides
            * STEFAN_BOLTZMANN_W_M2_K4
            * self.sail_area_m2)
            .max(1.0e-9);
        let t4 = COSMIC_BACKGROUND_KELVIN.powi(4) + p_abs / denom;
        let t_sail = t4.powf(0.25);

        PhotonSailEvaluation {
            incident_power_mw: p_inc * 1.0e-6,
            absorbed_power_mw: p_abs * 1.0e-6,
            radiation_thrust_n: thrust,
            acceleration_m_s2: thrust.length() / self.total_craft_mass_kg.max(0.01),
            equilibrium_sail_kelvin: t_sail,
            sail_vaporized_meltdown: t_sail >= self.melt_limit_kelvin,
        }
    }
}

trait VecSignHelper {
    fn copysign_to(self, reference: Self) -> Self;
}

impl VecSignHelper for Vec3 {
    fn copysign_to(self, reference: Self) -> Self {
        if self.dot(reference) >= 0.0 {
            self
        } else {
            -self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pristine_dielectric_sail_rides_5gw_laser_safely_while_dust_pitted_sail_vaporizes() {
        let mut sail = PhotonSailRadiationPressure::default();
        // 5 GW pushing laser at 1.0 AU:
        let pristine = sail.evaluate_propulsion(Vec3::Z, Vec3::Z, 1.0, 5.0e9);
        assert!(pristine.radiation_thrust_n.z > 30.0); // ~33.3 N thrust!
        assert!(!pristine.sail_vaporized_meltdown);
        assert!(pristine.equilibrium_sail_kelvin < 700.0);

        // Micrometeorite storm pits mirror reflectivity down from 99.8% to 72%:
        sail.mirror_reflectivity = 0.72;
        let pitted = sail.evaluate_propulsion(Vec3::Z, Vec3::Z, 1.0, 5.0e9);
        assert!(pitted.sail_vaporized_meltdown);
        assert!(pitted.equilibrium_sail_kelvin > 1_800.0);
    }
}
