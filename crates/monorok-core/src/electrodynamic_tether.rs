//! Gravity-Gradient Tidal Torque, Roche Disintegration & Electrodynamic Tethers (`SPEC.md ASTRO-010`, `PHY-033`).
//!
//! Unifies two large-scale orbital continuum laws:
//! 1. **Gravity-Gradient Tidal Tension & Roche Limit (`d_Roche = 2.44 * R_p * (rho_p / rho_s)^(1/3)`)**:
//!    elongated stations/wrecks align radially toward planets and rubble-pile moons shred inside Roche;
//! 2. **Propellantless Electrodynamic Tether (`EMF = (v_orb x B) . L`, `F = I * (L x B)`)**:
//!    sweeping a conductive cable through a planetary magnetosphere harvests kilowatts (drag mode)
//!    or converts solar kilowatts into propellantless orbital climb (thruster mode)!

use monorok_math::Vec3;

/// Evaluation of tidal tension, Roche stability, and `I x B` tether electrodynamics (`ASTRO-010`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetherTidalReport {
    pub roche_limit_radius_m: f32,
    pub inside_roche_disintegration: bool,
    pub tidal_tension_newtons: f32,
    pub motional_emf_volts: f32,
    pub lorentz_thrust_force_n: Vec3,
    pub electrical_power_watts: f32,
}

/// Orbital skyhook / electrodynamic tether & tidal-stress solver (`ASTRO-010`, `PHY-033`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectrodynamicTetherGravityGrad {
    pub planet_radius_m: f32,
    pub planet_density_kg_m3: f32,
    pub planet_mu_m3_s2: f32,
    pub tether_vector_m: Vec3,
    pub tip_mass_kg: f32,
    pub tether_resistance_ohms: f32,
}

impl Default for ElectrodynamicTetherGravityGrad {
    fn default() -> Self {
        Self {
            planet_radius_m: 6_371_000.0,
            planet_density_kg_m3: 5_514.0,
            planet_mu_m3_s2: 3.986e14,
            tether_vector_m: Vec3::new(0.0, 5_000.0, 0.0), // 5 km radial tether
            tip_mass_kg: 1_200.0,
            tether_resistance_ohms: 45.0,
        }
    }
}

impl ElectrodynamicTetherGravityGrad {
    #[must_use]
    pub fn roche_limit_m(&self, body_density_kg_m3: f32) -> f32 {
        2.44 * self.planet_radius_m
            * (self.planet_density_kg_m3 / body_density_kg_m3.max(50.0)).cbrt()
    }

    /// Evaluates Roche stability, gravity-gradient cable tension (`3 * mu / r^3 * m * L`), and
    /// `I x B` electrodynamic power generation (`applied_pump_volts == 0`) or propellantless thrust!
    #[must_use]
    pub fn evaluate_tether_state(
        &self,
        orbital_radius_m: f32,
        body_density_kg_m3: f32,
        orbital_vel_mps: Vec3,
        local_b_tesla: Vec3,
        applied_pump_volts: f32,
    ) -> TetherTidalReport {
        let r = orbital_radius_m.max(1_000.0);
        let roche = self.roche_limit_m(body_density_kg_m3);
        let l_len = self.tether_vector_m.length();

        // Gravity-gradient tidal tension along a radially aligned tether `T = 3 * (mu / r^3) * m_tip * (L / 2)`:
        let omega_orb_sq = self.planet_mu_m3_s2 / r.powi(3);
        let tension_n = 3.0 * omega_orb_sq * self.tip_mass_kg * (0.5 * l_len);

        // Motional Faraday EMF `E_mot = (v_orb x B) . L`:
        let motional_emf = orbital_vel_mps
            .cross(local_b_tesla)
            .dot(self.tether_vector_m);
        // Current `I = (applied_pump_volts + motional_emf) / R_tether`:
        // - When `applied_pump_volts == 0`: passive generator mode (harvests electrical power, de-orbit drag)
        // - When `applied_pump_volts` opposes & exceeds `-motional_emf`: solar-powered orbital boost!
        let current_amps =
            (applied_pump_volts + motional_emf) / self.tether_resistance_ohms.max(0.1);
        let lorentz_f = self.tether_vector_m.cross(local_b_tesla) * current_amps;
        // Positive `electrical_power_watts` = harvested power; negative = consumed pump power:
        let harvested_w = if applied_pump_volts.abs() < 1.0e-3 {
            current_amps * current_amps * self.tether_resistance_ohms
        } else {
            -applied_pump_volts * current_amps
        };

        TetherTidalReport {
            roche_limit_radius_m: roche,
            inside_roche_disintegration: r < roche,
            tidal_tension_newtons: tension_n,
            motional_emf_volts: motional_emf,
            lorentz_thrust_force_n: lorentz_f,
            electrical_power_watts: harvested_w,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comet_disintegrates_inside_roche_and_5km_leo_tether_harvests_kilowatts_or_boosts_prograde() {
        let tether = ElectrodynamicTetherGravityGrad::default();
        // Rubble-pile icy comet (`600 kg/m^3`) passing at 11,000 km (< ~32,500 km Roche limit) shreds!
        let r_leo = 6_771_000.0_f32;
        let v_orb = Vec3::new(7_660.0, 0.0, 0.0); // Prograde +X
        let b_eq = Vec3::new(0.0, 0.0, -3.1e-5); // Equatorial geomagnetic field (-Z, 31 uT)

        // 1. Generator mode (`0 V` pump): harvests > 25 kW while exerting retrograde (-X) Lorentz drag!
        let gen_mode = tether.evaluate_tether_state(r_leo, 600.0, v_orb, b_eq, 0.0);
        assert!(gen_mode.inside_roche_disintegration);
        assert!(gen_mode.tidal_tension_newtons > 10.0);
        assert!(gen_mode.motional_emf_volts.abs() > 1_000.0);
        assert!(gen_mode.electrical_power_watts > 20_000.0);
        assert!(gen_mode.lorentz_thrust_force_n.x < 0.0);

        // 2. Thruster mode (`-2,500 V` solar pump opposing +1,187 V EMF) -> propellantless PROGRADE (+X) thrust!
        let boost_mode = tether.evaluate_tether_state(r_leo, 5_500.0, v_orb, b_eq, -2_500.0);
        assert!(boost_mode.lorentz_thrust_force_n.x > 3.0);
    }
}
