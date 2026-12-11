//! Vacuum Stefan–Boltzmann Radiator Wings & Thermal Heat-Sink Countdown (`SPEC.md PHY-030`, `ASTRO-005`).
//!
//! Vacuum is an insulator (`0` convection): spacecraft must reject reactor, weapon, and thruster
//! waste megawatts via glowing **Stefan–Boltzmann radiator panels** (`P_rad = eps * sigma * A * (T^4 - T_cmb^4)`)
//! while accounting for `1,361 W/m^2 / r_AU^2` solar irradiance and edge-on sunfeathering!

/// Stefan–Boltzmann constant `sigma` (`W / (m^2 * K^4)`).
pub const STEFAN_BOLTZMANN_W_M2_K4: f32 = 5.670_374_4e-8;
/// Cosmic Microwave Background temperature (`Kelvin`).
pub const COSMIC_BACKGROUND_KELVIN: f32 = 2.725;
/// Solar constant at `1.0 AU` (`W / m^2`).
pub const SOLAR_CONSTANT_1AU_W_M2: f32 = 1_361.0;

/// Step telemetry & Dual-Signifiers of [`StefanBoltzmannRadiatorLoop`] (`ASTRO-005`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiatorThermalReport {
    pub coolant_kelvin: f32,
    pub radiated_watts: f32,
    pub absorbed_solar_watts: f32,
    pub net_heating_watts: f32,
    pub cherry_red_glow_01: f32,
    pub reactor_scram_overheat: bool,
}

/// Spacecraft closed-loop thermal bus & deployable radiator wing array (`ASTRO-005`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StefanBoltzmannRadiatorLoop {
    /// Total two-sided deployed radiator area (`m^2`).
    pub deployed_area_m2: f32,
    pub wings_deployed: bool,
    pub ir_emissivity: f32,
    pub solar_absorptivity: f32,
    /// Thermal mass `m * c_p` of internal lithium/water heat-sink (`Joules / Kelvin`).
    pub thermal_capacity_j_k: f32,
    pub coolant_kelvin: f32,
    pub scram_limit_kelvin: f32,
}

impl Default for StefanBoltzmannRadiatorLoop {
    fn default() -> Self {
        Self {
            deployed_area_m2: 180.0,
            wings_deployed: true,
            ir_emissivity: 0.92,
            solar_absorptivity: 0.14,
            // 0.45 MJ/K heat sink: retracted wings at 2.2 MW cross the 1,180 K scram
            // inside three minutes. Deployed 180 m² wings still equilibrate near 700 K.
            thermal_capacity_j_k: 4.5e5,
            coolant_kelvin: 650.0,
            scram_limit_kelvin: 1_180.0,
        }
    }
}

impl StefanBoltzmannRadiatorLoop {
    /// Steps vacuum radiative rejection vs internal `waste_heat_watts` + solar heating at
    /// `heliocentric_au` and `sun_incidence_cos` (`0.0` = feathered edge-on to Sun, `1.0` = broadside!).
    pub fn step_thermal_loop(
        &mut self,
        waste_heat_watts: f32,
        heliocentric_au: f32,
        sun_incidence_cos: f32,
        dt_sec: f32,
    ) -> RadiatorThermalReport {
        let active_area = if self.wings_deployed {
            self.deployed_area_m2
        } else {
            // Hull skin alone radiates < 4% of deployed wing area!
            self.deployed_area_m2 * 0.035
        };

        let r_au = heliocentric_au.max(0.05);
        let solar_flux = SOLAR_CONSTANT_1AU_W_M2 / (r_au * r_au);
        // Single-sided projected sun area = `0.5 * active_area * cos(theta)`:
        let q_solar = solar_flux
            * (0.5 * active_area)
            * sun_incidence_cos.clamp(0.0, 1.0)
            * self.solar_absorptivity;

        let t4 = self.coolant_kelvin.powi(4) - COSMIC_BACKGROUND_KELVIN.powi(4);
        let q_rad = (self.ir_emissivity * STEFAN_BOLTZMANN_W_M2_K4 * active_area * t4).max(0.0);
        let q_net = waste_heat_watts.max(0.0) + q_solar - q_rad;

        self.coolant_kelvin = (self.coolant_kelvin
            + (q_net * dt_sec.max(0.0)) / self.thermal_capacity_j_k.max(100.0))
        .clamp(COSMIC_BACKGROUND_KELVIN, 3_000.0);

        // Draper incandescence (`> 798 K` cherry-red radiator glow visible optically!):
        let glow = ((self.coolant_kelvin - 798.0) / 450.0).clamp(0.0, 1.0);

        RadiatorThermalReport {
            coolant_kelvin: self.coolant_kelvin,
            radiated_watts: q_rad,
            absorbed_solar_watts: q_solar,
            net_heating_watts: q_net,
            cherry_red_glow_01: glow,
            reactor_scram_overheat: self.coolant_kelvin >= self.scram_limit_kelvin,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deployed_edge_on_radiators_stabilize_reactor_while_retracted_combat_wings_overheat() {
        let mut deployed = StefanBoltzmannRadiatorLoop::default();
        let mut retracted = StefanBoltzmannRadiatorLoop {
            wings_deployed: false,
            ..StefanBoltzmannRadiatorLoop::default()
        };

        // 2.2 MW fusion/railgun waste heat at 1.0 AU feathered edge-on to Sun (`cos = 0.02`):
        let mut rep_dep = deployed.step_thermal_loop(2.2e6, 1.0, 0.02, 5.0);
        let mut rep_ret = retracted.step_thermal_loop(2.2e6, 1.0, 0.02, 5.0);
        for _ in 0..30 {
            rep_dep = deployed.step_thermal_loop(2.2e6, 1.0, 0.02, 5.0);
            rep_ret = retracted.step_thermal_loop(2.2e6, 1.0, 0.02, 5.0);
        }

        // Deployed 180 m^2 wings equilibrate safely below 900 K; retracted hull cooks past 1,180 K scram!
        assert!(!rep_dep.reactor_scram_overheat);
        assert!(rep_dep.coolant_kelvin < 920.0);
        assert!(rep_ret.reactor_scram_overheat);
    }
}
