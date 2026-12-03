//! Granular Jamming, Janssen Silo Arching & Shear-Thickening Quicksand (`SPEC.md PHY-025`).
//!
//! Models non-Newtonian granular matter (`sand`, `rubble`, `silo grain`, `wet silt`):
//! 1. **Janssen's Silo Pressure Law (`p_z = (rho * g * R / (mu * K)) * (1 - exp(-mu * K * z / R))`)**:
//!    vertical pressure saturates exponentially because wall friction supports overhead weight;
//! 2. **Compressive Force-Chain Arch Jamming**: outlet arches support static loads until an external
//!    seismic/hammer vibration (`LithicWaveNetwork`) exceeds critical unjamming acceleration;
//! 3. **Bagnold Shear-Thickening Dilatancy (`tau ~ gamma_dot^2`)**: sprinting fast across wet silt
//!    jams grains solid underfoot, whereas standing still liquefies into sinking quicksand!

/// Evaluation of footstep/vehicle support on shear-thickening wet silt/quicksand (`PHY-025`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DilatantFootstepState {
    pub strain_rate_s_inv: f32,
    pub jammed_solid_underfoot: bool,
    pub effective_bearing_pressure_pa: f32,
    pub sink_speed_mps: f32,
}

/// Granular silo, rubble-arch, and shear-thickening quicksand solver (`PHY-025`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GranularJammingVault {
    pub bulk_density_kg_m3: f32,
    pub wall_friction_mu: f32,
    /// Janssen horizontal-to-vertical stress redirection ratio `K` (`~0.58`).
    pub janssen_k: f32,
    pub silo_hydraulic_radius_m: f32,
    pub arch_jammed: bool,
    /// Critical seismic peak ground acceleration (`m/s^2`) that breaks a jammed rubble arch.
    pub unjam_vibration_m_s2: f32,
    /// Critical Bagnold shear strain rate (`s^-1`) for wet-silt shear-thickening jamming.
    pub dilatant_critical_strain_rate: f32,
}

impl Default for GranularJammingVault {
    fn default() -> Self {
        Self {
            bulk_density_kg_m3: 1_620.0,
            wall_friction_mu: 0.52,
            janssen_k: 0.58,
            silo_hydraulic_radius_m: 1.2,
            arch_jammed: true,
            unjam_vibration_m_s2: 14.0,
            dilatant_critical_strain_rate: 8.5,
        }
    }
}

impl GranularJammingVault {
    /// Janssen vertical floor pressure (`Pascals`) at fill depth `depth_m`, dramatically lower than
    /// hydrostatic `rho * g * depth` in tall silos!
    #[must_use]
    pub fn janssen_vertical_pressure_pa(&self, depth_m: f32, gravity_m_s2: f32) -> f32 {
        let z = depth_m.max(0.0);
        let r = self.silo_hydraulic_radius_m.max(0.05);
        let mu_k = (self.wall_friction_mu * self.janssen_k).max(0.02);
        let char_len = r / mu_k;
        let p_max = self.bulk_density_kg_m3 * gravity_m_s2.max(0.0) * char_len;
        p_max * (1.0 - (-z / char_len).exp())
    }

    /// Applies a `LithicWaveNetwork` hammer/blast vibration (`m/s^2`); unjams the arch and returns
    /// mass discharge rate (`kg/s`, Beverloo orifice law) once unjammed!
    pub fn apply_seismic_shock_and_discharge(
        &mut self,
        vibration_accel_m_s2: f32,
        orifice_diameter_m: f32,
        gravity_m_s2: f32,
    ) -> f32 {
        if vibration_accel_m_s2 >= self.unjam_vibration_m_s2 {
            self.arch_jammed = false;
        }
        if self.arch_jammed {
            0.0
        } else {
            let d = orifice_diameter_m.max(0.05);
            0.58 * self.bulk_density_kg_m3 * gravity_m_s2.max(0.1).sqrt() * d.powf(2.5)
        }
    }

    /// Evaluates Bagnold shear-thickening dilatancy under foot/wheel impact speed `impact_speed_mps`
    /// over shear-layer thickness `layer_depth_m` for load pressure `applied_pressure_pa`.
    #[must_use]
    pub fn evaluate_quicksand_step(
        &self,
        impact_speed_mps: f32,
        layer_depth_m: f32,
        applied_pressure_pa: f32,
    ) -> DilatantFootstepState {
        let gamma_dot = impact_speed_mps.abs() / layer_depth_m.max(0.05);
        // Buoyant base yield + Bagnold quadratic shear-thickening stress:
        let bagnold_pa = 1_800.0 + 420.0 * gamma_dot * gamma_dot;
        let jammed =
            gamma_dot >= self.dilatant_critical_strain_rate && bagnold_pa >= applied_pressure_pa;
        let sink = if jammed {
            0.0
        } else {
            ((applied_pressure_pa - bagnold_pa).max(0.0) / 35_000.0).clamp(0.02, 0.85)
        };
        DilatantFootstepState {
            strain_rate_s_inv: gamma_dot,
            jammed_solid_underfoot: jammed,
            effective_bearing_pressure_pa: bagnold_pa,
            sink_speed_mps: sink,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn janssen_saturates_silo_pressure_hammer_unjams_arch_and_sprinting_jams_quicksand() {
        let mut vault = GranularJammingVault::default();
        // At 30 m fill depth, hydrostatic pressure would be 476 kPa, while Janssen saturates < 70 kPa!
        let hydro_pa = 1_620.0 * 9.81 * 30.0;
        let janssen_pa = vault.janssen_vertical_pressure_pa(30.0, 9.81);
        assert!(janssen_pa < hydro_pa * 0.20);

        // Gentle footstep (2 m/s^2) leaves rubble arch jammed (0 kg/s); 22 m/s^2 hammer blow unjams!
        assert_eq!(vault.apply_seismic_shock_and_discharge(2.0, 0.6, 9.81), 0.0);
        let flow_kg_s = vault.apply_seismic_shock_and_discharge(22.0, 0.6, 9.81);
        assert!(flow_kg_s > 400.0);

        // Standing still (0.05 m/s) under 28 kPa boot pressure sinks into wet silt; sprinting (3.5 m/s) jams solid!
        let stand = vault.evaluate_quicksand_step(0.05, 0.25, 28_000.0);
        let sprint = vault.evaluate_quicksand_step(3.5, 0.25, 28_000.0);
        assert!(!stand.jammed_solid_underfoot);
        assert!(stand.sink_speed_mps > 0.2);
        assert!(sprint.jammed_solid_underfoot);
        assert_eq!(sprint.sink_speed_mps, 0.0);
    }
}
