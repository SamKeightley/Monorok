//! Compressible Choked-Nozzle Hull Decompression, Breach Thrust & Vacuum Silence (`SPEC.md PHY-029`, `AUD-020`).
//!
//! Models spacecraft hull punctures (`SparseBrickCsg` railgun/micrometeoroid holes):
//! - **Sonic Choked Blowdown** (`dm/dt = C_d * A * P_0 * sqrt(gamma * M / (R * T_0)) * (2 / (gamma + 1))^((gamma + 1) / (2 * (gamma - 1)))`);
//! - **6-DOF Cold-Gas Reaction Thrust** (`F_breach = -dm/dt * v_exit * breach_outward_normal`);
//! - **Airborne Acoustic Silence in Vacuum**: air-borne audio gain scales with `P / P_atm -> 0.0`,
//!   automatically isolating player hearing to magnetic-boot `LithicWaveNetwork` hull vibrations!

use monorok_math::Vec3;

use crate::UNIVERSAL_GAS_CONSTANT_J_MOL_K;

/// Telemetry & Dual-Signifiers of a depressurizing spacecraft compartment (`ASTRO-004`, `AUD-020`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HullBlowdownReport {
    pub cabin_pressure_pa: f32,
    pub mass_loss_rate_kg_s: f32,
    pub uncommanded_thrust_force_n: Vec3,
    pub airborne_audio_gain_01: f32,
    pub boot_bone_conduction_gain_01: f32,
    pub hypoxia_hazard: bool,
}

/// Pressurized spacecraft cabin subject to hull punctures & bulkhead isolation (`ASTRO-004`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChokedBlowdownHullBreach {
    pub volume_m3: f32,
    pub gas_mass_kg: f32,
    pub temperature_kelvin: f32,
    pub molar_mass_kg_mol: f32,
    pub adiabatic_gamma: f32,
    pub breach_area_m2: f32,
    pub breach_outward_normal: Vec3,
    pub bulkhead_sealed: bool,
}

impl Default for ChokedBlowdownHullBreach {
    fn default() -> Self {
        Self::new_standard_air_cabin(60.0)
    }
}

impl ChokedBlowdownHullBreach {
    /// Initializes a `101.325 kPa`, `293.15 K` dry-air (`M = 0.02897 kg/mol`) cabin of `volume_m3`.
    #[must_use]
    pub fn new_standard_air_cabin(volume_m3: f32) -> Self {
        let vol = volume_m3.max(1.0);
        let molar_mass = 0.028_97_f32;
        let t = 293.15_f32;
        let p_atm = 101_325.0_f32;
        let mass_kg = (p_atm * vol * molar_mass) / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t);
        Self {
            volume_m3: vol,
            gas_mass_kg: mass_kg,
            temperature_kelvin: t,
            molar_mass_kg_mol: molar_mass,
            adiabatic_gamma: 1.40,
            breach_area_m2: 0.0,
            breach_outward_normal: Vec3::X,
            bulkhead_sealed: false,
        }
    }

    #[must_use]
    pub fn pressure_pa(&self) -> f32 {
        let moles = self.gas_mass_kg.max(0.0) / self.molar_mass_kg_mol.max(1.0e-4);
        (moles * UNIVERSAL_GAS_CONSTANT_J_MOL_K * self.temperature_kelvin) / self.volume_m3.max(0.1)
    }

    pub fn puncture_hull(&mut self, hole_area_m2: f32, outward_normal: Vec3) {
        self.breach_area_m2 = (self.breach_area_m2 + hole_area_m2.max(0.0)).min(4.0);
        if outward_normal.length_sq() > 1.0e-6 {
            self.breach_outward_normal = outward_normal.normalize_or_zero();
        }
    }

    /// Steps choked sonic blowdown into `0 Pa` space vacuum over `dt_sec`.
    pub fn step_decompression(&mut self, dt_sec: f32) -> HullBlowdownReport {
        let dt = dt_sec.clamp(0.0, 5.0);
        let p0 = self.pressure_pa();
        let mut m_dot = 0.0_f32;
        let mut reaction_thrust = Vec3::ZERO;

        if !self.bulkhead_sealed && self.breach_area_m2 > 1.0e-6 && p0 > 1.0 {
            let g = self.adiabatic_gamma.max(1.1);
            let choked_factor = (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
            let r_spec = UNIVERSAL_GAS_CONSTANT_J_MOL_K / self.molar_mass_kg_mol;
            let cd = 0.82_f32;
            m_dot = cd
                * self.breach_area_m2
                * p0
                * (g / (r_spec * self.temperature_kelvin.max(20.0))).sqrt()
                * choked_factor;
            let mass_before = self.gas_mass_kg;
            let t0 = self.temperature_kelvin;
            let lost = (m_dot * dt).min(self.gas_mass_kg);
            self.gas_mass_kg = (self.gas_mass_kg - lost).max(0.0);
            if mass_before > 1.0e-8 {
                // Adiabatic tank: the gas that remains expands isentropically,
                // `T ∝ m^(γ-1)`, which is the flash-chill of a vacuum blowdown.
                let ratio = (self.gas_mass_kg / mass_before).clamp(0.0, 1.0);
                self.temperature_kelvin =
                    (t0 * ratio.powf(self.adiabatic_gamma - 1.0)).clamp(20.0, 5_000.0);
            }

            // Sonic throat exit speed of the gas that left this step, at the
            // pre-expansion stagnation temperature:
            // `v_exit = sqrt(2 * gamma / (gamma + 1) * R_spec * T_0)`.
            let v_exit = (2.0 * g / (g + 1.0) * r_spec * t0.max(20.0)).sqrt();
            reaction_thrust = -self.breach_outward_normal * (m_dot * v_exit);
        }

        let p_after = self.pressure_pa();
        let air_audio = (p_after / 101_325.0).clamp(0.0, 1.0).sqrt();

        HullBlowdownReport {
            cabin_pressure_pa: p_after,
            mass_loss_rate_kg_s: m_dot,
            uncommanded_thrust_force_n: reaction_thrust,
            airborne_audio_gain_01: air_audio,
            boot_bone_conduction_gain_01: 1.0,
            hypoxia_hazard: p_after < 32_000.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn railgun_puncture_vents_sonic_plume_pushes_hull_and_silences_airborne_sound_in_vacuum() {
        let mut cabin = ChokedBlowdownHullBreach::new_standard_air_cabin(50.0);
        assert!((cabin.pressure_pa() - 101_325.0).abs() < 50.0);

        // 0.08 m^2 railgun breach on starboard (+X) bulkhead -> pushes ship portward (-X)!
        cabin.puncture_hull(0.08, Vec3::X);
        let first = cabin.step_decompression(0.2);
        assert!(first.mass_loss_rate_kg_s > 10.0);
        assert!(first.uncommanded_thrust_force_n.x < -3_000.0);

        // A 50 m³ bay through a 0.08 m² choked orifice is still ~1.5 kPa after 15 s.
        // Isentropic blowdown crosses 200 Pa (airborne gain < 0.05) at about 26 s.
        let mut last = first;
        for _ in 0..60 {
            last = cabin.step_decompression(0.5);
        }
        assert!(last.cabin_pressure_pa < 200.0);
        assert!(last.airborne_audio_gain_01 < 0.05);
        assert!(cabin.temperature_kelvin < 100.0);
        assert_eq!(last.boot_bone_conduction_gain_01, 1.0);
        assert!(last.hypoxia_hazard);
    }
}
