//! Magnetospheric Radiation Belts, Water-Shelter Shielding & TMR Avionics (`SPEC.md ASTRO-009`, `RES-004`).
//!
//! Models Van Allen / Jovian trapped-radiation belts and solar Coronal Mass Ejections (`CME`):
//! - **Hydrogen-Rich Shielding (`Water` / `Polyethylene`)** absorbs protons cleanly, whereas bare
//!   high-`Z` metal hulls generate secondary **Bremsstrahlung X-ray showers**;
//! - **Single-Event Upset (`SEU`) Avionics Bit-Flips** scrubbed deterministically via 2-of-3
//!   **Triple Modular Redundancy (`TMR`)** voting!

/// Shielding material class around crew/avionics (`ASTRO-009`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiationShieldLayer {
    pub name: &'static str,
    pub areal_density_g_cm2: f32,
    /// Hydrogen mass fraction (`0.112` water, `0.143` polyethylene, `0.0` steel/lead).
    pub hydrogen_fraction: f32,
    /// Atomic number `Z` (`26` iron, `82` lead -> secondary Bremsstrahlung penalty against relativistic electrons!).
    pub effective_atomic_z: f32,
}

impl RadiationShieldLayer {
    pub const WATER_STORM_SHELTER_30CM: Self = Self {
        name: "WaterStormShelter30cm",
        areal_density_g_cm2: 30.0,
        hydrogen_fraction: 0.112,
        effective_atomic_z: 7.4,
    };
    pub const UNLINED_STEEL_HULL: Self = Self {
        name: "UnlinedSteelHull",
        areal_density_g_cm2: 12.0,
        hydrogen_fraction: 0.0,
        effective_atomic_z: 26.0,
    };
}

/// Radiation dose & TMR avionics fault report (`ASTRO-009`, `RES-004`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TmrVoteOutcome {
    pub consensus_command_bits: u64,
    pub single_bit_upset_scrubbed: bool,
    pub unrecoverable_double_fault: bool,
}

/// Dose rate & avionics bit-flip hazard evaluation (`ASTRO-009`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiationExposureReport {
    pub unshielded_sieverts_hr: f32,
    pub interior_sieverts_hr: f32,
    pub bremsstrahlung_penalty_factor: f32,
    pub seu_bitflip_rate_hz: f32,
}

/// Planetary dipole belt (`L`-shell in planetary radii) + solar CME radiation model (`ASTRO-009`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagnetosphericRadiationBelt {
    /// Peak inner-belt proton/electron dose (`Sv/hr`, `~0.8` Earth Van Allen, `~45.0` Jupiter Europa torus).
    pub belt_peak_sv_hr: f32,
    pub peak_l_shell_radii: f32,
    pub cme_solar_storm_sv_hr: f32,
}

impl Default for MagnetosphericRadiationBelt {
    fn default() -> Self {
        Self {
            belt_peak_sv_hr: 1.8,
            peak_l_shell_radii: 1.85,
            cme_solar_storm_sv_hr: 0.0,
        }
    }
}

impl MagnetosphericRadiationBelt {
    #[must_use]
    pub fn evaluate_exposure(
        &self,
        l_shell_radii: f32,
        shield: &RadiationShieldLayer,
    ) -> RadiationExposureReport {
        let dl = (l_shell_radii.max(1.0) - self.peak_l_shell_radii) / 0.65;
        let belt_sv = self.belt_peak_sv_hr * (-dl * dl).exp();
        let raw_sv_hr = belt_sv + self.cme_solar_storm_sv_hr.max(0.0);

        // Hydrogen-rich stopping power vs high-Z Bremsstrahlung secondary X-ray production:
        let h_boost = 1.0 + shield.hydrogen_fraction * 14.0;
        let atten_len = 18.0 / h_boost;
        let primary_trans = (-shield.areal_density_g_cm2.max(0.0) / atten_len).exp();
        let brems_factor = if shield.hydrogen_fraction < 0.02 && shield.effective_atomic_z > 20.0 {
            1.0 + (shield.effective_atomic_z - 20.0) * 0.028
        } else {
            1.0
        };
        let interior_sv = raw_sv_hr * primary_trans * brems_factor;
        let seu_hz = interior_sv * 0.85;

        RadiationExposureReport {
            unshielded_sieverts_hr: raw_sv_hr,
            interior_sieverts_hr: interior_sv,
            bremsstrahlung_penalty_factor: brems_factor,
            seu_bitflip_rate_hz: seu_hz,
        }
    }

    /// Bitwise 2-of-3 Triple-Modular-Redundancy (`TMR`) voter `(A & B) | (B & C) | (A & C)`
    /// correcting any single-lane cosmic-ray bit-flip in `O(1)` (`RES-004`).
    #[must_use]
    pub const fn vote_triple_modular_redundancy(
        lane_a: u64,
        lane_b: u64,
        lane_c: u64,
    ) -> TmrVoteOutcome {
        let voted = (lane_a & lane_b) | (lane_b & lane_c) | (lane_a & lane_c);
        let all_equal = lane_a == lane_b && lane_b == lane_c;
        let at_least_two_match = lane_a == lane_b || lane_b == lane_c || lane_a == lane_c;
        TmrVoteOutcome {
            consensus_command_bits: voted,
            single_bit_upset_scrubbed: !all_equal && at_least_two_match,
            unrecoverable_double_fault: !at_least_two_match,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_tank_shelter_beats_bare_steel_bremsstrahlung_and_tmr_scrubs_cosmic_ray_bitflips() {
        let belt = MagnetosphericRadiationBelt {
            belt_peak_sv_hr: 12.0,
            peak_l_shell_radii: 2.0,
            cme_solar_storm_sv_hr: 4.0,
        };
        let water = belt.evaluate_exposure(2.0, &RadiationShieldLayer::WATER_STORM_SHELTER_30CM);
        let steel = belt.evaluate_exposure(2.0, &RadiationShieldLayer::UNLINED_STEEL_HULL);

        assert!(steel.bremsstrahlung_penalty_factor > 1.10);
        assert!(water.interior_sieverts_hr < steel.interior_sieverts_hr * 0.08);

        // Cosmic ray flips 5 bits in Lane B -> 2-of-3 TMR recovers exact golden word!
        let cmd = 0xCAFE_BABE_1234_5678_u64;
        let corrupted_b = cmd ^ 0x0010_0400_0002_0081;
        let vote =
            MagnetosphericRadiationBelt::vote_triple_modular_redundancy(cmd, corrupted_b, cmd);
        assert_eq!(vote.consensus_command_bits, cmd);
        assert!(vote.single_bit_upset_scrubbed);
        assert!(!vote.unrecoverable_double_fault);
    }
}
