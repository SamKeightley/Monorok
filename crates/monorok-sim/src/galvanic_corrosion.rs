//! Galvanic Electro-Chemical Corrosion, Sacrificial Anode Protection & Electrolysis (`SPEC.md PHY-018`).
//!
//! Couples standard reduction potentials (`E^0`), electrolyte conductivity (`0.0` dry -> `4.8 S/m`
//! seawater), Faraday mass loss (`dm = I * dt * M / (z * F)`), structural yield degradation, and
//! `> 1.23 V` submerged DC wire `H2` gas evolution.

/// Faraday constant `F` (`Coulombs / mol` of electrons).
pub const FARADAY_CONSTANT_C_MOL: f32 = 96_485.336;
/// Thermodynamic water electrolysis decomposition threshold (`Volts`).
pub const WATER_ELECTROLYSIS_THRESHOLD_V: f32 = 1.23;

/// Standard electrode series entry (`E^0` in Volts vs Standard Hydrogen Electrode).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectrodeMetal {
    pub name: &'static str,
    pub standard_potential_v: f32,
    pub molar_mass_kg_mol: f32,
    pub valence_z: u8,
}

impl ElectrodeMetal {
    pub const GOLD: Self = Self {
        name: "Gold",
        standard_potential_v: 1.50,
        molar_mass_kg_mol: 0.196_97,
        valence_z: 3,
    };
    pub const COPPER: Self = Self {
        name: "Copper",
        standard_potential_v: 0.34,
        molar_mass_kg_mol: 0.063_546,
        valence_z: 2,
    };
    pub const CARBON_STEEL: Self = Self {
        name: "CarbonSteel",
        standard_potential_v: -0.44,
        molar_mass_kg_mol: 0.055_845,
        valence_z: 2,
    };
    pub const ZINC_ANODE: Self = Self {
        name: "ZincAnode",
        standard_potential_v: -0.76,
        molar_mass_kg_mol: 0.065_38,
        valence_z: 2,
    };
    pub const ALUMINUM: Self = Self {
        name: "Aluminum",
        standard_potential_v: -1.66,
        molar_mass_kg_mol: 0.026_98,
        valence_z: 3,
    };
    pub const MAGNESIUM_ANODE: Self = Self {
        name: "MagnesiumAnode",
        standard_potential_v: -2.37,
        molar_mass_kg_mol: 0.024_305,
        valence_z: 2,
    };
}

/// Step telemetry and Dual-Signifiers emitted by a [`GalvanicCorrosionCell`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GalvanicStepReport {
    pub galvanic_current_amps: f32,
    pub structural_integrity_01: f32,
    pub sacrificial_anode_remaining_01: f32,
    pub patina_thickness_nm: f32,
    pub hydrogen_evolution_mol_s: f32,
    pub cathodically_protected: bool,
}

/// Bimetallic structural joint with optional sacrificial anode protection (`PHY-018`).
#[derive(Clone, Debug, PartialEq)]
pub struct GalvanicCorrosionCell {
    pub structural_metal: ElectrodeMetal,
    pub coupled_metal: ElectrodeMetal,
    pub contact_area_m2: f32,
    pub electrolyte_path_m: f32,
    pub initial_structural_mass_kg: f32,
    pub corroded_structural_mass_kg: f32,
    pub sacrificial_anode: Option<(ElectrodeMetal, f32, f32)>, // (metal, initial_kg, remaining_kg)
    pub patina_thickness_nm: f32,
}

impl GalvanicCorrosionCell {
    #[must_use]
    pub fn new_bimetallic_joint(
        structural_metal: ElectrodeMetal,
        coupled_metal: ElectrodeMetal,
        contact_area_m2: f32,
        initial_structural_mass_kg: f32,
    ) -> Self {
        Self {
            structural_metal,
            coupled_metal,
            contact_area_m2: contact_area_m2.max(1.0e-5),
            electrolyte_path_m: 0.015,
            initial_structural_mass_kg: initial_structural_mass_kg.max(1.0e-4),
            corroded_structural_mass_kg: 0.0,
            sacrificial_anode: None,
            patina_thickness_nm: 12.0,
        }
    }

    pub fn attach_sacrificial_anode(&mut self, anode_metal: ElectrodeMetal, mass_kg: f32) {
        let m = mass_kg.max(0.0);
        self.sacrificial_anode = Some((anode_metal, m.max(1.0e-5), m));
    }

    #[must_use]
    pub fn structural_integrity_01(&self) -> f32 {
        (1.0 - self.corroded_structural_mass_kg / self.initial_structural_mass_kg).clamp(0.0, 1.0)
    }

    /// Computes degraded structural yield strength (`MPa`) with pitting concentration exponent `1.6`.
    #[must_use]
    pub fn effective_yield_strength_mpa(&self, base_yield_mpa: f32) -> f32 {
        base_yield_mpa * self.structural_integrity_01().powf(1.6)
    }

    /// Advances galvanic mass loss and optional impressed-voltage (`KirchhoffGridSolver`) electrolysis.
    /// `electrolyte_sigma_s_m`: `0.0` = dry air, `0.05` = rain, `4.8` = `3.5%` seawater brine.
    pub fn step_electrochemistry(
        &mut self,
        electrolyte_sigma_s_m: f32,
        external_dc_volts: f32,
        time_acceleration: f32,
        dt_sec: f32,
    ) -> GalvanicStepReport {
        let sigma = electrolyte_sigma_s_m.max(0.0);
        let eff_dt = dt_sec.max(0.0) * time_acceleration.max(1.0);
        if sigma <= 1.0e-6 || eff_dt <= 0.0 {
            return GalvanicStepReport {
                galvanic_current_amps: 0.0,
                structural_integrity_01: self.structural_integrity_01(),
                sacrificial_anode_remaining_01: self
                    .sacrificial_anode
                    .map_or(0.0, |(_, init, rem)| (rem / init).clamp(0.0, 1.0)),
                patina_thickness_nm: self.patina_thickness_nm,
                hydrogen_evolution_mol_s: 0.0,
                cathodically_protected: false,
            };
        }

        let conductance_s = sigma * self.contact_area_m2 / self.electrolyte_path_m.max(1.0e-3);

        // Check active sacrificial anode protection first (`E_anode < E_structural` and `rem > 0`):
        let mut protected = false;
        let mut current_amps = 0.0_f32;
        if let Some((anode, _init_m, rem_m)) = &mut self.sacrificial_anode {
            if *rem_m > 1.0e-6
                && anode.standard_potential_v < self.structural_metal.standard_potential_v
            {
                protected = true;
                let cathode_v = self
                    .coupled_metal
                    .standard_potential_v
                    .max(self.structural_metal.standard_potential_v);
                let emf = (cathode_v - anode.standard_potential_v).max(0.0);
                current_amps = emf * conductance_s;
                let dm = (current_amps * eff_dt * anode.molar_mass_kg_mol)
                    / (f32::from(anode.valence_z.max(1)) * FARADAY_CONSTANT_C_MOL);
                *rem_m = (*rem_m - dm).max(0.0);
            }
        }

        if !protected {
            // Structural metal corrodes iff it is anodic (`E^0` lower) relative to `coupled_metal`:
            let emf = (self.coupled_metal.standard_potential_v
                - self.structural_metal.standard_potential_v)
                .max(0.0);
            current_amps = emf * conductance_s;
            let dm = (current_amps * eff_dt * self.structural_metal.molar_mass_kg_mol)
                / (f32::from(self.structural_metal.valence_z.max(1)) * FARADAY_CONSTANT_C_MOL);
            self.corroded_structural_mass_kg =
                (self.corroded_structural_mass_kg + dm).min(self.initial_structural_mass_kg);
            self.patina_thickness_nm = (self.patina_thickness_nm + dm * 2.5e6).min(850.0);
        }

        let over_v = (external_dc_volts.abs() - WATER_ELECTROLYSIS_THRESHOLD_V).max(0.0);
        let electro_amps = over_v * conductance_s;
        let h2_mol_s = electro_amps / (2.0 * FARADAY_CONSTANT_C_MOL);

        GalvanicStepReport {
            galvanic_current_amps: current_amps,
            structural_integrity_01: self.structural_integrity_01(),
            sacrificial_anode_remaining_01: self
                .sacrificial_anode
                .map_or(0.0, |(_, init, rem)| (rem / init).clamp(0.0, 1.0)),
            patina_thickness_nm: self.patina_thickness_nm,
            hydrogen_evolution_mol_s: h2_mol_s,
            cathodically_protected: protected,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seawater_galvanic_corrosion_vs_zinc_sacrificial_protection_and_electrolysis() {
        let mut bare_bolt = GalvanicCorrosionCell::new_bimetallic_joint(
            ElectrodeMetal::CARBON_STEEL,
            ElectrodeMetal::COPPER,
            0.012,
            0.080,
        );
        let mut protected_bolt = bare_bolt.clone();
        protected_bolt.attach_sacrificial_anode(ElectrodeMetal::ZINC_ANODE, 0.050);

        // Dry air (`sigma = 0`) causes zero corrosion:
        let dry = bare_bolt.step_electrochemistry(0.0, 0.0, 3_600.0, 1.0);
        assert_eq!(dry.structural_integrity_01, 1.0);

        // Seawater (`sigma = 4.8 S/m`) over accelerated marine exposure:
        for _ in 0..20 {
            let _ = bare_bolt.step_electrochemistry(4.8, 0.0, 1_800.0, 1.0);
            let rep_zn = protected_bolt.step_electrochemistry(4.8, 24.0, 1_800.0, 1.0);
            assert!(rep_zn.cathodically_protected);
            assert!(rep_zn.hydrogen_evolution_mol_s > 1.0e-5);
        }

        assert!(bare_bolt.structural_integrity_01() < 0.65);
        assert!(bare_bolt.effective_yield_strength_mpa(530.0) < 280.0);
        assert!(bare_bolt.patina_thickness_nm > 200.0);
        assert!((protected_bolt.structural_integrity_01() - 1.0).abs() < 1.0e-5);
        assert!(protected_bolt.sacrificial_anode.unwrap().2 < 0.050);
    }
}
