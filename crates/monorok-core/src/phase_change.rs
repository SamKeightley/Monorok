//! Coupled Stefan Solid–Liquid–Gas Enthalpy-Porosity Phase-Transition Field (`SPEC.md PHY-017`).
//!
//! Solves `H = c_p * T + f_L * L_f + f_V * L_v` across sparse world cells so ice sheets freeze from
//! standing water, molten slag/water slumps under gravity and re-solidifies into load-bearing solid
//! cells when cooled, and boiled steam builds `IdealGas` pressure (`dP = n * R * T / V`) inside
//! sealed vaults—emitting pre-attentive optical and acoustic Dual-Signifiers throughout.

use std::collections::BTreeMap;

use monorok_math::Vec3;

/// Universal molar gas constant `R` (`J / (mol * K)`).
pub const UNIVERSAL_GAS_CONSTANT_J_MOL_K: f32 = 8.314_462;

/// Thermodynamic phase classification derived from specific enthalpy `H`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseState {
    Solid,
    MushyFusion,
    Liquid,
    BoilingTwoPhase,
    SuperheatedVapor,
}

/// Real-units SI latent-heat and phase-change profile (`PHY-017`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubstancePhaseProfile {
    pub name: &'static str,
    pub specific_heat_j_kg_k: f32,
    pub melting_point_k: f32,
    pub boiling_point_k: f32,
    pub latent_heat_fusion_j_kg: f32,
    pub latent_heat_vapor_j_kg: f32,
    pub liquid_mobility: f32,
    pub molar_mass_kg_mol: f32,
}

impl SubstancePhaseProfile {
    /// Pure `H2O` Ice / Water / Steam (`273.15 K` melt, `373.15 K` boil at `1 atm`).
    pub const WATER_ICE: Self = Self {
        name: "WaterIce",
        specific_heat_j_kg_k: 4_184.0,
        melting_point_k: 273.15,
        boiling_point_k: 373.15,
        latent_heat_fusion_j_kg: 334_000.0,
        latent_heat_vapor_j_kg: 2_260_000.0,
        liquid_mobility: 0.65,
        molar_mass_kg_mol: 0.018_015,
    };

    /// Structural Carbon Steel (`1,780 K` fusion, viscous molten slag).
    pub const STRUCTURAL_STEEL: Self = Self {
        name: "StructuralSteel",
        specific_heat_j_kg_k: 486.0,
        melting_point_k: 1_780.0,
        boiling_point_k: 3_134.0,
        latent_heat_fusion_j_kg: 247_000.0,
        latent_heat_vapor_j_kg: 6_090_000.0,
        liquid_mobility: 0.28,
        molar_mass_kg_mol: 0.055_845,
    };

    /// Tholeiitic Volcanic Basalt / Obsidian Lava (`1,420 K` fusion).
    pub const VOLCANIC_BASALT: Self = Self {
        name: "VolcanicBasalt",
        specific_heat_j_kg_k: 840.0,
        melting_point_k: 1_420.0,
        boiling_point_k: 2_900.0,
        latent_heat_fusion_j_kg: 400_000.0,
        latent_heat_vapor_j_kg: 5_200_000.0,
        liquid_mobility: 0.22,
        molar_mass_kg_mol: 0.060_08,
    };

    /// Inverts specific enthalpy `h` (`J/kg`, referenced to `0 K` solid) into `(T, f_liquid, f_vapor, PhaseState)`.
    #[must_use]
    pub fn evaluate_enthalpy(&self, h_j_kg: f32) -> (f32, f32, f32, PhaseState) {
        let cp = self.specific_heat_j_kg_k.max(1.0);
        let h_solid_max = cp * self.melting_point_k;
        let h_liquid_min = h_solid_max + self.latent_heat_fusion_j_kg;
        let h_liquid_max = h_liquid_min + cp * (self.boiling_point_k - self.melting_point_k);
        let h_vapor_min = h_liquid_max + self.latent_heat_vapor_j_kg;

        if h_j_kg <= h_solid_max {
            let t = (h_j_kg / cp).max(1.0);
            (t, 0.0, 0.0, PhaseState::Solid)
        } else if h_j_kg < h_liquid_min {
            let fl =
                ((h_j_kg - h_solid_max) / self.latent_heat_fusion_j_kg.max(1.0)).clamp(0.0, 1.0);
            (self.melting_point_k, fl, 0.0, PhaseState::MushyFusion)
        } else if h_j_kg <= h_liquid_max {
            let t = self.melting_point_k + (h_j_kg - h_liquid_min) / cp;
            (t, 1.0, 0.0, PhaseState::Liquid)
        } else if h_j_kg < h_vapor_min {
            let fv =
                ((h_j_kg - h_liquid_max) / self.latent_heat_vapor_j_kg.max(1.0)).clamp(0.0, 1.0);
            (
                self.boiling_point_k,
                1.0 - fv,
                fv,
                PhaseState::BoilingTwoPhase,
            )
        } else {
            let t = self.boiling_point_k + (h_j_kg - h_vapor_min) / cp;
            (t, 0.0, 1.0, PhaseState::SuperheatedVapor)
        }
    }

    /// Computes specific enthalpy `J/kg` for an initial `(temperature_k, liquid_fraction, vapor_fraction)`.
    #[must_use]
    pub fn enthalpy_at(&self, temperature_k: f32, liquid_frac: f32, vapor_frac: f32) -> f32 {
        let cp = self.specific_heat_j_kg_k.max(1.0);
        if vapor_frac > 0.0 {
            let base_boil = cp * self.boiling_point_k + self.latent_heat_fusion_j_kg;
            base_boil
                + vapor_frac.clamp(0.0, 1.0) * self.latent_heat_vapor_j_kg
                + cp * (temperature_k - self.boiling_point_k).max(0.0)
        } else if temperature_k > self.melting_point_k {
            cp * temperature_k + self.latent_heat_fusion_j_kg
        } else if (temperature_k - self.melting_point_k).abs() < 0.05 && liquid_frac > 0.0 {
            cp * self.melting_point_k + liquid_frac.clamp(0.0, 1.0) * self.latent_heat_fusion_j_kg
        } else {
            cp * temperature_k.max(1.0)
        }
    }
}

/// Pre-attentive optical and 3D acoustic Dual-Signifiers emitted by a phase-transition cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseSignifiers {
    pub clearcoat_gloss: f32,
    pub surface_friction_scale: f32,
    pub steam_hiss_gain_01: f32,
    pub freeze_crackle_gain_01: f32,
    pub load_bearing_solid: bool,
}

/// Sparse cell state inside [`PhaseChangeContinuum`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseCell {
    pub profile: SubstancePhaseProfile,
    pub mass_kg: f32,
    pub specific_enthalpy_j_kg: f32,
    pub temperature_k: f32,
    pub liquid_fraction: f32,
    pub vapor_fraction: f32,
    pub phase: PhaseState,
}

impl PhaseCell {
    #[must_use]
    pub fn new(profile: SubstancePhaseProfile, mass_kg: f32, temperature_k: f32) -> Self {
        let init_liq = if temperature_k > profile.melting_point_k {
            1.0
        } else {
            0.0
        };
        let init_vap = if temperature_k > profile.boiling_point_k {
            1.0
        } else {
            0.0
        };
        let h = profile.enthalpy_at(temperature_k, init_liq, init_vap);
        let (t, fl, fv, phase) = profile.evaluate_enthalpy(h);
        Self {
            profile,
            mass_kg: mass_kg.max(0.0),
            specific_enthalpy_j_kg: h,
            temperature_k: t,
            liquid_fraction: fl,
            vapor_fraction: fv,
            phase,
        }
    }

    #[must_use]
    pub fn signifiers(&self) -> PhaseSignifiers {
        let solid_ice_like =
            self.phase == PhaseState::Solid && self.profile.melting_point_k <= 280.0;
        PhaseSignifiers {
            clearcoat_gloss: if solid_ice_like || self.liquid_fraction > 0.2 {
                0.94
            } else {
                0.15
            },
            surface_friction_scale: if solid_ice_like {
                0.12
            } else if self.liquid_fraction > 0.25 {
                0.45
            } else {
                1.0
            },
            steam_hiss_gain_01: (self.vapor_fraction * 1.4).clamp(0.0, 1.0),
            freeze_crackle_gain_01: if self.phase == PhaseState::MushyFusion {
                (1.0 - (self.liquid_fraction - 0.5).abs() * 2.0).clamp(0.0, 1.0)
            } else {
                0.0
            },
            load_bearing_solid: self.liquid_fraction < 0.18 && self.vapor_fraction < 0.05,
        }
    }

    fn sync_derived(&mut self) {
        let (t, fl, fv, phase) = self.profile.evaluate_enthalpy(self.specific_enthalpy_j_kg);
        self.temperature_k = t;
        self.liquid_fraction = fl;
        self.vapor_fraction = fv;
        self.phase = phase;
    }
}

/// Sparse world-space Stefan phase-transition solver (`PHY-017`).
#[derive(Clone, Debug)]
pub struct PhaseChangeContinuum {
    cell_size_m: f32,
    cells: BTreeMap<[i32; 3], PhaseCell>,
}

impl PhaseChangeContinuum {
    #[must_use]
    pub fn new(cell_size_m: f32) -> Self {
        Self {
            cell_size_m: cell_size_m.max(0.05),
            cells: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn world_to_coord(&self, pos: Vec3) -> [i32; 3] {
        let inv = 1.0 / self.cell_size_m;
        [
            (pos.x * inv).floor() as i32,
            (pos.y * inv).floor() as i32,
            (pos.z * inv).floor() as i32,
        ]
    }

    #[must_use]
    pub fn coord_center(&self, c: [i32; 3]) -> Vec3 {
        Vec3::new(
            (c[0] as f32 + 0.5) * self.cell_size_m,
            (c[1] as f32 + 0.5) * self.cell_size_m,
            (c[2] as f32 + 0.5) * self.cell_size_m,
        )
    }

    pub fn set_cell(&mut self, coord: [i32; 3], cell: PhaseCell) {
        if cell.mass_kg > 1.0e-5 {
            self.cells.insert(coord, cell);
        } else {
            self.cells.remove(&coord);
        }
    }

    #[must_use]
    pub fn cell(&self, coord: [i32; 3]) -> Option<&PhaseCell> {
        self.cells.get(&coord)
    }

    #[must_use]
    pub fn cells(&self) -> &BTreeMap<[i32; 3], PhaseCell> {
        &self.cells
    }

    /// Injects `delta_joules` (positive = heating torch/arc, negative = cryo/blizzard cooling).
    pub fn inject_heat_joules(&mut self, coord: [i32; 3], delta_joules: f32) -> Option<PhaseCell> {
        let cell = self.cells.get_mut(&coord)?;
        if cell.mass_kg > 1.0e-5 {
            cell.specific_enthalpy_j_kg =
                (cell.specific_enthalpy_j_kg + delta_joules / cell.mass_kg).max(400.0);
            cell.sync_derived();
        }
        Some(*cell)
    }

    /// Steps gravitational slump / lateral spreading of molten/liquid mass and re-evaluates solid cells.
    /// Returns the count of load-bearing solid cells after the step.
    pub fn step_flow_and_recrystallize(
        &mut self,
        ambient_kelvin: f32,
        ambient_exchange_w_k: f32,
        dt: f32,
    ) -> usize {
        struct MassTransfer {
            src: [i32; 3],
            dst: [i32; 3],
            profile: SubstancePhaseProfile,
            dm: f32,
            src_h: f32,
        }
        let coords: Vec<[i32; 3]> = self.cells.keys().copied().collect();
        for c in &coords {
            if let Some(cell) = self.cells.get_mut(c) {
                let q = (ambient_kelvin - cell.temperature_k) * ambient_exchange_w_k * dt;
                if cell.mass_kg > 1.0e-5 {
                    cell.specific_enthalpy_j_kg =
                        (cell.specific_enthalpy_j_kg + q / cell.mass_kg).max(400.0);
                    cell.sync_derived();
                }
            }
        }

        let mut transfers: Vec<MassTransfer> = Vec::new();
        for &c in &coords {
            let Some(&cell) = self.cells.get(&c) else {
                continue;
            };
            if cell.liquid_fraction <= 0.35 || cell.mass_kg <= 0.05 {
                continue;
            }
            let below = [c[0], c[1] - 1, c[2]];
            let below_blocked = c[1] <= 0
                || self.cells.get(&below).is_some_and(|b| {
                    b.signifiers().load_bearing_solid && b.mass_kg >= cell.mass_kg * 0.8
                });
            let target = if below_blocked {
                [[c[0] + 1, c[1], c[2]], [c[0] - 1, c[1], c[2]]]
                    .into_iter()
                    .find(|n| self.cells.get(n).map_or(0.0, |x| x.mass_kg) < cell.mass_kg * 0.45)
            } else {
                Some(below)
            };
            if let Some(dst) = target {
                let flow_frac = (cell.profile.liquid_mobility * cell.liquid_fraction * dt * 2.5)
                    .clamp(0.0, 0.48);
                let moved_mass = cell.mass_kg * flow_frac;
                if moved_mass > 1.0e-3 {
                    transfers.push(MassTransfer {
                        src: c,
                        dst,
                        profile: cell.profile,
                        dm: moved_mass,
                        src_h: cell.specific_enthalpy_j_kg,
                    });
                }
            }
        }

        for MassTransfer {
            src,
            dst,
            profile,
            dm,
            src_h,
        } in transfers
        {
            if let Some(s) = self.cells.get_mut(&src) {
                s.mass_kg = (s.mass_kg - dm).max(0.0);
            }
            self.cells
                .entry(dst)
                .and_modify(|d| {
                    let tot = d.mass_kg + dm;
                    d.specific_enthalpy_j_kg =
                        (d.specific_enthalpy_j_kg * d.mass_kg + src_h * dm) / tot.max(1.0e-5);
                    d.mass_kg = tot;
                    d.sync_derived();
                })
                .or_insert_with(|| {
                    let mut c = PhaseCell {
                        profile,
                        mass_kg: dm,
                        specific_enthalpy_j_kg: src_h,
                        temperature_k: profile.melting_point_k,
                        liquid_fraction: 1.0,
                        vapor_fraction: 0.0,
                        phase: PhaseState::Liquid,
                    };
                    c.sync_derived();
                    c
                });
        }
        self.cells.retain(|_, v| v.mass_kg > 1.0e-4);
        self.cells
            .values()
            .filter(|c| c.signifiers().load_bearing_solid)
            .count()
    }

    /// Computes gauge steam/vapor overpressure (`Pascals`, `dP = n * R * T / V`) inside a sealed chamber.
    #[must_use]
    pub fn evaluate_sealed_vapor_overpressure_pa(&self, chamber_volume_m3: f32) -> f32 {
        let vol = chamber_volume_m3.max(0.05);
        let mut total_pa = 0.0_f32;
        for cell in self.cells.values() {
            let vap_mass = cell.mass_kg * cell.vapor_fraction;
            if vap_mass > 1.0e-6 {
                let moles = vap_mass / cell.profile.molar_mass_kg_mol.max(1.0e-4);
                total_pa += (moles * UNIVERSAL_GAS_CONSTANT_J_MOL_K * cell.temperature_k) / vol;
            }
        }
        total_pa
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stefan_ice_plateau_melt_flow_resolidify_and_steam_overpressure() {
        let mut field = PhaseChangeContinuum::new(0.5);
        // 1. 2.0 kg of ice at 263.15 K (-10 C) elevated at y = 1:
        field.set_cell(
            [0, 1, 0],
            PhaseCell::new(SubstancePhaseProfile::WATER_ICE, 2.0, 263.15),
        );
        let c0 = field.cell([0, 1, 0]).unwrap();
        assert_eq!(c0.phase, PhaseState::Solid);
        assert!(c0.signifiers().load_bearing_solid);

        // 2. Add heat to reach halfway across the 273.15 K latent-heat plateau:
        //    Warming 10 K = 2 * 4184 * 10 = 83,680 J; half fusion = 2 * 167,000 = 334,000 J -> 417,680 J
        let mid = field.inject_heat_joules([0, 1, 0], 417_680.0).unwrap();
        assert_eq!(mid.phase, PhaseState::MushyFusion);
        assert!((mid.temperature_k - 273.15).abs() < 0.05);
        assert!((mid.liquid_fraction - 0.50).abs() < 0.05);

        // 3. Finish melting into liquid water (295 K) -> flows down from [0, 1, 0] to [0, 0, 0],
        //    then blast cryo cooling (235 K ambient) to re-freeze into a new solid collision cell at y = 0!
        let _ = field.inject_heat_joules([0, 1, 0], 520_000.0);
        assert_eq!(field.cell([0, 1, 0]).unwrap().phase, PhaseState::Liquid);
        let _ = field.step_flow_and_recrystallize(295.0, 0.0, 0.25);
        assert!(field.cell([0, 0, 0]).is_some());

        let _ = field.inject_heat_joules([0, 0, 0], -600_000.0);
        let refrozen = field.cell([0, 0, 0]).unwrap();
        assert_eq!(refrozen.phase, PhaseState::Solid);
        assert!(refrozen.signifiers().load_bearing_solid);

        // 4. Boil into steam inside a 4.0 m^3 sealed lock -> > 100 kPa overpressure!
        let _ = field.inject_heat_joules([0, 0, 0], 6_500_000.0);
        let overpressure_pa = field.evaluate_sealed_vapor_overpressure_pa(4.0);
        assert!(overpressure_pa > 80_000.0, "dP={overpressure_pa}");
    }
}
