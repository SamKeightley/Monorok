//! Diegetic Kirchhoff Power-Grid, Short-Circuit & Electro-Thermal Solver (`KirchhoffGridSolver`, `SPEC.md PHY-015`).
//!
//! Replaces fake `"is_powered: bool"` triggers with a real sparse Nodal Conductance (`G * v = i`)
//! electrical network coupled two-way to [`PhysicalSubstance`] and [`EntropySharcGrid`]:
//! - **Material-Derived Electrical Conductivity (`sigma_e`):** [`SubstanceElectricalConductivity::electrical_conductivity_s_m`]
//!   derives SI conductivity from optical extinction `k` (Drude/Wiedemann-Franz). Dropping a
//!   [`PhysicalSubstance::SEASONED_OAK`] plank across `240 V` busbars does nothing (`R > 10^11 Ohm`),
//!   whereas dropping a [`PhysicalSubstance::STRUCTURAL_STEEL`] crowbar bridges the rails (`R ~ 0.15 Ohm`)!
//! - **Voltage-Sag Brownouts & Backward-Euler Supercapacitors:** Short-circuits pull down bus rail
//!   voltages across internal source impedance (`emf / R_int`), dimming lights while backup
//!   [`CapacitorBank`]s discharge `C * dV/dt` to sustain emergency loads.
//! - **Electro-Thermal `EntropySHARC` Coupling & $I^2 t$ Breakers:** Branch currents deposit
//!   `P = I^2 * R * dt` Joule heat directly into [`EntropySharcGrid`], boil away water-film shorts,
//!   spawn plasma arc [`ParticleBurst`]s, and trip [`ThermalMagneticBreaker`]s when accumulated
//!   `I^2 * t` exceeds rated clearing energy!

use monorok_math::Vec3;

use monorok_core::PhysicalSubstance;

use crate::{EntropySharcGrid, ParticleBurst, AMBIENT_KELVIN};

/// SI electrical conductivity derived from a [`PhysicalSubstance`] (`PHY-015`).
///
/// `PhysicalSubstance` lives in `monorok-core`, so this is a trait rather than an inherent impl.
pub trait SubstanceElectricalConductivity {
    /// Derives SI electrical conductivity `sigma_e` (`Siemens / metre`) from optical extinction `k`
    /// and material class (`PHY-015`):
    /// - Conductors (`mean_k > 0.8`, e.g. `STRUCTURAL_STEEL`): `~6.2e6 S/m`
    /// - Liquid water (`WATER_20C`, dissolved electrolytes): `0.25 S/m`
    /// - Damp snow / ice: `1.0e-3 S/m`
    /// - Dry dielectrics (`SEASONED_OAK`, `TEMPERED_GLASS`, `REINFORCED_CONCRETE`): `1.0e-12 S/m`
    #[must_use]
    fn electrical_conductivity_s_m(&self) -> f32;
}

impl SubstanceElectricalConductivity for PhysicalSubstance {
    fn electrical_conductivity_s_m(&self) -> f32 {
        let mean_k = (self.extinction_k[0] + self.extinction_k[1] + self.extinction_k[2]) / 3.0;
        if mean_k > 0.8 {
            // Drude-scaled metallic conductivity (`~6.2 MS/m` for carbon steel, higher for pure Cu/Ag):
            (mean_k * 2.1e6).clamp(1.0e5, 6.0e7)
        } else if self.density_kg_m3 < 1_050.0 && self.poisson_ratio > 0.48 {
            0.25
        } else if self.density_kg_m3 < 350.0 {
            1.0e-3
        } else {
            1.0e-12
        }
    }
}

/// Norton-equivalent DC generator, battery, or rectifier rail (`node_pos` relative to `node_neg`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcSourceBranch {
    pub node_pos: usize,
    pub node_neg: usize,
    pub emf_volts: f32,
    pub internal_resistance_ohm: f32,
    pub enabled: bool,
}

/// Passive resistive cable, lamp, solenoid, or foreign bridging object (`PHY-015`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResistiveBranch {
    pub node_a: usize,
    pub node_b: usize,
    pub base_resistance_ohm: f32,
    pub world_pos: Vec3,
    pub substance: PhysicalSubstance,
    pub is_fault_short: bool,
    pub last_current_amps: f32,
    pub last_power_watts: f32,
}

/// Backward-Euler companion capacitor bank (`G_eq = C / dt`, `I_eq = G_eq * V_prev`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapacitorBank {
    pub node_pos: usize,
    pub node_neg: usize,
    pub capacitance_farads: f32,
    pub prev_voltage: f32,
}

/// Thermal-magnetic protective circuit breaker with $I^2 t$ overload curve & instantaneous trip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalMagneticBreaker {
    pub node_a: usize,
    pub node_b: usize,
    pub closed_resistance_ohm: f32,
    pub rated_amps: f32,
    /// Thermal trip energy threshold $\int (I^2 - I_{\text{rated}}^2) \, dt$ (`A^2 * s`).
    pub trip_i2t_a2s: f32,
    /// Instantaneous magnetic solenoid trip current (`Amps`).
    pub magnetic_trip_amps: f32,
    pub accumulated_i2t: f32,
    pub tripped: bool,
    pub last_current_amps: f32,
}

/// Exposed terminal pair susceptible to `EntropySharcGrid` water/moisture electrolyte shorting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposedTerminalPair {
    pub node_a: usize,
    pub node_b: usize,
    pub world_pos: Vec3,
    pub gap_m: f32,
}

/// Telemetry returned by one [`KirchhoffGridSolver::step_grid`] electro-thermal step (`PHY-015`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KirchhoffStepReport {
    pub total_joule_heat_deposited_j: f32,
    pub breakers_tripped_this_step: Vec<usize>,
    pub arc_bursts: Vec<ParticleBurst>,
}

/// Zero-steady-state-allocation Nodal Conductance (`G * v = i`) power-grid & short-circuit solver (`PHY-015`).
///
/// Node `0` is always the `0.0 V` chassis/earth reference ground; nodes `1..node_count` carry solved
/// potentials in Volts.
#[derive(Clone, Debug)]
pub struct KirchhoffGridSolver {
    node_voltages: Vec<f32>,
    sources: Vec<DcSourceBranch>,
    resistors: Vec<ResistiveBranch>,
    capacitors: Vec<CapacitorBank>,
    breakers: Vec<ThermalMagneticBreaker>,
    exposed_terminals: Vec<ExposedTerminalPair>,
    scratch_g: Vec<f32>,
    scratch_i: Vec<f32>,
}

impl KirchhoffGridSolver {
    /// Creates a circuit solver with `node_count` total nodes (`node 0` = ground, `1..node_count` = live rails).
    #[must_use]
    pub fn new(node_count: usize) -> Self {
        let n = node_count.max(2);
        let unknowns = n - 1;
        Self {
            node_voltages: vec![0.0; n],
            sources: Vec::new(),
            resistors: Vec::new(),
            capacitors: Vec::new(),
            breakers: Vec::new(),
            exposed_terminals: Vec::new(),
            scratch_g: vec![0.0; unknowns * unknowns],
            scratch_i: vec![0.0; unknowns],
        }
    }

    #[must_use]
    pub fn node_voltage(&self, node: usize) -> f32 {
        self.node_voltages.get(node).copied().unwrap_or(0.0)
    }

    #[must_use]
    pub fn breakers(&self) -> &[ThermalMagneticBreaker] {
        &self.breakers
    }

    #[must_use]
    pub fn resistors(&self) -> &[ResistiveBranch] {
        &self.resistors
    }

    pub fn add_dc_source(
        &mut self,
        node_pos: usize,
        node_neg: usize,
        emf_volts: f32,
        internal_resistance_ohm: f32,
    ) -> usize {
        let id = self.sources.len();
        self.sources.push(DcSourceBranch {
            node_pos,
            node_neg,
            emf_volts,
            internal_resistance_ohm: internal_resistance_ohm.max(1.0e-3),
            enabled: true,
        });
        id
    }

    pub fn add_resistive_load(
        &mut self,
        node_a: usize,
        node_b: usize,
        resistance_ohm: f32,
        world_pos: Vec3,
        substance: PhysicalSubstance,
    ) -> usize {
        let id = self.resistors.len();
        self.resistors.push(ResistiveBranch {
            node_a,
            node_b,
            base_resistance_ohm: resistance_ohm.max(1.0e-3),
            world_pos,
            substance,
            is_fault_short: false,
            last_current_amps: 0.0,
            last_power_watts: 0.0,
        });
        id
    }

    /// Bridges `node_a` and `node_b` with a physical object of `substance` (e.g. a dropped steel
    /// crowbar vs an oak plank!), automatically deriving `R = L / (sigma_e * A) + R_contact`!
    #[allow(clippy::too_many_arguments)]
    pub fn bridge_nodes_with_substance(
        &mut self,
        node_a: usize,
        node_b: usize,
        length_m: f32,
        cross_section_m2: f32,
        contact_resistance_ohm: f32,
        world_pos: Vec3,
        substance: PhysicalSubstance,
    ) -> usize {
        let sigma = substance.electrical_conductivity_s_m().max(1.0e-15);
        let bulk_r = length_m.max(0.005) / (sigma * cross_section_m2.max(1.0e-6));
        let total_r = (bulk_r + contact_resistance_ohm.max(0.002)).min(1.0e12);
        let is_short = total_r < 2.0;
        let id = self.resistors.len();
        self.resistors.push(ResistiveBranch {
            node_a,
            node_b,
            base_resistance_ohm: total_r,
            world_pos,
            substance,
            is_fault_short: is_short,
            last_current_amps: 0.0,
            last_power_watts: 0.0,
        });
        id
    }

    pub fn add_capacitor_bank(
        &mut self,
        node_pos: usize,
        node_neg: usize,
        capacitance_farads: f32,
        initial_voltage: f32,
    ) -> usize {
        let id = self.capacitors.len();
        self.capacitors.push(CapacitorBank {
            node_pos,
            node_neg,
            capacitance_farads: capacitance_farads.max(1.0e-6),
            prev_voltage: initial_voltage,
        });
        id
    }

    pub fn add_breaker(
        &mut self,
        node_a: usize,
        node_b: usize,
        rated_amps: f32,
        trip_i2t_a2s: f32,
        magnetic_trip_amps: f32,
    ) -> usize {
        let id = self.breakers.len();
        self.breakers.push(ThermalMagneticBreaker {
            node_a,
            node_b,
            closed_resistance_ohm: 0.01,
            rated_amps: rated_amps.max(0.5),
            trip_i2t_a2s: trip_i2t_a2s.max(1.0),
            magnetic_trip_amps: magnetic_trip_amps.max(rated_amps * 2.0),
            accumulated_i2t: 0.0,
            tripped: false,
            last_current_amps: 0.0,
        });
        id
    }

    pub fn reset_breaker(&mut self, breaker_id: usize) {
        if let Some(b) = self.breakers.get_mut(breaker_id) {
            b.tripped = false;
            b.accumulated_i2t = 0.0;
        }
    }

    pub fn add_exposed_terminals(
        &mut self,
        node_a: usize,
        node_b: usize,
        world_pos: Vec3,
        gap_m: f32,
    ) {
        self.exposed_terminals.push(ExposedTerminalPair {
            node_a,
            node_b,
            world_pos,
            gap_m: gap_m.max(0.002),
        });
    }

    /// Solves `G * v = i` nodal potentials, discharges/charges capacitors, deposits $I^2 R \Delta t$
    /// Joule heat into `entropy`, emits plasma arc [`ParticleBurst`]s on live shorts, and updates
    /// $I^2 t$ breaker states!
    #[allow(clippy::too_many_lines)]
    pub fn step_grid(
        &mut self,
        dt: f32,
        mut entropy: Option<&mut EntropySharcGrid>,
        vfx_pool_first: u32,
        seed: u32,
    ) -> KirchhoffStepReport {
        let dt_s = dt.clamp(1.0e-4, 0.25);
        let unknowns = self.node_voltages.len() - 1;
        self.scratch_g.fill(0.0);
        self.scratch_i.fill(0.0);

        // Tiny `1e-9 S` bleed to ground on every node guarantees non-singular `G` even when a
        // tripped breaker isolates a floating sub-bus!
        for k in 0..unknowns {
            self.scratch_g[k * unknowns + k] = 1.0e-9;
        }

        // 1. Stamp Norton DC sources:
        for src in &self.sources {
            if !src.enabled {
                continue;
            }
            let g = 1.0 / src.internal_resistance_ohm;
            let i_norton = src.emf_volts * g;
            stamp_conductance(&mut self.scratch_g, unknowns, src.node_pos, src.node_neg, g);
            stamp_current(&mut self.scratch_i, src.node_pos, src.node_neg, i_norton);
        }

        // 2. Stamp resistive loads & foreign bridges (with PTC thermal resistance from `EntropySHARC`):
        for r in &self.resistors {
            let temp_k = entropy.as_deref().map_or(AMBIENT_KELVIN, |grid| {
                grid.sample_at(r.world_pos).temperature_k
            });
            // Metallic positive temperature coefficient (`alpha ~ 0.0038 / K` for steel/copper):
            let ptc = if r.substance.electrical_conductivity_s_m() > 1.0e4 {
                (1.0 + 0.0038 * (temp_k - AMBIENT_KELVIN)).clamp(0.5, 6.0)
            } else {
                1.0
            };
            let g = 1.0 / (r.base_resistance_ohm * ptc).max(1.0e-4);
            stamp_conductance(&mut self.scratch_g, unknowns, r.node_a, r.node_b, g);
        }

        // 3. Stamp Backward-Euler capacitor banks (`G_eq = C / dt`, `I_eq = G_eq * V_prev`):
        for cap in &self.capacitors {
            let g_eq = cap.capacitance_farads / dt_s;
            let i_eq = g_eq * cap.prev_voltage;
            stamp_conductance(
                &mut self.scratch_g,
                unknowns,
                cap.node_pos,
                cap.node_neg,
                g_eq,
            );
            stamp_current(&mut self.scratch_i, cap.node_pos, cap.node_neg, i_eq);
        }

        // 4. Stamp thermal-magnetic breakers:
        for brk in &self.breakers {
            let r = if brk.tripped {
                1.0e9
            } else {
                brk.closed_resistance_ohm
            };
            stamp_conductance(
                &mut self.scratch_g,
                unknowns,
                brk.node_a,
                brk.node_b,
                1.0 / r,
            );
        }

        // 5. Stamp moisture-film electrolyte shorts on exposed terminals:
        if let Some(grid) = entropy.as_deref() {
            for term in &self.exposed_terminals {
                let moisture = grid.sample_at(term.world_pos).moisture_fraction;
                if moisture > 0.15 {
                    let g_water = (moisture * 0.45) / term.gap_m.max(0.01);
                    stamp_conductance(
                        &mut self.scratch_g,
                        unknowns,
                        term.node_a,
                        term.node_b,
                        g_water,
                    );
                }
            }
        }

        // 6. Solve `G * v = i` via partial-pivoted Gaussian elimination (`0` heap allocations):
        solve_dense_linear_system(unknowns, &mut self.scratch_g, &mut self.scratch_i);
        self.node_voltages[0] = 0.0;
        for k in 0..unknowns {
            let v = self.scratch_i[k];
            self.node_voltages[k + 1] = if v.is_finite() { v } else { 0.0 };
        }

        // 7. Update capacitor states, deposit Joule heat (`I^2 * R * dt`), emit arc VFX, and check breakers:
        for cap in &mut self.capacitors {
            cap.prev_voltage = self.node_voltages[cap.node_pos] - self.node_voltages[cap.node_neg];
        }

        let mut report = KirchhoffStepReport::default();
        for (idx, r) in self.resistors.iter_mut().enumerate() {
            let dv = self.node_voltages[r.node_a] - self.node_voltages[r.node_b];
            let temp_k = entropy.as_deref().map_or(AMBIENT_KELVIN, |grid| {
                grid.sample_at(r.world_pos).temperature_k
            });
            let ptc = if r.substance.electrical_conductivity_s_m() > 1.0e4 {
                (1.0 + 0.0038 * (temp_k - AMBIENT_KELVIN)).clamp(0.5, 6.0)
            } else {
                1.0
            };
            let eff_r = (r.base_resistance_ohm * ptc).max(1.0e-4);
            let amps = dv / eff_r;
            let watts = dv * amps;
            let joules = watts * dt_s;
            r.last_current_amps = amps;
            r.last_power_watts = watts;

            if joules > 0.01 {
                if let Some(grid) = entropy.as_deref_mut() {
                    grid.deposit_thermal_energy(r.world_pos, joules, &r.substance);
                }
                report.total_joule_heat_deposited_j += joules;
            }

            if r.is_fault_short && watts > 2_500.0 {
                let intensity = (watts / 25_000.0).clamp(0.6, 4.0);
                report.arc_bursts.push(ParticleBurst {
                    origin: r.world_pos,
                    spread_rad: 0.08,
                    direction: Vec3::Y,
                    speed_min: 2.5 * intensity,
                    gravity: Vec3::new(0.0, -9.81, 0.0),
                    speed_max: 8.5 * intensity,
                    drag: 0.4,
                    curl_strength: 0.65,
                    curl_frequency: 0.2,
                    restitution: 0.0,
                    lifetime_sec: 0.32,
                    start_size: 0.025,
                    end_size: 0.005,
                    floor_y: -1.0e9,
                    tint_rgba: [1.8 * intensity, 2.2 * intensity, 3.5 * intensity, 1.0],
                    pool_first: vfx_pool_first,
                    pool_capacity: 256,
                    spawn_count: (24.0 * intensity) as u32,
                    velocity_stretch: 2.2,
                    seed: seed.wrapping_add(idx as u32),
                    blend_mode: 0,
                    flags: 1,
                });
            }
        }

        // Moisture-short Joule heating boils away water film automatically:
        if let Some(grid) = entropy {
            for term in &self.exposed_terminals {
                let moisture = grid.sample_at(term.world_pos).moisture_fraction;
                if moisture > 0.15 {
                    let dv = self.node_voltages[term.node_a] - self.node_voltages[term.node_b];
                    let g_water = (moisture * 0.45) / term.gap_m.max(0.01);
                    let joules = dv * dv * g_water * dt_s;
                    if joules > 0.1 {
                        grid.deposit_thermal_energy(
                            term.world_pos,
                            joules,
                            &PhysicalSubstance::WATER_20C,
                        );
                        report.total_joule_heat_deposited_j += joules;
                    }
                }
            }
        }

        for (b_idx, brk) in self.breakers.iter_mut().enumerate() {
            if brk.tripped {
                brk.last_current_amps = 0.0;
                continue;
            }
            let dv = self.node_voltages[brk.node_a] - self.node_voltages[brk.node_b];
            let amps = (dv / brk.closed_resistance_ohm).abs();
            brk.last_current_amps = amps;

            if amps >= brk.magnetic_trip_amps {
                brk.tripped = true;
                report.breakers_tripped_this_step.push(b_idx);
                continue;
            }
            if amps > brk.rated_amps {
                brk.accumulated_i2t += (amps * amps - brk.rated_amps * brk.rated_amps) * dt_s;
                if brk.accumulated_i2t >= brk.trip_i2t_a2s {
                    brk.tripped = true;
                    report.breakers_tripped_this_step.push(b_idx);
                }
            } else {
                brk.accumulated_i2t = (brk.accumulated_i2t - brk.rated_amps * dt_s).max(0.0);
            }
        }

        report
    }
}

#[inline]
fn stamp_conductance(g_mat: &mut [f32], n: usize, a: usize, b: usize, g: f32) {
    if a > 0 {
        let ia = a - 1;
        g_mat[ia * n + ia] += g;
    }
    if b > 0 {
        let ib = b - 1;
        g_mat[ib * n + ib] += g;
    }
    if a > 0 && b > 0 {
        let ia = a - 1;
        let ib = b - 1;
        g_mat[ia * n + ib] -= g;
        g_mat[ib * n + ia] -= g;
    }
}

#[inline]
fn stamp_current(rhs: &mut [f32], pos: usize, neg: usize, current: f32) {
    if pos > 0 {
        rhs[pos - 1] += current;
    }
    if neg > 0 {
        rhs[neg - 1] -= current;
    }
}

fn solve_dense_linear_system(n: usize, a: &mut [f32], b: &mut [f32]) {
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if max_abs < 1.0e-15 {
            continue;
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
        }
        let inv_piv = 1.0 / a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] * inv_piv;
            if factor == 0.0 {
                continue;
            }
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    for col in (0..n).rev() {
        let diag = a[col * n + col];
        if diag.abs() < 1.0e-15 {
            b[col] = 0.0;
            continue;
        }
        let mut sum = b[col];
        for k in (col + 1)..n {
            sum -= a[col * n + k] * b[k];
        }
        b[col] = sum / diag;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kirchhoff_grid_distinguishes_oak_vs_steel_crowbar_short_heats_sharc_and_trips_breaker() {
        // Nodes: `0` = Ground, `1` = 240V Main Generator Bus, `2` = Protected Sub-Panel Bus
        let mut grid = KirchhoffGridSolver::new(3);
        let mut entropy = EntropySharcGrid::new(0.08);

        grid.add_dc_source(1, 0, 240.0, 0.40);
        grid.add_capacitor_bank(1, 0, 0.15, 234.0);
        // Main corridor lamp on `node 1 -> 0` (`24 Ohm` -> `~10 A`):
        grid.add_resistive_load(
            1,
            0,
            24.0,
            Vec3::new(0.0, 2.5, 0.0),
            PhysicalSubstance::STRUCTURAL_STEEL,
        );
        // Sub-panel `40 A` breaker (`I^2*t = 35,000 A^2*s` -> clears ~2-3 ticks into a dead short):
        let brk = grid.add_breaker(1, 2, 40.0, 35_000.0, 2_500.0);
        grid.add_resistive_load(
            2,
            0,
            48.0,
            Vec3::new(4.0, 1.5, 0.0),
            PhysicalSubstance::STRUCTURAL_STEEL,
        );

        // 1. Nominal operation: both rails sit cleanly around ~234 V!
        let nom = grid.step_grid(1.0 / 60.0, Some(&mut entropy), 0, 1);
        assert!(grid.node_voltage(1) > 230.0 && grid.node_voltage(2) > 230.0);
        assert!(nom.arc_bursts.is_empty() && !grid.breakers()[brk].tripped);

        // 2. Drop a `SEASONED_OAK` wooden plank across `node 2 -> 0`: dielectric insulator -> 0 fault!
        grid.bridge_nodes_with_substance(
            2,
            0,
            0.6,
            0.004,
            0.05,
            Vec3::new(5.0, 0.2, 0.0),
            PhysicalSubstance::SEASONED_OAK,
        );
        let oak_rep = grid.step_grid(1.0 / 60.0, Some(&mut entropy), 0, 2);
        assert!(grid.node_voltage(2) > 230.0);
        assert!(oak_rep.arc_bursts.is_empty() && !grid.breakers()[brk].tripped);

        // 3. Drop a `STRUCTURAL_STEEL` crowbar across `node 2 -> 0` at `short_pos`:
        let short_pos = Vec3::new(6.0, 0.2, 0.0);
        grid.bridge_nodes_with_substance(
            2,
            0,
            0.6,
            4.0e-4,
            0.14,
            short_pos,
            PhysicalSubstance::STRUCTURAL_STEEL,
        );

        let fault_tick1 = grid.step_grid(1.0 / 60.0, Some(&mut entropy), 0, 3);
        // Sub-panel voltage collapses (`brownout`), arc plasma VFX fires, and `EntropySHARC` heats up!
        assert!(
            grid.node_voltage(2) < 160.0 && grid.node_voltage(1) < 180.0,
            "crowbar short must cause brownout sag (V1={}, V2={})",
            grid.node_voltage(1),
            grid.node_voltage(2)
        );
        assert_eq!(fault_tick1.arc_bursts.len(), 1);
        assert!(
            entropy.sample_at(short_pos).temperature_k > AMBIENT_KELVIN + 40.0,
            "Joule I^2*R heating must heat crowbar cell in EntropySHARC ({} K)",
            entropy.sample_at(short_pos).temperature_k
        );

        // Advance until thermal-magnetic `I^2*t` breaker trips open (`<= 5` ticks):
        for step in 0..6 {
            grid.step_grid(1.0 / 60.0, Some(&mut entropy), 0, 10 + step);
            if grid.breakers()[brk].tripped {
                break;
            }
        }
        assert!(
            grid.breakers()[brk].tripped,
            "breaker must trip on sustained crowbar short!"
        );

        // 4. Once tripped, faulted sub-panel `node 2` drops to `~0 V` immediately, while Main Bus
        //    `node 1` recharges its `0.15 F` supercapacitor along `tau = R_int * C = 60 ms` back > 230 V!
        let _ = grid.step_grid(1.0 / 60.0, Some(&mut entropy), 0, 99);
        assert!(grid.node_voltage(2) < 0.1);
        let v1_recharging = grid.node_voltage(1);
        for k in 0..20 {
            let _ = grid.step_grid(1.0 / 60.0, Some(&mut entropy), 0, 100 + k);
        }
        assert!(
            grid.node_voltage(1) > v1_recharging && grid.node_voltage(1) > 230.0,
            "upstream main bus must RC-recharge back >230V after breaker isolates short (V1={})",
            grid.node_voltage(1)
        );
    }
}
