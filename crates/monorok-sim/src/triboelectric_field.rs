//! Triboelectric Surface-Charge Field, Dust Adhesion & Paschen's Law Spark Breakdown (`SPEC.md PHY-019`).
//!
//! Tracks frictional charge transfer (`dQ = k_tribo * |dW_affinity| * F_n * v_rel * dt`), evaluates
//! pre-breakdown optical/acoustic corona Dual-Signifiers, and discharges energetic 3D arcs when
//! voltage across gap `d` exceeds Paschen's gas breakdown law `V_b(p, d)`.

use monorok_math::Vec3;

/// Effective work-function / triboelectric series affinity (`eV`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriboAffinity {
    pub name: &'static str,
    pub work_function_ev: f32,
}

impl TriboAffinity {
    pub const NYLON_SAIL: Self = Self {
        name: "NylonSail",
        work_function_ev: 3.85,
    };
    pub const TEMPERED_GLASS: Self = Self {
        name: "TemperedGlass",
        work_function_ev: 4.10,
    };
    pub const COPPER_COLLECTOR: Self = Self {
        name: "CopperCollector",
        work_function_ev: 4.65,
    };
    pub const STRUCTURAL_STEEL: Self = Self {
        name: "StructuralSteel",
        work_function_ev: 4.50,
    };
    pub const VOLCANIC_ASH: Self = Self {
        name: "VolcanicAsh",
        work_function_ev: 5.25,
    };
    pub const PTFE_INSULATOR: Self = Self {
        name: "PtfeInsulator",
        work_function_ev: 5.75,
    };
}

/// Pre-attentive optical/acoustic corona signifiers warning of imminent Paschen breakdown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoronaSignifier {
    pub node_index: usize,
    pub potential_volts: f32,
    pub breakdown_ratio_01: f32,
    pub corona_glow_01: f32,
    pub crackle_freq_hz: f32,
    pub dust_adhesion_newtons: f32,
}

/// Energetic 3D dielectric arc discharge event (`PHY-019`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaschenArcEvent {
    pub from_node: usize,
    pub to_node: usize,
    pub start_pos: Vec3,
    pub end_pos: Vec3,
    pub breakdown_volts: f32,
    pub discharge_energy_joules: f32,
    pub charge_transferred_c: f32,
}

/// Capacitive conductor or insulated surface node inside [`TriboelectricChargeField`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectrostaticNode {
    pub position: Vec3,
    pub capacitance_farads: f32,
    pub charge_coulombs: f32,
    pub grounded: bool,
    pub affinity: TriboAffinity,
}

impl ElectrostaticNode {
    #[must_use]
    pub fn potential_volts(&self) -> f32 {
        if self.grounded {
            0.0
        } else {
            self.charge_coulombs / self.capacitance_farads.max(1.0e-12)
        }
    }

    #[must_use]
    pub fn stored_energy_joules(&self) -> f32 {
        if self.grounded {
            0.0
        } else {
            0.5 * self.charge_coulombs * self.potential_volts()
        }
    }
}

/// Paschen's Law breakdown voltage (`Volts`) in dry/storm air at `pressure_kpa` across `gap_m`.
///
/// Uses standard dry-air Townsend coefficients (`A = 112.5 (kPa·cm)^-1`, `B = 2737.5 V/(kPa·cm)`,
/// secondary emission `gamma_se = 0.01`).
#[must_use]
pub fn paschen_breakdown_volts(pressure_kpa: f32, gap_m: f32) -> f32 {
    let p_kpa = pressure_kpa.max(0.5);
    let d_cm = (gap_m.max(1.0e-4)) * 100.0;
    let pd = (p_kpa * d_cm).max(0.08); // Right of Paschen minimum
    let a_coeff = 112.5_f32;
    let b_coeff = 2_737.5_f32;
    let ln_term = ((a_coeff * pd).ln() - (1.0_f32 + 100.0_f32).ln().ln()).max(0.35);
    (b_coeff * pd) / ln_term
}

/// Diegetic electrostatic charging, corona warning, and Paschen arc solver (`PHY-019`).
#[derive(Clone, Debug)]
pub struct TriboelectricChargeField {
    pub ambient_pressure_kpa: f32,
    pub ground_bleed_resistance_ohms: f32,
    nodes: Vec<ElectrostaticNode>,
}

impl Default for TriboelectricChargeField {
    fn default() -> Self {
        Self::new(101.325)
    }
}

impl TriboelectricChargeField {
    #[must_use]
    pub fn new(ambient_pressure_kpa: f32) -> Self {
        Self {
            ambient_pressure_kpa: ambient_pressure_kpa.max(1.0),
            ground_bleed_resistance_ohms: 25.0,
            nodes: Vec::new(),
        }
    }

    pub fn add_node(&mut self, node: ElectrostaticNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    #[must_use]
    pub fn nodes(&self) -> &[ElectrostaticNode] {
        &self.nodes
    }

    pub fn set_grounded(&mut self, node_idx: usize, grounded: bool) {
        if let Some(n) = self.nodes.get_mut(node_idx) {
            n.grounded = grounded;
            if grounded {
                n.charge_coulombs = 0.0;
            }
        }
    }

    /// Accumulates frictional triboelectric charge from windblown particles or sliding contact.
    pub fn apply_frictional_flux(
        &mut self,
        node_idx: usize,
        impactor: TriboAffinity,
        normal_force_n: f32,
        relative_speed_mps: f32,
        dt_sec: f32,
    ) {
        let Some(node) = self.nodes.get_mut(node_idx) else {
            return;
        };
        if node.grounded {
            node.charge_coulombs = 0.0;
            return;
        }
        let delta_ev = impactor.work_function_ev - node.affinity.work_function_ev;
        let k_tribo = 1.8e-6_f32;
        let dq = k_tribo
            * delta_ev
            * normal_force_n.max(0.0)
            * relative_speed_mps.abs()
            * dt_sec.max(0.0);
        node.charge_coulombs += dq;
    }

    /// Evaluates corona Dual-Signifiers and fires any Paschen breakdown arcs between node pairs.
    pub fn step_breakdown(&mut self, _dt_sec: f32) -> (Vec<CoronaSignifier>, Vec<PaschenArcEvent>) {
        let mut signifiers = Vec::with_capacity(self.nodes.len());
        let mut arcs = Vec::new();

        let len = self.nodes.len();
        for i in 0..len {
            if self.nodes[i].grounded {
                self.nodes[i].charge_coulombs = 0.0;
                continue;
            }
            let mut closest_ratio = 0.0_f32;
            let mut arc_partner: Option<(usize, f32)> = None;

            for j in 0..len {
                if i == j {
                    continue;
                }
                let gap = (self.nodes[i].position - self.nodes[j].position)
                    .length()
                    .max(0.002);
                let dv = (self.nodes[i].potential_volts() - self.nodes[j].potential_volts()).abs();
                let vb = paschen_breakdown_volts(self.ambient_pressure_kpa, gap);
                let ratio = dv / vb.max(1.0);
                if ratio > closest_ratio {
                    closest_ratio = ratio;
                    if ratio >= 1.0 {
                        arc_partner = Some((j, vb));
                    }
                }
            }

            if let Some((j, vb)) = arc_partner {
                let e_before =
                    self.nodes[i].stored_energy_joules() + self.nodes[j].stored_energy_joules();
                let q_moved = if self.nodes[j].grounded {
                    let q = self.nodes[i].charge_coulombs * 0.92;
                    self.nodes[i].charge_coulombs *= 0.08;
                    q.abs()
                } else {
                    let c_tot = self.nodes[i].capacitance_farads + self.nodes[j].capacitance_farads;
                    let q_tot = self.nodes[i].charge_coulombs + self.nodes[j].charge_coulombs;
                    let v_eq = q_tot / c_tot.max(1.0e-12);
                    let qi_new = v_eq * self.nodes[i].capacitance_farads;
                    let qj_new = v_eq * self.nodes[j].capacitance_farads;
                    let moved = (self.nodes[i].charge_coulombs - qi_new).abs();
                    self.nodes[i].charge_coulombs = qi_new;
                    self.nodes[j].charge_coulombs = qj_new;
                    moved
                };
                let e_after =
                    self.nodes[i].stored_energy_joules() + self.nodes[j].stored_energy_joules();
                arcs.push(PaschenArcEvent {
                    from_node: i,
                    to_node: j,
                    start_pos: self.nodes[i].position,
                    end_pos: self.nodes[j].position,
                    breakdown_volts: vb,
                    discharge_energy_joules: (e_before - e_after).max(0.0),
                    charge_transferred_c: q_moved,
                });
                closest_ratio = 0.08;
            }

            let v_abs = self.nodes[i].potential_volts().abs();
            let corona = ((closest_ratio - 0.55) / 0.45).clamp(0.0, 1.0);
            signifiers.push(CoronaSignifier {
                node_index: i,
                potential_volts: self.nodes[i].potential_volts(),
                breakdown_ratio_01: closest_ratio.clamp(0.0, 1.0),
                corona_glow_01: corona,
                crackle_freq_hz: if corona > 0.01 {
                    120.0 + corona * 2_400.0
                } else {
                    0.0
                },
                dust_adhesion_newtons: (v_abs * 1.2e-4).min(45.0),
            });
        }

        (signifiers, arcs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volcanic_ash_charging_corona_warning_altitude_scaling_and_paschen_arc() {
        // High-altitude airship pressure (45 kPa) lowers breakdown voltage vs sea level (101.3 kPa):
        let vb_sea = paschen_breakdown_volts(101.325, 0.05);
        let vb_alt = paschen_breakdown_volts(45.0, 0.05);
        assert!(vb_alt < vb_sea * 0.65);

        let mut field = TriboelectricChargeField::new(45.0);
        let sail = field.add_node(ElectrostaticNode {
            position: Vec3::new(0.0, 1.5, 0.0),
            capacitance_farads: 2.5e-7,
            charge_coulombs: 0.0,
            grounded: false,
            affinity: TriboAffinity::NYLON_SAIL,
        });
        let _rod = field.add_node(ElectrostaticNode {
            position: Vec3::new(0.04, 1.5, 0.0),
            capacitance_farads: 1.0e-6,
            charge_coulombs: 0.0,
            grounded: true,
            affinity: TriboAffinity::COPPER_COLLECTOR,
        });

        // Charge into corona warning zone (~77% V_b) first:
        field.apply_frictional_flux(sail, TriboAffinity::VOLCANIC_ASH, 120.0, 30.0, 1.25);
        let (sigs, arcs0) = field.step_breakdown(0.016);
        assert_eq!(arcs0.len(), 0);
        assert!(sigs[0].corona_glow_01 > 0.25);
        assert!(sigs[0].crackle_freq_hz > 500.0);

        // Continue storm charging past Paschen threshold -> energetic arc discharge!
        field.apply_frictional_flux(sail, TriboAffinity::VOLCANIC_ASH, 120.0, 30.0, 0.75);
        let (_sigs2, arcs1) = field.step_breakdown(0.016);
        assert_eq!(arcs1.len(), 1);
        assert!(arcs1[0].discharge_energy_joules > 0.1);
        assert!(field.nodes()[sail].potential_volts().abs() < vb_alt * 0.2);

        // Grounding prevents all charge accumulation:
        field.set_grounded(sail, true);
        field.apply_frictional_flux(sail, TriboAffinity::VOLCANIC_ASH, 200.0, 40.0, 5.0);
        assert_eq!(field.nodes()[sail].potential_volts(), 0.0);
    }
}
