//! Progressive Structural Load-Path & Collapse Graph (`StructuralEquilibriumGraph`, `SPEC.md PHY-014`).
//!
//! Eliminates both "floating roofs" (`inv_mass == 0.0` blocks hovering after pillars are destroyed)
//! and frame-0 dynamic building jitter:
//! - Intact architectural members remain `inv_mass == 0.0` (`0` physics solver cost, `0` jitter).
//! - Each member derives dead-load weight, compressive/tensile yield capacity, and **Euler column
//!   buckling capacity `P_crit(T) = pi^2 * E(T) * I / (K * L)^2`** directly from
//!   [`PhysicalSubstance`] coupled live to [`GpuEntropySharcCell`] temperature `E(T)`!
//! - When fire superheats a steel column (`1,300 K` softens `E(T)` below Euler buckling!), or a
//!   CSG breach severs a support pillar, [`StructuralEquilibriumGraph::solve_and_trigger_collapse`]
//!   redistributes dead + live loads onto surviving neighbors, emits Kirchhoff metallic groan
//!   events above `80%` utilization, and promotes overloaded/disconnected upper spans into live
//!   6-DOF dynamic rigid bodies in [`PhysicsWorld`]!

use std::collections::VecDeque;

use monorok_core::{PhysicalSubstance, Vec3};
use monorok_sim::{GpuEntropySharcCell, SubstanceEntropyCoupling, AMBIENT_KELVIN};

use crate::{BodyHandle, PhysicsWorld};

/// Structural element node inside a [`StructuralEquilibriumGraph`] (`PHY-014`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StructuralMember {
    pub body: BodyHandle,
    pub world_center: Vec3,
    pub half_extents: Vec3,
    pub substance: PhysicalSubstance,
    pub cross_section_area_m2: f32,
    /// Second moment of area `I` (`m^4`) governing Euler slenderness buckling.
    pub second_moment_i_m4: f32,
    pub unsupported_length_m: f32,
    /// `true` for bedrock / foundation footings anchored directly to the earth.
    pub anchored_to_foundation: bool,
    pub intact: bool,
    pub entropy_cell: GpuEntropySharcCell,
    pub last_axial_load_n: f32,
    pub last_utilization_ratio: f32,
}

impl StructuralMember {
    /// Constructs a rectangular-section column or beam from `half_extents` and `substance`.
    #[must_use]
    pub fn from_box_body(
        body: BodyHandle,
        world_center: Vec3,
        half_extents: Vec3,
        substance: PhysicalSubstance,
        anchored_to_foundation: bool,
    ) -> Self {
        let w = (half_extents.x * 2.0).max(0.04);
        let d = (half_extents.z * 2.0).max(0.04);
        let h = (half_extents.y * 2.0).max(0.04);
        let area = w * d;
        // Weakest-axis rectangular second moment of area `I_min = b * t^3 / 12`:
        let b_maj = w.max(d);
        let t_min = w.min(d);
        let i_m4 = b_maj * t_min.powi(3) / 12.0;
        Self {
            body,
            world_center,
            half_extents,
            substance,
            cross_section_area_m2: area,
            second_moment_i_m4: i_m4.max(1.0e-7),
            unsupported_length_m: h,
            anchored_to_foundation,
            intact: true,
            entropy_cell: GpuEntropySharcCell::default(),
            last_axial_load_n: 0.0,
            last_utilization_ratio: 0.0,
        }
    }

    #[must_use]
    pub fn mass_kg(&self) -> f32 {
        let vol = 8.0
            * self.half_extents.x.max(0.01)
            * self.half_extents.y.max(0.01)
            * self.half_extents.z.max(0.01);
        (vol * self.substance.density_kg_m3).max(1.0)
    }

    /// Computes instantaneous axial capacity `min(P_yield(T), P_euler_buckling(T))` (`N`),
    /// incorporating homologous `E(T)` softening AND Eurocode 3 (`EN 1993-1-2`) thermal-bowing
    /// fire-imperfection degradation from `self.entropy_cell`!
    #[must_use]
    pub fn critical_axial_capacity_n(&self) -> f32 {
        let coupled = self
            .substance
            .evaluate_coupled_entropy_state(&self.entropy_cell, 0.0);
        let prof = self.substance.thermo_profile();
        let t_hom = ((self.entropy_cell.temperature_k - AMBIENT_KELVIN)
            / (prof.melting_or_pyrolysis_k - AMBIENT_KELVIN).max(40.0))
        .clamp(0.0, 0.985);
        // Eurocode 3 fire imperfection & proportional-limit reduction `chi_fi(T)`:
        let fire_imperfection = (1.0 - 0.55 * t_hom).clamp(0.25, 1.0);

        let e_pa = coupled.effective_youngs_modulus_gpa * 1.0e9;
        // Effective column length factor `K = 1.0` (pinned-pinned conservative frame):
        let kl = self.unsupported_length_m.max(0.10);
        let p_euler_n =
            ((std::f32::consts::PI * std::f32::consts::PI * e_pa * self.second_moment_i_m4)
                / (kl * kl))
                * fire_imperfection;

        // Yield strength softens proportionally with `E(T) / E_0` and proportional limit:
        let soften_ratio = (coupled.effective_youngs_modulus_gpa
            / self.substance.youngs_modulus_gpa.max(0.001))
        .clamp(0.03, 1.0)
            * fire_imperfection;
        let p_yield_n =
            self.substance.yield_strength_mpa * 1.0e6 * soften_ratio * self.cross_section_area_m2;

        p_euler_n.min(p_yield_n).max(1.0)
    }
}

/// Audible pre-collapse structural groan emitted when `utilization_ratio` enters `[0.80, 1.00)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StructuralCreakEvent {
    pub member_index: usize,
    pub world_pos: Vec3,
    pub utilization_ratio: f32,
    pub kirchhoff_groan_freq_hz: f32,
}

/// Summary of a progressive structural equilibrium & collapse evaluation (`PHY-014`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CollapseEvaluationReport {
    /// Members that buckled, yielded, or lost all path to foundation during this cascade.
    pub collapsed_bodies: Vec<BodyHandle>,
    /// Members approaching failure (`utilization in [0.80, 1.00)`) emitting acoustic stress groans.
    pub creak_warnings: Vec<StructuralCreakEvent>,
    pub cascade_iterations: u32,
}

/// Sparse architectural load-path & progressive collapse solver (`PHY-014`).
#[derive(Clone, Debug, Default)]
pub struct StructuralEquilibriumGraph {
    members: Vec<StructuralMember>,
    /// Undirected structural support edges `(member_a, member_b)`.
    edges: Vec<(usize, usize)>,
    extra_live_loads_n: Vec<f32>,
}

impl StructuralEquilibriumGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn members(&self) -> &[StructuralMember] {
        &self.members
    }

    pub fn add_member(&mut self, member: StructuralMember) -> usize {
        let idx = self.members.len();
        self.members.push(member);
        self.extra_live_loads_n.push(0.0);
        idx
    }

    pub fn connect_members(&mut self, a: usize, b: usize) {
        if a < self.members.len() && b < self.members.len() && a != b {
            self.edges.push((a, b));
        }
    }

    /// Automatically links members whose expanded AABBs touch within `contact_tolerance_m`.
    pub fn auto_connect_touching_members(&mut self, contact_tolerance_m: f32) -> usize {
        let tol = Vec3::splat(contact_tolerance_m.max(0.01));
        let mut added = 0usize;
        for i in 0..self.members.len() {
            let min_i = self.members[i].world_center - self.members[i].half_extents - tol;
            let max_i = self.members[i].world_center + self.members[i].half_extents + tol;
            for j in (i + 1)..self.members.len() {
                let min_j = self.members[j].world_center - self.members[j].half_extents;
                let max_j = self.members[j].world_center + self.members[j].half_extents;
                if min_i.x <= max_j.x
                    && max_i.x >= min_j.x
                    && min_i.y <= max_j.y
                    && max_i.y >= min_j.y
                    && min_i.z <= max_j.z
                    && max_i.z >= min_j.z
                {
                    self.edges.push((i, j));
                    added += 1;
                }
            }
        }
        added
    }

    pub fn set_member_entropy(&mut self, member_idx: usize, cell: GpuEntropySharcCell) {
        if let Some(m) = self.members.get_mut(member_idx) {
            m.entropy_cell = cell;
        }
    }

    pub fn set_extra_live_load_n(&mut self, member_idx: usize, load_n: f32) {
        if let Some(slot) = self.extra_live_loads_n.get_mut(member_idx) {
            *slot = load_n.max(0.0);
        }
    }

    /// Severs `member_idx` (e.g. from a `LiveProceduralBlas` CSG carve or direct demolition charge)
    /// and promotes its rigid body to dynamic in `physics`.
    pub fn sever_member(
        &mut self,
        member_idx: usize,
        physics: &mut PhysicsWorld,
    ) -> Option<BodyHandle> {
        let m = self.members.get_mut(member_idx)?;
        if !m.intact {
            return None;
        }
        m.intact = false;
        let bh = m.body;
        let mass = m.mass_kg();
        promote_static_body_to_dynamic(bh, mass, physics);
        Some(bh)
    }

    /// Evaluates foundation connectivity + stiffness-weighted dead/live gravity load paths,
    /// cascading progressive Euler buckling & yield failures until the remaining structure reaches
    /// static equilibrium (`PHY-014`).
    #[allow(clippy::too_many_lines)]
    pub fn solve_and_trigger_collapse(
        &mut self,
        gravity_mps2: f32,
        physics: &mut PhysicsWorld,
    ) -> CollapseEvaluationReport {
        let n = self.members.len();
        if n == 0 {
            return CollapseEvaluationReport::default();
        }
        let g = gravity_mps2.abs().max(0.1);
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &(a, b) in &self.edges {
            adj[a].push(b);
            adj[b].push(a);
        }

        let mut collapsed_bodies = Vec::new();
        let mut cascade_iterations = 0u32;

        loop {
            cascade_iterations += 1;
            // 1. BFS hop-distance from intact foundation anchors (`u32::MAX` = floating/severed!).
            let mut hop_dist = vec![u32::MAX; n];
            let mut queue = VecDeque::new();
            for (idx, m) in self.members.iter().enumerate() {
                if m.intact && m.anchored_to_foundation {
                    hop_dist[idx] = 0;
                    queue.push_back(idx);
                }
            }
            while let Some(u) = queue.pop_front() {
                let next_d = hop_dist[u] + 1;
                for &v in &adj[u] {
                    if self.members[v].intact && hop_dist[v] == u32::MAX {
                        hop_dist[v] = next_d;
                        queue.push_back(v);
                    }
                }
            }

            let mut any_failed_this_wave = false;
            // Immediately detach any intact member with no path to foundation (`floating roof` fix!).
            for idx in 0..n {
                if self.members[idx].intact && hop_dist[idx] == u32::MAX {
                    self.members[idx].intact = false;
                    let bh = self.members[idx].body;
                    let mass = self.members[idx].mass_kg();
                    promote_static_body_to_dynamic(bh, mass, physics);
                    collapsed_bodies.push(bh);
                    any_failed_this_wave = true;
                }
            }

            // 2. Top-down topological gravity load accumulation (highest `hop_dist` / `Y` down to foundation):
            let mut order: Vec<usize> = (0..n)
                .filter(|&i| self.members[i].intact && hop_dist[i] < u32::MAX)
                .collect();
            order.sort_by(|&a, &b| {
                hop_dist[b].cmp(&hop_dist[a]).then_with(|| {
                    self.members[b]
                        .world_center
                        .y
                        .total_cmp(&self.members[a].world_center.y)
                })
            });

            let mut loads_n = vec![0.0f32; n];
            for &idx in &order {
                loads_n[idx] += self.members[idx].mass_kg() * g + self.extra_live_loads_n[idx];
            }

            for &u in &order {
                if self.members[u].anchored_to_foundation {
                    continue;
                }
                // Distribute `loads_n[u]` across intact neighbors strictly closer to foundation
                // (or lower in elevation), weighted by axial stiffness `E(T) * A / L`!
                let mut supports: Vec<(usize, f32)> = Vec::new();
                let mut sum_stiff = 0.0f32;
                for &v in &adj[u] {
                    if !self.members[v].intact {
                        continue;
                    }
                    let closer = hop_dist[v] < hop_dist[u]
                        || (hop_dist[v] == hop_dist[u]
                            && self.members[v].world_center.y + 0.05
                                < self.members[u].world_center.y);
                    if closer {
                        let mv = &self.members[v];
                        let coupled = mv
                            .substance
                            .evaluate_coupled_entropy_state(&mv.entropy_cell, 0.0);
                        let k_axial = (coupled.effective_youngs_modulus_gpa
                            * mv.cross_section_area_m2)
                            / mv.unsupported_length_m.max(0.1);
                        let w = k_axial.max(1.0e-4);
                        supports.push((v, w));
                        sum_stiff += w;
                    }
                }
                if sum_stiff > 0.0 {
                    let carried = loads_n[u];
                    for (v, w) in supports {
                        loads_n[v] += carried * (w / sum_stiff);
                    }
                }
            }

            // 3. Check Euler buckling & yield capacities across all intact members:
            for idx in 0..n {
                if !self.members[idx].intact {
                    continue;
                }
                let cap_n = self.members[idx].critical_axial_capacity_n();
                let ratio = loads_n[idx] / cap_n;
                self.members[idx].last_axial_load_n = loads_n[idx];
                self.members[idx].last_utilization_ratio = ratio;

                if ratio > 1.0 {
                    self.members[idx].intact = false;
                    let bh = self.members[idx].body;
                    let mass = self.members[idx].mass_kg();
                    promote_static_body_to_dynamic(bh, mass, physics);
                    collapsed_bodies.push(bh);
                    any_failed_this_wave = true;
                }
            }

            if !any_failed_this_wave {
                break;
            }
        }

        // Collect audible pre-collapse Kirchhoff groan warnings on surviving stressed members:
        let mut creak_warnings = Vec::new();
        for (idx, m) in self.members.iter().enumerate() {
            if m.intact && m.last_utilization_ratio >= 0.80 {
                let mech = m.substance.derive_mechanical_props();
                let groan_hz = (mech.longitudinal_wave_speed_mps
                    / (2.0 * m.unsupported_length_m.max(0.2)))
                    * 0.15;
                creak_warnings.push(StructuralCreakEvent {
                    member_index: idx,
                    world_pos: m.world_center,
                    utilization_ratio: m.last_utilization_ratio,
                    kirchhoff_groan_freq_hz: groan_hz.clamp(45.0, 1_200.0),
                });
            }
        }

        CollapseEvaluationReport {
            collapsed_bodies,
            creak_warnings,
            cascade_iterations,
        }
    }
}

fn promote_static_body_to_dynamic(handle: BodyHandle, mass_kg: f32, physics: &mut PhysicsWorld) {
    let he = physics
        .body(handle)
        .map_or(Vec3::splat(0.5), |b| b.half_extents);
    let inv_m = 1.0 / mass_kg.max(1.0);
    let inv_i =
        crate::compute_local_inv_inertia(crate::ColliderShape::Box { half_extents: he }, inv_m);
    if let Some(b) = physics.body_mut(handle) {
        b.inv_mass = inv_m;
        b.inv_inertia_local = inv_i;
        b.sleeping = false;
        b.sleep_frames = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RigidBodyDesc;

    #[test]
    fn superheating_one_steel_pillar_triggers_progressive_domino_buckling_and_roof_collapse() {
        let mut physics = PhysicsWorld::new();
        let mut graph = StructuralEquilibriumGraph::new();

        // Two slender ground-floor steel columns (`x = -2` and `x = +2`, `0.10m x 3.0m x 0.10m`,
        // `P_crit(293 K) = 1.83 MN` each) supporting a `246,758 kg` (`2.42 MN`) reinforced-concrete
        // bunker roof slab!
        // - Intact at `293 K`: each column carries `1.21 MN < 1.83 MN` (`66%` utilization) -> stable!
        // - Superheat Left Column to `1,450 K` (`EntropySHARC` fire): `P_crit(1450 K)` drops to
        //   `0.34 MN` -> Left Column Euler-buckles in wave 1 -> full `2.42 MN` roof load shifts
        //   onto Right Column (`> 1.83 MN`!) -> Right Column buckles in wave 2 -> Roof loses
        //   foundation path & collapses in wave 3!
        let col_he = Vec3::new(0.05, 1.5, 0.05);
        let left_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(-2.0, 1.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: col_he,
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.6,
        });
        let right_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(2.0, 1.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: col_he,
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.6,
        });
        let roof_he = Vec3::new(3.6, 0.85, 4.2);
        let roof_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 3.85, 0.0),
            velocity: Vec3::ZERO,
            half_extents: roof_he,
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.7,
        });

        let c_left = graph.add_member(StructuralMember::from_box_body(
            left_body,
            Vec3::new(-2.0, 1.5, 0.0),
            col_he,
            PhysicalSubstance::STRUCTURAL_STEEL,
            true,
        ));
        let c_right = graph.add_member(StructuralMember::from_box_body(
            right_body,
            Vec3::new(2.0, 1.5, 0.0),
            col_he,
            PhysicalSubstance::STRUCTURAL_STEEL,
            true,
        ));
        let roof = graph.add_member(StructuralMember::from_box_body(
            roof_body,
            Vec3::new(0.0, 3.85, 0.0),
            roof_he,
            PhysicalSubstance::REINFORCED_CONCRETE,
            false,
        ));
        assert_eq!(graph.auto_connect_touching_members(0.08), 2);
        let _ = roof;

        // 1. Room-temperature equilibrium (`293.15 K`): each column is at ~65% capacity -> 0 collapses!
        let intact_rep = graph.solve_and_trigger_collapse(9.81, &mut physics);
        assert_eq!(intact_rep.collapsed_bodies.len(), 0);
        assert_eq!(physics.dynamic_body_count(), 0);

        // 2. Superheat ONLY the Left Steel Column (`c_left`) to `1,450 K` (`EntropySHARC` furnace/thermite)!
        graph.set_member_entropy(
            c_left,
            GpuEntropySharcCell {
                temperature_k: 1_450.0,
                ..GpuEntropySharcCell::default()
            },
        );
        let _ = c_right;
        let collapse_rep = graph.solve_and_trigger_collapse(9.81, &mut physics);

        // Domino cascade: Left buckles -> Right overloads & buckles -> Roof detaches & falls!
        assert_eq!(
            collapse_rep.collapsed_bodies.len(),
            3,
            "all 3 structural bodies must progressively collapse when 1 column softens!"
        );
        assert!(collapse_rep.cascade_iterations >= 2);
        assert_eq!(physics.dynamic_body_count(), 3);
    }
}
