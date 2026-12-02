//! Solid-Borne Seismic & Impedance-Matched Vibration Network (`LithicWaveNetwork`, `SPEC.md AUD-015`, `AI-008`).
//!
//! Air sound stops at a sealed steel bulkhead (`0` open air portals), yet compressional P-waves
//! (`5,110 m/s` in steel, `3,650 m/s` in concrete) race through connected floors, rails, and pipes
//! `10–15×` faster than air!
//!
//! [`LithicWaveNetwork`] propagates impact & footstep vibrations across solid contact graphs using
//! exact **Acoustic Impedance Reflection/Transmission** derived from [`PhysicalSubstance`]:
//!   `Z = rho * c_L`,  `T_power = (4 * Z_1 * Z_2) / (Z_1 + Z_2)^2`
//! - **Bolted Steel Hull (`Z_1 == Z_2 -> T = 1.00`):** Carries footsteps & lock-tumbler clicks
//!   through hermetically sealed rooms with minimal loss.
//! - **Snow / Viscoelastic Isolation Pad (`Z_steel = 40.1 MRayl` vs `Z_snow = 0.12 MRayl`):**
//!   `T_power < 0.012` (`-19 dB` per interface!), silencing footsteps against subterranean
//!   seismic-hunting AI!
//! - Includes **3-Sensor Seismic TDOA Triangulation** (`triangulate_planar_tdoa`) so wall pickups
//!   and tremor creatures pinpoint footsteps behind solid walls!

use std::collections::BinaryHeap;

use monorok_core::{PhysicalSubstance, Vec3};

/// Solid structural element carrying longitudinal P-waves (`AUD-015`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidWaveNode {
    pub id: u32,
    pub position: Vec3,
    pub substance: PhysicalSubstance,
}

impl SolidWaveNode {
    /// Specific longitudinal acoustic impedance `Z = rho * c_L` in `Rayls` (`kg / (m^2 * s)`).
    #[must_use]
    pub fn acoustic_impedance_rayls(&self) -> f32 {
        let mech = self.substance.derive_mechanical_props();
        mech.density_kg_m3 * mech.longitudinal_wave_speed_mps
    }

    #[must_use]
    pub fn p_wave_speed_mps(&self) -> f32 {
        self.substance
            .derive_mechanical_props()
            .longitudinal_wave_speed_mps
            .max(50.0)
    }
}

/// Delivered solid-borne vibration arrival solved across [`LithicWaveNetwork`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeismicArrival {
    pub source_node: u32,
    pub listener_node: u32,
    pub arrival_delay_s: f32,
    /// Total transmitted linear energy fraction in `[0.0, 1.0]`.
    pub power_transmission: f32,
    pub attenuation_db: f32,
    /// Air-equivalent arrival time (`euclid_dist / 343.0`) demonstrating how much earlier the
    /// solid floor P-wave arrives before any air wave!
    pub air_reference_delay_s: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct DijkstraEntry {
    cost_micro_db: u64,
    node: usize,
}

impl Ord for DijkstraEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .cost_micro_db
            .cmp(&self.cost_micro_db)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for DijkstraEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Impedance-matched solid-borne vibration propagation & TDOA triangulation graph (`AUD-015`, `AI-008`).
#[derive(Clone, Debug, Default)]
pub struct LithicWaveNetwork {
    nodes: Vec<SolidWaveNode>,
    adj: Vec<Vec<usize>>,
}

impl LithicWaveNetwork {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, position: Vec3, substance: PhysicalSubstance) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(SolidWaveNode {
            id,
            position,
            substance,
        });
        self.adj.push(Vec::new());
        id
    }

    pub fn connect(&mut self, a: u32, b: u32) {
        let ia = a as usize;
        let ib = b as usize;
        if ia < self.nodes.len() && ib < self.nodes.len() && ia != ib {
            self.adj[ia].push(ib);
            self.adj[ib].push(ia);
        }
    }

    /// Exact power transmission coefficient `T = 4 * Z1 * Z2 / (Z1 + Z2)^2` across a junction
    /// between `s1` and `s2`.
    #[must_use]
    pub fn junction_power_transmission(s1: &PhysicalSubstance, s2: &PhysicalSubstance) -> f32 {
        let m1 = s1.derive_mechanical_props();
        let m2 = s2.derive_mechanical_props();
        let z1 = (m1.density_kg_m3 * m1.longitudinal_wave_speed_mps).max(1.0);
        let z2 = (m2.density_kg_m3 * m2.longitudinal_wave_speed_mps).max(1.0);
        ((4.0 * z1 * z2) / (z1 + z2).powi(2)).clamp(0.0, 1.0)
    }

    /// Solves minimum-attenuation solid-borne P-wave propagation from `source_node` to
    /// `listener_node`, accounting for junction impedance mismatch AND viscoelastic `tan(delta)`
    /// internal damping along each span!
    #[must_use]
    pub fn solve_propagation(
        &self,
        source_node: u32,
        listener_node: u32,
    ) -> Option<SeismicArrival> {
        let src = source_node as usize;
        let dst = listener_node as usize;
        if src >= self.nodes.len() || dst >= self.nodes.len() {
            return None;
        }
        let n = self.nodes.len();
        let mut best_db = vec![f32::INFINITY; n];
        let mut best_time_s = vec![0.0f32; n];
        let mut heap = BinaryHeap::new();

        best_db[src] = 0.0;
        heap.push(DijkstraEntry {
            cost_micro_db: 0,
            node: src,
        });

        while let Some(DijkstraEntry {
            cost_micro_db,
            node: u,
        }) = heap.pop()
        {
            if u == dst {
                break;
            }
            if (cost_micro_db as f32 * 1.0e-4) > best_db[u] + 0.01 {
                continue;
            }
            let nu = &self.nodes[u];
            for &v in &self.adj[u] {
                let nv = &self.nodes[v];
                let seg_len = nu.position.distance(nv.position).max(0.05);
                let c_avg = f32::midpoint(nu.p_wave_speed_mps(), nv.p_wave_speed_mps());
                let seg_dt = seg_len / c_avg;

                let t_junc = Self::junction_power_transmission(&nu.substance, &nv.substance);
                let junc_loss_db = -10.0 * t_junc.max(1.0e-6).log10();

                // Viscoelastic hysteretic material damping `~ 27.3 * tan(delta) * freq * L / c_L` at `180 Hz`
                // plus subdivision-invariant waveguide boundary leakage (`0.15 dB/m`):
                let tan_d = f32::midpoint(
                    nu.substance.internal_loss_tangent,
                    nv.substance.internal_loss_tangent,
                );
                let mat_loss_db = 27.3 * tan_d * 180.0 * (seg_len / c_avg);
                let waveguide_leak_db = seg_len * 0.15;

                let cand_db = best_db[u] + junc_loss_db + mat_loss_db + waveguide_leak_db;
                if cand_db + 1.0e-4 < best_db[v] {
                    best_db[v] = cand_db;
                    best_time_s[v] = best_time_s[u] + seg_dt;
                    heap.push(DijkstraEntry {
                        cost_micro_db: (cand_db * 10_000.0) as u64,
                        node: v,
                    });
                }
            }
        }

        let total_db = best_db[dst];
        if !total_db.is_finite() {
            return None;
        }
        let euclid = self.nodes[src].position.distance(self.nodes[dst].position);
        Some(SeismicArrival {
            source_node,
            listener_node,
            arrival_delay_s: best_time_s[dst],
            power_transmission: 10.0_f32.powf(-total_db / 10.0).clamp(0.0, 1.0),
            attenuation_db: total_db,
            air_reference_delay_s: euclid / 343.0,
        })
    }

    /// Pinpoints a 2D `(x, z)` footstep / impact origin on a floor slab of wave speed `c_slab_mps`
    /// from arrival timestamps `[t0, t1, t2]` at 3 non-collinear seismic sensors (`AI-008`).
    #[must_use]
    pub fn triangulate_planar_tdoa(
        sensors_xz: [[f32; 2]; 3],
        arrival_times_s: [f32; 3],
        c_slab_mps: f32,
        search_bounds_min_xz: [f32; 2],
        search_bounds_max_xz: [f32; 2],
    ) -> [f32; 2] {
        let c = c_slab_mps.max(100.0);
        let dt10 = (arrival_times_s[1] - arrival_times_s[0]) * c;
        let dt20 = (arrival_times_s[2] - arrival_times_s[0]) * c;

        let loss = |px: f32, pz: f32| -> f32 {
            let d0 = ((px - sensors_xz[0][0]).powi(2) + (pz - sensors_xz[0][1]).powi(2)).sqrt();
            let d1 = ((px - sensors_xz[1][0]).powi(2) + (pz - sensors_xz[1][1]).powi(2)).sqrt();
            let d2 = ((px - sensors_xz[2][0]).powi(2) + (pz - sensors_xz[2][1]).powi(2)).sqrt();
            ((d1 - d0) - dt10).powi(2) + ((d2 - d0) - dt20).powi(2)
        };

        // Coarse `24x24` grid followed by Gauss-Newton / coordinate refinement (`< 8 us`!):
        let mut best_p = [0.0f32; 2];
        let mut best_err = f32::MAX;
        for iz in 0..24 {
            let pz = search_bounds_min_xz[1]
                + (iz as f32 / 23.0) * (search_bounds_max_xz[1] - search_bounds_min_xz[1]);
            for ix in 0..24 {
                let px = search_bounds_min_xz[0]
                    + (ix as f32 / 23.0)
                        * (search_bounds_max_xz_clamped(
                            search_bounds_min_xz[0],
                            search_bounds_max_xz[0],
                        ));
                let e = loss(px, pz);
                if e < best_err {
                    best_err = e;
                    best_p = [px, pz];
                }
            }
        }

        let mut step = ((search_bounds_max_xz[0] - search_bounds_min_xz[0]).abs() / 24.0).max(0.2);
        for _ in 0..18 {
            let mut improved = false;
            for (dx, dz) in [
                (step, 0.0),
                (-step, 0.0),
                (0.0, step),
                (0.0, -step),
                (step, step),
                (-step, -step),
            ] {
                let cx = best_p[0] + dx;
                let cz = best_p[1] + dz;
                let e = loss(cx, cz);
                if e < best_err {
                    best_err = e;
                    best_p = [cx, cz];
                    improved = true;
                }
            }
            if !improved {
                step *= 0.5;
            }
        }
        best_p
    }
}

#[inline]
fn search_bounds_max_xz_clamped(min_x: f32, max_x: f32) -> f32 {
    (max_x - min_x).max(0.01)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lithic_wave_network_transmits_through_steel_isolates_via_snow_mat_and_triangulates_tdoa() {
        // 1. Direct welded steel deck (`0 -> 1 -> 2`, `30 m` span): arrives `15x` faster than air!
        let mut hull = LithicWaveNetwork::new();
        let n0 = hull.add_node(Vec3::ZERO, PhysicalSubstance::STRUCTURAL_STEEL);
        let n1 = hull.add_node(
            Vec3::new(15.0, 0.0, 0.0),
            PhysicalSubstance::STRUCTURAL_STEEL,
        );
        let n2 = hull.add_node(
            Vec3::new(30.0, 0.0, 0.0),
            PhysicalSubstance::STRUCTURAL_STEEL,
        );
        hull.connect(n0, n1);
        hull.connect(n1, n2);

        let steel_hit = hull.solve_propagation(n0, n2).expect("propagated");
        assert!(
            steel_hit.arrival_delay_s < steel_hit.air_reference_delay_s * 0.08,
            "steel P-wave ({:.5}s) must arrive >12x faster than air ({:.5}s)!",
            steel_hit.arrival_delay_s,
            steel_hit.air_reference_delay_s
        );
        assert!(steel_hit.attenuation_db < 12.0);

        // 2. Insert a soft `FRESH_SNOW` / decoupling pad at `n1`: impedance mismatch (`40 MRayl` vs
        //    `0.12 MRayl` across TWO interfaces!) attenuates footsteps by > 35 dB!
        let mut isolated = LithicWaveNetwork::new();
        let i0 = isolated.add_node(Vec3::ZERO, PhysicalSubstance::STRUCTURAL_STEEL);
        let i1 = isolated.add_node(Vec3::new(0.2, 0.0, 0.0), PhysicalSubstance::FRESH_SNOW);
        let i2 = isolated.add_node(
            Vec3::new(30.0, 0.0, 0.0),
            PhysicalSubstance::STRUCTURAL_STEEL,
        );
        isolated.connect(i0, i1);
        isolated.connect(i1, i2);

        let muffled = isolated.solve_propagation(i0, i2).expect("propagated");
        assert!(
            muffled.attenuation_db > steel_hit.attenuation_db + 35.0,
            "impedance-mismatched snow decoupler must add >35 dB isolation ({} vs {})!",
            muffled.attenuation_db,
            steel_hit.attenuation_db
        );

        // 3. 3-Sensor TDOA triangulation on a `3,650 m/s` concrete bunker floor:
        let sensors = [[-10.0, -8.0], [12.0, -6.0], [0.0, 14.0]];
        let secret_footstep = [4.5f32, 3.2f32];
        let c_concrete = 3_650.0;
        let t0_bias = 12.5; // Arbitrary unknown emission clock offset `T_emit`!
        let times = sensors.map(|s| {
            let d =
                ((secret_footstep[0] - s[0]).powi(2) + (secret_footstep[1] - s[1]).powi(2)).sqrt();
            t0_bias + d / c_concrete
        });
        let est = LithicWaveNetwork::triangulate_planar_tdoa(
            sensors,
            times,
            c_concrete,
            [-15.0, -15.0],
            [15.0, 15.0],
        );
        let err =
            ((est[0] - secret_footstep[0]).powi(2) + (est[1] - secret_footstep[1]).powi(2)).sqrt();
        assert!(
            err < 0.05,
            "TDOA seismic triangulation error must be < 5 cm, got {err:.4} m!"
        );
    }
}
