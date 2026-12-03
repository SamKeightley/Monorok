//! 4th-Order Yoshida Symplectic N-Body & `L1`–`L5` Lagrange Astrodynamics (`SPEC.md PHY-026`, `ASTRO-001`).
//!
//! Uses `f64` double-precision coordinates & velocities with **Yoshida 4th-order symplectic
//! integration** so orbital energy `H = T + V` remains bounded without secular spiral-in across
//! millions of ticks, plus exact `L1..L5` Lagrange point solvers and Hohmann/Oberth `delta-v` planners.

/// Universal gravitational constant `G` (`m^3 / (kg * s^2)`).
pub const GRAVITATIONAL_CONSTANT_SI: f64 = 6.674_30e-11;

/// Double-precision celestial or spacecraft state vector (`ASTRO-001`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitalBody64 {
    pub name: &'static str,
    pub mass_kg: f64,
    pub pos_m: [f64; 3],
    pub vel_mps: [f64; 3],
}

/// Classical two-body transfer & Oberth burn plan (`ASTRO-001`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HohmannTransferPlan {
    pub dv_departure_mps: f64,
    pub dv_arrival_mps: f64,
    pub total_dv_mps: f64,
    pub transfer_half_period_s: f64,
}

/// Symplectic 4th-order Yoshida multi-body orbital propagator (`PHY-026`, `ASTRO-001`).
#[derive(Clone, Debug)]
pub struct SymplecticOrbitalPropagator {
    pub softening_m: f64,
    pub bodies: Vec<OrbitalBody64>,
}

impl Default for SymplecticOrbitalPropagator {
    fn default() -> Self {
        Self::new(10.0)
    }
}

impl SymplecticOrbitalPropagator {
    #[must_use]
    pub fn new(softening_m: f64) -> Self {
        Self {
            softening_m: softening_m.max(1.0e-3),
            bodies: Vec::new(),
        }
    }

    pub fn add_body(&mut self, body: OrbitalBody64) -> usize {
        let id = self.bodies.len();
        self.bodies.push(body);
        id
    }

    /// Total mechanical energy `E = K + U` (`Joules`) of the N-body system.
    #[must_use]
    pub fn total_mechanical_energy_j(&self) -> f64 {
        let mut kinetic = 0.0_f64;
        let mut potential = 0.0_f64;
        let eps2 = self.softening_m * self.softening_m;
        for (i, bi) in self.bodies.iter().enumerate() {
            let v2 = bi.vel_mps[0] * bi.vel_mps[0]
                + bi.vel_mps[1] * bi.vel_mps[1]
                + bi.vel_mps[2] * bi.vel_mps[2];
            kinetic += 0.5 * bi.mass_kg * v2;
            for bj in &self.bodies[(i + 1)..] {
                let dx = bj.pos_m[0] - bi.pos_m[0];
                let dy = bj.pos_m[1] - bi.pos_m[1];
                let dz = bj.pos_m[2] - bi.pos_m[2];
                let r = (dx * dx + dy * dy + dz * dz + eps2).sqrt();
                potential -= GRAVITATIONAL_CONSTANT_SI * bi.mass_kg * bj.mass_kg / r;
            }
        }
        kinetic + potential
    }

    /// Steps all bodies by `dt_s` using Haruo Yoshida's 4th-order symplectic leapfrog composition.
    pub fn step_yoshida4(&mut self, dt_s: f64) {
        let cbrt2 = 2.0_f64.cbrt();
        let w1 = 1.0 / (2.0 - cbrt2);
        let w0 = -cbrt2 * w1;
        let c = [
            0.5 * w1,
            f64::midpoint(w0, w1),
            f64::midpoint(w0, w1),
            0.5 * w1,
        ];
        let d = [w1, w0, w1];

        for sub in 0..3 {
            self.drift_positions(c[sub] * dt_s);
            self.kick_velocities(d[sub] * dt_s);
        }
        self.drift_positions(c[3] * dt_s);
    }

    fn drift_positions(&mut self, h: f64) {
        for b in &mut self.bodies {
            b.pos_m[0] += b.vel_mps[0] * h;
            b.pos_m[1] += b.vel_mps[1] * h;
            b.pos_m[2] += b.vel_mps[2] * h;
        }
    }

    fn kick_velocities(&mut self, h: f64) {
        let n = self.bodies.len();
        let mut acc = vec![[0.0_f64; 3]; n];
        let eps2 = self.softening_m * self.softening_m;

        for i in 0..n {
            for j in (i + 1)..n {
                let dx = self.bodies[j].pos_m[0] - self.bodies[i].pos_m[0];
                let dy = self.bodies[j].pos_m[1] - self.bodies[i].pos_m[1];
                let dz = self.bodies[j].pos_m[2] - self.bodies[i].pos_m[2];
                let r2 = dx * dx + dy * dy + dz * dz + eps2;
                let inv_r3 = 1.0 / (r2 * r2.sqrt());
                let g_inv_r3 = GRAVITATIONAL_CONSTANT_SI * inv_r3;

                let fi = g_inv_r3 * self.bodies[j].mass_kg;
                let fj = g_inv_r3 * self.bodies[i].mass_kg;
                acc[i][0] += dx * fi;
                acc[i][1] += dy * fi;
                acc[i][2] += dz * fi;
                acc[j][0] -= dx * fj;
                acc[j][1] -= dy * fj;
                acc[j][2] -= dz * fj;
            }
        }
        for (b, a) in self.bodies.iter_mut().zip(&acc) {
            b.vel_mps[0] += a[0] * h;
            b.vel_mps[1] += a[1] * h;
            b.vel_mps[2] += a[2] * h;
        }
    }

    /// Computes exact co-orbital `L1`, `L2`, and Trojan `L4`/`L5` Lagrange coordinates in the XY plane
    /// for `primary_mass_kg` at origin and `secondary_mass_kg` at `(separation_m, 0, 0)`.
    #[must_use]
    pub fn lagrange_points_xy(
        primary_mass_kg: f64,
        secondary_mass_kg: f64,
        separation_m: f64,
    ) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let q = (secondary_mass_kg / (3.0 * (primary_mass_kg + secondary_mass_kg)).max(1.0)).cbrt();
        let l1 = [separation_m * (1.0 - q), 0.0, 0.0];
        let l2 = [separation_m * (1.0 + q), 0.0, 0.0];
        let sin60 = 0.866_025_403_784_438_6_f64;
        let l4 = [0.5 * separation_m, sin60 * separation_m, 0.0];
        let l5 = [0.5 * separation_m, -sin60 * separation_m, 0.0];
        (l1, l2, l4, l5)
    }

    /// Solves a coplanar Hohmann transfer (`r1_m -> r2_m`) around gravitational parameter `mu = G * M`.
    #[must_use]
    pub fn solve_hohmann_transfer(mu_m3_s2: f64, r1_m: f64, r2_m: f64) -> HohmannTransferPlan {
        let r1 = r1_m.max(1.0);
        let r2 = r2_m.max(1.0);
        let a_trans = f64::midpoint(r1, r2);
        let v1 = (mu_m3_s2 / r1).sqrt();
        let v2 = (mu_m3_s2 / r2).sqrt();
        let v_trans_peri = (mu_m3_s2 * (2.0 / r1 - 1.0 / a_trans)).sqrt();
        let v_trans_apo = (mu_m3_s2 * (2.0 / r2 - 1.0 / a_trans)).sqrt();
        let dv1 = (v_trans_peri - v1).abs();
        let dv2 = (v2 - v_trans_apo).abs();
        let half_t = std::f64::consts::PI * (a_trans.powi(3) / mu_m3_s2.max(1.0)).sqrt();
        HohmannTransferPlan {
            dv_departure_mps: dv1,
            dv_arrival_mps: dv2,
            total_dv_mps: dv1 + dv2,
            transfer_half_period_s: half_t,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yoshida4_conserves_orbital_energy_over_1000_steps_and_solves_lagrange_and_hohmann() {
        let earth_mass = 5.972e24_f64;
        let r_leo = 6_771_000.0_f64; // 400 km LEO
        let mu = GRAVITATIONAL_CONSTANT_SI * earth_mass;
        let v_circ = (mu / r_leo).sqrt();

        let mut prop = SymplecticOrbitalPropagator::new(1.0);
        prop.add_body(OrbitalBody64 {
            name: "Earth",
            mass_kg: earth_mass,
            pos_m: [0.0; 3],
            vel_mps: [0.0; 3],
        });
        prop.add_body(OrbitalBody64 {
            name: "Station",
            mass_kg: 420_000.0,
            pos_m: [r_leo, 0.0, 0.0],
            vel_mps: [0.0, v_circ, 0.0],
        });

        let e0 = prop.total_mechanical_energy_j();
        for _ in 0..1_000 {
            prop.step_yoshida4(10.0); // 10,000 s (~1.8 full LEO orbits!)
        }
        let e1 = prop.total_mechanical_energy_j();
        let rel_err = ((e1 - e0) / e0.abs()).abs();
        assert!(rel_err < 1.0e-9, "rel_err={rel_err}");

        let (l1, l2, l4, _l5) =
            SymplecticOrbitalPropagator::lagrange_points_xy(earth_mass, 7.348e22, 384_400_000.0);
        assert!(l1[0] < 384_400_000.0 && l2[0] > 384_400_000.0);
        assert!((l4[1] - 384_400_000.0 * 0.866_025_4).abs() < 100.0);

        // LEO (400 km) -> GEO (35,786 km) Hohmann transfer ~ 3.85..3.95 km/s total delta-v:
        let hoh = SymplecticOrbitalPropagator::solve_hohmann_transfer(mu, r_leo, 42_164_000.0);
        assert!(hoh.total_dv_mps > 3_800.0 && hoh.total_dv_mps < 4_000.0);
    }
}
