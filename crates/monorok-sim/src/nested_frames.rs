//! Nested Inertial / Rotating Reference-Frame Bridge (`SPEC.md PHY-027`, `ASTRO-002`).
//!
//! Enables crew and loose cargo to walk/slide in zero-jitter local `f32` cabin coordinates inside a
//! vessel moving at `9,000+ m/s` (`f64` barycentric coordinates), injecting exact **Coriolis
//! (`-2 * omega x v`)**, **centrifugal spin-gravity (`-omega x (omega x r)`)**, **Euler angular
//! acceleration (`-alpha x r`)**, and **ship-burn deck lurch (`-a_ship`)** pseudoforces!

use monorok_math::{Vec3, WorldPos64};

/// Pseudoforce breakdown experienced by an interior crewmember or crate (`ASTRO-002`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorPseudoforceReport {
    pub coriolis_accel_m_s2: Vec3,
    pub centrifugal_accel_m_s2: Vec3,
    pub ship_burn_lurch_m_s2: Vec3,
    pub total_apparent_gravity_m_s2: Vec3,
    pub effective_g_load: f32,
}

/// Hierarchical `f64` orbital vessel + `f32` rotating/accelerating interior cabin frame (`ASTRO-002`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NestedInertialFrameBridge {
    /// Barycentric vessel origin in metres (`f64` zero-jitter solar-system position).
    pub vessel_barycentric_pos_m: [f64; 3],
    pub vessel_barycentric_vel_mps: [f64; 3],
    /// Non-gravitational thruster linear acceleration of the ship in local ship axes (`m/s^2`).
    pub ship_thrust_accel_local_m_s2: Vec3,
    /// Habitat / ship angular velocity `omega` in local axes (`rad/s`, e.g. `(0, 0, 0.314)` = `3 RPM` spin ring).
    pub angular_velocity_rad_s: Vec3,
    /// Angular acceleration `d(omega)/dt` (`rad/s^2`).
    pub angular_accel_rad_s2: Vec3,
}

impl Default for NestedInertialFrameBridge {
    fn default() -> Self {
        Self {
            vessel_barycentric_pos_m: [1.496e11, 0.0, 0.0], // 1 AU
            vessel_barycentric_vel_mps: [0.0, 29_780.0, 0.0],
            ship_thrust_accel_local_m_s2: Vec3::ZERO,
            angular_velocity_rad_s: Vec3::ZERO,
            angular_accel_rad_s2: Vec3::ZERO,
        }
    }
}

impl NestedInertialFrameBridge {
    /// Converts a local cabin offset into a sector world position.
    ///
    /// A bare `f64` at 1 AU has an ulp of about 0.03 mm, so subtracting two
    /// absolute coordinates cannot recover a 2 mm step to micrometre accuracy.
    /// [`WorldPos64`] keeps that step in the sub-sector `f32` channel.
    #[must_use]
    pub fn local_to_world(&self, local_offset_m: Vec3) -> WorldPos64 {
        let mut origin = WorldPos64::from_f64(
            self.vessel_barycentric_pos_m[0],
            self.vessel_barycentric_pos_m[1],
            self.vessel_barycentric_pos_m[2],
        );
        origin.translate(local_offset_m);
        origin
    }

    /// Absolute barycentric metres. Prefer [`Self::local_to_world`] when the
    /// caller needs millimetre cabin steps to survive.
    #[must_use]
    pub fn local_to_barycentric_m(&self, local_offset_m: Vec3) -> [f64; 3] {
        let world = self.local_to_world(local_offset_m);
        [world.x_f64(), world.y_f64(), world.z_f64()]
    }

    /// Evaluates exact non-inertial pseudoforces (`Coriolis`, `centrifugal`, `Euler`, `thrust lurch`)
    /// at `local_pos_m` moving with cabin-relative velocity `local_vel_mps`.
    #[must_use]
    pub fn evaluate_interior_pseudoforces(
        &self,
        local_pos_m: Vec3,
        local_vel_mps: Vec3,
    ) -> InteriorPseudoforceReport {
        let w = self.angular_velocity_rad_s;
        let coriolis = w.cross(local_vel_mps) * -2.0;
        let centrifugal = -w.cross(w.cross(local_pos_m));
        let euler = -self.angular_accel_rad_s2.cross(local_pos_m);
        let burn_lurch = -self.ship_thrust_accel_local_m_s2;
        let total = coriolis + centrifugal + euler + burn_lurch;

        InteriorPseudoforceReport {
            coriolis_accel_m_s2: coriolis,
            centrifugal_accel_m_s2: centrifugal,
            ship_burn_lurch_m_s2: burn_lurch,
            total_apparent_gravity_m_s2: total,
            effective_g_load: total.length() / 9.806_65,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_ring_generates_1g_centrifugal_coriolis_curves_throws_and_helm_burn_lurches_crew() {
        // 100 m radius O'Neill spin ring rotating at omega_z = 0.3132 rad/s -> omega^2 * R = 9.81 m/s^2 (1.0 g)!
        let mut frame = NestedInertialFrameBridge {
            angular_velocity_rad_s: Vec3::new(0.0, 0.0, 0.313_155),
            ..NestedInertialFrameBridge::default()
        };

        // Standing still on the rim at (0, -100, 0): centrifugal gravity points outward (`-Y`, 1.0 g)!
        let stand = frame.evaluate_interior_pseudoforces(Vec3::new(0.0, -100.0, 0.0), Vec3::ZERO);
        assert!((stand.effective_g_load - 1.0).abs() < 0.01);
        assert!(stand.centrifugal_accel_m_s2.y < -9.7);

        // Throwing a ball upward (`+Y` at 10 m/s) inside the spin ring curves laterally under Coriolis!
        let thrown = frame
            .evaluate_interior_pseudoforces(Vec3::new(0.0, -100.0, 0.0), Vec3::new(0.0, 10.0, 0.0));
        assert!(thrown.coriolis_accel_m_s2.x.abs() > 6.0);

        // Helm fires a sudden +20 m/s^2 (+X) evasive thruster burn -> crew lurches -20 m/s^2 (-X)!
        frame.ship_thrust_accel_local_m_s2 = Vec3::new(20.0, 0.0, 0.0);
        let lurch = frame.evaluate_interior_pseudoforces(Vec3::new(0.0, -100.0, 0.0), Vec3::ZERO);
        assert!((lurch.ship_burn_lurch_m_s2.x - (-20.0)).abs() < 1.0e-4);

        // 1 AU: the sector frame preserves a 2 mm cabin step. Absolute f64 cannot.
        let b0 = frame.local_to_world(Vec3::ZERO);
        let b1 = frame.local_to_world(Vec3::new(0.002, 0.0, 0.0));
        let step = b1.relative_to(b0);
        assert!((f64::from(step.x) - 0.002).abs() < 1.0e-6);
        assert!(step.y.abs() < 1.0e-6);
        assert!(step.z.abs() < 1.0e-6);
    }
}
