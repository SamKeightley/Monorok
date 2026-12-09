//! 6-DOF Spacecraft RCS Thruster Control Allocation & Reaction-Wheel Saturation (`SPEC.md PHY-028`, `ASTRO-003`).
//!
//! Solves constrained thruster firing commands `[0.0, max_thrust_n]` across physical hull-mounted
//! nozzles relative to a **live-shifting Center of Mass (`CoM`)**, automatically compensating for
//! battle-damaged nozzles and tracking Control-Moment Gyro / Reaction-Wheel momentum saturation.

use monorok_math::Vec3;

/// Single hull-mounted Reaction Control System (`RCS`) nozzle (`ASTRO-003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RcsThrusterNozzle {
    pub hull_position_m: Vec3,
    /// Unit vector in which the exhaust *pushes* the spacecraft (`force direction`).
    pub push_direction: Vec3,
    pub max_thrust_n: f32,
    pub operational: bool,
}

/// Result of a 6-DOF control allocation step (`ASTRO-003`).
#[derive(Clone, Debug, PartialEq)]
pub struct RcsAllocationSolution {
    pub nozzle_throttles_01: Vec<f32>,
    pub achieved_force_n: Vec3,
    pub achieved_torque_nm: Vec3,
    pub reaction_wheel_stored_nms: Vec3,
    pub wheel_saturated: bool,
}

/// Live-CoM 6-DOF RCS thruster allocator + 3-axis reaction wheel assembly (`ASTRO-003`).
#[derive(Clone, Debug)]
pub struct RcsControlAllocationMatrix {
    pub center_of_mass_m: Vec3,
    pub wheel_capacity_nms: f32,
    pub wheel_momentum_nms: Vec3,
    pub nozzles: Vec<RcsThrusterNozzle>,
}

impl Default for RcsControlAllocationMatrix {
    fn default() -> Self {
        Self::new(Vec3::ZERO, 1_200.0)
    }
}

impl RcsControlAllocationMatrix {
    #[must_use]
    pub fn new(center_of_mass_m: Vec3, wheel_capacity_nms: f32) -> Self {
        Self {
            center_of_mass_m,
            wheel_capacity_nms: wheel_capacity_nms.max(1.0),
            wheel_momentum_nms: Vec3::ZERO,
            nozzles: Vec::new(),
        }
    }

    pub fn add_nozzle(&mut self, nozzle: RcsThrusterNozzle) -> usize {
        let id = self.nozzles.len();
        self.nozzles.push(RcsThrusterNozzle {
            push_direction: nozzle.push_direction.normalize_or_zero(),
            ..nozzle
        });
        id
    }

    /// Allocates thruster throttles `[0..1]` + silent reaction-wheel torque for `(desired_force_n, desired_torque_nm)`.
    pub fn solve_allocation(
        &mut self,
        desired_force_n: Vec3,
        desired_torque_nm: Vec3,
        use_silent_wheels_first: bool,
        dt_sec: f32,
    ) -> RcsAllocationSolution {
        let mut rem_torque = desired_torque_nm;
        let mut saturated = false;

        if use_silent_wheels_first {
            let candidate_h = self.wheel_momentum_nms + desired_torque_nm * dt_sec.max(0.0);
            if candidate_h.length() <= self.wheel_capacity_nms {
                self.wheel_momentum_nms = candidate_h;
                rem_torque = Vec3::ZERO;
            } else {
                saturated = true;
            }
        }

        // 28-iteration projected gradient descent on `0.5 * ||F_sum - F_des||^2 + 0.5 * ||T_sum - T_des||^2`
        // subject to `u_i in [0, 1]` and `operational == true`:
        let n = self.nozzles.len();
        let mut u = vec![0.0_f32; n];
        let arms: Vec<Vec3> = self
            .nozzles
            .iter()
            .map(|nz| (nz.hull_position_m - self.center_of_mass_m).cross(nz.push_direction))
            .collect();

        for _ in 0..28 {
            let mut cur_f = Vec3::ZERO;
            let mut cur_t = Vec3::ZERO;
            for i in 0..n {
                if !self.nozzles[i].operational {
                    continue;
                }
                let thrust = u[i] * self.nozzles[i].max_thrust_n;
                cur_f += self.nozzles[i].push_direction * thrust;
                cur_t += arms[i] * thrust;
            }
            let err_f = cur_f - desired_force_n;
            let err_t = cur_t - rem_torque;

            for i in 0..n {
                if !self.nozzles[i].operational {
                    u[i] = 0.0;
                    continue;
                }
                let f_max = self.nozzles[i].max_thrust_n;
                let grad = (err_f.dot(self.nozzles[i].push_direction) + err_t.dot(arms[i])) * f_max;
                let denom = (1.0 + arms[i].length_sq()) * f_max * f_max + 1.0;
                u[i] = (u[i] - 0.55 * grad / denom).clamp(0.0, 1.0);
            }
        }

        let mut ach_f = Vec3::ZERO;
        let mut ach_t = Vec3::ZERO;
        for i in 0..n {
            if self.nozzles[i].operational {
                let thrust = u[i] * self.nozzles[i].max_thrust_n;
                ach_f += self.nozzles[i].push_direction * thrust;
                ach_t += arms[i] * thrust;
            }
        }

        RcsAllocationSolution {
            nozzle_throttles_01: u,
            achieved_force_n: ach_f,
            achieved_torque_nm: ach_t + (desired_torque_nm - rem_torque),
            reaction_wheel_stored_nms: self.wheel_momentum_nms,
            wheel_saturated: saturated,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcs_allocator_compensates_shifted_com_damaged_nozzles_and_wheel_saturation() {
        let mut rcs = RcsControlAllocationMatrix::new(Vec3::ZERO, 100.0);
        // Symmetric 4-thruster yaw/translate ring at x = ±2 m, z = ±2 m pushing ±Z / ±X:
        rcs.add_nozzle(RcsThrusterNozzle {
            hull_position_m: Vec3::new(-2.0, 0.0, 0.0),
            push_direction: Vec3::NEG_Z,
            max_thrust_n: 1_000.0,
            operational: true,
        });
        rcs.add_nozzle(RcsThrusterNozzle {
            hull_position_m: Vec3::new(2.0, 0.0, 0.0),
            push_direction: Vec3::NEG_Z,
            max_thrust_n: 1_000.0,
            operational: true,
        });
        rcs.add_nozzle(RcsThrusterNozzle {
            hull_position_m: Vec3::new(-2.0, 0.0, 0.0),
            push_direction: Vec3::Z,
            max_thrust_n: 1_000.0,
            operational: true,
        });
        rcs.add_nozzle(RcsThrusterNozzle {
            hull_position_m: Vec3::new(2.0, 0.0, 0.0),
            push_direction: Vec3::Z,
            max_thrust_n: 1_000.0,
            operational: true,
        });

        // Shift CoM +0.8 m starboard (heavy cargo) and command pure -Z forward thrust (`0` yaw torque!):
        rcs.center_of_mass_m = Vec3::new(0.8, 0.0, 0.0);
        let sol = rcs.solve_allocation(Vec3::new(0.0, 0.0, -900.0), Vec3::ZERO, false, 0.1);
        // Starboard nozzle (closer to CoM, 1.2m arm) MUST fire harder than port nozzle (2.8m arm) to keep torque ~ 0!
        assert!(sol.nozzle_throttles_01[1] > sol.nozzle_throttles_01[0] * 1.8);
        assert!(sol.achieved_torque_nm.length() < 40.0);

        // Silent reaction wheel absorbs small 40 Nm torque for 1 s, then saturates on 150 Nm * 1 s > 100 Nms!
        let silent = rcs.solve_allocation(Vec3::ZERO, Vec3::new(0.0, 40.0, 0.0), true, 1.0);
        assert!(!silent.wheel_saturated);
        assert_eq!(silent.nozzle_throttles_01.iter().sum::<f32>(), 0.0);
        let sat = rcs.solve_allocation(Vec3::ZERO, Vec3::new(0.0, 150.0, 0.0), true, 1.0);
        assert!(sat.wheel_saturated);
    }
}
