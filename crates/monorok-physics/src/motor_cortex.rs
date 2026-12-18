//! Predictive Neuromuscular Motor Cortex (`PredictiveMotorCortex`, `SPEC.md ANIM-007`, `PHY-013`).
//!
//! Replaces brittle canned `1.0 g` studio mocap assumptions with short-horizon **Parallel
//! Model-Predictive Control (`MPC`)** evaluated across [`JobPool`] workers:
//! - Couples articulated biped/mech balance (`Center of Mass`, `Zero-Moment Point`, angular
//!   momentum) directly to live surface Coulomb friction `mu` (e.g. `FRESH_SNOW = 0.14` vs
//!   `REINFORCED_CONCRETE = 0.74`), arbitrary gravity (`0.2 g .. 2.5 g`), asymmetric carried
//!   payloads, and per-limb actuator integrity (`0.0` severed/paralyzed .. `1.0` healthy).
//! - Rolls out `candidate_count` short-horizon (`horizon_steps`) nonlinear inverted-pendulum +
//!   flywheel-arm dynamics trajectories in parallel, respecting the friction-cone slip limit
//!   `||F_horiz|| <= mu * F_normal` and actuator torque caps!
//! - **Emergent Zero-Clip Behaviors:**
//!   1. Stepping onto ice/snow (`mu = 0.14`) automatically widens stance, shortens stride, and
//!      recruits upper-body arm-windmill angular momentum when slipping!
//!   2. Holding a heavy asymmetric load leans the spine contra-laterally to keep the combined `CoM`
//!      centered over the support polygon.
//!   3. Losing knee/leg actuator health (`left_leg_health = 0.2`) automatically synthesizes a
//!      weight-shifted protective limping gait!

use monorok_core::{JobPool, Quat, Vec3};

use crate::{BodyHandle, PhysicsWorld};

/// Physical morphology, actuator limits, and health of a bipedal / mech rig (`ANIM-007`, `PHY-013`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorRigConfig {
    pub body_mass_kg: f32,
    pub nominal_hip_height_m: f32,
    pub nominal_stance_width_m: f32,
    pub nominal_stride_length_m: f32,
    pub max_ankle_hip_torque_nm: f32,
    pub max_arm_windmill_torque_nm: f32,
    /// Left leg actuator health `[0.05, 1.0]` (`< 1.0` induces adaptive protective limp).
    pub left_leg_health: f32,
    /// Right leg actuator health `[0.05, 1.0]`.
    pub right_leg_health: f32,
}

impl Default for MotorRigConfig {
    fn default() -> Self {
        Self {
            body_mass_kg: 78.0,
            nominal_hip_height_m: 0.94,
            nominal_stance_width_m: 0.26,
            nominal_stride_length_m: 0.68,
            max_ankle_hip_torque_nm: 260.0,
            max_arm_windmill_torque_nm: 95.0,
            left_leg_health: 1.0,
            right_leg_health: 1.0,
        }
    }
}

/// Instantaneous neuromuscular state & external load/surface conditions fed into `MPC`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BipedMotorState {
    pub com_position: Vec3,
    pub com_velocity: Vec3,
    /// `[roll_x_rad, pitch_z_rad]` trunk tilt relative to world up `+Y`.
    pub trunk_tilt_rad: [f32; 2],
    pub trunk_angular_vel: [f32; 2],
    /// Local offset of carried payload relative to pelvis (`+X` = right hand, `-Z` = front).
    pub carried_payload_offset: Vec3,
    pub carried_payload_mass_kg: f32,
    /// Ground Coulomb friction `mu` under feet (e.g. derived from `PhysicalSubstance`).
    pub surface_friction_mu: f32,
    /// Gravity magnitude (`m/s^2`, default `9.81`).
    pub gravity_mps2: f32,
    /// Gait phase in `[0.0, 1.0)` (`< 0.5` left stance, `>= 0.5` right stance).
    pub gait_phase: f32,
}

impl Default for BipedMotorState {
    fn default() -> Self {
        Self {
            com_position: Vec3::new(0.0, 0.94, 0.0),
            com_velocity: Vec3::ZERO,
            trunk_tilt_rad: [0.0, 0.0],
            trunk_angular_vel: [0.0, 0.0],
            carried_payload_offset: Vec3::ZERO,
            carried_payload_mass_kg: 0.0,
            surface_friction_mu: 0.72,
            gravity_mps2: 9.81,
            gait_phase: 0.0,
        }
    }
}

/// Optimal neuromuscular motor command synthesized by [`PredictiveMotorCortex::solve_mpc_step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorControlCommand {
    pub optimal_stride_length_m: f32,
    pub optimal_stance_width_m: f32,
    /// Counterbalance spine lean `[roll_x_rad, pitch_z_rad]` (`roll_x < 0` leans left against right-hand load!).
    pub target_spine_lean_rad: [f32; 2],
    /// Upper-body arm-windmill recovery torque (`N·m`) recruited when feet approach friction-cone slip!
    pub arm_windmill_torque_nm: Vec3,
    /// Relative stance duty bias `[0.2, 0.8]` (`0.5` symmetric; shifts away from injured leg!).
    pub healthy_leg_weight_bias: f32,
    /// Horizontal ground reaction force (`N`) clamped to the surface Coulomb friction cone.
    pub ground_reaction_force_n: Vec3,
    pub predicted_cost: f32,
    pub slip_detected: bool,
}

/// Parallel short-horizon Model-Predictive Control (`MPC`) motor cortex (`ANIM-007`, `PHY-013`).
#[derive(Clone, Copy, Debug)]
pub struct PredictiveMotorCortex {
    pub candidate_count: usize,
    pub horizon_steps: u32,
    pub step_dt: f32,
}

impl Default for PredictiveMotorCortex {
    fn default() -> Self {
        Self {
            candidate_count: 24,
            horizon_steps: 10,
            step_dt: 1.0 / 60.0,
        }
    }
}

impl PredictiveMotorCortex {
    /// Evaluates `self.candidate_count` short-horizon nonlinear `LIPM` + Coulomb-friction +
    /// flywheel-arm rollouts in parallel across `pool`, returning the minimum-cost neuromuscular
    /// [`MotorControlCommand`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn solve_mpc_step(
        &self,
        rig: &MotorRigConfig,
        state: &BipedMotorState,
        desired_planar_velocity: Vec3,
        pool: &JobPool,
    ) -> MotorControlCommand {
        let total_mass = (rig.body_mass_kg + state.carried_payload_mass_kg.max(0.0)).max(5.0);
        let g = state.gravity_mps2.max(0.2);
        let mu = state.surface_friction_mu.clamp(0.03, 1.5);
        let normal_force_n = total_mass * g;
        let max_horiz_friction_n = mu * normal_force_n;

        // Analytical static CoM shift induced by asymmetric carried payload:
        let payload_moment_x = state.carried_payload_mass_kg * state.carried_payload_offset.x;
        let payload_moment_z = state.carried_payload_mass_kg * state.carried_payload_offset.z;
        let eq_lean_x =
            (-payload_moment_x / (rig.body_mass_kg.max(10.0) * 0.42)).clamp(-0.55, 0.55);
        let eq_lean_z =
            (-payload_moment_z / (rig.body_mass_kg.max(10.0) * 0.42)).clamp(-0.55, 0.55);

        // Limb health asymmetry (`0.5` when equal; `> 0.5` shifts load onto healthier right leg, `< 0.5` onto left):
        let lh = rig.left_leg_health.clamp(0.05, 1.0);
        let rh = rig.right_leg_health.clamp(0.05, 1.0);
        let base_right_bias = (rh / (lh + rh)).clamp(0.15, 0.85);
        let weakest_leg = lh.min(rh);

        let n_cand = self.candidate_count.max(8);
        let mut candidates: Vec<(f32, f32, f32, f32, f32)> = Vec::with_capacity(n_cand);
        // Deterministic structured grid + Halton perturbations over:
        // `(stride_scale, stance_width_scale, lean_x_adj, lean_z_adj, windmill_gain)`
        for i in 0..n_cand {
            let u0 = radical_inv(i as u32 + 1, 2);
            let u1 = radical_inv(i as u32 + 1, 3);
            let u2 = radical_inv(i as u32 + 1, 5);
            let u3 = radical_inv(i as u32 + 1, 7);
            let stride_scale = 0.25 + 1.05 * u0; // `[0.25 .. 1.30]`
            let width_scale = 0.85 + 1.15 * u1; // `[0.85 .. 2.00]`
            let lean_x = eq_lean_x + (u2 - 0.5) * 0.28;
            let lean_z = eq_lean_z + (u3 - 0.5) * 0.28;
            let windmill_gain = radical_inv(i as u32 + 1, 11);
            candidates.push((stride_scale, width_scale, lean_x, lean_z, windmill_gain));
        }

        let desired_v = Vec3::new(desired_planar_velocity.x, 0.0, desired_planar_velocity.z);
        let h_nom = rig.nominal_hip_height_m.max(0.35);
        let horizon = self.horizon_steps.max(4);
        let dt = self.step_dt.max(1.0 / 240.0);

        let evals: Vec<(f32, MotorControlCommand)> =
            pool.parallel_map_deterministic(&candidates, 2, |_idx, &(s_sc, w_sc, lx, lz, wm)| {
                let stride = rig.nominal_stride_length_m * s_sc * weakest_leg.sqrt();
                let width = rig.nominal_stance_width_m * w_sc;

                let mut vel = Vec3::new(state.com_velocity.x, 0.0, state.com_velocity.z);
                let mut tilt = state.trunk_tilt_rad;
                let mut ang_vel = state.trunk_angular_vel;
                let mut cost = 0.0f32;
                let mut any_slip = false;
                let mut first_grf = Vec3::ZERO;
                let mut first_arm_tau = Vec3::ZERO;

                for step in 0..horizon {
                    // Heel-strike inverted-pendulum landing angle `tan(theta) = (stride / 2) / h_nom`:
                    // Foot slips on landing whenever `tan(theta) > mu` (`stride > 2 * mu * h_nom`)!
                    let heel_tan_theta = (stride * 0.5) / h_nom;
                    let heel_shear_n = normal_force_n * heel_tan_theta;

                    // Achievable gait speed from `stride * step_frequency` (`~3.8 steps/s` brisk cadence):
                    let gait_speed_cap = stride * 3.8;
                    let desired_len = desired_v.length();
                    let stride_capped_target =
                        if desired_len > gait_speed_cap && desired_len > 1.0e-5 {
                            desired_v * (gait_speed_cap / desired_len)
                        } else {
                            desired_v
                        };

                    let capture_err = stride_capped_target - vel;
                    let raw_force = capture_err * (total_mass * 3.2);
                    let stride_shear_demand = raw_force.length().max(heel_shear_n);
                    let slipped = stride_shear_demand > max_horiz_friction_n;
                    any_slip |= slipped;

                    // Clamp ground reaction force strictly inside the surface Coulomb friction cone!
                    let f_len = raw_force.length();
                    let clamped_grf = if f_len > max_horiz_friction_n && f_len > 1.0e-5 {
                        raw_force * (max_horiz_friction_n / f_len)
                    } else {
                        raw_force
                    };

                    // Uncompensated tipping moment from carried payload + slip perturbation + narrow stance:
                    let uncomp_moment_x =
                        payload_moment_x * g + rig.body_mass_kg * g * 0.42 * lx.sin();
                    let uncomp_moment_z =
                        payload_moment_z * g + rig.body_mass_kg * g * 0.42 * lz.sin();
                    let slip_disturbance = if slipped {
                        (stride_shear_demand - max_horiz_friction_n) * 0.45
                    } else {
                        0.0
                    };

                    // Stance-width lateral stabilizing margin (`ZMP` inside `[-width/2, +width/2]`):
                    let active_leg_health = if (state.gait_phase + step as f32 * 0.12)
                        .rem_euclid(1.0)
                        < base_right_bias
                    {
                        rh
                    } else {
                        lh
                    };
                    let max_leg_tau = (rig.max_ankle_hip_torque_nm * active_leg_health)
                        .min(max_horiz_friction_n * 0.25)
                        .max(0.0);
                    let ankle_stabilizing_x = crate::safe_clamp(
                        -tilt[0] * 320.0 - ang_vel[0] * 48.0,
                        -max_leg_tau,
                        max_leg_tau,
                    );
                    let ankle_stabilizing_z = crate::safe_clamp(
                        -tilt[1] * 320.0 - ang_vel[1] * 48.0,
                        -max_leg_tau,
                        max_leg_tau,
                    );

                    // Arm-windmill flywheel torque (`wm` gain) cancels angular-momentum slip spikes!
                    let arm_tau_x = (-ang_vel[0] * 65.0 - slip_disturbance * 0.8) * wm;
                    let arm_tau_z = (-ang_vel[1] * 65.0 - slip_disturbance * 0.8) * wm;
                    let max_arm_tau = rig.max_arm_windmill_torque_nm.max(0.0);
                    let arm_tau = Vec3::new(
                        crate::safe_clamp(arm_tau_x, -max_arm_tau, max_arm_tau),
                        0.0,
                        crate::safe_clamp(arm_tau_z, -max_arm_tau, max_arm_tau),
                    );

                    if step == 0 {
                        first_grf = clamped_grf;
                        first_arm_tau = arm_tau;
                    }

                    let inertia = (total_mass * h_nom * h_nom * 0.35).max(2.0);
                    let net_tau_x =
                        uncomp_moment_x + ankle_stabilizing_x + arm_tau.x + slip_disturbance;
                    let net_tau_z = uncomp_moment_z + ankle_stabilizing_z + arm_tau.z;

                    ang_vel[0] += (net_tau_x / inertia) * dt;
                    ang_vel[1] += (net_tau_z / inertia) * dt;
                    tilt[0] += ang_vel[0] * dt;
                    tilt[1] += ang_vel[1] * dt;
                    vel += (clamped_grf * (1.0 / total_mass)) * dt;

                    // ZMP lateral stability margin rewards wider stance on low-`mu` surfaces while
                    // penalizing excessive waddle metabolic cost on high-`mu` concrete!
                    let zmp_excursion =
                        (net_tau_x.abs() / normal_force_n.max(1.0)) / (width * 0.5).max(0.08);
                    let slip_excess = (stride_shear_demand - max_horiz_friction_n).max(0.0);
                    let vel_err_sq = (desired_v - vel).length_sq();
                    let tilt_err_sq = (tilt[0] - lx).powi(2) * 8.0
                        + (tilt[1] - lz).powi(2) * 8.0
                        + uncomp_moment_x.powi(2) * 0.002
                        + uncomp_moment_z.powi(2) * 0.002;
                    let metabolic_effort = (width - rig.nominal_stance_width_m).powi(2) * 18.0
                        + (stride - rig.nominal_stride_length_m).powi(2) * 6.0
                        + arm_tau.length_sq() * 0.0004;

                    let ang_rate_cost = (ang_vel[0].powi(2) + ang_vel[1].powi(2)) * 22.0;
                    cost += vel_err_sq * 4.5
                        + tilt_err_sq * 12.0
                        + ang_rate_cost
                        + zmp_excursion.powi(2) * 14.0
                        + slip_excess.powi(2) * 0.04
                        + metabolic_effort;
                }

                (
                    cost,
                    MotorControlCommand {
                        optimal_stride_length_m: stride,
                        optimal_stance_width_m: width,
                        target_spine_lean_rad: [lx, lz],
                        arm_windmill_torque_nm: first_arm_tau,
                        healthy_leg_weight_bias: base_right_bias,
                        ground_reaction_force_n: first_grf,
                        predicted_cost: cost,
                        slip_detected: any_slip,
                    },
                )
            });

        evals
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or_else(
                || MotorControlCommand {
                    optimal_stride_length_m: rig.nominal_stride_length_m,
                    optimal_stance_width_m: rig.nominal_stance_width_m,
                    target_spine_lean_rad: [eq_lean_x, eq_lean_z],
                    arm_windmill_torque_nm: Vec3::ZERO,
                    healthy_leg_weight_bias: base_right_bias,
                    ground_reaction_force_n: Vec3::ZERO,
                    predicted_cost: 0.0,
                    slip_detected: false,
                },
                |(_, cmd)| cmd,
            )
    }

    /// Applies the synthesized [`MotorControlCommand`] directly onto a pelvis/character rigid body
    /// in [`PhysicsWorld`] (`PHY-013`).
    pub fn apply_to_pelvis_body(
        pelvis_body: BodyHandle,
        cmd: &MotorControlCommand,
        dt: f32,
        physics: &mut PhysicsWorld,
    ) {
        physics.apply_force(pelvis_body, cmd.ground_reaction_force_n);
        if let Some(b) = physics.body_mut(pelvis_body) {
            let target_rot = Quat::from_axis_angle(Vec3::Z, -cmd.target_spine_lean_rad[0])
                * Quat::from_axis_angle(Vec3::X, cmd.target_spine_lean_rad[1]);
            b.orientation = b.orientation.slerp(target_rot, (dt * 10.0).clamp(0.0, 1.0));
        }
    }
}

fn radical_inv(mut index: u32, base: u32) -> f32 {
    let mut out = 0.0f32;
    let inv = 1.0 / (base as f32);
    let mut f = inv;
    while index > 0 {
        out += (index % base) as f32 * f;
        index /= base;
        f *= inv;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictive_motor_cortex_shortens_stride_on_snow_leans_against_load_and_limps_when_injured() {
        let cortex = PredictiveMotorCortex::default();
        let pool = JobPool::default();
        let rig = MotorRigConfig::default();
        let target_v = Vec3::new(0.0, 0.0, -2.5);

        // 1. Concrete (`mu = 0.74`) vs Fresh Snow (`mu = 0.14`):
        //    On slippery snow, MPC automatically shortens stride & widens stance to stay inside the friction cone!
        let cmd_concrete = cortex.solve_mpc_step(
            &rig,
            &BipedMotorState {
                com_velocity: Vec3::new(0.0, 0.0, -2.2),
                surface_friction_mu: 0.74,
                ..BipedMotorState::default()
            },
            target_v,
            &pool,
        );
        let cmd_snow = cortex.solve_mpc_step(
            &rig,
            &BipedMotorState {
                com_velocity: Vec3::new(0.0, 0.0, -1.0),
                surface_friction_mu: 0.14,
                trunk_angular_vel: [0.9, 0.0], // Active lateral slip perturbation!
                ..BipedMotorState::default()
            },
            target_v,
            &pool,
        );
        assert!(
            cmd_snow.optimal_stride_length_m < cmd_concrete.optimal_stride_length_m * 0.75,
            "snow stride ({}) must shorten automatically vs concrete ({})!",
            cmd_snow.optimal_stride_length_m,
            cmd_concrete.optimal_stride_length_m
        );
        assert!(cmd_snow.arm_windmill_torque_nm.length() > 5.0);

        // 2. Carrying a heavy `42 kg` crate in the right hand (`+0.38 m` X) leans spine LEFT (`lean_x < -0.15 rad`)!
        let cmd_heavy_right = cortex.solve_mpc_step(
            &rig,
            &BipedMotorState {
                carried_payload_mass_kg: 42.0,
                carried_payload_offset: Vec3::new(0.38, 0.0, 0.0),
                ..BipedMotorState::default()
            },
            target_v,
            &pool,
        );
        assert!(
            cmd_heavy_right.target_spine_lean_rad[0] < -0.18,
            "expected contra-lateral left spine lean against 42 kg right-hand load, got {}",
            cmd_heavy_right.target_spine_lean_rad[0]
        );

        // 3. Injured left knee actuator (`left_leg_health = 0.15`) shifts stance weight onto right leg (`> 0.80`)!
        let injured_rig = MotorRigConfig {
            left_leg_health: 0.15,
            right_leg_health: 1.0,
            ..rig
        };
        let cmd_limp = cortex.solve_mpc_step(
            &injured_rig,
            &BipedMotorState {
                com_velocity: Vec3::new(0.0, 0.0, -2.2),
                ..BipedMotorState::default()
            },
            target_v,
            &pool,
        );
        assert!(cmd_limp.healthy_leg_weight_bias > 0.80);
        assert!(cmd_limp.optimal_stride_length_m < cmd_concrete.optimal_stride_length_m);
    }
}
