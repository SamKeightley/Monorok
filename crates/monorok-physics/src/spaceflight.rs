//! 6-DOF Newtonian & flight-assist spaceflight thruster controller (`Freeport-7` / space-sim class)
//! and exact quadratic ballistic projectile intercept / HUD lead-pip solver.

use monorok_core::{Quat, Vec3};

/// Local-space 6-DOF thruster & rotational damping configuration for spacecraft / 6-DOF vehicles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceflightConfig6Dof {
    pub forward_thrust_accel: f32,
    pub reverse_thrust_accel: f32,
    pub strafe_thrust_accel: f32,
    pub afterburner_multiplier: f32,
    pub max_cruise_speed: f32,
    /// Pitch (`x`), yaw (`y`), and roll (`z`) angular acceleration in `rad/s^2` in ship-local axes.
    pub angular_thrust_rad_s2: Vec3,
    pub max_angular_speed_rad_s: f32,
    /// Exponential flight-assist linear damping (`0.0` when `engine_kill` inertial drift is active).
    pub linear_assist_damping: f32,
    /// Exponential rotational stabilizer damping in `1/s`.
    pub angular_assist_damping: f32,
}

impl Default for SpaceflightConfig6Dof {
    fn default() -> Self {
        Self {
            forward_thrust_accel: 45.0,
            reverse_thrust_accel: 20.0,
            strafe_thrust_accel: 28.0,
            afterburner_multiplier: 2.2,
            max_cruise_speed: 120.0,
            angular_thrust_rad_s2: Vec3::new(3.8, 3.5, 4.5),
            max_angular_speed_rad_s: 2.6,
            linear_assist_damping: 1.8,
            angular_assist_damping: 5.5,
        }
    }
}

/// Pilot control stick & thruster command inputs in `[-1.0, 1.0]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpaceflightInput {
    /// Local strafe right (`+x`), up (`+y`), and forward throttle (`+z` -> `-Z` ship forward).
    pub throttle_xyz: Vec3,
    /// Local pitch (`x`), yaw (`y`), and roll (`z`) stick inputs in `[-1.0, 1.0]`.
    pub pitch_yaw_roll: Vec3,
    pub afterburner: bool,
    /// Disables linear flight-assist damping so the ship drifts Newtonially along its momentum vector.
    pub engine_kill_drift: bool,
}

/// Gimbal-lock-free quaternion 6-DOF spacecraft state (`Right = +X`, `Up = +Y`, `Forward = -Z`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceflightState6Dof {
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    /// Ship-local angular velocity `(pitch_rate, yaw_rate, roll_rate)` in `rad/s`.
    pub local_angular_velocity: Vec3,
}

impl Default for SpaceflightState6Dof {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            local_angular_velocity: Vec3::ZERO,
        }
    }
}

impl SpaceflightState6Dof {
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.orientation * Vec3::NEG_Z
    }

    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.orientation * Vec3::X
    }

    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.orientation * Vec3::Y
    }

    /// Integrates 6-DOF rotational and linear thrusters over `dt` with zero Euler gimbal lock.
    pub fn step(&mut self, cfg: &SpaceflightConfig6Dof, input: &SpaceflightInput, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let stick = Vec3::new(
            crate::safe_clamp(input.pitch_yaw_roll.x, -1.0, 1.0),
            crate::safe_clamp(input.pitch_yaw_roll.y, -1.0, 1.0),
            crate::safe_clamp(input.pitch_yaw_roll.z, -1.0, 1.0),
        );
        let ang_damp = (-cfg.angular_assist_damping.max(0.0) * dt).exp();
        self.local_angular_velocity = self.local_angular_velocity * ang_damp
            + stick.component_mul(cfg.angular_thrust_rad_s2) * dt;
        let ang_mag = self.local_angular_velocity.length();
        if cfg.max_angular_speed_rad_s >= 0.0
            && ang_mag > 1e-6
            && ang_mag > cfg.max_angular_speed_rad_s
        {
            self.local_angular_velocity *= cfg.max_angular_speed_rad_s / ang_mag;
        }

        // Compose local delta rotation in body space (`q_next = normalize(q * dq_local)`).
        let rot_step = self.local_angular_velocity * dt;
        let step_angle = rot_step.length();
        if step_angle > 1e-7 {
            let dq = Quat::from_axis_angle(rot_step / step_angle, step_angle);
            self.orientation = (self.orientation * dq).normalize();
        }

        if !input.engine_kill_drift {
            let lin_damp = (-cfg.linear_assist_damping.max(0.0) * dt).exp();
            self.linear_velocity *= lin_damp;
        }

        let tx = input.throttle_xyz.x.clamp(-1.0, 1.0);
        let ty = input.throttle_xyz.y.clamp(-1.0, 1.0);
        let tz = input.throttle_xyz.z.clamp(-1.0, 1.0);
        let boost = if input.afterburner && tz > 0.0 {
            cfg.afterburner_multiplier.max(1.0)
        } else {
            1.0
        };
        let fwd_accel = if tz >= 0.0 {
            tz * cfg.forward_thrust_accel * boost
        } else {
            tz * cfg.reverse_thrust_accel
        };
        let world_accel = self.right() * (tx * cfg.strafe_thrust_accel)
            + self.up() * (ty * cfg.strafe_thrust_accel)
            + self.forward() * fwd_accel;

        self.linear_velocity += world_accel * dt;
        let max_spd = cfg.max_cruise_speed * boost;
        let spd = self.linear_velocity.length();
        if max_spd > 0.0 && spd > 1e-6 && spd > max_spd {
            self.linear_velocity *= max_spd / spd;
        }
        self.position += self.linear_velocity * dt;
    }
}

/// Solves exact quadratic projectile-target intercept `(intercept_world_pos, time_to_impact_secs)`
/// for HUD lead-indicator reticles and AI turret aiming (`|rel_pos + rel_vel * t| == muzzle_speed * t`).
#[must_use]
pub fn compute_ballistic_lead_intercept(
    shooter_pos: Vec3,
    shooter_vel: Vec3,
    muzzle_speed: f32,
    target_pos: Vec3,
    target_vel: Vec3,
) -> Option<(Vec3, f32)> {
    if muzzle_speed <= 1e-4 {
        return None;
    }
    let rel_pos = target_pos - shooter_pos;
    let rel_vel = target_vel - shooter_vel;
    let a = rel_vel.length_sq() - muzzle_speed * muzzle_speed;
    let b = 2.0 * rel_pos.dot(rel_vel);
    let c = rel_pos.length_sq();

    let t = if a.abs() < 1e-6 {
        if b.abs() < 1e-6 {
            return None;
        }
        -c / b
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let t1 = (-b - sqrt_d) / (2.0 * a);
        let t2 = (-b + sqrt_d) / (2.0 * a);
        match (t1 > 1e-5, t2 > 1e-5) {
            (true, true) => t1.min(t2),
            (true, false) => t1,
            (false, true) => t2,
            (false, false) => return None,
        }
    };

    (t > 1e-5).then(|| (target_pos + target_vel * t, t))
}
