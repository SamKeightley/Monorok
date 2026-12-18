//! Raycast and sweep suspension vehicles (`WheeledVehicleController` and `TrackedVehicleController`).
//! for 4-wheel cars/jeeps (`Cannon Fodder`) and differential-steered tracked tanks/APCs (`C&C`).
//! Models Hooke spring-damper raycast/spherecast suspension, longitudinal drive & brake forces,
//! lateral Pacejka-lite tire anti-slip impulses, and axle anti-roll bars (`PHY-001`, `PHY-004`).

use monorok_core::Vec3;

use crate::{BodyHandle, PhysicsWorld, SpatialQueryFilter};

/// Drivetrain and steering topology: wheeled Ackermann versus tracked differential.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VehicleDriveMode {
    /// Ackermann front-wheel steering (`max_steer_angle_rad`) + rear/all-wheel drive.
    WheeledAckermann { max_steer_angle_rad: f32 },
    /// Differential tank-tread steering (`left_track`, `right_track`) turning on the spot when steered!
    TrackedTank { turn_torque_scale: f32 },
}

/// Per-wheel suspension, geometry, and tire grip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelSettings {
    /// Attachment point in chassis local space (top of suspension strut).
    pub local_attachment: Vec3,
    /// Downward suspension travel direction in chassis local space (typically `Vec3::NEG_Y`).
    pub local_down: Vec3,
    /// Forward rolling direction in chassis local space (typically `Vec3::NEG_Z`).
    pub local_forward: Vec3,
    pub suspension_min_length: f32,
    pub suspension_max_length: f32,
    pub wheel_radius: f32,
    /// Spring stiffness (`N/m`).
    pub spring_stiffness: f32,
    /// Suspension shock damping (`N·s/m`).
    pub spring_damping: f32,
    pub lateral_grip: f32,
    pub steerable: bool,
    pub driven: bool,
    /// `-1` for left track/side, `+1` for right track/side.
    pub side_sign: i8,
}

impl WheelSettings {
    #[must_use]
    pub const fn standard_corner(local_attachment: Vec3, steerable: bool, driven: bool) -> Self {
        Self {
            local_attachment,
            local_down: Vec3::NEG_Y,
            local_forward: Vec3::NEG_Z,
            suspension_min_length: 0.12,
            suspension_max_length: 0.45,
            wheel_radius: 0.38,
            spring_stiffness: 28_000.0,
            spring_damping: 3_600.0,
            lateral_grip: 6.5,
            steerable,
            driven,
            side_sign: if local_attachment.x < 0.0 { -1 } else { 1 },
        }
    }
}

/// Live telemetry and visual wheel spin and compression per wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelState {
    pub in_contact: bool,
    pub suspension_length: f32,
    pub contact_point: Vec3,
    pub contact_normal: Vec3,
    pub ground_body: Option<BodyHandle>,
    pub spin_angle_rad: f32,
    pub steer_angle_rad: f32,
}

/// Driver control inputs in `[-1.0, 1.0]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleControlInput {
    /// `+1.0` = full forward throttle, `-1.0` = full reverse.
    pub forward_input: f32,
    /// `-1.0` = steer left, `+1.0` = steer right.
    pub right_input: f32,
    /// `[0.0, 1.0]` service/handbrake intensity.
    pub brake_input: f32,
}

/// Raycast and sweep suspension vehicle controller attached to a chassis rigid body.
#[derive(Clone, Debug)]
pub struct VehicleConstraint {
    pub chassis: BodyHandle,
    pub drive_mode: VehicleDriveMode,
    pub engine_force_newtons: f32,
    pub brake_force_newtons: f32,
    pub anti_roll_stiffness: f32,
    pub wheels: Vec<WheelSettings>,
    pub wheel_states: Vec<WheelState>,
}

impl VehicleConstraint {
    /// Creates a standard 4-wheel car/jeep (`WheeledAckermann`) or 4-roller tank (`TrackedTank`).
    #[must_use]
    pub fn new(
        chassis: BodyHandle,
        drive_mode: VehicleDriveMode,
        engine_force_newtons: f32,
        brake_force_newtons: f32,
        wheels: Vec<WheelSettings>,
    ) -> Self {
        let wheel_states = wheels
            .iter()
            .map(|w| WheelState {
                in_contact: false,
                suspension_length: w.suspension_max_length,
                contact_point: Vec3::ZERO,
                contact_normal: Vec3::Y,
                ground_body: None,
                spin_angle_rad: 0.0,
                steer_angle_rad: 0.0,
            })
            .collect();
        Self {
            chassis,
            drive_mode,
            engine_force_newtons,
            brake_force_newtons,
            anti_roll_stiffness: 6_000.0,
            wheels,
            wheel_states,
        }
    }

    #[must_use]
    pub fn grounded_wheel_count(&self) -> usize {
        self.wheel_states.iter().filter(|w| w.in_contact).count()
    }

    /// Evaluates suspension casts, spring-damper forces, anti-roll bars, and tire traction impulses
    /// against `world` over fixed timestep `dt`.
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self, world: &mut PhysicsWorld, control: &VehicleControlInput, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || self.wheels.is_empty() {
            return;
        }
        let Some(&chassis_body) = world.body(self.chassis) else {
            return;
        };
        if chassis_body.inv_mass <= 0.0 {
            return;
        }
        if self.wheel_states.len() < self.wheels.len() {
            for w in &self.wheels[self.wheel_states.len()..] {
                self.wheel_states.push(WheelState {
                    in_contact: false,
                    suspension_length: w.suspension_max_length,
                    contact_point: Vec3::ZERO,
                    contact_normal: Vec3::Y,
                    ground_body: None,
                    spin_angle_rad: 0.0,
                    steer_angle_rad: 0.0,
                });
            }
        } else if self.wheel_states.len() > self.wheels.len() {
            self.wheel_states.truncate(self.wheels.len());
        }
        let chassis_mass = 1.0 / chassis_body.inv_mass;
        let filter = SpatialQueryFilter::DEFAULT.without_body(self.chassis);
        let fwd_in = crate::safe_clamp(control.forward_input, -1.0, 1.0);
        let steer_in = crate::safe_clamp(control.right_input, -1.0, 1.0);
        let brake_in = crate::safe_clamp(control.brake_input, 0.0, 1.0);
        let driven_count = self.wheels.iter().filter(|w| w.driven).count().max(1) as f32;

        for (i, w) in self.wheels.iter().enumerate() {
            let world_attach =
                chassis_body.position + (chassis_body.orientation * w.local_attachment);
            let world_down = (chassis_body.orientation * w.local_down).normalize_or_zero();
            let max_ray = w.suspension_max_length + w.wheel_radius;

            let steer_angle = match self.drive_mode {
                VehicleDriveMode::WheeledAckermann {
                    max_steer_angle_rad,
                } if w.steerable => -steer_in * max_steer_angle_rad,
                _ => 0.0,
            };
            self.wheel_states[i].steer_angle_rad = steer_angle;

            let Some(hit) = world.cast_ray_filtered(world_attach, world_down, max_ray, filter)
            else {
                self.wheel_states[i].in_contact = false;
                self.wheel_states[i].suspension_length = w.suspension_max_length;
                self.wheel_states[i].ground_body = None;
                continue;
            };

            let new_len = crate::safe_clamp(
                hit.distance - w.wheel_radius,
                w.suspension_min_length,
                w.suspension_max_length,
            );
            let compression = w.suspension_max_length - new_len;
            let comp_vel = (self.wheel_states[i].suspension_length - new_len) / dt;

            self.wheel_states[i].in_contact = true;
            self.wheel_states[i].suspension_length = new_len;
            self.wheel_states[i].contact_point = hit.point;
            self.wheel_states[i].contact_normal = hit.normal;
            self.wheel_states[i].ground_body = Some(hit.body);

            // 1. Hooke suspension spring + shock absorber normal impulse.
            let normal_force =
                (compression * w.spring_stiffness + comp_vel * w.spring_damping).max(0.0);
            let susp_impulse = hit.normal * (normal_force * dt);

            // 2. Steered wheel forward & lateral basis on contact tangent plane.
            let steer_q = monorok_core::Quat::from_axis_angle(-w.local_down, steer_angle);
            let raw_fwd = chassis_body.orientation * (steer_q * w.local_forward);
            let wheel_fwd = (raw_fwd - hit.normal * raw_fwd.dot(hit.normal)).normalize_or_zero();
            let wheel_right = wheel_fwd.cross(hit.normal).normalize_or_zero();

            let r_arm = hit.point - chassis_body.position;
            let ground_vel = world.body(hit.body).map_or(Vec3::ZERO, |gb| gb.velocity);
            let pt_vel =
                (chassis_body.velocity + chassis_body.angular_velocity.cross(r_arm)) - ground_vel;
            let fwd_speed = pt_vel.dot(wheel_fwd);
            let lat_speed = pt_vel.dot(wheel_right);
            self.wheel_states[i].spin_angle_rad += (fwd_speed / w.wheel_radius.max(0.05)) * dt;

            // 3. Longitudinal drive (Ackermann vs differential TrackedTank) + braking!
            let track_drive = match self.drive_mode {
                VehicleDriveMode::WheeledAckermann { .. } => {
                    if w.driven {
                        fwd_in
                    } else {
                        0.0
                    }
                }
                VehicleDriveMode::TrackedTank { turn_torque_scale } => {
                    let side = f32::from(w.side_sign);
                    let scale = if turn_torque_scale.is_finite() {
                        turn_torque_scale.max(0.0)
                    } else {
                        1.0
                    };
                    let limit = 1.25 * scale.max(1.0);
                    // Left track = `fwd + steer * scale`, Right track = `fwd - steer * scale`.
                    crate::safe_clamp(fwd_in - side * steer_in * scale, -limit, limit)
                }
            };
            let drive_f = (track_drive * self.engine_force_newtons) / driven_count;
            let brake_f = if brake_in > 0.01 && fwd_speed.abs() > 0.02 {
                -fwd_speed.signum()
                    * brake_in
                    * (self.brake_force_newtons / (self.wheels.len() as f32))
            } else {
                0.0
            };
            let long_impulse = wheel_fwd * ((drive_f + brake_f) * dt);

            // 4. Lateral tire grip impulse opposing sideways skid.
            let max_lat_imp = if normal_force.is_finite() {
                (normal_force * dt * 1.15).max(chassis_mass * 0.25)
            } else {
                chassis_mass * 0.25
            };
            let desired_lat_imp = crate::safe_clamp(
                -lat_speed
                    * (chassis_mass / (self.wheels.len() as f32))
                    * crate::safe_clamp(w.lateral_grip * dt, 0.0, 0.85),
                -max_lat_imp,
                max_lat_imp,
            );
            let lat_impulse = wheel_right * desired_lat_imp;

            world.apply_impulse_at_point(
                self.chassis,
                susp_impulse + long_impulse + lat_impulse,
                hit.point,
            );
        }

        // 5. Axle anti-roll bar stabilization across paired left/right wheels `(0,1)`, `(2,3)`.
        let chassis_up = (chassis_body.orientation * Vec3::Y).normalize_or_zero();
        for pair in self.wheel_states.chunks_exact(2) {
            if pair[0].in_contact && pair[1].in_contact && self.anti_roll_stiffness > 0.0 {
                let diff = pair[0].suspension_length - pair[1].suspension_length;
                let anti_imp = chassis_up * (diff * self.anti_roll_stiffness * dt);
                world.apply_impulse_at_point(self.chassis, -anti_imp, pair[0].contact_point);
                world.apply_impulse_at_point(self.chassis, anti_imp, pair[1].contact_point);
            }
        }
    }
}
