//! Player car and the rule that turns a lane car into a physics body.
//!
//! Ambient traffic is a distance along a lane. The player's car has throttle,
//! brake, and steering. A lane car stays kinematic until something hits it,
//! and only that car then integrates a velocity of its own.

use monorok_core::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerVehicle {
    pub position: Vec3,
    pub yaw: f32,
    pub speed: f32,
    pub forward: Vec3,
}

impl Default for PlayerVehicle {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            yaw: 0.0,
            speed: 0.0,
            forward: Vec3::new(0.0, 0.0, 1.0),
        }
    }
}

impl PlayerVehicle {
    /// Arcade drive. This is not the 6-DOF spacecraft solver: a city car is
    /// throttle, brake, steering, and a collision radius.
    pub fn step(&mut self, throttle: f32, brake: f32, steer: f32, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let throttle = throttle.clamp(0.0, 1.0);
        let brake = brake.clamp(0.0, 1.0);
        let steer = steer.clamp(-1.0, 1.0);
        let accel = throttle * 8.0 - brake * 18.0 - self.speed * 0.35;
        self.speed = (self.speed + accel * dt).max(0.0);
        let rate = steer * 1.15 * (self.speed / 10.0).clamp(0.2, 1.0);
        self.yaw += rate * dt;
        self.forward = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        self.position += self.forward * self.speed * dt;
    }

    #[must_use]
    pub fn overlaps(self, other: Vec3, other_radius: f32, self_radius: f32) -> bool {
        let flat = Vec3::new(other.x - self.position.x, 0.0, other.z - self.position.z);
        flat.length() < self_radius + other_radius
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_builds_speed_and_brake_takes_it_back() {
        let mut car = PlayerVehicle::default();
        for _ in 0..40 {
            car.step(1.0, 0.0, 0.0, 0.05);
        }
        assert!(car.speed > 8.0);
        assert!(car.position.z > 5.0);
        for _ in 0..40 {
            car.step(0.0, 1.0, 0.0, 0.05);
        }
        assert!(car.speed < 0.5);
    }
}
