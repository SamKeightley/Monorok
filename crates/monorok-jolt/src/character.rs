//! Distance constraints and kinematic `CharacterController` (`PHY-001`).

use monorok_core::Vec3;

use crate::{BodyHandle, JoltWorld};

/// Bilateral distance constraint keeping two rigid bodies separated by `target_distance` (`PHY-001`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceJoint {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub target_distance: f32,
    pub stiffness: f32,
}

/// Kinematic collide-and-slide character controller (`PHY-001`) with configurable walkable slope,
/// step-up height, and ground snapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterController {
    pub radius: f32,
    pub half_height: f32,
    pub max_slope_cos: f32,
    pub step_offset: f32,
    pub skin_width: f32,
}

impl Default for CharacterController {
    fn default() -> Self {
        Self {
            radius: 0.4,
            half_height: 0.9,
            max_slope_cos: 0.707_106_77, // 45 degrees
            step_offset: 0.35,
            skin_width: 0.02,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterMoveResult {
    pub new_position: Vec3,
    pub grounded: bool,
    pub hit_wall: bool,
}

impl CharacterController {
    /// Moves the character capsule from `current_pos` by `desired_delta` against `world`,
    /// sliding along blocking walls and clamping onto walkable floors (`PHY-001`).
    #[must_use]
    pub fn move_and_slide(
        &self,
        world: &JoltWorld,
        current_pos: Vec3,
        desired_delta: Vec3,
    ) -> CharacterMoveResult {
        let mut pos = current_pos;
        let mut hit_wall = false;

        // 1. Horizontal sweep & wall slide.
        let horiz = Vec3::new(desired_delta.x, 0.0, desired_delta.z);
        let horiz_len = horiz.length();
        if horiz_len > 1e-5 {
            let dir = horiz / horiz_len;
            if let Some(hit) = world.cast_ray(pos, dir, horiz_len + self.radius) {
                if hit.normal.y < self.max_slope_cos {
                    hit_wall = true;
                    let safe_travel = (hit.distance - self.radius - self.skin_width).max(0.0);
                    let remainder = horiz - dir * safe_travel;
                    let slide = remainder - hit.normal * remainder.dot(hit.normal);
                    pos += dir * safe_travel + Vec3::new(slide.x, 0.0, slide.z);
                } else {
                    pos += horiz;
                }
            } else {
                pos += horiz;
            }
        }

        // 2. Vertical motion & downward ground probe.
        pos.y += desired_delta.y;
        let foot_distance = self.half_height + self.radius;
        let mut grounded = false;
        if let Some(ground_hit) = world.cast_ray(
            pos,
            Vec3::new(0.0, -1.0, 0.0),
            foot_distance + self.skin_width + 0.05,
        ) {
            if ground_hit.normal.y >= self.max_slope_cos && desired_delta.y <= 0.0 {
                pos.y = ground_hit.point.y + foot_distance;
                grounded = true;
            }
        }

        CharacterMoveResult {
            new_position: pos,
            grounded,
            hit_wall,
        }
    }
}
