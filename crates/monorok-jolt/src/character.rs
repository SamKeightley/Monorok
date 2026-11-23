//! Distance constraints and capsule-sweeping kinematic `CharacterController` (`PHY-001`) with
//! walkable slope limits, stair step-up (`step_offset`), and moving-platform velocity inheritance.

use monorok_core::Vec3;

use crate::{BodyHandle, ColliderShape, JoltWorld, SpatialQueryFilter};

/// Bilateral distance constraint keeping two rigid bodies separated by `target_distance` (`PHY-001`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceJoint {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub target_distance: f32,
    pub stiffness: f32,
}

/// Kinematic collide-and-slide character controller (`PHY-001`) with capsule sweeps, walkable
/// slope clamping, automatic stair step-up, and ground platform tracking.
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
    pub stepped_up: bool,
    pub ground_body: Option<BodyHandle>,
    pub ground_velocity: Vec3,
}

impl CharacterController {
    #[must_use]
    pub const fn capsule_shape(&self) -> ColliderShape {
        ColliderShape::Capsule {
            half_height: self.half_height,
            radius: self.radius,
        }
    }

    /// Moves the character capsule from `current_pos` by `desired_delta` against `world`,
    /// automatically stepping up ledges `<= self.step_offset`, sliding along walls, and snapping
    /// onto walkable floors (`PHY-001`).
    #[must_use]
    pub fn move_and_slide(
        &self,
        world: &JoltWorld,
        current_pos: Vec3,
        desired_delta: Vec3,
    ) -> CharacterMoveResult {
        self.move_and_slide_filtered(
            world,
            current_pos,
            desired_delta,
            SpatialQueryFilter::DEFAULT,
        )
    }

    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn move_and_slide_filtered(
        &self,
        world: &JoltWorld,
        current_pos: Vec3,
        desired_delta: Vec3,
        filter: SpatialQueryFilter,
    ) -> CharacterMoveResult {
        let mut pos = current_pos;
        let mut hit_wall = false;
        let mut stepped_up = false;
        // Shrink query capsule slightly by `skin_width` so resting floor contacts don't snag horizontal sweeps.
        let sweep_capsule = ColliderShape::Capsule {
            half_height: (self.half_height - self.skin_width).max(0.05),
            radius: (self.radius - self.skin_width).max(0.05),
        };

        // 1. Horizontal capsule sweep, stair step-up (`step_offset`), and wall slide.
        let horiz = Vec3::new(desired_delta.x, 0.0, desired_delta.z);
        let horiz_len = horiz.length();
        if horiz_len > 1e-5 {
            let dir = horiz / horiz_len;
            if let Some(hit) = world.cast_shape_filtered(pos, sweep_capsule, dir, horiz_len, filter)
            {
                if hit.normal.y < self.max_slope_cos {
                    // Attempt stair step-up if `step_offset > 0` and ceiling above is clear!
                    let mut climbed = false;
                    if self.step_offset > 1e-3
                        && world
                            .cast_shape_filtered(
                                pos,
                                sweep_capsule,
                                Vec3::Y,
                                self.step_offset,
                                filter,
                            )
                            .is_none()
                    {
                        let raised = pos + Vec3::Y * self.step_offset;
                        if world
                            .cast_shape_filtered(raised, sweep_capsule, dir, horiz_len, filter)
                            .is_none()
                        {
                            let over_step = raised + horiz;
                            if let Some(down_hit) = world.cast_shape_filtered(
                                over_step,
                                sweep_capsule,
                                Vec3::NEG_Y,
                                self.step_offset + self.skin_width * 2.0,
                                filter,
                            ) {
                                if down_hit.normal.y >= self.max_slope_cos {
                                    pos = over_step
                                        + Vec3::NEG_Y
                                            * (down_hit.distance - self.skin_width).max(0.0);
                                    stepped_up = true;
                                    climbed = true;
                                }
                            }
                        }
                    }

                    if !climbed {
                        hit_wall = true;
                        let safe_travel = (hit.distance - self.skin_width).max(0.0);
                        let remainder = horiz - dir * safe_travel;
                        let slide_raw = remainder - hit.normal * remainder.dot(hit.normal);
                        let slide_h = Vec3::new(slide_raw.x, 0.0, slide_raw.z);
                        pos += dir * safe_travel;
                        let slide_len = slide_h.length();
                        if slide_len > 1e-5 {
                            let s_dir = slide_h / slide_len;
                            if let Some(s_hit) = world.cast_shape_filtered(
                                pos,
                                sweep_capsule,
                                s_dir,
                                slide_len,
                                filter,
                            ) {
                                pos += s_dir * (s_hit.distance - self.skin_width).max(0.0);
                            } else {
                                pos += slide_h;
                            }
                        }
                    }
                } else {
                    pos += horiz;
                }
            } else {
                pos += horiz;
            }
        }

        // 2. Vertical motion & downward ground probe + moving platform velocity lookup.
        pos.y += desired_delta.y;
        let foot_distance = self.half_height + self.radius;
        let mut grounded = stepped_up;
        let mut ground_body = None;
        let mut ground_velocity = Vec3::ZERO;

        if let Some(ground_hit) = world.cast_ray_filtered(
            pos,
            Vec3::NEG_Y,
            foot_distance + self.skin_width + 0.08,
            filter,
        ) {
            if ground_hit.normal.y >= self.max_slope_cos && desired_delta.y <= 0.0 {
                pos.y = ground_hit.point.y + foot_distance;
                grounded = true;
                ground_body = Some(ground_hit.body);
                if let Some(b) = world.body(ground_hit.body) {
                    ground_velocity = b.velocity;
                }
            }
        }

        CharacterMoveResult {
            new_position: pos,
            grounded,
            hit_wall,
            stepped_up,
            ground_body,
            ground_velocity,
        }
    }
}
