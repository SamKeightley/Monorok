//! Distance constraints and capsule-sweeping kinematic `CharacterController` (`PHY-001`) with
//! walkable slope limits, stair step-up (`step_offset`), and moving-platform velocity inheritance.

use monorok_core::Vec3;

use crate::{BodyHandle, ColliderShape, PhysicsWorld, SpatialQueryFilter};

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
        world: &PhysicsWorld,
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
        world: &PhysicsWorld,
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

        // 1. Horizontal capsule sweep, stair step-up (`step_offset`), and multi-pass wall slide (up to 3 passes).
        let mut remaining = Vec3::new(desired_delta.x, 0.0, desired_delta.z);
        let mut prev_wall_normal: Option<Vec3> = None;
        for pass in 0..3 {
            let rem_len = remaining.length();
            if rem_len <= 1e-5 {
                break;
            }
            let dir = remaining / rem_len;
            // Extend probe by `skin_width * 1.5` to compensate for `sweep_capsule` radial shrink,
            // ensuring stair step-up triggers even on high-FPS (`> 240 Hz`) sub-skin micro-steps!
            let probe_horiz = rem_len + self.skin_width * 1.5;
            let Some(hit) = world.cast_shape_filtered(pos, sweep_capsule, dir, probe_horiz, filter)
            else {
                pos += remaining;
                break;
            };
            if hit.distance > rem_len + self.skin_width * 1.05 {
                pos += remaining;
                break;
            }
            if hit.normal.y >= self.max_slope_cos {
                // Walkable slope: advance to the slope and project remaining horizontal motion
                // upward along the slope plane (`n.x * dx + n.y * dy + n.z * dz = 0`).
                let travel = crate::safe_clamp(hit.distance - self.skin_width, 0.0, rem_len);
                pos += dir * travel;
                let leftover = remaining - dir * travel;
                let rise = (-(hit.normal.x * leftover.x + hit.normal.z * leftover.z)
                    / hit.normal.y.max(self.max_slope_cos))
                .max(0.0);
                let slope_delta = Vec3::new(leftover.x, rise, leftover.z);
                let slope_len = slope_delta.length();
                if slope_len <= 1e-5 {
                    break;
                }
                let slope_dir = slope_delta / slope_len;
                if let Some(sh) =
                    world.cast_shape_filtered(pos, sweep_capsule, slope_dir, slope_len, filter)
                {
                    let safe_s = crate::safe_clamp(sh.distance - self.skin_width, 0.0, slope_len);
                    pos += slope_dir * safe_s;
                    if sh.normal.y < self.max_slope_cos {
                        hit_wall = true;
                        let rem_horiz = Vec3::new(
                            slope_delta.x - slope_dir.x * safe_s,
                            0.0,
                            slope_delta.z - slope_dir.z * safe_s,
                        );
                        let wall_n_h = Vec3::new(sh.normal.x, 0.0, sh.normal.z).normalize_or_zero();
                        let slide_n = if wall_n_h == Vec3::ZERO {
                            sh.normal
                        } else {
                            wall_n_h
                        };
                        let mut slide = rem_horiz - slide_n * rem_horiz.dot(slide_n);
                        slide.y = 0.0;
                        if let Some(prev_n) = prev_wall_normal {
                            if slide.dot(prev_n) < 0.0 {
                                break;
                            }
                        }
                        prev_wall_normal = Some(slide_n);
                        remaining = slide;
                        continue;
                    }
                    break;
                }
                pos += slope_delta;
                break;
            }

            // Pass 0: attempt stair step-up if `step_offset > 0` and ceiling above is clear!
            if pass == 0 && self.step_offset > 1e-3 {
                let ceil_clear = world
                    .cast_shape_filtered(pos, sweep_capsule, Vec3::Y, self.step_offset, filter)
                    .is_none();
                if ceil_clear {
                    let raised = pos + Vec3::Y * self.step_offset;
                    let step_fwd_len = (rem_len + self.skin_width * 2.5).max(self.skin_width * 4.0);
                    if world
                        .cast_shape_filtered(raised, sweep_capsule, dir, step_fwd_len, filter)
                        .is_none()
                    {
                        let over_step = raised + dir * step_fwd_len;
                        if let Some(down_hit) = world.cast_shape_filtered(
                            over_step,
                            sweep_capsule,
                            Vec3::NEG_Y,
                            self.step_offset + self.skin_width * 3.0,
                            filter,
                        ) {
                            // Only count as a real step-up if the landed surface is HIGHER than our current floor!
                            let slope_lift = self.skin_width
                                * (1.0 + 1.0 / down_hit.normal.y.max(self.max_slope_cos));
                            let landed_y = over_step.y - down_hit.distance + slope_lift;
                            if down_hit.normal.y >= self.max_slope_cos && landed_y > pos.y + 0.02 {
                                let step_advance = rem_len.min(step_fwd_len);
                                pos = Vec3::new(
                                    pos.x + dir.x * step_advance,
                                    landed_y,
                                    pos.z + dir.z * step_advance,
                                );
                                stepped_up = true;
                                break;
                            }
                        }
                    }
                }
            }

            hit_wall = true;
            let safe_travel = crate::safe_clamp(hit.distance - self.skin_width, 0.0, rem_len);
            pos += dir * safe_travel;
            let leftover = remaining - dir * safe_travel;
            let wall_n_h = Vec3::new(hit.normal.x, 0.0, hit.normal.z).normalize_or_zero();
            let slide_n = if wall_n_h == Vec3::ZERO {
                hit.normal
            } else {
                wall_n_h
            };
            let mut slide = leftover - slide_n * leftover.dot(slide_n);
            slide.y = 0.0;
            // Corner crease guard: stop cleanly instead of oscillating back into a previous wall.
            if let Some(prev_n) = prev_wall_normal {
                if slide.dot(prev_n) < 0.0 {
                    break;
                }
            }
            prev_wall_normal = Some(slide_n);
            remaining = slide;
        }

        // 2. Vertical motion & swept downward ground probe + moving platform velocity lookup.
        let foot_distance = self.half_height + self.radius;
        let mut grounded = stepped_up;
        let mut ground_body = None;
        let mut ground_velocity = Vec3::ZERO;

        if desired_delta.y > 1e-5 {
            if let Some(ceil_hit) =
                world.cast_shape_filtered(pos, sweep_capsule, Vec3::Y, desired_delta.y, filter)
            {
                pos.y += (ceil_hit.distance - self.skin_width).max(0.0);
            } else {
                pos.y += desired_delta.y;
            }
        } else if stepped_up {
            // Step 1 already swept `sweep_capsule` onto the step top; preserve `pos.y` and record ground body!
            grounded = true;
            if let Some(step_ground) = world.cast_shape_filtered(
                pos + Vec3::Y * 0.15,
                sweep_capsule,
                Vec3::NEG_Y,
                0.25 + self.skin_width * 2.0,
                filter,
            ) {
                ground_body = Some(step_ground.body);
                if let Some(b) = world.body(step_ground.body) {
                    ground_velocity = b.velocity;
                }
            }
        } else {
            let down_step = (-desired_delta.y).max(0.0);
            let probe_origin = pos + Vec3::Y * 0.25;
            let probe_dist = 0.25 + down_step + self.skin_width * 2.0 + 0.08;
            if let Some(ground_hit) = world.cast_shape_filtered(
                probe_origin,
                sweep_capsule,
                Vec3::NEG_Y,
                probe_dist,
                filter,
            ) {
                if ground_hit.normal.y >= self.max_slope_cos {
                    let slope_lift =
                        self.skin_width * (1.0 + 1.0 / ground_hit.normal.y.max(self.max_slope_cos));
                    let candidate_y = probe_origin.y - ground_hit.distance + slope_lift;
                    if pos.y + desired_delta.y <= candidate_y + 0.08 {
                        pos.y = candidate_y;
                        grounded = true;
                        ground_body = Some(ground_hit.body);
                        if let Some(b) = world.body(ground_hit.body) {
                            ground_velocity = b.velocity;
                        }
                    } else {
                        pos.y += desired_delta.y;
                    }
                } else {
                    pos.y += desired_delta.y;
                }
            } else {
                // Fallback centerline ray for TriMesh/HeightField slopes where needed:
                let max_slope_extra = self.radius * (1.0 / self.max_slope_cos.max(0.5) - 1.0);
                let ray_dist =
                    0.25 + down_step + foot_distance + max_slope_extra + self.skin_width + 0.08;
                if let Some(ray_hit) =
                    world.cast_ray_filtered(probe_origin, Vec3::NEG_Y, ray_dist, filter)
                {
                    if ray_hit.normal.y >= self.max_slope_cos {
                        let slope_ny = ray_hit.normal.y.max(self.max_slope_cos.max(0.5));
                        let slope_foot_dist = self.half_height + self.radius / slope_ny;
                        let candidate_y = ray_hit.point.y + slope_foot_dist;
                        if pos.y + desired_delta.y <= candidate_y + 0.08 {
                            pos.y = candidate_y;
                            grounded = true;
                            ground_body = Some(ray_hit.body);
                            if let Some(b) = world.body(ray_hit.body) {
                                ground_velocity = b.velocity;
                            }
                        } else {
                            pos.y += desired_delta.y;
                        }
                    } else {
                        pos.y += desired_delta.y;
                    }
                } else {
                    pos.y += desired_delta.y;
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

/// Virtual character controller (`PHY-001`, `PHY-004`):
/// - Downward stair/ramp `stick_to_floor_step_down` preventing airborne micro-bounces on slopes.
/// - Full **rotating + moving platform** point velocity (`v + ω × r`) and yaw rotation delta.
/// - **Dynamic body pushing** (`max_push_force_newtons`) when walking into crates, barrels, or doors.
/// - Ceiling clearance query (`can_stand_up`) for crouch-to-stand transitions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterVirtual {
    pub base: CharacterController,
    pub stick_to_floor_step_down: f32,
    pub max_push_force_newtons: f32,
    pub character_mass_kg: f32,
}

impl Default for CharacterVirtual {
    fn default() -> Self {
        Self {
            base: CharacterController::default(),
            stick_to_floor_step_down: 0.40,
            max_push_force_newtons: 650.0,
            character_mass_kg: 80.0,
        }
    }
}

/// Extended movement telemetry returned by [`CharacterVirtual::extended_update`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterVirtualMoveResult {
    pub new_position: Vec3,
    pub grounded: bool,
    pub hit_wall: bool,
    pub stepped_up: bool,
    pub stuck_to_floor: bool,
    pub ground_body: Option<BodyHandle>,
    /// Linear + rotational (`ω × r`) surface velocity of the supporting platform at the character's feet.
    pub platform_point_velocity: Vec3,
    /// Platform yaw delta (radians around `+Y`) over `dt` for rotating turntables/ships.
    pub platform_yaw_delta_rad: f32,
    pub pushed_body: Option<BodyHandle>,
}

impl CharacterVirtual {
    /// Checks whether resizing the character capsule upward to `standing_half_height` from
    /// `crouched_pos` has unobstructed overhead clearance (`Noolith` crouch/vent system).
    #[must_use]
    pub fn can_stand_up(
        &self,
        world: &PhysicsWorld,
        crouched_pos: Vec3,
        standing_half_height: f32,
        filter: SpatialQueryFilter,
    ) -> bool {
        if !crate::vec3_is_finite(crouched_pos)
            || !standing_half_height.is_finite()
            || !self.base.half_height.is_finite()
            || !self.base.radius.is_finite()
            || !self.base.skin_width.is_finite()
        {
            return false;
        }
        let extra = (standing_half_height - self.base.half_height) * 2.0;
        if extra <= 1e-4 {
            return true;
        }
        let probe = ColliderShape::Sphere {
            radius: (self.base.radius - self.base.skin_width).max(0.05),
        };
        let head_start = crouched_pos + Vec3::Y * self.base.half_height;
        world
            .cast_shape_filtered(head_start, probe, Vec3::Y, extra, filter)
            .is_none()
    }

    /// Executes `CharacterVirtual::ExtendedUpdate`:
    /// 1. Applies dynamic rigid-body push impulses when horizontal motion collides with a dynamic body,
    /// 2. Runs stair step-up + collide-and-slide,
    /// 3. Snaps downward up to `stick_to_floor_step_down` if `was_grounded && desired_delta.y <= 0.0`,
    /// 4. Computes full linear + rotational (`ω × r`) moving-platform velocity!
    #[allow(clippy::too_many_lines)]
    pub fn extended_update(
        &self,
        world: &mut PhysicsWorld,
        current_pos: Vec3,
        desired_delta: Vec3,
        was_grounded: bool,
        dt: f32,
        filter: SpatialQueryFilter,
    ) -> CharacterVirtualMoveResult {
        let mut pushed_body = None;
        let horiz = Vec3::new(desired_delta.x, 0.0, desired_delta.z);
        let horiz_len = horiz.length();

        if horiz_len > 1e-5 && dt > 0.0 && self.max_push_force_newtons > 0.0 {
            let dir = horiz / horiz_len;
            let probe = ColliderShape::Capsule {
                half_height: (self.base.half_height - self.base.skin_width).max(0.05),
                radius: (self.base.radius - self.base.skin_width).max(0.05),
            };
            if let Some(hit) =
                world.cast_shape_filtered(current_pos, probe, dir, horiz_len + 0.04, filter)
            {
                if hit.normal.y < self.base.max_slope_cos {
                    let is_pushable = world.body(hit.body).is_some_and(|b| {
                        b.inv_mass > 1e-5
                            && !b.is_sensor
                            && (b.locked_axes.0 & 0b111_111) != 0b111_111
                    });
                    if is_pushable {
                        let push_dir =
                            Vec3::new(-hit.normal.x, 0.0, -hit.normal.z).normalize_or_zero();
                        let imp_mag = self.max_push_force_newtons * dt;
                        world.apply_impulse_at_point(hit.body, push_dir * imp_mag, hit.point);
                        pushed_body = Some(hit.body);
                    }
                }
            }
        }

        let mv = self
            .base
            .move_and_slide_filtered(world, current_pos, desired_delta, filter);
        let (mut final_pos, depen_pushed) = world.depenetrate_character_capsule_with_slope(
            mv.new_position,
            self.base.half_height,
            self.base.radius,
            self.base.max_slope_cos,
            self.max_push_force_newtons * dt.max(0.0),
            filter,
        );
        if pushed_body.is_none() {
            pushed_body = depen_pushed;
        }
        let mut grounded = mv.grounded;
        let mut stuck_to_floor = false;
        let mut ground_body = mv.ground_body;

        // `StickToFloor`: if previously grounded and not jumping (`desired_delta.y <= 0.0`), sweep
        // the character capsule downward so narrow ledges/stairs match horizontal capsule footprint!
        if !grounded
            && was_grounded
            && desired_delta.y <= 0.0
            && self.stick_to_floor_step_down > 1e-3
        {
            let sweep_capsule = ColliderShape::Capsule {
                half_height: (self.base.half_height - self.base.skin_width).max(0.05),
                radius: (self.base.radius - self.base.skin_width).max(0.05),
            };
            let probe_origin = final_pos + Vec3::Y * 0.05;
            let probe_dist = 0.05 + self.stick_to_floor_step_down + self.base.skin_width * 2.0;
            if let Some(down_hit) = world.cast_shape_filtered(
                probe_origin,
                sweep_capsule,
                Vec3::NEG_Y,
                probe_dist,
                filter,
            ) {
                if down_hit.normal.y >= self.base.max_slope_cos {
                    let slope_lift = self.base.skin_width
                        * (1.0 + 1.0 / down_hit.normal.y.max(self.base.max_slope_cos));
                    let target_y = probe_origin.y - down_hit.distance + slope_lift;
                    if target_y <= final_pos.y + self.base.skin_width {
                        final_pos.y = target_y;
                        grounded = true;
                        stuck_to_floor = true;
                        ground_body = Some(down_hit.body);
                    }
                }
            } else {
                let foot_dist = self.base.half_height + self.base.radius;
                let max_slope_extra =
                    self.base.radius * (1.0 / self.base.max_slope_cos.max(0.5) - 1.0);
                let max_probe = foot_dist + max_slope_extra + self.stick_to_floor_step_down;
                if let Some(down_hit) =
                    world.cast_ray_filtered(final_pos, Vec3::NEG_Y, max_probe, filter)
                {
                    if down_hit.normal.y >= self.base.max_slope_cos {
                        let slope_ny = down_hit.normal.y.max(self.base.max_slope_cos.max(0.5));
                        let slope_foot_dist = self.base.half_height + self.base.radius / slope_ny;
                        let target_y = down_hit.point.y + slope_foot_dist;
                        if target_y <= final_pos.y + self.base.skin_width {
                            final_pos.y = target_y;
                            grounded = true;
                            stuck_to_floor = true;
                            ground_body = Some(down_hit.body);
                        }
                    }
                }
            }
        }

        let mut platform_point_velocity = Vec3::ZERO;
        let mut platform_yaw_delta_rad = 0.0;
        if let Some(gb) = ground_body.and_then(|h| world.body(h)) {
            let foot_world = final_pos - Vec3::Y * (self.base.half_height + self.base.radius);
            let r_plat = foot_world - gb.position;
            platform_point_velocity = gb.velocity + gb.angular_velocity.cross(r_plat);
            platform_yaw_delta_rad = gb.angular_velocity.y * dt.max(0.0);
        }

        CharacterVirtualMoveResult {
            new_position: final_pos,
            grounded,
            hit_wall: mv.hit_wall,
            stepped_up: mv.stepped_up,
            stuck_to_floor,
            ground_body,
            platform_point_velocity,
            platform_yaw_delta_rad,
            pushed_body,
        }
    }
}
