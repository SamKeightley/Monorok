//! Continuous Collision Detection (`CCD`) time-of-impact sweeps and SIMD-batched symplectic
//! substep integration (`PHY-003`, `PHY-005`).

use monorok_core::{F32x8, Vec3, Vec3x8};

use crate::dynamics6dof::{
    integrate_orientation, world_inv_inertia_tensor, CollisionLayers, SpatialQueryFilter,
};
use crate::types::{Aabb, BodyHandle, ColliderShape, RigidBodyState};
use crate::PhysicsWorld;

impl PhysicsWorld {
    #[inline]
    fn inflate_primitive_for_ccd(shape: ColliderShape, core_radius: f32) -> Option<ColliderShape> {
        let r_ext = Vec3::splat(core_radius);
        match shape {
            ColliderShape::Box { half_extents } => Some(ColliderShape::Box {
                half_extents: half_extents + r_ext,
            }),
            ColliderShape::Sphere { radius } => Some(ColliderShape::Sphere {
                radius: radius + core_radius,
            }),
            ColliderShape::Capsule {
                radius,
                half_height,
            } => Some(ColliderShape::Capsule {
                radius: radius + core_radius,
                half_height,
            }),
            ColliderShape::Cylinder {
                radius,
                half_height,
            } => Some(ColliderShape::Cylinder {
                radius: radius + core_radius,
                half_height: half_height + core_radius,
            }),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn sweep_ccd_toi(
        &self,
        self_handle: BodyHandle,
        start_pos: Vec3,
        core_radius: f32,
        vel_a: Vec3,
        sub_dt: f32,
        max_other_step: f32,
        layers: CollisionLayers,
    ) -> Option<f32> {
        let step_vec = vel_a * sub_dt;
        let step_len = step_vec.length();
        if step_len <= 1e-5 {
            return None;
        }
        let step_dir = step_vec / step_len;
        let mut best_frac: Option<f32> = None;
        let r_ext = Vec3::splat(core_radius);

        // Static broadphase sweep uses `step_len`; dynamic broadphase expands by `max_other_step`
        // so fast head-on dynamic-vs-dynamic pairs are never missed.
        let mut test_other = |other_h: BodyHandle, other: &RigidBodyState| {
            if other_h == self_handle
                || other.is_sensor
                || !layers.interacts_with(other.layers)
                || self.is_collision_pair_disabled(self_handle, other_h)
            {
                return;
            }
            let rel_step = if other.inv_mass > 0.0 && !other.sleeping {
                (vel_a - other.velocity) * sub_dt
            } else {
                step_vec
            };
            let rel_len = rel_step.length();
            if rel_len <= 1e-5 {
                return;
            }
            let rel_dir = rel_step / rel_len;
            let limit_frac = best_frac.unwrap_or(1.0);
            let limit_dist = rel_len * limit_frac;
            let hit_t = if let Some(inflated) =
                Self::inflate_primitive_for_ccd(other.shape, core_radius)
            {
                self.cast_ray_shape_full(
                    start_pos,
                    rel_dir,
                    limit_dist,
                    inflated,
                    other.position,
                    other.orientation,
                )
                .map(|(t, _)| t)
            } else if let ColliderShape::Compound { compound_id } = other.shape {
                self.compounds.get(compound_id as usize).and_then(|comp| {
                    let mut best_sub: Option<f32> = None;
                    for sub in &comp.children {
                        let child_pos = other.position + (other.orientation * sub.local_position);
                        let child_rot = (other.orientation * sub.local_rotation).normalize();
                        let sub_lim = best_sub.unwrap_or(limit_dist);
                        let inflated = Self::inflate_primitive_for_ccd(sub.shape, core_radius)
                            .unwrap_or(sub.shape);
                        if let Some((t, _)) = self.cast_ray_shape_full(
                            start_pos, rel_dir, sub_lim, inflated, child_pos, child_rot,
                        ) {
                            best_sub = Some(t);
                        }
                    }
                    best_sub
                })
            } else {
                self.cast_ray_shape_full(
                    start_pos,
                    rel_dir,
                    limit_dist + core_radius,
                    other.shape,
                    other.position,
                    other.orientation,
                )
                .map(|(t, _)| (t - core_radius).max(0.0))
            };
            if let Some(t) = hit_t {
                let frac = (t / rel_len).clamp(0.0, 1.0);
                if frac <= limit_frac {
                    best_frac = Some(frac);
                }
            }
        };

        if self.non_moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass == 0.0 {
                    test_other(h, b);
                }
            }
        } else {
            self.non_moving_broadphase.visit_swept_aabb(
                start_pos,
                step_dir,
                r_ext,
                step_len,
                |h| {
                    if let Some(b) = self.bodies.get(h) {
                        test_other(h, b);
                    }
                },
            );
        }
        let dyn_ext = r_ext + Vec3::splat(max_other_step);
        if self.moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass > 0.0 {
                    test_other(h, b);
                }
            }
        } else {
            self.moving_broadphase
                .visit_swept_aabb(start_pos, step_dir, dyn_ext, step_len, |h| {
                    if let Some(b) = self.bodies.get(h) {
                        test_other(h, b);
                    }
                });
        }
        best_frac.map(|frac| frac * step_len)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn integrate_substep(&mut self, sub_dt: f32) {
        // Hoist deterministic rational angular damping (`~0.998` per 60 Hz step, zero `libm::powf`)
        // once per substep, and keep broadphase coherent across substeps when any CCD body is active.
        let ang_damp = 1.0 / (1.0 + 0.12012 * sub_dt.max(0.0));
        let mut any_ccd = false;
        let mut max_other_step = 0.0_f32;
        for &h in &self.handles_scratch {
            if let Some(b) = self.bodies.get(h) {
                if b.inv_mass > 0.0 && !b.sleeping {
                    if b.ccd_enabled {
                        any_ccd = true;
                    }
                    let v_est = (b.velocity
                        + (self.gravity * b.gravity_scale + b.external_force * b.inv_mass)
                            * sub_dt)
                        .length()
                        * sub_dt;
                    if v_est > max_other_step {
                        max_other_step = v_est;
                    }
                }
            }
        }
        if any_ccd && (self.non_moving_dirty || self.moving_dirty) {
            self.rebuild_broadphase();
        }

        // Vectorized 8-wide (`Vec3x8`) symplectic Euler velocity + position integration for awake
        // non-CCD dynamic bodies, preserving exact scalar fallback for CCD & tail bodies.
        let grav8 = Vec3x8::splat(self.gravity);
        let dt8 = F32x8::splat(sub_dt);
        let ang_damp8 = F32x8::splat(ang_damp);
        let mut simd_handles = [BodyHandle {
            index: 0,
            generation: 0,
        }; 8];
        let mut simd_len = 0usize;

        let flush_simd8 = |bodies: &mut monorok_core::Arena<RigidBodyState>,
                           handles: &[BodyHandle; 8]| {
            let mut st = [None; 8];
            for lane in 0..8 {
                st[lane] = bodies.get(handles[lane]).copied();
            }
            let (
                Some(mut b0),
                Some(mut b1),
                Some(mut b2),
                Some(mut b3),
                Some(mut b4),
                Some(mut b5),
                Some(mut b6),
                Some(mut b7),
            ) = (st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7])
            else {
                return;
            };
            let pos8 = Vec3x8::from_aos(&[
                b0.position,
                b1.position,
                b2.position,
                b3.position,
                b4.position,
                b5.position,
                b6.position,
                b7.position,
            ]);
            let vel8 = Vec3x8::from_aos(&[
                b0.velocity,
                b1.velocity,
                b2.velocity,
                b3.velocity,
                b4.velocity,
                b5.velocity,
                b6.velocity,
                b7.velocity,
            ]);
            let force8 = Vec3x8::from_aos(&[
                b0.external_force,
                b1.external_force,
                b2.external_force,
                b3.external_force,
                b4.external_force,
                b5.external_force,
                b6.external_force,
                b7.external_force,
            ]);
            let gscale8 = F32x8::new(
                b0.gravity_scale,
                b1.gravity_scale,
                b2.gravity_scale,
                b3.gravity_scale,
                b4.gravity_scale,
                b5.gravity_scale,
                b6.gravity_scale,
                b7.gravity_scale,
            );
            let invm8 = F32x8::new(
                b0.inv_mass,
                b1.inv_mass,
                b2.inv_mass,
                b3.inv_mass,
                b4.inv_mass,
                b5.inv_mass,
                b6.inv_mass,
                b7.inv_mass,
            );
            let lin_acc8 = grav8.mul_scalar(gscale8) + force8.mul_scalar(invm8);
            let mut next_vel = vel8.mul_add_scalar(lin_acc8, dt8).to_aos();
            let bs = [
                &mut b0, &mut b1, &mut b2, &mut b3, &mut b4, &mut b5, &mut b6, &mut b7,
            ];
            for lane in 0..8 {
                if bs[lane].locked_axes.0 != 0 {
                    next_vel[lane] = bs[lane].locked_axes.filter_linear(next_vel[lane]);
                }
            }
            let next_pos = pos8
                .mul_add_scalar(Vec3x8::from_aos(&next_vel), dt8)
                .to_aos();
            let mut ang_acc = [Vec3::ZERO; 8];
            for lane in 0..8 {
                let b = &*bs[lane];
                if b.external_torque != Vec3::ZERO {
                    let iw = world_inv_inertia_tensor(b.orientation, b.inv_inertia_local);
                    ang_acc[lane] = iw.mul_vec3(b.external_torque);
                }
            }
            let ang_vel8 = Vec3x8::from_aos(&[
                bs[0].angular_velocity,
                bs[1].angular_velocity,
                bs[2].angular_velocity,
                bs[3].angular_velocity,
                bs[4].angular_velocity,
                bs[5].angular_velocity,
                bs[6].angular_velocity,
                bs[7].angular_velocity,
            ]);
            let next_ang = ang_vel8
                .mul_add_scalar(Vec3x8::from_aos(&ang_acc), dt8)
                .mul_scalar(ang_damp8)
                .to_aos();
            for lane in 0..8 {
                let b = &mut *bs[lane];
                b.velocity = next_vel[lane];
                b.position = next_pos[lane];
                b.angular_velocity = if b.locked_axes.0 != 0 {
                    b.locked_axes.filter_angular(next_ang[lane])
                } else {
                    next_ang[lane]
                };
                b.orientation = integrate_orientation(b.orientation, b.angular_velocity, sub_dt);
                if let Some(slot) = bodies.get_mut(handles[lane]) {
                    *slot = *b;
                }
            }
        };

        let integrate_scalar_non_ccd = |bodies: &mut monorok_core::Arena<RigidBodyState>,
                                        gravity: Vec3,
                                        h: BodyHandle| {
            let Some(mut body) = bodies.get(h).copied() else {
                return;
            };
            let lin_acc = gravity * body.gravity_scale + body.external_force * body.inv_mass;
            body.velocity = body
                .locked_axes
                .filter_linear(body.velocity + lin_acc * sub_dt);
            body.position += body.velocity * sub_dt;
            let ang_acc = if body.external_torque == Vec3::ZERO {
                Vec3::ZERO
            } else {
                let i_world = world_inv_inertia_tensor(body.orientation, body.inv_inertia_local);
                i_world.mul_vec3(body.external_torque)
            };
            body.angular_velocity = body
                .locked_axes
                .filter_angular((body.angular_velocity + ang_acc * sub_dt) * ang_damp);
            body.orientation =
                integrate_orientation(body.orientation, body.angular_velocity, sub_dt);
            if let Some(slot) = bodies.get_mut(h) {
                *slot = body;
            }
        };

        for idx in 0..self.handles_scratch.len() {
            let h = self.handles_scratch[idx];
            let Some(mut body) = self.bodies.get(h).copied() else {
                continue;
            };
            if body.inv_mass <= 0.0 || body.sleeping {
                continue;
            }
            if !body.ccd_enabled {
                simd_handles[simd_len] = h;
                simd_len += 1;
                if simd_len == 8 {
                    flush_simd8(&mut self.bodies, &simd_handles);
                    simd_len = 0;
                }
                continue;
            }

            // Flush any queued non-CCD bodies before evaluating CCD so swept poses stay up to date.
            for &pending_h in &simd_handles[..simd_len] {
                integrate_scalar_non_ccd(&mut self.bodies, self.gravity, pending_h);
            }
            simd_len = 0;

            let start_pos = body.position;
            let lin_acc = self.gravity * body.gravity_scale + body.external_force * body.inv_mass;
            body.velocity = body
                .locked_axes
                .filter_linear(body.velocity + lin_acc * sub_dt);
            let step_vec = body.velocity * sub_dt;
            let step_len = step_vec.length();
            let core_r = self.shape_ccd_core_radius(body.shape);

            if step_len > core_r * 0.5 && step_len > 1e-5 {
                let dir = step_vec / step_len;
                if let Some(toi) = self.sweep_ccd_toi(
                    h,
                    start_pos,
                    core_r * 0.85,
                    body.velocity,
                    sub_dt,
                    max_other_step,
                    body.layers,
                ) {
                    // Place slightly inside contact skin so `collect_manifolds` generates normal/friction!
                    body.position = start_pos + dir * (toi + core_r * 0.20).min(step_len);
                } else {
                    body.position += step_vec;
                }
            } else {
                body.position += step_vec;
            }

            let ang_acc = if body.external_torque == Vec3::ZERO {
                Vec3::ZERO
            } else {
                let i_world = world_inv_inertia_tensor(body.orientation, body.inv_inertia_local);
                i_world.mul_vec3(body.external_torque)
            };
            body.angular_velocity = body
                .locked_axes
                .filter_angular((body.angular_velocity + ang_acc * sub_dt) * ang_damp);
            let max_r = self.shape_bounding_radius(body.shape);
            let ang_arc = body.angular_velocity.length() * max_r * sub_dt;
            if ang_arc > core_r * 0.5 && max_r > 1e-4 {
                let steps = ((ang_arc / (core_r * 0.45).max(0.02)).ceil() as usize).clamp(2, 16);
                let query_box = Aabb::from_center_extents(body.position, Vec3::splat(max_r + 0.1));
                let filter = SpatialQueryFilter {
                    mask: body.layers.memberships | body.layers.filters,
                    excluded: Some(h),
                    exclude_sensors: true,
                };
                // Gather candidate neighbors ONCE via coherent BVH instead of scanning up to 16 times!
                let mut candidates = std::mem::take(&mut self.depen_candidates_scratch);
                candidates.clear();
                self.visit_aabb_intersections(query_box, filter, |oh| {
                    if !self.is_collision_pair_disabled(h, oh)
                        && self.bodies.get(oh).is_some_and(|ob| {
                            !ob.is_sensor && body.layers.interacts_with(ob.layers)
                        })
                    {
                        candidates.push(oh);
                    }
                });
                let step_dt = sub_dt / (steps as f32);
                let mut orient = body.orientation;
                for _ in 0..steps {
                    let next_q = integrate_orientation(orient, body.angular_velocity, step_dt);
                    let mut hit_handle: Option<BodyHandle> = None;
                    for &oh in &candidates {
                        if let Some(ob) = self.bodies.get(oh) {
                            if self
                                .collide_shapes_full(
                                    body.shape,
                                    body.position,
                                    next_q,
                                    ob.shape,
                                    ob.position,
                                    ob.orientation,
                                )
                                .is_some()
                            {
                                hit_handle = Some(oh);
                                break;
                            }
                        }
                    }
                    if let Some(oh) = hit_handle {
                        // Rotational TOI: keep a pose just inside the first overlap, the way
                        // linear CCD stops inside the contact skin instead of tunneling through.
                        let mut lo = 0.0f32;
                        let mut hi = 1.0f32;
                        if let Some(ob) = self.bodies.get(oh).copied() {
                            for _ in 0..8 {
                                let mid = f32::midpoint(lo, hi);
                                let q = integrate_orientation(
                                    orient,
                                    body.angular_velocity,
                                    step_dt * mid,
                                );
                                let overlaps = self
                                    .collide_shapes_full(
                                        body.shape,
                                        body.position,
                                        q,
                                        ob.shape,
                                        ob.position,
                                        ob.orientation,
                                    )
                                    .is_some();
                                if overlaps {
                                    hi = mid;
                                } else {
                                    lo = mid;
                                }
                            }
                        }
                        let advance = (hi + 0.08).min(1.0);
                        orient =
                            integrate_orientation(orient, body.angular_velocity, step_dt * advance);
                        break;
                    }
                    orient = next_q;
                }
                self.depen_candidates_scratch = candidates;
                body.orientation = orient;
            } else {
                body.orientation =
                    integrate_orientation(body.orientation, body.angular_velocity, sub_dt);
            }

            if let Some(slot) = self.bodies.get_mut(h) {
                *slot = body;
            }
        }
        for &pending_h in &simd_handles[..simd_len] {
            integrate_scalar_non_ccd(&mut self.bodies, self.gravity, pending_h);
        }
        self.moving_dirty = true;
    }
}
