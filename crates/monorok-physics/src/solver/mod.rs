//! Deterministic 6-DOF narrowphase manifold collection, connected-component island solving,
//! continuous collision detection (CCD), symplectic integration, contact lifecycle events,
//! and replay state hashing (`PHY-002`..`PHY-005`, `DET-001`..`DET-004`).

mod constraints;
mod integrate;

use monorok_core::{Fnv64Hasher, JobPool, Vec2, Vec3};

use crate::dynamics6dof::{CollisionEvent, Mat3};
use crate::islands::{evaluate_island_sleep, IslandSleepAction};
use crate::narrowphase::{NarrowphaseManifold, NarrowphaseManifoldList};
use crate::types::{BodyHandle, ContactManifold, RigidBodyState, StepTelemetry};
use crate::PhysicsWorld;
/// Contiguous L1-friendly contact job for parallel conflict-free color-batch solving (`0` `unsafe`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ColorBatchContactJob {
    pub(super) local_m_idx: usize,
    pub(super) ia: usize,
    pub(super) ib: usize,
    pub(super) body_a: RigidBodyState,
    pub(super) body_b: RigidBodyState,
    pub(super) i_a: Mat3,
    pub(super) i_b: Mat3,
    pub(super) manifold: ContactManifold,
}

impl PhysicsWorld {
    #[inline]
    fn eval_pair_narrowphase_multi(
        &self,
        ha: BodyHandle,
        hb: BodyHandle,
    ) -> NarrowphaseManifoldList {
        if self.is_collision_pair_disabled(ha, hb) {
            return NarrowphaseManifoldList::new();
        }
        let (Some(&a), Some(&b)) = (self.bodies.get(ha), self.bodies.get(hb)) else {
            return NarrowphaseManifoldList::new();
        };
        if (a.inv_mass == 0.0 && b.inv_mass == 0.0 && !a.is_sensor && !b.is_sensor)
            || !a.layers.interacts_with(b.layers)
            || (a.sleeping && b.sleeping)
        {
            return NarrowphaseManifoldList::new();
        }
        self.collide_shapes_full_multi(
            a.shape,
            a.position,
            a.orientation,
            b.shape,
            b.position,
            b.orientation,
        )
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn commit_narrowphase_hit(
        &mut self,
        ha: BodyHandle,
        hb: BodyHandle,
        mut np: NarrowphaseManifold,
    ) {
        let (Some(&a), Some(&b)) = (self.bodies.get(ha), self.bodies.get(hb)) else {
            return;
        };
        self.curr_contacts.push((ha, hb));
        if a.is_sensor || b.is_sensor || (a.sleeping && b.sleeping) {
            return;
        }

        let max_pen_init = np.penetrations[..np.point_count]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let awake_partner = (a.inv_mass > 0.0 && !a.sleeping) || (b.inv_mass > 0.0 && !b.sleeping);
        if (b.velocity - a.velocity).length_sq() > 0.04 || max_pen_init > 0.008 || awake_partner {
            for handle in [ha, hb] {
                if let Some(body) = self.bodies.get_mut(handle) {
                    if body.inv_mass > 0.0 {
                        body.sleeping = false;
                        body.sleep_frames = 0;
                    }
                }
            }
        }

        let e = a.restitution.min(b.restitution);
        let mut normal_impulses = [0.0_f32; 4];
        let mut tangent_impulses = [Vec2::ZERO; 4];
        let mut restitution_bias = [0.0_f32; 4];
        let cached = self.lookup_warm_manifold(ha, hb, np.normal);

        let normal_aligned = cached.is_some_and(|cm| cm.normal.dot(np.normal) > 0.92);
        let mut matched_cached = [false; 4];

        for k in 0..np.point_count {
            let pt = np.points[k];
            let r_a = pt - a.position;
            let r_b = pt - b.position;
            let rv = (b.velocity + b.angular_velocity.cross(r_b))
                - (a.velocity + a.angular_velocity.cross(r_a));
            let vn = rv.dot(np.normal);
            if vn < -1.0 {
                restitution_bias[k] = -e * vn;
            }
            if let Some(cm) = cached {
                for (ci, cp) in cm.points.iter().enumerate().take(usize::from(cm.count)) {
                    if matched_cached[ci] {
                        continue;
                    }
                    let world_a = a.position + a.orientation * cp.local_a;
                    let world_b = b.position + b.orientation * cp.local_b;
                    let reproj_mid = (world_a + world_b) * 0.5;
                    let world_match = (cp.point - pt).length_sq() < 0.0064;
                    let local_match = normal_aligned && (reproj_mid - pt).length_sq() < 0.0081;
                    if world_match || local_match {
                        normal_impulses[k] = cp.normal_impulse * 0.85;
                        tangent_impulses[k] = cp.tangent_impulse * 0.85;
                        matched_cached[ci] = true;
                        self.persistent_manifold_hits += 1;
                        break;
                    }
                }
            }
        }

        // Persistent Manifold Support Retention: if micro-tilt temporarily clipped `< 4` points on a
        // resting stack, retain unmatched local-space anchors still within `6 mm` skin & `2 cm` tangential drift.
        if normal_aligned && np.point_count < 4 {
            if let Some(cm) = cached {
                for (ci, cp) in cm.points.iter().enumerate().take(usize::from(cm.count)) {
                    if np.point_count >= 4 {
                        break;
                    }
                    if matched_cached[ci] || cp.normal_impulse <= 1e-4 {
                        continue;
                    }
                    let world_a = a.position + a.orientation * cp.local_a;
                    let world_b = b.position + b.orientation * cp.local_b;
                    let drift = world_b - world_a;
                    let normal_delta = drift.dot(np.normal);
                    let tangent_drift_sq = (drift - np.normal * normal_delta).length_sq();
                    if (-0.020..=0.006).contains(&normal_delta) && tangent_drift_sq <= 0.0004 {
                        let reproj_pt = (world_a + world_b) * 0.5;
                        let distinct = (0..np.point_count)
                            .all(|ek| (np.points[ek] - reproj_pt).length_sq() > 0.0016);
                        if distinct {
                            let slot = np.point_count;
                            np.points[slot] = reproj_pt;
                            np.penetrations[slot] = (-normal_delta).max(0.0);
                            normal_impulses[slot] = cp.normal_impulse * 0.80;
                            tangent_impulses[slot] = cp.tangent_impulse * 0.80;
                            np.point_count += 1;
                            self.persistent_manifold_hits += 1;
                        }
                    }
                }
            }
        }

        let max_pen = np.penetrations[..np.point_count]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let inv_rot_a = a.orientation.conjugate();
        let inv_rot_b = b.orientation.conjugate();
        let mut local_anchors_a = [Vec3::ZERO; 4];
        let mut local_anchors_b = [Vec3::ZERO; 4];
        for k in 0..np.point_count {
            let pt = np.points[k];
            let pen = np.penetrations[k];
            let pt_a = pt + np.normal * (pen * 0.5);
            let pt_b = pt - np.normal * (pen * 0.5);
            local_anchors_a[k] = inv_rot_a * (pt_a - a.position);
            local_anchors_b[k] = inv_rot_b * (pt_b - b.position);
        }
        let manifold = ContactManifold {
            body_a: ha,
            body_b: hb,
            normal: np.normal,
            penetration: max_pen,
            contact_point: np.points[0],
            points: np.points,
            penetrations: np.penetrations,
            local_anchors_a,
            local_anchors_b,
            normal_impulses,
            tangent_impulses,
            restitution_bias,
            point_count: np.point_count as u8,
        };

        // Defer `apply_manifold_warmstart` to the start of each island solve so all manifolds on
        // the same body compute `restitution_bias` from unmodified post-integration velocities.
        self.manifolds_scratch.push(manifold);
    }

    fn collect_manifolds(&mut self, pool: Option<&JobPool>) {
        self.rebuild_broadphase();
        self.moving_broadphase
            .query_overlapping_pairs_unsorted(&mut self.pairs_scratch);
        self.moving_broadphase
            .append_overlapping_pairs_against(&self.non_moving_broadphase, &mut self.pairs_scratch);
        self.pairs_scratch.sort_unstable_by(|(a0, a1), (b0, b1)| {
            a0.index
                .cmp(&b0.index)
                .then_with(|| a0.generation.cmp(&b0.generation))
                .then_with(|| a1.index.cmp(&b1.index))
                .then_with(|| a1.generation.cmp(&b1.generation))
        });
        self.pairs_scratch.dedup();
        self.manifolds_scratch.clear();

        let pair_count = self.pairs_scratch.len();
        // Keep small/medium scenes (< 128 broadphase pairs) inline on L1 cache.
        if pair_count >= 128 {
            if let Some(job_pool) = pool.filter(|p| p.worker_count() > 1) {
                let chunk_size = pair_count
                    .div_ceil((job_pool.worker_count() * 2).max(4))
                    .max(1);
                let mut hits = std::mem::take(&mut self.narrowphase_hits_scratch);
                job_pool.parallel_map_into_deterministic(
                    &self.pairs_scratch,
                    chunk_size,
                    &mut hits,
                    |_, &(ha, hb)| self.eval_pair_narrowphase_multi(ha, hb),
                );
                for (p_idx, list) in hits.iter().copied().enumerate() {
                    if !list.is_empty() {
                        let (ha, hb) = self.pairs_scratch[p_idx];
                        for &np in list.as_slice() {
                            self.commit_narrowphase_hit(ha, hb, np);
                        }
                    }
                }
                self.narrowphase_hits_scratch = hits;
                return;
            }
        }
        for p_idx in 0..pair_count {
            let (ha, hb) = self.pairs_scratch[p_idx];
            let list = self.eval_pair_narrowphase_multi(ha, hb);
            for &np in list.as_slice() {
                self.commit_narrowphase_hit(ha, hb, np);
            }
        }
    }

    fn refresh_islands_in_place(&mut self) -> usize {
        self.dynamic_handles_scratch.clear();
        for &h in &self.handles_scratch {
            if self.bodies.get(h).is_some_and(|b| b.inv_mass > 0.0) {
                self.dynamic_handles_scratch.push(h);
            }
        }
        let bodies_ref = &self.bodies;
        let islands = self.island_builder.build_islands_in_place(
            &self.dynamic_handles_scratch,
            |h| bodies_ref.get(h).is_some_and(|b| b.inv_mass > 0.0),
            &self.manifolds_scratch,
            &self.constraints,
        );
        self.last_island_count = islands.len() as u32;
        islands.len()
    }

    fn emit_contact_lifecycle_events(&mut self) {
        self.events.clear();
        self.curr_contacts.sort_by(|a, b| {
            a.0.index
                .cmp(&b.0.index)
                .then_with(|| a.0.generation.cmp(&b.0.generation))
                .then_with(|| a.1.index.cmp(&b.1.index))
                .then_with(|| a.1.generation.cmp(&b.1.generation))
        });
        self.curr_contacts.dedup();

        let cmp_pair = |a: &(BodyHandle, BodyHandle), b: &(BodyHandle, BodyHandle)| {
            a.0.index
                .cmp(&b.0.index)
                .then_with(|| a.0.generation.cmp(&b.0.generation))
                .then_with(|| a.1.index.cmp(&b.1.index))
                .then_with(|| a.1.generation.cmp(&b.1.generation))
        };

        let mut i = 0usize;
        let mut j = 0usize;
        while i < self.curr_contacts.len() && j < self.prev_contacts.len() {
            let ca = self.curr_contacts[i];
            let pa = self.prev_contacts[j];
            match cmp_pair(&ca, &pa) {
                std::cmp::Ordering::Equal => {
                    self.events.push(CollisionEvent::Persisting(ca.0, ca.1));
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    self.events.push(CollisionEvent::Started(ca.0, ca.1));
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    self.events.push(CollisionEvent::Ended(pa.0, pa.1));
                    j += 1;
                }
            }
        }
        while i < self.curr_contacts.len() {
            let ca = self.curr_contacts[i];
            self.events.push(CollisionEvent::Started(ca.0, ca.1));
            i += 1;
        }
        while j < self.prev_contacts.len() {
            let pa = self.prev_contacts[j];
            self.events.push(CollisionEvent::Ended(pa.0, pa.1));
            j += 1;
        }
        std::mem::swap(&mut self.prev_contacts, &mut self.curr_contacts);
    }

    /// Advances the physics world by one fixed timestep `dt` across `self.substeps` sub-steps.
    pub fn step_deterministic(&mut self, dt: f32) -> StepTelemetry {
        self.step_internal(dt, None)
    }

    /// Advances the physics world deterministically while solving independent [`crate::SimulationIsland`]s
    /// in parallel across `pool` worker threads (`DET-004`, per-island job graph).
    pub fn step_deterministic_parallel(&mut self, pool: &JobPool, dt: f32) -> StepTelemetry {
        self.step_internal(dt, Some(pool))
    }

    #[allow(clippy::too_many_lines)]
    fn step_internal(&mut self, dt: f32, pool: Option<&JobPool>) -> StepTelemetry {
        if !dt.is_finite() || dt <= 0.0 {
            let mut active_bodies = 0;
            let mut sleeping_bodies = 0;
            for (_, body) in self.bodies.iter() {
                if body.inv_mass > 0.0 {
                    if body.sleeping {
                        sleeping_bodies += 1;
                    } else {
                        active_bodies += 1;
                    }
                }
            }
            let state_hash = if self.compute_state_hash {
                self.state_hash()
            } else {
                0
            };
            return StepTelemetry {
                frame: self.frame,
                active_bodies,
                sleeping_bodies,
                contacts_solved: 0,
                state_hash,
            };
        }
        self.handles_scratch.clear();
        self.dynamic_handles_scratch.clear();
        for (h, body) in self.bodies.iter_mut() {
            body.prev_position = body.position;
            body.prev_orientation = body.orientation;
            if body.inv_mass > 0.0 {
                self.handles_scratch.push(h);
                self.dynamic_handles_scratch.push(h);
            }
        }
        self.curr_contacts.clear();

        let sub_count = self.substeps.max(1);
        let sub_dt = dt / (sub_count as f32);
        for _ in 0..sub_count {
            self.integrate_substep(sub_dt);
            self.collect_manifolds(pool);
            self.solve_velocity_and_position_constraints(sub_dt, pool);
            self.moving_dirty = true;
        }

        // Record O(1) per-body grounded support flags from the final substep's contact manifolds.
        self.grounded_gen = self.grounded_gen.wrapping_add(1);
        if self.grounded_gen == 0 {
            self.grounded_flags.fill(0);
            self.grounded_gen = 1;
        }
        let g_stamp = self.grounded_gen;
        for m in &self.manifolds_scratch {
            if m.normal.y < -0.5 {
                let slot = m.body_a.index as usize;
                if slot >= self.grounded_flags.len() {
                    self.grounded_flags.resize(slot + 1, 0);
                }
                self.grounded_flags[slot] = g_stamp;
            } else if m.normal.y > 0.5 {
                let slot = m.body_b.index as usize;
                if slot >= self.grounded_flags.len() {
                    self.grounded_flags.resize(slot + 1, 0);
                }
                self.grounded_flags[slot] = g_stamp;
            }
        }

        // Keep both `NonMoving` and `Moving` BVHs synchronized with post-NGS body poses so all
        // between-tick raycasts, `sweep_sphere`s, and point queries execute in `O(log N)`!
        self.rebuild_broadphase();

        // Atomic per-island sleep/wake evaluation reusing the already-built final substep islands.
        let sleep_thresh = self.sleep_frames_threshold;
        {
            let final_islands = self.island_builder.islands();
            self.last_island_count = final_islands.len() as u32;
            for isl in final_islands {
                let action = evaluate_island_sleep(isl, 0.004, sleep_thresh, |h| {
                    self.bodies.get(h).copied()
                });
                for &h in &isl.dynamic_bodies {
                    if let Some(body) = self.bodies.get_mut(h) {
                        body.external_force = Vec3::ZERO;
                        body.external_torque = Vec3::ZERO;
                        match action {
                            IslandSleepAction::WakeAll => {
                                body.sleep_frames = 0;
                                body.sleeping = false;
                            }
                            IslandSleepAction::IncrementQuietFrames => {
                                body.sleep_frames = body.sleep_frames.saturating_add(1);
                            }
                            IslandSleepAction::PutIslandToSleep => {
                                body.sleep_frames = sleep_thresh;
                                body.sleeping = true;
                                body.velocity = Vec3::ZERO;
                                body.angular_velocity = Vec3::ZERO;
                            }
                        }
                    }
                }
            }
        }

        let mut active_bodies = 0;
        let mut sleeping_bodies = 0;
        for &h in &self.dynamic_handles_scratch {
            if let Some(body) = self.bodies.get_mut(h) {
                body.external_force = Vec3::ZERO;
                body.external_torque = Vec3::ZERO;
                if body.sleeping {
                    sleeping_bodies += 1;
                } else {
                    active_bodies += 1;
                }
            }
        }

        self.emit_contact_lifecycle_events();
        self.frame += 1;
        let state_hash = if self.compute_state_hash {
            self.state_hash()
        } else {
            0
        };
        StepTelemetry {
            frame: self.frame,
            active_bodies,
            sleeping_bodies,
            contacts_solved: self.manifolds_scratch.len() as u32,
            state_hash,
        }
    }

    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_u64(self.frame);
        for (handle, body) in self.bodies.iter() {
            hasher.write_u32(handle.index);
            hasher.write_u32(handle.generation);
            hasher.write_vec3(body.position);
            hasher.write_quat(body.orientation);
            hasher.write_vec3(body.velocity);
            hasher.write_vec3(body.angular_velocity);
            hasher.write_u32(u32::from(body.sleeping));
        }
        hasher.finish()
    }
}
