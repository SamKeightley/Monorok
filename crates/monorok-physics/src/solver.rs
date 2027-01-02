//! Deterministic 6-DOF narrowphase manifold collection, connected-component island solving,
//! continuous collision detection (CCD), symplectic integration, contact lifecycle events,
//! and replay state hashing (`PHY-002`..`PHY-005`, `DET-001`..`DET-004`).

use monorok_core::{Fnv64Hasher, JobPool, Quat, Vec2, Vec3};

use crate::dynamics6dof::{
    apply_manifold_warmstart, decompose_swing_twist, integrate_orientation,
    solve_6dof_contact_impulse, solve_6dof_position_ngs, solve_joint_pair,
    solve_joint_position_ngs, unwrap_continuous_angle, world_inv_inertia_tensor, CollisionEvent,
    CollisionLayers, JointConstraint, JointLambdaState, JointRestFrame, SpatialQueryFilter,
};
use crate::islands::{evaluate_island_sleep, IslandSleepAction};
use crate::narrowphase::{NarrowphaseManifold, NarrowphaseManifoldList};
use crate::types::{
    Aabb, BodyHandle, CachedContactPoint, CachedManifold, ColliderShape, ContactManifold,
    RigidBodyState, StepTelemetry,
};
use crate::PhysicsWorld;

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
            .query_overlapping_pairs(&mut self.pairs_scratch);
        self.moving_broadphase
            .append_overlapping_pairs_against(&self.non_moving_broadphase, &mut self.pairs_scratch);
        self.pairs_scratch.sort_by(|(a0, a1), (b0, b1)| {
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
                let hits = job_pool.parallel_map_deterministic(
                    &self.pairs_scratch,
                    chunk_size,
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

    #[inline]
    fn solve_pair_indices_mut(
        bodies: &mut [RigidBodyState],
        idx_a: usize,
        idx_b: usize,
    ) -> Option<(&mut RigidBodyState, &mut RigidBodyState)> {
        if idx_a == idx_b || idx_a >= bodies.len() || idx_b >= bodies.len() {
            return None;
        }
        if idx_a < idx_b {
            let (left, right) = bodies.split_at_mut(idx_b);
            Some((&mut left[idx_a], &mut right[0]))
        } else {
            let (left, right) = bodies.split_at_mut(idx_a);
            Some((&mut right[0], &mut left[idx_b]))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_island_flat_arrays(
        bodies: &mut [RigidBodyState],
        manifolds: &mut [(usize, ContactManifold, usize, usize)],
        joint_links: &[(usize, usize, usize)],
        constraints: &[JointConstraint],
        rest_frames: &[JointRestFrame],
        joint_lambdas: &mut [JointLambdaState],
        solver_iterations: usize,
        position_iterations: usize,
        sub_dt: f32,
    ) {
        for &(_, ref m, ia, ib) in manifolds.iter() {
            if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                apply_manifold_warmstart(m, a, b);
            }
        }
        joint_lambdas.fill(JointLambdaState::default());
        let default_rest = JointRestFrame::default();
        for _ in 0..solver_iterations {
            for &mut (_, ref mut m, ia, ib) in manifolds.iter_mut() {
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_6dof_contact_impulse(m, a, b);
                }
            }
            for (j_i, &(c_idx, ia, ib)) in joint_links.iter().enumerate() {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_pair(&joint, rest, &mut joint_lambdas[j_i], a, b, sub_dt);
                }
            }
        }

        let pos_iters = position_iterations.max(1);
        for _ in 0..pos_iters {
            for &(_, ref m, ia, ib) in manifolds.iter() {
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_6dof_position_ngs(m, a, b, 0.50);
                }
            }
            for &(c_idx, ia, ib) in joint_links {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_position_ngs(&joint, rest, a, b);
                }
            }
        }
    }

    #[inline]
    fn lookup_solver_slot(smap: &[u32], sgen: &[u32], h: BodyHandle) -> Option<usize> {
        let s = h.index as usize;
        if s < smap.len() && sgen[s] == h.generation && smap[s] != u32::MAX {
            Some(smap[s] as usize)
        } else {
            None
        }
    }

    fn update_joint_continuous_angles(&mut self) {
        let n = self
            .constraints
            .len()
            .min(self.constraint_rest_frames.len());
        for i in 0..n {
            let (ha, hb, axis_local) = match self.constraints[i] {
                JointConstraint::Revolute {
                    body_a,
                    body_b,
                    hinge_axis,
                    ..
                } => (body_a, body_b, hinge_axis.normalize_or_zero()),
                JointConstraint::SwingTwist {
                    body_a,
                    body_b,
                    twist_axis,
                    ..
                } => (body_a, body_b, twist_axis.normalize_or_zero()),
                _ => continue,
            };
            if axis_local == Vec3::ZERO {
                continue;
            }
            let (Some(a), Some(b)) = (self.bodies.get(ha), self.bodies.get(hb)) else {
                continue;
            };
            let rest = &mut self.constraint_rest_frames[i];
            let q_rel = a.orientation.conjugate() * b.orientation * rest.q_ref.conjugate();
            let (_, _, _, _, wrapped_twist) = decompose_swing_twist(q_rel, axis_local);
            rest.continuous_angle = unwrap_continuous_angle(rest.continuous_angle, wrapped_twist);
        }
    }

    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    fn solve_velocity_and_position_constraints(&mut self, sub_dt: f32, pool: Option<&JobPool>) {
        // Track continuous unwrapped joint angles before solving and reuse islands through solving & sleep!
        self.update_joint_continuous_angles();
        let _ = self.refresh_islands_in_place();
        let solver_iters = self.solver_iterations;
        let pos_iters = self.position_iterations;

        if let Some(job_pool) = pool.filter(|p| p.worker_count() > 1) {
            // Pack islands contiguously using the already-built `self.island_builder.islands()`,
            // running inline for small scenes and dispatching large multi-island workloads onto
            // the caller-supplied `job_pool`.
            let max_slot = self
                .handles_scratch
                .iter()
                .map(|h| h.index as usize)
                .max()
                .unwrap_or(0);
            if self.solver_slot_map.len() <= max_slot {
                self.solver_slot_map.resize(max_slot + 1, u32::MAX);
                self.solver_slot_gen.resize(max_slot + 1, 0);
            }

            self.solver_bodies_scratch.clear();
            self.solver_handles_scratch.clear();
            self.par_manifolds_scratch.clear();
            self.par_joints_scratch.clear();
            self.par_island_ranges.clear();

            {
                let bodies_ref = &self.bodies;
                let manifolds_ref = &self.manifolds_scratch;
                let constraints_ref = &self.constraints;
                let islands_slice = self.island_builder.islands();

                for isl in islands_slice {
                    let b_start = self.solver_bodies_scratch.len();
                    let m_start = self.par_manifolds_scratch.len();
                    let j_start = self.par_joints_scratch.len();
                    let dyn_count = isl.dynamic_bodies.len();

                    let mut ensure_local = |h: BodyHandle,
                                            sb: &mut Vec<RigidBodyState>,
                                            sh: &mut Vec<BodyHandle>|
                     -> Option<usize> {
                        let s = h.index as usize;
                        if s < self.solver_slot_map.len()
                            && self.solver_slot_gen[s] == h.generation
                            && self.solver_slot_map[s] != u32::MAX
                        {
                            return Some(self.solver_slot_map[s] as usize);
                        }
                        let b = *bodies_ref.get(h)?;
                        let local_idx = sb.len() - b_start;
                        sb.push(b);
                        sh.push(h);
                        if s >= self.solver_slot_map.len() {
                            self.solver_slot_map.resize(s + 1, u32::MAX);
                            self.solver_slot_gen.resize(s + 1, 0);
                        }
                        self.solver_slot_map[s] = local_idx as u32;
                        self.solver_slot_gen[s] = h.generation;
                        Some(local_idx)
                    };

                    for &h in &isl.dynamic_bodies {
                        let _ = ensure_local(
                            h,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                    }
                    for &m_idx in &isl.manifold_indices {
                        let m = manifolds_ref[m_idx];
                        let ia = ensure_local(
                            m.body_a,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        let ib = ensure_local(
                            m.body_b,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        if let (Some(ia), Some(ib)) = (ia, ib) {
                            self.par_manifolds_scratch.push((m_idx, m, ia, ib));
                        }
                    }
                    for &c_idx in &isl.constraint_indices {
                        let (ha, hb) = constraints_ref[c_idx].bodies();
                        let ia = ensure_local(
                            ha,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        let ib = ensure_local(
                            hb,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        if let (Some(ia), Some(ib)) = (ia, ib) {
                            self.par_joints_scratch.push((c_idx, ia, ib));
                        }
                    }

                    let b_end = self.solver_bodies_scratch.len();
                    for &h in &self.solver_handles_scratch[b_start..b_end] {
                        let s = h.index as usize;
                        if s < self.solver_slot_map.len() {
                            self.solver_slot_map[s] = u32::MAX;
                        }
                    }
                    let m_len = self.par_manifolds_scratch.len() - m_start;
                    let j_len = self.par_joints_scratch.len() - j_start;
                    self.par_island_ranges.push((
                        b_start,
                        b_end - b_start,
                        dyn_count,
                        m_start,
                        m_len,
                        j_start,
                        j_len,
                    ));
                }
            }

            {
                const MAX_SOLVER_WORKERS: usize = 32;
                let num_islands = self.par_island_ranges.len();
                let total_work = self.par_manifolds_scratch.len() + self.par_joints_scratch.len();
                let worker_n = job_pool
                    .worker_count()
                    .clamp(1, MAX_SOLVER_WORKERS)
                    .min(num_islands.max(1));

                if worker_n > 1 && num_islands >= 4 && total_work >= 64 {
                    let chunk_size = (num_islands / (worker_n * 2).max(4)).max(1);
                    let bodies_ro = &self.solver_bodies_scratch;
                    let manifolds_ro = &self.par_manifolds_scratch;
                    let joints_ro = &self.par_joints_scratch;
                    let constraints_ro = &self.constraints;
                    let rest_frames_ro = &self.constraint_rest_frames;

                    let solved_islands = job_pool.parallel_map_deterministic(
                        &self.par_island_ranges,
                        chunk_size,
                        |_, &(b_start, b_len, _, m_start, m_len, j_start, j_len)| {
                            let mut local_bodies = bodies_ro[b_start..b_start + b_len].to_vec();
                            let mut local_manifolds =
                                manifolds_ro[m_start..m_start + m_len].to_vec();
                            let mut lambdas = vec![JointLambdaState::default(); j_len];
                            Self::solve_island_flat_arrays(
                                &mut local_bodies,
                                &mut local_manifolds,
                                &joints_ro[j_start..j_start + j_len],
                                constraints_ro,
                                rest_frames_ro,
                                &mut lambdas,
                                solver_iters,
                                pos_iters,
                                sub_dt,
                            );
                            (b_start, local_bodies, m_start, local_manifolds)
                        },
                    );

                    for (b_start, local_bodies, m_start, local_manifolds) in solved_islands {
                        let b_end = b_start + local_bodies.len();
                        self.solver_bodies_scratch[b_start..b_end].copy_from_slice(&local_bodies);
                        let m_end = m_start + local_manifolds.len();
                        self.par_manifolds_scratch[m_start..m_end]
                            .copy_from_slice(&local_manifolds);
                    }
                } else {
                    self.joint_lambdas_scratch.clear();
                    self.joint_lambdas_scratch
                        .resize(self.par_joints_scratch.len(), JointLambdaState::default());
                    let mut b_base = 0usize;
                    let mut m_base = 0usize;
                    for &(_, b_len, _, _, m_len, j_start, j_len) in &self.par_island_ranges {
                        Self::solve_island_flat_arrays(
                            &mut self.solver_bodies_scratch[b_base..b_base + b_len],
                            &mut self.par_manifolds_scratch[m_base..m_base + m_len],
                            &self.par_joints_scratch[j_start..j_start + j_len],
                            &self.constraints,
                            &self.constraint_rest_frames,
                            &mut self.joint_lambdas_scratch[j_start..j_start + j_len],
                            solver_iters,
                            pos_iters,
                            sub_dt,
                        );
                        b_base += b_len;
                        m_base += m_len;
                    }
                }
            }

            for &(b_start, _, dyn_count, _, _, _, _) in &self.par_island_ranges {
                for local_i in 0..dyn_count {
                    let h = self.solver_handles_scratch[b_start + local_i];
                    if let Some(slot) = self.bodies.get_mut(h) {
                        *slot = self.solver_bodies_scratch[b_start + local_i];
                    }
                }
            }
            for &(m_idx, m, _, _) in &self.par_manifolds_scratch {
                self.manifolds_scratch[m_idx] = m;
            }
        } else {
            // Zero-steady-state-allocation sequential island solver reusing `self.island_builder.islands()`!
            let max_slot = self
                .handles_scratch
                .iter()
                .map(|h| h.index as usize)
                .max()
                .unwrap_or(0);
            if self.solver_slot_map.len() <= max_slot {
                self.solver_slot_map.resize(max_slot + 1, u32::MAX);
                self.solver_slot_gen.resize(max_slot + 1, 0);
            }

            self.joint_lambdas_scratch.clear();
            self.joint_lambdas_scratch
                .resize(self.constraints.len(), JointLambdaState::default());

            let default_rest = JointRestFrame::default();
            let island_count = self.island_builder.islands().len();
            for isl_idx in 0..island_count {
                self.solver_bodies_scratch.clear();
                self.solver_handles_scratch.clear();
                let isl = &self.island_builder.islands()[isl_idx];
                let dyn_count = isl.dynamic_bodies.len();

                {
                    let bodies_ro = &self.bodies;
                    let map_body = |h: BodyHandle,
                                    sb: &mut Vec<RigidBodyState>,
                                    sh: &mut Vec<BodyHandle>,
                                    smap: &mut Vec<u32>,
                                    sgen: &mut Vec<u32>|
                     -> Option<usize> {
                        let s = h.index as usize;
                        if s < smap.len() && sgen[s] == h.generation && smap[s] != u32::MAX {
                            return Some(smap[s] as usize);
                        }
                        let b = *bodies_ro.get(h)?;
                        let idx = sb.len();
                        sb.push(b);
                        sh.push(h);
                        if s >= smap.len() {
                            smap.resize(s + 1, u32::MAX);
                            sgen.resize(s + 1, 0);
                        }
                        smap[s] = idx as u32;
                        sgen[s] = h.generation;
                        Some(idx)
                    };

                    for &h in &isl.dynamic_bodies {
                        let _ = map_body(
                            h,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                    }
                    for &m_idx in &isl.manifold_indices {
                        let m = self.manifolds_scratch[m_idx];
                        let _ = map_body(
                            m.body_a,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                        let _ = map_body(
                            m.body_b,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                    }
                    for &c_idx in &isl.constraint_indices {
                        let (ha, hb) = self.constraints[c_idx].bodies();
                        let _ = map_body(
                            ha,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                        let _ = map_body(
                            hb,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                    }
                }

                for &m_idx in &isl.manifold_indices {
                    let m = &self.manifolds_scratch[m_idx];
                    let (Some(ia), Some(ib)) = (
                        Self::lookup_solver_slot(
                            &self.solver_slot_map,
                            &self.solver_slot_gen,
                            m.body_a,
                        ),
                        Self::lookup_solver_slot(
                            &self.solver_slot_map,
                            &self.solver_slot_gen,
                            m.body_b,
                        ),
                    ) else {
                        continue;
                    };
                    if let Some((a, b)) =
                        Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                    {
                        apply_manifold_warmstart(m, a, b);
                    }
                }

                for _ in 0..solver_iters {
                    for &m_idx in &isl.manifold_indices {
                        let m = &mut self.manifolds_scratch[m_idx];
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_a,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_b,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_6dof_contact_impulse(m, a, b);
                        }
                    }
                    for &c_idx in &isl.constraint_indices {
                        let joint = self.constraints[c_idx];
                        let rest = self
                            .constraint_rest_frames
                            .get(c_idx)
                            .unwrap_or(&default_rest);
                        let (ha, hb) = joint.bodies();
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                ha,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                hb,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_joint_pair(
                                &joint,
                                rest,
                                &mut self.joint_lambdas_scratch[c_idx],
                                a,
                                b,
                                sub_dt,
                            );
                        }
                    }
                }

                for _ in 0..pos_iters.max(1) {
                    for &m_idx in &isl.manifold_indices {
                        let m = &self.manifolds_scratch[m_idx];
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_a,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_b,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_6dof_position_ngs(m, a, b, 0.50);
                        }
                    }
                    for &c_idx in &isl.constraint_indices {
                        let joint = self.constraints[c_idx];
                        let rest = self
                            .constraint_rest_frames
                            .get(c_idx)
                            .unwrap_or(&default_rest);
                        let (ha, hb) = joint.bodies();
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                ha,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                hb,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_joint_position_ngs(&joint, rest, a, b);
                        }
                    }
                }

                for i in 0..dyn_count {
                    let h = self.solver_handles_scratch[i];
                    if let Some(slot) = self.bodies.get_mut(h) {
                        *slot = self.solver_bodies_scratch[i];
                    }
                }
                for &h in &self.solver_handles_scratch {
                    let s = h.index as usize;
                    if s < self.solver_slot_map.len() {
                        self.solver_slot_map[s] = u32::MAX;
                    }
                }
            }
        }

        // Update continuous unwrapped joint angles post-NGS so limits track seamlessly across `±PI`.
        self.update_joint_continuous_angles();

        // Persist converged impulses + exact local-space anchors without mixing pre/post-NGS poses (`PHY-004`).
        self.warm_cache_next.clear();
        for m in &self.manifolds_scratch {
            let (pos_a, rot_a) = self
                .bodies
                .get(m.body_a)
                .map_or((Vec3::ZERO, Quat::IDENTITY), |b| {
                    (b.position, b.orientation)
                });
            let (pos_b, rot_b) = self
                .bodies
                .get(m.body_b)
                .map_or((Vec3::ZERO, Quat::IDENTITY), |b| {
                    (b.position, b.orientation)
                });
            let mut pts = [CachedContactPoint {
                point: Vec3::ZERO,
                local_a: Vec3::ZERO,
                local_b: Vec3::ZERO,
                normal_impulse: 0.0,
                tangent_impulse: Vec2::ZERO,
            }; 4];
            for k in 0..usize::from(m.point_count) {
                let local_a = m.local_anchors_a[k];
                let local_b = m.local_anchors_b[k];
                let world_pt = ((pos_a + rot_a * local_a) + (pos_b + rot_b * local_b)) * 0.5;
                pts[k] = CachedContactPoint {
                    point: world_pt,
                    local_a,
                    local_b,
                    normal_impulse: m.normal_impulses[k],
                    tangent_impulse: m.tangent_impulses[k],
                };
            }
            self.warm_cache_next.push((
                (m.body_a, m.body_b),
                CachedManifold {
                    normal: m.normal,
                    points: pts,
                    count: m.point_count,
                },
            ));
        }
        std::mem::swap(&mut self.warm_cache, &mut self.warm_cache_next);
        self.rebuild_warm_hash_index();
    }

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
    fn integrate_substep(&mut self, sub_dt: f32) {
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

        for idx in 0..self.handles_scratch.len() {
            let h = self.handles_scratch[idx];
            let Some(mut body) = self.bodies.get(h).copied() else {
                continue;
            };
            if body.inv_mass > 0.0 && !body.sleeping {
                let start_pos = body.position;
                let lin_acc =
                    self.gravity * body.gravity_scale + body.external_force * body.inv_mass;
                body.velocity = body
                    .locked_axes
                    .filter_linear(body.velocity + lin_acc * sub_dt);
                let step_vec = body.velocity * sub_dt;
                let step_len = step_vec.length();
                let core_r = self.shape_ccd_core_radius(body.shape);

                if body.ccd_enabled && step_len > core_r * 0.5 && step_len > 1e-5 {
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

                let i_world = world_inv_inertia_tensor(body.orientation, body.inv_inertia_local);
                let ang_acc = i_world.mul_vec3(body.external_torque);
                body.angular_velocity = body
                    .locked_axes
                    .filter_angular((body.angular_velocity + ang_acc * sub_dt) * ang_damp);
                let max_r = self.shape_bounding_radius(body.shape);
                let ang_arc = body.angular_velocity.length() * max_r * sub_dt;
                if body.ccd_enabled && ang_arc > core_r * 0.5 && max_r > 1e-4 {
                    let steps =
                        ((ang_arc / (core_r * 0.45).max(0.02)).ceil() as usize).clamp(2, 16);
                    let query_box =
                        Aabb::from_center_extents(body.position, Vec3::splat(max_r + 0.1));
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
                            orient = integrate_orientation(
                                orient,
                                body.angular_velocity,
                                step_dt * advance,
                            );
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
        }
        self.moving_dirty = true;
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
