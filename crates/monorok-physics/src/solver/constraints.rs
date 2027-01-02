//! Island constraint solver: flat-array warmstart, sequential impulse velocity solver,
//! graph-colored intra-island parallel batches, and NGS split-impulse position stabilization (`PHY-002`..`PHY-004`).

use monorok_core::{JobPool, Quat, Vec2, Vec3};

use crate::dynamics6dof::{
    apply_manifold_warmstart, decompose_swing_twist, solve_6dof_contact_impulse,
    solve_6dof_position_ngs_with_inertia, solve_joint_pair, solve_joint_position_ngs,
    unwrap_continuous_angle, world_inv_inertia_tensor, JointConstraint, JointLambdaState,
    JointRestFrame, Mat3,
};
use crate::islands::color_island_manifold_batches_dynamic;
use crate::types::{
    BodyHandle, CachedContactPoint, CachedManifold, ContactManifold, RigidBodyState,
};
use crate::PhysicsWorld;

use super::ColorBatchContactJob;
/// Large-island threshold (`manifolds + joints >= 64`) activating deterministic graph-colored
/// intra-island parallel batch solving (`PHY-004`, `DET-004`).
const INTRA_ISLAND_COLOR_THRESHOLD: usize = 64;

/// Minimum conflict-free contacts inside a single color batch before fanning out across `JobPool`.
const COLOR_BATCH_PARALLEL_MIN: usize = 16;

/// Disjoint per-island mutable slice view partitioned in-place via `split_at_mut` (`0` clones!).
struct IslandSolveSlice<'a> {
    bodies: &'a mut [RigidBodyState],
    inv_inertias: &'a [Mat3],
    dyn_count: usize,
    manifolds: &'a mut [(usize, ContactManifold, usize, usize)],
    joint_links: &'a [(usize, usize, usize)],
    joint_lambdas: &'a mut [JointLambdaState],
}

impl PhysicsWorld {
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

    #[inline]
    fn body_solver_inv_inertia(b: &RigidBodyState) -> Mat3 {
        if b.inv_mass <= 0.0 {
            Mat3::ZERO
        } else {
            world_inv_inertia_tensor(
                b.orientation,
                b.locked_axes.filter_angular(b.inv_inertia_local),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_island_flat_arrays(
        bodies: &mut [RigidBodyState],
        inv_inertias: &[Mat3],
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
                apply_manifold_warmstart(m, a, b, inv_inertias[ia], inv_inertias[ib]);
            }
        }
        joint_lambdas.fill(JointLambdaState::default());
        let default_rest = JointRestFrame::default();
        for _ in 0..solver_iterations {
            for &mut (_, ref mut m, ia, ib) in manifolds.iter_mut() {
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_6dof_contact_impulse(m, a, b, inv_inertias[ia], inv_inertias[ib]);
                }
            }
            for (j_i, &(c_idx, ia, ib)) in joint_links.iter().enumerate() {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_pair(
                        &joint,
                        rest,
                        &mut joint_lambdas[j_i],
                        a,
                        b,
                        inv_inertias[ia],
                        inv_inertias[ib],
                        sub_dt,
                    );
                }
            }
        }

        let pos_iters = position_iterations.max(1);
        for _ in 0..pos_iters {
            for &(_, ref m, ia, ib) in manifolds.iter() {
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_6dof_position_ngs_with_inertia(
                        m,
                        a,
                        b,
                        inv_inertias[ia],
                        inv_inertias[ib],
                        0.50,
                    );
                }
            }
            for &(c_idx, ia, ib) in joint_links {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_position_ngs(
                        &joint,
                        rest,
                        a,
                        b,
                        inv_inertias[ia],
                        inv_inertias[ib],
                    );
                }
            }
        }
    }

    #[inline]
    fn pack_color_batch_jobs(
        batch: &[usize],
        bodies: &[RigidBodyState],
        inv_inertias: &[Mat3],
        manifolds: &[(usize, ContactManifold, usize, usize)],
        jobs_out: &mut Vec<ColorBatchContactJob>,
    ) {
        jobs_out.clear();
        jobs_out.reserve(batch.len());
        let body_len = bodies.len();
        for &local_m_idx in batch {
            let (_, m, ia, ib) = manifolds[local_m_idx];
            if ia == ib || ia >= body_len || ib >= body_len {
                continue;
            }
            jobs_out.push(ColorBatchContactJob {
                local_m_idx,
                ia,
                ib,
                body_a: bodies[ia],
                body_b: bodies[ib],
                i_a: inv_inertias[ia],
                i_b: inv_inertias[ib],
                manifold: m,
            });
        }
    }

    #[inline]
    fn scatter_color_batch_bodies(
        jobs: &[ColorBatchContactJob],
        dyn_count: usize,
        bodies: &mut [RigidBodyState],
    ) {
        for job in jobs {
            if job.ia < dyn_count {
                bodies[job.ia] = job.body_a;
            }
            if job.ib < dyn_count {
                bodies[job.ib] = job.body_b;
            }
        }
    }

    /// Deterministic intra-island graph-colored solver for large single islands (`manifolds + joints >= 64`).
    ///
    /// Runs `color_island_manifold_batches_dynamic` once per substep in BOTH sequential and
    /// parallel paths; conflict-free color batches fan out across `intra_pool` when `batch.len() >= 16`
    /// while preserving bit-exact `DET-004` parity with single-threaded execution.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn solve_island_graph_colored(
        bodies: &mut [RigidBodyState],
        inv_inertias: &[Mat3],
        dyn_count: usize,
        manifolds: &mut [(usize, ContactManifold, usize, usize)],
        joint_links: &[(usize, usize, usize)],
        constraints: &[JointConstraint],
        rest_frames: &[JointRestFrame],
        joint_lambdas: &mut [JointLambdaState],
        solver_iterations: usize,
        position_iterations: usize,
        sub_dt: f32,
        intra_pool: Option<&JobPool>,
        edges_scratch: &mut Vec<(usize, usize, usize)>,
        masks_scratch: &mut Vec<u64>,
        batches_scratch: &mut Vec<Vec<usize>>,
        jobs_scratch: &mut Vec<ColorBatchContactJob>,
    ) {
        edges_scratch.clear();
        edges_scratch.reserve(manifolds.len());
        for (local_m_idx, &(_, _, ia, ib)) in manifolds.iter().enumerate() {
            edges_scratch.push((local_m_idx, ia, ib));
        }
        let num_colors = color_island_manifold_batches_dynamic(
            bodies.len(),
            dyn_count,
            edges_scratch,
            masks_scratch,
            batches_scratch,
        );
        let par_pool = intra_pool.filter(|p| p.worker_count() > 1);

        // 1. Warmstart in canonical color-batch order (bit-exact across 1 vs N threads).
        for batch in &batches_scratch[..num_colors] {
            if let Some(pool) = par_pool.filter(|_| batch.len() >= COLOR_BATCH_PARALLEL_MIN) {
                Self::pack_color_batch_jobs(batch, bodies, inv_inertias, manifolds, jobs_scratch);
                let chunk_sz = jobs_scratch
                    .len()
                    .div_ceil((pool.worker_count() * 2).max(2))
                    .max(1);
                pool.for_each_chunk_deterministic(jobs_scratch, chunk_sz, |_, chunk| {
                    for job in chunk {
                        apply_manifold_warmstart(
                            &job.manifold,
                            &mut job.body_a,
                            &mut job.body_b,
                            job.i_a,
                            job.i_b,
                        );
                    }
                });
                Self::scatter_color_batch_bodies(jobs_scratch, dyn_count, bodies);
            } else {
                for &local_m_idx in batch {
                    let (_, ref m, ia, ib) = manifolds[local_m_idx];
                    if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                        apply_manifold_warmstart(m, a, b, inv_inertias[ia], inv_inertias[ib]);
                    }
                }
            }
        }

        // 2. Velocity Sequential Impulses + XPBD joints.
        joint_lambdas.fill(JointLambdaState::default());
        let default_rest = JointRestFrame::default();
        for _ in 0..solver_iterations {
            for batch in &batches_scratch[..num_colors] {
                if let Some(pool) = par_pool.filter(|_| batch.len() >= COLOR_BATCH_PARALLEL_MIN) {
                    Self::pack_color_batch_jobs(
                        batch,
                        bodies,
                        inv_inertias,
                        manifolds,
                        jobs_scratch,
                    );
                    let chunk_sz = jobs_scratch
                        .len()
                        .div_ceil((pool.worker_count() * 2).max(2))
                        .max(1);
                    pool.for_each_chunk_deterministic(jobs_scratch, chunk_sz, |_, chunk| {
                        for job in chunk {
                            solve_6dof_contact_impulse(
                                &mut job.manifold,
                                &mut job.body_a,
                                &mut job.body_b,
                                job.i_a,
                                job.i_b,
                            );
                        }
                    });
                    for job in jobs_scratch.iter() {
                        manifolds[job.local_m_idx].1 = job.manifold;
                        if job.ia < dyn_count {
                            bodies[job.ia] = job.body_a;
                        }
                        if job.ib < dyn_count {
                            bodies[job.ib] = job.body_b;
                        }
                    }
                } else {
                    for &local_m_idx in batch {
                        let (_, ref mut m, ia, ib) = manifolds[local_m_idx];
                        if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                            solve_6dof_contact_impulse(m, a, b, inv_inertias[ia], inv_inertias[ib]);
                        }
                    }
                }
            }
            for (j_i, &(c_idx, ia, ib)) in joint_links.iter().enumerate() {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_pair(
                        &joint,
                        rest,
                        &mut joint_lambdas[j_i],
                        a,
                        b,
                        inv_inertias[ia],
                        inv_inertias[ib],
                        sub_dt,
                    );
                }
            }
        }

        // 3. Split-impulse Nonlinear Gauss-Seidel (NGS) position stabilization.
        let pos_iters = position_iterations.max(1);
        for _ in 0..pos_iters {
            for batch in &batches_scratch[..num_colors] {
                if let Some(pool) = par_pool.filter(|_| batch.len() >= COLOR_BATCH_PARALLEL_MIN) {
                    Self::pack_color_batch_jobs(
                        batch,
                        bodies,
                        inv_inertias,
                        manifolds,
                        jobs_scratch,
                    );
                    let chunk_sz = jobs_scratch
                        .len()
                        .div_ceil((pool.worker_count() * 2).max(2))
                        .max(1);
                    pool.for_each_chunk_deterministic(jobs_scratch, chunk_sz, |_, chunk| {
                        for job in chunk {
                            solve_6dof_position_ngs_with_inertia(
                                &job.manifold,
                                &mut job.body_a,
                                &mut job.body_b,
                                job.i_a,
                                job.i_b,
                                0.50,
                            );
                        }
                    });
                    Self::scatter_color_batch_bodies(jobs_scratch, dyn_count, bodies);
                } else {
                    for &local_m_idx in batch {
                        let (_, ref m, ia, ib) = manifolds[local_m_idx];
                        if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                            solve_6dof_position_ngs_with_inertia(
                                m,
                                a,
                                b,
                                inv_inertias[ia],
                                inv_inertias[ib],
                                0.50,
                            );
                        }
                    }
                }
            }
            for &(c_idx, ia, ib) in joint_links {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_position_ngs(
                        &joint,
                        rest,
                        a,
                        b,
                        inv_inertias[ia],
                        inv_inertias[ib],
                    );
                }
            }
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
    pub(super) fn solve_velocity_and_position_constraints(
        &mut self,
        sub_dt: f32,
        pool: Option<&JobPool>,
    ) {
        // Track continuous unwrapped joint angles before solving and reuse islands through solving & sleep!
        self.update_joint_continuous_angles();
        let _ = self.refresh_islands_in_place();
        let solver_iters = self.solver_iterations;
        let pos_iters = self.position_iterations;

        // Pack all islands contiguously into flat reusable scratch arrays (precomputing `i_world: Mat3`
        // once per body per substep!), then dispatch either:
        // 1. Multi-island parallel via zero-clone `split_at_mut` + `JobPool::parallel_for_slices`, OR
        // 2. Per-island loop using intra-island graph-colored parallel batches for large single islands
        //    (`manifolds + joints >= 64`), guaranteeing bit-exact `DET-004` parity across 1..N threads.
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
        self.solver_inv_inertias_scratch.clear();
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
                                        si: &mut Vec<Mat3>,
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
                    si.push(Self::body_solver_inv_inertia(&b));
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
                        &mut self.solver_inv_inertias_scratch,
                        &mut self.solver_handles_scratch,
                    );
                }
                for &m_idx in &isl.manifold_indices {
                    let m = manifolds_ref[m_idx];
                    let ia = ensure_local(
                        m.body_a,
                        &mut self.solver_bodies_scratch,
                        &mut self.solver_inv_inertias_scratch,
                        &mut self.solver_handles_scratch,
                    );
                    let ib = ensure_local(
                        m.body_b,
                        &mut self.solver_bodies_scratch,
                        &mut self.solver_inv_inertias_scratch,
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
                        &mut self.solver_inv_inertias_scratch,
                        &mut self.solver_handles_scratch,
                    );
                    let ib = ensure_local(
                        hb,
                        &mut self.solver_bodies_scratch,
                        &mut self.solver_inv_inertias_scratch,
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

        self.joint_lambdas_scratch.clear();
        self.joint_lambdas_scratch
            .resize(self.par_joints_scratch.len(), JointLambdaState::default());

        let par_pool = pool.filter(|p| p.worker_count() > 1);
        let num_islands = self.par_island_ranges.len();
        let total_work = self.par_manifolds_scratch.len() + self.par_joints_scratch.len();

        if let Some(job_pool) = par_pool.filter(|_| num_islands >= 4 && total_work >= 64) {
            // Zero-clone in-place partitioning via `split_at_mut`: each worker mutates its own
            // island's disjoint slices directly with ZERO `local_bodies`/`local_manifolds`/`lambdas` clones!
            let mut rem_bodies = self.solver_bodies_scratch.as_mut_slice();
            let mut rem_inertias = self.solver_inv_inertias_scratch.as_slice();
            let mut rem_manifolds = self.par_manifolds_scratch.as_mut_slice();
            let mut rem_joints = self.par_joints_scratch.as_slice();
            let mut rem_lambdas = self.joint_lambdas_scratch.as_mut_slice();

            let mut island_slices: Vec<IslandSolveSlice<'_>> = Vec::with_capacity(num_islands);
            for &(_, b_len, dyn_count, _, m_len, _, j_len) in &self.par_island_ranges {
                let (b_s, b_rest) = rem_bodies.split_at_mut(b_len);
                let (i_s, i_rest) = rem_inertias.split_at(b_len);
                let (m_s, m_rest) = rem_manifolds.split_at_mut(m_len);
                let (j_s, j_rest) = rem_joints.split_at(j_len);
                let (l_s, l_rest) = rem_lambdas.split_at_mut(j_len);
                rem_bodies = b_rest;
                rem_inertias = i_rest;
                rem_manifolds = m_rest;
                rem_joints = j_rest;
                rem_lambdas = l_rest;
                island_slices.push(IslandSolveSlice {
                    bodies: b_s,
                    inv_inertias: i_s,
                    dyn_count,
                    manifolds: m_s,
                    joint_links: j_s,
                    joint_lambdas: l_s,
                });
            }

            let constraints_ro = &self.constraints;
            let rest_frames_ro = &self.constraint_rest_frames;
            job_pool.parallel_for_slices(&mut island_slices, |_, isl| {
                if isl.manifolds.len() + isl.joint_links.len() >= INTRA_ISLAND_COLOR_THRESHOLD {
                    let mut edges = Vec::new();
                    let mut masks = Vec::new();
                    let mut batches = Vec::new();
                    let mut jobs = Vec::new();
                    Self::solve_island_graph_colored(
                        isl.bodies,
                        isl.inv_inertias,
                        isl.dyn_count,
                        isl.manifolds,
                        isl.joint_links,
                        constraints_ro,
                        rest_frames_ro,
                        isl.joint_lambdas,
                        solver_iters,
                        pos_iters,
                        sub_dt,
                        None,
                        &mut edges,
                        &mut masks,
                        &mut batches,
                        &mut jobs,
                    );
                } else {
                    Self::solve_island_flat_arrays(
                        isl.bodies,
                        isl.inv_inertias,
                        isl.manifolds,
                        isl.joint_links,
                        constraints_ro,
                        rest_frames_ro,
                        isl.joint_lambdas,
                        solver_iters,
                        pos_iters,
                        sub_dt,
                    );
                }
            });
        } else {
            for &(b_start, b_len, dyn_count, m_start, m_len, j_start, j_len) in
                &self.par_island_ranges
            {
                let bodies = &mut self.solver_bodies_scratch[b_start..b_start + b_len];
                let inv_inertias = &self.solver_inv_inertias_scratch[b_start..b_start + b_len];
                let manifolds = &mut self.par_manifolds_scratch[m_start..m_start + m_len];
                let joints = &self.par_joints_scratch[j_start..j_start + j_len];
                let lambdas = &mut self.joint_lambdas_scratch[j_start..j_start + j_len];

                if m_len + j_len >= INTRA_ISLAND_COLOR_THRESHOLD {
                    Self::solve_island_graph_colored(
                        bodies,
                        inv_inertias,
                        dyn_count,
                        manifolds,
                        joints,
                        &self.constraints,
                        &self.constraint_rest_frames,
                        lambdas,
                        solver_iters,
                        pos_iters,
                        sub_dt,
                        par_pool,
                        &mut self.color_edges_scratch,
                        &mut self.color_masks_scratch,
                        &mut self.color_batches_scratch,
                        &mut self.color_batch_jobs_scratch,
                    );
                } else {
                    Self::solve_island_flat_arrays(
                        bodies,
                        inv_inertias,
                        manifolds,
                        joints,
                        &self.constraints,
                        &self.constraint_rest_frames,
                        lambdas,
                        solver_iters,
                        pos_iters,
                        sub_dt,
                    );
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
}
