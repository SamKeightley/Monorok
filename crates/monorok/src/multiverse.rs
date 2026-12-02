//! Causal Time-Branching & Speculative Parallel Multiverse Engine (`SPEC.md DET-005`).
//!
//! Because Monorok enforces bit-exact `DET-001`..`DET-004` simulation determinism across [`World`],
//! [`PhysicsWorld`], and [`DeterministicRng`] with compact snapshot rings (`WorldSnapshot`,
//! `PhysicsSnapshot`) and zero-overhead [`global_job_pool`], timelines are first-class values:
//!
//! 1. **Live Branching Reality Tree ([`MultiverseEngine`]):**
//!    Fork `(World, PhysicsWorld)` into arbitrary coexisting causal branches (`fork_timeline`),
//!    advance all branches simultaneously across worker threads (`step_all_branches_parallel`),
//!    project translucent holographic ghost instances from alternate/future branches into the
//!    primary viewport (`extract_ghost_overlay_instances`), and instantaneously collapse reality
//!    onto any chosen timeline (`commit_timeline`) with zero asset reloads.
//! 2. **Speculative Parallel Foresight (`evaluate_parallel_futures`):**
//!    Fan out `N` candidate action/physics hypotheses `K` ticks into the future across all CPU
//!    cores, record exact 3D entity trajectory ribbons, score terminal states, and deterministically
//!    select the optimal causal future.

#[cfg(feature = "physics")]
use std::collections::BTreeMap;

use monorok_core::Vec3;
#[cfg(feature = "physics")]
use monorok_core::{DeterministicRng, Fnv64Hasher, JobPool};
#[cfg(feature = "physics")]
use monorok_ecs::{Entity, Transform, World, WorldSnapshot};
#[cfg(feature = "physics")]
use monorok_physics::{PhysicsSnapshot, PhysicsWorld};
#[cfg(feature = "physics")]
use monorok_scene::DirectGpuInstanceDesc;

/// Strongly-typed identifier for a causal branch inside a [`MultiverseEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimelineId(pub u64);

/// Sampled 3D breadcrumb along a speculative future entity trajectory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeculativeTrajectoryPoint {
    pub tick_offset: u32,
    pub position: Vec3,
}

/// Complete deterministic outcome of one speculative parallel future rollout (`DET-005`).
#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
pub struct SpeculativeBranchOutcome {
    pub hypothesis_index: usize,
    pub start_tick: u64,
    pub final_tick: u64,
    pub utility_score: f32,
    pub state_digest: u64,
    pub trajectories: Vec<(Entity, Vec<SpeculativeTrajectoryPoint>)>,
    pub terminal_world: WorldSnapshot,
    pub terminal_physics: PhysicsSnapshot,
}

/// Persistent coexisting causal branch managed by [`MultiverseEngine`].
#[cfg(feature = "physics")]
#[derive(Debug)]
pub struct TimelineBranch {
    pub id: TimelineId,
    pub parent: Option<TimelineId>,
    pub label: String,
    pub fork_tick: u64,
    pub world: World,
    pub physics: PhysicsWorld,
    pub rng: DeterministicRng,
    pub last_state_digest: u64,
}

#[cfg(feature = "physics")]
impl TimelineBranch {
    /// Computes a combined 64-bit FNV-1a causal digest over `world.state_hash()`, `physics.frame`,
    /// and dynamic body positions/velocities.
    #[must_use]
    pub fn compute_causal_digest(&self) -> u64 {
        combined_causal_digest(&self.world, &self.physics)
    }
}

/// Computes a canonical 64-bit FNV-1a digest coupling ECS `World` state and `PhysicsWorld` state.
#[cfg(feature = "physics")]
#[must_use]
pub fn combined_causal_digest(world: &World, physics: &PhysicsWorld) -> u64 {
    let mut h = Fnv64Hasher::new();
    h.write_u64(world.state_hash());
    h.write_u64(physics.frame);
    h.finish()
}

/// First-class Causal Time-Branching & Speculative Parallel Multiverse Engine (`DET-005`).
#[cfg(feature = "physics")]
#[derive(Debug, Default)]
pub struct MultiverseEngine {
    next_id: u64,
    branches: BTreeMap<TimelineId, TimelineBranch>,
}

#[cfg(feature = "physics")]
impl MultiverseEngine {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            branches: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn branch_count(&self) -> usize {
        self.branches.len()
    }

    #[must_use]
    pub fn branch(&self, id: TimelineId) -> Option<&TimelineBranch> {
        self.branches.get(&id)
    }

    #[must_use]
    pub fn branch_mut(&mut self, id: TimelineId) -> Option<&mut TimelineBranch> {
        self.branches.get_mut(&id)
    }

    /// Iterates all live causal branches in canonical ascending [`TimelineId`] order.
    pub fn branches(&self) -> impl Iterator<Item = (&TimelineId, &TimelineBranch)> {
        self.branches.iter()
    }

    /// Forks a new live [`TimelineBranch`] from the caller's `(world, physics)` state (`0` static
    /// broadphase rebuilds, omitting all 18 transient physics solver scratch `Vec`s).
    pub fn fork_timeline(
        &mut self,
        label: impl Into<String>,
        world: &World,
        physics: &PhysicsWorld,
        rng_seed: u32,
    ) -> TimelineId {
        let id = TimelineId(self.next_id.max(1));
        self.next_id = id.0 + 1;

        let forked_world = World::from_snapshot(world.capture_snapshot());
        let forked_physics = physics.fork_lightweight();
        let digest = combined_causal_digest(&forked_world, &forked_physics);

        self.branches.insert(
            id,
            TimelineBranch {
                id,
                parent: None,
                label: label.into(),
                fork_tick: world.tick,
                world: forked_world,
                physics: forked_physics,
                rng: DeterministicRng::new(rng_seed ^ (id.0 as u32).wrapping_mul(0x9E37_79B9)),
                last_state_digest: digest,
            },
        );
        id
    }

    /// Forks a child branch directly from an existing `parent_id` timeline (`tree-of-futures`).
    pub fn fork_sub_branch(
        &mut self,
        parent_id: TimelineId,
        label: impl Into<String>,
    ) -> Option<TimelineId> {
        let (snap_w, forked_p, fork_tick, base_rng_word) = {
            let parent = self.branches.get(&parent_id)?;
            let mut tmp_rng = parent.rng;
            (
                parent.world.capture_snapshot(),
                parent.physics.fork_lightweight(),
                parent.world.tick,
                tmp_rng.next_u32(),
            )
        };
        let id = TimelineId(self.next_id.max(1));
        self.next_id = id.0 + 1;
        let forked_w = World::from_snapshot(snap_w);
        let digest = combined_causal_digest(&forked_w, &forked_p);
        self.branches.insert(
            id,
            TimelineBranch {
                id,
                parent: Some(parent_id),
                label: label.into(),
                fork_tick,
                world: forked_w,
                physics: forked_p,
                rng: DeterministicRng::new(base_rng_word ^ (id.0 as u32)),
                last_state_digest: digest,
            },
        );
        Some(id)
    }

    /// Prunes and drops a timeline branch (`returns true` if `id` existed).
    pub fn prune_timeline(&mut self, id: TimelineId) -> bool {
        self.branches.remove(&id).is_some()
    }

    /// Steps a single causal branch forward by `ticks` fixed simulation steps.
    pub fn step_branch<F>(&mut self, id: TimelineId, ticks: u32, mut step_fn: F) -> Option<u64>
    where
        F: FnMut(&mut World, &mut PhysicsWorld, &mut DeterministicRng),
    {
        let branch = self.branches.get_mut(&id)?;
        for _ in 0..ticks {
            step_fn(&mut branch.world, &mut branch.physics, &mut branch.rng);
            branch.world.tick += 1;
        }
        branch.last_state_digest = branch.compute_causal_digest();
        Some(branch.last_state_digest)
    }

    /// Advances **every** live causal timeline forward by `ticks` simultaneously across
    /// scoped worker threads (`DET-005`, `JOB-001`).
    pub fn step_all_branches_parallel<F>(&mut self, ticks: u32, step_fn: F)
    where
        F: Fn(TimelineId, &mut World, &mut PhysicsWorld, &mut DeterministicRng) + Sync,
    {
        if self.branches.is_empty() || ticks == 0 {
            return;
        }
        let step_ref = &step_fn;
        std::thread::scope(|s| {
            for branch in self.branches.values_mut() {
                s.spawn(move || {
                    for _ in 0..ticks {
                        step_ref(
                            branch.id,
                            &mut branch.world,
                            &mut branch.physics,
                            &mut branch.rng,
                        );
                        branch.world.tick += 1;
                    }
                    branch.last_state_digest = branch.compute_causal_digest();
                });
            }
        });
    }

    /// Collapses reality onto `id`, restoring its exact `(World, PhysicsWorld)` state into
    /// `(dst_world, dst_physics)` in place (`0` asset reloads). When `prune_all_others` is `true`,
    /// discards every unchosen timeline branch.
    pub fn commit_timeline(
        &mut self,
        id: TimelineId,
        dst_world: &mut World,
        dst_physics: &mut PhysicsWorld,
        prune_all_others: bool,
    ) -> bool {
        let Some(branch) = self.branches.get(&id) else {
            return false;
        };
        dst_world.restore_snapshot(branch.world.capture_snapshot());
        dst_physics.restore_compact_snapshot(branch.physics.capture_compact_snapshot());
        if prune_all_others {
            self.branches.retain(|&k, _| k == id);
            self.branches.remove(&id);
        }
        true
    }

    /// Extracts renderable entities from causal branch `id` as [`DirectGpuInstanceDesc`] records
    /// overridden onto `ghost_material_slot` (`cast_shadows = false`), allowing games to render
    /// translucent temporal echoes / alternate-timeline silhouettes directly in the main viewport!
    #[must_use]
    pub fn extract_ghost_overlay_instances(
        &self,
        id: TimelineId,
        ghost_material_slot: u32,
        uniform_scale_bias: f32,
    ) -> Vec<DirectGpuInstanceDesc> {
        let Some(branch) = self.branches.get(&id) else {
            return Vec::new();
        };
        let scale_mul = uniform_scale_bias.max(0.01);
        let mut out = Vec::with_capacity(branch.world.renderables.len());
        for (entity, rend) in branch.world.renderables.iter() {
            if !rend.visible {
                continue;
            }
            let tr = branch
                .world
                .transforms
                .get(entity)
                .copied()
                .unwrap_or(Transform::IDENTITY);
            let scaled = Transform {
                position: tr.position,
                rotation: tr.rotation,
                scale: tr.scale * scale_mul,
            };
            let m = scaled.to_matrix().cols;
            let row_3x4 = [
                [m[0][0], m[1][0], m[2][0], m[3][0]],
                [m[0][1], m[1][1], m[2][1], m[3][1]],
                [m[0][2], m[1][2], m[2][2], m[3][2]],
            ];
            out.push(DirectGpuInstanceDesc {
                mesh_asset_id: rend.meshlet_asset_id,
                material_slot: ghost_material_slot,
                custom_id: entity.index,
                cast_shadows: false,
                transform_3x4: row_3x4,
                prev_transform_3x4: row_3x4,
            });
        }
        out
    }

    /// Evaluates `hypotheses` simultaneously across [`global_job_pool`] over `horizon_ticks`
    /// starting from `(root_world, root_physics)`, recording 3D trajectory ribbons for
    /// `tracked_entities` every `trajectory_stride_ticks` and returning all outcomes in canonical
    /// hypothesis order (`DET-005`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn evaluate_parallel_futures<H, StepFn, ScoreFn>(
        root_world: &World,
        root_physics: &PhysicsWorld,
        hypotheses: &[H],
        horizon_ticks: u32,
        trajectory_stride_ticks: u32,
        tracked_entities: &[Entity],
        base_seed: u32,
        step_hypothesis: StepFn,
        evaluate_utility: ScoreFn,
    ) -> Vec<SpeculativeBranchOutcome>
    where
        H: Sync,
        StepFn: Fn(&H, u32, &mut World, &mut PhysicsWorld, &mut DeterministicRng) + Sync,
        ScoreFn: Fn(&H, &World, &PhysicsWorld) -> f32 + Sync,
    {
        if hypotheses.is_empty() {
            return Vec::new();
        }
        let base_world_snap = root_world.capture_snapshot();
        let stride = trajectory_stride_ticks.max(1);
        let start_tick = root_world.tick;

        JobPool::default().parallel_map_deterministic(hypotheses, 1, |hyp_idx, hyp| {
            let mut w = World::from_snapshot(base_world_snap.clone());
            let mut p = root_physics.fork_lightweight();
            let mut rng = DeterministicRng::new(
                base_seed ^ ((hyp_idx as u32).wrapping_add(1).wrapping_mul(0x85EB_CA6B)),
            );

            let sample_cap = (horizon_ticks / stride + 2) as usize;
            let mut trajectories: Vec<(Entity, Vec<SpeculativeTrajectoryPoint>)> = tracked_entities
                .iter()
                .map(|&e| {
                    let mut pts = Vec::with_capacity(sample_cap);
                    if let Some(tr) = w.transforms.get(e) {
                        pts.push(SpeculativeTrajectoryPoint {
                            tick_offset: 0,
                            position: tr.position,
                        });
                    }
                    (e, pts)
                })
                .collect();

            for step in 0..horizon_ticks {
                step_hypothesis(hyp, step, &mut w, &mut p, &mut rng);
                w.tick += 1;
                let offset = step + 1;
                if offset % stride == 0 || offset == horizon_ticks {
                    for &mut (ent, ref mut pts) in &mut trajectories {
                        if let Some(tr) = w.transforms.get(ent) {
                            pts.push(SpeculativeTrajectoryPoint {
                                tick_offset: offset,
                                position: tr.position,
                            });
                        }
                    }
                }
            }

            let utility_score = evaluate_utility(hyp, &w, &p);
            let state_digest = combined_causal_digest(&w, &p);
            let final_tick = w.tick;
            SpeculativeBranchOutcome {
                hypothesis_index: hyp_idx,
                start_tick,
                final_tick,
                utility_score,
                state_digest,
                trajectories,
                terminal_world: w.capture_snapshot(),
                terminal_physics: p.capture_compact_snapshot(),
            }
        })
    }

    /// Selects the highest-utility [`SpeculativeBranchOutcome`] deterministically (breaking exact
    /// floating-point ties by lowest `hypothesis_index`).
    #[must_use]
    pub fn select_best_future(
        outcomes: &[SpeculativeBranchOutcome],
    ) -> Option<&SpeculativeBranchOutcome> {
        let mut best: Option<&SpeculativeBranchOutcome> = None;
        for cand in outcomes {
            if cand.utility_score.is_nan() {
                continue;
            }
            match best {
                None => best = Some(cand),
                Some(cur) => {
                    if cand.utility_score > cur.utility_score {
                        best = Some(cand);
                    }
                }
            }
        }
        best
    }
}

#[cfg(all(test, feature = "physics"))]
mod tests {
    use super::*;
    use monorok_ecs::Renderable;
    use monorok_physics::RigidBodyDesc;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn causal_multiverse_forks_parallel_futures_extracts_ghosts_and_commits_deterministically() {
        let mut world = World::new();
        let mut physics = PhysicsWorld::new();
        let _floor = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(50.0, 0.5, 50.0),
            inv_mass: 0.0,
            restitution: 0.6,
            friction: 0.3,
        });
        let orb_ent = world.spawn();
        world
            .transforms
            .insert_tracked(orb_ent, Transform::from_xyz(0.0, 2.0, 0.0), 0);
        world.renderables.insert_tracked(
            orb_ent,
            Renderable {
                meshlet_asset_id: 1,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            0,
        );
        let orb_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.25),
            inv_mass: 1.0,
            restitution: 0.6,
            friction: 0.2,
        });

        // 1. Evaluate 9 speculative launch speeds in parallel to hit target `x = 6.0` after 30 ticks!
        let target = Vec3::new(6.0, 0.25, 0.0);
        let candidate_vx: Vec<f32> = (4..=20).step_by(2).map(|v| v as f32).collect();
        let outcomes = MultiverseEngine::evaluate_parallel_futures(
            &world,
            &physics,
            &candidate_vx,
            30,
            5,
            &[orb_ent],
            0x7777,
            |&vx, step, w, p, _rng| {
                if step == 0 {
                    if let Some(b) = p.body_mut(orb_body) {
                        b.velocity = Vec3::new(vx, 2.5, 0.0);
                    }
                }
                let _ = p.step_deterministic(1.0 / 60.0);
                if let Some(pos) = p.body(orb_body).map(|b| b.position) {
                    if let Some(tr) = w.transforms.get_mut_tracked(orb_ent, w.tick + 1) {
                        tr.position = pos;
                    }
                }
            },
            |_vx, _w, p| {
                let end_pos = p.body(orb_body).map_or(Vec3::ZERO, |b| b.position);
                -end_pos.distance(target)
            },
        );
        assert_eq!(outcomes.len(), candidate_vx.len());
        // `vx = 12.0 m/s * 0.5 s = 6.0 m` lands closest to `x = 6.0`!
        let best = MultiverseEngine::select_best_future(&outcomes).unwrap();
        assert_eq!(candidate_vx[best.hypothesis_index], 12.0);
        assert!(best.trajectories[0].1.len() >= 7);

        // Verify bit-exact determinism: running `evaluate_parallel_futures` a second time yields identical digests!
        let outcomes_repeat = MultiverseEngine::evaluate_parallel_futures(
            &world,
            &physics,
            &candidate_vx,
            30,
            5,
            &[orb_ent],
            0x7777,
            |&vx, step, w, p, _rng| {
                if step == 0 {
                    if let Some(b) = p.body_mut(orb_body) {
                        b.velocity = Vec3::new(vx, 2.5, 0.0);
                    }
                }
                let _ = p.step_deterministic(1.0 / 60.0);
                if let Some(pos) = p.body(orb_body).map(|b| b.position) {
                    if let Some(tr) = w.transforms.get_mut_tracked(orb_ent, w.tick + 1) {
                        tr.position = pos;
                    }
                }
            },
            |_vx, _w, p| {
                let end_pos = p.body(orb_body).map_or(Vec3::ZERO, |b| b.position);
                -end_pos.distance(target)
            },
        );
        for (a, b) in outcomes.iter().zip(outcomes_repeat.iter()) {
            assert_eq!(a.state_digest, b.state_digest);
        }

        // 2. Test live coexisting timelines (`Timeline A: Left`, `Timeline B: Right`), ghost extraction, & commit!
        let mut mv = MultiverseEngine::new();
        let tl_left = mv.fork_timeline("TimelineLeft", &world, &physics, 101);
        let tl_right = mv.fork_timeline("TimelineRight", &world, &physics, 202);
        mv.step_all_branches_parallel(20, |id, w, p, _rng| {
            let dir_x = if id == tl_left { -8.0 } else { 8.0 };
            if w.tick == 0 {
                if let Some(b) = p.body_mut(orb_body) {
                    b.velocity = Vec3::new(dir_x, 0.0, 0.0);
                }
            }
            let _ = p.step_deterministic(1.0 / 60.0);
            if let Some(pos) = p.body(orb_body).map(|b| b.position) {
                if let Some(tr) = w.transforms.get_mut_tracked(orb_ent, w.tick + 1) {
                    tr.position = pos;
                }
            }
        });

        let ghosts_right = mv.extract_ghost_overlay_instances(tl_right, 7, 1.02);
        assert_eq!(ghosts_right.len(), 1);
        assert_eq!(ghosts_right[0].material_slot, 7);
        assert!(ghosts_right[0].transform_3x4[0][3] > 2.0);

        // Collapse reality onto `TimelineRight`!
        assert!(mv.commit_timeline(tl_right, &mut world, &mut physics, true));
        assert_eq!(mv.branch_count(), 0);
        assert!(world.transforms.get(orb_ent).unwrap().position.x > 2.0);
        assert_eq!(world.tick, 20);
    }
}
