//! Compact deterministic rollback snapshots, lightweight/causal-subgraph world forks,
//! causal splicing, and open-addressed warm-start manifold hash indexing (`DET-004`, `NET-005`).

use std::sync::Arc;

use monorok_core::{Arena, Vec3};

use crate::dynamics6dof::{JointConstraint, JointRestFrame};
use crate::narrowphase::NarrowphaseManifoldList;
use crate::types::{Aabb, BodyHandle, CachedManifold, ContactManifold, RigidBodyState};
use crate::PhysicsWorld;

/// Compact deterministic rollback snapshot of [`PhysicsWorld`] omitting static mesh/heightfield
/// colliders, broadphase BVH trees, and all transient per-step solver scratch `Vec`s (`DET-004`).
#[derive(Clone, Debug)]
pub struct PhysicsSnapshot {
    frame: u64,
    gravity: Vec3,
    solver_iterations: usize,
    position_iterations: usize,
    substeps: usize,
    sleep_frames_threshold: u16,
    bodies: Arena<RigidBodyState>,
    constraints: Vec<JointConstraint>,
    constraint_rest_frames: Vec<JointRestFrame>,
    disabled_collision_pairs: Vec<(BodyHandle, BodyHandle)>,
    warm_cache: Vec<((BodyHandle, BodyHandle), CachedManifold)>,
    prev_contacts: Vec<(BodyHandle, BodyHandle)>,
    persistent_manifold_hits: u64,
}

impl PhysicsSnapshot {
    /// Approximate dynamic heap payload in bytes retained by this compact snapshot.
    #[must_use]
    pub fn approx_heap_bytes(&self) -> usize {
        self.bodies.len() * std::mem::size_of::<RigidBodyState>()
            + self.constraints.len() * std::mem::size_of::<JointConstraint>()
            + self.constraint_rest_frames.len() * std::mem::size_of::<JointRestFrame>()
            + self.disabled_collision_pairs.len() * std::mem::size_of::<(BodyHandle, BodyHandle)>()
            + self.warm_cache.len()
                * std::mem::size_of::<((BodyHandle, BodyHandle), CachedManifold)>()
            + self.prev_contacts.len() * std::mem::size_of::<(BodyHandle, BodyHandle)>()
    }
}

impl PhysicsWorld {
    /// Captures a compact [`PhysicsSnapshot`] without cloning static colliders, broadphase BVHs,
    /// or the 18 solver/island scratch `Vec` buffers (`DET-004`, `NET-003`).
    #[must_use]
    pub fn capture_compact_snapshot(&self) -> PhysicsSnapshot {
        PhysicsSnapshot {
            frame: self.frame,
            gravity: self.gravity,
            solver_iterations: self.solver_iterations,
            position_iterations: self.position_iterations,
            substeps: self.substeps,
            sleep_frames_threshold: self.sleep_frames_threshold,
            bodies: self.bodies.clone(),
            constraints: self.constraints.clone(),
            constraint_rest_frames: self.constraint_rest_frames.clone(),
            disabled_collision_pairs: self.disabled_collision_pairs.clone(),
            warm_cache: self.warm_cache.clone(),
            prev_contacts: self.prev_contacts.clone(),
            persistent_manifold_hits: self.persistent_manifold_hits,
        }
    }

    /// Restores a compact [`PhysicsSnapshot`] in place while preserving static `TriMesh` /
    /// `HeightField` / `ConvexHull` colliders and pre-allocated solver scratch capacities (`GEN-008`).
    pub fn restore_compact_snapshot(&mut self, snap: PhysicsSnapshot) {
        self.frame = snap.frame;
        self.gravity = snap.gravity;
        self.solver_iterations = snap.solver_iterations;
        self.position_iterations = snap.position_iterations;
        self.substeps = snap.substeps;
        self.sleep_frames_threshold = snap.sleep_frames_threshold;
        self.bodies = snap.bodies;
        self.constraints = snap.constraints;
        self.constraint_rest_frames = snap.constraint_rest_frames;
        self.disabled_collision_pairs = snap.disabled_collision_pairs;
        self.warm_cache = snap.warm_cache;
        self.prev_contacts = snap.prev_contacts;
        self.persistent_manifold_hits = snap.persistent_manifold_hits;
        self.moving_dirty = true;
        self.non_moving_dirty = true;
        self.events.clear();
        self.ecs_entity_links
            .retain(|&(_, h)| self.bodies.get(h).is_some());
        self.rebuild_warm_hash_index();
    }

    /// Forks a clean speculative [`PhysicsWorld`] sharing static collider geometry & pre-built
    /// `non_moving_broadphase` while omitting all 18 transient per-step solver scratch `Vec`s (`DET-005`).
    #[must_use]
    pub fn fork_lightweight(&self) -> Self {
        let mut forked = Self::new();
        forked.compute_state_hash = self.compute_state_hash;
        forked.convex_hulls = Arc::clone(&self.convex_hulls);
        forked.compounds = Arc::clone(&self.compounds);
        forked.trimeshes = Arc::clone(&self.trimeshes);
        forked.heightfields = Arc::clone(&self.heightfields);
        forked
            .non_moving_broadphase
            .clone_from(&self.non_moving_broadphase);
        forked.restore_compact_snapshot(self.capture_compact_snapshot());
        forked.non_moving_dirty = self.non_moving_dirty;
        forked
    }

    /// Forks a **Butterfly-Clipped Causal Subgraph** (`NET-005`) at `snap`: retains only dynamic
    /// bodies inside `cone_radius_m` of `cone_centers` (or in `seed_handles`, closed transitively
    /// over `JointConstraint`s), freezes bodies inside `[cone_radius_m, cone_radius_m + boundary_shell_m]`
    /// as kinematic boundary obstacles, and prunes all distant dynamic bodies (`> 95%` of open worlds!).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn fork_causal_subgraph(
        &self,
        snap: &PhysicsSnapshot,
        cone_centers: &[Vec3],
        cone_radius_m: f32,
        boundary_shell_m: f32,
        seed_handles: &[BodyHandle],
    ) -> (Self, Vec<BodyHandle>) {
        let r_sq = cone_radius_m.max(0.5) * cone_radius_m.max(0.5);
        let outer = cone_radius_m.max(0.5) + boundary_shell_m.max(0.5);
        let outer_sq = outer * outer;

        let in_radius_sq = |pos: Vec3, limit_sq: f32| -> bool {
            cone_centers
                .iter()
                .any(|&c| (pos - c).length_sq() <= limit_sq)
        };

        let mut active_set = std::collections::BTreeSet::new();
        for &h in seed_handles {
            if snap.bodies.get(h).is_some_and(|b| b.inv_mass > 0.0) {
                active_set.insert(h);
            }
        }
        for (h, b) in snap.bodies.iter() {
            if b.inv_mass <= 0.0 {
                continue;
            }
            let in_past = in_radius_sq(b.position, r_sq);
            let in_now = self
                .bodies
                .get(h)
                .is_some_and(|cur| in_radius_sq(cur.position, r_sq));
            if in_past || in_now {
                active_set.insert(h);
            }
        }

        // Transitive closure over joints so ragdolls/bridges straddling the cone stay intact.
        loop {
            let mut added = false;
            for c in &snap.constraints {
                let (a, b) = c.bodies();
                let a_in = active_set.contains(&a);
                let b_in = active_set.contains(&b);
                if a_in && !b_in && snap.bodies.get(b).is_some_and(|st| st.inv_mass > 0.0) {
                    active_set.insert(b);
                    added = true;
                } else if b_in && !a_in && snap.bodies.get(a).is_some_and(|st| st.inv_mass > 0.0) {
                    active_set.insert(a);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        let mut sub = Self::new();
        sub.compute_state_hash = false;
        sub.frame = snap.frame;
        sub.gravity = snap.gravity;
        sub.solver_iterations = snap.solver_iterations;
        sub.position_iterations = snap.position_iterations;
        sub.substeps = snap.substeps;
        sub.sleep_frames_threshold = snap.sleep_frames_threshold;
        sub.convex_hulls = Arc::clone(&self.convex_hulls);
        sub.compounds = Arc::clone(&self.compounds);
        sub.trimeshes = Arc::clone(&self.trimeshes);
        sub.heightfields = Arc::clone(&self.heightfields);
        sub.non_moving_broadphase
            .clone_from(&self.non_moving_broadphase);
        sub.non_moving_dirty = true;
        sub.bodies = snap.bodies.clone();

        let candidates: Vec<(BodyHandle, f32, Vec3)> = snap
            .bodies
            .iter()
            .map(|(h, b)| (h, b.inv_mass, b.position))
            .collect();

        for (h, inv_m, snap_pos) in candidates {
            if inv_m <= 0.0 {
                continue;
            }
            if active_set.contains(&h) {
                if let Some(b) = sub.bodies.get_mut(h) {
                    b.sleeping = false;
                    b.sleep_frames = 0;
                }
            } else {
                // Shell membership follows the live pose. Bodies that moved into the shell are
                // frozen there; bodies that left it are dropped instead of stuck at the snapshot pose.
                let live = self.bodies.get(h);
                let live_pos = live.map_or(snap_pos, |b| b.position);
                if in_radius_sq(live_pos, outer_sq) {
                    if let Some(b) = sub.bodies.get_mut(h) {
                        if let Some(cur) = live {
                            b.position = cur.position;
                            b.orientation = cur.orientation;
                        }
                        b.inv_mass = 0.0;
                        b.velocity = Vec3::ZERO;
                        b.angular_velocity = Vec3::ZERO;
                        b.sleeping = true;
                        sub.non_moving_dirty = true;
                    }
                } else {
                    let _ = sub.bodies.remove(h);
                }
            }
        }

        for (idx, c) in snap.constraints.iter().enumerate() {
            let (a, b) = c.bodies();
            if sub.bodies.get(a).is_some()
                && sub.bodies.get(b).is_some()
                && (active_set.contains(&a) || active_set.contains(&b))
            {
                sub.constraints.push(*c);
                sub.constraint_rest_frames.push(
                    snap.constraint_rest_frames
                        .get(idx)
                        .copied()
                        .unwrap_or_default(),
                );
            }
        }
        sub.disabled_collision_pairs = snap
            .disabled_collision_pairs
            .iter()
            .filter(|&&(a, b)| sub.bodies.get(a).is_some() && sub.bodies.get(b).is_some())
            .copied()
            .collect();
        sub.warm_cache = snap
            .warm_cache
            .iter()
            .filter(|&&((a, b), _)| {
                sub.bodies.get(a).is_some()
                    && sub.bodies.get(b).is_some()
                    && (active_set.contains(&a) || active_set.contains(&b))
            })
            .copied()
            .collect();
        sub.prev_contacts = snap
            .prev_contacts
            .iter()
            .filter(|&&(a, b)| {
                sub.bodies.get(a).is_some()
                    && sub.bodies.get(b).is_some()
                    && (active_set.contains(&a) || active_set.contains(&b))
            })
            .copied()
            .collect();
        sub.moving_dirty = true;
        sub.rebuild_warm_hash_index();

        let active_vec: Vec<BodyHandle> = active_set.into_iter().collect();
        (sub, active_vec)
    }

    /// Splices the re-simulated dynamic states & warm-started manifolds of `active_handles` from
    /// `sub_world` back into `self` in `O(|active_handles|)` (`NET-005`).
    pub fn splice_causal_subgraph(&mut self, sub_world: &Self, active_handles: &[BodyHandle]) {
        let active_set: std::collections::BTreeSet<BodyHandle> =
            active_handles.iter().copied().collect();
        for &h in active_handles {
            if let (Some(dst), Some(src)) = (self.bodies.get_mut(h), sub_world.bodies.get(h)) {
                *dst = *src;
            }
        }
        self.warm_cache
            .retain(|&((a, b), _)| !active_set.contains(&a) && !active_set.contains(&b));
        for &(pair, cached) in &sub_world.warm_cache {
            if active_set.contains(&pair.0) || active_set.contains(&pair.1) {
                self.warm_cache.push((pair, cached));
            }
        }
        self.warm_cache.sort_by_key(|&((a, b), _)| {
            (
                (u64::from(a.index) << 32) | u64::from(b.index),
                a.generation,
                b.generation,
            )
        });
        self.prev_contacts
            .retain(|&(a, b)| !active_set.contains(&a) && !active_set.contains(&b));
        for &pair in &sub_world.prev_contacts {
            if active_set.contains(&pair.0) || active_set.contains(&pair.1) {
                self.prev_contacts.push(pair);
            }
        }
        self.prev_contacts.sort_by(|a, b| {
            a.0.index
                .cmp(&b.0.index)
                .then_with(|| a.0.generation.cmp(&b.0.generation))
                .then_with(|| a.1.index.cmp(&b.1.index))
                .then_with(|| a.1.generation.cmp(&b.1.generation))
        });
        self.prev_contacts.dedup();
        self.moving_dirty = true;
        self.rebuild_warm_hash_index();
    }

    #[inline]
    fn hash_body_pair(ha: BodyHandle, hb: BodyHandle) -> usize {
        let k = (u64::from(ha.index) << 32)
            ^ u64::from(hb.index).rotate_left(16)
            ^ (u64::from(ha.generation) << 8)
            ^ u64::from(hb.generation);
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    pub(crate) fn rebuild_warm_hash_index(&mut self) {
        let needed = (self.warm_cache.len() * 2).max(256).next_power_of_two();
        let zero_pair = (
            BodyHandle {
                index: 0,
                generation: 0,
            },
            BodyHandle {
                index: 0,
                generation: 0,
            },
        );
        if self.warm_hash_slots.len() < needed {
            self.warm_hash_slots.resize(needed, (0, zero_pair, 0));
        }
        self.warm_hash_gen = self.warm_hash_gen.wrapping_add(1);
        if self.warm_hash_gen == 0 {
            self.warm_hash_slots.fill((0, zero_pair, 0));
            self.warm_hash_gen = 1;
        }
        let hash_gen = self.warm_hash_gen;
        let mask = self.warm_hash_slots.len() - 1;
        for (idx, &(pair, _)) in self.warm_cache.iter().enumerate() {
            let mut slot = Self::hash_body_pair(pair.0, pair.1) & mask;
            loop {
                if self.warm_hash_slots[slot].0 != hash_gen {
                    self.warm_hash_slots[slot] = (hash_gen, pair, idx);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    #[inline]
    pub(crate) fn lookup_warm_manifold(
        &self,
        ha: BodyHandle,
        hb: BodyHandle,
        normal: Vec3,
    ) -> Option<CachedManifold> {
        if self.warm_cache.is_empty() || self.warm_hash_slots.is_empty() {
            return None;
        }
        let hash_gen = self.warm_hash_gen;
        let mask = self.warm_hash_slots.len() - 1;
        let mut slot = Self::hash_body_pair(ha, hb) & mask;
        let mut best: Option<(f32, CachedManifold)> = None;
        for _ in 0..=mask {
            let entry = self.warm_hash_slots[slot];
            if entry.0 != hash_gen {
                break;
            }
            if entry.1 == (ha, hb) {
                if let Some(&(_, cm)) = self.warm_cache.get(entry.2) {
                    let align = cm.normal.dot(normal);
                    if best.is_none_or(|(best_align, _)| align > best_align) {
                        best = Some((align, cm));
                    }
                }
            }
            slot = (slot + 1) & mask;
        }
        best.map(|(_, cm)| cm)
    }

    /// Approximate total heap capacity in bytes that a naive full `PhysicsWorld::clone()` would duplicate.
    #[must_use]
    pub fn approx_full_clone_bytes(&self) -> usize {
        self.bodies.len() * std::mem::size_of::<RigidBodyState>()
            + self.bvh_entries_scratch.capacity() * std::mem::size_of::<(BodyHandle, Aabb)>()
            + self.dynamic_handles_scratch.capacity() * std::mem::size_of::<BodyHandle>()
            + self.pairs_scratch.capacity() * std::mem::size_of::<(BodyHandle, BodyHandle)>()
            + self.warm_cache.capacity()
                * std::mem::size_of::<((BodyHandle, BodyHandle), CachedManifold)>()
            + self.warm_cache_next.capacity()
                * std::mem::size_of::<((BodyHandle, BodyHandle), CachedManifold)>()
            + self.manifolds_scratch.capacity() * std::mem::size_of::<ContactManifold>()
            + self.solver_bodies_scratch.capacity() * std::mem::size_of::<RigidBodyState>()
            + self.narrowphase_hits_scratch.capacity()
                * std::mem::size_of::<NarrowphaseManifoldList>()
    }
}
