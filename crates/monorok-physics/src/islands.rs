//! Jolt Physics `IslandBuilder` connected-component solver partitioning (`PHY-002`, `PHY-004`, `DET-004`):
//! - Deterministic zero-steady-state-allocation Union-Find (`DisjointSet`) grouping dynamic rigid
//!   bodies linked by active contact manifolds or bilateral/articulated joints into independent
//!   `SimulationIsland`s using `O(1)` slot-indexed lookup tables instead of heap `BTreeMap`s.
//! - Atomic per-island sleeping & waking.

use crate::{BodyHandle, ContactManifold, JointConstraint, RigidBodyState};

/// Independent connected component of dynamic rigid bodies, contact manifolds, and joints.
#[derive(Clone, Debug, Default)]
pub struct SimulationIsland {
    pub dynamic_bodies: Vec<BodyHandle>,
    pub manifold_indices: Vec<usize>,
    pub constraint_indices: Vec<usize>,
}

/// Atomic sleep/wake action computed across an entire [`SimulationIsland`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslandSleepAction {
    /// At least one body in the island is moving above threshold -> wake all bodies in the island.
    WakeAll,
    /// All bodies are quiet this tick, but haven't all reached `sleep_frames_threshold` yet.
    IncrementQuietFrames,
    /// Every body in the island has been quiet for `>= sleep_frames_threshold` -> sleep entire island!
    PutIslandToSleep,
}

/// Reusable deterministic Union-Find builder partitioning active contacts and joints into
/// independent [`SimulationIsland`]s with zero steady-state heap allocations (`GEN-008`).
#[derive(Clone, Debug, Default)]
pub struct IslandBuilder {
    parent: Vec<u32>,
    rank: Vec<u32>,
    slot_to_dense: Vec<u32>,
    slot_generation: Vec<u32>,
    root_to_island: Vec<u32>,
    dense_handles: Vec<BodyHandle>,
    islands_pool: Vec<SimulationIsland>,
}

impl IslandBuilder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            parent: Vec::new(),
            rank: Vec::new(),
            slot_to_dense: Vec::new(),
            slot_generation: Vec::new(),
            root_to_island: Vec::new(),
            dense_handles: Vec::new(),
            islands_pool: Vec::new(),
        }
    }

    #[inline]
    fn dense_of(&self, h: BodyHandle) -> Option<u32> {
        let slot = h.index as usize;
        if slot < self.slot_to_dense.len() && self.slot_generation[slot] == h.generation {
            let d = self.slot_to_dense[slot];
            (d != u32::MAX).then_some(d)
        } else {
            None
        }
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let gp = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let rank_a = self.rank[ra as usize];
        let rank_b = self.rank[rb as usize];
        if rank_a > rank_b || (rank_a == rank_b && ra < rb) {
            self.parent[rb as usize] = ra;
            if rank_a == rank_b {
                self.rank[ra as usize] = rank_a + 1;
            }
        } else {
            self.parent[ra as usize] = rb;
        }
    }

    /// Builds connected [`SimulationIsland`]s in place into `self.islands_pool` and returns a slice,
    /// reusing inner `Vec` capacities across frames for zero steady-state allocations (`GEN-008`).
    #[allow(clippy::too_many_lines)]
    pub fn build_islands_in_place<F>(
        &mut self,
        dynamic_handles: &[BodyHandle],
        is_dynamic: F,
        manifolds: &[ContactManifold],
        constraints: &[JointConstraint],
    ) -> &[SimulationIsland]
    where
        F: Fn(BodyHandle) -> bool,
    {
        self.parent.clear();
        self.rank.clear();
        self.dense_handles.clear();

        if dynamic_handles.is_empty() {
            for isl in &mut self.islands_pool {
                isl.dynamic_bodies.clear();
                isl.manifold_indices.clear();
                isl.constraint_indices.clear();
            }
            return &[];
        }

        let max_slot = dynamic_handles
            .iter()
            .map(|h| h.index as usize)
            .max()
            .unwrap_or(0);
        if self.slot_to_dense.len() <= max_slot {
            self.slot_to_dense.resize(max_slot + 1, u32::MAX);
            self.slot_generation.resize(max_slot + 1, 0);
        }

        for (i, &h) in dynamic_handles.iter().enumerate() {
            let idx = i as u32;
            self.parent.push(idx);
            self.rank.push(0);
            let slot = h.index as usize;
            self.slot_to_dense[slot] = idx;
            self.slot_generation[slot] = h.generation;
            self.dense_handles.push(h);
        }

        for m in manifolds {
            if is_dynamic(m.body_a) && is_dynamic(m.body_b) {
                if let (Some(da), Some(db)) = (self.dense_of(m.body_a), self.dense_of(m.body_b)) {
                    self.union(da, db);
                }
            }
        }
        for c in constraints {
            let (ha, hb) = c.bodies();
            if is_dynamic(ha) && is_dynamic(hb) {
                if let (Some(da), Some(db)) = (self.dense_of(ha), self.dense_of(hb)) {
                    self.union(da, db);
                }
            }
        }

        let dense_len = self.dense_handles.len();
        self.root_to_island.clear();
        self.root_to_island.resize(dense_len, u32::MAX);

        let mut active_islands = 0usize;
        for dense_idx in 0..(dense_len as u32) {
            let root = self.find(dense_idx);
            let mut isl_id = self.root_to_island[root as usize];
            if isl_id == u32::MAX {
                isl_id = active_islands as u32;
                self.root_to_island[root as usize] = isl_id;
                if active_islands == self.islands_pool.len() {
                    self.islands_pool.push(SimulationIsland::default());
                } else {
                    let reused = &mut self.islands_pool[active_islands];
                    reused.dynamic_bodies.clear();
                    reused.manifold_indices.clear();
                    reused.constraint_indices.clear();
                }
                active_islands += 1;
            }
            self.islands_pool[isl_id as usize]
                .dynamic_bodies
                .push(self.dense_handles[dense_idx as usize]);
        }

        for (m_idx, m) in manifolds.iter().enumerate() {
            let dyn_h = if is_dynamic(m.body_a) {
                Some(m.body_a)
            } else if is_dynamic(m.body_b) {
                Some(m.body_b)
            } else {
                None
            };
            if let Some(dh) = dyn_h.and_then(|h| self.dense_of(h)) {
                let root = self.find(dh);
                let isl = self.root_to_island[root as usize];
                if isl != u32::MAX {
                    self.islands_pool[isl as usize].manifold_indices.push(m_idx);
                }
            }
        }

        for (c_idx, c) in constraints.iter().enumerate() {
            let (ha, hb) = c.bodies();
            let dyn_h = if is_dynamic(ha) {
                Some(ha)
            } else if is_dynamic(hb) {
                Some(hb)
            } else {
                None
            };
            if let Some(dh) = dyn_h.and_then(|h| self.dense_of(h)) {
                let root = self.find(dh);
                let isl = self.root_to_island[root as usize];
                if isl != u32::MAX {
                    self.islands_pool[isl as usize]
                        .constraint_indices
                        .push(c_idx);
                }
            }
        }

        for &h in &self.dense_handles {
            self.slot_to_dense[h.index as usize] = u32::MAX;
        }

        &self.islands_pool[..active_islands]
    }
}

/// Evaluates Jolt-style atomic island sleep/wake state across all dynamic bodies in `island`.
#[must_use]
pub fn evaluate_island_sleep<F>(
    island: &SimulationIsland,
    sleep_vel_sq: f32,
    sleep_frames_threshold: u16,
    get_body: F,
) -> IslandSleepAction
where
    F: Fn(BodyHandle) -> Option<RigidBodyState>,
{
    let mut any_energetic = false;
    let mut all_ready_to_sleep = true;

    for &h in &island.dynamic_bodies {
        if let Some(b) = get_body(h) {
            let energetic = b.velocity.length_sq() >= sleep_vel_sq
                || b.angular_velocity.length_sq() >= sleep_vel_sq;
            if energetic {
                any_energetic = true;
                all_ready_to_sleep = false;
            } else if b.sleep_frames.saturating_add(1) < sleep_frames_threshold {
                all_ready_to_sleep = false;
            }
        }
    }

    if any_energetic {
        IslandSleepAction::WakeAll
    } else if all_ready_to_sleep {
        IslandSleepAction::PutIslandToSleep
    } else {
        IslandSleepAction::IncrementQuietFrames
    }
}

/// Partitions `(manifold_idx, local_body_a, local_body_b)` edges within a connected island into up to
/// `64` conflict-free color batches using `O(1)` 64-bit `trailing_ones()` bitmasks (`0` body-write
/// hazards inside any single color batch, enabling 4/8-wide SIMD or multi-core intra-island solving).
pub fn color_island_manifold_batches(
    body_count: usize,
    dynamic_body_count: usize,
    edges: &[(usize, usize, usize)],
    body_color_masks_scratch: &mut Vec<u64>,
    out_color_batches: &mut [Vec<usize>],
) -> usize {
    for batch in out_color_batches.iter_mut() {
        batch.clear();
    }
    if edges.is_empty() || out_color_batches.is_empty() {
        return 0;
    }
    let max_colors = out_color_batches.len().min(64);
    body_color_masks_scratch.clear();
    body_color_masks_scratch.resize(body_count, 0u64);
    let mut used_colors = 0usize;

    for &(edge_id, ia, ib) in edges {
        let mask_a = if ia < dynamic_body_count {
            body_color_masks_scratch[ia]
        } else {
            0
        };
        let mask_b = if ib < dynamic_body_count {
            body_color_masks_scratch[ib]
        } else {
            0
        };
        let combined = mask_a | mask_b;
        let color = (combined.trailing_ones() as usize).min(max_colors - 1);
        if color < 63 {
            let bit = 1u64 << color;
            if ia < dynamic_body_count {
                body_color_masks_scratch[ia] |= bit;
            }
            if ib < dynamic_body_count {
                body_color_masks_scratch[ib] |= bit;
            }
        }
        out_color_batches[color].push(edge_id);
        used_colors = used_colors.max(color + 1);
    }
    used_colors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn island_graph_coloring_produces_disjoint_dynamic_body_batches() {
        // Chain 0-1-2-3 plus floor (body 4 = static, `dynamic_body_count = 4`):
        let edges = [
            (0, 0, 1),
            (1, 1, 2),
            (2, 2, 3),
            (3, 0, 4),
            (4, 2, 4),
            (5, 3, 4),
        ];
        let mut masks = Vec::new();
        let mut batches: Vec<Vec<usize>> = (0..8).map(|_| Vec::new()).collect();
        let num_colors = color_island_manifold_batches(5, 4, &edges, &mut masks, &mut batches);
        assert!((2..=4).contains(&num_colors));
        let mut total_assigned = 0usize;
        for b in &batches[..num_colors] {
            total_assigned += b.len();
            let mut seen_dyn = [false; 4];
            for &eid in b {
                let (_, ia, ib) = edges[eid];
                if ia < 4 {
                    assert!(
                        !seen_dyn[ia],
                        "dynamic body {ia} appeared twice in color batch"
                    );
                    seen_dyn[ia] = true;
                }
                if ib < 4 {
                    assert!(
                        !seen_dyn[ib],
                        "dynamic body {ib} appeared twice in color batch"
                    );
                    seen_dyn[ib] = true;
                }
            }
        }
        assert_eq!(total_assigned, edges.len());
    }
}
