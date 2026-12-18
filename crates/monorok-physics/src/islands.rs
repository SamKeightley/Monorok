//! Connected-component island partitioning for the solver (`PHY-002`, `PHY-004`, `DET-004`):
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
    active_islands: usize,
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
            active_islands: 0,
        }
    }

    /// Returns the most recently built [`SimulationIsland`] slice without rebuilding.
    #[must_use]
    pub fn islands(&self) -> &[SimulationIsland] {
        &self.islands_pool[..self.active_islands]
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
            self.active_islands = 0;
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

        self.active_islands = active_islands;
        &self.islands_pool[..active_islands]
    }
}

/// Evaluates atomic island sleep and wake across all dynamic bodies in `island`.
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
            let lin_sq = b.velocity.length_sq();
            let ang_sq = b.angular_velocity.length_sq();
            let energetic = !crate::vec3_is_finite(b.velocity)
                || !crate::vec3_is_finite(b.angular_velocity)
                || !lin_sq.is_finite()
                || !ang_sq.is_finite()
                || lin_sq >= sleep_vel_sq
                || ang_sq >= sleep_vel_sq;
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

/// Partitions `(manifold_idx, local_body_a, local_body_b)` edges within a connected island into
/// conflict-free color batches using `O(1)` 64-bit `trailing_ones()` multi-word bitmasks (`0`
/// body-write hazards inside any parallel color batch, enabling 4/8-wide SIMD or multi-core
/// intra-island solving).
///
/// If an edge's incident dynamic bodies exhaust all `out_color_batches.len()` slots, the overflow
/// edge is placed in the final slot (`out_color_batches.last()`), which callers should run
/// sequentially when `used_colors == out_color_batches.len()`. For guaranteed conflict-free
/// dynamic batch allocation at arbitrary vertex degrees, use [`color_island_manifold_batches_dynamic`].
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
    let dyn_limit = dynamic_body_count.min(body_count);
    let max_colors = out_color_batches.len();
    let words_per_body = max_colors.div_ceil(64).max(1);
    body_color_masks_scratch.clear();
    body_color_masks_scratch.resize(dyn_limit.saturating_mul(words_per_body), 0u64);
    let mut used_colors = 0usize;

    for &(edge_id, ia, ib) in edges {
        let mut chosen_color: Option<usize> = None;
        for word in 0..words_per_body {
            let mask_a = if ia < dyn_limit {
                body_color_masks_scratch[ia * words_per_body + word]
            } else {
                0
            };
            let mask_b = if ib < dyn_limit {
                body_color_masks_scratch[ib * words_per_body + word]
            } else {
                0
            };
            let free_bit = (mask_a | mask_b).trailing_ones() as usize;
            if free_bit < 64 {
                let candidate = word * 64 + free_bit;
                if candidate < max_colors {
                    let bit = 1u64 << free_bit;
                    if ia < dyn_limit {
                        body_color_masks_scratch[ia * words_per_body + word] |= bit;
                    }
                    if ib < dyn_limit {
                        body_color_masks_scratch[ib * words_per_body + word] |= bit;
                    }
                    chosen_color = Some(candidate);
                    break;
                }
            }
        }
        let color = chosen_color.unwrap_or(max_colors - 1);
        out_color_batches[color].push(edge_id);
        used_colors = used_colors.max(color + 1);
    }
    used_colors
}

/// Unbounded conflict-free variant of [`color_island_manifold_batches`] that dynamically grows
/// `out_color_batches` for arbitrarily high-degree hubs so no batch ever contains a write hazard.
pub fn color_island_manifold_batches_dynamic(
    body_count: usize,
    dynamic_body_count: usize,
    edges: &[(usize, usize, usize)],
    body_color_masks_scratch: &mut Vec<u64>,
    out_color_batches: &mut Vec<Vec<usize>>,
) -> usize {
    for batch in out_color_batches.iter_mut() {
        batch.clear();
    }
    if edges.is_empty() {
        return 0;
    }
    let dyn_limit = dynamic_body_count.min(body_count);
    let mut degrees = vec![0usize; dyn_limit];
    let mut max_deg = 0usize;
    for &(_, ia, ib) in edges {
        if ia < dyn_limit {
            degrees[ia] += 1;
            max_deg = max_deg.max(degrees[ia]);
        }
        if ib < dyn_limit && ib != ia {
            degrees[ib] += 1;
            max_deg = max_deg.max(degrees[ib]);
        }
    }
    // Greedy edge coloring never exceeds `2 * max_deg - 1` colors.
    let color_cap = max_deg.saturating_mul(2).max(1);
    let words_per_body = color_cap.div_ceil(64).max(1);
    body_color_masks_scratch.clear();
    body_color_masks_scratch.resize(dyn_limit.saturating_mul(words_per_body), 0u64);
    let mut used_colors = 0usize;

    for &(edge_id, ia, ib) in edges {
        let mut color = 0usize;
        for word in 0..words_per_body {
            let mask_a = if ia < dyn_limit {
                body_color_masks_scratch[ia * words_per_body + word]
            } else {
                0
            };
            let mask_b = if ib < dyn_limit {
                body_color_masks_scratch[ib * words_per_body + word]
            } else {
                0
            };
            let free_bit = (mask_a | mask_b).trailing_ones() as usize;
            if free_bit < 64 {
                color = word * 64 + free_bit;
                let bit = 1u64 << free_bit;
                if ia < dyn_limit {
                    body_color_masks_scratch[ia * words_per_body + word] |= bit;
                }
                if ib < dyn_limit {
                    body_color_masks_scratch[ib * words_per_body + word] |= bit;
                }
                break;
            }
        }
        if color >= out_color_batches.len() {
            out_color_batches.resize_with(color + 1, Vec::new);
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

    #[test]
    fn island_coloring_handles_oob_dynamic_count_and_high_degree_hubs() {
        // Degree-80 star graph centered on dynamic body 0 (> 64 colors!).
        let edges: Vec<(usize, usize, usize)> = (0..80).map(|i| (i, 0, i + 1)).collect();
        let mut masks = Vec::new();
        // Deliberately pass dynamic_body_count > body_count to confirm no OOB panic.
        let mut fixed_batches: Vec<Vec<usize>> = (0..96).map(|_| Vec::new()).collect();
        let used = color_island_manifold_batches(81, 200, &edges, &mut masks, &mut fixed_batches);
        assert_eq!(used, 80);
        for batch in &fixed_batches[..used] {
            assert_eq!(batch.len(), 1, "star hub edges must be conflict-free");
        }

        // Dynamic batch allocation grows automatically for arbitrary degrees.
        let mut dyn_batches: Vec<Vec<usize>> = Vec::new();
        let used_dyn =
            color_island_manifold_batches_dynamic(81, 200, &edges, &mut masks, &mut dyn_batches);
        assert_eq!(used_dyn, 80);
        for batch in &dyn_batches[..used_dyn] {
            assert_eq!(batch.len(), 1);
        }
    }
}
