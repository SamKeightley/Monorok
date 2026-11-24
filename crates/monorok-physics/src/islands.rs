//! Jolt Physics `IslandBuilder` connected-component solver partitioning (`PHY-002`, `PHY-004`, `DET-004`):
//! - Deterministic Union-Find (`DisjointSet`) grouping dynamic rigid bodies linked by active
//!   contact manifolds or bilateral/articulated joints into independent `SimulationIsland`s.
//! - Atomic per-island sleeping & waking (preventing partial-stack collapse where a bottom body
//!   sleeps out-of-sync with bodies resting atop it or attached via joints).

use std::collections::BTreeMap;

use crate::{BodyHandle, ContactManifold, DistanceJoint, JointConstraint, RigidBodyState};

/// Independent connected component of dynamic rigid bodies, contact manifolds, and joints
/// matching Jolt Physics's `IslandBuilder` output.
#[derive(Clone, Debug, Default)]
pub struct SimulationIsland {
    pub dynamic_bodies: Vec<BodyHandle>,
    pub manifold_indices: Vec<usize>,
    pub constraint_indices: Vec<usize>,
    pub distance_joint_indices: Vec<usize>,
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
/// independent [`SimulationIsland`]s with zero steady-state heap growth.
#[derive(Clone, Debug, Default)]
pub struct IslandBuilder {
    parent: Vec<u32>,
    rank: Vec<u32>,
    handle_to_dense: BTreeMap<(u32, u32), u32>,
    dense_handles: Vec<BodyHandle>,
}

impl IslandBuilder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            parent: Vec::new(),
            rank: Vec::new(),
            handle_to_dense: BTreeMap::new(),
            dense_handles: Vec::new(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let gp = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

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

    /// Builds connected [`SimulationIsland`]s over `dynamic_handles`, linking any pair of dynamic
    /// bodies that share a contact manifold or joint (static/kinematic bodies act as ground anchors
    /// and never merge unrelated islands, matching Jolt's `IslandBuilder`).
    #[allow(clippy::too_many_lines)]
    pub fn build_islands<F>(
        &mut self,
        dynamic_handles: &[BodyHandle],
        is_dynamic: F,
        manifolds: &[ContactManifold],
        constraints: &[JointConstraint],
        distance_joints: &[DistanceJoint],
    ) -> Vec<SimulationIsland>
    where
        F: Fn(BodyHandle) -> bool,
    {
        self.parent.clear();
        self.rank.clear();
        self.handle_to_dense.clear();
        self.dense_handles.clear();

        if dynamic_handles.is_empty() {
            return Vec::new();
        }

        for (i, &h) in dynamic_handles.iter().enumerate() {
            let idx = i as u32;
            self.parent.push(idx);
            self.rank.push(0);
            self.handle_to_dense.insert((h.index, h.generation), idx);
            self.dense_handles.push(h);
        }

        let link_pair = |ha: BodyHandle, hb: BodyHandle, uf: &mut Self| {
            if is_dynamic(ha) && is_dynamic(hb) {
                if let (Some(&da), Some(&db)) = (
                    uf.handle_to_dense.get(&(ha.index, ha.generation)),
                    uf.handle_to_dense.get(&(hb.index, hb.generation)),
                ) {
                    uf.union(da, db);
                }
            }
        };

        for m in manifolds {
            link_pair(m.body_a, m.body_b, self);
        }
        for c in constraints {
            let (ha, hb) = c.bodies();
            link_pair(ha, hb, self);
        }
        for dj in distance_joints {
            link_pair(dj.body_a, dj.body_b, self);
        }

        let mut root_to_island: BTreeMap<u32, usize> = BTreeMap::new();
        let mut islands: Vec<SimulationIsland> = Vec::new();

        for dense_idx in 0..(self.dense_handles.len() as u32) {
            let root = self.find(dense_idx);
            let island_idx = *root_to_island.entry(root).or_insert_with(|| {
                let id = islands.len();
                islands.push(SimulationIsland::default());
                id
            });
            islands[island_idx]
                .dynamic_bodies
                .push(self.dense_handles[dense_idx as usize]);
        }

        let owner_island =
            |ha: BodyHandle, hb: BodyHandle, uf: &mut Self, map: &BTreeMap<u32, usize>| {
                let key = if is_dynamic(ha) {
                    Some((ha.index, ha.generation))
                } else if is_dynamic(hb) {
                    Some((hb.index, hb.generation))
                } else {
                    None
                }?;
                let dense = *uf.handle_to_dense.get(&key)?;
                let root = uf.find(dense);
                map.get(&root).copied()
            };

        for (m_idx, m) in manifolds.iter().enumerate() {
            if let Some(isl) = owner_island(m.body_a, m.body_b, self, &root_to_island) {
                islands[isl].manifold_indices.push(m_idx);
            }
        }
        for (c_idx, c) in constraints.iter().enumerate() {
            let (ha, hb) = c.bodies();
            if let Some(isl) = owner_island(ha, hb, self, &root_to_island) {
                islands[isl].constraint_indices.push(c_idx);
            }
        }
        for (j_idx, dj) in distance_joints.iter().enumerate() {
            if let Some(isl) = owner_island(dj.body_a, dj.body_b, self, &root_to_island) {
                islands[isl].distance_joint_indices.push(j_idx);
            }
        }

        islands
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
