//! Deterministic Reciprocal Velocity Obstacles (`ORCA` / `RVO2`, van den Berg et al.) local
//! crowd avoidance solver operating on the horizontal XZ plane with zero steady-state heap
//! allocations (`GEN-008`, `AI-002`).

use monorok_core::{Vec2, Vec3};
use monorok_ecs::Entity;

const SPATIAL_HASH_BUCKETS: usize = 1_024;
const EMPTY_LINK: u32 = u32::MAX;

/// Individual steering agent inside a [`CrowdSimulator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdAgent {
    pub id: u32,
    pub entity: Option<Entity>,
    pub position: Vec3,
    pub velocity: Vec3,
    pub preferred_velocity: Vec3,
    pub radius: f32,
    pub max_speed: f32,
    pub time_horizon: f32,
}

#[derive(Clone, Copy, Debug)]
struct OrcaLine {
    point: Vec2,
    direction: Vec2,
}

#[derive(Clone, Debug, Default)]
struct CrowdAgentScratch {
    neighbors: Vec<usize>,
    lines: Vec<OrcaLine>,
    proj_lines: Vec<OrcaLine>,
}

#[inline]
const fn hash_cell(cx: i32, cz: i32) -> usize {
    let h = (cx as u32)
        .wrapping_mul(0x8DA6_B343)
        .wrapping_add((cz as u32).wrapping_mul(0xD816_3841));
    (h as usize) & (SPATIAL_HASH_BUCKETS - 1)
}

#[allow(clippy::too_many_arguments)]
fn collect_neighbors_into(
    count: usize,
    bucket_heads: &[u32],
    agent_cells: &[(i32, i32)],
    agent_next: &[u32],
    idx: usize,
    search_range: f32,
    inv_cell: f32,
    out_neighbors: &mut Vec<usize>,
) {
    out_neighbors.clear();
    let cell_rad = ((search_range * inv_cell).ceil() as i32).max(1);
    let span = i64::from(cell_rad).saturating_mul(2).saturating_add(1);
    let grid_cells = span.saturating_mul(span);

    if grid_cells >= count as i64 {
        // Direct deterministic scan avoids capping `cell_rad` for fast agents while staying O(N).
        for other_idx in 0..count {
            if other_idx != idx {
                out_neighbors.push(other_idx);
            }
        }
        return;
    }

    let (cx, cz) = agent_cells[idx];
    for dz in -cell_rad..=cell_rad {
        for dx in -cell_rad..=cell_rad {
            let qx = cx + dx;
            let qz = cz + dz;
            let mut cur = bucket_heads[hash_cell(qx, qz)];
            while cur != EMPTY_LINK {
                let other_idx = cur as usize;
                if other_idx != idx && agent_cells[other_idx] == (qx, qz) {
                    out_neighbors.push(other_idx);
                }
                cur = agent_next[other_idx];
            }
        }
    }
    out_neighbors.sort_unstable();
}

#[allow(clippy::too_many_arguments)]
fn compute_agent_velocity(
    agents: &[CrowdAgent],
    bucket_heads: &[u32],
    agent_cells: &[(i32, i32)],
    agent_next: &[u32],
    idx: usize,
    inv_cell: f32,
    max_agent_radius: f32,
    dt: f32,
    scratch: &mut CrowdAgentScratch,
) -> Vec3 {
    let ag = agents[idx];
    scratch.lines.clear();
    let search_range = ag.max_speed * ag.time_horizon + ag.radius * 3.0 + max_agent_radius;
    collect_neighbors_into(
        agents.len(),
        bucket_heads,
        agent_cells,
        agent_next,
        idx,
        search_range,
        inv_cell,
        &mut scratch.neighbors,
    );

    let pos_a = Vec2::new(ag.position.x, ag.position.z);
    let vel_a = Vec2::new(ag.velocity.x, ag.velocity.z);
    let mut pref_a = Vec2::new(ag.preferred_velocity.x, ag.preferred_velocity.z);
    let horizon = ag.time_horizon.max(dt);
    let mut has_collision_threat = false;

    for &other_idx in &scratch.neighbors {
        let other = &agents[other_idx];
        let pos_b = Vec2::new(other.position.x, other.position.z);
        let vel_b = Vec2::new(other.velocity.x, other.velocity.z);
        let pref_b = Vec2::new(other.preferred_velocity.x, other.preferred_velocity.z);
        let rel_pos = pos_b - pos_a;
        let dist_sq = rel_pos.length_sq();
        let combined_r = ag.radius + other.radius;
        let max_r = search_range + other.radius;
        if dist_sq > max_r * max_r {
            continue;
        }

        if !has_collision_threat
            && is_collision_threat(rel_pos, pref_a, vel_b, pref_b, combined_r, horizon)
        {
            has_collision_threat = true;
        }

        scratch.lines.push(build_orca_halfplane(
            rel_pos,
            vel_a,
            vel_b,
            combined_r,
            horizon,
            dt,
            idx < other_idx,
        ));
    }

    if has_collision_threat && pref_a.length_sq() > 1e-4 {
        // Only apply deterministic symmetry-breaking nudge when a neighbor actually poses
        // a collision threat (prevents symmetric head-on deadlocks without causing veer!).
        let h = ((ag.id.wrapping_mul(0x9E37_79B9)) & 0xFF) as f32 / 255.0;
        let angle = 0.22 + 0.05 * h;
        let (s, c) = angle.sin_cos();
        pref_a =
            Vec2::new(pref_a.x * c - pref_a.y * s, pref_a.x * s + pref_a.y * c) * (0.95 + 0.05 * h);
    }

    let solved_2d = solve_orca_2d(
        &scratch.lines,
        ag.max_speed,
        pref_a,
        &mut scratch.proj_lines,
    );
    Vec3::new(solved_2d.x, ag.preferred_velocity.y, solved_2d.y)
}

/// Deterministic flat-linked-cell spatial-hashed ORCA local collision-avoidance crowd simulator
/// (`0` heap allocations per [`Self::step`] in steady state!).
#[derive(Clone, Debug)]
pub struct CrowdSimulator {
    pub agents: Vec<CrowdAgent>,
    pub cell_size: f32,
    bucket_heads: Vec<u32>,
    agent_cells: Vec<(i32, i32)>,
    agent_next: Vec<u32>,
    next_vels_scratch: Vec<Vec3>,
    agent_scratch: CrowdAgentScratch,
}

impl Default for CrowdSimulator {
    fn default() -> Self {
        Self::new(4.0)
    }
}

impl CrowdSimulator {
    #[must_use]
    pub fn new(cell_size: f32) -> Self {
        Self {
            agents: Vec::new(),
            cell_size: cell_size.max(0.5),
            bucket_heads: vec![EMPTY_LINK; SPATIAL_HASH_BUCKETS],
            agent_cells: Vec::new(),
            agent_next: Vec::new(),
            next_vels_scratch: Vec::new(),
            agent_scratch: CrowdAgentScratch::default(),
        }
    }

    pub fn add_agent(
        &mut self,
        entity: Option<Entity>,
        position: Vec3,
        radius: f32,
        max_speed: f32,
    ) -> u32 {
        let id = self.agents.len() as u32;
        self.agents.push(CrowdAgent {
            id,
            entity,
            position,
            velocity: Vec3::ZERO,
            preferred_velocity: Vec3::ZERO,
            radius: radius.max(0.1),
            max_speed: max_speed.max(0.1),
            time_horizon: 1.5,
        });
        id
    }

    /// Sets an agent's preferred horizontal velocity toward `goal` clamped by `max_speed`.
    pub fn set_agent_goal(&mut self, agent_idx: usize, goal: Vec3, arrival_radius: f32) {
        let Some(agent) = self.agents.get_mut(agent_idx) else {
            return;
        };
        let to_goal = Vec3::new(goal.x - agent.position.x, 0.0, goal.z - agent.position.z);
        let dist = to_goal.length();
        if dist <= arrival_radius {
            agent.preferred_velocity = Vec3::ZERO;
        } else {
            let speed = agent.max_speed.min(dist * 3.0);
            agent.preferred_velocity = (to_goal / dist) * speed;
        }
    }

    fn build_spatial_hash(&mut self) -> (f32, f32) {
        let count = self.agents.len();
        let inv_cell = 1.0 / self.cell_size;
        self.bucket_heads.fill(EMPTY_LINK);
        self.agent_cells.clear();
        self.agent_cells.reserve(count);
        self.agent_next.resize(count, EMPTY_LINK);

        let mut max_agent_radius = 0.0_f32;
        for ag in &self.agents {
            max_agent_radius = max_agent_radius.max(ag.radius);
            let cx = (ag.position.x * inv_cell).floor() as i32;
            let cz = (ag.position.z * inv_cell).floor() as i32;
            self.agent_cells.push((cx, cz));
        }
        // Insert in reverse order so bucket traversal naturally visits ascending agent indices!
        for idx in (0..count).rev() {
            let (cx, cz) = self.agent_cells[idx];
            let b = hash_cell(cx, cz);
            self.agent_next[idx] = self.bucket_heads[b];
            self.bucket_heads[b] = idx as u32;
        }
        (inv_cell, max_agent_radius)
    }

    /// Computes collision-free ORCA velocities for all agents and integrates positions over `dt`
    /// with **zero** steady-state heap allocations (`GEN-008`).
    pub fn step(&mut self, dt: f32) {
        let count = self.agents.len();
        if dt <= 0.0 || count == 0 {
            return;
        }
        let (inv_cell, max_agent_radius) = self.build_spatial_hash();
        self.next_vels_scratch.clear();
        self.next_vels_scratch.reserve(count);

        for idx in 0..count {
            let nv = compute_agent_velocity(
                &self.agents,
                &self.bucket_heads,
                &self.agent_cells,
                &self.agent_next,
                idx,
                inv_cell,
                max_agent_radius,
                dt,
                &mut self.agent_scratch,
            );
            self.next_vels_scratch.push(nv);
        }

        for (ag, &nv) in self.agents.iter_mut().zip(&self.next_vels_scratch) {
            ag.velocity = nv;
            ag.position += nv * dt;
        }
    }

    /// Parallel ORCA velocity evaluation across `pool` reading an immutable spatial-hash snapshot
    /// and integrating positions deterministically (bit-exact parity with [`Self::step`], `DET-004`).
    pub fn step_parallel(&mut self, pool: &monorok_core::JobPool, dt: f32) {
        let count = self.agents.len();
        if dt <= 0.0 || count == 0 {
            return;
        }
        if pool.worker_count() <= 1 || count < 16 {
            self.step(dt);
            return;
        }
        let (inv_cell, max_agent_radius) = self.build_spatial_hash();
        let chunk_size = (count / (pool.worker_count() * 2)).clamp(4, 64);
        let mut ranges = Vec::with_capacity(count.div_ceil(chunk_size));
        let mut start = 0usize;
        while start < count {
            let end = (start + chunk_size).min(count);
            ranges.push((start, end));
            start = end;
        }

        let agents_ref = &self.agents;
        let bucket_heads_ref = &self.bucket_heads;
        let agent_cells_ref = &self.agent_cells;
        let agent_next_ref = &self.agent_next;

        let chunk_vels = pool.parallel_map_deterministic(&ranges, 1, |_ci, &(lo, hi)| {
            let mut scratch = CrowdAgentScratch::default();
            let mut out = Vec::with_capacity(hi - lo);
            for idx in lo..hi {
                out.push(compute_agent_velocity(
                    agents_ref,
                    bucket_heads_ref,
                    agent_cells_ref,
                    agent_next_ref,
                    idx,
                    inv_cell,
                    max_agent_radius,
                    dt,
                    &mut scratch,
                ));
            }
            out
        });

        for ((lo, _hi), vels) in ranges.into_iter().zip(chunk_vels) {
            for (off, nv) in vels.into_iter().enumerate() {
                let ag = &mut self.agents[lo + off];
                ag.velocity = nv;
                ag.position += nv * dt;
            }
        }
    }
}

#[inline]
fn det2(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Returns `true` iff neighbor at `rel_pos = pos_b - pos_a` is already overlapping or projected
/// to enter the collision disc within `time_horizon` under approaching relative velocity.
#[inline]
fn is_collision_threat(
    rel_pos: Vec2,
    pref_a: Vec2,
    vel_b: Vec2,
    pref_b: Vec2,
    combined_r: f32,
    time_horizon: f32,
) -> bool {
    let dist_sq = rel_pos.length_sq();
    let threat_r = combined_r * 1.15;
    let threat_r_sq = threat_r * threat_r;
    if dist_sq <= combined_r * combined_r {
        return true;
    }

    for rel_v in [pref_a - vel_b, pref_a - pref_b] {
        let closing = rel_v.dot(rel_pos);
        if closing <= 1e-5 {
            continue;
        }
        let v_sq = rel_v.length_sq();
        let t_cpa = (closing / v_sq.max(1e-6)).clamp(0.0, time_horizon);
        let cpa_sep_sq = (rel_pos - rel_v * t_cpa).length_sq();
        if cpa_sep_sq < threat_r_sq {
            return true;
        }
    }
    false
}

fn build_orca_halfplane(
    rel_pos: Vec2,
    vel_a: Vec2,
    vel_b: Vec2,
    combined_r: f32,
    time_horizon: f32,
    dt: f32,
    tie_break_right: bool,
) -> OrcaLine {
    let rel_vel = vel_a - vel_b;
    let dist_sq = rel_pos.length_sq();
    let comb_sq = combined_r * combined_r;

    let (u, direction) = if dist_sq > comb_sq {
        let inv_tau = 1.0 / time_horizon;
        let w = rel_vel - rel_pos * inv_tau;
        let w_len_sq = w.length_sq();
        let dot_p = w.dot(rel_pos);
        if dot_p < 0.0 && dot_p * dot_p > comb_sq * w_len_sq {
            let w_len = w_len_sq.sqrt().max(1e-6);
            let unit_w = w / w_len;
            let dir = Vec2::new(unit_w.y, -unit_w.x);
            let u_vec = unit_w * (combined_r * inv_tau - w_len);
            (u_vec, dir)
        } else {
            let leg = (dist_sq - comb_sq).max(0.0).sqrt();
            let dir = if det2(rel_pos, w) > 0.0 {
                Vec2::new(
                    rel_pos.x * leg - rel_pos.y * combined_r,
                    rel_pos.x * combined_r + rel_pos.y * leg,
                ) / dist_sq
            } else {
                Vec2::new(
                    -(rel_pos.x * leg + rel_pos.y * combined_r),
                    rel_pos.x * combined_r - rel_pos.y * leg,
                ) / dist_sq
            };
            let proj = rel_vel.dot(dir);
            (dir * proj - rel_vel, dir)
        }
    } else {
        let inv_dt = 1.0 / dt.max(1e-4);
        let w = rel_vel - rel_pos * inv_dt;
        let w_len = w.length();
        let unit_w = if w_len > 1e-5 {
            w / w_len
        } else if tie_break_right {
            Vec2::new(1.0, 0.0)
        } else {
            Vec2::new(-1.0, 0.0)
        };
        let dir = Vec2::new(unit_w.y, -unit_w.x);
        let u_vec = unit_w * (combined_r * inv_dt - w_len);
        (u_vec, dir)
    };

    OrcaLine {
        point: vel_a + u * 0.5,
        direction,
    }
}

fn solve_lp1(
    lines: &[OrcaLine],
    line_no: usize,
    radius: f32,
    opt_vel: Vec2,
    direction_opt: bool,
) -> Option<Vec2> {
    let line = &lines[line_no];
    let dot_p = line.point.dot(line.direction);
    let discriminant = dot_p * dot_p + radius * radius - line.point.length_sq();
    if discriminant < 0.0 {
        return None;
    }
    let sqrt_disc = discriminant.sqrt();
    let mut t_left = -dot_p - sqrt_disc;
    let mut t_right = -dot_p + sqrt_disc;

    for prev in &lines[..line_no] {
        let denom = det2(line.direction, prev.direction);
        let numer = det2(prev.direction, line.point - prev.point);
        if denom.abs() <= 1e-6 {
            if numer < 0.0 {
                return None;
            }
            continue;
        }
        let t = numer / denom;
        if denom >= 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }
        if t_left > t_right {
            return None;
        }
    }

    let t_star = if direction_opt {
        if opt_vel.dot(line.direction) > 0.0 {
            t_right
        } else {
            t_left
        }
    } else {
        (line.direction.dot(opt_vel - line.point)).clamp(t_left, t_right)
    };
    Some(line.point + line.direction * t_star)
}

fn solve_lp2(lines: &[OrcaLine], radius: f32, opt_vel: Vec2, direction_opt: bool) -> (usize, Vec2) {
    let mut result = if direction_opt {
        opt_vel * radius
    } else if opt_vel.length_sq() > radius * radius {
        opt_vel.normalize_or_zero() * radius
    } else {
        opt_vel
    };

    for (i, line) in lines.iter().enumerate() {
        if det2(line.direction, line.point - result) > 0.0 {
            if let Some(updated) = solve_lp1(lines, i, radius, opt_vel, direction_opt) {
                result = updated;
            } else {
                return (i, result);
            }
        }
    }
    (lines.len(), result)
}

fn solve_orca_2d(
    lines: &[OrcaLine],
    max_speed: f32,
    pref_vel: Vec2,
    proj_lines: &mut Vec<OrcaLine>,
) -> Vec2 {
    let (fail_line, mut result) = solve_lp2(lines, max_speed, pref_vel, false);
    if fail_line < lines.len() {
        let mut distance = 0.0_f32;
        for i in fail_line..lines.len() {
            if det2(lines[i].direction, lines[i].point - result) > distance {
                proj_lines.clear();
                proj_lines.reserve(i);
                for prev in &lines[..i] {
                    let det_d = det2(lines[i].direction, prev.direction);
                    let pt = if det_d.abs() <= 1e-6 {
                        if lines[i].direction.dot(prev.direction) > 0.0 {
                            continue;
                        }
                        (lines[i].point + prev.point) * 0.5
                    } else {
                        lines[i].point
                            + lines[i].direction
                                * (det2(prev.direction, lines[i].point - prev.point) / det_d)
                    };
                    let dir = (prev.direction - lines[i].direction).normalize_or_zero();
                    proj_lines.push(OrcaLine {
                        point: pt,
                        direction: dir,
                    });
                }
                let opt_dir = Vec2::new(-lines[i].direction.y, lines[i].direction.x);
                let (proj_fail, candidate) = solve_lp2(proj_lines, max_speed, opt_dir, true);
                if proj_fail == proj_lines.len() {
                    result = candidate;
                }
                distance = det2(lines[i].direction, lines[i].point - result);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowd_agent_walks_straight_with_non_colliding_rear_neighbor() {
        let mut crowd = CrowdSimulator::new(4.0);
        // Agent 0 at origin moving straight along +X; Agent 1 behind at (-2, 0, 0) standing still.
        crowd.add_agent(None, Vec3::ZERO, 0.4, 3.0);
        crowd.add_agent(None, Vec3::new(-2.0, 0.0, 0.0), 0.4, 3.0);

        for _ in 0..60 {
            crowd.set_agent_goal(0, Vec3::new(20.0, 0.0, 0.0), 0.1);
            crowd.set_agent_goal(1, Vec3::new(-2.0, 0.0, 0.0), 0.1);
            crowd.step(1.0 / 60.0);
        }

        let pos0 = crowd.agents[0].position;
        assert!(
            pos0.x > 2.5,
            "agent 0 should advance along +X, got {pos0:?}"
        );
        assert!(
            pos0.z.abs() < 1.0e-4,
            "agent 0 veered laterally despite non-colliding rear neighbor: {pos0:?}"
        );
    }

    #[test]
    fn fast_crowd_agent_detects_oncoming_neighbor_beyond_six_cells() {
        // Small cell_size=1.0 with fast agent (max_speed=20, time_horizon=1.5 -> search_range > 30 cells).
        let mut crowd = CrowdSimulator::new(1.0);
        crowd.add_agent(None, Vec3::new(0.0, 0.0, 0.0), 0.5, 20.0);
        crowd.add_agent(None, Vec3::new(15.0, 0.0, 0.0), 0.5, 20.0);

        let mut min_sep = f32::INFINITY;
        for _ in 0..120 {
            crowd.set_agent_goal(0, Vec3::new(30.0, 0.0, 0.0), 0.2);
            crowd.set_agent_goal(1, Vec3::new(-15.0, 0.0, 0.0), 0.2);
            crowd.step(1.0 / 60.0);
            let sep = (crowd.agents[0].position - crowd.agents[1].position).length();
            min_sep = min_sep.min(sep);
        }
        assert!(
            min_sep > 0.85,
            "fast agents collided across >6 cells: min_sep={min_sep}"
        );
    }

    #[test]
    fn crowd_step_parallel_is_bit_exact_with_sequential_step() {
        let mut seq = CrowdSimulator::new(3.0);
        let mut par = CrowdSimulator::new(3.0);
        let n = 64usize;
        let radius = 12.0_f32;
        for i in 0..n {
            let ang = std::f32::consts::TAU * (i as f32) / (n as f32);
            let pos = Vec3::new(ang.cos() * radius, 0.0, ang.sin() * radius);
            seq.add_agent(None, pos, 0.45, 3.5);
            par.add_agent(None, pos, 0.45, 3.5);
        }

        let pool = monorok_core::JobPool::new(4);
        for _tick in 0..20 {
            for i in 0..n {
                let ang = std::f32::consts::TAU * (i as f32) / (n as f32) + std::f32::consts::PI;
                let goal = Vec3::new(ang.cos() * radius, 0.0, ang.sin() * radius);
                seq.set_agent_goal(i, goal, 0.2);
                par.set_agent_goal(i, goal, 0.2);
            }
            seq.step(1.0 / 60.0);
            par.step_parallel(&pool, 1.0 / 60.0);
        }

        for i in 0..n {
            let a = seq.agents[i];
            let b = par.agents[i];
            assert_eq!(a.position.x.to_bits(), b.position.x.to_bits());
            assert_eq!(a.position.y.to_bits(), b.position.y.to_bits());
            assert_eq!(a.position.z.to_bits(), b.position.z.to_bits());
            assert_eq!(a.velocity.x.to_bits(), b.velocity.x.to_bits());
            assert_eq!(a.velocity.y.to_bits(), b.velocity.y.to_bits());
            assert_eq!(a.velocity.z.to_bits(), b.velocity.z.to_bits());
        }
    }
}
