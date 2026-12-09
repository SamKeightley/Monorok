//! Pre-Cognitive Speculative Intent Asset & `VSM` Shadow-Page Streamer (`SpeculativeSectorStreamer`, `SPEC.md AST-010`, `REN-M11`).
//!
//! Traditional world & shadow streamers linearly extrapolate `pos + vel * 1.5s`, which completely
//! fails at `90°` T-junctions, blind corridor corners, and doorway breaches—causing mip pop-in and
//! `VSM` shadow-page faults the instant the player snaps their mouse around a corner!
//!
//! [`SpeculativeSectorStreamer`] rolls out `6` parallel **Speculative Player-Intent Branches** across
//! [`JobPool`] against registered obstacle wall AABBs over `horizon_s` (`1.5–2.0 s`):
//! - `ContinueForward`, `SnapLeft90`, `SnapRight90`, `BreachLeft45`, `BreachRight45`, `AboutFace180`.
//! - When forward motion hits a T-junction bulkhead, probability mass automatically redistributes
//!   onto open lateral corridors (`SnapLeft90` / `SnapRight90`), prefetching both [`SectorCoord`]
//!   asset packs AND [`VSM_PAGE_GRID_DIM`] (`64×64`) clipmap shadow pages `1.5 s` *before* the turn!

use std::collections::BTreeMap;

use monorok_core::{JobPool, Vec3, WorldPos64};
use monorok_rhi::VSM_PAGE_GRID_DIM;

use crate::streaming::{SectorCoord, SectorStreamEvent, WorldSectorStreamer};

/// Canonical player steering/maneuver archetype rolled out speculatively (`AST-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlayerIntentBranch {
    ContinueForward = 0,
    SnapLeft90 = 1,
    SnapRight90 = 2,
    BreachLeft45 = 3,
    BreachRight45 = 4,
    AboutFace180 = 5,
}

impl PlayerIntentBranch {
    pub const ALL: [Self; 6] = [
        Self::ContinueForward,
        Self::SnapLeft90,
        Self::SnapRight90,
        Self::BreachLeft45,
        Self::BreachRight45,
        Self::AboutFace180,
    ];

    #[must_use]
    pub const fn prior_weight(self) -> f32 {
        match self {
            Self::ContinueForward => 0.36,
            Self::SnapLeft90 | Self::SnapRight90 => 0.21,
            Self::BreachLeft45 | Self::BreachRight45 => 0.08,
            Self::AboutFace180 => 0.06,
        }
    }

    #[must_use]
    pub const fn yaw_offset_rad(self) -> f32 {
        match self {
            Self::ContinueForward => 0.0,
            Self::SnapLeft90 => std::f32::consts::FRAC_PI_2,
            Self::SnapRight90 => -std::f32::consts::FRAC_PI_2,
            Self::BreachLeft45 => std::f32::consts::FRAC_PI_4,
            Self::BreachRight45 => -std::f32::consts::FRAC_PI_4,
            Self::AboutFace180 => std::f32::consts::PI,
        }
    }
}

/// Probability-ranked exterior/interior world sector scheduled for speculative prefetch (`AST-010`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictedSectorPrefetch {
    pub coord: SectorCoord,
    pub probability: f32,
    pub earliest_arrival_s: f32,
}

/// Probability-ranked Virtual Shadow Map (`VSM`) clipmap page scheduled for pre-rendering (`REN-M11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictedVsmPagePrefetch {
    pub cascade: u32,
    pub page_x: u32,
    pub page_y: u32,
    pub probability: f32,
}

/// Complete speculative prefetch schedule produced by [`SpeculativeSectorStreamer::predict_prefetch_plan`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeculativePrefetchPlan {
    pub sectors: Vec<PredictedSectorPrefetch>,
    pub vsm_pages: Vec<PredictedVsmPagePrefetch>,
}

/// Speculative multi-branch world sector & `VSM` page prefetcher (`AST-010`, `REN-M11`).
#[derive(Clone, Debug)]
pub struct SpeculativeSectorStreamer {
    pub horizon_s: f32,
    pub step_dt_s: f32,
    pub agent_radius_m: f32,
    pub vsm_cascade0_extent_m: f32,
    solid_wall_aabbs: Vec<(Vec3, Vec3)>,
}

impl Default for SpeculativeSectorStreamer {
    fn default() -> Self {
        Self::new(1.6, 0.10)
    }
}

impl SpeculativeSectorStreamer {
    #[must_use]
    pub fn new(horizon_s: f32, step_dt_s: f32) -> Self {
        Self {
            horizon_s: horizon_s.clamp(0.25, 5.0),
            step_dt_s: step_dt_s.clamp(0.02, 0.25),
            agent_radius_m: 0.38,
            vsm_cascade0_extent_m: 64.0,
            solid_wall_aabbs: Vec::new(),
        }
    }

    pub fn clear_walls(&mut self) {
        self.solid_wall_aabbs.clear();
    }

    pub fn add_wall_aabb(&mut self, min: Vec3, max: Vec3) {
        self.solid_wall_aabbs.push((min.min(max), min.max(max)));
    }

    /// Naive linear `pos + vel * horizon_s` sector prediction (provided as baseline comparison).
    #[must_use]
    pub fn linear_extrapolated_sector(
        observer_pos: Vec3,
        velocity_mps: Vec3,
        horizon_s: f32,
        sector_size_m: f64,
    ) -> SectorCoord {
        let end = observer_pos + velocity_mps * horizon_s;
        SectorCoord::from_world_pos64(
            WorldPos64::from_f64(f64::from(end.x), f64::from(end.y), f64::from(end.z)),
            sector_size_m,
        )
    }

    /// Rolls out all `6` [`PlayerIntentBranch`]es in parallel across `pool`, sliding along
    /// corridors & turning into open T-junctions/doorways to emit probability-ranked [`SectorCoord`]
    /// and `VSM` clipmap page prefetch lists!
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn predict_prefetch_plan(
        &self,
        observer_pos: Vec3,
        observer_forward: Vec3,
        current_speed_mps: f32,
        sector_size_m: f64,
        pool: &JobPool,
    ) -> SpeculativePrefetchPlan {
        let speed = current_speed_mps.max(4.5);
        let fwd_flat = Vec3::new(observer_forward.x, 0.0, observer_forward.z).normalize_or_zero();
        let base_fwd = if fwd_flat == Vec3::ZERO {
            Vec3::new(0.0, 0.0, -1.0)
        } else {
            fwd_flat
        };

        let steps = ((self.horizon_s / self.step_dt_s).ceil() as u32).clamp(2, 64);
        let dt = self.horizon_s / (steps as f32);
        let walls = &self.solid_wall_aabbs;
        let radius = self.agent_radius_m;

        let rollouts =
            pool.parallel_map_deterministic(&PlayerIntentBranch::ALL, 1, |_idx, &branch| {
                let yaw = branch.yaw_offset_rad();
                let (sy, cy) = yaw.sin_cos();
                let target_dir = Vec3::new(
                    base_fwd.x * cy - base_fwd.z * sy,
                    0.0,
                    base_fwd.x * sy + base_fwd.z * cy,
                )
                .normalize_or_zero();

                let mut pos = observer_pos;
                let mut distance_traveled = 0.0f32;
                let mut visited_sectors: Vec<(SectorCoord, f32)> =
                    Vec::with_capacity(steps as usize);
                let mut visited_vsm: Vec<(u32, u32, u32)> = Vec::with_capacity(steps as usize);

                for step_idx in 1..=steps {
                    let t_s = (step_idx as f32) * dt;
                    // For lateral `SnapLeft90` / `SnapRight90` branches: advance forward until either
                    // `0.25s` reaction window elapses OR forward motion is blocked by a T-junction wall,
                    // OR lateral corridor clearance opens!
                    let want_turn = match branch {
                        PlayerIntentBranch::ContinueForward => false,
                        PlayerIntentBranch::SnapLeft90 | PlayerIntentBranch::SnapRight90 => {
                            let fwd_probe = pos + base_fwd * (speed * dt * 1.5);
                            let lat_probe = pos + target_dir * (speed * dt * 2.0);
                            is_sphere_blocked(fwd_probe, radius, walls)
                                || (t_s >= 0.20 && !is_sphere_blocked(lat_probe, radius, walls))
                        }
                        _ => t_s >= 0.15,
                    };

                    let desired_dir = if want_turn { target_dir } else { base_fwd };
                    let step_vec = desired_dir * (speed * dt);
                    let next_pos = slide_kinematic_step(pos, step_vec, radius, walls);
                    distance_traveled += (next_pos - pos).length();
                    pos = next_pos;

                    let sc = SectorCoord::from_world_pos64(
                        WorldPos64::from_f64(f64::from(pos.x), f64::from(pos.y), f64::from(pos.z)),
                        sector_size_m,
                    );
                    visited_sectors.push((sc, t_s));

                    // Map speculative camera lookahead point (`pos + desired_dir * 6.0 m`) onto VSM cascade 0 & 1 pages:
                    let look_pt = pos + desired_dir * 6.0;
                    for cascade in 0..2u32 {
                        let extent = self.vsm_cascade0_extent_m * ((1u32 << cascade) as f32);
                        let grid_f = VSM_PAGE_GRID_DIM as f32;
                        let u = ((look_pt.x / extent) + 0.5).rem_euclid(1.0);
                        let v = ((look_pt.z / extent) + 0.5).rem_euclid(1.0);
                        let px = ((u * grid_f).floor() as u32).min(VSM_PAGE_GRID_DIM - 1);
                        let py = ((v * grid_f).floor() as u32).min(VSM_PAGE_GRID_DIM - 1);
                        visited_vsm.push((cascade, px, py));
                    }
                }

                // Branches whose forward motion stayed unblocked keep full prior; stalled branches
                // (e.g. `ContinueForward` slamming into a T-junction dead-end wall!) downweight
                // proportionally to `distance_traveled / ideal_dist`, redistributing probability to open turns!
                let ideal_dist = (speed * self.horizon_s).max(0.5);
                let mobility = (distance_traveled / ideal_dist).clamp(0.05, 1.0);
                let eff_weight = branch.prior_weight() * mobility;
                (eff_weight, visited_sectors, visited_vsm)
            });

        let weight_sum: f32 = rollouts.iter().map(|(w, _, _)| *w).sum::<f32>().max(1.0e-5);
        let mut sector_map: BTreeMap<SectorCoord, (f32, f32)> = BTreeMap::new();
        let mut vsm_map: BTreeMap<(u32, u32, u32), f32> = BTreeMap::new();

        for (w, vis_sec, vis_vsm) in rollouts {
            let norm_p = w / weight_sum;
            let mut seen_sec_in_branch = std::collections::BTreeSet::new();
            for (coord, t_s) in vis_sec {
                if seen_sec_in_branch.insert(coord) {
                    let entry = sector_map.entry(coord).or_insert((0.0, t_s));
                    entry.0 += norm_p;
                    entry.1 = entry.1.min(t_s);
                }
            }
            let mut seen_vsm_in_branch = std::collections::BTreeSet::new();
            for key in vis_vsm {
                if seen_vsm_in_branch.insert(key) {
                    *vsm_map.entry(key).or_insert(0.0) += norm_p;
                }
            }
        }

        let mut sectors: Vec<PredictedSectorPrefetch> = sector_map
            .into_iter()
            .map(
                |(coord, (probability, earliest_arrival_s))| PredictedSectorPrefetch {
                    coord,
                    probability,
                    earliest_arrival_s,
                },
            )
            .collect();
        sectors.sort_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then_with(|| a.earliest_arrival_s.total_cmp(&b.earliest_arrival_s))
                .then_with(|| a.coord.cmp(&b.coord))
        });

        let mut vsm_pages: Vec<PredictedVsmPagePrefetch> = vsm_map
            .into_iter()
            .map(
                |((cascade, page_x, page_y), probability)| PredictedVsmPagePrefetch {
                    cascade,
                    page_x,
                    page_y,
                    probability,
                },
            )
            .collect();
        vsm_pages.sort_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then_with(|| a.cascade.cmp(&b.cascade))
                .then_with(|| a.page_x.cmp(&b.page_x))
                .then_with(|| a.page_y.cmp(&b.page_y))
        });

        SpeculativePrefetchPlan { sectors, vsm_pages }
    }

    /// Injects predicted high-probability sectors (`probability >= min_probability`) into
    /// [`WorldSectorStreamer`] *before* the player physically crosses the corner boundary!
    pub fn prefetch_into_world_streamer(
        plan: &SpeculativePrefetchPlan,
        streamer: &mut WorldSectorStreamer,
        min_probability: f32,
    ) -> Vec<SectorStreamEvent> {
        let mut events = Vec::new();
        for pred in &plan.sectors {
            if pred.probability < min_probability {
                continue;
            }
            if streamer.residency(pred.coord).is_none() {
                let center = pred.coord.center_world_pos64(streamer.sector_size_m);
                let mut sub_events = streamer.update_observer(center, Vec3::new(0.0, 0.0, -1.0));
                events.append(&mut sub_events);
            }
        }
        events
    }
}

fn is_sphere_blocked(pos: Vec3, radius: f32, walls: &[(Vec3, Vec3)]) -> bool {
    let r = Vec3::new(radius, 0.1, radius);
    let p_min = pos - r;
    let p_max = pos + r;
    walls.iter().any(|&(w_min, w_max)| {
        p_min.x <= w_max.x
            && p_max.x >= w_min.x
            && p_min.y <= w_max.y
            && p_max.y >= w_min.y
            && p_min.z <= w_max.z
            && p_max.z >= w_min.z
    })
}

fn slide_kinematic_step(pos: Vec3, delta: Vec3, radius: f32, walls: &[(Vec3, Vec3)]) -> Vec3 {
    let full = pos + delta;
    if !is_sphere_blocked(full, radius, walls) {
        return full;
    }
    let try_x = Vec3::new(pos.x + delta.x, pos.y, pos.z);
    if delta.x.abs() > 1.0e-5 && !is_sphere_blocked(try_x, radius, walls) {
        return try_x;
    }
    let try_z = Vec3::new(pos.x, pos.y, pos.z + delta.z);
    if delta.z.abs() > 1.0e-5 && !is_sphere_blocked(try_z, radius, walls) {
        return try_z;
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_streamer_prefetches_east_and_west_t_junction_wings_missed_by_linear_lookahead() {
        // `16 m` sectors: current corridor is in `SectorCoord { sx: 0, sz: 0 }` (`x in [0..16], z in [0..16]`).
        // A solid bulkhead blocks `z >= 15.0` across the entire map, while open T-junction wings at
        // `z in [11.5 .. 14.9]` lead West into `SectorCoord { sx: -1, sz: 0 }` (`x < 0`) and East
        // into `SectorCoord { sx: 1, sz: 0 }` (`x >= 16`)!
        let mut precog = SpeculativeSectorStreamer::new(1.6, 0.10);
        // Solid end-wall blocking `+Z` straight ahead (`z >= 15.0`):
        precog.add_wall_aabb(Vec3::new(-64.0, 0.0, 15.0), Vec3::new(64.0, 4.0, 40.0));
        // Corridor side walls up to `z = 11.2` (`x in [6.0 .. 10.0]` stem of the `T`):
        precog.add_wall_aabb(Vec3::new(-64.0, 0.0, -10.0), Vec3::new(5.5, 4.0, 11.2));
        precog.add_wall_aabb(Vec3::new(10.5, 0.0, -10.0), Vec3::new(64.0, 4.0, 11.2));

        let pos = Vec3::new(8.0, 1.0, 13.0);
        let fwd = Vec3::new(0.0, 0.0, 1.0);
        let speed = 10.0; // `16 m` reach in `1.6 s`!

        // 1. Naive linear `pos + vel * 1.6s` predicts `(0, 1)` inside solid rock and misses `(-1, 0)` & `(+1, 0)`!
        let naive =
            SpeculativeSectorStreamer::linear_extrapolated_sector(pos, fwd * speed, 1.6, 16.0);
        assert_eq!(naive, SectorCoord { sx: 0, sz: 1 });

        // 2. `SpeculativeSectorStreamer` senses the bulkhead at `z = 15.0`, branches left & right down
        //    the T-junction arms, and prefetches BOTH `(-1, 0)` and `(+1, 0)` + VSM shadow pages!
        let pool = JobPool::new(2);
        let plan = precog.predict_prefetch_plan(pos, fwd, speed, 16.0, &pool);

        let west = plan
            .sectors
            .iter()
            .find(|s| s.coord == SectorCoord { sx: -1, sz: 0 });
        let east = plan
            .sectors
            .iter()
            .find(|s| s.coord == SectorCoord { sx: 1, sz: 0 });
        assert!(
            west.is_some() && east.is_some(),
            "SpeculativeSectorStreamer must prefetch both West (-1,0) and East (+1,0) T-junction wings! Got {:?}",
            plan.sectors
        );
        assert!(
            west.unwrap().probability > 0.15 && east.unwrap().probability > 0.15,
            "T-junction wings must receive boosted probability mass after dead-end wall blocks ContinueForward!"
        );
        assert!(
            !plan.vsm_pages.is_empty(),
            "SpeculativeSectorStreamer must also prefetch speculative VSM shadow pages"
        );
    }
}
