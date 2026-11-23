//! Seamless `WorldPos64` open-world sector/cell streaming with hysteresis load/unload radii
//! and forward-lookahead priority scheduling (built for massive worlds such as Daggerfall & Noolith).

use std::collections::BTreeMap;

use monorok_core::{Vec3, WorldPos64};

/// 2D exterior world sector grid coordinate (`sx`, `sz`) derived from [`WorldPos64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SectorCoord {
    pub sx: i32,
    pub sz: i32,
}

impl SectorCoord {
    #[must_use]
    pub fn from_world_pos64(pos: WorldPos64, sector_size_m: f64) -> Self {
        let size = sector_size_m.max(1.0);
        Self {
            sx: (pos.x_f64() / size).floor() as i32,
            sz: (pos.z_f64() / size).floor() as i32,
        }
    }

    #[must_use]
    pub fn center_world_pos64(self, sector_size_m: f64) -> WorldPos64 {
        let size = sector_size_m.max(1.0);
        WorldPos64::from_f64(
            (f64::from(self.sx) + 0.5) * size,
            0.0,
            (f64::from(self.sz) + 0.5) * size,
        )
    }

    #[must_use]
    pub const fn chebyshev_distance(self, other: Self) -> i32 {
        let dx = (self.sx - other.sx).abs();
        let dz = (self.sz - other.sz).abs();
        if dx > dz {
            dx
        } else {
            dz
        }
    }
}

/// Lifecycle state of an exterior streaming sector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectorResidency {
    Loading,
    Resident,
}

/// Deterministic streaming command emitted by [`WorldSectorStreamer::update_observer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectorStreamEvent {
    RequestLoad {
        coord: SectorCoord,
        priority_score: i32,
        pack_key: String,
    },
    Activate {
        coord: SectorCoord,
    },
    Unload {
        coord: SectorCoord,
    },
}

/// Hysteresis-guarded `WorldPos64` open-world cell streamer preventing border thrashing.
#[derive(Clone, Debug)]
pub struct WorldSectorStreamer {
    pub sector_size_m: f64,
    pub load_radius: i32,
    pub unload_radius: i32,
    pub max_concurrent_loads: usize,
    sectors: BTreeMap<SectorCoord, SectorResidency>,
}

impl Default for WorldSectorStreamer {
    fn default() -> Self {
        Self::new(256.0, 2, 3, 4)
    }
}

impl WorldSectorStreamer {
    #[must_use]
    pub fn new(
        sector_size_m: f64,
        load_radius: i32,
        unload_radius: i32,
        max_concurrent_loads: usize,
    ) -> Self {
        let lr = load_radius.clamp(1, 16);
        let ur = unload_radius.max(lr + 1);
        Self {
            sector_size_m: sector_size_m.max(16.0),
            load_radius: lr,
            unload_radius: ur,
            max_concurrent_loads: max_concurrent_loads.max(1),
            sectors: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn residency(&self, coord: SectorCoord) -> Option<SectorResidency> {
        self.sectors.get(&coord).copied()
    }

    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.sectors
            .values()
            .filter(|&&s| s == SectorResidency::Resident)
            .count()
    }

    #[must_use]
    pub fn loading_count(&self) -> usize {
        self.sectors
            .values()
            .filter(|&&s| s == SectorResidency::Loading)
            .count()
    }

    /// Updates streaming sectors around `observer_pos` (`WorldPos64`), unloading cells outside
    /// `unload_radius` and scheduling highest-priority cells inside `load_radius`.
    pub fn update_observer(
        &mut self,
        observer_pos: WorldPos64,
        observer_forward: Vec3,
    ) -> Vec<SectorStreamEvent> {
        let center = SectorCoord::from_world_pos64(observer_pos, self.sector_size_m);
        let mut events = Vec::new();

        // 1. Unload any sector strictly beyond `unload_radius` (hysteresis band `[load+1 .. unload]`).
        let to_unload: Vec<SectorCoord> = self
            .sectors
            .keys()
            .copied()
            .filter(|&c| c.chebyshev_distance(center) > self.unload_radius)
            .collect();
        for coord in to_unload {
            self.sectors.remove(&coord);
            events.push(SectorStreamEvent::Unload { coord });
        }

        // 2. Gather candidate missing sectors within `load_radius`, scored by proximity + lookahead.
        let fwd_xz = Vec3::new(observer_forward.x, 0.0, observer_forward.z).normalize_or_zero();
        let mut candidates: Vec<(i32, SectorCoord)> = Vec::new();
        for dz in -self.load_radius..=self.load_radius {
            for dx in -self.load_radius..=self.load_radius {
                let coord = SectorCoord {
                    sx: center.sx + dx,
                    sz: center.sz + dz,
                };
                if self.sectors.contains_key(&coord) {
                    continue;
                }
                let dist_sq = dx * dx + dz * dz;
                let dir = Vec3::new(dx as f32, 0.0, dz as f32).normalize_or_zero();
                let lookahead_bonus = (dir.dot(fwd_xz) * 250.0).round() as i32;
                let score = dist_sq * 1000 - lookahead_bonus;
                candidates.push((score, coord));
            }
        }
        candidates.sort_by_key(|&(score, coord)| (score, coord));

        let budget = self
            .max_concurrent_loads
            .saturating_sub(self.loading_count());
        for (score, coord) in candidates.into_iter().take(budget) {
            self.sectors.insert(coord, SectorResidency::Loading);
            events.push(SectorStreamEvent::RequestLoad {
                coord,
                priority_score: score,
                pack_key: format!("sectors/cell_{}_{}.mrk", coord.sx, coord.sz),
            });
        }

        events
    }

    /// Marks a background-loaded sector as resident and returns an `Activate` event if still valid.
    pub fn complete_sector_load(&mut self, coord: SectorCoord) -> Option<SectorStreamEvent> {
        if self.sectors.get(&coord) == Some(&SectorResidency::Loading) {
            self.sectors.insert(coord, SectorResidency::Resident);
            Some(SectorStreamEvent::Activate { coord })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_sector_streamer_handles_500km_coords_lookahead_and_hysteresis_without_thrashing() {
        let mut streamer = WorldSectorStreamer::new(819.2, 1, 2, 3);
        // Daggerfall-scale `500 km` world offset (`500,000 m`, sub-mm accurate in `WorldPos64`!)
        let start = WorldPos64::from_f64(500_100.0, 12.0, -320_400.0);
        let ev1 = streamer.update_observer(start, Vec3::NEG_Z);
        assert_eq!(ev1.len(), 3); // Capped by `max_concurrent_loads = 3`
        for e in ev1 {
            if let SectorStreamEvent::RequestLoad { coord, .. } = e {
                assert!(streamer.complete_sector_load(coord).is_some());
            }
        }
        assert_eq!(streamer.resident_count(), 3);

        // Drain remaining loads in the `3x3` (`load_radius = 1`) neighborhood.
        for _ in 0..4 {
            let batch = streamer.update_observer(start, Vec3::NEG_Z);
            for e in batch {
                if let SectorStreamEvent::RequestLoad { coord, .. } = e {
                    let _ = streamer.complete_sector_load(coord);
                }
            }
        }
        assert_eq!(streamer.resident_count(), 9);

        // Step 1 sector east (`+819.2 m`): trailing west column is at distance `2 <= unload_radius (2)`,
        // so hysteresis keeps it resident (`0` unloads!) even if the player steps right back!
        let step_east = WorldPos64::from_f64(500_100.0 + 819.2, 12.0, -320_400.0);
        let ev_border = streamer.update_observer(step_east, Vec3::X);
        assert!(!ev_border
            .iter()
            .any(|e| matches!(e, SectorStreamEvent::Unload { .. })));

        // Step another sector east (`+1638.4 m`): distance `3 > unload_radius (2)` cleanly unloads!
        let step_far = WorldPos64::from_f64(500_100.0 + 1638.4, 12.0, -320_400.0);
        let ev_unload = streamer.update_observer(step_far, Vec3::X);
        assert!(ev_unload
            .iter()
            .any(|e| matches!(e, SectorStreamEvent::Unload { .. })));
    }
}
