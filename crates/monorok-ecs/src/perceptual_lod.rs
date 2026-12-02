//! Perceptually Coupled Simulation LOD Scheduler (`SPEC.md ENT-012`, `DET-001`..`DET-004`).
//!
//! Traditional game engines either tick every entity at 60 Hz (collapsing CPU frame budgets at
//! 10,000+ entities) or throttle purely by Euclidean distance (breaking immersion when a distant
//! sniper in your scope or an unseen creature breathing right behind a closed door stutters at
//! 5 Hz!).
//!
//! [`PerceptualLodScheduler`] fuses **three physical sensory channels** into a deterministic,
//! phase-staggered canonical simulation schedule:
//! 1. **Optical Salience**: Screen-space projected coverage + `Hi-Z` / frustum visibility (and
//!    visible shadow-caster retention).
//! 2. **Acoustic Audibility**: Portal-diffracted gain (`AcousticPortalGraph` linear/dB audibility)
//!    so unseen entities you can *hear* behind walls/doors keep full `60 Hz` fidelity!
//! 3. **Causal / Tactical Proximity**: Direct interaction radius & `causal_pin` override for
//!    gameplay-critical puzzle/boss/networked actors.
//!
//! Every tier (`60 Hz`, `30 Hz`, `15 Hz`, `5 Hz`, `Dormant`) staggers execution deterministically
//! via `(tick + u64::from(entity.index)) % stride == 0` and emits due `(Entity, compensated_dt)`
//! pairs in **strictly ascending `Entity.index` order** with **zero steady-state heap allocations**.

use monorok_core::Vec3;

use crate::{Entity, SparseSet, World};

/// Canonical simulation frequency tier assigned by [`PerceptualLodScheduler`] (`ENT-012`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PerceptualSimTier {
    /// Every tick (`60 Hz`, `stride = 1`, `dt_scale = 1.0`).
    #[default]
    FullRate60Hz = 0,
    /// Every 2nd tick (`30 Hz`, `stride = 2`, `dt_scale = 2.0`), phase-staggered across odd/even indices.
    HalfRate30Hz = 1,
    /// Every 4th tick (`15 Hz`, `stride = 4`, `dt_scale = 4.0`), phase-staggered across 4 buckets.
    QuarterRate15Hz = 2,
    /// Every 12th tick (`5 Hz`, `stride = 12`, `dt_scale = 12.0`), phase-staggered across 12 buckets.
    Background5Hz = 3,
    /// Every 60th tick (`1 Hz` aliveness heartbeat, `stride = 60`, `dt_scale = 60.0`).
    Dormant1Hz = 4,
}

impl PerceptualSimTier {
    #[must_use]
    pub const fn tick_stride(self) -> u64 {
        match self {
            Self::FullRate60Hz => 1,
            Self::HalfRate30Hz => 2,
            Self::QuarterRate15Hz => 4,
            Self::Background5Hz => 12,
            Self::Dormant1Hz => 60,
        }
    }

    #[must_use]
    pub const fn dt_multiplier(self) -> f32 {
        self.tick_stride() as f32
    }
}

/// Per-entity perceptual sensory state feeding [`PerceptualLodScheduler`] (`ENT-012`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerceptualAttentionSignal {
    /// `true` if the entity's bounding sphere passed frustum & Two-Phase `Hi-Z` occlusion culling.
    pub optically_visible: bool,
    /// `true` if the entity casts a shadow into a visible frustum cascade even when off-screen.
    pub casts_visible_shadow: bool,
    /// Approximate bounding-sphere diameter in pixels (`0.0` if off-screen).
    pub projected_screen_px: f32,
    /// Post-diffraction / post-occlusion linear audio gain at the listener (`0.001` = `-60 dB` threshold).
    pub acoustic_gain_linear: f32,
    /// When `true`, pins the entity to [`PerceptualSimTier::FullRate60Hz`] regardless of sensory distance
    /// (e.g., quest logic, scripted boss, active projectile).
    pub causal_critical_pin: bool,
}

impl Default for PerceptualAttentionSignal {
    fn default() -> Self {
        Self {
            optically_visible: true,
            casts_visible_shadow: false,
            projected_screen_px: 32.0,
            acoustic_gain_linear: 0.0,
            causal_critical_pin: false,
        }
    }
}

/// Tunable thresholds for [`PerceptualLodScheduler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerceptualLodConfig {
    /// Entities within `causal_near_radius_m` always run at `60 Hz` for immediate physical contact.
    pub causal_near_radius_m: f32,
    /// Minimum linear audio gain (`default 0.00316 = -50 dB`) keeping an occluded audible entity at `>= 30..60 Hz`.
    pub audible_threshold_linear: f32,
    /// High-salience audible threshold (`default 0.0316 = -30 dB`) promoting unseen loud/close emitters to `60 Hz`.
    pub loud_audible_threshold_linear: f32,
    /// Screen-space pixel size (`default 18.0 px`) above which visible entities run at `60 Hz`.
    pub full_rate_screen_px: f32,
    /// Distance beyond which both invisible AND inaudible entities enter `Dormant1Hz`.
    pub dormant_distance_m: f32,
}

impl Default for PerceptualLodConfig {
    fn default() -> Self {
        Self {
            causal_near_radius_m: 12.0,
            audible_threshold_linear: 0.003_16,
            loud_audible_threshold_linear: 0.031_6,
            full_rate_screen_px: 18.0,
            dormant_distance_m: 140.0,
        }
    }
}

/// Telemetry counters summarizing how many entities occupied each simulation tier on a tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PerceptualScheduleStats {
    pub total_classified: u32,
    pub due_this_tick: u32,
    pub tier_counts: [u32; 5],
}

/// Zero-steady-state-allocation Perceptually Coupled Simulation LOD Scheduler (`ENT-012`).
#[derive(Clone, Debug, Default)]
pub struct PerceptualLodScheduler {
    pub config: PerceptualLodConfig,
    signals: SparseSet<PerceptualAttentionSignal>,
    assigned_tiers: SparseSet<PerceptualSimTier>,
}

impl PerceptualLodScheduler {
    #[must_use]
    pub fn new(config: PerceptualLodConfig) -> Self {
        Self {
            config,
            signals: SparseSet::new(),
            assigned_tiers: SparseSet::new(),
        }
    }

    /// Updates or registers the [`PerceptualAttentionSignal`] for `entity`.
    pub fn set_signal(&mut self, entity: Entity, signal: PerceptualAttentionSignal) {
        self.signals.insert(entity, signal);
    }

    #[must_use]
    pub fn tier_of(&self, entity: Entity) -> Option<PerceptualSimTier> {
        self.assigned_tiers.get(entity).copied()
    }

    /// Pure deterministic classification function fusing optical, acoustic, and causal channels.
    #[must_use]
    pub fn classify_entity(
        &self,
        distance_m: f32,
        sig: &PerceptualAttentionSignal,
    ) -> PerceptualSimTier {
        if sig.causal_critical_pin || distance_m <= self.config.causal_near_radius_m {
            return PerceptualSimTier::FullRate60Hz;
        }
        // Unseen monster breathing or firing right behind a wall/door stays at 60 Hz!
        if sig.acoustic_gain_linear >= self.config.loud_audible_threshold_linear {
            return PerceptualSimTier::FullRate60Hz;
        }
        if sig.optically_visible && sig.projected_screen_px >= self.config.full_rate_screen_px {
            return PerceptualSimTier::FullRate60Hz;
        }
        // Audible through portals OR medium visible silhouette OR visible shadow caster -> 30 Hz:
        if sig.acoustic_gain_linear >= self.config.audible_threshold_linear
            || (sig.optically_visible && sig.projected_screen_px >= 5.0)
            || (sig.casts_visible_shadow && distance_m <= 65.0)
        {
            return PerceptualSimTier::HalfRate30Hz;
        }
        // Distant visible speck (`< 5 px`) or nearby occluded silent actor -> 15 Hz:
        if sig.optically_visible || distance_m <= 55.0 {
            return PerceptualSimTier::QuarterRate15Hz;
        }
        if distance_m <= self.config.dormant_distance_m {
            PerceptualSimTier::Background5Hz
        } else {
            PerceptualSimTier::Dormant1Hz
        }
    }

    /// Evaluates all transformed entities in `world` relative to `observer_pos` in canonical
    /// ascending `Entity.index` order (`SparseSet::iter` bitset walk) and writes every entity
    /// scheduled to execute on `current_tick` — along with its exact `base_dt * tier.dt_multiplier()`
    /// — into `out_due` (`0` steady-state heap allocations!).
    pub fn build_tick_schedule(
        &mut self,
        world: &World,
        observer_pos: Vec3,
        current_tick: u64,
        base_dt: f32,
        out_due: &mut Vec<(Entity, f32)>,
    ) -> PerceptualScheduleStats {
        out_due.clear();
        let mut stats = PerceptualScheduleStats::default();
        let default_sig = PerceptualAttentionSignal {
            optically_visible: false,
            casts_visible_shadow: false,
            projected_screen_px: 0.0,
            acoustic_gain_linear: 0.0,
            causal_critical_pin: false,
        };

        for (entity, tr) in world.transforms.iter() {
            let dist = tr.position.distance(observer_pos);
            let mut sig = self.signals.get(entity).copied().unwrap_or(default_sig);
            // Automatically fuse live `world.audio_emitters` attenuation when present!
            if let Some(ae) = world.audio_emitters.get(entity) {
                let db_lin = 10.0_f32.powf(ae.gain_db / 20.0) * ae.attenuation.max(0.0);
                let occ_mul = if ae.occluded { 0.35 } else { 1.0 };
                sig.acoustic_gain_linear = sig.acoustic_gain_linear.max(db_lin * occ_mul);
            }
            if let Some(rend) = world.renderables.get(entity) {
                if rend.visible && !rend.culled && !self.signals.contains(entity) {
                    sig.optically_visible = true;
                    sig.projected_screen_px = (900.0 / dist.max(1.0)).clamp(1.0, 256.0);
                }
            }

            let tier = self.classify_entity(dist, &sig);
            self.assigned_tiers.insert(entity, tier);
            stats.total_classified += 1;
            stats.tier_counts[tier as usize] += 1;

            let stride = tier.tick_stride();
            // Phase-stagger across `0..stride` using deterministic `entity.index`:
            if (current_tick.wrapping_add(u64::from(entity.index))) % stride == 0 {
                out_due.push((entity, base_dt * tier.dt_multiplier()));
                stats.due_this_tick += 1;
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Transform;

    #[test]
    fn perceptual_lod_promotes_occluded_audible_entities_and_phase_staggers_10k_crowd_deterministically(
    ) {
        let mut world = World::new();
        let mut sched = PerceptualLodScheduler::new(PerceptualLodConfig::default());

        // Entity A: Occluded behind a closed door at `22 m` (`optically_visible = false`),
        // BUT loudly audible through an `AcousticPortal` (`gain = 0.08 > -30 dB`) -> `FullRate60Hz`!
        let stalker_behind_door = world.spawn();
        world.transforms.insert_tracked(
            stalker_behind_door,
            Transform::from_xyz(0.0, 0.0, -22.0),
            0,
        );
        sched.set_signal(
            stalker_behind_door,
            PerceptualAttentionSignal {
                optically_visible: false,
                casts_visible_shadow: false,
                projected_screen_px: 0.0,
                acoustic_gain_linear: 0.08,
                causal_critical_pin: false,
            },
        );

        // Entity B: Silent & occluded at `22 m` -> `QuarterRate15Hz` (saves 75% CPU)!
        let silent_crate = world.spawn();
        world
            .transforms
            .insert_tracked(silent_crate, Transform::from_xyz(5.0, 0.0, -22.0), 0);
        sched.set_signal(
            silent_crate,
            PerceptualAttentionSignal {
                optically_visible: false,
                casts_visible_shadow: false,
                projected_screen_px: 0.0,
                acoustic_gain_linear: 0.0,
                causal_critical_pin: false,
            },
        );

        // Spawn 2,400 background entities at `90 m` (`Background5Hz`, `stride = 12`) to verify smooth phase staggering!
        for i in 0..2_400u32 {
            let e = world.spawn();
            world.transforms.insert_tracked(
                e,
                Transform::from_xyz((i % 60) as f32, 0.0, -90.0 - (i / 60) as f32),
                0,
            );
        }

        let mut due = Vec::new();
        let s0 = sched.build_tick_schedule(&world, Vec3::ZERO, 0, 1.0 / 60.0, &mut due);
        assert_eq!(
            sched.tier_of(stalker_behind_door),
            Some(PerceptualSimTier::FullRate60Hz)
        );
        assert_eq!(
            sched.tier_of(silent_crate),
            Some(PerceptualSimTier::QuarterRate15Hz)
        );
        // Out of 2,400 background entities (`stride = 12`), only ~200 (`2400 / 12`) tick on any single frame!
        assert!(s0.due_this_tick >= 200 && s0.due_this_tick <= 205);

        // Verify strictly canonical ascending `Entity.index` order and zero steady-state allocations on tick 1:
        let cap_after_warmup = due.capacity();
        let _s1 = sched.build_tick_schedule(&world, Vec3::ZERO, 1, 1.0 / 60.0, &mut due);
        assert_eq!(due.capacity(), cap_after_warmup);
        for pair in due.windows(2) {
            assert!(pair[0].0.index < pair[1].0.index);
        }
    }
}
