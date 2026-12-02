//! Subjective Epistemic Belief Worlds (`EpistemicBeliefWorld`, `SPEC.md ENT-013`, `AI-006`).
//!
//! Shatters the universal game-engine assumption of a single objective world state by giving any
//! observer (an NPC guard, security camera network, sonar drone, or hacked cyber-optic viewport)
//! a compact `< 4 KiB` **Subjective Delta-Snapshot** updated *only* along unobstructed optical
//! rays and arrived acoustic wavefronts:
//! - **Zero-Script Emergent Stealth:** Moving, stealing, or despawning an object behind an
//!   observer's back leaves the object at its remembered pose inside `EpistemicBeliefWorld`. The
//!   instant the observer's frustum sweeps across either the object's *remembered* pose (seeing
//!   empty air where a crate used to sit!) or its *new* pose, [`EpistemicBeliefWorld`] computes
//!   the **Gaussian KL-Divergence Surprise (`kl_surprise_bits`)** and emits an
//!   [`EpistemicSurpriseEvent`].
//! - **Subjective / Cybernetic Viewport Rendering:** [`EpistemicBeliefWorld::materialize_subjective_world`]
//!   synthesizes a renderable [`World`] reflecting what that mind *believes* is real, tagging live
//!   verified entities vs. stale fading memory-ghost entities.

use std::collections::BTreeMap;

use monorok_core::{Quat, Vec3};

use crate::{Entity, Renderable, Transform, World};

/// Classification of causal discrepancy when an observer's belief collides with reality (`AI-006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EpistemicSurpriseKind {
    /// Previously unknown entity observed for the first time inside the sensor frustum.
    UnexpectedAppearance,
    ///Observer looked directly at the remembered position of `entity`, but it vanished or moved away!
    MissingExpectedObject,
    /// Entity was found at a new location displaced by `delta_m` from its remembered pose.
    DisplacedObject { delta_m: f32 },
    /// Sound wavefront updated an un-seen entity's estimated location with `uncertainty_m`.
    AcousticHypothesisUpdate { uncertainty_m: f32 },
}

/// Event emitted when new sensory rays contradict an observer's [`EpistemicBeliefWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpistemicSurpriseEvent {
    pub entity: Entity,
    pub tick: u64,
    pub kind: EpistemicSurpriseKind,
    pub believed_position: Vec3,
    pub observed_position: Vec3,
    /// Information-theoretic surprise (`bits`, `>= 0.0`) derived from Gaussian pose KL-divergence.
    pub kl_surprise_bits: f32,
}

/// Visual classification when rendering from an [`EpistemicBeliefWorld`] (`ENT-013`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SubjectiveRenderState {
    /// Observed within `fresh_horizon_ticks` (`confidence == 1.0`).
    LiveVerified,
    /// Unobserved for `staleness_ticks`; rendered as a fading memory-ghost (`confidence` in `(0, 1)`).
    StaleMemoryGhost {
        staleness_ticks: u64,
        confidence: f32,
    },
    /// Inferred solely from acoustic/radar echoes (`uncertainty_radius_m`).
    EchoHypothesis { uncertainty_radius_m: f32 },
}

/// Compact per-entity subjective memory record (`64` entities fit in `< 4 KiB`).
#[derive(Clone, Debug, PartialEq)]
pub struct BeliefEntityRecord {
    pub entity: Entity,
    pub believed_transform: Transform,
    pub renderable: Option<Renderable>,
    pub believed_present: bool,
    pub last_verified_tick: u64,
    pub positional_sigma_m: f32,
    pub acoustic_only: bool,
}

/// Per-observer subjective belief world & KL-surprise detector (`ENT-013`, `AI-006`).
#[derive(Clone, Debug)]
pub struct EpistemicBeliefWorld {
    pub observer_label: String,
    /// Minimum displacement (`m`) required before flagging `DisplacedObject` surprise.
    pub displacement_threshold_m: f32,
    /// Ticks after which an unobserved belief decays into a `StaleMemoryGhost`.
    pub fresh_horizon_ticks: u64,
    /// Exponential confidence half-life in ticks for unobserved memories.
    pub memory_half_life_ticks: u64,
    records: BTreeMap<Entity, BeliefEntityRecord>,
}

impl Default for EpistemicBeliefWorld {
    fn default() -> Self {
        Self::new("Observer")
    }
}

impl EpistemicBeliefWorld {
    #[must_use]
    pub fn new(observer_label: impl Into<String>) -> Self {
        Self {
            observer_label: observer_label.into(),
            displacement_threshold_m: 0.45,
            fresh_horizon_ticks: 15,
            memory_half_life_ticks: 300,
            records: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn believed_entity_count(&self) -> usize {
        self.records.values().filter(|r| r.believed_present).count()
    }

    #[must_use]
    pub fn approx_memory_bytes(&self) -> usize {
        self.records.len() * std::mem::size_of::<(Entity, BeliefEntityRecord)>()
    }

    #[must_use]
    pub fn belief_for(&self, entity: Entity) -> Option<&BeliefEntityRecord> {
        self.records.get(&entity)
    }

    /// Seeds initial baseline memories of the current `objective_world` at `tick` (e.g. a guard's
    /// familiarity with static/initial props on their patrol route before gameplay begins).
    pub fn seed_known_baseline(&mut self, tick: u64, objective_world: &World) {
        self.records.clear();
        for (entity, tr) in objective_world.transforms.iter() {
            let rend = objective_world.renderables.get(entity).cloned();
            if rend.as_ref().is_some_and(|r| !r.visible) {
                continue;
            }
            self.records.insert(
                entity,
                BeliefEntityRecord {
                    entity,
                    believed_transform: *tr,
                    renderable: rend,
                    believed_present: true,
                    last_verified_tick: tick,
                    positional_sigma_m: 0.15,
                    acoustic_only: false,
                },
            );
        }
    }

    /// Updates subjective beliefs strictly along unobstructed rays inside `(observer_pos, forward,
    /// cos_half_fov, max_range_m)` and returns all triggered [`EpistemicSurpriseEvent`]s!
    ///
    /// `is_ray_occluded(from, to)` returns `true` when solid geometry blocks line-of-sight.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn observe_visual_cone<OccFn>(
        &mut self,
        tick: u64,
        objective_world: &World,
        observer_pos: Vec3,
        observer_forward: Vec3,
        cos_half_fov: f32,
        max_range_m: f32,
        is_ray_occluded: OccFn,
    ) -> Vec<EpistemicSurpriseEvent>
    where
        OccFn: Fn(Vec3, Vec3) -> bool,
    {
        let fwd = observer_forward.normalize_or_zero();
        let range_sq = max_range_m * max_range_m;
        let can_see_point = |pt: Vec3| -> bool {
            let d = pt - observer_pos;
            let dist_sq = d.length_sq();
            if dist_sq > range_sq {
                return false;
            }
            if dist_sq > 1.0e-6 && fwd != Vec3::ZERO {
                let dir = d * (1.0 / dist_sq.sqrt());
                if dir.dot(fwd) < cos_half_fov {
                    return false;
                }
            }
            !is_ray_occluded(observer_pos, pt)
        };

        let mut surprises = Vec::new();
        let mut seen_actual_entities = std::collections::BTreeSet::new();

        // 1. Check all objective entities currently inside the observer's unobstructed frustum.
        for (entity, actual_tr) in objective_world.transforms.iter() {
            let rend = objective_world.renderables.get(entity).cloned();
            if rend.as_ref().is_some_and(|r| !r.visible) {
                continue;
            }
            if !can_see_point(actual_tr.position) {
                continue;
            }
            seen_actual_entities.insert(entity);

            match self.records.get_mut(&entity) {
                None => {
                    surprises.push(EpistemicSurpriseEvent {
                        entity,
                        tick,
                        kind: EpistemicSurpriseKind::UnexpectedAppearance,
                        believed_position: actual_tr.position,
                        observed_position: actual_tr.position,
                        kl_surprise_bits: 8.0,
                    });
                    self.records.insert(
                        entity,
                        BeliefEntityRecord {
                            entity,
                            believed_transform: *actual_tr,
                            renderable: rend,
                            believed_present: true,
                            last_verified_tick: tick,
                            positional_sigma_m: 0.10,
                            acoustic_only: false,
                        },
                    );
                }
                Some(rec) => {
                    if rec.believed_present {
                        let delta_m = rec.believed_transform.position.distance(actual_tr.position);
                        if delta_m >= self.displacement_threshold_m {
                            let sigma = rec.positional_sigma_m.max(0.10);
                            let kl_bits =
                                (0.5 * (delta_m / sigma).powi(2) * std::f32::consts::LOG2_E)
                                    .min(64.0);
                            surprises.push(EpistemicSurpriseEvent {
                                entity,
                                tick,
                                kind: EpistemicSurpriseKind::DisplacedObject { delta_m },
                                believed_position: rec.believed_transform.position,
                                observed_position: actual_tr.position,
                                kl_surprise_bits: kl_bits,
                            });
                        }
                    } else {
                        surprises.push(EpistemicSurpriseEvent {
                            entity,
                            tick,
                            kind: EpistemicSurpriseKind::UnexpectedAppearance,
                            believed_position: rec.believed_transform.position,
                            observed_position: actual_tr.position,
                            kl_surprise_bits: 6.5,
                        });
                    }
                    rec.believed_transform = *actual_tr;
                    rec.renderable = rend;
                    rec.believed_present = true;
                    rec.last_verified_tick = tick;
                    rec.positional_sigma_m = 0.10;
                    rec.acoustic_only = false;
                }
            }
        }

        // 2. Check remembered poses: if the observer has clear LOS to where they *believed* an
        //    entity was sitting, AND the entity wasn't seen there -> `MissingExpectedObject`!!
        for (&entity, rec) in &mut self.records {
            if !rec.believed_present || seen_actual_entities.contains(&entity) {
                continue;
            }
            let believed_pos = rec.believed_transform.position;
            if can_see_point(believed_pos) {
                let actual_pos = objective_world
                    .transforms
                    .get(entity)
                    .map_or(believed_pos, |t| t.position);
                surprises.push(EpistemicSurpriseEvent {
                    entity,
                    tick,
                    kind: EpistemicSurpriseKind::MissingExpectedObject,
                    believed_position: believed_pos,
                    observed_position: actual_pos,
                    kl_surprise_bits: 10.0,
                });
                rec.believed_present = false;
                rec.last_verified_tick = tick;
            }
        }

        surprises
    }

    /// Updates subjective belief from a non-visual `CausalWaveBus` sound or radar arrival!
    pub fn ingest_wavefront_hypothesis(
        &mut self,
        tick: u64,
        entity: Entity,
        estimated_pos: Vec3,
        uncertainty_m: f32,
        ghost_mesh_id: u32,
        ghost_material_slot: u32,
    ) -> EpistemicSurpriseEvent {
        let sigma = uncertainty_m.max(0.25);
        let prev_pos = self
            .records
            .get(&entity)
            .map_or(estimated_pos, |r| r.believed_transform.position);
        let delta = prev_pos.distance(estimated_pos);
        let kl_bits = (1.5 + 0.5 * (delta / sigma).powi(2) * std::f32::consts::LOG2_E).min(32.0);

        let entry = self.records.entry(entity).or_insert(BeliefEntityRecord {
            entity,
            believed_transform: Transform {
                position: estimated_pos,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
            renderable: (ghost_mesh_id != 0).then_some(Renderable {
                meshlet_asset_id: ghost_mesh_id,
                material_slot: ghost_material_slot,
                cast_shadows: false,
                visible: true,
                culled: false,
            }),
            believed_present: true,
            last_verified_tick: tick,
            positional_sigma_m: sigma,
            acoustic_only: true,
        });
        entry.believed_transform.position = estimated_pos;
        entry.believed_present = true;
        entry.last_verified_tick = tick;
        entry.positional_sigma_m = sigma;

        EpistemicSurpriseEvent {
            entity,
            tick,
            kind: EpistemicSurpriseKind::AcousticHypothesisUpdate {
                uncertainty_m: sigma,
            },
            believed_position: prev_pos,
            observed_position: estimated_pos,
            kl_surprise_bits: kl_bits,
        }
    }

    /// Classifies each believed-present entity as `LiveVerified`, `StaleMemoryGhost`, or
    /// `EchoHypothesis` at `current_tick` for subjective/cybernetic viewport rendering (`ENT-013`).
    #[must_use]
    pub fn classify_entity(
        &self,
        entity: Entity,
        current_tick: u64,
    ) -> Option<SubjectiveRenderState> {
        let rec = self.records.get(&entity)?;
        if !rec.believed_present {
            return None;
        }
        if rec.acoustic_only {
            return Some(SubjectiveRenderState::EchoHypothesis {
                uncertainty_radius_m: rec.positional_sigma_m,
            });
        }
        let age = current_tick.saturating_sub(rec.last_verified_tick);
        if age <= self.fresh_horizon_ticks {
            Some(SubjectiveRenderState::LiveVerified)
        } else {
            let hl = self.memory_half_life_ticks.max(1) as f32;
            let conf = 0.5_f32.powf((age - self.fresh_horizon_ticks) as f32 / hl);
            Some(SubjectiveRenderState::StaleMemoryGhost {
                staleness_ticks: age,
                confidence: conf.clamp(0.02, 1.0),
            })
        }
    }

    /// Synthesizes a standalone [`World`] populated strictly with what this observer *believes*
    /// exists at `current_tick`, swapping stale memories onto `stale_ghost_material_slot` so the
    /// GPU renderer can draw the observer's subjective reality directly!
    #[must_use]
    pub fn materialize_subjective_world(
        &self,
        current_tick: u64,
        stale_ghost_material_slot: u32,
        min_confidence: f32,
    ) -> World {
        let mut sub_world = World::new();
        sub_world.tick = current_tick;
        for (&ent, rec) in &self.records {
            let Some(state) = self.classify_entity(ent, current_tick) else {
                continue;
            };
            if let SubjectiveRenderState::StaleMemoryGhost { confidence, .. } = state {
                if confidence < min_confidence {
                    continue;
                }
            }
            let spawned = sub_world.spawn();
            sub_world
                .transforms
                .insert_tracked(spawned, rec.believed_transform, current_tick);
            if let Some(mut rend) = rec.renderable.clone() {
                if !matches!(state, SubjectiveRenderState::LiveVerified) {
                    rend.material_slot = stale_ghost_material_slot;
                    rend.cast_shadows = false;
                }
                sub_world
                    .renderables
                    .insert_tracked(spawned, rend, current_tick);
            }
        }
        sub_world
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epistemic_belief_world_preserves_stolen_crate_behind_guard_back_until_turn_around_surprise()
    {
        let mut world = World::new();
        let artifact = world.spawn();
        world
            .transforms
            .insert_tracked(artifact, Transform::from_xyz(0.0, 1.0, -5.0), 0);
        world.renderables.insert_tracked(
            artifact,
            Renderable {
                meshlet_asset_id: 7,
                material_slot: 2,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            0,
        );

        let mut guard_mind = EpistemicBeliefWorld::new("VaultGuard_01");
        guard_mind.seed_known_baseline(0, &world);
        assert!(guard_mind.approx_memory_bytes() < 4_096);

        // Guard faces `+Z` (away from artifact at `z = -5`) at tick 10 while player steals/moves
        // the artifact to `(8.0, 1.0, -5.0)`!
        world
            .transforms
            .insert_tracked(artifact, Transform::from_xyz(8.0, 1.0, -5.0), 10);

        let events_looking_away = guard_mind.observe_visual_cone(
            10,
            &world,
            Vec3::ZERO,
            Vec3::Z, // Looking `+Z` away from `-Z`!
            0.5,
            25.0,
            |_a, _b| false,
        );
        assert_eq!(events_looking_away.len(), 0);
        // In the guard's subjective mind, the artifact is STILL at `(0, 1, -5)`!
        assert_eq!(
            guard_mind
                .belief_for(artifact)
                .unwrap()
                .believed_transform
                .position,
            Vec3::new(0.0, 1.0, -5.0)
        );

        // Subjective world rendered at tick 60 classifies the unobserved artifact as a `StaleMemoryGhost`!
        let sub_view = guard_mind.materialize_subjective_world(60, 99, 0.05);
        assert_eq!(sub_view.renderables.len(), 1);
        let (_, sub_rend) = sub_view.renderables.iter().next().unwrap();
        assert_eq!(sub_rend.material_slot, 99);

        // Tick 70: Guard turns around (`-Z`, narrow cone seeing `(0, 1, -5)` but NOT `(8, 1, -5)`)!
        // Sees EMPTY AIR where the artifact should be -> `MissingExpectedObject` epistemic shock!
        let shock_events = guard_mind.observe_visual_cone(
            70,
            &world,
            Vec3::ZERO,
            Vec3::NEG_Z,
            0.85, // ~31 deg half-angle: sees `(0,1,-5)` (`cos=0.98`), misses `(8,1,-5)` (`cos=0.53`)!
            25.0,
            |_a, _b| false,
        );
        assert_eq!(shock_events.len(), 1);
        assert_eq!(
            shock_events[0].kind,
            EpistemicSurpriseKind::MissingExpectedObject
        );
        assert!(shock_events[0].kl_surprise_bits >= 8.0);
        assert!(!guard_mind.belief_for(artifact).unwrap().believed_present);
    }
}
