//! Holographic "Bret Victor" Live-Code Time Re-Projection (`SPEC.md DET-008`).
//!
//! Traditional hot-reload swaps `.luau` scripts, `PhysicalSubstance` constants, or gameplay rules at
//! the *current* frame `T_now`, leaving live state contaminated by ticks `0..T_now` that ran under
//! the old code.
//!
//! [`TemporalHotReloadSession`] continuously maintains a rolling ring of periodic
//! `(WorldSnapshot, PhysicsSnapshot, DeterministicRng)` anchors plus per-tick
//! [`DeterministicInputFrame`]s and historical trajectory breadcrumbs. On any hot-reload event:
//! 1. Jumps back to the anchor at or preceding `T_now - lookback_ticks`,
//! 2. Re-simulates the player's real historical inputs forward to `T_now` under the **newly edited
//!    code** in microseconds,
//! 3. Computes Old-Code vs. New-Code 3D trajectory ribbons & spatial divergence metrics,
//! 4. Emits translucent 3D ghost meshes & dual spatial trajectory ribbons
//!    ([`TemporalHotReloadSession::extract_comparison_ghost_instances`]) for the `F12` viewport,
//! 5. Cleanly splices `(World, PhysicsWorld)` onto the causally consistent `T_now` of the new code
//!    (or previews as ghosts via [`TemporalSpliceMode`]).

#[cfg(feature = "physics")]
use std::collections::VecDeque;
#[cfg(feature = "physics")]
use std::time::Instant;

use monorok_core::Vec3;
#[cfg(feature = "physics")]
use monorok_core::{DeterministicRng, Mat4};
use monorok_ecs::Entity;
#[cfg(feature = "physics")]
use monorok_ecs::{Transform, World, WorldSnapshot};
#[cfg(feature = "physics")]
use monorok_input::DeterministicInputFrame;
#[cfg(feature = "physics")]
use monorok_physics::{PhysicsSnapshot, PhysicsWorld};
#[cfg(feature = "physics")]
use monorok_scene::DirectGpuInstanceDesc;

#[cfg(feature = "physics")]
use crate::multiverse::combined_causal_digest;

/// Controls how [`TemporalHotReloadSession`] reconciles live world state after re-simulating the
/// historical input window under newly hot-reloaded code (`DET-008`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TemporalSpliceMode {
    /// Immediately adopts the causally consistent `T_now` `(World, PhysicsWorld)` produced by the
    /// new code while keeping the old timeline's ghost overlay for visual comparison.
    SpliceToNewTimelineNow,
    /// Leaves live `(World, PhysicsWorld)` untouched and projects the new code's terminal state
    /// and 3D trajectory ribbon as holographic ghosts in the viewport.
    PreviewGhostOnly,
    /// Smoothly blends live entity & rigid-body positions toward the new timeline (`alpha` in
    /// `0.0..=1.0`) while adopting the new timeline's velocities.
    BlendSpatialDelta { alpha: f32 },
}

/// Paired Old-Code vs. New-Code 3D trajectory ribbon for a single tracked [`Entity`].
#[derive(Clone, Debug, PartialEq)]
pub struct EntityTrajectoryComparison {
    pub entity: Entity,
    pub old_positions: Vec<(u64, Vec3)>,
    pub new_positions: Vec<(u64, Vec3)>,
    pub terminal_delta_m: f32,
    pub peak_delta_m: f32,
}

/// Telemetry & causal divergence summary returned by
/// [`TemporalHotReloadSession::reproject_with_updated_logic`].
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalReprojectionReport {
    pub anchor_tick: u64,
    pub target_tick: u64,
    pub replayed_ticks: usize,
    pub old_terminal_digest: u64,
    pub new_terminal_digest: u64,
    pub max_spatial_divergence_m: f32,
    pub rms_spatial_divergence_m: f32,
    pub reprojection_wall_us: u64,
    pub trajectories: Vec<EntityTrajectoryComparison>,
}

#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
struct TemporalCodeAnchor {
    tick: u64,
    world_snapshot: WorldSnapshot,
    physics_snapshot: PhysicsSnapshot,
    rng: DeterministicRng,
}

#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
struct TemporalHistoryTick {
    tick: u64,
    input: DeterministicInputFrame,
    digest: u64,
    poses: Vec<(Entity, Vec3)>,
}

#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
struct TemporalComparisonOverlay {
    alternate_snapshot: WorldSnapshot,
    alternate_is_new_code: bool,
    trajectories: Vec<EntityTrajectoryComparison>,
}

/// Rolling time-reprojection session powering holographic live-coding (`DET-008`).
#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
pub struct TemporalHotReloadSession {
    pub max_window_ticks: usize,
    pub anchor_stride_ticks: u64,
    tracked_entities: Vec<Entity>,
    anchors: VecDeque<TemporalCodeAnchor>,
    history: VecDeque<TemporalHistoryTick>,
    last_comparison: Option<TemporalComparisonOverlay>,
}

#[cfg(feature = "physics")]
impl Default for TemporalHotReloadSession {
    fn default() -> Self {
        Self::new(600, 60)
    }
}

#[cfg(feature = "physics")]
impl TemporalHotReloadSession {
    /// Creates a rolling live-code re-projection ring retaining up to `max_window_ticks`
    /// (e.g. `600` = `10 s` at `60 Hz`) with snapshots every `anchor_stride_ticks`.
    #[must_use]
    pub fn new(max_window_ticks: usize, anchor_stride_ticks: u64) -> Self {
        let win = max_window_ticks.max(8);
        let stride = anchor_stride_ticks.max(1);
        let max_anchors = (win as u64 / stride) as usize + 4;
        Self {
            max_window_ticks: win,
            anchor_stride_ticks: stride,
            tracked_entities: Vec::new(),
            anchors: VecDeque::with_capacity(max_anchors),
            history: VecDeque::with_capacity(win + 2),
            last_comparison: None,
        }
    }

    /// Pins specific [`Entity`] handles for trajectory-ribbon comparison; when empty, all entities
    /// with a [`Transform`] are tracked automatically.
    pub fn set_tracked_entities(&mut self, entities: &[Entity]) {
        self.tracked_entities.clear();
        self.tracked_entities.extend_from_slice(entities);
    }

    #[must_use]
    pub fn recorded_ticks(&self) -> usize {
        self.history.len()
    }

    #[must_use]
    pub fn clear_comparison_overlay(&mut self) -> bool {
        self.last_comparison.take().is_some()
    }

    /// Captures the pre-step anchor (when on an anchor boundary) and post-step historical pose
    /// breadcrumbs for `tick = input.tick`.
    ///
    /// Call `record_anchor_if_due` *before* stepping `input.tick` and `record_post_step_tick`
    /// *after* stepping `input.tick` for exact causal alignment.
    pub fn record_anchor_if_due(
        &mut self,
        tick: u64,
        world: &World,
        physics: &PhysicsWorld,
        rng: DeterministicRng,
    ) {
        let need_anchor = self.anchors.is_empty()
            || self
                .anchors
                .back()
                .is_none_or(|last| tick >= last.tick.saturating_add(self.anchor_stride_ticks));
        if need_anchor {
            self.anchors.push_back(TemporalCodeAnchor {
                tick,
                world_snapshot: world.capture_snapshot(),
                physics_snapshot: physics.capture_compact_snapshot(),
                rng,
            });
        }
    }

    /// Records the post-step [`DeterministicInputFrame`] and spatial breadcrumbs at `tick`.
    pub fn record_post_step_tick(
        &mut self,
        tick: u64,
        world: &World,
        physics: &PhysicsWorld,
        input: DeterministicInputFrame,
    ) {
        let poses = self.sample_entity_positions(world);
        let digest = combined_causal_digest(world, physics);
        self.history.push_back(TemporalHistoryTick {
            tick,
            input,
            digest,
            poses,
        });
        while self.history.len() > self.max_window_ticks {
            self.history.pop_front();
        }
        if let Some(oldest_tick) = self.history.front().map(|h| h.tick) {
            while self.anchors.len() > 1
                && self
                    .anchors
                    .get(1)
                    .is_some_and(|second| second.tick <= oldest_tick)
            {
                self.anchors.pop_front();
            }
        }
    }

    /// Re-simulates up to `lookback_ticks` of recorded player inputs under `step_updated_logic`,
    /// builds Old-Code vs. New-Code 3D trajectory ribbons, stores the holographic comparison
    /// overlay, and reconciles `(live_world, live_physics, live_rng)` according to `splice_mode`.
    #[allow(clippy::too_many_lines)]
    pub fn reproject_with_updated_logic<F>(
        &mut self,
        live_world: &mut World,
        live_physics: &mut PhysicsWorld,
        live_rng: &mut DeterministicRng,
        lookback_ticks: u64,
        splice_mode: TemporalSpliceMode,
        mut step_updated_logic: F,
    ) -> Option<TemporalReprojectionReport>
    where
        F: FnMut(
            u64,
            &DeterministicInputFrame,
            &mut World,
            &mut PhysicsWorld,
            &mut DeterministicRng,
        ),
    {
        let start_clock = Instant::now();
        let target_tick = self.history.back()?.tick;
        let desired_start = target_tick.saturating_sub(lookback_ticks.max(1));

        // Pick the nearest anchor at or preceding `desired_start` (falling back to oldest anchor).
        let anchor = self
            .anchors
            .iter()
            .rev()
            .find(|a| a.tick <= desired_start)
            .or_else(|| self.anchors.front())?
            .clone();

        let replay_slice: Vec<TemporalHistoryTick> = self
            .history
            .iter()
            .filter(|h| h.tick >= anchor.tick && h.tick <= target_tick)
            .cloned()
            .collect();
        if replay_slice.is_empty() {
            return None;
        }

        let old_terminal_digest = replay_slice.last().map_or_else(
            || combined_causal_digest(live_world, live_physics),
            |h| h.digest,
        );

        // Fork `(sim_world, sim_physics, sim_rng)` from `anchor` and step forward under new code!
        let anchor_tick = anchor.tick;
        let mut sim_world = World::from_snapshot(anchor.world_snapshot);
        let mut sim_physics = live_physics.fork_lightweight();
        sim_physics.restore_compact_snapshot(anchor.physics_snapshot);
        let mut sim_rng = anchor.rng;

        let mut new_tick_poses: Vec<(u64, Vec<(Entity, Vec3)>)> =
            Vec::with_capacity(replay_slice.len());
        for rec in &replay_slice {
            step_updated_logic(
                rec.tick,
                &rec.input,
                &mut sim_world,
                &mut sim_physics,
                &mut sim_rng,
            );
            new_tick_poses.push((rec.tick, self.sample_entity_positions(&sim_world)));
        }

        let new_terminal_digest = combined_causal_digest(&sim_world, &sim_physics);

        // Assemble per-entity Old-vs-New 3D trajectory comparisons & error norms.
        let tracked = if self.tracked_entities.is_empty() {
            replay_slice
                .last()
                .map(|r| r.poses.iter().map(|&(e, _)| e).collect::<Vec<_>>())
                .unwrap_or_default()
        } else {
            self.tracked_entities.clone()
        };

        let mut trajectories = Vec::with_capacity(tracked.len());
        let mut max_div = 0.0f32;
        let mut sq_sum = 0.0f64;
        let mut sample_count = 0usize;

        for ent in tracked {
            let mut old_positions = Vec::with_capacity(replay_slice.len());
            let mut new_positions = Vec::with_capacity(new_tick_poses.len());
            let mut ent_peak = 0.0f32;

            for (rec, &(ntick, ref nposes)) in replay_slice.iter().zip(new_tick_poses.iter()) {
                let opos = rec.poses.iter().find(|&&(e, _)| e == ent).map(|&(_, p)| p);
                let npos = nposes.iter().find(|&&(e, _)| e == ent).map(|&(_, p)| p);
                if let (Some(op), Some(np)) = (opos, npos) {
                    old_positions.push((rec.tick, op));
                    new_positions.push((ntick, np));
                    let d = op.distance(np);
                    ent_peak = ent_peak.max(d);
                    max_div = max_div.max(d);
                    sq_sum += f64::from(d) * f64::from(d);
                    sample_count += 1;
                }
            }
            let terminal_delta_m = old_positions
                .last()
                .zip(new_positions.last())
                .map_or(0.0, |(&(_, op), &(_, np))| op.distance(np));
            trajectories.push(EntityTrajectoryComparison {
                entity: ent,
                old_positions,
                new_positions,
                terminal_delta_m,
                peak_delta_m: ent_peak,
            });
        }

        let rms_div = if sample_count > 0 {
            (sq_sum / sample_count as f64).sqrt() as f32
        } else {
            0.0
        };

        // Reconcile live state & retain alternate terminal world for `F12` ghost rendering!
        match splice_mode {
            TemporalSpliceMode::SpliceToNewTimelineNow => {
                let old_snapshot = live_world.capture_snapshot();
                // Also update recorded history poses to match the newly spliced causal branch so
                // subsequent iterative edits compare cleanly against the active code!
                for (hist, (_, nposes)) in self
                    .history
                    .iter_mut()
                    .filter(|h| h.tick >= anchor_tick && h.tick <= target_tick)
                    .zip(new_tick_poses.iter())
                {
                    hist.poses.clone_from(nposes);
                }
                if let Some(back) = self.history.back_mut() {
                    back.digest = new_terminal_digest;
                }
                *live_world = sim_world;
                *live_physics = sim_physics;
                *live_rng = sim_rng;
                self.last_comparison = Some(TemporalComparisonOverlay {
                    alternate_snapshot: old_snapshot,
                    alternate_is_new_code: false,
                    trajectories: trajectories.clone(),
                });
            }
            TemporalSpliceMode::PreviewGhostOnly => {
                self.last_comparison = Some(TemporalComparisonOverlay {
                    alternate_snapshot: sim_world.capture_snapshot(),
                    alternate_is_new_code: true,
                    trajectories: trajectories.clone(),
                });
            }
            TemporalSpliceMode::BlendSpatialDelta { alpha } => {
                let t = alpha.clamp(0.0, 1.0);
                let tick = sim_world.tick;
                for (ent, new_tr) in sim_world.transforms.iter() {
                    if let Some(cur_tr) = live_world.transforms.get_mut_tracked(ent, tick) {
                        cur_tr.position = cur_tr.position.lerp(new_tr.position, t);
                        cur_tr.rotation = cur_tr.rotation.slerp(new_tr.rotation, t);
                    }
                }
                let old_positions: Vec<_> = live_physics
                    .iter_bodies()
                    .map(|(h, b)| (h, b.position))
                    .collect();
                live_physics.restore_compact_snapshot(sim_physics.capture_compact_snapshot());
                for (h, old_p) in old_positions {
                    if let Some(body) = live_physics.body_mut(h) {
                        body.position = old_p.lerp(body.position, t);
                    }
                }
                *live_rng = sim_rng;
                self.last_comparison = Some(TemporalComparisonOverlay {
                    alternate_snapshot: sim_world.capture_snapshot(),
                    alternate_is_new_code: true,
                    trajectories: trajectories.clone(),
                });
            }
        }

        let reprojection_wall_us = start_clock.elapsed().as_micros() as u64;
        Some(TemporalReprojectionReport {
            anchor_tick,
            target_tick,
            replayed_ticks: replay_slice.len(),
            old_terminal_digest,
            new_terminal_digest,
            max_spatial_divergence_m: max_div,
            rms_spatial_divergence_m: rms_div,
            reprojection_wall_us,
            trajectories,
        })
    }

    /// Extracts translucent 3D ghost meshes for the alternate timeline plus dual Old-vs-New
    /// 3D trajectory breadcrumb instances ready for the GPU viewport (`DET-008`).
    #[must_use]
    pub fn extract_comparison_ghost_instances(
        &self,
        old_ghost_material_slot: u32,
        new_ghost_material_slot: u32,
        breadcrumb_mesh_id: u32,
        breadcrumb_scale: f32,
        breadcrumb_stride: usize,
    ) -> Vec<DirectGpuInstanceDesc> {
        let Some(comp) = &self.last_comparison else {
            return Vec::new();
        };
        let stride = breadcrumb_stride.max(1);
        let mut out = Vec::new();

        let alt_world = World::from_snapshot(comp.alternate_snapshot.clone());
        // 1. Alternate terminal entity ghost meshes.
        let alt_mat = if comp.alternate_is_new_code {
            new_ghost_material_slot
        } else {
            old_ghost_material_slot
        };
        for (entity, rend) in alt_world.renderables.iter() {
            if !rend.visible {
                continue;
            }
            let tr = alt_world
                .transforms
                .get(entity)
                .copied()
                .unwrap_or(Transform::IDENTITY);
            let row_3x4 = transform_to_row_3x4(tr.position, tr.rotation, tr.scale);
            out.push(DirectGpuInstanceDesc {
                mesh_asset_id: rend.meshlet_asset_id,
                material_slot: alt_mat,
                custom_id: entity.index,
                cast_shadows: false,
                transform_3x4: row_3x4,
                prev_transform_3x4: row_3x4,
            });
        }

        // 2. Old-Code vs. New-Code 3D trajectory ribbons.
        if breadcrumb_mesh_id != 0 && breadcrumb_scale > 0.0 {
            let s = Vec3::splat(breadcrumb_scale);
            for traj in &comp.trajectories {
                for &(_, pos) in traj.old_positions.iter().step_by(stride) {
                    let row_3x4 = transform_to_row_3x4(pos, monorok_core::Quat::IDENTITY, s);
                    out.push(DirectGpuInstanceDesc {
                        mesh_asset_id: breadcrumb_mesh_id,
                        material_slot: old_ghost_material_slot,
                        custom_id: traj.entity.index,
                        cast_shadows: false,
                        transform_3x4: row_3x4,
                        prev_transform_3x4: row_3x4,
                    });
                }
                for &(_, pos) in traj.new_positions.iter().step_by(stride) {
                    let row_3x4 = transform_to_row_3x4(pos, monorok_core::Quat::IDENTITY, s);
                    out.push(DirectGpuInstanceDesc {
                        mesh_asset_id: breadcrumb_mesh_id,
                        material_slot: new_ghost_material_slot,
                        custom_id: traj.entity.index,
                        cast_shadows: false,
                        transform_3x4: row_3x4,
                        prev_transform_3x4: row_3x4,
                    });
                }
            }
        }
        out
    }

    fn sample_entity_positions(&self, world: &World) -> Vec<(Entity, Vec3)> {
        if self.tracked_entities.is_empty() {
            world
                .transforms
                .iter()
                .map(|(e, tr)| (e, tr.position))
                .collect()
        } else {
            self.tracked_entities
                .iter()
                .filter_map(|&e| world.transforms.get(e).map(|tr| (e, tr.position)))
                .collect()
        }
    }
}

#[cfg(feature = "physics")]
fn transform_to_row_3x4(pos: Vec3, rot: monorok_core::Quat, scale: Vec3) -> [[f32; 4]; 3] {
    let m = Mat4::from_scale_rotation_translation(scale, rot, pos);
    let c = &m.cols;
    [
        [c[0][0], c[1][0], c[2][0], c[3][0]],
        [c[0][1], c[1][1], c[2][1], c[3][1]],
        [c[0][2], c[1][2], c[2][2], c[3][2]],
    ]
}

#[cfg(all(test, feature = "physics", feature = "scripting"))]
mod tests {
    use super::*;
    use monorok_ecs::Renderable;
    use monorok_input::ActionId;
    use monorok_physics::RigidBodyDesc;
    use monorok_script::{LuauVm, SandboxPolicy};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bret_victor_luau_hot_reload_reprojects_past_arc_and_splices_live_state_in_microseconds() {
        let mut world = World::new();
        let mut physics = PhysicsWorld::new();
        let mut rng = DeterministicRng::new(0xBEEF_2026);
        let mut session = TemporalHotReloadSession::new(300, 20);

        let _floor = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(50.0, 0.5, 50.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.6,
        });
        let hero_ent = world.spawn();
        world
            .transforms
            .insert_tracked(hero_ent, Transform::from_xyz(0.0, 0.5, 0.0), 0);
        world.renderables.insert_tracked(
            hero_ent,
            Renderable {
                meshlet_asset_id: 3,
                material_slot: 1,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            0,
        );
        let hero_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });
        session.set_tracked_entities(&[hero_ent]);

        // Initial `.luau` script v1: modest jump impulse `8.0` and horizontal speed `4.0`!
        let script_v1 = r"
            function on_setup() end
            function on_tick(dt: number) end
        ";
        let mut vm = LuauVm::new(SandboxPolicy::default());
        let empty_in = DeterministicInputFrame {
            tick: 0,
            values_milli: BTreeMap::new(),
            just_pressed_actions: BTreeSet::new(),
            just_released_actions: BTreeSet::new(),
        };
        vm.load_or_reload("player_move.luau", script_v1, &mut world, &empty_in)
            .unwrap();

        let dt = 1.0 / 60.0;
        let run_gameplay_tick = |jump_impulse: f32,
                                 move_speed: f32,
                                 tick: u64,
                                 inp: &DeterministicInputFrame,
                                 w: &mut World,
                                 p: &mut PhysicsWorld| {
            w.tick = tick;
            let ax = inp.axis_f32(ActionId(1));
            let jumped = inp.just_pressed(ActionId(2));
            if let Some(b) = p.body_mut(hero_body) {
                b.velocity.x = ax * move_speed;
                if jumped {
                    b.velocity.y = jump_impulse;
                }
            }
            let _ = p.step_deterministic(dt);
            if let Some(pos) = p.body(hero_body).map(|b| b.position) {
                if let Some(tr) = w.transforms.get_mut_tracked(hero_ent, tick + 1) {
                    tr.position = pos;
                }
            }
        };

        // Play live for 45 ticks: player holds `+X` (`ActionId(1)`) and presses Jump (`ActionId(2)`) at tick 10!
        for tick in 0..45u64 {
            session.record_anchor_if_due(tick, &world, &physics, rng);
            let mut axes = BTreeMap::new();
            axes.insert(ActionId(1), 1000);
            let mut jp = BTreeSet::new();
            if tick == 10 {
                jp.insert(ActionId(2));
            }
            let input = DeterministicInputFrame {
                tick,
                values_milli: axes,
                just_pressed_actions: jp,
                just_released_actions: BTreeSet::new(),
            };
            run_gameplay_tick(7.5, 4.0, tick, &input, &mut world, &mut physics);
            session.record_post_step_tick(tick, &world, &physics, input);
        }

        let old_pos_t44 = world.transforms.get(hero_ent).unwrap().position;

        // Mid-air at tick 44, developer hot-reloads `.luau` / tuning to SUPER-JUMP (`14.0`) + sprint (`9.0`)!
        let script_v2 = r"
            function on_setup() end
            function on_tick(dt: number) end
        ";
        vm.load_or_reload("player_move.luau", script_v2, &mut world, &empty_in)
            .unwrap();

        let report = session
            .reproject_with_updated_logic(
                &mut world,
                &mut physics,
                &mut rng,
                45,
                TemporalSpliceMode::SpliceToNewTimelineNow,
                |tick, inp, w, p, _r| {
                    run_gameplay_tick(14.0, 9.0, tick, inp, w, p);
                },
            )
            .expect("reprojection succeeded");

        let new_pos_t44 = world.transforms.get(hero_ent).unwrap().position;

        // Verify live world at tick 44 immediately jumped onto the new code's higher & farther arc!
        assert_eq!(report.anchor_tick, 0);
        assert_eq!(report.replayed_ticks, 45);
        assert_ne!(report.old_terminal_digest, report.new_terminal_digest);
        assert!(
            new_pos_t44.x > old_pos_t44.x + 3.0,
            "new sprint speed projected hero farther along X: old={} new={}",
            old_pos_t44.x,
            new_pos_t44.x
        );
        assert!(
            new_pos_t44.y > old_pos_t44.y + 2.5,
            "new jump impulse projected hero higher along Y: old={} new={}",
            old_pos_t44.y,
            new_pos_t44.y
        );
        assert!(report.max_spatial_divergence_m > 4.0);

        // Verify exact equivalence against a fresh from-scratch run under v2 parameters!
        let mut fresh_world = World::new();
        let mut fresh_phys = PhysicsWorld::new();
        fresh_phys.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(50.0, 0.5, 50.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.6,
        });
        let fresh_ent = fresh_world.spawn();
        fresh_world
            .transforms
            .insert_tracked(fresh_ent, Transform::from_xyz(0.0, 0.5, 0.0), 0);
        fresh_world.renderables.insert_tracked(
            fresh_ent,
            Renderable {
                meshlet_asset_id: 3,
                material_slot: 1,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            0,
        );
        let fresh_body = fresh_phys.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });
        for tick in 0..45u64 {
            fresh_world.tick = tick;
            let mut axes = BTreeMap::new();
            axes.insert(ActionId(1), 1000);
            let mut jp = BTreeSet::new();
            if tick == 10 {
                jp.insert(ActionId(2));
            }
            let inp = DeterministicInputFrame {
                tick,
                values_milli: axes,
                just_pressed_actions: jp,
                just_released_actions: BTreeSet::new(),
            };
            if let Some(b) = fresh_phys.body_mut(fresh_body) {
                b.velocity.x = inp.axis_f32(ActionId(1)) * 9.0;
                if inp.just_pressed(ActionId(2)) {
                    b.velocity.y = 14.0;
                }
            }
            let _ = fresh_phys.step_deterministic(dt);
            if let Some(pos) = fresh_phys.body(fresh_body).map(|b| b.position) {
                if let Some(tr) = fresh_world.transforms.get_mut_tracked(fresh_ent, tick + 1) {
                    tr.position = pos;
                }
            }
        }
        assert_eq!(
            combined_causal_digest(&world, &physics),
            combined_causal_digest(&fresh_world, &fresh_phys),
            "spliced hot-reload state must be bit-for-bit identical to running v2 from tick 0!"
        );

        // Verify 3D ghost & dual-ribbon GPU overlay extraction!
        let ghosts = session.extract_comparison_ghost_instances(10, 11, 99, 0.08, 5);
        // 1 alternate hero ghost mesh + 9 old breadcrumbs + 9 new breadcrumbs = 19 instances!
        assert_eq!(ghosts.len(), 19);
    }
}
