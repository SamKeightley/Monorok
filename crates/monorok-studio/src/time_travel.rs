//! Monorok-Exclusive Exponential Superpowers:
//! 1. **Time-Travel Play-In-Editor (`T-PIE`)** — frame-exact rewind & retroactive re-simulation
//!    with ghosted before/after 3D trajectory ribbons (`TOOL-013`).
//! 2. **"Keep From Play" Selective Diff Drawer** — cherry-pick physics-settled transforms or
//!    tuned properties back into the authored scene via coalesced `Ctrl+Z` undo (`TOOL-013`).
//! 3. **Multiverse A/B Split-Viewport** — 2–4 synchronized parallel realities fed identical live
//!    inputs with exact `FNV-64` divergence pinpointing & 1-click reality promotion (`TOOL-013`).

use monorok_core::{Fnv64Hasher, Vec3};
use monorok_ecs::{Entity, Transform, World, WorldSnapshot};
use monorok_scene::{Scene, SceneError};

use crate::commands::{EditorCommand, EditorCommandStack};

/// Compact deterministic player/test input recorded for each `T-PIE` tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RecordedTickInput {
    pub tick: u64,
    pub move_xz: [f32; 2],
    pub jump_pressed: bool,
    pub action_mask: u32,
}

/// Before/after 3D trajectory ghost produced when editing a script/parameter while rewound in `T-PIE`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrajectoryGhostDiff {
    pub entity: Option<Entity>,
    pub rewind_frame: u64,
    pub before_points: Vec<Vec3>,
    pub after_points: Vec<Vec3>,
    pub max_deviation_m: f32,
}

/// Time-Travel Play-In-Editor session storing periodic world keyframes + deterministic input log.
#[derive(Clone, Debug)]
pub struct TimeTravelPieSession {
    pub keyframe_interval: u64,
    pub current_frame: u64,
    pub max_recorded_frame: u64,
    pub paused: bool,
    keyframes: Vec<(u64, WorldSnapshot)>,
    inputs: Vec<RecordedTickInput>,
    pub active_ghost: Option<TrajectoryGhostDiff>,
}

impl TimeTravelPieSession {
    /// Captures the frame-0 deterministic world keyframe and starts recording.
    #[must_use]
    pub fn start(world: &World, keyframe_interval: u64) -> Self {
        Self {
            keyframe_interval: keyframe_interval.max(1),
            current_frame: 0,
            max_recorded_frame: 0,
            paused: false,
            keyframes: vec![(0, world.capture_snapshot())],
            inputs: Vec::new(),
            active_ghost: None,
        }
    }

    /// Records `input`, steps `world` via caller-supplied deterministic `stepper`, and caches periodic keyframes.
    pub fn record_step<F>(&mut self, world: &mut World, input: RecordedTickInput, mut stepper: F)
    where
        F: FnMut(&mut World, RecordedTickInput),
    {
        if self.paused {
            return;
        }
        // Truncate future branch if resuming from a rewound frame
        let idx = self.current_frame as usize;
        if idx < self.inputs.len() {
            self.inputs.truncate(idx);
            self.keyframes.retain(|(f, _)| *f <= self.current_frame);
            self.max_recorded_frame = self.current_frame;
        }

        stepper(world, input);
        self.inputs.push(input);
        self.current_frame += 1;
        self.max_recorded_frame = self.max_recorded_frame.max(self.current_frame);

        if self.current_frame % self.keyframe_interval == 0 {
            self.keyframes
                .push((self.current_frame, world.capture_snapshot()));
        }
    }

    /// Rewinds or scrubs `world` to exact `target_frame` by restoring the nearest prior keyframe
    /// and deterministically re-simulating the remaining delta ticks.
    pub fn scrub_to_frame<F>(&mut self, world: &mut World, target_frame: u64, mut stepper: F)
    where
        F: FnMut(&mut World, RecordedTickInput),
    {
        let clamped = target_frame.min(self.max_recorded_frame);
        let Some((kf_frame, kf_snap)) = self
            .keyframes
            .iter()
            .rev()
            .find(|(f, _)| *f <= clamped)
            .cloned()
        else {
            return;
        };
        world.restore_snapshot(kf_snap);
        for f in kf_frame..clamped {
            if let Some(&inp) = self.inputs.get(f as usize) {
                stepper(world, inp);
            }
        }
        self.current_frame = clamped;
    }

    /// Retroactively re-simulates `[rewind_frame..=max_recorded_frame]` with an updated rule/script
    /// `new_stepper` vs. the previous `old_stepper`, generating a ghosted before/after 3D trajectory ribbon!
    pub fn compute_retroactive_ghost<FOld, FNew>(
        &mut self,
        tracked_entity: Entity,
        rewind_frame: u64,
        mut old_stepper: FOld,
        mut new_stepper: FNew,
    ) -> TrajectoryGhostDiff
    where
        FOld: FnMut(&mut World, RecordedTickInput),
        FNew: FnMut(&mut World, RecordedTickInput),
    {
        let clamped = rewind_frame.min(self.max_recorded_frame);
        let Some((kf_frame, kf_snap)) = self
            .keyframes
            .iter()
            .rev()
            .find(|(f, _)| *f <= clamped)
            .cloned()
        else {
            return TrajectoryGhostDiff::default();
        };

        let mut base_world = World::new();
        base_world.restore_snapshot(kf_snap);
        for f in kf_frame..clamped {
            if let Some(&inp) = self.inputs.get(f as usize) {
                old_stepper(&mut base_world, inp);
            }
        }

        let base_snap = base_world.capture_snapshot();
        let mut old_world = World::new();
        old_world.restore_snapshot(base_snap);
        let mut new_world = base_world;
        let mut before_points = Vec::new();
        let mut after_points = Vec::new();
        let mut max_dev = 0.0_f32;

        for f in clamped..self.max_recorded_frame {
            if let Some(&inp) = self.inputs.get(f as usize) {
                old_stepper(&mut old_world, inp);
                new_stepper(&mut new_world, inp);
                let p_old = old_world
                    .transforms
                    .get(tracked_entity)
                    .map_or(Vec3::ZERO, |t| t.position);
                let p_new = new_world
                    .transforms
                    .get(tracked_entity)
                    .map_or(Vec3::ZERO, |t| t.position);
                max_dev = max_dev.max(p_old.distance(p_new));
                before_points.push(p_old);
                after_points.push(p_new);
            }
        }

        let diff = TrajectoryGhostDiff {
            entity: Some(tracked_entity),
            rewind_frame: clamped,
            before_points,
            after_points,
            max_deviation_m: max_dev,
        };
        self.active_ghost = Some(diff.clone());
        diff
    }

    #[must_use]
    pub fn keyframe_frames(&self) -> Vec<u64> {
        self.keyframes.iter().map(|(f, _)| *f).collect()
    }
}

// ============================================================================
// "Keep From Play" Selective Simulation Diff Drawer
// ============================================================================

/// Single node delta discovered when comparing pre-PIE authored state against post-PIE simulated state.
#[derive(Clone, Debug, PartialEq)]
pub struct SimulationNodeDelta {
    pub node_id: u32,
    pub node_name: String,
    pub before_transform: Transform,
    pub after_transform: Transform,
    pub position_delta_m: f32,
    pub selected_to_keep: bool,
}

/// Computes exact per-node transform deltas produced during a Play-In-Editor session.
#[must_use]
pub fn compute_keep_from_play_diff(
    before_scene: &Scene,
    after_scene: &Scene,
    epsilon_m: f32,
) -> Vec<SimulationNodeDelta> {
    let eps = epsilon_m.max(1e-4);
    let mut deltas = Vec::new();
    for (before, after) in before_scene
        .nodes()
        .iter()
        .skip(1)
        .zip(after_scene.nodes().iter().skip(1))
    {
        if before.id != after.id {
            continue;
        }
        let pos_d = before
            .local_transform
            .position
            .distance(after.local_transform.position);
        let scale_d = before
            .local_transform
            .scale
            .distance(after.local_transform.scale);
        if pos_d >= eps || scale_d >= eps {
            deltas.push(SimulationNodeDelta {
                node_id: before.id,
                node_name: before.name.clone(),
                before_transform: before.local_transform,
                after_transform: after.local_transform,
                position_delta_m: pos_d,
                selected_to_keep: true,
            });
        }
    }
    deltas
}

/// Selectively commits checked [`SimulationNodeDelta`] rows into `authored_scene` via `history`
/// so the creator can undo/redo kept Play-Mode tweaks cleanly.
///
/// # Errors
/// Returns [`SceneError`] if any referenced node no longer exists.
pub fn commit_keep_from_play_deltas(
    deltas: &[SimulationNodeDelta],
    authored_scene: &mut Scene,
    world: Option<&mut World>,
    history: &mut EditorCommandStack,
) -> Result<usize, SceneError> {
    let mut committed = 0usize;
    let mut world_opt = world;
    for d in deltas {
        if !d.selected_to_keep {
            continue;
        }
        history.execute(
            EditorCommand::SetLocalTransform {
                node_id: d.node_id,
                before: d.before_transform,
                after: d.after_transform,
            },
            authored_scene,
            world_opt.as_deref_mut(),
        )?;
        committed += 1;
    }
    Ok(committed)
}

// ============================================================================
// Multiverse A/B Split-Viewport (2–4 Parallel Realities Driven by Identical Input)
// ============================================================================

/// Single parallel reality lane inside [`MultiverseViewportSession`].
#[derive(Debug)]
pub struct MultiverseLane {
    pub label: String,
    pub world: World,
    pub gravity_scale: f32,
    pub latest_digest: u64,
}

/// Divergence report pinpointing where Reality B departed from Baseline Reality A.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiverseDivergence {
    pub tick: u64,
    pub lane_index: usize,
    pub baseline_digest: u64,
    pub lane_digest: u64,
}

/// Runs 2–4 isolated parallel realities simultaneously on the exact same player input stream.
#[derive(Debug)]
pub struct MultiverseViewportSession {
    pub tick: u64,
    pub lanes: Vec<MultiverseLane>,
    pub first_divergence: Option<MultiverseDivergence>,
}

impl MultiverseViewportSession {
    /// Clones `baseline_world` into `2..=4` labeled reality lanes with distinct tuning multipliers.
    #[must_use]
    pub fn fork_from_world(baseline_world: &World, lane_specs: &[(&str, f32)]) -> Self {
        let count = lane_specs.len().clamp(2, 4);
        let base_snap = baseline_world.capture_snapshot();
        let mut lanes = Vec::with_capacity(count);
        for &(label, grav) in lane_specs.iter().take(count) {
            let mut w = World::new();
            w.restore_snapshot(base_snap.clone());
            let digest = hash_world_transforms(&w);
            lanes.push(MultiverseLane {
                label: label.to_string(),
                world: w,
                gravity_scale: grav,
                latest_digest: digest,
            });
        }
        Self {
            tick: 0,
            lanes,
            first_divergence: None,
        }
    }

    /// Steps every parallel reality lane using the exact same `input` and checks `FNV-64` divergence.
    pub fn step_all<F>(&mut self, input: RecordedTickInput, mut lane_stepper: F)
    where
        F: FnMut(&mut World, f32, RecordedTickInput),
    {
        self.tick += 1;
        for lane in &mut self.lanes {
            lane_stepper(&mut lane.world, lane.gravity_scale, input);
            lane.latest_digest = hash_world_transforms(&lane.world);
        }
        if self.first_divergence.is_none() && self.lanes.len() >= 2 {
            let base = self.lanes[0].latest_digest;
            for (idx, lane) in self.lanes.iter().enumerate().skip(1) {
                if lane.latest_digest != base {
                    self.first_divergence = Some(MultiverseDivergence {
                        tick: self.tick,
                        lane_index: idx,
                        baseline_digest: base,
                        lane_digest: lane.latest_digest,
                    });
                    break;
                }
            }
        }
    }

    /// Promotes winning reality lane `lane_idx` to become the new main `target_world`.
    pub fn promote_lane(&self, lane_idx: usize, target_world: &mut World) -> bool {
        let Some(lane) = self.lanes.get(lane_idx) else {
            return false;
        };
        let snap = lane.world.capture_snapshot();
        target_world.restore_snapshot(snap);
        true
    }
}

#[must_use]
pub fn hash_world_transforms(world: &World) -> u64 {
    let mut h = Fnv64Hasher::new();
    for (ent, tr) in world.transforms.iter() {
        h.write_u32(ent.index);
        h.write_u32(ent.generation);
        h.write_u32(tr.position.x.to_bits());
        h.write_u32(tr.position.y.to_bits());
        h.write_u32(tr.position.z.to_bits());
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_travel_pie_scrubs_back_and_computes_retroactive_ghost_ribbon() {
        let mut world = World::new();
        let hero = world.spawn();
        world
            .transforms
            .insert(hero, Transform::from_position(Vec3::ZERO));
        let mut tpie = TimeTravelPieSession::start(&world, 5);

        let old_step = |w: &mut World, inp: RecordedTickInput| {
            if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                tr.position.x += inp.move_xz[0] * 1.0;
            }
        };
        let new_step = |w: &mut World, inp: RecordedTickInput| {
            if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                tr.position.x += inp.move_xz[0] * 1.5;
            }
        };

        for t in 0..12 {
            tpie.record_step(
                &mut world,
                RecordedTickInput {
                    tick: t,
                    move_xz: [1.0, 0.0],
                    ..RecordedTickInput::default()
                },
                old_step,
            );
        }
        assert!((world.transforms.get(hero).unwrap().position.x - 12.0).abs() < 1e-4);

        tpie.scrub_to_frame(&mut world, 6, old_step);
        assert_eq!(tpie.current_frame, 6);
        assert!((world.transforms.get(hero).unwrap().position.x - 6.0).abs() < 1e-4);

        let ghost = tpie.compute_retroactive_ghost(hero, 6, old_step, new_step);
        assert_eq!(ghost.before_points.len(), 6);
        assert!((ghost.max_deviation_m - 3.0).abs() < 1e-3);
    }

    use monorok_scene::SceneId;

    #[test]
    fn keep_from_play_selectively_commits_only_checked_nodes() {
        let mut before = Scene::new(SceneId(1), "arena", "arena.mrkpak");
        let n1 = before
            .add_child_node(0, "CrateA", Transform::IDENTITY, None)
            .unwrap();
        let n2 = before
            .add_child_node(0, "CrateB", Transform::IDENTITY, None)
            .unwrap();
        let mut after = before.clone();
        after
            .set_local_transform(n1, Transform::from_position(Vec3::new(3.0, 0.0, 0.0)))
            .unwrap();
        after
            .set_local_transform(n2, Transform::from_position(Vec3::new(0.0, 4.0, 0.0)))
            .unwrap();

        let mut deltas = compute_keep_from_play_diff(&before, &after, 0.01);
        assert_eq!(deltas.len(), 2);
        deltas[1].selected_to_keep = false; // keep CrateA, reject CrateB

        let mut hist = EditorCommandStack::new();
        let kept = commit_keep_from_play_deltas(&deltas, &mut before, None, &mut hist).unwrap();
        assert_eq!(kept, 1);
        assert!((before.nodes()[n1 as usize].local_transform.position.x - 3.0).abs() < 1e-4);
        assert!((before.nodes()[n2 as usize].local_transform.position.y).abs() < 1e-4);
    }

    #[test]
    fn multiverse_ab_split_detects_exact_divergence_and_promotes_winning_lane() {
        let mut base = World::new();
        let hero = base.spawn();
        base.transforms
            .insert(hero, Transform::from_position(Vec3::new(0.0, 10.0, 0.0)));
        let mut mv = MultiverseViewportSession::fork_from_world(
            &base,
            &[("Earth 1.0g", 1.0), ("Lunar 0.16g", 0.16)],
        );
        mv.step_all(RecordedTickInput::default(), |w, g_scale, _| {
            if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                tr.position.y -= 0.5 * g_scale;
            }
        });
        let div = mv
            .first_divergence
            .as_ref()
            .expect("must detect divergence");
        assert_eq!(div.tick, 1);
        assert_eq!(div.lane_index, 1);

        assert!(mv.promote_lane(1, &mut base));
        assert!((base.transforms.get(hero).unwrap().position.y - 9.92).abs() < 1e-4);
    }
}
