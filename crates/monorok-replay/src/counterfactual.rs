//! Counterfactual Delta-Debugging & Causal Root-Cause Minimizer (`SPEC.md DET-007`).
//!
//! Combines `.mrkflight` time-travel capsules ([`FlightScrubber`]) with Andreas Zeller's
//! **Delta Debugging (`ddmin`)** algorithm accelerated across [`JobPool`] workers:
//! 1. **Temporal Horizon Bisection (`O(log T)`):** Pinpoints the exact `first_failing_tick` and
//!    advances to the latest pre-bug [`FlightAnchorKeyframe`] that still reproduces the failure.
//! 2. **1-Minimal Causal Entity Witness (`parallel_ddmin`):** Strips away bystander entities across
//!    parallel counterfactual timelines until removing *any single remaining entity* makes the
//!    failure vanish.
//! 3. **1-Minimal Input Sequence (`parallel_ddmin`):** Zeroes out irrelevant axis wiggles and button
//!    transitions, isolating the minimal input sequence and exporting a self-contained `.mrkflight`
//!    regression witness (`<= 512 KiB`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use monorok_core::{JobPool, Vec3};
use monorok_ecs::Entity;
use monorok_input::{ActionId, DeterministicInputFrame};

use crate::flight_recorder::{
    encode_mrkflight_slice, FlightAnchorKeyframe, FlightBreadcrumb, FlightScrubber,
    FlightTickRecord,
};

/// Atomic input event extracted from a `.mrkflight` window for fine-grained `ddmin` pruning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterfactualInputAtom {
    InitialAxis {
        action: ActionId,
        milli: i16,
    },
    AxisDelta {
        rel_tick: usize,
        action: ActionId,
        milli: i16,
    },
    JustPressed {
        rel_tick: usize,
        action: ActionId,
    },
    JustReleased {
        rel_tick: usize,
        action: ActionId,
    },
}

/// Built-in kinematic invariant predicates for standalone `.mrkflight` minimization
/// (`monorok-cli minimize-flight`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KinematicFlightInvariant {
    /// Triggers when any entity exits `[-half_extents, +half_extents]`.
    OutOfBounds { half_extents: Vec3 },
    /// Triggers when any entity's speed exceeds `max_speed_mps`.
    MaxSpeedExceeded { max_speed_mps: f32 },
    /// Triggers when two distinct entities come closer than `min_distance_m` (clipping/tunneling).
    PairwiseProximity { min_distance_m: f32 },
}

/// Summary & minimized `.mrkflight` witness returned by [`CounterfactualMinimizer::minimize_flight`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CounterfactualReport {
    pub seed: u32,
    pub root_anchor_tick: u64,
    pub first_failing_tick: u64,
    pub original_ticks: usize,
    pub minimized_ticks: usize,
    pub original_entities: usize,
    pub minimal_entities: Vec<Entity>,
    pub original_input_atoms: usize,
    pub minimal_input_atoms: usize,
    pub timelines_evaluated: usize,
    /// Valid LZ4-compressed, FNV-64-sealed `.mrkflight` (`MRKF` v1) witness containing only the
    /// 1-minimal causal entities, tick window, and input transitions.
    pub minimized_mrkflight: Vec<u8>,
}

/// Executes Andreas Zeller's **Delta Debugging (`ddmin`)** algorithm in parallel across `pool`,
/// returning a **1-minimal** subset `(minimal_witness, evaluations_count)` for which
/// `subset_triggers_failure(&minimal_witness)` holds while removing any single item returns `false`.
///
/// Assumes `subset_triggers_failure(candidates)` is `true`.
#[must_use]
pub fn parallel_ddmin<T, F>(
    candidates: &[T],
    pool: &JobPool,
    subset_triggers_failure: F,
) -> (Vec<T>, usize)
where
    T: Clone + Send + Sync,
    F: Fn(&[T]) -> bool + Sync,
{
    if candidates.is_empty() {
        return (Vec::new(), 0);
    }
    let mut evals = 1usize;
    if subset_triggers_failure(&[]) {
        return (Vec::new(), evals);
    }
    if candidates.len() == 1 {
        return (candidates.to_vec(), evals);
    }

    let mut active: Vec<T> = candidates.to_vec();
    let mut n = 2usize;

    while active.len() >= 2 {
        let len = active.len();
        n = n.min(len);

        // 1. Test `n` disjoint chunks `Delta_0 .. Delta_{n-1}` in parallel across `JobPool`.
        let subsets: Vec<Vec<T>> = (0..n)
            .map(|i| {
                let start = (i * len) / n;
                let end = ((i + 1) * len) / n;
                active[start..end].to_vec()
            })
            .collect();

        evals += subsets.len();
        let subset_hits =
            pool.parallel_map_deterministic(&subsets, 1, |_idx, sub| subset_triggers_failure(sub));
        if let Some(win_idx) = subset_hits.iter().position(|&hit| hit) {
            active = subsets.into_iter().nth(win_idx).unwrap_or_default();
            n = 2;
            continue;
        }

        // 2. When `n > 2`, test complements `Nabla_i = active \ Delta_i` in parallel.
        //    (For `n == 2`, `Nabla_0 == Delta_1` and `Nabla_1 == Delta_0`, already tested above!)
        if n > 2 {
            let complements: Vec<Vec<T>> = (0..n)
                .map(|i| {
                    let start = (i * len) / n;
                    let end = ((i + 1) * len) / n;
                    let mut comp = Vec::with_capacity(len - (end - start));
                    comp.extend_from_slice(&active[..start]);
                    comp.extend_from_slice(&active[end..]);
                    comp
                })
                .collect();

            evals += complements.len();
            let comp_hits = pool.parallel_map_deterministic(&complements, 1, |_idx, comp| {
                subset_triggers_failure(comp)
            });
            if let Some(win_idx) = comp_hits.iter().position(|&hit| hit) {
                active = complements.into_iter().nth(win_idx).unwrap_or_default();
                n = (n - 1).max(2);
                continue;
            }
        }

        // 3. Refine partition granularity; when `n == len`, all `len - 1` complements passed -> 1-minimal!
        if n < len {
            n = (n * 2).min(len);
        } else {
            break;
        }
    }

    (active, evals)
}

/// Automated counterfactual causal bisector over `.mrkflight` recordings (`DET-007`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CounterfactualMinimizer;

impl CounterfactualMinimizer {
    /// Minimizes a `.mrkflight` [`FlightScrubber`] across time, causal entities, and discrete input
    /// transitions using parallel `ddmin` over `pool`.
    ///
    /// Returns `None` if `reproduces_failure` does not trigger on the full recorded flight.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn minimize_flight<F>(
        scrubber: &FlightScrubber,
        pool: &JobPool,
        reproduces_failure: F,
    ) -> Option<CounterfactualReport>
    where
        F: Fn(&FlightAnchorKeyframe, &[DeterministicInputFrame]) -> bool + Sync,
    {
        let anchors = scrubber.anchors();
        let ticks = scrubber.ticks();
        let inputs = scrubber.reconstructed_inputs();
        if anchors.is_empty() || ticks.is_empty() || inputs.len() != ticks.len() {
            return None;
        }

        let eval_counter = AtomicUsize::new(0);
        let check = |anchor: &FlightAnchorKeyframe, slice_inputs: &[DeterministicInputFrame]| {
            eval_counter.fetch_add(1, Ordering::Relaxed);
            reproduces_failure(anchor, slice_inputs)
        };

        let first_anchor = &anchors[0];
        let anchor0_tick_pos = ticks.partition_point(|t| t.tick < first_anchor.tick);
        if anchor0_tick_pos >= ticks.len() || !check(first_anchor, &inputs[anchor0_tick_pos..]) {
            return None;
        }

        // Stage 1A: Binary-search the earliest failing tick index `first_fail_idx`.
        let mut lo = anchor0_tick_pos;
        let mut hi = ticks.len() - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if check(first_anchor, &inputs[anchor0_tick_pos..=mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let first_fail_idx = lo;
        let first_failing_tick = ticks[first_fail_idx].tick;

        // Stage 1B: Advance to the latest pre-bug anchor keyframe that still reproduces the failure.
        let mut best_anchor_idx = 0usize;
        let mut best_start_idx = anchor0_tick_pos;
        for (a_idx, anchor) in anchors.iter().enumerate().skip(1) {
            if anchor.tick > first_failing_tick {
                break;
            }
            let start_idx = ticks.partition_point(|t| t.tick < anchor.tick);
            if start_idx <= first_fail_idx && check(anchor, &inputs[start_idx..=first_fail_idx]) {
                best_anchor_idx = a_idx;
                best_start_idx = start_idx;
            }
        }

        let root_anchor = &anchors[best_anchor_idx];
        let window_ticks = &ticks[best_start_idx..=first_fail_idx];
        let window_inputs = &inputs[best_start_idx..=first_fail_idx];

        // Stage 2: 1-Minimal Causal Entity Set via `parallel_ddmin`.
        let (minimal_poses, ent_evals) =
            parallel_ddmin(&root_anchor.entities, pool, |pose_subset| {
                let candidate_anchor = FlightAnchorKeyframe {
                    tick: root_anchor.tick,
                    world_state_hash: root_anchor.world_state_hash,
                    luau_vm_digest: root_anchor.luau_vm_digest,
                    entities: pose_subset.to_vec(),
                };
                reproduces_failure(&candidate_anchor, window_inputs)
            });
        eval_counter.fetch_add(ent_evals, Ordering::Relaxed);

        let min_anchor = FlightAnchorKeyframe {
            tick: root_anchor.tick,
            world_state_hash: root_anchor.world_state_hash,
            luau_vm_digest: root_anchor.luau_vm_digest,
            entities: minimal_poses,
        };

        // Stage 3: Extract discrete input atoms across `window_ticks` and prune via `parallel_ddmin`.
        let all_atoms = extract_input_atoms(window_ticks, &window_inputs[0]);
        let original_input_atoms = all_atoms.len();
        let (minimal_atoms, atom_evals) = parallel_ddmin(&all_atoms, pool, |atom_subset| {
            let synth_inputs = synthesize_inputs_from_atoms(window_ticks, atom_subset);
            reproduces_failure(&min_anchor, &synth_inputs)
        });
        eval_counter.fetch_add(atom_evals, Ordering::Relaxed);

        let min_tick_records = build_minimized_tick_records(window_ticks, &minimal_atoms);
        let retained_breadcrumbs: Vec<FlightBreadcrumb> = scrubber
            .breadcrumbs()
            .iter()
            .filter(|b| b.tick >= min_anchor.tick && b.tick <= first_failing_tick)
            .cloned()
            .collect();
        let minimized_mrkflight = encode_mrkflight_slice(
            scrubber.seed,
            std::slice::from_ref(&min_anchor),
            &min_tick_records,
            &retained_breadcrumbs,
        );
        let minimal_entities = min_anchor.entities.iter().map(|p| p.entity).collect();

        Some(CounterfactualReport {
            seed: scrubber.seed,
            root_anchor_tick: min_anchor.tick,
            first_failing_tick,
            original_ticks: ticks.len(),
            minimized_ticks: min_tick_records.len(),
            original_entities: root_anchor.entities.len(),
            minimal_entities,
            original_input_atoms,
            minimal_input_atoms: minimal_atoms.len(),
            timelines_evaluated: eval_counter.load(Ordering::Relaxed),
            minimized_mrkflight,
        })
    }

    /// Evaluates a built-in [`KinematicFlightInvariant`] by integrating recorded entity velocities
    /// and action-driven accelerations (`ActionId(1)` X, `ActionId(2)` Y, `ActionId(3)` Z) from an
    /// anchor keyframe across `inputs`.
    #[must_use]
    pub fn evaluate_kinematic_invariant(
        anchor: &FlightAnchorKeyframe,
        inputs: &[DeterministicInputFrame],
        dt: f32,
        accel_per_unit_input: f32,
        invariant: KinematicFlightInvariant,
    ) -> bool {
        let mut states: Vec<(Entity, Vec3, Vec3)> = anchor
            .entities
            .iter()
            .map(|p| {
                let (tr, vel) = p.to_transform_and_vel();
                (p.entity, tr.position, vel)
            })
            .collect();

        let check_states = |st: &[(Entity, Vec3, Vec3)]| -> bool {
            match invariant {
                KinematicFlightInvariant::OutOfBounds { half_extents } => {
                    st.iter().any(|(_, pos, _)| {
                        pos.x.abs() > half_extents.x
                            || pos.y.abs() > half_extents.y
                            || pos.z.abs() > half_extents.z
                    })
                }
                KinematicFlightInvariant::MaxSpeedExceeded { max_speed_mps } => {
                    let limit_sq = max_speed_mps * max_speed_mps;
                    st.iter().any(|(_, _, vel)| vel.length_sq() > limit_sq)
                }
                KinematicFlightInvariant::PairwiseProximity { min_distance_m } => {
                    let min_sq = min_distance_m * min_distance_m;
                    for i in 0..st.len() {
                        for j in (i + 1)..st.len() {
                            if (st[i].1 - st[j].1).length_sq() < min_sq {
                                return true;
                            }
                        }
                    }
                    false
                }
            }
        };

        if check_states(&states) {
            return true;
        }

        for frame in inputs {
            let ax = frame.axis_f32(ActionId(1));
            let ay = frame.axis_f32(ActionId(2));
            let az = frame.axis_f32(ActionId(3));
            let impulse_boost = if frame.just_pressed(ActionId(10)) {
                6.0
            } else {
                0.0
            };
            for (idx, (_, pos, vel)) in states.iter_mut().enumerate() {
                if idx == 0 {
                    *vel += Vec3::new(ax, ay, az) * (accel_per_unit_input * dt);
                    if impulse_boost > 0.0 {
                        vel.y += impulse_boost;
                    }
                }
                *pos += *vel * dt;
            }
            if check_states(&states) {
                return true;
            }
        }
        false
    }
}

fn extract_input_atoms(
    window_ticks: &[FlightTickRecord],
    first_reconstructed: &DeterministicInputFrame,
) -> Vec<CounterfactualInputAtom> {
    let mut initial_map = first_reconstructed.values_milli.clone();
    // Roll back tick-0 deltas if tick-0 itself mutated axes so `InitialAxis` represents pre-tick-0 held state.
    if let Some(t0) = window_ticks.first() {
        for &(act, _) in &t0.axis_deltas {
            initial_map.remove(&act);
        }
    }
    let mut atoms = Vec::new();
    for (&action, &milli) in &initial_map {
        if milli != 0 {
            atoms.push(CounterfactualInputAtom::InitialAxis { action, milli });
        }
    }
    for (rel_tick, rec) in window_ticks.iter().enumerate() {
        for &(action, milli) in &rec.axis_deltas {
            atoms.push(CounterfactualInputAtom::AxisDelta {
                rel_tick,
                action,
                milli,
            });
        }
        for &action in &rec.just_pressed {
            atoms.push(CounterfactualInputAtom::JustPressed { rel_tick, action });
        }
        for &action in &rec.just_released {
            atoms.push(CounterfactualInputAtom::JustReleased { rel_tick, action });
        }
    }
    atoms
}

fn synthesize_inputs_from_atoms(
    window_ticks: &[FlightTickRecord],
    atoms: &[CounterfactualInputAtom],
) -> Vec<DeterministicInputFrame> {
    let mut running: BTreeMap<ActionId, i16> = BTreeMap::new();
    let mut per_tick_deltas: Vec<Vec<(ActionId, i16)>> = vec![Vec::new(); window_ticks.len()];
    let mut per_tick_jp: Vec<BTreeSet<ActionId>> = vec![BTreeSet::new(); window_ticks.len()];
    let mut per_tick_jr: Vec<BTreeSet<ActionId>> = vec![BTreeSet::new(); window_ticks.len()];

    for &atom in atoms {
        match atom {
            CounterfactualInputAtom::InitialAxis { action, milli } => {
                if milli != 0 {
                    running.insert(action, milli);
                }
            }
            CounterfactualInputAtom::AxisDelta {
                rel_tick,
                action,
                milli,
            } => {
                if let Some(slot) = per_tick_deltas.get_mut(rel_tick) {
                    slot.push((action, milli));
                }
            }
            CounterfactualInputAtom::JustPressed { rel_tick, action } => {
                if let Some(slot) = per_tick_jp.get_mut(rel_tick) {
                    slot.insert(action);
                }
            }
            CounterfactualInputAtom::JustReleased { rel_tick, action } => {
                if let Some(slot) = per_tick_jr.get_mut(rel_tick) {
                    slot.insert(action);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(window_ticks.len());
    for (idx, rec) in window_ticks.iter().enumerate() {
        for &(act, val) in &per_tick_deltas[idx] {
            if val == 0 {
                running.remove(&act);
            } else {
                running.insert(act, val);
            }
        }
        out.push(DeterministicInputFrame {
            tick: rec.tick,
            values_milli: running.clone(),
            just_pressed_actions: per_tick_jp[idx].clone(),
            just_released_actions: per_tick_jr[idx].clone(),
        });
    }
    out
}

fn build_minimized_tick_records(
    window_ticks: &[FlightTickRecord],
    atoms: &[CounterfactualInputAtom],
) -> Vec<FlightTickRecord> {
    let mut out: Vec<FlightTickRecord> = window_ticks
        .iter()
        .map(|rec| FlightTickRecord {
            tick: rec.tick,
            world_state_hash: rec.world_state_hash,
            luau_vm_digest: rec.luau_vm_digest,
            frame_cpu_us: rec.frame_cpu_us,
            axis_deltas: Vec::new(),
            just_pressed: Vec::new(),
            just_released: Vec::new(),
        })
        .collect();

    for &atom in atoms {
        match atom {
            CounterfactualInputAtom::InitialAxis { action, milli } => {
                if let Some(first) = out.first_mut() {
                    first.axis_deltas.push((action, milli));
                }
            }
            CounterfactualInputAtom::AxisDelta {
                rel_tick,
                action,
                milli,
            } => {
                if let Some(rec) = out.get_mut(rel_tick) {
                    rec.axis_deltas.push((action, milli));
                }
            }
            CounterfactualInputAtom::JustPressed { rel_tick, action } => {
                if let Some(rec) = out.get_mut(rel_tick) {
                    rec.just_pressed.push(action);
                }
            }
            CounterfactualInputAtom::JustReleased { rel_tick, action } => {
                if let Some(rec) = out.get_mut(rel_tick) {
                    rec.just_released.push(action);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HolographicFlightRecorder;
    use monorok_ecs::{Transform, Velocity, World};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn counterfactual_ddmin_isolates_2_causal_entities_and_1_input_from_40_entity_chaos() {
        let mut world = World::new();
        let mut recorder = HolographicFlightRecorder::new(0xCA05_2026, 600, 20);

        // Spawn 40 entities: Entity #0 is the player, Entity #27 is a moving hazard at `(10, 0, 0)`
        // drifting `-X` at `-5 m/s`, and 38 bystander props scattered elsewhere!
        let mut entities = Vec::new();
        for i in 0..40u32 {
            let e = world.spawn();
            let (pos, vel) = if i == 0 {
                (Vec3::ZERO, Vec3::ZERO)
            } else if i == 27 {
                (Vec3::new(1.1, 0.0, 0.0), Vec3::ZERO)
            } else {
                (
                    Vec3::new((i as f32) * 8.0 + 30.0, 5.0, -20.0),
                    Vec3::new(0.0, 0.2, 0.0),
                )
            };
            world
                .transforms
                .insert_tracked(e, Transform::from_xyz(pos.x, pos.y, pos.z), 0);
            world.velocities.insert_tracked(
                e,
                Velocity {
                    linear: vel,
                    angular_y: 0.0,
                },
                0,
            );
            entities.push(e);
        }

        // Record 80 ticks with lots of irrelevant button/axis noise on Actions 2, 3, 5, 7, plus the
        // actual causal dash `ActionId(1) = +1000` starting at tick 25 so Player (#0) collides with
        // Hazard (#27) around tick 45, followed by 35 more post-bug ticks!
        let dt = 1.0 / 60.0;
        let mut held_axes: BTreeMap<ActionId, i16> = BTreeMap::new();
        for tick in 0..80u64 {
            world.tick = tick;
            let mut jp = BTreeSet::new();
            if tick == 41 {
                held_axes.insert(ActionId(5), 750);
                jp.insert(ActionId(8));
            }
            if tick == 42 {
                held_axes.insert(ActionId(1), 1000);
            }
            if tick == 43 {
                held_axes.insert(ActionId(3), -400);
            }
            if tick == 45 {
                jp.insert(ActionId(9));
            }
            let input = DeterministicInputFrame {
                tick,
                values_milli: held_axes.clone(),
                just_pressed_actions: jp,
                just_released_actions: BTreeSet::new(),
            };

            let ax = input.axis_f32(ActionId(1));
            if let Some(v0) = world.velocities.get_mut_tracked(entities[0], tick) {
                v0.linear.x += ax * 20.0 * dt;
            }
            for &e in &entities {
                let lin = world.velocities.get(e).map_or(Vec3::ZERO, |v| v.linear);
                if let Some(tr) = world.transforms.get_mut_tracked(e, tick) {
                    tr.position += lin * dt;
                }
            }
            recorder.record_tick(&world, &input, 0x1111, 85);
        }

        let capsule = recorder.export_mrkflight_bytes();
        let scrubber = FlightScrubber::open(&capsule).expect("valid .mrkflight");
        let pool = JobPool::default();

        // Failure predicate: any two entities come within `0.45 m` (collision/clipping)!
        // Notice: ONLY Player (`entities[0]`) + Hazard (`entities[27]`) + `ActionId(1)` dash cause it!
        let report = CounterfactualMinimizer::minimize_flight(
            &scrubber,
            &pool,
            |anchor, candidate_inputs| {
                // Only `entities[0]` responds to `ActionId(1)` dash!
                let mut states: Vec<(Entity, Vec3, Vec3)> = anchor
                    .entities
                    .iter()
                    .map(|p| {
                        let (tr, v) = p.to_transform_and_vel();
                        (p.entity, tr.position, v)
                    })
                    .collect();
                for frame in candidate_inputs {
                    let ax = frame.axis_f32(ActionId(1));
                    for (ent, pos, vel) in &mut states {
                        if *ent == entities[0] {
                            vel.x += ax * 20.0 * dt;
                        }
                        *pos += *vel * dt;
                    }
                    for i in 0..states.len() {
                        for j in (i + 1)..states.len() {
                            if (states[i].1 - states[j].1).length_sq() < 0.45 * 0.45 {
                                return true;
                            }
                        }
                    }
                }
                false
            },
        )
        .expect("bug reproduced and minimized");

        // 1. Temporal window shrunk from 80 ticks down to `[40 ..= first_failing_tick]` (< 20 ticks)!
        assert_eq!(report.original_ticks, 80);
        assert_eq!(report.root_anchor_tick, 40);
        assert!(report.minimized_ticks < 20);

        // 2. Stripped 38 of 40 entities -> 1-minimal witness is EXACTLY `{entities[0], entities[27]}`!
        assert_eq!(report.original_entities, 40);
        assert_eq!(report.minimal_entities, vec![entities[0], entities[27]]);

        // 3. Stripped all irrelevant noise actions -> ONLY the `ActionId(1)` dash atom remains!
        assert!(report.original_input_atoms >= 3);
        assert_eq!(report.minimal_input_atoms, 1);

        // 4. Exported witness is a valid, self-contained `.mrkflight` that opens cleanly in `FlightScrubber`!
        let min_scrubber =
            FlightScrubber::open(&report.minimized_mrkflight).expect("valid minimized .mrkflight");
        assert_eq!(min_scrubber.anchors().len(), 1);
        assert_eq!(min_scrubber.anchors()[0].entities.len(), 2);
        assert_eq!(min_scrubber.ticks().len(), report.minimized_ticks);
    }
}
