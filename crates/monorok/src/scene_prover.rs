//! Coverage-Guided `1,000,000 Ticks/Sec` Symbiotic Scene Prover (`SPEC.md DET-010`).
//!
//! Pairs Monorok's microsecond headless tick rate (`~3 µs` empty / `~130 µs` 100-body 6-DOF) and
//! compact `(WorldSnapshot, PhysicsSnapshot)` forking with **AFL-style Novelty & State-Coverage
//! Exploration** across [`JobPool`] worker threads:
//! - Maintains a `65,536`-bit state-transition [`StateCoverageBitmap`] hashing quantized 3D
//!   spatial cells, velocity octants, and grounded/contact signatures.
//! - Evolves a frontier corpus of reachable scene states via parallel action-macro rollouts,
//!   checking [`SceneInvariant`] assertions (`NoNaNOrInfiniteState`, `KeepWithinBounds`,
//!   `ForbiddenZoneUnreachable`) on every tick.
//! - The instant any invariant fails, emits a self-contained `.mrkflight` (`MRKF` v1) witness
//!   capsule ready to scrub in `F12` Studio or minimize via `monorok-cli minimize-flight`.

#[cfg(feature = "physics")]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "physics")]
use std::time::Instant;

#[cfg(feature = "physics")]
use monorok_core::{DeterministicRng, JobPool};
use monorok_core::{Fnv64Hasher, Vec3};
#[cfg(feature = "physics")]
use monorok_ecs::{Entity, World, WorldSnapshot};
#[cfg(feature = "physics")]
use monorok_input::{ActionId, DeterministicInputFrame};
#[cfg(feature = "physics")]
use monorok_physics::{BodyHandle, PhysicsSnapshot, PhysicsWorld};
#[cfg(all(feature = "physics", feature = "replay"))]
use monorok_replay::HolographicFlightRecorder;

/// Built-in spatial & numerical invariants checked on every simulated tick by
/// [`InvariantSwarmProver`] (`DET-010`).
#[derive(Clone, Debug, PartialEq)]
pub enum SceneInvariant {
    /// Asserts every [`Transform`](monorok_ecs::Transform) and rigid-body position/velocity is finite (`!NaN && !Inf`).
    NoNaNOrInfiniteState,
    /// Asserts no dynamic entity/body escapes the world AABB `[min, max]`.
    KeepWithinBounds { min: Vec3, max: Vec3 },
    /// Asserts an adversarial player/agent cannot reach `(center, radius)` (e.g. sequence-break zone).
    ForbiddenZoneUnreachable {
        label: String,
        center: Vec3,
        radius: f32,
    },
}

/// Configuration for [`InvariantSwarmProver`] (`DET-010`).
#[derive(Clone, Debug, PartialEq)]
pub struct SceneProverConfig {
    pub waves: u32,
    pub branches_per_wave: usize,
    pub ticks_per_macro: u32,
    pub max_corpus_snapshots: usize,
    pub coverage_cell_size_m: f32,
    pub seed: u32,
}

impl Default for SceneProverConfig {
    fn default() -> Self {
        Self {
            waves: 16,
            branches_per_wave: 32,
            ticks_per_macro: 24,
            max_corpus_snapshots: 64,
            coverage_cell_size_m: 1.5,
            seed: 0x5CE4_2026,
        }
    }
}

/// Concrete counterexample & `.mrkflight` capsule emitted when [`InvariantSwarmProver`] falsifies
/// a [`SceneInvariant`].
#[cfg(feature = "physics")]
#[derive(Clone, Debug, PartialEq)]
pub struct ProverViolationWitness {
    pub invariant_description: String,
    pub failing_tick: u64,
    pub violating_position: Vec3,
    pub input_trace: Vec<DeterministicInputFrame>,
    pub witness_mrkflight: Vec<u8>,
}

/// Summary & throughput telemetry returned by [`InvariantSwarmProver::prove_scene`].
#[cfg(feature = "physics")]
#[derive(Clone, Debug, PartialEq)]
pub struct SceneProofReport {
    pub passed_all_invariants: bool,
    pub total_ticks_simulated: u64,
    pub waves_completed: u32,
    pub unique_coverage_cells: usize,
    pub frontier_corpus_size: usize,
    pub wall_time_us: u64,
    pub throughput_ticks_per_sec: f64,
    pub violation: Option<ProverViolationWitness>,
}

/// `65,536`-bit (`8 KiB`) lock-free/deterministic AFL-style spatial & kinematic coverage bitmap.
#[derive(Clone, Debug)]
pub struct StateCoverageBitmap {
    words: [u64; 1024],
    discovered_bits: usize,
}

impl Default for StateCoverageBitmap {
    fn default() -> Self {
        Self {
            words: [0u64; 1024],
            discovered_bits: 0,
        }
    }
}

impl StateCoverageBitmap {
    #[must_use]
    pub const fn discovered_cells(&self) -> usize {
        self.discovered_bits
    }

    #[must_use]
    pub fn hash_bucket(pos: Vec3, vel: Vec3, cell_size_m: f32, extra_tag: u64) -> u16 {
        let inv = 1.0 / cell_size_m.max(0.1);
        let cx = (pos.x * inv).floor() as i32;
        let cy = (pos.y * inv).floor() as i32;
        let cz = (pos.z * inv).floor() as i32;
        let octant = u32::from(vel.x >= 0.0)
            | (u32::from(vel.y >= 0.0) << 1)
            | (u32::from(vel.z >= 0.0) << 2)
            | (u32::from(vel.length_sq() > 0.25) << 3);
        let mut h = Fnv64Hasher::new();
        h.write_u32(cx as u32);
        h.write_u32(cy as u32);
        h.write_u32(cz as u32);
        h.write_u32(octant);
        h.write_u64(extra_tag);
        (h.finish() & 0xFFFF) as u16
    }

    /// Inserts `bucket` and returns `true` if this state cell had never been visited before.
    pub fn record_bucket(&mut self, bucket: u16) -> bool {
        let word_idx = (bucket >> 6) as usize;
        let bit_mask = 1u64 << (bucket & 63);
        if (self.words[word_idx] & bit_mask) == 0 {
            self.words[word_idx] |= bit_mask;
            self.discovered_bits += 1;
            true
        } else {
            false
        }
    }
}

#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
struct CorpusEntry {
    world_snap: WorldSnapshot,
    phys_snap: PhysicsSnapshot,
    tick: u64,
    input_prefix: Vec<DeterministicInputFrame>,
}

#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
struct MacroMutationSpec {
    corpus_idx: usize,
    move_dir_rad: f32,
    move_mag_milli: i16,
    jump_on_offset: Option<u32>,
    dash_on_offset: Option<u32>,
}

#[cfg(feature = "physics")]
#[derive(Clone, Debug)]
struct MacroRolloutResult {
    visited_buckets: Vec<u16>,
    terminal_world_snap: WorldSnapshot,
    terminal_phys_snap: PhysicsSnapshot,
    terminal_tick: u64,
    macro_inputs: Vec<DeterministicInputFrame>,
    ticks_run: u32,
    violation: Option<(String, u64, Vec3, usize)>,
}

/// Coverage-guided parallel swarm invariant prover (`DET-010`).
#[derive(Clone, Copy, Debug, Default)]
pub struct InvariantSwarmProver;

#[cfg(feature = "physics")]
impl InvariantSwarmProver {
    /// Explores reachable `(World, PhysicsWorld)` states across all CPU cores using novelty-guided
    /// action-macro mutations and verifies `invariants` on every tick (`DET-010`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn prove_scene<StepFn>(
        initial_world: &World,
        initial_physics: &PhysicsWorld,
        agent_entity: Option<Entity>,
        agent_body: Option<BodyHandle>,
        invariants: &[SceneInvariant],
        config: &SceneProverConfig,
        step_tick: StepFn,
    ) -> SceneProofReport
    where
        StepFn: Fn(u64, &DeterministicInputFrame, &mut World, &mut PhysicsWorld) + Sync,
    {
        let start_clock = Instant::now();
        let pool = JobPool::default();
        let mut coverage = StateCoverageBitmap::default();
        let mut rng = DeterministicRng::new(config.seed);

        let mut corpus = vec![CorpusEntry {
            world_snap: initial_world.capture_snapshot(),
            phys_snap: initial_physics.capture_compact_snapshot(),
            tick: initial_world.tick,
            input_prefix: Vec::new(),
        }];

        // Seed initial state cell.
        let (init_pos, init_vel) =
            sample_focus_pos_vel(initial_world, initial_physics, agent_entity, agent_body);
        let _ = coverage.record_bucket(StateCoverageBitmap::hash_bucket(
            init_pos,
            init_vel,
            config.coverage_cell_size_m,
            0,
        ));

        let branches = config.branches_per_wave.max(1);
        let macro_len = config.ticks_per_macro.max(1);
        let mut total_ticks_simulated = 0u64;
        let mut waves_completed = 0u32;

        for wave in 0..config.waves {
            waves_completed = wave + 1;
            let mut specs = Vec::with_capacity(branches);
            for b in 0..branches {
                // Bias toward newest high-novelty frontier entries while keeping root exploration alive.
                let corpus_idx = if b % 4 == 0 {
                    (rng.next_u32() as usize) % corpus.len()
                } else {
                    corpus
                        .len()
                        .saturating_sub(1 + ((rng.next_u32() as usize) % corpus.len().min(8)))
                };
                let move_dir_rad = rng.next_f32_unit() * std::f32::consts::TAU;
                let move_mag_milli = if rng.next_u32() % 8 == 0 { 0 } else { 1000 };
                let jump_on_offset = if rng.next_u32() % 3 == 0 {
                    Some(rng.next_u32() % macro_len)
                } else {
                    None
                };
                let dash_on_offset = if rng.next_u32() % 4 == 0 {
                    Some(rng.next_u32() % macro_len)
                } else {
                    None
                };
                specs.push(MacroMutationSpec {
                    corpus_idx,
                    move_dir_rad,
                    move_mag_milli,
                    jump_on_offset,
                    dash_on_offset,
                });
            }

            let results: Vec<MacroRolloutResult> =
                pool.parallel_map_deterministic(&specs, 1, |_idx, spec| {
                    let parent = &corpus[spec.corpus_idx];
                    let mut w = World::from_snapshot(parent.world_snap.clone());
                    let mut p = initial_physics.fork_lightweight();
                    p.restore_compact_snapshot(parent.phys_snap.clone());

                    let ax =
                        (spec.move_dir_rad.cos() * f32::from(spec.move_mag_milli)).round() as i16;
                    let az =
                        (spec.move_dir_rad.sin() * f32::from(spec.move_mag_milli)).round() as i16;

                    let mut visited_buckets = Vec::with_capacity(macro_len as usize);
                    let mut macro_inputs = Vec::with_capacity(macro_len as usize);
                    let mut violation = None;
                    let mut ticks_run = 0u32;

                    for step_off in 0..macro_len {
                        let tick = parent.tick + u64::from(step_off);
                        let mut axes = BTreeMap::new();
                        if ax != 0 {
                            axes.insert(ActionId(1), ax);
                        }
                        if az != 0 {
                            axes.insert(ActionId(3), az);
                        }
                        let mut jp = BTreeSet::new();
                        if spec.jump_on_offset == Some(step_off) {
                            jp.insert(ActionId(2));
                        }
                        if spec.dash_on_offset == Some(step_off) {
                            jp.insert(ActionId(10));
                        }
                        let inp = DeterministicInputFrame {
                            tick,
                            values_milli: axes,
                            just_pressed_actions: jp,
                            just_released_actions: BTreeSet::new(),
                        };

                        step_tick(tick, &inp, &mut w, &mut p);
                        macro_inputs.push(inp);
                        ticks_run += 1;

                        let (pos, vel) = sample_focus_pos_vel(&w, &p, agent_entity, agent_body);
                        visited_buckets.push(StateCoverageBitmap::hash_bucket(
                            pos,
                            vel,
                            config.coverage_cell_size_m,
                            u64::from(p.last_island_count()),
                        ));

                        if let Some((desc, bad_pos)) = check_invariants(&w, &p, invariants) {
                            violation = Some((desc, tick, bad_pos, macro_inputs.len()));
                            break;
                        }
                    }

                    MacroRolloutResult {
                        visited_buckets,
                        terminal_world_snap: w.capture_snapshot(),
                        terminal_phys_snap: p.capture_compact_snapshot(),
                        terminal_tick: parent.tick + u64::from(ticks_run),
                        macro_inputs,
                        ticks_run,
                        violation,
                    }
                });

            for (res, spec) in results.into_iter().zip(specs.iter()) {
                total_ticks_simulated += u64::from(res.ticks_run);
                let mut found_novel_cell = false;
                for &b in &res.visited_buckets {
                    if coverage.record_bucket(b) {
                        found_novel_cell = true;
                    }
                }

                if let Some((desc, fail_tick, bad_pos, used_len)) = res.violation {
                    let mut full_trace = corpus[spec.corpus_idx].input_prefix.clone();
                    full_trace.extend_from_slice(&res.macro_inputs[..used_len]);
                    let witness_mrkflight = build_witness_capsule(
                        config.seed,
                        initial_world,
                        initial_physics,
                        &full_trace,
                        &desc,
                        &step_tick,
                    );
                    let wall_time_us = start_clock.elapsed().as_micros().max(1) as u64;
                    let throughput_ticks_per_sec =
                        (total_ticks_simulated as f64) / (wall_time_us as f64 * 1.0e-6);
                    return SceneProofReport {
                        passed_all_invariants: false,
                        total_ticks_simulated,
                        waves_completed,
                        unique_coverage_cells: coverage.discovered_cells(),
                        frontier_corpus_size: corpus.len(),
                        wall_time_us,
                        throughput_ticks_per_sec,
                        violation: Some(ProverViolationWitness {
                            invariant_description: desc,
                            failing_tick: fail_tick,
                            violating_position: bad_pos,
                            input_trace: full_trace,
                            witness_mrkflight,
                        }),
                    };
                }

                if found_novel_cell && corpus.len() < config.max_corpus_snapshots.max(2) {
                    let mut prefix = corpus[spec.corpus_idx].input_prefix.clone();
                    prefix.extend(res.macro_inputs);
                    corpus.push(CorpusEntry {
                        world_snap: res.terminal_world_snap,
                        phys_snap: res.terminal_phys_snap,
                        tick: res.terminal_tick,
                        input_prefix: prefix,
                    });
                }
            }
        }

        let wall_time_us = start_clock.elapsed().as_micros().max(1) as u64;
        let throughput_ticks_per_sec =
            (total_ticks_simulated as f64) / (wall_time_us as f64 * 1.0e-6);
        SceneProofReport {
            passed_all_invariants: true,
            total_ticks_simulated,
            waves_completed,
            unique_coverage_cells: coverage.discovered_cells(),
            frontier_corpus_size: corpus.len(),
            wall_time_us,
            throughput_ticks_per_sec,
            violation: None,
        }
    }
}

#[cfg(feature = "physics")]
fn sample_focus_pos_vel(
    world: &World,
    physics: &PhysicsWorld,
    agent_entity: Option<Entity>,
    agent_body: Option<BodyHandle>,
) -> (Vec3, Vec3) {
    if let Some(bh) = agent_body {
        if let Some(b) = physics.body(bh) {
            return (b.position, b.velocity);
        }
    }
    if let Some(ent) = agent_entity {
        let pos = world.transforms.get(ent).map_or(Vec3::ZERO, |t| t.position);
        let vel = world.velocities.get(ent).map_or(Vec3::ZERO, |v| v.linear);
        return (pos, vel);
    }
    if let Some((_, b)) = physics.iter_bodies().find(|(_, b)| b.inv_mass > 0.0) {
        return (b.position, b.velocity);
    }
    (Vec3::ZERO, Vec3::ZERO)
}

#[cfg(feature = "physics")]
fn is_vec3_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[cfg(feature = "physics")]
fn check_invariants(
    world: &World,
    physics: &PhysicsWorld,
    invariants: &[SceneInvariant],
) -> Option<(String, Vec3)> {
    for inv in invariants {
        match inv {
            SceneInvariant::NoNaNOrInfiniteState => {
                for (_, tr) in world.transforms.iter() {
                    if !is_vec3_finite(tr.position) || !is_vec3_finite(tr.scale) {
                        return Some(("NoNaNOrInfiniteState (Transform)".to_owned(), tr.position));
                    }
                }
                for (_, b) in physics.iter_bodies() {
                    if !is_vec3_finite(b.position) || !is_vec3_finite(b.velocity) {
                        return Some(("NoNaNOrInfiniteState (RigidBody)".to_owned(), b.position));
                    }
                }
            }
            SceneInvariant::KeepWithinBounds { min, max } => {
                for (_, b) in physics.iter_bodies() {
                    if b.inv_mass > 0.0
                        && (b.position.x < min.x
                            || b.position.y < min.y
                            || b.position.z < min.z
                            || b.position.x > max.x
                            || b.position.y > max.y
                            || b.position.z > max.z)
                    {
                        return Some((format!("KeepWithinBounds({min:?}..{max:?})"), b.position));
                    }
                }
            }
            SceneInvariant::ForbiddenZoneUnreachable {
                label,
                center,
                radius,
            } => {
                let r_sq = radius * radius;
                for (_, b) in physics.iter_bodies() {
                    if b.inv_mass > 0.0 && (b.position - *center).length_sq() <= r_sq {
                        return Some((format!("ForbiddenZoneUnreachable({label})"), b.position));
                    }
                }
            }
        }
    }
    None
}

#[cfg(all(feature = "physics", feature = "replay"))]
fn build_witness_capsule<StepFn>(
    seed: u32,
    initial_world: &World,
    initial_physics: &PhysicsWorld,
    trace: &[DeterministicInputFrame],
    violation_desc: &str,
    step_tick: &StepFn,
) -> Vec<u8>
where
    StepFn: Fn(u64, &DeterministicInputFrame, &mut World, &mut PhysicsWorld),
{
    let mut rec = HolographicFlightRecorder::new(seed, trace.len().max(16) + 4, 30);
    let mut w = World::from_snapshot(initial_world.capture_snapshot());
    let mut p = initial_physics.fork_lightweight();
    for inp in trace {
        w.tick = inp.tick;
        step_tick(inp.tick, inp, &mut w, &mut p);
        rec.record_tick(&w, inp, p.state_hash(), 10);
    }
    if let Some(last) = trace.last() {
        rec.record_breadcrumb(last.tick, format!("INVARIANT_VIOLATED: {violation_desc}"));
    }
    rec.export_mrkflight_bytes()
}

#[cfg(all(feature = "physics", not(feature = "replay")))]
fn build_witness_capsule<StepFn>(
    _seed: u32,
    _initial_world: &World,
    _initial_physics: &PhysicsWorld,
    _trace: &[DeterministicInputFrame],
    _violation_desc: &str,
    _step_tick: &StepFn,
) -> Vec<u8>
where
    StepFn: Fn(u64, &DeterministicInputFrame, &mut World, &mut PhysicsWorld),
{
    Vec::new()
}

#[cfg(all(test, feature = "physics", feature = "replay"))]
mod tests {
    use super::*;
    use monorok_ecs::Transform;
    use monorok_physics::RigidBodyDesc;
    use monorok_replay::FlightScrubber;

    #[test]
    fn symbiotic_scene_prover_discovers_parkour_wall_gap_escape_and_emits_mrkflight_witness() {
        let mut world = World::new();
        let mut physics = PhysicsWorld::new();
        // Floor + 3 solid walls (`-X`, `+Z`, `-Z`), leaving a subtle parkour escape breach on `+X`!
        physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(30.0, 0.5, 30.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        for (pos, ext) in [
            (Vec3::new(-6.0, 2.0, 0.0), Vec3::new(0.5, 3.0, 6.0)),
            (Vec3::new(0.0, 2.0, 6.0), Vec3::new(6.0, 3.0, 0.5)),
            (Vec3::new(0.0, 2.0, -6.0), Vec3::new(6.0, 3.0, 0.5)),
            // Low curb on `+X` (`height = 0.7 m`) that ONLY a jump + `+X` sprint can clear!
            (Vec3::new(5.5, 0.35, 0.0), Vec3::new(0.4, 0.35, 6.0)),
        ] {
            physics.add_body(RigidBodyDesc {
                position: pos,
                velocity: Vec3::ZERO,
                half_extents: ext,
                inv_mass: 0.0,
                restitution: 0.0,
                friction: 0.4,
            });
        }

        let agent_ent = world.spawn();
        world
            .transforms
            .insert_tracked(agent_ent, Transform::from_xyz(0.0, 0.6, 0.0), 0);
        let agent_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.6, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.4),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.2,
        });

        let invariants = [
            SceneInvariant::NoNaNOrInfiniteState,
            SceneInvariant::KeepWithinBounds {
                min: Vec3::new(-7.0, -2.0, -7.0),
                max: Vec3::new(7.0, 12.0, 7.0),
            },
        ];
        let cfg = SceneProverConfig {
            waves: 14,
            branches_per_wave: 24,
            ticks_per_macro: 22,
            max_corpus_snapshots: 48,
            coverage_cell_size_m: 1.2,
            seed: 0x2026_F022,
        };

        let report = InvariantSwarmProver::prove_scene(
            &world,
            &physics,
            Some(agent_ent),
            Some(agent_body),
            &invariants,
            &cfg,
            |tick, inp, w, p| {
                let ax = inp.axis_f32(ActionId(1));
                let az = inp.axis_f32(ActionId(3));
                if let Some(b) = p.body_mut(agent_body) {
                    b.velocity.x = ax * 9.5;
                    b.velocity.z = az * 9.5;
                    if inp.just_pressed(ActionId(2)) && b.position.y < 1.05 {
                        b.velocity.y = 7.5;
                    }
                }
                let _ = p.step_deterministic(1.0 / 60.0);
                if let Some(pos) = p.body(agent_body).map(|b| b.position) {
                    if let Some(tr) = w.transforms.get_mut_tracked(agent_ent, tick + 1) {
                        tr.position = pos;
                    }
                }
            },
        );

        assert!(
            !report.passed_all_invariants,
            "prover should discover the jump-over-curb +X map escape! cells={}",
            report.unique_coverage_cells
        );
        assert!(report.unique_coverage_cells >= 5);
        assert!(report.throughput_ticks_per_sec > 5_000.0);

        let witness = report.violation.expect("violation witness present");
        assert!(witness.violating_position.x > 7.0);
        let scrubber =
            FlightScrubber::open(&witness.witness_mrkflight).expect("valid .mrkflight witness");
        assert!(scrubber.summary().tick_count > 0);
        assert!(scrubber
            .breadcrumbs()
            .iter()
            .any(|b| b.tag.contains("INVARIANT_VIOLATED")));
    }
}
