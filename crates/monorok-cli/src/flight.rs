//! Deterministic replay verification, `.mrkflight` capsule inspection & delta-debugging
//! (`DET-003`, `DET-006`, `DET-007`), scene invariant proving (`DET-010`), and adversarial
//! encounter compilation (`AI-007`, `TOOL-007`).

use std::fs;
use std::path::Path;

use monorok::prelude::*;
use monorok_input::ActionId;

use crate::studio::populate_studio_scene_and_world;
use crate::CliError;

/// Runs two independent deterministic simulation sessions and verifies bit-exact FNV-64 parity (`TOOL-002`, `DET-003`).
#[must_use]
pub fn verify_deterministic_replay(ticks: u64) -> (bool, u64) {
    struct ReplayProbeGame {
        e: Entity,
    }
    impl Game for ReplayProbeGame {
        fn setup(ctx: &mut EngineContext) -> Self {
            Self {
                e: ctx.spawn_lit_mesh(Vec3::new(0.0, 2.0, -4.0), 1),
            }
        }
        fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
            ctx.translate(self.e, Vec3::new(1.5 * dt, 0.0, -0.5 * dt));
        }
    }
    let a = Engine::default().run_headless::<ReplayProbeGame>(ticks);
    let b = Engine::default().run_headless::<ReplayProbeGame>(ticks);
    (a == b, a.world_state_hash)
}

/// Opens and validates a `.mrkflight` (`DET-006`) holographic time-travel capsule from disk and
/// formats a comprehensive diagnostic report (`monorok-cli inspect-flight`).
///
/// # Errors
/// Returns [`CliError`] if `path` cannot be read or the `.mrkflight` container is malformed.
pub fn inspect_flight_capsule(path: &Path) -> Result<String, CliError> {
    use std::fmt::Write as _;
    let bytes = fs::read(path).map_err(|e| CliError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let scrubber =
        monorok::replay::FlightScrubber::open(&bytes).map_err(|e| CliError::CookFailed {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
    let s = scrubber.summary();
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Monorok Holographic Flight Capsule (.mrkflight v1)");
    let _ = writeln!(
        out,
        "  File Size         : {} bytes (budget <= {} B)",
        bytes.len(),
        monorok::replay::MAX_MRKFLIGHT_BYTES
    );
    let _ = writeln!(
        out,
        "  FNV-64 Seal       : 0x{:016X} (seed 0x{:08X})",
        s.session_seal_hash, s.seed
    );
    let _ = writeln!(
        out,
        "  Tick Window       : {} ..= {} ({} ticks)",
        s.start_tick, s.end_tick, s.tick_count
    );
    let _ = writeln!(
        out,
        "  Anchor Keyframes  : {} (peak {} entities/anchor)",
        s.anchor_keyframe_count, s.peak_entities_in_anchor
    );
    let _ = writeln!(
        out,
        "  Frame CPU Timing  : avg {} us | max {} us",
        s.avg_frame_cpu_us, s.max_frame_cpu_us
    );
    let _ = writeln!(out, "  Input Transitions : {}", s.total_input_transitions);
    let _ = writeln!(out, "  Breadcrumbs ({})   :", s.breadcrumb_count);
    for bc in scrubber.breadcrumbs() {
        let _ = writeln!(out, "    [tick {:>6}] {}", bc.tick, bc.tag);
    }
    Ok(out)
}

/// Minimizes a `.mrkflight` (`DET-007`) capsule using parallel Zeller `ddmin` over [`JobPool`](monorok::core::JobPool)
/// against a [`KinematicFlightInvariant`](monorok::replay::KinematicFlightInvariant), optionally writing the
/// 1-minimal `.mrkflight` regression witness to `out_path` (`monorok-cli minimize-flight`).
///
/// # Errors
/// Returns [`CliError`] if `path` cannot be read, fails `.mrkflight` verification, does not
/// trigger `invariant`, or `out_path` cannot be written.
pub fn minimize_flight_capsule(
    path: &Path,
    out_path: Option<&Path>,
    invariant: monorok::replay::KinematicFlightInvariant,
) -> Result<String, CliError> {
    use std::fmt::Write as _;
    let bytes = fs::read(path).map_err(|e| CliError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let scrubber =
        monorok::replay::FlightScrubber::open(&bytes).map_err(|e| CliError::CookFailed {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
    let pool = monorok::core::JobPool::default();
    let report =
        monorok::replay::CounterfactualMinimizer::minimize_flight(&scrubber, &pool, |anc, inps| {
            monorok::replay::CounterfactualMinimizer::evaluate_kinematic_invariant(
                anc,
                inps,
                1.0 / 60.0,
                20.0,
                invariant,
            )
        })
        .ok_or_else(|| CliError::CookFailed {
            path: path.display().to_string(),
            detail: "specified invariant did not trigger on flight capsule".to_owned(),
        })?;

    if let Some(dst) = out_path {
        fs::write(dst, &report.minimized_mrkflight).map_err(|e| CliError::Io {
            path: dst.display().to_string(),
            detail: e.to_string(),
        })?;
    }

    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Monorok Counterfactual Delta-Debugger (DET-007)");
    let _ = writeln!(out, "  Timelines Tested  : {}", report.timelines_evaluated);
    let _ = writeln!(
        out,
        "  Tick Window       : {} -> {} ticks (anchor {} ..= fail {})",
        report.original_ticks,
        report.minimized_ticks,
        report.root_anchor_tick,
        report.first_failing_tick
    );
    let _ = writeln!(
        out,
        "  Causal Entities   : {} -> {} (1-minimal witness {:?})",
        report.original_entities,
        report.minimal_entities.len(),
        report.minimal_entities
    );
    let _ = writeln!(
        out,
        "  Input Transitions : {} -> {}",
        report.original_input_atoms, report.minimal_input_atoms
    );
    let _ = writeln!(
        out,
        "  Witness Capsule   : {} bytes",
        report.minimized_mrkflight.len()
    );
    Ok(out)
}

/// Runs [`InvariantSwarmProver`](monorok::InvariantSwarmProver) (`DET-010`) across all CPU cores on
/// an optional `.mrks` scene file, returning `(passed, formatted_report)` and optionally writing a
/// `.mrkflight` counterexample witness (`monorok-cli prove-scene`).
///
/// # Errors
/// Returns [`CliError`] if `scene_path` fails to parse or `witness_out` cannot be written.
#[allow(clippy::too_many_lines)]
pub fn prove_scene_file(
    scene_path: Option<&Path>,
    waves: u32,
    half_bounds_m: f32,
    witness_out: Option<&Path>,
) -> Result<(bool, String), CliError> {
    use std::fmt::Write as _;
    let (_scene, mut world) = populate_studio_scene_and_world(scene_path)?;
    let mut physics = monorok::physics::PhysicsWorld::new();
    physics.add_body(monorok::physics::RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(half_bounds_m * 2.0, 0.5, half_bounds_m * 2.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.6,
    });
    for (_, tr) in world.transforms.iter() {
        physics.add_body(monorok::physics::RigidBodyDesc {
            position: tr.position,
            velocity: Vec3::ZERO,
            half_extents: (tr.scale * 0.5).max(Vec3::splat(0.25)),
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.5,
        });
    }
    let probe_ent = world.spawn();
    world.transforms.insert_tracked(
        probe_ent,
        monorok::ecs::Transform::from_xyz(0.0, 1.0, 2.0),
        0,
    );
    let probe_body = physics.add_body(monorok::physics::RigidBodyDesc {
        position: Vec3::new(0.0, 1.0, 2.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.4),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.3,
    });

    let invariants = [
        monorok::SceneInvariant::NoNaNOrInfiniteState,
        monorok::SceneInvariant::KeepWithinBounds {
            min: Vec3::new(-half_bounds_m, -5.0, -half_bounds_m),
            max: Vec3::new(half_bounds_m, half_bounds_m, half_bounds_m),
        },
    ];
    let cfg = monorok::SceneProverConfig {
        waves: waves.max(1),
        branches_per_wave: 32,
        ticks_per_macro: 24,
        max_corpus_snapshots: 64,
        coverage_cell_size_m: 1.5,
        seed: 0x5CE4_2026,
    };

    let rep = monorok::InvariantSwarmProver::prove_scene(
        &world,
        &physics,
        Some(probe_ent),
        Some(probe_body),
        &invariants,
        &cfg,
        |tick, inp, w, p| {
            let ax = inp.axis_f32(ActionId(1));
            let az = inp.axis_f32(ActionId(3));
            if let Some(b) = p.body_mut(probe_body) {
                b.velocity.x = ax * 8.0;
                b.velocity.z = az * 8.0;
                if inp.just_pressed(ActionId(2)) && b.position.y < 1.1 {
                    b.velocity.y = 7.0;
                }
            }
            let _ = p.step_deterministic(1.0 / 60.0);
            if let Some(pos) = p.body(probe_body).map(|b| b.position) {
                if let Some(tr) = w.transforms.get_mut_tracked(probe_ent, tick + 1) {
                    tr.position = pos;
                }
            }
        },
    );

    if let (Some(dst), Some(v)) = (witness_out, &rep.violation) {
        fs::write(dst, &v.witness_mrkflight).map_err(|e| CliError::Io {
            path: dst.display().to_string(),
            detail: e.to_string(),
        })?;
    }

    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Monorok Symbiotic Scene Prover (DET-010)");
    let _ = writeln!(
        out,
        "  Verdict           : {}",
        if rep.passed_all_invariants {
            "PASSED"
        } else {
            "VIOLATION FOUND"
        }
    );
    let _ = writeln!(
        out,
        "  Ticks Simulated   : {} ({} waves)",
        rep.total_ticks_simulated, rep.waves_completed
    );
    let _ = writeln!(
        out,
        "  Swarm Throughput  : {:.0} ticks/sec ({} us wall)",
        rep.throughput_ticks_per_sec, rep.wall_time_us
    );
    let _ = writeln!(
        out,
        "  State Coverage    : {} unique cells (corpus {})",
        rep.unique_coverage_cells, rep.frontier_corpus_size
    );
    if let Some(v) = &rep.violation {
        let _ = writeln!(
            out,
            "  Violated Rule     : {} at tick {} (pos {:?}, witness {} B)",
            v.invariant_description,
            v.failing_tick,
            v.violating_position,
            v.witness_mrkflight.len()
        );
    }
    Ok((rep.passed_all_invariants, out))
}

/// Synthesizes a mathematically balanced stealth & flanking `.mrks` level via
/// [`AdversarialSceneCompiler`](monorok::AdversarialSceneCompiler) (`AI-007`, `TOOL-007`).
///
/// # Errors
/// Returns [`CliError`] if `out_mrks` cannot be written.
pub fn compile_encounter_to_file(out_mrks: Option<&Path>, seed: u32) -> Result<String, CliError> {
    use std::fmt::Write as _;
    let contract = monorok::EncounterDesignContract::default();
    let res = monorok::AdversarialSceneCompiler::compile_encounter(&contract, 20, 24, seed);
    if let Some(dst) = out_mrks {
        fs::write(dst, &res.mrks_source).map_err(|e| CliError::Io {
            path: dst.display().to_string(),
            detail: e.to_string(),
        })?;
    }
    let mut out = String::with_capacity(384);
    let _ = writeln!(out, "Monorok Adversarial Scene Compiler (AI-007)");
    let _ = writeln!(
        out,
        "  Contract Satisfied: {} ({} layouts across {} gens)",
        res.contract_satisfied, res.layouts_evaluated, res.generations_run
    );
    let _ = writeln!(
        out,
        "  Stealth Exposure  : {:.2} (rush sightlines: {}, flank path: {:.2} m)",
        res.stealth_route_exposure, res.direct_rush_sightlines, res.stealth_path_length_m
    );
    let _ = writeln!(out, "  Emitted Nodes     : {}", res.scene.nodes().len());
    Ok(out)
}
