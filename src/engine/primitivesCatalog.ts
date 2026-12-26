export type PrimitiveDomainId =
  | 'time_and_resilience'
  | 'matter_and_continuum'
  | 'optics_and_waves'
  | 'acoustics_and_seismology'
  | 'ai_and_perception'
  | 'netcode_and_persistence'
  | 'space_and_orbital';

export interface MonorokPrimitive {
  id: string;
  number: number;
  title: string;
  rustSymbol: string;
  crateName: string;
  specIds: string;
  releaseWave: 'v14.0' | 'v15.0' | 'v16.0' | 'v17.0' | 'v18.0' | 'v19.0' | 'v20.0' | 'v21.0';
  domain: PrimitiveDomainId;
  summary: string;
  whyItMatters: string;
  mechanism: string;
  exampleCode: string;
}

export const MONOROK_MAIN_REPO_URL =
  'https://github.com/SamKeightley/monorok';

export const PRIMITIVE_EXAMPLES_REPO_URL =
  'https://github.com/SamKeightley/monorok-examples';

export function getPrimitiveExampleMeta(item: MonorokPrimitive): {
  exampleTarget: string;
  sourcePath: string;
  githubFileUrl: string;
  repoUrl: string;
  runCommand: string;
} {
  if (item.number > 65) {
    const exampleTarget = 'monorok_ui_game_editor';
    const sourcePath = 'examples/3d/monorok_ui_game_editor.rs';
    return {
      exampleTarget,
      sourcePath,
      githubFileUrl: `${MONOROK_MAIN_REPO_URL}/blob/main/${sourcePath}`,
      repoUrl: MONOROK_MAIN_REPO_URL,
      runCommand: `cargo run --release -p monorok-examples --example ${exampleTarget}`,
    };
  }
  const num = String(item.number).padStart(2, '0');
  const exampleTarget = `prim_${num}_${item.id.replace(/-/g, '_')}`;
  const sourcePath = `primitives/examples/${exampleTarget}.rs`;
  return {
    exampleTarget,
    sourcePath,
    githubFileUrl: `${PRIMITIVE_EXAMPLES_REPO_URL}/blob/main/${sourcePath}`,
    repoUrl: PRIMITIVE_EXAMPLES_REPO_URL,
    runCommand: `cargo run --release -p monorok-primitive-examples --example ${exampleTarget}`,
  };
}

export const PRIMITIVE_DOMAINS: Record<PrimitiveDomainId, { label: string; short: string }> = {
  time_and_resilience: {
    label: 'Causal Time, Debugging & Self-Healing',
    short: 'Time & ACID',
  },
  matter_and_continuum: {
    label: 'Unified SI Matter, Collapse & Power Grids',
    short: 'SI Continuum',
  },
  optics_and_waves: {
    label: 'Wave Transport, Spectrum & Transient Lidar',
    short: 'Wave & Optics',
  },
  acoustics_and_seismology: {
    label: 'Procedural Aeroacoustics & Solid Seismology',
    short: 'Audio & Seismic',
  },
  ai_and_perception: {
    label: 'Embodied AI, Retinal & Chemosensory Perception',
    short: 'AI & Perception',
  },
  netcode_and_persistence: {
    label: 'Subgraph Rollback, Q16 Lockstep & Save Algebra',
    short: 'Net & Streaming',
  },
  space_and_orbital: {
    label: 'Spaceflight, Astrodynamics & Vacuum Physics',
    short: 'Space & Orbit',
  },
};

export const MONOROK_PRIMITIVES: MonorokPrimitive[] = [
  // === Causal Time, Debugging & Self-Healing (7) ===
  {
    id: 'multiverse-engine',
    number: 1,
    title: 'Causal Time-Branching Multiverse Engine',
    rustSymbol: 'monorok::MultiverseEngine',
    crateName: 'monorok',
    specIds: 'DET-005',
    releaseWave: 'v14.0',
    domain: 'time_and_resilience',
    summary:
      'Forks live (World, PhysicsWorld) state into parallel coexisting timelines, renders translucent alternate-branch ghosts, and collapses onto any timeline with zero asset reloads.',
    whyItMatters:
      'Enables split-timeline puzzle mechanics, speculative tactical foresight, and instant what-if simulation rollouts across worker threads.',
    mechanism:
      'Zero-static-copy WorldSnapshot + compact PhysicsSnapshot forks stepped concurrently on JobPool with 64-bit FNV-1a causal digests.',
    exampleCode: `let mut mv = MultiverseEngine::new();
let root = mv.fork_timeline(&world, &physics, 0xSEED, "prime");
let alt  = mv.fork_sub_branch(root, "breach-hypothesis").unwrap();
mv.step_all_branches_parallel(30, |_id, w, p, _rng| {
    sync_physics_world_step(p, w, 1.0 / 60.0);
});
let ghosts = mv.extract_ghost_overlay_instances(alt, ghost_mat, 1.0);`,
  },
  {
    id: 'holographic-flight-recorder',
    number: 2,
    title: 'Always-On < 512 KiB Holographic Flight Recorder',
    rustSymbol: 'monorok_replay::HolographicFlightRecorder',
    crateName: 'monorok-replay',
    specIds: 'DET-006',
    releaseWave: 'v14.0',
    domain: 'time_and_resilience',
    summary:
      'Continuously records the last 60 seconds of gameplay in a zero-allocation ring buffer and exports an LZ4-compressed .mrkflight capsule guaranteed under 512 KiB.',
    whyItMatters:
      'Replaces 500 MB opaque crash dumps with a tiny deterministic time-travel file that developers can scrub forward and backward in O(log K).',
    mechanism:
      'Millimetre-quantized anchor keyframes + sparse input deltas + FNV-64 state digests + GPU/Luau execution breadcrumbs.',
    exampleCode: `recorder.record_breadcrumb(tick, "RenderPass::HighEndRtgi");
recorder.record_tick(&world, &input_frame, luau_digest, cpu_us);
let bytes: Vec<u8> = recorder.export_mrkflight_bytes(); // <= 524,288 B
let scrubber = FlightScrubber::from_mrkflight_bytes(&bytes)?;`,
  },
  {
    id: 'temporal-hot-reload',
    number: 3,
    title: 'Live-Code Historical Time Re-Projection',
    rustSymbol: 'monorok::TemporalHotReloadSession',
    crateName: 'monorok',
    specIds: 'DET-008',
    releaseWave: 'v15.0',
    domain: 'time_and_resilience',
    summary:
      'Re-simulates the last N seconds of recorded player inputs under newly edited gameplay or script code in microseconds, displaying Old-vs-New 3D trajectory arcs.',
    whyItMatters:
      'Gives gameplay programmers Bret Victor-style immediate visual feedback when tuning jump gravity, dash curves, or weapon recoil without repeating jumps manually.',
    mechanism:
      'Anchored snapshot ring + immediate deterministic fast-forward replay comparing pre-reload and post-reload trajectories.',
    exampleCode: `let report = session.reproject_and_splice(
    &mut world,
    &mut physics,
    TemporalSpliceMode::CommitNewTimeline,
    |w, p, input, dt| step_player_logic(w, p, input, dt),
);`,
  },
  {
    id: 'inverse-timeline-solver',
    number: 4,
    title: 'Inverse Causal Physics & Fracture Choreography Solver',
    rustSymbol: 'monorok::InverseTimelineSolver',
    crateName: 'monorok',
    specIds: 'DET-009',
    releaseWave: 'v15.0',
    domain: 'time_and_resilience',
    summary:
      'Solves for the exact initial 6-DOF linear/angular impulse required to make discontinuous rigid-body bounces or 3D Voronoï fracture shards land on a desired target.',
    whyItMatters:
      'Lets designers author the dramatic outcome of a physical set-piece while keeping 100% genuine, unscripted rigid-body and fracture simulation.',
    mechanism:
      'Zero-gradient parallel Halton multi-basin sampling followed by Nelder-Mead simplex refinement across JobPool.',
    exampleCode: `let solution = solver.solve_initial_impulse(
    &world, &physics, projectile_body, 90, 1.0 / 60.0,
    |_w, p| (p.body(projectile_body).unwrap().position - target_pos).length_sq(),
);`,
  },
  {
    id: 'counterfactual-minimizer',
    number: 5,
    title: 'Counterfactual .mrkflight Delta-Debugger',
    rustSymbol: 'monorok_replay::CounterfactualMinimizer',
    crateName: 'monorok-replay',
    specIds: 'DET-007',
    releaseWave: 'v15.0',
    domain: 'time_and_resilience',
    summary:
      'Automatically strips innocent bystander entities and irrelevant player inputs from a bug replay until only the 1-minimal causal reproducer remains.',
    whyItMatters:
      'Turns a chaotic 60-second, 200-entity bug capture into a 2-entity, 3-input minimal witness via monorok-cli minimize-flight.',
    mechanism:
      'Parallel Andreas Zeller ddmin bisection across JobPool over anchor entities and input transition atoms.',
    exampleCode: `// CLI: monorok-cli minimize-flight crash.mrkflight minimal.mrkflight
let report = CounterfactualMinimizer::minimize_capsule(
    &mrkflight_bytes,
    KinematicFlightInvariant::MaxSpeedBelow(120.0),
    &pool,
)?;`,
  },
  {
    id: 'invariant-swarm-prover',
    number: 6,
    title: 'Coverage-Guided Symbiotic Scene Prover',
    rustSymbol: 'monorok::InvariantSwarmProver',
    crateName: 'monorok',
    specIds: 'DET-010',
    releaseWave: 'v15.0',
    domain: 'time_and_resilience',
    summary:
      'Explores thousands of reachable movement and physics trajectories across CPU cores using a 65,536-bit novelty bitmap to uncover out-of-bounds leaks or soft-locks.',
    whyItMatters:
      'Brings AFL-style coverage-guided fuzzing to 3D level design, automatically emitting a replayable .mrkflight witness whenever a level invariant can be broken.',
    mechanism:
      'Spatial/kinematic state-hash coverage bitmap guiding parallel mutation of quantized action sequences.',
    exampleCode: `// CLI: monorok-cli prove-scene level.mrks
let proof = prover.prove_scene(&world, &physics, player_body, &invariants, &pool);
assert!(proof.violation.is_none());`,
  },
  {
    id: 'transactional-tick-sandbox',
    number: 7,
    title: 'Self-Healing ACID Tick Micro-Transactions',
    rustSymbol: 'monorok::TransactionalTickSandbox',
    crateName: 'monorok',
    specIds: 'RES-003',
    releaseWave: 'v17.0',
    domain: 'time_and_resilience',
    summary:
      'Wraps every simulation tick in an ACID checkpoint that catches NaN/Inf poison, runaway solver blowups, or mod errors, rolls back T -> T-1, quarantines the faulty domain, and re-commits T on the same frame.',
    whyItMatters:
      'Prevents a single broken mod script or ragdoll divide-by-zero from corrupting the BVH or crashing a live player session—while sealing a < 128 KiB forensic capsule.',
    mechanism:
      'Per-domain finite/velocity invariant verification over (WorldSnapshot, PhysicsSnapshot) with bounded inline rollback & FaultDomainId quarantine.',
    exampleCode: `let report = sandbox.execute_acid_tick(
    &mut world, &mut physics, 1.0 / 60.0,
    &mut [(FaultDomainId(1), &mut core_step), (FaultDomainId(99), &mut mod_step)],
);`,
  },

  // === Unified SI Matter, Collapse & Power Grids (6) ===
  {
    id: 'physical-substance',
    number: 8,
    title: '"One-Truth" SI PhysicalSubstance Tensor',
    rustSymbol: 'monorok_core::PhysicalSubstance',
    crateName: 'monorok-core',
    specIds: 'PHY-010 · REN-H02 · AUD-009',
    releaseWave: 'v14.0',
    domain: 'matter_and_continuum',
    summary:
      'Defines real SI constants (density, Young’s modulus, fracture toughness K_Ic, complex IOR n + ik, loss tangent, specific heat) once to drive PBR optics, 6-DOF physics, fracture, modal audio, and blackbody sparks.',
    whyItMatters:
      'Eliminates disconnected per-department tuning tables: steel looks, rings, bounces, fractures, conducts electricity, and sparks like steel automatically.',
    mechanism:
      'Maxwell complex Fresnel F0, viscoelastic restitution exp(-pi * tan_delta / 2), Griffith critical stress, and Wien/Planck spark synthesis.',
    exampleCode: `let steel = PhysicalSubstance::STRUCTURAL_STEEL;
let mat   = RuntimeMaterialDesc::from_physical_substance(&steel);
let pcm   = synthesize_substance_impact_pcm(&steel, 45.0, 0.35, 48_000);`,
  },
  {
    id: 'entropy-sharc-grid',
    number: 9,
    title: 'Thermodynamic-Structural-Optical Continuum (EntropySHARC)',
    rustSymbol: 'monorok_sim::EntropySharcGrid',
    crateName: 'monorok-sim',
    specIds: 'PHY-011 · REN-H11',
    releaseWave: 'v15.0',
    domain: 'matter_and_continuum',
    summary:
      'Co-addresses a 65,536-cell temperature, stress, and moisture continuum with the SHARC GI cache—coupling thermal softening, cryo-embrittlement, quench thermal-shock shatter, and Draper-point (> 798 K) blackbody GI.',
    whyItMatters:
      'Superheating a glass window and spraying cold water shatters it from genuine Biot-number biaxial thermal stress, while red-hot steel illuminates rooms via SHARC GI.',
    mechanism:
      '6-neighbor Fourier diffusion + Stefan-Boltzmann T^4 cooling + Biot skin shock + homologous Young’s modulus softening.',
    exampleCode: `entropy.deposit_thermal_energy(beam_pos, 85_000.0, &PhysicalSubstance::TEMPERED_GLASS);
let quench = entropy.apply_fluid_quench(beam_pos, 280.0, 0.9, &PhysicalSubstance::TEMPERED_GLASS, 0, 1);`,
  },
  {
    id: 'structural-equilibrium-graph',
    number: 10,
    title: 'Progressive Structural Load-Path & Collapse Graph',
    rustSymbol: 'monorok_physics::StructuralEquilibriumGraph',
    crateName: 'monorok-physics',
    specIds: 'PHY-014',
    releaseWave: 'v17.0',
    domain: 'matter_and_continuum',
    summary:
      'Keeps intact buildings at zero-jitter static cost (inv_mass = 0) while solving gravity load paths and temperature-softened Euler column buckling to trigger progressive domino collapses.',
    whyItMatters:
      'Eliminates both floating roofs and frame-0 dynamic building jitter, emitting audible Kirchhoff stress groans when columns exceed 80% utilization.',
    mechanism:
      'BFS foundation connectivity + stiffness-weighted gravity load distribution + Eurocode-3 fire-imperfection Euler buckling P_crit(T).',
    exampleCode: `graph.set_member_entropy(left_pillar, GpuEntropySharcCell { temperature_k: 1_450.0, ..Default::default() });
let collapse = graph.solve_and_trigger_collapse(9.81, &mut physics);`,
  },
  {
    id: 'chrono-surface-history',
    number: 11,
    title: 'Metallurgical Biography & Iridescent Temper-Scar Tensor',
    rustSymbol: 'monorok_sim::ChronoSurfaceHistory',
    crateName: 'monorok-sim',
    specIds: 'REN-H16',
    releaseWave: 'v17.0',
    domain: 'matter_and_continuum',
    summary:
      'A 16-byte persistent biography per surface tracking peak Kelvin, Archard sliding wear, blunt impacts, and wet oxidation to evolve irreversible temper iridescence, mill scale, char, and burnished steps.',
    whyItMatters:
      'Weapon barrels heat-blue from golden straw (500 K) to violet (545 K) to deep temper blue (590 K), and high-traffic stone stairs naturally polish smoother over time.',
    mechanism:
      'Airy iron-oxide thin-film interference (OPD = 2 * n * d), Fe3O4 mill-scale transition (> 900 K), and Archard hardness-normalized wear.',
    exampleCode: `let mut bio = ChronoSurfaceHistory::new();
bio.record_thermal_exposure(590.0, 2.0, 0.0); // Gunmetal temper blue
let aged_mat = RuntimeMaterialDesc::from_aged_substance(&PhysicalSubstance::STRUCTURAL_STEEL, &bio);`,
  },
  {
    id: 'sparse-brick-csg',
    number: 12,
    title: 'Same-Frame Optical, Acoustic & NavMesh Sparse-Brick CSG',
    rustSymbol: 'monorok_render::SparseBrickCsgVolume',
    crateName: 'monorok-render',
    specIds: 'REN-H12',
    releaseWave: 'v15.0',
    domain: 'matter_and_continuum',
    summary:
      'Carves or fuses 8x8x8 sparse SDF bricks and extracts smooth Dual Surface-Nets meshes, TriMesh colliders, and breached acoustic/NavMesh portals on the exact same frame.',
    whyItMatters:
      'Blowing a hole through a wall immediately lets hardware RT light, spatial portal audio, radio waves, and AI navigation flow through the new opening.',
    mechanism:
      'Dirty-brick SDF evaluation (shaders/sparse_brick_csg.slang) + Dual Surface-Nets iso-surface extraction.',
    exampleCode: `csg.apply_sphere_subtract(breach_center, 1.25);
let update = csg.rebuild_dirty_mesh_and_apertures();`,
  },
  {
    id: 'kirchhoff-grid-solver',
    number: 13,
    title: 'Diegetic Kirchhoff Power-Grid & Electro-Thermal Solver',
    rustSymbol: 'monorok_sim::KirchhoffGridSolver',
    crateName: 'monorok-sim',
    specIds: 'PHY-015',
    releaseWave: 'v17.0',
    domain: 'matter_and_continuum',
    summary:
      'Solves nodal electrical networks (G * v = i) with material-derived conductivity, voltage-sag brownouts, supercapacitors, EntropySHARC Joule heating, arc sparks, and I^2*t breakers.',
    whyItMatters:
      'Dropping an oak plank across live busbars does nothing, while dropping a steel crowbar dims corridor lights, heats the crowbar, spawns arc plasma, and trips the sub-panel breaker.',
    mechanism:
      'Zero-allocation partial-pivoted Nodal Analysis + Backward-Euler capacitors + Drude conductivity from PhysicalSubstance.',
    exampleCode: `grid.bridge_nodes_with_substance(2, 0, 0.6, 4e-4, 0.14, short_pos, PhysicalSubstance::STRUCTURAL_STEEL);
let step = grid.step_grid(1.0 / 60.0, Some(&mut entropy), 0, tick_seed);`,
  },

  // === Wave Transport, Spectrum & Transient Lidar (4) ===
  {
    id: 'wave-field-probes',
    number: 14,
    title: 'Single-TLAS Unified Wave-Physics RT Probes',
    rustSymbol: 'monorok_scene::GpuWaveProbeQuery',
    crateName: 'monorok-scene',
    specIds: 'REN-H10 · AUD-011',
    releaseWave: 'v14.0',
    domain: 'optics_and_waves',
    summary:
      'Evaluates gameplay stealth illuminance (lux), 3-bounce Sabine/Eyring room acoustics (RT60), and active radar/lidar range returns in a single hardware RayQuery pass.',
    whyItMatters:
      'Stealth light meters, dynamic room reverb, and radar sensors all read the exact same GPU acceleration structure with < 4 KiB readback for 64 probes.',
    mechanism:
      'Unified VK_KHR_ray_query compute kernel (shaders/wave_field_probes.slang) with deterministic CPU fallback.',
    exampleCode: `let res = evaluate_wave_probe_cpu(&query, sun_dir, sun_lux, &occluders);
let room = DynamicRoomAcoustics::from_wave_probe_result(&res);`,
  },
  {
    id: 'diegetic-spectrum-field',
    number: 15,
    title: 'Maxwell Electromagnetic & Diegetic Spectrum Transport',
    rustSymbol: 'monorok_sim::DiegeticSpectrumField',
    crateName: 'monorok-sim',
    specIds: 'REN-H13 · AUD-013',
    releaseWave: 'v16.0',
    domain: 'optics_and_waves',
    summary:
      'Models RF/Wi-Fi/radar/IR attenuation across walls from PhysicalSubstance skin depth and moisture, driving diegetic walkie-talkie SNR static and Faraday-cage dead zones.',
    whyItMatters:
      'Walking behind a sealed steel bulkhead naturally degrades squad comms into static until a doorway opens or a CSG breach creates a diffraction aperture.',
    mechanism:
      'Maxwell conductor skin depth + dielectric loss tangent + Knife-Edge Fresnel-Kirchhoff aperture diffraction (shaders/spectrum_transport.slang).',
    exampleCode: `let link = spectrum.evaluate_link(tx_pos, rx_pos, 20.0, EmSpectrumBand::UhfTacticalRadio);
let clean_audio_mix = link.voice_clarity_factor;`,
  },
  {
    id: 'confocal-nlos-scanner',
    number: 16,
    title: 'Time-Gated Photon Transport & Around-the-Corner NLOS Lidar',
    rustSymbol: 'monorok_sim::ConfocalNlosScanner',
    crateName: 'monorok-sim',
    specIds: 'REN-H14',
    releaseWave: 'v16.0',
    domain: 'optics_and_waves',
    summary:
      'Simulates picosecond time-of-flight transient pulse gating, special-relativistic Doppler color shift, and 3-bounce relay-wall ellipsoidal backprojection to detect targets hidden around 90° corners.',
    whyItMatters:
      'Powers authentic sci-fi tactical lidar scanners and femto-photography slow-light pulses grounded in real transient optics.',
    mechanism:
      'Transient time-binned relay histograms + confocal ellipsoidal backprojection (shaders/tof_nlos_lidar.slang).',
    exampleCode: `let hist = scanner.capture_transient_histograms(&relay_points, laser_origin, &hidden_targets);
let peaks = scanner.reconstruct_hidden_volume(&hist, min_bound, max_bound, 16, &pool);`,
  },
  {
    id: 'causal-wave-bus',
    number: 17,
    title: 'Finite-Velocity Metric Wavefronts & Supersonic Mach Cones',
    rustSymbol: 'monorok_sim::CausalWaveBus',
    crateName: 'monorok-sim',
    specIds: 'AUD-012 · PHY-012',
    releaseWave: 'v15.0',
    domain: 'optics_and_waves',
    summary:
      'Propagates acoustic, blast, and seismic events at finite medium speeds (343 m/s air, 1,482 m/s water, 5,110 m/s steel) with closed-form Huygens supersonic Mach cones.',
    whyItMatters:
      'Distant explosions are seen before they are heard and felt, and supersonic rounds crack along an exact conical N-wave shockfront sin(mu) = 1 / M.',
    mechanism:
      'Expanding spherical shells + stationary-phase supersonic trajectory Mach-cone intersection.',
    exampleCode: `wave_bus.emit_supersonic_ballistic_segment(p0, p1, 880.0, WaveMedium::AirSeaLevel, 1.0);
let arrivals = wave_bus.advance_and_collect(dt, &receivers);`,
  },

  // === Procedural Aeroacoustics & Solid Seismology (2) ===
  {
    id: 'aeroacoustic-synth',
    number: 18,
    title: 'Aeroacoustic Vortex-Shedding & Cavity-Resonance Synthesizer',
    rustSymbol: 'monorok_audio::AeroAcousticSynth',
    crateName: 'monorok-audio',
    specIds: 'AUD-014',
    releaseWave: 'v16.0',
    domain: 'acoustics_and_seismology',
    summary:
      'Synthesizes real-time blade/projectile Strouhal vortex whistles and cracked-doorway Rossiter/Helmholtz wind howling directly from geometry and airspeed with zero audio files.',
    whyItMatters:
      'A thin katana slices with a high-pitched vortex whistle while a broad maul whooshes low, scaling naturally with swing velocity (Curle U^6 dipole law).',
    mechanism:
      'Reynolds-dependent Roshko-Strouhal shedding f = St(Re) * U / D + state-variable resonant bandpass synthesis.',
    exampleCode: `synth.synthesize_edge_swing_into(&katana_profile, swing_speed_mps, 48_000.0, &mut pcm_buf);`,
  },
  {
    id: 'lithic-wave-network',
    number: 19,
    title: 'Solid-Borne Seismic & Impedance-Matched Vibration Network',
    rustSymbol: 'monorok_audio::LithicWaveNetwork',
    crateName: 'monorok-audio',
    specIds: 'AUD-015 · AI-008',
    releaseWave: 'v17.0',
    domain: 'acoustics_and_seismology',
    summary:
      'Routes structural P-waves across floors, rails, and bulkheads using acoustic impedance reflection T = 4*Z1*Z2 / (Z1+Z2)^2 and 3-sensor TDOA footstep triangulation.',
    whyItMatters:
      'Lets wall stethoscopes and subterranean creatures track footsteps through sealed steel decks—while snow or rubber mats acoustically decouple the player.',
    mechanism:
      'Impedance-weighted Dijkstra wavefront routing + Gauss-Newton planar TDOA hyperbolic triangulation.',
    exampleCode: `let hit = hull_net.solve_propagation(source_node, pickup_node);
let xz  = LithicWaveNetwork::triangulate_planar_tdoa(sensors, arrival_times, 3_650.0, min_xz, max_xz);`,
  },

  // === Embodied AI, Retinal & Chemosensory Perception (6) ===
  {
    id: 'epistemic-belief-world',
    number: 20,
    title: 'Subjective Epistemic Belief Worlds',
    rustSymbol: 'monorok_ecs::EpistemicBeliefWorld',
    crateName: 'monorok-ecs',
    specIds: 'ENT-013 · AI-006',
    releaseWave: 'v16.0',
    domain: 'ai_and_perception',
    summary:
      'Gives each NPC a < 4 KiB subjective belief snapshot updated strictly along unobstructed sightlines, computing KL-divergence surprise when expected objects move or vanish.',
    whyItMatters:
      'NPCs never cheat by reading the global World: guards investigate stolen artifacts or open doors automatically and can even render their stale memory ghosts.',
    mechanism:
      'Sparse belief pose/presence map + Kullback-Leibler divergence surprise scoring + subjective World materialization.',
    exampleCode: `let surprises = guard_belief.observe_visible_entities(&world, &visible_set, current_tick);
let subjective_view = guard_belief.materialize_subjective_world(&world);`,
  },
  {
    id: 'perceptual-salience-cortex',
    number: 21,
    title: 'Retinal Contrast, Motion-Energy & Specular Scope-Glint Cortex',
    rustSymbol: 'monorok_ai::PerceptualSalienceCortex',
    crateName: 'monorok-ai',
    specIds: 'AI-009 · REN-H15',
    releaseWave: 'v17.0',
    domain: 'ai_and_perception',
    summary:
      'Replaces binary vision cones with Weber-Fechner target-vs-background BSDF contrast, foveal vs peripheral motion sensitivity, and Cook-Torrance GGX 300 m sniper scope glints.',
    whyItMatters:
      'True physical camouflage, darkness adaptation, peripheral sprint detection, and authentic solar lens flashes emerge from material optics without stealth tags.',
    mechanism:
      'CIE photopic Weber contrast + cortical magnification M(e) + magnocellular omega_deg_s + GGX Ricco point-source irradiance.',
    exampleCode: `let eval = cortex.evaluate_target(&observer_retina, &target_sample);
if eval.instant_saccade_trigger { /* > 50,000 nit scope glint or close sprint! */ }`,
  },
  {
    id: 'chemosensory-plume-field',
    number: 22,
    title: 'Buoyant Chemosensory Plume, Upwind Scent & O2 Stoichiometry',
    rustSymbol: 'monorok_sim::ChemosensoryPlumeField',
    crateName: 'monorok-sim',
    specIds: 'AI-010 · PHY-016',
    releaseWave: 'v17.0',
    domain: 'ai_and_perception',
    summary:
      '3-layer Q16.16 integer-lockstep field modeling heavy floor toxins, wind-advected olfactory scent trails, hot ceiling smoke, and sealed-vault O2 fire starvation.',
    whyItMatters:
      'Guard hounds only smell players from downwind, crouching avoids ceiling smoke while standing avoids heavy floor gas, and sealing a vault door starves fires of oxygen.',
    mechanism:
      'Pure 32-bit Q16.16 semi-Lagrangian advection + Neumann wall reflection + limiting-oxygen combustion (shaders/chemosensory_plume.slang).',
    exampleCode: `let hazard = plume.evaluate_breathing_hazard(gx, gz, player_head_y);
let upwind = plume.sample_scent_tracking_vector(hound_x, hound_z, 0.05);`,
  },
  {
    id: 'predictive-motor-cortex',
    number: 23,
    title: 'Predictive Neuromuscular Balance & Gait Motor Cortex',
    rustSymbol: 'monorok_physics::PredictiveMotorCortex',
    crateName: 'monorok-physics',
    specIds: 'ANIM-007 · PHY-013',
    releaseWave: 'v16.0',
    domain: 'ai_and_perception',
    summary:
      'Short-horizon parallel Model-Predictive Control (MPC) adapting stride length, stance width, arm-windmill recovery, heavy-load spine lean, and injured-leg limping from surface friction.',
    whyItMatters:
      'Characters shorten strides on slippery snow/ice, lean into heavy asymmetric cargo, and limp naturally when wounded—with zero pre-baked mocap clips.',
    mechanism:
      'Linear Inverted Pendulum (LIPM) + heel-strike Coulomb slip inequality + angular-momentum flywheel arm coupling.',
    exampleCode: `let cmd = cortex.solve_motor_command(&biped_state, desired_vel, &PhysicalSubstance::FRESH_SNOW, &pool);`,
  },
  {
    id: 'perceptual-lod-scheduler',
    number: 24,
    title: 'Perceptually Coupled Simulation LOD Scheduler',
    rustSymbol: 'monorok_ecs::PerceptualLodScheduler',
    crateName: 'monorok-ecs',
    specIds: 'ENT-012',
    releaseWave: 'v14.0',
    domain: 'ai_and_perception',
    summary:
      'Couples GPU screen coverage, AcousticPortalGraph audibility, and causal radius to schedule entity tick rates across phase-staggered 60 / 30 / 15 / 5 / 1 Hz tiers.',
    whyItMatters:
      'Saves massive CPU budget on occluded distant crowds while guaranteeing an unseen enemy footsteps-away behind a doorway still updates at full 60 Hz.',
    mechanism:
      'Deterministic FNV-staggered tick phase buckets preserving replay bit-exactness.',
    exampleCode: `let tier = lod_scheduler.classify_entity(screen_px, portal_audibility_db, dist_m);
if tier.should_step_on_tick(entity, current_tick) { /* step AI/anim */ }`,
  },
  {
    id: 'adversarial-scene-compiler',
    number: 25,
    title: 'Adversarial Co-Evolutionary Stealth & Encounter Architect',
    rustSymbol: 'monorok::AdversarialSceneCompiler',
    crateName: 'monorok',
    specIds: 'AI-007 · TOOL-007',
    releaseWave: 'v16.0',
    domain: 'ai_and_perception',
    summary:
      'Evolves cover geometry and guard patrol routes in parallel against simulated stealth vs center-rush agents to synthesize verified .mrks encounter layouts.',
    whyItMatters:
      'Guarantees every generated courtyard or room has at least one viable unspotted flanking route while punishing reckless straight-line sprints.',
    mechanism:
      'Parallel evolutionary mutation over NavMesh A* pathing + sightline exposure integration (monorok-cli compile-encounter).',
    exampleCode: `// CLI: monorok-cli compile-encounter out_arena.mrks
let compiled = compiler.compile_encounter(&contract, &pool);`,
  },

  // === Subgraph Rollback, Q16 Lockstep & Save Algebra (4) ===
  {
    id: 'causal-island-rollback',
    number: 26,
    title: '"Butterfly-Clipped" Causal Subgraph Rollback Netcode',
    rustSymbol: 'monorok_net::CausalIslandRollbackSession',
    crateName: 'monorok-net',
    specIds: 'NET-005',
    releaseWave: 'v15.0',
    domain: 'netcode_and_persistence',
    summary:
      'Re-simulates only the causal contact-island subgraph reachable from a mispredicted remote player (< 5% of an open world) and splices manifolds back bit-identically.',
    whyItMatters:
      'Brings fighting-game-grade 8-frame rollback responsiveness to physics-heavy 200..1,000-body co-op and multiplayer worlds.',
    mechanism:
      'PhysicsWorld::fork_causal_subgraph + deterministic manifold warm-cache splicing.',
    exampleCode: `let (mut sub_phys, active) = physics.fork_causal_subgraph(&snap, &[remote_player_body], 8.0);
sub_phys.step_deterministic(1.0 / 60.0);
physics.splice_causal_subgraph(&sub_phys, &active);`,
  },
  {
    id: 'isomorphic-compute-field',
    number: 27,
    title: 'Cross-Vendor Bit-Exact Q16.16 Dual GPU/CPU Lockstep Field',
    rustSymbol: 'monorok_sim::IsomorphicComputeField',
    crateName: 'monorok-sim',
    specIds: 'DET-011 · NET-006',
    releaseWave: 'v16.0',
    domain: 'netcode_and_persistence',
    summary:
      'Eliminates every IEEE-754 float instruction from cellular smoke, fire, and hazard simulation so NVIDIA, AMD, Intel, Apple GPUs, and headless Rust servers produce identical FNV-64 hashes.',
    whyItMatters:
      'Allows GPU-accelerated cellular hazards to participate directly in authoritative lockstep RTS and rollback multiplayer.',
    mechanism:
      '32-bit two’s-complement lo/hi split q16_mul_exact32 matching shaders/isomorphic_q16_field.slang bit-for-bit.',
    exampleCode: `field.step_parallel(&pool);
assert_eq!(field.state_hash(), server_expected_hash);`,
  },
  {
    id: 'precognitive-streamer',
    number: 28,
    title: 'Pre-Cognitive Speculative Intent Asset & VSM Streamer',
    rustSymbol: 'monorok_scene::SpeculativeSectorStreamer',
    crateName: 'monorok-scene',
    specIds: 'AST-010 · REN-M11',
    releaseWave: 'v17.0',
    domain: 'netcode_and_persistence',
    summary:
      'Rolls out 6 parallel player-steering branches (Continue, SnapLeft90, SnapRight90, Breach45, AboutFace) against wall AABBs to prefetch T-junction world sectors and VSM shadow pages 1.6 s before a turn.',
    whyItMatters:
      'Eliminates texture mip pop-in and shadow-page stutter when sprinting down a corridor and snapping 90° through a doorway.',
    mechanism:
      'Obstacle-sliding parallel kinematic intent rollouts redistributing dead-end probability mass onto open lateral corridors.',
    exampleCode: `let plan = precog.predict_prefetch_plan(eye_pos, forward, speed_mps, 256.0, &pool);
let events = SpeculativeSectorStreamer::prefetch_into_world_streamer(&plan, &mut streamer, 0.15);`,
  },
  {
    id: 'homomorphic-save-journal',
    number: 29,
    title: 'Topology-Invariant Semantic Causal Save Algebra',
    rustSymbol: 'monorok_scene::LandmarkSaveJournal',
    crateName: 'monorok-scene',
    specIds: 'SER-004',
    releaseWave: 'v16.0',
    domain: 'netcode_and_persistence',
    summary:
      'Stores < 8 KiB FNV-64-sealed semantic deltas anchored in the local coordinate frames of 128-bit StableId landmarks, surviving level patches that move, rotate, or resize rooms.',
    whyItMatters:
      'Shipping map hotfixes—moving an entire wing 50 m East, rotating it 90°, or thickening tables—never traps saved players inside walls or invalidates old saves.',
    mechanism:
      'Landmark local-frame SE(3) re-projection + automatic upward AABB surface depenetration.',
    exampleCode: `let bytes = journal.encode_mrksave();
let restored = LandmarkSaveJournal::decode_mrksave(&bytes)?
    .apply_to_patched_scene(&patched_scene, &surface_aabbs);`,
  },

  // === Horizon 5 (v18.0): Phase Change, SIM(3) Portals, Relativity, Forensics, Erosion & Balance Proofs (12) ===
  {
    id: 'phase-change-continuum',
    number: 30,
    title: 'Coupled Stefan Solid–Liquid–Gas Phase-Transition Continuum',
    rustSymbol: 'monorok_sim::PhaseChangeContinuum',
    crateName: 'monorok-sim',
    specIds: 'PHY-017',
    releaseWave: 'v18.0',
    domain: 'matter_and_continuum',
    summary:
      'Solves enthalpy-porosity phase transitions (H = c_p T + f_L L_f + f_V L_v) so water freezes into load-bearing clearcoat ice, molten slag slumps and recrystallizes into solid collision cells, and boiled steam builds IdealGas chamber overpressure.',
    whyItMatters:
      'Replaces scripted ice/lava swaps with continuous thermodynamic alchemy where players freeze bridges, melt locks, and pop sealed hatches via steam pressure.',
    mechanism:
      'Sparse world-cell Stefan enthalpy inversion + viscous neighbor slumping + IdealGas (dP = nRT/V) overpressure + optical/acoustic Dual-Signifiers.',
    exampleCode: `field.inject_heat_joules([0, 1, 0], 520_000.0);
let solid_cells = field.step_flow_and_recrystallize(250.0, 45.0, dt);
let steam_pa = field.evaluate_sealed_vapor_overpressure_pa(4.0);`,
  },
  {
    id: 'galvanic-corrosion-cell',
    number: 31,
    title: 'Galvanic Electro-Chemical Corrosion & Sacrificial Anode Cell',
    rustSymbol: 'monorok_sim::GalvanicCorrosionCell',
    crateName: 'monorok-sim',
    specIds: 'PHY-018',
    releaseWave: 'v18.0',
    domain: 'matter_and_continuum',
    summary:
      'Couples standard electrode potentials (E°), seawater/rain conductivity, Faraday mass loss, sacrificial zinc cathodic protection, patina growth, and > 1.23 V submerged wire H2 electrolysis.',
    whyItMatters:
      'Makes marine maintenance, rust sabotage, sacrificial zinc anodes, and electrolyzed hydrogen gas pockets emerge naturally from electrochemistry.',
    mechanism:
      'Butler-Volmer / Faraday mass loss (dm = I dt M / zF) degrading structural yield strength (sigma_y) unless protected by a lower-potential sacrificial anode.',
    exampleCode: `let mut joint = GalvanicCorrosionCell::new_bimetallic_joint(
    ElectrodeMetal::CARBON_STEEL, ElectrodeMetal::COPPER, 0.012, 0.08,
);
joint.attach_sacrificial_anode(ElectrodeMetal::ZINC_ANODE, 0.05);
let rep = joint.step_electrochemistry(4.8, 24.0, 1800.0, dt);`,
  },
  {
    id: 'triboelectric-charge-field',
    number: 32,
    title: 'Triboelectric Static-Charge & Paschen Spark Breakdown Field',
    rustSymbol: 'monorok_sim::TriboelectricChargeField',
    crateName: 'monorok-sim',
    specIds: 'PHY-019',
    releaseWave: 'v18.0',
    domain: 'matter_and_continuum',
    summary:
      'Accumulates frictional static charge from windblown volcanic ash or storm sails, emits pre-breakdown corona glow & crackle Dual-Signifiers, and fires 3D lightning arcs governed by Paschen’s Law V_b(p, d).',
    whyItMatters:
      'Unlocks diegetic storm-harvesting airships, high-altitude electrostatic hazards, and copper grounding puzzles without scripted lightning triggers.',
    mechanism:
      'Work-function affinity charge flux + Townsend/Paschen pressure-gap breakdown threshold + capacitive energy discharge.',
    exampleCode: `field.apply_frictional_flux(sail_id, TriboAffinity::VOLCANIC_ASH, 120.0, 30.0, dt);
let (corona_warnings, paschen_arcs) = field.step_breakdown(dt);`,
  },
  {
    id: 'metric-portal-manifold',
    number: 33,
    title: 'Non-Euclidean SIM(3) Conformal Scale-Portal Manifold',
    rustSymbol: 'monorok_scene::MetricPortalManifold',
    crateName: 'monorok-scene',
    specIds: 'PHY-020 · REN-H17',
    releaseWave: 'v18.0',
    domain: 'optics_and_waves',
    summary:
      'Encodes portal pairs as conformal similarity Jacobians (x’ = s R x + t) unifying multi-hop ray continuation, rigid-body crossings with m’ = s³ m mass scaling, and modal audio pitch shifting.',
    whyItMatters:
      'Eliminates raster stencil hacks—allowing rays, waves, AI sightlines, and scale-changing rigid bodies to cross non-Euclidean doorways seamlessly.',
    mechanism:
      'Oriented aperture intersection + SIM(3) kinematic/dimensional mapping (radius * s, mass * s³, modal_pitch / s).',
    exampleCode: `let link = manifold.add_portal_link(ap_a, ap_b, 2.0);
let out = manifold.map_traversal(link, true, incoming_body_state).unwrap();
let ray = manifold.trace_ray_continuation(eye, dir, 50.0, 4);`,
  },
  {
    id: 'causal-lightcone-relativity',
    number: 34,
    title: 'Configurable Finite-c Retarded Lightcone & Doppler Relativity',
    rustSymbol: 'monorok_sim::CausalLightconeRelativity',
    crateName: 'monorok-sim',
    specIds: 'DET-012 · REN-H18',
    releaseWave: 'v18.0',
    domain: 'time_and_resilience',
    summary:
      'Intersects observer past lightcones against recorded entity worldlines at a configurable speed of causality c_eff, computing retarded positions, Lorentz clock dilation, headlight aberration, and Doppler RGB shifts.',
    whyItMatters:
      'Powers both slow-light relativistic puzzle arenas (c_eff = 20 m/s) and light-second orbital tactics where sensors see targets where they were.',
    mechanism:
      '24-step monotone bisection on ||x(t_ret) - x_obs|| = c_eff (t_obs - t_ret) + Lorentz factor gamma + relativistic Doppler D.',
    exampleCode: `let rel = CausalLightconeRelativity::new(20.0);
rel.push_worldline_sample(&mut history, t, pos, vel);
let obs = rel.evaluate_past_lightcone(&history, t_now, eye_pos, eye_vel);`,
  },
  {
    id: 'forensic-causal-graph',
    number: 35,
    title: 'Unscripted Physical Crime-Scene & Trace-Evidence Graph',
    rustSymbol: 'monorok_ai::ForensicCausalGraph',
    crateName: 'monorok-ai',
    specIds: 'AI-011',
    releaseWave: 'v18.0',
    domain: 'ai_and_perception',
    summary:
      'Inverts Newton cooling curves, volatile substance contact scuffs, cryo-brittle fractures, and plasma temper-oxide cuts to reconstruct exact chronological crime timelines for AI investigators and player visors.',
    whyItMatters:
      'Lets detective mysteries and stealth sandboxes emerge from real physical laws rather than pre-authored glowing clue markers.',
    mechanism:
      'Analytical cooling/half-life age inversion (dt = -ln((T - T_env)/dT_0) / k) + actor-hash causal predecessor linking.',
    exampleCode: `graph.record_trace(pos, actor_sig, ForensicTraceKind::ThermalResidual {
    measured_kelvin: 336.9, initial_delta_kelvin: 80.0, cooling_rate_s_inv: 0.02,
});
let timeline = graph.reconstruct_timeline(now_s, 293.0);`,
  },
  {
    id: 'memetic-gossip-network',
    number: 36,
    title: 'Non-Telepathic Epistemic Rumor, Radio & Deception Network',
    rustSymbol: 'monorok_ai::MemeticGossipNetwork',
    crateName: 'monorok-ai',
    specIds: 'AI-012',
    releaseWave: 'v18.0',
    domain: 'ai_and_perception',
    summary:
      'Propagates NPC beliefs strictly across unsealed voice earshot and >= 3 dB SNR UHF radios, inflating positional uncertainty with each hearsay hop and allowing players to inject spoofed radio decoys.',
    whyItMatters:
      'Replaces telepathic global alert flags with physically jam-able, door-sealable, and spoof-able squad intelligence.',
    mechanism:
      'Per-agent epistemic tables + Faraday/door link gating + quadrature uncertainty inflation + spoofed claim injection.',
    exampleCode: `net.observe_firsthand(scout_id, player_id, spotted_pos, now_s);
net.step_gossip_round();
net.inject_spoofed_radio_decoy(player_id, decoy_helipad, now_s + 5.0, &uhf_links);`,
  },
  {
    id: 'geomorphic-erosion-field',
    number: 37,
    title: 'Live Hydraulic Stream-Power Erosion & Talus Repose Field',
    rustSymbol: 'monorok_scene::GeomorphicErosionField',
    crateName: 'monorok-scene',
    specIds: 'PHY-021 · REN-M12',
    releaseWave: 'v18.0',
    domain: 'matter_and_continuum',
    summary:
      'Evolves heightfields dynamically under live storm rainfall—scouring gullies into soft silt while sparing hard basalt spires, depositing alluvial fans in basins, and slumping steep scree to its angle of repose.',
    whyItMatters:
      'Turns terrain into a living hydraulic machine for terraforming builders, flood-control puzzles, and blast-induced landslides.',
    mechanism:
      'Steepest-descent stream-power transport capacity weighted by lithology hardness + angle-of-repose talus relaxation.',
    exampleCode: `erosion.set_hardness_disc(10, 8, 2, 0.97); // Resistant basalt cap
let rep = erosion.step_storm_erosion(0.18, dt);`,
  },
  {
    id: 'phototropic-biome-field',
    number: 38,
    title: 'SHARC-Lit Flora Growth, Shade Dieback & Rothermel Wildfire',
    rustSymbol: 'monorok_scene::PhototropicBiomeField',
    crateName: 'monorok-scene',
    specIds: 'REN-H19 · AI-013',
    releaseWave: 'v18.0',
    domain: 'matter_and_continuum',
    summary:
      'Couples solar PAR irradiance, architectural roof shadow, soil moisture, oxygen fraction, and wind-aligned Rothermel wildfire spread with post-fire mineral-ash pioneer regrowth.',
    whyItMatters:
      'Makes ecosystems react authentically to player-built roofs, irrigation canals, windward sparks, and vault oxygen starvation.',
    mechanism:
      'PAR photosynthesis vs shade moss succession + wind-vector neighbor ignition + ash fertility recycling.',
    exampleCode: `biome.set_roof_shade_rect(0, 0, 2, 9, 0.05);
biome.ignite_patch(4, 5);
let rep = biome.step_ecology(rainfall, wind_xz, oxygen_frac, dt);`,
  },
  {
    id: 'photoelastic-stress-optics',
    number: 39,
    title: 'Brewster Photoelastic Stress Fringes & Voight Creak Forewarning',
    rustSymbol: 'monorok_sim::PhotoelasticStressOptics',
    crateName: 'monorok-sim',
    specIds: 'REN-H20 · AUD-016',
    releaseWave: 'v18.0',
    domain: 'optics_and_waves',
    summary:
      'Maps principal structural stress into Michel-Lévy RGB rainbow birefringence fringes on glass/ice/viewports paired with Kaiser-memory Voight-law accelerating micro-fracture creaks prior to rupture.',
    whyItMatters:
      'Exemplifies Monorok’s Dual-Signifier Law—players see rainbow stress halos and hear accelerating groans seconds before a bridge or submarine viewport snaps, with zero HUD health bars.',
    mechanism:
      'Spectral sin²(pi C dSigma d / lambda) retardation + Kaiser historical peak memory + hyperbolic Voight creak rate.',
    exampleCode: `let mut glass = PhotoelasticStressOptics::new(StressOpticProfile::TEMPERED_GLASS_SPAN);
let eval = glass.evaluate_stress(114.0); // Rainbow RGB + rapid Voight creaks!`,
  },
  {
    id: 'chrono-acoustic-echo-tomography',
    number: 40,
    title: 'Time-of-Flight Acoustic-Impedance Biosonar Tomography',
    rustSymbol: 'monorok_audio::ChronoAcousticEchoTomography',
    crateName: 'monorok-audio',
    specIds: 'AUD-017 · AI-014',
    releaseWave: 'v18.0',
    domain: 'acoustics_and_seismology',
    summary:
      'Evaluates spherical wavefront echolocation returns classified by PhysicalSubstance specific acoustic impedance Z = rho * c_L, distinguishing snow, timber, water, basalt, and steel in 0-lux darkness.',
    whyItMatters:
      'Powers playable pitch-black biosonar exploration and non-cheating blind subterranean predators that can be fooled by acoustic absorbers.',
    mechanism:
      'Rayl impedance reflection ((Z2 - Z_air)/(Z2 + Z_air)) + porosity attenuation + round-trip 2d/c time-of-flight sorting.',
    exampleCode: `let echoes = ChronoAcousticEchoTomography::default()
    .pulse_scan(player_pos, 1.0, &room_reflectors);`,
  },
  {
    id: 'symplectic-contract-synthesizer',
    number: 41,
    title: 'Multi-Archetype Game-Balance & Sequence-Break Exploit Prover',
    rustSymbol: 'monorok::SymplecticContractSynthesizer',
    crateName: 'monorok',
    specIds: 'DET-013 · TOOL-008',
    releaseWave: 'v18.0',
    domain: 'time_and_resilience',
    summary:
      'Unleashes parallel JobPool rollouts of MethodicalRaider, SpeedrunnerSequenceBreaker, and StealthCrouchGhost archetypes to certify fair solvability while catching unintended ledge-skips with 3D trajectory witnesses.',
    whyItMatters:
      'Gives level designers and UGC vault builders instant automated QA—highlighting exact speedrun skips in seconds before shipping.',
    mechanism:
      'Deterministic parallel multi-persona kinematic rollouts against PlayableVaultContract time & hazard bounds.',
    exampleCode: `let report = SymplecticContractSynthesizer::default()
    .verify_vault_contract(&vault_contract, &job_pool);
assert!(report.fair_solvable && !report.sequence_break_detected);`,
  },

  // === Horizon 6 (v19.0): Electrodynamics, Cavitation, Granular Jamming, Retinal & Recursive AI (12) ===
  {
    id: 'lorentz-eddy-brake-field',
    number: 42,
    title: 'Faraday–Lenz Magnetic Eddy Braking & Railgun Lorentz Field',
    rustSymbol: 'monorok_sim::LorentzEddyBrakeField',
    crateName: 'monorok-sim',
    specIds: 'PHY-022',
    releaseWave: 'v19.0',
    domain: 'matter_and_continuum',
    summary:
      'Applies contactless Lenz-law eddy braking and inductive Joule heating to moving conductors (Copper/Aluminum) inside 3D magnetic dipoles while yanking ferromagnetic steel toward poles.',
    whyItMatters:
      'Enables frictionless magnetic drop-chutes, overheating copper shields, reactor weapon-rip hazards, and 0.5 L’ I² railgun launches.',
    mechanism:
      'Inverse-cube 3D dipole B(x) + perpendicular flux-cutting damping (-k sigma B² v_perp V) + Kelvin ferromagnetic gradient pull.',
    exampleCode: `let rep = magnet.evaluate_body_motion(pos, vel, 0.004, &MagneticConductorProps::COPPER_PLATE);`,
  },
  {
    id: 'piezo-mechano-electric-coupler',
    number: 43,
    title: 'Direct & Converse Piezoelectric Mechano-Electric Coupler',
    rustSymbol: 'monorok_sim::PiezoMechanoElectricCoupler',
    crateName: 'monorok-sim',
    specIds: 'PHY-023',
    releaseWave: 'v19.0',
    domain: 'matter_and_continuum',
    summary:
      'Harvests kilovolt pulses directly from compressive mechanical stress on quartz slabs and shatters brittle crystals via Lorentzian Q-amplified ultrasonic AC resonance.',
    whyItMatters:
      'Lets ancient wire-free temples generate power proportional to boulder weight and unlocks sympathetic acoustic shattering.',
    mechanism:
      'Constitutive V = g_33 * sigma * d direct harvesting + Lorentzian eigenfrequency strain accumulation.',
    exampleCode: `let pulse = piezo.harvest_compression(boulder_weight_n);
let res = piezo.step_converse_drive(380.0, 28_400.0, dt);`,
  },
  {
    id: 'bernoulli-cavitation-wake',
    number: 44,
    title: 'Bernoulli Cavitation, Silent-Sub RPM & Supercavitation',
    rustSymbol: 'monorok_sim::BernoulliCavitationWake',
    crateName: 'monorok-sim',
    specIds: 'PHY-024 · AUD-018',
    releaseWave: 'v19.0',
    domain: 'acoustics_and_seismology',
    summary:
      'Evaluates hydrostatic cavitation number sigma_c to govern depth-dependent submarine silent-running RPM limits, Rayleigh–Plesset bubble collapse dB spikes, and 90%-drag-reduced supercavitation.',
    whyItMatters:
      'Makes diving deeper physically raise maximum silent speed and lets hyper-velocity underwater darts ride vapor envelopes.',
    mechanism:
      'sigma_c = (p_0 + rho g z - p_v) / (0.5 rho v²) + Rayleigh-Plesset collapse timing.',
    exampleCode: `let max_rpm = cav.max_silent_rpm(depth_m, prop_radius_m);
let wake = cav.evaluate_speed(depth_m, tip_speed_mps);`,
  },
  {
    id: 'mirage-refractive-gradient',
    number: 45,
    title: 'Eikonal Thermal Mirage & Invisible-Gas Refractive Ray Tracer',
    rustSymbol: 'monorok_sim::MirageRefractiveGradient',
    crateName: 'monorok-sim',
    specIds: 'REN-H21',
    releaseWave: 'v19.0',
    domain: 'optics_and_waves',
    summary:
      'Integrates curved Eikonal optical rays across Gladstone–Dale thermal boundary layers and dense invisible gas pockets, creating inferior ground mirages and laser-tripwire deflections.',
    whyItMatters:
      'Prone desert/foundry scouts hide inside real grazing-angle heat mirages while invisible gas leaks betray themselves by bending laser beams.',
    mechanism:
      'Multi-step d/ds(n r_hat) = grad(n) ray marching over n(T, rho_gas).',
    exampleCode: `let ray = mirage.trace_eikonal_ray(eye, gaze_dir, 80.0, 64);`,
  },
  {
    id: 'granular-jamming-vault',
    number: 46,
    title: 'Janssen Silo Arching & Shear-Thickening Quicksand Dilatancy',
    rustSymbol: 'monorok_sim::GranularJammingVault',
    crateName: 'monorok-sim',
    specIds: 'PHY-025',
    releaseWave: 'v19.0',
    domain: 'matter_and_continuum',
    summary:
      'Models Janssen exponential silo pressure saturation, seismic hammer unjamming of rubble arches, and Bagnold shear-thickening quicksand that supports sprinting boots while swallowing stationary ones.',
    whyItMatters:
      'Turns sand, rubble arches, and wet silt marshes into tactile non-Newtonian puzzles.',
    mechanism:
      'Janssen wall-friction differential saturation + Beverloo orifice discharge + quadratic strain-rate dilatancy.',
    exampleCode: `let step = silt.evaluate_quicksand_step(foot_impact_mps, 0.25, boot_pa);
let discharge_kg_s = silt.apply_seismic_shock_and_discharge(hammer_g, 0.6, 9.81);`,
  },
  {
    id: 'phononic-bandgap-metamaterial',
    number: 47,
    title: 'Geometry-Only Phononic Bandgap Acoustic Cloaking Lattice',
    rustSymbol: 'monorok_audio::PhononicBandgapMetamaterial',
    crateName: 'monorok-audio',
    specIds: 'AUD-019',
    releaseWave: 'v19.0',
    domain: 'acoustics_and_seismology',
    summary:
      'Computes Bragg destructive-interference stop-bands (f = c / 2a) across periodic stone/metal colonnades, creating passive frequency-selective silence zones with zero electronics.',
    whyItMatters:
      'Architectural column spacing becomes a playable stealth and seismic-shielding mechanic.',
    mechanism:
      'Periodic cylinder filling-fraction bandgap width + evanescent per-row dB attenuation.',
    exampleCode: `let trans = lattice.evaluate_frequency(343.0); // > 24 dB Bragg cloak!`,
  },
  {
    id: 'scotopic-photopigment-retina',
    number: 48,
    title: 'Biochemical Rhodopsin Night-Vision & 655 nm Red-Light Retina',
    rustSymbol: 'monorok_ai::ScotopicPhotopigmentRetina',
    crateName: 'monorok-ai',
    specIds: 'AI-015 · REN-H22',
    releaseWave: 'v19.0',
    domain: 'ai_and_perception',
    summary:
      'Tracks cone and rod rhodopsin bleaching kinetics: campfire guards suffer 45+ s night-blindness when lights go out, while scouts using 655 nm deep-red lanterns preserve 98% scotopic acuity.',
    whyItMatters:
      'Makes light color temperature, torch-sniping, and flare flashblindness biologically real for both players and NPCs.',
    mechanism:
      'CIE V’(lambda)-weighted rhodopsin bleaching ODE + regeneration tau + flash scotoma decay.',
    exampleCode: `let acuity = retina.step_exposure(350.0, LightSpectrumClass::DeepRedTactical655nm, dt);`,
  },
  {
    id: 'pavlovian-threat-conditioner',
    number: 49,
    title: 'Rescorla–Wagner Associative Fear Conditioning & Habituation',
    rustSymbol: 'monorok_ai::PavlovianThreatConditioner',
    crateName: 'monorok-ai',
    specIds: 'AI-016',
    releaseWave: 'v19.0',
    domain: 'ai_and_perception',
    summary:
      'NPCs habituate to repeated harmless pebble distractions yet acquire genuine Pavlovian fear responses to neutral bells once paired with traps.',
    whyItMatters:
      'Ends static distraction exploits and rewards psychological warfare against enemy patrols.',
    mechanism:
      'Rescorla-Wagner prediction-error delta V_i = alpha * beta * (lambda - sum(V)) + novelty decay.',
    exampleCode: `brain.observe_trial(&[BELL_CUE], 1.0); // Pair bell with shock trap
assert_eq!(brain.evaluate_cue(BELL_CUE).response, ConditionedResponse::ConditionedFearEvade);`,
  },
  {
    id: 'theory-of-mind-deception-planner',
    number: 50,
    title: 'Recursive 2nd-Order Theory-of-Mind Bluff & Feint Planner',
    rustSymbol: 'monorok_ai::TheoryOfMindDeceptionPlanner',
    crateName: 'monorok-ai',
    specIds: 'AI-017',
    releaseWave: 'v19.0',
    domain: 'ai_and_perception',
    summary:
      'Tracks whether the AI’s own noise leaked to the player ("I know you know I am at the East door"), planting a decoy at the leaked doorway while flanking silently via the maximally orthogonal portal.',
    whyItMatters:
      'Creates cunning hunters that hold silent ambushes when undetected and bluff when compromised.',
    mechanism:
      'Self-emission audibility radius check + minimum-cosine portal angular separation solver.',
    exampleCode: `tom.record_self_emission(east_door, 14.0);
let plan = tom.plan_maneuver(east_door, &room_portals);`,
  },
  {
    id: 'turing-morphogenesis-shader',
    number: 51,
    title: 'Gray–Scott Turing Reaction–Diffusion Surface Morphogenesis',
    rustSymbol: 'monorok_scene::TuringMorphogenesisShader',
    crateName: 'monorok-scene',
    specIds: 'REN-H23',
    releaseWave: 'v19.0',
    domain: 'optics_and_waves',
    summary:
      'Grows self-organizing frost dendrites, mitosis spots, and labyrinthine cave lichen via deterministic 2D Gray–Scott reaction–diffusion PDEs exported directly to RGBA8 PBR maps.',
    whyItMatters:
      'Replaces static noise decals with living biological and crystalline surface evolution.',
    mechanism:
      'Toroidal 5-point Laplacian Gray-Scott (F, k) solver + RGBA8 substrate/pattern synthesis.',
    exampleCode: `turing.seed_nucleation_square(16, 16, 2);
turing.step_reaction_diffusion(180);`,
  },
  {
    id: 'kolmogorov-procedural-seed-oracle',
    number: 52,
    title: 'O(1) Invertible 64-Bit Feistel Space-Time Cosmos Oracle',
    rustSymbol: 'monorok_sim::FeistelStarField',
    crateName: 'monorok-sim',
    specIds: 'DET-014 · AST-011',
    releaseWave: 'v19.0',
    domain: 'netcode_and_persistence',
    summary:
      'Evaluates star classes, Keplerian planet positions at arbitrary cosmic epoch t, surface Kelvin, and metallicity across millions of parsecs in < 200 ns with 0 MB chunk RAM.',
    whyItMatters:
      'Unlocks galaxy-scale space games with exact bijective IDs and zero procedural chunk-generation stutter.',
    mechanism:
      'Balanced 4-round invertible 64-bit Feistel network + closed-form Keplerian secular phase.',
    exampleCode: `let sys = oracle.query_sector_at_epoch([10_420, -812, 99_001], epoch_days);`,
  },
  {
    id: 'ergodic-information-camouflage',
    number: 53,
    title: 'Active Chromatophore Bandwidth & Sprint-Shimmer Camouflage',
    rustSymbol: 'monorok_ai::ErgodicInformationCamouflage',
    crateName: 'monorok-ai',
    specIds: 'AI-018 · REN-H24',
    releaseWave: 'v19.0',
    domain: 'ai_and_perception',
    summary:
      'Matches background color & spatial frequency with finite chromatophore slew rate tau: stationary agents vanish (< 0.03 salience) while sprinting across tile betrays a telltale phase-lag shimmer.',
    whyItMatters:
      'Replaces arbitrary stealth percentages with physically legible predator/suit active camouflage.',
    mechanism:
      'Exponential chromatophore slew filter + temporal spatial-frequency bandwidth shimmer + watt gate.',
    exampleCode: `let camo = suit.step_camouflage(slate_rgb, 4.0, sprint_mps, supplied_watts, dt);`,
  },

  // === Horizon 7 (v20.0): Spaceflight, Astrodynamics & Vacuum Physics Wave (12) ===
  {
    id: 'symplectic-orbital-propagator',
    number: 54,
    title: '4th-Order Yoshida Symplectic N-Body & Lagrange Propagator',
    rustSymbol: 'monorok_sim::SymplecticOrbitalPropagator',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-001 · PHY-026',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Propagates f64 multi-body orbits with Haruo Yoshida’s 4th-order symplectic integrator (< 10⁻⁹ energy error), paired with exact L1–L5 Lagrange point and Hohmann delta-v solvers.',
    whyItMatters:
      'Moons, stations, and Trojan L4/L5 smuggling outposts never spiral out of orbit across multi-day saves.',
    mechanism:
      'f64 Yoshida 4-stage symplectic leapfrog + Hill-sphere L1/L2 + equilateral L4/L5 + vis-viva transfers.',
    exampleCode: `prop.step_yoshida4(10.0);
let hohmann = SymplecticOrbitalPropagator::solve_hohmann_transfer(mu, r_leo, r_geo);`,
  },
  {
    id: 'nested-inertial-frame-bridge',
    number: 55,
    title: 'Nested Barycentric -> Spin-Ring -> Walking-Deck Frame Bridge',
    rustSymbol: 'monorok_sim::NestedInertialFrameBridge',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-002 · PHY-027',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Composes millimetre-accurate f64 solar-system coordinates with local f32 ship cabins, injecting exact Coriolis (-2 omega x v), centrifugal spin-gravity, and helm-burn deck lurch pseudoforces.',
    whyItMatters:
      'Lets players walk seamlessly inside a 3 RPM spin-ring cruiser moving at 30 km/s with real Coriolis ballistics and combat lurch.',
    mechanism:
      'f64/f32 split frame composition + exact non-inertial Euler/Coriolis/centrifugal acceleration synthesis.',
    exampleCode: `let forces = bridge.evaluate_interior_pseudoforces(cabin_pos, thrown_ball_vel);`,
  },
  {
    id: 'rcs-control-allocation-matrix',
    number: 56,
    title: 'Live-CoM 6-DOF RCS Thruster Allocator & Reaction-Wheel Rig',
    rustSymbol: 'monorok_sim::RcsControlAllocationMatrix',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-003 · PHY-028',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Solves [0..1] firing throttles across physical hull RCS nozzles around a live-shifting Center of Mass, compensating automatically for shot-off thrusters and reaction-wheel saturation.',
    whyItMatters:
      'Grappling heavy salvage or losing a port thruster quad authentically alters spacecraft handling without scripted debuffs.',
    mechanism:
      '28-step projected gradient constrained allocation + 3-axis CMG angular-momentum saturation tracker.',
    exampleCode: `let sol = rcs.solve_allocation(desired_force, desired_torque, true, dt);`,
  },
  {
    id: 'choked-blowdown-hull-breach',
    number: 57,
    title: 'Sonic Choked Decompression, Breach Thrust & Vacuum Silence',
    rustSymbol: 'monorok_sim::ChokedBlowdownHullBreach',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-004 · PHY-029 · AUD-020',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Couples hull punctures to compressible sonic mass blowdown, applying real cold-gas reaction thrust to the ship while fading airborne audio to 0 dB vacuum silence (leaving magnetic-boot hull thuds).',
    whyItMatters:
      'Makes explosive decompression simultaneously a flight-control hazard, life-support race, and haunting acoustic transition.',
    mechanism:
      'Isentropic choked-throat mass flow + exit-momentum reaction force + sqrt(P / P_atm) audio attenuation.',
    exampleCode: `cabin.puncture_hull(0.08, Vec3::X);
let rep = cabin.step_decompression(dt);`,
  },
  {
    id: 'stefan-boltzmann-radiator-loop',
    number: 58,
    title: 'Vacuum Stefan–Boltzmann Radiator Wings & Heat-Sink Loop',
    rustSymbol: 'monorok_sim::StefanBoltzmannRadiatorLoop',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-005 · PHY-030',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Models true vacuum thermos physics: reactors and weapons cook the ship unless glowing T⁴ radiator wings reject megawatts to 2.7 K space while staying feathered edge-on to solar flux.',
    whyItMatters:
      'Creates tense tactical trade-offs—retracting fragile cherry-red radiator wings for combat starts a real thermal scram clock.',
    mechanism:
      'eps * sigma * A * (T⁴ - T_cmb⁴) radiative balance + 1,361 W/m² / r_AU² solar incidence.',
    exampleCode: `let therm = radiators.step_thermal_loop(2.2e6, 1.0, sun_cos, dt);`,
  },
  {
    id: 'cryo-bolometric-space-stealth',
    number: 59,
    title: 'Cryo-LH2 Bolometric 2.7 K CMB Space IR Stealth',
    rustSymbol: 'monorok_ai::CryoBolometricSpaceStealth',
    crateName: 'monorok-ai',
    specIds: 'ASTRO-006 · AI-019',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Computes Wien peak IR wavelength and passive detection range against 2.725 K deep space—proving a 24 K LH2-cooled nosecone baffle slashes detection range > 1,000× vs exposed 920 K aft radiators.',
    whyItMatters:
      'Delivers scientifically grounded directional space stealth ("cold nose toward the enemy, hot tail into the void").',
    mechanism:
      'Aspect-blended Stefan-Boltzmann radiant intensity (W/sr) vs cooled IRST noise floor & solar glare.',
    exampleCode: `let sig = stealth.evaluate_ir_detection(ship_fwd, to_sensor_km, glare_mask);`,
  },
  {
    id: 'sutton-graves-aerocapture-sheath',
    number: 60,
    title: 'Sutton–Graves Reentry Heating, Ablation & Plasma RF Blackout',
    rustSymbol: 'monorok_sim::SuttonGravesAerocaptureSheath',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-007 · PHY-031',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Solves sqrt(rho / R_n) * v³ stagnation heating, PICA-X ablator pyrolysis wear, aerodynamic g-loads, and shock-layer electron plasma frequency f_p > f_RF radio blackout during planetary entry.',
    whyItMatters:
      'Makes orbital dropship entry and aerocapture a white-knuckle physical flight regime with authentic comms blackout.',
    mechanism:
      'Barometric density + Sutton-Graves heat flux + enthalpy-of-ablation recession + plasma cutoff.',
    exampleCode: `let entry = sheath.step_entry(62_000.0, &mut speed_mps, 2.2, dt);`,
  },
  {
    id: 'whipple-hypervelocity-spall',
    number: 61,
    title: 'Christiansen 10 km/s Whipple Shield & Gabbard Debris Rings',
    rustSymbol: 'monorok_sim::WhippleHypervelocitySpall',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-008 · PHY-032',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Contrasts spaced Whipple bumpers (which shock 10.5 km/s slugs into harmless vapor clouds) against heavier monolithic plates that spall lethal shrapnel, plus half-orbit debris pinch return timing.',
    whyItMatters:
      'Brings authentic orbital armor engineering and 46-minute returning Kessler shrapnel belts to space combat.',
    mechanism:
      'Christiansen melt/vapor ballistic-limit scaling vs monolithic cratering + pi * sqrt(a³/mu) pinch period.',
    exampleCode: `let hit = WhippleHypervelocitySpall::STUFFED_WHIPPLE_SHIELD
    .evaluate_impact(1.1, 2.7, 10.5, r_leo, mu_earth);`,
  },
  {
    id: 'magnetospheric-radiation-belt',
    number: 62,
    title: 'Van Allen / Jovian Radiation Belts, Water Shelters & TMR Voting',
    rustSymbol: 'monorok_sim::MagnetosphericRadiationBelt',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-009 · RES-004',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Models dipole L-shell belts & solar CMEs where 30 cm water shelters beat bare steel (avoiding high-Z Bremsstrahlung X-rays) and 2-of-3 Triple Modular Redundancy scrubs cosmic-ray bit-flips.',
    whyItMatters:
      'Rewards routing ship water tanks around crew quarters and installing redundant flight computers for gas-giant missions.',
    mechanism:
      'Hydrogen mass-stopping attenuation + Z-dependent Bremsstrahlung factor + bitwise (A&B)|(B&C)|(A&C) voter.',
    exampleCode: `let dose = belt.evaluate_exposure(2.0, &RadiationShieldLayer::WATER_STORM_SHELTER_30CM);
let tmr = MagnetosphericRadiationBelt::vote_triple_modular_redundancy(a, b_flipped, c);`,
  },
  {
    id: 'electrodynamic-tether-gravity-grad',
    number: 63,
    title: 'Tidal Roche Limit & Propellantless I×B Electrodynamic Tethers',
    rustSymbol: 'monorok_sim::ElectrodynamicTetherGravityGrad',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-010 · PHY-033',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Evaluates rubble-pile Roche disintegration, 3 mu / r³ skyhook tidal tension, and propellantless Lorentz drag/thrust by sweeping conductive tethers across planetary magnetospheres.',
    whyItMatters:
      'Unlocks propellant-free orbital skyhooks, magnetic power harvesting, and comets shredding inside planetary Roche limits.',
    mechanism:
      'Motional Faraday EMF ((v x B) . L) + Lorentz force I (L x B) + fluid Roche limit.',
    exampleCode: `let rep = tether.evaluate_tether_state(r_leo, 600.0, v_orb, b_field, pump_volts);`,
  },
  {
    id: 'photon-sail-radiation-pressure',
    number: 64,
    title: 'Solar / Laser Photon-Sail Momentum & Pitted-Mirror Meltdown',
    rustSymbol: 'monorok_sim::PhotonSailRadiationPressure',
    crateName: 'monorok-sim',
    specIds: 'ASTRO-011 · PHY-034',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Couples Poynting radiation thrust (2 P R / c) with radiative sail cooling: pristine 99.8% dielectric sails ride 5 GW laser beams safely, while dust-pitted 72% sails vaporize.',
    whyItMatters:
      'Makes interstellar laser-sailing and mirror maintenance a thrilling physical balancing act.',
    mechanism:
      'Specular + absorbed photon momentum transfer + two-sided T⁴ Stefan-Boltzmann equilibrium.',
    exampleCode: `let prop = sail.evaluate_propulsion(Vec3::Z, Vec3::Z, 1.0, 5.0e9);`,
  },
  {
    id: 'relativistic-deep-space-comms',
    number: 65,
    title: 'Light-Lag Command Queues & 1550 nm Tight-Beam Laser Comms',
    rustSymbol: 'monorok_ai::RelativisticDeepSpaceComms',
    crateName: 'monorok-ai',
    specIds: 'ASTRO-012 · NET-007',
    releaseWave: 'v20.0',
    domain: 'space_and_orbital',
    summary:
      'Delivers fleet orders at exact speed-of-light delay (d / c) over sub-milliradian tight-beam optical lasers immune to off-axis interception while probes run autonomous contingency doctrines.',
    whyItMatters:
      'Enables authentic light-minute solar-system strategy where communication geometry and local AI autonomy decide battles.',
    mechanism:
      '1.22 * lambda / D diffraction beamwidth + OWLT arrival queue + autonomous fallback state.',
    exampleCode: `comms.transmit_order(1, ContingencyDoctrine::AutonomousPointDefense, now_s, mars_m);
let arrived = comms.step_receiver(now_s + 251.0);`,
  },
  {
    id: 'external-ballistics-6dof',
    number: 66,
    title: '6-DOF External & Terminal Ballistics (Mach Drag, Spin-Drift & Spall)',
    rustSymbol: 'monorok_physics::ExternalBallisticsSolver6Dof',
    crateName: 'monorok-physics',
    specIds: 'PHY-035',
    releaseWave: 'v21.0',
    domain: 'matter_and_continuum',
    summary:
      'Integrates G1/G7 transonic wave-drag divergence, psychrometric moist-air density, Miller gyroscopic spin-drift, Magnus crosswind lift, Coriolis deflection, and PhysicalSubstance obliquity ricochet vs perforation/spall.',
    whyItMatters:
      'Replaces hitscan rays and magic damage cones with authentic supersonic ballistics and cover overpenetration.',
    mechanism:
      'RK4 modified point-mass + Mach drag curve + Poncelet cavity-expansion & soft-core mushrooming.',
    exampleCode: `let mut bullet = solver.launch(muzzle_pos, Vec3::new(0.0, 4.0, -800.0));
solver.step_rk4(&mut bullet, 0.01);
let hit = solver.evaluate_terminal_impact(&bullet, Vec3::Z, &PhysicalSubstance::SEASONED_OAK, 0.025);`,
  },
  {
    id: 'supersonic-crack-wavefront',
    number: 67,
    title: 'Whitham Supersonic Mach-Cone N-Wave Crack & Sniper Rangefinding',
    rustSymbol: 'monorok_physics::SupersonicCrackBoomWavefront',
    crateName: 'monorok-physics',
    specIds: 'PHY-036 · AUD-021',
    releaseWave: 'v21.0',
    domain: 'acoustics_and_seismology',
    summary:
      'Separates the Fermat Mach-cone ballistic shock crack (arriving sideways from the trajectory before the shot sound) from the subsonic muzzle thump, enabling dt = t_thump - t_crack acoustic sniper localization.',
    whyItMatters:
      'Gives firefights unmistakable physical crack-then-thump acoustics and lets AI triangulate snipers by sound lag.',
    mechanism:
      'Mach angle sin(mu) = 1/M detachment + Whitham N-wave overpressure + slowness-difference inversion.',
    exampleCode: `let shot = wave.evaluate_shot_at_listener(muzzle, Vec3::new(0.0, 0.0, -820.0), 600.0, listener);
let fix = wave.estimate_shooter_range_from_lag(shot.crack_arrival_s.unwrap(), shot.muzzle_thump_arrival_s, 820.0);`,
  },
  {
    id: 'ballistic-intercept-envelope',
    number: 68,
    title: 'Atmospheric High/Low-Arc Fire Control & MRSI Time-On-Target Salvos',
    rustSymbol: 'monorok_ai::BallisticInterceptEnvelope',
    crateName: 'monorok-ai',
    specIds: 'PHY-037 · AI-020',
    releaseWave: 'v21.0',
    domain: 'ai_and_perception',
    summary:
      'Solves wind- and drag-compensated direct LowArc and plunging HighArc mortar trajectories plus synchronized Multiple Rounds Simultaneous Impact (MRSI) stagger schedules.',
    whyItMatters:
      'Allows artillery, mortars, and archers to clear walls in howling crosswinds and land multi-shell salvos simultaneously.',
    mechanism:
      'Nested windage + bracketed bisection shooting over ExternalBallisticsSolver6Dof + CEP_50 dispersion.',
    exampleCode: `let salvo = env.plan_mrsi_salvo(origin, target, &[(110.0, FireControlArc::HighArc), (110.0, FireControlArc::LowArc)]);`,
  },
  {
    id: 'detonation-blast-wave-field',
    number: 69,
    title: 'Friedlander Suction Blast Wave, Mach-Stem Reflection & Gurney Shrapnel',
    rustSymbol: 'monorok_sim::DetonationBlastWaveField',
    crateName: 'monorok-sim',
    specIds: 'PHY-038 · AUD-022',
    releaseWave: 'v21.0',
    domain: 'matter_and_continuum',
    summary:
      'Models Hopkinson-Cranz shock scaling, Friedlander positive crush followed by negative inward suction (pulling shattered window glass toward the blast), airburst Mach stems, Gurney casing velocities, and confined-bunker QSP.',
    whyItMatters:
      'Makes airbursts, room-clearing grenades, and shock-suction debris behave with visceral physical realism.',
    mechanism:
      'Kinney-Graham overpressure + P_s(1 - tau)e^(-b*tau) + Gurney sqrt(2E)/sqrt(M/C + 0.5) + room QSP.',
    exampleCode: `let blast = DetonationBlastWaveField::artillery_155mm_he(Vec3::new(0.0, 3.5, 0.0));
let wave = blast.sample_friedlander_wave(target, elapsed_s);`,
  },
  {
    id: 'marshall-palmer-rain-spectrum',
    number: 70,
    title: 'Marshall–Palmer Raindrop Spectrum, Visibility Extinction & Bubble Patter',
    rustSymbol: 'monorok_sim::MarshallPalmerRainSpectrum',
    crateName: 'monorok-sim',
    specIds: 'PHY-039 · OPT-010 · AUD-023',
    releaseWave: 'v21.0',
    domain: 'optics_and_waves',
    summary:
      'Integrates N(D) = N_0 exp(-Lambda D) drop-size spectra with Gunn-Kinzer terminal fall speeds to couple wind streak slant, Koschmieder fog visibility, weather-radar dBZ, and tin-roof vs Minnaert water-bubble audio.',
    whyItMatters:
      'Unifies rain visuals, wind slant, visibility range, and surface-specific raindrop acoustics from one rain rate.',
    mechanism:
      '16-bin Marshall-Palmer quadrature + Mie geometric extinction + Franz/Minnaert bubble resonance.',
    exampleCode: `let spec = MarshallPalmerRainSpectrum::default();
let vis = spec.evaluate().meteorological_visibility_m;
let audio = spec.evaluate_surface_acoustics(&PhysicalSubstance::STRUCTURAL_STEEL, 0.1);`,
  },
  {
    id: 'pluvial-canopy-hydrology',
    number: 71,
    title: 'Wind-Tilted Rain Shadows, Lekner Wet Darkening & Puddle Runoff',
    rustSymbol: 'monorok_scene::PluvialCanopyHydrology',
    crateName: 'monorok-scene',
    specIds: 'PHY-040 · REN-H25',
    releaseWave: 'v21.0',
    domain: 'matter_and_continuum',
    summary:
      'Keeps porches and leeward walls dry under wind-tilted rain shadows, darkens porous stone/wood via Lekner-Dorfman internal reflection while sparing metals, pools topographic runoff, and dries via Dalton wind hysteresis.',
    whyItMatters:
      'Eliminates fake global wet shaders where floors under roofs turn shiny and concrete dries instantly.',
    mechanism:
      'Slanted canopy occlusion + Lekner TIR pore darkening + shallow-sheet runoff + Dalton evaporation.',
    exampleCode: `hydro.step_hydrology(45.0, Vec3::new(4.0, -8.2, 0.0), 0.82, 4.0, 0.14, dt);
let look = PluvialCanopyHydrology::evaluate_wet_appearance(&PhysicalSubstance::SEASONED_OAK, 1.0, 2.0);`,
  },
  {
    id: 'synoptic-weather-front-continuum',
    number: 72,
    title: 'Synoptic Weather Fronts, LCL Cloudbases & Wet-Bulb Rain-to-Snow',
    rustSymbol: 'monorok_scene::SynopticWeatherFrontContinuum',
    crateName: 'monorok-scene',
    specIds: 'PHY-041 · REN-H26',
    releaseWave: 'v21.0',
    domain: 'optics_and_waves',
    summary:
      'Advects continuous air masses where falling barometers veer squall winds, Clausius-Clapeyron dewpoints lower LCL cloud ceilings into ground fog, and Stull wet-bulb temperature governs rain-sleet-snow transitions.',
    whyItMatters:
      'Replaces abrupt skybox lerps with readable barometric, cloud-ceiling, and evaporative-snow weather physics.',
    mechanism:
      'Magnus vapor pressure + Espy z_LCL = 125(T - T_d) + Stull psychrometric wet-bulb phase boundary.',
    exampleCode: `let report = wx.step_toward_front(SynopticFrontTarget::SharpColdFrontSquall, dt);`,
  },
  {
    id: 'cryogenic-surface-glazing',
    number: 73,
    title: 'Freeze-Thaw Black Ice, Bridges-Freeze-First & Raoult Salt De-Icing',
    rustSymbol: 'monorok_scene::CryogenicSurfaceGlazing',
    crateName: 'monorok-scene',
    specIds: 'PHY-042 · REN-H27',
    releaseWave: 'v21.0',
    domain: 'matter_and_continuum',
    summary:
      'Couples nocturnal clear-sky radiative cooling with geothermal soil conduction so elevated bridges flash-freeze wet puddles into mu = 0.07 black ice before roads, plus traffic snow compaction and NaCl brine melting.',
    whyItMatters:
      'Creates emergent winter hazards where wet bridges turn treacherous after sunset unless salted.',
    mechanism:
      'Stefan-Boltzmann sky cooling + 333.55 kJ/kg latent fusion plateau + van t Hoff NaCl depression.',
    exampleCode: `let ice = bridge.step_freeze_thaw(272.65, 0.0, 0.0, 3.5, 0.0, 60.0);`,
  },
];
