export type PrimitiveDomainId =
  | 'time_and_resilience'
  | 'matter_and_continuum'
  | 'optics_and_waves'
  | 'acoustics_and_seismology'
  | 'ai_and_perception'
  | 'netcode_and_persistence';

export interface MonorokPrimitive {
  id: string;
  number: number;
  title: string;
  rustSymbol: string;
  crateName: string;
  specIds: string;
  releaseWave: 'v14.0' | 'v15.0' | 'v16.0' | 'v17.0';
  domain: PrimitiveDomainId;
  summary: string;
  whyItMatters: string;
  mechanism: string;
  exampleCode: string;
}

export const PRIMITIVE_EXAMPLES_REPO_URL =
  'https://github.com/OctoKeights/monorok-primitive-examples';

export function getPrimitiveExampleMeta(item: MonorokPrimitive): {
  exampleTarget: string;
  sourcePath: string;
  githubFileUrl: string;
  repoUrl: string;
  runCommand: string;
} {
  const num = String(item.number).padStart(2, '0');
  const exampleTarget = `prim_${num}_${item.id.replace(/-/g, '_')}`;
  const sourcePath = `examples/${exampleTarget}.rs`;
  return {
    exampleTarget,
    sourcePath,
    githubFileUrl: `${PRIMITIVE_EXAMPLES_REPO_URL}/blob/main/${sourcePath}`,
    repoUrl: PRIMITIVE_EXAMPLES_REPO_URL,
    runCommand: `cargo run --release --example ${exampleTarget}`,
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
    rustSymbol: 'monorok_core::EntropySharcGrid',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::ChronoSurfaceHistory',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::KirchhoffGridSolver',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::GpuWaveProbeQuery',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::DiegeticSpectrumField',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::ConfocalNlosScanner',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::CausalWaveBus',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::ChemosensoryPlumeField',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_core::IsomorphicComputeField',
    crateName: 'monorok-core',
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
    rustSymbol: 'monorok_scene::PrecognitiveStreamer',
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
let events = PrecognitiveStreamer::prefetch_into_world_streamer(&plan, &mut streamer, 0.15);`,
  },
  {
    id: 'homomorphic-save-journal',
    number: 29,
    title: 'Topology-Invariant Semantic Causal Save Algebra',
    rustSymbol: 'monorok_scene::HomomorphicSaveJournal',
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
let restored = HomomorphicSaveJournal::decode_mrksave(&bytes)?
    .apply_to_patched_scene(&patched_scene, &surface_aabbs);`,
  },
];
