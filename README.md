# Monorok Engine

**Official Website & Developer Manual:** [https://samkeightley.github.io/monorok/](https://samkeightley.github.io/monorok/) · **Rustdoc API:** [https://samkeightley.github.io/monorok/rustdoc/monorok/index.html](https://samkeightley.github.io/monorok/rustdoc/monorok/index.html) · **Specification:** [SPEC.md](SPEC.md) · **Design Rationale:** [DESIGN.md](DESIGN.md)

Monorok is a deterministic, desktop-first game engine written in **Safe Rust** directly above **Vulkan 1.3**, **DirectX 12 Ultimate**, and **Apple Metal 3**. It builds every subsystem from first principles to stay small, fast, approachable, and durable—scaling from a 12-line 2D or 3D prototype up to large open-world RPGs, rollback multiplayer, and ray-traced global illumination with **zero external Rust crate dependencies (`std`-only)**.

Every subsystem layers clean abstractions with escape hatches: high-level gameplay code uses lifetime-free handles (`Entity`, `Handle<T>`) across **Safe Rust**, **Typed Luau**, or **C#**, while every underlying ECS, physics, audio, AI, shader, and GPU crate remains public, documented, and accessible whenever you need direct control.

---

## At a Glance (`v21.0` / Crates `0.21.0`)

| Dimension | Monorok Baseline |
| :--- | :--- |
| **Workspace Footprint** | **29 crates** · **0 external crates** (`100%` standard library) |
| **Memory Safety (`GEN-002`)** | **25 crates** enforce `#![forbid(unsafe_code)]`; **4 thin OS/GPU HAL crates** isolate audited FFI |
| **Release Binary (`BUD-001`)** | **`1,803.5 KiB` (`1,846,784` B via `release-dist`)** for the full reference game + 6-scene showcase (`target ≤ 2.00 MiB`) |
| **CPU Frame Overhead (`BUD-005`)** | **`3.92 µs`** empty-scene frame · **`35.6 µs`** 100-pass `FrameGraph` compile · `0` steady-state heap allocs |
| **Hardware GPU Timing (RTX 5070 Ti)** | **`0.869 ms`** (`RenderTier::Modern` `Vis64 + Hi-Z`) · **`6.692 ms`** (`RenderTier::HighEnd` RT+GI+SVGF, 32 lights) |
| **AI & Scripting Throughput** | **`61.7 µs`** 64-agent `ORCA` + `NavMesh` A* (`0` allocs) · **`0.18 µs`** register-bytecode `LuauVm` tick |
| **Licence (`GEN-004`)** | Dual **MIT OR Apache-2.0** (`0%` royalties) |

---

## 12-Line Playable Game (`API-001`)

```rust
use monorok::prelude::*;

struct CubeGame { cube: Entity }
impl Game for CubeGame {
    fn setup(ctx: &mut EngineContext) -> Self {
        Self { cube: ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -5.0), 1) }
    }
    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        ctx.translate(self.cube, Vec3::new(ctx.axis(ActionId(1)) * 4.0 * dt, 0.0, 0.0));
    }
}
fn main() { Engine::default().with_title("Monorok").run_windowed::<CubeGame>(true, None).unwrap(); }
```

### Adding Monorok to an External Game (`Cargo.toml`)

```toml
[dependencies]
# Engine release v21.0 corresponds to crate version 0.21.0
monorok = { git = "https://github.com/SamKeightley/monorok.git", tag = "v0.21.0" }

# Optional: include the embeddable 3D Studio scene editor
# monorok = { git = "https://github.com/SamKeightley/monorok.git", tag = "v0.21.0", features = ["studio"] }
```

Built-in `.slang` shaders resolve automatically from the Cargo checkout via `monorok::engine_shaders_dir()`. Select a graphics backend in code via `WindowBackendPreference` or at launch via `MONOROK_BACKEND=vulkan|dx12|auto`.

---

## Core Architecture & Subsystems

- **Scalable 3-Tier GPU Renderer (`monorok-render`, `monorok-rhi-vk`, `monorok-rhi-dx12`, `monorok-rhi-metal`)**
  - **`RenderTier::Lite`**: Pure-2D GPU SDF `Canvas2D` fast-path, Catmull-Rom splines, nine-slice sprites, `2:1` isometric destructible `TilemapLayer`, multi-script UTF-8 `DynamicMsdfFontAtlas`, and clustered forward PBR.
  - **`RenderTier::Modern`**: Zero-RT-extension GPU-driven 64-triangle meshlet culling, Two-Phase Reverse-Z `Hi-Z` disocclusion rescue, indirect `16×16` tile-binned `Visibility64` rasterization, 4-cascade `16K` Virtual Shadow Maps, `80×45×48` temporal froxel fog, `DBuffer` decals, `65,536`-particle GPU compute VFX, and `FSR 1.0` upscaling.
  - **`RenderTier::HighEnd`**: Full Vulkan 1.3 `RayQuery` & DirectX 12 Ultimate (`DXR 1.1`) parity in a zero-allocation 2-frame ring: multi-lobe Disney BSDF, `ReSTIR DI` + Spatiotemporal `ReSTIR GI`, 5-cascade `65,536`-cell `SHARC` GI cache, `ReBLUR` reflections, caustic photon splatting, Wilkie Cauchy dispersion, Belcour-Barla thin-film iridescence, `13×13` Temporal-First À-Trous Wavelet SVGF, AgX/ACES tonemapping, live GPU weather, and 4 `ArtStyleMode` resolves.
- **Deterministic ECS, Hierarchies & Open-World Streaming (`monorok-ecs`, `monorok-scene`, `monorok-assets`)**
  - `O(1)` swap-remove `SparseSet`s with 64-bit bitmask joins, topological `LocalTransform` + `Parent` propagation, Bevy-familiar `AppBuilder` `Plugin`s/`StateMachine`s/`Events`, planetary `WorldPos64` (`< 0.1 mm` precision at `1,000 km`), Git-friendly `.mrks` text scenes, zero-parse `.mrk` / LZ4 `.mrkpak` containers, and hitch-free `AsyncWorldStreamingPipeline`.
- **Zero-Allocation 6-DOF Physics & Character Simulation (`monorok-physics`, `monorok-anim`)**
  - Clean-room Safe Rust 6-DOF solver inspired by Jolt Physics: dual static/dynamic fat-AABB BVHs, parallel `JobPool` narrowphase (`GJK + EPA`, Sutherland-Hodgman OBB clipping, active-edge `TriMesh`, `HeightField`, `Compound`), angular CCD, lock-free parallel island solving, `XPBD` joints/cloth/ropes, `CharacterVirtual`, wheeled & tracked `VehicleConstraint`, active `Ragdoll`s, `FootIkRig`, `LedgeMantleIkRig`, and `F32x8` `MotionMatchingDatabase`.
- **In-House Spatial Audio & Procedural DSP (`monorok-audio`, `monorok-platform`)**
  - Lock-free WASAPI engine (`0` audio-thread heap allocations) with endpoint hot-swap recovery, `32 KiB` Hermite-resampled `StreamingAudioTrack`s, Woodworth ITD/ILD + 3D Pinna HRTF, 4-voice SIMD Butterworth occlusion, Top-K `AcousticPortalGraph` doorway diffraction, 6-ray Sabine `RT60` room probing, Hadamard FDN reverb, and Kirchhoff modal collision synthesis.
- **AI, Polyglot Scripting, Netcode & Monorok Immediate UI / Creator Editor (`monorok-ai`, `monorok-script`, `monorok-net`, `monorok-ui`, `monorok-studio`)**
  - Walkable `NavMesh` + dynamic AABB carving + zero-alloc `SSFA` `find_path_into`, linked-cell `ORCA` `CrowdSimulator`, RTS `FlowField2D`/`FogOfWarGrid`, Behavior Trees, and `UtilityBrain`; register-bytecode `LuauVm` (`< 1 ms` reload) + single-source [api/engine.schema.toml](api/engine.schema.toml) generating `.d.luau`, C# (`api/monorok_bindings.cs`), and WebAssembly `WIT`; compact-snapshot GGPO `RollbackSession`; borrow-free **Monorok Immediate-Mode GUI (`ImmediateUi`)** (`AreaSplitLayout`, math-enabled `DragValue` scrubbers, `Shift+A` radial pie menus, `F3` command palette) powering **`CreatorEditor`** (`monorok-cli editor` — modal `G/R/S` + `X/Y/Z` transforms, 3D gizmos, 64-step Undo, and `< 0.3 ms` `F5` Play-In-Editor) alongside in-window **`F12` `LiveInspectorOverlay`**.

---

## 73 First-Principles Engine Primitives (`v14.0` – `v21.0`)

Unifying deterministic snapshots, a single `TLAS`, `SHARC` world grids, and SI material constants enables **73 built-in primitives** across eight domains (documented interactively on the [Official Website](https://samkeightley.github.io/monorok/#/primitives), paired with [15 Flagship Game & Psychology Specifications](docs/FLAGSHIP_GAMES_AND_DESIGN_PSYCHOLOGY.md)). The companion repository [`SamKeightley/monorok-examples`](https://github.com/SamKeightley/monorok-examples) hosts **4 GPU showcases** and **65 standalone walkable primitive demos** (`prim_01`–`prim_65`), while Wave `v21.0` primitives (`#66`–`#73`) run directly inside `monorok_ui_game_editor` and the workspace test suite:

1. **Causal Time, Relativity, Debugging & Balance Proofs (`10`)**: `MultiverseEngine`, `< 512 KiB` `HolographicFlightRecorder`, `TemporalHotReloadSession`, `InverseTimelineSolver`, `CounterfactualMinimizer` (`ddmin`), `InvariantSwarmProver`, `TransactionalTickSandbox`, `CausalLightconeRelativity` (retarded lightcones & Doppler), `SymplecticContractSynthesizer` (multi-archetype sequence-break prover), and `FeistelStarField` (guaranteed-solvable procedural seed oracle).
2. **SI Matter, Electromagnetism, Phase Change & Morphogenesis (`15`)**: `PhysicalSubstance`, `EntropySharcGrid`, `PhaseChangeContinuum` (Stefan ice/liquid/steam transitions), `GalvanicCorrosionCell` (seawater rust & sacrificial Zn anodes), `TriboelectricChargeField` (ash static & Paschen arcs), `StructuralEquilibriumGraph`, `ChronoSurfaceHistory`, `SparseBrickCsgVolume`, `KirchhoffGridSolver`, `GeomorphicErosionField` (live storm gullies & talus), `PhototropicBiomeField` (`SHARC` flora & Rothermel wildfire), `LorentzEddyBrakeField` (non-contact eddy braking & Joule heat), `PiezoMechanoElectricCoupler` (impact voltage harvesting & acoustic traps), `GranularJammingVault` (vacuum-jammed morphing cover), and `TuringMorphogenesisShader` (Gray-Scott reaction-diffusion growth).
3. **Wave Transport, Refraction, `SIM(3)` Portals & Stress-Optics (`7`)**: Single-`TLAS` `wave_field_probes.slang`, `DiegeticSpectrumField`, `ConfocalNlosScanner`, `CausalWaveBus`, `MetricPortalManifold` (conformal scale-shifting portals), `PhotoelasticStressOptics` (Michel-Lévy stress fringes & Kaiser/Voight creaks), and `MirageRefractiveGradient` (Edlén Eikonal heat mirages & stealth distortion).
4. **Aeroacoustics, Cavitation, Phononic Crystals & Biosonar (`5`)**: `AeroAcousticSynth`, `LithicWaveNetwork`, `ChronoAcousticEchoTomography` (impedance-classified echolocation), `BernoulliCavitationWake` (Rayleigh-Plesset hydrofoil cavitation & sonar wake), and `PhononicBandgapMetamaterial` (Bragg acoustic stop-band stealth cloaks).
5. **Embodied AI, Retinal Vision, Theory-of-Mind & Camouflage (`12`)**: `EpistemicBeliefWorld`, `PerceptualSalienceCortex`, `ChemosensoryPlumeField`, `PredictiveMotorCortex`, `PerceptualLodScheduler`, `AdversarialSceneCompiler`, `ForensicCausalGraph` (Newton-cooling crime reconstruction), `MemeticGossipNetwork` (Faraday-gated rumor & spoofed radios), `ScotopicPhotopigmentRetina` (rhodopsin dark adaptation & 655 nm tactical red light), `PavlovianThreatConditioner` (Rescorla-Wagner conditioned AI phobias & feints), `TheoryOfMindDeceptionPlanner` (2nd-order recursive belief & decoy ambushes), and `ErgodicInformationCamouflage` (KL-divergence information-theoretic camouflage).
6. **Subgraph Rollback, Lockstep & Save Algebra (`4`)**: `CausalIslandRollbackSession`, `IsomorphicComputeField`, `SpeculativeSectorStreamer`, and `LandmarkSaveJournal`.
7. **Spaceflight, Astrodynamics & Vacuum Physics (`12`)**: `SymplecticOrbitalPropagator` (Yoshida 4th-order N-body, J2, Lambert & Lagrange points), `NestedInertialFrameBridge` (jitter-free `f64`/`f32` EVA-to-spin-ring Coriolis frames), `RcsControlAllocationMatrix` (6-DOF thruster allocation under damage & CoM shift), `ChokedBlowdownHullBreach` (isentropic hull decompression, thrust & vacuum audio cutoff), `StefanBoltzmannRadiatorLoop` ($T^4$ radiator wings & thermal combat budget), `CryoBolometricSpaceStealth` (`LH2` directional cold-baffle IRST stealth), `SuttonGravesAerocaptureSheath` (hypersonic reentry ablation & plasma RF blackout), `WhippleHypervelocitySpall` (Cour-Palais Whipple shields vs monolithic armor), `MagnetosphericRadiationBelt` (Van Allen / Jovian storm-shelter SEU avionics hazards), `ElectrodynamicTetherGravityGrad` (propellantless $\mathbf{I}\times\mathbf{B}$ tether & tidal torque), `PhotonSailRadiationPressure` (solar/laser sails & Poynting-Robertson drag), and `RelativisticDeepSpaceComms` (light-time delayed laser/RF telemetry & Doppler shift).
8. **Ballistics, Detonation, Rainfall Hydrology & Synoptic Weather (`8`, Wave `v21.0`, `#66`–`#73`)**: `ExternalBallisticsSolver6Dof` (external 6-DOF ballistics), `SupersonicCrackBoomWavefront` (supersonic crack/boom), `BallisticInterceptEnvelope` (intercept envelope), `DetonationBlastWaveField` (detonation blast waves), `MarshallPalmerRainSpectrum` (Marshall-Palmer rain spectrum), `PluvialCanopyHydrology` (pluvial hydrology), `SynopticWeatherFrontContinuum` (synoptic weather fronts), and `CryogenicSurfaceGlazing` (cryogenic glazing).

### Standalone Showcase & Primitive Example Repositories

| Repository | Description |
| :--- | :--- |
| [`SamKeightley/monorok-examples` (`showcases/monolith`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/monolith) | Volcanic Basalt Monoliths at Twilight — `360°` Walk/Fly, `512²` PBR normal maps, `ReBLUR` wet slate & 3D WASAPI sound |
| [`SamKeightley/monorok-examples` (`showcases/cathedral`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/cathedral) | Cathedral Hardware RTGI & Wet Speculars — `360°` nave walk, ashlar/slate PBR, stained-glass sunbeams & cathedral reverb |
| [`SamKeightley/monorok-examples` (`showcases/canyon`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/canyon) | Meshlet Basalt Column Canyon & VSM — terrain-following hike, timber rapids bridge, wind foliage & 4-cascade VSM |
| [`SamKeightley/monorok-examples` (`showcases/foundry`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/foundry) | Brutalist Foundry PBR & `EntropySHARC` — diamond-plate steel PBR, temper steel, `1,340 K` crucible & 3D forge audio |
| [`SamKeightley/monorok-examples` (`primitives`)](https://github.com/SamKeightley/monorok-examples/tree/main/primitives) | **65 standalone walkable Safe Rust primitive demos** (`prim_01_multiverse_engine` .. `prim_65_relativistic_deep_space_comms`) paired with the 4 GPU showcases above |

---

## Workspace Layout (29 Crates)

```text
Monorok/
├── Cargo.toml                  # 29-crate workspace manifest, LTO profile & pedantic lints
├── SPEC.md                     # Numbered testable specification & measured budgets (v21.0)
├── DESIGN.md                   # Architecture rationale, principles & decision log (v21.0)
├── api/                        # engine.schema.toml + generated .d.luau, .cs & .wit bindings
├── docs/                       # Generated SCRIPT_API.md + Bevy/Unreal/Unity/Godot migration guides
├── shaders/                    # Modular Slang shaders (HighEnd RT/GI/SVGF, Modern Vis64, DXR, VFX, Q16)
├── examples/                   # 15 runnable 2D & 3D demos including monorok_ui_game_editor
├── src/                        # Official GitHub Pages website, interactive labs & developer manual
├── crates/
│   ├── monorok/                # Public facade (Game, AppBuilder, Multiverse, TransactionalTickSandbox)
│   ├── monorok-studio/         # Visual 3D scene editor, gizmos, marquee, Inspector & PIE
│   ├── monorok-cli/            # Scaffolder, cooker, studio, bench, replay & verification CLI
│   ├── monorok-math/           # Vec/Quat/Mat4, SIMD4/SIMD8, Fix32, WorldPos64 & Camera2D/3D
│   ├── monorok-core/           # Handles, JobPool, Profiler, PhysicalSubstance
│   ├── monorok-sim/            # Domain simulators: EntropySharcGrid, Kirchhoff, radiators, sails, FeistelStarField
│   ├── monorok-2d/             # Canvas2D, CameraCanvas2D, SpriteBatcher, TilemapLayer & MSDF
│   ├── monorok-codecs/         # Clean-room PNG/JPEG/HDR/WAV/Ogg/GLB, BC1/BC6H/BC7 & ProceduralImage
│   ├── monorok-ecs/            # Bitmask SparseSet ECS, Hierarchy, Resources/Events & EpistemicBeliefWorld
│   ├── monorok-scene/          # SceneEnvironment, EngineAssetStore, SpeculativeSectorStreamer & LandmarkSave
│   ├── monorok-input/          # KeyCode/Mouse/XInput, ActionMap contexts, InputBuffer & CoyoteTimer
│   ├── monorok-physics/        # 6-DOF PhysicsWorld, BVH, Vehicles, Ragdoll, MotorCortex & CollapseGraph
│   ├── monorok-ai/             # NavMesh + SSFA, ORCA crowd, BT/Utility AI & PerceptualSalienceCortex
│   ├── monorok-audio/          # Pinna HRTF, AcousticPortalGraph, Hadamard FDN, AeroAcoustic & LithicWave
│   ├── monorok-assets/         # Zero-parse .mrk/.mrkpak containers, meshlets & streaming queues
│   ├── monorok-shader/         # Slang SPIR-V/DXIL/MSL compiler, .mrkpso cache & MaterialGraph
│   ├── monorok-anim/           # AnimStateMachine, BlendSpaces, Foot/Mantle IK & MotionMatching
│   ├── monorok-ui/             # Retained Flexbox UiTree, ImmediateUi, AccessKit semantics, BiDi & GPU UI batcher
│   ├── monorok-script/         # Register-bytecode LuauVm, CSharpNativeApiTable, Timers & TCP DAP
│   ├── monorok-rhi/            # Backend-agnostic GPU handles, GPU uniform PODs, Heap & Breadcrumbs
│   ├── monorok-render/         # FrameGraph, PersistentGpuCache, Terrain, Foliage, VSM, Fog & SparseCSG
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 Ultimate HAL (DXGI/D3D12 + DXIL + DXR 1.1)
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL (VulkanRenderer & VulkanModernRasterPipeline)
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL (dynamic Metal.framework & libobjc)
│   ├── monorok-platform/       # Audited Win32 HWND, DPI, raw HID, XInput, WASAPI & mmap IO
│   ├── monorok-replay/         # Deterministic ReplayLog, .mrkflight recorder & CounterfactualMinimizer
│   └── monorok-net/            # GGPO RollbackSession, CausalIslandRollbackSession & MRKN UDP codec
└── games/
    └── game-bastion/           # Reference vertical slice and 6-scene HighEnd showcase
```

---

## Quick Start & Verification Commands

**Prerequisites:** Rust `1.85+` (pinned in [rust-toolchain.toml](rust-toolchain.toml)); optional `slangc` (via `SLANGC`, `VULKAN_SDK`, or `PATH`) for live `.slang` shader compilation and `monorok-shader` tests.

```bash
# Verify formatting, pedantic Clippy lints, workspace unit/doc tests, and shipping binary budget (BUD-001 <= 2 MiB)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets
cargo build --profile release-dist -p game-bastion -p monorok-cli

# Run paired 2D and 3D examples (see examples/README.md)
cargo run --release -p monorok-examples --example shapes_and_splines_2d
cargo run --release -p monorok-examples --example collision_physics_3d

# Run CPU & GPU performance budget benchmarks, verify replay, or launch Creator Editor / Studio
cargo run --release -p monorok-cli -- bench --gpu
cargo run --release -p monorok-cli -- verify-replay 60
cargo run --release -p monorok-cli -- editor
cargo run --release -p monorok-examples --example monorok_ui_game_editor
cargo run --release -p monorok-cli -- studio games/game-bastion/scenes/citadel.mrks

# Launch the interactive 6-scene HighEnd showcase or reference vertical slice
cargo run --release -p game-bastion -- --showcase
cargo run --release -p game-bastion
```

**Verify / Expected Output:** `cargo fmt` and `cargo clippy` exit `0` with zero warnings; `cargo test --workspace --all-targets` passes all workspace tests; `target/release-dist/game-bastion.exe` builds under `2,097,152` bytes (`BUD-001`); and `monorok-cli verify-replay 60` prints `Verified 60 deterministic ticks (FNV-64 state hash ...)`.

## Engine Migration Guides

- [Migrating from Bevy + Bevy Solari + Avian](docs/MIGRATE_FROM_BEVY.md) (`monorok-cli migrate-bevy`)
- [Migrating from Unreal Engine 5](docs/MIGRATE_FROM_UNREAL.md)
- [Migrating from Unity](docs/MIGRATE_FROM_UNITY.md)
- [Migrating from Godot 4](docs/MIGRATE_FROM_GODOT.md)
- [Generated Polyglot Scripting API Reference](docs/SCRIPT_API.md)
