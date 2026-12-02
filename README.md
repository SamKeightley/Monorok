# Monorok Engine

**Official Website & Developer Manual:** [https://octokeights.github.io/Monorok/](https://octokeights.github.io/Monorok/) · **Rustdoc API:** [https://octokeights.github.io/Monorok/rustdoc/monorok/index.html](https://octokeights.github.io/Monorok/rustdoc/monorok/index.html) · **Specification:** [SPEC.md](SPEC.md) · **Design Rationale:** [DESIGN.md](DESIGN.md)

Monorok is a deterministic, desktop-first game engine written in **Safe Rust** directly above **Vulkan 1.3**, **DirectX 12 Ultimate**, and **Apple Metal 3**. It is engineered from first principles to be small, fast, polite to learn, and built to last—scaling from a 12-line 2D or 3D prototype up to large open-world RPGs, rollback multiplayer, and ray-traced global illumination with **zero external Rust crate dependencies (`std`-only)**.

Every subsystem is designed in **layers with escape hatches**: high-level gameplay code uses lifetime-free handles (`Entity`, `Handle<T>`) across **Safe Rust**, **Typed Luau**, or **C#**, while every underlying ECS, physics, audio, AI, shader, and GPU crate remains public, documented, and accessible whenever you need direct control.

---

## At a Glance (`v17.0` / Crates `0.17.0`)

| Dimension | Monorok Baseline |
| :--- | :--- |
| **Workspace Footprint** | **28 Rust crates** · **0 external crates** (`100%` standard library) |
| **Memory Safety (`GEN-002`)** | **24 crates** enforce `#![forbid(unsafe_code)]`; **4 thin OS/GPU HAL crates** isolate audited FFI |
| **Release Binary (`BUD-001`)** | **`1,884.5 KiB` (`1,929,728` B)** for the full reference game + 10-scene showcase (`target ≤ 2.00 MiB`) |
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
fn main() { Engine::default().run_windowed::<CubeGame>("Monorok", 1600, 900); }
```

### Adding Monorok to an External Game (`Cargo.toml`)

```toml
[dependencies]
# Engine release v17.0 corresponds to crate version 0.17.0
monorok = { git = "https://github.com/OctoKeights/Monorok.git", tag = "v0.17.0" }

# Optional: include the embeddable 3D Studio scene editor
# monorok = { git = "https://github.com/OctoKeights/Monorok.git", tag = "v0.17.0", features = ["studio"] }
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
- **AI, Polyglot Scripting, Netcode & Live Studio (`monorok-ai`, `monorok-script`, `monorok-net`, `monorok-studio`)**
  - Walkable `NavMesh` + dynamic AABB carving + zero-alloc `SSFA` `find_path_into`, linked-cell `ORCA` `CrowdSimulator`, RTS `FlowField2D`/`FogOfWarGrid`, Behavior Trees, and `UtilityBrain`; register-bytecode `LuauVm` (`< 1 ms` reload) + single-source [api/engine.schema.toml](api/engine.schema.toml) generating `.d.luau`, C# (`api/monorok_bindings.cs`), and WebAssembly `WIT`; compact-snapshot GGPO `RollbackSession`; standalone `monorok-studio` and live in-window **`F12` `LiveInspectorOverlay`** (1-pixel GPU picking, 3D gizmos, 64-step Undo/Redo, PIE rewind, and GPU pass flamebars).

---

## 29 First-Principles Engine Primitives (`v14.0` – `v17.0`)

Unifying deterministic snapshots, a single `TLAS`, `SHARC` world grids, and SI material constants enables 29 built-in primitives across six domains (documented interactively on the [Official Website](https://octokeights.github.io/Monorok/#/primitives), with **29 standalone runnable examples** in [`OctoKeights/monorok-primitive-examples`](https://github.com/OctoKeights/monorok-primitive-examples)):

1. **Causal Time, Debugging & Self-Healing (`7`)**: `MultiverseEngine` parallel timeline branching, `< 512 KiB` `.mrkflight` `HolographicFlightRecorder`, `TemporalHotReloadSession` historical input re-projection, `InverseTimelineSolver` bounce/fracture choreography, `CounterfactualMinimizer` (`ddmin`), `InvariantSwarmProver` coverage-guided level fuzzing, and `TransactionalTickSandbox` ACID `NaN`/fault rollback & quarantine.
2. **SI Matter, Structural Collapse & Power Grids (`6`)**: `PhysicalSubstance` one-truth SI tensor, `EntropySharcGrid` thermal-shock fracture & blackbody GI, `StructuralEquilibriumGraph` fire-softened Euler buckling & domino collapse, `ChronoSurfaceHistory` temper-oxide iridescence & Archard wear, `SparseBrickCsgVolume` same-frame optical/acoustic/NavMesh CSG, and `KirchhoffGridSolver` electro-thermal circuits & breakers.
3. **Wave Transport, Spectrum & Transient Lidar (`4`)**: Single-`TLAS` `wave_field_probes.slang` (lux + `RT60` + radar), `DiegeticSpectrumField` Faraday-cage & diffraction RF links, `ConfocalNlosScanner` around-the-corner 3-bounce lidar, and `CausalWaveBus` finite-speed wavefronts & supersonic Mach cones.
4. **Procedural Aeroacoustics & Solid Seismology (`2`)**: `AeroAcousticSynth` Strouhal blade whistles & cavity howling, and `LithicWaveNetwork` impedance-matched solid P-waves & 3-sensor TDOA footstep triangulation.
5. **Embodied AI, Retinal & Chemosensory Perception (`6`)**: `EpistemicBeliefWorld` `< 4 KiB` subjective NPC memory & KL-surprise, `PerceptualSalienceCortex` Weber camouflage & `300 m` GGX scope glints, `ChemosensoryPlumeField` `Q16.16` upwind scent & sealed-vault `O2` fire starvation, `PredictiveMotorCortex` friction-adaptive `MPC` gait, `PerceptualLodScheduler`, and `AdversarialSceneCompiler`.
6. **Subgraph Rollback, Lockstep & Save Algebra (`4`)**: `CausalIslandRollbackSession` (`< 5%` open-world subgraph rollback), `IsomorphicComputeField` cross-vendor `Q16.16` GPU/CPU lockstep, `PrecognitiveStreamer` 6-branch T-junction sector/`VSM` prefetch, and `HomomorphicSaveJournal` topology-invariant `< 8 KiB` saves.

### Standalone Showcase & Primitive Example Repositories

| Repository | Description |
| :--- | :--- |
| [`OctoKeights/monorok-showcase-monolith`](https://github.com/OctoKeights/monorok-showcase-monolith) | Volcanic Basalt Monoliths at Twilight — hardware `ReSTIR DI/GI`, `ReBLUR` wet slate, dispersive crystal & GPU embers |
| [`OctoKeights/monorok-showcase-cathedral`](https://github.com/OctoKeights/monorok-showcase-cathedral) | Cathedral Hardware RTGI & Wet Speculars — vaulted limestone nave, stained-glass sunbeams & multi-bounce GI |
| [`OctoKeights/monorok-showcase-canyon`](https://github.com/OctoKeights/monorok-showcase-canyon) | Meshlet Basalt Column Canyon & VSM — GPU heightfield gorge, auto-LOD hex columns, wind foliage & 4-cascade VSM |
| [`OctoKeights/monorok-showcase-foundry`](https://github.com/OctoKeights/monorok-showcase-foundry) | Brutalist Foundry PBR & `EntropySHARC` — `ChronoSurfaceHistory` temper-blued steel, `1,340 K` blackbody crucible & GPU sparks |
| [`OctoKeights/monorok-primitive-examples`](https://github.com/OctoKeights/monorok-primitive-examples) | **29 runnable Safe Rust examples** (`prim_01_multiverse_engine` .. `prim_29_homomorphic_save_journal`), one per Industry-First Primitive |

---

## Workspace Layout (28 Crates)

```text
Monorok/
├── Cargo.toml                  # 28-crate workspace manifest, LTO profile & pedantic lints
├── SPEC.md                     # Numbered testable specification & measured budgets (v17.0)
├── DESIGN.md                   # Architecture rationale, principles & decision log (v17.0)
├── api/                        # engine.schema.toml + generated .d.luau, .cs & .wit bindings
├── docs/                       # Generated SCRIPT_API.md + Bevy/Unreal/Unity/Godot migration guides
├── shaders/                    # Modular Slang shaders (AAAA RT/GI/SVGF, Modern Vis64, DXR, VFX, Q16)
├── examples/                   # 14 paired 2D (examples/2d/) & 3D (examples/3d/) runnable demos
├── src/                        # Official GitHub Pages website, interactive labs & developer manual
├── crates/
│   ├── monorok/                # Public facade (Game, AppBuilder, Multiverse, TransactionalTickSandbox)
│   ├── monorok-studio/         # Visual 3D scene editor, gizmos, marquee, Inspector & PIE
│   ├── monorok-cli/            # Scaffolder, cooker, studio, bench, replay & verification CLI
│   ├── monorok-math/           # Vec/Quat/Mat4, SIMD4/SIMD8, Fix32, WorldPos64 & Camera2D/3D
│   ├── monorok-core/           # Handles, JobPool, Profiler, PhysicalSubstance, EntropySHARC, Kirchhoff
│   ├── monorok-2d/             # Canvas2D, CameraCanvas2D, SpriteBatcher, TilemapLayer & MSDF
│   ├── monorok-codecs/         # Clean-room PNG/JPEG/HDR/WAV/Ogg/GLB, BC1/BC6H/BC7 & ProceduralImage
│   ├── monorok-ecs/            # Bitmask SparseSet ECS, Hierarchy, Resources/Events & EpistemicBeliefWorld
│   ├── monorok-scene/          # SceneEnvironment, EngineAssetStore, PrecognitiveStreamer & HomomorphicSave
│   ├── monorok-input/          # KeyCode/Mouse/XInput, ActionMap contexts, InputBuffer & CoyoteTimer
│   ├── monorok-physics/        # 6-DOF PhysicsWorld, BVH, Vehicles, Ragdoll, MotorCortex & CollapseGraph
│   ├── monorok-ai/             # NavMesh + SSFA, ORCA crowd, BT/Utility AI & PerceptualSalienceCortex
│   ├── monorok-audio/          # Pinna HRTF, AcousticPortalGraph, Hadamard FDN, AeroAcoustic & LithicWave
│   ├── monorok-assets/         # Zero-parse .mrk/.mrkpak containers, meshlets & streaming queues
│   ├── monorok-shader/         # Slang SPIR-V/DXIL/MSL compiler, .mrkpso cache & MaterialGraph
│   ├── monorok-anim/           # AnimStateMachine, BlendSpaces, Foot/Mantle IK & MotionMatching
│   ├── monorok-ui/             # Retained Flexbox UiTree, AccessKit semantics, BiDi & GPU UI batcher
│   ├── monorok-script/         # Register-bytecode LuauVm, CSharpNativeApiTable, Timers & TCP DAP
│   ├── monorok-rhi/            # Backend-agnostic GPU handles, AAAA uniform PODs, Heap & Breadcrumbs
│   ├── monorok-render/         # FrameGraph, PersistentGpuCache, Terrain, Foliage, VSM, Fog & SparseCSG
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 Ultimate HAL (DXGI/D3D12 + DXIL + DXR 1.1)
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL (VulkanAaaaPipeline & VulkanModernRasterPipeline)
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL (dynamic Metal.framework & libobjc)
│   ├── monorok-platform/       # Audited Win32 HWND, DPI, raw HID, XInput, WASAPI & mmap IO
│   ├── monorok-replay/         # Deterministic ReplayLog, .mrkflight recorder & CounterfactualMinimizer
│   └── monorok-net/            # GGPO RollbackSession, CausalIslandRollbackSession & MRKN UDP codec
└── games/
    └── game-bastion/           # Reference vertical slice & interactive AAAA Renderer Showcase
```

---

## Quick Start & Verification Commands

```bash
# Verify formatting, pedantic Clippy lints, rustdoc, and all 28-crate unit/doc tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets

# Run paired 2D and 3D examples (see examples/README.md)
cargo run --release -p monorok-examples --example shapes_and_splines_2d
cargo run --release -p monorok-examples --example collision_physics_3d

# Run CPU & GPU performance budget benchmarks, verify replay, or launch Studio
cargo run --release -p monorok-cli -- bench --gpu
cargo run --release -p monorok-cli -- verify-replay 60
cargo run --release -p monorok-cli -- studio games/game-bastion/scenes/citadel.mrks

# Launch the interactive AAAA Renderer Showcase or reference vertical slice
cargo run --release -p game-bastion -- --showcase
cargo run --release -p game-bastion
```

## Engine Migration Guides

- [Migrating from Bevy + Bevy Solari + Avian](docs/MIGRATE_FROM_BEVY.md) (`monorok-cli migrate-bevy`)
- [Migrating from Unreal Engine 5](docs/MIGRATE_FROM_UNREAL.md)
- [Migrating from Unity](docs/MIGRATE_FROM_UNITY.md)
- [Migrating from Godot 4](docs/MIGRATE_FROM_GODOT.md)
- [Generated Polyglot Scripting API Reference](docs/SCRIPT_API.md)
