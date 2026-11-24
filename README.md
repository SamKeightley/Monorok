# Monorok Engine

Desktop-first, deterministic **Safe Rust** game engine sitting directly above **DirectX 12 Ultimate**, **Vulkan 1.3**, and **Apple Metal 3**. Designed from first principles to be small, fast, approachable, and timeless—scaling from a 10-line Luau or Rust prototype up to massive open-world RPGs, rollback multiplayer, and AAA GPU-driven rendering (`MeshletLodDag` + `VisibilityId64` + `ReSTIR` GI/DI) with zero external crate bloat.

- **Strict Memory Safety Boundary (`GEN-002`)**: All 20 core, ECS, scene, physics, AI, audio, asset, shader, animation, UI, scripting, networking, studio editor, CLI, and game crates enforce `#![forbid(unsafe_code)]`. Audited `unsafe` FFI calls are strictly isolated to 4 thin hardware/OS abstraction crates (`monorok-platform`, `monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-rhi-metal`) with `#![deny(unsafe_op_in_unsafe_fn)]` and `clippy::undocumented_unsafe_blocks = "deny"`.
- **Live Hardware Backends, Refractive Caustics, Weather & Zero-Copy AAAA Runtime (`GPU-001`..`GPU-011`, `PLAT-001`..`PLAT-007`, `REN-H01`..`REN-H06`)**: `Engine::run_windowed` and `Engine::run_app_windowed` (`AppBuilder` + `Plugin`s) drive the single-submission **Vulkan 1.3 `VulkanAaaaPipeline`** (`shaders/aaaa_pbr_gi_post.slang` + `ui_msdf_composite.slang`) at native `4K` resolution with live `WM_SIZE` resize and **zero CPU pixel readbacks** (`vkCmdCopyBufferToImage` straight into `VkSwapchainKHR`): multi-lobe Disney/glTF 2.0 BSDF (`Clearcoat`, `Charlie Sheen`, `Subsurface`, Turquin multi-scatter GGX), **ray-traced dielectric glass refraction (`Snell` entry/exit + Beer-Lambert absorption + `TIR`)**, **focused refractive caustic shadow hotspots**, **2-bounce standing-mirror reflections**, **live procedural GPU weather** (`Clear`, `GoldenHour`, `OvercastFog`, `HeavyRain` rippling puddles & 3D rain streaks, `Thunderstorm` lightning, `SnowBlizzard` snow accumulation & flakes), high-res `256×256` `PbrAtlasPacker` PBR & 2D sprite/tilemap textures, dynamic `PointLight`/`SpotLight` **`ReSTIR DI`**, persistent `4096`-cell World-Space `SHARC` GI Radiance Cache, ray-marched volumetric fog & crepuscular god-rays, `5×5` SVGF + `prevViewProj` 3D motion-vector temporal reprojection, GPU auto-exposure, DoF, motion blur, `AgX Punchy` / `ACES` tonemapping, automatic `.glb` skeletal `BLAS` refitting, crossfaded looping `Music`/`Ambient` audio, **DirectX 12 Ultimate** (`DXR 1.1` + SM 6.5 `DXIL`), and **Apple Metal 3**.
- **Direct Safe Rust Jolt Physics Port, 6-DOF Spaceflight, 3D Audio, Animation & GPU VFX (`monorok-jolt` / `monorok::physics`, `monorok-audio`, `monorok-anim`, `monorok-render`)**: Dual `NonMoving`/`Moving` `BvhAabbTree` broadphase layers, `IslandBuilder` connected-component atomic sleeping & parallel `JobPool` island solving, multi-point 15-axis `OBB` SAT + `GJK/EPA`, `TriMesh` active-edge ghost-collision elimination, `Compound` + `Cylinder` + `HeightField` shapes, split-impulse `NGS` position solver, swept `CCD`, `CharacterVirtual` (`stick_to_floor_step_down`, dynamic body pushing, rotating platforms), `VehicleConstraint` (`WheeledAckermann` + differential `TrackedTank`), `Ragdoll` (`SwingTwist` joints), and `SpaceflightState6Dof` + `compute_ballistic_lead_intercept`; multi-format `8/16/24/32-bit` + `IEEE float` WAV & Ogg Hermite resampler, 3D Doppler, 5-ray obstruction, `ReverbZone3D` portal blending, sidechain ducking, `AnimStateMachine` + `FABRIK` IK + `gpu_skinning.slang` + `vfx_particles.slang`.
- **3D NavMesh, RTS Flow Fields, Fog of War, Rollback Netcode & Open-World Streaming (`monorok-ai`, `monorok-core`, `monorok-net`, `monorok-render`, `monorok-scene`, `monorok-ui`)**: Walkable `TriMesh`/`HeightField` `NavMesh` + dynamic AABB obstacle carving + `OffMeshLink`s + A\* + `SSFA` funnel string-pulling, spatial-hashed `ORCA` `CrowdSimulator`, multi-goal RTS `FlowField2D`, Bresenham LOS `FogOfWarGrid`, `SquadFormation`s, integer-only `Q16.16` `Fix32`/`FixVec2` lockstep math, Behavior Trees, and IAUS `UtilityBrain`; GGPO-style deterministic `RollbackSession` + FNV-64 `MRKN` binary UDP protocol; texel-snapped `ClipmapTerrain` + wind `FoliageScatterField` + cylindrical Y-locked 8-way `billboards` + `2:1` isometric destructible `TilemapLayer` + asymmetric temporal eye-adaptation + `WorldPos64` `WorldSectorStreamer`.
- **Polyglot Scripting v2.0, Live TCP DAP & Studio v2.0 (`monorok-script`, `monorok-studio`, `monorok-ui`)**: Single-source [api/engine.schema.toml](api/engine.schema.toml) (`v2.0.0`, 18 functions) driving `.d.luau` ([api/monorok.d.luau](api/monorok.d.luau)), `#![forbid(unsafe_code)]` `extern "C"` C# bindings ([api/monorok_bindings.cs](api/monorok_bindings.cs)), and `WIT` ([api/monorok.wit](api/monorok.wit)) with `ScriptTimerScheduler` and live `DapTcpServer`; `StudioEditor` v2.0 with 3D per-axis/planar gizmo ray-dragging + grid/angle snapping, marquee multi-selection, undoable inline Inspector field editing, live subsystem docks, GPU UI/MSDF compositing, and `monorok-cli migrate-bevy` + guides for [Bevy](docs/MIGRATE_FROM_BEVY.md), [Unreal Engine](docs/MIGRATE_FROM_UNREAL.md), [Unity](docs/MIGRATE_FROM_UNITY.md), and [Godot](docs/MIGRATE_FROM_GODOT.md).

## Workspace Layout (24 Crates)

```text
Monorok/
├── Cargo.toml                  # 24-crate workspace manifest, LTO profile, rustc & clippy lints
├── rust-toolchain.toml         # Pinned stable toolchain (rustfmt + clippy)
├── rustfmt.toml                # Canonical formatting rules
├── deny.toml                   # Permissive-only license & advisory policy (cargo-deny)
├── SPEC.md                     # Numbered testable specification & measured budgets (v4.0)
├── DESIGN.md                   # Architecture rationale, decisions & open questions (v4.0)
├── api/                        # engine.schema.toml (v2.0) + generated .d.luau, .cs & .wit bindings
├── docs/                       # Generated SCRIPT_API.md + Bevy/Unreal/Unity/Godot migration guides
├── shaders/                    # Slang shaders (RT/SVGF/AgX, DXR, skinning, VFX, UI MSDF, terrain)
├── crates/
│   ├── monorok/                # Friendly public facade (Game trait, Engine runner, LiveAudioBridge)
│   ├── monorok-studio/         # Visual 3D editor v2.0, per-axis gizmos, marquee, Inspector & PIE
│   ├── monorok-cli/            # Scaffolder (new), cooker (cook), studio, migrate-bevy & bench
│   ├── monorok-core/           # FixedClock, Handle<T>, Arenas, JobPool, TaskGraph, WorldPos64, Math
│   ├── monorok-ecs/            # Change-tracked SparseSet ECS, Resources/Events, Reflection, Snapshots
│   ├── monorok-scene/          # WorldPos64 WorldSectorStreamer, .mrks/SceneBinary, Prefabs & Saves
│   ├── monorok-input/          # Stateful ActionMap, jump buffering, CoyoteTimer, chords & deadzones
│   ├── monorok-jolt/           # BvhAabbTree, 15-axis OBB SAT, GJK/EPA, TriMesh/HeightField & CCD
│   ├── monorok-ai/             # NavMesh + SSFA funnel, obstacle carving, ORCA crowd, BT & Utility AI
│   ├── monorok-audio/          # Hermite/Doppler/5-ray occlusion SpatialAudioGraph & FDN reverb
│   ├── monorok-assets/         # 64B .mrk containers, LZ4 .mrkpak, GLB/PNG/JPEG/HDR/Ogg/BC6H/BC7
│   ├── monorok-shader/         # Slang SPIR-V/DXIL/MSL compiler, .mrkpso cache & PBR MaterialGraph
│   ├── monorok-anim/           # AnimStateMachine, FABRIK/Two-Bone IK, BlendSpaces & GPU skinning
│   ├── monorok-ui/             # GPU UI/MSDF batcher, SpriteBatcher, UAX #9 BiDi, Flexbox & Captions
│   ├── monorok-script/         # Schema v2.0 codegen, LuauVm, CSharpNativeApiTable, Timers & TCP DAP
│   ├── monorok-rhi/            # Typed GPU handles, GpuHeapSubAllocator, Capabilities & Breadcrumbs
│   ├── monorok-render/         # FrameGraph, ClipmapTerrain, Foliage, VFX, FSR, SVGF, DAG & ReSTIR
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 Ultimate HAL (live DXGI/D3D12 + DXIL + DXR 1.1)
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL (persistent RT, PBR/MSDF atlases, Swapchain)
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL backend
│   ├── monorok-platform/       # Audited Win32 HWND, DPI, raw HID, XInput, WASAPI & mmap/overlapped IO
│   ├── monorok-replay/         # Deterministic input journal & bit-exact FNV-64 replay verifier
│   └── monorok-net/            # GGPO deterministic rollback, MRKN UDP wire codec & interest deltas
└── games/
    └── game-bastion/           # Full M0–M4 + v3.1 reference slice (citadel.mrks + bastion_director.luau)
```

## Using Monorok Directly from GitHub in External Games

Any Rust game (immersive-sim FPS, planetary open-world RPG, 6-DOF spaceflight sim, isometric squad tactics, or lockstep RTS) can depend directly on `monorok` via Cargo Git with **zero external crates** and automatic built-in `.slang` shader discovery (`monorok::engine_shaders_dir()`):

```toml
[dependencies]
monorok = { git = "https://github.com/OctoKeights/Monorok.git" }
# Optional: include the embeddable 3D level/map editor (`monorok::studio`)
# monorok = { git = "https://github.com/OctoKeights/Monorok.git", features = ["studio"] }
```

## Quick Start (Rust CLI)

```bash
# Check formatting, strict pedantic Clippy lints, rustdoc, and all 24-crate unit/doc/GPU tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features

# Run performance budget benchmarks, package .mrkpak archives, verify replay, or scaffold a game
cargo run --release -p monorok-cli -- bench
cargo run --release -p monorok-cli -- verify-replay 60
cargo run --release -p monorok-cli -- verify-schemas .
cargo run --release -p monorok-cli -- new game-myproject

# Scan an existing Bevy + Solari + Avian project and scaffold Monorok plugins
cargo run --release -p monorok-cli -- migrate-bevy path/to/bevy-game out/migrated-plugin

# Launch the interactive Monorok Studio 3D scene editor & Play-in-Editor (PIE) window
cargo run --release -p monorok-cli -- studio games/game-bastion/scenes/citadel.mrks

# Launch the interactive 5-scene AAAA Renderer Showcase (Optics, Caustics, Mirrors, Weather, Post-FX)
cargo run --release -p game-bastion -- --showcase
cargo run --release -p monorok-cli -- showcase

# Run the M0–M4 + v5.1 deterministic reference vertical slice
cargo run --release -p game-bastion
```

## Interactive Architecture Workbench (Web)

This repository also includes an interactive architecture & live simulation workbench (`src/`) for inspecting frame-graph passes, ECS archetypes, scene hierarchies, input maps, physics replays, and all 24 committed Rust workspace crates:

```bash
npm install
npm run dev
```
