# Monorok Engine

Desktop-first, deterministic **Safe Rust** game engine sitting directly above **DirectX 12 Ultimate**, **Vulkan 1.3**, and **Apple Metal 3**. Designed from first principles to be small, fast, approachable, and timeless—scaling from a 10-line Luau or Rust prototype up to massive open-world RPGs, rollback multiplayer, and AAA GPU-driven rendering (`MeshletLodDag` + `VisibilityId64` + `ReSTIR` GI/DI) with zero external crate bloat.

- **Strict Memory Safety Boundary (`GEN-002`)**: All 21 core, ECS, scene, physics, AI, audio, asset, shader, animation, UI, scripting, networking, studio editor, CLI, examples, and game crates enforce `#![forbid(unsafe_code)]`. Audited `unsafe` FFI calls are strictly isolated to 4 thin hardware/OS abstraction crates (`monorok-platform`, `monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-rhi-metal`) with `#![deny(unsafe_op_in_unsafe_fn)]` and `clippy::undocumented_unsafe_blocks = "deny"`.
- **Zero-Allocation Vulkan 1.3 AAAA Pipeline, Pure-2D Fast-Path & Monorok Identity (`GPU-001`..`GPU-011`, `PLAT-001`..`PLAT-007`, `REN-H01`..`REN-H06`)**: `Engine::run_windowed` (`Game`) and `Engine::run_app_windowed` (`AppBuilder` + `Plugin`s) share a single unified Win32 + WASAPI + Vulkan 1.3 host loop (`WindowHostControl` + `AudioHostQueue`) driving the **zero-steady-state-CPU/GPU-allocation (`FRAMES_IN_FLIGHT = 2`) `VulkanAaaaPipeline`** (`shaders/aaaa_pbr_gi_post.slang` + `ui_msdf_composite.slang`) in pure `DEVICE_LOCAL` GDDR7 VRAM at native `4K` with **zero CPU pixel readbacks**:
  - **Phase A (Hardened Hardware Execution & Pure-2D Fast-Path)**: Persistent `FRAMES_IN_FLIGHT = 2` ring (`0` Vulkan or CPU `Vec` heap allocations per frame), automatic Pure-2D GPU fast-path (skipping `TLAS`, photon caustics, RT, GI, histogram, and SVGF whenever `instances.is_empty()`), `VK_GEOMETRY_OPAQUE_BIT_KHR` hardware RT fast-path, `5`-mip box-filtered `256×256`–`1024×1024` trilinear PBR/sprite atlas with Ray-Cone Mip-LOD, `[numthreads(8, 8, 1)]` 2D-tiled RT & Post dispatches, `16×16` screen-tile UI/MSDF binning, and 256-bin shared-memory log-luminance histogram auto-exposure.
  - **Phase B (Academic Lighting & Optical Leap)**: `4,096`-ray Light-Space **Atomic Caustic Photon Splatting**, `65,536`-cell 5-cascade Camera-Distance-Cascaded Jittered **`SHARC` GI Cache** (*Majercik et al.*), Spatiotemporal **`ReSTIR GI` Reservoirs** (*Ouyang et al., HPG 2021*), **`ReBLUR` Virtual-Point Specular Reprojection** (*Zhdan, RTG II Ch. 49*), **Wilkie Hero-Wavelength Cauchy Spectral Dispersion**, and **Belcour-Barla (SIGGRAPH 2017) Airy Thin-Film Iridescence**, alongside multi-lobe Disney BSDF, `ReSTIR DI`, volumetric god-rays, automatic `.glb` skeletal `BLAS` refits, **DirectX 12 Ultimate** (`DXR 1.1`), and **Apple Metal 3**.
  - **Phase C (Signature Monorok Identity & Idiomatic 2D/3D Ergonomics)**: 4 real-time art-direction resolve modes (`ArtStyleMode`: `Physical`, `PainterlyKuwahara`, `PhysicalCelInk`, `RetroBlueNoiseDither`), live **`PhysicsWorld` -> GPU Surface Interaction Stamps** (`SurfaceInteractionStamp`s), immediate-mode GPU SDF `Canvas2D` + closure-scoped `Camera2D` + `TilemapLayer`, 5-mode `CameraRig3D` (`Orbit`, `FreeFly`, `FirstPerson`, `ThirdPerson`, `RtsPanZoom`), `ProceduralImage` synthesis, parametric `RuntimeMeshAsset` primitives, and 14 paired `2D ↔ 3D` examples (`examples/`).
- **Safe Rust `PhysicsWorld`, 6-DOF Spaceflight, 3D Portal Audio, Animation & GPU VFX (`monorok-physics`, `monorok-audio`, `monorok-anim`, `monorok-render`)**: First-class `PhysicsWorld` (hosted directly inside `World` with zero-clone `ctx.physics_mut()` & `ctx.spawn_pbr_rigid_body`) featuring dual `NonMoving`/`Moving` `BvhAabbTree` broadphases, `IslandBuilder` atomic sleeping & parallel `JobPool` island solving, multi-point 15-axis `OBB` SAT + `GJK/EPA`, `TriMesh` active-edge ghost-collision elimination, `Compound` + `Cylinder` + `HeightField` shapes, split-impulse `NGS` position solver, swept `CCD`, `CharacterVirtual`, `VehicleConstraint` (`WheeledAckermann` + differential `TrackedTank`), `Ragdoll` (`SwingTwist` joints), and `SpaceflightState6Dof` + `compute_ballistic_lead_intercept`; multi-format `8/16/24/32-bit` + `IEEE float` WAV & Ogg Hermite resampler, 3D Pinna HRTF, Doppler, Top-K `AcousticPortalGraph` tunnel diffraction, 6-ray listener room probes, `ReverbZone3D`, coupled modal collision synthesis, `AnimStateMachine` + `FABRIK` IK + `gpu_skinning.slang` + `vfx_particles.slang`.
- **3D NavMesh, Acoustic AI, RTS Flow Fields, Rollback Netcode & Open-World Streaming (`monorok-ai`, `monorok-core`, `monorok-net`, `monorok-render`, `monorok-scene`, `monorok-ui`)**: Walkable `TriMesh`/`HeightField` `NavMesh` + dynamic AABB obstacle carving + `OffMeshLink`s + A\* + `SSFA` funnel string-pulling, `AcousticAiSensor` portal-propagated hearing, spatial-hashed `ORCA` `CrowdSimulator`, multi-goal RTS `FlowField2D`, Bresenham LOS `FogOfWarGrid`, `SquadFormation`s, integer-only `Q16.16` `Fix32`/`FixVec2` lockstep math, Behavior Trees, and IAUS `UtilityBrain`; GGPO-style deterministic `RollbackSession` + FNV-64 `MRKN` binary UDP protocol; texel-snapped `ClipmapTerrain` + wind `FoliageScatterField` + cylindrical Y-locked 8-way `billboards` + `2:1` isometric destructible `TilemapLayer` + `WorldPos64` `WorldSectorStreamer`.
- **Polyglot Scripting v2.0, Live TCP DAP & Studio v2.0 (`monorok-script`, `monorok-studio`, `monorok-ui`)**: Single-source [api/engine.schema.toml](api/engine.schema.toml) (`v2.0.0`, 18 functions) driving `.d.luau` ([api/monorok.d.luau](api/monorok.d.luau)), `#![forbid(unsafe_code)]` `extern "C"` C# bindings ([api/monorok_bindings.cs](api/monorok_bindings.cs)), and `WIT` ([api/monorok.wit](api/monorok.wit)) with `ScriptTimerScheduler` and live `DapTcpServer`; `StudioEditor` v2.0 with 3D per-axis/planar gizmo ray-dragging + grid/angle snapping, marquee multi-selection, undoable inline Inspector field editing, live subsystem docks, GPU UI/MSDF compositing, and `monorok-cli migrate-bevy` + guides for [Bevy](docs/MIGRATE_FROM_BEVY.md), [Unreal Engine](docs/MIGRATE_FROM_UNREAL.md), [Unity](docs/MIGRATE_FROM_UNITY.md), and [Godot](docs/MIGRATE_FROM_GODOT.md).

## Workspace Layout (25 Crates)

```text
Monorok/
├── Cargo.toml                  # 25-crate workspace manifest, LTO profile, rustc & clippy lints
├── rust-toolchain.toml         # Pinned stable toolchain (rustfmt + clippy)
├── rustfmt.toml                # Canonical formatting rules
├── deny.toml                   # Permissive-only license & advisory policy (cargo-deny)
├── SPEC.md                     # Numbered testable specification & measured budgets (v6.5)
├── DESIGN.md                   # Architecture rationale, decisions & open questions (v6.5)
├── api/                        # engine.schema.toml (v2.0) + generated .d.luau, .cs & .wit bindings
├── docs/                       # Generated SCRIPT_API.md + Bevy/Unreal/Unity/Godot migration guides
├── shaders/                    # Slang shaders (AAAA RT/GI/Post, DXR, skinning, VFX, UI MSDF, terrain)
├── examples/                   # 14 paired 2D (examples/2d/) & 3D (examples/3d/) runnable demos
├── crates/
│   ├── monorok/                # Unified public facade (Game, AppBuilder, Engine, AudioHostQueue)
│   ├── monorok-studio/         # Visual 3D editor v2.0, per-axis gizmos, marquee, Inspector & PIE
│   ├── monorok-cli/            # Scaffolder (new), cooker (cook), studio, showcase, migrate-bevy & bench
│   ├── monorok-core/           # FixedClock, Handle<T>, Color/Rect/Circle/Ease, Camera2D, CameraRig3D, Math
│   ├── monorok-ecs/            # Change-tracked SparseSet ECS, Resources/Events, Reflection, Snapshots
│   ├── monorok-scene/          # WorldPos64 WorldSectorStreamer, .mrks/SceneBinary, Prefabs & Saves
│   ├── monorok-input/          # Full KeyCode keyboard, edge input, ActionMap, buffering & CoyoteTimer
│   ├── monorok-physics/        # Safe Rust PhysicsWorld, Dual BVH, Islands, Vehicles, Ragdoll & ECS sync
│   ├── monorok-ai/             # NavMesh + SSFA funnel, AcousticAiSensor, ORCA crowd, BT & Utility AI
│   ├── monorok-audio/          # Pinna HRTF, AcousticPortalGraph, SpatialAudioGraph & Hadamard FDN reverb
│   ├── monorok-assets/         # .mrk/.mrkpak, ProceduralImage, GLB/PNG/JPEG/HDR/WAV/Ogg/BC6H/BC7
│   ├── monorok-shader/         # Slang SPIR-V/DXIL/MSL compiler, .mrkpso cache & PBR MaterialGraph
│   ├── monorok-anim/           # AnimStateMachine, FABRIK/Two-Bone IK, BlendSpaces & GPU skinning
│   ├── monorok-ui/             # Canvas2D, GPU UI/MSDF batcher, SpriteBatcher, TilemapLayer & Flexbox
│   ├── monorok-script/         # Schema v2.0 codegen, LuauVm, CSharpNativeApiTable, Timers & TCP DAP
│   ├── monorok-rhi/            # Typed GPU handles, AAAA uniform/material PODs, Heap & Breadcrumbs
│   ├── monorok-render/         # FrameGraph, ClipmapTerrain, Foliage, VFX, FSR, SVGF, DAG & ReSTIR
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 Ultimate HAL (live DXGI/D3D12 + DXIL + DXR 1.1)
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL (VulkanAaaaPipeline, vk_common, Swapchain)
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL backend
│   ├── monorok-platform/       # Audited Win32 HWND, DPI, raw HID, XInput, WASAPI & mmap/overlapped IO
│   ├── monorok-replay/         # Deterministic input journal & bit-exact FNV-64 replay verifier
│   └── monorok-net/            # GGPO deterministic rollback, MRKN UDP wire codec & interest deltas
└── games/
    └── game-bastion/           # Full M0–M4 + v6.5 reference slice & 5-scene AAAA Showcase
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
# Check formatting, strict pedantic Clippy lints, rustdoc, and all 25-crate unit/doc/GPU tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features

# Run any of the 14 paired 2D & 3D examples (see examples/README.md)
cargo run --release -p monorok-examples --example shapes_and_splines_2d
cargo run --release -p monorok-examples --example collision_physics_3d

# Run performance budget benchmarks, package .mrkpak archives, verify replay, or scaffold a game
cargo run --release -p monorok-cli -- bench
cargo run --release -p monorok-cli -- verify-replay 60
cargo run --release -p monorok-cli -- verify-schemas .
cargo run --release -p monorok-cli -- new game-myproject

# Scan an existing Bevy + Solari + Avian project and scaffold Monorok plugins
cargo run --release -p monorok-cli -- migrate-bevy path/to/bevy-game out/migrated-plugin

# Launch the interactive Monorok Studio 3D scene editor & Play-in-Editor (PIE) window
cargo run --release -p monorok-cli -- studio games/game-bastion/scenes/citadel.mrks

# Launch the interactive 5-scene AAAA Renderer Showcase (Optics, Caustics, Mirrors, Weather, Acoustic Tunnels)
cargo run --release -p game-bastion -- --showcase
cargo run --release -p monorok-cli -- showcase

# Run the M0–M4 + v6.5 deterministic reference vertical slice
cargo run --release -p game-bastion
```

## Interactive Architecture Workbench (Web)

This repository also includes an interactive architecture & live simulation workbench (`src/`) for inspecting frame-graph passes, ECS archetypes, scene hierarchies, input maps, physics replays, and all 24 committed Rust workspace crates:

```bash
npm install
npm run dev
```
