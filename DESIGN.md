# Monorok Engine: Design Document

| | |
|---|---|
| Status | v21.0 (`0.21.0`) |
| Owner | Sam |
| Created | 2026-11-11 |
| Updated | 2026-12-26 |
| Companion document | [SPEC.md](SPEC.md) (numbered testable specification) |

This document explains what **Monorok** is for, the principles behind it, and the reasoning behind each major decision. It answers "why". The specification answers "what, exactly", in numbered, testable requirements.

Decisions are marked with one of three statuses:

- **Decided**: a goal or choice Sam has made.
- **Proposed**: a recommendation ready for confirmation or active validation.
- **Open**: an unanswered question (listed in section 10).

---

## 1. Vision

A timeless game engine written in Safe Rust that is as low-level, fast, small, and deterministic as possible, while remaining genuinely pleasant to use—with systems that make sense the first time you meet them. Gameplay can be written in a fast, sandboxed scripting language (Luau) or directly against a lifetime-free Rust facade (`monorok::prelude::*`). Its tiered renderer scales cleanly from tiny 2D indie games up to AAA visibility-buffer, virtual-shadow-map, and hardware ray-traced 3D worlds competitive with Unreal Engine 5, O3DE Atom, and Cyberpunk 2077's REDengine.

### The core insight

Performance and friendliness only fight each other when an engine forces one level of abstraction on everyone. Monorok is built in **layers with escape hatches**:

- Simple things take a dozen lines (`API-001`).
- Hard things are possible without forking the engine.
- Performance and strict determinism live in the lower layers, ergonomics in the upper layers, and every crate in the stack stays public and documented so a developer can drop down *one* layer whenever needed.

---

## 2. Goals and non-goals

### Goals (Decided)

| ID | Goal | What it means in practice |
|---|---|---|
| G1 | Performance | Low, predictable frame times. Zero steady-state heap allocations on the per-frame hot path (`GEN-008`). |
| G2 | Small size | Lean binaries and minimal dependency trees. Unused subsystems and render tiers compile out (`GEN-006`, `REN-001`). |
| G3 | Efficiency | Zero-parse memory-mappable `.mrk` assets (`AST-002`), transient VRAM aliasing (`RG-005`), fast startup. |
| G4 | Usability | Lifetime-free handles, sane lit-scene defaults, actionable errors (`GEN-010`), sub-second hot reload. |
| G5 | Top-tier rendering | Scalable `Lite` -> `Modern` -> `HighEnd` renderer with Visibility Buffer, VSM, RTGI, and ReSTIR. |
| G6 | First principles & safety | `#![forbid(unsafe_code)]` across all engine/game logic; audited `unsafe` strictly isolated to thin HAL crates (`GEN-002`). |
| G7 | Approachable gameplay | First-class schema-driven Luau scripting (`SCR`) *and* ergonomic lifetime-free Rust (`monorok::Game`). |

### Non-goals for v1 (Proposed)

- Shipping certification on every OS simultaneously: Windows x64 leads v1 while `monorok-platform` and `monorok-rhi-*` keep Vulkan/Linux and Metal/macOS boundaries clean.
- Consoles, web, and mobile targets in v1.
- Built-in authoritative multiplayer transport servers (though deterministic simulation and `monorok-replay` make rollback/lockstep straightforward to layer on top).
- Matching Unreal's sprawling film/marketplace surface area; the goal is to match or exceed the quality and clarity of its runtime core.

---

## 3. Design principles

1. **Layers with escape hatches.** Every friendly API documents the lower-level API it wraps (`API-002`).
2. **Data-oriented core, object-like surface.** Data sits in contiguous columns (`SparseSet<T>`, `FrameArena`); users interact through ergonomic value handles (`EntityView`, `Handle<T>`).
3. **The engine owns the data; everyone else holds handles.** Generational `Handle<T>` in Rust and type-tagged `RawHandle` across scripts eliminate borrow-checker lifetime tangles and use-after-free bugs (`HND-001`..`HND-004`).
4. **Chunky, not chatty.** Script, GPU, and OS boundaries are crossed with batched commands (`ScriptBatchOp`, `RenderExtractPacket`, indirect meshlet dispatches), never one virtual call per object.
5. **Pay only for what you use.** Subsystems and render tiers are Cargo features (`GEN-006`).
6. **Measure and verify everything.** Binary size, compile time, transient VRAM savings, `rustfmt`, `clippy::pedantic`, and 64-bit FNV-1a replay hashes are verified continuously.
7. **First principles for hot paths; borrow solved standards behind our own traits.**
8. **Errors are part of the user experience.** Every error explains what failed, which resource/node/line caused it, and what to do next (`GEN-010`).
9. **Iteration speed is a feature.** Hot reload for scripts, shaders, and `.mrk` assets is built into generational handles and manifests from day one.
10. **Build alongside a real game (`game-bastion`).** Every engine subsystem earns its place in a running vertical slice.

---

## 4. Landscape and positioning

| Engine / Stack | Strengths | Trade-offs Monorok Addresses |
|---|---|---|
| Bevy + Solari + Avian | Idiomatic Rust ECS/Plugins/States/Events, Solari ReSTIR DI/GI RT, Avian 6-DOF XPBD/TGS physics | Heavy compile-time trait/macro complexity, 400+ crate dependency tree, Solari experimental instability, frequent cross-crate version churn |
| Unreal 5 / O3DE Atom | Nanite/meshlets, Lumen/RTGI, VSM, declarative FrameGraph, rich visual studio | Massive C++ footprint, slow builds, 5% royalty / restrictive EULA lock-in |
| Unity | Accessible component/inspector + Prefab workflow, broad C# developer familiarity | Runtime/licensing instability, closed-source engine core, split URP/HDRP pipeline fragmentation |
| Godot (4.x) | Lightweight single-binary editor, fast startup, Git-friendly text scenes, permissive licence | GDScript & scene-tree scaling limits on heavy 3D worlds, lack of visibility-buffer/meshlet/ReSTIR AAA rendering |
| Fyrox / macroquad | Pure Rust (`Fyrox` 3D editor; `macroquad` 15-line simplicity) | Scene-graph-heavy storage (`Fyrox`) or library-only scope (`macroquad`) |

**Monorok's sweet spot:** macroquad-level 15-line approachability (`monorok::prelude::*` + Luau), deterministic `#![forbid(unsafe_code)]` data-oriented architecture, zero-parse `.mrk` assets, and a declarative GPU-driven renderer scaling to AAA fidelity.

---

## 5. Architecture overview

```text
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ L6 Tools & Games   monorok-cli, monorok-examples, game-bastion          │  ▲ friendliness
 ├─────────────────────────────────────────────────────────────────────────┤  │
 │ L5 Facade & Studio monorok (Game, AppBuilder, EngineContext, Multiverse)│  │
 │                    monorok-script (schema codegen, LuauVm, C#, WIT)     │  │
 │                    monorok-studio (3D editor, live F12 inspector)       │  │
 ├─────────────────────────────────────────────────────────────────────────┤  │
 │ L4 Subsystems      monorok-render (Lite/Modern/HighEnd + FrameGraph)    │  │
 │                    monorok-scene, monorok-physics, monorok-ai,          │  │
 │                    monorok-audio, monorok-anim, monorok-ui, monorok-net │  │
 ├─────────────────────────────────────────────────────────────────────────┤  │
 │ L3 IO & Codecs     monorok-codecs, monorok-assets, monorok-shader,      │  │
 │                    monorok-replay                                       │  │
 ├─────────────────────────────────────────────────────────────────────────┤  │
 │ L2 Audited HAL     monorok-platform, monorok-rhi-{vk,dx12,metal}        │  │  (DIP over L0/L1;
 │                    └── dynamic FFI -> OS (Win32/WASAPI) & DX12U/VK/Metal│  │   only unsafe crates)
 ├─────────────────────────────────────────────────────────────────────────┤  │
 │ L1 Core Sim & 2D   monorok-sim (entropy, Kirchhoff, sails, radiators)   │  │
 │                    monorok-ecs (SparseSet, Hierarchy, Beliefs, Events)  │  │
 │                    monorok-input, monorok-2d (Canvas2D, tilemaps)       │  │
 ├─────────────────────────────────────────────────────────────────────────┤  │
 │ L0 Foundation      monorok-math (Vec/Quat/Mat4, SIMD4/8, WorldPos64)    │  │
 │                    monorok-core (Handle<T>, JobPool, PhysicalSubstance) │  │
 │                    monorok-rhi (pure GPU PODs, descriptors, traits)     │  ▼ pure zero-FFI core
 └─────────────────────────────────────────────────────────────────────────┘
```

- **Dependency Inversion (HAL at L2):** Pure `#![forbid(unsafe_code)]` contracts in L0 (`monorok-math`, `monorok-core`, `monorok-rhi`) and L1 (`monorok-input`) stay completely independent of OS and GPU drivers; the 4 audited `unsafe` HAL crates sit at L2 to implement those contracts against dynamically loaded Win32/WASAPI/XInput, Vulkan 1.3, DX12 Ultimate, and Metal 3 libraries.
- **Automated Layer-DAG Enforcement:** `monorok-cli` (`crates/monorok-cli/src/lib.rs`) enforces downward-only layer edges (`dep_layer <= pkg_layer`) and global acyclicity via Kahn's topological sort across all 29 workspace crates in CI.

---

## 6. Key architectural decisions & subsystem contracts

### 6.1 Hybrid ECS + Object Surface + Change Detection (`monorok-ecs`)
- Built-in hot components (`Transform`, `PreviousTransform`, `Velocity`, `PhysicsBody`, `Renderable`, `AudioEmitter`, `Parent`, `Children`) sit in deterministic ascending-entity `SparseSet<T>` columns alongside extensible `TypeId`-keyed custom component columns (`World::insert_custom<T>`).
- Every mutation stamps the component's `changed_tick`, enabling incremental systems (`iter_changed_since`) without archetype fragmentation overhead.
- Systems iterate via split Rust field borrows (`&world.transforms`, `&mut world.velocities`) with **zero per-frame heap allocations**, while structural spawns/despawns defer into `CommandBuffer` (`ENT-004`).

### 6.2 Decoupled Fixed Simulation & Smooth Variable-Rate Rendering
- Simulation runs on a deterministic fixed clock (`60 Hz` default) so physics (`monorok-physics`), gameplay, and `monorok-replay` digests remain bit-identical regardless of monitor refresh rate.
- Prior to each fixed step, `CapturePreviousTransformSystem` snapshots `Transform -> PreviousTransform`. During `RenderExtract`, `RenderExtractPacket` blends previous and current transforms using `FixedClock::alpha()` (`accumulator / dt`), delivering butter-smooth 144Hz/240Hz motion AND exact previous-frame matrices for TAA/FSR/RTGI motion vectors (`REN-007`, `REN-008`).

### 6.3 Capability-Aware Render Tiers & Declarative `FrameGraph` (`monorok-render`)
- Rather than forcing an all-or-nothing hardware requirement (`Q-03`), `RenderTier::resolve(caps)` inspects `DeviceCapabilities` at startup: `HighEnd` enables mesh shaders and hardware ray tracing on DX12 Ultimate / Vulkan 1.3 RT GPUs and automatically falls back to `Modern` (Visibility Buffer + compute culling + VSM + FSR) or `Lite` (clustered forward PBR + 2D sprites) on older GPUs.
- `FrameGraph` performs backward-reachability **dead-pass culling** (`RG-003`), automatic state-transition and **UAV write-hazard barrier synthesis** (`RG-002`), and **interval-packed transient VRAM aliasing** (`RG-005`).

### 6.4 Dual Authoring / Zero-Parse Runtime Assets & Prefabs (`monorok-assets`, `monorok-scene`)
- **In Git (authoring):** Scenes and prefabs serialize deterministically with sorted keys and persistent 128-bit `StableId`s (`SER-001`) so team branches merge cleanly.
- **At runtime (`.mrk`):** Cooked assets start with a 64-byte cache-line-aligned header (`MRK1` magic, version, `StableId`, FNV-64 checksum, payload offset) so `mmap` slices map straight to GPU upload heaps and `MeshletCluster` buffers (`≤ 64` verts, `≤ 124` tris, bounding sphere + backface cone) with zero parsing (`AST-002`, `AST-007`).

### 6.5 In-House Zero-Allocation Spatial Audio (`monorok-audio`)
- Replaces commercial middleware licensing (FMOD/Wwise) for core 3D games: 1-pole click-free parameter smoothers, raycast-driven 2-pole Butterworth occlusion, Woodworth spherical-head binaural panning with a real contralateral circular sample-delay buffer, 4-line orthogonal Hadamard FDN reverb, and multi-bus true-peak limiting.

### 6.6 Luau First + Schema-Driven Multi-Language Path (`monorok-script`)
- **Recommendation for `Q-08`: Choose Luau** over stock Lua 5.4 or LuaJIT. Luau gives gradual static type checking (`.d.luau` generated directly by `EngineApiSchema::generate_luau_typedefs`), built-in VM sandboxing (`SCR-007`), deterministic GC pacing, and fast bytecode execution without LuaJIT's platform/ABI constraints.

---

## 7. Reference and licensing policy (Decided, `D-008`)

- **Unreal Engine:** Read public talks/papers freely; **never** copy, translate, or port Epic EULA source code (`GEN-005`).
- **O3DE / Bevy / Jolt / meshoptimizer / FidelityFX:** Permissively licensed (Apache 2.0 / MIT); may be studied, wrapped, or ported with preserved attribution in `SPEC.md` Appendix B.
- **Automated enforcement:** `deny.toml` (`cargo-deny`) rejects any copyleft (`GPL`/`LGPL`/`AGPL`) or unverified dependency in CI (`GEN-004`).

---

## 8. Decision log

| ID | Decision | Status | Rationale |
|---|---|---|---|
| D-001 | Engine written in Safe Rust (`#![forbid(unsafe_code)]` above HAL) | Decided | Memory safety, fearless concurrency, timeless maintainability |
| D-002 | First-class scripted gameplay alongside lifetime-free Rust facade | Decided | Sub-second iteration without sacrificing native Rust escape hatches |
| D-003 | Schema-defined script API (`api/engine.schema.toml`), Luau first, C# `extern "C"` + WASM/WIT polyglot | Decided | Write API once; generate `.d.luau`, `.cs`, `.wit`, and Markdown docs |
| D-004 | Renderer scales to UE5 / O3DE Atom / Cyberpunk class | Decided | Goal G5 |
| D-005 | Thin custom RHI (`monorok-rhi`) over DX12, Vulkan 1.3, and Metal 3 | Decided | Direct access to mesh shaders, Enhanced Barriers, bindless heaps, and ray queries |
| D-006 | Slang as the unified shader authoring language | Decided | Single modular shader source targeting DXIL, SPIR-V, and MSL |
| D-007 | Build hot-path core from first principles; borrow codecs/shapers/VMs behind engine traits | Decided | Owns performance & determinism without reinventing font shaping or PNG parsers |
| D-008 | Strict clean-room & permissive-only dependency policy (`deny.toml`) | Decided | Keeps Monorok releasable under MIT/Apache-2.0 or commercial terms |
| D-009 | Windows x64 leads v1 shipping; portable HAL keeps Linux/macOS unblocked | Decided | Focuses engineering effort while preserving symmetric `Vulkan13`/`Dx12`/`Metal3` APIs |
| D-010 | Compile-time + capability-resolved `RenderTier`s (`Lite`, `Modern`, `HighEnd`) | Decided | Reconciles tiny 2D binary budgets (`G2`) with AAA ray tracing (`G5`) |
| D-011 | Typed `Handle<T>` in Rust, tagged `RawHandle` in scripts, 128-bit `StableId` on disk | Decided | Eliminates lifetimes in user code, ABA bugs, and save-game handle drift |
| D-012 | Hybrid data-oriented `SparseSet` columns + `EntityView` object surface | Decided | Cache-friendly linear sweeps with intuitive `entity.position()` ergonomics |
| D-013 | Engine named **Monorok** (`monorok-*`); right-handed Y-up metres + Reverse-Z standardized; `rustfmt` + pedantic `clippy` enforced workspace-wide | Decided | Resolves `Q-07` & `Q-11`; establishes strict code-quality baseline |
| D-014 | First-party replacement for **Bevy + Bevy Solari + Avian** across Sam's active Rust games | Decided | Resolves `Q-01`: prioritizes native Rust `Plugin`/`State`/`Event`/`Resource` ergonomics (`monorok-ecs`), live hardware ray-traced ReSTIR DI/GI + SVGF (`monorok-render` replacing Solari), and full 6-DOF rotational/sensor/layer/joint physics (`monorok-physics` replacing Avian) with zero third-party crate churn |
| D-015 | Multi-ecosystem onboarding targeting **Bevy**, **Unreal**, **Unity**, and **Godot** developers | Decided | Resolves `Q-02`: combines UE5-grade GPU-driven rendering (`MeshletLodDag`, `ReSTIR`, `MaterialGraph`) without EULA lock-in, Unity-familiar Inspector/`Prefab`/`EntityView` ergonomics + schema-generated C# (`SCR-013`), and Godot-like sub-megabyte binary speed, Git-friendly `.mrks` text scenes, and approachable `Luau` scripting under clean independent governance |
| D-016 | Dual `MIT OR Apache-2.0` engine licence enforced via `deny.toml` | Decided | Resolves `Q-05`: standard Rust ecosystem permissive dual-licensing with zero runtime royalties or copyleft obligations |
| D-017 | Embedded sandboxed `LuauVm` primary script runtime + `#![forbid(unsafe_code)]` `extern "C"` `CSharpNativeApiTable` & `WIT` bindings | Decided | Resolves `Q-08`: combines sub-microsecond typed Luau hot-reload with zero-unsafe blittable C# P/Invoke / NativeAOT and WebAssembly mod interfaces |
| D-018 | `WorldPos64` 1024 m sector camera-relative `RenderExtract` (`MATH-003`) + retained Flexbox `UiTree` with 3-channel `MSDF` text (`UI-001`, `TXT-002`) | Decided | Resolves `Q-09` & `Q-10`: eliminates `f32` jitter beyond `1,000 km` while keeping GPU shaders fast `f32`, and unifies accessible game HUDs with `monorok-studio` panels |
| D-019 | Reference desktop benchmark target locked on Windows 11 x64 + **NVIDIA GeForce RTX 5070 Ti** (16 GiB VRAM, Vulkan 1.3 + DX12 Ultimate) | Decided | Resolves `Q-12`: anchors `BUD-001`..`BUD-009` and live hardware RT validation (`VK_KHR_ray_query` multi-mesh PBR + DXR 1.1 `BLAS`/`TLAS`) to concrete measured telemetry |
| D-020 | Dedicated Safe Rust `monorok-ai` (NavMesh + SSFA + ORCA + BT/Utility) and `monorok-net` (GGPO Rollback + `MRKN` UDP) crates plus `ClipmapTerrain`/`WorldSectorStreamer` | Decided | Completes open-world RPG & multiplayer engine foundations ahead of migrating `Noolith` and `Daggerfall` onto Monorok v3.0 |
| D-021 | Direct Cargo Git consumption (`git = "https://github.com/SamKeightley/monorok.git"`) across wide-spectrum genres (FPS/immersive-sim, planetary RPG, 6-DOF spaceflight, 2D/isometric squad tactics, lockstep RTS) | Decided | Keeps engine development clean in one zero-dependency repository while providing built-in RT alpha-cutout, `Fix32` lockstep math, `FlowField2D`/`FogOfWarGrid`, `SpaceflightState6Dof`, isometric `TilemapLayer`, Y-locked 8-way `billboards`, `ReverbZone3D`, optional `studio` feature, and automatic `engine_shaders_dir()` resolution |
| D-022 | Direct Safe Rust port of Jolt Physics's core architecture inside `monorok-physics` (`monorok::physics`) + end-to-end `VulkanPersistentRtScene` & custom audio wiring in `Engine::run_windowed` / `run_app_windowed` | Decided | Delivers Jolt's dual `NonMoving`/`Moving` broadphases, `IslandBuilder` atomic sleeping + parallel `JobPool` solving, `NGS` position solver, active-edge `TriMesh`, `Compound`/`Cylinder` shapes, `CharacterVirtual`, `VehicleConstraint` (wheeled & tracked), and `Ragdoll` without C++/CMake build dependencies while connecting real `.glb`/`.png`/`.wav` assets straight to the GPU & WASAPI |
| D-023 | Single-submission zero-copy `VulkanRenderer` (`shaders/pbr_gi_post.slang` + `csCompositeUiSpritesAndMsdf`) unifying `Engine::run_windowed` and `Engine::run_app_windowed` | Decided | Eliminates CPU pixel staging roundtrips (`vkCmdCopyBufferToImage` directly into `VkSwapchainKHR`), scales `PbrAtlasPacker` to `256×256` tiles shared by 3D Disney BSDF materials and 2D `SpriteBatcher`/`TilemapLayer` quads, and executes multi-light `ReSTIR DI`, `SHARC` GI cache, ray-traced glossy reflections, volumetric god-rays, `5×5` SVGF + `prevViewProj` motion reprojection, GPU auto-exposure, cinematic post, and automatic `.glb` skeletal `BLAS` refitting in one frame loop |
| D-024 | Rename `monorok-jolt` to `monorok-physics` (`PhysicsWorld`) + Monorok v6.0 Hardened Zero-Alloc Pipeline, SIGGRAPH Optical Leap & Signature Identity Suite | Decided | Establishes `monorok-physics` as the long-term expandable simulation crate (`PhysicsWorld`, preserving `JoltWorld` compatibility alias), eliminates all per-frame Vulkan allocations via a `FRAMES_IN_FLIGHT = 2` ring + pure `DEVICE_LOCAL` GDDR7 VRAM buffers + `VK_GEOMETRY_OPAQUE_BIT_KHR` + `16×16` UI tile binning + 256-bin histogram auto-exposure, surpasses UE5 Lumen/Substrate with Light-Space Caustic Photon Splatting + 5-cascade Jittered `SHARC` + Spatiotemporal `ReSTIR GI` + `ReBLUR` virtual-point reflections + Cauchy dispersion + Belcour-Barla Airy thin-film iridescence, and gives Monorok an unmistakable identity via 4 stylized RT resolve modes (`ArtStyleMode`) and live physics-coupled water ripples & snow tracks (`SurfaceInteractionStamp`) |
| D-025 | Raylib-inspired idiomatic Safe Rust 2D/3D ergonomics (`Canvas2D`, `Camera2D`, `CameraRig3D`, `ProceduralImage`, parametric `RuntimeMeshAsset`, edge-triggered input) + 14 paired `examples/` | Decided | Boils down repetitive 2D/3D boilerplate across active games into cohesive zero-dependency primitives while keeping the core streamlined; adds closure-scoped `Canvas2D::with_camera`, 5-mode `CameraRig3D`, `key_just_pressed`/`wasd_or_arrows_2d`, and a Pure-2D GPU fast-path bypassing 3D RT/GI dispatches when `instances.is_empty()` |
| D-026 | Deep engine consolidation (`v6.5`): single-source render enums in `monorok-core`, unified `WindowHostControl` + `AudioHostQueue` host driver, zero-CPU-alloc frame submission, `vk_common`, and `PhysicsWorld` promotion | Decided | Eliminates duplicate enum definitions (`ArtStyleMode`, `DisplayTonemap`, `WeatherMode`), shares identical window & audio command queues between `Game` (`EngineContext`) and `Plugin` (`AppBuilder`), reuses persistent CPU scratch buffers in `WindowedPersistentGpuCache` and `LiveAudioBridge` (`0` steady-state CPU or GPU heap allocations per frame), decouples `VulkanRenderer` onto `vk_common`, and hosts `PhysicsWorld` directly in `World` (`ctx.physics_mut()` / `ctx.spawn_pbr_rigid_body`) |
| D-027 | `Monorok v7.0` 3-Pillar Architecture Upgrade: (1) Zero-alloc flat-slice `PhysicsWorld` + incremental fat-AABB BVH + XPBD 6-DOF joints; (2) In-place `resize_attachments` + rigid/skinned GPU motion vectors + two-pass Temporal-First À-Trous SVGF; (3) Modular `monorok-math`, `monorok-2d`, and `monorok-codecs` crate split | Decided | Eliminates all `BTreeMap`/`BTreeSet` churn on the physics hot path, adds `O(N)` incremental fat-AABB refits + zero-alloc BVH visitors + oriented CCD + multi-point compound/NGS + velocity-level 6-DOF XPBD joints, avoids `BLAS`/atlas/PSO rebuilds on `WM_SIZE` resize, computes exact object (`prev_transform_3x4`) and skeletal (`prevPosition`) motion vectors for `ReSTIR GI` and `SVGF`, upgrades denoising to Temporal-First (`gHistoryOut`) + `13×13` multi-scale À-Trous wavelets (`csSvgfAtrousWavelet` + `csSvgfTemporalAndCinematicPost`), prunes superseded `VulkanPersistentRtScene`, and extracts pure `monorok-math`, `monorok-2d`, and `monorok-codecs` crates with `100%` backwards-compatible `monorok` facade re-exports |
| D-028 | `Monorok v8.0` 6-Track Engine-Wide Architecture & Silicon Parity Upgrade | Decided | Addresses all remaining runtime, SIMD, GPU, scripting, physics, streaming, and editor bottlenecks in 100% `std`-only Safe Rust: (1) Safe 4-wide `#[repr(C, align(16))]` SoA SIMD (`F32x4`, `Vec3x4`, `Quatx4`) across math, pose blending, and 4-voice audio biquad filtering; (2) `O(1)` swap-remove `SparseSet`s with `64`-bit presence bitsets, `64`-way bitmask joins, SoA `ArchetypeStorage`, `TaskGraph` `ParallelWaveSchedule`, inline `CommandBuffer` ops, and full custom-component PIE `WorldSnapshot`s; (3) Register-based Luau bytecode VM (`BytecodeChunk` + `HostBuiltinId` + reusable `reg_stack`) and hybrid `LuauTable` (`Vec` + `BTreeMap`); (4) Zero-alloc parallel `JobPool` physics island slices + 4-point Sutherland-Hodgman clipped GJK/EPA hull manifolds + angular CCD; (5) GPU compute skinning (`csSkinVertices`), `Visibility64Sample`/Reverse-Z `Hi-Z` pyramid (`csDownsampleHiZMip`), hardware `BC7` `2D_ARRAY` bindless textures, and full DirectX 12 Ultimate `Dx12Renderer` (`DXR 1.1` `shaders/dx12_rt.slang` + `Dx12PersistentGpuCache`); (6) Hitch-free `AsyncWorldStreamingPipeline` (`JobPool` LZ4 `.mrkpak` + budgeted upload ring) and Studio GPU `Visibility64Sample` picking + `Canvas2D` 3D gizmos/flamebars |
| D-029 | `Monorok v9.0` Live Host Silicon Routing, Non-RT `Modern` GPU Rasterizer, In-Window `F12` Studio Overlay & Direct GPU Terrain/Foliage | Decided | Wires all v8.0 capabilities into the default `Engine::run_windowed` & `Engine::run_app_windowed` runtime and delivers 4 horizon upgrades: (1) Live `WindowBackendPreference` (`Auto`/`Vulkan13`/`Dx12Ultimate` + `MONOROK_BACKEND`), default in-VRAM GPU compute skinning + `BC7` `2D_ARRAY` residency, and multi-core `JobPool` `ParallelWaveSchedule` + `sync_physics_world_step_parallel` stepping; (2) Zero-RT-extension Vulkan 1.3 GPU compute `Visibility64` + Reverse-Z `Hi-Z` + GGX PBR + AgX rasterizer (`VulkanModernRasterPipeline` + `shaders/modern_vis64_pbr_raster.slang`) replacing CPU software fallback on non-RT GPUs; (3) Live in-game `F12` `LiveInspectorOverlay` (click-to-pick `ViewportRay`, `W`/`E`/`R` 3D gizmo ray-dragging, `F11`/`F9` `PIE` `WorldSnapshot` rollback, and 60-sample CPU flamebar HUD) + automatic windowed `DirectoryWatcher` `.slang`/`.luau`/`.mrks` hot-reloading; (4) Direct GPU `RuntimeTerrainDesc` + wind-sheared `RuntimeFoliageLayerDesc` (`prev_transform_3x4` wind motion vectors) with `0` per-blade ECS entity overhead |
| D-030 | `Monorok v10.0` `16×16` Tile-Binned SIMT `Modern` Rasterizer, Zero-Alloc DX12U 2-Frame Ring + GPU UI/MSDF, SIMD Frustum Culling + Auto Mesh LOD + 3D VFX, and Zero-Alloc AI Solvers | Decided | Completes the 4 next-horizon silicon & CPU efficiency pillars while keeping `game-bastion.exe <= 2.00 MiB` (`BUD-001`) via `DynGame` host de-monomorphization: (1) Upgrades `VulkanModernRasterPipeline` (`shaders/modern_vis64_pbr_raster.slang`) from 1-thread-per-triangle atomic scanlines to a 2-stage `16×16` tile-binned 256-lane SIMT rasterizer (`sModernTriBatch[32]` LDS batching + register-resident Reverse-Z `1/z` winner selection, `0` global depth atomics) with sparse `8192×8192` PBR / `1024×1024` `ui_atlas` and incremental `append_meshes`; (2) Eliminates all per-frame DX12 resource allocations via a persistent `DX12_FRAMES_IN_FLIGHT = 2` mapped `UPLOAD` arena + `DEFAULT` `TLAS`/scratch ring, adds `resize_attachments`, `append_meshes`, `.mrkpso` DXIL disk cache, SM 6.6 `shaders/dx12_ui_composite.slang` GPU UI/MSDF compositor, and direct VRAM `IDXGISwapChain3` copy; (3) Wires 4-wide SIMD perspective frustum culling (`cull_spheres_perspective_simd4`), automatic vertex-clustered `RuntimeMeshAsset` LOD chains, and zero-ECS-entity 3D velocity-stretched GPU VFX billboard emitters (`RuntimeVfxEmitterDesc`) across Vulkan RT, Vulkan `Modern`, and DX12U; (4) Eliminates all per-tick AI heap allocations via generation-stamped `NavMesh::find_path_into` (`NavPathScratch`, `O(visited)` A* + `SSFA`) and persistent `1,024`-bucket linked-cell `CrowdSimulator` (`AI-001` `68.44 µs` for 64 agents) |
| D-031 | `Monorok v11.0` Cold-Crate Binary Headroom & Parallel Narrowphase, `Modern` Temporal `Hi-Z` Occlusion + Batch Skinning, Full DX12U Feature Parity, Albedo-Demodulated SVGF + Indoor GI, and Zero-Stall Ring GPU Telemetry | Decided | Advances all 5 runtime/silicon quality and headroom fronts: (1) Applies `[profile.release.package]` `opt-level = "s"` to cold editor/codec/showcase crates while keeping all hot runtime/math/ECS/physics/AI/audio/render/RHI crates at `opt-level = 3` (shrinking `game-bastion.exe` to `1,928,192` B, `165 KiB` under `BUD-001`), and parallelizes `PhysicsWorld` narrowphase manifold generation (`collect_manifolds(pool)`) + lock-free stack-grouped `split_at_mut` worker island solving (`0` `Vec`/`Mutex` substep allocations, bit-exact `DET-004`); (2) Upgrades `VulkanModernRasterPipeline` with conservative temporal Reverse-Z `Hi-Z` GPU triangle occlusion culling (`gHiZMip1`), intra-frame `sTileMinDepthBits` LDS early-out, zero-readback `csSkinModernVerticesBatch` GPU skinning, and sky/cloud/`.ppe` parity; (3) Completes `Dx12Renderer` (`shaders/dx12_rt.slang`, `shaders/dx12_ui_composite.slang`) with `256`-tile PBR/4-layer splat & `16`-tile `ui_atlas` streaming, textured/rotated/UV-turned/additive 2D sprites, in-command-list DXR 1.1 deformable `BLAS` refits, and sky/`.ppe` parity, alongside Vulkan SVGF albedo demodulation, `16×` anisotropic `1024px` `2D_ARRAY`, sky-occluded + punctual indoor GI, and calibrated dark eye adaptation; (4) Adds zero-stall `N - 2` per-ring-slot `VkQueryPool` pass timestamps (`GpuFrameTimings`) wired into `Profiler::ingest_gpu_timings` and the live `F12` `LiveInspectorOverlay` HUD |
| D-032 | `Monorok v12.0` GPU-Driven 64-Tri Meshlet Cluster Culling (`Modern`), `FSR 1.0 EASU+RCAS` Upscaler + DX12U `SVGF` & Timestamps, Zero-Stall Inline Mesh/`BLAS`/`BC7` Streaming Ring, and Hierarchical ECS + Persistent Manifolds + Editable `F12` HUD | Decided | Eliminates the remaining CPU-side expansion, native-4K shading, runtime streaming-stall, and live-editing bottlenecks across all 28 `std`-only crates (`1,979,392` B `BUD-001`): (1) Replaces CPU `O(triangles)` expansion on `VulkanModernRasterPipeline` with `O(instances)` `ModernMeshletJob` emission (`MAX_MODERN_MESHLET_JOBS = 65,536`, `4.19M` triangle capacity) + `[numthreads(64,1,1)]` GPU frustum & temporal Reverse-Z `Hi-Z` bounding-sphere meshlet culling (`readback_culled_meshlets()`); (2) Adds GPU `shaders/temporal_upscale_fsr.slang` (`csFsrEasuRcasUpscale` 12-tap `EASU` + 5-tap `RCAS`, `set_render_scale` `0.50..=1.0` across `VulkanRenderer` & `VulkanModernRasterPipeline`) and upgrades `Dx12Renderer` (`shaders/dx12_rt.slang`) with motion-vector temporal `SVGF` (`gHistoryIn`/`gHistoryOut`) + shared-memory `3×3` depth-edge-stopping spatial `SVGF` and per-ring-slot `ID3D12QueryHeap` pass timestamps; (3) Eliminates `vkQueueWaitIdle` stalls during open-world `append_meshes` by recording `cmd_copy_buffer` + `cmd_build_as` inline inside the active frame command buffer with `N - 2` timeline-semaphore staging/scratch retirement, paired with persistent `VulkanBc7MaterialArray` (`VK_FORMAT_BC7_UNORM_BLOCK` `2D_ARRAY`) + per-frame byte-budgeted texture streaming; (4) Adds `LocalTransform` + zero-allocation topological `HierarchyPropagateSystem`, local-space persistent contact manifold anchor reprojection (`persistent_manifold_hits`), and `Ctrl+Z`/`Ctrl+Y` undo/redo, `[`/`]` live property scrubbing, and `Ctrl+S` `.mrks` export in the `F12` `LiveInspectorOverlay` HUD |
| D-033 | `Monorok v13.0` DX12U `DEFAULT` VRAM + `FSR` + Zero-Stall Streaming Parity, GPU `vkCmdDispatchIndirect` + Two-Phase `Hi-Z` Occlusion, Persistent `65K` GPU Compute VFX (`Hi-Z`/`G-Buffer` Collisions + `SHARC` GI), and `FootIkRig` + Active Ragdoll Blend + 1-Pixel GPU `F12` Picking + Compact Rollback + `< 64 KiB` Streaming Audio | Decided | Closes the remaining silicon-parity, GPU-indirect culling, GPU-autonomous particle, and character/editor/netcode/audio fidelity gaps while holding `game-bastion.exe` at `2,072,064` B (`2,023.5 KiB <= 2.00 MiB` `BUD-001`): (1) Migrates `Dx12Renderer` static vertex/index/material buffers from PCIe `UPLOAD` to GDDR7 `D3D12_HEAP_TYPE_DEFAULT` VRAM, adds zero-stall inline `append_meshes` (`CopyBufferRegion` + `BuildRaytracingAccelerationStructure` with `N - 2` fence retirement, `0` `wait_idle`), wires `DXGI_FORMAT_BC7_UNORM` `2D_ARRAY` (`t8`, `s0`) + byte-budgeted streaming (`set_streaming_upload_budget_bytes`), and adds DXIL `csFsrEasuRcasUpscale` (`set_render_scale` `0.50..=1.0`); (2) Upgrades `VulkanModernRasterPipeline` with `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT` `vkCmdDispatchIndirect` compaction (`csFinalizeProjectedTriIndirectArgs`, `0` empty raster workgroups) and **Two-Phase `Hi-Z` Meshlet Occlusion Culling** (`Phase 1` visible raster -> `csRefreshModernHiZMip1FromBestDepth` -> `Phase 2` `csRetestPhase2DisoccludedMeshlets` + `csRasterDepthPrepassPhase2`, `readback_phase2_rescued_meshlets()`) eliminating 1-frame camera-turn disocclusion popping; (3) Adds persistent `DEVICE_LOCAL` `65,536`-particle `VulkanGpuVfxPool` (`shaders/vfx_particles.slang`, `GpuVfxEmitterCmd`) with deterministic ring-slice spawning, `Hi-Z` (`Modern`) & `G-Buffer` surface-normal (`HighEnd`) depth collisions, `65,536`-cell `SHARC` GI bounce lighting, and `16×16` tile-binned soft-particle compositing; (4) Adds terrain-aware `FootIkRig` + `Ragdoll::drive_toward_world_targets` / `blend_pose_with_ragdoll`, 1-pixel GPU `F12` cursor picking (`pick_selection_id_at_px` / `read_gbuffer_hit_at_px`) + `Shift+Click` multi-selection + `Ctrl+D` live entity duplication, dynamic-only `PhysicsSnapshot` `RollbackSession`, and `< 64 KiB` (`32 KiB`) Hermite-resampled `StreamingAudioTrack` |
| D-034 | `Monorok v14.0` Architecture Consolidation, Full CPU/SIMD8/GPU Bottleneck Elimination, High-Impact Simulation/Rendering Expansion, and 5 Industry-First Monorok Primitives | Decided | Delivers all 4 v14.0 engineering tracks while shrinking `game-bastion.exe` to **`2,062,336` B (`2,014.0 KiB <= 2.00 MiB` `BUD-001`)**: (1) Unifies Vulkan/DX12 frame preparation (`frame_prep::PreparedFramePacket`), deduplicates `.slang` structs/math into `shaders/modules/*.slang` with `.mrkpso` module include hashing, adds `CustomGpuComputePassDesc`, and wires dynamic macOS `Metal.framework`/`libobjc` FFI; (2) Eliminates CPU/GPU bottlenecks via `PersistentJobPool` (`0` per-frame thread spawns), 8-wide 256-bit Safe SIMD (`F32x8`/`Vec3x8`), `O(1)` generation-stamped physics warm-start hash + island graph coloring, non-blocking `try_lock` amortized audio, `LuauTable::int_map` + fast numeric VM opcodes, `16×9×24` 3D Clustered Light Grid (`csBuildClusteredLightGrid`), 4-candidate GI RIS, `8×8` tile-coherent branching, single-call batched multi-rig `BLAS` refits, `0`-call steady-state cached descriptors, dedicated Vulkan `AsyncCompute`/`Transfer` queues, and `monorok-cli bench --gpu` (`4.566 ms` HighEnd / `0.739 ms` Modern with 32 lights on RTX 5070 Ti); (3) Adds 4-cascade `VSM` shadows, GPU `DBuffer` decals, temporal `80×45×48` froxel volumetric fog, GPU compute `BC1`/`BC7`/`BC6H` compression, DX12U `ExecuteIndirect` Two-Phase `Hi-Z` + `65K` GPU VFX parity, `XPBD` `ClothPatch` & coupled `RopeChain`, 3D Voronoï convex fracture, `F32x8` `MotionMatchingDatabase` + `LedgeMantleIkRig`, `.mrkvid` `YCoCg420` video streaming, and multi-script UTF-8 `DynamicMsdfFontAtlas`; (4) Introduces 5 industry-first primitives: Causal Time-Branching `MultiverseEngine` + `ForesightTacticalPlanner`, always-on `< 512 KiB` `.mrkflight` `HolographicFlightRecorder` + `FlightScrubber`, Single-`TLAS` Unified Wave-Physics Field (`shaders/wave_field_probes.slang`), "One-Truth" `PhysicalSubstance` SI material tensor, and `PerceptualLodScheduler` |
| D-035 | `Monorok v15.0` Second-Wave 8 Industry-First Monorok Primitives + `opt-level = "z"` Cold-Crate Binary Density (`1,891.0 KiB` `BUD-001`) | Decided | Pushes Monorok's pure-value simulation time, unified `TLAS`/`SHARC`/`PhysicalSubstance` continuum, and zero-bloat architecture into 8 additional industry-first primitives while shrinking `game-bastion.exe` by `123 KiB` to **`1,936,384` B (`1,891.0 KiB <= 2.00 MiB` `BUD-001`)**: (1) `TemporalHotReloadSession` ("Bret Victor" live-code historical input re-projection, Old-vs-New 3D trajectory ribbons & causal `T_now` splicing); (2) `EntropySharcGrid` + `shaders/entropy_sharc.slang` (`65,536`-cell thermodynamic-structural-optical continuum coupling homologous Young's modulus softening, sub-DBTT cryogenic embrittlement, Biot-number thermal-shock Voronoï shatter, quench steam VFX, and Draper-point Planck `SHARC` GI); (3) `InverseTimelineSolver` (zero-gradient Halton + parallel Nelder-Mead stencil optimizer solving discontinuous 6-DOF bounce & Voronoï shrapnel choreography); (4) `CounterfactualMinimizer` + `monorok-cli minimize-flight` (parallel Zeller `ddmin` isolating 1-minimal causal entity & input witnesses from `.mrkflight` capsules); (5) `InvariantSwarmProver` + `monorok-cli prove-scene` (`65,536`-bit AFL novelty-guided swarm prover emitting `.mrkflight` counterexamples); (6) `CausalIslandRollbackSession` (`PhysicsWorld::fork_causal_subgraph` + `splice_causal_subgraph` re-simulating `< 5%` of 200+ body open worlds with bit-identical convergence); (7) `SparseBrickCsgVolume` + `shaders/sparse_brick_csg.slang` (`LiveProceduralBlas` dirty `8³` Surface-Nets CSG coupling GPU `BLAS`, `TriMesh` physics, and breached acoustic/`NavMesh` apertures); and (8) `CausalWaveBus` (finite-velocity wavefronts, 3D Doppler, and stationary-phase Huygens Supersonic Mach Cones) |
| D-036 | `Monorok v16.0` Horizon-3 8 Industry-First Monorok Primitives (21 Total Unconceived Primitives) | Decided | Completes the Horizon-3 composition of subjective epistemology, Maxwell EM spectrum physics, neuromuscular `MPC`, transient `NLOS` optics, aeroacoustic synthesis, `Q16.16` GPU/CPU lockstep compute, evolutionary level compilation, and homomorphic save algebra: (1) `EpistemicBeliefWorld` (`< 4 KiB` subjective belief snapshots, KL-surprise stealth detection, and `StaleMemoryGhost` viewport materialization); (2) `DiegeticSpectrumField` + `shaders/spectrum_transport.slang` (Maxwell conductor skin-depth Faraday cages, dielectric moisture loss, radio static SNR, and CSG breach diffraction); (3) `PredictiveMotorCortex` (parallel `LIPM` + Coulomb friction-cone + flywheel-arm `MPC` synthesizing snow stride shortening, heavy-load spine counterbalance, and injured-leg limping with `0` mocap clips); (4) `ConfocalNlosScanner` + `evaluate_tof_gated_radiance` + `shaders/tof_nlos_lidar.slang` (femto-photography time-gating, relativistic Doppler shift, and around-the-corner confocal `NLOS` backprojection); (5) `AeroAcousticSynth` (zero-alloc Strouhal blade/maul vortex whistling & Rossiter/Helmholtz cracked-doorway howling); (6) `IsomorphicComputeField` + `shaders/isomorphic_q16_field.slang` (IEEE-754-free 32-bit `Q16.16` `q16_mul_exact32` lockstep smoke/fire/gas simulation); (7) `AdversarialSceneCompiler` + `monorok-cli compile-encounter` (evolutionary `NavMesh`/sightline `.mrks` stealth encounter compiler); and (8) `LandmarkSaveJournal` (`< 8 KiB` `StableId` landmark-relative `.mrksave` algebra surviving room relocation, `90°` rotations, and furniture changes) |
| D-037 | `Monorok v17.0` Horizon-4 8 Industry-First Monorok Primitives (29 Total Unconceived Primitives) | Decided | Extends Monorok's unified SI/causal architecture across architectural collapse, solid-borne seismology, retinal psychophysics, Kirchhoff power networks, metallurgical surface biography, stratified chemosensory plumes, pre-cognitive streaming, and self-healing ACID simulation ticks: (1) `StructuralEquilibriumGraph` (`PHY-014` Eurocode-3 fire-softened Euler column buckling & progressive domino collapse); (2) `LithicWaveNetwork` (`AUD-015`, `AI-008` `4 Z_1 Z_2 / (Z_1 + Z_2)^2` impedance-matched P-wave propagation & 3-sensor TDOA footstep triangulation); (3) `PerceptualSalienceCortex` (`AI-009`, `REN-H15` Weber-Fechner camouflage, peripheral magnocellular motion energy, and `> 50,000 nit` Cook-Torrance GGX `300 m` scope glint); (4) `KirchhoffGridSolver` (`PHY-015` `G * v = i` nodal grid, supercapacitor brownouts, `EntropySHARC` $I^2 R$ Joule heating, arc VFX, and $I^2 t$ breakers); (5) `ChronoSurfaceHistory` (`REN-H16` `16 B` metallurgical biography evolving straw/violet/blue temper-oxide `thin_film_nm`, mill scale, and Archard wear); (6) `ChemosensoryPlumeField` + `shaders/chemosensory_plume.slang` (`AI-010`, `PHY-016` 3-layer `Q16.16` heavy toxin, upwind scent, ceiling smoke, and sealed-vault `O2` fire starvation); (7) `SpeculativeSectorStreamer` (`AST-010`, `REN-M11` parallel 6-branch T-junction `SectorCoord` & `VSM` page prefetch); and (8) `TransactionalTickSandbox` (`RES-003` atomic `T -> T - 1` `NaN`/blowup rollback, `FaultDomainId` quarantine, `< 128 KiB` `.mrkflight` capsule, and same-frame re-commit) |
| D-038 | `monorok-sim` domain simulator crate split & 73 First-Principles Engine Primitives through Wave `v21.0` (`#66`–`#73`) | Decided | Extracts deterministic domain physics simulators (`EntropySharcGrid`, `KirchhoffGridSolver`, `PhaseChangeContinuum`, `SymplecticOrbitalPropagator`, `ExternalBallisticsSolver6Dof`, `DetonationBlastWaveField`, `MarshallPalmerRainSpectrum`, `FeistelStarField`, and sibling continuum modules) out of `monorok-core` into `L1` `monorok-sim` so `monorok-core` stays a minimal `L0` foundation, while completing Waves `v18.0`–`v21.0` (`73` primitives total, adding external 6-DOF ballistics, supersonic crack/boom wavefronts, ballistic intercept envelopes, detonation blast waves, Marshall-Palmer rain spectra, pluvial canopy hydrology, synoptic weather fronts, and cryogenic surface glazing) |
| D-039 | `ImmediateUi` 4-layer immediate-mode GUI (`monorok-ui::immediate`, `UI-002`) & `CreatorEditor` (`monorok-cli editor`, `monorok_ui_game_editor`, `TOOL-009`) | Decided | Pairs the retained Flexbox `UiTree` with a borrow-free 4-layer scissor-clipped immediate-mode GUI (`AreaSplitLayout`, math-evaluating `DragValue` scrubbers with atomic Undo coalescing, `Shift+A` radial pie menus, `F3` fuzzy command palette, and `ImmediateUi::node_canvas` Bezier node graphs) powering `CreatorEditor` (modal `G/R/S` + `X/Y/Z` transforms, 3D gizmos, 64-step Undo/Redo, and `< 0.3 ms` `F5` Play-In-Editor) grounded in [docs/IMMEDIATE_UI_AND_EDITOR_HCI.md](docs/IMMEDIATE_UI_AND_EDITOR_HCI.md) |
| D-040 | [ADR 0001](docs/decisions/0001-dip-layering-and-release-dist.md) 7-layer DIP Kahn-DAG (`L0`–`L6`), `[profile.release-dist]` `BUD-001`, and Parnas modularization of physics/Vulkan/DX12/render | Decided | Codifies and mechanically enforces the 7-layer DIP crate DAG (`dep_layer <= pkg_layer` + Kahn topological-sort acyclicity across all 29 crates in `monorok-cli`); preserves `[profile.release] panic = "unwind"` for library embedders while introducing `[profile.release-dist]` (`panic = "abort"`, holding `game-bastion.exe` at `1,803.5 KiB <= 2,048 KiB` `BUD-001` with `244.5 KiB` headroom); and modularizes `monorok-physics`, `monorok-rhi-vk`, `monorok-rhi-dx12`, and `monorok-render` along David Parnas information-hiding boundaries (`0` open Blocker/High audit findings, `19/19` non-equivalent mutants killed) |

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Scope creep delays v1 | Engine never ships a complete game | Anchor every milestone to `game-bastion` and strict M0–M4 exit criteria |
| Rust compile times slow gameplay iteration | Developer friction | Zero-bloat core crates (~1s incremental check), Luau hot reload, `.mrk` hot reload |
| Hardware diversity (older GPUs vs RTX/RDNA3+) | Crashes or narrow audience | `DeviceCapabilities` + `RenderTier::resolve()` automatic tier fallback (`REN-001`) |
| Cross-platform replay drift | Broken replays / lockstep desync | Canonical `BTreeMap`/sorted arenas, quantized inputs, FNV-64 per-tick CI checks (`DET`) |
| Audio/GPU driver resets in the wild | Player crashes | Endpoint hot-swap (`AUD-008`) & GPU device-lost breadcrumb diagnostics (`RES-001`) |

---

## 10. Open questions

| ID | Question | Status / Recommendation |
|---|---|---|
| Q-01 | First flagship game genre & scope (`game-bastion` 3D action vertical slice vs 2D/stylized)? | **Resolved (`D-014`)**: Replace **Bevy + Bevy Solari + Avian** across Sam's existing in-development Rust games (3D hardware ray-traced lighting + full 6-DOF rigid-body/character physics) |
| Q-02 | Primary early audience (indie/modders vs Unity C# migrants)? | **Resolved (`D-015`)**: Developers seeking a modern, independent alternative to **Bevy** (zero crate-churn Rust), **Unreal** (AAA meshlet/RTGI fidelity without EULA/C++ weight), **Unity** (clean Inspector/Prefab workflow + schema-generated C# bindings `SCR-013`), and **Godot** (tiny single-binary workflow + `.mrks` text scenes + fast typed `Luau` scaling to high-end 3D) |
| Q-03 | Minimum supported GPU for v1 games? | **Mitigated by `D-010`/`D-013`**: `HighEnd` targets DX12U/VK1.3 RT, while `Modern`/`Lite` support older GPUs automatically |
| Q-04 | Which native FFI backend wires real OS swapchain first in M0: DX12 or Vulkan 1.3? | **Resolved (`v0.4`)**: **Both Vulkan 1.3 (`vulkan-1.dll`) and DirectX 12 Ultimate (`dxgi.dll` + `d3d12.dll`)** dynamically bind physical GPUs, query RT/MeshShader/VRS tiers, and present live Win32 `HWND` swapchains with zero SDK link-time dependencies |
| Q-05 | Final engine distribution licence? | **Resolved (`D-016`)**: Dual permissive `MIT OR Apache-2.0` across the workspace, verified by `deny.toml` |
| Q-06 | Team size & weekly engineering budget? | Open — solo-founder friendly architecture with milestone-gated scope |
| Q-07 | Engine name? | **Resolved (`D-013`)**: **Monorok** (`monorok-*`) |
| Q-08 | Lua 5.4, LuaJIT, or Luau? | **Resolved (`D-017`)**: **Luau** (`LuauVm` + `.d.luau` codegen) paired with schema-generated C# `extern "C"` (`CSharpNativeApiTable`) and `WIT` bindings |
| Q-09 | Are planetary / >10 km worlds needed (`MATH-003`)? | **Resolved (`D-018`)**: Supported via `World::world_positions_64` (`WorldPos64`) + `RenderExtractPacket::extract_camera_relative` (`< 0.1 mm` precision at `1,000 km`) |
| Q-10 | UI architecture (`UI-001`, `UI-002`): immediate vs retained? | **Resolved (`D-018`, `D-039`)**: Dual UI stack — retained Flexbox `UiTree` (`AccessKit`-compatible semantics + 3-channel Chlumsky `MSDF` text) for declarative game HUDs, paired with borrow-free 4-layer `monorok-ui::immediate::ImmediateUi` for `CreatorEditor` (`monorok-cli editor`), live overlays, and interactive tool panels |
| Q-11 | Coordinate convention? | **Resolved (`D-013`)**: Right-handed, +Y up, -Z forward, metres, Reverse-Z `[1, 0]` |
| Q-12 | Reference benchmark hardware specification? | **Resolved (`D-019`)**: Windows 11 x64 + **NVIDIA GeForce RTX 5070 Ti** (16 GiB VRAM) validating `BUD-001`..`BUD-009`, Vulkan 1.3 RT, and DXR 1.1 |
