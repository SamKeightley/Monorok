# Monorok Engine: Specification

| | |
|---|---|
| Status | v21.0 (`0.21.0`) — 29 workspace crates, 73 First-Principles Engine Primitives (`v14.0`–`v21.0`), `ImmediateUi` & `CreatorEditor`, 7-Layer DIP Kahn-DAG & `[profile.release-dist]` ([ADR 0001](docs/decisions/0001-dip-layering-and-release-dist.md)) |
| Owner | Sam |
| Created | 2026-11-11 |
| Updated | 2026-12-26 |
| Companion document | [DESIGN.md](DESIGN.md) (the reasoning behind these requirements) |

---

## 0. About this specification

### 0.1 Purpose

This document turns the design into numbered, testable requirements. Each requirement can be checked off, linked from code and tests, and changed through the change log.

### 0.2 Conventions

- **MUST** means required. **SHOULD** means strongly recommended; skipping it needs a recorded reason. **MAY** means optional.
- Each requirement has a stable ID: a module prefix and a number (for example `ENT-004`). IDs are never reused. A removed requirement is marked *Withdrawn*, not deleted.
- **Milestone** says when a requirement must be met: `M0` to `M4` (section 6), or `Later`.
- References to `D-xxx` (decisions) and `Q-xx` (open questions) point to DESIGN.md sections 8 and 10.
- Requirements that depend on an unanswered question are marked **(depends on Q-xx)**.
- Numbers marked *provisional* are first estimates. They are re-baselined after M1, once there is something real to measure.

### 0.3 Document status

This living specification (`v21.0` / `0.21.0`) governs the **29-crate** **Monorok** workspace (`D-013`..`D-040`): deterministic simulation invariants (`DET`), render extraction, GPU-driven visibility buffers, and ray-traced global illumination (`REN`), 6-DOF physics, ballistics, and structural continuum (`PHY`), skeletal animation and neuromuscular IK (`ANIM`), versioned scenes, prefabs, and homomorphic saves (`SER`), spatial audio DSP and solid seismology (`AUD`), input contexts (`INP`), retained and immediate-mode UI (`UI-001`, `UI-002`), creator tooling (`TOOL-009`), self-healing ACID resilience (`RES`), accessibility/localization (`A11Y`), and **73 first-principles engine primitives** (`v14.0`–`v21.0`).

---

## 1. Scope

### 1.1 In scope for v1

- A Rust engine runtime (`monorok`) targeting Windows x64 first, with portable hardware abstraction traits (`monorok-rhi`, `monorok-platform`) ready for Vulkan/Linux and Metal/macOS.
- Games written either in a first-class scripting language (Luau/Lua first, `D-003`) or directly against the lifetime-free Rust facade (`monorok::prelude::*`).
- A renderer delivered in three compile-time and capability-aware tiers (`Lite`, `Modern`, `HighEnd`), built up over milestones M1 to M4.
- An offline asset cooker (`.mrk` zero-parse format) and a command-line project tool.
- An editor built with the engine's own UI and reflection system (milestone M3).

### 1.2 Out of scope for v1

Consoles, web, mobile, full Linux/macOS shipping certification, built-in authoritative netcode transports (note: deterministic lockstep/replay primitives *are* provided via `monorok-replay`), and a content marketplace. Platform code is structured so new OS targets require no changes above `monorok-platform` and `monorok-rhi-*` (`PLAT-007`).

---

## 2. Global requirements

### 2.1 General (GEN)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| GEN-001 | Engine code is Rust, built with the stable toolchain. The toolchain configuration is pinned in `rust-toolchain.toml`. | MUST | M0 |
| GEN-002 | `unsafe` code is strictly confined to audited HAL and platform crates (`monorok-platform`, `monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-rhi-metal`). Every `unsafe` block has a `// SAFETY:` comment enforced by `clippy::undocumented_unsafe_blocks = "deny"` and `#![deny(unsafe_op_in_unsafe_fn)]`. All other crates enforce `#![forbid(unsafe_code)]`. | MUST | M0 |
| GEN-003 | Every third-party dependency is recorded in the dependency register (Appendix B) with its licence, purpose, and the engine interface that wraps it. | MUST | M0 |
| GEN-004 | Runtime dependencies use permissive licences only (MIT, Apache 2.0, BSD, zlib, Unicode-3.0, or equivalent). CI enforces this with `cargo-deny` (`deny.toml`). | MUST | M0 |
| GEN-005 | The engine contains no code copied, translated or ported from Unreal Engine. Code ported from permissively licensed sources (O3DE, Bevy, Jolt Physics and others) keeps its licence notices and is listed in Appendix B. | MUST | M0 |
| GEN-006 | Every major subsystem (`physics`, `audio`, `render`, `assets`, `scripting`, `replay`, and GPU backends) is behind a Cargo feature on the public `monorok` facade. Disabling a feature removes its code from the final binary. | MUST | M1 |
| GEN-007 | CI records, for every commit: release binary size, clean build time and incremental build time. A regression of more than 5% fails the build unless explicitly accepted. | MUST | M0 |
| GEN-008 | The core runtime, ECS systems, physics solver, and audio mixer make no general-purpose heap allocations per frame in steady state. Scratch buffers and per-frame linear arenas (`FrameArena`) are reused across frames. | MUST | M1 |
| GEN-009 | Public APIs have clear rustdoc documentation, `#[must_use]` annotations on pure constructors/getters, and runnable doctests for primary workflows. | MUST | M1 |
| GEN-010 | Error types implement `std::fmt::Display` and `std::error::Error`, stating what went wrong, where (file, line, entity, node, or asset), and how to fix it. Library crates never `unwrap()` recoverable runtime inputs. | MUST | M1 |
| GEN-011 | Logging is structured and levelled (`StructuredLogger` tagged by `SubsystemTag`). Levels below a configured threshold are filtered or compiled out of release builds. | MUST | M0 |
| GEN-012 | Simulation order, entity iteration order, physics contact order, and PRNG streams are deterministic (`DET-001`..`DET-004`). | MUST | M1 |
| GEN-013 | All workspace crates pass `cargo fmt --all -- --check` (`rustfmt.toml`) and `cargo clippy --workspace --all-targets --all-features -- -D warnings` (with `clippy::all` and `clippy::pedantic` workspace lints configured in `Cargo.toml`). | MUST | M0 |

### 2.2 Performance & Binary Budgets

These budgets ensure that "small and fast" remains concrete and continuously verified on every release against the locked Windows 11 x64 + **NVIDIA GeForce RTX 5070 Ti** reference desktop (`D-019`, resolving `Q-12`).

| ID | Budget | Target | Measured Baseline (`v21.0` Release, RTX 5070 Ti) | Milestone |
|---|---|---|---|---|
| BUD-001 | Release binary, minimal app / reference slice | ≤ 2 MB | **1,803.5 KiB (`1,846,784` B ≤ `2,048 KiB`, `244.5 KiB` headroom)** (`game-bastion.exe`, `[profile.release-dist]` with `opt-level = "z"`, `lto = "fat"`, `panic = "abort"`, all 29 crates + 6-scene HighEnd Showcase; `[profile.release]` retains `panic = "unwind"` per [ADR 0001](docs/decisions/0001-dip-layering-and-release-dist.md)) | M0 |
| BUD-002 | Release binary, Lite tier with scripting, excluding game assets | ≤ 5 MB | **1,803.5 KiB** (includes register `LuauVm` + Studio + all 29 crates via `[profile.release-dist]`) | M1 |
| BUD-003 | Release binary, Modern tier with scripting, audio and physics, excluding game assets | ≤ 15 MB | **1,803.5 KiB** (dynamic DX12U + Vulkan 1.3 RT/`Modern` + `65K` GPU VFX + WASAPI HALs across all 29 crates) | M2 |
| BUD-004 | Launch to first presented frame, minimal app | ≤ 500 ms | **< 15 ms** (headless startup + 60 ticks) | M0 |
| BUD-005 | Engine main-thread CPU time per frame, empty scene | ≤ 0.5 ms | **0.00392 ms (`3.92 µs`)** (`monorok-cli bench`) | M1 |
| BUD-006 | Script hot reload, from file save to new code running | ≤ 1 s | **< 1 ms** (`LuauVm::load_or_reload` + `TemporalHotReloadSession`; `0.18 µs` tick dispatch) | M1 |
| BUD-007 | Shader hot reload, from file save to new shader on screen | ≤ 2 s | **~330 ms** (`slangc` SPIR-V/DXIL compile; `0.01 ms` `.mrkpso` cached with transitive module hash) | M1 |
| BUD-008 | Render graph build and compile, typical frame of about 100 passes | ≤ 0.1 ms CPU | **0.0356 ms (`35.6 µs`)** (`monorok-cli bench`) | M2 |
| BUD-009 | Clean release build of the whole engine | To be baselined at M0, then held | **~29.4 s** (full 29-crate LTO `--release`; `~1.5 s` incremental check) | M0 |
| AI-001 | 64-agent `ORCA` crowd step + `NavMesh` A* + `SSFA` pathfinding | ≤ 0.5 ms CPU | **0.0617 ms (`61.7 µs`)** (`0` steady-state heap allocs, `monorok-cli bench`) | M2 |
| GPU-BENCH | 32-light Clustered `HighEnd` RT+GI+SVGF / `Modern` `Vis64+HiZ` GPU frame | ≤ 8.33 ms (`120 Hz`) | **`6.692 ms` (`HighEnd`) / `0.869 ms` (`Modern`)** (`monorok-cli bench --gpu`, RTX 5070 Ti) | M4 |

---

## 3. Architecture and crate layout

### 3.1 Layers

The seven layers (`L0`–`L6`) in [DESIGN.md](DESIGN.md) section 5 map directly to the 29 Cargo workspace crates via Dependency Inversion (the 4 audited HAL crates sit at `L2` over pure `L0`–`L1` contracts; [ADR 0001](docs/decisions/0001-dip-layering-and-release-dist.md)). A crate may depend only on crates in its own layer or below (`dep_layer <= pkg_layer`); `monorok-cli` enforces downward-only edges and global acyclicity via Kahn's topological sort across all 29 workspace members in CI.

### 3.2 Workspace layout (`monorok-*`, `D-013`)

```text
Monorok/
  Cargo.toml                  Workspace manifest (29 members), release/release-dist profiles & clippy lints
  rust-toolchain.toml         Pinned stable Rust toolchain + rustfmt + clippy (GEN-001)
  rustfmt.toml                Canonical formatting rules (GEN-013)
  deny.toml                   Permissive license & advisory policy (GEN-004)
  api/
    engine.schema.toml        Single source of truth for script bindings & docs (SCR-002)
    monorok.d.luau            Generated strict Luau autocomplete declarations (SCR-009)
    monorok_bindings.cs       Generated C# P/Invoke bindings for Unity/.NET migration (SCR-013)
    monorok.wit               Generated WebAssembly Component Model WIT interface (SCR-012)
  docs/
    SCRIPT_API.md             Generated script API reference documentation (SCR-002)
    decisions/                Architecture Decision Records (0001-dip-layering-and-release-dist.md)
  shaders/
    modules/*.slang           Shared Slang modules (q16_math.slang, shared_pod.slang, tonemap_agx.slang)
    common.slang              Shared CameraUniforms, GpuInstanceData & AgX tonemapping (SHD-004)
    visbuffer_cull.slang      GPU meshlet frustum & normal-cone compute culling (REN-M01)
    visbuffer_motion.slang    64-bit Visibility Buffer screen-space motion vectors (REN-M02, REN-008)
    hiz_downsample.slang      Conservative Reverse-Z Hi-Z mip pyramid builder (REN-M01)
    pbr_lighting.slang        Cook-Torrance GGX metallic-roughness PBR + AgX post (REN-M03)
    sky_post.slang            Rayleigh/Mie sky, height fog & AgX/ACES display mapping (REN-M07, REN-M08)
    dag_lod_select.slang      Crack-free monotonic Meshlet DAG LOD cut kernel (REN-H01)
    restir_di_gi.slang        Spatiotemporal ReSTIR DI/GI reservoir resampling kernel (REN-H02..H04)
    pbr_gi_post.slang         7-kernel zero-alloc HighEnd pipeline: Caustics, ReSTIR DI/GI, SHARC, Temporal-First Atrous SVGF & Post
    modern_vis64_pbr_raster.slang GPU 64-tri meshlet-culled + 16x16 tile-binned 256-lane SIMT Visibility64 + Hi-Z + GGX PBR rasterizer
    temporal_upscale_fsr.slang 12-tap EASU + 5-tap RCAS GPU dynamic-resolution upsampler (REN-M06)
    fsr_post_stack.slang      Post-processing stack (Dual-Kawase bloom, DoF, motion blur, 3D LUT)
    dx12_rt.slang             DirectX 12 Ultimate SM 6.6 DXR 1.1 inline RayQuery PBR/GI/shadows/volumetrics/AgX pass
    dx12_ui_composite.slang   DirectX 12 Ultimate SM 6.6 cooperative LDS UI quad/line/sprite & 3-channel MSDF compositor
    dx12_vfx_indirect.slang   DirectX 12 Ultimate ExecuteIndirect Two-Phase Hi-Z & 65K GPU VFX pass
    solari_rayquery.slang     Hardware VK_KHR_ray_query BLAS/TLAS inline RT Core visibility pass (REN-H06)
    solari_svgf_denoise.slang Spatiotemporal Variance-Guided Filtering (SVGF) à-trous denoiser (REN-H06)
    solari_fullscreen_rt.slang Multi-mesh hardware RT Core Cook-Torrance GGX PBR & shadow pass (REN-H06)
    dx12_dxr_rayquery.slang   Live DirectX 12 SM 6.5 DXIL + DXR 1.1 inline RayQuery pass (GPU-002)
    gpu_skinning.slang        Dual-buffer 4-bone linear-blend GPU skinning & motion vectors (ANIM-003)
    gpu_bcn_compress.slang    GPU compute BC1/BC7 Mode 6/BC6H_UF16 block compressor
    gpu_decals.slang          GPU DBuffer OBB decal projection pass
    vsm_shadow.slang          4-cascade 16K Virtual Shadow Map page rasterization pass (REN-M05)
    froxel_fog.slang          Temporal 80x45x48 3D froxel volumetric fog pass (REN-M08)
    vfx_particles.slang       Divergence-free 3D curl-noise GPU particle simulation (REN-M07)
    xray_particles_gpu.slang  GPU particle collision & X-ray diagnostic visualization kernel
    ui_msdf_composite.slang   GPU rounded/bordered UI quad & 3-channel MSDF text compositor (UI-001, TXT-002)
    terrain_foliage.slang     GPU clipmap terrain morphing, 4-layer splatting & wind foliage culling
    wave_field_probes.slang   Unified single-TLAS photometric, acoustic RT60 & radar probes (REN-H10)
    entropy_sharc.slang       Draper-point Planck blackbody SHARC GI continuum kernel (REN-H11)
    sparse_brick_csg.slang    Dirty-tracked 8^3 sparse-brick Surface-Nets CSG kernel (REN-H12)
    spectrum_transport.slang  Maxwell EM skin-depth Faraday & dielectric attenuation kernel (REN-H13)
    tof_nlos_lidar.slang      Time-gated photon transport & confocal NLOS backprojection (REN-H14)
    isomorphic_q16_field.slang IEEE-754-free Q16.16 dual GPU/CPU lockstep field kernel (DET-011)
    chemosensory_plume.slang  3-layer Q16.16 buoyant chemosensory plume & O2 depletion kernel (PHY-016)
  crates/
    monorok-math/             L0 Foundation: Vec2/3/4, Quat, Mat4, SIMD4/SIMD8, Color, Rect, Circle, Camera2D, CameraRig3D,
                              Ease, Fix32/FixVec2 Q16.16 lockstep & WorldPos64 1024m sector math
    monorok-core/             L0 Foundation: FixedClock, Handle<T>/RawHandle/StableId, FrameArena, FixedPool,
                              JobPool/TaskGraph (RW hazards), Profiler, MemoryBudgetTracker, PhysicalSubstance & render enums
    monorok-rhi/              L0 Foundation: Typed handles, GpuHeapSubAllocator, DeviceCapabilities,
                              DeviceBreadcrumbLog, CommandEncoder & GraphicsDevice contracts
    monorok-sim/              L1 Core Sim: Domain simulators (EntropySharcGrid, KirchhoffGridSolver, PhaseChangeContinuum,
                              SymplecticOrbitalPropagator, ExternalBallisticsSolver6Dof, DetonationBlastWaveField,
                              MarshallPalmerRainSpectrum, FeistelStarField & continuum physics modules)
    monorok-2d/               L1 Core 2D: Canvas2D, CameraCanvas2D, SpriteBatcher, TilemapLayer,
                              MsdfGlyphAtlas & GPU UI/MSDF command encoders
    monorok-ecs/              L1 Core ECS: SparseSet + change ticks, custom Components, EntityView,
                              CommandBuffer, ReflectionRegistry, WorldSnapshot, FrameSchedule & EpistemicBeliefWorld
    monorok-input/            L1 Core Input: InputEvent stream, ActionMap, InputBuffer, CoyoteTimer,
                              chords, contexts, radial deadzones & keybinding serialization
    monorok-platform/         L2 Audited HAL: Win32 HWND/DPI, raw HID, XInput, QPC clock,
                              MemoryMappedFile, OverlappedFileReader, DirectoryWatcher, WASAPI
    monorok-rhi-dx12/         L2 Audited HAL: Live DirectX 12 Ultimate + DXGI SwapChain + DXR 1.1
    monorok-rhi-vk/           L2 Audited HAL: Live Vulkan 1.3 + SPIR-V + RayQuery + Timestamp Queries
    monorok-rhi-metal/        L2 Audited HAL: Apple Metal 3 (dynamic Metal.framework & libobjc)
    monorok-codecs/           L3 IO & Codecs: PNG, JPEG, Radiance .hdr, WAV, OggS ADPCM, glTF 2.0 .glb,
                              BC1/BC6H/BC7 block compressors & ProceduralImage synthesis
    monorok-assets/           L3 IO & Codecs: 64B .mrk containers, LZ4 .mrkpak archives, AsyncStreamingQueue,
                              meshlets & CookManifest
    monorok-shader/           L3 IO & Codecs: Slang compiler driver (SPIR-V/DXIL/MSL), PCI-keyed .mrkpso
                              disk cache, 16B #[repr(C)] layouts, MaterialAsset & MaterialGraph
    monorok-replay/           L3 IO & Codecs: Deterministic input journal, .mrkflight recorder & CounterfactualMinimizer
    monorok-scene/            L4 Subsystems: Scene streaming, WorldPos64 WorldSectorStreamer, .mrks/SceneBinary,
                              Prefabs + overrides, SaveMigrationRegistry, PluvialCanopyHydrology & CryogenicSurfaceGlazing
    monorok-physics/          L4 Subsystems: BvhAabbTree, 15-axis OBB SAT, GJK/EPA, TriMesh/HeightField,
                              CCD, CharacterVirtual, 6-DOF XPBD joints, Vehicles, Ragdoll & StructuralEquilibriumGraph
    monorok-ai/               L4 Subsystems: TriMesh/HeightField NavMesh, A* + SSFA funnel, dynamic obstacle
                              carving, ORCA crowd avoidance, Behavior Trees, Utility AI & BallisticInterceptEnvelope
    monorok-audio/            L4 Subsystems: SpatialAudioGraph, Hermite resampler, 3D Doppler, Pinna HRTF,
                              AcousticPortalGraph, Hadamard FDN reverb, AeroAcoustic & LithicWaveNetwork
    monorok-anim/             L4 Subsystems: Skeletons, 1D/2D blend spaces, BoneMask, inertialization,
                              root motion, Foot/Mantle IK, MotionMatching & dual-buffer skinning
    monorok-ui/               L4 Subsystems: Retained Flexbox UiTree, ImmediateUi 4-layer GUI, AccessKit semantics,
                              UAX #9 BiDi text, pluralized StringTable, Daltonization LUTs & CaptionQueue
    monorok-net/              L4 Subsystems: GGPO deterministic rollback, CausalIslandRollbackSession, MRKN UDP codec
    monorok-render/           L4 Subsystems: Lite/Modern/HighEnd FrameGraph, HiZ, VisBuffer64, ShProbe9,
                              ClusteredLightGrid, VSM dirty pages, MeshletLodDag, ReSTIR & PersistentGpuCache
    monorok-script/           L5 Facade & Studio: Schema v2.0 codegen (18 fns), LuauVm, CSharpNativeApiTable,
                              ScriptTimerScheduler, hot reload & live TCP Debug Adapter Protocol (DAP)
    monorok-studio/           L5 Facade & Studio: 3D viewport ray picking, Undo/Redo, Inspector & instant PIE
    monorok/                  L5 Facade & Studio: Public facade, feature gates, Game trait, CreatorEditor & Engine runner
    monorok-cli/              L6 Tools: `new`, `run`, `cook`, `package`, `verify-replay`, `verify-schemas`, `bench`,
                              `editor`, `studio`, `showcase`, `migrate-bevy`, `inspect-flight`, `minimize-flight`,
                              `prove-scene`, `compile-encounter`
  examples/
    2d/, 3d/                  15 runnable 2D & 3D demos (7 paired 2D/3D + monorok_ui_game_editor)
  games/
    game-bastion/             M0–M4 vertical slice + 6-scene HighEnd Showcase + `scenes/citadel.mrks`
```

---

## 4. Module requirements

### 4.1 Platform (PLAT)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| PLAT-001 | Create and manage windows on Windows 10 (22H2) and Windows 11, x64, directly through Win32: create, resize, borderless fullscreen, close, and per-monitor DPI awareness (`WindowConfig`). | MUST | M0 |
| PLAT-002 | Provide keyboard and mouse input, including raw mouse movement. Text input (`InputEvent::TextInput`) arrives as separate Unicode scalar events from physical key scancodes, supporting IME composition. | MUST | M0 |
| PLAT-003 | Support gamepads through XInput at minimum. Evaluate GameInput. | MUST | M1 |
| PLAT-004 | Expose input both as polled state (`is_pressed`, `just_pressed` this frame, `just_released` this frame) and as an ordered `InputEvent` stream. | MUST | M0 |
| PLAT-005 | Provide a monotonic high-resolution clock (`FixedClock`) with spiral-of-death clamping and sub-tick `alpha()` overstep for variable-rate rendering. | MUST | M1 |
| PLAT-006 | Support asynchronous file reads (overlapped IO) and memory-mapped `.mrk` files. | MUST | M1 |
| PLAT-007 | Isolate all OS-specific code inside `monorok-platform` so adding Linux or macOS requires zero changes above the platform layer. | MUST | M0 |
| PLAT-008 | Evaluate DirectStorage for GPU-direct asset decompression and streaming. | SHOULD | M2 |

### 4.2 Core runtime

#### 4.2.1 Memory (MEM)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| MEM-001 | Provide a per-frame linear byte arena (`FrameArena`) reset in `O(1)` each frame, plus `MultiFrameArena` ring variants for CPU-to-GPU data spanning multiple frames in flight. | MUST | M1 |
| MEM-002 | Provide fixed-capacity generational pool allocators (`FixedPool<T>`) for fixed-size objects with zero steady-state heap growth. | MUST | M1 |
| MEM-003 | Engine arenas and pools carry an explicit `SubsystemTag` (`Core`, `Ecs`, `Scene`, `Physics`, `Audio`, `Render`, `Assets`, `Script`). | MUST | M1 |
| MEM-004 | Development builds track current and high-water memory per subsystem and expose it to diagnostics and the profiler. | MUST | M1 |

#### 4.2.2 Handles (HND)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| HND-001 | A handle (`GenerationId`) packs a 32-bit slot index and a non-zero 32-bit generation counter into 64 bits (`to_u64` / `from_u64`). | MUST | M1 |
| HND-002 | Accessing a destroyed or stale handle returns `None` or a typed `Result::Err`. It never causes undefined behaviour or panics. | MUST | M1 |
| HND-003 | Rust APIs use zero-cost strongly typed `Handle<T>` (`Copy`, `Eq`, `Ord`, `Hash` independent of `T`). Handles crossing script or FFI boundaries use `RawHandle` carrying a 32-bit type tag validated on re-entry (`HandleError::TypeTagMismatch`). | MUST | M1 |
| HND-004 | Scenes, prefabs, assets, and save games reference objects by persistent 128-bit `StableId`s rather than transient runtime handles. | MUST | M1 |

#### 4.2.3 Entity storage (ENT)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| ENT-001 | Store components in contiguous dense columns (`SparseSet<T>` and archetype groupings `ArchetypeMask`), keeping hot iteration cache-contiguous and deterministic. | MUST | M1 |
| ENT-002 | Expose entities through an object-like `EntityView` surface (`entity.position()`, `entity.forward()`, `entity.custom::<T>()`) alongside raw column access (`DESIGN.md` §6.1). | MUST | M1 |
| ENT-003 | Queries iterate contiguous component slices directly using Rust split-borrows with zero per-frame `Vec<Entity>` allocations, and can partition across the job system. | MUST | M1 |
| ENT-004 | Structural changes (`spawn`, `despawn`, component insertion) made during system execution go through `CommandBuffer`, applied deterministically at frame-schedule sync points (`API-006`). | MUST | M1 |
| ENT-005 | Built-in and user components register `ComponentMeta` reflection metadata (`ReflectionRegistry`) used by the editor inspector, serialization, and script bindings. | MUST | M1 |
| ENT-006 | Parent and child relationships exist as `Parent` / `Children` components and hierarchical `SceneNode`s with full 3D TRS (`position + rotation + scale`) propagation. | MUST | M1 |
| ENT-007 | Support per-component tick-stamped change detection (`iter_changed_since(tick)`) so incremental systems skip unmodified entities. | MUST | M1 |
| ENT-008 | Provide typed singleton `World` resources (`insert_resource<R>`, `resource<R>`, `resource_mut<R>`) and double-buffered frame `Events<E>` queues (`send`, `read`) for clean migration from Bevy (`D-014`). | MUST | M2 |
| ENT-009 | Provide composable `Plugin` registration and finite state machines (`AppState<S>`, `NextState<S>`, `OnEnter` / `OnExit` / `run_if_in_state` transitions) replacing Bevy `States` without trait-solver compile-time bloat (`D-014`). | MUST | M2 |
| ENT-010 | Provide ergonomic multi-component join/filter views (`With<A>`, `Without<B>`, tuple slice iterators) and automatic `GlbSceneBundle` hierarchy spawning (`D-014`). | SHOULD | M2 |
| ENT-012 | Perceptually Coupled Simulation LOD (`PerceptualLodScheduler`): fuse optical screen coverage, acoustic audibility, and causal radius into deterministic phase-staggered `60/30/15/5/1 Hz` tiers. | SHOULD | M4 |
| ENT-013 | Subjective Epistemic Belief Worlds (`EpistemicBeliefWorld`): maintain `< 4 KiB` per-observer subjective delta snapshots updated strictly along unobstructed sensor rays and arrived wavefronts, emitting KL-divergence `EpistemicSurpriseEvent`s (`AI-006`) and materializing `StaleMemoryGhost` viewports. | SHOULD | M4 |

#### 4.2.4 Jobs (JOB)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| JOB-001 | Provide a work-stealing thread pool (`logical_cores - 1` workers by default, configurable, with deterministic single-thread debug mode). | MUST | M1 |
| JOB-002 | Each frame runs as an explicit directed acyclic task graph validating read/write component access disjointness before dispatch. | MUST | M1 |
| JOB-003 | The main thread pumps OS window messages and coordinates final GPU presentation without blocking on long-running background streaming/cooking jobs. | MUST | M1 |
| JOB-004 | Every scheduled job emits a zero-overhead profiling zone (`PROF-001`). | MUST | M1 |

#### 4.2.5 Math (MATH)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| MATH-001 | Provide `#[repr(C)]` `f32` `Vec2`, `Vec3`, `Vec4`, `Quat`, and column-major `Mat4` types implementing standard Rust arithmetic traits (`Add`, `Sub`, `Mul`, `Div`, `Neg`). Enable SSE2/AVX2 SIMD acceleration on x64 hot paths. | MUST | M0 |
| MATH-002 | Standardize on **right-handed, +Y up, -Z forward, metres** (matching glTF 2.0) with **reverse-Z (`[1.0, 0.0]`)** clip-space depth (`D-013`, resolving `Q-11`). Offline importers convert Z-up or left-handed assets at cook time. | MUST | M0 |
| MATH-003 | Support large worlds (>10 km from origin) via 64-bit fixed-point or `f64` world-sector coordinates (`WorldPos64`) converted to camera-relative `f32` transforms during `RenderExtract`. **(depends on Q-09)** | MAY | M2 |

#### 4.2.6 Profiling and diagnostics (PROF)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| PROF-001 | CPU profiling zones compile to no-ops when profiling features are disabled. | MUST | M0 |
| PROF-002 | Record GPU timestamp queries for every active render-graph pass. | MUST | M1 |
| PROF-003 | Export CPU and GPU profiling timelines to Tracy. | SHOULD | M1 |
| PROF-004 | Provide an in-game diagnostic overlay displaying frame-time histogram, subsystem arena usage, culled/active passes, draw/meshlet counts, and replay hash status. | MUST | M2 |

#### 4.2.7 Determinism and replay (DET)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| DET-001 | Authoritative simulation (`FixedUpdate`, ECS iteration, physics contact solving, procedural RNG) MUST NOT depend on randomized `HashMap`/`HashSet` iteration order or raw memory addresses. | MUST | M0 |
| DET-002 | Simulation state digests (`Fnv64Hasher`) canonicalize `-0.0`, `NaN`, and quaternion sign (`q == -q`), quantizing floating-point state deterministically. Cross-platform lockstep modes avoid OS `libm` transcendental drift. | MUST | M1 |
| DET-003 | `monorok-replay` records quantized `DeterministicInputFrame` streams and per-tick 64-bit FNV-1a world digests, failing CI immediately on any replay divergence (`ReplayError::DigestMismatch`). | MUST | M1 |
| DET-004 | Multi-threaded simulation tasks (`JOB-001`) reduce outputs in canonical entity/batch index order rather than worker completion order. | MUST | M1 |
| DET-005 | Causal Time-Branching (`MultiverseEngine`): fork live `(World, PhysicsWorld)` into parallel coexisting branches, evaluate speculative parallel futures across `JobPool`, project translucent ghost overlays, and collapse onto any timeline with `0` asset reloads. | SHOULD | M4 |
| DET-006 | Always-On `< 512 KiB` Holographic Flight Recorder (`.mrkflight`): maintain a zero-steady-state-allocation rolling 60-second ring of quantized anchor keyframes, delta inputs, and breadcrumbs loadable via `FlightScrubber` (`O(log K)` seek). | SHOULD | M4 |
| DET-007 | Counterfactual Delta-Debugging (`CounterfactualMinimizer`, `monorok-cli minimize-flight`): parallel Zeller `ddmin` over `.mrkflight` capsules isolating 1-minimal causal entity sets and minimal triggering input sequences. | SHOULD | M4 |
| DET-008 | Holographic Live-Code Time Re-Projection (`TemporalHotReloadSession`): re-simulate recent recorded player inputs under newly hot-reloaded code, render Old-vs-New 3D trajectory ribbons, and splice live state onto `T_now`. | SHOULD | M4 |
| DET-009 | Inverse Causal Physics Solver (`InverseTimelineSolver`): zero-gradient multi-basin Halton + parallel stencil simplex search synthesizing initial impulses for discontinuous 6-DOF bounce & Voronoï fracture choreography. | SHOULD | M4 |
| DET-010 | Coverage-Guided Symbiotic Scene Prover (`InvariantSwarmProver`, `monorok-cli prove-scene`): `65,536`-bit novelty-guided parallel state explorer verifying `SceneInvariant`s and emitting `.mrkflight` counterexamples. | SHOULD | M4 |
| NET-005 | Butterfly-Clipped Causal Subgraph Rollback (`CausalIslandRollbackSession`, `PhysicsWorld::fork_causal_subgraph`): re-simulate only the causal island cone reachable from mispredicted players (`< 5%` of open-world bodies) with bit-identical convergence. | SHOULD | M4 |
| DET-011 | Cross-Vendor Bit-Exact `Q16.16` Dual GPU/CPU Lockstep Simulation (`IsomorphicComputeField`, `shaders/isomorphic_q16_field.slang`, `NET-006`): IEEE-754-free 32-bit `Q16.16` (`q16_mul_exact32`) cellular smoke/fire/gas simulation producing identical `FNV-64` digests across all GPU vendors and CPU thread counts. | SHOULD | M4 |

### 4.3 GPU layer (GPU)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| GPU-001 | Provide an explicit safe GPU interface (`monorok-rhi`) built around modern DX12, Vulkan 1.3, and Metal 3 concepts: `GraphicsDevice`, queues (`Graphics`, `AsyncCompute`, `Transfer`), `CommandEncoder`, timeline fences, buffers, textures, and pipelines. | MUST | M0 |
| GPU-002 | Implement DX12 (`monorok-rhi-dx12`) and Vulkan 1.3 (`monorok-rhi-vk`) backends on desktop, with Metal 3 (`monorok-rhi-metal`) kept architecturally aligned for Apple Silicon. | MUST | M0 |
| GPU-003 | Use bindless descriptor indexing: shaders address textures, buffers, and samplers via 32-bit indices into global descriptor heaps/buffers. | MUST | M1 |
| GPU-004 | GPU resources are referenced exclusively through strongly typed generational handles (`BufferHandle`, `TextureHandle`, `PipelineHandle`). | MUST | M0 |
| GPU-005 | Sub-allocate GPU resources from large memory heaps, tracking per-heap residency and budget against OS VRAM pressure notifications. | MUST | M1 |
| GPU-006 | Support recording command encoders concurrently across worker threads. | MUST | M1 |
| GPU-007 | Release builds perform zero per-draw validation overhead; debug builds enable DX12 debug layer / Vulkan validation layers plus engine handle checks. | MUST | M0 |
| GPU-008 | Query and expose `DeviceCapabilities` (mesh shaders, hardware ray tracing, VRS, bindless descriptors, async compute, HDR output, timestamp queries) so `RenderTier::resolve()` selects valid paths automatically. | MUST | M0 |
| GPU-009 | Every resource and render pass carries a debug label emitted to PIX, RenderDoc, and Nsight (`begin_pass` markers). | MUST | M0 |
| GPU-010 | Support linear scRGB / HDR10 swapchains, tearing/VRR presentation, and configurable frame-latency waitable swapchains. | SHOULD | M2 |
| GPU-011 | Persist compiled PSO and shader caches on disk keyed by adapter PCI ID and driver version to eliminate runtime shader-compile stutter. | MUST | M2 |

### 4.4 Render graph (RG)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| RG-001 | Passes declare every texture and buffer they read, write, or modify (`ResourceUsage`), plus their target `HardwareQueue`. | MUST | M1 |
| RG-002 | `FrameGraph::compile` synthesizes minimal state-transition barriers (`Enhanced Barriers` / `VkImageMemoryBarrier2`) AND explicit `UnorderedAccess -> UnorderedAccess` write-hazard barriers automatically. | MUST | M1 |
| RG-003 | Dead-pass culling: passes whose written resources never contribute (directly or transitively) to a `Present` target, imported output sink, or explicit side-effect flag are automatically culled. | MUST | M1 |
| RG-004 | External persistent resources (swapchain backbuffer, `PrevFrameHiZ`, TAA/RTGI temporal history) are imported with explicit initial states and sink semantics. | MUST | M1 |
| RG-005 | Transient graph-owned textures and buffers compute `[first_pass, last_pass]` lifetimes and alias non-overlapping resources into shared VRAM heap blocks. | MUST | M2 |
| RG-006 | Passes can run on `HardwareQueue::AsyncCompute`, with cross-queue timeline fence handoffs identified automatically during compilation. | MUST | M2 |
| RG-007 | Compiling a typical 100-pass frame graph completes within `BUD-008` (`≤ 0.1 ms` CPU) with zero steady-state heap allocations. | MUST | M2 |
| RG-008 | `FrameGraph::export_mermaid` exports human-readable pass, queue, and culled-node diagrams for debugging and editor inspection. | SHOULD | M1 |

### 4.5 Renderer (REN)

#### 4.5.1 General, Extraction, Temporal & Color Contracts

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-001 | Render tiers (`tier-lite`, `tier-modern`, `tier-high-end`) are Cargo features on `monorok-render`. Unselected tiers are compiled out; at runtime `RenderTier::resolve` gracefully falls back if GPU hardware lacks higher-tier capabilities (`D-013`). | MUST | M1 |
| REN-002 | Scene rendering operates in scene-referred **Linear Rec.709 / sRGB primaries (`f16` HDR)**. | MUST | M1 |
| REN-003 | Lights use physical photometric units (directional sun in `lux`, punctual lights in `lumens` / `candela`) with physical EV100 camera exposure. | SHOULD | M2 |
| REN-004 | Display mapping supports neutral filmic operators (**AgX** default, ACES fitted optional) targeting both SDR sRGB and HDR scRGB/PQ displays (`GPU-010`). UI composites in perceptual space after tonemapping. | MUST | M2 |
| REN-005 | Depth uses **Reverse-Z (`near = 1.0`, `far = 0.0`)** with an infinite far plane (`Mat4::perspective_infinite_reverse_z_rh`). | MUST | M0 |
| REN-006 | Runtime quality scalars (internal render resolution scale, VSM page budget, shadow cascade count, GI ray budget) adjust dynamically without recreating the window or losing scene state. | MUST | M2 |
| REN-007 | `RenderExtract` copies visible instances into a compact `RenderExtractPacket` (`world_from_local` + `prev_world_from_local`), blending `PreviousTransform` and `Transform` by `FixedClock::alpha()` without mutating simulation components. | MUST | M1 |
| REN-008 | Every rendered surface (static, rigid-dynamic, and GPU-skinned) outputs accurate per-pixel screen-space motion vectors plus camera-cut reset flags to drive TAA, FSR/DLSS/XeSS, motion blur, and temporal GI denoisers. | MUST | M2 |

#### 4.5.2 Lite tier

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-L01 | 2D sprite & tilemap rendering with instanced batching, sort layers, nine-slice rects, and texture atlases. **(depends on Q-01)** | MUST | M1 |
| REN-L02 | Clustered forward shading with metallic-roughness PBR materials and directional shadow maps. | MUST | M1 |
| REN-L03 | Baked irradiance lightmaps and spherical-harmonic light probes for zero-runtime-GI scenes. | SHOULD | M2 |

#### 4.5.3 Modern tier

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-M01 | Two-phase GPU-driven rendering: frustum, normal-cone, and hierarchical-Z (`Hi-Z`) occlusion culling on GPU compute issuing indirect draws. | MUST | M2 |
| REN-M02 | 64-bit Visibility Buffer (`instance_id + meshlet_id + triangle_id`) decoupling geometry rasterization from tile-classified material shading. | MUST | M2 |
| REN-M03 | glTF 2.0 metallic-roughness PBR shading model with normal, occlusion, and emissive maps; clearcoat, sheen, and transmission extensions follow. | MUST | M2 |
| REN-M04 | Froxel / clustered punctual & spot lighting scaling to thousands of dynamic lights. | MUST | M2 |
| REN-M05 | Clipmap Virtual Shadow Maps (`16K x 16K` virtual address space, sparse physical page caching, dirty-page invalidation on moving casters). | MUST | M2 |
| REN-M06 | Temporal anti-aliasing and pluggable upscaler trait: AMD FSR (MIT) built-in first; NVIDIA DLSS and Intel XeSS loaded as optional runtime plugins. | MUST | M2 |
| REN-M07 | Post-processing stack: physically based bloom, histogram auto-exposure, bokeh depth of field, motion blur, and color grading LUTs. | MUST | M2 |
| REN-M08 | Multi-scattering physically based sky, aerial perspective lut, volumetric height fog, and procedural GPU weather (`Clear`, `GoldenHour`, `OvercastFog`, `HeavyRain`, `Thunderstorm`, `SnowBlizzard`). | SHOULD | M2 |
| REN-M09 | Signature Art-Direction Resolve Modes (`ArtStyleMode`: `Physical`, `PainterlyKuwahara` 4-sector LDS brushstroke filter, `PhysicalCelInk` Sobel depth/normal ink outlines + cel bands preserving real RT caustics/bounce, and `RetroBlueNoiseDither` 16-bit dither). | SHOULD | M4 |
| REN-M10 | Coupled `monorok-physics` -> GPU Surface Interaction Stamps (`SurfaceInteractionStamp` / `GpuPhysicsSurfaceStamp`), spawning physical 3D expanding water wave packets (which bend reflections & focus caustic photons) in rain and carving persistent compressed glazed tracks in snow. | SHOULD | M4 |
| REN-M11 | Pre-Cognitive `VSM` Shadow-Page Prefetch (`SpeculativeSectorStreamer`, `AST-010`): roll out speculative player steering branches (`SnapLeft90`, `SnapRight90`, doorway breaches) across `JobPool` to pre-schedule `VSM` clipmap shadow pages `1.5–2.0 s` ahead of `90°` T-junction turns. | SHOULD | M4 |

#### 4.5.4 High-end tier

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-H01 | Virtualized meshlet DAG hierarchies (`AST-007`): seamless parent-child cluster error metric LOD selection on GPU, mesh-shader rasterization (`DispatchMesh` / `vkCmdDrawMeshTasksEXT`), and software compute rasterizer for sub-pixel micro-triangles. | MUST | M4 |
| REN-H02 | Real-time global illumination using hardware ray queries / DXR 1.1 (`HardwareRtgiAndSpecular`), `65,536`-cell 5-cascade Camera-Distance-Cascaded Jittered `SHARC` world-space radiance cache, Spatiotemporal `ReSTIR GI` reservoirs, and `12×12` LDS spatiotemporal variance-guided filtering. | MUST | M4 |
| REN-H03 | Hybrid ray-traced glossy/mirror reflections with `ReBLUR` virtual-point specular reprojection, Belcour-Barla Airy thin-film iridescence, Wilkie Hero-Wavelength Cauchy spectral dispersion, and `4,096`-ray Light-Space Caustic Photon Splatting. | MUST | M4 |
| REN-H04 | Reference & showcase path-tracing mode using ReSTIR DI + ReSTIR GI with temporal-spatial denoising. | MUST | M4 |
| REN-H05 | Zero-per-frame-allocation `FRAMES_IN_FLIGHT = 2` ring, pure `DEVICE_LOCAL` VRAM buffers, `VK_GEOMETRY_OPAQUE_BIT_KHR` hardware RT fast-path, dynamic skinned-mesh BLAS refitting (`ANIM-003`), and in-command-buffer per-frame TLAS rebuilds. | MUST | M4 |
| REN-H06 | **Bevy Solari replacement (`D-014`)**: End-to-end live GPU hardware `VkAccelerationStructureKHR` / `ID3D12Resource` `BLAS`+`TLAS` builds, inline `RayQuery` ReSTIR DI + ReSTIR GI + World-Space Radiance Cache + spatiotemporal SVGF denoiser composited directly into the live swapchain window. | MUST | M4 |
| REN-H07 | **AAA RT & Volumetric Pass Suite (`D-041`)**: Modular Slang shaders (`shaders/modules/*.slang`, `shaders/froxel_fog_rt.slang`) driving 5 hardware-accelerated passes: shadowed RT Froxel volumetric fog, hybrid SSR + RTGI fallback, volumetric god-rays + Dual-Kawase bloom, dynamic rain wetness/rippling puddles, and GPU foliage wind deformation with inline `ALLOW_UPDATE` BLAS refits, fed by parallel `PreparedFrameScene` extraction and a persistent 32 MiB `VkStagingRing` + dedicated `Transfer`/`AsyncCompute` queues. | MUST | M4 |
| REN-H10 | Unified Single-`TLAS` Wave-Physics Field (`shaders/wave_field_probes.slang`): evaluate photometric lux, 3-bounce Eyring/Sabine acoustic `RT60` & early reflections, and active radar range cones in one `VK_KHR_ray_query` pass. | SHOULD | M4 |
| REN-H11 | Draper-Point Planck Blackbody `SHARC` GI Injection (`shaders/entropy_sharc.slang`): co-addressed `65,536`-cell `EntropySharcGrid` continuum injecting radiometric Stefan-Boltzmann/Planck photons directly into `SHARC` GI above `798 K`. | SHOULD | M4 |
| REN-H12 | Same-Frame Sparse-Brick CSG (`LiveProceduralBlas`, `SparseBrickCsgVolume`, `shaders/sparse_brick_csg.slang`): dirty-tracked `8³` bricks extracting smooth Dual Surface-Nets `RuntimeMeshAsset`s, `TriMesh` colliders, and breached acoustic/`NavMesh` apertures. | SHOULD | M4 |
| REN-H13 | Maxwell Electromagnetic & Diegetic Spectrum Transport (`DiegeticSpectrumField`, `shaders/spectrum_transport.slang`, `AUD-013`): conductor skin-depth Faraday cages, dielectric moisture attenuation, WASAPI radio SNR static, and CSG breach diffraction. | SHOULD | M4 |
| REN-H14 | Time-Gated Photon Transport & Confocal `NLOS` Lidar (`ConfocalNlosScanner`, `evaluate_tof_gated_radiance`, `shaders/tof_nlos_lidar.slang`): femto-photography pulse gating, relativistic Doppler shift, and around-the-corner 3-bounce ellipsoidal backprojection. | SHOULD | M4 |
| REN-H15 | Retinal Contrast & Cook-Torrance GGX Specular Scope Glint (`PerceptualSalienceCortex`, `AI-009`): evaluate Weber-Fechner target-vs-background BSDF contrast, peripheral magnocellular motion energy, and `> 10,000 nit` solar microfacet flashes from `TEMPERED_GLASS` sniper optics & visors. | SHOULD | M4 |
| REN-H16 | Metallurgical Surface Biography & Temper-Oxide Iridescence (`ChronoSurfaceHistory`, `RuntimeMaterialDesc::from_aged_substance`): `16 B` `#[repr(C, align(16))]` persistent surface tensor driving Airy iron-oxide thin-film interference (`500 K` straw -> `545 K` violet -> `590 K` temper blue -> `Fe3O4` mill scale) and Archard abrasive polishing. | SHOULD | M4 |

### 4.6 Shaders (SHD)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| SHD-001 | Shaders are authored in **Slang** (`D-006`) using explicit modules and parameter blocks. | MUST | M0 |
| SHD-002 | Shipping builds package offline-compiled DXIL, SPIR-V, and MSL blobs inside `.mrk` containers (`AssetKind::CompiledShaderBlob`). Runtime Slang compilation is compiled out of shipping builds. | MUST | M1 |
| SHD-003 | Development builds watch `.slang` modules, recompile affected pipelines incrementally, and swap PSOs live within `BUD-007` (`≤ 2 s`). | MUST | M1 |
| SHD-004 | Shared CPU/GPU `#[repr(C)]` constant/instance structs enforce static size, alignment, and field-offset assertions so Rust and Slang layouts can never silently drift. | MUST | M1 |
| SHD-005 | Minimize PSO permutations via bindless descriptors (`GPU-003`), Visibility Buffer material evaluation, and specialization constants. CI tracks total permutation count. | SHOULD | M2 |
| SHD-006 | Data-driven material assets specifying texture/scalar parameters and surface domain; node-based visual authoring arrives with the M3 editor. | MUST | M3 |

### 4.7 Assets (AST)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| AST-001 | Offline cooker imports glTF 2.0 (meshes, PBR materials, skeletons, skins, animations, scene nodes), PNG, JPEG, EXR/HDR, WAV, and Ogg (Vorbis/Opus). | MUST | M1 |
| AST-002 | Runtime `.mrk` containers (`monorok-assets`) start with a 64-byte cache-line-aligned header (`MRK1` magic, format version, `AssetKind`, `StableId`, 64-bit FNV-1a checksum, relative payload offset) usable directly via `mmap` with zero parsing (`map_mrk_slice`). | MUST | M1 |
| AST-003 | Textures cook offline into block-compressed GPU formats (`BC1`..`BC7`, `BC6H` for HDR) with pre-generated mip chains. | MUST | M1 |
| AST-004 | Every asset is addressed by a 128-bit `StableId` preserved across renames and content edits. | MUST | M1 |
| AST-005 | `CookManifest` hashes source bytes plus import settings (`FNV-64`) so incremental `cook` runs rebuild only modified assets. | MUST | M1 |
| AST-006 | Development builds track `reload_generation` per asset and hot-swap updated meshes, textures, audio, and scenes without restarting the game. | MUST | M1 |
| AST-007 | Meshes optimize vertex cache locality and partition into bounded `MeshletCluster`s (`≤ 64` vertices, `≤ 124` `u8`-indexed triangles, bounding sphere + backface normal cone). | MUST | M1 |
| AST-008 | Priority-driven asynchronous streaming loads high-mip texture tails on demand without stalling simulation frames. | MUST | M2 |
| AST-009 | Shipping builds bundle `.mrk` files into LZ4/Zstd-compressed content-addressed pack archives with alignment-preserving uncompressed headers where direct streaming applies. | MUST | M2 |
| AST-010 | Pre-Cognitive Speculative Sector Streamer (`SpeculativeSectorStreamer`): evaluate parallel player-intent trajectories (`ContinueForward`, `SnapLeft90`, `SnapRight90`, `BreachLeft45`, `BreachRight45`, `AboutFace180`) against corridor obstacles to prefetch T-junction `SectorCoord`s before corner entry. | SHOULD | M4 |

### 4.8 Scripting (SCR)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| SCR-001 | Provide **Luau** (or Lua 5.4, `Q-08`) as the first-class gameplay scripting language (`D-003`). | MUST | M1 |
| SCR-002 | Define the cross-language API once in `api/engine.schema.toml` (`EngineApiSchema`). Generate host bindings, `.d.luau` declarations, and Markdown reference docs from it. | MUST | M1 |
| SCR-003 | Scripts hold only type-tagged `RawHandle` values (`SCR-003`, `HND-003`), never raw pointers or borrows into Rust memory. Every boundary call validates both tag and generation. | MUST | M1 |
| SCR-004 | Expose chunky batch operations (`ScriptBatchOp`, query filters executed in Rust loops) so gameplay scripts express intent without paying per-entity FFI overhead. | MUST | M1 |
| SCR-005 | `ScriptRuntime::hot_reload_module` reloads modified scripts within `BUD-006` (`≤ 1 s`), preserving serializable module state tables across reloads. | MUST | M1 |
| SCR-006 | Script runtime errors (`ScriptError`) report file, line, and traceback, honouring `ScriptErrorPolicy` (`ContinueSimulation` or `PauseSimulation`) and **never** crashing or panicking the Rust host. | MUST | M1 |
| SCR-007 | Enforce `SandboxPolicy` by default: zero filesystem, OS environment, or network access unless explicitly granted, plus per-tick instruction/operation budgets preventing infinite-loop hangs. | MUST | M1 |
| SCR-008 | Support interactive VS Code debugging via the Debug Adapter Protocol (breakpoints, step-into/over, watch expressions). | MUST | M2 |
| SCR-009 | Emit strict `.d.luau` type definitions (`generate_luau_typedefs`) for instant IDE autocomplete and static type checking. | MUST | M1 |
| SCR-010 | Track Rust-to-script boundary call latency and batch throughput in CI benchmarks. | MUST | M2 |
| SCR-011 | Support native Rust gameplay crates (`Game` trait in `monorok`) as a zero-overhead first-class alternative or escape hatch alongside scripts. | MUST | M1 |
| SCR-012 | Optional WebAssembly Component Model (`WIT` generated from `engine.schema.toml`) host for sandboxed multi-language mods. | MAY | Later |
| SCR-013 | Schema-generated C# host & bindings (`api/engine.schema.toml` -> `.cs` P/Invoke / host bridge) providing a first-class migration path for Unity and Godot-C# developers (`D-015`). | SHOULD | M3 |

### 4.9 Friendly API and Input Contexts (API, INP)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| API-001 | A complete minimal playable game (window, lit mesh or sprite, action-mapped movement) takes ≤ 15 lines using `monorok::prelude::*` or Luau script (verified by doctest in `monorok`). | MUST | M1 |
| API-002 | Every friendly helper on `EngineContext` and `EntityView` documents the lower-level `monorok-ecs` / `monorok-rhi` primitives it calls so users can drop down one layer cleanly. | MUST | M1 |
| API-003 | Calling the friendly Rust API never requires explicit lifetime parameters or manual borrow splitting in user gameplay code. | MUST | M1 |
| API-004 | Sane defaults (`SceneEnvironment`): a newly created `EngineContext` includes default directional sun illuminance, camera, and standard WASD/Gamepad action bindings out of the box. | MUST | M1 |
| API-005 | Function and type names stay consistent between Rust (`EngineContext`) and script (`api/engine.schema.toml`). | MUST | M1 |
| API-006 | The canonical frame schedule is fixed and documented: **`Input` -> `FixedUpdate` (0..N steps) -> `Update` -> `LateUpdate` -> `RenderExtract` (interpolated by `alpha`) -> `Render`**. | MUST | M1 |
| INP-001 | Actions belong to named `ActionContextId` layers (`Gameplay`, `UiMenu`, `Dialogue`, `Editor`) that can be selectively enabled or muted without unbinding user keys. | MUST | M1 |
| INP-002 | Analog 2D thumbsticks support circular radial deadzones (`quantize_radial_2d`), and action bindings serialize cleanly to user settings files for full player remapping. | MUST | M1 |
| INP-003 | Provide input buffering windows (e.g., jump buffer / coyote-time helpers) and hold/tap/chord recognizers above `ActionMap`. | SHOULD | M2 |

### 4.10 Audio (AUD)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| AUD-001 | Output low-latency audio directly through WASAPI on Windows (`monorok-platform`), with portable stream config for CoreAudio and PipeWire. | MUST | M2 |
| AUD-002 | Multi-bus submixer (`Master`, `Music`, `Sfx`, `Voice`, `Ambient`) with per-bus gain in dB, pitch/playback rate, mute, and streamed music tracks. | MUST | M2 |
| AUD-003 | 3D positional spatialization (`spatialize_emitter_3d`) computing listener-relative azimuth and distance attenuation curves. | MUST | M1 |
| AUD-004 | Compressed audio codecs (Ogg Vorbis/Opus, WAV) use permissively licensed decoders in `monorok-codecs` / `monorok-assets` per the build-versus-borrow rule. | MUST | M2 |
| AUD-005 | Real-time audio callback executes with **zero heap allocations**, communicating with the game thread over a lock-free SPSC ring buffer and smoothing live gain/filter changes (`OnePoleSmoother`) to eliminate zipper clicks. | MUST | M1 |
| AUD-006 | In-house spatial DSP chain (`monorok-audio`): 2-pole Butterworth geometry occlusion filter, Woodworth spherical-head ITD sample-delay + ILD binaural panner, 4-line Hadamard FDN reverb, and true-peak output limiting. | MUST | M1 |
| AUD-007 | Fixed-capacity voice pool with deterministic priority/audibility voice stealing when active emitters exceed hardware mixing channels. | MUST | M2 |
| AUD-008 | Graceful audio endpoint hot-swap recovery: unplugging headphones or switching default OS audio devices rebinds the stream automatically without crashing or stalling simulation. | MUST | M2 |
| AUD-012 | Finite-Velocity Metric Spacetime Wavefronts (`CausalWaveBus`): physical propagation speed (`343 m/s` air, `1,482 m/s` seawater, `5,110 m/s` steel), 3D Doppler pitch compression, and stationary-phase Huygens Supersonic Mach Cones (`sin(mu) = 1 / M`). | SHOULD | M4 |
| AUD-014 | Aeroacoustic Vortex-Shedding & Cavity-Resonance Synthesizer (`AeroAcousticSynth`): zero-allocation procedural synthesis of Roshko-Strouhal edge whistles (`f = St(Re) * U / D`, Curle `U^6` scaling) and Rossiter/Helmholtz cracked-aperture howling. | SHOULD | M4 |
| AUD-015 | Solid-Borne Seismic & Impedance-Matched Vibration Network (`LithicWaveNetwork`, `AI-008`): propagate longitudinal P-waves (`5,110 m/s` steel, `3,650 m/s` concrete) across solid structures with exact `T = 4 Z_1 Z_2 / (Z_1 + Z_2)^2` impedance reflection and 3-sensor TDOA footstep triangulation. | SHOULD | M4 |

### 4.11 Physics (PHY)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| PHY-001 | Define the engine-agnostic `PhysicsBackend` trait (`monorok-physics`): static/kinematic/dynamic bodies, `Box`/`Sphere`/`Capsule`/convex/trimesh colliders, joints, analytical `cast_ray` & shape sweeps, and kinematic character controller. | MUST | M1 |
| PHY-002 | Provide a deterministic Safe Rust rigid-body solver (`PhysicsWorld`, with `JoltWorld` compatibility alias: dual `NonMoving`/`Moving` BVH broadphase, normal + 2D Coulomb friction sequential impulse + split-impulse `NGS` solver, island sleep hysteresis, parallel `JobPool` island solving, vehicles, and ragdolls). | MUST | M1 |
| PHY-003 | Physics steps strictly inside `FixedUpdate` and stores `prev_position` / `PreviousTransform` so `interpolated_position(alpha)` renders smoothly at arbitrary monitor refresh rates. | MUST | M1 |
| PHY-004 | **Avian 6-DOF rotational dynamics (`D-014`)**: Full 3D angular velocity (`Vec3`), principal inertia tensors (`Mat3` / inverse inertia in world space), `Quat` angular integration, external force/torque/impulse accumulators, `GravityScale`, `LockedAxes`, and off-center contact lever-arm impulses (`r × J`) with TGS/XPBD sub-stepping (`SubstepCount`). | MUST | M2 |
| PHY-005 | **Avian collision layers & sensor events (`D-014`)**: 32-bit `CollisionLayers` (`memberships` + `filters` bitmasks), non-solid `Sensor` trigger colliders, and deterministic `CollisionStarted` / `CollisionEnded` / `TouchPersisting` event streams. | MUST | M2 |
| PHY-006 | **Avian spatial query pipeline & 6-DOF joints (`D-014`)**: Filtered `SpatialQuery` (`cast_ray`, `cast_shape` for sphere/box/capsule, `point_intersections`, `aabb_intersections` with layer & excluded-entity predicates) plus `FixedJoint`, `RevoluteJoint` (hinge + limits/motors), `SphericalJoint`, and `PrismaticJoint`. | MUST | M2 |
| PHY-007 | **Automatic ECS ↔ Physics two-way sync (`D-014`)**: Spawning or mutating ECS `Transform`, `RigidBody`, `Collider`, `LinearVelocity`, `AngularVelocity`, or `PhysicsBodyLink` synchronizes automatically with `PhysicsWorld` (`PhysicsSyncBridge` & `sync_physics_world_step`) without manual handle bookkeeping or cloning. | MUST | M2 |
| PHY-010 | "One-Truth" `PhysicalSubstance` SI Tensor: derive Maxwell complex-IOR PBR, viscoelastic restitution/friction, Griffith fracture impulse, Kirchhoff modal audio, and Planck blackbody spark VFX from a single SI tensor. | SHOULD | M4 |
| PHY-011 | Coupled Thermodynamic-Structural Continuum (`EntropySharcGrid`, `fracture_body_under_entropy`): couple homologous Young's modulus softening, sub-DBTT cryogenic embrittlement, Biot-number thermal-shock Voronoï shatter, and quench steam VFX. | SHOULD | M4 |
| PHY-012 | Friedlander Blast & Mach-Cone Shockwave Coupling (`CausalWaveBus`): deliver delayed spherical blast impulses and cylindrical Whitham N-wave supersonic shock impulses onto rigid bodies and `ClothPatch`es upon wavefront crossing. | SHOULD | M4 |
| PHY-013 | Predictive Neuromuscular Motor Cortex (`PredictiveMotorCortex`, `ANIM-007`): short-horizon parallel `MPC` adapting stride length, stance width, arm-windmill torque, heavy-load spine lean, and injured-leg limping from surface Coulomb friction `mu`. | SHOULD | M4 |
| PHY-014 | Progressive Structural Load-Path & Collapse Graph (`StructuralEquilibriumGraph`): couple static `inv_mass = 0.0` framing to `PhysicalSubstance` + `EntropySharcGrid` Eurocode-3 fire-softened Euler buckling (`P_crit(T)`), pre-collapse Kirchhoff groan warnings, and progressive domino promotion to dynamic 6-DOF bodies. | SHOULD | M4 |
| PHY-015 | Diegetic Kirchhoff Power-Grid, Short-Circuit & Electro-Thermal Solver (`KirchhoffGridSolver`): zero-steady-state-allocation nodal conductance (`G * v = i`) network coupling `PhysicalSubstance` conductivity, supercapacitor brownouts, `EntropySharcGrid` $I^2 R$ Joule heating, plasma arc VFX, and $I^2 t$ breakers. | SHOULD | M4 |
| PHY-016 | Stratified `Q16.16` Buoyant Chemosensory Plume & `O2` Stoichiometry (`ChemosensoryPlumeField`, `shaders/chemosensory_plume.slang`, `AI-010`): lockstep 3-layer heavy floor toxin, mid-height upwind/downwind olfactory scent plume, ceiling hot smoke, and sealed-vault `O2` fire starvation. | SHOULD | M4 |

### 4.12 Text and UI (TXT, UI)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| TXT-001 | Text shaping uses a HarfBuzz-compatible shaper (`rustybuzz`, MIT) with Unicode BiDi (`UAX #9`) and font fallback chains. | MUST | M2 |
| TXT-002 | Glyphs render from multi-channel signed-distance-field (`MSDF`) atlases for crisp arbitrary-scale and 3D world-space text. | SHOULD | M2 |
| UI-001 | Declarative retained-layout (`Flexbox`-style) UI tree driven by immediate-ergonomics reactive builders, shared between in-game HUDs and the M3 editor (`Q-10`). | MUST | M3 |

### 4.13 Tools and editor (TOOL)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| TOOL-001 | Command-line incremental asset cooker (`AST-001`..`AST-009`). | MUST | M1 |
| TOOL-002 | Unified `monorok-cli` tool providing `new`, `run`, `cook`, `verify-replay`, and `package` subcommands. | MUST | M1 |
| TOOL-003 | Visual editor (`monorok-studio`) featuring 3D viewport, scene/prefab hierarchy, reflection-driven component inspector (`ENT-005`), `.mrk` asset browser, and instant Play-in-Editor (PIE) state snapshot/restore. | MUST | M3 |
| TOOL-004 | The editor is built entirely atop `monorok`'s own renderer, UI (`UI-001`), and public APIs. | MUST | M3 |
| TOOL-005 | Integrated profiler timeline, memory budget monitor (`MEM-004`), and live `FrameGraph` pass/lifetime visualizer (`RG-008`). | SHOULD | M3 |
| TOOL-006 | Optional Python CLI bindings for studio batch pipeline automation. | MAY | Later |
| TOOL-007 | Adversarial Co-Evolutionary Level & Stealth Architect (`AdversarialSceneCompiler`, `monorok-cli compile-encounter`, `AI-007`): parallel evolutionary `NavMesh`/sightline compiler outputting `.mrks` scenes satisfying stealth flanking & rush-punishment contracts. | SHOULD | M4 |

### 4.14 Animation and rigging (ANIM)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| ANIM-001 | Cook glTF 2.0 skeletons, inverse-bind matrices, bone hierarchies, morph targets, and compressed keyframe clips into zero-parse `.mrk` animation assets. | MUST | M2 |
| ANIM-002 | Data-oriented pose evaluation (`SoA` bone transforms, linear/slerp blending, 1D/2D blend spaces, layered bone masks, inertialization transitions, root-motion extraction) running in parallel on `JOB-001`. | MUST | M2 |
| ANIM-003 | Compute-shader GPU skinning outputting both current-frame and previous-frame deformed vertex positions so Visibility Buffer motion vectors (`REN-008`) and dynamic ray-tracing BLAS refits (`REN-H05`) remain exact. | MUST | M2 |
| ANIM-004 | Procedural rig post-modifiers: analytical two-bone IK (foot grounding) and damped look-at constraints. | SHOULD | M3 |

### 4.15 Serialization, prefabs and save games (SER)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| SER-001 | Dual scene representation: deterministic, sorted-key text scenes/prefabs in source control for clean Git diffs and team merges, compiled to zero-parse binary `.mrk` scenes (`AssetKind::SceneBinary`) for runtime shipping. | MUST | M2 |
| SER-002 | Hierarchical `Prefab` templates (`monorok-scene`) supporting nested prefabs and per-field property overrides keyed by `StableId` + reflected `FieldMeta`, propagating base edits automatically. | MUST | M2 |
| SER-003 | Versioned save-game & component serialization (`schema_version: u32` + explicit migration hooks) so game patches never invalidate existing player save files. | MUST | M2 |
| SER-004 | Topology-Invariant Landmark Save Journal (`LandmarkSaveJournal`): `< 8 KiB` `FNV-64`-sealed `StableId` landmark-relative save journals surviving room relocation, `90°` rotations, node renumbering, and thickened surfaces via local-frame re-projection & upward depenetration. | SHOULD | M4 |

### 4.16 Resilience, accessibility and localization (RES, A11Y)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| RES-001 | Capture GPU breadcrumb markers and DRED / device-lost diagnostics on `RhiError::DeviceLost`, writing a structured crash report (`GEN-010`, `GEN-011`) rather than dereferencing invalid driver state. | MUST | M2 |
| RES-002 | Headless simulation mode (`Engine::run_headless`) runs full ECS, physics, scripting, and replay verification in CI without requiring a physical display or audio endpoint. | MUST | M0 |
| RES-003 | Self-Healing ACID Tick Micro-Transactions (`TransactionalTickSandbox`): wrap simulation ticks in `(WorldSnapshot, PhysicsSnapshot)` checkpoints detecting `NaN`/`Inf` poison, velocity blowups, or domain errors, rolling back `T -> T - 1`, quarantining the offending `FaultDomainId`, sealing a `< 128 KiB` `.mrkflight` capsule, and re-committing frame `T` inline. | SHOULD | M4 |
| A11Y-001 | String-table localization assets keyed by stable keys with pluralization rules and live hot reload (`AST-006`). | SHOULD | M2 |
| A11Y-002 | Built-in accessibility hooks ("engine for everyone"): resolution-independent UI scaling, `AccessKit`-compatible UI focus/screen-reader metadata, closed-caption hooks on `AudioBus::Voice`/`Sfx`, color-vision deficiency LUT options, and global camera-shake / motion-intensity scalars. | SHOULD | M3 |

---

## 5. Platform and hardware targets

### 5.1 Operating system

Windows 10 (22H2) and Windows 11, x64 first for v1 shipping certification; portable HAL abstractions (`monorok-platform`, `monorok-rhi-vk`, `monorok-rhi-metal`) keep Linux and macOS cleanly targetable.

### 5.2 GPU baseline (`Q-03` & `D-013`)

Monorok resolves the hardware baseline tension via **compile-time + capability-resolved `RenderTier`s** (`REN-001`, `GPU-008`):

| Tier | Minimum Hardware Class | Active Feature Path |
|---|---|---|
| `RenderTier::HighEnd` | DirectX 12 Ultimate / Vulkan 1.3 RT + Mesh Shader GPUs (RTX 20+, RX 6000+, Intel Arc) | Hardware mesh shaders, DXR / `VK_KHR_ray_query` RTGI, ReSTIR |
| `RenderTier::Modern` | Broad DX12 / Vulkan 1.3 discrete & integrated GPUs (`DeviceCapabilities::BROAD_BASELINE`) | Compute indirect culling, Visibility Buffer, VSM, clustered PBR, FSR |
| `RenderTier::Lite` | Entry-level / older desktop & integrated GPUs | Instanced 2D sprites, clustered forward PBR, baked probes/lightmaps |

### 5.3 Test hardware

By M2, the engine is tested in CI/hardware labs on at least one discrete/integrated GPU each from NVIDIA, AMD, and Intel.

---

## 6. Milestones

Each milestone has exit criteria. It isn't done until they're all met.

### M0: Foundation & Deterministic Core

Workspace (`monorok-*`), `rustfmt` + pedantic `clippy` + `deny.toml` (`GEN-004`, `GEN-013`), `#![forbid(unsafe_code)]` safety boundary (`GEN-002`), typed handles & math (`HND`, `MATH`), window & input (`PLAT`), RHI + initial GPU backends (`GPU`), headless CI runner (`RES-002`).

**Exit criteria:**
- Clean window + swapchain presentation with zero validation layer warnings.
- `cargo fmt --check`, `cargo clippy -- -D warnings`, and `cargo test --workspace` all green.
- Baselines recorded for `BUD-001`, `BUD-004`, and `BUD-009`.

### M1: Playable Vertical Slice

Frame & pool arenas (`MEM`), change-tracked ECS + reflection + command buffers (`ENT`), `FrameGraph` with dead-pass culling (`RG-001`..`RG-004`), `.mrk` cooker + meshlet builder (`AST`), `Lite` tier, Luau scripting + `.d.luau` codegen + hot reload (`SCR`), `monorok-cli` (`TOOL-002`), playable `game-bastion` vertical slice.

**Exit criteria:**
- Playable vertical-slice game running through `monorok` facade and/or Luau scripts.
- Script, shader, and `.mrk` asset hot reload verified within `BUD-006` / `BUD-007`.
- Bit-exact 60 Hz deterministic replay verified via `monorok-replay`.

### M2: Modern Baseline & Full Subsystems

`Modern` render tier (Visibility Buffer, Hi-Z GPU culling, VSM, FSR/TAA, motion vectors `REN-008`), transient VRAM aliasing (`RG-005`), skeletal animation & GPU skinning (`ANIM`), WASAPI audio output + endpoint hot-swap (`AUD`), physics joints & character controller (`PHY`), text shaping (`TXT`), prefabs & versioned save serialization (`SER`), profiler overlay (`PROF-004`), DAP script debugging (`SCR-008`).

**Exit criteria:**
- Large benchmark scene holds target frame rate within CPU/VRAM budgets on NVIDIA, AMD, and Intel GPUs.

### M3: Studio Tools & UI

Retained/reactive UI (`UI-001`), accessibility & localization (`A11Y`), data-driven material authoring (`SHD-006`), and `monorok-studio` editor (`TOOL-003`..`TOOL-005`).

**Exit criteria:**
- Levels and prefabs for the reference game are authored, inspected, and play-tested entirely inside `monorok-studio`.

### M4: Signature High-End Rendering

`HighEnd` tier: DAG virtualized meshlet geometry (`REN-H01`), hardware RTGI (`REN-H02`), ray-traced reflections/shadows (`REN-H03`), ReSTIR path tracing (`REN-H04`), dynamic BLAS management (`REN-H05`).

**Exit criteria:**
- Showcase architectural/natural scene rendered at `HighEnd` quality benchmarked side-by-side against Unreal Engine 5.

---

## 7. Open questions

Tracked in [DESIGN.md](DESIGN.md) section 10. Note that `Q-07` (engine name: **Monorok**) and `Q-11` (right-handed Y-up metres + reverse-Z) are now resolved in v0.2 (`D-013`).

---

## Appendix A: Glossary

| Term | Meaning |
|---|---|
| Archetype / SparseSet | Contiguous dense component storage avoiding pointer chasing during entity queries |
| Bindless | Shaders index textures, buffers, and samplers via 32-bit indices into global descriptor tables |
| Command buffer (ECS) | Deferred queue of structural entity/component mutations flushed at deterministic sync points |
| Cooker | Offline pipeline converting authoring formats (`.gltf`, `.png`, `.wav`, `.slang`) into zero-parse `.mrk` assets |
| Generational handle | 32-bit slot index + 32-bit generation (`Handle<T>`); stale handles fail safely with `None` |
| GPU-driven rendering | Compute/amplification shaders cull geometry on the GPU and emit indirect mesh/draw dispatches |
| Hot reload | Live replacement of scripts, compiled shaders, or `.mrk` assets without restarting simulation |
| ITD / ILD | Interaural Time Difference and Interaural Level Difference cues used in binaural 3D audio |
| Meshlet | Bounded cluster (`≤ 64` vertices, `≤ 124` triangles) with bounding sphere and backface normal cone |
| Prefab | Reusable parameterized entity hierarchy supporting instance-level property overrides |
| ReSTIR | Reservoir-based Spatiotemporal Importance Resampling enabling real-time multi-light path tracing |
| Render graph | Declarative pass/resource DAG synthesizing hazard barriers, dead-pass culling, and VRAM aliasing |
| Reverse-Z | Mapping `near -> 1.0` and `far -> 0.0` in floating-point depth buffers for uniform precision |
| Visibility buffer | Compact 64-bit ID target (`instance + meshlet + triangle`) decoupling rasterization from PBR shading |

## Appendix B: Dependency and reference register

All 29 workspace crates in `v21.0` compile and ship with **zero external Rust crates (`std`-only)**—binding Win32, WASAPI, Vulkan 1.3 (`vulkan-1.dll`), DirectX 12 Ultimate (`d3d12.dll` / `dxgi.dll`), Apple Metal 3 (`Metal.framework` / `libobjc`), and `slangc` dynamically at runtime while implementing clean-room Safe Rust codecs (`PNG`, `JPEG`, `.hdr`, `WAV`, `Ogg`, `GLB`, `LZ4`, `BC1`/`BC6H`/`BC7`), `LuauVm`, and `MSDF` shaping in-house. Should any optional third-party crate ever be enabled behind a future feature flag, it is verified by `cargo-deny` (`deny.toml`, `GEN-004`):

| Name | Purpose | Licence | Wrapped By | Status |
|---|---|---|---|---|
| `windows` (Microsoft) | Win32, WASAPI, Direct3D 12 COM bindings | MIT OR Apache-2.0 | `monorok-platform`, `monorok-rhi-dx12` | Candidate (M0/M1) |
| `ash` | Vulkan 1.3 FFI bindings | MIT OR Apache-2.0 | `monorok-rhi-vk` | Candidate (M0/M1) |
| Slang | Offline & dev shader compiler (DXIL/SPIR-V/MSL) | Apache-2.0 WITH LLVM-exception | `monorok-shader` | Candidate (M0/M1) |
| `mlua` (Luau mode) | Sandboxed Luau VM embedding (`Q-08`) | MIT | `monorok-script` | Candidate (M1) |
| `meshoptimizer` | Vertex cache optimization & LOD simplification | MIT | `monorok-assets` | Candidate (M2) |
| AMD FidelityFX SDK | FSR temporal upscaling | MIT | `monorok-render` | Candidate (M2) |
| `rustybuzz` | OpenType text shaping (`TXT-001`) | MIT | `monorok-ui` | Candidate (M2) |
| `gltf`, `png`, `exr` | Offline asset import (cooker only, not runtime) | MIT OR Apache-2.0 | `monorok-codecs`, `monorok-assets` | Candidate (M1) |
| `lz4_flex` / `ruzstd` | Safe Rust `.mrk` pack decompression (`AST-009`) | MIT | `monorok-assets` | Candidate (M2) |
| `cargo-deny` | CI license & advisory enforcement (`deny.toml`) | MIT OR Apache-2.0 | CI Tooling | Configured |

**Ported code:** none. Clean-room implementations of Jolt-inspired rigid-body solving (`monorok-physics`) and Woodworth/Hadamard spatial DSP (`monorok-audio`) are written from first-principles published literature in 100% Safe Rust (`GEN-005`).

---

## Change log

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-11-11 | First draft |
| 0.2 | 2026-11-22 | Reconciled workspace naming (`monorok-*`); added `GEN-013` (rustfmt/clippy), `DET-001`..`DET-004` (determinism), `INP-001`..`INP-003` (input contexts & radial deadzones), `REN-007`..`REN-008` (render extraction & motion vectors), `AUD-005`..`AUD-008` (lock-free spatial DSP & endpoint hot-swap), `ANIM-001`..`ANIM-004` (animation & GPU skinning), `SER-001`..`SER-003` (prefabs, Git-friendly text scenes & save migration), and `RES`/`A11Y` (device-lost diagnostics, localization & accessibility). |
| 0.3 | 2026-11-22 | Added `monorok-shader` + `.slang` shader modules, embedded `LuauVm` scripting engine, `monorok-anim`, `monorok-ui`, `monorok-cli` (`new`, `cook`, `verify-schemas`, `bench`), `.mrks` text scenes, WAV/GLB/BC1 codecs, `JobPool`/`TaskGraph`, `Profiler`, `WorldPos64`, and recorded release hardware baselines for `BUD-001`..`BUD-009`. |
| 0.4 | 2026-11-22 | Implemented M0–M2 live hardware & pipeline goals: real Win32 `HWND` + Per-Monitor V2 DPI + `WM_INPUT` raw mouse + `XInput1_4`, dynamic `vulkan-1.dll` Vulkan 1.3 hardware runtime + `VK_LAYER_KHRONOS_validation` + live Slang SPIR-V compute + `VkSwapchainKHR` + `DeviceBreadcrumbLog`, Win32 `DirectoryWatcher` + `HotReloadCoordinator`, full `.glb` vertex/UV/skin extractor + RFC 1950/1951 PNG decoder + mipmapped `BC7` Mode 6 compressor, WASAPI shared-mode event-driven audio + endpoint hot-swap, and `Modern`-tier `VisibilityId64`, Reverse-Z `HiZPyramid`, Halton TAA motion vectors, and `DiagnosticOverlay`. |
| 0.5 | 2026-11-23 | Completed M3, M4, and remaining M0–M2 specification goals across all 22 workspace crates: live DirectX 12 Ultimate HAL (`dxgi.dll` + `d3d12.dll` + `CreateSwapChainForHwnd` + DXR/MeshShader/VRS feature queries + `GetDeviceRemovedReason` `GPU-002`, `RES-001`), Luau numeric `for`/`break` + Debug Adapter Protocol `DapDebugSession` (`SCR-001`, `SCR-008`), `InputBuffer` + `CoyoteTimer` + keybinding import/export (`INP-002`, `INP-003`), clean-room LZ4 `.mrkpak` archives + `AsyncStreamingQueue` (`AST-008`, `AST-009`), node-based `MaterialGraph` -> Slang -> SPIR-V (`SHD-006`), `BlendSpace1D` + inertialization + damped Look-At (`ANIM-002`, `ANIM-004`), Daltonization LUTs + `CaptionQueue` (`A11Y-002`), `monorok-studio` visual editor & instant Play-in-Editor (`TOOL-003`..`TOOL-005`), and `HighEnd` crack-free `MeshletLodDag`, `AccelStructureManager`, `WorldRadianceCache`, and live GPU `ReSTIR` compute shaders (`REN-H01`..`REN-H05`). |
| 1.0-rc1 | 2026-11-23 | Completed full line-by-line specification audit: Win32 `MemoryMappedFile` + `OverlappedFileReader` (`PLAT-006`), `MemoryBudgetTracker` (`MEM-004`), `TaskGraph` read/write hazard wave synthesis (`JOB-002`), `Profiler` Tracy CSV export (`PROF-003`), `GpuHeapSubAllocator` (`GPU-005`), PCI/driver-keyed `.mrkpso` disk shader cache (`GPU-011`), live Vulkan 1.3 `VkQueryPool` hardware GPU timestamps (`PROF-002`), `RenderQualitySettings` + AgX/ACES + `ShProbe9` + `ClusteredLightGrid` + `VirtualShadowMapCache` + sky/fog (`REN-004`..`REN-M08`), `sweep_sphere` + Möller–Trumbore trimesh raycasts (`PHY-001`), UAX #9 `BiDi` runs + nine-slice sprites + pluralization (`TXT-001`, `REN-L01`, `A11Y-001`), `BlendSpace2D` + `BoneMask` + root motion (`ANIM-002`), binary `SceneBinary` `.mrk` scenes (`SER-001`), Radiance `.hdr` + `BC6H` UF16 compression (`AST-001`, `AST-003`), and `world.translate` schema parity (`API-005`). |
| 1.0-rc2 | 2026-11-23 | Recorded `D-014` & `D-015` (resolving `Q-01` & `Q-02`): Monorok targets full replacement of **Bevy + Bevy Solari + Avian** across Sam's existing games while providing first-class onboarding for **Unreal**, **Unity**, and **Godot** developers; added `ENT-008`..`ENT-010` (Resources, Events, Plugins & States), `REN-H06` (live hardware RT `BLAS`/`TLAS` + inline `RayQuery` Solari replacement), `PHY-004`..`PHY-007` (6-DOF rotational inertia, `CollisionLayers`, `Sensor` events, filtered `SpatialQuery`, hinge/fixed/spherical/prismatic joints, and automatic ECS↔Physics sync), and promoted `SCR-013` (schema-generated C# bindings for Unity/Godot migrants). |
| 1.0 | 2026-11-23 | Implemented and hardware-verified all `D-014` & `D-015` requirements: typed `World` singleton `ResourceStore` + double-buffered `Events<E>` + `ArchetypeFilter` (`ENT-008`, `ENT-010`), composable `Plugin` + `StateMachine<S>` (`OnEnter`/`OnExit`/`RunIfInState`) + `spawn_glb_bundle` (`ENT-009`, `ENT-010`), full 6-DOF rotational inertia (`Mat3`) + `CollisionLayers` + `Sensor` + `CollisionEvent` + filtered `SpatialQuery` + `Fixed`/`Spherical`/`Revolute`/`Prismatic` joints + `PhysicsSyncBridge` (`PHY-004`..`PHY-007`), `api/monorok_bindings.cs` + `api/monorok.wit` + `CSharpHostBridge` (`SCR-012`, `SCR-013`), live hardware `VkAccelerationStructureKHR` `BLAS`/`TLAS` + `VK_KHR_ray_query` RT Core execution + `SvgfDenoiser` (`REN-H06`), and live swapchain RGBA8 3D/UI framebuffer blitting + `monorok-cli studio` desktop window (`TOOL-003`..`TOOL-005`). |
| 1.1 | 2026-11-23 | Deep systems completeness pass eliminating all remaining partial paths across all 22 crates: single-source `api/engine.schema.toml` parser + CI drift check + full `LuauVm` strings, `BTreeMap` tables/arrays, `#`, `..`, `for..in`, `physics.cast_ray` & `audio.play_sfx` (`SCR-001`..`SCR-013`, `API-005`); glTF 2.0 multi-node scenes + PBR materials + `skins` (`inverseBindMatrices`) + keyframe `animations` (`spawn_glb_scene_hierarchy` & `convert_glb_skin_and_animations`), baseline ITU-T T.81 JPEG (`SOF0`/`DHT`/`DQT`/`SOS` 8x8 FDCT/IDCT), Xiph `OggS` CRC-32 + 4-bit IMA-ADPCM audio streams (`AST-001`, `AUD-004`), and 3-channel Chlumsky `MsdfGlyphAtlas` (`TXT-002`); `Modern`-tier `FsrTemporalUpscaler` (`EASU` + `YCoCg` 3x3 variance clipping + `RCAS`) & `PostProcessStack` (thin-lens bokeh DoF, velocity motion blur, Dual-Kawase bloom, `16x16x16` trilinear 3D LUT) (`REN-M06`, `REN-M07`); live full-screen RT Core `VK_KHR_ray_query` viewport renderer (`solari_fullscreen_rt.slang`) + real DirectX 12 `D3D12_HEAP_TYPE_UPLOAD` -> `CopyTextureRegion` backbuffer upload & HDR10/VRR (`REN-H06`, `GPU-002`, `GPU-010`); and zero-alloc `query_join_2`/`query_join_3`, `JobPool` parallel ECS integration, and interactive Studio gizmos + `.mrks` saving (`ENT-003`, `TOOL-003`). |
| 1.2 | 2026-11-23 | Added `monorok-cli migrate-bevy` static codebase scanner + plugin scaffolder and four migration guides (`docs/MIGRATE_FROM_BEVY.md`, `docs/MIGRATE_FROM_UNREAL.md`, `docs/MIGRATE_FROM_UNITY.md`, `docs/MIGRATE_FROM_GODOT.md`) (`D-014`, `D-015`); upgraded Vulkan 1.3 hardware RT (`render_hardware_rt_scene` + `solari_fullscreen_rt.slang`) to per-mesh `VkAccelerationStructureKHR` `BLAS`es, `CommittedTriangleBarycentrics()` smooth normals/UVs, Cook-Torrance GGX PBR, shadow rays, and ambient GI rays (`REN-H02`..`REN-H06`); implemented live DirectX 12 Ultimate DXR 1.1 `BLAS` + `TLAS` construction + GPU compacted-size readback (`dx12_rt.rs`, `GPU-002`) and symmetric `Metal3Device` surface/RT parity (`PLAT-007`); wired Win32 client cursor coordinates, projected 3D `X`/`Y`/`Z` RGB gizmo handles, MSDF panel labels, and interactive `StudioEditor::handle_pointer_frame` (`TOOL-003`..`TOOL-005`, `TXT-002`); added `World::world_positions_64` + `RenderExtractPacket::extract_camera_relative` (`MATH-003`) and `#![forbid(unsafe_code)]` `extern "C"` `CSharpNativeApiTable` (`SCR-013`); and locked `D-016`..`D-019` (`Q-05`, `Q-08`..`Q-10`, `Q-12`). |
| 2.0 | 2026-11-23 | Upgraded all 4 core engine pillars (`Monorok v2.0`): (1) **6-DOF Physics (`monorok-physics`)** — `O(N log N)` `BvhAabbTree` broadphase, `TriMeshCollider` + `HeightFieldCollider` + `ConvexHullCollider`, 15-axis `OBB vs OBB` SAT + Sutherland-Hodgman 4-point manifold clipping, exact `Capsule` segment-segment, `GJK + EPA`, accumulated 2D Coulomb sequential impulses with cross-frame warm-starting, swept `CCD`, and stair-stepping `CharacterController` (`PHY-001`..`PHY-007`); (2) **Persistent GPU Renderer & Chained Passes (`monorok-rhi-vk`, `monorok-rhi-dx12`, `monorok-render`)** — `VulkanPersistentRtScene` persistent `BLAS`es + deformable `ALLOW_UPDATE` refits + cached compute PSOs + `VkImage`/`VkSampler` PBR texture atlas + `VK_EXT_mesh_shader` `vkCmdDrawMeshTasksEXT` + single-submission chained `Textured PBR RT -> SVGF + Temporal YCoCg + Bloom + AgX` (`solari_pbr_post_chain.slang`), plus live DirectX 12 SM 6.5 `DXIL` `CreateComputePipelineState` + DXR 1.1 inline `TraceRayInline` (`dx12_dxr_rayquery.slang`, `GPU-001`..`GPU-011`, `REN-H01`..`REN-H06`); (3) **Real-Time 3D Spatial Audio (`monorok-audio`, `monorok`)** — `SpatialAudioGraph` with 4-point Hermite cubic resampling, 3D Doppler shift, 5-ray `JoltWorld` acoustic obstruction/diffraction, sidechain bus ducking (`Voice`/`Sfx` -> `Music`), `LookaheadTruePeakLimiter`, and live `LiveAudioBridge` feeding `WasapiAudioStream`'s `SpscSampleRing` (`AUD-001`..`AUD-007`); (4) **Animation State Machine, `FABRIK` IK & GPU VFX (`monorok-anim`, `monorok-render`)** — `AnimStateMachine` + `AnimNotifyMarker` events + multi-bone `solve_fabrik_chain`, live GPU dual-buffer skinning (`gpu_skinning.slang`), and curl-noise particle + trail-ribbon `VfxSimulation` (`vfx_particles.slang`, `ANIM-002`..`ANIM-004`). |
| 3.0 | 2026-11-23 | Delivered all 5 `Monorok v3.0` open-world, AI, tooling, scripting, and multiplayer pillars across 24 `std`-only workspace crates: (1) **AI, NavMesh & Crowd Steering (`monorok-ai`)** — `TriMesh`/`HeightField` walkable `NavMesh` builder, dynamic AABB obstacle carving, `OffMeshLink` traversal, deterministic A* + Simple Stupid Funnel (`SSFA`) string-pulling, spatial-hashed `ORCA` crowd avoidance (`CrowdSimulator`), `BtNode` Behavior Trees, and IAUS `UtilityBrain`; (2) **Studio v2.0 & GPU UI/MSDF (`monorok-studio`, `monorok-ui`, `monorok-rhi-vk`)** — 3D per-axis/planar gizmo ray-picking & snapped ray-dragging, marquee multi-selection, undoable inline Inspector field editing, live subsystem preview docks, and hardware GPU `ui_msdf_composite.slang` (`execute_gpu_ui_msdf_pass`) compositing rounded UI quads + 3-channel MSDF vector text; (3) **Scripting & C# FFI v2.0 (`monorok-script`, `api/engine.schema.toml`)** — expanded schema to 18 cross-language entrypoints (`physics.cast_sphere`/`apply_impulse`/`apply_torque_impulse`, `audio.set_emitter`, `anim.set_param`, `vfx.spawn_burst`, `ai.find_path_next`, `ui.push_caption`), `ScriptTimerScheduler`, and non-blocking local TCP `DapTcpServer`; (4) **Deterministic Rollback & UDP Multiplayer (`monorok-net`)** — `RollbackSession` snapshot ring + input prediction + fast-forward re-simulation, FNV-64 binary `MRKN` packet codec, 32-bit sliding ack reliability, `UdpNetEndpoint` (`std::net::UdpSocket`), `NetConditioner`, and `build_spatial_interest_deltas`; (5) **Clipmap Terrain, Wind Foliage & Open-World Streaming (`monorok-render`, `monorok-scene`, `terrain_foliage.slang`)** — texel-snapped `ClipmapTerrain` rings with outer-band morphing + 4-layer PBR splatting, `FoliageScatterField` frustum/distance/wind culling, and hysteresis-guarded `WorldPos64` `WorldSectorStreamer` ready for `Noolith` & `Daggerfall`. |
| 3.1 | 2026-11-23 | Completed cross-genre engine spectrum & Cargo Git-dependency ergonomics across all 5 flagship game archetypes (`Noolith`, `Daggerfall Remake`, `Freeport-7`, `Cannon Fodder`, `Command & Conquer`): (1) **Hardware Non-Opaque `RayQuery` Alpha-Cutout & Temporal Eye-Adaptation (`monorok-rhi-vk`, `monorok-render`, `solari_pbr_post_chain.slang`)** — `GpuRtTexturedMaterial::alpha_cutoff` + `CANDIDATE_NON_OPAQUE_TRIANGLE` UV/atlas alpha testing across primary, shadow, and GI rays (eliminating solid-quad shadow artifacts on foliage/grates) + asymmetric cone/rod `adapt_exposure_ev100_temporal`; (2) **RTS Lockstep & Tactical Grids (`monorok-core`, `monorok-ai`)** — integer-only `Q16.16` `Fix32`/`FixVec2` (`const fn sqrt`), 8-connected multi-goal Dijkstra `FlowField2D`, Bresenham LOS `FogOfWarGrid`, and `compute_squad_formation_slots`; (3) **6-DOF Spaceflight & Ballistic Intercept (`monorok-physics`)** — quaternion `SpaceflightState6Dof` (Newtonian `engine_kill_drift` + afterburner) and exact quadratic `compute_ballistic_lead_intercept`; (4) **Isometric Destructible Tilemaps, 8-Way 3D Billboards & Reverb Zones (`monorok-ui`, `monorok-render`, `monorok-audio`)** — `TilemapProjection::IsometricDiamond` forward/inverse picking, flipbook + destructible `TilemapLayer`, cylindrical Y-locked 8-angle `select_8way_sprite_angle` + `build_3d_billboard_quad`, and smooth 3D `ReverbZone3D` portal blending; (5) **Git-Dependency Ergonomics (`monorok`, `monorok-shader`, `monorok-cli`)** — automatic Cargo-checkout shader discovery (`engine_shaders_dir` / `builtin_shaders_dir`), optional `studio` feature (`monorok::studio`), and `save_screenshot_png`. |
| 4.0 | 2026-11-24 | Delivered `Monorok v4.0` direct Jolt Physics architecture port & end-to-end game-ready windowed runtime: (1) **Direct Jolt Physics Architecture Port (`monorok-physics` / `monorok::physics`)** — separated `NonMoving` (cached static) and `Moving` broadphase BVHs, Union-Find `IslandBuilder` with atomic per-island sleeping/waking and bit-identical parallel `JobPool` island solving (`step_deterministic_parallel`), split-impulse `NGS` angular/linear position solver, Jolt `ActiveEdges` internal-edge ghost-collision elimination on `TriMeshCollider`, `CompoundCollider` (Parallel Axis Theorem inertia) + `Cylinder` shapes, `CharacterVirtual` (`stick_to_floor_step_down`, dynamic rigid-body pushing, rotating platform `v + ω × r`), `VehicleConstraint` (`WheeledAckermann` + differential `TrackedTank` + anti-roll bars), and `Ragdoll` (`SwingTwist` cone-twist joints); (2) **Game-Ready Windowed Runtime (`monorok`, `monorok-rhi-vk`, `monorok-assets`, `monorok-platform`)** — `EngineAssetStore` retaining `.glb` meshes/materials + dynamic `N×N` `PbrAtlasPacker` `.png`/`.jpg` textures inside `VulkanPersistentRtScene` (`Engine::run_windowed` & `Engine::run_app_windowed`), GPU `UiTree` + `SpriteBatcher` compositing (`ui_msdf_composite.slang`), multi-format `8/16/24/32-bit` & `IEEE float` WAV + Ogg Hermite resampler in `LiveAudioBridge` (`load_wav_bytes`, `load_ogg_bytes`, `play_sfx_2d`/`3d`, `ReverbZone3D`), and Win32 cursor lock/hide + mouse delta/scroll/cursor queries on `EngineContext`. |
| 5.0 | 2026-11-24 | Delivered `Monorok v5.0` complete HighEnd GPU renderer & live runtime completeness: (1) **Complete HighEnd GPU Renderer (`shaders/pbr_gi_post.slang`, `monorok-rhi-vk::VulkanRenderer`, `monorok-render::renderer`)** — multi-lobe Disney/glTF 2.0 BSDF (`Clearcoat`, `Charlie Sheen`, `Subsurface`, Turquin multi-scatter GGX), ECS `PointLight` + `SpotLight` dynamic **`ReSTIR DI`** weighted reservoir sampling with soft-penumbra `RayQuery` shadows, persistent `4096`-cell World-Space `SHARC` Spatial Hash GI Radiance Cache, hybrid ray-traced glossy GGX specular reflections (`REN-H03`), ray-marched exponential volumetric fog + `RayQuery` crepuscular sun god-rays + spotlight shafts (`REN-M08`), `5×5` à-trous SVGF spatial denoiser, double-buffered `prevViewProj` 3D motion-vector temporal reprojection (`REN-008`), ping-pong GPU auto-exposure, DoF, motion blur, radial chromatic aberration, bloom, and `AgX Neutral` / `AgX Punchy` / `ACES Fitted` tonemapping; (2) **Zero-Copy Presentation & High-Res `256×256` PBR/Sprite Atlas** — single-submission 3-pass compute chain copying `final_rgba_buf` straight into `VkSwapchainKHR` (`vkCmdCopyBufferToImage`, zero CPU pixel roundtrips) at native `4K` resolution with live `WM_SIZE` resize; (3) **Textured GPU Sprites/Tilemaps, Automatic `.glb` Skeletal `BLAS` Skinning, Crossfaded Audio & `AppBuilder` Parity** — `csCompositeUiSpritesAndMsdf` (`SpriteBatcher` + `TilemapLayer` UV sampling), automatic `RuntimeSkinnedRig` pose + dual-buffer skinning + `ALLOW_UPDATE` `BLAS` refits, crossfaded looping `Music`/`Ambient` channels, and full `Engine::run_app_windowed` parity. |
| 5.1 | 2026-11-24 | Delivered `Monorok v5.1` Interactive HighEnd Optical/Weather Showcase & Live GPU Material/Weather Pipeline: (1) **Dielectric Glass Refraction, Caustic Focusing, 2-Bounce Standing Mirrors & GPU Weather (`shaders/pbr_gi_post.slang`)** — Snell entry/exit refraction + interior `RayQuery` Beer-Lambert absorption + Total Internal Reflection, focused refractive caustic hotspots (`traceShadowTransmittance`) across direct surfaces & volumetric beams, 2-bounce mirror-in-mirror reflections, and live GPU weather (`Clear`, `GoldenHour`, `OvercastFog`, `HeavyRain` rippling puddles & 3D rain streaks, `Thunderstorm` lightning flashes, `SnowBlizzard` upward snow accumulation & 3D snowflakes); (2) **Zero-Rebuild GPU Material Updates & Full ASCII MSDF Font** — `VulkanRenderer::update_materials` + `EngineAssetStore::update_material` (`RuntimeMaterialDesc::dielectric_glass`) + `WeatherMode` on `SceneEnvironment` + full `A`–`Z`/`0`–`9` Chlumsky multi-contour MSDF vector glyph atlas; (3) **5-Scene Interactive HighEnd Renderer Showcase (`games/game-bastion/src/showcase.rs`, `--showcase`, `monorok-cli showcase`)** — procedural UV spheres, biconvex lenses, fluted glass goblets, Cornell lab, volumetric lens beams, infinite mirror hall, twin spheres + subsurface candle, weather courtyard, and live clickable/draggable GPU settings HUD. |
| 6.0 | 2026-11-24 | Delivered `Monorok v6.0` Hardened Zero-Allocation Vulkan 1.3 Pipeline, SIGGRAPH Optical Leap & Signature Identity (`D-024`): renamed `monorok-jolt` to `monorok-physics`, implemented `FRAMES_IN_FLIGHT = 2` ring (`0` per-frame Vulkan allocations), `VK_GEOMETRY_OPAQUE_BIT_KHR` fast-path, `5`-mip ray-cone PBR/sprite atlas, `16×16` screen-tile UI/MSDF binning, 256-bin GPU histogram auto-exposure, `4,096`-ray atomic caustic photon splatting, `65,536`-cell 5-cascade jittered `SHARC` GI cache, spatiotemporal `ReSTIR GI` reservoirs, `ReBLUR` virtual-point specular reprojection, Wilkie hero-wavelength Cauchy spectral dispersion, Belcour-Barla Airy thin-film iridescence, 4 `ArtStyleMode` resolves, and live `SurfaceInteractionStamp` water ripples & snow tracks. |
| 6.2 | 2026-11-24 | Delivered `Monorok v6.1`–`v6.2` 3D Acoustic Simulation, Portal Diffraction & Echolocation AI (`AUD-009`, `AUD-010`): 3D Pinna HRTF elevation/front-back filter, Top-K multi-path `AcousticPortalGraph` tunnel/doorway diffraction + `extract_portals_from_wall_aabbs` + live portal opening/closing, 6-ray listener room probe (`Sabine RT60` + `StereoSlapbackDelay`), `PhysicsWorld`-coupled modal collision synthesis (`Stone`/`Metal`/`Glass`/`Wood`/`Water`/`Snow`), `AcousticAiSensor` portal-propagated NPC hearing, and GPU sonar wavefront rings (`SurfaceInteractionStamp::sonar_ping`). |
| 6.3 | 2026-11-25 | Delivered `Monorok v6.3` Raylib-inspired idiomatic Safe Rust 2D/3D ergonomics & 14 paired `2D ↔ 3D` examples (`D-025`): `Color`, `Rect`, `Circle`, `segment_intersection_2d`, `point_in_triangle_2d`, `Camera2D`, `ViewportRay`, `world_to_screen_px`, and `Ease` in `monorok-core`; immediate-mode GPU SDF `Canvas2D` + closure-scoped `CameraCanvas2D` + GPU capsule-SDF lines (`sdSegment2D`) in `monorok-ui`; `ProceduralImage` generators in `monorok-assets`; parametric 3D `RuntimeMeshAsset` builders in `monorok`; full desktop `KeyCode` keyboard map (`A`–`Z`, `0`–`9`, `F1`–`F12`, modifiers, punctuation); and `examples/` (`7` 2D + `7` 3D counterparts). |
| 6.4 | 2026-11-25 | Delivered `Monorok v6.4` Unified Windowed Host, Edge Input, `CameraRig3D` & Pure-2D GPU Fast-Path (`D-025`): unified `Engine::run_windowed` and `Engine::run_app_windowed` onto `drive_windowed_session` (`WindowedHostSession`), added `key_just_pressed` / `key_just_released` / `mouse_just_pressed` / `mouse_just_released` / `axis_1d` / `axis_2d` / `wasd_or_arrows_2d` (`PLAT-004`), added 5-mode `CameraRig3D` (`Orbit`, `FreeFly`, `FirstPerson`, `ThirdPerson`, `RtsPanZoom`), and added Pure-2D GPU fast-path in `VulkanRenderer::render_frame` bypassing 3D RT/GI/SVGF when `instances.is_empty()`. |
| 6.5 | 2026-11-26 | Completed `Monorok v6.5` Deep Engine Consolidation (`D-026`, `GEN-008`): promoted `PhysicsWorld` (`pub type JoltWorld = PhysicsWorld;`) with `World`-hosted zero-clone `ctx.physics_mut()`, `ctx.spawn_pbr_rigid_body`, `PhysicsSurfaceKind`, and `monorok_physics::ecs_sync` (`cast_ecs_ray_distance`, `sweep_ecs_sphere_distance`, `apply_ecs_linear_impulse`, `apply_ecs_angular_impulse`, `sync_physics_world_step`); unified `ArtStyleMode`, `DisplayTonemap`, and `WeatherMode` in `monorok-core`; shared `WindowHostControl` and `AudioHostQueue` across `EngineContext` (`Game`) and `AppBuilder` (`Plugin`); eliminated all remaining steady-state CPU `Vec` heap allocations in `UiTree`, `append_ui_gpu_batches_into`, `WindowedPersistentGpuCache`, and `LiveAudioBridge` (`SpatialAudioGraph::render_stereo_block<C: AsRef<[f32]>>`); integrated `SpriteBatcher` and `TilemapLayer` onto `Canvas2D` / `CameraCanvas2D`; and extracted shared Vulkan RT/atlas helpers into `vk_common`. |
| 7.0 | 2026-11-26 | Delivered `Monorok v7.0` Physics, Renderer & Modular Crate Architecture Upgrade (`D-027`, `GEN-008`, `PHY-001`..`PHY-007`, `REN-007`..`REN-008`, `REN-H02`..`REN-H06`): (1) **`PhysicsWorld` Performance & Accuracy Overhaul (`monorok-physics`)** — replaced `BTreeMap`/`BTreeSet` island & per-island solver maps with `O(1)` slot-indexed flat-slice buffers + sorted warm-start cache + linear merge-scan contact events (`0` steady-state solver heap allocations), upgraded `BvhAabbTree` with incremental fat-AABB refits (`update_or_rebuild`) + `O(N log N)` `select_nth_unstable_by` + zero-alloc `visit_ray`/`visit_swept_aabb`/`visit_point`/`visit_aabb` queries + oriented CCD (`sweep_ccd_toi`), added multi-child `CompoundCollider` contact accumulation + multi-point `solve_6dof_position_ngs`, and unified `DistanceJoint` into velocity-level 6-DOF Jacobian lever-arm `XPBD` `JointConstraint`s; (2) **HighEnd Renderer Resize, Motion Vectors & Multi-Pass SVGF (`monorok-rhi-vk`, `monorok-render`, `shaders/pbr_gi_post.slang`)** — added fast in-place `VulkanRenderer::resize_attachments` (preserving `BLAS`es, `5`-mip atlases, `SHARC` GI cache, and PSOs on `WM_SIZE`), sub-tick `alpha` transform interpolation, exact rigid-body (`prev_transform_3x4`) + dual-skinned (`refit_deformable_blas_with_prev`) GPU motion vectors + camera-teleport cut reset, two-pass Temporal-First (`gHistoryOut`) + Stride-2/Stride-1 (`13×13`) variance-guided B3-spline À-Trous Wavelet SVGF (`csSvgfAtrousWavelet` + `csSvgfTemporalAndCinematicPost`), multi-ring Karis bloom, and 5-tap denoised velocity-line motion blur; (3) **28-Crate Modularization & Deduplication** — extracted zero-dep `monorok-math`, pure 2D `monorok-2d`, and authoring `monorok-codecs`, relocated `SceneEnvironment` + `EngineAssetStore` into `monorok-scene` and `WindowedPersistentGpuCache` into `monorok-render`, pruned superseded `VulkanPersistentRtScene` (`vk_persistent_rt.rs` / `solari_pbr_post_chain.slang`), and preserved `100%` backwards-compatible re-exports on `monorok`. |
| 8.0 | 2026-11-27 | Delivered `Monorok v8.0` 6-Track Engine-Wide Architecture & Dual-Silicon Parity Upgrade (`D-028`, `GEN-008`): (1) **Safe 4-Wide SoA SIMD (`monorok-math`, `monorok-anim`, `monorok-audio`)** — `#[repr(C, align(16))]` `F32x4`, `Vec3x4`, and `Quatx4` auto-vectorized batches for frustum sphere culling, matrix point transforms, 4-joint `blend_local_poses`, and 4-voice `BiquadLowpassBank4` audio filtering; (2) **Bitset/Archetype ECS & Parallel Wave Scheduler (`monorok-ecs`)** — `O(1)` swap-remove `SparseSet`s with `64`-entity presence bitsets + `64`-way bitmask joins, SoA `ArchetypeStorage` (`integrate_linear_simd4`), `TaskGraph`-compiled `ParallelWaveSchedule`, inline zero-box `CommandBuffer` commands, and full custom-component PIE `WorldSnapshot`s; (3) **Register-Bytecode `LuauVm` & Hybrid Tables (`monorok-script`)** — `BytecodeChunk` + `BytecodeOp` + pre-resolved `HostBuiltinId` opcodes + reusable `reg_stack` (`0` steady-state call allocations) and hybrid `LuauTable` (`Vec` array + `BTreeMap` map); (4) **Zero-Alloc Parallel Physics Islands, Clipped Hull Manifolds & Angular CCD (`monorok-physics`)** — `par_manifolds_scratch`/`par_joints_scratch` `split_at_mut` parallel island slices, 4-point Sutherland-Hodgman tangent-clipped `GJK + EPA` `ConvexHull` & `HeightField` manifolds, and angular conservative advancement substepping; (5) **GPU Compute Skinning, `Visibility64Sample` Hi-Z, Hardware `BC7` `2D_ARRAY` & DirectX 12 Ultimate Parity (`monorok-rhi`, `monorok-rhi-vk`, `monorok-rhi-dx12`, `monorok-render`, `shaders/`)** — `csSkinVertices` + `csDownsampleHiZMip` (`shaders/gpu_skinning.slang`), live `VK_FORMAT_BC7_UNORM_BLOCK` mipmapped `2D_ARRAY` bindless upload, and live `Dx12Renderer` + `Dx12PersistentGpuCache` (`shaders/dx12_rt.slang`); (6) **Hitch-Free World Streaming & Studio UX (`monorok-scene`, `monorok-studio`)** — `AsyncWorldStreamingPipeline` (`JobPool` LZ4 `.mrkpak` decompression + per-frame upload ring), GPU `Visibility64Sample` cursor picking, and `Canvas2D` projected 3D gizmos + live profiler flamebars. |
| 9.0 | 2026-11-27 | Delivered `Monorok v9.0` Live Host Silicon Routing, Non-RT `Modern` GPU Rasterizer, In-Window `F12` Studio Overlay & Direct GPU Terrain/Foliage (`D-029`, `GEN-008`, `REN-001`, `REN-M01`..`REN-M05`, `TOOL-003`..`TOOL-005`, `SHD-003`..`SHD-004`): (1) **Live Host Wiring (`monorok-platform`, `monorok-physics`, `monorok-scene`, `monorok-render`, `monorok`)** — wired `WindowBackendPreference` (`Auto`, `Vulkan13`, `Dx12Ultimate` + `MONOROK_BACKEND`), `Dx12PersistentGpuCache::render_windowed_frame` UI/overlay/swapchain parity, default in-VRAM GPU compute skinning (`csSkinVertices`), hardware `BC7` `2D_ARRAY` material residency, and multi-core `JobPool` (`ParallelWaveSchedule::step_parallel` + `sync_physics_world_step_parallel`) into `Engine::run_windowed` and `Engine::run_app_windowed`; (2) **Hardware `Modern`-Tier GPU Rasterizer Fallback (`shaders/modern_vis64_pbr_raster.slang`, `monorok-rhi-vk::VulkanModernRasterPipeline`, `WindowedPersistentGpuCache`)** — zero-RT-extension Vulkan 1.3 compute rasterizer performing Sutherland-Hodgman near-plane clipping (`z >= 0.04`), lockless `InterlockedMax` Reverse-Z `1/z` depth prepass, deterministic `64`-bit `Visibility64` winner write, `Hi-Z` mip pyramid, Cook-Torrance GGX PBR + screen-space contact shadows + AgX, tiled UI/MSDF compositing, and zero-copy `VkSwapchainKHR` presentation; (3) **Live In-Window `F12` Studio Overlay & Automatic Hot-Reload (`monorok::live_overlay`, `WindowedPersistentGpuCache::reload_shaders`)** — `F12` `LiveInspectorOverlay` with 3D `ViewportRay` entity picking, `W`/`E`/`R` 3D gizmo ray-dragging, `F11` `PIE` pause + `F9` `WorldSnapshot` rollback, and 60-sample CPU frame-time flamebar HUD, plus background `DirectoryWatcher` live `.slang`/`.luau`/`.mrks` hot-reloading in `drive_windowed_session`; (4) **Direct GPU Terrain & Wind-Instanced Foliage (`RuntimeTerrainDesc`, `RuntimeFoliageLayerDesc`)** — heightfield terrain + frustum/distance-culled wind-sheared GPU foliage (`prev_transform_3x4` wind motion vectors) across Vulkan RT, Vulkan `Modern`, and DX12 Ultimate with `0` per-blade ECS entity overhead. |
| 10.0 | 2026-11-28 | Delivered `Monorok v10.0` `16×16` Tile-Binned SIMT `Modern` Rasterizer, Zero-Alloc DX12U 2-Frame Ring + GPU UI/MSDF, SIMD Frustum Culling + Auto Mesh LOD + 3D VFX, Atmospheric/PPE/Skinning Extensions & Zero-Alloc AI Solvers (`D-030`, `GEN-008`, `BUD-001`, `AI-001`): (1) **2-Stage `16×16` Tile-Binned 256-Lane SIMT `Modern` Rasterizer & Streaming Parity (`shaders/modern_vis64_pbr_raster.slang`, `VulkanModernRasterPipeline`)** — replaced 1-thread-per-triangle atomic scanlines with `csClearModernVisBuffers` (`O(tiles)`), `csRasterDepthPrepass` (Sutherland-Hodgman near-plane clipping + exact conservative linear half-plane `16×16` tile binning into `gProjectedTris`/`gModernTileBins`), and `csRasterVis64Write` (`[numthreads(16,16,1)]` cooperative `sModernTriBatch[32]` LDS batching + register-resident Reverse-Z `1/z` winner selection with `0` global depth atomics), plus sparse `8192×8192` PBR & `1024×1024` `ui_atlas` (`queue_ui_atlas_tile_update`, `upload_pbr_tiles_batch`) and incremental `append_meshes`; (2) **Zero-Alloc DX12U 2-Frame Ring, `.mrkpso` DXIL Cache, GPU UI/MSDF & Direct VRAM Swapchain Copy (`monorok-rhi-dx12`, `shaders/dx12_ui_composite.slang`, `shaders/dx12_rt.slang`)** — persistent `DX12_FRAMES_IN_FLIGHT = 2` mapped `UPLOAD` arena + persistent `DEFAULT` `TLAS`/scratch ring (`per_frame_dx12_allocations() == 0`), in-place `resize_attachments`, incremental `append_meshes`, `.mrkpso` DXIL disk cache, SM 6.6 `csDx12CompositeUiAndMsdf` GPU UI/MSDF compositor, and direct GPU `CopyTextureRegion` into `IDXGISwapChain3` (`zero_copy_presents() == 1`); (3) **SIMD Frustum Culling, Auto Mesh LOD, Live 3D GPU VFX & Atmospheric/UI Extensions (`monorok-scene`, `monorok-render`, `monorok`)** — 4-wide SIMD `cull_spheres_perspective_simd4`, deterministic vertex-clustered `RuntimeMeshAsset::generate_lod` + `build_auto_lod_chain` distance LOD switching, zero-ECS-entity velocity-stretched 3D billboard `RuntimeVfxEmitterDesc`, dual blended sky cubemaps, `512×512` `2D_ARRAY` textures, PPE curves, batch GPU skinning, and rotated/additive UI sprites; (4) **Zero-Alloc AI Solvers & Host De-Monomorphization (`monorok-ai`, `monorok-cli`, `monorok`)** — generation-stamped `NavMesh::find_path_into` (`NavPathScratch`, `O(visited)` A* + `SSFA`), persistent `1,024`-bucket linked-cell `CrowdSimulator` (`AI-001` `68.44 µs` for 64 agents), and `&mut dyn DynGame` host de-monomorphization holding `game-bastion.exe` at `2,096,640` bytes (`<= 2,097,152` `BUD-001`). |
| 11.0 | 2026-11-28 | Delivered `Monorok v11.0` Parallel Narrowphase & Binary Size Headroom, `Modern` Temporal `Hi-Z` Occlusion + Batch Skinning + PPE/Sky Parity, Complete DX12U Sprite/Atlas/Skinning/PPE Parity, Albedo-Demodulated SVGF + Indoor GI, and Zero-Stall Ring GPU Pass Telemetry (`D-031`, `GEN-008`, `BUD-001`, `PHY-002`, `REN-M01`, `GPU-002`, `PROF-002`, `TOOL-005`): (1) **Parallel Narrowphase, Lock-Free Island Slices & Cold-Crate Size Profile (`monorok-physics`, `Cargo.toml`)** — parallelized narrowphase manifold evaluation across `JobPool` (`collect_manifolds(pool)` + `narrowphase_hits_scratch`), replaced per-worker island `Vec` allocations with stack-grouped `split_at_mut` worker slices (`0` `Vec` or `Mutex` allocations per substep, bit-exact `DET-004` `state_hash`), and set `opt-level = "s"` on cold `monorok-studio`/`monorok-codecs`/`game-bastion` crates while keeping all hot runtime/math/ECS/physics/AI/audio/render/RHI crates at `opt-level = 3`, shrinking `game-bastion.exe` to **`1,928,192` bytes (`1,883.0 KiB`)** (`165.0 KiB` headroom under `BUD-001`); (2) **`Modern` Tier Temporal `Hi-Z` Occlusion Culling, Batch GPU Skinning & PPE/Sky Parity (`shaders/modern_vis64_pbr_raster.slang`, `shaders/gpu_skinning.slang`, `VulkanModernRasterPipeline`)** — added conservative temporal Reverse-Z `Hi-Z` GPU triangle occlusion rejection (`projectPrevCamToScreenPx` against `gHiZMip1`, `readback_occluded_tris()`), intra-frame `groupshared uint sTileMinDepthBits` LDS early-out, zero-readback `csSkinModernVerticesBatch` inline GPU skinning, and `skyTint`/clouds/`.ppe` post parity; (3) **Full DX12U Parity + Albedo-Demodulated SVGF, `16×` Aniso `1K` `2D_ARRAY` & Indoor GI (`monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-render`, `shaders/dx12_*.slang`, `shaders/pbr_gi_post.slang`)** — expanded `Dx12Renderer` to 10 root descriptors (`b0`, `t0..t7`, `u0`) with `256`-tile PBR/4-layer terrain splat & `16`-tile `ui_atlas` streaming, textured/rotated/UV-turned/additive 2D sprites (`csDx12CompositeUiAndMsdf`), in-command-list DXR 1.1 deformable `BLAS` refits (`update_deformable_mesh`), and `.ppe`/sky parity, plus Vulkan SVGF albedo demodulation, `16×` anisotropic `1024×1024` `2D_ARRAY`, sky-occluded + punctual indoor GI bounce, and partial-slope dark eye adaptation; (4) **Zero-Stall Ring GPU Pass Telemetry & `F12` GPU HUD (`monorok-core`, `monorok-rhi-vk`, `monorok-render`, `monorok::live_overlay`)** — added per-ring-slot 5-query `VkQueryPool` pass timestamps (`GpuFrameTimings`, `Profiler::ingest_gpu_timings`, `VkPhysicalDeviceLimits::timestampPeriod`) resolved on `N - 2` timeline semaphore completion (`0` pipeline stalls) and rendered as a live pass breakdown + stacked GPU flamebar inside the `F12` `LiveInspectorOverlay` HUD. |
| 12.0 | 2026-11-28 | Delivered `Monorok v12.0` GPU-Driven 64-Tri Meshlet Cluster Culling (`Modern`), GPU `FSR 1.0 EASU+RCAS` Upscaler + DX12U Temporal/Spatial `SVGF` & Timestamps, Zero-Stall Inline Mesh/`BLAS`/`BC7` Streaming Ring, and Hierarchical ECS + Persistent Contact Manifolds + Editable `F12` Studio HUD (`D-032`, `GEN-008`, `BUD-001`, `ENT-006`, `PHY-004`, `REN-M01`, `REN-M06`, `AST-008`, `PROF-002`, `TOOL-003`..`TOOL-005`): (1) **GPU-Driven 64-Tri Meshlet Cluster Culling on `Modern` Tier (`shaders/modern_vis64_pbr_raster.slang`, `VulkanModernRasterPipeline`)** — replaced `O(triangles)` CPU instance expansion with `O(instances)` `ModernMeshletJob` emission (`MAX_MODERN_MESHLET_JOBS = 65,536`, `4.19M` triangles/frame capacity) + `[numthreads(64,1,1)]` GPU meshlet bounding-sphere frustum & temporal Reverse-Z `Hi-Z` rejection (`readback_culled_meshlets()`); (2) **GPU `FSR 1.0 EASU+RCAS` Upscaler & DX12U `SVGF` + `ID3D12QueryHeap` Timestamps (`shaders/temporal_upscale_fsr.slang`, `shaders/dx12_rt.slang`, `VulkanRenderer`, `VulkanModernRasterPipeline`, `Dx12Renderer`)** — added zero-reallocation `set_render_scale(scale, sharpness)` (`0.50..=1.0`, `csFsrEasuRcasUpscale` 12-tap directional `EASU` + 5-tap `RCAS` before native-resolution UI/MSDF compositing), upgraded `Dx12Renderer` with double-buffered motion-vector temporal `SVGF` (`gHistoryIn`/`gHistoryOut`) + shared-memory `3×3` depth-edge-stopping spatial `SVGF`, and wired per-ring-slot `ID3D12QueryHeap` (`EndQuery` + `ResolveQueryData` + `GetTimestampFrequency`) into `GpuFrameTimings` and the `F12` HUD; (3) **Zero-Stall Inline Mesh/`BLAS` & Persistent `BC7` Material Streaming Ring (`vk_common.rs`, `vk_renderer.rs`, `vk_modern_raster.rs`, `vk_gpu_skin_bc7.rs`, `gpu_runtime.rs`)** — eliminated `vkQueueWaitIdle` stalls during `append_meshes` by recording `cmd_copy_buffer` + `cmd_build_as` inline inside the active frame command buffer with `N - 2` timeline-semaphore retirement (`mesh_streams_executed`), paired with persistent `VulkanBc7MaterialArray` (`upload_layer_mips`) and per-frame byte-budgeted texture uploads (`set_streaming_upload_budget_bytes`); (4) **ECS Hierarchy Propagation, Persistent Manifolds & Editable `F12` Studio HUD (`monorok-ecs`, `monorok-physics`, `monorok::live_overlay`)** — added `LocalTransform` + zero-allocation topological `HierarchyPropagateSystem` (in `ParallelWaveSchedule` & `Engine` defaults), local-space persistent contact manifold anchor reprojection (`persistent_manifold_hits`, bit-exact `DET-004`), and 64-entry `Ctrl+Z`/`Ctrl+Y` undo/redo, `[`/`]` live property scrubbing, and `Ctrl+S` `.mrks` export in `LiveInspectorOverlay` while holding `game-bastion.exe` at **`1,979,392` bytes (`1,933.0 KiB`)**. |
| 13.0 | 2026-11-29 | Delivered `Monorok v13.0` DX12U `DEFAULT` VRAM + `FSR` + Zero-Stall Streaming Parity, GPU `vkCmdDispatchIndirect` + Two-Phase `Hi-Z` Occlusion, Persistent `65K` GPU Compute VFX (`Hi-Z`/`G-Buffer` Collisions + `SHARC` GI), and `FootIkRig` + Active Ragdoll Blend + 1-Pixel GPU `F12` Picking + Compact Rollback + `< 64 KiB` Streaming Audio (`D-033`, `GEN-008`, `BUD-001`, `GPU-002`, `REN-M01`, `REN-M06`, `ANIM-002`..`ANIM-004`, `AUD-006`, `DET-004`, `TOOL-003`..`TOOL-005`): (1) **DX12U GDDR7 `DEFAULT` VRAM Residency, `FSR 1.0` & Zero-Stall Streaming/`BC7` Parity (`monorok-rhi-dx12`, `shaders/dx12_rt.slang`, `shaders/temporal_upscale_fsr.slang`)** — migrated `Dx12Renderer` static vertex/index/material buffers to `D3D12_HEAP_TYPE_DEFAULT` VRAM, added zero-stall inline `append_meshes` (`CopyBufferRegion` + `BuildRaytracingAccelerationStructure` with `N - 2` fence retirement, `mesh_streams_executed`), wired `DXGI_FORMAT_BC7_UNORM` `2D_ARRAY` (`t8`, `s0`) + byte-budgeted texture uploads (`set_streaming_upload_budget_bytes`), and added DXIL `csFsrEasuRcasUpscale` (`set_render_scale` `0.50..=1.0`); (2) **GPU `vkCmdDispatchIndirect` & Two-Phase `Hi-Z` Disocclusion Rescue (`shaders/modern_vis64_pbr_raster.slang`, `VulkanModernRasterPipeline`)** — added `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT` `csFinalizeProjectedTriIndirectArgs` + `vkCmdDispatchIndirect` compaction (`0` empty raster workgroups) and Two-Phase `Hi-Z` meshlet culling (`Phase 1` visible raster -> `csRefreshModernHiZMip1FromBestDepth` -> `Phase 2` `csRetestPhase2DisoccludedMeshlets` + `csRasterDepthPrepassPhase2`, `readback_phase2_rescued_meshlets()`); (3) **Persistent `65K` `DEVICE_LOCAL` GPU Compute VFX (`VulkanGpuVfxPool`, `shaders/vfx_particles.slang`)** — `65,536`-slot in-VRAM particle simulation (`GpuVfxEmitterCmd`), deterministic ring-slice spawning, `Hi-Z` (`Modern`) & `G-Buffer` surface-normal (`HighEnd`) depth collisions, `65,536`-cell `SHARC` GI bounce lighting, and `16×16` tile-binned soft-particle compositing (`readback_gpu_vfx_counters`); (4) **Foot IK, Active Ragdoll Blend, 1-Pixel GPU `F12` Picking, Compact Rollback & Streaming Audio (`monorok-anim`, `monorok-physics`, `monorok-net`, `monorok-audio`, `monorok-rhi-vk`, `monorok-render`, `monorok`)** — added `FootIkRig` (`solve_foot_ik_and_pelvis`), `Ragdoll::drive_toward_world_targets` + `blend_pose_with_ragdoll`, 1-pixel GPU `pick_selection_id_at_px` / `read_gbuffer_hit_at_px` + `Shift+Click` multi-selection + `Ctrl+D` duplication in `LiveInspectorOverlay`, dynamic-only `PhysicsSnapshot` `RollbackSession`, and `32 KiB` (`< 64 KiB`) Hermite-resampled `StreamingAudioTrack` while holding `game-bastion.exe` at **`2,072,064` bytes (`2,023.5 KiB <= 2.00 MiB`)**. |
| 14.0 | 2026-12-02 | Delivered `Monorok v14.0` (`0.14.0`) Full 4-Track Engine Refinement, CPU/SIMD8/GPU Bottleneck Sweep, High-Impact Feature Suite & 5 Industry-First Monorok Primitives (`D-034`, `GEN-008`, `BUD-001`..`BUD-009`, `DET-005`..`DET-006`, `PHY-008`..`PHY-010`, `ANIM-005`..`ANIM-006`, `AST-007`, `TXT-003`, `REN-H10`, `AUD-011`, `ENT-012`): (1) **Structural Refinements** — unified Vulkan/DX12 frame prep (`frame_prep::PreparedFramePacket`), shared `shaders/modules/*.slang` + transitive `.mrkpso` hashing, `CustomGpuComputePassDesc`, and dynamic macOS `Metal.framework`/`libobjc` FFI; (2) **CPU & GPU Bottleneck Elimination** — `PersistentJobPool` (`0` per-frame thread spawns) + lock-free `JobPool`, 8-wide 256-bit Safe SIMD (`F32x8`/`Vec3x8`), zero-alloc ECS waves & flat-`Vec` hierarchy propagation, `O(1)` generation-stamped physics warm-start hash + island graph coloring, non-blocking `try_lock` amortized audio, `LuauTable::int_map` + fast numeric VM opcodes, `UiTree` layout generation cache, off-thread `BC7` streaming, `16×9×24` 3D Clustered Light Grid (`csBuildClusteredLightGrid`) + 4-candidate GI RIS + `8×8` tile-coherent branching, single-call batched multi-rig `BLAS` refits, 2-barrier coalesced atlas uploads, `0`-call steady-state cached descriptors, dedicated Vulkan `AsyncCompute`/`Transfer` queues, and `monorok-cli bench --gpu` (`4.566 ms` HighEnd / `0.739 ms` Modern with 32 lights on RTX 5070 Ti); (3) **High-Impact Features** — 4-cascade `VSM` shadows (`shaders/vsm_shadow.slang`), GPU `DBuffer` OBB decals (`shaders/gpu_decals.slang`), temporal `80×45×48` 3D froxel volumetric fog + local fog volumes (`shaders/froxel_fog.slang`), GPU compute `BC1`/`BC7` Mode 6/`BC6H_UF16` compressor (`shaders/gpu_bcn_compress.slang`), DX12U `ID3D12CommandSignature` + `ExecuteIndirect` Two-Phase `Hi-Z` culling + `65,536`-slot `Dx12GpuVfxPool` (`shaders/dx12_vfx_indirect.slang`), substepped `XPBD` `ClothPatch` & coupled `RopeChain`, mass-conserving 3D Voronoï convex fracture (`fracture_box_voronoi`), `F32x8` `MotionMatchingDatabase` + `InertializedMotionMatcher` + `LedgeMantleIkRig`, `.mrkvid` `YCoCg420` motion-compensated video streaming, and dynamic multi-script UTF-8 (`Cyrillic`/`Latin-1`/symbols) `DynamicMsdfFontAtlas`; (4) **5 Industry-First Monorok Primitives** — Causal Time-Branching `MultiverseEngine` (`fork_timeline`, parallel futures, translucent ghost overlays, `commit_timeline`) + `ForesightTacticalPlanner`, always-on `< 512 KiB` `.mrkflight` `HolographicFlightRecorder` + `FlightScrubber` (`monorok-cli inspect-flight`), Single-`TLAS` Unified Wave-Physics Field (`shaders/wave_field_probes.slang`), "One-Truth" `PhysicalSubstance` SI material tensor, and `PerceptualLodScheduler`, holding `game-bastion.exe` at **`2,062,336` bytes (`2,014.0 KiB <= 2.00 MiB`)**. |
| 15.0 | 2026-12-02 | Delivered `Monorok v15.0` (`0.15.0`) Second-Wave 8 Industry-First Monorok Primitives + `opt-level = "z"` Cold-Crate Binary Density (`D-035`, `DET-007`..`DET-010`, `PHY-011`..`PHY-012`, `REN-H11`..`REN-H12`, `AUD-012`, `NET-005`): (1) **Holographic "Bret Victor" Live-Code Time Re-Projection (`TemporalHotReloadSession`)** — re-simulates recent recorded inputs under hot-reloaded `.luau`/gameplay logic in microseconds, emitting Old-vs-New 3D trajectory ribbons & translucent ghost overlays and splicing live state onto `T_now`; (2) **Thermodynamic-Structural-Optical Continuum (`EntropySharcGrid` + `shaders/entropy_sharc.slang` + `fracture_body_under_entropy`)** — co-addressed `65,536`-cell continuum coupling homologous Young's modulus annealing, Kirchhoff modal pitch shifts, sub-DBTT cryogenic steel embrittlement, Biot-number biaxial thermal-shock Voronoï shatter, latent-heat quench steam VFX, and Draper-point (`798 K`) Planck blackbody `SHARC` GI injection; (3) **Inverse Causal Physics Solver (`InverseTimelineSolver`)** — zero-gradient Halton + parallel Nelder-Mead stencil optimizer solving discontinuous 6-DOF bounce and real 3D Voronoï fracture choreography (`solve_voronoi_shrapnel_choreography`); (4) **Counterfactual Delta-Debugging (`CounterfactualMinimizer` + `monorok-cli minimize-flight`)** — parallel Andreas Zeller `ddmin` isolating 1-minimal causal entity sets and minimal triggering input sequences into sealed `.mrkflight` witnesses; (5) **Coverage-Guided Symbiotic Scene Prover (`InvariantSwarmProver` + `monorok-cli prove-scene`)** — `65,536`-bit AFL-style novelty search exploring reachable parkour/physics states across all CPU cores to falsify `SceneInvariant`s; (6) **"Butterfly-Clipped" Causal Subgraph Rollback (`CausalIslandRollbackSession` + `PhysicsWorld::fork_causal_subgraph`)** — re-simulates `< 5%` of a 200+ body open world on late remote inputs with bit-exact convergence; (7) **Same-Frame Sparse-Brick CSG (`LiveProceduralBlas`, `SparseBrickCsgVolume` + `shaders/sparse_brick_csg.slang`)** — dirty `8³` Surface-Nets iso-meshing into GPU `BLAS` `RuntimeMeshAsset`s, `TriMesh` colliders, and breached acoustic/`NavMesh` apertures; and (8) **Finite-Velocity Metric Event Cones (`CausalWaveBus`)** — physical wavefront arrival delays, 3D Doppler, and closed-form stationary-phase Huygens Supersonic Mach Cones (`sin(mu) = 1 / M`), while shrinking `game-bastion.exe` by `123 KiB` down to **`1,936,384` bytes (`1,891.0 KiB <= 2.00 MiB`, `157.0 KiB` headroom)**. |
| 16.0 | 2026-12-02 | Delivered `Monorok v16.0` (`0.16.0`) Horizon-3 8 Industry-First Monorok Primitives (21 Total Unconceived Primitives, `D-036`, `ENT-013`, `AI-006`..`AI-007`, `REN-H13`..`REN-H14`, `AUD-013`..`AUD-014`, `PHY-013`, `ANIM-007`, `DET-011`, `NET-006`, `SER-004`, `TOOL-007`): (1) **Subjective Epistemic Belief Worlds (`EpistemicBeliefWorld`)** — `< 4 KiB` per-observer subjective delta snapshots, Gaussian KL-divergence stealth surprise events (`MissingExpectedObject`, `DisplacedObject`), and `StaleMemoryGhost` viewport materialization; (2) **Maxwell Electromagnetic & Diegetic Spectrum Transport (`DiegeticSpectrumField` + `shaders/spectrum_transport.slang`)** — conductor skin-depth Faraday cages (`STRUCTURAL_STEEL`), dielectric moisture absorption, WASAPI radio static SNR, Shannon netlink bandwidth, and Fresnel-Kirchhoff diffraction through `LiveProceduralBlas` CSG breaches; (3) **Predictive Neuromuscular Motor Cortex (`PredictiveMotorCortex`)** — parallel short-horizon `LIPM` + Coulomb friction-cone + flywheel-arm `MPC` synthesizing snow stride shortening, contra-lateral heavy-load spine lean, and injured-actuator limping gaits with `0` mocap clips; (4) **Time-Gated Photon Transport & Confocal `NLOS` Lidar (`ConfocalNlosScanner` + `evaluate_tof_gated_radiance` + `shaders/tof_nlos_lidar.slang`)** — femto-photography pulse gating, special-relativistic Doppler shift, and around-the-corner `90°` blind-corridor confocal ellipsoidal backprojection; (5) **Aeroacoustic Vortex-Shedding & Cavity-Resonance Synthesizer (`AeroAcousticSynth`)** — zero-allocation Roshko-Strouhal katana/maul vortex whistling (`Curle U^6` scaling) and Rossiter/Helmholtz cracked-doorway howling; (6) **Cross-Vendor Bit-Exact `Q16.16` Dual GPU/CPU Lockstep Field (`IsomorphicComputeField` + `shaders/isomorphic_q16_field.slang`)** — IEEE-754-free 32-bit `Q16.16` (`q16_mul_exact32`) lockstep cellular smoke/fire/gas simulation; (7) **Adversarial Co-Evolutionary Level & Stealth Architect (`AdversarialSceneCompiler` + `monorok-cli compile-encounter`)** — parallel evolutionary `NavMesh`/sightline `.mrks` stealth encounter compiler; and (8) **Topology-Invariant Semantic Causal Save Algebra (`LandmarkSaveJournal`)** — `< 8 KiB` `StableId` landmark-relative `.mrksave` journals surviving room relocation, `90°` rotations, and furniture changes. |
| 17.0 | 2026-12-02 | Delivered `Monorok v17.0` (`0.17.0`) Horizon-4 8 Industry-First Monorok Primitives (29 Total Unconceived Primitives, `D-037`, `PHY-014`..`PHY-016`, `AUD-015`, `AI-008`..`AI-010`, `REN-H15`..`REN-H16`, `REN-M11`, `AST-010`, `RES-003`): (1) **Progressive Structural Load-Path & Collapse Graph (`StructuralEquilibriumGraph`)** — zero-idle-jitter static buildings coupled to `PhysicalSubstance` + `EntropySharcGrid` Eurocode-3 fire-softened Euler buckling (`P_crit(T)`), pre-collapse Kirchhoff groans, and domino promotion to dynamic 6-DOF bodies; (2) **Solid-Borne Seismic & Impedance-Matched Vibration Network (`LithicWaveNetwork`)** — compressional P-wave propagation (`5,110 m/s` steel, `3,650 m/s` concrete), exact `4 Z_1 Z_2 / (Z_1 + Z_2)^2` impedance reflection (`FRESH_SNOW` isolation mats), and 3-sensor TDOA footstep triangulation; (3) **Retinal Contrast, Motion-Energy & Specular Scope-Glint Cortex (`PerceptualSalienceCortex`)** — Weber-Fechner target-vs-background BSDF camouflage, peripheral magnocellular motion energy, and `> 50,000 nit` Cook-Torrance GGX `300 m` solar scope glints; (4) **Diegetic Kirchhoff Power-Grid, Short-Circuit & Electro-Thermal Solver (`KirchhoffGridSolver`)** — zero-steady-state-allocation nodal `G * v = i` solver with material-derived conductivity (oak insulator vs steel crowbar short), supercapacitor brownouts, `EntropySharcGrid` $I^2 R$ Joule heating, plasma arc VFX, and $I^2 t$ breakers; (5) **Metallurgical Biography & Iridescent Temper-Scar Tensor (`ChronoSurfaceHistory`, `RuntimeMaterialDesc::from_aged_substance`)** — `16 B` `#[repr(C, align(16))]` biography evolving Airy straw/violet/blue temper-oxide `thin_film_nm`, `Fe3O4` mill scale, pyrolysis char, and Archard abrasive polishing; (6) **Buoyant Chemosensory Plume, Upwind Scent & `O2` Depletion Field (`ChemosensoryPlumeField`, `shaders/chemosensory_plume.slang`)** — 3-layer `Q16.16` integer-lockstep floor heavy toxin, upwind/downwind scent tracking, ceiling hot smoke, and sealed-vault `O2` fire starvation; (7) **Pre-Cognitive Speculative Intent Asset & `VSM` Streamer (`SpeculativeSectorStreamer`)** — parallel 6-branch T-junction `SectorCoord` & `VSM` page prefetcher; and (8) **Self-Healing ACID Tick Micro-Transactions (`TransactionalTickSandbox`)** — atomic `T -> T - 1` `NaN`/blowup rollback, `FaultDomainId` quarantine, `< 128 KiB` `.mrkflight` capsule, and inline same-frame re-commit. |
| 18.0 | 2026-12-03 | Delivered `Monorok v18.0` (`0.18.0`) Horizon-5 12 Industry-First Monorok Primitives (41 Total First-Principles Primitives, `PHY-017`..`PHY-021`, `REN-H17`..`REN-H20`, `REN-M12`, `AUD-016`..`AUD-017`, `AI-011`..`AI-014`, `DET-012`..`DET-013`, `TOOL-008`) + [docs/FLAGSHIP_GAMES_AND_DESIGN_PSYCHOLOGY.md](docs/FLAGSHIP_GAMES_AND_DESIGN_PSYCHOLOGY.md): (1) **Coupled Stefan Solid–Liquid–Gas Phase-Transition Continuum (`PhaseChangeContinuum`)** — enthalpy-porosity fusion/boiling plateaus, viscous melt slump + recrystallization into load-bearing solid cells, and sealed-vault `IdealGas` steam overpressure; (2) **Galvanic Electro-Chemical Corrosion & Sacrificial Anode Cell (`GalvanicCorrosionCell`)** — standard electrode potentials, Faraday seawater mass loss, zinc cathodic protection, and `> 1.23 V` `H2` electrolysis; (3) **Triboelectric Surface-Charge & Paschen Breakdown Field (`TriboelectricChargeField`)** — frictional ash/wind charging, corona pre-warning Dual-Signifiers, and altitude-scaled Paschen spark arcs; (4) **Non-Euclidean `SIM(3)` Conformal Portal Manifold (`MetricPortalManifold`)** — scale-changing portal traversal (`m' = s^3 m`, `f' = f / s`) and multi-hop ray continuation; (5) **Configurable Finite-`c` Lightcone Relativity (`CausalLightconeRelativity`)** — retarded worldline intersection, Lorentz dilation, aberration, and relativistic Doppler RGB shift; (6) **Unscripted Physical Crime-Scene Reconstruction (`ForensicCausalGraph`)** — Newton-cooling age inversion and substance contact transfer timeline deduction; (7) **Non-Telepathic Multi-Agent Epistemic Rumor & Radio Deception (`MemeticGossipNetwork`)** — Faraday-gated UHF/voice gossip, hop uncertainty inflation, and spoofed radio decoys; (8) **Live Hydraulic Stream-Power & Talus Repose Erosion (`GeomorphicErosionField`)** — storm gully carving, lithology hardness masks, alluvial deposition, and scree slumping; (9) **`SHARC`-Lit Flora Growth, Shade Dieback & Rothermel Wildfire (`PhototropicBiomeField`)** — PAR photosynthesis, roof-shadow moss succession, windward wildfire, and ash regrowth; (10) **Brewster Photoelastic Stress-Optics & Kaiser/Voight Forewarning (`PhotoelasticStressOptics`)** — Michel-Lévy rainbow stress fringes and hyperbolic pre-rupture creak acceleration; (11) **Time-of-Flight Acoustic-Impedance Biosonar (`ChronoAcousticEchoTomography`)** — `Z = rho * c_L` material-classified echolocation returns; and (12) **Multi-Archetype Game-Balance & Sequence-Break Prover (`SymplecticContractSynthesizer`)** — parallel `JobPool` raider/speedrunner/stealth contract verification with 3D exploit witnesses. |
| 19.0 | 2026-12-03 | Delivered `Monorok v19.0` (`0.19.0`) Horizon-6 12 Industry-First Monorok Primitives (53 Total Primitives, `PHY-022`..`PHY-025`, `AUD-018`..`AUD-019`, `REN-H21`..`REN-H24`, `AI-015`..`AI-018`, `DET-014`, `AST-011`): (1) **Faraday–Lenz Eddy Braking & Railgun Lorentz Field (`LorentzEddyBrakeField`)**; (2) **Direct & Converse Piezoelectric Coupler (`PiezoMechanoElectricCoupler`)**; (3) **Bernoulli Cavitation, Silent-Sub RPM & Supercavitation (`BernoulliCavitationWake`)**; (4) **Eikonal Thermal/Gas Refractive Mirage Ray Tracer (`MirageRefractiveGradient`)**; (5) **Janssen Silo Arching & Shear-Thickening Quicksand (`GranularJammingVault`)**; (6) **Geometry-Only Phononic Bandgap Cloaking Lattice (`PhononicBandgapMetamaterial`)**; (7) **Biochemical Rhodopsin Dark-Adaptation & `655 nm` Red-Light Retina (`ScotopicPhotopigmentRetina`)**; (8) **Rescorla–Wagner Associative Threat Conditioning & Habituation (`PavlovianThreatConditioner`)**; (9) **Recursive 2nd-Order Theory-of-Mind Bluff & Feint Planner (`TheoryOfMindDeceptionPlanner`)**; (10) **Gray–Scott Turing Reaction–Diffusion Morphogenesis (`TuringMorphogenesisShader`)**; (11) **`O(1)` Invertible 64-Bit Feistel Space-Time Seed Oracle (`FeistelStarField`)**; and (12) **Active Chromatophore Bandwidth & Mutual-Information Camouflage (`ErgodicInformationCamouflage`)**. |
| 20.0 | 2026-12-03 | Delivered `Monorok v20.0` (`0.20.0`) Horizon-7 Spaceflight & Orbital Wave — 12 Space-Native Primitives (**65 Total First-Principles Engine Primitives**, `ASTRO-001`..`ASTRO-012`, `PHY-026`..`PHY-034`, `AUD-020`, `AI-019`, `RES-004`, `NET-007`): (1) **4th-Order Yoshida Symplectic N-Body, `L1`–`L5` Lagrange & Hohmann Propagator (`SymplecticOrbitalPropagator`)**; (2) **Nested `f64` Barycentric -> Spin-Ring -> Walking-Deck Pseudoforce Bridge (`NestedInertialFrameBridge`)**; (3) **Live-`CoM` 6-DOF RCS Control Allocation & Reaction-Wheel Saturation (`RcsControlAllocationMatrix`)**; (4) **Choked-Nozzle Sonic Decompression, Breach Thrust & Vacuum Silence (`ChokedBlowdownHullBreach`)**; (5) **Vacuum Stefan–Boltzmann Radiator Wings & Heat-Sink Loop (`StefanBoltzmannRadiatorLoop`)**; (6) **Cryo-`LH2` Bolometric `2.7 K` CMB Space IR Stealth (`CryoBolometricSpaceStealth`)**; (7) **Sutton–Graves Aerocapture Heating, Ablation & Plasma RF Blackout (`SuttonGravesAerocaptureSheath`)**; (8) **Christiansen `10 km/s` Whipple-Shield Spallation & Gabbard Debris Clouds (`WhippleHypervelocitySpall`)**; (9) **Magnetospheric Radiation Belts, Water Shelters & 2-of-3 `TMR` Avionics (`MagnetosphericRadiationBelt`)**; (10) **Gravity-Gradient Tidal Torque, Roche Limit & `I x B` Electrodynamic Tethers (`ElectrodynamicTetherGravityGrad`)**; (11) **Laser/Solar Photon-Sail Momentum & Pitted-Mirror Meltdown (`PhotonSailRadiationPressure`)**; and (12) **Light-Lag Deep-Space Command Queues & Tight-Beam Laser Doctrine (`RelativisticDeepSpaceComms`)**. |
| 20.1 | 2026-12-03 | Delivered **Monorok Immediate-Mode GUI (`monorok-ui::immediate::ImmediateUi`, `UI-002`)** & **Interactive Game Creator Studio (`monorok::CreatorEditor`, `monorok-cli editor`, `monorok_ui_game_editor`, `TOOL-009`)** grounded in [docs/IMMEDIATE_UI_AND_EDITOR_HCI.md](docs/IMMEDIATE_UI_AND_EDITOR_HCI.md): borrow-free 4-layer scissor-clipped `Canvas2D` z-staging (`EngineContext::ui_input`), non-overlapping `AreaSplitLayout` with draggable dividers & `Ctrl+Space` maximize, dual-mode arithmetic `DragValue` scrubbers (`eval_math_expr` supporting `360/8`, `1.5*4`) with atomic Undo coalescing & Right-Click reset, connected `XYZ` vector strips, Kurtenbach–Buxton `Shift+A` radial pie menus, `F3` fuzzy command palette with inline hotkey badges, modal `G / R / S` (`X/Y/Z` axis lock, `Shift` fine, `Ctrl` snap, `RMB` cancel) + 3D viewport gizmos, and `< 0.3 ms` Play-In-Editor (`F5`) with a built-in playable 3rd-person physics/collectible loop & bit-exact scene restore. |
| 21.0 | 2026-12-03 | Delivered **Wave v21.0 (`#66`–`#73`) Ballistics, Detonation Continuum, Rainfall Hydrology & Synoptic Weather-Transition Primitives** (`ExternalBallisticsSolver6Dof` `PHY-035`, `SupersonicCrackBoomWavefront` `PHY-036 · AUD-021`, `BallisticInterceptEnvelope` `PHY-037 · AI-020`, `DetonationBlastWaveField` `PHY-038 · AUD-022`, `MarshallPalmerRainSpectrum` `PHY-039 · OPT-010 · AUD-023`, `PluvialCanopyHydrology` `PHY-040 · REN-H25`, `SynopticWeatherFrontContinuum` `PHY-041 · REN-H26`, `CryogenicSurfaceGlazing` `PHY-042 · REN-H27`), upgraded 6-DOF `solve_6dof_position_ngs` with live local-space surface anchors & `CharacterVirtual` capsule depenetration so stacked/colliding crates never interpenetrate or drift untouched, and expanded `CreatorEditor` (`monorok_ui_game_editor`) with multi-select marquee & `Ctrl+P` hierarchy parenting, `ImmediateUi::node_canvas` Bezier node graphs, live Luau 3D trajectory ribbons, deformable terrain sculpting, `.mrks` & Turing PBR texture shelves, and live `PIE` ballistics/blast/weather controls; finalized `0.21.0` clean-room security/soundness hardening (`0` open Blocker/High, `19/19` non-equivalent mutants killed), 7-layer DIP Kahn-DAG enforcement, Parnas modularization across `monorok-physics`, `monorok-rhi-vk`, `monorok-rhi-dx12`, and `monorok-render`, `[profile.release-dist]` `BUD-001` (`1,803.5 KiB <= 2,048 KiB`), and automated CI fitness gates. |
| 21.1 | 2027-01-02 | Delivered **Quality/Visuals/MT Sweep (Waves 2–6, `D-041`, [ADR 0002](docs/decisions/0002-wave2-6-aaa-rt-threading-zero-alloc-and-parnas-modularization.md))**: (1) **Zero-Alloc Deformable Scene API & Feature Gates** — added `EngineAssetStore::{update_deformable_mesh_slices, update_deformable_mesh_with_uvs_and_colors_slices, mutate_deformable_mesh_in_place}` (retiring downstream Noolith `AR-001`) plus explicit `editor` / `dev-overlay` Cargo feature gates on `monorok`; (2) **Modular Slang Shaders & 5 AAA RT Passes (`REN-H07`)** — split `pbr_gi_post.slang` into 8 `shaders/modules/*.slang` headers + `shaders/froxel_fog_rt.slang` with transitive `.mrkpso` cache hashing, delivering shadowed RT Froxel Fog, hybrid SSR+RTGI, Volumetric God-Rays + Dual-Kawase Bloom, dynamic Rain Wetness/Puddles, and GPU Foliage Wind + inline BLAS refits; (3) **Persistent Multi-Threading, SIMD FMA, Staging Ring & Lock-Free Audio** — persistent `JobPool`, SIMD FMA (`monorok-math`), parallel narrowphase + graph-colored island solver (`monorok-physics`), parallel `PreparedFrameScene` + dense `MeshCullMeta`/inline LOD (`monorok-render`), persistent 32 MiB `VkStagingRing` + dedicated `Transfer`/`AsyncCompute` queues (`monorok-rhi-vk`), lock-free SPSC `AudioCmdRing` + `AudioScenePlanner` (`monorok`) with 32-lane (`4×8`) SIMD `BiquadLowpassBank8` audio filtering (`monorok-audio`), parallel `NavMesh::find_paths_parallel` (`monorok-ai`), and parallel `evaluate_rigs_parallel` (`monorok-anim`); (4) **Workspace-Wide Parnas Modularization** — eliminated all `> 1,500`-line non-test Rust monoliths across all 29 crates (`<= 1,450` LOC per non-test `.rs` file) while preserving 100% of `pub` APIs, `#![forbid(unsafe_code)]` on all 25 safe crates, and deterministic replay parity. |
