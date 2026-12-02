# Monorok Engine

Desktop-first, deterministic **Safe Rust** game engine sitting directly above **DirectX 12 Ultimate**, **Vulkan 1.3**, and **Apple Metal 3**. Designed from first principles to be small, fast, approachable, and timeless—scaling from a 10-line Luau or Rust prototype up to massive open-world RPGs, rollback multiplayer, and AAA GPU-driven rendering (`MeshletLodDag` + `VisibilityId64` + `ReSTIR` GI/DI) with zero external crate bloat.

- **Strict Memory Safety Boundary (`GEN-002`)**: All 24 non-HAL crates (`monorok-math`, `monorok-core`, `monorok-2d`, `monorok-codecs`, ECS, scene, physics, AI, audio, asset, shader, animation, UI, scripting, networking, studio editor, CLI, examples, and game crates) enforce `#![forbid(unsafe_code)]` with **zero external crates (`std`-only)**. Audited `unsafe` FFI calls are strictly isolated to 4 thin hardware/OS abstraction crates (`monorok-platform`, `monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-rhi-metal`) with `#![deny(unsafe_op_in_unsafe_fn)]` and `clippy::undocumented_unsafe_blocks = "deny"`.
- **Zero-Allocation Vulkan 1.3 & DirectX 12 Ultimate AAAA Pipeline, Two-Phase `Hi-Z` + `DispatchIndirect` `Modern` Rasterizer, Persistent `65K` GPU Compute VFX, `FSR 1.0` & Zero-Stall Streaming (`GPU-001`..`GPU-011`, `PLAT-001`..`PLAT-007`, `REN-H01`..`REN-H06`, `REN-M01`..`REN-M06`, `PROF-002`)**: `Engine::run_windowed` (`Game`) and `Engine::run_app_windowed` (`AppBuilder` + `Plugin`s) share a single unified Win32 + WASAPI + Vulkan 1.3 / DirectX 12 Ultimate (`WindowBackendPreference` / `MONOROK_BACKEND=dx12|vulkan|auto`) host loop (`WindowHostControl` + `AudioHostQueue` + `WindowedPersistentGpuCache` + `Dx12PersistentGpuCache`) with live `F12` `LiveInspectorOverlay` (1-pixel GPU `Visibility64` / `G-Buffer` cursor picking, `Shift+Click` multi-selection, multi-entity 3D `W`/`E`/`R` gizmo ray-dragging, `Ctrl+D` live entity duplication, `Ctrl+Z`/`Ctrl+Y` 64-step undo/redo ring, `[`/`]` live light/scale scrubbing, `Ctrl+S` `.mrks` scene export, `F11`/`F9` `PIE` `WorldSnapshot` pause/rollback, zero-stall `VkQueryPool` & `ID3D12QueryHeap` hardware GPU pass timestamp breakdown + stacked GPU pass bar, culling/LOD counters, and 60-sample CPU flamebar HUD) and automatic background `.luau`/`.slang`/`.mrks` file hot-reloading:
  - **Phase A (Hardened Hardware Execution, Two-Phase `Hi-Z` + `vkCmdDispatchIndirect` `Modern` Rasterizer, Persistent `65K` GPU VFX, `FSR 1.0` & Zero-Stall Mesh/`BLAS`/`BC7` Streaming)**: Persistent `FRAMES_IN_FLIGHT = 2` ring (`0` Vulkan, DX12, or CPU `Vec` heap allocations per frame + per-slot non-blocking `VkQueryPool` / `ID3D12QueryHeap` pass timestamps), zero-RT-extension GPU-driven `VulkanModernRasterPipeline` (`shaders/modern_vis64_pbr_raster.slang`: `O(instances)` CPU job emit + **Two-Phase `Hi-Z` Meshlet Occlusion Culling** `Phase 1 -> Hi-Z Mip1 Refresh -> Phase 2 Disocclusion Rescue` eliminating camera-turn popping + **GPU `vkCmdDispatchIndirect` `ProjectedTri` Compaction** eliminating empty raster workgroups + `16×16` tile-binned 256-lane SIMT `Visibility64` rasterization with `0` global depth atomics + `csSkinModernVerticesBatch` GPU skinning), persistent `DEVICE_LOCAL` **`65,536`-Particle GPU Compute VFX Pool** (`VulkanGpuVfxPool` + `shaders/vfx_particles.slang`: deterministic ring-slice spawning, curl-noise + gravity + drag, `Hi-Z` (`Modern`) & `G-Buffer` surface-normal (`AAAA`) depth collisions, `65,536`-cell `SHARC` GI bounce lighting, and `16×16` tile-binned soft-particle compositing with `0` CPU per-particle work), GPU `FSR 1.0 EASU+RCAS` spatial-temporal upscaler (`shaders/temporal_upscale_fsr.slang`, `set_render_scale` `0.50..=1.0` across Vulkan & DX12U), zero-stall inline runtime `append_meshes` (`cmd_copy_buffer` / `CopyBufferRegion` + `cmd_build_as` / `BuildRaytracingAccelerationStructure` recorded inside the active frame command buffer with `N - 2` fence/timeline retirement and `0` `WaitIdle` across both Vulkan & DX12U), persistent `BC7` `2D_ARRAY` (`VK_FORMAT_BC7_UNORM_BLOCK` & `DXGI_FORMAT_BC7_UNORM`) + per-frame byte-budgeted texture streaming (`set_streaming_upload_budget_bytes`), instant in-place `resize_attachments` on `WM_SIZE`, sub-tick `alpha` transform interpolation, exact rigid-body (`prev_transform_3x4`), wind-foliage, & dual-skinned GPU motion vectors, 4-wide SIMD perspective frustum culling (`cull_spheres_perspective_simd4`), automatic vertex-clustered `RuntimeMeshAsset` LOD chains, automatic Pure-2D GPU fast-path, `VK_GEOMETRY_OPAQUE_BIT_KHR` hardware RT fast-path, rotated/additive `16×16` screen-tile UI/MSDF binning, and 256-bin histogram auto-exposure.
  - **Phase B (Academic Lighting, Albedo-Demodulated SVGF, Indoor GI & Calibrated Eye Adaptation)**: `4,096`-ray Light-Space **Atomic Caustic Photon Splatting**, `65,536`-cell 5-cascade Camera-Distance-Cascaded Jittered **`SHARC` GI Cache** (*Majercik et al.*), Spatiotemporal **`ReSTIR GI` Reservoirs** (*Ouyang et al., HPG 2021*) with sky-occluded + punctual-light indoor GI bounce, **`ReBLUR` Virtual-Point Specular Reprojection** (*Zhdan, RTG II Ch. 49*), **Albedo-Demodulated** two-pass **Temporal-First (`gHistoryOut`) + Stride-2/Stride-1 (`13×13`) Variance-Guided B3-Spline À-Trous Wavelet SVGF** (`csAaaaSvgfAtrousWavelet` + `csAaaaSvgfTemporalAndCinematicPost`), partial-slope dark eye-adaptation + multi-ring Karis-weighted bloom + 5-tap denoised velocity-line motion blur, `16×` anisotropic `1024×1024` `2D_ARRAY` textures, dual blended sky cubemaps + scrolling clouds, `.ppe` color/gray/noise/duality curves, **Wilkie Hero-Wavelength Cauchy Spectral Dispersion**, and **Belcour-Barla (SIGGRAPH 2017) Airy Thin-Film Iridescence**, alongside **DirectX 12 Ultimate** (`DXR 1.1`) and **Apple Metal 3**.
  - **Phase C (Signature Monorok Identity, Safe 4-Wide SIMD & Full Dual Vulkan/DX12U GDDR7 `DEFAULT`-Heap Parity)**: 4 real-time art-direction resolve modes (`ArtStyleMode`: `Physical`, `PainterlyKuwahara`, `PhysicalCelInk`, `RetroBlueNoiseDither`), live **`PhysicsWorld` -> GPU Surface Interaction Stamps** (`SurfaceInteractionStamp`s), persistent `65K` GPU compute VFX (`GpuVfxEmitterCmd`) + `RuntimeVfxEmitterDesc`, batch GPU compute linear-blend skinning (`csSkinVerticesBatch` / `csSkinModernVerticesBatch`) + `Visibility64Sample`/Reverse-Z `Hi-Z` mip pyramid (`csDownsampleHiZMip`) + hardware `BC7` & `1024×1024` `2D_ARRAY` bindless textures + full-parity zero-allocation 2-frame-ring DirectX 12 Ultimate `Dx12AaaaPipeline` (pure `D3D12_HEAP_TYPE_DEFAULT` GDDR7 VRAM static vertex/index/material residency, `DXR 1.1` `RayQuery` PBR/4-layer splat + `DXGI_FORMAT_BC7_UNORM` `2D_ARRAY` sampling, zero-stall inline `append_meshes` + deformable `BLAS` refits, motion-vector temporal `SVGF` `gHistoryIn`/`gHistoryOut` + LDS `3×3` depth-edge-stopping spatial `SVGF`/GI/shadows/volumetrics/sky/`.ppe`/AgX, GPU `FSR 1.0 EASU+RCAS` upscaling, per-slot `ID3D12QueryHeap` pass timestamps, textured/rotated/additive SM 6.6 GPU 2D Sprite/UI/MSDF `shaders/dx12_ui_composite.slang`, `.mrkpso` DXIL disk cache, and direct VRAM `IDXGISwapChain3` presentation), Safe 4-wide `#[repr(C, align(16))]` SoA SIMD (`F32x4`, `Vec3x4`, `Quatx4`), standalone `monorok-2d`, `monorok-codecs`, parametric `RuntimeMeshAsset` primitives, and 14 paired `2D ↔ 3D` examples (`examples/`).
- **Zero-Alloc Parallel `PhysicsWorld` with Persistent Manifolds & Active Ragdolls, Foot IK, Hierarchical Bitset/Archetype ECS, 3D Portal Audio & Streaming Tracks (`monorok-ecs`, `monorok-physics`, `monorok-audio`, `monorok-anim`, `monorok-render`)**: `O(1)` swap-remove `SparseSet`s with `64`-bit presence bitsets, `64`-way bitmask joins, SoA `ArchetypeStorage`, topological `LocalTransform` + `Parent` `HierarchyPropagateSystem` (`0` steady-state allocations), `TaskGraph`-scheduled `ParallelWaveSchedule`, inline zero-box `CommandBuffer` ops, and full custom-component PIE `WorldSnapshot`s; zero-allocation parallel `JobPool` `PhysicsWorld` narrowphase manifold evaluation (`collect_manifolds`) + local-space persistent contact manifold anchor reprojection (`persistent_manifold_hits`) + lock-free stack-grouped `split_at_mut` island solver (`0` `Vec` or `Mutex` allocations per substep), 4-point Sutherland-Hodgman clipped `GJK + EPA` `ConvexHull`/`HeightField` manifolds, angular conservative advancement CCD, incremental fat-AABB `BvhAabbTree`, 6-DOF `XPBD` `JointConstraint`s, `TriMesh` active edges, `CharacterVirtual`, `VehicleConstraint`, PD-driven active `Ragdoll::drive_toward_world_targets` + `blend_pose_with_ragdoll`, and `SpaceflightState6Dof`; terrain-aware `FootIkRig` (pelvis drop + 2-bone knee IK + cone-clamped ankle normal alignment), `AnimStateMachine`, and `FABRIK` IK; plus `< 64 KiB` (`32 KiB`) Hermite-resampled `StreamingAudioTrack`, 4-voice SIMD `BiquadLowpassBank4`, 3D Pinna HRTF, and Top-K `AcousticPortalGraph` tunnel diffraction.
- **Zero-Alloc 3D NavMesh, Linked-Cell ORCA, Acoustic AI, Compact-Snapshot Rollback Netcode & Hitch-Free Streaming (`monorok-ai`, `monorok-core`, `monorok-net`, `monorok-render`, `monorok-scene`, `monorok-ui`)**: Walkable `TriMesh`/`HeightField` `NavMesh` + dynamic AABB obstacle carving + `OffMeshLink`s + zero-steady-state-allocation generation-stamped `find_path_into` (`NavPathScratch`, `O(visited)` A\* + `SSFA` funnel string-pulling), `AcousticAiSensor` portal-propagated hearing, zero-allocation `1,024`-bucket linked-cell `ORCA` `CrowdSimulator`, multi-goal RTS `FlowField2D`, Bresenham LOS `FogOfWarGrid`, `SquadFormation`s, integer-only `Q16.16` `Fix32`/`FixVec2` lockstep math, Behavior Trees, and IAUS `UtilityBrain`; GGPO-style deterministic `RollbackSession` backed by compact dynamic-only `PhysicsSnapshot`s (`capture_compact_snapshot` / `restore_compact_snapshot`, skipping static `TriMesh`/`HeightField`/`BVH` clones) + FNV-64 `MRKN` binary UDP protocol; texel-snapped `ClipmapTerrain` + wind `FoliageScatterField` + cylindrical Y-locked 8-way `billboards` + `2:1` isometric destructible `TilemapLayer` + hitch-free `AsyncWorldStreamingPipeline` (`JobPool` LZ4 `.mrkpak` decompression + per-frame upload ring).
- **Register-Bytecode Luau VM, Polyglot Scripting v2.0 & Studio v2.0 (`monorok-script`, `monorok-studio`, `monorok-ui`)**: Register-based `LuauVm` bytecode compiler (`BytecodeChunk`, pre-resolved `HostBuiltinId` opcodes, zero-alloc `reg_stack`) + hybrid `LuauTable` (`Vec` array + `BTreeMap` hash) + single-source [api/engine.schema.toml](api/engine.schema.toml) (`v2.0.0`, 18 functions) driving `.d.luau` ([api/monorok.d.luau](api/monorok.d.luau)), `#![forbid(unsafe_code)]` `extern "C"` C# bindings ([api/monorok_bindings.cs](api/monorok_bindings.cs)), and `WIT` ([api/monorok.wit](api/monorok.wit)) with `ScriptTimerScheduler` and live `DapTcpServer`; `StudioEditor` v2.0 with GPU `Visibility64Sample` cursor picking, `Canvas2D` projected 3D gizmos + live CPU/FrameGraph flamebar HUD, marquee multi-selection, undoable Inspector editing, and `monorok-cli migrate-bevy` + guides for [Bevy](docs/MIGRATE_FROM_BEVY.md), [Unreal Engine](docs/MIGRATE_FROM_UNREAL.md), [Unity](docs/MIGRATE_FROM_UNITY.md), and [Godot](docs/MIGRATE_FROM_GODOT.md).

## Workspace Layout (28 Crates)

```text
Monorok/
├── Cargo.toml                  # 28-crate workspace manifest, LTO profile, rustc & clippy lints
├── rust-toolchain.toml         # Pinned stable toolchain (rustfmt + clippy)
├── rustfmt.toml                # Canonical formatting rules
├── deny.toml                   # Permissive-only license & advisory policy (cargo-deny)
├── SPEC.md                     # Numbered testable specification & measured budgets (v17.0)
├── DESIGN.md                   # Architecture rationale, decisions & open questions (v17.0)
├── api/                        # engine.schema.toml (v2.0) + generated .d.luau, .cs & .wit bindings
├── docs/                       # Generated SCRIPT_API.md + Bevy/Unreal/Unity/Godot migration guides
├── shaders/                    # Slang shaders (AAAA RT/GI/Atrous-SVGF/Post, Modern Vis64 Raster, DXR, skinning, VFX, UI MSDF)
├── examples/                   # 14 paired 2D (examples/2d/) & 3D (examples/3d/) runnable demos
├── crates/
│   ├── monorok/                # Unified public facade (Game, AppBuilder, Engine, backwards-compat re-exports)
│   ├── monorok-studio/         # Visual 3D editor v2.0, per-axis gizmos, marquee, Inspector & PIE
│   ├── monorok-cli/            # Scaffolder (new), cooker (cook), studio, showcase, migrate-bevy & bench
│   ├── monorok-math/           # Zero-dep math: Vec2/3/4, Quat, Mat4, Color, Rect, Camera2D/3D, Fix32, WorldPos64
│   ├── monorok-core/           # FixedClock, Handle<T>, FrameArena, JobPool/TaskGraph, Profiler & render enums
│   ├── monorok-2d/             # Pure 2D graphics: Canvas2D, CameraCanvas2D, SpriteBatcher, TilemapLayer & MSDF
│   ├── monorok-codecs/         # Authoring codecs & compressors: PNG/JPEG/HDR/WAV/Ogg/GLB, BC1/BC6H/BC7 & ProceduralImage
│   ├── monorok-ecs/            # Change-tracked SparseSet ECS, Resources/Events, Reflection, Snapshots
│   ├── monorok-scene/          # SceneEnvironment, EngineAssetStore, WorldSectorStreamer, .mrks & Prefabs
│   ├── monorok-input/          # Full KeyCode keyboard, edge input, ActionMap, buffering & CoyoteTimer
│   ├── monorok-physics/        # Zero-alloc flat-slice PhysicsWorld, fat-AABB BVH, XPBD joints, Vehicles & Ragdoll
│   ├── monorok-ai/             # NavMesh + SSFA funnel, AcousticAiSensor, ORCA crowd, BT & Utility AI
│   ├── monorok-audio/          # Pinna HRTF, AcousticPortalGraph, SpatialAudioGraph & Hadamard FDN reverb
│   ├── monorok-assets/         # Lean runtime .mrk/.mrkpak containers, AsyncStreamingQueue, meshlets & manifests
│   ├── monorok-shader/         # Slang SPIR-V/DXIL/MSL compiler, .mrkpso cache & PBR MaterialGraph
│   ├── monorok-anim/           # AnimStateMachine, FABRIK/Two-Bone IK, BlendSpaces & dual-buffer skinning
│   ├── monorok-ui/             # Retained Flexbox UiTree, AccessKit semantics, BiDi, Localization & GPU UI batcher
│   ├── monorok-script/         # Schema v2.0 codegen, LuauVm, CSharpNativeApiTable, Timers & TCP DAP
│   ├── monorok-rhi/            # Typed GPU handles, AAAA uniform/material PODs, Heap & Breadcrumbs
│   ├── monorok-render/         # WindowedPersistentGpuCache, FrameGraph, ClipmapTerrain, Foliage, VFX, FSR & DAG
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 Ultimate HAL (live DXGI/D3D12 + DXIL + DXR 1.1)
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL (VulkanAaaaPipeline, resize_attachments, vk_common)
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL backend
│   ├── monorok-platform/       # Audited Win32 HWND, DPI, raw HID, XInput, WASAPI & mmap/overlapped IO
│   ├── monorok-replay/         # Deterministic input journal & bit-exact FNV-64 replay verifier
│   └── monorok-net/            # GGPO deterministic rollback, MRKN UDP wire codec & interest deltas
└── games/
    └── game-bastion/           # Full M0–M4 + v7.0 reference slice & 5-scene AAAA Showcase
```

## Using Monorok Directly from GitHub in External Games

Any Rust game (immersive-sim FPS, planetary open-world RPG, 6-DOF spaceflight sim, isometric squad tactics, or lockstep RTS) can depend directly on `monorok` via Cargo Git with **zero external crates** and automatic built-in `.slang` shader discovery (`monorok::engine_shaders_dir()`):

```toml
[dependencies]
# Pin to a release tag for reproducible builds (crate version `0.17.0` == engine `v17.0`)
monorok = { git = "https://github.com/OctoKeights/Monorok.git", tag = "v0.17.0" }
# Optional: include the embeddable 3D level/map editor (`monorok::studio`)
# monorok = { git = "https://github.com/OctoKeights/Monorok.git", tag = "v0.17.0", features = ["studio"] }
```

Crate versions follow the engine release (`v17.0` -> `0.17.0`); while pre-`1.0`, each minor bump may contain breaking API changes. Update with `cargo update -p monorok` after changing the `tag`.

### `v17.0` Highlights (`0.17.0` — 29 Industry-First Monorok Primitives)

- **8 Horizon-4 `v17.0` Industry-First Monorok Primitives (`PHY-014`..`PHY-016`, `AUD-015`, `AI-008`..`AI-010`, `REN-H15`..`REN-H16`, `REN-M11`, `AST-010`, `RES-003`)**:
  - **Progressive Structural Load-Path & Collapse Graph (`monorok_physics::StructuralEquilibriumGraph`, `PHY-014`)**: Zero-idle-jitter static architecture (`inv_mass = 0.0`) coupled live to `PhysicalSubstance` + `EntropySharcGrid` homologous softening & Eurocode-3 fire-imperfection Euler buckling (`P_crit(T)`), emitting pre-collapse Kirchhoff groan warnings and cascading overloaded/floating spans into live 6-DOF rigid bodies.
  - **Solid-Borne Seismic & Impedance-Matched Vibration Network (`monorok_audio::LithicWaveNetwork`, `AUD-015`, `AI-008`)**: Compressional P-wave propagation across solid structures (`5,110 m/s` steel, `3,650 m/s` concrete) with exact `T = 4 Z_1 Z_2 / (Z_1 + Z_2)^2` junction impedance reflection (`FRESH_SNOW` decoupling mats vs welded hulls) and 3-sensor TDOA footstep triangulation behind sealed bulkheads.
  - **Retinal Contrast, Motion-Energy & Specular Scope-Glint Cortex (`monorok_ai::PerceptualSalienceCortex`, `AI-009`, `REN-H15`)**: Psychophysical Weber-Fechner target-vs-background BSDF contrast, foveal parvocellular acuity vs peripheral magnocellular motion sensitivity, and Cook-Torrance GGX `> 50,000 nit` Ricco point-source solar sniper-scope glints at `300 m`.
  - **Diegetic Kirchhoff Power-Grid, Short-Circuit & Electro-Thermal Solver (`monorok_core::KirchhoffGridSolver`, `PHY-015`)**: Zero-steady-state-allocation nodal conductance (`G * v = i`) electrical grid with Drude/Wiedemann-Franz `PhysicalSubstance` conductivity (oak insulator vs steel crowbar short), voltage-sag brownouts, Backward-Euler supercapacitors, $I^2 R$ Joule heating in `EntropySharcGrid`, arc plasma `GpuVfxEmitterCmd`s, and $I^2 t$ thermal-magnetic breakers.
  - **Metallurgical Biography & Iridescent Temper-Scar Tensor (`monorok_core::ChronoSurfaceHistory`, `RuntimeMaterialDesc::from_aged_substance`, `REN-H16`)**: `16 B` `#[repr(C, align(16))]` persistent surface biography driving irreversible Airy iron-oxide thin-film interference (`500 K` golden straw -> `545 K` violet -> `590 K` gunmetal temper blue -> `> 900 K` `Fe3O4` mill scale), timber char, rust patina, and Archard abrasive polishing.
  - **Buoyant Chemosensory Plume, Upwind Scent & `O2` Depletion Field (`monorok_core::ChemosensoryPlumeField`, `shaders/chemosensory_plume.slang`, `AI-010`, `PHY-016`)**: Stratified 3-layer `Q16.16` integer-lockstep floor heavy toxin, mid-height upwind/downwind olfactory scent plume, ceiling hot smoke, and sealed-vault `O2` stoichiometry that self-extinguishes fires below the limiting oxygen index.
  - **Pre-Cognitive Speculative Intent Asset & `VSM` Streamer (`monorok_scene::PrecognitiveStreamer`, `AST-010`, `REN-M11`)**: Parallel `JobPool` 6-branch player-intent rollout (`ContinueForward`, `SnapLeft90`, `SnapRight90`, `BreachLeft45`, `BreachRight45`, `AboutFace180`) prefetching `90°` T-junction wing `SectorCoord`s and `VSM` clipmap shadow pages `1.6 s` *before* corner turns.
  - **Self-Healing ACID Tick Micro-Transactions (`monorok::TransactionalTickSandbox`, `RES-003`)**: Wraps simulation ticks in `(WorldSnapshot, PhysicsSnapshot)` micro-transactions that catch `NaN`/`Inf` poison, runaway velocity blowups, or script/mod errors, atomically roll back `T -> T - 1`, quarantine the offending `FaultDomainId`, seal a `< 128 KiB` `.mrkflight` capsule, and re-commit frame `T` inline with `0` dropped frames.

### `v16.0` Highlights (`0.16.0` — 21 Industry-First Monorok Primitives)

- **8 Horizon-3 `v16.0` Industry-First Monorok Primitives (`ENT-013`, `AI-006`..`AI-007`, `REN-H13`..`REN-H14`, `AUD-013`..`AUD-014`, `PHY-013`, `ANIM-007`, `DET-011`, `NET-006`, `SER-004`, `TOOL-007`)**:
  - **Subjective Epistemic Belief Worlds (`monorok_ecs::EpistemicBeliefWorld`, `ENT-013`, `AI-006`)**: Per-observer `< 4 KiB` subjective delta-snapshots updated *only* along unobstructed optical rays & arrived wavefronts—computing Gaussian KL-divergence surprise (`MissingExpectedObject`, `DisplacedObject`) for zero-script emergent stealth and materializing subjective/cybernetic `World` viewports (`StaleMemoryGhost`s).
  - **Maxwell Electromagnetic & Diegetic Spectrum Transport (`monorok_core::DiegeticSpectrumField`, `shaders/spectrum_transport.slang`, `REN-H13`, `AUD-013`)**: Derives conductor skin-depth Faraday cages (`STRUCTURAL_STEEL` `> 85 dB` shielding), dielectric band selectivity (`SEASONED_OAK` vs wet `REINFORCED_CONCRETE`), WASAPI radio static SNR, Shannon netlink bandwidth, and Fresnel-Kirchhoff diffraction through `LiveProceduralBlas` CSG breaches.
  - **Predictive Neuromuscular Motor Cortex (`monorok_physics::PredictiveMotorCortex`, `ANIM-007`, `PHY-013`)**: Parallel short-horizon `MPC` balance controller adapting stride length, stance width, arm-windmill recovery torque, contra-lateral spine lean under heavy asymmetric loads, and injured-actuator limping gaits directly from surface friction `mu` (`FRESH_SNOW` vs concrete) with zero mocap clips.
  - **Time-Gated Photon Transport & Around-the-Corner `NLOS` Lidar (`monorok_core::ConfocalNlosScanner`, `shaders/tof_nlos_lidar.slang`, `REN-H14`)**: Femto-photography path-length pulse gating + special-relativistic longitudinal Doppler spectral shift (`evaluate_tof_gated_radiance`) and parallel confocal ellipsoidal backprojection localizing targets hidden behind `90°` blind concrete corners via relay-wall 3-bounce echoes.
  - **Aeroacoustic Vortex-Shedding & Cavity-Resonance Synthesizer (`monorok_audio::AeroAcousticSynth`, `AUD-014`)**: Zero-allocation fluid-structure DSP synthesizing Roshko-Strouhal blade/maul vortex whistles (`f = St(Re) * U / D` + Curle `U^6` dipole scaling) and Rossiter/Helmholtz howling through cracked doorways with `0` audio files.
  - **Cross-Vendor Bit-Exact `Q16.16` Dual GPU/CPU Lockstep Field (`monorok_core::IsomorphicComputeField`, `shaders/isomorphic_q16_field.slang`, `DET-011`, `NET-006`)**: Zero-`float`, pure 32-bit two's-complement `Q16.16` (`q16_mul_exact32`) cellular smoke/fire/gas advection-diffusion-reaction matching bit-for-bit across RTX, Radeon, Apple Silicon, and multi-core CPUs.
  - **Adversarial Co-Evolutionary Level & Stealth Architect (`monorok::AdversarialSceneCompiler`, `monorok-cli compile-encounter`, `AI-007`, `TOOL-007`)**: Parallel evolutionary `NavMesh` + sightline architect synthesizing `.mrks` encounters guaranteed to satisfy unspotted flanking stealth routes while punishing center-lane rushes.
  - **Topology-Invariant Semantic Causal Save Algebra (`monorok_scene::HomomorphicSaveJournal`, `SER-004`)**: `< 8 KiB` `FNV-64`-sealed landmark-relative save journals surviving room relocation, `90°` wing rotations, node renumbering, and thickened furniture via local-frame re-projection + upward AABB depenetration.

### `v15.0` Highlights (`0.15.0` — 13 Industry-First Monorok Primitives)

- **8 New `v15.0` Industry-First Monorok Primitives (`DET-007`..`DET-010`, `PHY-011`..`PHY-012`, `REN-H11`..`REN-H12`, `AUD-012`, `NET-005`)**:
  - **Holographic "Bret Victor" Live-Code Time Re-Projection (`monorok::TemporalHotReloadSession`, `DET-008`)**: Re-simulates the last `N` seconds of recorded player inputs under newly hot-reloaded `.luau`/physics/gameplay logic in microseconds, emitting Old-Code vs. New-Code 3D trajectory ribbons & translucent ghost meshes (`extract_comparison_ghost_instances`) and splicing live `(World, PhysicsWorld)` onto the causally consistent `T_now`.
  - **Thermodynamic-Structural-Optical Continuum (`EntropySHARC`, `monorok_core::EntropySharcGrid`, `shaders/entropy_sharc.slang`, `PHY-011`, `REN-H11`)**: Co-addresses a `65,536`-cell thermodynamic & stress continuum with `SHARC` GI—coupling homologous Young's modulus annealing, Kirchhoff modal pitch shifts, sub-DBTT cryogenic steel embrittlement, Biot-number biaxial thermal-shock Voronoï shatter (`fracture_body_under_entropy`), latent-heat quench steam `GpuVfxEmitterCmd`s, and Draper-point (`798 K`) Planck blackbody `SHARC` GI illumination.
  - **Inverse Causal Physics Solver (`monorok::InverseTimelineSolver`, `DET-009`)**: Zero-gradient parallel Halton multi-basin + Nelder-Mead stencil optimizer solving discontinuous 6-DOF bounce and real 3D Voronoï fracture choreography (`solve_voronoi_shrapnel_choreography` — *"Author the Outcome, Solve the Initial Impulse"*).
  - **Counterfactual Delta-Debugging on `.mrkflight` (`monorok_replay::CounterfactualMinimizer`, `monorok-cli minimize-flight`, `DET-007`)**: Parallel Andreas Zeller `ddmin` (`parallel_ddmin`) across `JobPool` bisecting failure horizon, stripping bystander entities to a **1-minimal causal entity set**, pruning irrelevant input noise, and exporting a self-contained `.mrkflight` witness.
  - **Coverage-Guided Symbiotic Scene Prover (`monorok::InvariantSwarmProver`, `monorok-cli prove-scene`, `DET-010`)**: `65,536`-bit AFL-style spatial/kinematic novelty search exploring reachable parkour/prop/physics states across all CPU cores to falsify `SceneInvariant`s and emit `.mrkflight` counterexamples.
  - **"Butterfly-Clipped" Causal Subgraph Rollback Netcode (`monorok_net::CausalIslandRollbackSession`, `PhysicsWorld::fork_causal_subgraph`, `NET-005`)**: Re-simulates **only** the causal island cone reachable from mispredicted remote players (`< 5%` of a 200..1,000-body open world!) with bit-exact convergence across all untouched & active bodies.
  - **Same-Frame Optical + Acoustic + `NavMesh` Sparse-Brick CSG (`LiveProceduralBlas`, `monorok_render::SparseBrickCsgVolume`, `shaders/sparse_brick_csg.slang`, `REN-H12`)**: Dirty-tracked `8³` sparse bricks (`64 B` `GpuSdfEditOp`) extracting smooth Dual Surface-Nets `RuntimeMeshAsset`s, `TriMesh` triangles, and breached acoustic/`NavMesh` apertures on the same frame.
  - **Finite-Velocity Metric Event Cones (`monorok_core::CausalWaveBus`, `AUD-012`, `PHY-012`)**: Expanding physical wavefronts (`343 m/s` air, `1,482 m/s` seawater, `5,110 m/s` steel), 3D Doppler compression, and closed-form stationary-phase **Supersonic Mach Cones (`sin(mu) = 1 / M`)** delivering authentic conical sonic booms with zero scripted timers (`game-bastion.exe` shrunk to **`1,891.0 KiB` / `1,936,384` B**, `157.0 KiB` under `BUD-001 <= 2.00 MiB`).

### `v14.0` Highlights (`0.14.0`)

- **Industry-First Monorok Primitives (`DET-005`, `DET-006`, `REN-H10`, `AUD-011`, `PHY-010`, `ENT-012`)**:
  - **Causal Time-Branching `MultiverseEngine` (`monorok::multiverse`, `monorok_ai::ForesightTacticalPlanner`)**: Fork live `(World, PhysicsWorld)` state into parallel causal timelines (`fork_timeline`, `step_all_branches_parallel`, `evaluate_parallel_futures`, translucent ghost rendering via `extract_ghost_overlay_instances`, and instant reality collapse `commit_timeline`), plus parallel 6-DOF ricochet bank-shot & evasive dodge AI rollouts.
  - **Always-On `< 512 KiB` Holographic Flight Recorder (`monorok_replay::HolographicFlightRecorder`, `.mrkflight`)**: Rolling 60-second (`3,600`-tick) zero-steady-state-allocation ring of sparse `mm`/`snorm16` anchor keyframes, delta inputs, FNV-64 state digests, and GPU/VM breadcrumbs, LZ4-sealed under `512 KiB` with `O(log K)` bidirectional time-travel scrubbing (`FlightScrubber`, `monorok-cli inspect-flight`).
  - **Single-`TLAS` Unified Wave-Physics Field (`shaders/wave_field_probes.slang`, `evaluate_hardware_wave_field_probes`)**: Traces gameplay photometric lux (direct sun + sky + 1-bounce GI), 3-bounce Eyring/Sabine acoustic `RT60` & early reflection vectors (`DynamicRoomAcoustics::from_wave_probe_result`), and active radar/lidar range returns in one `VK_KHR_ray_query` pass (`< 4 KiB` readback for 64 probes) with deterministic CPU fallback.
  - **"One-Truth" `PhysicalSubstance` SI Tensor (`monorok_core::PhysicalSubstance`)**: Single SI tensor (`density_kg_m3`, `youngs_modulus_gpa`, `fracture_toughness_mpa_m05`, complex `IOR` `n + ik`, `internal_loss_tangent`, `spark_flash_kelvin`) deriving Maxwell Fresnel PBR (`RuntimeMaterialDesc::from_physical_substance`), 6-DOF mass/restitution/friction + Griffith Voronoï fracture (`fracture_body_if_exceeds_substance`), 6-mode Kirchhoff modal impact audio (`synthesize_substance_impact_pcm`), and Planck blackbody `GpuVfxEmitterCmd` sparks.
  - **Perceptually Coupled Simulation LOD (`monorok_ecs::PerceptualLodScheduler`)**: Fuses optical `Hi-Z`/screen coverage, `AcousticPortalGraph` audibility, and causal proximity into deterministic phase-staggered canonical tiers (`60 Hz` / `30 Hz` / `15 Hz` / `5 Hz` / `1 Hz`).
- **Full CPU/GPU Bottleneck Sweep & High-Impact Feature Expansion**: Persistent parked `PersistentJobPool` (`0` per-frame OS thread spawns), 8-wide 256-bit Safe SIMD (`F32x8`, `Vec3x8`), unified `frame_prep::PreparedFramePacket`, shared `shaders/modules/*.slang`, `CustomGpuComputePassDesc`, dynamic macOS `Metal.framework`/`libobjc` FFI, `16×9×24` 3D Clustered Light Grid + 4-candidate GI RIS + `8×8` tile-coherent branching + batched multi-rig `BLAS` refits + `0`-call steady-state cached descriptors + dedicated Vulkan `AsyncCompute`/`Transfer` queues (`4.566 ms` AAAA / `0.739 ms` Modern with 32 lights via `monorok-cli bench --gpu`), 4-cascade `VSM` shadows, `DBuffer` OBB decals, temporal `80×45×48` froxel volumetric fog, GPU compute `BC1`/`BC7`/`BC6H` compressor, DX12U `ExecuteIndirect` Two-Phase `Hi-Z` + `65K` GPU VFX parity, substepped `XPBD` `ClothPatch` & coupled `RopeChain`, 3D Voronoï convex fracture, `F32x8` `MotionMatchingDatabase` + `LedgeMantleIkRig`, `.mrkvid` `YCoCg420` streaming video, and dynamic multi-script UTF-8 (`Cyrillic`/`Latin-1`/symbols) `DynamicMsdfFontAtlas` (`game-bastion.exe` at **`2,012.5 KiB` / `2,060,800` B** under `BUD-001 <= 2.00 MiB`).

## Quick Start (Rust CLI)

```bash
# Check formatting, strict pedantic Clippy lints, rustdoc, and all 28-crate unit/doc/GPU tests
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

# Run the M0–M4 + v7.0 deterministic reference vertical slice
cargo run --release -p game-bastion
```

## Interactive Architecture Workbench (Web)

This repository also includes an interactive architecture & live simulation workbench (`src/`) for inspecting frame-graph passes, ECS archetypes, scene hierarchies, input maps, physics replays, and all 28 committed Rust workspace crates:

```bash
npm install
npm run dev
```
