# Monorok Engine

Desktop-first, deterministic **Safe Rust** game engine sitting directly above **DirectX 12 Ultimate**, **Vulkan 1.3**, and **Apple Metal 3**. Designed from first principles to be small, fast, approachable, and timeless—scaling from a 10-line Luau or Rust prototype up to AAA GPU-driven rendering (`MeshletLodDag` + `VisibilityId64` + `ReSTIR` GI/DI) with zero external crate bloat.

- **Strict Memory Safety Boundary (`GEN-002`)**: All 18 core, ECS, scene, physics, audio, asset, shader, animation, UI, scripting, studio editor, CLI, and game crates enforce `#![forbid(unsafe_code)]`. Audited `unsafe` FFI calls are strictly isolated to 4 thin hardware/OS abstraction crates (`monorok-platform`, `monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-rhi-metal`) with `#![deny(unsafe_op_in_unsafe_fn)]` and `clippy::undocumented_unsafe_blocks = "deny"`.
- **Live Hardware Backends with Zero External Crates (`GPU-001`..`GPU-011`, `PLAT-001`..`PLAT-007`)**: Dynamically connects to physical **Vulkan 1.3** (`vulkan-1.dll` + `VK_LAYER_KHRONOS_validation` + `VulkanPersistentRtScene` persistent `BLAS`es, deformable `ALLOW_UPDATE` refits, cached compute PSOs, hardware `VkImage` + `VkSampler` PBR texture atlases, `VK_EXT_mesh_shader` `vkCmdDrawMeshTasksEXT`, and chained `RT -> SVGF -> YCoCg/Bloom/AgX` GPU passes), **DirectX 12 Ultimate** (`dxgi.dll` + `d3d12.dll` + live **DXR 1.1** `BLAS`/`TLAS` construction, GPU compacted-BVH readback, and live SM 6.5 `DXIL` compute `ID3D12PipelineState` + inline `TraceRayInline`), and symmetric **Apple Metal 3** (`Metal3Device`), paired with real **Win32** windows and live ECS-to-**WASAPI** 3D audio.
- **Production 6-DOF Physics, 3D Binaural/Doppler Audio, State-Machine Animation & GPU VFX (`monorok-jolt`, `monorok-audio`, `monorok-anim`, `monorok-render`)**: `O(N log N)` `BvhAabbTree` broadphase, 15-axis `OBB` SAT + 4-point Sutherland-Hodgman manifold clipping, `GJK + EPA` convex hulls, BVH `TriMesh` & `HeightField` colliders, warm-started 2D Coulomb sequential impulses, swept `CCD`, and stair-stepping `CharacterController`; 4-point Hermite resampling, 3D Doppler pitch, 5-ray `JoltWorld` acoustic obstruction, sidechain bus ducking, and `LookaheadTruePeakLimiter` feeding `WasapiAudioStream`; declarative `AnimStateMachine` + `AnimNotify` markers + multi-bone `FABRIK` IK + GPU dual-buffer skinning (`gpu_skinning.slang`) + curl-noise particle/ribbon VFX (`vfx_particles.slang`).
- **First-Class Bevy + Solari + Avian Replacement & Migration Tooling (`D-014`, `D-015`)**: Includes `monorok-cli migrate-bevy <src_dir> [out_dir]` to scan existing Bevy + Solari + Avian Rust projects and scaffold ready-to-compile Monorok `Plugin` modules, alongside side-by-side migration guides for [Bevy](docs/MIGRATE_FROM_BEVY.md), [Unreal Engine](docs/MIGRATE_FROM_UNREAL.md), [Unity](docs/MIGRATE_FROM_UNITY.md), and [Godot](docs/MIGRATE_FROM_GODOT.md).
- **Polyglot Luau, Safe `extern "C"` C# & WebAssembly `WIT` Scripting (`D-015`, `D-017`, `monorok-script`)**: Single-source [api/engine.schema.toml](api/engine.schema.toml) parser driving `.d.luau` declarations ([api/monorok.d.luau](api/monorok.d.luau)), C# P/Invoke bindings ([api/monorok_bindings.cs](api/monorok_bindings.cs)) backed by 100% `#![forbid(unsafe_code)]` `extern "C"` entrypoints (`CSharpNativeApiTable`), and WebAssembly `WIT` interfaces ([api/monorok.wit](api/monorok.wit)), paired with a sandboxed Luau VM and `DapDebugSession`.
- **Interactive Studio Editor, Large-World `WorldPos64` & 3-Channel MSDF UI (`monorok-studio`, `monorok-render`, `monorok-ui`)**: Interactive Toolbar/Outliner/Viewport cursor picking (`StudioEditor::handle_pointer_frame`), projected 3D RGB (`X`/`Y`/`Z`) gizmo handles + drag Undo/Redo + `.mrks` saving, instant `< 1 ms` Play-in-Editor (`PIE`), `WorldPos64` 1024 m sector camera-relative `RenderExtractPacket::extract_camera_relative` (`< 0.1 mm` precision at `1,000 km`), clean-room glTF 2.0/PNG/JPEG/HDR/WAV/`OggS`/`BC1`/`BC6H`/`BC7`/`.mrkpak` codecs, and Chlumsky 3-channel `MSDF` glyph rendering.
- **Tiered `Lite` / `Modern` / `HighEnd` Renderer (`monorok-render`)**: Declarative `FrameGraph` with dead-pass culling, UAV hazard barriers, and transient VRAM lifetime aliasing; 64-bit Visibility Buffer, Reverse-Z `HiZPyramid`, `FsrTemporalUpscaler` (`EASU` + `YCoCg` variance clipping + `RCAS`), and `PostProcessStack` (Dual-Kawase bloom, thin-lens bokeh DoF, velocity motion blur, `AgX`, and trilinear `16x16x16` 3D LUT); crack-free `MeshletLodDag`, `AccelStructureManager` (`BLAS`/`TLAS`), `WorldRadianceCache`, and live GPU `ReSTIR` resampling.

## Workspace Layout (22 Crates)

```text
Monorok/
├── Cargo.toml                  # 22-crate workspace manifest, LTO profile, rustc & clippy lints
├── rust-toolchain.toml         # Pinned stable toolchain (rustfmt + clippy)
├── rustfmt.toml                # Canonical formatting rules
├── deny.toml                   # Permissive-only license & advisory policy (cargo-deny)
├── SPEC.md                     # Numbered testable specification & measured budgets (v1.0)
├── DESIGN.md                   # Architecture rationale, decisions & open questions (v1.0)
├── api/                        # engine.schema.toml + generated .d.luau, .cs & .wit bindings
├── docs/                       # Generated SCRIPT_API.md reference
├── shaders/                    # Slang shaders (common, visbuffer_cull/motion, hiz, pbr, dag_lod, restir)
├── crates/
│   ├── monorok/                # Friendly public facade (Game trait, Engine runner, HotReloadCoordinator)
│   ├── monorok-studio/         # Visual 3D editor, ray picking, Undo/Redo, Inspector & instant PIE
│   ├── monorok-cli/            # Scaffolder (new), cooker (cook), packager (package), replay & bench
│   ├── monorok-core/           # FixedClock, Handle<T>, Arenas, JobPool, TaskGraph, Profiler, Math
│   ├── monorok-ecs/            # Change-tracked SparseSet ECS, CommandBuffer, Reflection, Snapshots
│   ├── monorok-scene/          # Scene streaming, .mrks Git scenes, Prefabs & SaveMigrationRegistry
│   ├── monorok-input/          # Stateful ActionMap, jump buffering, CoyoteTimer, chords & deadzones
│   ├── monorok-jolt/           # Rigid-body solver, Coulomb friction, CharacterController & joints
│   ├── monorok-audio/          # Spatial DSP (ITD delay panner, FDN reverb) & 32-voice VoicePool
│   ├── monorok-assets/         # 64B .mrk containers, LZ4 .mrkpak archives, GLB/PNG/BC7 & streaming
│   ├── monorok-shader/         # Slang SPIR-V/DXIL compiler, bytecode cache & PBR MaterialGraph
│   ├── monorok-anim/           # Skeletons, BlendSpace1D, inertialization, Two-Bone IK & Look-At
│   ├── monorok-ui/             # 2D SpriteBatcher, SDF text, Flexbox UiTree, Daltonize & Captions
│   ├── monorok-script/         # Schema codegen + sandboxed Luau VM + DAP debugger
│   ├── monorok-rhi/            # Typed GPU handles, DeviceCapabilities, Breadcrumbs & Device traits
│   ├── monorok-render/         # Lite/Modern/HighEnd FrameGraph, HiZ, VisBuffer64, DAG LOD & ReSTIR
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 Ultimate HAL (live DXGI/D3D12 + SwapChain)
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL (live vulkan-1.dll + SPIR-V + Swapchain)
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL backend
│   ├── monorok-platform/       # Audited Win32 HWND, DPI, raw HID, XInput, WASAPI & file watcher
│   └── monorok-replay/         # Deterministic input journal & bit-exact FNV-64 replay verifier
└── games/
    └── game-bastion/           # Full M0–M4 reference slice (scenes/citadel.mrks + bastion_director.luau)
```

## Quick Start (Rust CLI)

```bash
# Check formatting, strict pedantic Clippy lints, rustdoc, and all 22-crate unit/doc/GPU tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features

# Run performance budget benchmarks, package .mrkpak archives, verify replay, or scaffold a game
cargo run --release -p monorok-cli -- bench
cargo run -p monorok-cli -- verify-replay 60
cargo run -p monorok-cli -- verify-schemas
cargo run -p monorok-cli -- new game-myproject

# Scan an existing Bevy + Solari + Avian project and scaffold Monorok plugins
cargo run -p monorok-cli -- migrate-bevy path/to/bevy-game out/migrated-plugin

# Launch the interactive Monorok Studio 3D scene editor & Play-in-Editor (PIE) window
cargo run --release -p monorok-cli -- studio games/game-bastion/scenes/citadel.mrks

# Run the M0–M4 reference vertical slice (or pass --window for an interactive Win32 + Vulkan 1.3 window)
cargo run --release -p game-bastion
cargo run --release -p game-bastion -- --window
```

## Interactive Architecture Workbench (Web)

This repository also includes an interactive architecture & live simulation workbench (`src/`) for inspecting frame-graph passes, ECS archetypes, scene hierarchies, input maps, physics replays, and all 22 committed Rust workspace crates:

```bash
npm install
npm run dev
```
