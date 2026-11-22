# Monorok Engine

Desktop-first, deterministic **Safe Rust** game engine sitting directly above **DirectX 12**, **Vulkan 1.3**, and **Apple Metal 3**. Designed from first principles to be small, fast, approachable, and timeless—scaling from a 10-line Luau or Rust prototype up to AAA GPU-driven rendering with zero commercial middleware dependencies.

- **Strict Memory Safety Boundary (`GEN-002`)**: All 17 core, system, shader, animation, UI, scripting, CLI, and game crates enforce `#![forbid(unsafe_code)]`. Audited `unsafe` FFI calls are strictly isolated to 4 thin hardware/OS abstraction crates (`monorok-platform`, `monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-rhi-metal`) with `#![deny(unsafe_op_in_unsafe_fn)]` and `clippy::undocumented_unsafe_blocks = "deny"`.
- **Zero External Crate Bloat & Measured Budgets (`BUD-001`..`BUD-009`)**: Compiles all 21 crates cleanly in `~7.8s` (`--release`, `std` only), producing a **`420.5 KB`** release executable (`game-bastion`), **`0.41 µs`** empty-scene frame overhead, and **`29.90 µs`** 100-pass `FrameGraph` compilation while passing `rustfmt` and `clippy::all` + `clippy::pedantic` with `-D warnings`.
- **First-Class Luau Scripting & Lifetime-Free Rust Facade (`monorok`, `monorok-script`)**: Includes an embedded, sandboxed, instruction-budgeted Luau VM with live state-preserving hot reload, schema-generated `.d.luau` LSP declarations ([api/monorok.d.luau](api/monorok.d.luau)), and a 12-line `monorok::prelude::*` Rust API.
- **Slang Shaders & Declarative Tiered Renderer (`monorok-shader`, `monorok-render`)**: Real `.slang` shader modules ([shaders/](shaders/)) compiled to SPIR-V/DXIL with persistent bytecode caching, 16-byte-aligned `#[repr(C)]` layout verification, `Lite`/`Modern`/`HighEnd` capability fallback, dead-pass culling, UAV hazard barriers, and transient VRAM lifetime aliasing.
- **Full Gameplay Stack**: Work-stealing `JobPool` + DAG `TaskGraph`, `WorldPos64` large-world coordinates, `.mrks` Git-friendly scenes + `SaveMigrationRegistry`, Coulomb-friction physics + `CharacterController` + `DistanceJoint` (`monorok-jolt`), skeletal animation + Two-Bone IK + dual-buffer motion-vector skinning (`monorok-anim`), 2D `SpriteBatcher` + Flexbox `UiTree` + `AccessRole` semantics (`monorok-ui`), and Woodworth ITD binaural + 32-voice `VoicePool` spatial audio (`monorok-audio`).

## Workspace Layout (21 Crates)

```text
Monorok/
├── Cargo.toml                  # 21-crate workspace manifest, LTO profile, rustc & clippy lints
├── rust-toolchain.toml         # Pinned stable toolchain (rustfmt + clippy)
├── rustfmt.toml                # Canonical formatting rules
├── deny.toml                   # Permissive-only license & advisory policy (cargo-deny)
├── SPEC.md                     # Numbered testable specification & measured budgets (v0.3)
├── DESIGN.md                   # Architecture rationale, decisions & open questions (v0.2)
├── api/                        # engine.schema.toml + generated monorok.d.luau types
├── docs/                       # Generated SCRIPT_API.md reference
├── shaders/                    # Modular Slang shaders (common, visbuffer_cull, pbr_lighting)
├── crates/
│   ├── monorok/                # Friendly public facade (Game trait, Engine runner, prelude)
│   ├── monorok-cli/            # Project scaffolder (new), cooker (cook), schema sync & bench
│   ├── monorok-core/           # FixedClock, Handle<T>, Arenas, JobPool, TaskGraph, Profiler, Math
│   ├── monorok-ecs/            # Change-tracked SparseSet ECS, CommandBuffer, Reflection, Schedules
│   ├── monorok-scene/          # Scene streaming, .mrks Git scenes, Prefabs & SaveMigrationRegistry
│   ├── monorok-input/          # Event stream, stateful edge detection, contexts & radial deadzones
│   ├── monorok-jolt/           # Rigid-body solver, Coulomb friction, CharacterController & joints
│   ├── monorok-audio/          # Spatial DSP (ITD delay panner, FDN reverb) & 32-voice VoicePool
│   ├── monorok-assets/         # 64B-aligned .mrk containers, meshlets & WAV/GLB/BC1 codecs
│   ├── monorok-shader/         # Slang SPIR-V/DXIL compiler driver, cache & #[repr(C)] layouts
│   ├── monorok-anim/           # Skeletons, pose blending, Two-Bone IK & dual-buffer skinning
│   ├── monorok-ui/             # 2D SpriteBatcher, SDF text, StringTable & Flexbox/A11y UiTree
│   ├── monorok-script/         # Schema codegen + embedded sandboxed Luau compiler & VM
│   ├── monorok-rhi/            # Typed GPU handles, DeviceCapabilities, Encoder & Device traits
│   ├── monorok-render/         # Tiered renderer, FrameGraph dead-pass culling & VRAM aliasing
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 HAL backend
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL backend
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL backend
│   ├── monorok-platform/       # Audited Win32 QPC clock, raw HID, SPSC audio & endpoint monitor
│   └── monorok-replay/         # Deterministic input journal & bit-exact FNV-64 replay verifier
└── games/
    └── game-bastion/           # Reference vertical slice + live scripts/bastion_director.luau
```

## Quick Start (Rust CLI)

```bash
# Check formatting, strict pedantic Clippy lints, rustdoc, and all unit/doc/Slang/Luau tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features

# Run performance budget benchmarks, regenerate .d.luau / docs, or scaffold a new game
cargo run --release -p monorok-cli -- bench
cargo run -p monorok-cli -- verify-schemas
cargo run -p monorok-cli -- new game-myproject

# Run the reference desktop vertical slice (60 deterministic ticks + Luau director + replay verify)
cargo run --release -p game-bastion
```

## Interactive Architecture Workbench (Web)

This repository also includes an interactive architecture & live simulation workbench (`src/`) for inspecting frame-graph passes, ECS archetypes, scene hierarchies, input maps, physics replays, and live committed Rust workspace source files:

```bash
npm install
npm run dev
```
