# Monorok Engine

Desktop-first deterministic **Safe Rust** game engine sitting directly above **DirectX 12**, **Vulkan 1.3**, and **Apple Metal 3**. Built to eliminate third-party engine and commercial middleware dependencies across multiple desktop titles.

- **Zero External Crate Bloat**: Core runtime crates compile on stable Rust (`std` only) with zero external runtime dependencies.
- **Strict Memory Safety Boundary**: All high-level engine and game crates enforce `#![forbid(unsafe_code)]`. Raw `unsafe` FFI calls are strictly confined to audited hardware abstraction crates (`monorok-rhi-dx12`, `monorok-rhi-vk`, `monorok-rhi-metal`, and `monorok-platform`).
- **Deterministic Simulation**: Fixed-timestep ECS schedules, ascending sparse-set entity iteration, quantized action inputs, and a clean-room Safe Rust port of Jolt Physics (`monorok-jolt`) verified by 64-bit FNV-1a frame digests.
- **In-House Spatial Audio (`monorok-audio`)**: Lock-free-ready voice arena, 2-pole biquad geometry occlusion, Woodworth binaural HRTF panner, 4-line Hadamard FDN reverb, and true-peak limiting—replacing FMOD and Wwise with zero licensing fees.

## Workspace Layout

```text
Monorok/
├── Cargo.toml                  # Rust workspace manifest
├── crates/
│   ├── monorok-core/           # FixedClock, GenerationId, Arena, Vec3/Mat4, FNV-1a & PRNG
│   ├── monorok-ecs/            # Deterministic SparseSet ECS, Transform/PhysicsBody/Renderable, Systems
│   ├── monorok-scene/          # Scene load/unload/switch & hierarchical transform propagation
│   ├── monorok-input/          # Platform-agnostic input abstraction & quantized action bindings
│   ├── monorok-jolt/           # Safe Rust Jolt-inspired rigid-body broadphase & impulse solver
│   ├── monorok-audio/          # In-house spatial DSP graph (occlusion, HRTF, FDN reverb, limiter)
│   ├── monorok-rhi/            # Safe trait abstraction over DX12, Vulkan 1.3, and Metal 3
│   ├── monorok-render/         # Declarative GPU FrameGraph, hazard barriers, VisBuffer + VSM + RTGI
│   ├── monorok-rhi-dx12/       # Audited DirectX 12 HAL backend
│   ├── monorok-rhi-vk/         # Audited Vulkan 1.3 HAL backend
│   ├── monorok-rhi-metal/      # Audited Apple Metal 3 HAL backend
│   ├── monorok-platform/       # Audited OS windowing, raw input & native audio bridge
│   └── monorok-replay/         # Deterministic input log & bit-exact FNV-1a replay verifier
└── games/
    └── game-bastion/           # Reference desktop game loop running all subsystems deterministically
```

## Quick Start (Rust CLI)

```bash
# Verify and run all deterministic unit tests across the workspace
cargo test --workspace

# Run the reference desktop game loop (executes 60 deterministic frames)
cargo run -p game-bastion
```

## Interactive Architecture Workbench (Web)

This repository also includes an interactive architecture & live simulation workbench (`src/`) for inspecting frame-graph passes, ECS archetypes, scene hierarchies, input maps, physics replays, and Web Audio DSP previews:

```bash
npm install
npm run dev
```
