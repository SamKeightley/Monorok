# Architecture Overview — Monorok

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. For exhaustive numbered requirements and design history, see [`SPEC.md`](../SPEC.md) and [`DESIGN.md`](../DESIGN.md).

## System Summary

Monorok is a deterministic, desktop-first game engine written in zero-external-dependency Safe Rust (`std`-only, 29 workspace members) directly above Vulkan 1.3, DirectX 12 Ultimate, and Apple Metal 3, using modular Slang shaders (`shaders/`) and a single-source scripting schema (`api/engine.schema.toml`). The repository also hosts a React 19 / Vite 6 / TypeScript 5.8 website, interactive engine labs, and developer manual (`src/`) deployed to GitHub Pages alongside workspace Rustdoc.

## Components & Boundaries

Strict downward-only 7-layer Dependency-Inversion (DIP) crate DAG ([ADR 0001](./decisions/0001-dip-layering-and-release-dist.md), `DESIGN.md` §5), mechanically verified across all 29 workspace crates in CI:

```mermaid
flowchart TD
    L6["L6 Tools, Examples & Games (Safe): monorok-cli, monorok-examples, game-bastion"]
    L5["L5 Studio, Scripting & Facade (Safe): monorok-studio, monorok-script, monorok"]
    L4["L4 Scene & Subsystems (Safe): scene, physics, ai, audio, anim, ui, net, render"]
    L3["L3 Codecs, Assets, Shaders & Replay (Safe): codecs, assets, shader, replay"]
    L2["L2 Audited OS/GPU HAL (Audited FFI): platform, rhi-vk, rhi-dx12, rhi-metal"]
    L1["L1 Core Sim, ECS, Input & 2D (Safe): monorok-sim, monorok-ecs, monorok-input, monorok-2d"]
    L0["L0 Foundation Contracts (Safe): monorok-math, monorok-core, monorok-rhi"]

    L6 --> L5
    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 -->|"implements L1 input/2D contracts"| L1
    L2 -->|"implements L0 RHI/core contracts (DIP)"| L0
    L1 --> L0
```

| Layer | Safety | Crates / Locations | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0 Foundation** | `#![forbid(unsafe_code)]` | `monorok-math`, `monorok-core`, `monorok-rhi` | Pure zero-FFI SIMD math, `WorldPos64`, `Handle<T>`, `JobPool`, `PhysicalSubstance`, and backend-agnostic GPU POD/RHI contracts. |
| **L1 Core Sim, ECS, Input & 2D** | `#![forbid(unsafe_code)]` | `monorok-sim`, `monorok-ecs`, `monorok-input`, `monorok-2d` | Domain simulators (`EntropySHARC`, Kirchhoff, sails), `SparseSet` ECS, input/action contracts, and 2D primitives (`Canvas2D`, tilemaps). |
| **L2 Audited OS/GPU HAL** | `#![deny(unsafe_op_in_unsafe_fn)]` | `monorok-platform`, `monorok-rhi-vk`, `monorok-rhi-dx12`, `monorok-rhi-metal` | Dynamically loaded Win32/WASAPI/XInput/mmap, Vulkan 1.3, DX12 Ultimate/DXR 1.1, and Metal 3 FFI implementing L0/L1 contracts via DIP. |
| **L3 Codecs, Assets, Shaders & Replay** | `#![forbid(unsafe_code)]` | `monorok-codecs`, `monorok-assets`, `monorok-shader`, `monorok-replay` | Clean-room media/BCn codecs, zero-parse `.mrk`/`.mrkpak` containers, `slangc` compiler + `.mrkpso` cache, and deterministic `.mrkflight` replay. |
| **L4 Scene & Engine Subsystems** | `#![forbid(unsafe_code)]` | `monorok-scene`, `monorok-physics`, `monorok-ai`, `monorok-audio`, `monorok-anim`, `monorok-ui`, `monorok-net`, `monorok-render`, `shaders/` | `.mrks` scenes/prefabs, 6-DOF physics, `NavMesh`/ORCA AI, spatial HRTF audio, IK/motion matching, Flexbox/MSDF & immediate-mode UI (`monorok-ui::immediate`), GGPO rollback netcode, and 3-tier renderer + `FrameGraph`. |
| **L5 Studio, Scripting & Public Facade** | `#![forbid(unsafe_code)]` | `monorok-studio`, `monorok-script`, `monorok`, `api/engine.schema.toml` | Visual 3D editor/inspector, register-bytecode `LuauVm` + schema codegen (`.d.luau`, `.cs`, `.wit`, `docs/SCRIPT_API.md`), and ergonomic `Game`/`AppBuilder` facade. |
| **L6 Tools, Examples & Games** | `#![forbid(unsafe_code)]` | `monorok-cli`, `monorok-examples` (`examples/`), `game-bastion` (`games/game-bastion`) | CLI (`bench`, `verify-schemas`, `verify-replay`, `cook`, `editor`, `studio`), paired 2D/3D examples, and the reference vertical slice. |
| **Web Portal** *(companion app)* | TypeScript / React | `src/`, `package.json`, `vite.config.ts` | Static documentation site and interactive browser labs (`monorok-website`). |

- **Why Audited HAL Sits at L2 (Dependency Inversion):** Pure, zero-FFI Safe Rust contracts (`monorok-rhi` GPU PODs/descriptors at L0 and `monorok-input` at L1) sit *below* the 4 audited `unsafe` HAL crates at L2. The HAL crates depend downward on those contracts to bind native OS and GPU drivers, keeping L0–L1 100% `#![forbid(unsafe_code)]`, deterministic, and headless-testable without driver dependencies.
- **Automated Layer-DAG Fitness Check:** `monorok-cli` (`crates/monorok-cli/src/lib.rs`) enforces this 7-layer DAG in CI by verifying downward-only layer edges (`dep_layer <= pkg_layer`) and running Kahn's topological sort over the full 29-crate dependency graph to reject any inter- or intra-layer cycle.

## Key Invariants & Contracts

- **Zero External Rust Crates (`GEN-004`):** `Cargo.lock` contains only internal workspace packages; `deny.toml` enforces permissive licenses only; Unreal EULA code is strictly prohibited (`GEN-005`).
- **25/4 Safety Partition (`GEN-002`):** 25/29 workspace members enforce `#![forbid(unsafe_code)]`; every `unsafe` block in the 4 HAL crates requires `// SAFETY:` (`clippy::undocumented_unsafe_blocks = "deny"`).
- **Determinism & Frame Schedule (`DET-001..011`, `API-006`):** Fixed `Input -> FixedUpdate -> Update -> LateUpdate -> RenderExtract(alpha) -> Render` pipeline; no `HashMap`/`HashSet` iteration in simulation; canonical `Fnv64Hasher` and index-ordered `JobPool` reductions.
- **Coordinates & Budgets (`MATH-002`, `REN-005`, `BUD-001`, `GEN-008`):** Right-handed `+Y` up / `-Z` forward, Reverse-Z `[1.0, 0.0]`, zero steady-state frame allocations, `[profile.release-dist]` `game-bastion.exe <= 2 MiB` (`panic = "abort"`; library `[profile.release]` retains `panic = "unwind"`).
- **Single-Source Schema (`SCR-002`):** `api/engine.schema.toml` drives all generated scripting bindings; CI enforces `verify-schemas .` + zero `git diff` in `api/` and `docs/`.

## External Integrations & System Interfaces

- **Dynamic OS/GPU Libraries (runtime-loaded):** `vulkan-1.dll`/`libvulkan.so.1`, `d3d12.dll`/`dxgi.dll`, `Metal.framework`/`libobjc.A.dylib`, Win32/WASAPI/XInput.
- **External CLI Tooling:** Optional `slangc` (via `SLANGC`, `VULKAN_SDK`, or `PATH`) for `.slang` -> SPIR-V / DXIL compilation; `cargo-deny` in CI; GitHub Pages deployment via `.github/workflows/pages.yml`.

## Decision History

Significant architectural choices are recorded in [ADR 0001](./decisions/0001-dip-layering-and-release-dist.md), [`docs/decisions/`](./decisions/0000-template.md), and [`DESIGN.md`](../DESIGN.md).
