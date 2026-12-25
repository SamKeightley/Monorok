# Architecture Overview — Monorok

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. For exhaustive numbered requirements and design history, see [`SPEC.md`](../SPEC.md) and [`DESIGN.md`](../DESIGN.md).

## System Summary

Monorok is a deterministic, desktop-first game engine written in zero-external-dependency Safe Rust (`std`-only, 29 workspace members) directly above Vulkan 1.3, DirectX 12 Ultimate, and Apple Metal 3, using modular Slang shaders (`shaders/`) and a single-source scripting schema (`api/engine.schema.toml`). The repository also hosts a React 19 / Vite 6 / TypeScript 5.8 website, interactive engine labs, and developer manual (`src/`) deployed to GitHub Pages alongside workspace Rustdoc.

## Components & Boundaries

Strict downward-only dependency layering (`DESIGN.md` §5):

| Layer | Locations | Responsibility |
| :--- | :--- | :--- |
| **Audited OS/GPU HAL** *(4 crates, `#![deny(unsafe_op_in_unsafe_fn)]`)* | `crates/monorok-platform`, `crates/monorok-rhi-vk`, `crates/monorok-rhi-dx12`, `crates/monorok-rhi-metal` | Dynamically loaded Win32/WASAPI/XInput/mmap, Vulkan 1.3, D3D12/DXR 1.1, and Metal 3 FFI. |
| **Safe Core & Sim** *(`#![forbid(unsafe_code)]`)* | `crates/monorok-math`, `monorok-core`, `monorok-sim`, `monorok-ecs`, `monorok-rhi` | SIMD math, `WorldPos64`, `JobPool`, `SparseSet` ECS, domain simulators, backend-agnostic GPU PODs. |
| **Scene, IO & Tooling** | `crates/monorok-scene`, `monorok-assets`, `monorok-codecs`, `monorok-shader`, `monorok-input`, `monorok-replay` | `.mrks`/`.mrk`/`.mrkpak` containers, clean-room media/BCn codecs, `slangc` compiler + `.mrkpso` cache, input, deterministic flight recorder. |
| **Engine Subsystems** | `crates/monorok-render`, `monorok-2d`, `monorok-physics`, `monorok-ai`, `monorok-audio`, `monorok-anim`, `monorok-ui`, `monorok-net`, `shaders/` | 3-tier renderer (`Lite`/`Modern`/`HighEnd`) + `FrameGraph`, 6-DOF physics, `NavMesh`/ORCA AI, spatial HRTF audio, IK/motion matching, immediate/retained UI, GGPO rollback netcode. |
| **Public Facade & Scripting** | `crates/monorok`, `crates/monorok-script`, `api/engine.schema.toml` | Feature-gated ergonomic `Game`/`AppBuilder` API, register-bytecode `LuauVm`, and generated `.d.luau`, `.cs`, `.wit`, and `docs/SCRIPT_API.md`. |
| **Tools, Studio & Demos** | `crates/monorok-cli`, `crates/monorok-studio`, `games/game-bastion`, `examples/` | CLI (`bench`, `verify-schemas`, `verify-replay`, `cook`, `editor`, `studio`), visual 3D editor, reference vertical slice, 15 paired 2D/3D examples. |
| **Web Portal** | `src/`, `package.json`, `vite.config.ts` | Static documentation site and interactive browser labs (`monorok-website`). |

## Key Invariants & Contracts

- **Zero External Rust Crates (`GEN-004`):** `Cargo.lock` contains only internal workspace packages; `deny.toml` enforces permissive licenses only; Unreal EULA code is strictly prohibited (`GEN-005`).
- **25/4 Safety Partition (`GEN-002`):** 25/29 workspace members enforce `#![forbid(unsafe_code)]`; every `unsafe` block in the 4 HAL crates requires `// SAFETY:` (`clippy::undocumented_unsafe_blocks = "deny"`).
- **Determinism & Frame Schedule (`DET-001..011`, `API-006`):** Fixed `Input -> FixedUpdate -> Update -> LateUpdate -> RenderExtract(alpha) -> Render` pipeline; no `HashMap`/`HashSet` iteration in simulation; canonical `Fnv64Hasher` and index-ordered `JobPool` reductions.
- **Coordinates & Budgets (`MATH-002`, `REN-005`, `BUD-001`, `GEN-008`):** Right-handed `+Y` up / `-Z` forward, Reverse-Z `[1.0, 0.0]`, zero steady-state frame allocations, release `game-bastion.exe <= 2 MiB` with `panic = "unwind"`.
- **Single-Source Schema (`SCR-002`):** `api/engine.schema.toml` drives all generated scripting bindings; CI enforces `verify-schemas .` + zero `git diff` in `api/` and `docs/`.

## External Integrations & System Interfaces

- **Dynamic OS/GPU Libraries (runtime-loaded):** `vulkan-1.dll`/`libvulkan.so.1`, `d3d12.dll`/`dxgi.dll`, `Metal.framework`/`libobjc.A.dylib`, Win32/WASAPI/XInput.
- **External CLI Tooling:** Optional `slangc` (via `SLANGC`, `VULKAN_SDK`, or `PATH`) for `.slang` -> SPIR-V / DXIL compilation; `cargo-deny` in CI; GitHub Pages deployment via `.github/workflows/pages.yml`.

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md) and [`DESIGN.md`](../DESIGN.md).
