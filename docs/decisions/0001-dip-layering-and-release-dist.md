# 0001: 7-Layer DIP Crate Architecture & Dual Release Profiles (`release` vs `release-dist`)

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

1. **Dependency Layering Drift:** `DESIGN.md` §5 originally drew the 4 audited OS/GPU HAL crates (`monorok-platform`, `monorok-rhi-vk`, `monorok-rhi-dx12`, `monorok-rhi-metal`) at the bottom (`L0`) below `monorok-core`, `monorok-rhi`, and `monorok-input`. In reality, the HAL crates implement pure traits and `#[repr(C)]` POD contracts defined in `monorok-core`, `monorok-rhi`, and `monorok-input` (classic Dependency Inversion), and `monorok-cli`'s workspace check was hardcoded to 28 crates omitting `monorok-sim`.
2. **`BUD-001` Binary Budget vs. `panic = "unwind"`:** Keeping `[profile.release] panic = "unwind"` for library embedders adds `802.0 KiB` of unwind landing pads and `.pdata` tables to `game-bastion.exe`, resulting in a `2,603.5 KiB` floor even with `opt-level = "z"` and `lto = "fat"`—exceeding the `2,048.0 KiB` (`2,097,152 B`) CI gate (`BUD-001`).

## Decision

1. **Codify and Mechanically Enforce the 7-Layer DIP Crate DAG (`L0`–`L6`):**
   - `L0` Foundation (`math`, `core`, `rhi`) → `L1` Core Sim/ECS/Input/2D (`sim`, `ecs`, `input`, `2d`) → `L2` Audited HAL (`platform`, `rhi-vk`, `rhi-dx12`, `rhi-metal`) → `L3` Codecs/Assets/Shader/Replay → `L4` Scene & Subsystems → `L5` Studio/Scripting/Public Facade → `L6` CLI/Examples/Games.
   - Enforce dynamically across all 29 workspace members in `monorok-cli` (`dep_layer <= pkg_layer` + Kahn topological-sort acyclicity) alongside `#![forbid(unsafe_code)]` on all 25 safe crates and zero external crates.
2. **Add `[profile.release-dist]` for Shipping Binaries & CI `BUD-001`:**
   - Keep `[profile.release]` at `opt-level = "z"`, `lto = "fat"`, `panic = "unwind"` so downstream library embedders retain unwindable panics across crate boundaries.
   - Add `[profile.release-dist]` (`inherits = "release"`, `panic = "abort"`) for standalone shipping game binaries and the CI `BUD-001` size check (`~1,801.5 KiB <= 2,048.0 KiB`).

## Alternatives Considered

- **Raise `BUD-001` ceiling to `2.75 MiB`:** Weakens the `2.00 MiB` shipping binary discipline instead of separating embedder unwind semantics from standalone game distribution.
- **Revert `[profile.release]` to `panic = "abort"`:** Breaks library embedders that rely on catching panics across crate boundaries.

## Consequences

- **Positive:** Both embedder unwind safety and the `<= 2.00 MiB` `BUD-001` binary ceiling hold simultaneously with `~246 KiB` headroom; any future upward layer inversion or unlisted crate fails `cargo test -p monorok-cli` immediately.
- **Trade-offs / Risks:** Standalone game release builds must pass `--profile release-dist` instead of `--release` when targeting the `<= 2.00 MiB` footprint.
