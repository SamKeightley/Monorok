# Tombstone Ledger — Ruled-Out Designs & Optimizations

> Counterfactual failure memory. Record failed optimizations, rejected architectures, and rolled-back refactors here with concrete evidence so future sessions never waste turns re-trying dead ends.

## Entry Rules

- Record any design, optimization, or refactor that was tried, failed against measurable evidence, and rolled back.
- Keep each entry to **1 concise row** with observed evidence (benchmark, profile, error, or invariant failure) and a falsifiable **Revisit Only If** trigger.
- Consult this file during `orient-codebase` and `systematic-debug` before proposing alternatives in the same subsystem.

## Ruled-Out Approaches

| Date | Ruled-Out Design / Optimization | Context / Constraint | Observed Failure Evidence | Revisit Only If |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-26 | `opt-level = 3` default on setup-heavy HAL/render/showcase crates | `Cargo.toml` `[profile.release]` under `BUD-001 <= 2 MiB` | Inflated `game-bastion.exe` to `3,433.5 KiB` (`.text = 2,922.5 KiB`); switching default to `opt-level = "z"` + `lto = "fat"` cut `830.0 KiB` while improving `BUD-008` (`49.47 -> 39.70 µs`) | A profiled CPU hotspot in a size-optimized crate exceeds its `SPEC.md` frame budget |
| 2026-12-26 | Chasing `BUD-001 <= 2 MiB` under `panic = "unwind"` via linker flags (`/OPT:ICF`) | Standalone `game-bastion.exe` binary ceiling vs. library embedder unwind safety | Measured `opt-level = "z"` + `lto = "fat"` + `/OPT:ICF` floor under `unwind` is `2,603.5 KiB` (`802.0 KiB` of unwind landing pads/tables vs `1,801.5 KiB` under `panic = "abort"`); resolved via `[profile.release-dist]` (ADR `0001`) | Rust/LLVM shrinks MSVC SEH unwind overhead by `> 600 KiB` or `BUD-001` target changes |
