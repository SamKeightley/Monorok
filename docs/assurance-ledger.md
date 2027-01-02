# Assurance Ledger — Monorok

> Finite coverage record for bounded, convergent security and fault audits (`convergent-audit`). Keep this file concise: agents skip `Accepted Risk` entries and unchanged `Verified` surfaces instead of re-auditing from scratch.

## Threat Model & Severity Floor

- **Trust Boundaries:** Untrusted inputs include external assets/scenes/containers (`.png`, `.jpg`, `.hdr`, `.wav`, `.ogg`, `.glb`, `.mrk`, `.mrkpak`, `.mrks`, `.mrkflight`, `.mrkvid`), untrusted `.mrkpso` shader cache files on disk, `MRKN` UDP rollback packets (`monorok-net`), user/mod Luau scripts and C#/WIT host calls (`monorok-script`), and untrusted shader source passed to `slangc`. Trusted boundary: OS kernel, GPU driver ABI, and compiled workspace binaries.
- **Out of Scope / Attacker Assumptions:** Local OS privilege escalation, malicious GPU firmware/drivers, and physical hardware tampering are out of scope.
- **Release Gate:** `0 open Blocker / High findings`, deterministic gates green (`cargo fmt`, `cargo clippy -D warnings`, `cargo doc -D warnings`, `cargo deny`, `cargo test --workspace --all-features`, `verify-schemas`, `BUD-001 <= 2 MiB`), convergence delta `= 0`.

## Attack-Surface & Invariant Coverage Matrix

| Surface / Invariant | Location | Lane | Status | Verified Commit | Notes / Proof |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Audited OS/GPU FFI & `unsafe` proofs | `crates/monorok-platform`, `monorok-rhi-{vk,dx12,metal}` | Safety / FFI | Verified (Audit + Retraction) | `3420050` | `FFI-B1` (`Arc<OwnedFileHandle>`) & `FFI-B2` (5 RHI resize fixes) verified; Wave 2 Parnas splits (`vk_atlas`/`vk_pso_cache`/`vk_blas`/`vk_ui_pass`, `win32_window` hoist, `dx12_renderer` decomposition) keep 25/29 `#![forbid(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, and all `// SAFETY:` proofs clean |
| Host↔Shader ABI parity (`SHD-004`) | `crates/monorok-rhi`, `monorok-shader`, `shaders/modules/*.slang` | ABI / Real-Time | Verified (Audit + Retraction) | `cfd40b9` | Exact `#[repr(C, align(16))]` layout parity across all GPU POD structs; Wave 3 decomposed `pbr_gi_post.slang` into 8 `shaders/modules/*.slang` headers + `froxel_fog_rt.slang` for 5 AAA RT passes (shadowed RT Froxel Fog, SSR+RTGI, Volumetric God-Rays + Dual-Kawase Bloom, Rain Wetness/Puddles, GPU Foliage Wind + BLAS refits) with transitive `.mrkpso` cache hashing |
| Clean-room media & container decoders | `crates/monorok-codecs`, `crates/monorok-assets` | Parser / Memory | Verified (Audit + Retraction) | `3420050` | `CODEC-A1..A3`, `B-2` (JPEG `dc_cat`), `B-3` (`MrkPackArchive::extract`) fixed with negative tests; `9/9` codec/asset mutants killed; Wave 1 migrated `.mrk` cook callers to `monorok-assets` |
| `MRKN` UDP rollback codec & `.mrkflight` | `crates/monorok-net`, `crates/monorok-replay` | Protocol / Determinism | Verified (Audit + Retraction) | `3420050` | `PROTO-A1`, `PROTO-A2`, `PROTO-B1`, `A3/A4/B4/B5` fixed; `8/8` net/replay mutants killed; Wave 1 unified `InputHistory<T>` (`input_history.rs`) with full deterministic rollback parity |
| `LuauVm` bytecode & FFI schema boundary | `crates/monorok-script`, `api/engine.schema.toml` | Sandbox / Soundness | Verified (Audit + Retraction) | `3420050` | `SCRIPT-A4`, `SCRIPT-A5`, `SCRIPT-B1` fixed; Wave 1 extracted shared `host_dispatch.rs` (`-699` dup LOC) with AST/bytecode differential parity test; `verify-schemas` green |
| Slang compiler & `.mrkpso` cache loader | `crates/monorok-shader` | Parser / Integrity | Verified (Tool + Test) | `3420050` | `A-6` fixed (GPU/driver header check, atomic decode, `SPIRV_MAGIC` validation); live `slangc` tests pass (`6/6`) |
| `JobPool`, ECS state hash, physics sync & lock-free audio | `crates/monorok-core`, `monorok-ecs`, `monorok-physics`, `monorok-audio`, `monorok-scene`, `monorok` | Concurrency / Determinism | Verified (Audit + Retraction) | `2c0ab71` | Persistent `JobPool`, SIMD FMA, parallel narrowphase + graph-colored island solver, zero-alloc `EngineAssetStore::{update_deformable_mesh_slices, ...}` (retiring Noolith `AR-001`), `editor`/`dev-overlay` gates, 32 MiB `VkStagingRing` + `Transfer`/`AsyncCompute` queues, parallel `PreparedFrameScene`, lock-free SPSC `AudioCmdRing` + 32-lane SIMD audio, and workspace-wide Parnas modularization (`<= 1,450` LOC/file, 25/29 `#![forbid(unsafe_code)]`) |
| Real-time CPU budgets & `BUD-001` binary ceiling | `Cargo.toml`, `games/game-bastion` | Real-Time / Footprint | Verified (Tool + Test) | `3420050` | CPU budgets pass (`BUD-005`, `BUD-008`, `AI-001`); `BUD-001` passes at `1,846,784 B` (`1,803.5 KiB <= 2,048 KiB`, `244.5 KiB` headroom) under `[profile.release-dist]` (`panic = "abort"`) while `[profile.release]` retains `panic = "unwind"` (ADR 0001) |

> Allowed statuses: `Pending` · `Verified (Tool + Test)` · `Verified (Audit + Retraction)` · `Accepted Risk` · `Open Finding`

## Accepted Risks (Do Not Re-Report Unless Assumptions Change)

| ID | Risk Summary | Rationale / Compensating Control | Approved By & Date |
| :--- | :--- | :--- | :--- |
| _None yet_ | — | — | — |

## Audit Sign-Off History

| Date | Commit | Scope | Deterministic Gate | Confirmed Blocker/High | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-26 | `60d7958` | Initial baseline (`convergent-audit`, `realtime-budget-audit`, `protocol-audit`, `translator-verify`, `architecture-review`, `mutation-tdd`) | **FAIL** (`fmt`, `clippy`, `rustdoc`, `cargo-deny`, 1 test, `BUD-001`) | **12 High** (post-retraction) + `BUD-001` & test failure | **BLOCKED** |
| 2026-12-26 | `effc4d1` | Tracks 1–3 remediation + fresh-context convergence check + 20-mutant re-run (`19/19` non-equiv killed, `100%`) | **PASS** (`fmt`, `clippy -D warnings`, `rustdoc -D warnings`, `cargo-deny`, `verify-schemas`, modified & `monorok-cli` tests); `BUD-001` policy decision pending | **0 open High security/soundness** (`delta = 0`) | **PASS (Security/Soundness) · POLICY DECISION (`BUD-001`)** |
| 2026-12-26 | `b9cb107` | Full Strangler Fig refactor sweep (Waves 1–3: DRY, Parnas splits, 7-layer DIP DAG, `release-dist` `BUD-001`, `.agents/fitness.json`, ADR 0001, Tombstones) + full Git history alignment (Wave 4) | **PASS** (`fmt`, `clippy -D warnings`, `cargo-deny`, `verify-schemas`, `BUD-001` `1,803.5 KiB <= 2,048 KiB`, `interlinked verify --strict-ledger`, 7-layer DAG, GPU headless, `rustRepo.test.ts`) | **0 open Blocker / High** (`delta = 0`) | **PASS** |
| 2026-12-26 | `3420050` | PR #5 (Rust 1.101 Clippy, Ubuntu `cargo-deny`, CI web/fitness gates, Pages guard) + PR #6 (deeper Parnas splits on `monorok-physics`, `monorok-rhi-vk`, `monorok-rhi-dx12`) + `v0.21.0` pre-public secret/PII scan (`0` hits) | **PASS** (GitHub Actions Windows Rust 1.101 + Ubuntu Linux + Web/Fitness + `vite build`) | **0 open Blocker / High** (`delta = 0`) | **PASS** |
| 2027-01-02 | `feat/quality-visuals-mt-sweep` | Wave 1–6 sweep (ADR `0002`): hardening, zero-alloc deformable slice API + `editor`/`dev-overlay` gates, modular Slang + 5 AAA RT passes, persistent `JobPool`/SIMD FMA/parallel physics & `PreparedFrameScene`/32 MiB `VkStagingRing`/lock-free SPSC `AudioCmdRing`, and workspace-wide Parnas modularization (`<= 1,450` LOC/non-test `.rs`) | **PASS** (targeted `clippy -D warnings`, `cargo test --all-features`, LF & line-count gates) | **0 open Blocker / High** (`delta = 0`) | **PASS** |
