# Assurance Ledger — Monorok

> Finite coverage record for bounded, convergent security and fault audits (`convergent-audit`). Keep this file concise: agents skip `Accepted Risk` entries and unchanged `Verified` surfaces instead of re-auditing from scratch.

## Threat Model & Severity Floor

- **Trust Boundaries:** Untrusted inputs include external assets/scenes/containers (`.png`, `.jpg`, `.hdr`, `.wav`, `.ogg`, `.glb`, `.mrk`, `.mrkpak`, `.mrks`, `.mrkflight`, `.mrkvid`), untrusted `.mrkpso` shader cache files on disk, `MRKN` UDP rollback packets (`monorok-net`), user/mod Luau scripts and C#/WIT host calls (`monorok-script`), and untrusted shader source passed to `slangc`. Trusted boundary: OS kernel, GPU driver ABI, and compiled workspace binaries.
- **Out of Scope / Attacker Assumptions:** Local OS privilege escalation, malicious GPU firmware/drivers, and physical hardware tampering are out of scope.
- **Release Gate:** `0 open Blocker / High findings`, deterministic gates green (`cargo fmt`, `cargo clippy -D warnings`, `cargo doc -D warnings`, `cargo deny`, `cargo test --workspace --all-features`, `verify-schemas`, `BUD-001 <= 2 MiB`), convergence delta `= 0`.

## Attack-Surface & Invariant Coverage Matrix

| Surface / Invariant | Location | Lane | Status | Verified Commit | Notes / Proof |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Audited OS/GPU FFI & `unsafe` proofs | `crates/monorok-platform`, `monorok-rhi-{vk,dx12,metal}` | Safety / FFI | Verified (Audit + Retraction) | `fix/audit-remediation` | `FFI-B1` (`Arc<OwnedFileHandle>` + `overlapped_read_survives_reader_drop`) & `FFI-B2` (5 RHI resize zeroing/leak fixes) verified; 25/29 `#![forbid(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, all `// SAFETY:` proofs clean |
| Host↔Shader ABI parity (`SHD-004`) | `crates/monorok-rhi`, `monorok-shader`, `shaders/modules/shared_pod.slang` | ABI / Real-Time | Verified (Audit + Retraction) | `e8af53a` | Exact `#[repr(C, align(16))]` layout parity across all GPU POD structs |
| Clean-room media & container decoders | `crates/monorok-codecs`, `crates/monorok-assets` | Parser / Memory | Verified (Audit + Retraction) | `fix/audit-remediation` | `CODEC-A1..A3`, `B-2` (JPEG `dc_cat`), `B-3` (`MrkPackArchive::extract`) fixed with negative tests; `9/9` codec/asset mutants killed (`M01–M05`, `M11–M14`) |
| `MRKN` UDP rollback codec & `.mrkflight` | `crates/monorok-net`, `crates/monorok-replay` | Protocol / Determinism | Verified (Audit + Retraction) | `fix/audit-remediation` | `PROTO-A1`, `PROTO-A2`, `PROTO-B1`, `A3/A4/B4/B5` fixed with negative & multi-player overlapping-rollback tests; `8/8` net/replay mutants killed (`M06–M10`, `M18–M20`) |
| `LuauVm` bytecode & FFI schema boundary | `crates/monorok-script`, `api/engine.schema.toml` | Sandbox / Soundness | Verified (Audit + Retraction) | `fix/audit-remediation` | `SCRIPT-A4` (parse/call depth), `SCRIPT-A5` (string/table caps), `SCRIPT-B1` (`locals_high_water` register fix) fixed with differential & bomb tests; `verify-schemas` green |
| Slang compiler & `.mrkpso` cache loader | `crates/monorok-shader` | Parser / Integrity | Verified (Tool + Test) | `fix/audit-remediation` | `A-6` fixed (GPU/driver header check, atomic decode, `SPIRV_MAGIC` validation); live `slangc` tests pass (`6/6`) |
| `JobPool`, ECS state hash & physics sync | `crates/monorok-core`, `monorok-ecs`, `monorok-physics`, `monorok` | Concurrency / Determinism | Verified (Audit + Retraction) | `fix/audit-remediation` | `PROTO-B2` (`catch_unwind` + `RemainingGuard`), `PROTO-B3` (`type_name` hash order), `ecs_sync` `EcsManagedPhysicsBody` fix; `headless_game_with_rigid_body_steps_physics` green; `2/2` non-equiv ECS mutants killed |
| Real-time CPU budgets & `BUD-001` binary ceiling | `Cargo.toml`, `games/game-bastion` | Real-Time / Footprint | Open Finding | `fix/audit-remediation` | CPU budgets pass (`BUD-005` `3.50 µs`, `BUD-008` `39.70 µs`, `AI-001` `63.68 µs`); `game-bastion.exe` reduced `-830 KiB` (`3,433.5 -> 2,603.5 KiB` under `panic="unwind"`, `1,801.5 KiB` under `panic="abort"` probe) — awaiting `release-dist` profile vs ceiling policy decision |

> Allowed statuses: `Pending` · `Verified (Tool + Test)` · `Verified (Audit + Retraction)` · `Accepted Risk` · `Open Finding`

## Accepted Risks (Do Not Re-Report Unless Assumptions Change)

| ID | Risk Summary | Rationale / Compensating Control | Approved By & Date |
| :--- | :--- | :--- | :--- |
| _None yet_ | — | — | — |

## Audit Sign-Off History

| Date | Commit | Scope | Deterministic Gate | Confirmed Blocker/High | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-26 | `e8af53a` | Initial baseline (`convergent-audit`, `realtime-budget-audit`, `protocol-audit`, `translator-verify`, `architecture-review`, `mutation-tdd`) | **FAIL** (`fmt`, `clippy`, `rustdoc`, `cargo-deny`, 1 test, `BUD-001`) | **12 High** (post-retraction) + `BUD-001` & test failure | **BLOCKED** |
| 2026-12-26 | `fix/audit-remediation` | Tracks 1–3 remediation + fresh-context convergence check + 20-mutant re-run (`19/19` non-equiv killed, `100%`) | **PASS** (`fmt`, `clippy -D warnings`, `rustdoc -D warnings`, `cargo-deny`, `verify-schemas`, modified & `monorok-cli` tests); `BUD-001` `2,603.5 KiB` (`unwind`) / `1,801.5 KiB` (`abort` probe) | **0 open High security/soundness** (`delta = 0`); policy decision open on `BUD-001` `unwind` vs `release-dist` | **PASS (Security/Soundness) · POLICY DECISION (`BUD-001`)** |
