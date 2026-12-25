# Monorok

> Deterministic, zero-external-dependency Safe Rust game engine (29 workspace crates, Vulkan 1.3 / DX12 Ultimate / Metal 3, Slang shaders) paired with a React/Vite developer portal.

- **Stack:** Rust 2021 (`rust-version = 1.85`, `std`-only, `0` external crates) · Slang shaders (`shaders/`) · TypeScript 5.8 / React 19 / Vite 6 (`src/`)
- **Single Source of Truth:** This file and `.agents/` govern all coding agents. Check `.agents/handoff.md` (if present) and local `AGENTS.md` in `crates/monorok-rhi-vk/`, `crates/monorok-render/`, or `crates/monorok-physics/`.

## Commands

| Task | Command |
| :--- | :--- |
| Install | `npm ci --no-audit --no-fund` *(web portal only; Rust workspace has 0 external crates)* |
| Dev | `cargo run --release -p game-bastion -- --showcase` · Web: `npm run dev` |
| Single Test | `cargo test -p <crate> <test_name> -- --nocapture` |
| Affected / Package Test | `cargo test -p <crate>` *(Linux headless CI: `cargo test -p monorok-rhi-vk -p monorok-codecs -p monorok-net`)* |
| Full Test | `cargo test --workspace --all-features && cargo test -p monorok --no-default-features` |
| Lint / Format | `cargo fmt --all -- --check && cargo clippy --workspace --all-targets --all-features -- -D warnings && cargo deny check` |
| Typecheck / Docs / Schema | `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps && cargo run -p monorok-cli -- verify-schemas .` · Web: `npm run lint` |
| Build | `cargo build --release -p game-bastion -p monorok-cli` *(must keep `game-bastion.exe <= 2 MiB`)* · Web: `npm run build` |

## Boundaries

| Policy | Scope |
| :--- | :--- |
| **Do freely** | Read code, trace callers/graphs, run local tests/linters/builds, make focused edits on a feature branch. |
| **Ask first** | Add/upgrade dependencies (including any external Rust crate), alter public APIs or `api/engine.schema.toml`, rename/delete shared modules, change CI/infra, merge PRs, or do broad refactors. |
| **Never do** | Push directly to `main`, pass `--no-verify`, force-push shared branches, commit secrets/env files, run unapproved destructive resets (`reset --hard`), weaken checks/characterization tests, add `unsafe` outside the 4 HAL crates, imitate quarantined legacy code, or guess past 2 failed bug hypotheses. |

## Task-Tier Routing

| Tier | Scope | Required Rigor |
| :--- | :--- | :--- |
| **Tier 1** | Localized fix / 1–2 files | Edit directly, run single test + lint, atomic commit, report concisely. No ceremony. |
| **Tier 2** | Multi-file feature or refactor | Brief plan + blast-radius check (`plan-and-verify` / `safe-refactor`), affected suite, `sync-docs` if public surface changed, fresh-context diff review, Draft PR. |
| **Tier 3** | Schema, unsafe HAL, ABI, architecture | Explicit approval upfront, full suite, `sync-docs`, fresh-context verifier, Draft PR, log ADR (`record-decision`). |

## Canonical Examples vs. Legacy Quarantine

| Pattern | Canonical Reference (Mirror This) |
| :--- | :--- |
| Deterministic Safe Core / ECS | [`crates/monorok-ecs/src/lib.rs`](./crates/monorok-ecs/src/lib.rs) |
| CPU/GPU ABI Contract (`repr(C)`) | [`crates/monorok-rhi/src/renderer_types.rs`](./crates/monorok-rhi/src/renderer_types.rs) |
| Audited Unsafe HAL Boundary | [`crates/monorok-platform/src/lib.rs`](./crates/monorok-platform/src/lib.rs) |
| Web Portal Component (React/TS) | [`src/App.tsx`](./src/App.tsx) |

- **Legacy Quarantine (Do Not Imitate):** `monorok::runtime_store` shim (use `monorok-scene`/`monorok-render`); `crates/monorok-codecs/src/texture_cook.rs` `.mrk` wrapper (use `monorok-assets`); `game-bastion --bastion-window` (use `--showcase`); `.aistudio/`, empty `bun.lock`, `metadata.json`, `.env.example`, orphaned `src/components/HeroSection.tsx`, and stale 28-crate `src/engine/rustRepo.test.ts`.

## Known Landmines & Non-Obvious Rules

- **Clean-Room Safety Split:** 25/29 crates enforce `#![forbid(unsafe_code)]`; audited FFI (`#![deny(unsafe_op_in_unsafe_fn)]`, mandatory `// SAFETY:`) is strictly confined to `monorok-platform`, `monorok-rhi-vk`, `monorok-rhi-dx12`, and `monorok-rhi-metal`. Zero external Rust crates (`GEN-004`) and zero Unreal EULA code (`GEN-005`).
- **Binary Budget (`BUD-001`) & Unwind:** CI fails if `game-bastion.exe > 2,097,152 B` (relies on per-crate `opt-level = "z"/"s"` in `Cargo.toml`). Keep `[profile.release] panic = "unwind"` for library embedders.
- **Schema & Workspace Sync:** Edit `api/engine.schema.toml` only—never hand-edit `api/monorok.{d.luau,wit}`, `api/monorok_bindings.cs`, or `docs/SCRIPT_API.md` (run `verify-schemas .`; CI checks `git diff --exit-code api/ docs/`). Workspace member changes also affect `crates/monorok-cli/src/lib.rs` and `src/engine/workspaceGenerator.ts`.
- **Determinism & Coordinates:** Right-handed `+Y` up / `-Z` forward, Reverse-Z `[1.0, 0.0]`, zero steady-state frame allocations, no `HashMap`/`HashSet` iteration in simulation, LF line endings (`.gitattributes`).
- **Toolchain Quirks:** `monorok-shader` tests silently skip without `slangc`; `DxilSm6_6` targets `-profile sm_6_5`; `src/engine/*.test.ts` use `node:test` with extensionless imports and are not run in CI.

## On-Demand Context Hub

- **Rules & Skills Catalog:** [`.agents/INDEX.md`](./.agents/INDEX.md) *(skills under `.agents/skills/` are auto-discovered natively; read `INDEX.md` for all installed core, stack, and domain packs)*
- **Project Docs:** [`docs/architecture.md`](./docs/architecture.md) · [`docs/assurance-ledger.md`](./docs/assurance-ledger.md) · [`docs/decisions/`](./docs/decisions/0000-template.md) · [`.github/pull_request_template.md`](./.github/pull_request_template.md)
