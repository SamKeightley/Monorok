# Agent Rules & Skills Index

> Load only task-relevant rules/skills. Keep root `AGENTS.md` < 100 lines. Enforce mechanical checks in [`.agents/fitness.json`](./fitness.json), autonomy in `.agents/interlinked.toml`, hooks in [`.agents/hooks.json`](./hooks.json), and tombstones in [`docs/decisions/TOMBSTONES.md`](../docs/decisions/TOMBSTONES.md).

## Core Rules (`.agents/rules/`)

- [`engineering.md`](./rules/engineering.md) — Deep modules, Functional Core/Shell, DRY, minimalism, fitness functions.
- [`agent-legibility.md`](./rules/agent-legibility.md) — 7 Laws of Dual-Sympathy code: LoB, grep-ability, inverted pyramid, token efficiency.
- [`verification.md`](./rules/verification.md) — Evidence-based completion, Single->Affected->Full tests, 2-hypothesis stop rule.
- [`security.md`](./rules/security.md) — OWASP ASVS/SSDF defaults: boundary parsing, deny-by-default auth, resource bounds, secrets hygiene.
- [`git-workflow.md`](./rules/git-workflow.md) — Protected `main`, worktrees, atomic commits, zero AI trailers, `.git-blame-ignore-revs`, Draft PRs.
- [`documentation.md`](./rules/documentation.md) — Diataxis separation, clear voice, same-PR code-to-docs parity.

## Core On-Demand Skills (`.agents/skills/`)

| Skill | When to Use |
| :--- | :--- |
| [`orient-codebase`](./skills/orient-codebase/SKILL.md) | Cold-start orientation: handoff, lockfile, INDEX, active slice. |
| [`spec-feature`](./skills/spec-feature/SKILL.md) | 1-page Given/When/Then spec before ambiguous or Tier-3 builds. |
| [`threat-model`](./skills/threat-model/SKILL.md) | STRIDE/LINDDUN and attack trees across trust boundaries. |
| [`plan-and-verify`](./skills/plan-and-verify/SKILL.md) | Tier-2/3 spine: blast radius, plan, implement, verify. |
| [`agent-orchestration`](./skills/agent-orchestration/SKILL.md) | Disjoint multi-agent fan-out: leases, workers, fan-in. |
| [`review-change`](./skills/review-change/SKILL.md) | Diff/PR review for spec fit, risk, tests, docs. |
| [`safe-refactor`](./skills/safe-refactor/SKILL.md) | Brownfield refactors: characterization tests, impact map, Strangler Fig. |
| [`systematic-debug`](./skills/systematic-debug/SKILL.md) | Root-cause debugging after 2 failed hypotheses. |
| [`convergent-audit`](./skills/convergent-audit/SKILL.md) | Bounded security/fault audit with gate, retraction, sign-off. |
| [`performance-audit`](./skills/performance-audit/SKILL.md) | Measure-first optimization: USE, open-loop latency, Roofline. |
| [`git-pr-workflow`](./skills/git-pr-workflow/SKILL.md) | Atomic commits, small PRs, stacking, Draft PRs. |
| [`pr-feedback-and-ci-resolve`](./skills/pr-feedback-and-ci-resolve/SKILL.md) | PR CI triage and review-thread resolution. |
| [`sync-docs`](./skills/sync-docs/SKILL.md) | Same-PR code-to-docs parity, doctests, links. |
| [`compound-and-prune`](./skills/compound-and-prune/SKILL.md) | Post-bug escape tagging and fitness rule graduation. |
| [`garbage-collect`](./skills/garbage-collect/SKILL.md) | Entropy sweeps via `interlinked doctor` and pruning. |
| [`audit-context`](./skills/audit-context/SKILL.md) | Drift, link, command, and token-budget audit of instructions. |
| [`session-handoff`](./skills/session-handoff/SKILL.md) | Compact gitignored `.agents/handoff.md` before handoff. |
| [`record-decision`](./skills/record-decision/SKILL.md) | ADRs in `docs/decisions/` or tombstones for rolled-back experiments. |
| [`challenge-and-frame`](./skills/challenge-and-frame/SKILL.md) | Ambiguous, Tier-3, or greenfield framing before edits. |
| [`spike-uncertainty`](./skills/spike-uncertainty/SKILL.md) | Unproven APIs, perf bounds, or tricky invariants. |
| [`doom-loop-breaker`](./skills/doom-loop-breaker/SKILL.md) | After >=3 consecutive failures on the same gate/test. |
| [`rollout-and-blast-radius`](./skills/rollout-and-blast-radius/SKILL.md) | Stateful paths, integrations, auth, or hot paths. |
| [`refactor-and-seam`](./skills/refactor-and-seam/SKILL.md) | Legacy/complex refactors: seams, differential parity, pure diffs. |
| [`stacked-change-and-monorepo`](./skills/stacked-change-and-monorepo/SKILL.md) | Changes >250 LOC, >=3 modules, or shared packages. |

## Installed Stack & Domain Packs

<!-- Appended during bootstrap or incremental pack installation. -->
- Stack Rule: [`rust.md`](./rules/rust.md) — Clippy, Miri, cargo-audit, unsafe/panic kill-list, fuzz/PBT.
- Stack Skill: [`unsafe-review`](./skills/unsafe-review/SKILL.md) — Rust unsafe/FFI SAFETY proofs, aliasing, layout, Miri.
- Stack Rule: [`typescript-node.md`](./rules/typescript-node.md) — TS/Node strict typecheck, boundary schemas, security kill-list.
- Stack Skill: [`bundle-budget`](./skills/bundle-budget/SKILL.md) — Production JS/CSS bundle budgets and splitting.
- Stack Skill: [`node-runtime-and-type-audit`](./skills/node-runtime-and-type-audit/SKILL.md) — TS schemas, AbortSignal timeouts, streams, SSR isolation.
- Stack Rule: [`gpu-shaders.md`](./rules/gpu-shaders.md) — Shader gates (slangc/spirv-val/dxc/naga), warp/barrier kill-list, ABI parity.
- Stack Skill: [`shader-validate`](./skills/shader-validate/SKILL.md) — Shader compilation, ABI, dispatch, differential checks.
- Stack Rule: [`shell-and-automation.md`](./rules/shell-and-automation.md) — Shell/PS/GHA gates (shellcheck/actionlint), quoting/strict mode.
- Stack Skill: [`shell-and-ci-audit`](./skills/shell-and-ci-audit/SKILL.md) — Shell quoting, strict traps, GHA SHA-pinning/fork safety.
- Rule: [`architecture-health.md`](./rules/architecture-health.md) — Deep modules, Parnas splits, Day-1 Quality Ratchets.
- Skill: [`architecture-review`](./skills/architecture-review/SKILL.md) — Complexity, duplication, dead code, layer boundaries audit.
- Skill: [`design-and-modularize`](./skills/design-and-modularize/SKILL.md) — Pattern selection and Parnas/Connascence splitting.
- Rule: [`concurrency-and-resilience.md`](./rules/concurrency-and-resilience.md) — Lock ordering, bounded queues, atomic persistence.
- Skill: [`concurrency-audit`](./skills/concurrency-audit/SKILL.md) — Timeouts, bulkheads, isolation, idempotency audit.
- Rule: [`crypto-and-protocols.md`](./rules/crypto-and-protocols.md) — Constant-time, CSPRNG/AEAD, Sans-I/O determinism, wire formats.
- Skill: [`protocol-audit`](./skills/protocol-audit/SKILL.md) — Crypto hygiene, determinism firewalls, wire integrity.
- Rule: [`devops-release.md`](./rules/devops-release.md) — Hardened containers, SHA-pinned Actions, DORA, SemVer.
- Skill: [`cicd-and-build-hardening`](./skills/cicd-and-build-hardening/SKILL.md) — Pinned toolchains, SHA-pinned Actions, DAG CI, OIDC.
- Skill: [`release-and-supply-chain`](./skills/release-and-supply-chain/SKILL.md) — Reproducible builds, SBOM/VEX, SLSA, canary rollouts.
- Skill: [`dependency-upgrade`](./skills/dependency-upgrade/SKILL.md) — Small-batch lockfile upgrades, CVE vetting, rollback.
- Rule: [`game-engineering.md`](./rules/game-engineering.md) — Fixed timestep, pools, spatial queries, deterministic replay, cooked assets.
- Skill: [`game-loop`](./skills/game-loop/SKILL.md) — Fixed-timestep loop, pools, saves, replay verification.
- Rule: [`graphics-rendering.md`](./rules/graphics-rendering.md) — Frame graphs, lifetimes, linear color, culling/LOD, SoA, roofline.
- Skill: [`frame-audit`](./skills/frame-audit/SKILL.md) — Captured frame audit for lifetimes, color, culling, budgets.
- Rule: [`numerical-and-dsp.md`](./rules/numerical-and-dsp.md) — IEEE 754 traps, FTZ/DAZ, conditioning, cross-ISA determinism, DSP stability.
- Skill: [`numerical-audit`](./skills/numerical-audit/SKILL.md) — IEEE 754 edges, conditioning, cross-ISA determinism, DSP stability.
- Rule: [`parsers-compilers-and-provers.md`](./rules/parsers-compilers-and-provers.md) — Fail-closed soundness, differential oracles, round-trip/fixpoint, fuzzing.
- Skill: [`translator-verify`](./skills/translator-verify/SKILL.md) — Soundness negative tests, differential parity, parser fuzzing.
- Rule: [`systems-and-hardware.md`](./rules/systems-and-hardware.md) — Zero-alloc RT paths, binary/RAM/latency budgets, HAL quarantine, ABI parity.
- Skill: [`realtime-budget-audit`](./skills/realtime-budget-audit/SKILL.md) — Allocations, binary/CPU/GPU budgets, ABI assertions, validation layers.
- Rule: [`testing-architecture.md`](./rules/testing-architecture.md) — Anti-theater testing, Red-Green TDD, deterministic fakes.
- Skill: [`mutation-tdd`](./skills/mutation-tdd/SKILL.md) — Red-Green spec tests, mutation testing, property/oracle checks.
- Rule: [`ui-engineering.md`](./rules/ui-engineering.md) — Design tokens, semantic HTML, WCAG 2.2 AA, 5 UI states, frame budgets.
- Skill: [`ui-audit`](./skills/ui-audit/SKILL.md) — UI quality audit: axe-core, keyboard Tab/Esc, 5 states, CWV.
- Skill: [`ui-implement`](./skills/ui-implement/SKILL.md) — Implement UI with tokens, 5 states, keyboard flow, a11y checks.
- Rule: [`units-and-spatial.md`](./rules/units-and-spatial.md) — Unit newtypes, explicit coordinate frames/handedness, tolerances.
- Skill: [`spatial-audit`](./skills/spatial-audit/SKILL.md) — Unit newtypes, typed frame transforms, geodesic math, tolerances.
- Rule: [`web-engineering.md`](./rules/web-engineering.md) — Progressive enhancement, CSP/HSTS/CORS, caching, technical SEO.
- Skill: [`web-audit`](./skills/web-audit/SKILL.md) — Web platform audit: headers, caching, bundles, media, SEO.
- Skill: [`web-implement`](./skills/web-implement/SKILL.md) — Platform HTML, headers, caching, browser checks.
