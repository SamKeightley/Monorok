# Experimental Game Engine

A game engine written in Rust: as low-level, fast, small and efficient as possible, while staying genuinely easy to use. Games are written in a scripting language, and the renderer aims for the same class as Unreal Engine 5, O3DE and Cyberpunk 2077.

## Documents

| Document | What it covers |
|---|---|
| [DESIGN.md](DESIGN.md) | Vision, goals, design principles, architecture, the reasoning behind each decision, licensing policy, decision log, risks and open questions |
| [SPEC.md](SPEC.md) | Numbered, testable requirements by module, performance and size budgets, crate layout, milestones and the dependency register |

Start with DESIGN.md. Use SPEC.md as the working checklist.

## Status

Draft v0.1 (2026-11-11). No code yet. The next step is answering the open questions in DESIGN.md section 10, then starting milestone M0 (a triangle on screen, with CI tracking size and build times).
