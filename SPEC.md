# Experimental Game Engine: Specification

| | |
|---|---|
| Status | Draft v0.1, the beginnings of the specification |
| Owner | Sam |
| Created | 2026-11-11 |
| Companion document | [DESIGN.md](DESIGN.md) (the reasoning behind these requirements) |

---

## 0. About this specification

### 0.1 Purpose

This document turns the design into numbered, testable requirements. Each requirement can be checked off, linked from code and tests, and changed through the change log.

### 0.2 Conventions

- **MUST** means required. **SHOULD** means strongly recommended; skipping it needs a recorded reason. **MAY** means optional.
- Each requirement has a stable ID: a module prefix and a number (for example `ENT-004`). IDs are never reused. A removed requirement is marked *Withdrawn*, not deleted.
- **Milestone** says when a requirement must be met: `M0` to `M4` (section 6), or `Later`.
- References to `D-xxx` (decisions) and `Q-xx` (open questions) point to DESIGN.md sections 8 and 10.
- Requirements that depend on an unanswered question are marked **(depends on Q-xx)**.
- Numbers marked *provisional* are first estimates. They are re-baselined after M1, once there is something real to measure.

### 0.3 Status of this draft

This is a starting point. Sections 2 to 4 are reasonably complete for milestones M0 and M1. Later milestones are outlined and will gain detail as the earlier ones land.

---

## 1. Scope

### 1.1 In scope for v1

- A Rust engine runtime for Windows x64.
- Games written in a scripting language (Lua or Luau first, D-003).
- A renderer delivered in three tiers (Lite, Modern, High-end), built up over milestones M1 to M4.
- An offline asset cooker and a command-line project tool.
- An editor (milestone M3).

### 1.2 Out of scope for v1

Consoles, web, mobile, Linux and macOS, networking and multiplayer, and a content marketplace. Platform code is structured so these can be added later without changes above the platform layer (`PLAT-007`).

---

## 2. Global requirements

### 2.1 General (GEN)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| GEN-001 | Engine code is Rust, built with the stable toolchain. The toolchain version is pinned in `rust-toolchain.toml`. | MUST | M0 |
| GEN-002 | `unsafe` code is confined to the platform, GPU and core-memory crates. Every `unsafe` block has a `// SAFETY:` comment explaining why it is sound. All other crates use `#![forbid(unsafe_code)]`. | MUST | M0 |
| GEN-003 | Every third-party dependency is recorded in the dependency register (Appendix B) with its licence, purpose, and the engine interface that wraps it. | MUST | M0 |
| GEN-004 | Runtime dependencies use permissive licences only (MIT, Apache 2.0, BSD, zlib or equivalent). CI enforces this with `cargo-deny`. | MUST | M0 |
| GEN-005 | The engine contains no code copied, translated or ported from Unreal Engine. Code ported from permissively licensed sources (O3DE, Bevy and others) keeps its licence notices and is listed in Appendix B. | MUST | M0 |
| GEN-006 | Every subsystem is behind a Cargo feature. Disabling a feature removes its code from the final binary. | MUST | M1 |
| GEN-007 | CI records, for every commit: release binary size, clean build time and incremental build time. A regression of more than 5% fails the build unless explicitly accepted. | MUST | M0 |
| GEN-008 | The core runtime and renderer make no general-purpose heap allocations per frame in steady state. Development builds can report per-frame allocations. | MUST | M1 |
| GEN-009 | Every public item has documentation. Code examples in documentation compile and run as tests. | MUST | M1 |
| GEN-010 | Error messages state what went wrong, where (file, line, entity or asset), and, where possible, what to do about it. | MUST | M1 |
| GEN-011 | Logging is structured and levelled. Levels below a configured threshold are compiled out of release builds. | MUST | M0 |
| GEN-012 | Wherever practical, the engine produces the same results from the same inputs: system order, iteration order and random number streams are deterministic. | SHOULD | M1 |

### 2.2 Budgets (all provisional)

These budgets exist so that "small and fast" has numbers attached. They are first estimates, and a reference machine still needs to be chosen (Q-12).

| ID | Budget | Target | Milestone |
|---|---|---|---|
| BUD-001 | Release binary, minimal app (window, GPU clear, input) | ≤ 2 MB | M0 |
| BUD-002 | Release binary, Lite tier with scripting, excluding game assets | ≤ 5 MB | M1 |
| BUD-003 | Release binary, Modern tier with scripting, audio and physics, excluding game assets | ≤ 15 MB | M2 |
| BUD-004 | Launch to first presented frame, minimal app | ≤ 500 ms | M0 |
| BUD-005 | Engine main-thread CPU time per frame, empty scene | ≤ 0.5 ms | M1 |
| BUD-006 | Script hot reload, from file save to new code running | ≤ 1 s | M1 |
| BUD-007 | Shader hot reload, from file save to new shader on screen | ≤ 2 s | M1 |
| BUD-008 | Render graph build and compile, typical frame of about 100 passes | ≤ 0.1 ms CPU | M2 |
| BUD-009 | Clean release build of the whole engine | To be baselined at M0, then held | M0 |

---

## 3. Architecture and crate layout

### 3.1 Layers

The five layers in DESIGN.md section 5 map to crates. A crate may depend only on crates in its own layer or below. The workspace checks this in CI.

### 3.2 Proposed workspace layout

Crate names use the placeholder prefix `eng_` until the engine is named (Q-07).

```
engine/
  crates/
    eng_platform/        Platform: window, input, time, file IO, threads
    eng_gpu/             GPU layer: API-neutral interface
    eng_gpu_dx12/        GPU backend: Direct3D 12
    eng_gpu_vulkan/      GPU backend: Vulkan
    eng_core/            Core: memory, handles, jobs, math, logging, profiling
    eng_ecs/             Core: entity storage, queries, command buffers, reflection
    eng_render_graph/    Systems: render graph
    eng_render/          Systems: renderer, with tiers as features
    eng_shader/          Systems: Slang compilation, shader cache, hot reload
    eng_assets/          Systems: runtime asset formats, loading, streaming
    eng_audio/           Systems: mixer, output, spatial audio
    eng_physics/         Systems: physics interface and backend adapter
    eng_text/            Systems: shaping and glyph atlases
    eng_ui/              Systems: game and editor UI (design open, Q-10)
    eng_script/          Friendly API: script host interface, schema runtime
    eng_script_lua/      Friendly API: Lua or Luau host
    eng/                 Friendly API: the public facade (Game, World, prelude)
  tools/
    eng_cli/             Project tool: new, run, cook, package
    eng_cooker/          Offline asset importer and cooker
    eng_bindgen/         Generates script bindings and docs from the API schema
    eng_editor/          Editor (M3)
  api/
    engine.schema        Single source of truth for the script API
  games/
    testbed/             The first game (Q-01)
  examples/
  docs/
```

---

## 4. Module requirements

### 4.1 Platform (PLAT)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| PLAT-001 | Create and manage windows on Windows 10 (22H2) and Windows 11, x64, directly through Win32: create, resize, borderless fullscreen, close, and per-monitor DPI awareness. | MUST | M0 |
| PLAT-002 | Provide keyboard and mouse input, including raw mouse movement. Text input arrives as separate events from key presses. | MUST | M0 |
| PLAT-003 | Support gamepads through XInput at minimum. Evaluate GameInput. | MUST | M1 |
| PLAT-004 | Expose input both as polled state (held, pressed this frame, released this frame) and as an ordered event stream. | MUST | M0 |
| PLAT-005 | Provide a monotonic high-resolution clock. Support fixed-timestep simulation with variable-rate rendering. | MUST | M1 |
| PLAT-006 | Support asynchronous file reads (overlapped IO) and memory-mapped files. | MUST | M1 |
| PLAT-007 | Isolate all OS-specific code so a new platform requires no changes above the platform layer. | MUST | M0 |
| PLAT-008 | Evaluate DirectStorage for asset streaming. | SHOULD | M2 |

### 4.2 Core runtime

#### 4.2.1 Memory (MEM)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| MEM-001 | Provide a per-frame linear arena that is reset each frame, plus multi-frame variants for data the GPU uses across several frames. | MUST | M1 |
| MEM-002 | Provide pool allocators for fixed-size objects. | MUST | M1 |
| MEM-003 | Engine allocations go through engine allocator interfaces, tagged by subsystem. | MUST | M1 |
| MEM-004 | Development builds track memory per subsystem and show it in the profiler. | MUST | M1 |

#### 4.2.2 Handles (HND)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| HND-001 | A handle is a plain 64-bit integer made of an index and a generation counter (initially 32 bits each). | MUST | M1 |
| HND-002 | Using a handle to a destroyed object returns an error or `None`. It never causes undefined behaviour or a crash. | MUST | M1 |
| HND-003 | Rust handles are typed (`Handle<T>`) with no runtime cost. Handles crossing the script boundary carry a type tag that development builds validate. | MUST | M1 |
| HND-004 | Scenes and save games refer to objects by stable IDs, not raw handles, since handle values differ between runs. | MUST | M2 |

#### 4.2.3 Entity storage (ENT)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| ENT-001 | Store components in archetype tables: one contiguous array per component type, per archetype. | MUST | M1 |
| ENT-002 | Expose entities through an `Entity` handle with typed accessor methods (the friendly surface). | MUST | M1 |
| ENT-003 | Queries iterate matching tables directly, with no per-entity lookup, and can run in parallel on the job system. | MUST | M1 |
| ENT-004 | Structural changes (spawn, despawn, add or remove a component) made during iteration go through command buffers, applied at sync points defined in the frame schedule (`API-006`). | MUST | M1 |
| ENT-005 | Components register reflection metadata (name, fields, types) used by the editor, serialisation and scripts. | MUST | M1 |
| ENT-006 | Parent and child relationships are components, with automatic transform propagation. | MUST | M1 |
| ENT-007 | Support change detection: a query can ask for components that changed since the last time it ran. | SHOULD | M2 |

#### 4.2.4 Jobs (JOB)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| JOB-001 | Provide a work-stealing thread pool. Worker count defaults to logical cores minus one and is configurable. | MUST | M1 |
| JOB-002 | Each frame runs as a task graph with explicit dependencies between tasks. | MUST | M1 |
| JOB-003 | The main thread handles OS messages and submission and never waits on long-running jobs. | MUST | M1 |
| JOB-004 | Every job appears in the profiler. | MUST | M1 |

#### 4.2.5 Math (MATH)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| MATH-001 | Provide `f32` vector, matrix and quaternion types using SIMD. SSE2 is the guaranteed baseline on x64; an AVX2 path may be selected at build time. | MUST | M0 |
| MATH-002 | Define and document one coordinate convention. Proposed: right-handed, Y-up, metres, matching glTF, with reverse-Z depth. Importers convert from other conventions (for example Blender's Z-up). **(depends on Q-11)** | MUST | M1 |
| MATH-003 | Support large worlds through 64-bit world positions with camera-relative rendering. **(depends on Q-09)** | MAY | M2 |

#### 4.2.6 Profiling and diagnostics (PROF)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| PROF-001 | CPU profiling zones cost nothing when disabled, because they are compiled out. | MUST | M0 |
| PROF-002 | Record GPU timestamps for every render graph pass. | MUST | M1 |
| PROF-003 | Export profiling data to Tracy. | SHOULD | M1 |
| PROF-004 | Provide an in-game overlay: frame time, memory, draw and triangle counts. | MUST | M2 |

### 4.3 GPU layer (GPU)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| GPU-001 | Provide an explicit GPU interface built around DX12 and Vulkan concepts: device, queues (graphics, compute, copy), command lists, fences, resources and pipelines. | MUST | M0 |
| GPU-002 | Implement one backend at M0 and a second by M2. Metal comes after M4. **(depends on Q-04)** | MUST | M0 |
| GPU-003 | Use bindless resources: shaders reach textures, buffers and samplers through indices into global descriptor heaps. | MUST | M1 |
| GPU-004 | GPU resources are referred to by handles (`HND-001`). | MUST | M0 |
| GPU-005 | Sub-allocate GPU memory from large heaps. D3D12 Memory Allocator or Vulkan Memory Allocator (both MIT) may be used initially, behind the engine's interface. | MUST | M1 |
| GPU-006 | Support recording command lists on multiple threads. | MUST | M1 |
| GPU-007 | Release builds do no per-command validation. Debug builds enable the API validation layers and the engine's own checks. | MUST | M0 |
| GPU-008 | Query and report capabilities: mesh shaders, ray tracing, variable rate shading, sampler feedback, wave operations. The renderer chooses paths from these. | MUST | M1 |
| GPU-009 | Every resource and pass carries a debug name and markers visible in PIX, RenderDoc and Nsight. | MUST | M0 |
| GPU-010 | Support HDR display output, vsync modes and variable refresh rate. | SHOULD | M2 |
| GPU-011 | Cache compiled pipeline state on disk. | MUST | M2 |

### 4.4 Render graph (RG)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| RG-001 | Passes declare the resources they read and write and the queue they run on. | MUST | M1 |
| RG-002 | The graph computes resource transitions and barriers automatically. | MUST | M1 |
| RG-003 | Passes whose outputs are never used are culled. | MUST | M1 |
| RG-004 | Resources created outside the graph (swapchain, history buffers) can be imported. | MUST | M1 |
| RG-005 | Short-lived resources share memory when their lifetimes don't overlap. | MUST | M2 |
| RG-006 | Passes can be scheduled on async compute. | MUST | M2 |
| RG-007 | The graph builds within budget `BUD-008`. | MUST | M2 |
| RG-008 | The graph can be visualised, including resource lifetimes, for debugging. | SHOULD | M2 |

### 4.5 Renderer (REN)

#### 4.5.1 General

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-001 | Render tiers (Lite, Modern, High-end) are Cargo features. A game selects its tiers at build time, and unselected tiers are absent from the binary. Higher tiers may reuse lower-tier passes. | MUST | M1 |
| REN-002 | Rendering uses a linear HDR pipeline. | MUST | M1 |
| REN-003 | Lights use physical units (lux, lumens, candela) and exposure is physically based. | SHOULD | M2 |
| REN-004 | Tonemapping is selectable, with at least one filmic operator. HDR display output is supported (with `GPU-010`). | MUST | M2 |
| REN-005 | Depth uses reverse-Z with an infinite far plane. | MUST | M1 |
| REN-006 | Quality settings within a tier (resolution scale, shadow quality and similar) can change at runtime. | MUST | M2 |

#### 4.5.2 Lite tier

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-L01 | 2D sprite rendering with batching, layers and texture atlases. **(depends on Q-01)** | MUST | M1 |
| REN-L02 | Clustered forward shading with PBR materials. | MUST | M1 |
| REN-L03 | Baked lighting through lightmaps or light probes. | SHOULD | M2 |

#### 4.5.3 Modern tier

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-M01 | GPU-driven rendering: frustum and occlusion culling on the GPU (hierarchical depth), with indirect draws. | MUST | M2 |
| REN-M02 | Visibility buffer rendering. | MUST | M2 |
| REN-M03 | PBR material model compatible with glTF metallic-roughness. Clearcoat, sheen and transmission extensions should follow. | MUST | M2 |
| REN-M04 | Clustered lighting that handles thousands of dynamic lights. | MUST | M2 |
| REN-M05 | Virtual shadow maps. | MUST | M2 |
| REN-M06 | Temporal anti-aliasing and an upscaler interface. FSR (AMD FidelityFX, MIT) comes first. DLSS and XeSS are optional plugins under their vendors' licences. | MUST | M2 |
| REN-M07 | Post-processing: bloom, auto exposure, depth of field, motion blur. | MUST | M2 |
| REN-M08 | Physically based sky and atmosphere. | SHOULD | M2 |

#### 4.5.4 High-end tier

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| REN-H01 | Virtualised geometry: cluster hierarchies built offline (meshoptimizer), LOD selection on the GPU, a mesh shader path, and a compute fallback if older GPUs are supported. **(depends on Q-03)** | MUST | M4 |
| REN-H02 | Real-time global illumination using hardware ray tracing, with a software fallback if older GPUs are supported. **(depends on Q-03)** | MUST | M4 |
| REN-H03 | Ray-traced reflections and shadows. | MUST | M4 |
| REN-H04 | Path-tracing mode using ReSTIR for direct and indirect lighting, with denoising. | MUST | M4 |
| REN-H05 | Acceleration structures are built and updated efficiently for dynamic scenes. | MUST | M4 |

### 4.6 Shaders (SHD)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| SHD-001 | Shaders are written in Slang (D-006). | MUST | M0 |
| SHD-002 | Shipping builds use shaders compiled offline to DXIL and SPIR-V. Runtime compilation exists only in development builds. | MUST | M1 |
| SHD-003 | Shaders hot reload within budget `BUD-007`. | MUST | M1 |
| SHD-004 | Data structures shared between Rust and shaders are generated from one definition, so their layouts can't drift apart. | MUST | M1 |
| SHD-005 | Keep shader permutations low by preferring bindless resources and specialisation constants. CI tracks the permutation count. | SHOULD | M2 |
| SHD-006 | Users define materials as data (parameters plus an optional Slang snippet). A node-based material editor may follow with the editor. | MUST | M3 |

### 4.7 Assets (AST)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| AST-001 | Import glTF 2.0 (meshes, materials, skins, animations, scenes), PNG, JPEG, EXR, WAV and Ogg (Vorbis and Opus). | MUST | M1 |
| AST-002 | Runtime asset files have a versioned header, use relative offsets, can be memory-mapped, and need no parsing step. | MUST | M1 |
| AST-003 | Textures are stored GPU-compressed (BC1 to BC7, BC6H for HDR) with mipmaps. | MUST | M1 |
| AST-004 | Every source asset has a stable ID that doesn't change when its content changes. Scenes refer to assets by ID. | MUST | M1 |
| AST-005 | The cooker is incremental: it rebuilds only assets whose content or settings changed. | MUST | M1 |
| AST-006 | Development builds hot reload changed assets. | MUST | M1 |
| AST-007 | Meshes are stored with optimised vertex and index order, and split into meshlets for the Modern and High-end tiers. | MUST | M2 |
| AST-008 | Assets load asynchronously with priorities. Textures stream by mip level. | MUST | M2 |
| AST-009 | Shipping builds pack assets into compressed archives. | MUST | M2 |

### 4.8 Scripting (SCR)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| SCR-001 | Provide one first-class gameplay language: Lua or Luau (D-003). **(depends on Q-08)** | MUST | M1 |
| SCR-002 | The script API is defined once, in `api/engine.schema`. Bindings, type definitions and reference docs are generated from it. | MUST | M1 |
| SCR-003 | Scripts hold handles only, never pointers or references into engine memory. | MUST | M1 |
| SCR-004 | The API offers bulk operations (queries that run in Rust, batch updates), so common patterns don't cross the boundary once per entity. | MUST | M1 |
| SCR-005 | Scripts hot reload within budget `BUD-006`. Module state is kept where possible, with explicit hooks for migrating state. | MUST | M1 |
| SCR-006 | A script error never crashes the engine. It reports file, line and traceback, and the game either continues or pauses, depending on a setting. | MUST | M1 |
| SCR-007 | Scripts are sandboxed: no file, OS or network access unless the game grants it. | MUST | M1 |
| SCR-008 | Scripts can be debugged from VS Code through the Debug Adapter Protocol (breakpoints, stepping, inspecting variables). | MUST | M2 |
| SCR-009 | Type definitions are generated for editor autocomplete. | MUST | M2 |
| SCR-010 | A benchmark suite measures the cost of crossing the script boundary, tracked in CI. | MUST | M2 |
| SCR-011 | Advanced users can write native Rust gameplay plugins as an escape hatch. | MAY | M2 |
| SCR-012 | A WebAssembly host (component model, WIT interfaces generated from the same schema) adds support for other languages. | MAY | Later |
| SCR-013 | A C# host, generated from the same schema. **(depends on Q-02)** | MAY | Later |

### 4.9 Friendly API (API)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| API-001 | A complete minimal game (a window, a lit cube or a sprite, keyboard movement) takes no more than 15 lines of script. | MUST | M1 |
| API-002 | Each friendly API documents the lower-level API it is built on. | MUST | M1 |
| API-003 | Using the friendly API from Rust never requires lifetime annotations or manual borrow juggling. | MUST | M1 |
| API-004 | Defaults just work: a scene with only a camera and a mesh renders correctly lit with no configuration. | MUST | M1 |
| API-005 | Names and conventions are identical across Rust and script APIs, because both come from the schema. | MUST | M1 |
| API-006 | The frame schedule is fixed and documented: input, fixed updates, update, late update, render extraction, render. | MUST | M1 |

### 4.10 Audio (AUD)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| AUD-001 | Audio output goes directly through WASAPI. | MUST | M2 |
| AUD-002 | A mixer with buses, volume, pitch and streamed music. | MUST | M2 |
| AUD-003 | 3D positional audio with distance attenuation. | MUST | M2 |
| AUD-004 | Audio decoding uses libraries, per the build-versus-borrow rule. | MUST | M2 |

### 4.11 Physics (PHY)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| PHY-001 | Define an engine physics interface: bodies, colliders, joints, ray and shape queries, character controller. | MUST | M2 |
| PHY-002 | Provide one backend through that interface. Candidates: Rapier (Rust) or Jolt Physics (C++, MIT). | MUST | M2 |
| PHY-003 | Physics runs on a fixed timestep, with interpolation for rendering. | MUST | M2 |

### 4.12 Text and UI (TXT, UI)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| TXT-001 | Text shaping uses a HarfBuzz-compatible library. | MUST | M2 |
| TXT-002 | Glyphs render from signed-distance-field atlases, so text stays sharp at any size. | SHOULD | M2 |
| UI-001 | A game UI system, design to be decided. **(depends on Q-10)** | MUST | M3 |

### 4.13 Tools and editor (TOOL)

| ID | Requirement | Level | Milestone |
|---|---|---|---|
| TOOL-001 | A command-line cooker (`AST-001` to `AST-009`). | MUST | M1 |
| TOOL-002 | A project tool with `new`, `run`, `cook` and `package` commands, plus a project template. | MUST | M1 |
| TOOL-003 | An editor with scene view, hierarchy, inspector (driven by reflection, `ENT-005`), asset browser, and play-in-editor. | MUST | M3 |
| TOOL-004 | The editor is built with the engine's own UI and friendly API. | MUST | M3 |
| TOOL-005 | The editor includes profiler and render graph viewers. | SHOULD | M3 |
| TOOL-006 | Python scripting for editor and pipeline automation. | MAY | Later |

---

## 5. Platform and hardware targets

### 5.1 Operating system

Windows 10 (22H2) and Windows 11, x64 only, for v1.

### 5.2 GPU baseline (Q-03)

Two options, to be decided:

| | Option A: modern only | Option B: broad support |
|---|---|---|
| Minimum GPUs | DirectX 12 Ultimate class: NVIDIA RTX 20 series and later, AMD RX 6000 series and later, Intel Arc | Older DX12 and Vulkan GPUs as well |
| Ray tracing and mesh shaders | Assumed available everywhere | Optional, with fallback paths |
| Engineering cost | Lower: one path per feature | Higher: fallbacks for virtualised geometry, GI and shadows |
| Audience reach | Smaller | Larger |

### 5.3 Test hardware

By M2, the engine is tested on at least one GPU each from NVIDIA, AMD and Intel.

---

## 6. Milestones

Each milestone has exit criteria. It isn't done until they're all met.

### M0: Triangle

Workspace, CI with metrics (`GEN-007`) and licence checks (`GEN-004`), window and input, one GPU backend, Slang compilation, debug markers.

**Exit criteria:**
- A coloured triangle on screen, with clean validation layers.
- CI is green and recording binary size and build times.
- Baselines recorded for `BUD-001`, `BUD-004` and `BUD-009`.

### M1: Vertical slice

Core runtime (memory, handles, entity storage, jobs), basic render graph, cooker for glTF and images, Lite tier, Lua or Luau scripting with hot reload, project tool, testbed game.

**Exit criteria:**
- The first small game (Q-01) is playable, with all gameplay written in script.
- Script, shader and asset hot reload all work.
- All M1 budgets are measured and re-baselined.

### M2: Modern baseline

Modern tier, asset streaming, audio, physics, second GPU backend, profiler overlay, script debugging.

**Exit criteria:**
- A large test scene (scale to be set at M1) holds target frame rate on the reference machine (Q-12).
- Tested on NVIDIA, AMD and Intel GPUs.

### M3: Tools

Editor, game UI system, material authoring.

**Exit criteria:**
- The testbed game's levels can be built entirely in the editor.

### M4: Signature rendering

High-end tier: virtualised geometry, real-time global illumination, ray-traced reflections and shadows, path tracing.

**Exit criteria:**
- A showcase scene rendered at High-end quality, compared side by side against an equivalent Unreal 5 scene.

---

## 7. Open questions

The open questions are tracked in one list, in DESIGN.md section 10. Requirements that depend on them are marked **(depends on Q-xx)** above.

---

## Appendix A: Glossary

| Term | Meaning |
|---|---|
| Archetype | A group of entities that have exactly the same set of component types, stored together in one table |
| Bindless | Shaders reach resources through indices into large global tables, instead of binding each resource before each draw |
| Command buffer (ECS) | A list of deferred structural changes, applied later at a safe point |
| Cooker | The offline tool that turns source assets into the engine's runtime formats |
| Generational handle | An index plus a generation counter. The counter changes when a slot is reused, so old handles can be detected |
| GPU-driven rendering | The GPU decides what to draw and issues its own draw commands |
| Hot reload | Replacing code, shaders or assets while the game is running |
| Meshlet | A small cluster of triangles (typically up to 128), the unit of culling and LOD in virtualised geometry |
| ReSTIR | A family of sampling techniques that reuse light samples across pixels and frames, which makes real-time path tracing practical |
| Render graph | A per-frame description of render passes and the resources they use, from which the engine derives ordering, synchronisation and memory reuse |
| Reverse-Z | Storing depth so the far plane is 0 and the near plane is 1, which greatly improves depth precision |
| Visibility buffer | A buffer that stores only which triangle covers each pixel. Materials are shaded afterwards in a separate pass |
| WIT | WebAssembly Interface Types, the interface language of the WebAssembly component model |

## Appendix B: Dependency and reference register

These are initial **candidates**. Each licence is verified when the dependency is adopted, and `cargo-deny` enforces the policy automatically (`GEN-004`).

| Name | Purpose | Licence | Status |
|---|---|---|---|
| `windows` (Microsoft) | Win32 and Direct3D 12 bindings | MIT or Apache 2.0 | Candidate |
| `ash` | Vulkan bindings | MIT or Apache 2.0 | Candidate |
| Slang | Shader compiler | Apache 2.0 with LLVM exception (verify) | Candidate |
| `mlua` | Lua and Luau embedding | MIT | Candidate |
| Lua 5.4, LuaJIT, Luau | Script runtimes (Q-08) | MIT | Candidate |
| meshoptimizer | Mesh optimisation and meshlet building | MIT | Candidate |
| AMD FidelityFX SDK | FSR upscaling and effects | MIT | Candidate |
| NVIDIA DLSS SDK | DLSS upscaling (optional plugin) | NVIDIA licence (verify terms) | Candidate |
| Intel XeSS SDK | XeSS upscaling (optional plugin) | Intel licence (verify terms) | Candidate |
| D3D12 Memory Allocator, Vulkan Memory Allocator | GPU memory sub-allocation (`GPU-005`) | MIT | Candidate |
| Rapier | Physics backend option | Apache 2.0 | Candidate |
| Jolt Physics | Physics backend option | MIT | Candidate |
| rustybuzz | Text shaping | MIT | Candidate |
| Tracy | Profiler | BSD 3-Clause | Candidate |
| `gltf` | glTF import in the cooker (offline only) | MIT or Apache 2.0 | Candidate |
| Zstandard, LZ4 | Archive compression | BSD (verify the chosen bindings) | Candidate |
| Wasmtime | WebAssembly host (`SCR-012`, later) | Apache 2.0 with LLVM exception (verify) | Later |
| `cargo-deny` | Licence and dependency checks in CI (tool, not shipped) | MIT or Apache 2.0 | Candidate |

**Ported code:** none yet. Any code ported from O3DE, Bevy or elsewhere is listed here with its source, licence and the files it went into (`GEN-005`).

---

## Change log

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-11-11 | First draft |
