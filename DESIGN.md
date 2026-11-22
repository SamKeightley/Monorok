# Experimental Game Engine: Design Document

| | |
|---|---|
| Status | Draft v0.1 |
| Owner | Sam |
| Created | 2026-11-11 |
| Companion document | [SPEC.md](SPEC.md) (draft specification) |

This document explains what the engine is for, the principles behind it, and the reasoning behind each major decision. It answers "why". The specification answers "what, exactly", in numbered, testable requirements.

Decisions are marked with one of three statuses:

- **Decided**: a goal or choice Sam has made.
- **Proposed**: a recommendation that still needs Sam's confirmation.
- **Open**: an unanswered question (listed in section 10).

---

## 1. Vision

A game engine written in Rust that is as low-level, fast, small and efficient as possible, while also being genuinely pleasant to use, with systems that make sense the first time you meet them. Games are written in a scripting language. The renderer aims to be competitive with the best in the industry: Unreal Engine 5, O3DE's Atom renderer, and Cyberpunk 2077's RED Engine.

### The core insight

Performance and friendliness only fight each other when an engine forces one level of abstraction on everyone. This engine is built in layers with escape hatches:

- Simple things take a handful of lines.
- Hard things are possible without forking the engine.
- Performance lives in the lower layers, friendliness in the upper layers, and every layer stays public, so a user can drop down exactly one level when they need to.

---

## 2. Goals and non-goals

### Goals (Decided)

| ID | Goal | What it means in practice |
|---|---|---|
| G1 | Performance | Low, predictable frame times. No hidden costs on the hot path. |
| G2 | Small size | Small binaries and a small dependency tree. Features you don't use aren't compiled in. |
| G3 | Efficiency | Low memory use, fast loading, fast startup, good battery and thermal behaviour. |
| G4 | Usability | Intuitive systems, sane defaults, helpful error messages, fast iteration. |
| G5 | Top-tier rendering | A renderer in the same class as Unreal 5, O3DE Atom and Cyberpunk 2077. |
| G6 | First principles | Designs derived from constraints rather than copied. The engine owns its hot path. |
| G7 | Scripted gameplay | Games are written in a scripting language on top of the Rust core. |

### Non-goals for the first versions (Proposed)

- Shipping on every platform at once. Windows x64 comes first (see D-009).
- Consoles. These need developer agreements with Sony, Microsoft or Nintendo and come much later, if ever.
- Web and mobile targets.
- Networking and multiplayer.
- Matching Unreal's breadth of tools, marketplace or film features. The aim is to match the quality of its core, not its size.

---

## 3. Design principles

These are the tie-breakers. When two options look equally good, the one that better follows these principles wins.

1. **Layers with escape hatches.** Every friendly API is built on a documented lower-level API that users can call directly.
2. **Data-oriented core, object-like surface.** Data is stored for the CPU's benefit (tight arrays). It's presented for the human's benefit (things with methods).
3. **The engine owns the data; everyone else holds handles.** Scripts, tools and game code refer to engine objects through generational handles, never through pointers or borrowed references.
4. **Chunky, not chatty.** Boundaries (engine to script, CPU to GPU, game to OS) are crossed with bulk operations, not one call per object.
5. **Pay only for what you use.** Subsystems and render tiers are compile-time features. A 2D game doesn't carry a path tracer.
6. **Measure everything.** Binary size, frame time, memory, load time and compile time are tracked in CI from the first commit. Small, fast engines stay that way because someone measures them.
7. **First principles for design; own the hot path; borrow solved standards.** See section 6.7.
8. **Errors are part of the user experience.** An error message should say what went wrong, where, and what to do about it.
9. **Iteration speed is a feature.** Hot reload for scripts, shaders and assets is designed in from day one, not added later.
10. **Build it alongside a real game.** The engine only gains features a real game needs. This is the main defence against the engine becoming a project that never ships.

---

## 4. Landscape and positioning

### Existing Rust engines (as of November 2026)

| Engine | What it is | Strengths | Trade-offs |
|---|---|---|---|
| Bevy | ECS-first engine, version 0.20 released October 2026 | Large community, modern renderer, experimental path tracer (Solari) | Heavily ECS-first, large dependency tree, breaking changes each release, editor still in progress |
| Fyrox | Editor-first engine, reached 1.0 in 2026 after seven years | Stable release line, Unity-like visual editor | Smaller community |
| macroquad | Minimal raylib-style library | Very approachable: you just write a main function | Library rather than engine, 2D-focused |

### Reference engines (non-Rust)

- **Unreal Engine 5**: the benchmark for rendering (Nanite, Lumen, virtual shadow maps). Its techniques are documented in public SIGGRAPH talks.
- **O3DE**: open source under Apache 2.0. Its Atom renderer is modular, data-driven, supports forward+ and deferred rendering with ray tracing and global illumination, and uses its own shading language (AZSL).
- **Cyberpunk 2077 (RED Engine)**: closed source. Its path-traced "Overdrive" mode builds on NVIDIA's published ReSTIR research.

### The gap this engine fills

Nobody currently offers this combination: macroquad-level approachability, a data-oriented core that scales to very large scenes, fast iteration through scripting and hot reload, and a renderer that scales from tiny 2D games up to AAA-class 3D.

---

## 5. Architecture overview

```
 ┌───────────────────────────────────────────────────────────┐
 │ Tools          Editor, inspector, profiler UI, cooker     │  ▲ friendliness
 ├───────────────────────────────────────────────────────────┤  │
 │ Friendly API   Game, World, scenes, handles, defaults     │  │
 │                Scripting host (Lua/Luau first)            │  │
 ├───────────────────────────────────────────────────────────┤  │
 │ Systems        Renderer (tiers), physics, audio, assets,  │  │
 │                text, UI                                   │  │
 ├───────────────────────────────────────────────────────────┤  │
 │ Core runtime   Entity storage, jobs, memory arenas,       │  │
 │                handles, math, profiling                   │  │
 ├───────────────────────────────────────────────────────────┤  │
 │ Platform       Window, input, timing, file IO, threads    │  │
 │                GPU layer (DX12, Vulkan; Metal later)      │  ▼ performance
 └───────────────────────────────────────────────────────────┘
   Operating system, GPU drivers, DX12 / Vulkan / Metal (the floor)
```

Rules:

- A layer may depend only on layers below it.
- Every layer is a public, documented crate. Nothing is "internal only" except true implementation details.
- The scripting host sits beside the friendly API. Scripts see the same concepts as Rust users, through generated bindings.

The proposed crate layout is in SPEC.md section 3.

---

## 6. Key design areas

### 6.1 Data model: a hybrid of ECS and objects (Proposed, D-012)

An entity-component system (ECS) stores data in tight arrays, which is ideal for the CPU cache and for multithreading. But many people find it unintuitive. Scene graphs, like Godot's node tree, are intuitive but scatter data in memory.

The engine uses both views of the same data:

- **Storage**: components are stored in archetype-style tables: one array per component type, grouped by entity "shape". This is what the CPU sees.
- **Friendly surface**: users mostly work with entities as typed handles with methods (`ship.position()`, `ship.forward()`). This is what people see.
- **Fast path**: for hot loops over thousands of entities, users write queries that iterate the raw arrays directly.
- **Hierarchy**: parent and child relationships (attachments, scene structure) are stored as components, so a scene graph exists as a view without dictating memory layout.

### 6.2 Memory and concurrency

- **Arenas over a general-purpose heap.** Per-frame data uses a linear arena that is reset each frame. Fixed-size objects use pools. The goal is zero heap allocations per frame in steady state.
- **Generational handles** (D-011). A handle is a plain 64-bit integer: an index plus a generation counter. Using a handle to a destroyed object fails safely instead of crashing. Handles are also the key to friendly Rust: users never write lifetimes, and handles cross language boundaries cleanly.
- **Deferred structural changes.** Spawning, despawning and adding components go through command buffers that are applied at defined sync points. This removes most borrow-checker fights ("cannot borrow world as mutable twice").
- **Job system.** A work-stealing thread pool runs a per-frame task graph. The main thread handles OS messages and submits work.

### 6.3 Scripting (Proposed, D-003)

Games are written in a scripting language (Decided, D-002). Sam's original candidates were Python, Lua, Java and C#.

| Language | Runtime size | Speed | Embedding from Rust | Assessment |
|---|---|---|---|---|
| Lua / Luau | Hundreds of KB | Fast (LuaJIT very fast) | Easy (`mlua`) | Best fit for the size and performance goals. Long history in games. |
| C# | Tens of MB | Fast (JIT) | Doable (.NET hosting) but fiddly | Large developer pool from Unity and Godot. Heavy runtime. |
| Python | Tens of MB | Slow for per-frame logic | Easy to call, painful to ship | Great for editor and pipeline tooling, not for gameplay. |
| Java | Very large (JVM) | Fast once warmed up | Clunky (JNI), GC pauses | High cost, little demand from game developers. |

**Recommendation:**

1. Make **Lua or Luau** the first-class gameplay language and make it excellent. Luau (Roblox's Lua variant) adds optional types and sandboxing, which helps usability (Q-08).
2. Define the engine's script API in a **schema** from day one, and generate bindings from it. Adding a language later then means writing a generator, not rewriting the API.
3. Treat **WebAssembly** as the long-term path to "any language". One WASM host, using the component model's interface definitions (WIT), gives Rust, C#, C++, Zig and others for the price of one binding layer. It also provides sandboxing for mods.
4. Use **Python** for editor and pipeline scripting only.
5. **Drop Java.**

Whether **C#** comes early depends on the target audience (Q-02). If Unity developers are the main audience, C# moves up the roadmap.

**Boundary rules** (these matter more than the language choice):

- Scripts express intent ("move all asteroids by their velocity"). The Rust core does bulk work.
- Scripts hold handles, never pointers.
- Script state survives hot reload where possible.

### 6.4 Rendering (Decided goal, G5; approach Proposed)

#### Staged roadmap

The headline features all depend on a foundation that has to exist from day one. Adding it later means a rewrite.

| Stage | Contents | Purpose |
|---|---|---|
| 1. Foundation | Own GPU layer over DX12 and Vulkan, render graph, bindless resources, GPU-driven culling and indirect drawing | Everything else plugs into this |
| 2. Modern baseline | Visibility buffer, PBR materials, clustered lighting, virtual shadow maps, temporal anti-aliasing, upscalers (FSR, DLSS, XeSS) | Looks like a current AAA game |
| 3. Signature features | Virtualised geometry (Nanite-class), real-time global illumination (Lumen-class), path tracing with ReSTIR and denoising | Competes with Unreal and Cyberpunk |

Two foundation pieces in brief:

- **Render graph.** Each frame is described as a graph of passes and the resources they read and write. The engine then works out synchronisation, memory reuse and pass ordering automatically. It keeps a complex renderer maintainable and is where much of the GPU performance comes from.
- **GPU-driven rendering.** The GPU decides what's visible and issues its own draws, instead of the CPU submitting thousands of draw calls. This is the precondition for virtualised geometry and very large scenes.

#### Scalable tiers (Proposed, D-010)

A renderer at this level is the biggest part of any engine and pulls against the size goal (G2). The answer is tiers that compile in only when used:

| Tier | For | Contents |
|---|---|---|
| Lite | 2D, stylised, low-end | Sprite batching, clustered forward shading, baked lighting |
| Modern | Most 3D games | Stage 2 feature set |
| High-end | AAA-class visuals | Stage 3 feature set, hardware ray tracing |

#### Graphics API (Proposed, D-005)

Use the engine's own thin GPU layer directly over **DX12** (via the `windows` crate) and **Vulkan** (via `ash`), with **Metal** later. Unreal and O3DE both use their own layer like this.

wgpu was considered and is a reasonable choice for many engines, but not for this goal. As of wgpu 29 and 30 (2026), ray tracing and mesh shading are still marked experimental, and its safety validation adds CPU overhead that top-end renderers avoid.

Which backend comes first is open (Q-04).

#### Shader language (Proposed, D-006)

Use **Slang**. It compiles one shader source to DXIL (DX12), SPIR-V (Vulkan) and Metal, and has modules and generics that help keep shader code organised. It fills the same role as O3DE's AZSL.

#### Hardware baseline (Open, Q-03)

If the engine requires DirectX 12 Ultimate-class GPUs (NVIDIA RTX 20 series and later, AMD RX 6000 series and later, Intel Arc), it can rely on hardware ray tracing and mesh shaders everywhere. That removes a large amount of fallback work. Supporting older GPUs means maintaining fallback paths for both.

### 6.5 Assets

- **Source formats** come in through an offline importer ("cooker"): glTF for meshes and scenes (Blender exports it natively), PNG and EXR for images, WAV and Ogg for audio.
- **Runtime formats** are the engine's own: versioned binary files that can be memory-mapped and used with no parsing step. Textures are stored pre-compressed for the GPU, and meshes are stored pre-split into meshlets. This is one of the biggest wins available for load times and size (G2, G3).
- **Assets are referenced by stable IDs and handles**, loaded asynchronously, and hot reloaded in development builds.

### 6.6 Iteration and tooling

Rust's compile times are the biggest single threat to usability (G4). Mitigations:

- Gameplay lives in scripts, so most changes never touch the Rust compiler.
- Script, shader and asset hot reload in development builds.
- Development builds can use a prebuilt engine, so game projects don't recompile it.
- A minimal dependency tree (section 6.7) keeps clean builds short.
- Compile time is a tracked metric (principle 6).

The editor comes after the runtime is solid (milestone M3). It is built with the engine itself, so it also serves as a large test of the friendly API.

### 6.7 Build versus borrow: what "from scratch" means here (Decided principle, D-007)

"First principles" applies to two things:

1. **Deriving designs from constraints.** This always applies. Example: Nanite starts from the observation that the screen only has about 8 million pixels, so rendering cost should scale with pixels rather than triangles. Understanding the constraint lets the engine reach its own answer.
2. **Writing the code ourselves.** This applies where it pays off.

**The three-question rule.** Write a component ourselves if:

1. It is on the hot path, where performance matters every frame.
2. It is part of what makes this engine distinctive: its speed or its friendliness.
3. It is small enough to own and maintain for years.

If not all three, use a well-tested library behind the engine's own interface, so it can be replaced later.

| Area | Approach |
|---|---|
| Memory, entity storage, jobs, math | Write ourselves |
| Platform layer (Win32 window and input) | Write ourselves on top of OS APIs |
| GPU layer and render graph | Write ourselves |
| Rendering techniques | Write ourselves, from published research |
| Asset formats and cooker | Write ourselves |
| Friendly API, editor, script API | Write ourselves |
| Text shaping | Library (correct shaping for every script is years of edge cases) |
| Image and audio codecs | Library (standard formats; parser bugs can be security holes) |
| Scripting VM | Library (writing a Lua or WASM runtime is an engine-sized project) |
| Physics | Library first, behind an interface. Replace later if outgrown. |
| Cryptography (if networking arrives) | Library, always |
| Mesh optimisation (meshlets) | Library (meshoptimizer, MIT) |
| DLSS, XeSS | Vendor SDKs (closed technology) |

The floor: the operating system, GPU drivers, and the DX12, Vulkan and Metal APIs. "From scratch" starts there.

---

## 7. Reference and licensing policy (Decided, D-008)

This policy exists to keep the engine's code clean, so it can be released under any licence Sam chooses later (Q-05).

| Source | Licence | What's allowed |
|---|---|---|
| Unreal Engine source | Epic EULA | Read it, learn from it, discuss it. **Never copy, translate or port its code.** A Rust port of Unreal code is still a derivative work, and the EULA only allows Engine Code to be distributed to other Unreal licensees. |
| Unreal techniques | Public talks and papers | Implement freely from SIGGRAPH talks, papers and blog posts. These are the preferred reference for Unreal's techniques. |
| O3DE / Atom | Apache 2.0 | Study and port. Ported code must keep its licence and attribution notices, and ported files must be marked. |
| Bevy | MIT or Apache 2.0 | Study and port with attribution. The most directly useful reference, since it's already Rust. |
| Research papers | Varies | Implement techniques freely. Watch for patents on specific methods. |
| Cyberpunk 2077 | Closed source | Not available. Use the published ReSTIR research it builds on. |

**Dependency policy:** runtime dependencies must use permissive licences (MIT, Apache 2.0, BSD, zlib, or similar), so games built with the engine aren't encumbered. This is enforced automatically with `cargo-deny`. Copyleft licences (GPL, LGPL) are not allowed in the runtime.

This policy is a practical summary, not legal advice. If the engine becomes commercial, a review by a lawyer is worthwhile.

---

## 8. Decision log

| ID | Decision | Status | Rationale |
|---|---|---|---|
| D-001 | The engine is written in Rust | Decided | Safety, performance, modern tooling |
| D-002 | Games are written in a scripting language | Decided | Fast iteration; keeps gameplay away from Rust compile times |
| D-003 | Lua/Luau first-class; API defined in a schema; WASM as long-term multi-language path; C# timing depends on audience; Python for tooling only; Java dropped | Proposed | Section 6.3 |
| D-004 | Renderer targets the Unreal 5, O3DE and Cyberpunk 2077 class | Decided | Goal G5 |
| D-005 | Own GPU layer over DX12 (`windows`) and Vulkan (`ash`), Metal later, instead of wgpu | Proposed | wgpu ray tracing and mesh shading still experimental; validation overhead |
| D-006 | Slang as the shader language | Proposed | One source for DXIL, SPIR-V and Metal |
| D-007 | Built from first principles, using the three-question build-versus-borrow rule | Decided (principle); boundaries Proposed | Section 6.7 |
| D-008 | Unreal: learn, never port. O3DE and Bevy: may port with attribution | Decided | Licence terms (section 7) |
| D-009 | Start narrow: Windows x64, one GPU backend, one test game | Proposed | A good focused core is easier to port than a broad unfinished one |
| D-010 | Renderer delivered in compile-time tiers (Lite, Modern, High-end) | Proposed | Reconciles G2 with G5 |
| D-011 | Generational handles for all cross-system and cross-language references | Proposed | Safety, no lifetimes in user code, clean script boundary |
| D-012 | Hybrid data model: ECS storage with an object-like friendly surface | Proposed | Section 6.1 |

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Scope grows without end | The engine never ships | Build alongside one real game (principle 10); milestones with exit criteria (SPEC.md section 6) |
| Rust compile times hurt iteration | Users give up | Scripted gameplay, hot reload, prebuilt engine, few dependencies, compile time tracked in CI |
| Renderer complexity outpaces the team | Stage 3 never arrives | Stage the roadmap; stages 1 and 2 are valuable on their own |
| Limited time or team size | Slow progress | Narrow initial scope (D-009); borrow solved standards (D-007) |
| GPU driver bugs and vendor differences | Crashes and visual bugs | Test on NVIDIA, AMD and Intel early; validation layers in debug builds |
| Licence contamination | Can't release the engine | Policy in section 7, enforced with `cargo-deny` |
| Binding maintenance across languages | Features lag in some languages | One schema, generated bindings, one first-class language |
| Dependencies change their APIs | Ongoing maintenance | Wrap every dependency behind the engine's own interface |

---

## 10. Open questions

| ID | Question | Why it matters |
|---|---|---|
| Q-01 | What is the first game made with the engine, and is it 2D or 3D? | Decides the first features and the first render tier |
| Q-02 | Who is the main audience: hobbyists and modders, or developers coming from Unity? | Decides whether C# comes early |
| Q-03 | What is the minimum supported GPU? | Decides whether ray tracing and mesh shaders can be assumed |
| Q-04 | Which GPU backend comes first, DX12 or Vulkan? | DX12 has the best Windows tooling and DX12 Ultimate features; Vulkan is the path to Linux and Android |
| Q-05 | How will the engine itself be licensed (open source, which licence, or closed)? | Affects the dependency policy and contributions |
| Q-06 | How much time, and how many people, are available? | Sets a realistic milestone pace |
| Q-07 | What is the engine called? | Naming crates, docs and repository |
| Q-08 | Lua 5.4, LuaJIT or Luau? | Speed versus type checking and sandboxing |
| Q-09 | Are very large worlds needed (64-bit world coordinates)? | Affects math types and transforms from the start |
| Q-10 | How is the editor UI built: immediate mode or retained? | Affects the UI system design |
| Q-11 | Confirm the coordinate convention (proposed: right-handed, Y-up, metres, matching glTF) | Fixed early; expensive to change later |
| Q-12 | Which machine is the reference machine for performance budgets? | All budgets in SPEC.md section 2.2 are measured against it |

---

## Sources

- [Bevy 0.20 release notes](https://bevy.org/news/bevy-0-20/)
- [Rust game engines in 2026: Bevy, Fyrox, macroquad](https://www.pistack.xyz/posts/2026-09-11-rust-game-engines-bevy-fyrox-macroquad/)
- [Fyrox 1.0 release coverage](https://ai-news-site-1ih.pages.dev/en/news/fyrox-1-0-lands-after-seven-years-in-rust-en)
- [wgpu documentation: experimental ray tracing and mesh shading](https://docs.rs/wgpu/29.0.3)
- [O3DE announcement: Apache 2.0 and the Atom renderer](https://www.cgchannel.com/?p=128338)
- [Unreal Engine EULA FAQ](https://gateway.unrealengine.com/en-US/faq)
- [Unreal Engine EULA for Publishing](https://cdn2.unrealengine.com/Unreal+Engine%2Ffaq%2FUnrealEngineEULA_for_Publishing_v15-b9955ec2954f0e09fade11b2d9acecfc65cb6ab1.pdf)
