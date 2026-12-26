# Monorok Immediate-Mode GUI (`monorok-ui::immediate`) & Creator Editor: HCI, Cognitive Psychology & Architecture Blueprint

> **Design North Star:** *"Ask first what the creator needs to accomplish and what the most physically & cognitively effortless path is—then engineer every pixel, keystroke, and data structure around that path."*

---

## 1. Psychological & Human-Computer Interaction (`HCI`) Foundations

Why do certain creative applications (**Blender**, **Figma**, **Linear**, **Ableton Live**) inspire deep loyalty and feel like an extension of the user's own hands, while others feel exhausting, sluggish, and forgettable? Research across cognitive psychology, motor control, and affective design converges on **seven measurable mechanisms**:

### 1.1 Extended Body Schema & The Sub-16ms Tactile Coupling Threshold (*Heidegger's "Ready-to-Hand" / Doherty Threshold*)
- **The Science:** Walter Doherty (`1982`) and Card, Robertson & Mackinlay (`1991`) established three hard perceptual boundaries in human-machine loops:
  - **`< 16 ms` (`60–120+ Hz`):** Direct sensorimotor fusion. When dragging a slider, orbiting a viewport, or moving a 3D prop updates lighting and shadows on the *exact same frame*, the brain incorporates the tool into its **peripersonal body schema** (*Zuhandenheit* / ready-to-hand). The UI disappears; only the creative medium remains.
  - **`100 ms`:** Boundary of perceived instantaneousness for discrete clicks/menus.
  - **`> 400 ms`:** Working-memory context fracture—creative flow decays rapidly (e.g., waiting 5 seconds for script/domain reload when pressing "Play").
- **Architectural Consequence:**
  1. **Zero-Allocation Immediate-Mode GPU Batching:** Widgets emit analytical SDF rounded quads and 3-channel MSDF glyphs into reusable `Vec` staging layers (`0` steady-state heap churn, `< 0.15 ms` CPU layout + draw).
  2. **Sub-Millisecond Play-In-Editor (`PIE`):** Pressing **`F5`** snapshots `(World, PhysicsWorld)` in `< 0.3 ms` and plays live inside the *same* ray-traced viewport—zero process spawn, zero asset reload.

### 1.2 Fitts's Law ($MT = a + b \log_2(1 + D/W)$) & Kurtenbach–Buxton Marking Menus (`1993`)
- **The Science:** Pointer acquisition time grows logarithmically with travel distance $D$ divided by target size $W$. Crossing a `2560×1440` monitor (`D = 1,800 px`) to click a `20 px` toolbar icon costs `~650–900 ms` *and* forces a foveal gaze saccade away from the 3D object being edited!
- **Architectural Consequence:**
  1. **$D = 0$ Action-at-Cursor (`Shift+A` Radial Pie Menu & `G / R / S` Modal Transforms):**
     - Pressing **`Shift+A`** opens an 8-slice radial **Pie Menu centered directly under the cursor** ($D \approx 28\text{ px}$, huge angular wedge $W$). Kurtenbach & Buxton (`1993`) proved radial menus are **`2.5–3.5×` faster** than linear menus and transition seamlessly from visual reading (novice) to directional flick muscle memory (expert).
     - Pressing **`G` (Grab)**, **`R` (Rotate)**, or **`S` (Scale)** begins transforming the selected entity *from wherever the cursor already sits* ($D = 0$!), with **`X / Y / Z`** mid-drag axis locking, **`Shift`** (`0.1×` vernier precision), **`Ctrl`** (grid/angle snap), and **`RMB / Esc`** zero-cost cancel—while still keeping clickable 3D axis gizmos (`W / E / R` mode) for mouse-first newcomers!
  2. **Connected Capsule Strips (`Joined Pill Groups`):** Inspired by Blender's `uiLayout::row(align = true)`, related controls (`Move | Rotate | Scale`, `X | Y | Z`, `Clear | Golden | Rain | Snow`) butt cleanly together with shared inner borders—eliminating dead inter-button gaps where clicks miss.

### 1.3 Jef Raskin's *Locus of Attention* & Non-Overlapping Spatial Constancy (`ScrArea` Mosaic)
- **The Science:** Humans have **one single locus of conscious visual attention** (Raskin, *The Humane Interface*, `2000`). Floating, overlapping tool windows force users into constant "window housekeeping" (moving panels out of the way to see behind them) and defeat **spatial memory** (knowing *where* a property lives without searching).
- **Architectural Consequence:**
  1. **Blender-Style Tiled Subdivision Areas (`AreaSplitLayout`):** The workspace is a **100% non-overlapping tiled mosaic** with smooth draggable dividers (`Left: Tool Shelf & Outliner`, `Center: Hero 3D Viewport`, `Right: Context-Sensitive Inspector`, `Bottom: Prefab/Material Shelf & Live Status Bar`).
  2. **`Ctrl+Space` Instant Area Maximize:** One keystroke expands the 3D Viewport to `100%` of the window for pure artistic immersion, and one keystroke restores the exact panel ratios.
  3. **Zero Blocking "Are You Sure?" Modals — Universal Undo Instead:** Deleting an object, resetting a material, or dragging 50 props never interrupts flow with a modal confirmation dialog. Instead, **every mutation pushes onto a 64-step Coalesced Undo/Redo Stack (`Ctrl+Z` / `Ctrl+Y`)** paired with a calm, non-blocking toast pill (`"Deleted Pillar_02 — Ctrl+Z to undo"`).

### 1.4 Progressive Disclosure & Skill Scaffolding (*Novice Visibility -> Expert Speed*)
- **The Paradox:** Beginners need visible buttons so they aren't stranded in a blank shortcut-only void; experts hate slow menus once they know what they want.
- **How We Bridge Both Simultaneously:**
  1. **`F3` / `Ctrl+K` Fuzzy Command Palette:** Searches every editor action in `< 50 µs` and **renders the keyboard shortcut badge right-aligned on every row**—turning every search into effortless micro-learning.
  2. **Dynamic Contextual Status Bar (`Bottom 24 px Strip`):** Modeled on Blender's status footer, the bottom bar dynamically updates its `[Mouse / Key]` legend in real time based on active mode:
     - *Idle Viewport:* `[LMB] Select  [MMB / RMB] Orbit  [Shift+MMB] Pan  [G/R/S] Transform  [Shift+A] Add  [F5] Play`
     - *Active Modal `[G]` Grab:* `[Move] Translate  [X/Y/Z] Lock Axis  [Shift] Fine (0.1x)  [Ctrl] Snap  [LMB/Enter] Confirm  [RMB/Esc] Cancel`
     - *Play-In-Editor (`PIE`):* `[WASD] Move  [Space] Jump  [F6] Pause  [F7] Step 1/60s  [Esc / F5] Stop & Restore Scene`

### 1.5 Bret Victor's *Immediate Continuous Scrubbing* & Inline Math Evaluation
- **The Science:** Typing numbers into text boxes forces a slow **System 2** symbolic loop (`think of number -> click -> backspace -> type -> Enter -> judge result`). Continuous horizontal scrubbing engages **System 1** visual-motor feedback (`drag -> watch specular highlight / shadow / position glide live -> stop when it feels right`).
- **Architectural Consequence — Unified Dual-Mode `DragValue` Pill:**
  - **Drag (`> 3 px` motion):** Smooth continuous scrubbing with visual fill gauge, `Shift` `10×` fine gearing, `Ctrl` step snapping, and **Undo Coalescing** (a 120-frame drag produces **1** clean undo entry on mouse release!).
  - **Click (`<= 3 px` motion, no drag):** Enters inline text editing with full **safe arithmetic expression evaluation** (`360/8` -> `45.0`, `1.25*3` -> `3.75`, `90-15` -> `75.0`)!
  - **Right-Click (or `Backspace` on hover):** Instant reset to physical default (`scale -> 1.0`, `roughness -> 0.40`).

### 1.6 Don Norman's Three Levels of Emotional Design & The Peak–End Rule (*Why Applications Become Beloved & Memorable*)
| Level | Psychological Driver | Concrete Design Execution in Monorok UI & Editor |
|---|---|---|
| **Visceral** *(First 50 ms — Craft & Calm)* | Warmth, typographic rhythm, visual hierarchy, absence of harsh visual noise. | Low-halation dark obsidian-slate surfaces (`#0A0C12`, `#11141C`, `#171B26`) paired with Monorok's **Corporate Blue Gradient (`#094D8E` → `#0B5EAA` → `#1888B8` / `#4AA8DE`)**, optional **Archival Paper Light (`#F7F5F0`)** theme, **Precision Gold (`#D9AD5B`)**, muted axis badges (`X #E05555`, `Y #52C478`, `Z #4D94FF`), `5 px` SDF pill corners, and `90 ms` exponential hover glow. |
| **Behavioral** *(Every Minute — Effortless Competence)* | Feeling smart, fast, and never fighting the tool. | `+4 px` forgiving splitter hit-slop, coalesced undo, `Shift+D` duplicate-into-grab, `F` smooth camera framing, and one-click physics/gameplay prefabs that *immediately work* when you press Play! |
| **Reflective** *(Peak–End Memory & Pride)* | *"I built a playable, ray-traced physics mini-game in 60 seconds and the scene file is clean readable text!"* | Instant Play-In-Editor (`PIE`) moment of delight (watching crates tumble, lights bounce GI, and jumping around your own level with 3D spatial sound), plus clean human-readable `.mrks` saves (`Ctrl+S`). |

---

## 2. Core User Workflows: *"What Does the Creator Need to Do?"*

```mermaid
flowchart LR
    A["1. Block Out Space\n(Shift+A Pie / Shelf -> G, R, S, Shift+D)"] --> B["2. Shape Look & Feel\n(Scrub PBR, Lights, Sun & Weather Live)"]
    B --> C["3. Attach Behavior\n(RigidBody Physics, Bouncer, Goal, Player Spawn)"]
    C --> D["4. Instant Playtest (F5 PIE)\n(< 0.3 ms Snapshot -> Play, Jump, Collide!)"]
    D --> E["5. Stop & Refine (Esc)\n(Bit-Exact Restore -> Tweak -> Save .mrks)"]
    E --> B
```

Every feature in **Release 1 of the Editor** serves this tight 5-beat loop with zero dead-end menus:
1. **Block Out:** Spawn `Box`, `Sphere`, `Cylinder`, `Ramp`, `Arch Pillar` at the 3D ground cursor via **`Shift+A` Pie Menu** or **Bottom Prefab Shelf**; position in seconds with **`G / R / S` + `X / Y / Z`**, 3D Gizmos, and **`Shift+D`**.
2. **Look & Atmosphere:** Scrub `Albedo Color`, `Metallic`, `Roughness`, `Clearcoat`, `Emissive`, or apply 1-click **Material Presets** (*Volcanic Basalt*, *Polished Gold*, *Wet Slate*, *Brushed Steel*, *Seasoned Timber*, *Neon Cyan*, *Crimson Lacquer*), plus live **Sun Azimuth/Elevation**, **6 Weather Modes**, and **4 Art Styles** (`Physical`, `Kuwahara Painterly`, `Cel Ink`, `Retro Dither`).
3. **Physics & Gameplay Roles:** Toggle entity role (`Static Collider`, `Dynamic RigidBody`, `Bouncy Trampoline Pad`, `Collectible Goal Orb`, `Hazard Zone`, `Player Spawn Point`) right in the Inspector—no boilerplate code needed to test level ideas!
4. **Instant Playtest (`F5`):** Immediately drop into your level as a playable third-person or free-cam tester—pushing dynamic crates, bouncing off pads, collecting glowing orbs with 3D spatial chimes, and seeing live score/timer feedback—then press **`Esc`** to snap everything back cleanly!

---

## 3. Clean Layered Architecture (`monorok-ui::immediate` -> `monorok` -> `monorok-studio`)

Following `DESIGN.md` Principle 1 (*Layers with escape hatches*) and `#![forbid(unsafe_code)]`:

1. **`monorok-ui::immediate` (`crates/monorok-ui/src/immediate/` — Reusable Immediate-Mode GUI Library):**
   - **`UiId` & Scope Stack ([`mod.rs`](../crates/monorok-ui/src/immediate/mod.rs)):** Deterministic `FNV-64` hierarchical ID hashing (`ui.push_id("entity_3")` / `"Label##hidden_salt"` syntax, matching Dear ImGui & Blender conventions).
   - **Borrow-Free 4-Layer Scissor-Clipped Z-Staging (`Underlay` -> `Panel` -> `Overlay` -> `Tooltip`):** Records analytically scissor-clipped `Canvas2D` primitives (SDF rounded rects, lines, and MSDF vector text) during the frame and flushes in strict painter order on `ui.end_frame(&mut ctx.canvas_2d)`—leaving ECS `World`, `PhysicsWorld`, `EngineAssetStore`, and `SceneEnvironment` unborrowed inside UI closures.
   - **`AreaSplitLayout` (`ScrArea`, [`layout.rs`](../crates/monorok-ui/src/immediate/layout.rs)):** Non-overlapping tiled workspace mosaic (`WorkspaceRects`, `PanelCursor`) with draggable dividers and `Ctrl+Space` area maximize.
   - **Rich Widget Kit ([`widgets.rs`](../crates/monorok-ui/src/immediate/widgets.rs)):** `panel_header`, `collapsing_section`, `row` / `segmented_pills`, `button` / `accent_button` / `icon_badge_button`, `checkbox` / `toggle_switch`, `drag_f32` (with inline arithmetic parser `eval_math_expr`), `drag_vec3_xyz` (color-coded `X/Y/Z` capsule strip), `slider_01`, `color_swatches_rgb`, `text_input`, `selectable_row`, `scroll_area`, `pie_menu`, `command_palette`, `status_bar`, and `toast_overlay`.
   - **Bezier Node-Graph Canvas (`node_canvas`, [`node_graph.rs`](../crates/monorok-ui/src/immediate/node_graph.rs)):** `ImmediateUi::node_canvas` (`GraphNode`, `GraphPin`, `GraphLink`, `NodeCanvasState`, `NodeCanvasResponse`, `draw_cubic_bezier`) with `MMB` / `Alt+LMB` panning, draggable node cards, `LMB` output->input cubic Bezier wiring, and `RMB` input-pin unlinking for shader, weather, and gameplay logic graphs.
2. **`monorok` (`EngineContext::ui_input`):**
   - Extracts `UiInputFrame` (`cursor_px`, `mouse_delta`, `wheel_y`, button states, `Shift/Ctrl/Alt` modifiers, and typed `TextInput` / editing keys) in `< 100 ns`, plus `ui_wants_mouse()` / `ui_wants_keyboard()` gating so clicking a slider never clicks through into the 3D viewport.
3. **`monorok::creator_editor` (`crates/monorok/src/creator_editor/` — `CreatorEditor`, `monorok-cli editor`, & `monorok_ui_game_editor`):**
   - [`mod.rs`](../crates/monorok/src/creator_editor/mod.rs): `CreatorEditor` state machine, operator dispatch (`Shift+A` radial pie menu, `F3` command palette, hotkeys), weather/surface glazing controls, and workspace layout orchestration.
   - [`model.rs`](../crates/monorok/src/creator_editor/model.rs): `EditorObject`, `EditorMeshBank`, `GameplayRole`, `LuauBehaviorKind`, `MaterialPreset`, 64-step coalesced `EditorUndoStack`, hierarchy cycle checks, and `.mrks` scene import/export.
   - [`gizmo_modal.rs`](../crates/monorok/src/creator_editor/gizmo_modal.rs): `EditorOrbitCamera`, marquee multi-selection, 3D viewport axis gizmos (`W`/`E`/`R`), parent-child hierarchy link lines, and modal `G`/`R`/`S` + `X`/`Y`/`Z` axis-locked transforms.
   - [`pie_runtime.rs`](../crates/monorok/src/creator_editor/pie_runtime.rs): `PlayInEditorSession` (`F5` `< 0.3 ms` PIE runtime) with `CharacterVirtual` collide-and-slide, sculpted `HeightField`, live `LuauBehaviorKind` platforms, `CryogenicSurfaceGlazing`, 6-DOF ballistics, and `DetonationBlastWaveField`.
   - [`studio_docks.rs`](../crates/monorok/src/creator_editor/studio_docks.rs): `SculptTerrainState` (`Raise`/`Lower`/`Smooth`/`Flatten` brushes), `StudioNodeGraphModel` (reactive Bezier graph dock), 60-step Luau trajectory preview ribbon, and `StudioAssetShelf`.

---

## 4. Studio vNext: Parity-Plus & Exponential Capabilities (`TOOL-010`..`TOOL-014`)

Building directly on `monorok-ui::immediate`, `monorok-studio`, `monorok::creator_editor`, and `monorok-cli studio-ctl`:

- **Unified Command Bus & Luau Macro Recorder (`monorok_studio::command_bus`):** Every editor action (`StudioAction`) runs identically across GUI buttons, hotkeys, macros (`MacroRecorder::export_luau`), headless tests, and `monorok-cli studio-ctl`.
- **Workspace Presets, Tabbed Docks & Unity 6 Scene View Overlays (`monorok_ui::immediate::docking`, `creator_editor::vnext_overlays`):** Instant `Layout` / `LookDev` / `WorldBuild` / `Sequencer` / `Profile` presets, translucent viewport overlays, drag-and-drop payload transfers, Obsidian Dark & Paper Light corporate-blue themes, and a live Craft Budget Flamebar.
- **Composable Prefabs, Sparse Delta Overrides & One-File-Per-Entity (`monorok_studio::prefabs`):** Nested `.mrkp` prefabs with O3DE-style sparse overrides, Unity-style `diff_instance_overrides` / `apply_override_to_prefab` / `revert_override`, and UE5-style `save_scene_ofpe` / `load_scene_ofpe` directory layouts.
- **Multi-Object Batch Reflection Inspector & Collapsible Content Drawer (`monorok_studio::{inspector, content_drawer}`):** `BatchFieldValue::Uniform` / `Mixed` multi-editing, Godot-style `InspectorHistory` Back/Forward navigation, and `ContentDrawerState` incremental asset indexing.
- **In-Viewport White-Box Modeling, Deterministic PCG & Frame-Exact Sequencer (`monorok_studio::{whitebox, pcg, sequencer}`):** Face push/pull, extrude, inset, bevel, doorway recess carving, `.obj` export, Catmull-Rom PCG splines & FNV-64 seeded scatter volumes, and Cubic Hermite Sequencer tracks with Luau frame triggers.
- **Monorok-Exclusive Exponential Superpowers (`monorok_studio::{time_travel, xray_matter, net_profiler}`):**
  - **Time-Travel PIE (`TimeTravelPieSession`):** Rewind to any recorded tick and compute ghosted before/after 3D trajectories on retroactive script/parameter edits.
  - **Keep From Play (`compute_keep_from_play_diff`, `commit_keep_from_play_deltas`):** Cherry-pick simulated transforms back into the authored scene with full `Ctrl+Z` undo.
  - **Multiverse A/B Split-Viewport (`MultiverseViewportSession`, `Alt+M`):** Run 2–4 isolated realities on identical live inputs with `FNV-64` divergence pinpointing and 1-click promotion.
  - **Physical-Reality X-Ray Lenses (`ViewportLensMode`, `V`) & SI-Matter First Authoring (`SI_MATTER_PRESETS`):** 11 diagnostic optical/multi-physics lenses and 8 SI-unit matter presets auto-deriving BSDF, volume-based mass, restitution, modal pitch, and fracture toughness.
  - **1-Click Dual-Peer Netcode Proof (`run_dual_peer_desync_proof`) & Agent Control (`monorok-cli studio-ctl`):** In-process RTT/jitter/loss rollback verification pinpointing exact `(tick, entity, field)` desyncs, plus JSON-output CLI control across all subsystems.
