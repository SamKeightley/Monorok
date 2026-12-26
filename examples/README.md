# Monorok Examples Suite (`2D` & `3D`)

**15 built-in** `#![forbid(unsafe_code)]`, zero-external-dependency Safe Rust examples inspired by [raylib/examples](https://github.com/raysan5/raylib/tree/master/examples)—**7 2D examples** paired with **7 direct 3D counterparts** plus the interactive **`monorok_ui_game_editor`** (8 3D demos total) so you can compare 2D, 3D, and immediate-mode UI workflows side by side.

## Quick Start

**Prerequisites:** Rust `1.85+` and a desktop GPU supporting Vulkan `1.3` or DirectX `12` Ultimate (override backend with `MONOROK_BACKEND=dx12|vulkan`). Optional `slangc` compiles `.slang` shaders when running outside cached PSOs.

Launch any example interactively on desktop (with `WASAPI` spatial audio on Windows):

```powershell
cargo run --release -p monorok-examples --example shapes_and_splines_2d
cargo run --release -p monorok-examples --example models_mesh_generation_3d
cargo run --release -p monorok-examples --example monorok_ui_game_editor
```

Every example also accepts `-- --frames N` for bounded headless or CI verification:

```powershell
cargo run -p monorok-examples --example collision_arena_2d -- --frames 5
```

**Verify / Expected Output:** Interactive runs open a live desktop window at `60+` FPS; headless runs (`-- --frames 5`) execute 5 deterministic frames and exit with code `0`.

## Paired 2D ↔ 3D Catalog

| Category | 2D Example (`examples/2d/`) | 3D Counterpart (`examples/3d/`) | Core APIs Showcased |
| :--- | :--- | :--- | :--- |
| **1. Core Input, Easing & Picking** | `core_input_and_picking_2d` | `core_input_and_picking_3d` | `Rect::contains`, `Ease`, `key_just_pressed`, `EngineContext::screen_ray`, `world_to_screen` |
| **2. Camera Systems** | `camera_platformer_2d` | `camera_modes_3d` | `Camera2D::smooth_follow`, `Canvas2D::with_camera`, `CameraRig3D` (`Orbit`/`FreeFly`/`FPS`/`TPS`/`RTS`) |
| **3. Shapes, Splines & MeshGen** | `shapes_and_splines_2d` | `models_mesh_generation_3d` | Pure-2D GPU SDF fast-path (`Canvas2D`) vs. `RuntimeMeshAsset` parametric 3D primitives |
| **4. Collisions & Physics** | `collision_arena_2d` | `collision_physics_3d` | `Rect::intersection`, `Circle::overlaps_rect`, `segment_intersection_2d` vs. 6-DOF `PhysicsWorld` (`spawn_pbr_rigid_body`) |
| **5. Procedural Textures & Terrain** | `textures_and_particles_2d` | `textures_and_terrain_3d` | `ProceduralImage` (`checkerboard`, `voronoi_cellular`, `radial_gradient`, `box_blurred`) + `heightmap` |
| **6. Palettes, PBR Optics & Post** | `palettes_and_postfx_2d` | `shaders_pbr_and_optics_3d` | `Color::from_hsv`, Cauchy dispersive glass, Airy thin-film iridescence, `ArtStyleMode` |
| **7. Synth & Spatial Audio** | `audio_synth_and_panning_2d` | `audio_spatial_doppler_3d` | Kirchhoff resonant modal synthesis, 3D Doppler, `AcousticPortalGraph`, GPU sonar wavefronts |
| **8. Immediate-Mode UI & Editor** | — | `monorok_ui_game_editor` | `ImmediateUi`, `AreaSplitLayout`, `CreatorEditor`, modal `G/R/S` gizmos, `F5` Play-in-Editor |

---

## Standalone Showcase Scenes & 65 Primitive Examples

For standalone external repositories targeting `Monorok v0.21.0` (engine release `v21.0`), see [`SamKeightley/monorok-examples`](https://github.com/SamKeightley/monorok-examples):

- **4 Hardware Ray-Traced Showcase Scenes:**
  - [`SamKeightley/monorok-examples` (`showcases/monolith`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/monolith) — Volcanic Basalt Monoliths at Twilight
  - [`SamKeightley/monorok-examples` (`showcases/cathedral`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/cathedral) — Cathedral Hardware RTGI & Wet Speculars
  - [`SamKeightley/monorok-examples` (`showcases/canyon`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/canyon) — Meshlet Basalt Column Canyon & 4-Cascade VSM
  - [`SamKeightley/monorok-examples` (`showcases/foundry`)](https://github.com/SamKeightley/monorok-examples/tree/main/showcases/foundry) — Brutalist Foundry PBR, `EntropySHARC` Furnace & GPU Sparks
- **65 Standalone First-Principles Primitive Examples (`prim_01` – `prim_65`):**
  - [`SamKeightley/monorok-examples` (`primitives`)](https://github.com/SamKeightley/monorok-examples/tree/main/primitives) — Walkable 3D + HUD & `--headless` demos covering primitives `#1`–`#65` (`v14.0`–`v20.0`); Wave `v21.0` primitives (`#66`–`#73`) run directly inside `monorok_ui_game_editor` and the workspace test suite.

