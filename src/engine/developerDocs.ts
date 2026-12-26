export type DocCalloutKind = 'note' | 'tip' | 'determinism';

export interface DocTable {
  headers: string[];
  rows: string[][];
}

export interface DocSection {
  id: string;
  heading: string;
  paragraphs: string[];
  bullets?: string[];
  callout?: {
    kind: DocCalloutKind;
    title: string;
    body: string;
  };
  code?: {
    filename: string;
    language: string;
    snippet: string;
  };
  table?: DocTable;
}

export interface DocChapter {
  slug: string;
  track: 'Getting Started' | 'Core & Graphics' | 'Simulation, Audio & AI' | 'Scripting, Tooling & Migration';
  title: string;
  subtitle: string;
  readingTime: string;
  cratesCovered: string[];
  sections: DocSection[];
}

export const DEVELOPER_DOCS: DocChapter[] = [
  // ==========================================================================
  // 1. INTRODUCTION & PHILOSOPHY
  // ==========================================================================
  {
    slug: 'introduction',
    track: 'Getting Started',
    title: 'Introduction & Philosophy',
    subtitle:
      'What Monorok is, how its 29-crate architecture is organized, and the design principles that keep it fast, safe, and approachable.',
    readingTime: '5 min read',
    cratesCovered: ['monorok', 'monorok-core', 'monorok-math', 'monorok-rhi'],
    sections: [
      {
        id: 'what-is-monorok',
        heading: 'What is Monorok?',
        paragraphs: [
          'Monorok is a deterministic, desktop-first game engine written in Safe Rust directly above Vulkan 1.3, DirectX 12 Ultimate, and Apple Metal 3. Every subsystem—rendering, 6-DOF rigid-body physics, spatial acoustics, 3D navigation, UI, asset cooking, rollback networking, Luau scripting, and the visual 3D editor—lives in one cohesive 29-crate workspace with zero external Rust crate dependencies (std-only).',
          'Whether you are prototyping a crisp 2D arcade game in 12 lines of code or shipping a large 3D ray-traced immersive simulation, Monorok compiles cleanly into a standalone executable under 2.0 MiB (1,803.5 KiB for the full reference slice via --profile release-dist with LTO and panic = "abort", while [profile.release] retains panic = "unwind" for library embedders).',
        ],
        callout: {
          kind: 'note',
          title: 'Core Design Insight: Layers with Escape Hatches',
          body: 'Ergonomics and low-level control never fight each other in Monorok. High-level helpers on EngineContext wrap public, well-documented lower-level crates (monorok-ecs, monorok-physics, monorok-render, monorok-rhi) so you can drop down exactly one layer whenever a custom mechanic demands it.',
        },
      },
      {
        id: 'safety-boundary',
        heading: 'Memory Safety & Zero-Dependency Architecture',
        paragraphs: [
          'All 25 gameplay, math, simulation, rendering, codec, scripting, and editor crates place #![forbid(unsafe_code)] on line 1. Native OS windowing, WASAPI audio, and GPU command submission are isolated inside 4 thin Hardware Abstraction Layer (HAL) crates (monorok-platform, monorok-rhi-vk, monorok-rhi-dx12, monorok-rhi-metal), where every unsafe block carries an explicit // SAFETY: invariant proof enforced by Clippy.',
          'Across the entire stack, you interact with engine state through lightweight 64-bit generational handles (Entity and Handle<T>). Stale handles return None cleanly rather than causing borrow-checker lifetime tangles or use-after-free bugs.',
        ],
        table: {
          headers: ['Layer (DIP DAG)', 'Crates', 'Responsibility & Safety Policy'],
          rows: [
            [
              'L0. Foundation',
              'monorok-math, monorok-core, monorok-rhi',
              'Vec/Quat/Mat4, SIMD4/SIMD8, Fix32, WorldPos64, JobPool, FrameArena, PhysicalSubstance & Safe RHI traits (#![forbid(unsafe_code)])',
            ],
            [
              'L1. Core',
              'monorok-sim, monorok-ecs, monorok-input, monorok-2d',
              '31 deterministic domain simulators, SparseSet ECS, ActionMap/InputBuffer & Canvas2D/Tilemaps (#![forbid(unsafe_code)])',
            ],
            [
              'L2. Audited HAL',
              'monorok-platform, monorok-rhi-vk, monorok-rhi-dx12, monorok-rhi-metal',
              'Dynamic Win32, WASAPI, Vulkan 1.3, DirectX 12 Ultimate & Metal 3 FFI (#![deny(unsafe_op_in_unsafe_fn)])',
            ],
            [
              'L3. Data / Pipeline',
              'monorok-codecs, monorok-assets, monorok-shader, monorok-replay',
              'PNG/JPEG/GLB/WAV/Ogg codecs, .mrk/.mrkpak IO, Slang compiler/.mrkpso cache & .mrkflight replay (#![forbid(unsafe_code)])',
            ],
            [
              'L4. Subsystems',
              'monorok-scene, monorok-physics, monorok-ai, monorok-audio, monorok-anim, monorok-ui, monorok-net, monorok-render',
              'Scenes/.mrks, 6-DOF physics, NavMesh/ORCA, HRTF audio, IK, Flexbox UI, rollback netcode & tiered renderer (#![forbid(unsafe_code)])',
            ],
            [
              'L5. Studio / Facade',
              'monorok-studio, monorok-script, monorok',
              'Visual 3D Studio editor, Luau/C#/WIT scripting & lifetime-free Game/Plugin public facade (#![forbid(unsafe_code)])',
            ],
            [
              'L6. Apps',
              'monorok-cli, monorok-examples, game-bastion',
              'Unified CLI scaffolder/cooker/benchmarks, 15 2D/3D examples & reference vertical slice (#![forbid(unsafe_code)])',
            ],
          ],
        },
      },
      {
        id: 'conventions',
        heading: 'Coordinate System & Units',
        paragraphs: [
          'Monorok standardizes on glTF 2.0 conventions across every crate so imported models, physics colliders, spatial audio emitters, and camera rigs agree without axis-flipping glue:',
        ],
        bullets: [
          'Handedness & Axes: Right-handed world and view space with +X Right, +Y Up, and -Z Forward.',
          'Physical Units: Distances in metres (m), masses in kilograms (kg), forces in Newtons (N), directional sunlight in lux (lm/m²), and temperatures in Kelvin (K).',
          'Clip-Space Depth: Reverse-Z ([1.0 near -> 0.0 infinite far]) via Mat4::perspective_infinite_reverse_z_rh for uniform floating-point depth precision across planetary draw distances.',
        ],
      },
    ],
  },

  // ==========================================================================
  // 2. QUICKSTART & INSTALLATION
  // ==========================================================================
  {
    slug: 'quickstart',
    track: 'Getting Started',
    title: 'Installation & Quickstart',
    subtitle:
      'Add Monorok from GitHub, configure Cargo feature flags, and launch your first windowed or headless game in under two minutes.',
    readingTime: '6 min read',
    cratesCovered: ['monorok', 'monorok-cli'],
    sections: [
      {
        id: 'prerequisites',
        heading: 'Prerequisites & Adding Monorok',
        paragraphs: [
          'Monorok requires only a standard stable Rust toolchain (Rust 1.85+). On Windows, Vulkan 1.3 (vulkan-1.dll), DirectX 12 Ultimate (d3d12.dll + dxgi.dll), Win32, and WASAPI are bound dynamically at runtime—no CMake, C++ SDKs, or external linker libraries are required.',
          'Pin your game’s Cargo.toml to a release tag so builds stay reproducible. Built-in .slang shaders are discovered automatically from the Cargo Git checkout via monorok::engine_shaders_dir().',
        ],
        code: {
          filename: 'Cargo.toml',
          language: 'toml',
          snippet: `[package]
name = "starlight-bastion"
version = "0.1.0"
edition = "2021"

[dependencies]
# Engine release v21.0 corresponds to crate version 0.21.0
monorok = { git = "https://github.com/SamKeightley/monorok.git", tag = "v0.21.0" }

# Optional: include the embeddable 3D Studio editor
# monorok = { git = "https://github.com/SamKeightley/monorok.git", tag = "v0.21.0", features = ["studio"] }`,
        },
      },
      {
        id: 'scaffolding-with-cli',
        heading: 'Scaffolding with monorok-cli',
        paragraphs: [
          'If you have cloned the Monorok workspace locally, monorok-cli can generate a ready-to-run game project complete with default scenes, Luau scripts, and action bindings:',
        ],
        code: {
          filename: 'Terminal',
          language: 'bash',
          snippet: `# Create a new project scaffold
cargo run --release -p monorok-cli -- new my-first-game

# Or run any of the 15 built-in 2D and 3D examples
cargo run --release -p monorok-examples --example shapes_and_splines_2d
cargo run --release -p monorok-examples --example collision_physics_3d`,
        },
      },
      {
        id: 'feature-flags',
        heading: 'Pay Only for What You Use: Cargo Features (GEN-006)',
        paragraphs: [
          'Every major subsystem is gated behind a Cargo feature on the monorok crate. All desktop subsystems are enabled by default; for dedicated headless multiplayer servers or ultra-minimal 2D utilities, disable defaults and opt into only the layers you need:',
        ],
        table: {
          headers: ['Feature Flag', 'Default', 'What It Enables'],
          rows: [
            ['physics', 'Yes', '6-DOF PhysicsWorld, BVH queries, CharacterVirtual, vehicles, ragdolls & structural collapse'],
            ['ai', 'Yes', '3D NavMesh + SSFA funnel, ORCA crowds, Behavior Trees, UtilityBrain & SalienceCortex'],
            ['audio', 'Yes', 'SpatialAudioGraph, Pinna HRTF, portal diffraction, aeroacoustics & LithicWaveNetwork'],
            ['render + shaders', 'Yes', 'Lite / Modern / HighEnd pipelines, FrameGraph, Slang compiler & .mrkpso cache'],
            ['backend-vulkan / backend-dx12 / backend-metal', 'Yes', 'Native GPU HAL backends (select at runtime via WindowBackendPreference or MONOROK_BACKEND=dx12|vulkan)'],
            ['scripting', 'Yes', 'Register-bytecode LuauVm, C# NativeApiTable, timers & TCP Debug Adapter Protocol'],
            ['replay + net', 'Yes', '.mrkflight flight recorder, CounterfactualMinimizer & GGPO/subgraph rollback netcode'],
            ['studio', 'No (opt-in)', 'Embeddable monorok-studio 3D scene editor, hierarchy dock & inspector'],
          ],
        },
        callout: {
          kind: 'tip',
          title: 'Choosing Vulkan 1.3 vs DirectX 12 Ultimate at Runtime',
          body: 'Call Engine::default().run_windowed_with_backend::<MyGame>(true, None, WindowBackendPreference::Dx12Ultimate) in code, or set the environment variable MONOROK_BACKEND=dx12 (or vulkan) when launching any binary.',
        },
      },
      {
        id: 'standalone-showcases-and-examples',
        heading: 'Standalone Showcase Scenes & 65 Primitive Examples',
        paragraphs: [
          'In addition to the 15 built-in 2D/3D examples inside examples/, the unified SamKeightley/monorok-examples repository demonstrates full hardware ray-traced scenes and standalone First-Principles Primitive labs on Monorok v0.21.0:',
        ],
        table: {
          headers: ['Repository Path', 'Targets', 'Focus'],
          rows: [
            ['SamKeightley/monorok-examples (showcases/monolith)', '1 binary', 'Volcanic basalt monoliths at twilight, ReSTIR DI/GI, wet-slate ReBLUR & GPU embers'],
            ['SamKeightley/monorok-examples (showcases/cathedral)', '1 binary', 'Vaulted stone cathedral nave, stained-glass sunbeams, multi-bounce GI & wet speculars'],
            ['SamKeightley/monorok-examples (showcases/canyon)', '1 binary', 'Procedural ridge-valley gorge, auto-LOD hex basalt columns, wind foliage & 4-cascade VSM'],
            ['SamKeightley/monorok-examples (showcases/foundry)', '1 binary', 'ChronoSurfaceHistory temper-oxide steel billets, 1,340 K EntropySHARC crucible & GPU sparks'],
            ['SamKeightley/monorok-examples (primitives)', '65 examples', 'Walkable 3D Kishōtenketsu labs & --headless demos for Primitives #01 through #65 (prim_01..prim_65)'],
          ],
        },
      },
    ],
  },

  // ==========================================================================
  // 3. APPLICATION LIFECYCLE, GAME TRAIT & APPBUILDER
  // ==========================================================================
  {
    slug: 'lifecycle-and-apps',
    track: 'Getting Started',
    title: 'Lifecycle, Game Trait & Plugins',
    subtitle:
      'Understand the canonical fixed-step frame schedule and choose between the concise Game trait and modular AppBuilder plugins.',
    readingTime: '7 min read',
    cratesCovered: ['monorok', 'monorok-ecs'],
    sections: [
      {
        id: 'canonical-schedule',
        heading: 'The Canonical Frame Schedule (API-006)',
        paragraphs: [
          'To keep physics, networking, and replays deterministic at every monitor refresh rate (60 Hz, 144 Hz, 240 Hz, or uncapped), Monorok strictly separates fixed-timestep simulation from variable-rate presentation:',
        ],
        bullets: [
          '1. Input Poll: Raw OS keyboard, mouse, and gamepad events are quantized into deterministic [-1000, 1000] action values.',
          '2. FixedUpdate (0..N steps at 60 Hz default): Gameplay physics, AI, character controllers, and deterministic RNG advance in exact fixed_dt increments.',
          '3. Update & LateUpdate (once per rendered frame): Camera rigs, UI trees, Canvas2D drawing, and visual feedback update smoothly.',
          '4. RenderExtract (blended by FixedClock::alpha()): PreviousTransform and Transform are interpolated without mutating authoritative simulation state.',
          '5. Render: Multi-threaded command recording and zero-copy swapchain presentation.',
        ],
      },
      {
        id: 'game-trait-style',
        heading: 'Style A: Implementing the Game Trait',
        paragraphs: [
          'For self-contained games and prototypes, implement monorok::Game. EngineContext provides lifetime-free methods for spawning meshes, rigid bodies, lights, audio cues, 2D vector drawing, and camera control—and every game can also run headlessly in CI via Engine::run_headless::<MyGame>(ticks):',
        ],
        code: {
          filename: 'src/main.rs',
          language: 'rust',
          snippet: `use monorok::prelude::*;

struct ArenaGame {
    player: Entity,
    camera: CameraRig3D,
}

impl Game for ArenaGame {
    fn setup(ctx: &mut EngineContext) -> Self {
        let concrete_mat = ctx.assets.register_material(
            RuntimeMaterialDesc::from_physical_substance(&PhysicalSubstance::REINFORCED_CONCRETE),
        );
        let _ = ctx.spawn_pbr_rigid_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, -0.5, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(12.0, 0.5, 12.0),
                inv_mass: 0.0, // static floor
                restitution: 0.4,
                friction: 0.65,
            },
            ColliderShape::Box {
                half_extents: Vec3::new(12.0, 0.5, 12.0),
            },
            Vec3::new(24.0, 1.0, 24.0),
            0,
            Color::rgba8(140, 144, 150, 255),
            0.05,
            0.75,
        );
        let player = ctx.spawn_mesh_with_material(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::ONE,
            1,
            concrete_mat,
        );
        ctx.environment.fov_y_degrees = 60.0;
        let mut camera = CameraRig3D::orbit(Vec3::ZERO, 7.5, 0.0, -0.35);
        camera.mode = CameraRigMode3D::ThirdPerson;
        ctx.apply_camera_rig(&camera);
        Self { player, camera }
    }

    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        let wish = ctx.wasd_or_arrows_2d();
        ctx.translate(self.player, Vec3::new(wish.x, 0.0, wish.y) * (6.0 * dt));
    }

    fn update(&mut self, ctx: &mut EngineContext, _dt: f32) {
        self.camera.focus = ctx.position(self.player);
        ctx.apply_camera_rig(&self.camera);
    }
}

fn main() {
    Engine::default()
        .with_title("Arena Slice")
        .run_windowed::<ArenaGame>(true, None)
        .unwrap();
}`,
        },
      },
      {
        id: 'appbuilder-plugins',
        heading: 'Style B: Modular AppBuilder, Plugins & States',
        paragraphs: [
          'For large multi-team codebases or projects migrating from Bevy, AppBuilder lets you compose independent Plugin modules, typed singleton World resources, double-buffered Events<E>, and finite StateMachine<S> transitions (OnEnter, OnExit, add_system_in_state) without complex trait-solver compile times:',
        ],
        code: {
          filename: 'src/plugins.rs',
          language: 'rust',
          snippet: `use monorok::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FlowState { MainMenu, Playing, Paused }

struct CombatPlugin;
impl Plugin for CombatPlugin {
    fn build(&self, app: &mut AppBuilder) {
        app.init_state(FlowState::Playing)
           .add_system_in_state(FlowState::Playing, |world, dt| {
               for (_entity, tr, vel) in query_join_2_mut(&mut world.transforms, &world.velocities) {
                   tr.position += vel.linear * dt;
               }
           });
    }
}`,
        },
      },
    ],
  },

  // ==========================================================================
  // 4. ECS, HIERARCHIES, WORLDPOS64 & DETERMINISM
  // ==========================================================================
  {
    slug: 'ecs-and-determinism',
    track: 'Core & Graphics',
    title: 'ECS, Hierarchies & Determinism',
    subtitle:
      'Query contiguous SparseSet columns in microseconds, propagate 3D scene hierarchies, scale beyond 1,000 km with WorldPos64, and preserve bit-exact state digests.',
    readingTime: '8 min read',
    cratesCovered: ['monorok-ecs', 'monorok-scene', 'monorok-core', 'monorok-math'],
    sections: [
      {
        id: 'sparseset-and-queries',
        heading: 'Bitmask SparseSets & Custom Components',
        paragraphs: [
          'monorok_ecs::World stores core components (Transform, PreviousTransform, Velocity, Renderable, PhysicsBody) alongside arbitrary user Rust types in O(1) swap-remove SparseSet<T> columns accelerated by 64-entity presence bitsets.',
          'Joining two or three columns scans 64 entities per bitwise AND instruction, skipping non-matching entities in a single CPU cycle while keeping iteration order strictly deterministic.',
        ],
        code: {
          filename: 'crates/monorok-ecs',
          language: 'rust',
          snippet: `#[derive(Clone, Copy, Debug)]
struct Health { current: f32, max: f32 }

let boss = world.spawn();
world.transforms.insert(boss, Transform::from_xyz(0.0, 2.0, -12.0));
world.insert_custom(boss, Health { current: 250.0, max: 250.0 });

// Iterate changed components since a given tick (ENT-007)
for (entity, tr) in world.transforms.iter_changed_since(last_synced_tick) {
    // Only entities modified after last_synced_tick are visited
}`,
        },
      },
      {
        id: 'hierarchies-and-worldpos64',
        heading: 'Transform Hierarchies & Planetary WorldPos64',
        paragraphs: [
          'Attach LocalTransform and Parent(parent_entity) to compose turrets onto vehicles, weapons onto character hands, or moons around planets. HierarchyPropagateSystem resolves world transforms topologically with zero steady-state heap allocations.',
          'For open-world RPGs and space sims spanning thousands of kilometres, attach WorldPos64 (1,024 m integer sector + f32 intra-sector offset). RenderExtractPacket::extract_camera_relative subtracts the camera sector in 64-bit space before uploading fast f32 matrices to the GPU—preserving sub-0.1 mm precision at 1,000 km from the origin.',
        ],
      },
      {
        id: 'determinism-rules',
        heading: 'The Four Rules of Monorok Determinism (DET-001..004)',
        paragraphs: [
          'Every World::state_hash() and PhysicsWorld::state_hash() computes a canonical 64-bit FNV-1a digest. Following four simple habits guarantees your game automatically supports instant PIE rewind, .mrkflight bug capsules, MultiverseEngine branching, and rollback multiplayer:',
        ],
        bullets: [
          'Rule 1 (Ordered Containers): Use BTreeMap and BTreeSet instead of randomized HashMap/HashSet inside FixedUpdate state.',
          'Rule 2 (DeterministicRng): Draw gameplay randomness from monorok_core::DeterministicRng rather than OS thread_rng.',
          'Rule 3 (Fixed-Step Authority): Mutate gameplay transforms, velocities, and health inside fixed_update(dt), leaving update(dt) for cameras and UI.',
          'Rule 4 (Canonical Parallel Reduction): Use JobPool::parallel_map_deterministic so multi-core work merges in deterministic index order.',
        ],
        callout: {
          kind: 'determinism',
          title: 'Verify Determinism in One CLI Command',
          body: 'Run cargo run --release -p monorok-cli -- verify-replay 300 in CI to execute 300 ticks twice from scratch and assert bit-identical 64-bit FNV-1a hashes on every single tick.',
        },
      },
    ],
  },

  // ==========================================================================
  // 5. INPUT CONTEXTS, BUFFERING & CAMERAS
  // ==========================================================================
  {
    slug: 'input-and-cameras',
    track: 'Core & Graphics',
    title: 'Input Contexts & 2D/3D Cameras',
    subtitle:
      'Handle keyboard, raw mouse, and XInput gamepads with context masking, jump buffering, coyote timers, and ready-made 2D/3D camera rigs.',
    readingTime: '5 min read',
    cratesCovered: ['monorok-input', 'monorok-math'],
    sections: [
      {
        id: 'input-contexts-and-buffering',
        heading: 'Action Contexts, Jump Buffering & Coyote Time',
        paragraphs: [
          'EngineContext exposes immediate Raylib-style helpers (is_key_down, key_just_pressed, mouse_just_pressed, mouse_delta, wasd_or_arrows_2d) alongside rebindable ActionMap bindings grouped into ActionContextId layers (Gameplay, UiMenu, Dialogue, Editor). Muting Gameplay while an inventory menu is open requires one call without unbinding player keys.',
          'Responsive platformers and action combat games also get InputBuffer (remembering a jump or parry pressed a few frames early) and CoyoteTimer (allowing jumps briefly after stepping off a ledge) out of the box:',
        ],
        code: {
          filename: 'crates/monorok-input',
          language: 'rust',
          snippet: `let mut jump_buffer = InputBuffer::new(0.12); // 120 ms pre-land window
let mut coyote      = CoyoteTimer::new(0.10); // 100 ms ledge grace window

if ctx.key_just_pressed(KeyCode::Space) {
    jump_buffer.record_press();
}
coyote.update(is_grounded, dt);
jump_buffer.update(dt);

if jump_buffer.consume_if_ready(coyote.can_jump()) {
    coyote.consume();
    player_vel.y = 8.5;
}`,
        },
      },
      {
        id: 'camera-rigs',
        heading: 'Camera2D & 5-Mode CameraRig3D',
        paragraphs: [
          'monorok-math ships both a smooth-following 2D camera with screen-to-world ray/point unprojection and a unified 5-mode 3D camera rig (Orbit, FreeFly, FirstPerson, ThirdPerson, and RtsPanZoom):',
        ],
        code: {
          filename: 'CameraRig3D Modes',
          language: 'rust',
          snippet: `// Switch seamlessly between 3D camera paradigms:
let mut cam = CameraRig3D::free_fly(Vec3::new(0.0, 1.75, 4.0), 0.0, 0.0);
cam.mode = CameraRigMode3D::FirstPerson;
cam.rotate_mouse(ctx.mouse_delta());
let vertical = ctx.axis_1d(KeyCode::KeyQ, KeyCode::KeyE);
cam.step(ctx.wasd_or_arrows_2d(), vertical, dt);
ctx.apply_camera_rig(&cam); // writes ctx.environment.camera_eye & camera_target

// Cast a 3D picking ray directly through the cursor:
let ray: ViewportRay = ctx.screen_ray(ctx.mouse_pos());`,
        },
      },
    ],
  },

  // ==========================================================================
  // 6. 2D GRAPHICS, TILEMAPS, UI & MSDF TEXT
  // ==========================================================================
  {
    slug: 'graphics-2d-and-ui',
    track: 'Core & Graphics',
    title: '2D Graphics, Tilemaps, UI & MSDF Text',
    subtitle:
      'Build crisp 2D games, isometric strategy maps, and accessible Flexbox HUDs accelerated by GPU SDF batching and multi-script MSDF fonts.',
    readingTime: '7 min read',
    cratesCovered: ['monorok-2d', 'monorok-ui', 'monorok-codecs'],
    sections: [
      {
        id: 'canvas2d-and-tilemaps',
        heading: 'Canvas2D, Sprites & Destructible Isometric Tilemaps',
        paragraphs: [
          'ctx.canvas_2d lets you draw anti-aliased SDF rectangles, rounded cards, circles, capsules, thick segments, Catmull-Rom splines, textured sprites, and tilemaps with zero per-frame allocations. When a scene has zero 3D mesh instances, the GPU renderer automatically bypasses 3D ray-tracing/GI passes and executes the Pure-2D GPU fast-path.',
          'TilemapLayer supports both orthogonal grids and 2:1 IsometricDiamond projection with exact screen-to-tile mouse picking, animated flipbook tiles, and runtime cell destruction:',
        ],
        code: {
          filename: 'Isometric Tilemap & Canvas2D',
          language: 'rust',
          snippet: `let mut map = TilemapLayer::new_isometric(64, 64, Vec2::new(64.0, 32.0));
if let Some((tx, ty)) = map.pick_tile_at_world(world_cursor_2d) {
    if ctx.mouse_just_pressed(0) {
        map.destroy_tile(tx, ty); // Instant destructible tactical terrain
    }
}
ctx.canvas_2d.with_camera(&cam_2d, |c| {
    c.tilemap_layer(&map);
    c.rounded_rect(Rect::new(-40.0, -12.0, 80.0, 24.0), 6.0, Color::from_hex(0x151821));
});`,
        },
      },
      {
        id: 'ui-msdf-accessibility',
        heading: 'Retained Flexbox UiTree, UTF-8 MSDF & Accessibility',
        paragraphs: [
          'For complex menus, inventories, and editor tools, monorok-ui provides a retained Flexbox layout engine with generation-cached layout solving, Unicode BiDi (UAX #9) text runs, and DynamicMsdfFontAtlas (sharp at any zoom scale across Latin, Cyrillic, and technical symbols).',
          'Accessibility is built in from day one (A11Y-001..002): UI nodes carry AccessKit-compatible semantic roles and focus order, AudioBus::Voice/Sfx integrates with CaptionQueue closed captions, and post-processing includes deuteranopia, protanopia, and tritanopia color-vision LUTs.',
        ],
      },
    ],
  },

  // ==========================================================================
  // 7. 3D RENDERING, MATERIALS, PHYSICALSUBSTANCE & SLANG
  // ==========================================================================
  {
    slug: 'rendering-3d',
    track: 'Core & Graphics',
    title: '3D Rendering, Materials & Slang Shaders',
    subtitle:
      'Configure SceneEnvironment, multi-lobe Disney BSDF materials, PhysicalSubstance + ChronoSurfaceHistory, GPU VFX, and custom Slang shaders.',
    readingTime: '9 min read',
    cratesCovered: ['monorok-render', 'monorok-scene', 'monorok-sim', 'monorok-shader', 'monorok-rhi-vk', 'monorok-rhi-dx12'],
    sections: [
      {
        id: 'meshes-and-materials',
        heading: 'Parametric Meshes, GLB Imports & Auto-LOD Chains',
        paragraphs: [
          'Register procedural primitives (unit_cube, uv_sphere, capsule, cylinder, cone, torus, plane_subdivided) or load multi-node .glb scenes complete with PBR textures, skeletons, and animations. RuntimeMeshAsset::generate_lod builds deterministic vertex-clustered LOD chains switched automatically by SIMD4 perspective frustum & distance culling.',
          'Materials use RuntimeMaterialDesc—supporting metallic-roughness, clearcoat, Charlie sheen, subsurface wax, refractive dielectric glass with Wilkie Cauchy spectral dispersion, Belcour-Barla thin-film iridescence, and 4-layer triplanar terrain splatting:',
        ],
        code: {
          filename: 'Materials & PhysicalSubstance Biography',
          language: 'rust',
          snippet: `// Derive optical PBR directly from SI constants + persistent thermal/wear history:
let mut barrel_history = ChronoSurfaceHistory::new();
barrel_history.record_thermal_exposure(585.0, 3.0, 0.0); // Gunmetal temper-blue oxide!

let blued_steel = RuntimeMaterialDesc::from_aged_substance(
    &PhysicalSubstance::STRUCTURAL_STEEL,
    &barrel_history,
);
let glass_lens = RuntimeMaterialDesc::dielectric_glass([0.94, 0.98, 0.96], 1.52, 0.03, 0.18);`,
        },
      },
      {
        id: 'environment-weather-artstyle',
        heading: 'Atmosphere, Live GPU Weather, VSM, Fog, VFX & Art Styles',
        paragraphs: [
          'SceneEnvironment controls physical sunlight (lux), EV100 auto-exposure, AgX Neutral / AgX Punchy / ACES tonemapping, thin-lens bokeh DoF, motion blur, 4-cascade 16K Virtual Shadow Maps, 80×45×48 temporal froxel volumetric fog, DBuffer OBB decals, and 65,536-particle GPU compute VFX emitters (RuntimeVfxEmitterDesc) that bounce off scene depth and receive SHARC GI lighting.',
          'Switch atmospheric weather (Clear, GoldenHour, OvercastFog, HeavyRain, Thunderstorm, SnowBlizzard) or stylized RT resolve modes (ArtStyleMode::Physical, PainterlyKuwahara, PhysicalCelInk, RetroBlueNoiseDither) on any frame with zero shader recompilation.',
        ],
      },
      {
        id: 'custom-slang-shaders',
        heading: 'Authoring Custom Slang Shaders & Compute Passes',
        paragraphs: [
          'Monorok uses Slang as its unified shader language, compiling a single modular source to Vulkan SPIR-V 1.5, DirectX 12 DXIL (SM 6.6+), and Apple Metal MSL, cached on disk in PCI/driver-keyed .mrkpso files. You can build node-based MaterialGraph shaders or dispatch custom GPU compute kernels via CustomGpuComputePassDesc:',
        ],
        code: {
          filename: 'Custom Slang Compute Compilation',
          language: 'rust',
          snippet: `let mut compiler = SlangCompiler::discover();
let spirv = compiler.compile_file(
    Path::new("shaders/my_custom_field.slang"),
    Some(&monorok::engine_shaders_dir()),
    "csUpdateCustomField",
    ShaderStage::Compute,
    ShaderTarget::Spirv1_5,
)?;`,
        },
      },
    ],
  },

  // ==========================================================================
  // 8. 6-DOF PHYSICS, CHARACTERS, VEHICLES, DESTRUCTION & CONTINUUM
  // ==========================================================================
  {
    slug: 'physics-and-destruction',
    track: 'Simulation, Audio & AI',
    title: '6-DOF Physics, Characters & Destruction',
    subtitle:
      'Simulate rigid bodies, CharacterVirtual controllers, vehicles, active ragdolls, Voronoï fracture, structural collapse, and Kirchhoff power grids.',
    readingTime: '9 min read',
    cratesCovered: ['monorok-physics', 'monorok-sim', 'monorok-anim', 'monorok-core'],
    sections: [
      {
        id: 'rigid-bodies-and-queries',
        heading: 'PhysicsWorld, Colliders, Layers & Spatial Queries',
        paragraphs: [
          'monorok-physics implements a clean-room Safe Rust 6-DOF rigid-body solver inspired by Jolt Physics: separated NonMoving and Moving fat-AABB BVHs, parallel JobPool narrowphase (4-point Sutherland-Hodgman OBB/GJK+EPA manifolds, active-edge TriMesh, HeightField, Compound), angular conservative advancement CCD, and lock-free parallel island solving with zero steady-state heap allocations.',
          'Filter raycasts, sphere/box/capsule sweeps, and overlap queries using 32-bit CollisionLayers bitmasks, and mark non-solid triggers with the Sensor component to read deterministic Started / Persisting / Ended CollisionEvents.',
        ],
      },
      {
        id: 'characters-vehicles-ragdolls',
        heading: 'CharacterVirtual, Vehicles, Active Ragdolls & Motor Cortex',
        paragraphs: [
          'High-level gameplay mechanics are first-class citizens rather than weekend math projects:',
        ],
        bullets: [
          'CharacterVirtual: Stair-stepping, slope-clamped floor sticking, dynamic rigid-body pushing, and moving/rotating platform v + omega x r inheritance.',
          'VehicleConstraint: Ackermann wheeled cars/trucks and differential TrackedTank suspension with anti-roll bars.',
          'Active Ragdolls & IK: Blend keyframe or MotionMatchingDatabase poses into PD-driven Ragdoll::drive_toward_world_targets, grounded on uneven slopes via FootIkRig and LedgeMantleIkRig.',
          'PredictiveMotorCortex: Parallel MPC balance controller adapting stride length, stance width, arm windmilling, and injured-leg limping directly from surface friction (e.g. FRESH_SNOW vs concrete).',
        ],
      },
      {
        id: 'destruction-and-continuum',
        heading: 'Voronoï Fracture, EntropySHARC, Collapse & Kirchhoff Grids',
        paragraphs: [
          'Destruction and immersive-sim systemic interactions emerge from physical laws rather than scripted triggers:',
        ],
        code: {
          filename: 'Systemic Destruction & Collapse',
          language: 'rust',
          snippet: `// 1. Mass-conserving 3D Voronoï convex shatter when impact exceeds K_Ic toughness:
let shards = fracture_box_voronoi(half_extents, local_hit_pt, 12, 0xCAFE_BABE);

// 2. Progressive architectural Euler buckling when EntropySHARC fire softens a pillar:
let collapse = building_graph.solve_and_trigger_collapse(9.81, ctx.physics_mut());

// 3. Diegetic electrical bus brownout + EntropySHARC Joule heating + breaker trip:
power_grid.step_grid(dt, Some(&mut entropy_sharc), vfx_pool_slot, tick as u32);`,
        },
      },
    ],
  },

  // ==========================================================================
  // 9. SPATIAL AUDIO, PORTAL DIFFRACTION & WAVE PHYSICS
  // ==========================================================================
  {
    slug: 'audio-and-acoustics',
    track: 'Simulation, Audio & AI',
    title: 'Spatial Audio, Acoustics & Seismology',
    subtitle:
      'Replace external audio middleware with lock-free Pinna HRTF, doorway portal diffraction, procedural synthesis, and solid-borne seismic waves.',
    readingTime: '6 min read',
    cratesCovered: ['monorok-audio', 'monorok-sim', 'monorok-core'],
    sections: [
      {
        id: 'spatial-audio-and-portals',
        heading: 'Pinna HRTF, Acoustic Portals & Streaming Tracks',
        paragraphs: [
          'monorok-audio renders 48 kHz spatial audio on a zero-allocation WASAPI callback fed by a lock-free SPSC ring buffer (with automatic OS endpoint hot-swap recovery if headphones are unplugged). StreamingAudioTrack decodes long music and ambience streams inside a fixed 32 KiB ring.',
          'Every 3D voice passes through Woodworth spherical-head ITD/ILD binaural panning, 3D Pinna elevation notches, 4-voice SIMD Butterworth wall occlusion, Top-K AcousticPortalGraph doorway diffraction, and a 6-ray dynamic listener room probe feeding Hadamard FDN reverb and sidechain ducking.',
        ],
      },
      {
        id: 'procedural-and-seismic',
        heading: 'Modal Impacts, Aeroacoustics, Mach Cones & Solid Seismology',
        paragraphs: [
          'Sound in Monorok is coupled directly to geometry and matter:',
        ],
        bullets: [
          'Kirchhoff Modal Synthesis (synthesize_substance_impact_pcm): Synthesizes metallic rings, glass clinks, oak thuds, and snow crunches directly from PhysicalSubstance Young’s modulus and loss tangent.',
          'AeroAcousticSynth: Procedural Roshko-Strouhal blade/projectile vortex whistles and cracked-doorway Rossiter/Helmholtz wind howling.',
          'LithicWaveNetwork: P-wave vibration routing through solid steel/concrete decks (10–15x faster than air) with snow/rubber impedance isolation and 3-sensor TDOA footstep triangulation.',
          'CausalWaveBus: Finite-speed air/water/solid wavefront delays, 3D Doppler shift, and supersonic ballistic Mach cones (sin(mu) = 1 / M).',
        ],
      },
    ],
  },

  // ==========================================================================
  // 10. AI, PERCEPTION & ROLLBACK MULTIPLAYER
  // ==========================================================================
  {
    slug: 'ai-perception-and-netcode',
    track: 'Simulation, Audio & AI',
    title: 'AI, Perception & Rollback Netcode',
    subtitle:
      'Route 64+ agents in 62 µs, give NPCs honest epistemic beliefs and retinal/olfactory senses, and scale rollback multiplayer to open worlds.',
    readingTime: '8 min read',
    cratesCovered: ['monorok-ai', 'monorok-net', 'monorok-sim', 'monorok-ecs', 'monorok-core'],
    sections: [
      {
        id: 'navmesh-orca-utility',
        heading: 'Zero-Alloc 3D NavMesh, ORCA Crowds & Utility AI',
        paragraphs: [
          'Build walkable 3D NavMeshes directly from HeightField or TriMesh colliders, carve dynamic AABB obstacles at runtime, connect rooftops via OffMeshLinks, and query string-pulled Simple Stupid Funnel paths in zero steady-state heap allocations via NavMesh::find_path_into(&mut scratch, &mut path).',
          'Pair global paths with the 1,024-bucket linked-cell ORCA CrowdSimulator (61.7 µs for 64 agents), RTS FlowField2D + FogOfWarGrid, composable BtNode Behavior Trees, and Infinite-Axis UtilityBrain considerations.',
        ],
      },
      {
        id: 'honest-npc-perception',
        heading: 'Honest NPC Perception: Retinal, Acoustic, Epistemic & Olfactory',
        paragraphs: [
          'Monorok NPCs never need to cheat by reading hidden player coordinates:',
        ],
        bullets: [
          'PerceptualSalienceCortex: Evaluates Weber-Fechner camouflage contrast, peripheral magnocellular motion sensitivity, and > 50,000 nit Cook-Torrance GGX sniper-scope sun glints at 300 m.',
          'AcousticAiSensor: Propagates footsteps and impacts through open/closed AcousticPortalGraph doorways.',
          'ChemosensoryPlumeField: Q16.16 wind-advected olfactory scent trails (hounds only detect players from downwind and climb nabla C) plus crouch/stand smoke & heavy-toxin buoyancy.',
          'EpistemicBeliefWorld: Maintains < 4 KiB per-guard subjective world memory so guards notice missing items or opened doors via KL-divergence surprise.',
        ],
      },
      {
        id: 'rollback-and-lockstep',
        heading: 'GGPO Rollback, Causal Subgraph Rollback & Q16.16 Lockstep',
        paragraphs: [
          'monorok-net provides an FNV-64 binary MRKN UDP transport with 32-bit sliding acks, spatial interest deltas, and compact-snapshot RollbackSession. For large 200..1,000-body physics worlds, CausalIslandRollbackSession re-simulates only the < 5% causal contact cone around a mispredicted player while converging bit-identically with full-world simulation.',
          'For cellular fire, gas, and fluid hazards across mixed GPU vendors, IsomorphicComputeField and ChemosensoryPlumeField use pure 32-bit Q16.16 integer math (q16_mul_exact32) so RTX, Radeon, Apple Silicon, and headless servers agree bit-for-bit.',
        ],
      },
    ],
  },

  // ==========================================================================
  // 11. POLYGLOT SCRIPTING, MULTIVERSE & ACID TICKS
  // ==========================================================================
  {
    slug: 'scripting-and-causal-tools',
    track: 'Scripting, Tooling & Migration',
    title: 'Polyglot Scripting & Self-Healing Ticks',
    subtitle:
      'Write hot-reloadable typed Luau, C#, or WASM WIT mods, branch timelines with MultiverseEngine, and isolate faults with ACID micro-transactions.',
    readingTime: '7 min read',
    cratesCovered: ['monorok-script', 'monorok-replay', 'monorok'],
    sections: [
      {
        id: 'luau-csharp-wit',
        heading: 'Schema-Driven Luau, C# & WebAssembly WIT',
        paragraphs: [
          'Monorok defines its cross-language scripting surface once in api/engine.schema.toml. Running monorok-cli verify-schemas . generates strict .d.luau autocomplete declarations, #![forbid(unsafe_code)] extern "C" C# bindings (api/monorok_bindings.cs), WebAssembly WIT interfaces (api/monorok.wit), and Markdown docs.',
          'The embedded register-bytecode LuauVm executes tick dispatches in 0.18 µs with zero filesystem/network access by default, instruction-count budgets that prevent infinite-loop hangs, VS Code step-debugging via DapTcpServer, and sub-millisecond live reload paired with TemporalHotReloadSession.',
        ],
      },
      {
        id: 'acid-transactional-ticks',
        heading: 'Self-Healing ACID Tick Micro-Transactions (RES-003)',
        paragraphs: [
          'When running user-authored mods or complex articulated physics, TransactionalTickSandbox wraps each simulation tick in a lightweight (WorldSnapshot, PhysicsSnapshot) transaction partitioned by FaultDomainId. If a domain returns an error, writes NaN/Inf, or triggers a runaway velocity blowup, Monorok rolls back T -> T-1, quarantines only the offending domain, seals a < 128 KiB .mrkflight forensic capsule, and re-commits tick T on the exact same frame:',
        ],
        code: {
          filename: 'ACID Self-Healing Simulation Loop',
          language: 'rust',
          snippet: `let mut sandbox = TransactionalTickSandbox::new(2_500.0);
let commit = sandbox.execute_acid_tick(
    &mut world,
    &mut physics,
    1.0 / 60.0,
    &mut [
        (FaultDomainId(1), &mut core_gameplay_domain),
        (FaultDomainId(42), &mut third_party_turret_mod),
    ],
);
// Even if Domain 42 divides by zero, core_gameplay_domain commits cleanly with 0 dropped frames!`,
        },
      },
    ],
  },

  // ==========================================================================
  // 12. ASSETS, STUDIO EDITOR, F12 LIVE INSPECTOR & CLI
  // ==========================================================================
  {
    slug: 'assets-studio-cli',
    track: 'Scripting, Tooling & Migration',
    title: 'Assets, Studio Editor, F12 HUD & CLI',
    subtitle:
      'Author Git-friendly .mrks scenes, stream zero-parse .mrk/.mrkpak archives, edit live inside any game with F12, and master monorok-cli.',
    readingTime: '7 min read',
    cratesCovered: ['monorok-assets', 'monorok-studio', 'monorok-cli', 'monorok-scene'],
    sections: [
      {
        id: 'scenes-prefabs-streaming',
        heading: '.mrks Text Scenes, Zero-Parse .mrk Packs & Speculative Streaming',
        paragraphs: [
          'During development, scenes and hierarchical Prefabs save as deterministic sorted-key .mrks text files for clean Git diffs and team merges. For shipping builds, monorok-cli cook compiles glTF 2.0, PNG/JPEG/HDR (BC1/BC6H/BC7), WAV/Ogg, Slang blobs, and binary scenes into 64-byte cache-aligned .mrk containers and LZ4 .mrkpak archives usable directly via OS memory mapping.',
          'In open worlds and dense corridors, AsyncWorldStreamingPipeline pairs with SpeculativeSectorStreamer—rolling out 6 parallel player-steering branches to prefetch 90° T-junction world sectors and VSM shadow pages 1.6 s before the player turns a corner. Saved games use LandmarkSaveJournal (.mrksave, < 8 KiB) so map patches never invalidate player saves.',
        ],
      },
      {
        id: 'f12-live-inspector',
        heading: 'In-Window F12 Live Inspector & Standalone Studio',
        paragraphs: [
          'Launch the standalone 3D editor with cargo run --release -p monorok-cli -- studio scene.mrks, or press F12 inside any running Monorok game window to toggle LiveInspectorOverlay:',
        ],
        table: {
          headers: ['Shortcut', 'Live F12 Inspector Action'],
          rows: [
            ['F12', 'Toggle LiveInspectorOverlay HUD, GPU pass flamebar & culling telemetry'],
            ['Click / Shift+Click', '1-pixel GPU Visibility64 / G-Buffer entity picking & multi-selection'],
            ['W / E / R', '3D Translate, Rotate & Scale gizmo ray-dragging'],
            ['Ctrl+D / [ and ]', 'Duplicate selected entities live; scrub light intensity or uniform scale'],
            ['Ctrl+Z / Ctrl+Y', '64-step deterministic Undo / Redo ring'],
            ['F11 / F9', 'Pause Play-in-Editor (PIE) / Rewind to pre-play WorldSnapshot in < 1 ms'],
            ['Ctrl+S', 'Export modified scene directly back to deterministic .mrks text format'],
          ],
        },
      },
      {
        id: 'cli-reference',
        heading: 'Complete monorok-cli Command Reference',
        paragraphs: [
          'monorok-cli unifies project scaffolding, cooking, verification, proving, and benchmarking in one binary:',
        ],
        code: {
          filename: 'monorok-cli Cheatsheet',
          language: 'bash',
          snippet: `monorok-cli new <project-name>                # Scaffold a new Monorok game crate
monorok-cli cook <src-dir> <out-dir>          # Incremental FNV-64 asset & BCn/GLB cooker
monorok-cli package <cooked-dir> <out.mrkpak> # Bundle cooked .mrk assets into an LZ4 .mrkpak archive
monorok-cli editor [--headless]               # Launch the immediate-mode Creator Studio editor
monorok-cli studio [scene.mrks]               # Launch the visual 3D Studio editor & PIE
monorok-cli showcase                          # Launch the interactive HighEnd 6-Scene Showcase
monorok-cli bench [--gpu]                     # Run CPU & hardware GPU budget benchmarks
monorok-cli verify-replay <ticks>             # Verify bit-exact FNV-64 deterministic replay
monorok-cli verify-schemas .                  # Regenerate & check Luau, C#, WIT & API docs
monorok-cli inspect-flight <file.mrkflight>   # Inspect & scrub a < 512 KiB flight capsule
monorok-cli minimize-flight <in> <out>        # Parallel ddmin 1-minimal bug reducer
monorok-cli prove-scene <scene.mrks>          # Coverage-guided swarm level invariant prover
monorok-cli compile-encounter <out.mrks>      # Co-evolutionary stealth encounter synthesizer
monorok-cli migrate-bevy <bevy-src> <out>     # Scan a Bevy project & scaffold Monorok plugins`,
        },
      },
    ],
  },

  // ==========================================================================
  // 13. MIGRATING FROM BEVY, UNREAL 5, UNITY & GODOT 4
  // ==========================================================================
  {
    slug: 'migration',
    track: 'Scripting, Tooling & Migration',
    title: 'Migrating from Other Engines',
    subtitle:
      'Side-by-side concept mappings and practical translation patterns for developers coming from Bevy, Unreal Engine 5, Unity, or Godot 4.',
    readingTime: '8 min read',
    cratesCovered: ['monorok', 'monorok-ecs', 'monorok-physics', 'monorok-render', 'monorok-script'],
    sections: [
      {
        id: 'migrate-from-bevy',
        heading: 'Migrating from Bevy + Solari + Avian',
        paragraphs: [
          'Run monorok-cli migrate-bevy <bevy_src> <out_dir> to scan your existing Bevy codebase and generate a tailored plugin stub. Core concepts map cleanly with zero external crate dependencies:',
        ],
        table: {
          headers: ['Bevy + Solari + Avian', 'Monorok Equivalent'],
          rows: [
            ['App::new().add_plugins(...)', 'AppBuilder::new().add_plugin(&MyPlugin)'],
            ['Res<T> / ResMut<T> & EventWriter<E>', 'world.resource::<T>() / resource_mut::<T>() & send_event(e)'],
            ['States + OnEnter / OnExit', 'app.init_state(S::Menu) + StateMachine::add_on_enter / add_on_exit'],
            ['Query<(&Transform, &Velocity)>', 'query_join_2(&world.transforms, &world.velocities)'],
            ['Avian RigidBody + Collider + SpatialQuery', 'PhysicsWorld (spawn_pbr_rigid_body, ColliderShape, cast_ray_filtered)'],
            ['Bevy Solari RT + AgX Camera3d', 'VulkanRenderer / Dx12Renderer + SceneEnvironment'],
          ],
        },
      },
      {
        id: 'migrate-from-unreal',
        heading: 'Migrating from Unreal Engine 5',
        paragraphs: [
          'Monorok provides familiar AAA rendering primitives without C++ header build times or revenue royalties:',
        ],
        table: {
          headers: ['Unreal Engine 5', 'Monorok Equivalent'],
          rows: [
            ['UWorld / .umap + AActor', 'monorok_scene::Scene (.mrks text -> .mrk binary) + Entity / SceneNode'],
            ['Nanite Meshlets + Virtual Shadow Maps', 'MeshletLodDag (64v/124t) + Two-Phase Hi-Z + 16K VirtualShadowMapCache'],
            ['Lumen Hardware RT + Surface Cache', 'ReSTIR DI/GI + 5-Cascade SHARC Cache + ReBLUR + 13×13 À-Trous SVGF'],
            ['Substrate / Material Graph -> HLSL', 'PhysicalSubstance + RuntimeMaterialDesc + MaterialGraph -> Slang'],
            ['Render Dependency Graph (RDG)', 'FrameGraph (dead-pass culling, automatic barriers & VRAM aliasing)'],
            ['Chaos Physics + MetaSounds', 'Deterministic 6-DOF PhysicsWorld + Pinna HRTF / Portal / Modal Audio'],
          ],
        },
      },
      {
        id: 'migrate-from-unity-and-godot',
        heading: 'Migrating from Unity or Godot 4',
        paragraphs: [
          'Unity C# developers can keep writing gameplay in C# via api/monorok_bindings.cs or move directly to lifetime-free Rust, while Godot developers retain instant-loading text scenes (.mrks) and sub-millisecond dynamic scripting via typed Luau:',
        ],
        table: {
          headers: ['Unity / Godot 4 Concept', 'Monorok Equivalent'],
          rows: [
            ['MonoBehaviour / Node._physics_process(delta)', 'Game::fixed_update(ctx, dt) & Game::update(ctx, dt)'],
            ['Unity Prefab / Godot PackedScene (.tscn)', 'Prefab + PrefabPropertyOverride keyed by 128-bit StableId (.mrks)'],
            ['C# Scripts / GDScript (.gd)', 'api/monorok_bindings.cs (C#) or scripts/*.luau (Typed Luau + .d.luau)'],
            ['CharacterController / CharacterBody3D', 'CharacterVirtual::extended_update + InputBuffer + CoyoteTimer'],
            ['Cinemachine / Camera2D + TileMapLayer', 'CameraRig3D (5 modes) / Camera2D::smooth_follow + TilemapLayer'],
            ['URP & HDRP / Forward+', 'Single capability-resolved RenderTier::{Lite, Modern, HighEnd}'],
          ],
        },
      },
    ],
  },
];
