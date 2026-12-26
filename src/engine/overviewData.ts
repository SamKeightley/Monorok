import heroRenderPng from '../assets/images/showcase_monolith_twilight.png';
import heroRenderWebp from '../assets/images/showcase_monolith_twilight.webp';
import cathedralRenderPng from '../assets/images/showcase_cathedral_rtgi.png';
import cathedralRenderWebp from '../assets/images/showcase_cathedral_rtgi.webp';
import canyonRenderPng from '../assets/images/showcase_basalt_canyon.png';
import canyonRenderWebp from '../assets/images/showcase_basalt_canyon.webp';
import forgeRenderPng from '../assets/images/showcase_foundry_pbr.png';
import forgeRenderWebp from '../assets/images/showcase_foundry_pbr.webp';
import { SitePageId } from './siteNavigation';
import { MONOROK_PRIMITIVE_COUNT } from './siteStats';

export type StarterTabId = 'rust_3d' | 'rust_2d' | 'luau' | 'csharp' | 'cargo';

export const SHOWCASE_IMG_WIDTH = 320;
export const SHOWCASE_IMG_HEIGHT = 180;

export const CARGO_QUICK_INSTALL =
  'monorok = { git = "https://github.com/SamKeightley/monorok.git", tag = "v0.21.0" }';

export interface StarterSnippet {
  label: string;
  filename: string;
  lang: string;
  caption: string;
  code: string;
}

export const STARTER_SNIPPETS: Record<StarterTabId, StarterSnippet> = {
  rust_3d: {
    label: 'Safe Rust (3D)',
    filename: 'src/main.rs',
    lang: 'rust',
    caption:
      'A complete 12-line playable 3D game using lifetime-free handles, default directional sun, and fixed-step determinism.',
    code: `use monorok::prelude::*;

struct CubeGame { cube: Entity }

impl Game for CubeGame {
    fn setup(ctx: &mut EngineContext) -> Self {
        Self { cube: ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -5.0), 1) }
    }
    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        ctx.translate(self.cube, Vec3::new(ctx.axis(ActionId(1)) * 4.0 * dt, 0.0, 0.0));
    }
}

fn main() {
    Engine::default()
        .with_title("My Monorok Game")
        .run_windowed::<CubeGame>(true, None)
        .unwrap();
}`,
  },
  rust_2d: {
    label: 'Pure 2D (Canvas2D)',
    filename: 'examples/2d/shapes_and_splines_2d.rs',
    lang: 'rust',
    caption:
      'When no 3D meshes are active, Monorok takes its Pure-2D GPU fast-path—rendering crisp SDF shapes, sprites, isometric tilemaps, and MSDF text.',
    code: `fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
    let move_dir = ctx.wasd_or_arrows_2d();
    self.player_pos += move_dir * 260.0 * dt;
    self.camera.smooth_follow(self.player_pos, 10.0, dt);

    ctx.canvas_2d.with_camera(&self.camera, |c| {
        c.circle_filled(self.player_pos, 18.0, Color::from_hex(0x1888B8));
        c.catmull_rom_spline(&self.patrol_points, 3.0, Color::WHITE);
    });
    ctx.canvas_2d.text("60 Hz Deterministic 2D", Vec2::new(24.0, 24.0), 18.0, Color::WHITE);
}`,
  },
  luau: {
    label: 'Typed Luau',
    filename: 'scripts/main.luau',
    lang: 'lua',
    caption:
      'Register-bytecode Luau VM (0.18 µs tick dispatch) hot-reloads in under 1 ms on file save while preserving module state and re-projecting recent inputs.',
    code: `-- Strict IDE autocomplete generated in api/monorok.d.luau
function on_setup()
    state.hero = world.spawn(vec3(0.0, 1.2, -5.0))
end

function on_fixed_update(dt: number)
    local vx: number = input.axis(1) * 6.0 * dt
    world.translate(state.hero, vec3(vx, 0.0, 0.0))
    if input.just_pressed(2) then
        physics.apply_impulse(state.hero, vec3(0.0, 7.5, 0.0))
        audio.play_sfx(1, -3.0)
    end
end`,
  },
  csharp: {
    label: 'C# (.NET / NativeAOT)',
    filename: 'Gameplay/PlayerController.cs',
    lang: 'csharp',
    caption:
      'Blittable P/Invoke bindings generated from api/engine.schema.toml validate every 64-bit entity tag and generation counter inside Safe Rust.',
    code: `using Monorok;

public sealed class PlayerController {
    private Entity _hero;

    public void OnSetup() => _hero = MonorokWorld.Spawn(new Vec3(0f, 1.2f, -5f));

    public void OnFixedUpdate(float dt) {
        float dx = MonorokInput.Axis(1) * 6.0f * dt;
        MonorokWorld.Translate(_hero, new Vec3(dx, 0f, 0f));
    }
}`,
  },
  cargo: {
    label: 'Cargo.toml',
    filename: 'Cargo.toml',
    lang: 'toml',
    caption:
      'Add Monorok directly from GitHub. Zero external crates are downloaded, and built-in Slang shaders resolve automatically.',
    code: `[package]
name = "my-game"
version = "0.1.0"
edition = "2021"

[dependencies]
# Engine v21.0 == crate version 0.21.0 (zero external crate dependencies)
monorok = { git = "https://github.com/SamKeightley/monorok.git", tag = "v0.21.0" }`,
  },
};

export interface StudioShowcase {
  id: string;
  shortLabel: string;
  title: string;
  repo: string;
  runCmd: string;
  url: string;
  imageWebp: string;
  imagePng: string;
  pipeline: string;
  features: string;
  alt: string;
}

export const STUDIO_SHOWCASES: StudioShowcase[] = [
  {
    id: 'monolith',
    shortLabel: 'Volcanic Monoliths',
    title: 'Volcanic Basalt Monoliths at Twilight',
    repo: 'showcases/monolith',
    runCmd: 'cargo run --release -p monorok-showcase-monolith',
    url: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/monolith',
    imageWebp: heroRenderWebp,
    imagePng: heroRenderPng,
    pipeline: 'HighEnd · ReSTIR DI/GI · Wet-Slate ReBLUR · SVGF',
    features: '360° Walk/Fly · 512² PBR Normal Maps · Volumetric Twilight · 3D Spatial Audio',
    alt: 'Monorok HighEnd real-time architectural scene showing volcanic basalt monoliths, volumetric twilight rays, and ray-traced water reflections',
  },
  {
    id: 'cathedral',
    shortLabel: 'Cathedral RTGI',
    title: 'Cathedral Hardware RTGI & Wet Speculars',
    repo: 'showcases/cathedral',
    runCmd: 'cargo run --release -p monorok-showcase-cathedral',
    url: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/cathedral',
    imageWebp: cathedralRenderWebp,
    imagePng: cathedralRenderPng,
    pipeline: 'HighEnd · Multi-Bounce SHARC · Stained-Glass Caustics',
    features: '360° Nave Walk · Ashlar & Slate PBR · Stained Glass GI · Cathedral Reverb',
    alt: 'Real-time Monorok cathedral nave illuminated by bounced indirect sunlight and glossy wet slate reflections',
  },
  {
    id: 'canyon',
    shortLabel: 'Basalt Canyon',
    title: 'Meshlet Basalt Canyon & 4-Cascade VSM',
    repo: 'showcases/canyon',
    runCmd: 'cargo run --release -p monorok-showcase-canyon',
    url: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/canyon',
    imageWebp: canyonRenderWebp,
    imagePng: canyonRenderPng,
    pipeline: 'Modern · GPU Vis64 Meshlets · 4-Cascade 16K VSM',
    features: 'Terrain-Following Hike · Timber Bridge & Rock PBR · Wind Foliage · 3D Rapids',
    alt: 'Real-time Monorok volcanic basalt column canyon with stone arch, meltwater stream, and VSM shadows',
  },
  {
    id: 'foundry',
    shortLabel: 'Brutalist Foundry',
    title: 'Brutalist Foundry PBR & EntropySHARC',
    repo: 'showcases/foundry',
    runCmd: 'cargo run --release -p monorok-showcase-foundry',
    url: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/foundry',
    imageWebp: forgeRenderWebp,
    imagePng: forgeRenderPng,
    pipeline: 'HighEnd · ChronoSurfaceHistory · 1,340 K EntropySHARC',
    features: 'Diamond-Plate Steel PBR · Temper Iridescence · Blackbody Crucible · Forge Audio',
    alt: 'Real-time Monorok industrial foundry showing temper-blued steel billets, glowing crucible, and GPU sparks',
  },
];

export interface RenderTierSpec {
  id: string;
  badge: string;
  title: string;
  target: string;
  imageWebp: string;
  imagePng: string;
  metrics: string;
  points: string[];
}

export const RENDER_TIERS: RenderTierSpec[] = [
  {
    id: 'lite',
    badge: 'RenderTier::Lite',
    title: 'Pure 2D & Forward Baseline',
    target: 'Integrated GPUs & ultra-lightweight 2D/isometric titles',
    imageWebp: forgeRenderWebp,
    imagePng: forgeRenderPng,
    metrics: '< 0.25 ms GPU · Pure-2D Fast-Path',
    points: [
      'GPU SDF Canvas2D shapes, Catmull-Rom splines, 9-slice sprites, and 2:1 isometric destructible tilemaps.',
      'Dynamic multi-script UTF-8 MSDF vector text (Latin, Cyrillic, symbols) with 16×16 screen-tile binning.',
      'Clustered forward metallic-roughness PBR with spherical-harmonic probes when 3D meshes are present.',
    ],
  },
  {
    id: 'modern',
    badge: 'RenderTier::Modern',
    title: 'GPU-Driven Vis64 & Two-Phase Hi-Z',
    target: 'Broad DirectX 12 & Vulkan 1.3 desktop GPUs (no RT hardware required)',
    imageWebp: canyonRenderWebp,
    imagePng: canyonRenderPng,
    metrics: '0.869 ms GPU (32 clustered lights @ 960×540, RTX 5070 Ti)',
    points: [
      '64-triangle meshlet cluster culling + Two-Phase Reverse-Z Hi-Z disocclusion rescue with zero camera-turn popping.',
      'vkCmdDispatchIndirect / ExecuteIndirect compaction into a 16×16 tile-binned 256-lane SIMT Visibility64 rasterizer.',
      '4-cascade 16K Virtual Shadow Maps, 80×45×48 temporal froxel fog, DBuffer OBB decals, 65K GPU VFX, and FSR 1.0.',
    ],
  },
  {
    id: 'highend',
    badge: 'RenderTier::HighEnd',
    title: 'Hardware Ray-Traced HighEnd Pipeline',
    target: 'Vulkan 1.3 RayQuery & DirectX 12 Ultimate (DXR 1.1) GPUs',
    imageWebp: cathedralRenderWebp,
    imagePng: cathedralRenderPng,
    metrics: '6.692 ms GPU · 0 per-frame CPU or GPU allocations',
    points: [
      'Multi-lobe Disney BSDF, ReSTIR DI + Spatiotemporal ReSTIR GI, and a 65,536-cell 5-cascade SHARC radiance cache.',
      'ReBLUR virtual-point specular reflections, 4,096-ray caustic photon splatting, Cauchy dispersion, and Airy thin-film iridescence.',
      'Albedo-demodulated Temporal-First 13×13 À-Trous Wavelet SVGF denoiser + 4 real-time ArtStyleMode resolves.',
    ],
  },
];

export const TELEMETRY_METRICS = [
  {
    label: 'Release Binary (BUD-001)',
    value: '1,803.5 KiB',
    sub: 'release-dist · 244.5 KiB headroom',
  },
  {
    label: 'External Dependencies',
    value: '0 Crates',
    sub: '100% Rust std-only workspace',
  },
  {
    label: 'Memory Safety (GEN-002)',
    value: '25 / 29 Crates',
    sub: '#![forbid(unsafe_code)] + 4 HALs',
  },
  {
    label: 'Empty Frame CPU (BUD-005)',
    value: '3.92 µs',
    sub: '0 steady-state heap allocations',
  },
  {
    label: '64-Agent AI + Nav (AI-001)',
    value: '61.7 µs',
    sub: 'Linked-cell ORCA + SSFA A*',
  },
  {
    label: 'First-Principles Advances',
    value: `${MONOROK_PRIMITIVE_COUNT} Primitives`,
    sub: 'Causal time, SI matter & wave RT',
  },
];

export type PillarIconId = 'shield' | 'cpu' | 'boxes' | 'volume' | 'sparkles' | 'zap';

export interface CorePillarSpec {
  icon: PillarIconId;
  tag: string;
  title: string;
  body: string;
  linkPage: SitePageId;
  linkSub?: string;
  linkLabel: string;
}

export const CORE_PILLARS: CorePillarSpec[] = [
  {
    icon: 'shield',
    tag: 'GEN-002 · Zero External Crates',
    title: 'Strict Memory Safety & Zero Supply-Chain Bloat',
    body: '25 engine, simulation, physics, audio, AI, codec, scripting, UI, and studio crates enforce #![forbid(unsafe_code)] using only the Rust standard library. Audited unsafe FFI is isolated to 4 thin OS/GPU HAL crates.',
    linkPage: 'labs',
    linkSub: 'workspace',
    linkLabel: 'Audit all 29 crates',
  },
  {
    icon: 'cpu',
    tag: 'DET-001..014 · Bit-Exact Simulation',
    title: 'Deterministic by Construction',
    body: 'Canonical BTreeMap/arena ordering, quantized input frames, Q16.16 GPU/CPU lockstep fields, and 64-bit FNV-1a per-tick digests power instant PIE restore, < 512 KiB .mrkflight replays, and subgraph rollback netcode.',
    linkPage: 'docs',
    linkSub: 'ecs-and-determinism',
    linkLabel: 'Read Determinism Guide',
  },
  {
    icon: 'boxes',
    tag: 'PHY-001..042 · Safe 6-DOF Physics',
    title: 'Zero-Alloc Parallel Physics & Destruction',
    body: 'Dual static/dynamic fat-AABB BVHs, lock-free parallel island solving, GJK+EPA convex manifolds, CharacterVirtual, wheeled/tracked vehicles, active ragdolls + Foot IK, XPBD cloth/ropes, Voronoï fracture, and progressive collapse.',
    linkPage: 'docs',
    linkSub: 'physics-and-destruction',
    linkLabel: 'Explore Physics Docs',
  },
  {
    icon: 'volume',
    tag: 'AUD-001..023 · Zero Middleware Audio',
    title: 'Physical Acoustics, HRTF & Solid Seismology',
    body: 'Lock-free WASAPI engine with 3D Pinna HRTF, Top-K AcousticPortalGraph doorway diffraction, 6-ray Sabine RT60 probing, Kirchhoff modal impact synthesis, Strouhal blade aeroacoustics, and P-wave seismic propagation.',
    linkPage: 'docs',
    linkSub: 'audio-and-acoustics',
    linkLabel: 'Explore Audio Docs',
  },
  {
    icon: 'sparkles',
    tag: 'v14.0–v21.0 · First-Principles Advances',
    title: `${MONOROK_PRIMITIVE_COUNT} Industry-First Engine Primitives`,
    body: 'From causal MultiverseEngine time-branching and PhysicalSubstance SI tensors to EntropySHARC thermal-shock fracture, Kirchhoff power-grid brownouts, 6-DOF external ballistics, and self-healing ACID ticks.',
    linkPage: 'primitives',
    linkLabel: `Browse all ${MONOROK_PRIMITIVE_COUNT} Primitives`,
  },
  {
    icon: 'zap',
    tag: 'TOOL-003..009 · Creator Studio & F12',
    title: 'Sub-Millisecond Iteration & Escape Hatches',
    body: 'Launch monorok-cli editor or press F12 inside any running window for 1-pixel GPU picking, 3D modal gizmos, 64-step Undo/Redo, Bezier node graphs, and live .luau/.slang hot reload—or drop directly into any public crate.',
    linkPage: 'docs',
    linkSub: 'assets-studio-cli',
    linkLabel: 'Inspect Tooling & CLI',
  },
];
