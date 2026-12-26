import { useState } from 'react';
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Boxes,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  FlaskConical,
  Layers,
  ShieldCheck,
  Sparkles,
  Terminal,
  Volume2,
  Zap,
} from 'lucide-react';
import heroRenderUrl from '../assets/images/showcase_monolith_twilight.png';
import cathedralRenderUrl from '../assets/images/showcase_cathedral_rtgi.png';
import canyonRenderUrl from '../assets/images/showcase_basalt_canyon.png';
import forgeRenderUrl from '../assets/images/showcase_foundry_pbr.png';
import { CodeBlock } from './CodeBlock';
import { MONOROK_PRIMITIVES } from '../engine/primitivesCatalog';
import { SitePageId } from '../engine/siteNavigation';

interface OverviewPageProps {
  onNavigate: (page: SitePageId, subSlug?: string) => void;
}

type StarterTabId = 'rust_3d' | 'rust_2d' | 'luau' | 'csharp' | 'cargo';

const CARGO_QUICK_INSTALL =
  'monorok = { git = "https://github.com/SamKeightley/monorok.git", tag = "v0.21.0" }';

const STARTER_SNIPPETS: Record<
  StarterTabId,
  { label: string; filename: string; lang: string; caption: string; code: string }
> = {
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
        c.circle_filled(self.player_pos, 18.0, Color::from_hex(0xE85D2A));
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

const STUDIO_SHOWCASES = [
  {
    id: 'monolith',
    shortLabel: 'Volcanic Monoliths',
    title: 'Volcanic Basalt Monoliths at Twilight',
    repo: 'showcases/monolith',
    runCmd: 'cargo run --release -p monorok-showcase-monolith',
    url: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/monolith',
    image: heroRenderUrl,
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
    image: cathedralRenderUrl,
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
    image: canyonRenderUrl,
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
    image: forgeRenderUrl,
    pipeline: 'HighEnd · ChronoSurfaceHistory · 1,340 K EntropySHARC',
    features: 'Diamond-Plate Steel PBR · Temper Iridescence · Blackbody Crucible · Forge Audio',
    alt: 'Real-time Monorok industrial foundry showing temper-blued steel billets, glowing crucible, and GPU sparks',
  },
];

const RENDER_TIERS = [
  {
    id: 'lite',
    badge: 'RenderTier::Lite',
    title: 'Pure 2D & Forward Baseline',
    target: 'Integrated GPUs & ultra-lightweight 2D/isometric titles',
    image: forgeRenderUrl,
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
    image: canyonRenderUrl,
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
    image: cathedralRenderUrl,
    metrics: '6.692 ms GPU · 0 per-frame CPU or GPU allocations',
    points: [
      'Multi-lobe Disney BSDF, ReSTIR DI + Spatiotemporal ReSTIR GI, and a 65,536-cell 5-cascade SHARC radiance cache.',
      'ReBLUR virtual-point specular reflections, 4,096-ray caustic photon splatting, Cauchy dispersion, and Airy thin-film iridescence.',
      'Albedo-demodulated Temporal-First 13×13 À-Trous Wavelet SVGF denoiser + 4 real-time ArtStyleMode resolves.',
    ],
  },
];

const CORE_PILLARS = [
  {
    icon: ShieldCheck,
    tag: 'GEN-002 · Zero External Crates',
    title: 'Strict Memory Safety & Zero Supply-Chain Bloat',
    body: '25 engine, simulation, physics, audio, AI, codec, scripting, UI, and studio crates enforce #![forbid(unsafe_code)] using only the Rust standard library. Audited unsafe FFI is isolated to 4 thin OS/GPU HAL crates.',
    linkPage: 'labs' as SitePageId,
    linkSub: 'workspace',
    linkLabel: 'Audit all 29 crates',
  },
  {
    icon: Cpu,
    tag: 'DET-001..014 · Bit-Exact Simulation',
    title: 'Deterministic by Construction',
    body: 'Canonical BTreeMap/arena ordering, quantized input frames, Q16.16 GPU/CPU lockstep fields, and 64-bit FNV-1a per-tick digests power instant PIE restore, < 512 KiB .mrkflight replays, and subgraph rollback netcode.',
    linkPage: 'docs' as SitePageId,
    linkSub: 'ecs-and-determinism',
    linkLabel: 'Read Determinism Guide',
  },
  {
    icon: Boxes,
    tag: 'PHY-001..042 · Safe 6-DOF Physics',
    title: 'Zero-Alloc Parallel Physics & Destruction',
    body: 'Dual static/dynamic fat-AABB BVHs, lock-free parallel island solving, GJK+EPA convex manifolds, CharacterVirtual, wheeled/tracked vehicles, active ragdolls + Foot IK, XPBD cloth/ropes, Voronoï fracture, and progressive collapse.',
    linkPage: 'docs' as SitePageId,
    linkSub: 'physics-and-destruction',
    linkLabel: 'Explore Physics Docs',
  },
  {
    icon: Volume2,
    tag: 'AUD-001..023 · Zero Middleware Audio',
    title: 'Physical Acoustics, HRTF & Solid Seismology',
    body: 'Lock-free WASAPI engine with 3D Pinna HRTF, Top-K AcousticPortalGraph doorway diffraction, 6-ray Sabine RT60 probing, Kirchhoff modal impact synthesis, Strouhal blade aeroacoustics, and P-wave seismic propagation.',
    linkPage: 'docs' as SitePageId,
    linkSub: 'audio-and-acoustics',
    linkLabel: 'Explore Audio Docs',
  },
  {
    icon: Sparkles,
    tag: 'v14.0–v21.0 · First-Principles Advances',
    title: `${MONOROK_PRIMITIVES.length} Industry-First Engine Primitives`,
    body: 'From causal MultiverseEngine time-branching and PhysicalSubstance SI tensors to EntropySHARC thermal-shock fracture, Kirchhoff power-grid brownouts, 6-DOF external ballistics, and self-healing ACID ticks.',
    linkPage: 'primitives' as SitePageId,
    linkSub: undefined,
    linkLabel: `Browse all ${MONOROK_PRIMITIVES.length} Primitives`,
  },
  {
    icon: Zap,
    tag: 'TOOL-003..009 · Creator Studio & F12',
    title: 'Sub-Millisecond Iteration & Escape Hatches',
    body: 'Launch monorok-cli editor or press F12 inside any running window for 1-pixel GPU picking, 3D modal gizmos, 64-step Undo/Redo, Bezier node graphs, and live .luau/.slang hot reload—or drop directly into any public crate.',
    linkPage: 'docs' as SitePageId,
    linkSub: 'assets-studio-cli',
    linkLabel: 'Inspect Tooling & CLI',
  },
];

export function OverviewPage({ onNavigate }: OverviewPageProps) {
  const [starterTab, setStarterTab] = useState<StarterTabId>('rust_3d');
  const [selectedTier, setSelectedTier] = useState<string>('highend');
  const [activeSceneId, setActiveSceneId] = useState<string>('monolith');
  const [copiedInstall, setCopiedInstall] = useState(false);

  const activeStarter = STARTER_SNIPPETS[starterTab];
  const activeTier = RENDER_TIERS.find((t) => t.id === selectedTier) ?? RENDER_TIERS[2];
  const activeScene =
    STUDIO_SHOWCASES.find((s) => s.id === activeSceneId) ?? STUDIO_SHOWCASES[0];

  const handleCopyInstall = async () => {
    try {
      await navigator.clipboard.writeText(CARGO_QUICK_INSTALL);
      setCopiedInstall(true);
      window.setTimeout(() => setCopiedInstall(false), 1800);
    } catch {
      setCopiedInstall(false);
    }
  };

  return (
    <div>
      {/* HERO SECTION — Editorial Confidence + Interactive Studio Viewport */}
      <section className="border-b pt-14 pb-16 lg:pt-24 lg:pb-24" style={{ borderColor: 'var(--mrk-border)' }}>
        <div className="mx-auto max-w-[1360px] px-5 lg:px-8">
          <div className="mx-auto max-w-4xl text-center">
            <div className="inline-flex flex-wrap items-center justify-center gap-2">
              <span
                className="mrk-pill border font-mono"
                style={{
                  borderColor: 'var(--mrk-border-strong)',
                  backgroundColor: 'var(--mrk-accent-soft)',
                  color: 'var(--mrk-accent)',
                }}
              >
                v0.21.0 · MIT OR Apache-2.0
              </span>
              <span
                className="mrk-pill border font-mono"
                style={{
                  borderColor: 'var(--mrk-border)',
                  backgroundColor: 'var(--mrk-surface)',
                  color: 'var(--mrk-muted)',
                }}
              >
                29 std-only Rust crates · Vulkan 1.3 · DX12 Ultimate · Metal 3
              </span>
            </div>

            <h1
              className="mt-7 font-display font-bold tracking-tight text-[var(--mrk-ink)] leading-[1.03]"
              style={{ fontSize: 'clamp(2.75rem, 5.4vw, 4.75rem)' }}
            >
              Capable Safe Rust{' '}
              <span className="mrk-editorial-italic text-[var(--mrk-accent)]">
                game engineering,
              </span>{' '}
              built to own.
            </h1>

            <p
              className="mx-auto mt-6 max-w-[62ch] text-base sm:text-lg leading-relaxed"
              style={{ color: 'var(--mrk-ink-secondary)' }}
            >
              A deterministic desktop game engine with{' '}
              <strong className="text-[var(--mrk-ink)]">zero external Rust dependencies</strong>.
              Start in 12 lines of Rust, Luau, or C# and scale cleanly to hardware ray-traced global
              illumination, 6-DOF physics, spatial acoustics, and{' '}
              <strong className="text-[var(--mrk-ink)]">
                {MONOROK_PRIMITIVES.length} first-principles primitives
              </strong>{' '}
              inside a <code className="font-mono text-[0.92em]">1.80 MiB</code> shipping binary.
            </p>

            {/* Primary CTAs */}
            <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate('docs', 'quickstart')}
                className="inline-flex items-center gap-2 rounded-lg px-5 py-3 text-sm font-semibold transition-opacity hover:opacity-90 cursor-pointer"
                style={{
                  backgroundColor: 'var(--mrk-accent)',
                  color: 'var(--mrk-accent-contrast)',
                }}
              >
                <BookOpen className="h-4 w-4" aria-hidden="true" />
                <span>Start Building</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>

              <button
                type="button"
                onClick={() => onNavigate('primitives')}
                className="inline-flex items-center gap-2 rounded-lg border px-5 py-3 text-sm font-semibold transition-colors cursor-pointer"
                style={{
                  borderColor: 'var(--mrk-border-strong)',
                  backgroundColor: 'var(--mrk-surface)',
                  color: 'var(--mrk-ink)',
                }}
              >
                <Sparkles className="h-4 w-4 text-[var(--mrk-gold)]" aria-hidden="true" />
                <span>Explore {MONOROK_PRIMITIVES.length} Primitives</span>
              </button>

              <button
                type="button"
                onClick={() => onNavigate('labs', 'renderer')}
                className="inline-flex items-center gap-2 rounded-lg border px-4 py-3 text-sm font-medium transition-colors cursor-pointer"
                style={{
                  borderColor: 'var(--mrk-border)',
                  backgroundColor: 'transparent',
                  color: 'var(--mrk-ink-secondary)',
                }}
              >
                <FlaskConical className="h-4 w-4" aria-hidden="true" />
                <span>Interactive Labs</span>
              </button>
            </div>

            {/* 1-Click Copyable Cargo Dependency Pill */}
            <div className="mt-6 flex justify-center">
              <button
                type="button"
                onClick={handleCopyInstall}
                className="group inline-flex max-w-full items-center gap-2.5 rounded-full border px-4 py-2 font-mono text-xs transition-colors cursor-pointer"
                style={{
                  borderColor: 'var(--mrk-border)',
                  backgroundColor: 'var(--mrk-bg-elevated)',
                  color: 'var(--mrk-ink-secondary)',
                }}
                title="Copy Cargo.toml dependency line"
              >
                <Terminal className="h-3.5 w-3.5 shrink-0 text-[var(--mrk-accent)]" aria-hidden="true" />
                <span className="truncate">{CARGO_QUICK_INSTALL}</span>
                <span
                  className="inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold"
                  style={{
                    backgroundColor: copiedInstall ? 'var(--mrk-teal-soft)' : 'var(--mrk-surface)',
                    color: copiedInstall ? 'var(--mrk-teal)' : 'var(--mrk-muted)',
                  }}
                >
                  {copiedInstall ? (
                    <>
                      <Check className="h-3 w-3" aria-hidden="true" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" aria-hidden="true" />
                      Copy
                    </>
                  )}
                </span>
              </button>
            </div>
          </div>

          {/* INTERACTIVE STUDIO VIEWPORT SHOWCASE */}
          <div className="mt-14 lg:mt-16">
            <div className="mrk-studio-frame overflow-hidden">
              {/* Minimal Studio Window Chrome */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] bg-[#0D1017] px-4 py-2.5">
                <div className="flex items-center gap-3">
                  <div className="flex items-center gap-1.5" aria-hidden="true">
                    <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
                    <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
                    <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
                  </div>
                  <span className="font-mono text-[11px] font-medium text-[#C4CAD7]">
                    Monorok Viewport · {activeScene.pipeline}
                  </span>
                </div>

                {/* 4-Scene Interactive Switcher */}
                <div
                  role="tablist"
                  aria-label="Live GPU showcase captures"
                  className="flex flex-wrap items-center gap-1"
                >
                  {STUDIO_SHOWCASES.map((scene) => {
                    const isActive = scene.id === activeScene.id;
                    return (
                      <button
                        key={scene.id}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        onClick={() => setActiveSceneId(scene.id)}
                        className="rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer"
                        style={{
                          backgroundColor: isActive ? 'var(--mrk-accent)' : 'rgba(255,255,255,0.04)',
                          color: isActive ? '#08090C' : '#949CAE',
                        }}
                      >
                        {scene.shortLabel}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Widescreen GPU Capture Canvas */}
              <div className="relative bg-[#07080B]">
                <img
                  src={activeScene.image}
                  alt={activeScene.alt}
                  className="aspect-[16/9] max-h-[600px] w-full object-cover"
                />
                <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/92 via-black/55 to-transparent px-5 pt-20 pb-5 sm:px-7">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                    <div>
                      <p className="font-display text-lg font-bold text-white sm:text-xl">
                        {activeScene.title}
                      </p>
                      <p className="mt-0.5 text-xs text-[#C4CAD7]">{activeScene.features}</p>
                    </div>
                    <a
                      href={activeScene.url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-white/15 bg-black/55 px-3 py-1.5 font-mono text-[11px] font-medium text-[#D9AD5B] backdrop-blur-sm transition-colors hover:border-white/30"
                    >
                      <span>{activeScene.repo}</span>
                      <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </a>
                  </div>
                </div>
              </div>
            </div>

            {/* MEASURED TELEMETRY STRIP */}
            <div
              className="mt-6 grid grid-cols-2 gap-px overflow-hidden rounded-xl border lg:grid-cols-6"
              style={{
                borderColor: 'var(--mrk-border)',
                backgroundColor: 'var(--mrk-border)',
              }}
            >
              {[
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
                  value: `${MONOROK_PRIMITIVES.length} Primitives`,
                  sub: 'Causal time, SI matter & wave RT',
                },
              ].map((m) => (
                <div
                  key={m.label}
                  className="px-4 py-4 sm:px-5"
                  style={{ backgroundColor: 'var(--mrk-surface)' }}
                >
                  <p className="text-[11px] font-medium" style={{ color: 'var(--mrk-muted)' }}>
                    {m.label}
                  </p>
                  <p className="mt-1 font-display text-xl font-bold tabular-nums text-[var(--mrk-ink)]">
                    {m.value}
                  </p>
                  <p className="mt-0.5 text-[11px]" style={{ color: 'var(--mrk-muted)' }}>
                    {m.sub}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* TWO-LANE PRODUCT ARCHITECTURE BENTO — Own the Whole Stack */}
      <section className="border-b py-18 lg:py-24" style={{ borderColor: 'var(--mrk-border)' }}>
        <div className="mx-auto max-w-[1360px] px-5 lg:px-8">
          <div className="max-w-2xl">
            <p
              className="font-mono text-xs font-semibold uppercase tracking-wider"
              style={{ color: 'var(--mrk-gold)' }}
            >
              Two Cohesive Halves · One Source Tree
            </p>
            <h2 className="mt-2 font-display text-3xl font-bold text-[var(--mrk-ink)] sm:text-4xl">
              Built like native{' '}
              <span className="mrk-editorial-italic text-[var(--mrk-accent)]">craft tools,</span>{' '}
              not a fragile plugin web.
            </h2>
          </div>

          <div className="mt-10 grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="mrk-card flex flex-col justify-between p-7 lg:p-8">
              <div>
                <span
                  className="mrk-pill border font-mono"
                  style={{
                    borderColor: 'var(--mrk-border)',
                    backgroundColor: 'var(--mrk-bg-elevated)',
                    color: 'var(--mrk-teal)',
                  }}
                >
                  01 · The 29-Crate Engine
                </span>
                <h3 className="mt-4 font-display text-2xl font-bold text-[var(--mrk-ink)]">
                  A 7-layer Dependency-Inverted Safe Rust core.
                </h3>
                <p
                  className="mt-3 text-sm sm:text-base leading-relaxed"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  Every crate enforces downward-only edges verified by Kahn topological sort in CI.
                  Use the high-level <code className="font-mono text-xs">monorok</code> facade for
                  rapid iteration or import any lower-level ECS, physics, codec, audio, shader, or
                  RHI crate directly—keeping{' '}
                  <code className="font-mono text-xs">panic = "unwind"</code> for library embedders
                  and <code className="font-mono text-xs">release-dist</code> at{' '}
                  <code className="font-mono text-xs">1.80 MiB</code> for shipped games.
                </p>
              </div>
              <div className="mt-6 flex flex-wrap items-center gap-4 border-t pt-5" style={{ borderColor: 'var(--mrk-border)' }}>
                <button
                  type="button"
                  onClick={() => onNavigate('labs', 'workspace')}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--mrk-accent)] hover:underline cursor-pointer"
                >
                  <span>Inspect 29-Crate Graph</span>
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
                <a
                  href="./rustdoc/monorok/index.html"
                  className="inline-flex items-center gap-1 font-mono text-xs font-medium hover:underline"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  <span>Browse Rustdoc API</span>
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
              </div>
            </div>

            <div className="mrk-card flex flex-col justify-between p-7 lg:p-8">
              <div>
                <span
                  className="mrk-pill border font-mono"
                  style={{
                    borderColor: 'var(--mrk-border)',
                    backgroundColor: 'var(--mrk-bg-elevated)',
                    color: 'var(--mrk-gold)',
                  }}
                >
                  02 · Creator Studio &amp; {MONOROK_PRIMITIVES.length} Primitives
                </span>
                <h3 className="mt-4 font-display text-2xl font-bold text-[var(--mrk-ink)]">
                  Compose in 3D, scrub time, and prove invariants.
                </h3>
                <p
                  className="mt-3 text-sm sm:text-base leading-relaxed"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  Launch <code className="font-mono text-xs">monorok-cli editor</code> for an
                  immediate-mode 3D Creator Studio with modal <code className="font-mono text-xs">G/R/S</code>{' '}
                  gizmos, Bezier node graphs, live Luau trajectory ribbons, and{' '}
                  <code className="font-mono text-xs">&lt; 0.3 ms</code>{' '}
                  <code className="font-mono text-xs">F5</code> Play-in-Editor restore—backed by{' '}
                  {MONOROK_PRIMITIVES.length} unified SI-physics, optical, acoustic, and orbital
                  primitives.
                </p>
              </div>
              <div className="mt-6 flex flex-wrap items-center gap-4 border-t pt-5" style={{ borderColor: 'var(--mrk-border)' }}>
                <button
                  type="button"
                  onClick={() => onNavigate('primitives')}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--mrk-accent)] hover:underline cursor-pointer"
                >
                  <span>Explore all {MONOROK_PRIMITIVES.length} Primitives</span>
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
                <a
                  href="https://github.com/SamKeightley/monorok-examples"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono text-xs font-medium hover:underline"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  <span>SamKeightley/monorok-examples</span>
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* POLYGLOT 12-LINE ERGONOMICS SECTION */}
      <section className="border-b py-18 lg:py-24" style={{ borderColor: 'var(--mrk-border)' }}>
        <div className="mx-auto max-w-[1360px] px-5 lg:px-8">
          <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-start">
            <div className="lg:col-span-5">
              <p
                className="font-mono text-xs font-semibold uppercase tracking-wider"
                style={{ color: 'var(--mrk-accent)' }}
              >
                Layers With Escape Hatches · API-001..006
              </p>
              <h2 className="mt-2 font-display text-3xl font-bold text-[var(--mrk-ink)] sm:text-4xl">
                Approachable on day one.{' '}
                <span className="mrk-editorial-italic">Unconstrained</span> at scale.
              </h2>
              <p
                className="mt-4 text-base leading-relaxed"
                style={{ color: 'var(--mrk-ink-secondary)' }}
              >
                Performance and ergonomics only conflict when an engine forces one abstraction level
                on every task. Monorok gives you lifetime-free handles, sane camera and lighting
                defaults, and a single schema-driven API across <strong>Safe Rust</strong>,{' '}
                <strong>Luau</strong>, and <strong>C#</strong>—while keeping every lower-level ECS,
                physics, audio, and RHI crate public and documented.
              </p>

              <ul className="mt-6 space-y-3 text-sm" style={{ color: 'var(--mrk-ink-secondary)' }}>
                <li className="flex items-start gap-2.5">
                  <CheckCircle2
                    className="mt-0.5 h-4 w-4 shrink-0 text-[var(--mrk-teal)]"
                    aria-hidden="true"
                  />
                  <span>
                    <strong>Zero borrow-checker tangles:</strong> Generational{' '}
                    <code className="font-mono text-xs">Entity</code> and{' '}
                    <code className="font-mono text-xs">Handle&lt;T&gt;</code> values replace
                    nested lifetime annotations in gameplay code.
                  </span>
                </li>
                <li className="flex items-start gap-2.5">
                  <CheckCircle2
                    className="mt-0.5 h-4 w-4 shrink-0 text-[var(--mrk-teal)]"
                    aria-hidden="true"
                  />
                  <span>
                    <strong>Two idiomatic Rust styles:</strong> Implement the concise{' '}
                    <code className="font-mono text-xs">Game</code> trait or compose modular{' '}
                    <code className="font-mono text-xs">AppBuilder</code> plugins, states, and
                    events familiar to Bevy developers.
                  </span>
                </li>
                <li className="flex items-start gap-2.5">
                  <CheckCircle2
                    className="mt-0.5 h-4 w-4 shrink-0 text-[var(--mrk-teal)]"
                    aria-hidden="true"
                  />
                  <span>
                    <strong>Single-source polyglot bindings:</strong>{' '}
                    <code className="font-mono text-xs">api/engine.schema.toml</code> generates{' '}
                    <code className="font-mono text-xs">.d.luau</code> types, C# NativeAOT bindings,
                    WebAssembly <code className="font-mono text-xs">WIT</code> interfaces, and
                    reference docs with CI zero-drift verification.
                  </span>
                </li>
              </ul>
            </div>

            <div className="lg:col-span-7">
              <div
                role="tablist"
                aria-label="Gameplay language examples"
                className="mb-3 flex flex-wrap gap-1.5"
              >
                {(Object.keys(STARTER_SNIPPETS) as StarterTabId[]).map((tabId) => {
                  const active = starterTab === tabId;
                  return (
                    <button
                      key={tabId}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setStarterTab(tabId)}
                      className="rounded-md border px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer"
                      style={{
                        borderColor: active ? 'var(--mrk-accent)' : 'var(--mrk-border)',
                        backgroundColor: active ? 'var(--mrk-accent)' : 'var(--mrk-surface)',
                        color: active ? 'var(--mrk-accent-contrast)' : 'var(--mrk-ink-secondary)',
                      }}
                    >
                      {STARTER_SNIPPETS[tabId].label}
                    </button>
                  );
                })}
              </div>

              <CodeBlock
                code={activeStarter.code}
                language={activeStarter.lang}
                filename={activeStarter.filename}
              />

              <p className="mt-2.5 text-xs" style={{ color: 'var(--mrk-muted)' }}>
                {activeStarter.caption}
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* THREE-TIER SCALABLE RENDERING ESCALATOR */}
      <section className="border-b py-18 lg:py-24" style={{ borderColor: 'var(--mrk-border)' }}>
        <div className="mx-auto max-w-[1360px] px-5 lg:px-8">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div className="max-w-2xl">
              <p
                className="font-mono text-xs font-semibold uppercase tracking-wider"
                style={{ color: 'var(--mrk-gold)' }}
              >
                Unified Capability Resolution · REN-001
              </p>
              <h2 className="mt-2 font-display text-3xl font-bold text-[var(--mrk-ink)] sm:text-4xl">
                One renderer architecture, three hardware tiers.
              </h2>
              <p
                className="mt-3 text-base leading-relaxed"
                style={{ color: 'var(--mrk-ink-secondary)' }}
              >
                Rather than splitting developers between incompatible pipelines, Monorok resolves
                hardware capabilities at startup and scales cleanly from Pure-2D vector games up to
                full ray-traced global illumination.
              </p>
            </div>

            <div className="flex flex-wrap gap-2">
              {RENDER_TIERS.map((tier) => {
                const active = selectedTier === tier.id;
                return (
                  <button
                    key={tier.id}
                    type="button"
                    onClick={() => setSelectedTier(tier.id)}
                    className="rounded-md border px-3.5 py-2 font-mono text-xs font-semibold transition-colors cursor-pointer"
                    style={{
                      borderColor: active ? 'var(--mrk-accent)' : 'var(--mrk-border)',
                      backgroundColor: active ? 'var(--mrk-accent-soft)' : 'var(--mrk-surface)',
                      color: active ? 'var(--mrk-accent)' : 'var(--mrk-ink-secondary)',
                    }}
                  >
                    {tier.badge}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-center mrk-card p-6 lg:p-8">
            <div className="lg:col-span-6">
              <span
                className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold"
                style={{ color: 'var(--mrk-accent)' }}
              >
                <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                {activeTier.badge}
              </span>
              <h3 className="mt-2 font-display text-2xl font-bold text-[var(--mrk-ink)]">
                {activeTier.title}
              </h3>
              <p className="mt-1 text-xs font-medium" style={{ color: 'var(--mrk-muted)' }}>
                Target Hardware: {activeTier.target}
              </p>

              <ul className="mt-5 space-y-3 text-sm" style={{ color: 'var(--mrk-ink-secondary)' }}>
                {activeTier.points.map((pt) => (
                  <li key={pt} className="flex items-start gap-2.5">
                    <CheckCircle2
                      className="mt-0.5 h-4 w-4 shrink-0 text-[var(--mrk-accent)]"
                      aria-hidden="true"
                    />
                    <span>{pt}</span>
                  </li>
                ))}
              </ul>

              <div
                className="mt-6 flex flex-wrap items-center justify-between gap-3 rounded-lg border px-4 py-3 font-mono text-xs"
                style={{
                  borderColor: 'var(--mrk-border)',
                  backgroundColor: 'var(--mrk-bg-elevated)',
                }}
              >
                <span style={{ color: 'var(--mrk-gold)' }}>{activeTier.metrics}</span>
                <button
                  type="button"
                  onClick={() => onNavigate('labs', 'renderer')}
                  className="inline-flex items-center gap-1 font-sans font-semibold text-[var(--mrk-accent)] cursor-pointer"
                >
                  <span>Open FrameGraph Lab</span>
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div className="lg:col-span-6">
              <div className="overflow-hidden rounded-lg border border-white/10 bg-[#0B0D13]">
                <img
                  src={activeTier.image}
                  alt={activeTier.title}
                  className="aspect-[16/10] w-full object-cover"
                />
              </div>
            </div>
          </div>

          {/* UNIFIED MONOROK-EXAMPLES SHOWCASE STRIP */}
          <div className="mt-14">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <p
                  className="font-mono text-xs font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--mrk-accent)' }}
                >
                  Reproducible Reference Workspace · Monorok v0.21.0
                </p>
                <h3 className="mt-1 font-display text-2xl font-bold text-[var(--mrk-ink)]">
                  4 interactive GPU showcases &amp; 65 walkable primitive demos in one repo.
                </h3>
                <p className="mt-1 text-xs" style={{ color: 'var(--mrk-ink-secondary)' }}>
                  Every showcase includes 360° Walk/Free-Fly exploration, live Weather, Art-Style
                  &amp; Sun controls, 512×512 normal-mapped PBR textures, and 3D WASAPI spatial
                  sound.
                </p>
              </div>
              <a
                href="https://github.com/SamKeightley/monorok-examples"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-[var(--mrk-accent)] hover:underline"
              >
                <span>SamKeightley/monorok-examples</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {STUDIO_SHOWCASES.map((sc) => (
                <a
                  key={sc.id}
                  href={sc.url}
                  target="_blank"
                  rel="noreferrer"
                  className="mrk-card-interactive group overflow-hidden flex flex-col justify-between"
                >
                  <div>
                    <div className="overflow-hidden border-b border-white/10 bg-[#0B0D13]">
                      <img
                        src={sc.image}
                        alt={sc.alt}
                        className="aspect-[16/10] w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                      />
                    </div>
                    <div className="p-4">
                      <h4 className="font-display text-sm font-bold text-[var(--mrk-ink)]">
                        {sc.title}
                      </h4>
                      <p className="mt-1 text-xs leading-relaxed" style={{ color: 'var(--mrk-muted)' }}>
                        {sc.features}
                      </p>
                    </div>
                  </div>
                  <div
                    className="flex items-center justify-between border-t px-4 py-2.5 font-mono text-[11px]"
                    style={{ borderColor: 'var(--mrk-border)', color: 'var(--mrk-accent)' }}
                  >
                    <span className="truncate">{sc.repo}</span>
                    <ArrowUpRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  </div>
                </a>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* SIX ARCHITECTURAL PILLARS */}
      <section className="border-b py-18 lg:py-24" style={{ borderColor: 'var(--mrk-border)' }}>
        <div className="mx-auto max-w-[1360px] px-5 lg:px-8">
          <div className="max-w-2xl">
            <p
              className="font-mono text-xs font-semibold uppercase tracking-wider"
              style={{ color: 'var(--mrk-teal)' }}
            >
              Complete Vertical Integration
            </p>
            <h2 className="mt-2 font-display text-3xl font-bold text-[var(--mrk-ink)] sm:text-4xl">
              Every core subsystem built cleanly under one roof.
            </h2>
            <p className="mt-3 text-base leading-relaxed" style={{ color: 'var(--mrk-ink-secondary)' }}>
              No mismatched C++ SDKs, third-party audio royalties, or 400-crate dependency churn.
              Every subsystem shares the same generational handles, job pool, profiler, and
              deterministic state hashes.
            </p>
          </div>

          <div className="mt-10 grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
            {CORE_PILLARS.map((card) => {
              const Icon = card.icon;
              return (
                <div
                  key={card.title}
                  className="mrk-card-interactive flex flex-col justify-between p-6"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="inline-flex h-9 w-9 items-center justify-center rounded-lg border"
                        style={{
                          borderColor: 'var(--mrk-border-strong)',
                          backgroundColor: 'var(--mrk-bg-elevated)',
                          color: 'var(--mrk-accent)',
                        }}
                      >
                        <Icon className="h-4 w-4" aria-hidden="true" />
                      </span>
                      <span className="font-mono text-[11px]" style={{ color: 'var(--mrk-muted)' }}>
                        {card.tag}
                      </span>
                    </div>

                    <h3 className="mt-4 font-display text-lg font-bold text-[var(--mrk-ink)]">
                      {card.title}
                    </h3>
                    <p
                      className="mt-2 text-sm leading-relaxed"
                      style={{ color: 'var(--mrk-ink-secondary)' }}
                    >
                      {card.body}
                    </p>
                  </div>

                  <button
                    type="button"
                    onClick={() => onNavigate(card.linkPage, card.linkSub)}
                    className="mt-5 inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--mrk-accent)] hover:underline cursor-pointer"
                  >
                    <span>{card.linkLabel}</span>
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* OPEN-SOURCE OWNERSHIP CLOSING BAND */}
      <section className="py-18 lg:py-24">
        <div className="mx-auto max-w-[1360px] px-5 lg:px-8">
          <div className="mrk-card overflow-hidden p-8 text-center sm:p-12 lg:p-16">
            <p
              className="font-mono text-xs font-semibold uppercase tracking-wider"
              style={{ color: 'var(--mrk-gold)' }}
            >
              Dual-Licensed MIT OR Apache-2.0 · Zero Royalties
            </p>
            <h2
              className="mx-auto mt-3 max-w-3xl font-display font-bold text-[var(--mrk-ink)] leading-[1.08]"
              style={{ fontSize: 'clamp(1.85rem, 3.4vw, 3rem)' }}
            >
              Own every line from{' '}
              <span className="mrk-editorial-italic text-[var(--mrk-accent)]">
                Vulkan to physics.
              </span>
            </h2>
            <p
              className="mx-auto mt-4 max-w-[58ch] text-sm sm:text-base leading-relaxed"
              style={{ color: 'var(--mrk-ink-secondary)' }}
            >
              No seat subscriptions, no runtime revenue share, and zero third-party crate lock-in.
              Clone the engine, run the 6-scene GPU showcase, or inspect every line in the live
              workspace explorer.
            </p>
            <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
              <a
                href="https://github.com/SamKeightley/monorok"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 rounded-lg px-5 py-2.5 text-sm font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: 'var(--mrk-accent)',
                  color: 'var(--mrk-accent-contrast)',
                }}
              >
                <span>Star &amp; Clone on GitHub</span>
                <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
              </a>
              <a
                href="https://github.com/SamKeightley/monorok-examples"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 rounded-lg border px-4 py-2.5 text-sm font-semibold transition-colors"
                style={{
                  borderColor: 'var(--mrk-border-strong)',
                  backgroundColor: 'var(--mrk-bg-elevated)',
                  color: 'var(--mrk-ink)',
                }}
              >
                <span>Browse monorok-examples</span>
                <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
              </a>
              <a
                href="./rustdoc/monorok/index.html"
                className="inline-flex items-center gap-2 rounded-lg border px-4 py-2.5 font-mono text-xs font-medium transition-colors"
                style={{
                  borderColor: 'var(--mrk-border)',
                  backgroundColor: 'transparent',
                  color: 'var(--mrk-ink-secondary)',
                }}
              >
                <span>29-Crate Rustdoc API</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
