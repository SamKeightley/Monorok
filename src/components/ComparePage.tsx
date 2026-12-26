import { ArrowRight, Check, Scale } from 'lucide-react';
import { SitePageId } from '../engine/siteNavigation';

interface ComparePageProps {
  onNavigate: (page: SitePageId, subSlug?: string) => void;
}

const COMPARISON_ROWS = [
  {
    dimension: 'Minimal Shipping Executable',
    monorok: '1.80 MiB (all 29 crates + release-dist)',
    unreal: '150+ MB',
    unity: '35–80 MB',
    godot: '35–45 MB',
    bevy: '15–45 MB',
    raylib: '< 2 MB (C library)',
  },
  {
    dimension: 'External Crate / SDK Dependencies',
    monorok: '0 external Rust crates (std-only)',
    unreal: 'Large C++ / third-party SDK tree',
    unity: 'Proprietary C++ runtime + packages',
    godot: 'Bundled C++ thirdparty tree',
    bevy: '300–450+ crates.io dependencies',
    raylib: 'Minimal C headers',
  },
  {
    dimension: 'Memory Safety Model',
    monorok: '25 #![forbid(unsafe_code)] crates + 4 HALs',
    unreal: 'Unchecked C++ + GC UObjects',
    unity: 'C++ core + Managed C#',
    godot: 'C++ core + GDScript / C#',
    bevy: 'Rust (unsafe inside ECS internals)',
    raylib: 'Manual C pointers',
  },
  {
    dimension: 'High-End 3D Rendering',
    monorok: 'Vis64 + VSM + ReSTIR DI/GI + SHARC + SVGF',
    unreal: 'Nanite + Lumen + VSM + TSR',
    unity: 'Split URP / HDRP pipelines',
    godot: 'Forward+ / SDFGI',
    bevy: 'PBR + experimental Solari RT',
    raylib: 'Basic OpenGL forward shaders',
  },
  {
    dimension: 'Deterministic Replay & Rollback',
    monorok: 'Built-in FNV-64, .mrkflight (< 512 KiB) & Subgraph Rollback',
    unreal: 'Non-deterministic Chaos by default',
    unity: 'Requires separate DOTS / custom netcode',
    godot: 'Floating-point physics non-deterministic',
    bevy: 'Requires external plugins & careful ordering',
    raylib: 'User-implemented',
  },
  {
    dimension: 'Spatial Audio & Acoustics',
    monorok: 'Built-in Pinna HRTF, Portal Diffraction, Modal & Seismic',
    unreal: 'MetaSounds / SteamAudio / Wwise',
    unity: 'FMOD / Wwise typically added',
    godot: 'Basic stereo/3D bus mixer',
    bevy: 'Basic playback or external kira/oddio',
    raylib: 'Basic PCM wave/stream playback',
  },
  {
    dimension: 'Gameplay Languages',
    monorok: 'Safe Rust, Typed Luau (< 1 ms reload), C#, WIT',
    unreal: 'C++ & Blueprints',
    unity: 'C#',
    godot: 'GDScript, C#, GDExtension',
    bevy: 'Rust',
    raylib: 'C + 60+ language bindings',
  },
  {
    dimension: 'Licence & Royalties',
    monorok: 'MIT OR Apache-2.0 (0% royalties)',
    unreal: '5% royalty above $1M gross',
    unity: 'Tiered seat subscriptions',
    godot: 'MIT (0% royalties)',
    bevy: 'MIT OR Apache-2.0 (0% royalties)',
    raylib: 'zlib/libpng (0% royalties)',
  },
];

const ECOSYSTEM_NOTES = [
  {
    engine: 'Coming from Bevy + Solari + Avian',
    strengths: 'You already value Rust’s type system, modular Plugins, States, and data-oriented ECS.',
    whySwitch:
      'Monorok removes 400+ crate compile times and cross-plugin version churn, while providing production-verified Vulkan/DX12U ReSTIR GI + SVGF and a zero-allocation 6-DOF physics solver out of the box.',
    guideSlug: 'migration',
  },
  {
    engine: 'Coming from Unreal Engine 5',
    strengths: 'You rely on Visibility Buffers, Virtual Shadow Maps, Meshlets, Hardware RTGI, and PIE.',
    whySwitch:
      'Monorok delivers modern GPU-driven rendering, Slang shaders, and sub-millisecond Play-in-Editor snapshots in a 1.80 MiB Safe Rust binary (release-dist) with ~30s clean LTO builds and zero royalties.',
    guideSlug: 'migration',
  },
  {
    engine: 'Coming from Unity',
    strengths: 'You appreciate Prefabs, component Inspectors, C# scripting, and rapid iteration.',
    whySwitch:
      'Monorok preserves entity/prefab ergonomics, generates safe C# NativeAOT bindings from api/engine.schema.toml, and replaces the URP/HDRP split with a single capability-resolved renderer.',
    guideSlug: 'migration',
  },
  {
    engine: 'Coming from Godot 4 or Raylib',
    strengths: 'You love tiny single-binary builds, readable text scenes, and 15-line 2D/3D clarity.',
    whySwitch:
      'Monorok keeps Git-friendly .mrks text scenes, < 1 ms Luau hot reload, and Raylib-style Canvas2D simplicity—while scaling seamlessly to massive open worlds and hardware ray tracing.',
    guideSlug: 'migration',
  },
];

export function ComparePage({ onNavigate }: ComparePageProps) {
  return (
    <div className="py-12 lg:py-16">
      <div className="mx-auto max-w-[1400px] px-5 lg:px-8">
        <div className="max-w-3xl">
          <span
            className="mrk-pill border font-mono"
            style={{
              borderColor: 'var(--mrk-border-strong)',
              backgroundColor: 'var(--mrk-accent-soft)',
              color: 'var(--mrk-accent)',
            }}
          >
            <Scale className="h-3.5 w-3.5" aria-hidden="true" />
            Architectural Landscape · DESIGN.md §4
          </span>
          <h1 className="mt-4 font-display text-3xl font-bold tracking-tight text-[var(--mrk-ink)] sm:text-5xl">
            How Monorok compares across the engine landscape.
          </h1>
          <p
            className="mt-4 text-base leading-relaxed"
            style={{ color: 'var(--mrk-ink-secondary)' }}
          >
            Every game engine represents a thoughtful set of engineering trade-offs. Unreal excels
            at large-team cinema pipelines; Godot and Raylib excel at approachable simplicity; Bevy
            pioneered idiomatic Rust ECS. Monorok occupies the intersection: <strong>12-line
            approachability, strict Safe Rust determinism, zero external dependencies, and
            AAA GPU-driven rendering</strong>.
          </p>
        </div>

        {/* Comparison Matrix */}
        <div className="mt-10 overflow-x-auto mrk-card">
          <table className="w-full min-w-[920px] border-collapse text-left text-xs sm:text-sm">
            <thead>
              <tr
                className="border-b font-display text-xs uppercase tracking-wider"
                style={{
                  borderColor: 'var(--mrk-border-strong)',
                  backgroundColor: 'var(--mrk-bg-elevated)',
                  color: 'var(--mrk-muted)',
                }}
              >
                <th className="py-3.5 px-4 font-semibold">Capability / Metric</th>
                <th className="py-3.5 px-4 font-bold text-[var(--mrk-accent)]">Monorok v21.0</th>
                <th className="py-3.5 px-4 font-semibold">Unreal 5</th>
                <th className="py-3.5 px-4 font-semibold">Unity 6</th>
                <th className="py-3.5 px-4 font-semibold">Godot 4</th>
                <th className="py-3.5 px-4 font-semibold">Bevy</th>
                <th className="py-3.5 px-4 font-semibold">Raylib</th>
              </tr>
            </thead>
            <tbody className="divide-y" style={{ borderColor: 'var(--mrk-border)' }}>
              {COMPARISON_ROWS.map((row) => (
                <tr key={row.dimension} style={{ borderColor: 'var(--mrk-border)' }}>
                  <td className="py-3.5 px-4 font-semibold text-[var(--mrk-ink)]">
                    {row.dimension}
                  </td>
                  <td
                    className="py-3.5 px-4 font-semibold"
                    style={{
                      backgroundColor: 'var(--mrk-accent-soft)',
                      color: 'var(--mrk-ink)',
                    }}
                  >
                    <span className="inline-flex items-start gap-1.5">
                      <Check
                        className="mt-0.5 h-4 w-4 shrink-0 text-[var(--mrk-accent)]"
                        aria-hidden="true"
                      />
                      <span>{row.monorok}</span>
                    </span>
                  </td>
                  <td className="py-3.5 px-4" style={{ color: 'var(--mrk-ink-secondary)' }}>
                    {row.unreal}
                  </td>
                  <td className="py-3.5 px-4" style={{ color: 'var(--mrk-ink-secondary)' }}>
                    {row.unity}
                  </td>
                  <td className="py-3.5 px-4" style={{ color: 'var(--mrk-ink-secondary)' }}>
                    {row.godot}
                  </td>
                  <td className="py-3.5 px-4" style={{ color: 'var(--mrk-ink-secondary)' }}>
                    {row.bevy}
                  </td>
                  <td className="py-3.5 px-4" style={{ color: 'var(--mrk-ink-secondary)' }}>
                    {row.raylib}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Ecosystem Migration Cards */}
        <div className="mt-12 grid grid-cols-1 gap-5 md:grid-cols-2">
          {ECOSYSTEM_NOTES.map((item) => (
            <div key={item.engine} className="mrk-card flex flex-col justify-between p-6">
              <div>
                <h2 className="font-display text-lg font-bold text-[var(--mrk-ink)]">
                  {item.engine}
                </h2>
                <p className="mt-2 text-xs font-medium" style={{ color: 'var(--mrk-gold)' }}>
                  What carries over: {item.strengths}
                </p>
                <p
                  className="mt-3 text-sm leading-relaxed"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  {item.whySwitch}
                </p>
              </div>

              <button
                type="button"
                onClick={() => onNavigate('docs', item.guideSlug)}
                className="mt-5 inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--mrk-accent)] hover:underline cursor-pointer"
              >
                <span>Open Step-by-Step Migration Guide</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
