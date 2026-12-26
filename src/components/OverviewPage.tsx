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
  ShieldCheck,
  Sparkles,
  Terminal,
  Volume2,
  Zap,
} from 'lucide-react';
import { CodeBlock } from './CodeBlock';
import { OverviewShowcaseViewport } from './OverviewShowcaseViewport';
import { OverviewRenderTiers } from './OverviewRenderTiers';
import {
  CARGO_QUICK_INSTALL,
  CORE_PILLARS,
  PillarIconId,
  STARTER_SNIPPETS,
  StarterTabId,
} from '../engine/overviewData';
import { SitePageId } from '../engine/siteNavigation';
import { MONOROK_PRIMITIVE_COUNT } from '../engine/siteStats';

interface OverviewPageProps {
  onNavigate: (page: SitePageId, subSlug?: string) => void;
}

const PILLAR_ICONS: Record<PillarIconId, typeof ShieldCheck> = {
  shield: ShieldCheck,
  cpu: Cpu,
  boxes: Boxes,
  volume: Volume2,
  sparkles: Sparkles,
  zap: Zap,
};

export function OverviewPage({ onNavigate }: OverviewPageProps) {
  const [starterTab, setStarterTab] = useState<StarterTabId>('rust_3d');
  const [copiedInstall, setCopiedInstall] = useState(false);

  const activeStarter = STARTER_SNIPPETS[starterTab];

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
      <section
        className="border-b pt-14 pb-16 lg:pt-24 lg:pb-24"
        style={{ borderColor: 'var(--mrk-border)' }}
      >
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
              <span className="mrk-editorial-italic mrk-editorial-gradient">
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
                {MONOROK_PRIMITIVE_COUNT} first-principles primitives
              </strong>{' '}
              inside a <code className="font-mono text-[0.92em]">1.80 MiB</code> shipping binary.
            </p>

            {/* Primary CTAs */}
            <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate('docs', 'quickstart')}
                className="inline-flex items-center gap-2 rounded-lg px-5 py-3 text-sm font-semibold cursor-pointer mrk-btn-primary"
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
                <span>Explore {MONOROK_PRIMITIVE_COUNT} Primitives</span>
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
                <Terminal
                  className="h-3.5 w-3.5 shrink-0 text-[var(--mrk-accent)]"
                  aria-hidden="true"
                />
                <span className="truncate">{CARGO_QUICK_INSTALL}</span>
                <span
                  aria-live="polite"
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

          <OverviewShowcaseViewport />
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
              <span className="mrk-editorial-italic mrk-editorial-gradient">craft tools,</span>{' '}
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
                  <code className="font-mono text-xs">panic = &quot;unwind&quot;</code> for library
                  embedders and <code className="font-mono text-xs">release-dist</code> at{' '}
                  <code className="font-mono text-xs">1.80 MiB</code> for shipped games.
                </p>
              </div>
              <div
                className="mt-6 flex flex-wrap items-center gap-4 border-t pt-5"
                style={{ borderColor: 'var(--mrk-border)' }}
              >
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
                  02 · Creator Studio &amp; {MONOROK_PRIMITIVE_COUNT} Primitives
                </span>
                <h3 className="mt-4 font-display text-2xl font-bold text-[var(--mrk-ink)]">
                  Compose in 3D, scrub time, and prove invariants.
                </h3>
                <p
                  className="mt-3 text-sm sm:text-base leading-relaxed"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  Launch <code className="font-mono text-xs">monorok-cli editor</code> for an
                  immediate-mode 3D Creator Studio with modal{' '}
                  <code className="font-mono text-xs">G/R/S</code> gizmos, Bezier node graphs, live
                  Luau trajectory ribbons, and{' '}
                  <code className="font-mono text-xs">&lt; 0.3 ms</code>{' '}
                  <code className="font-mono text-xs">F5</code> Play-in-Editor restore—backed by{' '}
                  {MONOROK_PRIMITIVE_COUNT} unified SI-physics, optical, acoustic, and orbital
                  primitives.
                </p>
              </div>
              <div
                className="mt-6 flex flex-wrap items-center gap-4 border-t pt-5"
                style={{ borderColor: 'var(--mrk-border)' }}
              >
                <button
                  type="button"
                  onClick={() => onNavigate('primitives')}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--mrk-accent)] hover:underline cursor-pointer"
                >
                  <span>Explore all {MONOROK_PRIMITIVE_COUNT} Primitives</span>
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
                      className={`rounded-md border px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                        active ? 'mrk-btn-primary' : ''
                      }`}
                      style={{
                        borderColor: active ? 'var(--mrk-brand-light)' : 'var(--mrk-border)',
                        backgroundColor: active ? undefined : 'var(--mrk-surface)',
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

      <OverviewRenderTiers onNavigate={onNavigate} />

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
            <p
              className="mt-3 text-base leading-relaxed"
              style={{ color: 'var(--mrk-ink-secondary)' }}
            >
              No mismatched C++ SDKs, third-party audio royalties, or 400-crate dependency churn.
              Every subsystem shares the same generational handles, job pool, profiler, and
              deterministic state hashes.
            </p>
          </div>

          <div className="mt-10 grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
            {CORE_PILLARS.map((card) => {
              const Icon = PILLAR_ICONS[card.icon];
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
              <span className="mrk-editorial-italic mrk-editorial-gradient">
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
                className="inline-flex items-center gap-2 rounded-lg px-5 py-2.5 text-sm font-semibold mrk-btn-primary"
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
