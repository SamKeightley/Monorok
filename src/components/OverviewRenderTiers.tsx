import { useState } from 'react';
import { ArrowRight, ArrowUpRight, CheckCircle2, Layers } from 'lucide-react';
import {
  RENDER_TIERS,
  SHOWCASE_IMG_HEIGHT,
  SHOWCASE_IMG_WIDTH,
  STUDIO_SHOWCASES,
} from '../engine/overviewData';
import { SitePageId } from '../engine/siteNavigation';

interface OverviewRenderTiersProps {
  onNavigate: (page: SitePageId, subSlug?: string) => void;
}

export function OverviewRenderTiers({ onNavigate }: OverviewRenderTiersProps) {
  const [selectedTier, setSelectedTier] = useState<string>('highend');
  const activeTier = RENDER_TIERS.find((t) => t.id === selectedTier) ?? RENDER_TIERS[2];

  return (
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
              <picture>
                <source srcSet={activeTier.imageWebp} type="image/webp" />
                <img
                  src={activeTier.imagePng}
                  alt={activeTier.title}
                  width={SHOWCASE_IMG_WIDTH}
                  height={SHOWCASE_IMG_HEIGHT}
                  loading="lazy"
                  decoding="async"
                  className="aspect-[16/10] w-full object-cover"
                />
              </picture>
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
                    <picture>
                      <source srcSet={sc.imageWebp} type="image/webp" />
                      <img
                        src={sc.imagePng}
                        alt={sc.alt}
                        width={SHOWCASE_IMG_WIDTH}
                        height={SHOWCASE_IMG_HEIGHT}
                        loading="lazy"
                        decoding="async"
                        className="aspect-[16/10] w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                      />
                    </picture>
                  </div>
                  <div className="p-4">
                    <h4 className="font-display text-sm font-bold text-[var(--mrk-ink)]">
                      {sc.title}
                    </h4>
                    <p
                      className="mt-1 text-xs leading-relaxed"
                      style={{ color: 'var(--mrk-muted)' }}
                    >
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
  );
}
