import { useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import {
  SHOWCASE_IMG_HEIGHT,
  SHOWCASE_IMG_WIDTH,
  STUDIO_SHOWCASES,
  TELEMETRY_METRICS,
} from '../engine/overviewData';

export function OverviewShowcaseViewport() {
  const [activeSceneId, setActiveSceneId] = useState<string>('monolith');
  const activeScene =
    STUDIO_SHOWCASES.find((s) => s.id === activeSceneId) ?? STUDIO_SHOWCASES[0];

  return (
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
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                    isActive ? 'mrk-btn-primary' : ''
                  }`}
                  style={{
                    backgroundColor: isActive ? undefined : 'rgba(255,255,255,0.04)',
                    color: isActive ? '#FFFFFF' : '#949CAE',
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
          <picture>
            <source srcSet={activeScene.imageWebp} type="image/webp" />
            <img
              src={activeScene.imagePng}
              alt={activeScene.alt}
              width={SHOWCASE_IMG_WIDTH}
              height={SHOWCASE_IMG_HEIGHT}
              fetchPriority="high"
              decoding="async"
              className="aspect-[16/9] max-h-[600px] w-full object-cover"
            />
          </picture>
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
        {TELEMETRY_METRICS.map((m) => (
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
  );
}
