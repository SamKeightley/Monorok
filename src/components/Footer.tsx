import { ArrowUpRight } from 'lucide-react';
import { BrandMark } from './BrandMark';
import { MONOROK_PRIMITIVES } from '../engine/primitivesCatalog';
import { buildHashHref, SitePageId } from '../engine/siteNavigation';

interface FooterProps {
  onNavigate: (page: SitePageId, subSlug?: string) => void;
}

export function Footer({ onNavigate }: FooterProps) {
  return (
    <footer
      className="border-t py-14"
      style={{
        borderColor: 'var(--mrk-border)',
        backgroundColor: 'var(--mrk-bg-elevated)',
      }}
    >
      <div className="mx-auto max-w-[1400px] px-5 lg:px-8">
        <div className="grid grid-cols-1 gap-10 md:grid-cols-12">
          <div className="md:col-span-5">
            <div className="flex items-center gap-2.5">
              <BrandMark className="h-7 w-7" />
              <span className="font-display text-lg font-bold tracking-tight text-[var(--mrk-ink)]">
                Monorok Engine
              </span>
              <span
                className="rounded border px-1.5 py-0.5 font-mono text-[10px]"
                style={{ borderColor: 'var(--mrk-border)', color: 'var(--mrk-muted)' }}
              >
                MIT OR Apache-2.0
              </span>
            </div>
            <p
              className="mt-3 max-w-[46ch] text-sm leading-relaxed"
              style={{ color: 'var(--mrk-muted)' }}
            >
              A deterministic, zero-external-dependency Safe Rust game engine built directly over
              Vulkan 1.3, DirectX 12 Ultimate, and Apple Metal 3. Designed to remain small,
              understandable, and fast for decades.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-8 sm:grid-cols-3 md:col-span-7 text-sm">
            <div>
              <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-[var(--mrk-ink)]">
                Learn &amp; Build
              </h3>
              <ul className="mt-3 space-y-2.5" style={{ color: 'var(--mrk-muted)' }}>
                <li>
                  <a
                    href={buildHashHref('docs', 'quickstart')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('docs', 'quickstart');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    Quickstart Guide
                  </a>
                </li>
                <li>
                  <a
                    href={buildHashHref('docs', 'ecs-and-determinism')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('docs', 'ecs-and-determinism');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    ECS &amp; Determinism
                  </a>
                </li>
                <li>
                  <a
                    href={buildHashHref('docs', 'rendering-3d')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('docs', 'rendering-3d');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    3D Rendering &amp; Slang
                  </a>
                </li>
                <li>
                  <a
                    href={buildHashHref('docs', 'migration')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('docs', 'migration');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    Engine Migration Guides
                  </a>
                </li>
              </ul>
            </div>

            <div>
              <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-[var(--mrk-ink)]">
                Architecture
              </h3>
              <ul className="mt-3 space-y-2.5" style={{ color: 'var(--mrk-muted)' }}>
                <li>
                  <a
                    href={buildHashHref('primitives')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('primitives');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    {MONOROK_PRIMITIVES.length} Industry-First Primitives
                  </a>
                </li>
                <li>
                  <a
                    href={buildHashHref('labs', 'renderer')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('labs', 'renderer');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    Interactive FrameGraph Lab
                  </a>
                </li>
                <li>
                  <a
                    href={buildHashHref('labs', 'workspace')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('labs', 'workspace');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    29-Crate Safety Audit
                  </a>
                </li>
                <li>
                  <a
                    href={buildHashHref('compare')}
                    onClick={(e) => {
                      e.preventDefault();
                      onNavigate('compare');
                    }}
                    className="hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    Engine Comparison
                  </a>
                </li>
              </ul>
            </div>

            <div>
              <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-[var(--mrk-ink)]">
                Reference
              </h3>
              <ul className="mt-3 space-y-2.5" style={{ color: 'var(--mrk-muted)' }}>
                <li>
                  <a
                    href="./rustdoc/monorok/index.html"
                    className="inline-flex items-center gap-1 hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    <span>Rustdoc API (v0.21.0)</span>
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                </li>
                <li>
                  <a
                    href="https://github.com/SamKeightley/monorok/blob/main/SPEC.md"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    <span>SPEC.md Requirements</span>
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                </li>
                <li>
                  <a
                    href="https://github.com/SamKeightley/monorok/blob/main/DESIGN.md"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    <span>DESIGN.md Rationale</span>
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                </li>
                <li>
                  <a
                    href="https://github.com/SamKeightley/monorok"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    <span>GitHub Repository</span>
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                </li>
                <li>
                  <a
                    href="https://github.com/SamKeightley/monorok-examples"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 hover:text-[var(--mrk-ink)] transition-colors"
                  >
                    <span>Showcases &amp; Examples</span>
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                </li>
              </ul>
            </div>
          </div>
        </div>

        <div
          className="mt-10 flex flex-col gap-3 border-t pt-6 text-xs sm:flex-row sm:items-center sm:justify-between"
          style={{ borderColor: 'var(--mrk-border)', color: 'var(--mrk-muted)' }}
        >
          <p>
            Monorok v21.0 (0.21.0) · 29 workspace crates · 0 external Rust dependencies · Dual
            licensed under MIT OR Apache-2.0.
          </p>
          <p className="font-mono tabular-nums">
            BUD-001: 1,803.5 KiB (release-dist) · Empty Frame: 3.92 µs · Modern GPU: 0.869 ms · HighEnd RT+GI: 6.692 ms
          </p>
        </div>
      </div>
    </footer>
  );
}
