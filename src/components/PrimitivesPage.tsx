import { useMemo, useState } from 'react';
import { ArrowUpRight, Search, Sparkles, Terminal } from 'lucide-react';
import {
  getPrimitiveExampleMeta,
  MONOROK_PRIMITIVES,
  PRIMITIVE_DOMAINS,
  PRIMITIVE_EXAMPLES_REPO_URL,
  PrimitiveDomainId,
} from '../engine/primitivesCatalog';
import { CodeBlock } from './CodeBlock';

interface PrimitivesPageProps {
  initialPrimitiveId?: string;
}

export function PrimitivesPage({ initialPrimitiveId }: PrimitivesPageProps) {
  const [domainFilter, setDomainFilter] = useState<'all' | PrimitiveDomainId>('all');
  const [waveFilter, setWaveFilter] = useState<
    'all' | 'v14.0' | 'v15.0' | 'v16.0' | 'v17.0' | 'v18.0' | 'v19.0' | 'v20.0' | 'v21.0'
  >('all');
  const [query, setQuery] = useState('');
  const [selectedId, setSelectedId] = useState<string>(
    initialPrimitiveId || 'structural-equilibrium-graph',
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return MONOROK_PRIMITIVES.filter((item) => {
      if (domainFilter !== 'all' && item.domain !== domainFilter) return false;
      if (waveFilter !== 'all' && item.releaseWave !== waveFilter) return false;
      if (
        q &&
        !item.title.toLowerCase().includes(q) &&
        !item.rustSymbol.toLowerCase().includes(q) &&
        !item.summary.toLowerCase().includes(q) &&
        !item.specIds.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [domainFilter, waveFilter, query]);

  const active =
    filtered.find((p) => p.id === selectedId) ??
    MONOROK_PRIMITIVES.find((p) => p.id === selectedId) ??
    filtered[0] ??
    MONOROK_PRIMITIVES[0];
  const activeExample = getPrimitiveExampleMeta(active);

  return (
    <div className="py-12 lg:py-16">
      <div className="mx-auto max-w-[1400px] px-5 lg:px-8">
        {/* Header */}
        <div className="max-w-3xl">
          <span
            className="mrk-pill border font-mono"
            style={{
              borderColor: 'var(--mrk-border-strong)',
              backgroundColor: 'var(--mrk-gold-soft)',
              color: 'var(--mrk-gold)',
            }}
          >
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            {MONOROK_PRIMITIVES.length} First-Principles Engine Primitives · v14.0 – v21.0
          </span>
          <h1 className="mt-4 font-display text-3xl font-bold tracking-tight text-[var(--mrk-ink)] sm:text-5xl">
            Capabilities made possible by{' '}
            <span className="mrk-editorial-italic mrk-editorial-gradient">
              unified determinism
            </span>{' '}
            &amp; SI physics.
          </h1>
          <p
            className="mt-4 text-base leading-relaxed"
            style={{ color: 'var(--mrk-ink-secondary)' }}
          >
            Because Monorok unifies bit-exact simulation snapshots, a single ray-tracing{' '}
            <code className="font-mono text-xs">TLAS</code>,{' '}
            <code className="font-mono text-xs">SHARC</code> world-space grids, and real-units{' '}
            <code className="font-mono text-xs">PhysicalSubstance</code> tensors in one clean
            codebase, subsystems compose naturally—unlocking {MONOROK_PRIMITIVES.length} first-class
            engine primitives with zero external middleware. Primitives #01–#65 ship standalone
            runnable Safe Rust examples in{' '}
            <a
              href={PRIMITIVE_EXAMPLES_REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="font-mono text-xs font-semibold text-[var(--mrk-accent)] hover:underline"
            >
              SamKeightley/monorok-examples
            </a>
            .
          </p>
        </div>

        {/* Filter Controls */}
        <div className="mt-8 flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => setDomainFilter('all')}
              className={`rounded-md border px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                domainFilter === 'all' ? 'mrk-btn-primary' : ''
              }`}
              style={{
                borderColor: domainFilter === 'all' ? 'var(--mrk-brand-light)' : 'var(--mrk-border)',
                backgroundColor:
                  domainFilter === 'all' ? undefined : 'var(--mrk-surface)',
                color:
                  domainFilter === 'all'
                    ? 'var(--mrk-accent-contrast)'
                    : 'var(--mrk-ink-secondary)',
              }}
            >
              All Domains ({MONOROK_PRIMITIVES.length})
            </button>
            {(Object.keys(PRIMITIVE_DOMAINS) as PrimitiveDomainId[]).map((dom) => {
              const isSelected = domainFilter === dom;
              return (
                <button
                  key={dom}
                  type="button"
                  onClick={() => setDomainFilter(dom)}
                  className={`rounded-md border px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                    isSelected ? 'mrk-btn-primary' : ''
                  }`}
                  style={{
                    borderColor: isSelected ? 'var(--mrk-brand-light)' : 'var(--mrk-border)',
                    backgroundColor: isSelected ? undefined : 'var(--mrk-surface)',
                    color: isSelected ? 'var(--mrk-accent-contrast)' : 'var(--mrk-ink-secondary)',
                  }}
                >
                  {PRIMITIVE_DOMAINS[dom].short}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <select
              aria-label="Filter by release wave"
              value={waveFilter}
              onChange={(e) =>
                setWaveFilter(
                  e.target.value as
                    | 'all'
                    | 'v14.0'
                    | 'v15.0'
                    | 'v16.0'
                    | 'v17.0'
                    | 'v18.0'
                    | 'v19.0'
                    | 'v20.0'
                    | 'v21.0',
                )
              }
              className="rounded-md border px-3 py-1.5 font-mono text-xs"
              style={{
                borderColor: 'var(--mrk-border-strong)',
                backgroundColor: 'var(--mrk-surface)',
                color: 'var(--mrk-ink)',
              }}
            >
              <option value="all">All Waves (v14–v21)</option>
              <option value="v21.0">v21.0 (Ballistics &amp; Weather · 8)</option>
              <option value="v20.0">v20.0 (Space Wave · 12)</option>
              <option value="v19.0">v19.0 (Horizon 6 · 12)</option>
              <option value="v18.0">v18.0 (Horizon 5 · 12)</option>
              <option value="v17.0">v17.0 (Horizon 4 · 8)</option>
              <option value="v16.0">v16.0 (Horizon 3 · 8)</option>
              <option value="v15.0">v15.0 (Horizon 2 · 8)</option>
              <option value="v14.0">v14.0 (Horizon 1 · 5)</option>
            </select>

            <div className="relative">
              <Search
                className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2"
                style={{ color: 'var(--mrk-muted)' }}
                aria-hidden="true"
              />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter by name, type, or SPEC ID..."
                className="w-64 rounded-md border py-1.5 pr-3 pl-8 text-xs focus:outline-2 focus:outline-[var(--mrk-accent)]"
                style={{
                  borderColor: 'var(--mrk-border-strong)',
                  backgroundColor: 'var(--mrk-surface)',
                  color: 'var(--mrk-ink)',
                }}
              />
            </div>
          </div>
        </div>

        {/* Master-Detail Split */}
        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-start">
          {/* Left Catalog List */}
          <div
            className="mrk-card max-h-[680px] overflow-y-auto divide-y lg:col-span-5"
            style={{ borderColor: 'var(--mrk-border)' }}
          >
            {filtered.length === 0 ? (
              <div className="p-6 text-sm" style={{ color: 'var(--mrk-muted)' }}>
                No primitives match &ldquo;{query}&rdquo;. Try clearing the search or domain filter.
              </div>
            ) : (
              filtered.map((item) => {
                const isSelected = active.id === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setSelectedId(item.id)}
                    className="w-full px-4 py-3.5 text-left transition-colors cursor-pointer"
                    style={{
                      backgroundColor: isSelected ? 'var(--mrk-accent-soft)' : 'transparent',
                      borderColor: 'var(--mrk-border)',
                    }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-semibold text-[var(--mrk-accent)]">
                        #{String(item.number).padStart(2, '0')} · {item.specIds}
                      </span>
                      <span
                        className="rounded border px-1.5 py-0.5 font-mono text-[10px]"
                        style={{
                          borderColor: 'var(--mrk-border)',
                          color: 'var(--mrk-muted)',
                        }}
                      >
                        {item.releaseWave}
                      </span>
                    </div>
                    <p className="mt-1 font-display text-sm font-bold text-[var(--mrk-ink)]">
                      {item.title}
                    </p>
                    <p
                      className="mt-0.5 truncate font-mono text-[11px]"
                      style={{ color: 'var(--mrk-muted)' }}
                    >
                      {item.rustSymbol}
                    </p>
                  </button>
                );
              })
            )}
          </div>

          {/* Right Inspector Detail */}
          <div className="mrk-card p-6 lg:col-span-7 lg:sticky lg:top-22 lg:p-8">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span
                className="mrk-pill font-mono"
                style={{
                  backgroundColor: 'var(--mrk-teal-soft)',
                  color: 'var(--mrk-teal)',
                }}
              >
                {PRIMITIVE_DOMAINS[active.domain].label}
              </span>
              <span className="font-mono text-xs" style={{ color: 'var(--mrk-gold)' }}>
                {active.crateName} · {active.specIds} · {active.releaseWave}
              </span>
            </div>

            <h2 className="mt-4 font-display text-2xl font-bold text-[var(--mrk-ink)] sm:text-3xl">
              {active.title}
            </h2>
            <p className="mt-1 font-mono text-xs" style={{ color: 'var(--mrk-accent)' }}>
              {active.rustSymbol}
            </p>

            <p
              className="mt-4 text-sm sm:text-base leading-relaxed"
              style={{ color: 'var(--mrk-ink-secondary)' }}
            >
              {active.summary}
            </p>

            <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div className="mrk-card-subtle p-4">
                <h3 className="font-display text-xs font-bold uppercase tracking-wider text-[var(--mrk-ink)]">
                  Gameplay &amp; Engineering Value
                </h3>
                <p
                  className="mt-1.5 text-xs leading-relaxed"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  {active.whyItMatters}
                </p>
              </div>

              <div className="mrk-card-subtle p-4">
                <h3 className="font-display text-xs font-bold uppercase tracking-wider text-[var(--mrk-ink)]">
                  Governing Law &amp; Mechanism
                </h3>
                <p
                  className="mt-1.5 text-xs leading-relaxed"
                  style={{ color: 'var(--mrk-ink-secondary)' }}
                >
                  {active.mechanism}
                </p>
              </div>
            </div>

            <div className="mt-6">
              <h3 className="mb-2 font-display text-xs font-bold uppercase tracking-wider text-[var(--mrk-ink)]">
                Safe Rust API Usage
              </h3>
              <CodeBlock
                code={active.exampleCode}
                language="rust"
                filename={`${active.crateName}`}
                compact
              />
            </div>

            <div className="mt-6 rounded-lg border p-4" style={{ borderColor: 'var(--mrk-border-strong)', backgroundColor: 'var(--mrk-bg-elevated)' }}>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Terminal className="h-4 w-4 text-[var(--mrk-gold)]" aria-hidden="true" />
                  <h3 className="font-display text-xs font-bold uppercase tracking-wider text-[var(--mrk-ink)]">
                    Runnable Standalone Example
                  </h3>
                </div>
                <a
                  href={activeExample.githubFileUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono text-xs font-semibold text-[var(--mrk-accent)] hover:underline"
                >
                  <span>{activeExample.sourcePath}</span>
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
              </div>
              <p className="mt-1.5 text-xs" style={{ color: 'var(--mrk-muted)' }}>
                Clone <code className="font-mono">SamKeightley/monorok-examples</code> to explore the 3D acoustic lab with 360° Walk / Free-Fly camera, live Weather &amp; Art-Style controls, 512×512 PBR normal maps, and 3D WASAPI spatial sound—or verify invariants headlessly (<code className="font-mono">-- --headless</code>):
              </p>
              <div className="mt-2.5">
                <CodeBlock
                  code={`${activeExample.runCommand}\n# Headless deterministic verification (< 20 ms):\n${activeExample.runCommand} -- --headless`}
                  language="bash"
                  filename="monorok-examples"
                  compact
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
