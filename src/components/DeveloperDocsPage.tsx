import { useEffect, useMemo } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Clock,
  Info,
  Lightbulb,
  ShieldCheck,
} from 'lucide-react';
import { DEVELOPER_DOCS, DocChapter } from '../engine/developerDocs';
import { CodeBlock } from './CodeBlock';
import { SitePageId } from '../engine/siteNavigation';

interface DeveloperDocsPageProps {
  activeSlug: string;
  onNavigate: (page: SitePageId, subSlug?: string) => void;
}

const TRACK_ORDER: DocChapter['track'][] = [
  'Getting Started',
  'Core & Graphics',
  'Simulation, Audio & AI',
  'Scripting, Tooling & Migration',
];

export function DeveloperDocsPage({ activeSlug, onNavigate }: DeveloperDocsPageProps) {
  const chapterIndex = useMemo(() => {
    const idx = DEVELOPER_DOCS.findIndex((c) => c.slug === activeSlug);
    return idx >= 0 ? idx : 0;
  }, [activeSlug]);

  const chapter = DEVELOPER_DOCS[chapterIndex];
  const prevChapter = chapterIndex > 0 ? DEVELOPER_DOCS[chapterIndex - 1] : null;
  const nextChapter =
    chapterIndex + 1 < DEVELOPER_DOCS.length ? DEVELOPER_DOCS[chapterIndex + 1] : null;

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, [chapter.slug]);

  return (
    <div className="py-8 lg:py-12">
      <div className="mx-auto max-w-[1400px] px-5 lg:px-8">
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-start">
          {/* LEFT CURRICULUM SIDEBAR */}
          <aside className="lg:col-span-3 lg:sticky lg:top-22 lg:max-h-[calc(100vh-7rem)] lg:overflow-y-auto">
            <div className="mrk-card p-4">
              <div className="mb-3 flex items-center justify-between gap-2 pb-2.5 border-b" style={{ borderColor: 'var(--mrk-border)' }}>
                <span className="inline-flex items-center gap-1.5 font-display text-xs font-bold uppercase tracking-wider text-[var(--mrk-ink)]">
                  <BookOpen className="h-3.5 w-3.5 text-[var(--mrk-accent)]" aria-hidden="true" />
                  Developer Manual
                </span>
                <span className="font-mono text-[10px]" style={{ color: 'var(--mrk-muted)' }}>
                  {DEVELOPER_DOCS.length} Guides
                </span>
              </div>

              <div className="space-y-5">
                {TRACK_ORDER.map((track) => {
                  const items = DEVELOPER_DOCS.filter((c) => c.track === track);
                  return (
                    <div key={track}>
                      <h2
                        className="px-2 font-mono text-[10px] font-semibold uppercase tracking-wider"
                        style={{ color: 'var(--mrk-muted)' }}
                      >
                        {track}
                      </h2>
                      <ul className="mt-1.5 space-y-0.5">
                        {items.map((item) => {
                          const isCurrent = item.slug === chapter.slug;
                          return (
                            <li key={item.slug}>
                              <button
                                type="button"
                                onClick={() => onNavigate('docs', item.slug)}
                                className="w-full rounded-md px-2.5 py-1.5 text-left text-xs font-medium transition-colors cursor-pointer"
                                style={{
                                  backgroundColor: isCurrent
                                    ? 'var(--mrk-accent-soft)'
                                    : 'transparent',
                                  color: isCurrent
                                    ? 'var(--mrk-accent)'
                                    : 'var(--mrk-ink-secondary)',
                                  fontWeight: isCurrent ? 600 : 500,
                                }}
                              >
                                {item.title}
                              </button>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  );
                })}
              </div>
            </div>
          </aside>

          {/* CENTER DOCUMENTATION ARTICLE */}
          <article className="lg:col-span-6 min-w-0">
            <div className="mrk-card p-6 sm:p-8 lg:p-10">
              <div className="flex flex-wrap items-center gap-2.5 text-xs">
                <span
                  className="font-mono font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--mrk-accent)' }}
                >
                  {chapter.track}
                </span>
                <span aria-hidden="true" style={{ color: 'var(--mrk-muted)' }}>
                  ·
                </span>
                <span
                  className="inline-flex items-center gap-1 font-mono"
                  style={{ color: 'var(--mrk-muted)' }}
                >
                  <Clock className="h-3.5 w-3.5" aria-hidden="true" />
                  {chapter.readingTime}
                </span>
              </div>

              <h1 className="mt-3 font-display text-3xl font-bold tracking-tight text-[var(--mrk-ink)] sm:text-4xl">
                {chapter.title}
              </h1>

              <p
                className="mt-3 text-base leading-relaxed"
                style={{ color: 'var(--mrk-ink-secondary)' }}
              >
                {chapter.subtitle}
              </p>

              {/* Crates covered pills */}
              <div
                className="mt-5 flex flex-wrap items-center gap-1.5 border-b pb-6"
                style={{ borderColor: 'var(--mrk-border)' }}
              >
                <span className="mr-1 text-[11px] font-medium" style={{ color: 'var(--mrk-muted)' }}>
                  Crates:
                </span>
                {chapter.cratesCovered.map((crate) => (
                  <a
                    key={crate}
                    href={`./rustdoc/${crate.replace(/-/g, '_')}/index.html`}
                    className="inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[11px] transition-colors hover:border-[var(--mrk-accent)]"
                    style={{
                      borderColor: 'var(--mrk-border)',
                      backgroundColor: 'var(--mrk-bg-elevated)',
                      color: 'var(--mrk-ink-secondary)',
                    }}
                  >
                    <span>{crate}</span>
                    <ArrowUpRight className="h-3 w-3 opacity-70" aria-hidden="true" />
                  </a>
                ))}
              </div>

              {/* Sections */}
              <div className="mt-8 space-y-10">
                {chapter.sections.map((sec) => (
                  <section key={sec.id} id={sec.id} className="scroll-mt-24">
                    <h2 className="font-display text-xl font-bold text-[var(--mrk-ink)] sm:text-2xl">
                      {sec.heading}
                    </h2>

                    <div className="mt-3 space-y-3.5">
                      {sec.paragraphs.map((p, idx) => (
                        <p
                          key={idx}
                          className="text-sm sm:text-[15px] leading-[1.72]"
                          style={{ color: 'var(--mrk-ink-secondary)' }}
                        >
                          {p}
                        </p>
                      ))}
                    </div>

                    {sec.bullets && (
                      <ul
                        className="mt-4 space-y-2.5 pl-4 text-sm leading-relaxed list-disc"
                        style={{ color: 'var(--mrk-ink-secondary)' }}
                      >
                        {sec.bullets.map((b) => (
                          <li key={b}>{b}</li>
                        ))}
                      </ul>
                    )}

                    {sec.callout && (
                      <div
                        className="mt-5 rounded-lg border p-4"
                        style={{
                          borderColor:
                            sec.callout.kind === 'determinism'
                              ? 'rgba(45, 212, 191, 0.35)'
                              : sec.callout.kind === 'tip'
                                ? 'rgba(214, 167, 79, 0.35)'
                                : 'var(--mrk-border-strong)',
                          backgroundColor:
                            sec.callout.kind === 'determinism'
                              ? 'var(--mrk-teal-soft)'
                              : sec.callout.kind === 'tip'
                                ? 'var(--mrk-gold-soft)'
                                : 'var(--mrk-accent-soft)',
                        }}
                      >
                        <div className="flex items-center gap-2 text-xs font-bold text-[var(--mrk-ink)]">
                          {sec.callout.kind === 'determinism' ? (
                            <ShieldCheck className="h-4 w-4 text-[var(--mrk-teal)]" />
                          ) : sec.callout.kind === 'tip' ? (
                            <Lightbulb className="h-4 w-4 text-[var(--mrk-gold)]" />
                          ) : (
                            <Info className="h-4 w-4 text-[var(--mrk-accent)]" />
                          )}
                          <span>{sec.callout.title}</span>
                        </div>
                        <p
                          className="mt-1.5 text-xs sm:text-sm leading-relaxed"
                          style={{ color: 'var(--mrk-ink-secondary)' }}
                        >
                          {sec.callout.body}
                        </p>
                      </div>
                    )}

                    {sec.table && (
                      <div className="mt-5 overflow-x-auto rounded-lg border" style={{ borderColor: 'var(--mrk-border)' }}>
                        <table className="w-full border-collapse text-left text-xs sm:text-sm">
                          <thead>
                            <tr
                              className="border-b"
                              style={{
                                borderColor: 'var(--mrk-border)',
                                backgroundColor: 'var(--mrk-bg-elevated)',
                              }}
                            >
                              {sec.table.headers.map((h) => (
                                <th
                                  key={h}
                                  className="py-2.5 px-3.5 font-display text-xs font-semibold text-[var(--mrk-ink)]"
                                >
                                  {h}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y" style={{ borderColor: 'var(--mrk-border)' }}>
                            {sec.table.rows.map((row, rIdx) => (
                              <tr key={rIdx} style={{ borderColor: 'var(--mrk-border)' }}>
                                {row.map((cell, cIdx) => (
                                  <td
                                    key={cIdx}
                                    className={`py-2.5 px-3.5 align-top ${
                                      cIdx === 0
                                        ? 'font-mono text-xs font-semibold text-[var(--mrk-ink)]'
                                        : ''
                                    }`}
                                    style={
                                      cIdx > 0 ? { color: 'var(--mrk-ink-secondary)' } : undefined
                                    }
                                  >
                                    {cell}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {sec.code && (
                      <div className="mt-5">
                        <CodeBlock
                          code={sec.code.snippet}
                          language={sec.code.language}
                          filename={sec.code.filename}
                        />
                      </div>
                    )}
                  </section>
                ))}
              </div>

              {/* Prev / Next Chapter Pagination */}
              <div
                className="mt-12 grid grid-cols-1 gap-3 border-t pt-6 sm:grid-cols-2"
                style={{ borderColor: 'var(--mrk-border)' }}
              >
                {prevChapter ? (
                  <button
                    type="button"
                    onClick={() => onNavigate('docs', prevChapter.slug)}
                    className="mrk-card-subtle flex flex-col items-start p-4 text-left transition-colors hover:border-[var(--mrk-accent)] cursor-pointer"
                  >
                    <span
                      className="inline-flex items-center gap-1 font-mono text-[11px]"
                      style={{ color: 'var(--mrk-muted)' }}
                    >
                      <ArrowLeft className="h-3 w-3" aria-hidden="true" />
                      Previous Chapter
                    </span>
                    <span className="mt-1 font-display text-sm font-bold text-[var(--mrk-ink)]">
                      {prevChapter.title}
                    </span>
                  </button>
                ) : (
                  <div />
                )}

                {nextChapter ? (
                  <button
                    type="button"
                    onClick={() => onNavigate('docs', nextChapter.slug)}
                    className="mrk-card-subtle flex flex-col items-end p-4 text-right transition-colors hover:border-[var(--mrk-accent)] cursor-pointer"
                  >
                    <span
                      className="inline-flex items-center gap-1 font-mono text-[11px]"
                      style={{ color: 'var(--mrk-muted)' }}
                    >
                      Next Chapter
                      <ArrowRight className="h-3 w-3" aria-hidden="true" />
                    </span>
                    <span className="mt-1 font-display text-sm font-bold text-[var(--mrk-ink)]">
                      {nextChapter.title}
                    </span>
                  </button>
                ) : (
                  <div />
                )}
              </div>
            </div>
          </article>

          {/* RIGHT TABLE OF CONTENTS & QUICK API CARD */}
          <aside className="lg:col-span-3 lg:sticky lg:top-22 space-y-4">
            <div className="mrk-card p-4">
              <h2 className="font-display text-xs font-bold uppercase tracking-wider text-[var(--mrk-ink)]">
                On This Page
              </h2>
              <ul className="mt-3 space-y-2 text-xs">
                {chapter.sections.map((sec) => (
                  <li key={sec.id}>
                    <a
                      href={`#${sec.id}`}
                      onClick={(e) => {
                        e.preventDefault();
                        document.getElementById(sec.id)?.scrollIntoView({ behavior: 'smooth' });
                      }}
                      className="block transition-colors hover:text-[var(--mrk-accent)]"
                      style={{ color: 'var(--mrk-muted)' }}
                    >
                      {sec.heading}
                    </a>
                  </li>
                ))}
              </ul>
            </div>

            <div className="mrk-card-subtle p-4">
              <h3 className="font-display text-xs font-bold text-[var(--mrk-ink)]">
                Full Type-Level API Reference
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed" style={{ color: 'var(--mrk-muted)' }}>
                Browse generated Rustdoc signatures, struct layouts, and doctests across all 28
                Monorok crates.
              </p>
              <a
                href="./rustdoc/monorok/index.html"
                className="mt-3 inline-flex items-center gap-1 font-mono text-xs font-semibold text-[var(--mrk-accent)] hover:underline"
              >
                <span>Open /rustdoc/monorok</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
