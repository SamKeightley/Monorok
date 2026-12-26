import { KeyboardEvent as ReactKeyboardEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Boxes, Search, Sparkles, X } from 'lucide-react';
import { DEVELOPER_DOCS } from '../engine/developerDocs';
import { MONOROK_PRIMITIVES } from '../engine/primitivesCatalog';
import { MONOROK_CRATES } from '../engine/workspaceGenerator';
import { SitePageId } from '../engine/siteNavigation';

interface SearchModalProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (page: SitePageId, subSlug?: string) => void;
}

interface SearchHit {
  id: string;
  category: 'Doc Guide' | 'Primitive' | 'Crate';
  title: string;
  subtitle: string;
  page: SitePageId;
  subSlug?: string;
}

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function SearchModal({ open, onClose, onNavigate }: SearchModalProps) {
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const previouslyFocusedRef = useRef<HTMLElement | null>(null);
  const optionRefs = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => {
    if (!open) return;
    previouslyFocusedRef.current = document.activeElement as HTMLElement | null;
    setQuery('');
    setActiveIndex(0);
    const frame = window.requestAnimationFrame(() => inputRef.current?.focus());
    return () => {
      window.cancelAnimationFrame(frame);
      previouslyFocusedRef.current?.focus();
    };
  }, [open]);

  const allItems = useMemo<SearchHit[]>(() => {
    const docs: SearchHit[] = DEVELOPER_DOCS.map((c) => ({
      id: `doc-${c.slug}`,
      category: 'Doc Guide',
      title: c.title,
      subtitle: `${c.track} — ${c.subtitle}`,
      page: 'docs',
      subSlug: c.slug,
    }));
    const prims: SearchHit[] = MONOROK_PRIMITIVES.map((p) => ({
      id: `prim-${p.id}`,
      category: 'Primitive',
      title: p.title,
      subtitle: `${p.rustSymbol} (${p.specIds}) — ${p.summary}`,
      page: 'primitives',
      subSlug: p.id,
    }));
    const crates: SearchHit[] = MONOROK_CRATES.map((cr) => ({
      id: `crate-${cr.name}`,
      category: 'Crate',
      title: cr.name,
      subtitle: `${cr.safetyPolicy} — ${cr.responsibility}`,
      page: 'labs',
      subSlug: 'workspace',
    }));
    return [...docs, ...prims, ...crates];
  }, []);

  const results = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return allItems.slice(0, 12);
    return allItems
      .filter(
        (item) =>
          item.title.toLowerCase().includes(q) || item.subtitle.toLowerCase().includes(q),
      )
      .slice(0, 18);
  }, [allItems, query]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    optionRefs.current[activeIndex]?.scrollIntoView({ block: 'nearest' });
  }, [activeIndex]);

  const selectHit = useCallback(
    (hit: SearchHit) => {
      onNavigate(hit.page, hit.subSlug);
      onClose();
    },
    [onNavigate, onClose],
  );

  const handleDialogKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
      return;
    }

    if (e.key === 'ArrowDown' && results.length > 0) {
      e.preventDefault();
      setActiveIndex((prev) => (prev + 1) % results.length);
      return;
    }

    if (e.key === 'ArrowUp' && results.length > 0) {
      e.preventDefault();
      setActiveIndex((prev) => (prev - 1 + results.length) % results.length);
      return;
    }

    if (e.key === 'Home' && results.length > 0) {
      e.preventDefault();
      setActiveIndex(0);
      return;
    }

    if (e.key === 'End' && results.length > 0) {
      e.preventDefault();
      setActiveIndex(results.length - 1);
      return;
    }

    if (e.key === 'Enter' && document.activeElement === inputRef.current && results[activeIndex]) {
      e.preventDefault();
      selectHit(results[activeIndex]);
      return;
    }

    if (e.key === 'Tab' && dialogRef.current) {
      const focusables = Array.from(
        dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
      );
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  };

  if (!open) return null;

  const activeHit = results[activeIndex];

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Search Monorok documentation and primitives"
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/65 p-4 pt-20 backdrop-blur-xs"
      onClick={onClose}
      onKeyDown={handleDialogKeyDown}
    >
      <div
        ref={dialogRef}
        className="mrk-card w-full max-w-2xl overflow-hidden shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center gap-3 border-b px-4 py-3"
          style={{ borderColor: 'var(--mrk-border)' }}
        >
          <Search className="h-4 w-4 shrink-0 text-[var(--mrk-accent)]" aria-hidden="true" />
          <input
            ref={inputRef}
            type="search"
            role="combobox"
            aria-expanded="true"
            aria-controls="monorok-search-results"
            aria-activedescendant={activeHit ? `search-opt-${activeHit.id}` : undefined}
            aria-label="Search guides, APIs, primitives, and crates"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search guides, APIs, 73 Primitives, or 29 crates..."
            className="w-full bg-transparent text-sm text-[var(--mrk-ink)] outline-none placeholder:text-[var(--mrk-muted)]"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close search"
            className="inline-flex h-7 w-7 items-center justify-center rounded text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)] focus-visible:outline-2 focus-visible:outline-[var(--mrk-accent)] cursor-pointer"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="sr-only" aria-live="polite">
          {results.length === 0
            ? `No results for ${query}`
            : `${results.length} matching items available. Use Up and Down arrows to select, Enter to open.`}
        </div>

        <div
          id="monorok-search-results"
          role="listbox"
          aria-label="Search results"
          className="max-h-[420px] overflow-y-auto divide-y"
          style={{ borderColor: 'var(--mrk-border)' }}
        >
          {results.length === 0 ? (
            <div className="p-6 text-center text-sm" style={{ color: 'var(--mrk-muted)' }}>
              <p>No matches found for &ldquo;{query}&rdquo;.</p>
              <button
                type="button"
                onClick={() => {
                  setQuery('');
                  inputRef.current?.focus();
                }}
                className="mt-3 rounded-md border px-3 py-1.5 text-xs font-semibold text-[var(--mrk-accent)] cursor-pointer"
                style={{ borderColor: 'var(--mrk-border-strong)' }}
              >
                Clear search filter
              </button>
            </div>
          ) : (
            results.map((hit, idx) => {
              const isSelected = idx === activeIndex;
              return (
                <button
                  key={hit.id}
                  id={`search-opt-${hit.id}`}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => selectHit(hit)}
                  className="flex w-full items-start gap-3 px-4 py-3 text-left transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-inset focus-visible:outline-[var(--mrk-accent)]"
                  style={{
                    borderColor: 'var(--mrk-border)',
                    backgroundColor: isSelected ? 'var(--mrk-accent-soft)' : 'transparent',
                  }}
                >
                  <span className="mt-0.5 shrink-0 text-[var(--mrk-accent)]" aria-hidden="true">
                    {hit.category === 'Doc Guide' ? (
                      <BookOpen className="h-4 w-4" />
                    ) : hit.category === 'Primitive' ? (
                      <Sparkles className="h-4 w-4 text-[var(--mrk-gold)]" />
                    ) : (
                      <Boxes className="h-4 w-4 text-[var(--mrk-teal)]" />
                    )}
                  </span>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-display text-sm font-bold text-[var(--mrk-ink)]">
                        {hit.title}
                      </span>
                      <span
                        className="shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px]"
                        style={{ borderColor: 'var(--mrk-border)', color: 'var(--mrk-muted)' }}
                      >
                        {hit.category}
                      </span>
                    </div>
                    <p
                      className="mt-0.5 line-clamp-1 text-xs"
                      style={{ color: 'var(--mrk-muted)' }}
                    >
                      {hit.subtitle}
                    </p>
                  </div>
                </button>
              );
            })
          )}
        </div>

        <div
          className="flex flex-wrap items-center justify-between gap-2 border-t px-4 py-2 font-mono text-[11px]"
          style={{
            borderColor: 'var(--mrk-border)',
            backgroundColor: 'var(--mrk-bg-elevated)',
            color: 'var(--mrk-muted)',
          }}
        >
          <span>↑/↓ navigate · Enter open · Esc close</span>
          <span className="tabular-nums">{results.length} shown</span>
        </div>
      </div>
    </div>
  );
}
