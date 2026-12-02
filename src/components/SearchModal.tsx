import { useEffect, useMemo, useRef, useState } from 'react';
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

export function SearchModal({ open, onClose, onNavigate }: SearchModalProps) {
  const [query, setQuery] = useState('');
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (open) onClose();
      } else if (e.key === 'Escape' && open) {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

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

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Search Monorok documentation and primitives"
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/65 p-4 pt-20 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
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
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search guides, APIs, 29 primitives, or 28 crates..."
            className="w-full bg-transparent text-sm text-[var(--mrk-ink)] outline-none placeholder:text-[var(--mrk-muted)]"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close search"
            className="rounded p-1 text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-[420px] overflow-y-auto divide-y" style={{ borderColor: 'var(--mrk-border)' }}>
          {results.length === 0 ? (
            <div className="p-6 text-center text-sm" style={{ color: 'var(--mrk-muted)' }}>
              No matches found for &ldquo;{query}&rdquo;.
            </div>
          ) : (
            results.map((hit) => (
              <button
                key={hit.id}
                type="button"
                onClick={() => {
                  onNavigate(hit.page, hit.subSlug);
                  onClose();
                }}
                className="flex w-full items-start gap-3 px-4 py-3 text-left transition-colors hover:bg-[var(--mrk-accent-soft)] cursor-pointer"
                style={{ borderColor: 'var(--mrk-border)' }}
              >
                <span className="mt-0.5 shrink-0 text-[var(--mrk-accent)]">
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
            ))
          )}
        </div>
      </div>
    </div>
  );
}
