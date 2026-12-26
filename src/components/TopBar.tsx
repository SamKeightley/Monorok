import { useState } from 'react';
import {
  ArrowUpRight,
  BookOpen,
  Cpu,
  FlaskConical,
  Menu,
  Moon,
  Scale,
  Search,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import { BrandMark } from './BrandMark';
import { MONOROK_PRIMITIVES } from '../engine/primitivesCatalog';
import { buildHashHref, SitePageId } from '../engine/siteNavigation';

export type ThemeMode = 'obsidian' | 'paper';

interface TopBarProps {
  activePage: SitePageId;
  onNavigate: (page: SitePageId, subSlug?: string) => void;
  onOpenSearch: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

const PRIMARY_NAV: { id: SitePageId; label: string; icon: typeof Sparkles }[] = [
  { id: 'overview', label: 'Overview', icon: Cpu },
  { id: 'docs', label: 'Developer Docs', icon: BookOpen },
  { id: 'primitives', label: `${MONOROK_PRIMITIVES.length} Primitives`, icon: Sparkles },
  { id: 'labs', label: 'Interactive Labs', icon: FlaskConical },
  { id: 'compare', label: 'Compare', icon: Scale },
];

export function TopBar({
  activePage,
  onNavigate,
  onOpenSearch,
  theme,
  onToggleTheme,
}: TopBarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header
      className="sticky top-0 z-40 border-b backdrop-blur-md transition-colors"
      style={{
        borderColor: 'var(--mrk-border)',
        backgroundColor:
          theme === 'obsidian' ? 'rgba(8, 9, 12, 0.90)' : 'rgba(246, 244, 239, 0.92)',
      }}
    >
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-4 focus:z-50 focus:rounded-md focus:bg-[#E85D2A] focus:px-3 focus:py-2 focus:text-xs focus:font-semibold focus:text-white"
      >
        Skip to main content
      </a>

      <div className="mx-auto flex h-16 max-w-[1400px] items-center justify-between gap-4 px-5 lg:px-8">
        {/* Brand Identity */}
        <div className="flex items-center gap-3 shrink-0">
          <a
            href={buildHashHref('overview')}
            onClick={(e) => {
              e.preventDefault();
              onNavigate('overview');
            }}
            className="inline-flex items-center gap-2.5 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#E85D2A]"
          >
            <BrandMark className="h-8 w-8 shrink-0" />
            <span className="font-display text-lg font-bold tracking-tight text-[var(--mrk-ink)]">
              Monorok
            </span>
          </a>
          <span
            className="hidden sm:inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums"
            style={{
              borderColor: 'var(--mrk-border-strong)',
              backgroundColor: 'var(--mrk-surface)',
              color: 'var(--mrk-gold)',
            }}
          >
            v0.21.0
          </span>
        </div>

        {/* Primary Desktop Navigation */}
        <nav
          aria-label="Primary navigation"
          className="hidden lg:flex items-center gap-1 rounded-lg border p-1"
          style={{
            borderColor: 'var(--mrk-border)',
            backgroundColor: 'var(--mrk-bg-elevated)',
          }}
        >
          {PRIMARY_NAV.map((item) => {
            const active = activePage === item.id;
            return (
              <a
                key={item.id}
                href={buildHashHref(item.id)}
                aria-current={active ? 'page' : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  onNavigate(item.id);
                }}
                className="rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap"
                style={{
                  backgroundColor: active ? 'var(--mrk-accent)' : 'transparent',
                  color: active ? 'var(--mrk-accent-contrast)' : 'var(--mrk-muted)',
                }}
              >
                {item.label}
              </a>
            );
          })}
        </nav>

        {/* Actions: Instant Search, Theme Switcher, Rustdoc & GitHub */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenSearch}
            aria-label="Search documentation, primitives, and crates"
            className="inline-flex items-center gap-2 rounded-md border px-2.5 py-1.5 text-xs transition-colors cursor-pointer"
            style={{
              borderColor: 'var(--mrk-border-strong)',
              backgroundColor: 'var(--mrk-surface)',
              color: 'var(--mrk-muted)',
            }}
          >
            <Search className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">Search docs...</span>
            <kbd
              className="hidden md:inline-block rounded border px-1.5 py-0.5 font-mono text-[10px]"
              style={{ borderColor: 'var(--mrk-border)', color: 'var(--mrk-ink-secondary)' }}
            >
              Ctrl K
            </kbd>
          </button>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={
              theme === 'obsidian'
                ? 'Switch to warm archival paper light theme'
                : 'Switch to obsidian basalt dark theme'
            }
            title={theme === 'obsidian' ? 'Archival Paper Light Mode' : 'Obsidian Basalt Dark Mode'}
            className="inline-flex items-center justify-center rounded-md border p-2 transition-colors cursor-pointer"
            style={{
              borderColor: 'var(--mrk-border)',
              backgroundColor: 'var(--mrk-surface)',
              color: 'var(--mrk-ink-secondary)',
            }}
          >
            {theme === 'obsidian' ? (
              <Sun className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Moon className="h-4 w-4" aria-hidden="true" />
            )}
          </button>

          <a
            href="./rustdoc/monorok/index.html"
            className="hidden xl:inline-flex items-center gap-1 rounded-md border px-2.5 py-1.5 font-mono text-xs font-medium transition-colors"
            style={{
              borderColor: 'var(--mrk-border)',
              backgroundColor: 'var(--mrk-surface)',
              color: 'var(--mrk-ink-secondary)',
            }}
          >
            <span>API (rustdoc)</span>
            <ArrowUpRight className="h-3.5 w-3.5 opacity-75" aria-hidden="true" />
          </a>

          <a
            href="https://github.com/SamKeightley/monorok"
            target="_blank"
            rel="noreferrer"
            className="hidden sm:inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors"
            style={{
              backgroundColor: 'var(--mrk-accent)',
              color: 'var(--mrk-accent-contrast)',
            }}
          >
            <span>GitHub</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>

          <button
            type="button"
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((prev) => !prev)}
            className="inline-flex lg:hidden items-center justify-center rounded-md border p-2 cursor-pointer"
            style={{
              borderColor: 'var(--mrk-border)',
              color: 'var(--mrk-ink)',
            }}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <nav
          aria-label="Mobile navigation"
          className="lg:hidden border-t px-5 py-4"
          style={{
            borderColor: 'var(--mrk-border)',
            backgroundColor: 'var(--mrk-surface)',
          }}
        >
          <div className="flex flex-col gap-1.5">
            {PRIMARY_NAV.map((item) => {
              const Icon = item.icon;
              const active = activePage === item.id;
              return (
                <a
                  key={item.id}
                  href={buildHashHref(item.id)}
                  onClick={(e) => {
                    e.preventDefault();
                    setMobileOpen(false);
                    onNavigate(item.id);
                  }}
                  className="flex items-center gap-2.5 rounded-md px-3 py-2.5 text-sm font-semibold"
                  style={{
                    backgroundColor: active ? 'var(--mrk-accent-soft)' : 'transparent',
                    color: active ? 'var(--mrk-accent)' : 'var(--mrk-ink)',
                  }}
                >
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  <span>{item.label}</span>
                </a>
              );
            })}
            <div
              className="mt-2 flex flex-wrap items-center gap-3 border-t pt-3 text-xs"
              style={{ borderColor: 'var(--mrk-border)' }}
            >
              <a
                href="./rustdoc/monorok/index.html"
                className="inline-flex items-center gap-1 font-mono font-medium"
                style={{ color: 'var(--mrk-ink-secondary)' }}
              >
                <span>29-Crate Rustdoc API</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
              <a
                href="https://github.com/SamKeightley/monorok"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-medium"
                style={{ color: 'var(--mrk-accent)' }}
              >
                <span>github.com/SamKeightley/monorok</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>
          </div>
        </nav>
      )}
    </header>
  );
}
