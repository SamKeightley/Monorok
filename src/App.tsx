/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { TopBar, ThemeMode } from './components/TopBar';
import { OverviewPage } from './components/OverviewPage';
import { Footer } from './components/Footer';
import { ErrorBoundary } from './components/ErrorBoundary';
import { RouteSkeleton } from './components/RouteSkeleton';
import {
  buildHashHref,
  parseHashRoute,
  SitePageId,
  SiteRoute,
} from './engine/siteNavigation';

const DeveloperDocsPage = lazy(() =>
  import('./components/DeveloperDocsPage').then((m) => ({ default: m.DeveloperDocsPage })),
);
const PrimitivesPage = lazy(() =>
  import('./components/PrimitivesPage').then((m) => ({ default: m.PrimitivesPage })),
);
const InteractiveLabsPage = lazy(() =>
  import('./components/InteractiveLabsPage').then((m) => ({ default: m.InteractiveLabsPage })),
);
const ComparePage = lazy(() =>
  import('./components/ComparePage').then((m) => ({ default: m.ComparePage })),
);
const SearchModal = lazy(() =>
  import('./components/SearchModal').then((m) => ({ default: m.SearchModal })),
);

const ROUTE_TITLES: Record<SitePageId, string> = {
  overview: 'Monorok Engine — Deterministic Safe Rust Game Engine (v0.21.0)',
  docs: 'Developer Documentation — Monorok Engine (v0.21.0)',
  primitives: '73 First-Principles Primitives — Monorok Engine (v0.21.0)',
  labs: 'Interactive Engine Labs — Monorok Engine (v0.21.0)',
  compare: 'Engine Comparison — Monorok Engine (v0.21.0)',
};

export default function App() {
  const [route, setRoute] = useState<SiteRoute>(() =>
    parseHashRoute(typeof window !== 'undefined' ? window.location.hash : ''),
  );
  const [searchOpen, setSearchOpen] = useState(false);
  const [theme, setTheme] = useState<ThemeMode>(() => {
    if (typeof window !== 'undefined') {
      const saved = window.localStorage.getItem('monorok-theme');
      if (saved === 'paper' || saved === 'obsidian') return saved;
    }
    return 'obsidian';
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute('content', theme === 'obsidian' ? '#094D8E' : '#F7F5F0');
    }
    try {
      window.localStorage.setItem('monorok-theme', theme);
    } catch {
      // Ignore storage restrictions
    }
  }, [theme]);

  useEffect(() => {
    document.title = ROUTE_TITLES[route.page];
  }, [route.page]);

  useEffect(() => {
    const onHashChange = () => {
      setRoute(parseHashRoute(window.location.hash));
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onGlobalKey);
    return () => window.removeEventListener('keydown', onGlobalKey);
  }, []);

  const navigate = useCallback((page: SitePageId, subSlug?: string) => {
    const nextHref = buildHashHref(page, subSlug);
    if (window.location.hash !== nextHref) {
      window.location.hash = nextHref;
    } else {
      setRoute(parseHashRoute(nextHref));
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'obsidian' ? 'paper' : 'obsidian'));
  }, []);

  const routeKey = `${route.page}:${route.docSlug ?? ''}:${route.labId ?? ''}`;

  return (
    <div className="min-h-screen flex flex-col">
      <TopBar
        activePage={route.page}
        onNavigate={navigate}
        onOpenSearch={() => setSearchOpen(true)}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      <main id="main-content" className="flex-1">
        <ErrorBoundary
          key={routeKey}
          sectionLabel={`the ${route.page} page`}
          onResetToHome={() => navigate('overview')}
        >
          <Suspense fallback={<RouteSkeleton />}>
            {route.page === 'overview' && <OverviewPage onNavigate={navigate} />}
            {route.page === 'docs' && (
              <DeveloperDocsPage
                activeSlug={route.docSlug || 'introduction'}
                onNavigate={navigate}
              />
            )}
            {route.page === 'primitives' && (
              <PrimitivesPage key={route.docSlug || 'default'} initialPrimitiveId={route.docSlug} />
            )}
            {route.page === 'labs' && (
              <InteractiveLabsPage key={route.labId || 'renderer'} initialLab={route.labId} />
            )}
            {route.page === 'compare' && <ComparePage onNavigate={navigate} />}
          </Suspense>
        </ErrorBoundary>
      </main>

      <Footer onNavigate={navigate} />

      {searchOpen && (
        <Suspense fallback={null}>
          <SearchModal
            open={searchOpen}
            onClose={() => setSearchOpen(false)}
            onNavigate={navigate}
          />
        </Suspense>
      )}
    </div>
  );
}
