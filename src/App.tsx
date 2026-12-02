/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useState } from 'react';
import { TopBar, ThemeMode } from './components/TopBar';
import { OverviewPage } from './components/OverviewPage';
import { DeveloperDocsPage } from './components/DeveloperDocsPage';
import { PrimitivesPage } from './components/PrimitivesPage';
import { InteractiveLabsPage } from './components/InteractiveLabsPage';
import { ComparePage } from './components/ComparePage';
import { SearchModal } from './components/SearchModal';
import { Footer } from './components/Footer';
import {
  buildHashHref,
  parseHashRoute,
  SitePageId,
  SiteRoute,
} from './engine/siteNavigation';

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
    try {
      window.localStorage.setItem('monorok-theme', theme);
    } catch {
      // Ignore storage restrictions
    }
  }, [theme]);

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
      </main>

      <Footer onNavigate={navigate} />

      <SearchModal
        open={searchOpen}
        onClose={() => setSearchOpen(false)}
        onNavigate={navigate}
      />
    </div>
  );
}
