import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const REPO_ROOT = process.cwd();

function readText(relPath: string): string {
  return fs.readFileSync(path.join(REPO_ROOT, relPath), 'utf8');
}

test('index.html and public/ satisfy technical SEO, social preview, and security metadata standards', () => {
  const html = readText('index.html');
  assert.match(html, /<link\s+rel="canonical"\s+href="https:\/\/samkeightley\.github\.io\/monorok\/"/);
  assert.match(html, /<meta\s+name="referrer"\s+content="strict-origin-when-cross-origin"/);
  assert.match(html, /<meta\s+name="theme-color"/);
  assert.match(html, /property="og:url"/);
  assert.match(html, /property="og:image"/);
  assert.match(html, /name="twitter:image"/);

  const ldMatch = html.match(/<script\s+type="application\/ld\+json">([\s\S]*?)<\/script>/);
  assert.ok(ldMatch, 'Missing JSON-LD structured data block in index.html');
  const parsed = JSON.parse(ldMatch[1]);
  assert.equal(parsed['@type'], 'SoftwareApplication');
  assert.equal(parsed.name, 'Monorok Engine');

  for (const rel of ['public/robots.txt', 'public/sitemap.xml', 'public/404.html', 'public/og-monolith.jpg']) {
    const abs = path.join(REPO_ROOT, rel);
    assert.equal(fs.existsSync(abs), true, `Missing required public asset: ${rel}`);
    assert.ok(fs.statSync(abs).size > 0, `Empty public asset: ${rel}`);
  }

  const viteCfg = readText('vite.config.ts');
  assert.ok(viteCfg.includes('Content-Security-Policy'), 'vite.config.ts must inject production CSP');
  assert.ok(viteCfg.includes('manualChunks'), 'vite.config.ts must configure bundle chunk splitting');
});

test('App.tsx enforces route-level React.lazy splitting, Suspense, ErrorBoundary, and dynamic titles', () => {
  const app = readText('src/App.tsx');
  const lazyMatches = app.match(/\blazy\(/g) ?? [];
  assert.ok(lazyMatches.length >= 4, `Expected >= 4 lazy routes in App.tsx, found ${lazyMatches.length}`);
  assert.ok(app.includes('<Suspense'), 'App.tsx must wrap lazy routes in <Suspense>');
  assert.ok(app.includes('<ErrorBoundary'), 'App.tsx must guard routes with <ErrorBoundary>');
  assert.ok(app.includes('document.title ='), 'App.tsx must update document.title per route');
});

test('SearchModal implements WCAG 2.2 keyboard navigation, focus trap, and dialog semantics', () => {
  const sm = readText('src/components/SearchModal.tsx');
  assert.ok(sm.includes('role="dialog"'), 'SearchModal must set role="dialog"');
  assert.ok(sm.includes('aria-modal="true"'), 'SearchModal must set aria-modal="true"');
  assert.ok(sm.includes("e.key === 'ArrowDown'"), 'SearchModal must support ArrowDown navigation');
  assert.ok(sm.includes("e.key === 'ArrowUp'"), 'SearchModal must support ArrowUp navigation');
  assert.ok(sm.includes("e.key === 'Tab'"), 'SearchModal must trap Tab focus');
  assert.ok(sm.includes('aria-live="polite"'), 'SearchModal must announce search result count');
});

test('All React components respect the 800-LOC modularity cap and explicit image dimensions', () => {
  const compDir = path.join(REPO_ROOT, 'src/components');
  const files = fs.readdirSync(compDir).filter((f) => f.endsWith('.tsx'));
  assert.ok(files.length > 0);

  for (const file of files) {
    const src = readText(path.join('src/components', file));
    const lines = src.split('\n').length;
    assert.ok(
      lines <= 800,
      `Component src/components/${file} has ${lines} lines (Interlinked ui-engineering cap <= 800)`,
    );

    const imgTags = src.match(/<img\b[\s\S]*?\/>/g) ?? [];
    for (const tag of imgTags) {
      assert.ok(/\balt=/.test(tag), `<img> missing alt in ${file}`);
      assert.ok(/\bwidth=/.test(tag) && /\bheight=/.test(tag), `<img> missing width/height (CLS risk) in ${file}`);
    }
  }
});

test('Showcase WebP assets are compact and siteStats matches primitive catalog count', () => {
  const imgDir = path.join(REPO_ROOT, 'src/assets/images');
  for (const base of [
    'showcase_basalt_canyon',
    'showcase_cathedral_rtgi',
    'showcase_foundry_pbr',
    'showcase_monolith_twilight',
  ]) {
    const webpPath = path.join(imgDir, `${base}.webp`);
    assert.equal(fs.existsSync(webpPath), true, `Missing WebP variant: ${base}.webp`);
    const bytes = fs.statSync(webpPath).size;
    assert.ok(bytes < 50_000, `${base}.webp is ${bytes} B (expected < 50 KB)`);
  }

  const statsSrc = readText('src/engine/siteStats.ts');
  const countMatch = statsSrc.match(/MONOROK_PRIMITIVE_COUNT\s*=\s*(\d+)/);
  assert.ok(countMatch, 'Missing MONOROK_PRIMITIVE_COUNT in src/engine/siteStats.ts');
  const expectedCount = Number(countMatch[1]);

  const catalogSrc = readText('src/engine/primitivesCatalog.ts');
  const entries = catalogSrc.match(/^\s+id:\s*'[^']+',$/gm) ?? [];
  assert.equal(
    entries.length,
    expectedCount,
    `MONOROK_PRIMITIVE_COUNT (${expectedCount}) drifted from primitivesCatalog.ts (${entries.length})`,
  );
});
