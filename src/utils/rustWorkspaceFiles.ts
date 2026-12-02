/**
 * Lazily indexes committed Rust, Slang, TOML, and Markdown files from the repository
 * via Vite `?raw` dynamic imports so the initial page bundle stays tiny (< 90 KB)
 * while allowing instant on-demand source inspection and .zip export.
 */

export type RepoFileKind = 'rs' | 'slang' | 'toml' | 'md';

export interface RepoFileDescriptor {
  /** Repository-relative path without leading `/`, e.g. `crates/monorok-ecs/src/lib.rs` */
  path: string;
  /** Group label such as `Workspace Root`, `monorok-ecs`, `shaders`, or `game-bastion` */
  group: string;
  /** File extension (`rs` | `slang` | `toml` | `md`) */
  kind: RepoFileKind;
  /** Safety classification inferred from crate path */
  safetyTag: 'forbid(unsafe_code)' | 'Audited HAL' | 'Slang Shader' | 'Manifest' | 'Docs';
  /** Lazy raw UTF-8 loader */
  load: () => Promise<string>;
}

const AUDITED_HAL_GROUPS = new Set([
  'monorok-rhi-dx12',
  'monorok-rhi-vk',
  'monorok-rhi-metal',
  'monorok-platform',
]);

const rawLoaders = import.meta.glob<string>(
  [
    '/Cargo.toml',
    '/README.md',
    '/SPEC.md',
    '/DESIGN.md',
    '/shaders/**/*.slang',
    '/crates/**/*.toml',
    '/crates/**/*.rs',
    '/examples/**/*.toml',
    '/examples/**/*.rs',
    '/games/**/*.toml',
    '/games/**/*.rs',
  ],
  { query: '?raw', import: 'default' },
);

function classifyGroup(relPath: string): string {
  const parts = relPath.split('/');
  if (parts.length >= 2 && (parts[0] === 'crates' || parts[0] === 'games')) {
    return parts[1];
  }
  if (parts[0] === 'shaders') {
    return 'shaders (.slang)';
  }
  if (parts[0] === 'examples') {
    return 'monorok-examples';
  }
  return 'Workspace Root';
}

function classifyKind(relPath: string): RepoFileKind {
  if (relPath.endsWith('.rs')) return 'rs';
  if (relPath.endsWith('.slang')) return 'slang';
  if (relPath.endsWith('.toml')) return 'toml';
  return 'md';
}

function classifySafety(kind: RepoFileKind, group: string): RepoFileDescriptor['safetyTag'] {
  if (kind === 'toml') return 'Manifest';
  if (kind === 'md') return 'Docs';
  if (kind === 'slang') return 'Slang Shader';
  if (AUDITED_HAL_GROUPS.has(group)) return 'Audited HAL';
  return 'forbid(unsafe_code)';
}

function sortOrderKey(relPath: string): string {
  if (relPath === 'Cargo.toml') return '00_Cargo.toml';
  if (relPath === 'README.md') return '01_README.md';
  if (relPath === 'SPEC.md') return '02_SPEC.md';
  if (relPath === 'DESIGN.md') return '03_DESIGN.md';
  if (relPath.startsWith('crates/')) return `10_${relPath}`;
  if (relPath.startsWith('shaders/')) return `12_${relPath}`;
  if (relPath.startsWith('examples/')) return `15_${relPath}`;
  if (relPath.startsWith('games/')) return `20_${relPath}`;
  return `30_${relPath}`;
}

export const COMMITTED_REPO_MANIFEST: RepoFileDescriptor[] = Object.entries(rawLoaders)
  .map(([absPath, loader]) => {
    const relPath = absPath.replace(/^\/+/, '');
    const group = classifyGroup(relPath);
    const kind = classifyKind(relPath);
    const safetyTag = classifySafety(kind, group);
    return {
      path: relPath,
      group,
      kind,
      safetyTag,
      load: loader,
    };
  })
  .sort((a, b) => sortOrderKey(a.path).localeCompare(sortOrderKey(b.path)));
