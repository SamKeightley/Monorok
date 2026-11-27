/**
 * Loads the actual committed Rust workspace files (`/Cargo.toml`, `/README.md`,
 * `/crates/**`, `/games/**`) directly from the repository via Vite `?raw` globbing.
 */

export interface RepoFileEntry {
  /** Repository-relative path without leading `/`, e.g. `crates/monorok-ecs/src/lib.rs` */
  path: string;
  /** Group label such as `Workspace Root`, `monorok-ecs`, or `game-bastion` */
  group: string;
  /** File extension (`rs` | `toml` | `md`) */
  kind: 'rs' | 'toml' | 'md';
  /** Safety classification inferred from crate attributes */
  safetyTag: 'forbid(unsafe_code)' | 'Audited HAL' | 'Manifest' | 'Docs';
  /** Number of lines in file */
  lineCount: number;
  /** Raw UTF-8 text content from disk */
  content: string;
}

const AUDITED_HAL_GROUPS = new Set([
  'monorok-rhi-dx12',
  'monorok-rhi-vk',
  'monorok-rhi-metal',
  'monorok-platform',
]);

const rawModules = import.meta.glob<string>(
  [
    '/Cargo.toml',
    '/README.md',
    '/crates/**/*.toml',
    '/crates/**/*.rs',
    '/examples/**/*.toml',
    '/examples/**/*.rs',
    '/games/**/*.toml',
    '/games/**/*.rs',
  ],
  { query: '?raw', import: 'default', eager: true },
);

function classifyGroup(relPath: string): string {
  const parts = relPath.split('/');
  if (parts.length >= 2 && (parts[0] === 'crates' || parts[0] === 'games')) {
    return parts[1];
  }
  if (parts[0] === 'examples') {
    return 'monorok-examples';
  }
  return 'Workspace Root';
}

function classifyKind(relPath: string): 'rs' | 'toml' | 'md' {
  if (relPath.endsWith('.rs')) return 'rs';
  if (relPath.endsWith('.toml')) return 'toml';
  return 'md';
}

function classifySafety(
  kind: 'rs' | 'toml' | 'md',
  group: string,
  content: string,
): RepoFileEntry['safetyTag'] {
  if (kind === 'toml') return 'Manifest';
  if (kind === 'md') return 'Docs';
  if (content.includes('#![forbid(unsafe_code)]') || !AUDITED_HAL_GROUPS.has(group)) {
    return 'forbid(unsafe_code)';
  }
  return 'Audited HAL';
}

function sortOrderKey(relPath: string): string {
  if (relPath === 'Cargo.toml') return '00_Cargo.toml';
  if (relPath === 'README.md') return '01_README.md';
  if (relPath.startsWith('crates/')) return `10_${relPath}`;
  if (relPath.startsWith('examples/')) return `15_${relPath}`;
  if (relPath.startsWith('games/')) return `20_${relPath}`;
  return `30_${relPath}`;
}

export const COMMITTED_RUST_REPO_FILES: RepoFileEntry[] = Object.entries(rawModules)
  .map(([vitePath, content]) => {
    const path = vitePath.replace(/^\/+/, '');
    const kind = classifyKind(path);
    const group = classifyGroup(path);
    const lineCount = content.replace(/\n$/, '').split('\n').length;
    return {
      path,
      group,
      kind,
      safetyTag: classifySafety(kind, group, content),
      lineCount,
      content,
    };
  })
  .sort((a, b) => sortOrderKey(a.path).localeCompare(sortOrderKey(b.path)));
