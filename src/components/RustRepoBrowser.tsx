import { useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderGit2, Search } from 'lucide-react';
import { buildZipArchive } from '../engine/zipBuilder';
import { COMMITTED_RUST_REPO_FILES } from '../utils/rustWorkspaceFiles';

type FileKindFilter = 'all' | 'rs' | 'toml';

const GIT_PUSH_SNIPPET = `# Verify all 28 Safe Rust + HAL crates locally (zero external crates required)
cargo test --workspace
cargo run -p game-bastion

# Push workspace to github.com/OctoKeights/Monorok
git init && git add Cargo.toml README.md crates examples games shaders
git commit -m "feat: bootstrap deterministic Monorok Safe Rust engine workspace"
git branch -M main
git remote add origin https://github.com/OctoKeights/Monorok.git
git push -u origin main`;

export function RustRepoBrowser() {
  const [kindFilter, setKindFilter] = useState<FileKindFilter>('all');
  const [query, setQuery] = useState('');
  const [selectedPath, setSelectedPath] = useState<string>('crates/monorok-ecs/src/lib.rs');
  const [copiedFile, setCopiedFile] = useState(false);
  const [copiedCli, setCopiedCli] = useState(false);
  const [lastZipSummary, setLastZipSummary] = useState<string | null>(null);

  const repoStats = useMemo(() => {
    const totalFiles = COMMITTED_RUST_REPO_FILES.length;
    const rustFiles = COMMITTED_RUST_REPO_FILES.filter((f) => f.kind === 'rs').length;
    const totalLines = COMMITTED_RUST_REPO_FILES.reduce((acc, f) => acc + f.lineCount, 0);
    return { totalFiles, rustFiles, totalLines };
  }, []);

  const filteredFiles = useMemo(() => {
    const q = query.trim().toLowerCase();
    return COMMITTED_RUST_REPO_FILES.filter((file) => {
      if (kindFilter === 'rs' && file.kind !== 'rs') return false;
      if (kindFilter === 'toml' && file.kind !== 'toml') return false;
      if (q && !file.path.toLowerCase().includes(q) && !file.group.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [kindFilter, query]);

  const activeFile = useMemo(() => {
    return (
      COMMITTED_RUST_REPO_FILES.find((f) => f.path === selectedPath) ??
      COMMITTED_RUST_REPO_FILES[0]
    );
  }, [selectedPath]);

  const handleCopyActiveFile = async () => {
    if (!activeFile) return;
    try {
      await navigator.clipboard.writeText(activeFile.content);
    } catch {
      // Clipboard may be restricted in headless contexts; still provide UI feedback
    }
    setCopiedFile(true);
    setTimeout(() => setCopiedFile(false), 1800);
  };

  const handleCopyCli = async () => {
    try {
      await navigator.clipboard.writeText(GIT_PUSH_SNIPPET);
    } catch {
      // Clipboard fallback
    }
    setCopiedCli(true);
    setTimeout(() => setCopiedCli(false), 1800);
  };

  const handleDownloadWorkspaceZip = () => {
    const zipBytes = buildZipArchive(
      COMMITTED_RUST_REPO_FILES.map((f) => ({
        path: f.path,
        content: f.content,
      })),
    );
    const blob = new Blob([zipBytes], { type: 'application/zip' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'monorok-rust-workspace.zip';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    const kb = (zipBytes.byteLength / 1024).toFixed(1);
    setLastZipSummary(
      `Exported monorok-rust-workspace.zip (${COMMITTED_RUST_REPO_FILES.length} files · ${kb} KB)`,
    );
  };

  return (
    <div className="mt-8 rounded-lg border border-white/[0.08] bg-[#111216]">
      {/* Top Header Bar */}
      <div className="flex flex-col gap-4 border-b border-white/[0.08] p-6 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2 text-[#F4F4F6]">
            <FolderGit2 className="h-4 w-4 text-[#E85D2A] shrink-0" aria-hidden="true" />
            <h3 className="font-display text-lg font-bold tracking-tight">
              Committed Rust Workspace in Repository Root
            </h3>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-[#9CA3AF]">
            All 28 Cargo crates (<code className="text-[#E5E7EB]">/Cargo.toml</code>,{' '}
            <code className="text-[#E5E7EB]">/crates/*</code>,{' '}
            <code className="text-[#E5E7EB]">/examples</code>, and{' '}
            <code className="text-[#E5E7EB]">/games/game-bastion</code>) live directly on disk in
            this repository with zero external crate dependencies. Sync straight to{' '}
            <code className="text-[#E5E7EB]">OctoKeights/Monorok</code> or download the complete
            Cargo workspace archive.
          </p>
        </div>

        <div className="flex flex-col items-start gap-2 sm:flex-row sm:items-center lg:shrink-0">
          <div className="font-mono text-xs tabular-nums text-[#9CA3AF] sm:mr-2">
            <strong className="text-[#F4F4F6]">{repoStats.totalFiles}</strong> files ·{' '}
            <strong className="text-[#F4F4F6]">{repoStats.rustFiles}</strong> .rs crates ·{' '}
            <strong className="text-[#F4F4F6]">{repoStats.totalLines.toLocaleString()}</strong> LOC
          </div>
          <button
            type="button"
            onClick={handleDownloadWorkspaceZip}
            className="inline-flex items-center gap-2 rounded-md bg-[#E85D2A] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#F26C3B] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F4F4F6]"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Download Rust Workspace (.zip)</span>
          </button>
        </div>
      </div>

      {lastZipSummary && (
        <div
          role="status"
          className="border-b border-white/[0.08] bg-[#09090B]/70 px-6 py-2.5 font-mono text-xs tabular-nums text-emerald-400"
        >
          {lastZipSummary}
        </div>
      )}

      {/* Split Explorer: File Tree (Left 4 Cols) + Live Source Viewer (Right 8 Cols) */}
      <div className="grid grid-cols-1 divide-y divide-white/[0.08] lg:grid-cols-12 lg:divide-x lg:divide-y-0">
        {/* Left: Committed File Tree */}
        <div className="flex flex-col p-5 lg:col-span-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              role="group"
              aria-label="Filter repository files by extension"
              className="inline-flex rounded-md border border-white/[0.1] bg-[#09090B] p-0.5"
            >
              {(
                [
                  ['all', `All (${COMMITTED_RUST_REPO_FILES.length})`],
                  ['rs', 'Rust (.rs)'],
                  ['toml', 'Cargo (.toml)'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setKindFilter(id)}
                  aria-pressed={kindFilter === id}
                  className={`rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    kindFilter === id
                      ? 'bg-[#E85D2A] text-[#09090B] font-semibold'
                      : 'text-[#9CA3AF] hover:text-[#F4F4F6]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="relative mt-3">
            <Search
              className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[#6B7280]"
              aria-hidden="true"
            />
            <input
              type="search"
              aria-label="Search committed repository files"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search crates/ or Cargo.toml..."
              className="w-full rounded-md border border-white/15 bg-[#09090B] py-1.5 pr-3 pl-8 font-mono text-xs text-[#F4F4F6] placeholder:text-[#6B7280] focus:border-[#E85D2A] focus:outline-none"
            />
          </div>

          <div className="mt-3 max-h-[440px] overflow-y-auto divide-y divide-white/[0.05] border-y border-white/[0.08]">
            {filteredFiles.length === 0 ? (
              <div className="py-8 text-center text-xs text-[#9CA3AF]">
                <p>No committed files match &ldquo;{query}&rdquo;.</p>
                <button
                  type="button"
                  onClick={() => {
                    setQuery('');
                    setKindFilter('all');
                  }}
                  className="mt-2 font-medium text-[#E85D2A] hover:underline cursor-pointer"
                >
                  Reset File Filter
                </button>
              </div>
            ) : (
              filteredFiles.map((file) => {
                const isSelected = activeFile?.path === file.path;
                return (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => setSelectedPath(file.path)}
                    className={`flex w-full items-center justify-between gap-3 px-2.5 py-2.5 text-left transition-colors cursor-pointer ${
                      isSelected ? 'bg-[#17191F]' : 'hover:bg-white/[0.03]'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <FileCode2
                          className={`h-3.5 w-3.5 shrink-0 ${
                            isSelected ? 'text-[#E85D2A]' : 'text-[#6B7280]'
                          }`}
                          aria-hidden="true"
                        />
                        <span
                          className={`truncate font-mono text-xs ${
                            isSelected ? 'font-semibold text-[#F4F4F6]' : 'text-[#D1D5DB]'
                          }`}
                        >
                          {file.path}
                        </span>
                      </div>
                      <div className="mt-0.5 pl-5 text-[11px] text-[#9CA3AF]">
                        <span>{file.group}</span>
                        <span aria-hidden="true"> · </span>
                        <span
                          className={
                            file.safetyTag === 'forbid(unsafe_code)'
                              ? 'text-emerald-400'
                              : file.safetyTag === 'Audited HAL'
                                ? 'text-amber-400'
                                : 'text-[#9CA3AF]'
                          }
                        >
                          {file.safetyTag}
                        </span>
                      </div>
                    </div>

                    <span className="font-mono text-[11px] tabular-nums text-[#9CA3AF] shrink-0">
                      {file.lineCount}L
                    </span>
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* Right: Active Committed File Source + Git Push Workflow */}
        <div className="flex flex-col justify-between p-5 lg:col-span-8">
          {activeFile && (
            <div>
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-white/[0.08]">
                <div className="min-w-0">
                  <span
                    data-testid="active-repo-filepath"
                    className="font-mono text-xs font-semibold text-[#F4F4F6]"
                  >
                    /{activeFile.path}
                  </span>
                  <span className="ml-3 font-mono text-xs tabular-nums text-[#9CA3AF]">
                    {activeFile.lineCount} lines · {activeFile.safetyTag}
                  </span>
                </div>

                <button
                  type="button"
                  onClick={handleCopyActiveFile}
                  className="inline-flex items-center gap-1.5 rounded-md border border-white/15 bg-[#17191F] px-3 py-1.5 text-xs font-medium text-[#F4F4F6] hover:bg-white/[0.08] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {copiedFile ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                      <span>Copied File</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Copy File</span>
                    </>
                  )}
                </button>
              </div>

              <pre
                data-testid="active-repo-source"
                className="mt-3 max-h-[380px] overflow-auto rounded border border-white/[0.08] bg-[#09090B] p-4 font-mono text-xs leading-relaxed text-[#E5E7EB]"
              >
                <code>{activeFile.content}</code>
              </pre>
            </div>
          )}

          {/* Local Cargo Test & GitHub Push Commands */}
          <div className="mt-5 pt-4 border-t border-white/[0.08]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[#F4F4F6]">
                Verify Locally &amp; Push to github.com/OctoKeights/Monorok
              </span>
              <button
                type="button"
                onClick={handleCopyCli}
                className="inline-flex items-center gap-1.5 rounded-md border border-white/15 bg-[#17191F] px-2.5 py-1 text-xs font-medium text-[#F4F4F6] hover:bg-white/[0.08] whitespace-nowrap shrink-0 cursor-pointer"
              >
                {copiedCli ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                    <span>Copied Commands</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Copy Git Commands</span>
                  </>
                )}
              </button>
            </div>
            <pre className="mt-2 overflow-x-auto rounded border border-white/[0.08] bg-[#09090B] p-3 font-mono text-[11px] leading-relaxed text-[#D1D5DB]">
              <code>{GIT_PUSH_SNIPPET}</code>
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
