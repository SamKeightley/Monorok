import { useEffect, useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderGit2, Loader2, Search } from 'lucide-react';
import { buildZipArchive } from '../engine/zipBuilder';
import { COMMITTED_REPO_MANIFEST, RepoFileKind } from '../utils/rustWorkspaceFiles';

type FileFilterKind = 'all' | RepoFileKind;

export function RustRepoBrowser() {
  const [kindFilter, setKindFilter] = useState<FileFilterKind>('all');
  const [query, setQuery] = useState('');
  const [selectedPath, setSelectedPath] = useState<string>('crates/monorok/src/lib.rs');
  const [activeContent, setActiveContent] = useState<string>('Loading source file...');
  const [loadingFile, setLoadingFile] = useState<boolean>(false);
  const [exportingZip, setExportingZip] = useState<boolean>(false);
  const [copiedFile, setCopiedFile] = useState(false);
  const [lastZipSummary, setLastZipSummary] = useState<string | null>(null);

  const repoStats = useMemo(() => {
    const totalFiles = COMMITTED_REPO_MANIFEST.length;
    const rustFiles = COMMITTED_REPO_MANIFEST.filter((f) => f.kind === 'rs').length;
    const slangFiles = COMMITTED_REPO_MANIFEST.filter((f) => f.kind === 'slang').length;
    return { totalFiles, rustFiles, slangFiles };
  }, []);

  const filteredFiles = useMemo(() => {
    const q = query.trim().toLowerCase();
    return COMMITTED_REPO_MANIFEST.filter((file) => {
      if (kindFilter !== 'all' && file.kind !== kindFilter) return false;
      if (q && !file.path.toLowerCase().includes(q) && !file.group.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [kindFilter, query]);

  const activeEntry = useMemo(() => {
    return (
      COMMITTED_REPO_MANIFEST.find((f) => f.path === selectedPath) ??
      filteredFiles[0] ??
      COMMITTED_REPO_MANIFEST[0]
    );
  }, [selectedPath, filteredFiles]);

  useEffect(() => {
    let cancelled = false;
    if (!activeEntry) return;
    setLoadingFile(true);
    activeEntry
      .load()
      .then((text) => {
        if (!cancelled) {
          setActiveContent(text);
          setLoadingFile(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setActiveContent('// Unable to load raw source chunk.');
          setLoadingFile(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeEntry]);

  const handleCopyActiveFile = async () => {
    try {
      await navigator.clipboard.writeText(activeContent);
    } catch {
      // Ignore clipboard restrictions
    }
    setCopiedFile(true);
    setTimeout(() => setCopiedFile(false), 1800);
  };

  const handleDownloadWorkspaceZip = async () => {
    if (exportingZip) return;
    setExportingZip(true);
    try {
      const loaded = await Promise.all(
        COMMITTED_REPO_MANIFEST.map(async (f) => ({
          path: f.path,
          content: await f.load(),
        })),
      );
      const zipBytes = buildZipArchive(loaded);
      const blob = new Blob([new Uint8Array(zipBytes)], { type: 'application/zip' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'monorok-v0.20.0-workspace.zip';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);

      const kb = (zipBytes.byteLength / 1024).toFixed(1);
      setLastZipSummary(
        `Exported monorok-v0.20.0-workspace.zip (${loaded.length} files · ${kb} KB)`,
      );
    } finally {
      setExportingZip(false);
    }
  };

  const activeLineCount = useMemo(() => activeContent.split('\n').length, [activeContent]);

  return (
    <div className="mt-8 rounded-lg border border-white/[0.08] bg-[#111216] text-[#F4F4F6]">
      <div className="flex flex-col gap-4 border-b border-white/[0.08] p-6 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <FolderGit2 className="h-4 w-4 text-[#E85D2A]" aria-hidden="true" />
            <h3 className="font-display text-lg font-bold text-[#F4F4F6]">
              Live Repository Source Explorer (v0.20.0)
            </h3>
          </div>
          <p className="mt-1 text-xs text-[#9CA3AF]">
            Inspect all {repoStats.totalFiles} committed files ({repoStats.rustFiles} Rust modules,{' '}
            {repoStats.slangFiles} Slang shaders, manifests, and specs) on demand.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={exportingZip}
            onClick={handleDownloadWorkspaceZip}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#E85D2A] px-3.5 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#F26C3B] disabled:opacity-60 transition-colors cursor-pointer"
          >
            {exportingZip ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>{exportingZip ? 'Packaging .zip...' : 'Download Workspace .zip'}</span>
          </button>
        </div>
      </div>

      {lastZipSummary && (
        <div className="border-b border-white/[0.08] bg-[#E85D2A]/10 px-6 py-2.5 font-mono text-xs text-[#F4F4F6]">
          {lastZipSummary}
        </div>
      )}

      {/* Filter Bar */}
      <div className="flex flex-col gap-3 border-b border-white/[0.08] bg-[#0D0F14] px-6 py-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              { id: 'all', label: 'All Files' },
              { id: 'rs', label: 'Rust (.rs)' },
              { id: 'slang', label: 'Slang (.slang)' },
              { id: 'toml', label: 'Cargo (.toml)' },
              { id: 'md', label: 'Specs (.md)' },
            ] as { id: FileFilterKind; label: string }[]
          ).map((tab) => {
            const active = kindFilter === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setKindFilter(tab.id)}
                className={`rounded px-2.5 py-1 text-xs font-semibold transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#E85D2A] text-[#09090B]'
                    : 'text-[#9CA3AF] hover:bg-white/5 hover:text-[#F4F4F6]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="relative">
          <Search
            className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[#9CA3AF]"
            aria-hidden="true"
          />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter file path or crate..."
            className="w-full sm:w-64 rounded border border-white/12 bg-[#111216] py-1.5 pr-3 pl-8 text-xs text-[#F4F4F6] placeholder:text-[#6B7280] focus:outline-2 focus:outline-[#E85D2A]"
          />
        </div>
      </div>

      {/* Split Explorer */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        <div className="max-h-[460px] overflow-y-auto border-b border-white/[0.08] lg:col-span-4 lg:border-r lg:border-b-0 divide-y divide-white/[0.05]">
          {filteredFiles.map((file) => {
            const selected = activeEntry?.path === file.path;
            return (
              <button
                key={file.path}
                type="button"
                onClick={() => setSelectedPath(file.path)}
                className={`flex w-full items-start justify-between gap-2 px-4 py-2.5 text-left text-xs transition-colors cursor-pointer ${
                  selected ? 'bg-[#E85D2A]/15 text-[#F4F4F6]' : 'text-[#D1D5DB] hover:bg-white/[0.03]'
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[#9CA3AF]" aria-hidden="true" />
                    <span className="truncate font-mono text-[11px]">{file.path}</span>
                  </div>
                  <span className="mt-0.5 block text-[10px] text-[#9CA3AF]">{file.group}</span>
                </div>
                <span className="shrink-0 rounded border border-white/10 px-1.5 py-0.5 font-mono text-[10px] text-[#9CA3AF]">
                  {file.safetyTag}
                </span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-col lg:col-span-8 bg-[#09090B]">
          <div className="flex items-center justify-between gap-3 border-b border-white/[0.08] px-4 py-2.5 text-xs">
            <div className="min-w-0">
              <span className="truncate font-mono text-[#F4F4F6]">{activeEntry?.path}</span>
              <span className="ml-2 font-mono text-[11px] text-[#9CA3AF]">
                ({activeLineCount.toLocaleString()} lines)
              </span>
            </div>

            <button
              type="button"
              onClick={handleCopyActiveFile}
              className="inline-flex items-center gap-1 rounded border border-white/12 px-2.5 py-1 font-mono text-[11px] text-[#D1D5DB] hover:bg-white/5 cursor-pointer"
            >
              {copiedFile ? (
                <>
                  <Check className="h-3.5 w-3.5 text-[#2DD4BF]" />
                  <span className="text-[#2DD4BF]">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy File</span>
                </>
              )}
            </button>
          </div>

          <pre className="max-h-[415px] overflow-auto p-4 font-mono text-xs leading-relaxed text-[#E5E7EB]">
            <code>{loadingFile ? '// Loading source chunk...' : activeContent}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
