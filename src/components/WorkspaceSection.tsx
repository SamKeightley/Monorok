import { FormEvent, useMemo, useState } from 'react';
import { Check, Copy, Download, Plus, Search, X } from 'lucide-react';
import {
  computeSafetyMetrics,
  CrateLayer,
  DEFAULT_WORKSPACE_CONFIG,
  generateCargoWorkspaceToml,
  MONOROK_CRATES,
  validateCrateName,
  WorkspaceConfig,
} from '../engine/workspaceGenerator';
import { RustRepoBrowser } from './RustRepoBrowser';

type CrateFilterId = 'all' | CrateLayer;

export function WorkspaceSection() {
  const [layerFilter, setLayerFilter] = useState<CrateFilterId>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCrateName, setSelectedCrateName] = useState<string>('monorok-render');

  // Workspace Cargo.toml builder state
  const [config, setConfig] = useState<WorkspaceConfig>(DEFAULT_WORKSPACE_CONFIG);
  const [newGameName, setNewGameName] = useState('');
  const [gameNameError, setGameNameError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const safety = useMemo(() => computeSafetyMetrics(MONOROK_CRATES), []);

  const filteredCrates = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return MONOROK_CRATES.filter((c) => {
      if (layerFilter !== 'all' && c.layer !== layerFilter) return false;
      if (
        q &&
        !c.name.toLowerCase().includes(q) &&
        !c.responsibility.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [layerFilter, searchQuery]);

  const selectedCrate =
    MONOROK_CRATES.find((c) => c.name === selectedCrateName) ?? MONOROK_CRATES[0];

  const generatedToml = useMemo(() => generateCargoWorkspaceToml(config), [config]);

  const handleAddGameCrate = (e: FormEvent) => {
    e.preventDefault();
    const res = validateCrateName(newGameName, config.gameCrates);
    if (!res.valid) {
      setGameNameError(res.error);
      return;
    }
    setConfig((prev) => ({
      ...prev,
      gameCrates: [...prev.gameCrates, res.normalized],
    }));
    setNewGameName('');
    setGameNameError(null);
  };

  const handleRemoveGameCrate = (name: string) => {
    setConfig((prev) => ({
      ...prev,
      gameCrates: prev.gameCrates.filter((g) => g !== name),
    }));
  };

  const handleCopyToml = async () => {
    try {
      await navigator.clipboard.writeText(generatedToml);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  const handleDownloadToml = () => {
    const blob = new Blob([generatedToml], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'Cargo.toml';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <section id="workspace" className="py-16 lg:py-24">
      <div className="mx-auto max-w-[1360px] px-6 lg:px-10">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-2xl">
            <h2 className="font-display text-3xl font-bold tracking-tight text-[#F4F4F6] sm:text-4xl">
              05. Safe Rust Repository &amp; Workspace Builder
            </h2>
            <p className="mt-3 text-base leading-relaxed text-[#9CA3AF]">
              Browse and export the actual Safe Rust Cargo workspace committed in this repository,
              audit Monorok&apos;s <code className="text-[#F4F4F6]">unsafe</code> HAL boundary across
              all {safety.totalCrates} engine crates, or customize a multi-game manifest for{' '}
              <code className="text-[#F4F4F6]">SamKeightley/Monorok</code>.
            </p>
          </div>

          <div className="font-mono text-xs tabular-nums text-[#9CA3AF]">
            <strong className="text-[#F4F4F6]">{safety.safeCodePct}%</strong> Safe Rust ·{' '}
            <strong className="text-[#F4F4F6]">{safety.unsafeLines.toLocaleString()}</strong>{' '}
            audited HAL lines of {safety.totalLoc.toLocaleString()} LOC
          </div>
        </div>

        {/* Committed Rust Workspace Explorer & .zip Exporter */}
        <RustRepoBrowser />

        {/* Part A: Interactive Crate Safety Boundary Audit */}
        <div className="mt-10 grid grid-cols-1 gap-8 lg:grid-cols-12">
          <div className="rounded-lg border border-white/[0.08] bg-[#111216] p-6 lg:col-span-7">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div
                role="group"
                aria-label="Filter crates by safety layer"
                className="inline-flex flex-wrap rounded-md border border-white/[0.1] bg-[#09090B] p-0.5"
              >
                {(
                  [
                    ['all', `All (${MONOROK_CRATES.length})`],
                    ['safe_core', 'Safe Core'],
                    ['unsafe_hal', 'Unsafe HAL'],
                    ['tooling', 'Tooling'],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setLayerFilter(id)}
                    aria-pressed={layerFilter === id}
                    className={`rounded px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      layerFilter === id
                        ? 'bg-[#E85D2A] text-[#09090B] font-semibold'
                        : 'text-[#9CA3AF] hover:text-[#F4F4F6]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="relative">
                <Search
                  className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[#6B7280]"
                  aria-hidden="true"
                />
                <input
                  type="search"
                  aria-label="Search engine crates"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Filter crates..."
                  className="w-full rounded-md border border-white/15 bg-[#09090B] py-1.5 pr-3 pl-8 text-xs text-[#F4F4F6] placeholder:text-[#6B7280] focus:border-[#E85D2A] focus:outline-none sm:w-48"
                />
              </div>
            </div>

            <div className="mt-5 divide-y divide-white/[0.06] border-y border-white/[0.08]">
              {filteredCrates.length === 0 ? (
                <div className="py-8 text-center text-xs text-[#9CA3AF]">
                  No crates match &ldquo;{searchQuery}&rdquo;. Clear the filter to view all modules.
                </div>
              ) : (
                filteredCrates.map((crate) => {
                  const selected = crate.name === selectedCrate.name;
                  const isSafe = crate.safetyPolicy === '#![forbid(unsafe_code)]';
                  return (
                    <button
                      key={crate.name}
                      type="button"
                      onClick={() => setSelectedCrateName(crate.name)}
                      className={`flex w-full items-center justify-between gap-4 px-3 py-3 text-left transition-colors cursor-pointer ${
                        selected ? 'bg-[#17191F]' : 'hover:bg-white/[0.02]'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                          <span
                            className={`font-mono text-xs font-semibold ${
                              selected ? 'text-[#E85D2A]' : 'text-[#F4F4F6]'
                            }`}
                          >
                            {crate.name}
                          </span>
                          <span
                            className={`text-[11px] ${
                              isSafe ? 'text-emerald-400' : 'text-amber-400'
                            }`}
                          >
                            {isSafe ? 'forbid(unsafe_code)' : 'Audited Unsafe HAL'}
                          </span>
                        </div>
                        <p className="mt-1 truncate text-xs text-[#9CA3AF]">
                          {crate.responsibility}
                        </p>
                      </div>

                      <span className="font-mono text-[11px] tabular-nums text-[#9CA3AF] shrink-0">
                        {crate.unsafeLines === 0
                          ? '0 unsafe'
                          : `${crate.unsafeLines} unsafe LOC`}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>

          {/* Selected Crate Inspector */}
          <div className="flex flex-col justify-between rounded-lg border border-white/[0.08] bg-[#111216] p-6 lg:col-span-5">
            <div>
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="font-mono text-base font-semibold text-[#F4F4F6]">
                  {selectedCrate.name}
                </h3>
                <span
                  className={`font-mono text-xs ${
                    selectedCrate.unsafeLines === 0 ? 'text-emerald-400' : 'text-amber-400'
                  }`}
                >
                  {selectedCrate.safetyPolicy}
                </span>
              </div>

              <p className="mt-2.5 text-sm leading-relaxed text-[#B4BAC6]">
                {selectedCrate.responsibility}
              </p>

              <div className="mt-4 space-y-2 border-y border-white/[0.08] py-3 text-xs">
                <div className="flex justify-between gap-4">
                  <span className="text-[#9CA3AF]">Internal Dependencies</span>
                  <span className="font-mono text-[#D1D5DB]">
                    {selectedCrate.deps.length > 0 ? selectedCrate.deps.join(', ') : 'None (Leaf Crate)'}
                  </span>
                </div>
                <div className="flex justify-between gap-4">
                  <span className="text-[#9CA3AF]">Safety Contract</span>
                  <span className="text-right text-[#D1D5DB]">{selectedCrate.invariantNote}</span>
                </div>
              </div>

              <pre className="mt-4 overflow-x-auto rounded border border-white/[0.08] bg-[#09090B] p-4 font-mono text-xs leading-relaxed text-[#E5E7EB]">
                <code>{selectedCrate.sampleCode}</code>
              </pre>
            </div>
          </div>
        </div>

        {/* Part B: Multi-Game Cargo Workspace Generator */}
        <div className="mt-10 grid grid-cols-1 gap-8 rounded-lg border border-white/[0.08] bg-[#111216] p-6 lg:grid-cols-12 lg:p-8">
          <div className="space-y-6 lg:col-span-5">
            <div>
              <h3 className="font-display text-xl font-bold text-[#F4F4F6]">
                Multi-Game Cargo Workspace Generator
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-[#9CA3AF]">
                Configure target desktop backends, engine subsystems, and your game crates sharing
                Monorok in a single deterministic Rust workspace.
              </p>
            </div>

            {/* Target Graphics Backends */}
            <fieldset>
              <legend className="text-xs font-semibold text-[#F4F4F6]">Desktop RHI Backends</legend>
              <div className="mt-2.5 flex flex-wrap gap-4 text-xs text-[#D1D5DB]">
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.backends.dx12}
                    onChange={(e) =>
                      setConfig((prev) => ({
                        ...prev,
                        backends: { ...prev.backends, dx12: e.target.checked },
                      }))
                    }
                    className="accent-[#E85D2A]"
                  />
                  <span>DirectX 12</span>
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.backends.vulkan}
                    onChange={(e) =>
                      setConfig((prev) => ({
                        ...prev,
                        backends: { ...prev.backends, vulkan: e.target.checked },
                      }))
                    }
                    className="accent-[#E85D2A]"
                  />
                  <span>Vulkan 1.3</span>
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.backends.metal}
                    onChange={(e) =>
                      setConfig((prev) => ({
                        ...prev,
                        backends: { ...prev.backends, metal: e.target.checked },
                      }))
                    }
                    className="accent-[#E85D2A]"
                  />
                  <span>Apple Metal 3</span>
                </label>
              </div>
            </fieldset>

            {/* Optional Engine Subsystems */}
            <fieldset>
              <legend className="text-xs font-semibold text-[#F4F4F6]">Engine Subsystems</legend>
              <div className="mt-2.5 grid grid-cols-2 gap-2.5 text-xs text-[#D1D5DB]">
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.subsystems.joltPhysics}
                    onChange={(e) =>
                      setConfig((prev) => ({
                        ...prev,
                        subsystems: { ...prev.subsystems, joltPhysics: e.target.checked },
                      }))
                    }
                    className="accent-[#E85D2A]"
                  />
                  <span>monorok-physics (Physics)</span>
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.subsystems.spatialAudio}
                    onChange={(e) =>
                      setConfig((prev) => ({
                        ...prev,
                        subsystems: { ...prev.subsystems, spatialAudio: e.target.checked },
                      }))
                    }
                    className="accent-[#E85D2A]"
                  />
                  <span>monorok-audio (DSP)</span>
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.subsystems.deterministicReplay}
                    onChange={(e) =>
                      setConfig((prev) => ({
                        ...prev,
                        subsystems: {
                          ...prev.subsystems,
                          deterministicReplay: e.target.checked,
                        },
                      }))
                    }
                    className="accent-[#E85D2A]"
                  />
                  <span>monorok-replay (CI)</span>
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.subsystems.editorTools}
                    onChange={(e) =>
                      setConfig((prev) => ({
                        ...prev,
                        subsystems: { ...prev.subsystems, editorTools: e.target.checked },
                      }))
                    }
                    className="accent-[#E85D2A]"
                  />
                  <span>monorok-studio (Tools)</span>
                </label>
              </div>
            </fieldset>

            {/* Manage Games in Monorepo */}
            <div>
              <span className="block text-xs font-semibold text-[#F4F4F6]">
                Games Using Monorok ({config.gameCrates.length})
              </span>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {config.gameCrates.map((game) => (
                  <span
                    key={game}
                    className="inline-flex items-center gap-1.5 rounded border border-white/[0.12] bg-[#09090B] px-2.5 py-1 font-mono text-xs text-[#F4F4F6]"
                  >
                    <span>games/{game}</span>
                    <button
                      type="button"
                      onClick={() => handleRemoveGameCrate(game)}
                      aria-label={`Remove ${game} from workspace`}
                      className="text-[#9CA3AF] hover:text-[#F4F4F6] cursor-pointer"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </span>
                ))}
              </div>

              <form onSubmit={handleAddGameCrate} noValidate className="mt-3">
                <label htmlFor="new-game-crate" className="sr-only">
                  Add game crate name
                </label>
                <div className="flex gap-2">
                  <input
                    id="new-game-crate"
                    type="text"
                    value={newGameName}
                    onChange={(e) => {
                      setNewGameName(e.target.value);
                      if (gameNameError) setGameNameError(null);
                    }}
                    placeholder="e.g. game-monolith"
                    className="min-w-0 flex-1 rounded-md border border-white/15 bg-[#09090B] px-3 py-2 font-mono text-xs text-[#F4F4F6] placeholder:text-[#6B7280] focus:border-[#E85D2A] focus:outline-none"
                  />
                  <button
                    type="submit"
                    className="inline-flex items-center gap-1 rounded-md bg-[#E85D2A] px-3.5 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#F26C3B] whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Add Game</span>
                  </button>
                </div>
                {gameNameError && (
                  <p role="alert" className="mt-1.5 text-xs text-rose-400">
                    {gameNameError}
                  </p>
                )}
              </form>
            </div>
          </div>

          {/* Right 7 Cols: Generated Cargo.toml Manifest */}
          <div className="flex flex-col lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="font-mono text-xs text-[#D1D5DB]">
                Monorok/Cargo.toml (Generated Live)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopyToml}
                  className="inline-flex items-center gap-1.5 rounded-md border border-white/15 bg-[#17191F] px-3 py-1.5 text-xs font-medium text-[#F4F4F6] hover:bg-white/[0.08] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {copied ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Copy Manifest</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={handleDownloadToml}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#E85D2A] px-3 py-1.5 text-xs font-semibold text-[#09090B] hover:bg-[#F26C3B] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Download Cargo.toml</span>
                </button>
              </div>
            </div>

            <pre
              data-testid="generated-cargo-toml"
              className="mt-3 max-h-[400px] flex-1 overflow-auto rounded border border-white/[0.08] bg-[#09090B] p-4 font-mono text-xs leading-relaxed text-[#E5E7EB]"
            >
              <code>{generatedToml}</code>
            </pre>
          </div>
        </div>
      </div>
    </section>
  );
}
