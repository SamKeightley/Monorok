import { useMemo, useState } from 'react';
import { ArrowUpRight, ImageOff } from 'lucide-react';
import cathedralImgUrl from '../assets/images/showcase_cathedral_rtgi.png';
import canyonImgUrl from '../assets/images/showcase_basalt_canyon.png';
import forgeImgUrl from '../assets/images/showcase_foundry_pbr.png';
import {
  computeFrameGraph,
  GRAPHICS_BACKENDS,
  GraphicsBackendId,
  QUALITY_PRESETS,
  QualityPresetId,
  SAFE_RHI_TRAIT_CODE,
} from '../engine/frameGraph';

interface RenderShowcaseItem {
  id: string;
  title: string;
  subtitle: string;
  image: string;
  repoUrl: string;
  repoName: string;
  metrics: string;
  alt: string;
}

const SHOWCASE_RENDERS: RenderShowcaseItem[] = [
  {
    id: 'rtgi',
    title: 'Hardware RTGI & Wet Speculars',
    subtitle: 'Captured on Monorok v0.21.0 (Vulkan 1.3 RayQuery, ReSTIR DI/GI, ReBLUR wet slate, stained glass).',
    image: cathedralImgUrl,
    repoUrl: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/cathedral',
    repoName: 'SamKeightley/monorok-examples (cathedral)',
    metrics: 'RTX 5070 Ti · ReSTIR GI · ReBLUR Speculars',
    alt: 'Real-time Monorok v0.21.0 cathedral nave illuminated by bounced indirect sunlight and glossy wet slate reflections',
  },
  {
    id: 'meshlets',
    title: 'Meshlet Basalt Canyon & Virtual Shadow Maps',
    subtitle: 'Captured on Monorok v0.21.0 (GPU heightfield terrain, auto-LOD hex basalt cliffs, 4-cascade VSM).',
    image: canyonImgUrl,
    repoUrl: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/canyon',
    repoName: 'SamKeightley/monorok-examples (canyon)',
    metrics: 'RTX 5070 Ti · Auto-LOD Meshlets · 4-Cascade VSM',
    alt: 'Real-time Monorok v0.21.0 volcanic basalt column canyon with stone arch, meltwater stream, and VSM shadows',
  },
  {
    id: 'materials',
    title: 'Foundry PBR, ChronoSurfaceHistory & EntropySHARC',
    subtitle: 'Captured on Monorok v0.21.0 (500–590 K temper-oxide steel billets, 1,340 K blackbody crucible, GPU sparks).',
    image: forgeImgUrl,
    repoUrl: 'https://github.com/SamKeightley/monorok-examples/tree/main/showcases/foundry',
    repoName: 'SamKeightley/monorok-examples (foundry)',
    metrics: 'RTX 5070 Ti · Airy Iridescence · GPU Compute Sparks',
    alt: 'Real-time Monorok v0.21.0 industrial foundry showing temper-blued steel billets, glowing crucible, and sparks',
  },
];

export function RendererSection() {
  const [backend, setBackend] = useState<GraphicsBackendId>('dx12');
  const [preset, setPreset] = useState<QualityPresetId>('1440p_ref');
  const [selectedPassId, setSelectedPassId] = useState<string>('vis-buffer');
  const [codeTab, setCodeTab] = useState<'safe' | 'hal'>('safe');
  const [activeSceneId, setActiveSceneId] = useState<string>('rtgi');
  const [failedImages, setFailedImages] = useState<Record<string, boolean>>({});

  const summary = useMemo(() => computeFrameGraph(backend, preset), [backend, preset]);
  const selectedPass =
    summary.passes.find((p) => p.id === selectedPassId) ?? summary.passes[0];
  const activeScene =
    SHOWCASE_RENDERS.find((s) => s.id === activeSceneId) ?? SHOWCASE_RENDERS[0];

  const graphicsPasses = summary.passes.filter((p) => p.queue === 'graphics');
  const computePasses = summary.passes.filter((p) => p.queue === 'async_compute');

  return (
    <section id="renderer" className="border-b border-white/[0.08] py-16 lg:py-24">
      <div className="mx-auto max-w-[1360px] px-6 lg:px-10">
        {/* Section Heading & Controls */}
        <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-2xl">
            <h2 className="font-display text-3xl font-bold tracking-tight text-[#F4F4F6] sm:text-4xl">
              01. HighEnd Renderer &amp; Thin RHI
            </h2>
            <p className="mt-3 text-base leading-relaxed text-[#9CA3AF]">
              A single declarative Safe Rust frame-graph compiles barriers, transient aliasing, and
              bindless tables directly down to DirectX 12, Vulkan 1.3, and Apple Metal 3.
            </p>
          </div>

          {/* Interactive Backend + Quality Selectors */}
          <div className="flex flex-wrap items-center gap-3">
            <div
              role="group"
              aria-label="Select graphics backend"
              className="inline-flex items-center rounded-md border border-white/[0.1] bg-[#111216] p-1"
            >
              {(Object.keys(GRAPHICS_BACKENDS) as GraphicsBackendId[]).map((id) => {
                const active = backend === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setBackend(id)}
                    aria-pressed={active}
                    className={`rounded px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4AA8DE] ${
                      active
                        ? 'mrk-btn-primary text-white'
                        : 'text-[#9CA3AF] hover:text-[#F4F4F6]'
                    }`}
                  >
                    {GRAPHICS_BACKENDS[id].label}
                  </button>
                );
              })}
            </div>

            <div
              role="group"
              aria-label="Select render quality preset"
              className="inline-flex items-center rounded-md border border-white/[0.1] bg-[#111216] p-1"
            >
              {(Object.keys(QUALITY_PRESETS) as QualityPresetId[]).map((id) => {
                const active = preset === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setPreset(id)}
                    aria-pressed={active}
                    className={`rounded px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4AA8DE] ${
                      active
                        ? 'bg-white/[0.12] text-[#F4F4F6]'
                        : 'text-[#9CA3AF] hover:text-[#F4F4F6]'
                    }`}
                  >
                    {QUALITY_PRESETS[id].label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Backend Metadata Line (Unboxed Zero-Pill Metadata) */}
        <div className="mt-8 flex flex-wrap items-center gap-x-4 gap-y-2 border-y border-white/[0.08] py-3.5 text-xs text-[#9CA3AF]">
          <span className="font-mono text-[#F4F4F6]">{summary.backend.crateName}</span>
          <span aria-hidden="true">·</span>
          <span>{summary.backend.platform}</span>
          <span aria-hidden="true">·</span>
          <span>Shaders: {summary.backend.shaderTarget}</span>
          <span aria-hidden="true">·</span>
          <span>Bindless: {summary.backend.bindlessModel}</span>
          <span aria-hidden="true">·</span>
          <span className="font-mono tabular-nums text-[#D1D5DB]">
            {summary.preset.resolution} ({summary.preset.rtBounces})
          </span>
        </div>

        {/* Interactive Frame-Graph Timeline + Pass Inspector */}
        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Left 7 Cols: GPU Timeline & Pass Breakdown */}
          <div className="rounded-lg border border-white/[0.08] bg-[#111216] p-6 lg:col-span-7">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
              <div className="min-w-0">
                <h3 className="font-display text-lg font-semibold text-[#F4F4F6]">
                  Compiled GPU Frame-Graph
                </h3>
                <p className="mt-1 text-xs text-[#9CA3AF]">
                  Select any pass to inspect barriers and native {summary.backend.label} commands.
                </p>
              </div>
              <div className="shrink-0 sm:text-right font-mono tabular-nums">
                <p className="text-lg font-semibold text-[#F4F4F6]">
                  {summary.totalGpuMs.toFixed(2)} ms{' '}
                  <span className="text-xs font-normal text-[#9CA3AF]">
                    / {summary.preset.frameBudgetMs} ms
                  </span>
                </p>
                <p className="text-xs text-[#9CA3AF]">
                  ~{summary.estimatedFps} FPS · {summary.asyncOverlapSavedMs.toFixed(2)} ms async saved
                </p>
              </div>
            </div>

            {/* Frame Budget Progress Rail */}
            <div className="mt-5">
              <div className="flex items-center justify-between text-xs text-[#9CA3AF] font-mono tabular-nums">
                <span>GPU Frame Budget Utilization</span>
                <span>
                  {summary.budgetUtilizationPct}% ({summary.withinBudget ? 'Within Target' : 'Over Budget'})
                </span>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-sm bg-white/[0.08]">
                <div
                  className="h-full bg-gradient-to-r from-[#094D8E] via-[#0B5EAA] to-[#4AA8DE] transition-all duration-150"
                  style={{ width: `${Math.min(100, summary.budgetUtilizationPct)}%` }}
                />
              </div>
            </div>

            {/* Two-Queue Gantt Timeline */}
            <div className="mt-7 space-y-5">
              <div>
                <div className="mb-2 flex items-center justify-between text-xs text-[#9CA3AF]">
                  <span className="font-medium text-[#D1D5DB]">Graphics Queue</span>
                  <span className="font-mono tabular-nums">0.00 ms — {summary.totalGpuMs.toFixed(2)} ms</span>
                </div>
                <div className="relative h-12 w-full rounded border border-white/[0.08] bg-[#09090B]">
                  {graphicsPasses.map((pass) => {
                    const leftPct = (pass.startMs / summary.totalGpuMs) * 100;
                    const widthPct = Math.max(12, (pass.durationMs / summary.totalGpuMs) * 100);
                    const isSelected = pass.id === selectedPass.id;
                    return (
                      <button
                        key={pass.id}
                        type="button"
                        onClick={() => setSelectedPassId(pass.id)}
                        aria-label={`Inspect graphics pass ${pass.name} (${pass.durationMs} ms)`}
                        style={{
                          left: `${leftPct}%`,
                          width: `${Math.min(100 - leftPct, widthPct)}%`,
                        }}
                        className={`absolute top-1 bottom-1 overflow-hidden rounded-sm px-2 text-left transition-colors duration-100 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#F4F4F6] ${
                          isSelected
                            ? 'mrk-btn-primary text-white'
                            : 'bg-[#1D2028] text-[#E5E7EB] hover:bg-[#272B36] border border-white/[0.08]'
                        }`}
                      >
                        <span className="block truncate text-[11px] font-semibold leading-tight">
                          {pass.shortLabel}
                        </span>
                        <span
                          className={`block font-mono text-[10px] tabular-nums ${
                            isSelected ? 'text-[#09090B]/80' : 'text-[#9CA3AF]'
                          }`}
                        >
                          {pass.durationMs.toFixed(2)} ms
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <div className="mb-2 flex items-center justify-between text-xs text-[#9CA3AF]">
                  <span className="font-medium text-[#D1D5DB]">Async Compute Queue</span>
                  <span className="font-mono tabular-nums">Overlapped Execution</span>
                </div>
                <div className="relative h-12 w-full rounded border border-white/[0.08] bg-[#09090B]">
                  {computePasses.map((pass) => {
                    const leftPct = (pass.startMs / summary.totalGpuMs) * 100;
                    const widthPct = Math.max(13, (pass.durationMs / summary.totalGpuMs) * 100);
                    const isSelected = pass.id === selectedPass.id;
                    return (
                      <button
                        key={pass.id}
                        type="button"
                        onClick={() => setSelectedPassId(pass.id)}
                        aria-label={`Inspect async compute pass ${pass.name} (${pass.durationMs} ms)`}
                        style={{
                          left: `${leftPct}%`,
                          width: `${Math.min(100 - leftPct, widthPct)}%`,
                        }}
                        className={`absolute top-1 bottom-1 overflow-hidden rounded-sm px-2 text-left transition-colors duration-100 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#F4F4F6] ${
                          isSelected
                            ? 'mrk-btn-primary text-white'
                            : 'bg-[#18222B] text-[#E5E7EB] hover:bg-[#22313F] border border-white/[0.08]'
                        }`}
                      >
                        <span className="block truncate text-[11px] font-semibold leading-tight">
                          {pass.shortLabel}
                        </span>
                        <span
                          className={`block font-mono text-[10px] tabular-nums ${
                            isSelected ? 'text-[#09090B]/80' : 'text-[#9CA3AF]'
                          }`}
                        >
                          {pass.durationMs.toFixed(2)} ms
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Selected Pass Detail Drawer */}
            <div className="mt-7 border-t border-white/[0.08] pt-5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h4 className="font-display text-base font-semibold text-[#F4F4F6]">
                  {selectedPass.name}
                </h4>
                <span className="font-mono text-xs tabular-nums text-[#4AA8DE]">
                  {selectedPass.durationMs.toFixed(2)} ms ·{' '}
                  {selectedPass.queue === 'graphics' ? 'Graphics Queue' : 'Async Compute'}
                </span>
              </div>
              <p className="mt-2 text-sm leading-relaxed text-[#B4BAC6]">
                {selectedPass.description}
              </p>

              <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
                <div>
                  <span className="text-[#9CA3AF]">Inputs / Outputs</span>
                  <p className="mt-1 font-mono text-[#D1D5DB]">
                    {selectedPass.reads.join(', ')} → {selectedPass.writes.join(', ')}
                  </p>
                </div>
                <div>
                  <span className="text-[#9CA3AF]">Automatic Barrier Transition</span>
                  <p className="mt-1 font-mono text-[#D1D5DB]">{selectedPass.barrierTransition}</p>
                </div>
              </div>

              <div className="mt-4 rounded border border-white/[0.08] bg-[#09090B] px-3.5 py-2.5">
                <span className="block text-[11px] text-[#9CA3AF]">
                  Lowered {summary.backend.label} Native Command
                </span>
                <code className="mt-1 block overflow-x-auto text-xs text-[#F4F4F6]">
                  {selectedPass.nativeCalls[backend]}
                </code>
              </div>
            </div>
          </div>

          {/* Right 5 Cols: Safe Rust Trait vs Isolated Unsafe HAL Inspector */}
          <div className="flex flex-col justify-between rounded-lg border border-white/[0.08] bg-[#111216] p-6 lg:col-span-5">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h3 className="font-display text-lg font-semibold text-[#F4F4F6]">
                  Safety Boundary Code
                </h3>
                <div
                  role="tablist"
                  aria-label="Inspect Safe Rust or Unsafe HAL code"
                  className="inline-flex rounded-md border border-white/[0.1] bg-[#09090B] p-0.5"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={codeTab === 'safe'}
                    onClick={() => setCodeTab('safe')}
                    className={`rounded px-2.5 py-1 text-xs font-medium transition-colors duration-100 whitespace-nowrap shrink-0 cursor-pointer ${
                      codeTab === 'safe'
                        ? 'mrk-btn-primary text-white font-semibold'
                        : 'text-[#9CA3AF] hover:text-[#F4F4F6]'
                    }`}
                  >
                    Safe Render Pass
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={codeTab === 'hal'}
                    onClick={() => setCodeTab('hal')}
                    className={`rounded px-2.5 py-1 text-xs font-medium transition-colors duration-100 whitespace-nowrap shrink-0 cursor-pointer ${
                      codeTab === 'hal'
                        ? 'mrk-btn-primary text-white font-semibold'
                        : 'text-[#9CA3AF] hover:text-[#F4F4F6]'
                    }`}
                  >
                    {summary.backend.label} HAL
                  </button>
                </div>
              </div>

              <p className="mt-3 text-sm leading-relaxed text-[#9CA3AF]">
                {codeTab === 'safe'
                  ? 'Game teams and engine rendering passes write 100% safe Rust under #![forbid(unsafe_code)]. Resource hazards are checked when the FrameGraph compiles.'
                  : summary.backend.halSummary}
              </p>

              <pre className="mt-4 overflow-x-auto rounded border border-white/[0.08] bg-[#09090B] p-4 font-mono text-[11.5px] leading-relaxed text-[#E5E7EB]">
                <code>{codeTab === 'safe' ? SAFE_RHI_TRAIT_CODE : summary.backend.halCode}</code>
              </pre>
            </div>

            <div className="mt-5 flex items-center justify-between border-t border-white/[0.08] pt-4 text-xs text-[#9CA3AF]">
              <span>Backend Audit Surface</span>
              <span className="font-mono tabular-nums text-[#F4F4F6]">
                {summary.backend.unsafeBlockCount} documented unsafe blocks
              </span>
            </div>
          </div>
        </div>

        {/* Visual Output Showcase Strip (3 Bespoke renderer Render Stills) */}
        <div className="mt-12 grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-stretch">
          <div className="lg:col-span-4 flex flex-col justify-between">
            <div>
              <h3 className="font-display text-xl font-bold text-[#F4F4F6]">
                renderer Output Pipeline Breakdown
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-[#9CA3AF]">
                Inspect the visual lighting, micro-polygon density, and material shading targets
                Monorok&apos;s renderer is architected to sustain at desktop frame rates.
              </p>
            </div>

            <div className="mt-6 flex flex-col divide-y divide-white/[0.08] border-y border-white/[0.08]">
              {SHOWCASE_RENDERS.map((scene) => {
                const active = scene.id === activeScene.id;
                return (
                  <button
                    key={scene.id}
                    type="button"
                    onClick={() => setActiveSceneId(scene.id)}
                    aria-pressed={active}
                    className={`py-4 text-left transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4AA8DE] ${
                      active ? 'text-[#F4F4F6]' : 'text-[#9CA3AF] hover:text-[#D1D5DB]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-display text-sm font-semibold">
                        {scene.title}
                      </span>
                      {active && (
                        <span className="font-mono text-[11px] text-[#4AA8DE]">Viewing</span>
                      )}
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-[#9CA3AF]">
                      {scene.subtitle}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-8">
            <div className="relative h-full min-h-[280px] lg:min-h-[380px] overflow-hidden rounded-lg border border-white/[0.1] bg-[#111216]">
              {!failedImages[activeScene.id] ? (
                <img
                  src={activeScene.image}
                  alt={activeScene.alt}
                  referrerPolicy="no-referrer"
                  onError={() =>
                    setFailedImages((prev) => ({ ...prev, [activeScene.id]: true }))
                  }
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex h-full min-h-[320px] flex-col items-center justify-center bg-[#17191F] p-8 text-center">
                  <ImageOff className="h-8 w-8 text-[#9CA3AF]" aria-hidden="true" />
                  <p className="mt-2 font-display text-base font-semibold text-[#F4F4F6]">
                    {activeScene.title}
                  </p>
                  <p className="mt-1 font-mono text-xs text-[#9CA3AF]">{activeScene.metrics}</p>
                </div>
              )}

              <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/90 via-black/55 to-transparent px-6 pt-12 pb-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <span className="font-display text-sm font-semibold text-[#F4F4F6]">
                      {activeScene.title}
                    </span>
                    <a
                      href={activeScene.repoUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="mt-0.5 flex items-center gap-1 font-mono text-xs text-[#4AA8DE] hover:underline"
                    >
                      <span>{activeScene.repoName}</span>
                      <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </a>
                  </div>
                  <span className="font-mono text-xs tabular-nums text-[#D1D5DB]">
                    {activeScene.metrics}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
