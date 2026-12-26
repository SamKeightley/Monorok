import { useState } from 'react';
import { FlaskConical } from 'lucide-react';
import { ErrorBoundary } from './ErrorBoundary';
import { RendererSection } from './RendererSection';
import { CoreRuntimeSection } from './CoreRuntimeSection';
import { PhysicsSection } from './PhysicsSection';
import { AudioSection } from './AudioSection';
import { WorkspaceSection } from './WorkspaceSection';

export type LabTabId = 'renderer' | 'runtime' | 'physics' | 'audio' | 'workspace';

interface InteractiveLabsPageProps {
  initialLab?: string;
}

const LAB_TABS: { id: LabTabId; label: string; subtitle: string }[] = [
  { id: 'renderer', label: '01. Renderer & FrameGraph', subtitle: 'DX12 / Vulkan / Metal passes' },
  { id: 'runtime', label: '02. ECS, Scene & Input', subtitle: 'Archetypes & action maps' },
  { id: 'physics', label: '03. Deterministic Physics', subtitle: 'Live bodies & FNV-64 replay' },
  { id: 'audio', label: '04. Spatial Audio DSP', subtitle: 'Live Web Audio HRTF & FDN' },
  { id: 'workspace', label: '05. 29-Crate Workspace', subtitle: 'Safety audit & source browser' },
];

export function InteractiveLabsPage({ initialLab }: InteractiveLabsPageProps) {
  const validInitial = LAB_TABS.find((t) => t.id === initialLab)?.id ?? 'renderer';
  const [activeLab, setActiveLab] = useState<LabTabId>(validInitial);
  const activeTabMeta = LAB_TABS.find((t) => t.id === activeLab) ?? LAB_TABS[0];

  return (
    <div className="py-10 lg:py-14">
      <div className="mx-auto max-w-[1400px] px-5 lg:px-8">
        <div className="max-w-3xl">
          <span
            className="mrk-pill border font-mono"
            style={{
              borderColor: 'var(--mrk-border-strong)',
              backgroundColor: 'var(--mrk-teal-soft)',
              color: 'var(--mrk-teal)',
            }}
          >
            <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
            Interactive Architecture Workbench
          </span>
          <h1 className="mt-4 font-display text-3xl font-bold tracking-tight text-[var(--mrk-ink)] sm:text-5xl">
            Experiment with Monorok&apos;s subsystems live in your browser.
          </h1>
          <p
            className="mt-3 text-base leading-relaxed"
            style={{ color: 'var(--mrk-ink-secondary)' }}
          >
            Switch between five interactive engineering sandboxes to inspect GPU frame-graph queue
            scheduling, step deterministic physics with FNV-64 replay verification, audition the
            spatial DSP chain, or browse all 29 committed Rust crates.
          </p>
        </div>

        {/* Lab Selector Tabs */}
        <div
          role="tablist"
          aria-label="Interactive engine sandboxes"
          className="mt-8 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5"
        >
          {LAB_TABS.map((tab) => {
            const active = activeLab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveLab(tab.id)}
                className="rounded-lg border p-3.5 text-left transition-colors cursor-pointer"
                style={{
                  borderColor: active ? 'var(--mrk-accent)' : 'var(--mrk-border)',
                  backgroundColor: active ? 'var(--mrk-accent-soft)' : 'var(--mrk-surface)',
                }}
              >
                <p
                  className="font-display text-xs font-bold"
                  style={{ color: active ? 'var(--mrk-accent)' : 'var(--mrk-ink)' }}
                >
                  {tab.label}
                </p>
                <p className="mt-0.5 text-[11px]" style={{ color: 'var(--mrk-muted)' }}>
                  {tab.subtitle}
                </p>
              </button>
            );
          })}
        </div>
      </div>

      {/* Active Sandbox */}
      <div
        className="mt-8 border-t"
        style={{
          borderColor: 'var(--mrk-border)',
          backgroundColor: 'var(--mrk-bg)',
          color: 'var(--mrk-ink)',
        }}
      >
        <ErrorBoundary key={activeLab} sectionLabel={activeTabMeta.label}>
          {activeLab === 'renderer' && <RendererSection />}
          {activeLab === 'runtime' && <CoreRuntimeSection />}
          {activeLab === 'physics' && <PhysicsSection />}
          {activeLab === 'audio' && <AudioSection />}
          {activeLab === 'workspace' && <WorkspaceSection />}
        </ErrorBoundary>
      </div>
    </div>
  );
}
