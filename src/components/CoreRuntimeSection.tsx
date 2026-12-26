import { useState } from 'react';
import { EcsPanel } from './EcsPanel';
import { ScenePanel } from './ScenePanel';
import { InputPanel } from './InputPanel';

type RuntimeTabId = 'ecs' | 'scene' | 'input';

const RUNTIME_TABS: { id: RuntimeTabId; label: string; crate: string }[] = [
  { id: 'ecs', label: 'Deterministic ECS', crate: 'monorok-ecs' },
  { id: 'scene', label: 'Scene Management', crate: 'monorok-scene' },
  { id: 'input', label: 'Input Abstraction', crate: 'monorok-input' },
];

export function CoreRuntimeSection() {
  const [activeTab, setActiveTab] = useState<RuntimeTabId>('ecs');

  return (
    <section id="runtime" className="border-b border-[var(--mrk-border)] py-16 lg:py-24">
      <div className="mx-auto max-w-[1360px] px-6 lg:px-10">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-2xl">
            <h2 className="font-display text-3xl font-bold tracking-tight text-[var(--mrk-ink)] sm:text-4xl">
              02. Core Runtime Architecture
            </h2>
            <p className="mt-3 text-base leading-relaxed text-[var(--mrk-muted)]">
              Inspect and run Monorok&apos;s Safe Rust gameplay foundation: deterministic archetype
              ECS, hierarchical level management, and platform-agnostic action input bindings.
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Core runtime architecture modules"
            className="inline-flex flex-wrap items-center rounded-md border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-1"
          >
            {RUNTIME_TABS.map((tab) => {
              const selected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => setActiveTab(tab.id)}
                  className={`rounded px-3.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--mrk-accent)] ${
                    selected
                      ? 'mrk-btn-primary text-white'
                      : 'text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="mt-8">
          {activeTab === 'ecs' && <EcsPanel />}
          {activeTab === 'scene' && <ScenePanel />}
          {activeTab === 'input' && <InputPanel />}
        </div>
      </div>
    </section>
  );
}
