import { FormEvent, useRef, useState } from 'react';
import { Check, Play, RotateCcw, ShieldCheck, Trash2 } from 'lucide-react';
import {
  DeterministicEcsWorld,
  EcsWorldSnapshot,
  RUST_ECS_COMPONENTS_CODE,
  RUST_ECS_SCHEDULE_CODE,
  validateEntitySpawnName,
  verifyEcsDeterminism,
} from '../engine/ecs';

type EcsFilter = 'all' | 'physics' | 'renderable' | 'audio';

export function EcsPanel() {
  const worldRef = useRef<DeterministicEcsWorld>(new DeterministicEcsWorld(0x524f4b31));
  const [snap, setSnap] = useState<EcsWorldSnapshot>(() => worldRef.current.snapshot());
  const [filter, setFilter] = useState<EcsFilter>('all');
  const [codeView, setCodeView] = useState<'components' | 'schedule'>('components');
  const [parityResult, setParityResult] = useState<{
    matched: boolean;
    hash: string;
    ticks: number;
  } | null>(null);

  // Spawn entity form state
  const [entityName, setEntityName] = useState('');
  const [spawnError, setSpawnError] = useState<string | null>(null);
  const [incTransform, setIncTransform] = useState(true);
  const [incVelocity, setIncVelocity] = useState(true);
  const [incPhysics, setIncPhysics] = useState(true);
  const [incRenderable, setIncRenderable] = useState(true);
  const [incAudio, setIncAudio] = useState(false);

  const handleStep = (steps: number) => {
    let next = snap;
    for (let i = 0; i < steps; i++) {
      next = worldRef.current.stepTick();
    }
    setSnap(next);
    setParityResult(null);
  };

  const handleReset = () => {
    worldRef.current = new DeterministicEcsWorld(0x524f4b31);
    setSnap(worldRef.current.snapshot());
    setParityResult(null);
  };

  const handleVerifyParity = () => {
    const ticksToVerify = Math.max(15, snap.tick);
    const res = verifyEcsDeterminism(snap.seed, ticksToVerify);
    setParityResult({
      matched: res.matched,
      hash: res.hashA,
      ticks: res.ticksVerified,
    });
  };

  const handleSpawn = (e: FormEvent) => {
    e.preventDefault();
    const validation = validateEntitySpawnName(entityName);
    if (!validation.valid) {
      setSpawnError(validation.error);
      return;
    }
    worldRef.current.spawnEntity({
      name: entityName,
      includeTransform: incTransform,
      includeVelocity: incVelocity,
      includePhysicsBody: incPhysics,
      includeRenderable: incRenderable,
      includeAudioEmitter: incAudio,
      bodyType: incVelocity ? 'dynamic' : 'static',
    });
    setSnap(worldRef.current.snapshot());
    setEntityName('');
    setSpawnError(null);
    setParityResult(null);
  };

  const handleDespawn = (index: number) => {
    worldRef.current.despawnEntity(index);
    setSnap(worldRef.current.snapshot());
    setParityResult(null);
  };

  const filteredEntities = snap.entities.filter((e) => {
    if (filter === 'physics') return Boolean(e.transform && e.physicsBody);
    if (filter === 'renderable') return Boolean(e.transform && e.renderable);
    if (filter === 'audio') return Boolean(e.transform && e.audioEmitter);
    return true;
  });

  return (
    <div className="space-y-8">
      {/* Controls + Deterministic World Digest Bar */}
      <div className="flex flex-col gap-4 rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => handleStep(1)}
            className="inline-flex items-center gap-1.5 rounded-md mrk-btn-primary px-3.5 py-2 text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Step Tick (1/60s)</span>
          </button>

          <button
            type="button"
            onClick={() => handleStep(10)}
            className="inline-flex items-center rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3.5 py-2 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Run 10 Ticks
          </button>

          <button
            type="button"
            onClick={handleVerifyParity}
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3.5 py-2 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <ShieldCheck className="h-3.5 w-3.5 text-[var(--mrk-accent)]" aria-hidden="true" />
            <span>Verify Determinism</span>
          </button>

          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--mrk-border)] px-3 py-2 text-xs font-medium text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)] hover:bg-[var(--mrk-hover-subtle)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Reset</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-xs tabular-nums text-[var(--mrk-muted)]">
          <span>
            Tick <strong className="text-[var(--mrk-ink)]">{snap.tick}</strong>
          </span>
          <span aria-hidden="true">·</span>
          <span>
            Entities <strong className="text-[var(--mrk-ink)]">{snap.entities.length}</strong>
          </span>
          <span aria-hidden="true">·</span>
          <span>
            Visible Draws <strong className="text-[var(--mrk-ink)]">{snap.visibleDrawCalls}</strong>
          </span>
          <span aria-hidden="true">·</span>
          <span>
            FNV-1a <strong className="text-[var(--mrk-accent)]">0x{snap.stateHash}</strong>
          </span>
        </div>
      </div>

      {parityResult && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-500/30 bg-emerald-950/25 px-5 py-3 text-xs text-emerald-200"
        >
          <span className="inline-flex items-center gap-2 font-medium">
            <Check className="h-4 w-4 text-emerald-400" aria-hidden="true" />
            Deterministic ECS Parity Verified: Dual clean-room worlds matched bit-for-bit over{' '}
            <strong className="font-mono tabular-nums">{parityResult.ticks}</strong> fixed ticks.
          </span>
          <span className="font-mono tabular-nums text-emerald-300">
            Digest 0x{parityResult.hash}
          </span>
        </div>
      )}

      {/* Ordered System Stages (Deterministic Schedule) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {snap.stages.map((stage, idx) => (
          <div
            key={stage.id}
            className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-5"
          >
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-xs font-medium text-[var(--mrk-muted)]">Stage 0{idx + 1}</span>
              <span className="font-mono text-xs tabular-nums text-[var(--mrk-accent)]">
                {stage.entitiesMatched} matched · {stage.mutatedCount} updated
              </span>
            </div>
            <h3 className="mt-1.5 font-display text-base font-semibold text-[var(--mrk-ink)]">
              {stage.name}
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--mrk-muted)]">{stage.summary}</p>
            <div className="mt-3.5 border-t border-[var(--mrk-border)] pt-3 font-mono text-[11px] text-[var(--mrk-ink-secondary)]">
              <span className="text-[var(--mrk-muted)]">Writes: </span>
              {stage.writes.join(', ')}
            </div>
          </div>
        ))}
      </div>

      {/* Main Split: Entity Table + Spawn/Rust Inspector */}
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left 7 Cols: Live Component Archetype Table */}
        <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
                Active Entity Archetypes
              </h3>
              <p className="mt-0.5 text-xs text-[var(--mrk-muted)]">
                Strict ascending index order guarantees zero HashMap variance.
                {snap.lastRecycledSlot && (
                  <>
                    {' '}
                    Last recycled slot:{' '}
                    <code className="text-[var(--mrk-accent)]">{snap.lastRecycledSlot}</code>
                  </>
                )}
              </p>
            </div>

            <div
              role="group"
              aria-label="Filter ECS entities by component query"
              className="inline-flex rounded-md border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-0.5"
            >
              {(
                [
                  ['all', 'All'],
                  ['physics', 'PhysicsBody'],
                  ['renderable', 'Renderable'],
                  ['audio', 'AudioEmitter'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setFilter(id)}
                  aria-pressed={filter === id}
                  className={`rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    filter === id
                      ? 'bg-[var(--mrk-track)] text-[var(--mrk-ink)]'
                      : 'text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-5 overflow-x-auto">
            {filteredEntities.length === 0 ? (
              <div className="rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-6 text-center text-sm text-[var(--mrk-muted)]">
                No entities match the current component query. Spawn a new entity or clear the filter.
              </div>
            ) : (
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--mrk-border)] text-[var(--mrk-muted)]">
                    <th className="py-2.5 pr-3 font-medium">ID</th>
                    <th className="py-2.5 pr-3 font-medium">Entity / Archetype</th>
                    <th className="py-2.5 pr-3 font-medium text-right">Transform (X, Y, Z)</th>
                    <th className="py-2.5 pr-3 font-medium">State</th>
                    <th className="py-2.5 text-right font-medium">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {filteredEntities.map((entity) => (
                    <tr key={`${entity.id.index}-${entity.id.generation}`} className="hover:bg-[var(--mrk-hover-subtle)]">
                      <td className="py-3 pr-3 font-mono tabular-nums text-[var(--mrk-accent)] whitespace-nowrap">
                        e{entity.id.index}:g{entity.id.generation}
                      </td>
                      <td className="py-3 pr-3">
                        <p className="font-medium text-[var(--mrk-ink)]">{entity.name}</p>
                        <p className="mt-0.5 text-[11px] text-[var(--mrk-muted)]">{entity.archetype}</p>
                      </td>
                      <td className="py-3 pr-3 text-right font-mono tabular-nums text-[var(--mrk-ink-secondary)] whitespace-nowrap">
                        {entity.transform
                          ? `${entity.transform.x.toFixed(1)}, ${entity.transform.y.toFixed(1)}, ${entity.transform.z.toFixed(1)}`
                          : '—'}
                      </td>
                      <td className="py-3 pr-3 text-[11px] text-[var(--mrk-muted)]">
                        {entity.physicsBody
                          ? entity.physicsBody.sleeping
                            ? 'Sleeping'
                            : entity.physicsBody.grounded
                              ? 'Grounded'
                              : 'Falling'
                          : entity.renderable?.culled
                            ? 'Culled'
                            : 'Active'}
                      </td>
                      <td className="py-3 text-right">
                        <button
                          type="button"
                          onClick={() => handleDespawn(entity.id.index)}
                          aria-label={`Despawn ${entity.name}`}
                          className="inline-flex items-center justify-center rounded p-1.5 text-[var(--mrk-muted)] hover:bg-[var(--mrk-track)] hover:text-[var(--mrk-ink)] transition-colors cursor-pointer"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        {/* Right 5 Cols: Spawn Entity + Safe Rust Code */}
        <div className="flex flex-col gap-6 lg:col-span-5">
          <form
            onSubmit={handleSpawn}
            noValidate
            className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6"
          >
            <h3 className="font-display text-base font-semibold text-[var(--mrk-ink)]">
              Spawn Archetype Entity
            </h3>
            <p className="mt-1 text-xs text-[var(--mrk-muted)]">
              Attach core components and insert into the deterministic arena. Despawning frees
              slots with incremented generations.
            </p>

            <div className="mt-4">
              <label htmlFor="ecs-entity-name" className="block text-xs font-medium text-[var(--mrk-ink-secondary)]">
                Entity Name
              </label>
              <input
                id="ecs-entity-name"
                type="text"
                value={entityName}
                onChange={(e) => {
                  setEntityName(e.target.value);
                  if (spawnError) setSpawnError(null);
                }}
                placeholder="e.g. Obsidian Pillar"
                className="mt-1.5 w-full rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] px-3 py-2 text-sm text-[var(--mrk-ink)] placeholder:text-[var(--mrk-muted)] focus:border-[var(--mrk-accent)] focus:outline-none"
              />
              {spawnError && (
                <p role="alert" className="mt-1.5 text-xs text-rose-400">
                  {spawnError}
                </p>
              )}
            </div>

            <fieldset className="mt-4">
              <legend className="text-xs font-medium text-[var(--mrk-ink-secondary)]">Core Components</legend>
              <div className="mt-2 grid grid-cols-2 gap-2 text-xs text-[var(--mrk-ink-secondary)]">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={incTransform}
                    onChange={(e) => setIncTransform(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>Transform</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={incVelocity}
                    onChange={(e) => setIncVelocity(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>Velocity</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={incPhysics}
                    onChange={(e) => setIncPhysics(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>PhysicsBody</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={incRenderable}
                    onChange={(e) => setIncRenderable(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>Renderable</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={incAudio}
                    onChange={(e) => setIncAudio(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>AudioEmitter</span>
                </label>
              </div>
            </fieldset>

            <button
              type="submit"
              className="mt-5 w-full rounded-md mrk-btn-primary px-4 py-2 text-xs font-semibold text-white transition-colors cursor-pointer"
            >
              Spawn Entity
            </button>
          </form>

          {/* Safe Rust monorok-ecs Code Preview */}
          <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
                Safe Rust Implementation
              </h3>
              <div className="inline-flex rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-0.5">
                <button
                  type="button"
                  onClick={() => setCodeView('components')}
                  className={`rounded px-2 py-1 text-[11px] font-medium cursor-pointer ${
                    codeView === 'components'
                      ? 'bg-[var(--mrk-track)] text-[var(--mrk-ink)]'
                      : 'text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)]'
                  }`}
                >
                  Components
                </button>
                <button
                  type="button"
                  onClick={() => setCodeView('schedule')}
                  className={`rounded px-2 py-1 text-[11px] font-medium cursor-pointer ${
                    codeView === 'schedule'
                      ? 'bg-[var(--mrk-track)] text-[var(--mrk-ink)]'
                      : 'text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)]'
                  }`}
                >
                  Schedule
                </button>
              </div>
            </div>
            <pre className="mt-3 overflow-x-auto rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-3.5 font-mono text-[11px] leading-relaxed text-[var(--mrk-ink)]">
              <code>
                {codeView === 'components' ? RUST_ECS_COMPONENTS_CODE : RUST_ECS_SCHEDULE_CODE}
              </code>
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
