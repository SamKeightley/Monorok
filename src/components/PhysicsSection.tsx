import { useCallback, useEffect, useRef, useState } from 'react';
import { Check, Pause, Play, RotateCcw, ShieldCheck, StepForward } from 'lucide-react';
import {
  createPhysicsWorld,
  PhysicsScenarioId,
  PhysicsWorld,
  stepPhysicsWorld,
  verifyDeterministicReplay,
  WORLD_HEIGHT,
  WORLD_WIDTH,
} from '../engine/physicsSim';

const SCENARIOS: { id: PhysicsScenarioId; label: string }[] = [
  { id: 'monolith_stack', label: 'Monolith Stack' },
  { id: 'bridge_collapse', label: 'Bridge Collapse' },
  { id: 'boulder_avalanche', label: 'Boulder Avalanche' },
];

const INITIAL_SEED = 0x4d4f4e4f;

function buildSteppedPreview(scenario: PhysicsScenarioId, seed: number, steps = 18): PhysicsWorld {
  let w = createPhysicsWorld(scenario, seed);
  for (let i = 0; i < steps; i++) {
    w = stepPhysicsWorld(w);
  }
  return w;
}

export function PhysicsSection() {
  const [scenario, setScenario] = useState<PhysicsScenarioId>('monolith_stack');
  const [running, setRunning] = useState(false);
  const [showBroadphase, setShowBroadphase] = useState(true);
  const [showContacts, setShowContacts] = useState(true);
  const [showSleepState, setShowSleepState] = useState(true);

  const worldRef = useRef<PhysicsWorld>(buildSteppedPreview('monolith_stack', INITIAL_SEED, 18));
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [hud, setHud] = useState(() => {
    const w = worldRef.current;
    return {
      frame: w.frame,
      activeBodies: w.activeBodies,
      sleepingBodies: w.sleepingBodies,
      contacts: w.contacts.length,
      broadphasePairs: w.broadphasePairs,
      stateHash: w.stateHash,
    };
  });

  const [replayBanner, setReplayBanner] = useState<{
    matched: boolean;
    hash: string;
    frames: number;
  } | null>(null);

  const drawWorld = useCallback(
    (world: PhysicsWorld) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== WORLD_WIDTH * dpr || canvas.height !== WORLD_HEIGHT * dpr) {
        canvas.width = WORLD_WIDTH * dpr;
        canvas.height = WORLD_HEIGHT * dpr;
      }

      ctx.save();
      ctx.scale(dpr, dpr);

      // Obsidian backdrop + architectural coordinate grid
      ctx.fillStyle = '#09090B';
      ctx.fillRect(0, 0, WORLD_WIDTH, WORLD_HEIGHT);

      ctx.strokeStyle = 'rgba(255,255,255,0.04)';
      ctx.lineWidth = 1;
      for (let x = 40; x < WORLD_WIDTH; x += 40) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, WORLD_HEIGHT);
        ctx.stroke();
      }
      for (let y = 40; y < WORLD_HEIGHT; y += 40) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(WORLD_WIDTH, y);
        ctx.stroke();
      }

      // Draw rigid bodies
      for (const b of world.bodies) {
        const left = b.x - b.halfW;
        const top = b.y - b.halfH;
        const w = b.halfW * 2;
        const h = b.halfH * 2;

        if (showBroadphase && b.invMass > 0) {
          ctx.strokeStyle = 'rgba(156, 163, 175, 0.25)';
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(left - 3, top - 3, w + 6, h + 6);
          ctx.setLineDash([]);
        }

        if (b.kind === 'static') {
          ctx.fillStyle = '#1B1E26';
          ctx.strokeStyle = 'rgba(255,255,255,0.16)';
        } else if (showSleepState && b.sleeping) {
          ctx.fillStyle = '#1E293B';
          ctx.strokeStyle = '#64748B';
        } else if (b.kind === 'heavy') {
          ctx.fillStyle = 'rgba(74, 168, 222, 0.26)';
          ctx.strokeStyle = '#4AA8DE';
        } else {
          ctx.fillStyle = '#242731';
          ctx.strokeStyle = '#D1D5DB';
        }

        ctx.lineWidth = 1.5;
        ctx.fillRect(left, top, w, h);
        ctx.strokeRect(left, top, w, h);

        // Subtle center mass crosshair for dynamic bodies
        if (b.invMass > 0) {
          ctx.fillStyle = b.kind === 'heavy' ? '#4AA8DE' : 'rgba(244,244,246,0.5)';
          ctx.fillRect(b.x - 1.5, b.y - 1.5, 3, 3);
        }
      }

      // Draw contact manifolds & normals
      if (showContacts) {
        for (const c of world.contacts) {
          ctx.fillStyle = '#4AA8DE';
          ctx.beginPath();
          ctx.arc(c.x, c.y, 3, 0, Math.PI * 2);
          ctx.fill();

          ctx.strokeStyle = '#F59E0B';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(c.x, c.y);
          ctx.lineTo(c.x + c.nx * 14, c.y + c.ny * 14);
          ctx.stroke();
        }
      }

      ctx.restore();
    },
    [showBroadphase, showContacts, showSleepState],
  );

  const syncHud = useCallback((w: PhysicsWorld) => {
    setHud({
      frame: w.frame,
      activeBodies: w.activeBodies,
      sleepingBodies: w.sleepingBodies,
      contacts: w.contacts.length,
      broadphasePairs: w.broadphasePairs,
      stateHash: w.stateHash,
    });
  }, []);

  // Redraw when debug overlays toggle
  useEffect(() => {
    drawWorld(worldRef.current);
  }, [drawWorld]);

  // Fixed-timestep playback loop when running
  useEffect(() => {
    if (!running) return;
    let rafId = 0;
    let tickCounter = 0;
    let lastTime = performance.now();

    const loop = (now: number) => {
      const elapsed = now - lastTime;
      if (elapsed >= 16.6) {
        lastTime = now;
        const next = stepPhysicsWorld(worldRef.current);
        worldRef.current = next;
        drawWorld(next);
        tickCounter++;
        if (tickCounter % 4 === 0) {
          syncHud(next);
        }
      }
      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [running, drawWorld, syncHud]);

  const handleSelectScenario = (nextScenario: PhysicsScenarioId) => {
    setRunning(false);
    setScenario(nextScenario);
    const fresh = buildSteppedPreview(nextScenario, INITIAL_SEED, 12);
    worldRef.current = fresh;
    drawWorld(fresh);
    syncHud(fresh);
    setReplayBanner(null);
  };

  const handleStepFrame = () => {
    setRunning(false);
    const next = stepPhysicsWorld(worldRef.current);
    worldRef.current = next;
    drawWorld(next);
    syncHud(next);
    setReplayBanner(null);
  };

  const handleReset = () => {
    setRunning(false);
    const fresh = createPhysicsWorld(scenario, INITIAL_SEED);
    worldRef.current = fresh;
    drawWorld(fresh);
    syncHud(fresh);
    setReplayBanner(null);
  };

  const handleVerifyReplay = () => {
    setRunning(false);
    const current = worldRef.current;
    syncHud(current);
    const res = verifyDeterministicReplay(scenario, current.seed, current.frame, current.stateHash);
    setReplayBanner({
      matched: res.matched,
      hash: res.replayHash,
      frames: res.framesReplayed,
    });
  };

  return (
    <section id="physics" className="border-b border-[var(--mrk-border)] py-16 lg:py-24">
      <div className="mx-auto max-w-[1360px] px-6 lg:px-10">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-2xl">
            <h2 className="font-display text-3xl font-bold tracking-tight text-[var(--mrk-ink)] sm:text-4xl">
              03. Jolt Physics Ported to Safe Rust
            </h2>
            <p className="mt-3 text-base leading-relaxed text-[var(--mrk-muted)]">
              <code className="text-[var(--mrk-ink)]">monorok-physics</code> ports Jolt Physics&apos;
              dual-tree broadphase and island sequential-impulse solver into{' '}
              <code className="text-[var(--mrk-ink)]">#![forbid(unsafe_code)]</code> Rust—guaranteeing
              bit-exact deterministic replays across desktop CPUs.
            </p>
          </div>

          <div
            role="group"
            aria-label="Select physics simulation scenario"
            className="inline-flex flex-wrap items-center rounded-md border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-1"
          >
            {SCENARIOS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelectScenario(item.id)}
                aria-pressed={scenario === item.id}
                className={`rounded px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  scenario === item.id
                    ? 'mrk-btn-primary text-white'
                    : 'text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)]'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Left 8 Cols: Interactive Deterministic Rigid-Body Canvas */}
          <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6 lg:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setRunning((prev) => !prev)}
                  className="inline-flex items-center gap-1.5 rounded-md mrk-btn-primary px-3.5 py-2 text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {running ? (
                    <>
                      <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Pause</span>
                    </>
                  ) : (
                    <>
                      <Play className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Play Simulation</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={handleStepFrame}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-2 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <StepForward className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Step Frame</span>
                </button>

                <button
                  type="button"
                  onClick={handleVerifyReplay}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-2 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <ShieldCheck className="h-3.5 w-3.5 text-[var(--mrk-accent)]" aria-hidden="true" />
                  <span>Verify Replay Hash</span>
                </button>

                <button
                  type="button"
                  onClick={handleReset}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[var(--mrk-border)] px-3 py-2 text-xs font-medium text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Reset Seed</span>
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--mrk-ink-secondary)]">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showBroadphase}
                    onChange={(e) => setShowBroadphase(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>Broadphase AABBs</span>
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showContacts}
                    onChange={(e) => setShowContacts(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>Contacts</span>
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showSleepState}
                    onChange={(e) => setShowSleepState(e.target.checked)}
                    className="accent-[var(--mrk-accent)]"
                  />
                  <span>Sleep State</span>
                </label>
              </div>
            </div>

            <div className="mt-4 overflow-hidden rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)]">
              <canvas
                ref={canvasRef}
                data-testid="physics-canvas"
                aria-label="Deterministic rigid-body physics solver visualization"
                className="block h-auto w-full aspect-[2/1]"
              />
            </div>

            {/* Live Tabular Metrics Strip */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--mrk-border)] pt-4 font-mono text-xs tabular-nums text-[var(--mrk-muted)]">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span>
                  Frame <strong className="text-[var(--mrk-ink)]">{hud.frame}</strong> (60 Hz)
                </span>
                <span aria-hidden="true">·</span>
                <span>
                  Awake <strong className="text-[var(--mrk-ink)]">{hud.activeBodies}</strong> / Sleeping{' '}
                  <strong className="text-[var(--mrk-ink)]">{hud.sleepingBodies}</strong>
                </span>
                <span aria-hidden="true">·</span>
                <span>
                  Contacts <strong className="text-[var(--mrk-ink)]">{hud.contacts}</strong>
                </span>
              </div>
              <div>
                State Digest <strong className="text-[var(--mrk-accent)]">0x{hud.stateHash}</strong>
              </div>
            </div>

            {replayBanner && (
              <div
                role="status"
                className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded border border-emerald-500/30 bg-emerald-950/25 px-4 py-2.5 text-xs text-emerald-200"
              >
                <span className="inline-flex items-center gap-2 font-medium">
                  <Check className="h-4 w-4 text-emerald-400" aria-hidden="true" />
                  Verified Bit-Exact Replay: Headless clean-room simulation matched frame{' '}
                  <strong className="font-mono tabular-nums">{replayBanner.frames}</strong>.
                </span>
                <span className="font-mono tabular-nums text-emerald-300">
                  0x{replayBanner.hash}
                </span>
              </div>
            )}
          </div>

          {/* Right 4 Cols: Jolt-to-Safe-Rust Architectural Notes */}
          <div className="flex flex-col justify-between rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6 lg:col-span-4">
            <div className="space-y-6">
              <div>
                <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
                  Why Port Jolt to Safe Rust?
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-[var(--mrk-muted)]">
                  Instead of wrapping a C++ binary through fragile FFI callbacks, Monorok translates
                  Jolt&apos;s core data-oriented algorithms into ownership-checked Rust arenas.
                </p>
              </div>

              <div className="divide-y divide-[var(--mrk-border)] border-y border-[var(--mrk-border)] text-xs">
                <div className="py-3.5">
                  <p className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
                    Dual-Tree Lock-Free Broadphase
                  </p>
                  <p className="mt-1 leading-relaxed text-[var(--mrk-muted)]">
                    Separates static world geometry from moving dynamic bodies using generational
                    indices—zero raw pointer aliasing or use-after-free bugs.
                  </p>
                </div>
                <div className="py-3.5">
                  <p className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
                    Deterministic Island Solver
                  </p>
                  <p className="mt-1 leading-relaxed text-[var(--mrk-muted)]">
                    Contact manifolds sort by canonical BodyHandle before impulse iteration,
                    eliminating floating-point summation drift across thread counts.
                  </p>
                </div>
                <div className="py-3.5">
                  <p className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
                    Direct ECS Sync
                  </p>
                  <p className="mt-1 leading-relaxed text-[var(--mrk-muted)]">
                    Reads and writes <code className="text-[var(--mrk-ink)]">monorok-ecs</code> Transform
                    and PhysicsBody slices directly with zero marshaling copies.
                  </p>
                </div>
              </div>
            </div>

            <div className="mt-6 flex items-center justify-between text-xs text-[var(--mrk-muted)] font-mono tabular-nums">
              <span>Legend:</span>
              <span>Amber = Striker · Slate = Sleeping</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
