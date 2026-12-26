import { useEffect, useMemo, useState } from 'react';
import { Gamepad2, Keyboard, Mouse, Plus, X } from 'lucide-react';
import {
  addBindingToAction,
  AVAILABLE_BINDING_CHOICES,
  DEFAULT_GAME_ACTIONS,
  evaluateActionStates,
  GameActionConfig,
  INITIAL_RAW_INPUT_STATE,
  PLATFORM_INPUT_ADAPTERS,
  PlatformInputBackend,
  RawInputState,
  removeBindingFromAction,
  RUST_INPUT_ABSTRACTION_CODE,
} from '../engine/inputAbstraction';

export function InputPanel() {
  const [platform, setPlatform] = useState<PlatformInputBackend>('win32');
  const [actions, setActions] = useState<GameActionConfig[]>(DEFAULT_GAME_ACTIONS);
  const [rawInput, setRawInput] = useState<RawInputState>(INITIAL_RAW_INPUT_STATE);
  const [captureFocused, setCaptureFocused] = useState(false);

  // Add binding form controls
  const [selectedActionId, setSelectedActionId] = useState<string>('interact');
  const [selectedChoiceCode, setSelectedChoiceCode] = useState<string>(
    AVAILABLE_BINDING_CHOICES[0].code,
  );
  const [bindError, setBindError] = useState<string | null>(null);

  // Listen to real keyboard inputs when the live test surface is focused
  useEffect(() => {
    if (!captureFocused) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) {
        e.preventDefault();
      }
      setRawInput((prev) =>
        prev.pressedKeys.includes(e.code)
          ? prev
          : { ...prev, pressedKeys: [...prev.pressedKeys, e.code] },
      );
    };

    const onKeyUp = (e: KeyboardEvent) => {
      setRawInput((prev) => ({
        ...prev,
        pressedKeys: prev.pressedKeys.filter((k) => k !== e.code),
      }));
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [captureFocused]);

  const evaluatedActions = useMemo(
    () => evaluateActionStates(actions, rawInput),
    [actions, rawInput],
  );

  const adapter = PLATFORM_INPUT_ADAPTERS[platform];

  const handleAddBinding = () => {
    const choice = AVAILABLE_BINDING_CHOICES.find((c) => c.code === selectedChoiceCode);
    if (!choice) return;
    const res = addBindingToAction(actions, selectedActionId, choice);
    if (res.error) {
      setBindError(res.error);
      return;
    }
    setActions(res.actions);
    setBindError(null);
  };

  const toggleSimulatedKey = (code: string) => {
    setRawInput((prev) => ({
      ...prev,
      pressedKeys: prev.pressedKeys.includes(code)
        ? prev.pressedKeys.filter((k) => k !== code)
        : [...prev.pressedKeys, code],
    }));
  };

  const toggleGamepadButton = (code: string) => {
    setRawInput((prev) => ({
      ...prev,
      gamepadButtons: prev.gamepadButtons.includes(code)
        ? prev.gamepadButtons.filter((b) => b !== code)
        : [...prev.gamepadButtons, code],
    }));
  };

  return (
    <div className="space-y-8">
      {/* Platform HAL Abstraction Selector */}
      <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
              Platform HAL Normalization
            </h3>
            <p className="mt-1 text-xs text-[var(--mrk-muted)]">
              Native OS input APIs are isolated in <code className="text-[var(--mrk-ink)]">monorok-platform</code>{' '}
              and lowered into identical deterministic fixed-tick action frames.
            </p>
          </div>

          <div
            role="group"
            aria-label="Inspect OS input backend"
            className="inline-flex rounded-md border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-1"
          >
            {(Object.keys(PLATFORM_INPUT_ADAPTERS) as PlatformInputBackend[]).map((id) => (
              <button
                key={id}
                type="button"
                onClick={() => setPlatform(id)}
                aria-pressed={platform === id}
                className={`rounded px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  platform === id
                    ? 'mrk-btn-primary text-white font-semibold'
                    : 'text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)]'
                }`}
              >
                {PLATFORM_INPUT_ADAPTERS[id].label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-[var(--mrk-border)] pt-4 text-xs text-[var(--mrk-muted)]">
          <span className="font-mono text-[var(--mrk-ink)]">{adapter.osApis}</span>
          <span aria-hidden="true">·</span>
          <span>{adapter.latencyProfile}</span>
        </div>
        <p className="mt-2 text-xs leading-relaxed text-[var(--mrk-ink-secondary)]">{adapter.normalizationNote}</p>
      </div>

      {/* Main Split: Action Binding Matrix + Live Input Capture & Gamepad Emulator */}
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left 7 Cols: Action Map & Live Evaluated Action States */}
        <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6 lg:col-span-7">
          <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
            Action Map &amp; Live Evaluated State
          </h3>
          <p className="mt-1 text-xs text-[var(--mrk-muted)]">
            Bind keyboard, mouse, or gamepad controls to abstract game actions. Values quantize to
            1/1000 for bit-exact replay logs.
          </p>

          <div className="mt-5 divide-y divide-[var(--mrk-border)] border-y border-[var(--mrk-border)]">
            {actions.map((action) => {
              const state = evaluatedActions.find((s) => s.actionId === action.id)!;
              return (
                <div key={action.id} className="py-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-baseline gap-2.5">
                      <span className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
                        {action.name}
                      </span>
                      <span className="font-mono text-[11px] text-[var(--mrk-muted)]">
                        {action.kind} · dz {action.deadzone}
                      </span>
                    </div>

                    <div className="flex items-center gap-3 font-mono text-xs tabular-nums">
                      <span className={state.active ? 'text-[var(--mrk-accent)] font-semibold' : 'text-[var(--mrk-muted)]'}>
                        {state.active ? 'ACTIVE' : 'IDLE'}
                      </span>
                      <span className="w-16 text-right text-[var(--mrk-ink)]">
                        {state.value >= 0 ? `+${state.value.toFixed(2)}` : state.value.toFixed(2)}
                      </span>
                    </div>
                  </div>

                  {/* Bound sources list */}
                  <div className="mt-2.5 flex flex-wrap items-center gap-2">
                    {action.bindings.map((b) => (
                      <span
                        key={b.id}
                        className="inline-flex items-center gap-1.5 rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] px-2 py-1 font-mono text-[11px] text-[var(--mrk-ink-secondary)]"
                      >
                        <span>{b.label}</span>
                        <button
                          type="button"
                          onClick={() => setActions((prev) => removeBindingFromAction(prev, action.id, b.id))}
                          aria-label={`Unbind ${b.label} from ${action.name}`}
                          className="text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)] cursor-pointer"
                        >
                          <X className="h-3 w-3" aria-hidden="true" />
                        </button>
                      </span>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Add New Binding Control */}
          <div className="mt-5">
            <span className="block text-xs font-medium text-[var(--mrk-ink-secondary)]">Add Input Binding</span>
            <div className="mt-2 flex flex-wrap gap-2">
              <select
                aria-label="Select game action to bind"
                value={selectedActionId}
                onChange={(e) => {
                  setSelectedActionId(e.target.value);
                  setBindError(null);
                }}
                className="rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] px-3 py-2 text-xs text-[var(--mrk-ink)]"
              >
                {actions.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name}
                  </option>
                ))}
              </select>

              <select
                aria-label="Select hardware input source"
                value={selectedChoiceCode}
                onChange={(e) => {
                  setSelectedChoiceCode(e.target.value);
                  setBindError(null);
                }}
                className="rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] px-3 py-2 text-xs text-[var(--mrk-ink)]"
              >
                {AVAILABLE_BINDING_CHOICES.map((opt) => (
                  <option key={opt.code} value={opt.code}>
                    {opt.device}: {opt.label}
                  </option>
                ))}
              </select>

              <button
                type="button"
                onClick={handleAddBinding}
                className="inline-flex items-center gap-1 rounded-md mrk-btn-primary px-3.5 py-2 text-xs font-semibold text-white whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Bind Input</span>
              </button>
            </div>
            {bindError && (
              <p role="alert" className="mt-1.5 text-xs text-rose-400">
                {bindError}
              </p>
            )}
          </div>
        </div>

        {/* Right 5 Cols: Live Multi-Device Input Test Surface + Rust Code */}
        <div className="flex flex-col gap-6 lg:col-span-5">
          <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6">
            <h3 className="font-display text-base font-semibold text-[var(--mrk-ink)]">
              Unified Input Test Harness
            </h3>
            <p className="mt-1 text-xs text-[var(--mrk-muted)]">
              Click the capture pad to test real keyboard keys and mouse movement, or test virtual
              buttons and gamepad axes below.
            </p>

            {/* Real Keyboard & Mouse Capture Pad */}
            <button
              type="button"
              onFocus={() => setCaptureFocused(true)}
              onBlur={() => {
                setCaptureFocused(false);
                setRawInput((prev) => ({
                  ...prev,
                  pressedKeys: [],
                  pressedMouseButtons: [],
                  mouseDeltaX: 0,
                }));
              }}
              onMouseDown={(e) => {
                const btn = e.button === 2 ? 'MouseRight' : 'MouseLeft';
                setRawInput((prev) => ({
                  ...prev,
                  pressedMouseButtons: prev.pressedMouseButtons.includes(btn)
                    ? prev.pressedMouseButtons
                    : [...prev.pressedMouseButtons, btn],
                }));
              }}
              onMouseUp={() =>
                setRawInput((prev) => ({ ...prev, pressedMouseButtons: [] }))
              }
              onMouseMove={(e) => {
                if (!captureFocused) return;
                setRawInput((prev) => ({ ...prev, mouseDeltaX: e.movementX }));
              }}
              className={`mt-4 flex w-full flex-col items-center justify-center rounded-md border px-4 py-4 text-center transition-colors cursor-pointer ${
                captureFocused
                  ? 'border-[var(--mrk-accent)] bg-[var(--mrk-surface-2)] text-[var(--mrk-ink)]'
                  : 'border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] text-[var(--mrk-muted)] hover:border-[var(--mrk-border-strong)]'
              }`}
            >
              <div className="flex items-center gap-3">
                <Keyboard className="h-4 w-4 text-[var(--mrk-accent)]" aria-hidden="true" />
                <Mouse className="h-4 w-4 text-[var(--mrk-accent)]" aria-hidden="true" />
              </div>
              <span className="mt-2 text-xs font-medium">
                {captureFocused
                  ? 'Capture Armed — Press W/A/S/D, Space, E, or Move Mouse'
                  : 'Click to Arm Live Keyboard & Mouse Capture'}
              </span>
            </button>

            {/* Quick Toggle Triggers for Testing */}
            <div className="mt-4 space-y-4">
              <div>
                <span className="text-[11px] font-medium text-[var(--mrk-muted)]">
                  Simulated Key / Gamepad Triggers
                </span>
                <div className="mt-2 flex flex-wrap gap-2">
                  {[
                    { label: 'Hold W', onClick: () => toggleSimulatedKey('KeyW'), active: rawInput.pressedKeys.includes('KeyW') },
                    { label: 'Hold Space', onClick: () => toggleSimulatedKey('Space'), active: rawInput.pressedKeys.includes('Space') },
                    { label: 'Hold Key E', onClick: () => toggleSimulatedKey('KeyE'), active: rawInput.pressedKeys.includes('KeyE') },
                    { label: 'Gamepad A', onClick: () => toggleGamepadButton('GamepadSouth'), active: rawInput.gamepadButtons.includes('GamepadSouth') },
                  ].map((btn) => (
                    <button
                      key={btn.label}
                      type="button"
                      onClick={btn.onClick}
                      aria-pressed={btn.active}
                      className={`rounded border px-2.5 py-1.5 font-mono text-[11px] transition-colors cursor-pointer ${
                        btn.active
                          ? 'border-[var(--mrk-brand-light)] mrk-btn-primary text-white font-semibold'
                          : 'border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] text-[var(--mrk-ink-secondary)] hover:bg-[var(--mrk-hover)]'
                      }`}
                    >
                      {btn.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Gamepad Analog Axis Sliders */}
              <div className="space-y-3 border-t border-[var(--mrk-border)] pt-3">
                <div className="flex items-center gap-2 text-xs font-medium text-[var(--mrk-ink-secondary)]">
                  <Gamepad2 className="h-4 w-4 text-[var(--mrk-accent)]" aria-hidden="true" />
                  <span>Gamepad Analog Axes (Deadzone Tested)</span>
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-[var(--mrk-muted)] font-mono tabular-nums">
                    <label htmlFor="gp-left-y">Left Stick Y (Move Forward)</label>
                    <span>{rawInput.gamepadAxes.leftY.toFixed(2)}</span>
                  </div>
                  <input
                    id="gp-left-y"
                    type="range"
                    min={-1}
                    max={1}
                    step={0.02}
                    value={rawInput.gamepadAxes.leftY}
                    onChange={(e) =>
                      setRawInput((prev) => ({
                        ...prev,
                        gamepadAxes: { ...prev.gamepadAxes, leftY: Number(e.target.value) },
                      }))
                    }
                    className="monorok-range mt-1.5 w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-[var(--mrk-muted)] font-mono tabular-nums">
                    <label htmlFor="gp-r2">Right Trigger R2 (Primary Action)</label>
                    <span>{rawInput.gamepadAxes.r2.toFixed(2)}</span>
                  </div>
                  <input
                    id="gp-r2"
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={rawInput.gamepadAxes.r2}
                    onChange={(e) =>
                      setRawInput((prev) => ({
                        ...prev,
                        gamepadAxes: { ...prev.gamepadAxes, r2: Number(e.target.value) },
                      }))
                    }
                    className="monorok-range mt-1.5 w-full"
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-5">
            <h3 className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
              Safe Rust Input Abstraction
            </h3>
            <pre className="mt-3 overflow-x-auto rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-3.5 font-mono text-[11px] leading-relaxed text-[var(--mrk-ink)]">
              <code>{RUST_INPUT_ABSTRACTION_CODE}</code>
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
