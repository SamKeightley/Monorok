import { useEffect, useMemo, useRef, useState } from 'react';
import { Volume2, VolumeX } from 'lucide-react';
import {
  AUDIO_MIDDLEWARE_COMPARISON,
  AudioDspParams,
  buildDspPipelineNodes,
  DEFAULT_DSP_PARAMS,
  synthesizePreviewWaveform,
} from '../engine/dspMath';
import { MonorokAudioPreview, SoundCueId } from '../engine/audioEngine';

export function AudioSection() {
  const [params, setParams] = useState<AudioDspParams>(DEFAULT_DSP_PARAMS);
  const [dronePlaying, setDronePlaying] = useState(false);
  const [lastCueLabel, setLastCueLabel] = useState<string>('Idle (Preview Waveform)');

  const engineRef = useRef<MonorokAudioPreview | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const paramsRef = useRef<AudioDspParams>(params);
  const droneRef = useRef<boolean>(dronePlaying);

  paramsRef.current = params;
  droneRef.current = dronePlaying;

  useEffect(() => {
    const engine = new MonorokAudioPreview();
    engineRef.current = engine;
    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    engineRef.current?.updateParams(params);
  }, [params]);

  // Draw deterministic preview waveform when idle or live Web Audio analyser when playing
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = 640;
    const height = 160;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = width * dpr;
    canvas.height = height * dpr;

    const timeBuf = new Float32Array(256);

    const drawFrame = (phase: number) => {
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#09090B';
      ctx.fillRect(0, 0, width, height);

      // Center zero-crossing reference rule
      ctx.strokeStyle = 'rgba(255,255,255,0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();

      const hasLiveSignal = engineRef.current?.readWaveform(timeBuf) ?? false;
      const samples = hasLiveSignal
        ? Array.from(timeBuf)
        : synthesizePreviewWaveform(paramsRef.current, phase, 128);

      ctx.strokeStyle = hasLiveSignal ? '#4AA8DE' : '#D1D5DB';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < samples.length; i++) {
        const x = (i / (samples.length - 1)) * width;
        const y = height / 2 - samples[i] * (height * 0.4);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };

    // Always paint immediately on parameter change
    drawFrame(0.35);

    if (!dronePlaying) return;

    let rafId = 0;
    let phase = 0.35;
    const loop = () => {
      phase += 0.08;
      drawFrame(phase);
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [params, dronePlaying]);

  const nodes = useMemo(() => buildDspPipelineNodes(params), [params]);
  const totalCpuUs = useMemo(
    () => nodes.reduce((sum, n) => sum + n.cpuBudgetUs, 0),
    [nodes],
  );

  const handleToggleDrone = () => {
    if (!engineRef.current) return;
    if (dronePlaying) {
      engineRef.current.stopDrone();
      setDronePlaying(false);
      setLastCueLabel('Stopped');
    } else {
      engineRef.current.startDrone(params);
      setDronePlaying(true);
      setLastCueLabel('Ambient Drone Active');
    }
  };

  const handleTriggerCue = (cue: SoundCueId, label: string) => {
    engineRef.current?.triggerCue(cue, params);
    setLastCueLabel(`Triggered: ${label}`);
  };

  return (
    <section id="audio" className="border-b border-[var(--mrk-border)] py-16 lg:py-24">
      <div className="mx-auto max-w-[1360px] px-6 lg:px-10">
        <div className="max-w-2xl">
          <h2 className="font-display text-3xl font-bold tracking-tight text-[var(--mrk-ink)] sm:text-4xl">
            04. In-House Spatial Audio Engine
          </h2>
          <p className="mt-3 text-base leading-relaxed text-[var(--mrk-muted)]">
            Built natively in Safe Rust (<code className="text-[var(--mrk-ink)]">monorok-audio</code>) to
            replace FMOD and Wwise with zero commercial royalties, zero C++ ABI friction, and a
            lock-free real-time DSP signal graph.
          </p>
        </div>

        {/* Interactive DSP Graph + Live Web Audio Audition */}
        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Left 7 Cols: DSP Pipeline + Oscilloscope + Audition Controls */}
          <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6 lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
                  Lock-Free DSP Signal Graph
                </h3>
                <p className="mt-0.5 text-xs text-[var(--mrk-muted)]">
                  Audition Monorok&apos;s DSP routing live in your browser via Web Audio API.
                </p>
              </div>
              <span className="font-mono text-xs tabular-nums text-[var(--mrk-accent)]">
                {totalCpuUs} µs / 5.33 ms audio block
              </span>
            </div>

            {/* 5-Stage Signal Chain Strip */}
            <div className="mt-5 grid grid-cols-1 gap-2 sm:grid-cols-5">
              {nodes.map((node, index) => (
                <div
                  key={node.id}
                  className="rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-3"
                >
                  <span className="font-mono text-[10px] text-[var(--mrk-muted)]">
                    0{index + 1} · {node.cpuBudgetUs} µs
                  </span>
                  <p className="mt-1 font-display text-xs font-semibold text-[var(--mrk-ink)]">
                    {node.label}
                  </p>
                  <p className="mt-0.5 text-[11px] text-[var(--mrk-muted)]">{node.stage}</p>
                  <p className="mt-2 font-mono text-[11px] tabular-nums text-[var(--mrk-accent)]">
                    {node.metric}
                  </p>
                </div>
              ))}
            </div>

            {/* Waveform Canvas */}
            <div className="mt-5 overflow-hidden rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)]">
              <canvas
                ref={canvasRef}
                data-testid="audio-waveform-canvas"
                aria-label="Audio DSP output waveform oscilloscope"
                className="block h-36 w-full"
              />
            </div>

            {/* Sound Triggers & Ambient Drone Toggle */}
            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleToggleDrone}
                  aria-pressed={dronePlaying}
                  className="inline-flex items-center gap-1.5 rounded-md mrk-btn-primary px-3.5 py-2 text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {dronePlaying ? (
                    <>
                      <VolumeX className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Stop Ambient Drone</span>
                    </>
                  ) : (
                    <>
                      <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Start Ambient Drone</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => handleTriggerCue('cavern', 'Cavern Resonance')}
                  className="rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-2 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Cavern Chord
                </button>

                <button
                  type="button"
                  onClick={() => handleTriggerCue('footstep', 'Basalt Footstep')}
                  className="rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-2 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Basalt Footstep
                </button>

                <button
                  type="button"
                  onClick={() => handleTriggerCue('impact', 'Monolith Impact')}
                  className="rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-2 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Sub-Bass Impact
                </button>
              </div>

              <span className="font-mono text-[11px] text-[var(--mrk-muted)]">{lastCueLabel}</span>
            </div>

            {/* Interactive DSP Parameter Sliders */}
            <div className="mt-6 grid grid-cols-1 gap-5 border-t border-[var(--mrk-border)] pt-5 sm:grid-cols-2">
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="dsp-occlusion" className="font-medium text-[var(--mrk-ink-secondary)]">
                    Occlusion Lowpass Cutoff
                  </label>
                  <span className="font-mono tabular-nums text-[var(--mrk-ink)]">
                    {params.occlusionHz.toLocaleString()} Hz
                  </span>
                </div>
                <input
                  id="dsp-occlusion"
                  type="range"
                  min={300}
                  max={16000}
                  step={100}
                  value={params.occlusionHz}
                  onChange={(e) =>
                    setParams((prev) => ({ ...prev, occlusionHz: Number(e.target.value) }))
                  }
                  className="monorok-range mt-2 w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="dsp-reverb" className="font-medium text-[var(--mrk-ink-secondary)]">
                    Hadamard Room Reverb Mix
                  </label>
                  <span className="font-mono tabular-nums text-[var(--mrk-ink)]">{params.reverbMix}%</span>
                </div>
                <input
                  id="dsp-reverb"
                  type="range"
                  min={0}
                  max={100}
                  step={2}
                  value={params.reverbMix}
                  onChange={(e) =>
                    setParams((prev) => ({ ...prev, reverbMix: Number(e.target.value) }))
                  }
                  className="monorok-range mt-2 w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="dsp-azimuth" className="font-medium text-[var(--mrk-ink-secondary)]">
                    HRTF Spatial Azimuth
                  </label>
                  <span className="font-mono tabular-nums text-[var(--mrk-ink)]">
                    {params.azimuthDeg > 0 ? `+${params.azimuthDeg}°` : `${params.azimuthDeg}°`}
                  </span>
                </div>
                <input
                  id="dsp-azimuth"
                  type="range"
                  min={-90}
                  max={90}
                  step={2}
                  value={params.azimuthDeg}
                  onChange={(e) =>
                    setParams((prev) => ({ ...prev, azimuthDeg: Number(e.target.value) }))
                  }
                  className="monorok-range mt-2 w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="dsp-gain" className="font-medium text-[var(--mrk-ink-secondary)]">
                    Master Bus Gain
                  </label>
                  <span className="font-mono tabular-nums text-[var(--mrk-ink)]">
                    {params.masterGainDb} dB
                  </span>
                </div>
                <input
                  id="dsp-gain"
                  type="range"
                  min={-24}
                  max={0}
                  step={1}
                  value={params.masterGainDb}
                  onChange={(e) =>
                    setParams((prev) => ({ ...prev, masterGainDb: Number(e.target.value) }))
                  }
                  className="monorok-range mt-2 w-full"
                />
              </div>
            </div>
          </div>

          {/* Right 5 Cols: Middleware Replacement Matrix */}
          <div className="flex flex-col justify-between rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6 lg:col-span-5">
            <div>
              <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
                Replacing FMOD &amp; Wwise
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--mrk-muted)]">
                Commercial audio middleware introduces opaque C++ runtimes, licensing tiers across
                multiple games, and async thread drift. Monorok owns the full signal path down to
                WASAPI, PipeWire, and CoreAudio.
              </p>

              <div className="mt-6 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[var(--mrk-border)] text-[var(--mrk-muted)]">
                      <th className="py-2.5 pr-3 font-medium">Dimension</th>
                      <th className="py-2.5 pr-3 font-semibold text-[var(--mrk-accent)]">Monorok</th>
                      <th className="py-2.5 pr-3 font-medium">FMOD</th>
                      <th className="py-2.5 font-medium">Wwise</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {AUDIO_MIDDLEWARE_COMPARISON.map((row) => (
                      <tr key={row.metric}>
                        <td className="py-3 pr-3 font-medium text-[var(--mrk-ink-secondary)]">{row.metric}</td>
                        <td className="py-3 pr-3 font-medium text-[var(--mrk-ink)]">{row.monorok}</td>
                        <td className="py-3 pr-3 text-[var(--mrk-muted)]">{row.fmod}</td>
                        <td className="py-3 text-[var(--mrk-muted)]">{row.wwise}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="mt-6 border-t border-[var(--mrk-border)] pt-4 text-xs text-[var(--mrk-muted)]">
              OS Hardware Output Bridges: <span className="text-[var(--mrk-ink-secondary)]">WASAPI · PipeWire/ALSA · CoreAudio</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
