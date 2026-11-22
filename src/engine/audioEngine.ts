import { AudioDspParams, azimuthToPan, dbToLinear } from './dspMath';

export type SoundCueId = 'cavern' | 'footstep' | 'impact';

/**
 * Browser Web Audio API implementation mirroring Monorok's lock-free DSP graph:
 * Source Bus -> Geometry Occlusion (Biquad LPF) -> Stereo Panner -> Dry/Wet Reverb -> Master Limiter
 */
export class MonorokAudioPreview {
  private ctx: AudioContext | null = null;
  private filter: BiquadFilterNode | null = null;
  private panner: StereoPannerNode | null = null;
  private dryGain: GainNode | null = null;
  private wetGain: GainNode | null = null;
  private convolver: ConvolverNode | null = null;
  private masterGain: GainNode | null = null;
  private analyser: AnalyserNode | null = null;
  private droneNodes: { osc1: OscillatorNode; osc2: OscillatorNode; gain: GainNode } | null = null;

  private ensureContext(params: AudioDspParams): AudioContext {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      this.ctx = ctx;

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.Q.value = 0.85;

      const panner = ctx.createStereoPanner();
      const dryGain = ctx.createGain();
      const wetGain = ctx.createGain();
      const convolver = ctx.createConvolver();
      convolver.buffer = this.buildImpulseResponse(ctx, 2.2, 2.8);

      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -3;
      limiter.knee.value = 6;
      limiter.ratio.value = 12;

      const masterGain = ctx.createGain();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;

      // Graph routing
      filter.connect(panner);
      panner.connect(dryGain);
      panner.connect(convolver);
      convolver.connect(wetGain);
      dryGain.connect(limiter);
      wetGain.connect(limiter);
      limiter.connect(masterGain);
      masterGain.connect(analyser);
      analyser.connect(ctx.destination);

      this.filter = filter;
      this.panner = panner;
      this.dryGain = dryGain;
      this.wetGain = wetGain;
      this.convolver = convolver;
      this.masterGain = masterGain;
      this.analyser = analyser;

      this.updateParams(params);
    }

    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  private buildImpulseResponse(ctx: AudioContext, durationSec: number, decay: number): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * durationSec);
    const impulse = ctx.createBuffer(2, length, ctx.sampleRate);
    // Deterministic pseudo-random hall impulse
    let seed = 0x1337beef;
    const nextRand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return (seed / 0xffffffff) * 2 - 1;
    };

    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        const env = Math.pow(1 - i / length, decay);
        data[i] = nextRand() * env * 0.45;
      }
    }
    return impulse;
  }

  public updateParams(params: AudioDspParams): void {
    if (!this.ctx || !this.filter || !this.panner || !this.dryGain || !this.wetGain || !this.masterGain) {
      return;
    }
    const now = this.ctx.currentTime;
    this.filter.frequency.setTargetAtTime(params.occlusionHz, now, 0.02);
    this.panner.pan.setTargetAtTime(azimuthToPan(params.azimuthDeg), now, 0.02);
    const wet = params.reverbMix / 100;
    this.dryGain.gain.setTargetAtTime(1 - wet * 0.45, now, 0.02);
    this.wetGain.gain.setTargetAtTime(wet * 0.9, now, 0.02);
    this.masterGain.gain.setTargetAtTime(dbToLinear(params.masterGainDb), now, 0.02);
  }

  public triggerCue(cue: SoundCueId, params: AudioDspParams): void {
    const ctx = this.ensureContext(params);
    if (!this.filter) return;
    const now = ctx.currentTime;

    if (cue === 'cavern') {
      // Resonant monolithic chord swell
      const freqs = [110, 164.81, 220];
      freqs.forEach((f, idx) => {
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = idx === 0 ? 'triangle' : 'sine';
        osc.frequency.setValueAtTime(f, now);
        g.gain.setValueAtTime(0.0001, now);
        g.gain.exponentialRampToValueAtTime(0.16 / (idx + 1), now + 0.08);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 1.45);
        osc.connect(g);
        g.connect(this.filter!);
        osc.start(now);
        osc.stop(now + 1.5);
      });
    } else if (cue === 'footstep') {
      // Filtered transient burst simulating stone boot impact
      const bufferSize = Math.floor(ctx.sampleRate * 0.14);
      const noiseBuf = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
      const out = noiseBuf.getChannelData(0);
      let s = 0x51a7b3;
      for (let i = 0; i < bufferSize; i++) {
        s = (Math.imul(s, 1103515245) + 12345) >>> 0;
        const env = Math.pow(1 - i / bufferSize, 3.2);
        out[i] = ((s / 0xffffffff) * 2 - 1) * env;
      }
      const src = ctx.createBufferSource();
      src.buffer = noiseBuf;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(920, now);
      bp.Q.value = 1.4;
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.55, now);
      src.connect(bp);
      bp.connect(g);
      g.connect(this.filter);
      src.start(now);
    } else {
      // Sub-bass monolith impact
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(145, now);
      osc.frequency.exponentialRampToValueAtTime(34, now + 0.45);
      g.gain.setValueAtTime(0.55, now);
      g.gain.exponentialRampToValueAtTime(0.0001, now + 0.65);
      osc.connect(g);
      g.connect(this.filter);
      osc.start(now);
      osc.stop(now + 0.68);
    }
  }

  public startDrone(params: AudioDspParams): void {
    const ctx = this.ensureContext(params);
    if (!this.filter || this.droneNodes) return;
    const now = ctx.currentTime;

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const gain = ctx.createGain();

    osc1.type = 'sawtooth';
    osc1.frequency.setValueAtTime(55, now);
    osc2.type = 'triangle';
    osc2.frequency.setValueAtTime(82.41, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.11, now + 0.25);

    osc1.connect(gain);
    osc2.connect(gain);
    gain.connect(this.filter);

    osc1.start(now);
    osc2.start(now);

    this.droneNodes = { osc1, osc2, gain };
  }

  public stopDrone(): void {
    if (!this.ctx || !this.droneNodes) return;
    const now = this.ctx.currentTime;
    const { osc1, osc2, gain } = this.droneNodes;
    gain.gain.cancelScheduledValues(now);
    gain.gain.setTargetAtTime(0.0001, now, 0.06);
    setTimeout(() => {
      try {
        osc1.stop();
        osc2.stop();
        osc1.disconnect();
        osc2.disconnect();
        gain.disconnect();
      } catch {
        // Ignore already stopped oscillators
      }
    }, 180);
    this.droneNodes = null;
  }

  public readWaveform(out: Float32Array<ArrayBuffer>): boolean {
    if (!this.analyser || !this.ctx || this.ctx.state !== 'running') return false;
    this.analyser.getFloatTimeDomainData(out);
    // Check if there is non-silent energy
    let peak = 0;
    for (let i = 0; i < out.length; i++) {
      const a = Math.abs(out[i]);
      if (a > peak) peak = a;
    }
    return peak > 0.002;
  }

  public dispose(): void {
    this.stopDrone();
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
