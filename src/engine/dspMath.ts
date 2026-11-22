export interface AudioDspParams {
  occlusionHz: number; // 300 .. 16000 Hz
  reverbMix: number; // 0 .. 100 %
  azimuthDeg: number; // -90 .. +90 deg
  masterGainDb: number; // -24 .. 0 dB
}

export interface DspNodeInfo {
  id: string;
  label: string;
  stage: string;
  metric: string;
  cpuBudgetUs: number;
}

export interface MiddlewareComparisonRow {
  metric: string;
  monorok: string;
  fmod: string;
  wwise: string;
}

export const DEFAULT_DSP_PARAMS: AudioDspParams = {
  occlusionHz: 4200,
  reverbMix: 38,
  azimuthDeg: -18,
  masterGainDb: -6,
};

export function dbToLinear(db: number): number {
  return Math.pow(10, db / 20);
}

export function azimuthToPan(azimuthDeg: number): number {
  return Math.max(-1, Math.min(1, azimuthDeg / 90));
}

export function computeItdMicroseconds(azimuthDeg: number): number {
  // Simplified Woodworth interaural time difference (~650us max at +/-90 deg)
  const rad = (Math.max(-90, Math.min(90, azimuthDeg)) * Math.PI) / 180;
  return Math.round(Math.sin(rad) * 650);
}

export function buildDspPipelineNodes(params: AudioDspParams): DspNodeInfo[] {
  const itd = computeItdMicroseconds(params.azimuthDeg);
  return [
    {
      id: 'source-bus',
      label: 'Voice Arena',
      stage: '128 Lock-Free Voices',
      metric: '48 kHz · f32',
      cpuBudgetUs: 92,
    },
    {
      id: 'occlusion',
      label: 'Geometry Occlusion',
      stage: '2-Pole Biquad LPF',
      metric: `${params.occlusionHz.toLocaleString()} Hz`,
      cpuBudgetUs: 44,
    },
    {
      id: 'hrtf',
      label: 'Binaural HRTF',
      stage: 'ITD + Ear Shadow',
      metric: `${params.azimuthDeg > 0 ? '+' : ''}${params.azimuthDeg}° (${itd >= 0 ? '+' : ''}${itd} µs)`,
      cpuBudgetUs: 138,
    },
    {
      id: 'reverb',
      label: 'FDN Room Reverb',
      stage: '8-Line Hadamard',
      metric: `${params.reverbMix}% Wet`,
      cpuBudgetUs: 185,
    },
    {
      id: 'master',
      label: 'Master Limiter',
      stage: 'True-Peak Lookahead',
      metric: `${params.masterGainDb} dB`,
      cpuBudgetUs: 31,
    },
  ];
}

/**
 * Generates a deterministic preview waveform for the DSP oscilloscope when audio is idle,
 * reflecting the current occlusion cutoff, reverb tail, and master gain.
 */
export function synthesizePreviewWaveform(
  params: AudioDspParams,
  phase: number,
  sampleCount: number = 128,
): number[] {
  const gain = dbToLinear(params.masterGainDb);
  const brightness = Math.min(1, Math.max(0.08, (params.occlusionHz - 300) / 15700));
  const tail = params.reverbMix / 100;
  const out: number[] = new Array(sampleCount);

  for (let i = 0; i < sampleCount; i++) {
    const t = (i / sampleCount) * Math.PI * 4 + phase;
    const fundamental = Math.sin(t) * 0.58;
    const harmonic2 = Math.sin(t * 2.5 + 0.4) * 0.24 * brightness;
    const harmonic3 = Math.sin(t * 5.2 - 0.8) * 0.14 * brightness * brightness;
    const shimmer = Math.cos(t * 1.35 - phase * 0.5) * 0.22 * tail;
    const envelope = 0.72 + 0.28 * Math.sin((i / sampleCount) * Math.PI);
    out[i] = Math.max(-1, Math.min(1, (fundamental + harmonic2 + harmonic3 + shimmer) * gain * envelope));
  }
  return out;
}

export const AUDIO_MIDDLEWARE_COMPARISON: MiddlewareComparisonRow[] = [
  {
    metric: 'Licensing & Royalties',
    monorok: 'In-house / Zero Fees',
    fmod: 'Commercial Tiered License',
    wwise: 'Per-Title Commercial License',
  },
  {
    metric: 'Runtime Memory Safety',
    monorok: 'Safe Rust DSP Graph',
    fmod: 'Closed C++ Binary Blob',
    wwise: 'Closed C++ SDK',
  },
  {
    metric: 'FFI & Bindings Overhead',
    monorok: 'Zero (Native Rust Crate)',
    fmod: 'C ABI Wrapper Required',
    wwise: 'C++ Bridge + Wrapper',
  },
  {
    metric: 'Binary Size Overhead',
    monorok: '~420 KB Stripped',
    fmod: '~3.8 MB Shared Libs',
    wwise: '~5.2 MB Shared Libs',
  },
  {
    metric: 'Deterministic Audio Clock',
    monorok: 'Sample-Exact Frame Sync',
    fmod: 'Async Thread Clock',
    wwise: 'Async Thread Clock',
  },
];
