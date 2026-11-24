//! Per-voice 3D spatial audio graph (`AUD-001`..`AUD-007`):
//! - 4-point Catmull-Rom / Hermite cubic pitch & Doppler resampling (`sample_hermite_4pt`).
//! - Exact 3D relative-velocity Doppler shift (`compute_doppler_pitch_ratio`).
//! - 5-ray portal/head acoustic obstruction & diffraction solver (`compute_multi_ray_obstruction`).
//! - Per-voice Woodworth ITD binaural panner + 2-pole Butterworth occlusion/air-absorption filter.
//! - Multi-bus submixer (`Master`, `Music`, `Sfx`, `Voice`, `Ambient`) with sidechain envelope ducking
//!   (`Voice` + `Sfx` -> `Music`), `HadamardFdnReverb` send, and `LookaheadTruePeakLimiter`.

use monorok_core::Vec3;

use crate::{
    db_to_linear, spatialize_emitter_3d, AudioBus, BinauralPanner, BiquadLowpass,
    HadamardFdnReverb, OnePoleSmoother, DEFAULT_SAMPLE_RATE, MAX_HARDWARE_VOICES,
};

/// Speed of sound in dry air at 20 °C (`m/s`).
pub const SPEED_OF_SOUND_MPS: f32 = 343.0;
const LIMITER_LOOKAHEAD_FRAMES: usize = 64;
const MAX_BLOCK_FRAMES: usize = 512;

/// 4-point Hermite / Catmull-Rom cubic interpolation of `pcm` at fractional frame `cursor`.
#[must_use]
pub fn sample_hermite_4pt(pcm: &[f32], cursor: f64, looping: bool) -> Option<f32> {
    let len = pcm.len();
    if len == 0 {
        return None;
    }
    let idx0 = if looping {
        (cursor.rem_euclid(len as f64)) as usize
    } else {
        if cursor < 0.0 || (cursor as usize) >= len {
            return None;
        }
        cursor as usize
    };
    let frac = (if looping {
        cursor.rem_euclid(len as f64)
    } else {
        cursor
    } - (idx0 as f64)) as f32;

    let fetch = |offset: isize| -> f32 {
        let raw = (idx0 as isize) + offset;
        if looping {
            pcm[raw.rem_euclid(len as isize) as usize]
        } else {
            pcm[raw.clamp(0, (len - 1) as isize) as usize]
        }
    };

    let ym1 = fetch(-1);
    let y0 = fetch(0);
    let y1 = fetch(1);
    let y2 = fetch(2);

    // 4-point, 3rd-order Hermite polynomial (`Olli Niemitalo` formulation).
    let c0 = y0;
    let c1 = 0.5 * (y1 - ym1);
    let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
    Some(((c3 * frac + c2) * frac + c1) * frac + c0)
}

/// Computes physical 3D Doppler pitch ratio `(c + v_listener_radial) / (c + v_emitter_radial)`,
/// clamped to `[0.5, 2.0]` to avoid supersonic divide-by-zero (`AUD-003`).
#[must_use]
pub fn compute_doppler_pitch_ratio(
    listener_pos: Vec3,
    listener_vel: Vec3,
    emitter_pos: Vec3,
    emitter_vel: Vec3,
    doppler_scale: f32,
) -> f32 {
    let scale = doppler_scale.clamp(0.0, 4.0);
    if scale <= 1e-5 {
        return 1.0;
    }
    let to_emitter = emitter_pos - listener_pos;
    let dist = to_emitter.length();
    if dist < 1e-4 {
        return 1.0;
    }
    let dir = to_emitter / dist;
    let v_l = (listener_vel.dot(dir) * scale).clamp(-250.0, 250.0);
    let v_s = (emitter_vel.dot(dir) * scale).clamp(-250.0, 250.0);
    ((SPEED_OF_SOUND_MPS + v_l) / (SPEED_OF_SOUND_MPS + v_s)).clamp(0.5, 2.0)
}

/// Casts 5 acoustic rays (center, left/right ear, upper diffraction, lateral portal) using
/// `ray_blocked(origin, target) -> bool` and returns `(obstruction_0_to_1, lowpass_cutoff_hz)`.
#[must_use]
pub fn compute_multi_ray_obstruction<F>(
    listener_pos: Vec3,
    listener_right: Vec3,
    emitter_pos: Vec3,
    ray_blocked: F,
) -> (f32, f32)
where
    F: Fn(Vec3, Vec3) -> bool,
{
    let r = listener_right.normalize_or_zero();
    let ear_l = listener_pos - r * 0.09;
    let ear_r = listener_pos + r * 0.09;
    let portal_up = emitter_pos + Vec3::Y * 0.45;
    let portal_side = emitter_pos + r * 0.35;

    let probes = [
        (listener_pos, emitter_pos, 0.36_f32),
        (ear_l, emitter_pos, 0.20),
        (ear_r, emitter_pos, 0.20),
        (listener_pos + Vec3::Y * 0.25, portal_up, 0.12),
        (listener_pos, portal_side, 0.12),
    ];

    let mut blocked_weight = 0.0_f32;
    for &(orig, dst, w) in &probes {
        if ray_blocked(orig, dst) {
            blocked_weight += w;
        }
    }
    let obstruction = blocked_weight.clamp(0.0, 1.0);
    // Exponential frequency mapping: 18 kHz clear -> 450 Hz fully occluded behind stone wall.
    let cutoff_hz = 18_000.0 * (450.0_f32 / 18_000.0).powf(obstruction);
    (obstruction, cutoff_hz)
}

/// 3D axis-aligned acoustic reverb volume (`Daggerfall` dungeons, `Noolith` concrete bunkers)
/// with smooth `blend_margin_m` falloff and priority-weighted mixing (`AUD-006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReverbZone3D {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub blend_margin_m: f32,
    pub wet_mix: f32,
    pub feedback: f32,
    pub priority: u8,
}

impl ReverbZone3D {
    /// Computes `[0.0, 1.0]` listener containment weight (`1.0` inside core box, linear ramp across `blend_margin_m`).
    #[must_use]
    pub fn weight_at(&self, listener_pos: Vec3) -> f32 {
        let d = (listener_pos - self.center).abs() - self.half_extents.max(Vec3::ZERO);
        let outside_dist = Vec3::new(d.x.max(0.0), d.y.max(0.0), d.z.max(0.0)).length();
        if outside_dist <= 0.0 {
            1.0
        } else if self.blend_margin_m > 1e-4 && outside_dist < self.blend_margin_m {
            1.0 - (outside_dist / self.blend_margin_m)
        } else {
            0.0
        }
    }
}

/// Evaluates overlapping [`ReverbZone3D`] volumes around `listener_pos`, blending `(wet_mix, feedback)`
/// seamlessly from `(outdoor_wet, outdoor_feedback)` into interior rooms/caverns (`AUD-006`).
#[must_use]
pub fn evaluate_reverb_zones(
    zones: &[ReverbZone3D],
    listener_pos: Vec3,
    outdoor_wet: f32,
    outdoor_feedback: f32,
) -> (f32, f32) {
    let mut best_weight = 0.0_f32;
    let mut weighted_wet = 0.0_f32;
    let mut weighted_fb = 0.0_f32;
    let mut weight_sum = 0.0_f32;
    for z in zones {
        let w = z.weight_at(listener_pos);
        if w > 0.0 {
            let prio_scale = 1.0 + f32::from(z.priority) * 0.25;
            let pw = w * prio_scale;
            best_weight = best_weight.max(w);
            weighted_wet += z.wet_mix.clamp(0.0, 1.0) * pw;
            weighted_fb += z.feedback.clamp(0.0, 0.94) * pw;
            weight_sum += pw;
        }
    }
    if weight_sum <= 1e-6 {
        return (
            outdoor_wet.clamp(0.0, 1.0),
            outdoor_feedback.clamp(0.0, 0.94),
        );
    }
    let zone_wet = weighted_wet / weight_sum;
    let zone_fb = weighted_fb / weight_sum;
    let t = best_weight.clamp(0.0, 1.0);
    (
        outdoor_wet + (zone_wet - outdoor_wet) * t,
        outdoor_feedback + (zone_fb - outdoor_feedback) * t,
    )
}

/// Envelope-following sidechain compressor for bus ducking (e.g. `Voice`/`Sfx` ducking `Music`).
#[derive(Clone, Copy, Debug)]
pub struct SidechainCompressor {
    pub enabled: bool,
    threshold_lin: f32,
    ratio: f32,
    attack_coeff: f32,
    release_coeff: f32,
    envelope: f32,
}

impl SidechainCompressor {
    #[must_use]
    pub fn new(
        sample_rate: f32,
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
    ) -> Self {
        let sr = sample_rate.max(8_000.0);
        let atk = (-1.0 / (sr * attack_ms.max(0.5) * 0.001)).exp();
        let rel = (-1.0 / (sr * release_ms.max(5.0) * 0.001)).exp();
        Self {
            enabled: true,
            threshold_lin: db_to_linear(threshold_db).max(1e-4),
            ratio: ratio.max(1.0),
            attack_coeff: atk,
            release_coeff: rel,
            envelope: 0.0,
        }
    }

    #[inline]
    pub fn next_duck_gain(&mut self, key_peak: f32) -> f32 {
        if !self.enabled {
            return 1.0;
        }
        let coeff = if key_peak > self.envelope {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.envelope = key_peak + coeff * (self.envelope - key_peak);
        if self.envelope <= self.threshold_lin {
            return 1.0;
        }
        let over_ratio = self.envelope / self.threshold_lin;
        let slope = 1.0 - (1.0 / self.ratio);
        over_ratio.powf(-slope).clamp(0.05, 1.0)
    }

    #[must_use]
    pub const fn current_envelope(&self) -> f32 {
        self.envelope
    }
}

/// Zero-allocation stereo lateral wall early-reflection / tunnel slapback delay (`19 ms` L / `28 ms` R)
/// modeling close parallel corridor walls before the diffuse `HadamardFdnReverb` tail (`AUD-009`).
#[derive(Clone, Debug)]
pub struct TunnelSlapbackDelay {
    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    tap_l: usize,
    tap_r: usize,
    cursor: usize,
    pub mix: f32,
    pub feedback: f32,
}

impl TunnelSlapbackDelay {
    #[must_use]
    pub fn new(sample_rate: f32, mix: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let cap = ((sr * 0.060) as usize).max(256);
        let tap_l = ((sr * 0.019) as usize).clamp(32, cap - 1);
        let tap_r = ((sr * 0.028) as usize).clamp(48, cap - 1);
        Self {
            ring_l: vec![0.0; cap],
            ring_r: vec![0.0; cap],
            tap_l,
            tap_r,
            cursor: 0,
            mix: mix.clamp(0.0, 0.85),
            feedback: 0.34,
        }
    }

    #[inline]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let cap = self.ring_l.len();
        let idx_l = (self.cursor + cap - self.tap_l) % cap;
        let idx_r = (self.cursor + cap - self.tap_r) % cap;
        let dl = self.ring_l[idx_l];
        let dr = self.ring_r[idx_r];
        // Cross-lateral corridor wall bounce (`L -> R` and `R -> L`).
        self.ring_l[self.cursor] = in_l + dr * self.feedback;
        self.ring_r[self.cursor] = in_r + dl * self.feedback;
        self.cursor = (self.cursor + 1) % cap;
        (in_l + dl * self.mix, in_r + dr * self.mix)
    }
}

/// Zero-allocation lookahead brickwall stereo peak limiter (`AUD-002`).
#[derive(Clone, Debug)]
pub struct LookaheadTruePeakLimiter {
    ceiling: f32,
    release_coeff: f32,
    gain: f32,
    delay_l: [f32; LIMITER_LOOKAHEAD_FRAMES],
    delay_r: [f32; LIMITER_LOOKAHEAD_FRAMES],
    cursor: usize,
}

impl LookaheadTruePeakLimiter {
    #[must_use]
    pub fn new(sample_rate: f32, ceiling_db: f32, release_ms: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            ceiling: db_to_linear(ceiling_db).clamp(0.1, 0.995),
            release_coeff: (-1.0 / (sr * release_ms.max(10.0) * 0.001)).exp(),
            gain: 1.0,
            delay_l: [0.0; LIMITER_LOOKAHEAD_FRAMES],
            delay_r: [0.0; LIMITER_LOOKAHEAD_FRAMES],
            cursor: 0,
        }
    }

    #[inline]
    pub fn process_stereo_frame(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let delayed_l = self.delay_l[self.cursor];
        let delayed_r = self.delay_r[self.cursor];
        self.delay_l[self.cursor] = in_l;
        self.delay_r[self.cursor] = in_r;
        self.cursor = (self.cursor + 1) % LIMITER_LOOKAHEAD_FRAMES;

        let peak = in_l.abs().max(in_r.abs());
        let target_gain = if peak > self.ceiling {
            self.ceiling / peak
        } else {
            1.0
        };
        if target_gain < self.gain {
            // Instant brickwall attack so peak at lookahead horizon never overshoots ceiling.
            self.gain = target_gain;
        } else {
            self.gain = 1.0 + self.release_coeff * (self.gain - 1.0);
        }
        (
            (delayed_l * self.gain).clamp(-self.ceiling, self.ceiling),
            (delayed_r * self.gain).clamp(-self.ceiling, self.ceiling),
        )
    }

    /// Processes a block directly without lookahead latency when immediate zero-delay limiting is desired.
    pub fn limit_block_in_place(&mut self, stereo: &mut [f32]) {
        for pair in stereo.chunks_exact_mut(2) {
            let peak = pair[0].abs().max(pair[1].abs());
            let target = if peak > self.ceiling {
                self.ceiling / peak
            } else {
                1.0
            };
            if target < self.gain {
                self.gain = target;
            } else {
                self.gain = 1.0 + self.release_coeff * (self.gain - 1.0);
            }
            pair[0] = (pair[0] * self.gain).clamp(-self.ceiling, self.ceiling);
            pair[1] = (pair[1] * self.gain).clamp(-self.ceiling, self.ceiling);
        }
    }
}

/// 3D listener state updated from the active camera / player transform + velocity (`AUD-003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioListener3d {
    pub position: Vec3,
    pub right: Vec3,
    pub velocity: Vec3,
}

impl Default for AudioListener3d {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            right: Vec3::X,
            velocity: Vec3::ZERO,
        }
    }
}

/// Descriptor for spawning a 3D spatialized or 2D bus voice (`AUD-002`, `AUD-003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialVoiceDesc {
    pub clip_id: u16,
    pub bus: AudioBus,
    pub gain_db: f32,
    pub base_pitch: f32,
    pub position: Vec3,
    pub velocity: Vec3,
    pub falloff_scale: f32,
    pub doppler_scale: f32,
    pub obstruction: f32,
    pub reverb_send: f32,
    pub spatialized: bool,
    pub looping: bool,
    pub priority: u8,
}

impl Default for SpatialVoiceDesc {
    fn default() -> Self {
        Self {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: -3.0,
            base_pitch: 1.0,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            falloff_scale: 0.08,
            doppler_scale: 1.0,
            obstruction: 0.0,
            reverb_send: 0.25,
            spatialized: true,
            looping: false,
            priority: 10,
        }
    }
}

#[derive(Clone, Debug)]
struct SpatialVoiceSlot {
    active: bool,
    desc: SpatialVoiceDesc,
    cutoff_override_hz: Option<f32>,
    transmission_gain: f32,
    cursor_frames: f64,
    gain_smoother: OnePoleSmoother,
    panner: BinauralPanner,
    lowpass: BiquadLowpass,
    effective_pitch: f32,
}

impl SpatialVoiceSlot {
    fn new_inactive(sample_rate: f32) -> Self {
        Self {
            active: false,
            desc: SpatialVoiceDesc::default(),
            cutoff_override_hz: None,
            transmission_gain: 1.0,
            cursor_frames: 0.0,
            gain_smoother: OnePoleSmoother::new(0.0, sample_rate, 6.0),
            panner: BinauralPanner::with_sample_rate(sample_rate, 0.0),
            lowpass: BiquadLowpass::new(sample_rate, 18_000.0),
            effective_pitch: 1.0,
        }
    }
}

/// Real-time zero-allocation 3D spatial audio graph with per-voice Woodworth ITD, Butterworth
/// occlusion/diffraction, 3D Doppler pitch, 4-point Hermite resampling, tunnel slapback early
/// reflections, sidechain bus ducking, and FDN reverb.
#[derive(Clone, Debug)]
pub struct SpatialAudioGraph {
    sample_rate: f32,
    listener: AudioListener3d,
    voices: Vec<SpatialVoiceSlot>,
    bus_gains: [f32; 5],
    pub music_ducker: SidechainCompressor,
    pub slapback: TunnelSlapbackDelay,
    pub reverb: HadamardFdnReverb,
    pub master_limiter: LookaheadTruePeakLimiter,
    bus_scratch_l: [[f32; MAX_BLOCK_FRAMES]; 5],
    bus_scratch_r: [[f32; MAX_BLOCK_FRAMES]; 5],
    reverb_send_l: [f32; MAX_BLOCK_FRAMES],
    reverb_send_r: [f32; MAX_BLOCK_FRAMES],
    stolen_voices: u64,
}

impl Default for SpatialAudioGraph {
    fn default() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE)
    }
}

impl SpatialAudioGraph {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let voices = (0..MAX_HARDWARE_VOICES)
            .map(|_| SpatialVoiceSlot::new_inactive(sr))
            .collect();
        Self {
            sample_rate: sr,
            listener: AudioListener3d::default(),
            voices,
            bus_gains: [1.0; 5],
            music_ducker: SidechainCompressor::new(sr, -20.0, 6.0, 4.0, 120.0),
            slapback: TunnelSlapbackDelay::new(sr, 0.24),
            reverb: HadamardFdnReverb::new(0.32, 0.78),
            master_limiter: LookaheadTruePeakLimiter::new(sr, -0.3, 80.0),
            bus_scratch_l: [[0.0; MAX_BLOCK_FRAMES]; 5],
            bus_scratch_r: [[0.0; MAX_BLOCK_FRAMES]; 5],
            reverb_send_l: [0.0; MAX_BLOCK_FRAMES],
            reverb_send_r: [0.0; MAX_BLOCK_FRAMES],
            stolen_voices: 0,
        }
    }

    pub fn set_listener(&mut self, listener: AudioListener3d) {
        self.listener = listener;
        for idx in 0..self.voices.len() {
            if self.voices[idx].active {
                self.refresh_voice_spatial_params(idx);
            }
        }
    }

    pub fn set_bus_gain_db(&mut self, bus: AudioBus, gain_db: f32) {
        self.bus_gains[bus as usize] = db_to_linear(gain_db);
    }

    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }

    #[must_use]
    pub fn voice_effective_pitch(&self, slot: usize) -> Option<f32> {
        self.voices
            .get(slot)
            .and_then(|v| v.active.then_some(v.effective_pitch))
    }

    #[must_use]
    pub fn is_voice_active(&self, slot: usize) -> bool {
        self.voices.get(slot).is_some_and(|v| v.active)
    }

    /// Smoothly updates a live voice's target gain in decibels (`OnePoleSmoother`, click-free).
    pub fn set_voice_gain_db(&mut self, slot: usize, gain_db: f32) {
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active {
                v.desc.gain_db = gain_db;
                self.refresh_voice_spatial_params(slot);
            }
        }
    }

    /// Immediately deactivates `slot` so it stops mixing and becomes reusable.
    pub fn stop_voice(&mut self, slot: usize) {
        if let Some(v) = self.voices.get_mut(slot) {
            v.active = false;
        }
    }

    pub fn update_voice_kinematics(
        &mut self,
        slot: usize,
        position: Vec3,
        velocity: Vec3,
        obstruction: f32,
    ) {
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active {
                v.desc.position = position;
                v.desc.velocity = velocity;
                v.desc.obstruction = obstruction.clamp(0.0, 1.0);
                v.cutoff_override_hz = None;
                v.transmission_gain = 1.0 - v.desc.obstruction * 0.55;
                self.refresh_voice_spatial_params(slot);
            }
        }
    }

    /// Updates a 3D voice using full portal/tunnel diffraction output (`AUD-009`).
    #[allow(clippy::too_many_arguments)]
    pub fn update_voice_propagation(
        &mut self,
        slot: usize,
        apparent_position: Vec3,
        velocity: Vec3,
        obstruction: f32,
        cutoff_hz: f32,
        dry_transmission_gain: f32,
        reverb_send: f32,
    ) {
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active {
                v.desc.position = apparent_position;
                v.desc.velocity = velocity;
                v.desc.obstruction = obstruction.clamp(0.0, 1.0);
                v.desc.reverb_send = reverb_send.clamp(0.0, 1.0);
                v.cutoff_override_hz = Some(cutoff_hz.clamp(120.0, 20_000.0));
                v.transmission_gain = dry_transmission_gain.clamp(0.04, 1.0);
                self.refresh_voice_spatial_params(slot);
            }
        }
    }

    fn refresh_voice_spatial_params(&mut self, slot: usize) {
        let sr = self.sample_rate;
        let listener = self.listener;
        let v = &mut self.voices[slot];
        let base_lin = db_to_linear(v.desc.gain_db);
        if v.desc.spatialized {
            let (az_deg, dist_att) = spatialize_emitter_3d(
                listener.position,
                listener.right,
                v.desc.position,
                v.desc.falloff_scale,
            );
            let doppler = compute_doppler_pitch_ratio(
                listener.position,
                listener.velocity,
                v.desc.position,
                v.desc.velocity,
                v.desc.doppler_scale,
            );
            let obs = v.desc.obstruction.clamp(0.0, 1.0);
            let cutoff = v
                .cutoff_override_hz
                .unwrap_or_else(|| 18_000.0 * (450.0_f32 / 18_000.0).powf(obs));
            let obs_gain = if v.cutoff_override_hz.is_some() {
                v.transmission_gain
            } else {
                1.0 - obs * 0.55
            };
            v.panner.set_azimuth(az_deg);
            v.lowpass.set_cutoff(sr, cutoff);
            v.gain_smoother.set_target(base_lin * dist_att * obs_gain);
            v.effective_pitch = (v.desc.base_pitch * doppler).clamp(0.125, 4.0);
        } else {
            v.panner.set_azimuth(0.0);
            v.lowpass.set_cutoff(sr, 18_000.0);
            v.gain_smoother.set_target(base_lin);
            v.effective_pitch = v.desc.base_pitch.clamp(0.125, 4.0);
        }
    }

    /// Spawns a 3D or 2D voice, stealing the lowest-priority quietest voice if all 32 slots are full.
    pub fn spawn_voice(&mut self, desc: SpatialVoiceDesc) -> Option<usize> {
        let slot_idx = if let Some(free) = self.voices.iter().position(|v| !v.active) {
            free
        } else {
            let (victim_idx, victim) = self
                .voices
                .iter()
                .enumerate()
                .min_by_key(|(_, v)| v.desc.priority)?;
            if desc.priority < victim.desc.priority {
                return None;
            }
            self.stolen_voices += 1;
            victim_idx
        };

        let sr = self.sample_rate;
        let mut slot = SpatialVoiceSlot::new_inactive(sr);
        slot.active = true;
        slot.desc = desc;
        self.voices[slot_idx] = slot;
        self.refresh_voice_spatial_params(slot_idx);
        Some(slot_idx)
    }

    /// Renders an interleaved `[L, R, ...]` block of arbitrary length with **zero heap allocations**.
    pub fn render_stereo_block(&mut self, clips: &[&[f32]], stereo_out: &mut [f32]) {
        stereo_out.fill(0.0);
        let total_frames = stereo_out.len() / 2;
        let mut frame_offset = 0usize;
        while frame_offset < total_frames {
            let chunk_frames = (total_frames - frame_offset).min(MAX_BLOCK_FRAMES);
            let slice = &mut stereo_out[frame_offset * 2..(frame_offset + chunk_frames) * 2];
            self.render_chunk(clips, slice, chunk_frames);
            frame_offset += chunk_frames;
        }
    }

    fn render_chunk(&mut self, clips: &[&[f32]], out: &mut [f32], frames: usize) {
        for b in 0..5 {
            self.bus_scratch_l[b][..frames].fill(0.0);
            self.bus_scratch_r[b][..frames].fill(0.0);
        }
        self.reverb_send_l[..frames].fill(0.0);
        self.reverb_send_r[..frames].fill(0.0);

        for voice in &mut self.voices {
            if !voice.active {
                continue;
            }
            let Some(&pcm) = clips.get(voice.desc.clip_id as usize) else {
                voice.active = false;
                continue;
            };
            if pcm.is_empty() {
                voice.active = false;
                continue;
            }

            let step = f64::from(voice.effective_pitch);
            let bus_idx = voice.desc.bus as usize;
            let rev_send = voice.desc.reverb_send.clamp(0.0, 1.0);

            for f in 0..frames {
                let Some(mono) = sample_hermite_4pt(pcm, voice.cursor_frames, voice.desc.looping)
                else {
                    voice.active = false;
                    break;
                };
                let g = voice.gain_smoother.next_value();
                let (pan_l, pan_r) = voice.panner.pan_mono(mono * g);
                let (flt_l, flt_r) = voice.lowpass.process_stereo(pan_l, pan_r);
                self.bus_scratch_l[bus_idx][f] += flt_l;
                self.bus_scratch_r[bus_idx][f] += flt_r;
                self.reverb_send_l[f] += flt_l * rev_send;
                self.reverb_send_r[f] += flt_r * rev_send;
                voice.cursor_frames += step;
            }
        }

        let master_g = self.bus_gains[AudioBus::Master as usize];
        let music_g = self.bus_gains[AudioBus::Music as usize];
        let sfx_g = self.bus_gains[AudioBus::Sfx as usize];
        let voice_g = self.bus_gains[AudioBus::Voice as usize];
        let amb_g = self.bus_gains[AudioBus::Ambient as usize];

        for f in 0..frames {
            let sfx_l = self.bus_scratch_l[AudioBus::Sfx as usize][f] * sfx_g;
            let sfx_r = self.bus_scratch_r[AudioBus::Sfx as usize][f] * sfx_g;
            let vox_l = self.bus_scratch_l[AudioBus::Voice as usize][f] * voice_g;
            let vox_r = self.bus_scratch_r[AudioBus::Voice as usize][f] * voice_g;
            let amb_l = self.bus_scratch_l[AudioBus::Ambient as usize][f] * amb_g;
            let amb_r = self.bus_scratch_r[AudioBus::Ambient as usize][f] * amb_g;

            // Sidechain ducking: Voice + SFX transients automatically duck Music!
            let key_peak = (vox_l.abs().max(vox_r.abs())) + 0.65 * (sfx_l.abs().max(sfx_r.abs()));
            let duck = self.music_ducker.next_duck_gain(key_peak);
            let mus_l = self.bus_scratch_l[AudioBus::Music as usize][f] * music_g * duck;
            let mus_r = self.bus_scratch_r[AudioBus::Music as usize][f] * music_g * duck;

            let (slap_l, slap_r) = self
                .slapback
                .process_stereo(self.reverb_send_l[f], self.reverb_send_r[f]);
            let (rev_l, rev_r) = self.reverb.process_stereo(slap_l, slap_r);

            let sum_l = (mus_l + sfx_l + vox_l + amb_l + rev_l * 0.42) * master_g;
            let sum_r = (mus_r + sfx_r + vox_r + amb_r + rev_r * 0.42) * master_g;
            out[f * 2] = sum_l;
            out[f * 2 + 1] = sum_r;
        }

        self.master_limiter.limit_block_in_place(out);
    }
}

/// Synthesizes 4 deterministic procedural mono PCM clips (`stone_impact`, `chime_ping`,
/// `warm_pad_loop`, `alert_pulse`) for immediate runtime/editor audio playback (`AUD-001`).
#[must_use]
pub fn synthesize_builtin_sfx_bank(sample_rate: f32) -> Vec<Vec<f32>> {
    let sr = sample_rate.max(8_000.0);
    let len_short = (sr * 0.18) as usize;
    let len_loop = (sr * 0.50) as usize;
    let tau = std::f32::consts::TAU;

    let mut stone_impact = Vec::with_capacity(len_short);
    let mut chime_ping = Vec::with_capacity(len_short);
    let mut alert_pulse = Vec::with_capacity(len_short);
    for i in 0..len_short {
        let t = (i as f32) / sr;
        let env = (-t * 24.0).exp();
        stone_impact.push(((tau * 95.0 * t).sin() * 0.7 + (tau * 182.0 * t).sin() * 0.3) * env);
        chime_ping.push(
            ((tau * 660.0 * t).sin() * 0.6 + (tau * 990.0 * t).sin() * 0.3) * (-t * 14.0).exp(),
        );
        alert_pulse.push((tau * 440.0 * t).sin() * (-t * 18.0).exp() * 0.65);
    }

    let mut warm_pad = Vec::with_capacity(len_loop);
    for i in 0..len_loop {
        let t = (i as f32) / sr;
        // Seamless 0.5s loop (`110 Hz` + `165 Hz` + `220 Hz` integer cycle counts over 0.5s!).
        let s = (tau * 110.0 * t).sin() * 0.35
            + (tau * 165.0 * t).sin() * 0.22
            + (tau * 220.0 * t).sin() * 0.15;
        warm_pad.push(s);
    }

    vec![stone_impact, chime_ping, warm_pad, alert_pulse]
}
