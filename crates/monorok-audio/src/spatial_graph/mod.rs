//! Per-voice 3D spatial audio graph (`AUD-001`..`AUD-010`):
//! - 4-point Catmull-Rom / Hermite cubic pitch & Doppler resampling (`sample_hermite_4pt`) with
//!   zero-allocation speed-of-sound pre-arrival propagation delay (`cursor_frames < 0.0`).
//! - Exact 3D relative-velocity Doppler shift (`compute_doppler_pitch_ratio`).
//! - 5-ray portal/head acoustic obstruction (`compute_multi_ray_obstruction`).
//! - 6-ray dynamic listener geometry reverb & Sabine `RT60` solver (`evaluate_listener_room_acoustics`).
//! - Per-voice Woodworth ITD + stereo-spread panner, 3D Pinna elevation/front-back HRTF filter,
//!   and 2-pole Butterworth occlusion/diffraction lowpass.
//! - 4-mode procedural resonant modal impact & footstep synthesis (`synthesize_modal_impact_pcm`).
//! - Multi-bus submixer (`Master`, `Music`, `Sfx`, `Voice`, `Ambient`) with sidechain ducking,
//!   dynamic `TunnelSlapbackDelay`, `HadamardFdnReverb`, and `LookaheadTruePeakLimiter`.

mod acoustics;
mod dsp;
mod synth;
#[cfg(test)]
mod tests;

pub use acoustics::{
    compute_doppler_pitch_ratio, compute_multi_ray_obstruction, evaluate_listener_room_acoustics,
    evaluate_reverb_zones, sample_hermite_4pt, DynamicRoomAcoustics, ListenerRoomProbe,
    ReverbZone3D, SPEED_OF_SOUND_MPS,
};
pub use dsp::{LookaheadTruePeakLimiter, SidechainCompressor, TunnelSlapbackDelay};
pub use synth::{
    synthesize_builtin_sfx_bank, synthesize_footstep_pcm, synthesize_modal_impact_pcm,
    synthesize_substance_impact_pcm,
};

use monorok_core::{F32x8, Vec3};

use crate::{
    db_to_linear, flush_denormal_or_nan, spatialize_emitter_3d_full, AudioBus, BinauralPanner,
    BiquadLowpassBank8, HadamardFdnReverb, OnePoleSmoother, PinnaHrtfFilter, DEFAULT_SAMPLE_RATE,
    MAX_HARDWARE_VOICES,
};

const MAX_BLOCK_FRAMES: usize = 512;
const VOICE_DECLICK_FADE_SEC: f32 = 0.003;
const VOICE_LOWPASS_BANKS: usize = MAX_HARDWARE_VOICES / 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioListener3d {
    pub position: Vec3,
    pub right: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub velocity: Vec3,
}

impl Default for AudioListener3d {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            right: Vec3::X,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            velocity: Vec3::ZERO,
        }
    }
}

/// Descriptor for spawning a 3D spatialized or 2D bus voice (`AUD-002`, `AUD-003`, `AUD-010`).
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
    pub stereo_spread: f32,
    /// Physical speed-of-sound arrival delay (`ms`) applied before frame 0 of a one-shot clip (`AUD-010`).
    pub spawn_delay_ms: f32,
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
            stereo_spread: 0.0,
            spawn_delay_ms: 0.0,
            spatialized: true,
            looping: false,
            priority: 10,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DeclickTail {
    left: f32,
    right: f32,
    bus: AudioBus,
    reverb_send: f32,
    remaining: u32,
    total: u32,
}

impl Default for DeclickTail {
    fn default() -> Self {
        Self {
            left: 0.0,
            right: 0.0,
            bus: AudioBus::Sfx,
            reverb_send: 0.0,
            remaining: 0,
            total: 1,
        }
    }
}

#[derive(Clone, Debug)]
struct SpatialVoiceSlot {
    active: bool,
    stopping: bool,
    fade_out_remaining: u32,
    fade_out_total: u32,
    has_rendered: bool,
    last_l: f32,
    last_r: f32,
    spawn_seq: u64,
    desc: SpatialVoiceDesc,
    cutoff_override_hz: Option<f32>,
    transmission_gain: f32,
    cursor_frames: f64,
    gain_smoother: OnePoleSmoother,
    panner: BinauralPanner,
    pinna: PinnaHrtfFilter,
    effective_pitch: f32,
}

impl SpatialVoiceSlot {
    fn new_inactive(sample_rate: f32) -> Self {
        Self {
            active: false,
            stopping: false,
            fade_out_remaining: 0,
            fade_out_total: 1,
            has_rendered: false,
            last_l: 0.0,
            last_r: 0.0,
            spawn_seq: 0,
            desc: SpatialVoiceDesc::default(),
            cutoff_override_hz: None,
            transmission_gain: 1.0,
            cursor_frames: 0.0,
            gain_smoother: OnePoleSmoother::new(0.0, sample_rate, 6.0),
            panner: BinauralPanner::with_sample_rate(sample_rate, 0.0),
            pinna: PinnaHrtfFilter::new(sample_rate),
            effective_pitch: 1.0,
        }
    }

    #[inline]
    fn audibility(&self) -> f32 {
        self.gain_smoother
            .current_value()
            .max(self.gain_smoother.target_value())
    }
}

/// Real-time zero-allocation 3D spatial audio graph with per-voice Woodworth ITD + stereo spread,
/// 3D Pinna elevation/front-back HRTF, 8-wide SIMD `BiquadLowpassBank8` occlusion/diffraction,
/// speed-of-sound delay, 3D Doppler pitch, 4-point Hermite resampling, dynamic geometry-probed
/// tunnel slapback, sidechain bus ducking, and FDN reverb.
#[derive(Clone, Debug)]
pub struct SpatialAudioGraph {
    sample_rate: f32,
    listener: AudioListener3d,
    voices: Vec<SpatialVoiceSlot>,
    lowpass_banks: [BiquadLowpassBank8; VOICE_LOWPASS_BANKS],
    dirty_spatial_mask: u32,
    declick_tails: [DeclickTail; MAX_HARDWARE_VOICES],
    bus_gains: [f32; 5],
    pub music_ducker: SidechainCompressor,
    pub slapback: TunnelSlapbackDelay,
    pub reverb: HadamardFdnReverb,
    pub master_limiter: LookaheadTruePeakLimiter,
    bus_scratch_l: [[f32; MAX_BLOCK_FRAMES]; 5],
    bus_scratch_r: [[f32; MAX_BLOCK_FRAMES]; 5],
    bus_reverb_l: [[f32; MAX_BLOCK_FRAMES]; 5],
    bus_reverb_r: [[f32; MAX_BLOCK_FRAMES]; 5],
    bank_in_l: Box<[[f32; MAX_BLOCK_FRAMES]; 8]>,
    bank_in_r: Box<[[f32; MAX_BLOCK_FRAMES]; 8]>,
    stolen_voices: u64,
    next_spawn_seq: u64,
}

impl Default for SpatialAudioGraph {
    fn default() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE)
    }
}

impl SpatialAudioGraph {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.max(8_000.0)
        } else {
            DEFAULT_SAMPLE_RATE
        };
        let voices = (0..MAX_HARDWARE_VOICES)
            .map(|_| SpatialVoiceSlot::new_inactive(sr))
            .collect();
        let default_bank = BiquadLowpassBank8::new(sr, [18_000.0; 8]);
        Self {
            sample_rate: sr,
            listener: AudioListener3d::default(),
            voices,
            lowpass_banks: [default_bank; VOICE_LOWPASS_BANKS],
            dirty_spatial_mask: 0,
            declick_tails: [DeclickTail::default(); MAX_HARDWARE_VOICES],
            bus_gains: [1.0; 5],
            music_ducker: SidechainCompressor::new(sr, -20.0, 6.0, 4.0, 120.0),
            slapback: TunnelSlapbackDelay::new(sr, 0.24),
            reverb: HadamardFdnReverb::with_sample_rate(sr, 0.32, 0.78),
            master_limiter: LookaheadTruePeakLimiter::new(sr, -0.3, 80.0),
            bus_scratch_l: [[0.0; MAX_BLOCK_FRAMES]; 5],
            bus_scratch_r: [[0.0; MAX_BLOCK_FRAMES]; 5],
            bus_reverb_l: [[0.0; MAX_BLOCK_FRAMES]; 5],
            bus_reverb_r: [[0.0; MAX_BLOCK_FRAMES]; 5],
            bank_in_l: Box::new([[0.0; MAX_BLOCK_FRAMES]; 8]),
            bank_in_r: Box::new([[0.0; MAX_BLOCK_FRAMES]; 8]),
            stolen_voices: 0,
            next_spawn_seq: 1,
        }
    }

    #[inline]
    fn declick_fade_frames(&self) -> u32 {
        (self.sample_rate * VOICE_DECLICK_FADE_SEC).round().max(1.0) as u32
    }

    fn push_declick_tail(&mut self, left: f32, right: f32, bus: AudioBus, reverb_send: f32) {
        let clean_l = flush_denormal_or_nan(left);
        let clean_r = flush_denormal_or_nan(right);
        if clean_l.abs() < 1.0e-5 && clean_r.abs() < 1.0e-5 {
            return;
        }
        let fade_frames = self.declick_fade_frames();
        let target_idx = self
            .declick_tails
            .iter()
            .position(|t| t.remaining == 0)
            .unwrap_or_else(|| {
                self.declick_tails
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, t)| t.remaining)
                    .map_or(0, |(idx, _)| idx)
            });
        self.declick_tails[target_idx] = DeclickTail {
            left: clean_l,
            right: clean_r,
            bus,
            reverb_send: reverb_send.clamp(0.0, 1.0),
            remaining: fade_frames,
            total: fade_frames,
        };
    }

    pub fn set_listener(&mut self, listener: AudioListener3d) {
        self.listener = listener;
        for idx in 0..self.voices.len() {
            if self.voices[idx].active && !self.voices[idx].stopping {
                self.refresh_voice_spatial_params(idx);
            }
        }
    }

    /// Updates the listener pose and marks all active voices dirty so a subsequent
    /// [`Self::flush_dirty_spatial_params`] (or [`Self::render_stereo_block`]) coalesces
    /// `refresh_voice_spatial_params` to strictly 1Ã— per voice per frame.
    pub fn set_listener_deferred(&mut self, listener: AudioListener3d) {
        self.listener = listener;
        for (idx, v) in self.voices.iter().enumerate() {
            if v.active && !v.stopping {
                self.dirty_spatial_mask |= 1u32 << idx;
            }
        }
    }

    /// Updates an active emitter's gain, falloff, kinematics, and portal diffraction parameters
    /// in a single deferred step (coalesced on [`Self::flush_dirty_spatial_params`]).
    #[allow(clippy::too_many_arguments)]
    pub fn update_emitter_voice_deferred(
        &mut self,
        slot: usize,
        gain_db: f32,
        falloff_scale: f32,
        apparent_position: Vec3,
        velocity: Vec3,
        obstruction: f32,
        cutoff_hz: f32,
        dry_transmission_gain: f32,
        reverb_send: f32,
        stereo_spread: f32,
    ) {
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active && !v.stopping {
                v.desc.gain_db = gain_db;
                v.desc.falloff_scale = falloff_scale.max(0.01);
                v.desc.position = apparent_position;
                v.desc.velocity = velocity;
                v.desc.obstruction = obstruction.clamp(0.0, 1.0);
                v.desc.reverb_send = reverb_send.clamp(0.0, 1.0);
                v.desc.stereo_spread = stereo_spread.clamp(0.0, 1.0);
                v.cutoff_override_hz = Some(cutoff_hz.clamp(120.0, 20_000.0));
                v.transmission_gain = dry_transmission_gain.clamp(0.04, 1.0);
                self.dirty_spatial_mask |= 1u32 << slot;
            }
        }
    }

    /// Flushes all pending deferred spatial parameter updates in a single pass (`<= 1Ã—/voice/frame`).
    pub fn flush_dirty_spatial_params(&mut self) {
        let mut mask = self.dirty_spatial_mask;
        if mask == 0 {
            return;
        }
        self.dirty_spatial_mask = 0;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(v) = self.voices.get(slot) {
                if v.active && !v.stopping {
                    self.refresh_voice_spatial_params(slot);
                }
            }
        }
    }

    pub fn set_bus_gain_db(&mut self, bus: AudioBus, gain_db: f32) {
        self.bus_gains[bus as usize] = if !gain_db.is_finite() || gain_db <= -99.5 {
            0.0
        } else {
            db_to_linear(gain_db)
        };
    }

    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.active && !v.stopping)
            .count()
    }

    #[must_use]
    pub const fn stolen_voice_count(&self) -> u64 {
        self.stolen_voices
    }

    #[must_use]
    pub fn voice_effective_pitch(&self, slot: usize) -> Option<f32> {
        self.voices
            .get(slot)
            .and_then(|v| (v.active && !v.stopping).then_some(v.effective_pitch))
    }

    #[must_use]
    pub fn is_voice_active(&self, slot: usize) -> bool {
        self.voices
            .get(slot)
            .is_some_and(|v| v.active && !v.stopping)
    }

    /// Smoothly updates a live voice's target gain in decibels (`OnePoleSmoother`, click-free).
    pub fn set_voice_gain_db(&mut self, slot: usize, gain_db: f32) {
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active && !v.stopping {
                v.desc.gain_db = gain_db;
                self.refresh_voice_spatial_params(slot);
            }
        }
    }

    /// Smoothly updates both target `gain_db` and 3D `falloff_scale` on a live voice (`OnePoleSmoother`, click-free).
    pub fn set_voice_gain_and_falloff(&mut self, slot: usize, gain_db: f32, falloff_scale: f32) {
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active && !v.stopping {
                v.desc.gain_db = gain_db;
                v.desc.falloff_scale = falloff_scale.max(0.01);
                self.refresh_voice_spatial_params(slot);
            }
        }
    }

    /// Begins a short ~3 ms de-click fade-out on `slot` (or deactivates immediately if silent)
    /// and marks the slot stopped and reusable.
    pub fn stop_voice(&mut self, slot: usize) {
        let fade_frames = self.declick_fade_frames();
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active && !v.stopping {
                if v.has_rendered && (v.last_l.abs() > 1.0e-5 || v.last_r.abs() > 1.0e-5) {
                    v.stopping = true;
                    v.fade_out_remaining = fade_frames;
                    v.fade_out_total = fade_frames;
                } else {
                    v.active = false;
                    v.stopping = false;
                }
            }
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
            if v.active && !v.stopping {
                v.desc.position = position;
                v.desc.velocity = velocity;
                v.desc.obstruction = obstruction.clamp(0.0, 1.0);
                v.desc.stereo_spread = 0.0;
                v.cutoff_override_hz = None;
                v.transmission_gain = 1.0 - v.desc.obstruction * 0.55;
                self.refresh_voice_spatial_params(slot);
            }
        }
    }

    /// Updates a 3D voice using portal/tunnel diffraction output (`AUD-009`).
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
        self.update_voice_propagation_ex(
            slot,
            apparent_position,
            velocity,
            obstruction,
            cutoff_hz,
            dry_transmission_gain,
            reverb_send,
            0.0,
        );
    }

    /// Updates a 3D voice using full Top-K multi-path diffraction + `stereo_spread` (`AUD-010`).
    #[allow(clippy::too_many_arguments)]
    pub fn update_voice_propagation_ex(
        &mut self,
        slot: usize,
        apparent_position: Vec3,
        velocity: Vec3,
        obstruction: f32,
        cutoff_hz: f32,
        dry_transmission_gain: f32,
        reverb_send: f32,
        stereo_spread: f32,
    ) {
        if let Some(v) = self.voices.get_mut(slot) {
            if v.active && !v.stopping {
                v.desc.position = apparent_position;
                v.desc.velocity = velocity;
                v.desc.obstruction = obstruction.clamp(0.0, 1.0);
                v.desc.reverb_send = reverb_send.clamp(0.0, 1.0);
                v.desc.stereo_spread = stereo_spread.clamp(0.0, 1.0);
                v.cutoff_override_hz = Some(cutoff_hz.clamp(120.0, 20_000.0));
                v.transmission_gain = dry_transmission_gain.clamp(0.04, 1.0);
                self.refresh_voice_spatial_params(slot);
            }
        }
    }

    fn refresh_voice_spatial_params(&mut self, slot: usize) {
        let sr = self.sample_rate;
        let listener = self.listener;
        self.dirty_spatial_mask &= !(1u32 << slot);
        let cutoff_to_set;
        {
            let v = &mut self.voices[slot];
            let base_lin = db_to_linear(v.desc.gain_db);
            if v.desc.spatialized {
                let (az_deg, elev_deg, front_dot, dist_att) =
                    spatialize_emitter_3d_full(&listener, v.desc.position, v.desc.falloff_scale);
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
                v.panner
                    .set_azimuth_and_spread(az_deg, v.desc.stereo_spread);
                v.pinna.set_direction_cues(sr, elev_deg, front_dot);
                cutoff_to_set = cutoff;
                v.gain_smoother.set_target(base_lin * dist_att * obs_gain);
                v.effective_pitch = (v.desc.base_pitch * doppler).clamp(0.125, 4.0);
            } else {
                v.panner.set_azimuth(0.0);
                v.pinna.set_direction_cues(sr, 0.0, 1.0);
                cutoff_to_set = 18_000.0;
                v.gain_smoother.set_target(base_lin);
                v.effective_pitch = v.desc.base_pitch.clamp(0.125, 4.0);
            }
        }
        self.lowpass_banks[slot / 8].set_lane_cutoff(slot % 8, sr, cutoff_to_set);
    }

    /// Spawns a 3D or 2D voice, reusing stopping slots first or stealing the lowest-priority
    /// (tie-broken by lowest audibility, then oldest) voice with a smooth ~3 ms de-click tail.
    pub fn spawn_voice(&mut self, desc: SpatialVoiceDesc) -> Option<usize> {
        self.spawn_voice_with_propagation(desc, None, 1.0, false)
    }

    /// Spawns a 3D or 2D voice with optional pre-solved portal diffraction cutoff/transmission gain,
    /// avoiding a redundant second `refresh_voice_spatial_params` call on spawn.
    pub fn spawn_voice_with_propagation(
        &mut self,
        desc: SpatialVoiceDesc,
        cutoff_override_hz: Option<f32>,
        dry_transmission_gain: f32,
        defer_spatial_refresh: bool,
    ) -> Option<usize> {
        let (slot_idx, declick_handoff) =
            if let Some(free) = self.voices.iter().position(|v| !v.active) {
                (free, None)
            } else if let Some((stopping_idx, _)) = self
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| v.stopping)
                .min_by_key(|(_, v)| v.fade_out_remaining)
            {
                let v = &self.voices[stopping_idx];
                (
                    stopping_idx,
                    v.has_rendered
                        .then_some((v.last_l, v.last_r, v.desc.bus, v.desc.reverb_send)),
                )
            } else {
                let (victim_idx, victim) =
                    self.voices.iter().enumerate().min_by(|(_, a), (_, b)| {
                        a.desc
                            .priority
                            .cmp(&b.desc.priority)
                            .then_with(|| a.audibility().total_cmp(&b.audibility()))
                            .then_with(|| a.spawn_seq.cmp(&b.spawn_seq))
                    })?;
                if desc.priority < victim.desc.priority {
                    return None;
                }
                self.stolen_voices += 1;
                let handoff = victim.has_rendered.then_some((
                    victim.last_l,
                    victim.last_r,
                    victim.desc.bus,
                    victim.desc.reverb_send,
                ));
                (victim_idx, handoff)
            };

        if let Some((last_l, last_r, bus, rev_send)) = declick_handoff {
            self.push_declick_tail(last_l, last_r, bus, rev_send);
        }

        let sr = self.sample_rate;
        let seq = self.next_spawn_seq;
        self.next_spawn_seq = self.next_spawn_seq.wrapping_add(1);
        let mut slot = SpatialVoiceSlot::new_inactive(sr);
        slot.active = true;
        slot.spawn_seq = seq;
        slot.desc = desc;
        slot.cutoff_override_hz = cutoff_override_hz.map(|c| c.clamp(120.0, 20_000.0));
        slot.transmission_gain = dry_transmission_gain.clamp(0.04, 1.0);
        if !desc.looping && desc.spawn_delay_ms > 0.0 {
            let delay_frames = f64::from(desc.spawn_delay_ms.clamp(0.0, 2_500.0) * 0.001 * sr);
            slot.cursor_frames = -delay_frames;
        }
        self.voices[slot_idx] = slot;
        self.lowpass_banks[slot_idx / 8].reset_lane(slot_idx % 8);
        if defer_spatial_refresh {
            self.dirty_spatial_mask |= 1u32 << slot_idx;
        } else {
            self.refresh_voice_spatial_params(slot_idx);
        }
        Some(slot_idx)
    }

    /// Renders an interleaved `[L, R, ...]` block of arbitrary length with **zero heap allocations**.
    pub fn render_stereo_block<C: AsRef<[f32]>>(&mut self, clips: &[C], stereo_out: &mut [f32]) {
        self.flush_dirty_spatial_params();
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

    fn mix_declick_tails(&mut self, frames: usize) {
        for tail in &mut self.declick_tails {
            if tail.remaining == 0 {
                continue;
            }
            let bus_idx = tail.bus as usize;
            let rev_send = tail.reverb_send;
            let inv_total = 1.0 / (tail.total.max(1) as f32);
            for f in 0..frames {
                if tail.remaining == 0 {
                    break;
                }
                tail.remaining -= 1;
                let env = (tail.remaining as f32) * inv_total;
                let l = tail.left * env;
                let r = tail.right * env;
                self.bus_scratch_l[bus_idx][f] += l;
                self.bus_scratch_r[bus_idx][f] += r;
                self.bus_reverb_l[bus_idx][f] += l * rev_send;
                self.bus_reverb_r[bus_idx][f] += r * rev_send;
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn render_chunk<C: AsRef<[f32]>>(&mut self, clips: &[C], out: &mut [f32], frames: usize) {
        for b in 0..5 {
            self.bus_scratch_l[b][..frames].fill(0.0);
            self.bus_scratch_r[b][..frames].fill(0.0);
            self.bus_reverb_l[b][..frames].fill(0.0);
            self.bus_reverb_r[b][..frames].fill(0.0);
        }

        // Mix ~3 ms de-click fade-out tails from stolen or rapidly reused voices.
        self.mix_declick_tails(frames);

        // Process voices in 8-wide SIMD lowpass banks (`4 Ã— BiquadLowpassBank8 = 32` voices).
        for bank_idx in 0..VOICE_LOWPASS_BANKS {
            let base_slot = bank_idx * 8;
            let mut lane_frames = [0usize; 8];
            let mut lane_bus = [0usize; 8];
            let mut lane_rev = [0.0f32; 8];
            let mut max_bank_frames = 0usize;

            for lane in 0..8 {
                let voice = &mut self.voices[base_slot + lane];
                if !voice.active {
                    continue;
                }
                let Some(pcm_ref) = clips.get(voice.desc.clip_id as usize) else {
                    voice.active = false;
                    voice.stopping = false;
                    continue;
                };
                let pcm = pcm_ref.as_ref();
                if pcm.is_empty() {
                    voice.active = false;
                    voice.stopping = false;
                    continue;
                }

                let step = f64::from(voice.effective_pitch);
                lane_bus[lane] = voice.desc.bus as usize;
                lane_rev[lane] = voice.desc.reverb_send.clamp(0.0, 1.0);
                let in_l = &mut self.bank_in_l[lane];
                let in_r = &mut self.bank_in_r[lane];

                let mut rendered = 0usize;
                for f in 0..frames {
                    let Some(mono) =
                        sample_hermite_4pt(pcm, voice.cursor_frames, voice.desc.looping)
                    else {
                        voice.active = false;
                        voice.stopping = false;
                        break;
                    };
                    let fade_env = if voice.stopping {
                        if voice.fade_out_remaining == 0 {
                            voice.active = false;
                            voice.stopping = false;
                            break;
                        }
                        voice.fade_out_remaining -= 1;
                        (voice.fade_out_remaining as f32) / (voice.fade_out_total.max(1) as f32)
                    } else {
                        1.0
                    };
                    let g = voice.gain_smoother.next_value() * fade_env;
                    let (pan_l, pan_r) = voice.panner.pan_mono(mono * g);
                    let (hrtf_l, hrtf_r) = if voice.desc.spatialized {
                        voice.pinna.process_stereo(pan_l, pan_r)
                    } else {
                        (pan_l, pan_r)
                    };
                    in_l[f] = hrtf_l;
                    in_r[f] = hrtf_r;
                    voice.cursor_frames += step;
                    rendered = f + 1;
                    if voice.stopping && voice.fade_out_remaining == 0 {
                        voice.active = false;
                        voice.stopping = false;
                        break;
                    }
                }
                lane_frames[lane] = rendered;
                if rendered > max_bank_frames {
                    max_bank_frames = rendered;
                }
            }

            if max_bank_frames == 0 {
                continue;
            }

            // Zero inactive/tail lanes up to `max_bank_frames` so SIMD lanes stay clean.
            for lane in 0..8 {
                let done = lane_frames[lane];
                if done < max_bank_frames {
                    self.bank_in_l[lane][done..max_bank_frames].fill(0.0);
                    self.bank_in_r[lane][done..max_bank_frames].fill(0.0);
                }
            }

            let bank = &mut self.lowpass_banks[bank_idx];
            for f in 0..max_bank_frames {
                let in_l = F32x8::from_array([
                    self.bank_in_l[0][f],
                    self.bank_in_l[1][f],
                    self.bank_in_l[2][f],
                    self.bank_in_l[3][f],
                    self.bank_in_l[4][f],
                    self.bank_in_l[5][f],
                    self.bank_in_l[6][f],
                    self.bank_in_l[7][f],
                ]);
                let in_r = F32x8::from_array([
                    self.bank_in_r[0][f],
                    self.bank_in_r[1][f],
                    self.bank_in_r[2][f],
                    self.bank_in_r[3][f],
                    self.bank_in_r[4][f],
                    self.bank_in_r[5][f],
                    self.bank_in_r[6][f],
                    self.bank_in_r[7][f],
                ]);
                let (flt_l, flt_r) = bank.process_stereo_x8(in_l, in_r);
                for lane in 0..8 {
                    if f < lane_frames[lane] {
                        let l_val = flush_denormal_or_nan(flt_l.0[lane]);
                        let r_val = flush_denormal_or_nan(flt_r.0[lane]);
                        let bus_idx = lane_bus[lane];
                        let rev_send = lane_rev[lane];
                        self.bus_scratch_l[bus_idx][f] += l_val;
                        self.bus_scratch_r[bus_idx][f] += r_val;
                        self.bus_reverb_l[bus_idx][f] += l_val * rev_send;
                        self.bus_reverb_r[bus_idx][f] += r_val * rev_send;
                        let voice = &mut self.voices[base_slot + lane];
                        voice.last_l = l_val;
                        voice.last_r = r_val;
                        voice.has_rendered = true;
                    }
                }
            }
            bank.flush_denormals();
        }

        self.mix_buses_and_master(out, frames);
    }

    fn mix_buses_and_master(&mut self, out: &mut [f32], frames: usize) {
        let master_g = self.bus_gains[AudioBus::Master as usize];
        let music_g = self.bus_gains[AudioBus::Music as usize];
        let sfx_g = self.bus_gains[AudioBus::Sfx as usize];
        let voice_g = self.bus_gains[AudioBus::Voice as usize];
        let amb_g = self.bus_gains[AudioBus::Ambient as usize];

        for f in 0..frames {
            let mast_l = self.bus_scratch_l[AudioBus::Master as usize][f];
            let mast_r = self.bus_scratch_r[AudioBus::Master as usize][f];
            let sfx_l = self.bus_scratch_l[AudioBus::Sfx as usize][f] * sfx_g;
            let sfx_r = self.bus_scratch_r[AudioBus::Sfx as usize][f] * sfx_g;
            let vox_l = self.bus_scratch_l[AudioBus::Voice as usize][f] * voice_g;
            let vox_r = self.bus_scratch_r[AudioBus::Voice as usize][f] * voice_g;
            let amb_l = self.bus_scratch_l[AudioBus::Ambient as usize][f] * amb_g;
            let amb_r = self.bus_scratch_r[AudioBus::Ambient as usize][f] * amb_g;

            let key_peak = (vox_l.abs().max(vox_r.abs())) + 0.65 * (sfx_l.abs().max(sfx_r.abs()));
            let duck = self.music_ducker.next_duck_gain(key_peak);
            let mus_l = self.bus_scratch_l[AudioBus::Music as usize][f] * music_g * duck;
            let mus_r = self.bus_scratch_r[AudioBus::Music as usize][f] * music_g * duck;

            // Post-bus-gain reverb sends ensure muting any submix bus cannot leak wet reverb!
            let rev_send_l = self.bus_reverb_l[AudioBus::Master as usize][f]
                + self.bus_reverb_l[AudioBus::Sfx as usize][f] * sfx_g
                + self.bus_reverb_l[AudioBus::Voice as usize][f] * voice_g
                + self.bus_reverb_l[AudioBus::Ambient as usize][f] * amb_g
                + self.bus_reverb_l[AudioBus::Music as usize][f] * music_g * duck;
            let rev_send_r = self.bus_reverb_r[AudioBus::Master as usize][f]
                + self.bus_reverb_r[AudioBus::Sfx as usize][f] * sfx_g
                + self.bus_reverb_r[AudioBus::Voice as usize][f] * voice_g
                + self.bus_reverb_r[AudioBus::Ambient as usize][f] * amb_g
                + self.bus_reverb_r[AudioBus::Music as usize][f] * music_g * duck;

            let (slap_l, slap_r) = self.slapback.process_stereo(rev_send_l, rev_send_r);
            let (rev_l, rev_r) = self.reverb.process_stereo(slap_l, slap_r);

            let sum_l = (mast_l + mus_l + sfx_l + vox_l + amb_l + rev_l * 0.42) * master_g;
            let sum_r = (mast_r + mus_r + sfx_r + vox_r + amb_r + rev_r * 0.42) * master_g;
            out[f * 2] = sum_l;
            out[f * 2 + 1] = sum_r;
        }

        self.master_limiter.limit_block_in_place(out);
    }
}
