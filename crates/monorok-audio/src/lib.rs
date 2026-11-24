#![forbid(unsafe_code)]
//! `monorok-audio`: In-house spatial audio DSP engine (`AUD-001`..`AUD-003`).
//! Zero-allocation render-block processing: 1-pole click-free parameter smoothing,
//! 2-pole Butterworth geometry occlusion, Woodworth ITD/ILD binaural panner with a true
//! circular sample delay line, 4-line Hadamard FDN reverb, 3D listener spatialization,
//! multi-bus submixing, and true-peak limiting.

pub mod propagation;
pub mod spatial_graph;
pub mod voices;

pub use propagation::{
    AcousticPortal, AcousticPortalGraph, AcousticPropagationResult, MAX_ACOUSTIC_PORTALS,
};
pub use spatial_graph::{
    compute_doppler_pitch_ratio, compute_multi_ray_obstruction, evaluate_reverb_zones,
    sample_hermite_4pt, synthesize_builtin_sfx_bank, AudioListener3d, LookaheadTruePeakLimiter,
    ReverbZone3D, SidechainCompressor, SpatialAudioGraph, SpatialVoiceDesc, TunnelSlapbackDelay,
    SPEED_OF_SOUND_MPS,
};
pub use voices::{AudioCommand, AudioCommandQueue, PlayVoiceDesc, VoicePool, MAX_HARDWARE_VOICES};

use std::f32::consts::PI;

use monorok_core::Vec3;

pub const DEFAULT_SAMPLE_RATE: f32 = 48_000.0;
const MAX_ITD_DELAY_SAMPLES: usize = 64;

#[inline]
#[must_use]
pub fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

/// Click-free exponential parameter smoother preventing audible zipper noise on live updates.
#[derive(Clone, Copy, Debug)]
pub struct OnePoleSmoother {
    current: f32,
    target: f32,
    coeff: f32,
}

impl OnePoleSmoother {
    #[must_use]
    pub fn new(initial: f32, sample_rate: f32, time_ms: f32) -> Self {
        let tau_samples = (sample_rate * (time_ms.max(0.1) * 0.001)).max(1.0);
        let coeff = (-1.0 / tau_samples).exp();
        Self {
            current: initial,
            target: initial,
            coeff,
        }
    }

    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    #[inline]
    pub fn next_value(&mut self) -> f32 {
        self.current = self.target + self.coeff * (self.current - self.target);
        self.current
    }
}

/// 2-pole Butterworth lowpass filter modeling stone/wall acoustic occlusion.
#[derive(Clone, Copy, Debug)]
pub struct BiquadLowpass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: [f32; 2],
    z2: [f32; 2],
}

impl BiquadLowpass {
    #[must_use]
    pub fn new(sample_rate: f32, cutoff_hz: f32) -> Self {
        let mut filter = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        };
        filter.set_cutoff(sample_rate, cutoff_hz);
        filter
    }

    pub fn set_cutoff(&mut self, sample_rate: f32, cutoff_hz: f32) {
        let fc = cutoff_hz.clamp(80.0, sample_rate * 0.45);
        let omega = 2.0 * PI * fc / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / std::f32::consts::SQRT_2;
        let a0_inv = 1.0 / (1.0 + alpha);

        self.b0 = ((1.0 - cos_w) * 0.5) * a0_inv;
        self.b1 = (1.0 - cos_w) * a0_inv;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w) * a0_inv;
        self.a2 = (1.0 - alpha) * a0_inv;
    }

    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let out_l = self.b0 * left + self.z1[0];
        self.z1[0] = self.b1 * left - self.a1 * out_l + self.z2[0];
        self.z2[0] = self.b2 * left - self.a2 * out_l;

        let out_r = self.b0 * right + self.z1[1];
        self.z1[1] = self.b1 * right - self.a1 * out_r + self.z2[1];
        self.z2[1] = self.b2 * right - self.a2 * out_r;

        (out_l, out_r)
    }
}

/// Woodworth ITD + equal-power ILD binaural stereo panner (`azimuth_deg` in `-90..=+90`).
///
/// Delays the contralateral ear via a zero-allocation circular sample buffer.
#[derive(Clone, Copy, Debug)]
pub struct BinauralPanner {
    sample_rate: f32,
    gain_l: f32,
    gain_r: f32,
    itd_microseconds: i32,
    delay_samples_l: usize,
    delay_samples_r: usize,
    delay_ring: [f32; MAX_ITD_DELAY_SAMPLES],
    write_cursor: usize,
}

impl BinauralPanner {
    #[must_use]
    pub fn new(azimuth_deg: f32) -> Self {
        Self::with_sample_rate(DEFAULT_SAMPLE_RATE, azimuth_deg)
    }

    #[must_use]
    pub fn with_sample_rate(sample_rate: f32, azimuth_deg: f32) -> Self {
        let mut p = Self {
            sample_rate: sample_rate.max(8_000.0),
            gain_l: std::f32::consts::FRAC_1_SQRT_2,
            gain_r: std::f32::consts::FRAC_1_SQRT_2,
            itd_microseconds: 0,
            delay_samples_l: 0,
            delay_samples_r: 0,
            delay_ring: [0.0; MAX_ITD_DELAY_SAMPLES],
            write_cursor: 0,
        };
        p.set_azimuth(azimuth_deg);
        p
    }

    pub fn set_azimuth(&mut self, azimuth_deg: f32) {
        let clamped = azimuth_deg.clamp(-90.0, 90.0);
        let rad = clamped.to_radians();
        // Woodworth spherical-head ITD formula (~650 us max at +/-90 degrees).
        let itd_sec = (0.0875 / 343.0) * (rad.abs() + rad.abs().sin());
        let signed_us = (itd_sec * 1_000_000.0).round() as i32;
        self.itd_microseconds = if clamped < 0.0 { -signed_us } else { signed_us };

        let delay_samples =
            ((itd_sec * self.sample_rate).round() as usize).min(MAX_ITD_DELAY_SAMPLES - 1);
        if clamped < 0.0 {
            // Sound on left: arrives at left ear first; right ear is delayed.
            self.delay_samples_l = 0;
            self.delay_samples_r = delay_samples;
        } else {
            // Sound on right: arrives at right ear first; left ear is delayed.
            self.delay_samples_l = delay_samples;
            self.delay_samples_r = 0;
        }

        let pan = (clamped / 90.0 + 1.0) * 0.25 * PI;
        self.gain_l = pan.cos();
        self.gain_r = pan.sin();
    }

    #[must_use]
    pub const fn itd_microseconds(&self) -> i32 {
        self.itd_microseconds
    }

    /// Processes a mono sample with real contralateral ear sample delay and equal-power ILD.
    #[inline]
    pub fn pan_mono(&mut self, sample: f32) -> (f32, f32) {
        self.delay_ring[self.write_cursor] = sample;
        let idx_l = (self.write_cursor + MAX_ITD_DELAY_SAMPLES - self.delay_samples_l)
            % MAX_ITD_DELAY_SAMPLES;
        let idx_r = (self.write_cursor + MAX_ITD_DELAY_SAMPLES - self.delay_samples_r)
            % MAX_ITD_DELAY_SAMPLES;
        self.write_cursor = (self.write_cursor + 1) % MAX_ITD_DELAY_SAMPLES;
        (
            self.delay_ring[idx_l] * self.gain_l,
            self.delay_ring[idx_r] * self.gain_r,
        )
    }
}

/// Computes horizontal azimuth (degrees in `-90..=+90`) and distance attenuation in 3D space (`AUD-003`).
#[must_use]
pub fn spatialize_emitter_3d(
    listener_pos: Vec3,
    listener_right: Vec3,
    emitter_pos: Vec3,
    falloff_scale: f32,
) -> (f32, f32) {
    let offset = emitter_pos - listener_pos;
    let dist = offset.length();
    if dist < 1e-4 {
        return (0.0, 1.0);
    }
    let dir = offset / dist;
    let right_proj = dir.dot(listener_right.normalize_or_zero()).clamp(-1.0, 1.0);
    let azimuth_deg = right_proj.asin().to_degrees();
    let attenuation = (1.0 / (1.0 + dist * falloff_scale.max(0.0))).clamp(0.02, 1.0);
    (azimuth_deg, attenuation)
}

/// 4-delay-line Feedback Delay Network (FDN) reverb with orthogonal Hadamard mixing.
#[derive(Clone, Debug)]
pub struct HadamardFdnReverb {
    lines: [Vec<f32>; 4],
    cursors: [usize; 4],
    feedback: f32,
    pub wet_mix: f32,
}

impl HadamardFdnReverb {
    #[must_use]
    pub fn new(wet_mix: f32, feedback: f32) -> Self {
        let lengths = [1103usize, 1381, 1733, 2207];
        Self {
            lines: [
                vec![0.0; lengths[0]],
                vec![0.0; lengths[1]],
                vec![0.0; lengths[2]],
                vec![0.0; lengths[3]],
            ],
            cursors: [0; 4],
            feedback: feedback.clamp(0.0, 0.94),
            wet_mix: wet_mix.clamp(0.0, 1.0),
        }
    }

    pub fn set_room_params(&mut self, wet_mix: f32, feedback: f32) {
        self.wet_mix = wet_mix.clamp(0.0, 1.0);
        self.feedback = feedback.clamp(0.0, 0.94);
    }

    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let mut delayed = [0.0f32; 4];
        for (i, slot) in delayed.iter_mut().enumerate() {
            *slot = self.lines[i][self.cursors[i]];
        }

        let h0 = 0.5 * (delayed[0] + delayed[1] + delayed[2] + delayed[3]);
        let h1 = 0.5 * (delayed[0] - delayed[1] + delayed[2] - delayed[3]);
        let h2 = 0.5 * (delayed[0] + delayed[1] - delayed[2] - delayed[3]);
        let h3 = f32::midpoint(delayed[0] - delayed[1] - delayed[2], delayed[3]);
        let mixed = [h0, h1, h2, h3];

        let inputs = [left, right, left * 0.7, right * 0.7];
        for i in 0..4 {
            self.lines[i][self.cursors[i]] = inputs[i] + mixed[i] * self.feedback;
            self.cursors[i] = (self.cursors[i] + 1) % self.lines[i].len();
        }

        let wet_l = f32::midpoint(delayed[0], delayed[2]);
        let wet_r = f32::midpoint(delayed[1], delayed[3]);
        let dry = 1.0 - self.wet_mix * 0.45;
        (
            left * dry + wet_l * self.wet_mix,
            right * dry + wet_r * self.wet_mix,
        )
    }
}

/// Logical submix bus identifier (`AUD-002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AudioBus {
    Master = 0,
    Music = 1,
    Sfx = 2,
    Voice = 3,
    Ambient = 4,
}

/// Complete lock-free-ready spatial mixer bus executing without heap allocations.
#[derive(Clone, Debug)]
pub struct SpatialAudioMixer {
    pub occlusion: BiquadLowpass,
    pub panner: BinauralPanner,
    pub reverb: HadamardFdnReverb,
    gain_smoother: OnePoleSmoother,
    bus_gains: [f32; 5],
}

impl SpatialAudioMixer {
    #[must_use]
    pub fn new(
        sample_rate: f32,
        cutoff_hz: f32,
        azimuth_deg: f32,
        wet_mix: f32,
        gain_db: f32,
    ) -> Self {
        let linear = db_to_linear(gain_db);
        Self {
            occlusion: BiquadLowpass::new(sample_rate, cutoff_hz),
            panner: BinauralPanner::with_sample_rate(sample_rate, azimuth_deg),
            reverb: HadamardFdnReverb::new(wet_mix, 0.78),
            gain_smoother: OnePoleSmoother::new(linear, sample_rate, 8.0),
            bus_gains: [1.0; 5],
        }
    }

    pub fn set_master_gain_db(&mut self, gain_db: f32) {
        self.gain_smoother.set_target(db_to_linear(gain_db));
    }

    pub fn set_bus_gain_db(&mut self, bus: AudioBus, gain_db: f32) {
        self.bus_gains[bus as usize] = db_to_linear(gain_db);
    }

    /// Processes a mono source buffer into an interleaved stereo `[L, R, L, R, ...]` output slice.
    pub fn process_mono_to_stereo(&mut self, mono_in: &[f32], stereo_out: &mut [f32]) {
        let frames = mono_in.len().min(stereo_out.len() / 2);
        let master_bus = self.bus_gains[AudioBus::Master as usize];
        for (i, &sample) in mono_in.iter().enumerate().take(frames) {
            let gain = self.gain_smoother.next_value() * master_bus;
            let (pan_l, pan_r) = self.panner.pan_mono(sample);
            let (occ_l, occ_r) = self.occlusion.process_stereo(pan_l, pan_r);
            let (rev_l, rev_r) = self.reverb.process_stereo(occ_l, occ_r);

            stereo_out[i * 2] = (rev_l * gain).clamp(-0.99, 0.99);
            stereo_out[i * 2 + 1] = (rev_r * gain).clamp(-0.99, 0.99);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_mixer_delays_contralateral_ear_and_bounds_stereo_samples() {
        let mut mixer = SpatialAudioMixer::new(DEFAULT_SAMPLE_RATE, 3200.0, -45.0, 0.35, -6.0);
        assert!(mixer.panner.itd_microseconds() < -350);

        let mut mono = [0.0f32; 128];
        mono[0] = 1.0; // Impulse at frame 0 arrives at left ear before delayed right ear!
        for (i, s) in mono.iter_mut().enumerate().skip(1) {
            *s = ((i as f32) * 0.15).sin() * 0.8;
        }
        let mut stereo = [0.0f32; 256];
        mixer.process_mono_to_stereo(&mono, &mut stereo);

        assert!(stereo[0].abs() > stereo[1].abs());
        let peak = stereo.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        assert!(peak > 0.01 && peak <= 0.99);
    }

    #[test]
    fn spatialize_emitter_3d_computes_right_azimuth_and_distance_falloff() {
        let (az, att) = spatialize_emitter_3d(Vec3::ZERO, Vec3::X, Vec3::new(10.0, 0.0, 0.0), 0.1);
        assert!((az - 90.0).abs() < 1e-3);
        assert!((att - 0.5).abs() < 1e-3);
    }

    #[test]
    fn voice_pool_resamples_pitch_and_steals_lowest_priority_voice_when_full() {
        let mut pool = VoicePool::new();
        for idx in 0..MAX_HARDWARE_VOICES {
            assert!(pool
                .trigger_voice(PlayVoiceDesc {
                    clip_id: 0,
                    bus: AudioBus::Sfx,
                    gain_db: -12.0,
                    pitch_ratio: 1.0,
                    pan: 0.0,
                    priority: if idx == 5 { 1 } else { 10 },
                    looping: true,
                })
                .is_some());
        }
        assert_eq!(pool.active_voice_count(), MAX_HARDWARE_VOICES);

        // 33rd voice with higher priority (20) steals slot 5 (priority 1)!
        let stolen_slot = pool.trigger_voice(PlayVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: -3.0,
            pitch_ratio: 1.5,
            pan: 0.25,
            priority: 20,
            looping: false,
        });
        assert_eq!(stolen_slot, Some(5));
        assert_eq!(pool.stolen_voice_count(), 1);

        let clip = [0.25f32, 0.5, 0.75, 0.5, 0.0, -0.5, -0.75, -0.25];
        let mut out = [0.0f32; 32];
        pool.mix_clip_bank(&[&clip], &mut out);
        assert!(out.iter().any(|&s| s.abs() > 0.01));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn hermite_resampler_3d_doppler_multi_ray_occlusion_sidechain_ducking_and_limiter_work() {
        // 1. 4-point Hermite spline hits exact knots and smoothly interpolates midpoints.
        let wave = [
            0.0_f32,
            0.707_106_77,
            1.0,
            0.707_106_77,
            0.0,
            -0.707_106_77,
            -1.0,
            -0.707_106_77,
        ];
        assert!((sample_hermite_4pt(&wave, 2.0, true).unwrap() - 1.0).abs() < 1e-5);
        let mid = sample_hermite_4pt(&wave, 1.5, true).unwrap();
        assert!((0.85..=1.05).contains(&mid));

        // 2. 3D Doppler shift: emitter approaching at 68.6 m/s (-X toward origin from +10X) shifts pitch UP (~1.25x)!
        let pitch_approaching = compute_doppler_pitch_ratio(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(-68.6, 0.0, 0.0),
            1.0,
        );
        let pitch_receding = compute_doppler_pitch_ratio(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(68.6, 0.0, 0.0),
            1.0,
        );
        assert!((1.20..=2.0).contains(&pitch_approaching));
        assert!((0.5..0.85).contains(&pitch_receding));

        // 3. 5-ray acoustic obstruction: partial portal occlusion yields intermediate cutoff between clear & blocked!
        let (obs_clear, fc_clear) = compute_multi_ray_obstruction(
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.0, 0.0, -8.0),
            |_, _| false,
        );
        let (obs_half, fc_half) = compute_multi_ray_obstruction(
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.0, 0.0, -8.0),
            |orig, dst| orig.y < 0.1 && dst.y < 0.1,
        );
        let (obs_full, fc_full) = compute_multi_ray_obstruction(
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.0, 0.0, -8.0),
            |_, _| true,
        );
        assert_eq!(obs_clear, 0.0);
        assert!(obs_half > 0.5 && obs_half < 1.0);
        assert!((obs_full - 1.0).abs() < 1e-5);
        assert!(fc_clear > fc_half && fc_half > fc_full);

        // 4. Full SpatialAudioGraph: Music alone vs Music ducked by loud Voice + brickwall limiter ceiling!
        let bank = synthesize_builtin_sfx_bank(DEFAULT_SAMPLE_RATE);
        let clip_refs: Vec<&[f32]> = bank.iter().map(Vec::as_slice).collect();

        let mut graph_music_only = SpatialAudioGraph::new(DEFAULT_SAMPLE_RATE);
        graph_music_only.spawn_voice(SpatialVoiceDesc {
            clip_id: 2,
            bus: AudioBus::Music,
            gain_db: -3.0,
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            ..SpatialVoiceDesc::default()
        });
        let mut out_music = vec![0.0_f32; 512];
        graph_music_only.render_stereo_block(&clip_refs, &mut out_music);
        let music_rms: f32 =
            out_music.iter().map(|s| s * s).sum::<f32>() / (out_music.len() as f32);

        let mut graph_ducked = SpatialAudioGraph::new(DEFAULT_SAMPLE_RATE);
        graph_ducked.spawn_voice(SpatialVoiceDesc {
            clip_id: 2,
            bus: AudioBus::Music,
            gain_db: -3.0,
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            ..SpatialVoiceDesc::default()
        });
        // Add loud hot Voice signal (+12 dB) to verify sidechain ducking AND brickwall -0.3 dBFS peak limiting!
        let hot_dc = vec![1.0_f32; 512];
        let mut refs_with_hot = clip_refs.clone();
        refs_with_hot.push(&hot_dc);
        graph_ducked.spawn_voice(SpatialVoiceDesc {
            clip_id: (refs_with_hot.len() - 1) as u16,
            bus: AudioBus::Voice,
            gain_db: 12.0,
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            ..SpatialVoiceDesc::default()
        });
        let mut out_combined = vec![0.0_f32; 512];
        graph_ducked.render_stereo_block(&refs_with_hot, &mut out_combined);
        assert!(music_rms > 1e-4);
        assert!(graph_ducked.music_ducker.current_envelope() > 0.5);
        let max_peak = out_combined.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(max_peak <= db_to_linear(-0.3) + 1e-3);

        // 5. 3D acoustic ReverbZone3D smooth portal transition (`outdoor` -> `blend margin` -> `stone vault`).
        let crypt = ReverbZone3D {
            center: Vec3::ZERO,
            half_extents: Vec3::new(4.0, 3.0, 4.0),
            blend_margin_m: 2.0,
            wet_mix: 0.68,
            feedback: 0.88,
            priority: 2,
        };
        let (w_out, fb_out) =
            evaluate_reverb_zones(&[crypt], Vec3::new(10.0, 0.0, 0.0), 0.08, 0.35);
        let (w_mid, _) = evaluate_reverb_zones(&[crypt], Vec3::new(5.0, 0.0, 0.0), 0.08, 0.35);
        let (w_in, fb_in) = evaluate_reverb_zones(&[crypt], Vec3::ZERO, 0.08, 0.35);
        assert!((w_out - 0.08).abs() < 1e-5 && (fb_out - 0.35).abs() < 1e-5);
        assert!(w_mid > w_out && w_mid < w_in);
        assert!((w_in - 0.68).abs() < 1e-5 && (fb_in - 0.88).abs() < 1e-5);
        graph_ducked.reverb.set_room_params(w_in, fb_in);
    }
}
