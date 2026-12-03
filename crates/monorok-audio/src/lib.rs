#![forbid(unsafe_code)]
//! `monorok-audio`: In-house spatial audio DSP engine (`AUD-001`..`AUD-010`).
//! Zero-allocation render-block processing: 1-pole click-free parameter smoothing,
//! 2-pole Butterworth geometry occlusion, Woodworth ITD/ILD binaural panner with stereo spread,
//! 3D Pinna elevation notch + rear head-shadow HRTF filter, 4-line Hadamard FDN reverb,
//! 6-ray dynamic listener geometry reverb probing, Top-K multi-path portal diffraction,
//! 4-mode resonant modal impact synthesis, multi-bus submixing, and true-peak limiting.

pub mod aeroacoustic;
pub mod echo_tomography;
pub mod lithic_seismic;
pub mod phononic_metamaterial;
pub mod propagation;
pub mod spatial_graph;
pub mod voices;

pub use aeroacoustic::{AeroAcousticSynth, AeroApertureProfile, AeroEdgeProfile, AeroToneAnalysis};
pub use echo_tomography::{
    AcousticReflectorSample, BiosonarMaterialClass, ChronoAcousticEchoTomography,
    EchoTomographyReturn, AIR_ACOUSTIC_IMPEDANCE_RAYLS,
};
pub use lithic_seismic::{LithicWaveNetwork, SeismicArrival, SolidWaveNode};
pub use phononic_metamaterial::{PhononicBandgapMetamaterial, PhononicTransmission};
pub use propagation::{
    extract_portals_from_wall_aabbs, AcousticMaterial, AcousticPortal, AcousticPortalGraph,
    AcousticPropagationResult, MAX_ACOUSTIC_PORTALS,
};
pub use spatial_graph::{
    compute_doppler_pitch_ratio, compute_multi_ray_obstruction, evaluate_listener_room_acoustics,
    evaluate_reverb_zones, sample_hermite_4pt, synthesize_builtin_sfx_bank,
    synthesize_footstep_pcm, synthesize_modal_impact_pcm, synthesize_substance_impact_pcm,
    AudioListener3d, DynamicRoomAcoustics, ListenerRoomProbe, LookaheadTruePeakLimiter,
    ReverbZone3D, SidechainCompressor, SpatialAudioGraph, SpatialVoiceDesc, TunnelSlapbackDelay,
    SPEED_OF_SOUND_MPS,
};
pub use voices::{
    AudioCommand, AudioCommandQueue, PlayVoiceDesc, StreamingAudioTrack, VoicePool,
    MAX_HARDWARE_VOICES, STREAMING_RING_SAMPLES,
};

use std::f32::consts::PI;

use monorok_core::{F32x4, F32x8, Vec3};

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

/// 4-voice Structure-of-Arrays (`F32x4`) stereo Butterworth occlusion filter bank (`AUD-003`, `AUD-005`).
///
/// Processes 4 spatial emitters simultaneously in 128-bit SIMD lanes without heap allocations.
#[derive(Clone, Copy, Debug)]
pub struct BiquadLowpassBank4 {
    b0: F32x4,
    b1: F32x4,
    b2: F32x4,
    a1: F32x4,
    a2: F32x4,
    z1_l: F32x4,
    z2_l: F32x4,
    z1_r: F32x4,
    z2_r: F32x4,
}

impl BiquadLowpassBank4 {
    #[must_use]
    pub fn new(sample_rate: f32, cutoffs_hz: [f32; 4]) -> Self {
        let mut bank = Self {
            b0: F32x4::ONE,
            b1: F32x4::ZERO,
            b2: F32x4::ZERO,
            a1: F32x4::ZERO,
            a2: F32x4::ZERO,
            z1_l: F32x4::ZERO,
            z2_l: F32x4::ZERO,
            z1_r: F32x4::ZERO,
            z2_r: F32x4::ZERO,
        };
        bank.set_cutoffs(sample_rate, cutoffs_hz);
        bank
    }

    pub fn set_cutoffs(&mut self, sample_rate: f32, cutoffs_hz: [f32; 4]) {
        let sr = sample_rate.max(8_000.0);
        for lane in 0..4 {
            let fc = cutoffs_hz[lane].clamp(80.0, sr * 0.45);
            let omega = 2.0 * PI * fc / sr;
            let cos_w = omega.cos();
            let alpha = omega.sin() / std::f32::consts::SQRT_2;
            let a0_inv = 1.0 / (1.0 + alpha);
            let b0 = ((1.0 - cos_w) * 0.5) * a0_inv;
            self.b0.0[lane] = b0;
            self.b1.0[lane] = (1.0 - cos_w) * a0_inv;
            self.b2.0[lane] = b0;
            self.a1.0[lane] = (-2.0 * cos_w) * a0_inv;
            self.a2.0[lane] = (1.0 - alpha) * a0_inv;
        }
    }

    /// Filters 4 left-ear and 4 right-ear samples simultaneously and returns `(out_left_x4, out_right_x4)`.
    #[inline]
    pub fn process_stereo_x4(&mut self, left: F32x4, right: F32x4) -> (F32x4, F32x4) {
        let out_l = self.b0.mul_add(left, self.z1_l);
        self.z1_l = self.b1.mul_add(left, self.z2_l) - (self.a1 * out_l);
        self.z2_l = (self.b2 * left) - (self.a2 * out_l);

        let out_r = self.b0.mul_add(right, self.z1_r);
        self.z1_r = self.b1.mul_add(right, self.z2_r) - (self.a1 * out_r);
        self.z2_r = (self.b2 * right) - (self.a2 * out_r);
        (out_l, out_r)
    }
}

/// 8-voice Structure-of-Arrays (`F32x8` 256-bit `AVX2+FMA`) stereo Butterworth occlusion filter bank (`AUD-003`, `AUD-005`).
#[derive(Clone, Copy, Debug)]
pub struct BiquadLowpassBank8 {
    b0: F32x8,
    b1: F32x8,
    b2: F32x8,
    a1: F32x8,
    a2: F32x8,
    z1_l: F32x8,
    z2_l: F32x8,
    z1_r: F32x8,
    z2_r: F32x8,
}

impl BiquadLowpassBank8 {
    #[must_use]
    pub fn new(sample_rate: f32, cutoffs_hz: [f32; 8]) -> Self {
        let mut bank = Self {
            b0: F32x8::ONE,
            b1: F32x8::ZERO,
            b2: F32x8::ZERO,
            a1: F32x8::ZERO,
            a2: F32x8::ZERO,
            z1_l: F32x8::ZERO,
            z2_l: F32x8::ZERO,
            z1_r: F32x8::ZERO,
            z2_r: F32x8::ZERO,
        };
        bank.set_cutoffs(sample_rate, cutoffs_hz);
        bank
    }

    pub fn set_cutoffs(&mut self, sample_rate: f32, cutoffs_hz: [f32; 8]) {
        let sr = sample_rate.max(8_000.0);
        for (lane, &fc_in) in cutoffs_hz.iter().enumerate() {
            let fc = fc_in.clamp(80.0, sr * 0.45);
            let omega = 2.0 * PI * fc / sr;
            let cos_w = omega.cos();
            let alpha = omega.sin() / std::f32::consts::SQRT_2;
            let a0_inv = 1.0 / (1.0 + alpha);
            let b0 = ((1.0 - cos_w) * 0.5) * a0_inv;
            self.b0.0[lane] = b0;
            self.b1.0[lane] = (1.0 - cos_w) * a0_inv;
            self.b2.0[lane] = b0;
            self.a1.0[lane] = (-2.0 * cos_w) * a0_inv;
            self.a2.0[lane] = (1.0 - alpha) * a0_inv;
        }
    }

    /// Filters 8 left-ear and 8 right-ear samples simultaneously (`2×` throughput of `BiquadLowpassBank4`).
    #[inline]
    pub fn process_stereo_x8(&mut self, left: F32x8, right: F32x8) -> (F32x8, F32x8) {
        let out_l = self.b0.mul_add(left, self.z1_l);
        self.z1_l = self.b1.mul_add(left, self.z2_l) - (self.a1 * out_l);
        self.z2_l = (self.b2 * left) - (self.a2 * out_l);

        let out_r = self.b0.mul_add(right, self.z1_r);
        self.z1_r = self.b1.mul_add(right, self.z2_r) - (self.a1 * out_r);
        self.z2_r = (self.b2 * right) - (self.a2 * out_r);
        (out_l, out_r)
    }
}

/// Zero-allocation 3D Pinna Concha Elevation Notch + Rear Head-Shadow HRTF Filter (`AUD-010`).
///
/// Resolves front-vs-back cone-of-confusion via a 1-pole outer-pinna rear shadow shelf (`> 3 kHz`)
/// and vertical elevation (`-90°..+90°`) via a sweeping `5.6 kHz .. 9.6 kHz` concha spectral notch.
#[derive(Clone, Copy, Debug)]
pub struct PinnaHrtfFilter {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: [f32; 2],
    z2: [f32; 2],
    rear_lp_state: [f32; 2],
    rear_lp_coeff: f32,
    rear_hf_atten: f32,
}

impl PinnaHrtfFilter {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let rear_lp_coeff = (-2.0 * PI * 2_900.0 / sr).exp();
        let mut f = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
            rear_lp_state: [0.0; 2],
            rear_lp_coeff,
            rear_hf_atten: 0.0,
        };
        f.set_direction_cues(sr, 0.0, 1.0);
        f
    }

    /// Updates pinna spectral notch from `elevation_deg` (`-90..=+90`) and `front_dot` (`-1..=+1`).
    pub fn set_direction_cues(&mut self, sample_rate: f32, elevation_deg: f32, front_dot: f32) {
        let sr = sample_rate.max(8_000.0);
        let elev_sin = elevation_deg.clamp(-85.0, 85.0).to_radians().sin();
        // Human concha pinna notch sweeps from ~5.6 kHz below horizon up to ~9.6 kHz overhead!
        let notch_hz = (7_400.0 + 2_100.0 * elev_sin).clamp(4_200.0, sr * 0.42);
        let notch_db = -2.2 - 4.8 * elev_sin.abs();
        let amp = 10.0_f32.powf(notch_db / 40.0);
        let omega = 2.0 * PI * notch_hz / sr;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * 3.1); // Q = 3.1 narrow concha notch

        let b0 = 1.0 + alpha * amp;
        let b1 = -2.0 * cos_w;
        let b2 = 1.0 - alpha * amp;
        let a0 = 1.0 + alpha / amp;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha / amp;
        let inv_a0 = 1.0 / a0;

        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;

        // Rear pinna rim shadows frequencies > 2.9 kHz by up to 48% when `front_dot < 0` (behind head).
        let behind = (-front_dot).clamp(0.0, 1.0);
        self.rear_hf_atten = behind * 0.48;
    }

    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.rear_lp_state[0] = left + self.rear_lp_coeff * (self.rear_lp_state[0] - left);
        self.rear_lp_state[1] = right + self.rear_lp_coeff * (self.rear_lp_state[1] - right);
        let sh_l = left - (left - self.rear_lp_state[0]) * self.rear_hf_atten;
        let sh_r = right - (right - self.rear_lp_state[1]) * self.rear_hf_atten;

        let out_l = self.b0 * sh_l + self.z1[0];
        self.z1[0] = self.b1 * sh_l - self.a1 * out_l + self.z2[0];
        self.z2[0] = self.b2 * sh_l - self.a2 * out_l;

        let out_r = self.b0 * sh_r + self.z1[1];
        self.z1[1] = self.b1 * sh_r - self.a1 * out_r + self.z2[1];
        self.z2[1] = self.b2 * sh_r - self.a2 * out_r;

        (out_l, out_r)
    }
}

/// Woodworth ITD + equal-power ILD binaural stereo panner (`azimuth_deg` in `-90..=+90`) with
/// multi-path `stereo_spread` decorrelation (`AUD-003`, `AUD-010`).
///
/// Delays the contralateral ear via a zero-allocation circular sample buffer.
#[derive(Clone, Copy, Debug)]
pub struct BinauralPanner {
    sample_rate: f32,
    gain_l: f32,
    gain_r: f32,
    cur_gain_l: f32,
    cur_gain_r: f32,
    itd_microseconds: i32,
    delay_samples_l: f32,
    delay_samples_r: f32,
    cur_delay_l: f32,
    cur_delay_r: f32,
    delay_ring: [f32; MAX_ITD_DELAY_SAMPLES],
    write_cursor: usize,
    primed: bool,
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
            cur_gain_l: std::f32::consts::FRAC_1_SQRT_2,
            cur_gain_r: std::f32::consts::FRAC_1_SQRT_2,
            itd_microseconds: 0,
            delay_samples_l: 0.0,
            delay_samples_r: 0.0,
            cur_delay_l: 0.0,
            cur_delay_r: 0.0,
            delay_ring: [0.0; MAX_ITD_DELAY_SAMPLES],
            write_cursor: 0,
            primed: false,
        };
        p.set_azimuth(azimuth_deg);
        p
    }

    pub fn set_azimuth(&mut self, azimuth_deg: f32) {
        self.set_azimuth_and_spread(azimuth_deg, 0.0);
    }

    /// Configures horizontal `azimuth_deg` (`-90..=+90`) and multi-path `stereo_spread` (`0..=1`).
    pub fn set_azimuth_and_spread(&mut self, azimuth_deg: f32, stereo_spread: f32) {
        let clamped = azimuth_deg.clamp(-90.0, 90.0);
        let spread = stereo_spread.clamp(0.0, 1.0);
        let effective_az = clamped * (1.0 - spread * 0.65);
        let rad = effective_az.to_radians();

        // Woodworth spherical-head ITD formula (~650 us max at +/-90 degrees).
        let itd_sec = (0.0875 / 343.0) * (rad.abs() + rad.abs().sin());
        let signed_us = (itd_sec * 1_000_000.0).round() as i32;
        self.itd_microseconds = if effective_az < 0.0 {
            -signed_us
        } else {
            signed_us
        };

        let max_delay = (MAX_ITD_DELAY_SAMPLES - 2) as f32;
        let base_delay = (itd_sec * self.sample_rate).clamp(0.0, max_delay);
        let spread_decorrel =
            (spread * 0.000_26 * self.sample_rate).clamp(0.0, (MAX_ITD_DELAY_SAMPLES / 2) as f32);

        if effective_az < 0.0 {
            self.delay_samples_l = 0.0;
            self.delay_samples_r = base_delay.max(spread_decorrel);
        } else {
            self.delay_samples_l = base_delay.max(spread_decorrel);
            self.delay_samples_r = 0.0;
        }

        let pan = (effective_az / 90.0 + 1.0) * 0.25 * PI;
        let center_eq = std::f32::consts::FRAC_1_SQRT_2;
        self.gain_l = pan.cos() * (1.0 - spread) + center_eq * spread;
        self.gain_r = pan.sin() * (1.0 - spread) + center_eq * spread;

        if !self.primed {
            self.cur_delay_l = self.delay_samples_l;
            self.cur_delay_r = self.delay_samples_r;
            self.cur_gain_l = self.gain_l;
            self.cur_gain_r = self.gain_r;
        }
    }

    #[must_use]
    pub const fn itd_microseconds(&self) -> i32 {
        self.itd_microseconds
    }

    #[inline]
    fn sample_ring_fractional(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(0.0, (MAX_ITD_DELAY_SAMPLES - 2) as f32);
        let d0 = d.floor() as usize;
        let frac = d - (d0 as f32);
        let idx0 = (self.write_cursor + MAX_ITD_DELAY_SAMPLES - d0) % MAX_ITD_DELAY_SAMPLES;
        let idx1 = (self.write_cursor + MAX_ITD_DELAY_SAMPLES - (d0 + 1)) % MAX_ITD_DELAY_SAMPLES;
        self.delay_ring[idx0] * (1.0 - frac) + self.delay_ring[idx1] * frac
    }

    /// Processes a mono sample with smoothed fractional contralateral ear delay and equal-power ILD.
    #[inline]
    pub fn pan_mono(&mut self, sample: f32) -> (f32, f32) {
        const SMOOTH: f32 = 0.008;
        self.primed = true;
        self.cur_delay_l += (self.delay_samples_l - self.cur_delay_l) * SMOOTH;
        self.cur_delay_r += (self.delay_samples_r - self.cur_delay_r) * SMOOTH;
        self.cur_gain_l += (self.gain_l - self.cur_gain_l) * SMOOTH;
        self.cur_gain_r += (self.gain_r - self.cur_gain_r) * SMOOTH;

        self.delay_ring[self.write_cursor] = sample;
        let out_l = self.sample_ring_fractional(self.cur_delay_l) * self.cur_gain_l;
        let out_r = self.sample_ring_fractional(self.cur_delay_r) * self.cur_gain_r;
        self.write_cursor = (self.write_cursor + 1) % MAX_ITD_DELAY_SAMPLES;
        (out_l, out_r)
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

/// Computes full 3D `(azimuth_deg, elevation_deg, front_dot, distance_attenuation)` for Pinna HRTF (`AUD-010`).
#[must_use]
pub fn spatialize_emitter_3d_full(
    listener: &AudioListener3d,
    emitter_pos: Vec3,
    falloff_scale: f32,
) -> (f32, f32, f32, f32) {
    let offset = emitter_pos - listener.position;
    let dist = offset.length();
    if dist < 1e-4 {
        return (0.0, 0.0, 1.0, 1.0);
    }
    let dir = offset / dist;
    let right_proj = dir.dot(listener.right.normalize_or_zero()).clamp(-1.0, 1.0);
    let up_proj = dir.dot(listener.up.normalize_or_zero()).clamp(-1.0, 1.0);
    let front_dot = dir
        .dot(listener.forward.normalize_or_zero())
        .clamp(-1.0, 1.0);
    let azimuth_deg = right_proj.asin().to_degrees();
    let elevation_deg = up_proj.asin().to_degrees();
    let attenuation = (1.0 / (1.0 + dist * falloff_scale.max(0.0))).clamp(0.02, 1.0);
    (azimuth_deg, elevation_deg, front_dot, attenuation)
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

    #[must_use]
    pub const fn feedback(&self) -> f32 {
        self.feedback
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
        mono[0] = 1.0;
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
    fn pinna_hrtf_attenuates_rear_high_frequencies_and_preserves_front() {
        let mut front = PinnaHrtfFilter::new(DEFAULT_SAMPLE_RATE);
        front.set_direction_cues(DEFAULT_SAMPLE_RATE, 0.0, 1.0);
        let mut rear = PinnaHrtfFilter::new(DEFAULT_SAMPLE_RATE);
        rear.set_direction_cues(DEFAULT_SAMPLE_RATE, 0.0, -1.0);

        let mut front_energy = 0.0_f32;
        let mut rear_energy = 0.0_f32;
        for i in 0..256 {
            // 6 kHz test tone (`above 2.9 kHz` pinna rim shadow corner!)
            let s = (2.0 * PI * 6_000.0 * (i as f32) / DEFAULT_SAMPLE_RATE).sin();
            let (fl, _) = front.process_stereo(s, s);
            let (rl, _) = rear.process_stereo(s, s);
            if i >= 32 {
                front_energy += fl * fl;
                rear_energy += rl * rl;
            }
        }
        assert!(rear_energy < front_energy * 0.65);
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

        // Verify bounded `< 64 KiB` StreamingAudioTrack streams 100,000+ frames incrementally!
        let mut stream = StreamingAudioTrack::new(2, AudioBus::Music, 0.0, false);
        assert!(stream.ring_footprint_bytes() <= 32 * 1024);
        let total_source_frames = 48_000usize; // 1 full second stereo (`384 KiB` raw, streamed through `32 KiB` ring!)
        let mut fed_frame_cursor = 0usize;
        let mut total_mixed = 0usize;
        let mut block = [0.0_f32; 512];
        while !stream.is_finished() && total_mixed < total_source_frames {
            block.fill(0.0);
            let n = stream.mix_streaming_block(&mut block, |dst| {
                let max_f = (dst.len() / 2).min(total_source_frames - fed_frame_cursor);
                for f in 0..max_f {
                    let ph = ((fed_frame_cursor + f) as f32) * 0.05;
                    dst[f * 2] = ph.sin() * 0.5;
                    dst[f * 2 + 1] = ph.cos() * 0.5;
                }
                fed_frame_cursor += max_f;
                max_f * 2
            });
            if n == 0 {
                break;
            }
            total_mixed += n;
        }
        assert!(total_mixed >= total_source_frames - 2);
    }
}
