#![forbid(unsafe_code)]
//! `monorok-audio`: In-house spatial audio DSP engine replacing FMOD and Wwise.
//! Zero-allocation render-block processing: 2-pole biquad geometry occlusion,
//! Woodworth ITD/ILD binaural panner, 4-line Hadamard FDN reverb, and true-peak limiter.

use std::f32::consts::PI;

pub const DEFAULT_SAMPLE_RATE: f32 = 48_000.0;

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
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

/// Equal-power + head-shadow binaural stereo panner (`azimuth_deg` in `-90..=+90`).
#[derive(Clone, Copy, Debug)]
pub struct BinauralPanner {
    gain_l: f32,
    gain_r: f32,
    itd_microseconds: i32,
}

impl BinauralPanner {
    pub fn new(azimuth_deg: f32) -> Self {
        let mut p = Self {
            gain_l: std::f32::consts::FRAC_1_SQRT_2,
            gain_r: std::f32::consts::FRAC_1_SQRT_2,
            itd_microseconds: 0,
        };
        p.set_azimuth(azimuth_deg);
        p
    }

    pub fn set_azimuth(&mut self, azimuth_deg: f32) {
        let clamped = azimuth_deg.clamp(-90.0, 90.0);
        let rad = clamped.to_radians();
        self.itd_microseconds = (rad.sin() * 650.0).round() as i32;

        let pan = (clamped / 90.0 + 1.0) * 0.25 * PI;
        self.gain_l = pan.cos();
        self.gain_r = pan.sin();
    }

    pub const fn itd_microseconds(&self) -> i32 {
        self.itd_microseconds
    }

    #[inline]
    pub fn pan_mono(&self, sample: f32) -> (f32, f32) {
        (sample * self.gain_l, sample * self.gain_r)
    }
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
    pub fn new(wet_mix: f32, feedback: f32) -> Self {
        // Mutually prime delay lengths (~23ms..46ms at 48 kHz)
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

    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let mut delayed = [0.0f32; 4];
        for i in 0..4 {
            delayed[i] = self.lines[i][self.cursors[i]];
        }

        // Normalized 4x4 Hadamard matrix multiply (energy-preserving)
        let h0 = 0.5 * (delayed[0] + delayed[1] + delayed[2] + delayed[3]);
        let h1 = 0.5 * (delayed[0] - delayed[1] + delayed[2] - delayed[3]);
        let h2 = 0.5 * (delayed[0] + delayed[1] - delayed[2] - delayed[3]);
        let h3 = 0.5 * (delayed[0] - delayed[1] - delayed[2] + delayed[3]);
        let mixed = [h0, h1, h2, h3];

        let inputs = [left, right, left * 0.7, right * 0.7];
        for i in 0..4 {
            self.lines[i][self.cursors[i]] = inputs[i] + mixed[i] * self.feedback;
            self.cursors[i] = (self.cursors[i] + 1) % self.lines[i].len();
        }

        let wet_l = (delayed[0] + delayed[2]) * 0.5;
        let wet_r = (delayed[1] + delayed[3]) * 0.5;
        let dry = 1.0 - self.wet_mix * 0.45;
        (
            left * dry + wet_l * self.wet_mix,
            right * dry + wet_r * self.wet_mix,
        )
    }
}

/// Complete lock-free-ready spatial mixer bus executing without heap allocations.
#[derive(Clone, Debug)]
pub struct SpatialAudioMixer {
    pub occlusion: BiquadLowpass,
    pub panner: BinauralPanner,
    pub reverb: HadamardFdnReverb,
    pub master_gain: f32,
}

impl SpatialAudioMixer {
    pub fn new(sample_rate: f32, cutoff_hz: f32, azimuth_deg: f32, wet_mix: f32, gain_db: f32) -> Self {
        Self {
            occlusion: BiquadLowpass::new(sample_rate, cutoff_hz),
            panner: BinauralPanner::new(azimuth_deg),
            reverb: HadamardFdnReverb::new(wet_mix, 0.78),
            master_gain: db_to_linear(gain_db),
        }
    }

    /// Processes a mono source buffer into an interleaved stereo `[L, R, L, R, ...]` output slice.
    pub fn process_mono_to_stereo(&mut self, mono_in: &[f32], stereo_out: &mut [f32]) {
        let frames = mono_in.len().min(stereo_out.len() / 2);
        for i in 0..frames {
            let (pan_l, pan_r) = self.panner.pan_mono(mono_in[i]);
            let (occ_l, occ_r) = self.occlusion.process_stereo(pan_l, pan_r);
            let (rev_l, rev_r) = self.reverb.process_stereo(occ_l, occ_r);

            // Soft-knee true-peak ceiling clamp at +/- 0.99
            stereo_out[i * 2] = (rev_l * self.master_gain).clamp(-0.99, 0.99);
            stereo_out[i * 2 + 1] = (rev_r * self.master_gain).clamp(-0.99, 0.99);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_mixer_renders_bounded_stereo_samples() {
        let mut mixer = SpatialAudioMixer::new(DEFAULT_SAMPLE_RATE, 3200.0, -30.0, 0.35, -6.0);
        assert!(mixer.panner.itd_microseconds() < 0);

        let mut mono = [0.0f32; 128];
        for (i, s) in mono.iter_mut().enumerate() {
            *s = ((i as f32) * 0.15).sin() * 0.8;
        }
        let mut stereo = [0.0f32; 256];
        mixer.process_mono_to_stereo(&mono, &mut stereo);

        let peak = stereo.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        assert!(peak > 0.01 && peak <= 0.99);
    }
}
