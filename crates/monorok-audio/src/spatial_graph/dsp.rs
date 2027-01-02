//! Master and bus DSP processors: sidechain compressor, tunnel slapback delay, and
//! 64-frame lookahead true-peak limiter.

use crate::{db_to_linear, flush_denormal_or_nan, DEFAULT_SAMPLE_RATE};

const LIMITER_LOOKAHEAD_FRAMES: usize = 64;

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

/// Zero-allocation stereo lateral wall early-reflection / tunnel slapback delay (`AUD-009`, `AUD-010`)
/// supporting smoothly interpolated dynamic geometry-probed left/right delay tap times before `HadamardFdnReverb`.
#[derive(Clone, Debug)]
pub struct TunnelSlapbackDelay {
    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    cur_tap_l: f32,
    cur_tap_r: f32,
    target_tap_l: f32,
    target_tap_r: f32,
    tap_smooth_coeff: f32,
    cur_mix: f32,
    cur_feedback: f32,
    cursor: usize,
    pub mix: f32,
    pub feedback: f32,
}

impl TunnelSlapbackDelay {
    #[must_use]
    pub fn new(sample_rate: f32, mix: f32) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.max(8_000.0)
        } else {
            DEFAULT_SAMPLE_RATE
        };
        let cap = ((sr * 0.065) as usize).max(256);
        let max_tap = (cap.saturating_sub(2)) as f32;
        let tap_l = (sr * 0.019).clamp(32.0, max_tap);
        let tap_r = (sr * 0.028).clamp(48.0, max_tap);
        // ~20 ms smoothing time prevents zipper clicks when listener moves between walls.
        let tap_smooth_coeff = 1.0 - (-1.0 / (sr * 0.020)).exp();
        let clamped_mix = mix.clamp(0.0, 0.85);
        Self {
            ring_l: vec![0.0; cap],
            ring_r: vec![0.0; cap],
            cur_tap_l: tap_l,
            cur_tap_r: tap_r,
            target_tap_l: tap_l,
            target_tap_r: tap_r,
            tap_smooth_coeff,
            cur_mix: clamped_mix,
            cur_feedback: 0.34,
            cursor: 0,
            mix: clamped_mix,
            feedback: 0.34,
        }
    }

    /// Updates target left/right wall reflection tap delays (`sec`), `mix`, and cross-wall `feedback`
    /// dynamically; `process_stereo` slews fractional tap positions smoothly without zipper clicks.
    pub fn set_dynamic_taps(
        &mut self,
        sample_rate: f32,
        left_sec: f32,
        right_sec: f32,
        mix: f32,
        feedback: f32,
    ) {
        let sr = if sample_rate.is_finite() {
            sample_rate.max(8_000.0)
        } else {
            DEFAULT_SAMPLE_RATE
        };
        let cap = self.ring_l.len().max(64);
        let max_tap = (cap.saturating_sub(2)) as f32;
        let l_sec = if left_sec.is_finite() {
            left_sec.clamp(0.003, 0.060)
        } else {
            0.019
        };
        let r_sec = if right_sec.is_finite() {
            right_sec.clamp(0.003, 0.060)
        } else {
            0.028
        };
        self.target_tap_l = (sr * l_sec).clamp(16.0, max_tap);
        self.target_tap_r = (sr * r_sec).clamp(16.0, max_tap);
        self.tap_smooth_coeff = 1.0 - (-1.0 / (sr * 0.020)).exp();
        self.mix = mix.clamp(0.0, 0.85);
        self.feedback = feedback.clamp(0.0, 0.65);
    }

    #[must_use]
    pub fn tap_times_ms(&self, sample_rate: f32) -> (f32, f32) {
        let sr = if sample_rate.is_finite() {
            sample_rate.max(8_000.0)
        } else {
            DEFAULT_SAMPLE_RATE
        };
        (
            (self.target_tap_l / sr) * 1_000.0,
            (self.target_tap_r / sr) * 1_000.0,
        )
    }

    #[inline]
    fn read_fractional(ring: &[f32], cursor: usize, delay: f32) -> f32 {
        let cap = ring.len();
        let d = delay.clamp(1.0, (cap.saturating_sub(2)) as f32);
        let d0 = d.floor() as usize;
        let frac = d - (d0 as f32);
        let idx0 = (cursor + cap - d0) % cap;
        let idx1 = (cursor + cap - (d0 + 1)) % cap;
        ring[idx0] * (1.0 - frac) + ring[idx1] * frac
    }

    #[inline]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let clean_l = flush_denormal_or_nan(in_l);
        let clean_r = flush_denormal_or_nan(in_r);

        let k = self.tap_smooth_coeff;
        self.cur_tap_l += (self.target_tap_l - self.cur_tap_l) * k;
        self.cur_tap_r += (self.target_tap_r - self.cur_tap_r) * k;
        let target_mix = if self.mix.is_finite() {
            self.mix.clamp(0.0, 0.85)
        } else {
            0.0
        };
        let target_fb = if self.feedback.is_finite() {
            self.feedback.clamp(0.0, 0.65)
        } else {
            0.0
        };
        self.cur_mix += (target_mix - self.cur_mix) * k;
        self.cur_feedback += (target_fb - self.cur_feedback) * k;

        let cap = self.ring_l.len();
        let dl = flush_denormal_or_nan(Self::read_fractional(
            &self.ring_l,
            self.cursor,
            self.cur_tap_l,
        ));
        let dr = flush_denormal_or_nan(Self::read_fractional(
            &self.ring_r,
            self.cursor,
            self.cur_tap_r,
        ));
        self.ring_l[self.cursor] = flush_denormal_or_nan(clean_l + dr * self.cur_feedback);
        self.ring_r[self.cursor] = flush_denormal_or_nan(clean_r + dl * self.cur_feedback);
        self.cursor = (self.cursor + 1) % cap;
        (
            flush_denormal_or_nan(clean_l + dl * self.cur_mix),
            flush_denormal_or_nan(clean_r + dr * self.cur_mix),
        )
    }
}

/// Zero-allocation lookahead brickwall stereo peak limiter (`AUD-002`).
#[derive(Clone, Debug)]
pub struct LookaheadTruePeakLimiter {
    ceiling: f32,
    attack_coeff: f32,
    release_coeff: f32,
    gain: f32,
    delay_l: [f32; LIMITER_LOOKAHEAD_FRAMES],
    delay_r: [f32; LIMITER_LOOKAHEAD_FRAMES],
    cursor: usize,
}

impl LookaheadTruePeakLimiter {
    #[must_use]
    pub fn new(sample_rate: f32, ceiling_db: f32, release_ms: f32) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.max(8_000.0)
        } else {
            DEFAULT_SAMPLE_RATE
        };
        Self {
            ceiling: db_to_linear(ceiling_db).clamp(0.1, 0.995),
            // Smooth exponential attack reaching >99% of target attenuation across the 64-frame lookahead window.
            attack_coeff: (-5.0 / (LIMITER_LOOKAHEAD_FRAMES as f32)).exp(),
            release_coeff: (-1.0 / (sr * release_ms.max(10.0) * 0.001)).exp(),
            gain: 1.0,
            delay_l: [0.0; LIMITER_LOOKAHEAD_FRAMES],
            delay_r: [0.0; LIMITER_LOOKAHEAD_FRAMES],
            cursor: 0,
        }
    }

    #[inline]
    pub fn process_stereo_frame(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let clean_l = flush_denormal_or_nan(in_l);
        let clean_r = flush_denormal_or_nan(in_r);

        let delayed_l = flush_denormal_or_nan(self.delay_l[self.cursor]);
        let delayed_r = flush_denormal_or_nan(self.delay_r[self.cursor]);
        self.delay_l[self.cursor] = clean_l;
        self.delay_r[self.cursor] = clean_r;
        self.cursor = (self.cursor + 1) % LIMITER_LOOKAHEAD_FRAMES;

        let mut window_peak = 0.0_f32;
        for i in 0..LIMITER_LOOKAHEAD_FRAMES {
            window_peak = window_peak
                .max(self.delay_l[i].abs())
                .max(self.delay_r[i].abs());
        }
        let target_gain = if window_peak > self.ceiling {
            self.ceiling / window_peak
        } else {
            1.0
        };
        if !self.gain.is_finite() {
            self.gain = 1.0;
        }
        if target_gain < self.gain {
            self.gain = target_gain + self.attack_coeff * (self.gain - target_gain);
        } else {
            self.gain = target_gain + self.release_coeff * (self.gain - target_gain);
        }

        // Brickwall guarantee on the exact delayed frame exiting the lookahead ring.
        let delayed_peak = delayed_l.abs().max(delayed_r.abs());
        if delayed_peak > self.ceiling {
            self.gain = self.gain.min(self.ceiling / delayed_peak);
        }
        self.gain = self.gain.clamp(0.0, 1.0);

        (
            flush_denormal_or_nan((delayed_l * self.gain).clamp(-self.ceiling, self.ceiling)),
            flush_denormal_or_nan((delayed_r * self.gain).clamp(-self.ceiling, self.ceiling)),
        )
    }

    /// Processes an interleaved stereo block in-place through the 64-frame lookahead limiter ring.
    pub fn limit_block_in_place(&mut self, stereo: &mut [f32]) {
        for pair in stereo.chunks_exact_mut(2) {
            let (l, r) = self.process_stereo_frame(pair[0], pair[1]);
            pair[0] = l;
            pair[1] = r;
        }
    }
}
