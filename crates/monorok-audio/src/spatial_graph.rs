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

use monorok_core::{F32x8, Vec3};

use crate::{
    db_to_linear, flush_denormal_or_nan, spatialize_emitter_3d_full, AcousticMaterial, AudioBus,
    BinauralPanner, BiquadLowpassBank8, HadamardFdnReverb, OnePoleSmoother, PinnaHrtfFilter,
    DEFAULT_SAMPLE_RATE, MAX_HARDWARE_VOICES,
};

/// Speed of sound in dry air at 20 °C (`m/s`).
pub const SPEED_OF_SOUND_MPS: f32 = 343.0;
const LIMITER_LOOKAHEAD_FRAMES: usize = 64;
const MAX_BLOCK_FRAMES: usize = 512;
const VOICE_DECLICK_FADE_SEC: f32 = 0.003;
const VOICE_LOWPASS_BANKS: usize = MAX_HARDWARE_VOICES / 8;

/// 4-point Hermite / Catmull-Rom cubic interpolation of `pcm` at fractional frame `cursor`.
///
/// For non-looping voices, negative `cursor` in `[-240_000.0, 0.0)` outputs `Some(0.0)` to model
/// physical speed-of-sound propagation delay before the wavefront arrives at the listener (`AUD-010`).
#[must_use]
pub fn sample_hermite_4pt(pcm: &[f32], cursor: f64, looping: bool) -> Option<f32> {
    let len = pcm.len();
    if len == 0 || !cursor.is_finite() {
        return None;
    }
    if !looping && cursor < 0.0 {
        return if cursor >= -240_000.0 {
            Some(0.0)
        } else {
            None
        };
    }
    let idx0 = if looping {
        (cursor.rem_euclid(len as f64)) as usize
    } else {
        if (cursor as usize) >= len {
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
        let s = if looping {
            pcm[raw.rem_euclid(len as isize) as usize]
        } else {
            pcm[raw.clamp(0, (len - 1) as isize) as usize]
        };
        flush_denormal_or_nan(s)
    };

    let ym1 = fetch(-1);
    let y0 = fetch(0);
    let y1 = fetch(1);
    let y2 = fetch(2);

    let c0 = y0;
    let c1 = 0.5 * (y1 - ym1);
    let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
    Some(flush_denormal_or_nan(
        ((c3 * frac + c2) * frac + c1) * frac + c0,
    ))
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
    let cutoff_hz = 18_000.0 * (450.0_f32 / 18_000.0).powf(obstruction);
    (obstruction, cutoff_hz)
}

/// 6-ray listener-local room geometry probe (`[+right, -right, +up, -up, +fwd, -fwd]`) (`AUD-010`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ListenerRoomProbe {
    /// Hit distances (`m`) along `[+right, -right, +up, -up, +fwd, -fwd]`, or `f32::INFINITY` if open air.
    pub wall_distances_m: [f32; 6],
    /// Surface material hit along each of the 6 probe axes.
    pub wall_materials: [AcousticMaterial; 6],
}

impl Default for ListenerRoomProbe {
    fn default() -> Self {
        Self {
            wall_distances_m: [f32::INFINITY; 6],
            wall_materials: [AcousticMaterial::Stone; 6],
        }
    }
}

/// Dynamic image-source early-reflection taps and Sabine `RT60` reverb parameters derived from a
/// [`ListenerRoomProbe`] without requiring manual `ReverbZone3D` authoring (`AUD-010`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicRoomAcoustics {
    pub tap_left_sec: f32,
    pub tap_right_sec: f32,
    pub slapback_mix: f32,
    pub slapback_feedback: f32,
    pub reverb_wet: f32,
    pub reverb_feedback: f32,
    pub estimated_rt60_sec: f32,
    pub enclosure_factor: f32,
}

impl DynamicRoomAcoustics {
    /// Converts a GPU RT-Core or CPU [`monorok_rhi::GpuWaveProbeResult`] multi-bounce wave-physics
    /// probe directly into [`DynamicRoomAcoustics`] reverb & slapback parameters (`AUD-011`).
    #[must_use]
    pub fn from_wave_probe_result(res: &monorok_rhi::GpuWaveProbeResult) -> Self {
        let rt60 = res.acoustics[1].clamp(0.08, 6.5);
        let early_ratio = res.acoustics[2].clamp(0.0, 1.0);
        let mfp = res.acoustics[3].clamp(0.35, 50.0);
        let enclosure = (1.0 - res.photometric[2] * 0.75).clamp(0.1, 1.0);
        let tap_sec = ((2.0 * mfp * 0.65) / SPEED_OF_SOUND_MPS).clamp(0.004, 0.056);
        let lateral_bias = res.reflection_and_radar[0].clamp(-0.6, 0.6) * 0.006;

        Self {
            tap_left_sec: (tap_sec - lateral_bias).clamp(0.004, 0.056),
            tap_right_sec: (tap_sec + lateral_bias).clamp(0.004, 0.056),
            slapback_mix: (0.06 + early_ratio * 0.44).clamp(0.06, 0.54),
            slapback_feedback: (0.14 + early_ratio * 0.34).clamp(0.12, 0.52),
            reverb_wet: (0.10 + (rt60 / 2.8).clamp(0.05, 1.0) * 0.68).clamp(0.10, 0.84),
            reverb_feedback: (0.46 + (rt60 / 3.4).clamp(0.0, 1.0) * 0.45).clamp(0.45, 0.93),
            estimated_rt60_sec: rt60,
            enclosure_factor: enclosure,
        }
    }
}

/// Evaluates Sabine `RT60` and first-order lateral wall early reflections from 6 local geometry rays (`AUD-010`).
#[must_use]
pub fn evaluate_listener_room_acoustics(probe: &ListenerRoomProbe) -> DynamicRoomAcoustics {
    let max_probe_m = 28.0_f32;
    let mut hit_count = 0u32;
    let mut alpha_sum = 0.0_f32;
    let mut clamped_d = [max_probe_m; 6];

    for i in 0..6 {
        let d = probe.wall_distances_m[i];
        if d.is_finite() && d < max_probe_m {
            hit_count += 1;
            clamped_d[i] = d.clamp(0.35, max_probe_m);
            alpha_sum += probe.wall_materials[i].absorption_coeff();
        } else {
            // Open sky / unenclosed escape aperture acts as a 100% absorptive window (`alpha = 1.0`).
            alpha_sum += 1.0;
        }
    }

    let enclosure = (hit_count as f32) / 6.0;
    let mean_alpha = (alpha_sum / 6.0).clamp(0.04, 1.0);

    let width = (clamped_d[0] + clamped_d[1]).clamp(0.8, 56.0);
    let height = (clamped_d[2] + clamped_d[3]).clamp(1.2, 56.0);
    let depth = (clamped_d[4] + clamped_d[5]).clamp(0.8, 56.0);
    let volume = width * height * depth;
    let surface_area = 2.0 * (width * height + width * depth + height * depth);

    // Sabine reverberation equation: `RT60 = 0.161 * V / (S * mean_alpha)`.
    let rt60 = ((0.161 * volume) / (surface_area * mean_alpha).max(0.5)).clamp(0.12, 4.8);

    // First-order image-source round-trip delay `tau = 2 * d / c` for right (`0`) and left (`1`) walls!
    let tap_right_sec = ((2.0 * clamped_d[0]) / SPEED_OF_SOUND_MPS).clamp(0.004, 0.056);
    let tap_left_sec = ((2.0 * clamped_d[1]) / SPEED_OF_SOUND_MPS).clamp(0.004, 0.056);

    let lateral_reflectivity = 1.0
        - f32::midpoint(
            probe.wall_materials[0].absorption_coeff(),
            probe.wall_materials[1].absorption_coeff(),
        );
    let corridor_narrowness = (1.0 - (width / 16.0)).clamp(0.0, 1.0);
    let slapback_mix =
        (0.08 + corridor_narrowness * lateral_reflectivity * enclosure * 0.46).clamp(0.06, 0.54);
    let slapback_feedback =
        (0.16 + lateral_reflectivity * corridor_narrowness * 0.34).clamp(0.12, 0.52);

    let reverb_wet = (0.10 + enclosure * (rt60 / 2.6).clamp(0.10, 1.0) * 0.68).clamp(0.10, 0.82);
    let reverb_feedback =
        (0.48 + (rt60 / 3.2).clamp(0.0, 1.0) * 0.43 * enclosure).clamp(0.45, 0.92);

    DynamicRoomAcoustics {
        tap_left_sec,
        tap_right_sec,
        slapback_mix,
        slapback_feedback,
        reverb_wet,
        reverb_feedback,
        estimated_rt60_sec: rt60,
        enclosure_factor: enclosure,
    }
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

/// 3D listener state updated from the active camera / player transform + velocity (`AUD-003`, `AUD-010`).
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
    /// `refresh_voice_spatial_params` to strictly 1× per voice per frame.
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

    /// Flushes all pending deferred spatial parameter updates in a single pass (`<= 1×/voice/frame`).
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

        // Process voices in 8-wide SIMD lowpass banks (`4 × BiquadLowpassBank8 = 32` voices).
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

/// Synthesizes a physical 4-mode resonant modal impact clip (`Stone`, `Metal`, `Glass`, `Wood`,
/// `Velvet`, `Water`, `Snow`) excited by a hardness-shaped contact transient (`AUD-010`).
#[must_use]
pub fn synthesize_modal_impact_pcm(
    sample_rate: f32,
    material: AcousticMaterial,
    hardness: f32,
) -> Vec<f32> {
    let sr = sample_rate.max(8_000.0);
    let dur = match material {
        AcousticMaterial::Metal | AcousticMaterial::Glass => 0.36,
        AcousticMaterial::Water => 0.28,
        _ => 0.20,
    };
    let len = (sr * dur) as usize;
    let modes = material.modal_modes();
    let hard = hardness.clamp(0.1, 1.5);
    let tau = std::f32::consts::TAU;
    let mut lfsr = 0x9E37_79B9_u32 ^ (material as u32 + 1).wrapping_mul(0x85EB_CA6B);
    let mut out = Vec::with_capacity(len);

    for i in 0..len {
        let t = (i as f32) / sr;
        lfsr = lfsr.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = ((lfsr >> 16) as f32 / 32768.0) - 1.0;

        let mut modal_sum = 0.0_f32;
        for &(freq, decay, amp) in &modes {
            let pitch_mod = if material == AcousticMaterial::Water {
                1.0 + 0.35 * (t * 18.0).min(1.0) // Rising bubble pitch chirp!
            } else {
                1.0
            };
            modal_sum += (tau * freq * pitch_mod * t).sin() * (-t * decay).exp() * amp;
        }

        let grit_decay = if material == AcousticMaterial::Snow {
            24.0
        } else {
            78.0 / hard
        };
        let contact_burst = noise * (-t * grit_decay).exp() * 0.28 * hard;
        out.push((modal_sum + contact_burst).clamp(-0.94, 0.94));
    }
    out
}

/// Synthesizes a surface-accurate player/AI footstep clip (`Stone` boot crunch/thud, `Metal` grate
/// clank, `Snow` crisp compression, `Water` puddle slosh) (`AUD-010`).
#[must_use]
pub fn synthesize_footstep_pcm(sample_rate: f32, material: AcousticMaterial) -> Vec<f32> {
    let sr = sample_rate.max(8_000.0);
    let len = (sr * 0.16) as usize;
    let tau = std::f32::consts::TAU;
    let modes = material.modal_modes();
    let mut lfsr = 0x517C_C1B7_u32 ^ (material as u32 + 3).wrapping_mul(0x27D4_EB2F);
    let mut lp = 0.0_f32;
    let mut out = Vec::with_capacity(len);

    for i in 0..len {
        let t = (i as f32) / sr;
        lfsr ^= lfsr << 13;
        lfsr ^= lfsr >> 17;
        lfsr ^= lfsr << 5;
        let white = ((lfsr & 0xFFFF) as f32 / 32768.0) - 1.0;
        lp = lp * 0.48 + white * 0.52;

        // Heel strike (`t = 0`) + subtle sole roll (`t = 38 ms`)!
        let heel = (-t * 48.0).exp();
        let sole = (-(t - 0.038).max(0.0) * 62.0).exp() * f32::from(u8::from(t >= 0.038)) * 0.55;
        let step_env = heel + sole;

        let body = (tau * modes[0].0 * 0.85 * t).sin() * (-t * 28.0).exp() * 0.45
            + (tau * modes[1].0 * t).sin() * step_env * 0.22;
        let texture = if material == AcousticMaterial::Snow {
            (white - lp * 0.4) * step_env * 0.52
        } else {
            lp * step_env * 0.42
        };
        out.push((body + texture).clamp(-0.90, 0.90));
    }
    out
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
        let s = (tau * 110.0 * t).sin() * 0.35
            + (tau * 165.0 * t).sin() * 0.22
            + (tau * 220.0 * t).sin() * 0.15;
        warm_pad.push(s);
    }

    vec![stone_impact, chime_ping, warm_pad, alert_pulse]
}

/// Synthesizes a 6-mode physical Euler-Bernoulli / Kirchhoff modal impact waveform (`AUD-009`, `PHY-010`)
/// directly from a [`monorok_core::PhysicalSubstance`]'s elastic wave speed `c_L = sqrt(E / rho)` and
/// viscoelastic internal loss tangent `tan(delta)`!
#[must_use]
pub fn synthesize_substance_impact_pcm(
    substance: &monorok_core::PhysicalSubstance,
    characteristic_length_m: f32,
    impact_energy_joules: f32,
    sample_rate: f32,
) -> Vec<f32> {
    let sr = sample_rate.max(8_000.0);
    let mech = substance.derive_mechanical_props();
    let len_m = characteristic_length_m.clamp(0.05, 6.0);
    // Fundamental flexural/longitudinal eigenfrequency scaled by wave speed & geometry thickness:
    let f0 = ((mech.longitudinal_wave_speed_mps * 0.085) / len_m).clamp(55.0, 5_200.0);
    let loss = substance.internal_loss_tangent.clamp(0.0002, 1.2);
    // Duration scales inversely with `f0 * tan(delta)` (`~0.9 s` crystal/steel bell ring vs `0.08 s` oak/snow thud):
    let duration_sec = (1.6 / (f0 * loss * std::f32::consts::PI).max(1.8)).clamp(0.08, 1.15);
    let samples = ((duration_sec * sr).round() as usize).max(64);

    // 6 physical Kirchhoff plate / Euler-Bernoulli beam overtone ratios & modal participation weights:
    let mode_ratios = [1.0_f32, 2.756, 5.404, 8.933, 13.344, 18.637];
    let mode_amps = [0.42_f32, 0.25, 0.15, 0.09, 0.055, 0.035];
    let gain = (impact_energy_joules.max(0.02).sqrt() * 0.28).clamp(0.05, 0.95);
    let tau = std::f32::consts::TAU;
    let nyquist = sr * 0.46;

    let mut pcm = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = (i as f32) / sr;
        // Sub-millisecond Hertzian contact transient click proportional to stiffness:
        let click = (-t * (1_800.0 + mech.longitudinal_wave_speed_mps * 0.8)).exp() * 0.30;
        let mut modal_sum = 0.0_f32;
        for m in 0..6 {
            let fm = f0 * mode_ratios[m];
            if fm >= nyquist {
                continue;
            }
            // Higher frequencies damp faster in viscoelastic solids: `decay_m = pi * fm * tan(delta) + rad_loss`
            let decay_rate = (std::f32::consts::PI * fm * loss + 3.2 + m as f32 * 2.5).min(450.0);
            modal_sum += (tau * fm * t).sin() * mode_amps[m] * (-decay_rate * t).exp();
        }
        pcm.push(((click + modal_sum) * gain).clamp(-0.98, 0.98));
    }
    pcm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_listener_room_probe_scales_slapback_and_sabine_rt60() {
        let narrow_stone_tunnel = ListenerRoomProbe {
            wall_distances_m: [1.6, 1.6, 2.0, 1.6, 12.0, 12.0],
            wall_materials: [AcousticMaterial::Stone; 6],
        };
        let open_snow_field = ListenerRoomProbe {
            wall_distances_m: [
                f32::INFINITY,
                f32::INFINITY,
                f32::INFINITY,
                1.6,
                f32::INFINITY,
                f32::INFINITY,
            ],
            wall_materials: [AcousticMaterial::Snow; 6],
        };

        let tun = evaluate_listener_room_acoustics(&narrow_stone_tunnel);
        let out = evaluate_listener_room_acoustics(&open_snow_field);

        assert!(tun.slapback_mix > out.slapback_mix * 2.5);
        assert!(tun.reverb_wet > out.reverb_wet * 2.0);
        assert!(tun.estimated_rt60_sec > 0.6);
        assert!((tun.tap_left_sec - (3.2 / SPEED_OF_SOUND_MPS)).abs() < 1e-3);
    }

    #[test]
    fn speed_of_sound_spawn_delay_holds_silence_until_wavefront_arrival() {
        let mut graph = SpatialAudioGraph::new(48_000.0);
        let impulse = vec![0.9_f32; 64];
        let clips = [impulse.as_slice()];

        // 10 ms arrival delay at 48 kHz = 480 silent frames before transient arrives!
        graph.spawn_voice(SpatialVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: 0.0,
            spatialized: false,
            looping: false,
            reverb_send: 0.0,
            spawn_delay_ms: 10.0,
            ..SpatialVoiceDesc::default()
        });

        let mut early = vec![0.0_f32; 400 * 2];
        graph.render_stereo_block(&clips, &mut early);
        let early_peak = early.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(early_peak < 1e-6, "early_peak={early_peak}");

        let mut arrived = vec![0.0_f32; 200 * 2];
        graph.render_stereo_block(&clips, &mut arrived);
        let arrived_peak = arrived.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(arrived_peak > 0.05, "arrived_peak={arrived_peak}");
    }

    #[test]
    fn substance_modal_impact_and_wave_probe_room_acoustics_couple_physically() {
        let steel_pcm = synthesize_substance_impact_pcm(
            &monorok_core::PhysicalSubstance::STRUCTURAL_STEEL,
            0.45,
            12.0,
            48_000.0,
        );
        let snow_pcm = synthesize_substance_impact_pcm(
            &monorok_core::PhysicalSubstance::FRESH_SNOW,
            0.45,
            12.0,
            48_000.0,
        );
        // Low-loss steel (`tan_delta = 0.0012`) rings far longer than high-loss snow (`tan_delta = 0.62`)!
        assert!(steel_pcm.len() > snow_pcm.len() * 3);

        let vault_q = monorok_rhi::GpuWaveProbeQuery::unified(
            Vec3::ZERO,
            Vec3::NEG_Z,
            8.0,
            Vec3::Y,
            80_000.0,
            12_000.0,
            0.06,
            0.5,
            30.0,
        );
        // Enclosed 4 m radius spherical stone chamber CPU fallback wave probe:
        let vault_wave = monorok_rhi::evaluate_wave_probe_cpu(&vault_q, |o, d, max_d| {
            let b = o.dot(d);
            let c = o.length_sq() - 16.0;
            let disc = b * b - c;
            if disc <= 0.0 {
                return None;
            }
            let t = -b + disc.sqrt();
            (t > 0.01 && t <= max_d).then(|| (t, -(o + d * t).normalize_or_zero()))
        });
        let room = DynamicRoomAcoustics::from_wave_probe_result(&vault_wave);
        assert!(room.estimated_rt60_sec > 0.45);
        assert!(room.reverb_wet > 0.20);
        assert!((vault_wave.radar_nearest_distance_m() - 4.0).abs() < 0.15);
    }

    #[test]
    fn muted_bus_does_not_leak_wet_reverb_into_master() {
        let mut graph = SpatialAudioGraph::new(48_000.0);
        graph.reverb.set_room_params(0.95, 0.90);
        graph.slapback.mix = 0.75;
        graph.set_bus_gain_db(AudioBus::Sfx, -100.0);

        let loud_tone: Vec<f32> = (0..2048)
            .map(|i| (std::f32::consts::TAU * 440.0 * (i as f32) / 48_000.0).sin())
            .collect();
        let clips = [loud_tone.as_slice()];

        let slot = graph.spawn_voice(SpatialVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: 0.0,
            reverb_send: 1.0,
            spatialized: false,
            looping: true,
            ..SpatialVoiceDesc::default()
        });
        assert!(slot.is_some());

        let mut out = vec![0.0_f32; 2048 * 2];
        graph.render_stereo_block(&clips, &mut out);
        let peak = out.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(
            peak < 1.0e-5,
            "muted SFX bus leaked reverb/dry signal into master: peak={peak}"
        );
    }

    #[test]
    fn equal_priority_voice_stealing_and_declick_fadeout_work() {
        let mut graph = SpatialAudioGraph::new(48_000.0);
        let tone = vec![0.6_f32; 2048];
        let clips = [tone.as_slice()];

        // Fill all 32 slots with equal-priority (10) SFX; slot 7 is quietest (-24 dB).
        for i in 0..MAX_HARDWARE_VOICES {
            let slot = graph.spawn_voice(SpatialVoiceDesc {
                clip_id: 0,
                bus: AudioBus::Sfx,
                gain_db: if i == 7 { -24.0 } else { -3.0 },
                spatialized: false,
                looping: true,
                reverb_send: 0.0,
                priority: 10,
                ..SpatialVoiceDesc::default()
            });
            assert_eq!(slot, Some(i));
        }
        assert_eq!(graph.active_voice_count(), MAX_HARDWARE_VOICES);

        // Render a block so voices are actively outputting audio before stealing.
        let mut warmup = vec![0.0_f32; 512 * 2];
        graph.render_stereo_block(&clips, &mut warmup);

        // Equal-priority (10) voice must steal the quietest equal-priority voice (slot 7)!
        let stolen = graph.spawn_voice(SpatialVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: -3.0,
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            priority: 10,
            ..SpatialVoiceDesc::default()
        });
        assert_eq!(stolen, Some(7));
        assert_eq!(graph.stolen_voice_count(), 1);

        // Now all 32 voices have equal priority (10) and equal audibility (-3 dB): next equal-priority
        // spawn steals the oldest (slot 0), while strictly lower priority (5) is rejected.
        let oldest_stolen = graph.spawn_voice(SpatialVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: -3.0,
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            priority: 10,
            ..SpatialVoiceDesc::default()
        });
        assert_eq!(oldest_stolen, Some(0));
        assert_eq!(graph.stolen_voice_count(), 2);

        let rejected = graph.spawn_voice(SpatialVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: 0.0,
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            priority: 5,
            ..SpatialVoiceDesc::default()
        });
        assert_eq!(rejected, None);

        // Verify `stop_voice` applies a smooth ~3 ms fade-out de-click envelope before silencing.
        let mut fade_graph = SpatialAudioGraph::new(48_000.0);
        fade_graph.reverb.set_room_params(0.0, 0.0);
        fade_graph.slapback.mix = 0.0;
        let dc = vec![0.5_f32; 2048];
        let dc_clips = [dc.as_slice()];
        let s = fade_graph
            .spawn_voice(SpatialVoiceDesc {
                clip_id: 0,
                bus: AudioBus::Sfx,
                gain_db: 0.0,
                spatialized: false,
                looping: true,
                reverb_send: 0.0,
                ..SpatialVoiceDesc::default()
            })
            .unwrap();
        let mut steady = vec![0.0_f32; 1024 * 2];
        fade_graph.render_stereo_block(&dc_clips, &mut steady);
        let pre_stop = steady[steady.len() - 2];
        assert!(pre_stop > 0.25);

        fade_graph.stop_voice(s);
        assert!(!fade_graph.is_voice_active(s));
        let mut tail = vec![0.0_f32; 512 * 2];
        fade_graph.render_stereo_block(&dc_clips, &mut tail);
        // After 64 frames lookahead + 144 frames fade-out (~208 frames), output decays smoothly to 0.
        let mid_fade = tail[110 * 2].abs();
        let post_fade = tail[300 * 2].abs();
        assert!(
            mid_fade > 0.02 && mid_fade < pre_stop,
            "mid_fade={mid_fade}"
        );
        assert!(post_fade < 1.0e-5, "post_fade={post_fade}");
    }

    #[test]
    fn lookahead_limiter_uses_delay_ring_and_bounds_hot_transients() {
        let mut lim = LookaheadTruePeakLimiter::new(48_000.0, -0.3, 60.0);
        let ceiling = db_to_linear(-0.3);
        let mut block = vec![0.0_f32; 256 * 2];
        // Place a loud 4.0 impulse at frame 10; with 64-frame lookahead it emerges at frame 74.
        block[10 * 2] = 4.0;
        block[10 * 2 + 1] = -4.0;
        lim.limit_block_in_place(&mut block);

        // Before frame 64, the impulse is still inside the lookahead ring.
        assert!(block[10 * 2].abs() < 1.0e-6);
        // At frame 74 (`10 + 64`), the delayed impulse exits cleanly limited at <= ceiling.
        assert!(block[74 * 2] > 0.5 && block[74 * 2] <= ceiling + 1.0e-4);
        let max_peak = block.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(max_peak <= ceiling + 1.0e-4, "max_peak={max_peak}");
    }
}
