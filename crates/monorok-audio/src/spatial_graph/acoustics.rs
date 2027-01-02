//! Resampling, Doppler kinematics, multi-ray acoustic obstruction, Sabine room acoustics,
//! and 3D reverb zone evaluation (`AUD-003`, `AUD-010`).

use monorok_core::Vec3;

use crate::{flush_denormal_or_nan, AcousticMaterial};

/// Speed of sound in dry air at 20 Â°C (`m/s`).
pub const SPEED_OF_SOUND_MPS: f32 = 343.0;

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
