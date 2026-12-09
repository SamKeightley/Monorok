//! Single-`TLAS` Unified Wave-Physics Field Contracts & Deterministic CPU Fallback (`SPEC.md REN-H10`, `AUD-011`).
//!
//! Because visible light, multi-bounce room acoustics, and active radar/lidar are all 3D wave
//! transport phenomena governed by the **exact same scene geometry (`TLAS`)**, Monorok evaluates
//! gameplay photometric luminance probes, multi-bounce acoustic impulse responses (`RT60`, direct
//! line-of-sight, early reflection vectors), and radar range-returns in a **single GPU `RayQuery` pass**
//! (`shaders/wave_field_probes.slang`, `64` bytes/probe = `< 4 KiB` async readback for `64` probes),
//! with a bit-exact deterministic Fibonacci-sphere CPU raycast fallback when running headless!

use monorok_math::Vec3;

pub const WAVE_PROBE_MODE_PHOTOMETRIC: u32 = 1 << 0;
pub const WAVE_PROBE_MODE_ACOUSTIC_IR: u32 = 1 << 1;
pub const WAVE_PROBE_MODE_RADAR_CONE: u32 = 1 << 2;
pub const WAVE_PROBE_MODE_ALL: u32 =
    WAVE_PROBE_MODE_PHOTOMETRIC | WAVE_PROBE_MODE_ACOUSTIC_IR | WAVE_PROBE_MODE_RADAR_CONE;

/// 64-byte `#[repr(C, align(16))]` GPU/CPU unified wave-physics probe query (`REN-H10`, `AUD-011`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuWaveProbeQuery {
    /// `xyz = probe_origin_world`, `w = f32::from_bits(mode_flags)`.
    pub origin_and_mode: [f32; 4],
    /// `xyz = forward_or_source_dir` (toward sound emitter or radar bore-sight), `w = source_dist_or_cos_half_angle`.
    pub dir_and_aperture: [f32; 4],
    /// `xyz = unit_to_sun`, `w = direct_sun_illuminance_lux`.
    pub sun_dir_and_lux: [f32; 4],
    /// `x = zenith_sky_lux`, `y = mean_wall_acoustic_absorption`, `z = mean_wall_albedo`, `w = max_trace_range_m`.
    pub sky_and_absorption: [f32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuWaveProbeQuery>() == 64);

impl GpuWaveProbeQuery {
    /// Constructs a full-spectrum probe evaluating photometric lux, multi-bounce acoustics, and radar range.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn unified(
        origin: Vec3,
        forward_or_to_emitter: Vec3,
        emitter_dist_m: f32,
        to_sun: Vec3,
        sun_lux: f32,
        sky_lux: f32,
        wall_absorption: f32,
        wall_albedo: f32,
        max_range_m: f32,
    ) -> Self {
        let dir = forward_or_to_emitter.normalize_or_zero();
        let sun = to_sun.normalize_or_zero();
        Self {
            origin_and_mode: [
                origin.x,
                origin.y,
                origin.z,
                f32::from_bits(WAVE_PROBE_MODE_ALL),
            ],
            dir_and_aperture: [dir.x, dir.y, dir.z, emitter_dist_m.max(0.05)],
            sun_dir_and_lux: [sun.x, sun.y, sun.z, sun_lux.max(0.0)],
            sky_and_absorption: [
                sky_lux.max(0.0),
                wall_absorption.clamp(0.02, 0.98),
                wall_albedo.clamp(0.02, 0.95),
                max_range_m.max(1.0),
            ],
        }
    }
}

/// 64-byte `#[repr(C, align(16))]` GPU/CPU unified wave-physics probe result (`REN-H10`, `AUD-011`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuWaveProbeResult {
    /// `x = total_illuminance_lux`, `y = direct_sun_visibility [0..1]`,
    /// `z = sky_openness [0..1]`, `w = gameplay_stealth_exposure [0..1]`.
    pub photometric: [f32; 4],
    /// `xyz = dominant_incident_light_dir`, `w = indirect_gi_bounce_lux`.
    pub dominant_light_dir: [f32; 4],
    /// `x = direct_emitter_visibility [0..1]`, `y = rt60_reverberation_sec`,
    /// `z = early_reflection_energy_ratio [0..1]`, `w = mean_free_path_m`.
    pub acoustics: [f32; 4],
    /// `xyz = dominant_early_reflection_dir`, `w = radar_nearest_return_m` (`max_range_m` if clear).
    pub reflection_and_radar: [f32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuWaveProbeResult>() == 64);

impl GpuWaveProbeResult {
    /// Reconstructs a [`GpuWaveProbeResult`] from `16` little-endian `u32` GPU readback words.
    #[must_use]
    pub fn from_u32_words(w: &[u32; 16]) -> Self {
        let f = |i: usize| f32::from_bits(w[i]);
        Self {
            photometric: [f(0), f(1), f(2), f(3)],
            dominant_light_dir: [f(4), f(5), f(6), f(7)],
            acoustics: [f(8), f(9), f(10), f(11)],
            reflection_and_radar: [f(12), f(13), f(14), f(15)],
        }
    }

    #[must_use]
    pub const fn total_lux(&self) -> f32 {
        self.photometric[0]
    }

    #[must_use]
    pub const fn stealth_exposure_01(&self) -> f32 {
        self.photometric[3]
    }

    #[must_use]
    pub const fn estimated_rt60_sec(&self) -> f32 {
        self.acoustics[1]
    }

    #[must_use]
    pub const fn radar_nearest_distance_m(&self) -> f32 {
        self.reflection_and_radar[3]
    }
}

/// Deterministic CPU multi-bounce wave-physics evaluator matching `shaders/wave_field_probes.slang`
/// for headless simulation, automated tests, and non-RT hardware fallback (`DET-001`).
///
/// `trace_ray(origin, unit_dir, max_dist)` returns `Some((hit_dist, hit_normal))` on geometry hit.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn evaluate_wave_probe_cpu<F>(query: &GpuWaveProbeQuery, mut trace_ray: F) -> GpuWaveProbeResult
where
    F: FnMut(Vec3, Vec3, f32) -> Option<(f32, Vec3)>,
{
    const RAY_COUNT: usize = 32;
    const GOLDEN_ANGLE: f32 = 2.399_963_1;
    let origin = Vec3::new(
        query.origin_and_mode[0],
        query.origin_and_mode[1],
        query.origin_and_mode[2],
    );
    let fwd = Vec3::new(
        query.dir_and_aperture[0],
        query.dir_and_aperture[1],
        query.dir_and_aperture[2],
    )
    .normalize_or_zero();
    let emitter_dist = query.dir_and_aperture[3].max(0.05);
    let to_sun = Vec3::new(
        query.sun_dir_and_lux[0],
        query.sun_dir_and_lux[1],
        query.sun_dir_and_lux[2],
    )
    .normalize_or_zero();
    let sun_lux = query.sun_dir_and_lux[3].max(0.0);
    let sky_lux = query.sky_and_absorption[0].max(0.0);
    let wall_abs = query.sky_and_absorption[1].clamp(0.02, 0.98);
    let wall_refl = 1.0 - wall_abs;
    let wall_albedo = query.sky_and_absorption[2].clamp(0.02, 0.95);
    let max_range = query.sky_and_absorption[3].max(1.0);

    // 1. Direct sun shadow query:
    let sun_vis = if to_sun.y > 0.0 && sun_lux > 0.0 {
        if trace_ray(origin + to_sun * 0.03, to_sun, max_range).is_none() {
            1.0
        } else {
            0.0
        }
    } else {
        0.0
    };
    let direct_lux = sun_lux * sun_vis * to_sun.y.max(0.15);

    // 2. Direct acoustic emitter / target LoS + active radar bore-sight rays:
    let safe_fwd = if fwd == Vec3::ZERO { Vec3::NEG_Z } else { fwd };
    let direct_emitter_vis = if trace_ray(
        origin + safe_fwd * 0.03,
        safe_fwd,
        (emitter_dist - 0.05).max(0.05),
    )
    .is_none()
    {
        1.0
    } else {
        0.0
    };
    let mut radar_nearest =
        trace_ray(origin + safe_fwd * 0.03, safe_fwd, max_range).map_or(max_range, |(d, _)| d);

    // 3. 32-ray Fibonacci sphere wave packet integration (3 bounces for acoustics + 1-bounce GI lux):
    let mut sky_escape_upper = 0.0_f32;
    let mut upper_count = 0.0_f32;
    let mut indirect_lux = 0.0_f32;
    let mut dom_light = to_sun * direct_lux;

    let mut path_len_sum = 0.0_f32;
    let mut enclosed_hits = 0u32;
    let mut total_segments = 0u32;
    let mut early_refl_energy = 0.0_f32;
    let mut refl_dir_acc = Vec3::ZERO;

    for i in 0..RAY_COUNT {
        let z = 1.0 - 2.0 * ((i as f32 + 0.5) / RAY_COUNT as f32);
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = (i as f32) * GOLDEN_ANGLE;
        let (sp, cp) = phi.sin_cos();
        let dir0 = Vec3::new(r * cp, z, r * sp);

        if dir0.dot(safe_fwd) > 0.86 {
            if let Some((hd, _)) = trace_ray(origin + dir0 * 0.03, dir0, max_range) {
                radar_nearest = radar_nearest.min(hd);
            }
        }

        if dir0.y > 0.05 {
            upper_count += 1.0;
        }

        // Trace up to 3 wave bounces through the unified geometry!
        let mut ray_o = origin + dir0 * 0.03;
        let mut ray_d = dir0;
        let mut wave_energy = 1.0_f32;

        for bounce in 0..3u32 {
            total_segments += 1;
            if let Some((hit_t, hit_n)) = trace_ray(ray_o, ray_d, max_range) {
                enclosed_hits += 1;
                path_len_sum += hit_t;
                wave_energy *= wall_refl;

                if bounce == 0 {
                    early_refl_energy += wave_energy / (1.0 + hit_t * 0.12);
                    refl_dir_acc += dir0 * (wave_energy / (1.0 + hit_t * 0.25));

                    // 1-bounce sunlit diffuse radiosity patch!
                    let hit_pos = ray_o + ray_d * hit_t;
                    let n_safe = if hit_n == Vec3::ZERO { -ray_d } else { hit_n };
                    let ndotl = n_safe.dot(to_sun).max(0.0);
                    if ndotl > 0.0
                        && sun_lux > 0.0
                        && trace_ray(hit_pos + n_safe * 0.04, to_sun, max_range).is_none()
                    {
                        let bounce_contrib =
                            sun_lux * ndotl * wall_albedo * (1.0 / std::f32::consts::PI)
                                / (1.0 + hit_t * hit_t * 0.08);
                        indirect_lux += bounce_contrib / (RAY_COUNT as f32 * 0.5);
                        dom_light += dir0 * bounce_contrib;
                    }
                }

                // Specular acoustic reflection for subsequent wave bounce:
                let n_refl = if hit_n == Vec3::ZERO { -ray_d } else { hit_n };
                let hit_pos = ray_o + ray_d * hit_t;
                ray_d = (ray_d - n_refl * (2.0 * ray_d.dot(n_refl))).normalize_or_zero();
                ray_o = hit_pos + n_refl * 0.04;
                if ray_d == Vec3::ZERO {
                    break;
                }
            } else {
                if bounce == 0 && dir0.y > 0.05 {
                    sky_escape_upper += 1.0;
                    let sky_contrib = sky_lux * (0.35 + 0.65 * dir0.y) / upper_count.max(1.0);
                    dom_light += dir0 * sky_contrib;
                }
                break;
            }
        }
    }

    let sky_openness = if upper_count > 0.0 {
        (sky_escape_upper / upper_count).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sky_hemisphere_lux = sky_lux * sky_openness;
    let total_lux = direct_lux + sky_hemisphere_lux + indirect_lux;
    // Logarithmic human/AI stealth exposure (`0.0` pitch-black `< 1 lux`, `1.0` bright `>= 10,000 lux`):
    let stealth_exposure = ((total_lux + 1.0).log10() / 4.0).clamp(0.0, 1.0);
    let dom_dir = dom_light.normalize_or_zero();

    let enclosure = (enclosed_hits as f32 / total_segments.max(1) as f32).clamp(0.0, 1.0);
    let mean_free_path = if enclosed_hits > 0 {
        (path_len_sum / enclosed_hits as f32).clamp(0.25, max_range)
    } else {
        max_range
    };
    // Eyring-Norris physical room reverberation from RT mean free path `l_mfp = 4V / S`:
    // `RT60 = 0.161 * (l_mfp / 4) * (-4 / ln(1 - alpha_eff)) = 0.161 * l_mfp / (-ln(refl_eff))`
    let eff_refl = (wall_refl * enclosure).clamp(0.02, 0.96);
    let rt60_sec = if enclosure > 0.08 {
        ((0.161 * mean_free_path) / (-eff_refl.ln()).max(0.04) * enclosure).clamp(0.08, 6.5)
    } else {
        0.08
    };
    let early_ratio = (early_refl_energy / RAY_COUNT as f32).clamp(0.0, 1.0);
    let dom_refl = refl_dir_acc.normalize_or_zero();

    GpuWaveProbeResult {
        photometric: [total_lux, sun_vis, sky_openness, stealth_exposure],
        dominant_light_dir: [dom_dir.x, dom_dir.y, dom_dir.z, indirect_lux],
        acoustics: [direct_emitter_vis, rt60_sec, early_ratio, mean_free_path],
        reflection_and_radar: [dom_refl.x, dom_refl.y, dom_refl.z, radar_nearest],
    }
}
