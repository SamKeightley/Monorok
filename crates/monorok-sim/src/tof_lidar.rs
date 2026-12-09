//! Time-Gated Photon Transport & Non-Line-of-Sight (`NLOS`) Around-the-Corner Lidar
//! (`TimeOfFlightRayQuery`, `SPEC.md REN-H14`).
//!
//! Shatters the `$c = \infty$` steady-state light assumption of conventional ray tracers:
//! 1. **Femto-Photography / Chrono-Lidar Gate (`evaluate_tof_gated_radiance`):** Gates multi-bounce
//!    optical path length `L_total = d_primary + d_bounce + d_light` against a sliding pulse shell
//!    `[c_eff * t_gate]` with longitudinal **Special-Relativistic Doppler Spectral Shift**
//!    `D = sqrt((1 + beta * cos(theta)) / (1 - beta * cos(theta)))`!
//! 2. **Seeing Around `90°` Blind Corners (`ConfocalNlosScanner`):** Bounces transient photon
//!    pulses off a visible diffuse **Relay Wall** into an occluded corridor, records 3-bounce
//!    time-of-flight histograms `tau = (||cam - w|| + 2 * ||w - target||) / c`, and performs
//!    parallel **Confocal Ellipsoidal Backprojection** (*O'Toole et al.*) across [`JobPool`]—
//!    reconstructing hidden targets behind solid concrete corners with **zero direct LOS**!

use monorok_math::Vec3;

use monorok_core::JobPool;

pub const VACUUM_LIGHT_SPEED_MPS: f32 = 299_792_458.0;

/// Configuration for femto-photography pulse gating & relativistic spectral shift (`REN-H14`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TofPulseGateConfig {
    /// Effective speed of light `c_eff` (`299,792,458 m/s` physical Lidar, or e.g. `20 m/s` slow-light visor).
    pub effective_c_mps: f32,
    /// Elapsed time `t - t_pulse_emit` (`s`) of the active time-gate shell.
    pub gate_delay_s: f32,
    /// Gaussian spatial shell standard deviation `sigma_L = c_eff * sigma_t` (`m`).
    pub gate_shell_width_m: f32,
    /// Observer 3D velocity (`m/s`) inducing relativistic longitudinal Doppler wavelength shift.
    pub observer_velocity_mps: Vec3,
}

impl Default for TofPulseGateConfig {
    fn default() -> Self {
        Self {
            effective_c_mps: VACUUM_LIGHT_SPEED_MPS,
            gate_delay_s: 30.0e-9, // `30 ns` -> `~9.0 m` optical path shell
            gate_shell_width_m: 0.35,
            observer_velocity_mps: Vec3::ZERO,
        }
    }
}

/// Evaluates time-gated transient pulse weight and special-relativistic Doppler RGB shift for a ray
/// of total accumulated path length `total_optical_path_m` arriving along `incoming_ray_dir`
/// (pointing from surface toward camera).
#[must_use]
pub fn evaluate_tof_gated_radiance(
    steady_radiance_rgb: [f32; 3],
    total_optical_path_m: f32,
    incoming_ray_dir: Vec3,
    cfg: &TofPulseGateConfig,
) -> [f32; 3] {
    let c = cfg.effective_c_mps.max(0.1);
    let target_path_m = c * cfg.gate_delay_s.max(0.0);
    let sigma = cfg.gate_shell_width_m.max(1.0e-3);
    let diff = (total_optical_path_m - target_path_m) / sigma;
    let gate_weight = (-0.5 * diff * diff).exp();
    if gate_weight < 1.0e-5 {
        return [0.0; 3];
    }

    // Relativistic Doppler factor `D = sqrt((1 + beta_par) / (1 - beta_par))` where approaching
    // photons (`obs_vel` opposing `incoming_ray_dir`, i.e. moving toward source `-incoming_ray_dir`) blueshift!
    let toward_source = (-incoming_ray_dir).normalize_or_zero();
    let beta_par = (cfg.observer_velocity_mps.dot(toward_source) / c).clamp(-0.92, 0.92);
    let doppler = ((1.0 + beta_par) / (1.0 - beta_par)).sqrt();

    // Relativistic beaming (`D^3` specific intensity invariance `I_nu / nu^3 = const`) + spectral shift:
    let shift = (doppler - 1.0).clamp(-0.65, 0.85);
    let r = steady_radiance_rgb[0] * (1.0 - 0.55 * shift).max(0.05);
    let g = steady_radiance_rgb[1] * (1.0 + 0.10 * shift.abs());
    let b = steady_radiance_rgb[2] * (1.0 + 0.75 * shift).max(0.05);
    let beam = doppler.clamp(0.4, 2.4) * gate_weight;
    [r * beam, g * beam, b * beam]
}

/// Hidden reflector sample used when synthesizing or testing `NLOS` transient histograms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NlosReflectorTarget {
    pub position: Vec3,
    pub radar_albedo: f32,
}

/// Time-resolved transient photon-arrival histogram recorded at a single visible relay-wall patch.
#[derive(Clone, Debug, PartialEq)]
pub struct NlosRelayPatchHistogram {
    pub relay_wall_point: Vec3,
    pub relay_normal: Vec3,
    pub bin_dt_s: f32,
    pub bins: Vec<f32>,
}

/// Reconstructed 3D peak detected around a blind corner by [`ConfocalNlosScanner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NlosReconstructedPeak {
    pub voxel_center: Vec3,
    pub confidence: f32,
}

/// Confocal Non-Line-of-Sight (`NLOS`) relay-wall transient scanner & ellipsoidal backprojector (`REN-H14`).
#[derive(Clone, Copy, Debug)]
pub struct ConfocalNlosScanner {
    pub bin_count: usize,
    /// Optical path bin resolution `c * bin_dt_s` (`m`, default `0.15 m` = `0.5 ns`).
    pub optical_bin_width_m: f32,
}

impl Default for ConfocalNlosScanner {
    fn default() -> Self {
        Self {
            bin_count: 256,
            optical_bin_width_m: 0.15,
        }
    }
}

impl ConfocalNlosScanner {
    /// Captures confocal 3-bounce transient histograms across `relay_points` (visible to `sensor_pos`)
    /// reflecting off `hidden_targets` wherever `is_occluded(relay_pt, target_pos)` is `false`!
    #[must_use]
    pub fn capture_transient_histograms<OccFn>(
        &self,
        sensor_pos: Vec3,
        relay_points: &[(Vec3, Vec3)],
        hidden_targets: &[NlosReflectorTarget],
        is_occluded: OccFn,
    ) -> Vec<NlosRelayPatchHistogram>
    where
        OccFn: Fn(Vec3, Vec3) -> bool,
    {
        let bin_w = self.optical_bin_width_m.max(0.02);
        let bin_dt_s = bin_w / VACUUM_LIGHT_SPEED_MPS;
        let n_bins = self.bin_count.max(16);

        let mut out = Vec::with_capacity(relay_points.len());
        for &(w_pos, w_norm) in relay_points {
            let mut bins = vec![0.0f32; n_bins];
            // Sensor must have unobstructed LOS to the relay wall patch itself!
            if !is_occluded(sensor_pos, w_pos) {
                let d_leg1 = sensor_pos.distance(w_pos);
                for tgt in hidden_targets {
                    let to_tgt = tgt.position - w_pos;
                    let d_hidden = to_tgt.length();
                    if d_hidden <= 0.10 {
                        continue;
                    }
                    let dir = to_tgt * (1.0 / d_hidden);
                    let cos_wall = dir.dot(w_norm);
                    if cos_wall <= 0.02 || is_occluded(w_pos, tgt.position) {
                        continue;
                    }
                    // Total confocal 3-segment round-trip optical path: `cam -> w -> tgt -> w -> cam`:
                    let total_path_m = 2.0 * d_leg1 + 2.0 * d_hidden;
                    // Radiometric `1 / r^4` Lidar return compensated partially during backprojection:
                    let signal = (tgt.radar_albedo * cos_wall) / (1.0 + d_hidden.powi(2));
                    let f_bin = total_path_m / bin_w;
                    let b0 = f_bin.floor() as isize;
                    for off in -1..=1isize {
                        let bi = b0 + off;
                        if bi >= 0 && (bi as usize) < n_bins {
                            let dist_bin = f_bin - (bi as f32);
                            bins[bi as usize] += signal * (-1.5 * dist_bin * dist_bin).exp();
                        }
                    }
                }
            }
            out.push(NlosRelayPatchHistogram {
                relay_wall_point: w_pos,
                relay_normal: w_norm,
                bin_dt_s,
                bins,
            });
        }
        out
    }

    /// Reconstructs hidden 3D geometry inside `[volume_min, volume_max]` (`grid_dims = [nx, ny, nz]`)
    /// from `histograms` using parallel `r^2`-compensated confocal ellipsoidal backprojection across `pool`!
    #[must_use]
    pub fn backproject_hidden_volume(
        &self,
        sensor_pos: Vec3,
        histograms: &[NlosRelayPatchHistogram],
        volume_min: Vec3,
        volume_max: Vec3,
        grid_dims: [usize; 3],
        pool: &JobPool,
    ) -> (Vec<f32>, Option<NlosReconstructedPeak>) {
        let nx = grid_dims[0].max(1);
        let ny = grid_dims[1].max(1);
        let nz = grid_dims[2].max(1);
        let total = nx * ny * nz;
        let span = volume_max - volume_min;
        let bin_w = self.optical_bin_width_m.max(0.02);

        let voxel_indices: Vec<usize> = (0..total).collect();
        let intensities = pool.parallel_map_deterministic(&voxel_indices, 16, |_i, &lin| {
            let ix = lin % nx;
            let iy = (lin / nx) % ny;
            let iz = lin / (nx * ny);
            let p = Vec3::new(
                volume_min.x + ((ix as f32 + 0.5) / nx as f32) * span.x,
                volume_min.y + ((iy as f32 + 0.5) / ny as f32) * span.y,
                volume_min.z + ((iz as f32 + 0.5) / nz as f32) * span.z,
            );

            let mut sum = 0.0f32;
            for h in histograms {
                let to_v = p - h.relay_wall_point;
                let d_hidden = to_v.length();
                if d_hidden <= 0.05 || to_v.dot(h.relay_normal) <= 0.0 {
                    continue;
                }
                let d_leg1 = sensor_pos.distance(h.relay_wall_point);
                let total_path_m = 2.0 * d_leg1 + 2.0 * d_hidden;
                let bin_f = total_path_m / bin_w;
                let b_idx = bin_f.round() as usize;
                if let Some(&val) = h.bins.get(b_idx) {
                    // `r^2` distance compensation sharpens confocal intersection peaks!
                    sum += val * (1.0 + d_hidden * d_hidden);
                }
            }
            sum
        });

        let mut max_val = 0.0f32;
        let mut best_lin = 0usize;
        for (idx, &v) in intensities.iter().enumerate() {
            if v > max_val {
                max_val = v;
                best_lin = idx;
            }
        }
        let peak = (max_val > 1.0e-4).then(|| {
            let ix = best_lin % nx;
            let iy = (best_lin / nx) % ny;
            let iz = best_lin / (nx * ny);
            let center = Vec3::new(
                volume_min.x + ((ix as f32 + 0.5) / nx as f32) * span.x,
                volume_min.y + ((iy as f32 + 0.5) / ny as f32) * span.y,
                volume_min.z + ((iz as f32 + 0.5) / nz as f32) * span.z,
            );
            NlosReconstructedPeak {
                voxel_center: center,
                confidence: (max_val / (histograms.len().max(1) as f32)).clamp(0.0, 1.0),
            }
        });
        (intensities, peak)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tof_nlos_scanner_localizes_enemy_hidden_around_90_degree_blind_corner_with_zero_los() {
        // L-shaped corridor:
        // - Solid occluding corner wall blocks `x > 0, z > -4.0` from sensor at `(-3.0, 1.0, 2.0)`!
        // - Visible Relay Wall along `z = -6.0` (`x in [-3.5 .. +3.5]`, normal `+Z`) can see BOTH
        //   the sensor AND the hidden enemy standing at `(+3.2, 1.0, -1.8)` around the corner!
        let sensor_pos = Vec3::new(-3.0, 1.0, 2.0);
        let hidden_enemy = NlosReflectorTarget {
            position: Vec3::new(3.2, 1.0, -1.8),
            radar_albedo: 1.0,
        };

        //Occluding wall box `[min=(0.0, -1.0, -3.5), max=(0.6, 4.0, 6.0)]` blocks direct sensor->enemy ray!
        let wall_min = Vec3::new(0.0, -1.0, -3.5);
        let wall_max = Vec3::new(0.6, 4.0, 6.0);
        let is_blocked = |a: Vec3, b: Vec3| -> bool {
            let d = b - a;
            let mut tmin = 0.0f32;
            let mut tmax = 1.0f32;
            for ax in 0..3 {
                let (o, v, lo, hi) = match ax {
                    0 => (a.x, d.x, wall_min.x, wall_max.x),
                    1 => (a.y, d.y, wall_min.y, wall_max.y),
                    _ => (a.z, d.z, wall_min.z, wall_max.z),
                };
                if v.abs() < 1.0e-7 {
                    if o < lo || o > hi {
                        return false;
                    }
                } else {
                    let inv = 1.0 / v;
                    let mut t1 = (lo - o) * inv;
                    let mut t2 = (hi - o) * inv;
                    if t1 > t2 {
                        std::mem::swap(&mut t1, &mut t2);
                    }
                    tmin = tmin.max(t1);
                    tmax = tmax.min(t2);
                    if tmin > tmax {
                        return false;
                    }
                }
            }
            true
        };

        // Confirm direct LOS from sensor to hidden enemy is 100% blocked by the corner wall!
        assert!(is_blocked(sensor_pos, hidden_enemy.position));

        // Sample a `5x3` grid of visible relay-wall patches on `z = -6.0`:
        let mut relay_patches = Vec::new();
        for ix in 0..7 {
            for iy in 0..3 {
                let rx = -2.8 + (ix as f32) * 0.9;
                let ry = 0.5 + (iy as f32) * 0.8;
                relay_patches.push((Vec3::new(rx, ry, -6.0), Vec3::Z));
            }
        }

        let scanner = ConfocalNlosScanner {
            bin_count: 256,
            optical_bin_width_m: 0.12,
        };
        let pool = JobPool::default();
        let hists = scanner.capture_transient_histograms(
            sensor_pos,
            &relay_patches,
            &[hidden_enemy],
            is_blocked,
        );
        let (_vol, peak) = scanner.backproject_hidden_volume(
            sensor_pos,
            &hists,
            Vec3::new(1.0, 0.0, -3.4),
            Vec3::new(5.0, 2.4, 0.2),
            [16, 8, 14],
            &pool,
        );

        let detected = peak.expect("confocal NLOS backprojection localized hidden enemy!");
        let err_m = detected.voxel_center.distance(hidden_enemy.position);
        assert!(
            err_m < 0.45,
            "NLOS around-the-corner localization error must be < 0.45 m, got {err_m:.3} m (pos={:?})",
            detected.voxel_center
        );

        // Also verify relativistic blueshift vs redshift on `evaluate_tof_gated_radiance`:
        let blue = evaluate_tof_gated_radiance(
            [1.0, 1.0, 1.0],
            9.0,
            Vec3::Z, // Ray arriving from `-Z` (`toward_source = -Z`)
            &TofPulseGateConfig {
                effective_c_mps: 100.0,
                gate_delay_s: 0.09,
                gate_shell_width_m: 0.5,
                observer_velocity_mps: Vec3::new(0.0, 0.0, -45.0), // Moving `-Z` toward source at `0.45 c`!
            },
        );
        assert!(
            blue[2] > blue[0] * 1.8,
            "approaching relativistic observer must blueshift!"
        );
    }
}
