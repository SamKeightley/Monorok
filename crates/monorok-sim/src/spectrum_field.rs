//! Maxwell Electromagnetic & Diegetic Spectrum Transport (`DiegeticSpectrumField`, `SPEC.md REN-H13`, `AUD-013`).
//!
//! Replaces fake Euclidean hacking/radio/scanner distance spheres with physical electromagnetic
//! propagation derived directly from [`PhysicalSubstance`] complex refractive index `n + ik` and
//! [`PhysicalSubstance`](monorok_core::PhysicalSubstance) CSG breach apertures:
//! - **Conductor Skin-Depth Faraday Cages (`extinction_k > 1.0`):** Computes Maxwell skin depth
//!   `delta = sqrt(2 / (omega * mu_0 * sigma_eff))` so even a `6 mm` `STRUCTURAL_STEEL` bulkhead
//!   inflicts `> 85 dB` shielding—automatically severing drone netlinks, jamming millimeter-wave
//!   X-ray visors, and degrading WASAPI squad radio into physical SNR static!
//! - **Dielectric Band Selectivity:** `SEASONED_OAK` and `TEMPERED_GLASS` (`extinction_k == 0`)
//!   pass UHF comms, Wi-Fi, and 60 GHz scanners cleanly, whereas thick wet `REINFORCED_CONCRETE`
//!   blocks 60 GHz mmWave while allowing 30 MHz tactical HF radio to bleed through.
//! - **Fresnel-Kirchhoff Aperture Diffraction:** Carving a CSG breach in a steel Faraday cage
//!   immediately opens a diffracted EM signal path through the hole!

use monorok_math::Vec3;

use monorok_core::PhysicalSubstance;

const SPEED_OF_LIGHT_MPS: f32 = 299_792_458.0;
const MU_0: f32 = 1.256_637_1e-6;

/// Canonical electromagnetic carrier bands simulated by [`DiegeticSpectrumField`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EmSpectrumBand {
    /// `30 MHz` (`lambda = 10 m`): diffracts well around corners & penetrates concrete moderately.
    HfTacticalRadio30Mhz,
    /// `450 MHz` (`lambda = 0.67 m`): standard squad voice radio & drone telemetry.
    UhfSquadComms450Mhz,
    /// `2.4 GHz` (`lambda = 12.5 cm`): local cyberdeck netlink / Wi-Fi / `IoT` hacking.
    CyberNetlink2_4Ghz,
    /// `60 GHz` (`lambda = 5 mm`): high-resolution through-drywall/wood millimeter-wave radar visor.
    MmWaveScanner60Ghz,
    /// Custom carrier frequency in `Hz`.
    Custom { frequency_hz: f32 },
}

impl EmSpectrumBand {
    #[must_use]
    pub const fn frequency_hz(self) -> f32 {
        match self {
            Self::HfTacticalRadio30Mhz => 30.0e6,
            Self::UhfSquadComms450Mhz => 450.0e6,
            Self::CyberNetlink2_4Ghz => 2.4e9,
            Self::MmWaveScanner60Ghz => 60.0e9,
            Self::Custom { frequency_hz } => frequency_hz,
        }
    }

    #[must_use]
    pub fn wavelength_m(self) -> f32 {
        SPEED_OF_LIGHT_MPS / self.frequency_hz().max(1.0e3)
    }
}

/// Partition / wall slab intersected along a transmitter-receiver ray (`REN-H13`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectrumPartitionSlab {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub thickness_m: f32,
    pub substance: PhysicalSubstance,
    /// Optional pore moisture `[0.0, 1.0]` from `EntropySharcGrid` increasing GHz water absorption!
    pub moisture_fraction: f32,
}

/// Evaluated diegetic link telemetry driving WASAPI radio static, netlink bandwidth, and X-ray visors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmLinkEvaluation {
    pub path_loss_db: f32,
    pub material_shielding_db: f32,
    pub received_power_dbm: f32,
    pub snr_db: f32,
    /// Normalized `[0.0, 1.0]` analog WASAPI radio static/crackle blend (`0.0` crystal clear, `1.0` pure noise).
    pub radio_static_mix: f32,
    /// Shannon-Hartley normalized link throughput `[0.0, 1.0]` for hacking/telemetry speed.
    pub normalized_bandwidth: f32,
    pub faraday_blocked: bool,
    pub routed_via_breach_aperture: bool,
}

/// Maxwell complex-IOR & skin-depth electromagnetic link evaluator (`REN-H13`, `AUD-013`).
#[derive(Clone, Copy, Debug, Default)]
pub struct DiegeticSpectrumField;

impl DiegeticSpectrumField {
    /// Computes electromagnetic attenuation (`dB`) through a slab of `substance` of `thickness_m`
    /// at `band` directly from Maxwell's equations (`extinction_k`, `complex_ior_n`, `moisture`).
    #[must_use]
    pub fn slab_attenuation_db(
        substance: &PhysicalSubstance,
        thickness_m: f32,
        moisture_fraction: f32,
        band: EmSpectrumBand,
    ) -> f32 {
        let d = thickness_m.max(0.0);
        if d <= 1.0e-5 {
            return 0.0;
        }
        let freq = band.frequency_hz().max(1.0e5);
        let omega = std::f32::consts::TAU * freq;
        let mean_k =
            (substance.extinction_k[0] + substance.extinction_k[1] + substance.extinction_k[2])
                / 3.0;
        let mean_n =
            (substance.complex_ior_n[0] + substance.complex_ior_n[1] + substance.complex_ior_n[2])
                / 3.0;

        // Reflection mismatch loss at air-slab interfaces `R = ((n-1)^2 + k^2) / ((n+1)^2 + k^2)`.
        let r_power = (((mean_n - 1.0).powi(2) + mean_k * mean_k)
            / ((mean_n + 1.0).powi(2) + mean_k * mean_k).max(1.0e-6))
        .clamp(0.0, 0.999_5);

        if mean_k > 0.8 {
            // Conductor (`STRUCTURAL_STEEL` etc.): infer effective bulk conductivity `sigma` (`S/m`)
            // and Maxwell skin depth `delta = sqrt(2 / (omega * mu_0 * sigma))`!
            let sigma_s_m = 1.2e6 * mean_k * mean_k;
            let skin_depth_m = (2.0 / (omega * MU_0 * sigma_s_m)).sqrt().max(1.0e-7);
            // Shielding effectiveness = reflection loss + `8.686 * (d / delta)` absorption loss (capped at `130 dB` seam leakage).
            let absorption_db = 8.685_89 * (d / skin_depth_m).min(14.0);
            let reflection_db = -10.0 * (1.0 - r_power).max(1.0e-4).log10();
            (reflection_db + absorption_db).min(130.0)
        } else {
            // Dielectric (`SEASONED_OAK`, `TEMPERED_GLASS`, `REINFORCED_CONCRETE`, `WATER_20C`):
            // Loss tangent rises with density, ionic concrete moisture, and GHz dipolar water relaxation!
            let water_content = if substance.poisson_ratio > 0.48 {
                1.0
            } else {
                moisture_fraction.clamp(0.0, 1.0)
            };
            let ghz = freq * 1.0e-9;
            let dry_loss_tan = 0.004 + (substance.density_kg_m3 / 2_400.0) * 0.018;
            let wet_loss_tan = water_content * (0.08 + 0.22 * ghz.min(40.0) / 10.0);
            let loss_tan = dry_loss_tan + wet_loss_tan;
            let alpha_np_per_m = (omega * mean_n * loss_tan) / (2.0 * SPEED_OF_LIGHT_MPS);
            let reflection_db = -10.0 * (1.0 - r_power).max(0.05).log10();
            let absorption_db = 8.685_89 * alpha_np_per_m * d;
            (reflection_db + absorption_db).min(110.0)
        }
    }

    /// Evaluates end-to-end Friis free-space + multi-wall Maxwell shielding + CSG breach-aperture
    /// diffraction between `tx_pos` (`tx_power_dbm`) and `rx_pos` (`noise_floor_dbm`) (`REN-H13`, `AUD-013`).
    #[must_use]
    pub fn evaluate_link(
        tx_pos: Vec3,
        rx_pos: Vec3,
        tx_power_dbm: f32,
        noise_floor_dbm: f32,
        band: EmSpectrumBand,
        walls: &[SpectrumPartitionSlab],
        breached_apertures: &[(Vec3, f32)],
    ) -> EmLinkEvaluation {
        let dist_m = tx_pos.distance(rx_pos).max(0.1);
        let lambda = band.wavelength_m();
        // Friis free-space path loss `FSPL = 20 * log10(4 * pi * d / lambda)`.
        let fspl_db = (20.0
            * (4.0 * std::f32::consts::PI * dist_m / lambda)
                .max(1.0)
                .log10())
        .max(0.0);

        // Direct ray wall shielding:
        let mut direct_shield_db = 0.0f32;
        for wall in walls {
            if segment_intersects_aabb(
                tx_pos,
                rx_pos,
                wall.center - wall.half_extents,
                wall.center + wall.half_extents,
            ) {
                direct_shield_db += Self::slab_attenuation_db(
                    &wall.substance,
                    wall.thickness_m,
                    wall.moisture_fraction,
                    band,
                );
            }
        }

        // Check if any `LiveProceduralBlas` CSG breach aperture offers a lower-loss diffracted bypass!
        let mut best_total_loss_db = fspl_db + direct_shield_db;
        let mut best_mat_shield_db = direct_shield_db;
        let mut used_breach = false;

        for &(ap_center, ap_radius) in breached_apertures {
            if ap_radius <= 0.02 {
                continue;
            }
            let d1 = tx_pos.distance(ap_center).max(0.1);
            let d2 = ap_center.distance(rx_pos).max(0.1);
            let detour_fspl_db = 20.0
                * (4.0 * std::f32::consts::PI * (d1 + d2) / lambda)
                    .max(1.0)
                    .log10();

            // Sub-aperture cutoff waveguide / Kirchhoff diffraction loss when `2*r < lambda/2`:
            let aperture_diam = 2.0 * ap_radius;
            let aperture_coupling_loss_db = if aperture_diam >= lambda * 0.5 {
                // Open Fresnel zone + off-axis bend angle diffraction loss:
                let u1 = (ap_center - tx_pos) * (1.0 / d1);
                let u2 = (rx_pos - ap_center) * (1.0 / d2);
                let bend_cos = u1.dot(u2).clamp(-1.0, 1.0);
                let bend_sin = (1.0 - bend_cos * bend_cos).max(0.0).sqrt();
                let fresnel_v =
                    bend_sin * (2.0 * (d1 + d2) / (lambda * d1 * d2).max(1.0e-5)).sqrt();
                6.9 + 20.0 * ((fresnel_v - 0.1).powi(2) + 1.0).sqrt().log10()
            } else {
                // Evanescent waveguide below cutoff (`~27.3 * (lambda / (2*D))` dB)!
                27.3 * (lambda / aperture_diam.max(0.01)).min(4.0)
            };

            // Remaining walls not pierced by this aperture:
            let mut detour_wall_db = 0.0f32;
            for wall in walls {
                let bmin = wall.center - wall.half_extents;
                let bmax = wall.center + wall.half_extents;
                let ap_pierces_wall = ap_center.x >= bmin.x - ap_radius
                    && ap_center.x <= bmax.x + ap_radius
                    && ap_center.y >= bmin.y - ap_radius
                    && ap_center.y <= bmax.y + ap_radius
                    && ap_center.z >= bmin.z - ap_radius
                    && ap_center.z <= bmax.z + ap_radius;
                if ap_pierces_wall {
                    continue;
                }
                if segment_intersects_aabb(tx_pos, ap_center, bmin, bmax)
                    || segment_intersects_aabb(ap_center, rx_pos, bmin, bmax)
                {
                    detour_wall_db += Self::slab_attenuation_db(
                        &wall.substance,
                        wall.thickness_m,
                        wall.moisture_fraction,
                        band,
                    );
                }
            }

            let candidate_loss = detour_fspl_db + aperture_coupling_loss_db + detour_wall_db;
            if candidate_loss + 1.0 < best_total_loss_db {
                best_total_loss_db = candidate_loss;
                best_mat_shield_db = aperture_coupling_loss_db + detour_wall_db;
                used_breach = true;
            }
        }

        let rx_dbm = tx_power_dbm - best_total_loss_db;
        let snr_db = rx_dbm - noise_floor_dbm;
        // Map `SNR` (`-5 dB` unusable .. `+25 dB` crystal clear) onto radio static & Shannon bandwidth!
        let static_mix = (1.0 - (snr_db + 3.0) / 26.0).clamp(0.0, 1.0);
        let linear_snr = if snr_db > -20.0 {
            10.0_f32.powf(snr_db / 10.0)
        } else {
            0.0
        };
        let shannon_bps_per_hz = (1.0 + linear_snr).log2();
        let norm_bw = (shannon_bps_per_hz / 8.0).clamp(0.0, 1.0);

        EmLinkEvaluation {
            path_loss_db: best_total_loss_db,
            material_shielding_db: best_mat_shield_db,
            received_power_dbm: rx_dbm,
            snr_db,
            radio_static_mix: static_mix,
            normalized_bandwidth: norm_bw,
            faraday_blocked: snr_db < 0.0 && best_mat_shield_db > 45.0,
            routed_via_breach_aperture: used_breach,
        }
    }
}

fn segment_intersects_aabb(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> bool {
    let d = b - a;
    let mut tmin = 0.0f32;
    let mut tmax = 1.0f32;
    for axis in 0..3 {
        let (orig, dir, lo, hi) = match axis {
            0 => (a.x, d.x, min.x, max.x),
            1 => (a.y, d.y, min.y, max.y),
            _ => (a.z, d.z, min.z, max.z),
        };
        if dir.abs() < 1.0e-7 {
            if orig < lo || orig > hi {
                return false;
            }
        } else {
            let inv = 1.0 / dir;
            let mut t1 = (lo - orig) * inv;
            let mut t2 = (hi - orig) * inv;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maxwell_spectrum_field_forms_steel_faraday_cage_passes_oak_and_leaks_through_csg_breach() {
        let tx = Vec3::new(0.0, 1.5, -4.0);
        let rx = Vec3::new(0.0, 1.5, 4.0);

        // 1. `4 cm` `SEASONED_OAK` door (`extinction_k == 0`): 2.4 GHz cyberdeck link & 60 GHz X-ray pass cleanly!
        let oak_door = SpectrumPartitionSlab {
            center: Vec3::new(0.0, 1.5, 0.0),
            half_extents: Vec3::new(3.0, 2.0, 0.02),
            thickness_m: 0.04,
            substance: PhysicalSubstance::SEASONED_OAK,
            moisture_fraction: 0.05,
        };
        let through_oak = DiegeticSpectrumField::evaluate_link(
            tx,
            rx,
            20.0,
            -92.0,
            EmSpectrumBand::CyberNetlink2_4Ghz,
            &[oak_door],
            &[],
        );
        assert!(!through_oak.faraday_blocked);
        assert!(through_oak.snr_db > 35.0);
        assert!(through_oak.normalized_bandwidth > 0.85);

        // 2. `8 mm` `STRUCTURAL_STEEL` bulkhead (`extinction_k ~ 2.9`): forms an impenetrable Faraday Cage!
        let steel_bulkhead = SpectrumPartitionSlab {
            center: Vec3::new(0.0, 1.5, 0.0),
            half_extents: Vec3::new(5.0, 3.0, 0.05),
            thickness_m: 0.008,
            substance: PhysicalSubstance::STRUCTURAL_STEEL,
            moisture_fraction: 0.0,
        };
        let sealed_cage = DiegeticSpectrumField::evaluate_link(
            tx,
            rx,
            20.0,
            -92.0,
            EmSpectrumBand::CyberNetlink2_4Ghz,
            &[steel_bulkhead],
            &[],
        );
        assert!(
            sealed_cage.faraday_blocked,
            "8 mm steel wall must form a Faraday cage!"
        );
        assert!(sealed_cage.snr_db < 0.0);
        assert!((sealed_cage.radio_static_mix - 1.0).abs() < 0.05);

        // 3. Blast a `0.35 m`-radius `LiveProceduralBlas` CSG hole at `(0.5, 1.5, 0.0)` in the steel wall:
        //    2.4 GHz (`lambda = 12.5 cm < 70 cm` hole!) immediately diffracts through the breach!
        let breached_cage = DiegeticSpectrumField::evaluate_link(
            tx,
            rx,
            20.0,
            -92.0,
            EmSpectrumBand::CyberNetlink2_4Ghz,
            &[steel_bulkhead],
            &[(Vec3::new(0.5, 1.5, 0.0), 0.35)],
        );
        assert!(!breached_cage.faraday_blocked);
        assert!(breached_cage.routed_via_breach_aperture);
        assert!(breached_cage.snr_db > 25.0);
        assert!(breached_cage.radio_static_mix < 0.1);
    }
}
