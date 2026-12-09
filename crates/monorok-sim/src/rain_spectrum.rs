//! `#70` `MarshallPalmerRainSpectrum` (`PHY-039 · OPT-010 · AUD-023`) — Raindrop Size Spectrum,
//! Gunn–Kinzer Terminal Fall Shear, Koschmieder Optical Extinction & Acoustic Impact Patter:
//! - Models the exponential **Marshall–Palmer (1948) drop-size distribution**
//!   `N(D) = N_0 exp(-Λ D)` where `N_0 = 8,000 m⁻³ mm⁻¹` and `Λ = 4.1 R^(-0.21) mm⁻¹` for rainfall
//!   intensity `R` (`mm/hr`),
//! - Integrates **Atlas–Ulbrich / Gunn–Kinzer terminal fall velocity** `v_t(D) = 9.65 - 10.3 e^(-0.6 D_mm)`
//!   so fine mist (`0.5 mm`) blows nearly sideways in wind while heavy thunderstorm drops (`4.0 mm`)
//!   fall steeply at `~8.8 m/s`,
//! - Computes geometric optical scattering extinction `β_ext` (`m⁻¹`), **Koschmieder visibility**
//!   `V_vis = 3.912 / β_ext`, weather-radar reflectivity `dBZ`, and **material-coupled acoustic
//!   patter** (tin-roof modal ping vs Minnaert `1–14 kHz` bubble plinks on standing water!).

use monorok_core::PhysicalSubstance;
use monorok_math::Vec3;

/// Optical, kinematic, and radar properties derived from a Marshall–Palmer rain spectrum (`PHY-039`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RainSpectrumEvaluation {
    pub rain_rate_mm_hr: f32,
    pub slope_lambda_per_mm: f32,
    pub median_volume_drop_diameter_mm: f32,
    pub mass_weighted_terminal_speed_mps: f32,
    /// Unit 3D incident fall direction combining wind horizontal velocity and `-Y` terminal velocity.
    pub incident_velocity_mps: Vec3,
    /// Streak slant angle from vertical in radians (`0` = vertical, `> 0.8` = wind-lashed horizontal).
    pub wind_slant_angle_rad: f32,
    /// Optical geometric extinction coefficient `β_ext` (`1/m`) across the drop population.
    pub optical_extinction_per_m: f32,
    /// Koschmieder meteorological visibility distance `3.912 / β_ext` (`m`, clamped to `40 km` clear sky).
    pub meteorological_visibility_m: f32,
    /// Equivalent weather-radar reflectivity `10 log10(Z)` in `dBZ`.
    pub radar_reflectivity_dbz: f32,
    /// Kinetic energy impact flux hitting horizontal surfaces (`W / m²`).
    pub kinetic_energy_flux_w_m2: f32,
}

/// Procedural audio synthesis parameters driven by raindrop impact against a [`PhysicalSubstance`] (`AUD-023`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RainSurfaceAcousticProfile {
    pub drops_per_m2_per_s: f32,
    pub dominant_frequency_hz: f32,
    pub modal_ring_q: f32,
    /// High when raindrops strike open water (`1.5–14 kHz` Franz/Minnaert trapped micro-bubble oscillation!).
    pub minnaert_bubble_plink_gain: f32,
    pub broadband_splatter_gain: f32,
}

/// First-Principles Marshall–Palmer Raindrop Spectrum, Optical Extinction & Acoustic Patter (`#70`, `PHY-039`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarshallPalmerRainSpectrum {
    /// Rainfall accumulation rate `R` in millimetres per hour (`0.0` = dry, `2.5` = light, `50.0` = torrential).
    pub rain_rate_mm_hr: f32,
    /// Intercept parameter `N_0` (`8000 m⁻³ mm⁻¹` stratiform default; higher for drizzle, lower for thunderstorm).
    pub intercept_n0_m3_mm: f32,
    pub air_density_kg_m3: f32,
    pub wind_velocity_mps: Vec3,
}

impl Default for MarshallPalmerRainSpectrum {
    fn default() -> Self {
        Self {
            rain_rate_mm_hr: 12.0,
            intercept_n0_m3_mm: 8_000.0,
            air_density_kg_m3: 1.225,
            wind_velocity_mps: Vec3::new(4.5, 0.0, 0.0),
        }
    }
}

impl MarshallPalmerRainSpectrum {
    /// Gunn–Kinzer / Atlas–Ulbrich terminal velocity `v_t(D_mm)` adjusted for altitude air density `(1.225 / ρ)^0.4`.
    #[must_use]
    pub fn drop_terminal_speed_mps(diameter_mm: f32, air_density_kg_m3: f32) -> f32 {
        let d = diameter_mm.clamp(0.1, 7.0);
        let sea_level_vt = (9.65 - 10.3 * (-0.6 * d).exp()).max(0.35);
        let density_factor = (1.225 / air_density_kg_m3.max(0.15)).powf(0.4);
        sea_level_vt * density_factor
    }

    /// Integrates 16 diameter bins (`0.25 mm .. 6.0 mm`) of `N(D) = N_0 exp(-Λ D)` to compute exact
    /// optical extinction, visibility, wind-sheared streak velocity, radar `dBZ`, and kinetic flux.
    #[must_use]
    pub fn evaluate(&self) -> RainSpectrumEvaluation {
        let r = self.rain_rate_mm_hr.max(0.0);
        if r <= 1e-3 {
            return RainSpectrumEvaluation {
                rain_rate_mm_hr: 0.0,
                slope_lambda_per_mm: 99.0,
                median_volume_drop_diameter_mm: 0.0,
                mass_weighted_terminal_speed_mps: 0.0,
                incident_velocity_mps: self.wind_velocity_mps,
                wind_slant_angle_rad: 0.0,
                optical_extinction_per_m: 9.78e-5,
                meteorological_visibility_m: 40_000.0,
                radar_reflectivity_dbz: -30.0,
                kinetic_energy_flux_w_m2: 0.0,
            };
        }

        let lambda = 4.1 * r.powf(-0.21);
        let d0_mm = 3.67 / lambda;
        let dd_mm = 0.35_f32;
        let mut beta_ext = 9.78e-5_f32; // Rayleigh clear-air baseline
        let mut mass_flux_sum = 0.0_f32;
        let mut weighted_vt_sum = 0.0_f32;
        let mut ke_flux_w_m2 = 0.0_f32;
        let mut z_mm6_m3 = 0.0_f32;

        for bin in 0..16 {
            let d_mm = 0.25 + (bin as f32) * dd_mm;
            let n_d = self.intercept_n0_m3_mm * (-lambda * d_mm).exp() * dd_mm; // drops per m³ in bin
            let d_m = d_mm * 1.0e-3;
            let vt = Self::drop_terminal_speed_mps(d_mm, self.air_density_kg_m3);

            // Mie geometric-optics large-sphere limit (`Q_ext ≈ 2.0` for `π D / λ >> 1`):
            let cross_sec_m2 = 0.25 * std::f32::consts::PI * d_m * d_m;
            beta_ext += 2.0 * cross_sec_m2 * n_d;

            let drop_mass_kg = 998.0 * (std::f32::consts::PI / 6.0) * d_m * d_m * d_m;
            let bin_mass_flux = n_d * drop_mass_kg * vt;
            mass_flux_sum += bin_mass_flux;
            weighted_vt_sum += bin_mass_flux * vt;
            ke_flux_w_m2 += 0.5 * bin_mass_flux * vt * vt;
            z_mm6_m3 += n_d * d_mm.powi(6);
        }

        let mean_vt = if mass_flux_sum > 1e-9 {
            weighted_vt_sum / mass_flux_sum
        } else {
            4.0
        };
        let incident_v = Vec3::new(
            self.wind_velocity_mps.x,
            self.wind_velocity_mps.y - mean_vt,
            self.wind_velocity_mps.z,
        );
        let horiz_wind = (self.wind_velocity_mps.x.hypot(self.wind_velocity_mps.z)).max(0.0);
        let slant_rad = horiz_wind.atan2(mean_vt.max(0.1));
        let vis_m = (3.912 / beta_ext.max(1e-5)).clamp(15.0, 40_000.0);
        let dbz = 10.0 * z_mm6_m3.max(1e-3).log10();

        RainSpectrumEvaluation {
            rain_rate_mm_hr: r,
            slope_lambda_per_mm: lambda,
            median_volume_drop_diameter_mm: d0_mm,
            mass_weighted_terminal_speed_mps: mean_vt,
            incident_velocity_mps: incident_v,
            wind_slant_angle_rad: slant_rad,
            optical_extinction_per_m: beta_ext,
            meteorological_visibility_m: vis_m,
            radar_reflectivity_dbz: dbz,
            kinetic_energy_flux_w_m2: ke_flux_w_m2,
        }
    }

    /// Computes material-coupled raindrop impact audio synthesis parameters against `surface`
    /// (`with_standing_water_film_mm`: `>= 1.5 mm` excites Minnaert micro-bubble plinks!).
    #[must_use]
    pub fn evaluate_surface_acoustics(
        &self,
        surface: &PhysicalSubstance,
        standing_water_film_mm: f32,
    ) -> RainSurfaceAcousticProfile {
        let ev = self.evaluate();
        if ev.rain_rate_mm_hr <= 1e-3 {
            return RainSurfaceAcousticProfile {
                drops_per_m2_per_s: 0.0,
                dominant_frequency_hz: 400.0,
                modal_ring_q: 1.0,
                minnaert_bubble_plink_gain: 0.0,
                broadband_splatter_gain: 0.0,
            };
        }
        let d_m = (ev.median_volume_drop_diameter_mm * 1e-3).max(0.5e-3);
        let drop_vol_m3 = (std::f32::consts::PI / 6.0) * d_m * d_m * d_m;
        let rain_flux_m_s = ev.rain_rate_mm_hr * (1.0e-3 / 3_600.0);
        let drops_m2_s = rain_flux_m_s / drop_vol_m3.max(1e-12);

        let mech = surface.derive_mechanical_props();
        // Thin metal / stiff low-loss plates ring brightly; soft snow/soil muffles high frequencies:
        let stiffness_hz = (mech.longitudinal_wave_speed_mps * 0.42).clamp(220.0, 3_600.0);
        let modal_q = (1.0 / surface.internal_loss_tangent.max(0.002)).clamp(1.2, 65.0);
        let water_cover = ((standing_water_film_mm - 0.8) / 3.0).clamp(0.0, 1.0);
        let is_liquid_body = surface.youngs_modulus_gpa < 3.0 && surface.opacity < 0.6;
        let bubble_gain = if is_liquid_body {
            0.95
        } else {
            water_cover * 0.75
        };

        RainSurfaceAcousticProfile {
            drops_per_m2_per_s: drops_m2_s,
            dominant_frequency_hz: if bubble_gain > 0.5 {
                3_800.0 // Franz / Minnaert 1 mm trapped air bubble resonance ~ 3.3–6.5 kHz!
            } else {
                stiffness_hz
            },
            modal_ring_q: modal_q * (1.0 - 0.6 * water_cover),
            minnaert_bubble_plink_gain: bubble_gain,
            broadband_splatter_gain: ((1.0 - surface.acoustic_porosity)
                * (ev.kinetic_energy_flux_w_m2 * 18.0).min(1.0))
            .clamp(0.02, 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marshall_palmer_drizzle_vs_downpour_shifts_slant_angle_visibility_and_tin_vs_puddle_audio() {
        let wind = Vec3::new(7.0, 0.0, 0.0);
        let drizzle = MarshallPalmerRainSpectrum {
            rain_rate_mm_hr: 1.0,
            wind_velocity_mps: wind,
            ..MarshallPalmerRainSpectrum::default()
        }
        .evaluate();
        let downpour = MarshallPalmerRainSpectrum {
            rain_rate_mm_hr: 65.0,
            wind_velocity_mps: wind,
            ..MarshallPalmerRainSpectrum::default()
        }
        .evaluate();

        // Heavy downpour has larger median drops, faster terminal fall -> LESS wind slant, and MUCH lower visibility!
        assert!(
            downpour.median_volume_drop_diameter_mm > drizzle.median_volume_drop_diameter_mm * 1.6
        );
        assert!(drizzle.wind_slant_angle_rad > downpour.wind_slant_angle_rad);
        assert!(downpour.meteorological_visibility_m < drizzle.meteorological_visibility_m * 0.25);
        assert!(downpour.radar_reflectivity_dbz > drizzle.radar_reflectivity_dbz + 20.0);

        // Acoustic coupling: Steel roof has high modal Q; deep puddle / water triggers Minnaert bubble plinks; fresh snow muffles!
        let storm = MarshallPalmerRainSpectrum {
            rain_rate_mm_hr: 25.0,
            ..MarshallPalmerRainSpectrum::default()
        };
        let steel_sfx = storm.evaluate_surface_acoustics(&PhysicalSubstance::STRUCTURAL_STEEL, 0.1);
        let puddle_sfx =
            storm.evaluate_surface_acoustics(&PhysicalSubstance::REINFORCED_CONCRETE, 4.5);
        let snow_sfx = storm.evaluate_surface_acoustics(&PhysicalSubstance::FRESH_SNOW, 0.0);
        assert!(steel_sfx.modal_ring_q > 35.0);
        assert!(puddle_sfx.minnaert_bubble_plink_gain > 0.65);
        assert!(snow_sfx.broadband_splatter_gain < steel_sfx.broadband_splatter_gain * 0.35);
    }
}
