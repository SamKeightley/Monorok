//! `#72` `SynopticWeatherFrontContinuum` (`PHY-041 · REN-H26`) — Continuous Thermodynamic Weather
//! Fronts, Clausius–Clapeyron Cloudbases, Barometric Wind-Veer & Wet-Bulb Rain-Sleet-Snow Phase:
//! - Replaces discrete skybox crossfades with a continuous **synoptic air-mass advection continuum**
//!   (`WarmSector`, `AdvancingColdFront`, `WarmFrontOverrunning`, `PostFrontalClearing`),
//! - Computes **Magnus / Clausius–Clapeyron saturation vapor pressure** `e_s(T)`, relative humidity
//!   `RH`, **Espy Lifting Condensation Level (`LCL`)** cloudbase altitude `z_lcl = 125 (T - T_d)`
//!   (clouds physically descend onto hills as `T -> T_d`, becoming ground radiation fog at `z_lcl = 0`!),
//! - Tracks barometric tendency `dP/dt` (`Pa/hr`) driving squall-line gusts and clockwise **frontal
//!   wind-veer**,
//! - Classifies precipitation phase (`Dry`, `LiquidRain`, `FreezingSleet`, `CrystalSnow`) from the
//!   **Stull (2011) psychrometric Wet-Bulb Temperature `T_w`**, capturing evaporative snow in dry
//!   `+3 °C` air (`RH = 25%` -> `T_w = -1.2 °C` -> snow!) vs cold rain at `+1.5 °C` in `98% RH` air!

use monorok_core::{Vec3, WeatherMode};

/// Hydrometeor phase reaching the surface (`PHY-041`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecipitationPhase {
    None,
    LiquidRain,
    MixedSleet,
    CrystalSnow,
}

/// Synoptic frontal regime driving continuous air-mass transitions (`PHY-041`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SynopticFrontTarget {
    FairHighPressure,
    WarmHumidOverrunning,
    SharpColdFrontSquall,
    ArcticPolarOutbreak,
}

/// Instantaneous coupled meteorological & rendering telemetry (`PHY-041`, `REN-H26`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherContinuumReport {
    pub air_temp_kelvin: f32,
    pub dewpoint_kelvin: f32,
    pub wet_bulb_kelvin: f32,
    pub relative_humidity_0_1: f32,
    pub pressure_pa: f32,
    pub pressure_tendency_pa_hr: f32,
    /// Espy Lifting Condensation Level (`LCL`) cloud ceiling above ground (`m`; `<= 30 m` = ground fog!).
    pub cloudbase_lcl_altitude_m: f32,
    pub cloud_cover_0_1: f32,
    pub ground_fog_density: f32,
    pub wind_velocity_mps: Vec3,
    pub precipitation_rate_mm_hr: f32,
    pub precipitation_phase: PrecipitationPhase,
    pub mapped_engine_weather: WeatherMode,
}

/// First-Principles Continuous Synoptic Weather-Front State Machine (`#72`, `PHY-041 · REN-H26`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynopticWeatherFrontContinuum {
    pub air_temp_kelvin: f32,
    pub specific_vapor_pa: f32,
    pub pressure_pa: f32,
    pub wind_azimuth_rad: f32,
    pub wind_speed_mps: f32,
    pub frontal_lift_mps: f32,
    last_pressure_tendency_pa_hr: f32,
}

impl Default for SynopticWeatherFrontContinuum {
    fn default() -> Self {
        Self {
            air_temp_kelvin: 291.15, // 18 °C fair weather
            specific_vapor_pa: 1_150.0,
            pressure_pa: 101_600.0,
            wind_azimuth_rad: 3.8, // SW breeze
            wind_speed_mps: 3.2,
            frontal_lift_mps: 0.02,
            last_pressure_tendency_pa_hr: 0.0,
        }
    }
}

impl SynopticWeatherFrontContinuum {
    /// Clausius–Clapeyron / Magnus saturation vapor pressure `e_s(T)` (`Pa`) over liquid water.
    #[must_use]
    pub fn saturation_vapor_pressure_pa(temp_kelvin: f32) -> f32 {
        let t_c = (temp_kelvin - 273.15).clamp(-80.0, 60.0);
        610.94 * ((17.625 * t_c) / (t_c + 243.04)).exp()
    }

    /// Inverse Magnus dewpoint temperature `T_d` (`Kelvin`) from actual vapor partial pressure `e` (`Pa`).
    #[must_use]
    pub fn dewpoint_from_vapor_pa(vapor_pa: f32) -> f32 {
        let ratio = (vapor_pa.max(5.0) / 610.94).ln();
        let td_c = (243.04 * ratio) / (17.625 - ratio).max(0.5);
        td_c + 273.15
    }

    /// Stull (2011) psychrometric Wet-Bulb Temperature `T_w` (`Kelvin`) from `T` (`K`) and `RH` (`[0, 1]`).
    #[must_use]
    pub fn wet_bulb_kelvin(temp_kelvin: f32, relative_humidity_0_1: f32) -> f32 {
        let t_c = temp_kelvin - 273.15;
        let rh_pct = (relative_humidity_0_1 * 100.0).clamp(5.0, 100.0);
        let tw_c = t_c * (0.151_977 * (rh_pct + 8.313_659).sqrt()).atan() + (t_c + rh_pct).atan()
            - (rh_pct - 1.676_331).atan()
            + 0.003_918_38 * rh_pct.powf(1.5) * (0.023_101 * rh_pct).atan()
            - 4.686_035;
        (tw_c + 273.15).min(temp_kelvin)
    }

    /// Smoothly advects air mass properties toward `target` over `dt_seconds` (use `time_compression`
    /// e.g. `60.0` for 1-minute-per-second dramatic gameplay weather transitions).
    pub fn step_toward_front(
        &mut self,
        target: SynopticFrontTarget,
        dt_seconds: f32,
    ) -> WeatherContinuumReport {
        let dt = dt_seconds.max(0.0);
        let (tgt_t, tgt_e, tgt_p, tgt_az, tgt_u, tgt_lift) = match target {
            SynopticFrontTarget::FairHighPressure => (293.15, 1_050.0, 102_200.0, 3.6, 2.8, 0.0),
            SynopticFrontTarget::WarmHumidOverrunning => {
                (290.15, 1_880.0, 100_400.0, 3.3, 6.5, 0.35)
            }
            SynopticFrontTarget::SharpColdFrontSquall => {
                (280.15, 1_020.0, 99_200.0, 5.4, 15.5, 1.45)
            }
            SynopticFrontTarget::ArcticPolarOutbreak => (269.65, 420.0, 100_800.0, 5.9, 11.0, 0.55),
        };

        // Characteristic synoptic relaxation rate (~180 s e-folding so fronts roll in organically):
        let alpha = (1.0 - (-dt / 120.0).exp()).clamp(0.0, 1.0);
        let prev_p = self.pressure_pa;
        self.air_temp_kelvin += (tgt_t - self.air_temp_kelvin) * alpha;
        self.specific_vapor_pa += (tgt_e - self.specific_vapor_pa) * alpha;
        self.pressure_pa += (tgt_p - self.pressure_pa) * alpha;
        self.wind_azimuth_rad += (tgt_az - self.wind_azimuth_rad) * alpha;
        self.wind_speed_mps += (tgt_u - self.wind_speed_mps) * alpha;
        self.frontal_lift_mps += (tgt_lift - self.frontal_lift_mps) * alpha;

        // Condensation caps vapor pressure near `102%` supersaturation and releases latent rain/snow!
        let e_sat = Self::saturation_vapor_pressure_pa(self.air_temp_kelvin);
        if self.specific_vapor_pa > e_sat * 1.02 {
            self.specific_vapor_pa = e_sat * 1.02;
        }
        if dt > 1e-4 {
            self.last_pressure_tendency_pa_hr = ((self.pressure_pa - prev_p) / dt) * 3_600.0;
        }
        self.evaluate()
    }

    /// Evaluates current LCL cloud ceiling, fog, wind-veer gusts, and Stull wet-bulb precipitation phase.
    #[must_use]
    pub fn evaluate(&self) -> WeatherContinuumReport {
        let e_sat = Self::saturation_vapor_pressure_pa(self.air_temp_kelvin);
        let rh = (self.specific_vapor_pa / e_sat.max(1.0)).clamp(0.02, 1.0);
        let td_k = Self::dewpoint_from_vapor_pa(self.specific_vapor_pa.min(e_sat));
        let tw_k = Self::wet_bulb_kelvin(self.air_temp_kelvin, rh);

        // Espy's Lifting Condensation Level equation: `z_LCL ≈ 125 m/K * (T - T_d)`!
        let spread_k = (self.air_temp_kelvin - td_k).max(0.0);
        let lcl_m = 125.0 * spread_k;

        let cloud_cover = ((rh - 0.45) / 0.45 + self.frontal_lift_mps * 0.45).clamp(0.0, 1.0);
        let fog_density = if spread_k < 1.8 {
            ((1.8 - spread_k) / 1.8).clamp(0.0, 1.0) * 0.045
        } else {
            0.0
        };

        // Orographic / frontal condensation precipitation rate (`mm/hr`):
        let precip_mm_hr = if cloud_cover > 0.62 && self.frontal_lift_mps > 0.08 {
            (self.frontal_lift_mps * (rh - 0.55).max(0.0) * 68.0).max(0.0)
        } else {
            0.0
        };

        // Wet-bulb `T_w` phase boundary (`< 273.35 K` = snow, `273.35..274.45 K` = sleet, `> 274.45 K` = rain):
        let phase = if precip_mm_hr <= 0.05 {
            PrecipitationPhase::None
        } else if tw_k <= 273.35 {
            PrecipitationPhase::CrystalSnow
        } else if tw_k <= 274.45 {
            PrecipitationPhase::MixedSleet
        } else {
            PrecipitationPhase::LiquidRain
        };

        // Falling barometer adds squall-line gust boost:
        let baro_gust = (-self.last_pressure_tendency_pa_hr / 1_200.0).clamp(0.0, 8.0);
        let eff_wind_spd = self.wind_speed_mps + baro_gust;
        let wind_vel = Vec3::new(
            self.wind_azimuth_rad.sin() * eff_wind_spd,
            0.0,
            self.wind_azimuth_rad.cos() * eff_wind_spd,
        );

        let engine_mode = match phase {
            PrecipitationPhase::CrystalSnow | PrecipitationPhase::MixedSleet => {
                WeatherMode::SnowBlizzard
            }
            PrecipitationPhase::LiquidRain => WeatherMode::HeavyRain,
            PrecipitationPhase::None => WeatherMode::Clear,
        };

        WeatherContinuumReport {
            air_temp_kelvin: self.air_temp_kelvin,
            dewpoint_kelvin: td_k,
            wet_bulb_kelvin: tw_k,
            relative_humidity_0_1: rh,
            pressure_pa: self.pressure_pa,
            pressure_tendency_pa_hr: self.last_pressure_tendency_pa_hr,
            cloudbase_lcl_altitude_m: lcl_m,
            cloud_cover_0_1: cloud_cover,
            ground_fog_density: fog_density,
            wind_velocity_mps: wind_vel,
            precipitation_rate_mm_hr: precip_mm_hr,
            precipitation_phase: phase,
            mapped_engine_weather: engine_mode,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synoptic_front_lowers_lcl_cloudbase_veers_wind_and_distinguishes_wet_bulb_snow_above_freezing(
    ) {
        let mut wx = SynopticWeatherFrontContinuum::default();
        let fair = wx.evaluate();
        assert_eq!(fair.precipitation_phase, PrecipitationPhase::None);
        assert!(fair.cloudbase_lcl_altitude_m > 800.0);

        // Advance sharp cold-front squall: barometer drops, wind accelerates & veers, cloudbase lowers, rain falls!
        let mut squall = fair;
        for _ in 0..18 {
            squall = wx.step_toward_front(SynopticFrontTarget::SharpColdFrontSquall, 20.0);
        }
        assert!(squall.pressure_pa < fair.pressure_pa - 1_500.0);
        assert!(squall.cloudbase_lcl_altitude_m < fair.cloudbase_lcl_altitude_m);
        assert_eq!(squall.precipitation_phase, PrecipitationPhase::LiquidRain);
        assert!(squall.precipitation_rate_mm_hr > 10.0);

        // Wet-bulb physics check: At +3.0 °C (`276.15 K`) in dry `25% RH` air, `T_w < 273.15 K` (evaporative snow!),
        // whereas at +2.0 °C (`275.15 K`) in saturated `98% RH` air, `T_w > 274.8 K` (stays cold rain)!
        let tw_dry_plus3c = SynopticWeatherFrontContinuum::wet_bulb_kelvin(276.15, 0.25);
        let tw_humid_plus2c = SynopticWeatherFrontContinuum::wet_bulb_kelvin(275.15, 0.98);
        assert!(
            tw_dry_plus3c < 273.15,
            "dry +3C air cools below 0C wet-bulb: {tw_dry_plus3c}"
        );
        assert!(
            tw_humid_plus2c > 274.8,
            "saturated +2C air stays above freezing: {tw_humid_plus2c}"
        );
    }
}
