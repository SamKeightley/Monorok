//! `#73` `CryogenicSurfaceGlazing` (`PHY-042 · REN-H27`) — Freeze-Thaw Black-Ice Road Glazing,
//! "Bridges Freeze Before Roads" Radiative Heat Balance, Snow Compaction & Raoult Salt De-Icing:
//! - Solves per-patch surface energy balance coupling air convective transfer, nocturnal clear-sky
//!   Stefan–Boltzmann radiative sky-cooling (`T_sky < T_air` on cloudless nights!), solar shortwave
//!   heating, and **geothermal subsoil conduction** (`ground_backed` roads stay warm from `281 K`
//!   earth below while elevated air-exposed bridges flash-freeze standing rain films into transparent
//!   **black ice** first!),
//! - Tracks latent enthalpy of fusion (`L_f = 333.55 kJ/kg`) across liquid water (`mm`), glazed clear
//!   black ice (`mm`, `μ_friction = 0.07`, `IOR = 1.31`), and snowpack (`mm` + compaction density),
//! - Models **Raoult / Blagden freezing-point depression** (`ΔT_f = -i K_f m`) when rock salt / brine
//!   is applied to melt ice down to `~252 K (-21 °C)`.

/// Surface thermal substrate mounting (`PHY-042`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubstrateThermalBacking {
    /// Roadway or courtyard resting on deep soil (`~281.15 K` geothermal heat reservoir underneath).
    GroundBackedSoil,
    /// Elevated bridge deck, catwalk, or thin roof exposed to cold ambient air underneath ("Bridges Freeze First"!).
    ElevatedBridgeDeck,
}

/// Mechanical & optical winter surface state (`PHY-042`, `REN-H27`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CryogenicSurfaceState {
    pub surface_temp_kelvin: f32,
    pub depressed_freezing_point_kelvin: f32,
    pub liquid_water_mm: f32,
    pub glazed_black_ice_mm: f32,
    pub snow_depth_mm: f32,
    /// Snowpack density in `kg/m³` (`100` = fluffy powder, `450` = packed tire-rut snow, `917` = solid ice).
    pub snow_density_kg_m3: f32,
    /// Effective tire/boot Coulomb friction `μ` (`0.72` dry stone -> `0.48` wet -> `0.22` powder -> `0.07` black ice!).
    pub effective_friction_mu: f32,
    pub specular_ice_glaze_0_1: f32,
}

/// First-Principles Freeze-Thaw Black-Ice, Bridge Radiative Cooling & Salt De-Icing Patch (`#73`, `PHY-042`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CryogenicSurfaceGlazing {
    pub backing: SubstrateThermalBacking,
    pub surface_temp_kelvin: f32,
    pub liquid_water_mm: f32,
    pub glazed_ice_mm: f32,
    pub snow_depth_mm: f32,
    pub snow_density_kg_m3: f32,
    /// Applied road-salt (`NaCl`) mass concentration in `kg / m²` (`0.0` = unsalted).
    pub road_salt_kg_m2: f32,
    pub base_dry_friction_mu: f32,
}

impl CryogenicSurfaceGlazing {
    #[must_use]
    pub const fn new(backing: SubstrateThermalBacking, initial_water_mm: f32) -> Self {
        Self {
            backing,
            surface_temp_kelvin: 275.15, // +2 °C wet surface before nocturnal frost
            liquid_water_mm: initial_water_mm,
            glazed_ice_mm: 0.0,
            snow_depth_mm: 0.0,
            snow_density_kg_m3: 120.0,
            road_salt_kg_m2: 0.0,
            base_dry_friction_mu: 0.74,
        }
    }

    /// Raoult / eutectic `NaCl` freezing-point depression (`273.15 K` pure water down to `252.0 K` saturated brine).
    #[must_use]
    pub fn freezing_point_kelvin(&self) -> f32 {
        if self.road_salt_kg_m2 <= 1e-5 {
            return 273.15;
        }
        let total_h2o_kg_m2 = (self.liquid_water_mm + self.glazed_ice_mm * 0.917).max(0.05);
        // NaCl molar mass `0.05844 kg/mol`, van 't Hoff `i ≈ 1.85`, cryoscopic `K_f = 1.86 K·kg/mol`:
        let molality = (self.road_salt_kg_m2 / 0.058_44) / total_h2o_kg_m2;
        (273.15 - 1.85 * 1.86 * molality).max(252.0)
    }

    /// Applies mechanical footstep or wheel traffic pressure (`compaction_impulse_kpa`), compacting
    /// fluffy snow toward icy hardpack (`480 kg/m³`) and pressure-glazing thin top layers.
    pub fn apply_traffic_compaction(&mut self, pressure_kpa: f32) {
        if self.snow_depth_mm <= 0.1 || pressure_kpa <= 0.0 {
            return;
        }
        let factor = (pressure_kpa / 250.0).clamp(0.0, 0.65);
        let old_rho = self.snow_density_kg_m3.max(80.0);
        let new_rho = (old_rho + (520.0 - old_rho) * factor).min(650.0);
        // Mass conservation: `ρ_old * h_old = ρ_new * h_new`!
        self.snow_depth_mm *= old_rho / new_rho;
        self.snow_density_kg_m3 = new_rho;
    }

    /// Advances surface heat balance & Stefan phase-change latent fusion (`333.55 kJ/kg`) over `dt_seconds`.
    pub fn step_freeze_thaw(
        &mut self,
        air_temp_kelvin: f32,
        cloud_cover_0_1: f32,
        solar_irradiance_w_m2: f32,
        wind_speed_mps: f32,
        snowfall_rate_mm_hr: f32,
        dt_seconds: f32,
    ) -> CryogenicSurfaceState {
        let dt = dt_seconds.max(0.0);
        if dt > 0.0 {
            if snowfall_rate_mm_hr > 0.0 {
                // 1 mm liquid-equivalent snowfall ≈ 8.5 mm fresh `115 kg/m³` powder snow!
                let added_snow_mm = (snowfall_rate_mm_hr / 3_600.0) * 8.5 * dt;
                let total_snow = self.snow_depth_mm + added_snow_mm;
                if total_snow > 1e-4 {
                    self.snow_density_kg_m3 = (self.snow_density_kg_m3 * self.snow_depth_mm
                        + 115.0 * added_snow_mm)
                        / total_snow;
                }
                self.snow_depth_mm = total_snow;
            }

            // 1. Net heat flux `Q_net` (`W/m²`) into thin `2.5 cm` upper slab (`C_slab ≈ 42,000 J/(m²·K)`):
            let h_conv = 7.5 + 3.8 * wind_speed_mps.max(0.0);
            let mut q_net = h_conv * (air_temp_kelvin - self.surface_temp_kelvin);

            // Clear-sky nocturnal longwave radiative loss to cold upper atmosphere (`~ -65 to -95 W/m²` when clear!):
            let clear_frac = (1.0 - cloud_cover_0_1.clamp(0.0, 1.0)).max(0.0);
            q_net -= 25.0 + 70.0 * clear_frac;
            // Absorbed solar shortwave (`snow` reflects `80%`, bare stone/ice absorbs `72%`):
            let albedo = if self.snow_depth_mm > 2.0 { 0.80 } else { 0.28 };
            q_net += solar_irradiance_w_m2.max(0.0) * (1.0 - albedo);

            // Substrate underside coupling: soil conducts `280.65 K (+7.5 °C)` geothermal heat upward,
            // whereas elevated bridge decks lose convective heat from their underside too!
            match self.backing {
                SubstrateThermalBacking::GroundBackedSoil => {
                    q_net += 11.5 * (280.65 - self.surface_temp_kelvin);
                }
                SubstrateThermalBacking::ElevatedBridgeDeck => {
                    q_net += (h_conv * 0.75) * (air_temp_kelvin - self.surface_temp_kelvin);
                }
            }

            let c_slab_j_m2_k = match self.backing {
                SubstrateThermalBacking::GroundBackedSoil => 55_000.0,
                SubstrateThermalBacking::ElevatedBridgeDeck => 28_000.0,
            };
            let energy_j_m2 = q_net * dt;
            let t_freeze = self.freezing_point_kelvin();
            let latent_j_per_mm = 333_550.0; // 1 mm water over 1 m² = 1.0 kg -> 333.55 kJ!

            self.surface_temp_kelvin += energy_j_m2 / c_slab_j_m2_k;

            // 2. Latent heat plateau: freeze liquid water into black ice below `t_freeze`, or melt ice/snow above `t_freeze`:
            if self.surface_temp_kelvin < t_freeze && self.liquid_water_mm > 0.0 {
                let cooling_budget_j = (t_freeze - self.surface_temp_kelvin) * c_slab_j_m2_k;
                let frozen_mm = (cooling_budget_j / latent_j_per_mm).min(self.liquid_water_mm);
                self.liquid_water_mm -= frozen_mm;
                self.glazed_ice_mm += frozen_mm * 1.09; // 9% volumetric expansion of ice!
                self.surface_temp_kelvin += (frozen_mm * latent_j_per_mm) / c_slab_j_m2_k;
            } else if self.surface_temp_kelvin > t_freeze
                && (self.glazed_ice_mm > 0.0 || self.snow_depth_mm > 0.0)
            {
                let mut heat_budget_j = (self.surface_temp_kelvin - t_freeze) * c_slab_j_m2_k;
                if self.glazed_ice_mm > 0.0 {
                    let melt_ice_mm =
                        (heat_budget_j / (latent_j_per_mm * 0.917)).min(self.glazed_ice_mm);
                    self.glazed_ice_mm -= melt_ice_mm;
                    self.liquid_water_mm += melt_ice_mm * 0.917;
                    let used = melt_ice_mm * latent_j_per_mm * 0.917;
                    heat_budget_j = (heat_budget_j - used).max(0.0);
                    self.surface_temp_kelvin -= used / c_slab_j_m2_k;
                }
                if heat_budget_j > 0.0 && self.snow_depth_mm > 0.0 {
                    let water_eq_ratio = (self.snow_density_kg_m3 / 998.0).clamp(0.08, 0.70);
                    let melt_snow_mm = (heat_budget_j / (latent_j_per_mm * water_eq_ratio))
                        .min(self.snow_depth_mm);
                    self.snow_depth_mm -= melt_snow_mm;
                    self.liquid_water_mm += melt_snow_mm * water_eq_ratio;
                    let used = melt_snow_mm * latent_j_per_mm * water_eq_ratio;
                    self.surface_temp_kelvin -= used / c_slab_j_m2_k;
                }
            }
        }

        self.evaluate()
    }

    #[must_use]
    pub fn evaluate(&self) -> CryogenicSurfaceState {
        let ice_cover = (self.glazed_ice_mm / 0.6).clamp(0.0, 1.0);
        let snow_cover = (self.snow_depth_mm / 4.0).clamp(0.0, 1.0);
        let wet_cover = (self.liquid_water_mm / 1.2).clamp(0.0, 1.0);

        let mu_wet = self.base_dry_friction_mu * (1.0 - 0.30 * wet_cover);
        let mu_ice = 0.07 + 0.03 * ((273.15 - self.surface_temp_kelvin).clamp(0.0, 15.0) / 15.0);
        let mu_snow = if self.snow_density_kg_m3 > 400.0 {
            0.15 // slick compacted snow rut
        } else {
            0.26 // crunching fresh powder
        };

        let mut mu = mu_wet * (1.0 - ice_cover) + mu_ice * ice_cover;
        mu = mu * (1.0 - snow_cover) + mu_snow * snow_cover;

        CryogenicSurfaceState {
            surface_temp_kelvin: self.surface_temp_kelvin,
            depressed_freezing_point_kelvin: self.freezing_point_kelvin(),
            liquid_water_mm: self.liquid_water_mm,
            glazed_black_ice_mm: self.glazed_ice_mm,
            snow_depth_mm: self.snow_depth_mm,
            snow_density_kg_m3: self.snow_density_kg_m3,
            effective_friction_mu: mu,
            specular_ice_glaze_0_1: ice_cover * (1.0 - 0.85 * snow_cover),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elevated_bridge_freezes_into_black_ice_before_ground_road_and_rock_salt_melts_glaze() {
        let mut road = CryogenicSurfaceGlazing::new(SubstrateThermalBacking::GroundBackedSoil, 1.4);
        let mut bridge =
            CryogenicSurfaceGlazing::new(SubstrateThermalBacking::ElevatedBridgeDeck, 1.4);

        // Clear starry night at `-0.5 °C` (`272.65 K`): geothermal subsoil keeps road liquid while bridge freezes into black ice!
        let mut road_st = road.evaluate();
        let mut bridge_st = bridge.evaluate();
        for _ in 0..48 {
            road_st = road.step_freeze_thaw(272.65, 0.0, 0.0, 3.5, 0.0, 60.0);
            bridge_st = bridge.step_freeze_thaw(272.65, 0.0, 0.0, 3.5, 0.0, 60.0);
        }
        assert!(
            bridge_st.glazed_black_ice_mm > 0.8 && bridge_st.effective_friction_mu < 0.12,
            "bridge flash-froze into black ice: {bridge_st:?}",
        );
        assert!(
            road_st.glazed_black_ice_mm < 0.05 && road_st.effective_friction_mu > 0.45,
            "geothermal soil kept ground road liquid: {road_st:?}",
        );

        // Spreading `0.15 kg/m²` rock salt depresses freezing point below `-6 °C` and melts the bridge black ice!
        bridge.road_salt_kg_m2 = 0.15;
        for _ in 0..40 {
            bridge_st = bridge.step_freeze_thaw(271.15, 0.2, 220.0, 3.0, 0.0, 60.0);
        }
        assert!(bridge_st.depressed_freezing_point_kelvin < 268.0);
        assert!(bridge_st.glazed_black_ice_mm < 0.05 && bridge_st.effective_friction_mu > 0.45);
    }
}
