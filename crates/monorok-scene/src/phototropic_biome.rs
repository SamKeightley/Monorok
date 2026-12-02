//! Radiative-Transfer `SHARC` Flora Growth, Roof-Shade Dieback & Rothermel Wildfire (`SPEC.md REN-H19`, `AI-013`).
//!
//! Couples world-space solar irradiance (`PAR`), soil moisture, architectural roof shade, and
//! wind-driven Rothermel wildfire propagation (`wind_xz` + oxygen fraction) with post-fire
//! nutrient-ash pioneer regrowth.

use monorok_core::Vec2;

/// Ecological state of a single biome patch (`REN-H19`, `AI-013`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiomePatch {
    pub grass_biomass_01: f32,
    pub moss_cover_01: f32,
    pub soil_moisture_01: f32,
    pub ash_fertility_01: f32,
    pub fire_intensity_01: f32,
}

impl Default for BiomePatch {
    fn default() -> Self {
        Self {
            grass_biomass_01: 0.55,
            moss_cover_01: 0.05,
            soil_moisture_01: 0.50,
            ash_fertility_01: 0.10,
            fire_intensity_01: 0.0,
        }
    }
}

/// Step telemetry and Dual-Signifiers from [`PhototropicBiomeField`] (`REN-H19`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiomeStepReport {
    pub mean_grass_biomass_01: f32,
    pub burning_patch_count: u32,
    pub smoke_emission_rate: f32,
    pub fire_crackle_gain_01: f32,
}

/// 2D radiative-transfer flora growth & wind-driven wildfire ecology grid (`REN-H19`, `AI-013`).
#[derive(Clone, Debug)]
pub struct PhototropicBiomeField {
    pub cols: usize,
    pub rows: usize,
    pub patches: Vec<BiomePatch>,
    /// Normalized `SHARC` Photosynthetically Active Radiation (`0.0` = sealed roof shadow, `1.0` = open sun).
    pub solar_par_01: Vec<f32>,
}

impl PhototropicBiomeField {
    #[must_use]
    pub fn new(cols: usize, rows: usize) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        Self {
            cols: c,
            rows: r,
            patches: vec![BiomePatch::default(); c * r],
            solar_par_01: vec![1.0; c * r],
        }
    }

    #[inline]
    #[must_use]
    pub fn idx(&self, x: usize, z: usize) -> usize {
        z * self.cols + x
    }

    pub fn set_roof_shade_rect(&mut self, x0: usize, z0: usize, x1: usize, z1: usize, par: f32) {
        let p = par.clamp(0.0, 1.0);
        for z in z0..=z1.min(self.rows - 1) {
            for x in x0..=x1.min(self.cols - 1) {
                let i = self.idx(x, z);
                self.solar_par_01[i] = p;
            }
        }
    }

    pub fn ignite_patch(&mut self, x: usize, z: usize) {
        if x < self.cols && z < self.rows {
            let i = self.idx(x, z);
            if self.patches[i].grass_biomass_01 > 0.12 {
                self.patches[i].fire_intensity_01 = 0.85;
            }
        }
    }

    /// Steps photosynthesis, roof-shade grass dieback + damp moss succession, and Rothermel wildfire.
    pub fn step_ecology(
        &mut self,
        rainfall_01: f32,
        wind_xz: Vec2,
        oxygen_fraction: f32,
        dt_sec: f32,
    ) -> BiomeStepReport {
        let dt = dt_sec.clamp(0.001, 2.0);
        let wind_len = wind_xz.length();
        let wind_dir = if wind_len > 1.0e-3 {
            wind_xz / wind_len
        } else {
            Vec2::ZERO
        };
        let prev = self.patches.clone();
        let mut burning = 0u32;
        let mut smoke_sum = 0.0_f32;
        let mut grass_sum = 0.0_f32;

        for z in 0..self.rows {
            for x in 0..self.cols {
                let i = self.idx(x, z);
                let mut p = prev[i];
                let par = self.solar_par_01[i];

                // Moisture recharge from rain vs solar evapotranspiration:
                p.soil_moisture_01 = (p.soil_moisture_01
                    + (rainfall_01 * 0.45 - par * 0.06 - p.fire_intensity_01 * 0.5) * dt)
                    .clamp(0.02, 1.0);

                // Oxygen starvation (`O2 < 0.14` in `ChemosensoryPlumeField`) or heavy rain quenches fire:
                if oxygen_fraction < 0.14 || rainfall_01 > 0.65 {
                    p.fire_intensity_01 = (p.fire_intensity_01 - 1.8 * dt).max(0.0);
                }

                // Rothermel wind-aligned neighbor ignition when dry fuel exists:
                if p.fire_intensity_01 <= 0.01
                    && oxygen_fraction >= 0.14
                    && p.grass_biomass_01 > 0.18
                    && p.soil_moisture_01 < 0.42
                {
                    let mut heat_influx = 0.0_f32;
                    for (dx, dz) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let nx = x as isize + dx;
                        let nz = z as isize + dz;
                        if nx >= 0
                            && nz >= 0
                            && (nx as usize) < self.cols
                            && (nz as usize) < self.rows
                        {
                            let nb = prev[self.idx(nx as usize, nz as usize)];
                            if nb.fire_intensity_01 > 0.15 {
                                // Propagation vector from burning neighbor `(nx, nz)` into `(x, z)`:
                                let prop = Vec2::new(-dx as f32, -dz as f32);
                                let wind_boost =
                                    1.0 + (prop.dot(wind_dir)).max(-0.4) * wind_len.min(8.0) * 0.45;
                                heat_influx += nb.fire_intensity_01 * wind_boost;
                            }
                        }
                    }
                    if heat_influx > 0.35 {
                        p.fire_intensity_01 = (heat_influx * 0.65).clamp(0.25, 1.0);
                    }
                }

                if p.fire_intensity_01 > 0.01 {
                    let consumed = (p.fire_intensity_01 * 0.55 * dt).min(p.grass_biomass_01);
                    p.grass_biomass_01 -= consumed;
                    p.ash_fertility_01 = (p.ash_fertility_01 + consumed * 0.85).clamp(0.0, 1.0);
                    smoke_sum += p.fire_intensity_01;
                    burning += 1;
                    if p.grass_biomass_01 <= 0.04 {
                        p.fire_intensity_01 = 0.0;
                    }
                } else if par >= 0.35 {
                    // Sunlit PAR photosynthesis boosted by moisture + post-fire mineral ash!
                    let growth =
                        par * p.soil_moisture_01 * (1.0 + p.ash_fertility_01 * 1.4) * 0.28 * dt;
                    p.grass_biomass_01 = (p.grass_biomass_01 + growth).clamp(0.0, 1.0);
                    p.ash_fertility_01 = (p.ash_fertility_01 - growth * 0.35).max(0.05);
                    p.moss_cover_01 = (p.moss_cover_01 - 0.12 * dt).max(0.0);
                } else {
                    // Architectural roof shadow (`par < 0.35`): grass starves & damp moss colonizes!
                    p.grass_biomass_01 = (p.grass_biomass_01 - 0.22 * dt).max(0.02);
                    if p.soil_moisture_01 > 0.30 {
                        p.moss_cover_01 = (p.moss_cover_01 + 0.18 * dt).clamp(0.0, 1.0);
                    }
                }

                grass_sum += p.grass_biomass_01;
                self.patches[i] = p;
            }
        }

        let total = (self.cols * self.rows) as f32;
        BiomeStepReport {
            mean_grass_biomass_01: grass_sum / total,
            burning_patch_count: burning,
            smoke_emission_rate: smoke_sum * 0.4,
            fire_crackle_gain_01: (smoke_sum * 0.15).clamp(0.0, 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharc_sunlight_grows_meadow_roof_shade_grows_moss_and_wind_drives_wildfire() {
        let mut biome = PhototropicBiomeField::new(10, 10);
        // Roof shadow over `x in 0..=2`:
        biome.set_roof_shade_rect(0, 0, 2, 9, 0.05);

        for _ in 0..12 {
            let _ = biome.step_ecology(0.35, Vec2::ZERO, 0.21, 0.5);
        }
        let shaded = biome.patches[biome.idx(1, 5)];
        let sunlit = biome.patches[biome.idx(7, 5)];
        assert!(sunlit.grass_biomass_01 > 0.80);
        assert!(shaded.grass_biomass_01 < 0.20);
        assert!(shaded.moss_cover_01 > 0.25);

        // Dry summer drought + strong +X wind (`(6.0, 0.0)`), ignite `(4, 5)`:
        for p in &mut biome.patches {
            p.soil_moisture_01 = 0.12;
        }
        biome.ignite_patch(4, 5);
        for _ in 0..6 {
            let _ = biome.step_ecology(0.0, Vec2::new(6.0, 0.0), 0.21, 0.35);
        }
        // Downwind `(6, 5)` burned & enriched ash fertility, then oxygen drop `< 0.14` snuffs fire!
        let downwind = biome.patches[biome.idx(6, 5)];
        assert!(downwind.ash_fertility_01 > 0.25);
        let snuffed = biome.step_ecology(0.0, Vec2::ZERO, 0.10, 1.0);
        assert_eq!(snuffed.burning_patch_count, 0);
    }
}
