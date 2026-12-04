//! `#71` `PluvialCanopyHydrology` (`PHY-040 · REN-H25`) — Wind-Tilted Rain-Shadow Interception,
//! Lekner–Dorfman Porous Wet Albedo Darkening, Sheet Puddle Runoff & Dalton Evaporation Hysteresis:
//! - Traces the wind-sheared rain incident ray `-incident_velocity` against overhead roof, porch,
//!   bridge, and awning [`CanopyOccluderAabb`]s so sheltered zones remain **physically dry** even
//!   during torrential wind-driven storms,
//! - Solves **Ångström / Lekner–Dorfman internal-reflection wet darkening**: water (`n_w = 1.333`)
//!   filling open surface pores (`acoustic_porosity`) traps diffuse back-scattering via total
//!   internal reflection at the water–air interface, darkening porous concrete, stone, and wood by
//!   `40–60%` while leaving non-porous steel/glass albedo virtually unchanged!
//! - Steps a 2D heightfield **shallow-sheet runoff & infiltration** grid + **Dalton wind/humidity
//!   drying hysteresis** (`E ∝ (1 - RH)(1 + k |u|)`), deriving tire hydroplaning speed `v_hydro`.

use monorok_core::{PhysicalSubstance, Vec3};

/// Overhead roof, bridge, awning, or wall AABB casting wind-tilted rain shadows (`PHY-040`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyOccluderAabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl CanopyOccluderAabb {
    #[must_use]
    pub fn blocks_ray(&self, origin: Vec3, unit_dir: Vec3, max_dist: f32) -> bool {
        let mut t_min = 0.02_f32; // skip self-surface epsilon
        let mut t_max = max_dist;
        for (o, d, b0, b1) in [
            (origin.x, unit_dir.x, self.min.x, self.max.x),
            (origin.y, unit_dir.y, self.min.y, self.max.y),
            (origin.z, unit_dir.z, self.min.z, self.max.z),
        ] {
            if d.abs() < 1e-7 {
                if o < b0 || o > b1 {
                    return false;
                }
            } else {
                let inv = 1.0 / d;
                let mut t1 = (b0 - o) * inv;
                let mut t2 = (b1 - o) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return false;
                }
            }
        }
        true
    }
}

/// Optical & mechanical surface state of a wetted/sheltered patch (`PHY-040`, `REN-H25`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetSurfaceAppearance {
    pub pore_saturation_0_1: f32,
    pub standing_puddle_mm: f32,
    pub darkened_albedo_rgb: [f32; 3],
    pub effective_roughness: f32,
    pub clearcoat_water_film: f32,
    pub effective_friction_mu: f32,
    /// NASA Horne tire dynamic hydroplaning onset speed (`m/s`, `f32::INFINITY` when film `< 1.5 mm`).
    pub hydroplaning_speed_mps: f32,
}

/// First-Principles Canopy Rain-Shadow, Porous Wet Darkening & Puddle Hydrology Grid (`#71`, `PHY-040`).
#[derive(Clone, Debug)]
pub struct PluvialCanopyHydrology {
    pub cols: usize,
    pub rows: usize,
    pub cell_size_m: f32,
    pub origin_xz: [f32; 2],
    pub terrain_elevation_m: Vec<f32>,
    /// Absorbed intra-pore moisture saturation in `[0.0, 1.0]` per cell.
    pub pore_moisture_0_1: Vec<f32>,
    /// Free standing liquid water sheet depth in millimetres (`>= 0.0`) per cell.
    pub puddle_depth_mm: Vec<f32>,
    /// Per-cell solar exposure `[0.0, 1.0]` governing post-storm differential drying speed.
    pub insolation_0_1: Vec<f32>,
    pub occluders: Vec<CanopyOccluderAabb>,
}

impl PluvialCanopyHydrology {
    #[must_use]
    pub fn new_flat(cols: usize, rows: usize, cell_size_m: f32) -> Self {
        let n = cols.max(1) * rows.max(1);
        Self {
            cols: cols.max(1),
            rows: rows.max(1),
            cell_size_m: cell_size_m.max(0.1),
            origin_xz: [
                -0.5 * (cols.max(1) as f32) * cell_size_m.max(0.1),
                -0.5 * (rows.max(1) as f32) * cell_size_m.max(0.1),
            ],
            terrain_elevation_m: vec![0.0; n],
            pore_moisture_0_1: vec![0.0; n],
            puddle_depth_mm: vec![0.0; n],
            insolation_0_1: vec![1.0; n],
            occluders: Vec::new(),
        }
    }

    #[must_use]
    pub fn cell_world_pos(&self, col: usize, row: usize) -> Vec3 {
        let idx = row * self.cols + col;
        let x = self.origin_xz[0] + (col as f32 + 0.5) * self.cell_size_m;
        let z = self.origin_xz[1] + (row as f32 + 0.5) * self.cell_size_m;
        Vec3::new(x, self.terrain_elevation_m[idx], z)
    }

    /// Returns `true` if `world_point` is sheltered from wind-sheared rain (`rain_incident_vel_mps`,
    /// where `y < 0` is falling downward) by any [`CanopyOccluderAabb`].
    #[must_use]
    pub fn is_in_rain_shadow(&self, world_point: Vec3, rain_incident_vel_mps: Vec3) -> bool {
        let up_toward_sky = (-rain_incident_vel_mps).normalize_or_zero();
        if up_toward_sky.y <= 1e-4 {
            return true;
        }
        self.occluders
            .iter()
            .any(|occ| occ.blocks_ray(world_point, up_toward_sky, 120.0))
    }

    /// Steps rainfall interception, pore absorption, topographic puddle sheet runoff, and Dalton
    /// wind-driven evaporation over `dt_seconds`.
    pub fn step_hydrology(
        &mut self,
        rain_rate_mm_hr: f32,
        rain_incident_vel_mps: Vec3,
        relative_humidity_0_1: f32,
        wind_speed_mps: f32,
        surface_porosity: f32,
        dt_seconds: f32,
    ) {
        let dt = dt_seconds.max(0.0);
        if dt <= 0.0 {
            return;
        }
        let rain_mm_per_s = rain_rate_mm_hr.max(0.0) / 3_600.0;
        let pore_capacity_mm = (surface_porosity.clamp(0.01, 0.95) * 2.5).max(0.05);
        // Dalton aerodynamic evaporation rate (`mm/s`): faster in dry, windy, sunlit spots!
        let sat_deficit = (1.0 - relative_humidity_0_1.clamp(0.0, 1.0)).max(0.0);
        let base_evap_mm_s = 0.0012 * sat_deficit * (1.0 + 0.35 * wind_speed_mps.max(0.0));

        // 1. Interception, pore wetting, and evaporation:
        for r in 0..self.rows {
            for c in 0..self.cols {
                let idx = r * self.cols + c;
                let wp = self.cell_world_pos(c, r);
                let sheltered =
                    rain_mm_per_s <= 0.0 || self.is_in_rain_shadow(wp, rain_incident_vel_mps);

                if !sheltered {
                    let added_mm = rain_mm_per_s * dt;
                    let room_in_pores_mm = (1.0 - self.pore_moisture_0_1[idx]) * pore_capacity_mm;
                    let absorbed_mm = added_mm.min(room_in_pores_mm);
                    self.pore_moisture_0_1[idx] = (self.pore_moisture_0_1[idx]
                        + absorbed_mm / pore_capacity_mm)
                        .clamp(0.0, 1.0);
                    self.puddle_depth_mm[idx] += (added_mm - absorbed_mm).max(0.0);
                }

                // Evaporation dries free standing water FIRST, then slowly desaturates internal pores (`hysteresis`!):
                let evap_mm = base_evap_mm_s * (0.35 + 0.65 * self.insolation_0_1[idx]) * dt;
                if self.puddle_depth_mm[idx] > 0.0 {
                    let rem = (evap_mm - self.puddle_depth_mm[idx]).max(0.0);
                    self.puddle_depth_mm[idx] = (self.puddle_depth_mm[idx] - evap_mm).max(0.0);
                    if rem > 0.0 {
                        self.pore_moisture_0_1[idx] = (self.pore_moisture_0_1[idx]
                            - (rem * 0.45) / pore_capacity_mm)
                            .max(0.0);
                    }
                } else {
                    self.pore_moisture_0_1[idx] = (self.pore_moisture_0_1[idx]
                        - (evap_mm * 0.45) / pore_capacity_mm)
                        .max(0.0);
                }
            }
        }

        // 2. Shallow-sheet free-surface `H = z_terrain + 0.001 * puddle_mm` diffusive runoff into low puddles:
        let mut next_puddle = self.puddle_depth_mm.clone();
        let flow_rate = (0.35 * dt / self.cell_size_m).clamp(0.0, 0.22);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let idx = r * self.cols + c;
                if self.puddle_depth_mm[idx] <= 0.05 {
                    continue;
                }
                let h_self = self.terrain_elevation_m[idx] + self.puddle_depth_mm[idx] * 1.0e-3;
                for (nc, nr) in [
                    (c.wrapping_sub(1), r),
                    (c + 1, r),
                    (c, r.wrapping_sub(1)),
                    (c, r + 1),
                ] {
                    if nc >= self.cols || nr >= self.rows {
                        continue;
                    }
                    let nidx = nr * self.cols + nc;
                    let h_nb = self.terrain_elevation_m[nidx] + self.puddle_depth_mm[nidx] * 1.0e-3;
                    if h_self > h_nb {
                        let head_diff_mm = (h_self - h_nb) * 1_000.0;
                        let transfer = (head_diff_mm * flow_rate).min(next_puddle[idx] * 0.24);
                        next_puddle[idx] -= transfer;
                        next_puddle[nidx] += transfer;
                    }
                }
            }
        }
        self.puddle_depth_mm = next_puddle;
    }

    /// Evaluates **Lekner–Dorfman (1988) porous internal-reflection wet darkening**, mirror puddle
    /// clearcoat, wet friction drop, and hydroplaning speed for `substance` at `(pore_sat, puddle_mm)`.
    #[must_use]
    pub fn evaluate_wet_appearance(
        substance: &PhysicalSubstance,
        pore_saturation_0_1: f32,
        standing_puddle_mm: f32,
    ) -> WetSurfaceAppearance {
        let sat = pore_saturation_0_1.clamp(0.0, 1.0);
        let puddle = standing_puddle_mm.max(0.0);
        let is_conductor = substance.extinction_k[0] > 0.5;

        // Lekner–Dorfman (1988) diffuse water–air internal reflection factor `r_int(n=1.333) = 0.668`:
        // Multiple scattering inside water-filled pores transforms dry albedo `A` into:
        // `A_wet = A * (1 - p_tir) / (1 - p_tir * A)` scaled by material open-pore `porosity`!
        let porosity_weight = if is_conductor {
            0.0
        } else {
            (substance.acoustic_porosity * 5.8).clamp(0.02, 1.0)
        };
        let p_tir = 0.668 * sat * porosity_weight;
        let mut rgb = substance.dielectric_albedo_rgb;
        for ch in &mut rgb {
            let a = ch.clamp(0.01, 0.99);
            let a_lekner = (a * (1.0 - p_tir)) / (1.0 - p_tir * a).max(0.05);
            *ch = a + (a_lekner - a) * sat;
        }

        let puddle_cover = (puddle / 2.0).clamp(0.0, 1.0);
        let base_rough = (substance.micro_roughness_um / 20.0).clamp(0.04, 0.95);
        let eff_rough =
            base_rough * (1.0 - 0.55 * sat) * (1.0 - 0.88 * puddle_cover) + 0.02 * puddle_cover;
        let clearcoat = (0.35 * sat * porosity_weight + 0.95 * puddle_cover).clamp(0.0, 1.0);
        let mu = substance.dry_friction_coeff * (1.0 - 0.22 * sat - 0.38 * puddle_cover).max(0.25);

        let hydro_mps = if puddle >= 1.5 {
            // Dynamic hydroplaning threshold (~24 m/s at 2 mm film, dropping slightly as film deepens):
            26.5 / (puddle / 1.5).powf(0.22)
        } else {
            f32::INFINITY
        };

        WetSurfaceAppearance {
            pore_saturation_0_1: sat,
            standing_puddle_mm: puddle,
            darkened_albedo_rgb: rgb,
            effective_roughness: eff_rough,
            clearcoat_water_film: clearcoat,
            effective_friction_mu: mu,
            hydroplaning_speed_mps: hydro_mps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canopy_rain_shadow_shelters_leeward_porch_darkens_porous_oak_and_pools_runoff_in_basin() {
        let mut hydro = PluvialCanopyHydrology::new_flat(5, 1, 1.0);
        // Dish depression at center cell `col = 2` (`y = -0.05 m`), raised porch slab at `col = 4` (`y = +0.03 m`):
        hydro.terrain_elevation_m[2] = -0.05;
        hydro.terrain_elevation_m[4] = 0.03;
        // Overhead porch roof covering `x in [1.1, 2.6]` (`col = 4` at `x = +2.0`, and wind blows +X so rain slants +X!):
        hydro.occluders.push(CanopyOccluderAabb {
            min: Vec3::new(1.2, 2.2, -1.0),
            max: Vec3::new(2.6, 2.5, 1.0),
        });

        // Vertical rain (`0, -8, 0`) keeps `col = 4` (`x = 2.0`) bone-dry under roof while wetting exposed cells (`0..=2`):
        for _ in 0..30 {
            hydro.step_hydrology(72.0, Vec3::new(0.0, -8.0, 0.0), 0.85, 2.0, 0.12, 10.0);
        }
        assert_eq!(hydro.pore_moisture_0_1[4], 0.0);
        assert_eq!(hydro.puddle_depth_mm[4], 0.0);
        // Basin cell `col = 2` accumulated deeper runoff puddle than higher neighbor `col = 1`!
        assert!(hydro.puddle_depth_mm[2] > hydro.puddle_depth_mm[1] + 0.5);

        // Lekner–Dorfman porous wet darkening: Seasoned Oak darkens strongly when wet; Steel does NOT darken!
        let dry_oak = PluvialCanopyHydrology::evaluate_wet_appearance(
            &PhysicalSubstance::SEASONED_OAK,
            0.0,
            0.0,
        );
        let wet_oak = PluvialCanopyHydrology::evaluate_wet_appearance(
            &PhysicalSubstance::SEASONED_OAK,
            1.0,
            2.5,
        );
        assert!(wet_oak.darkened_albedo_rgb[0] < dry_oak.darkened_albedo_rgb[0] * 0.65);
        assert!(wet_oak.hydroplaning_speed_mps < 30.0);

        let dry_steel = PluvialCanopyHydrology::evaluate_wet_appearance(
            &PhysicalSubstance::STRUCTURAL_STEEL,
            0.0,
            0.0,
        );
        let wet_steel = PluvialCanopyHydrology::evaluate_wet_appearance(
            &PhysicalSubstance::STRUCTURAL_STEEL,
            1.0,
            2.0,
        );
        assert!((wet_steel.darkened_albedo_rgb[0] - dry_steel.darkened_albedo_rgb[0]).abs() < 1e-4);
    }
}
