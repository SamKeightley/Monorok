//! Live Hydraulic Stream-Power Erosion, Alluvial Deposition & Talus Repose Field (`SPEC.md PHY-021`, `REN-M12`).
//!
//! Evolves heightfields at runtime under rainfall (`WeatherMode`), carving gullies into soft silt
//! while hard bedrock (`basalt` spires) resists erosion, depositing alluvial sediment in basins,
//! and slumping over-steepened slopes down to their static friction angle of repose `tan(theta_r) = mu_s`.

/// Summary & Dual-Signifiers from a geomorphic erosion step (`PHY-021`, `REN-M12`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErosionStepReport {
    pub total_eroded_volume_m3: f32,
    pub total_deposited_volume_m3: f32,
    pub talus_slump_events: u32,
    pub peak_runoff_depth_m: f32,
    pub rumble_audio_gain_01: f32,
}

/// 2D shallow-water hydraulic & talus-slump terrain solver (`PHY-021`).
#[derive(Clone, Debug)]
pub struct GeomorphicErosionField {
    pub cols: usize,
    pub rows: usize,
    pub cell_size_m: f32,
    pub heights_m: Vec<f32>,
    pub water_depth_m: Vec<f32>,
    pub suspended_sediment_m: Vec<f32>,
    /// Lithology hardness in `[0.08, 1.0]` (`0.12` = loose alluvial silt, `0.98` = columnar basalt).
    pub bedrock_hardness_01: Vec<f32>,
    /// Tangent of angle of repose (`tan(33 deg) ~ 0.65` for scree/talus).
    pub talus_repose_slope: f32,
}

impl GeomorphicErosionField {
    #[must_use]
    pub fn new(cols: usize, rows: usize, cell_size_m: f32, initial_heights_m: Vec<f32>) -> Self {
        let n = cols.max(2) * rows.max(2);
        let mut heights_m = initial_heights_m;
        heights_m.resize(n, 0.0);
        Self {
            cols: cols.max(2),
            rows: rows.max(2),
            cell_size_m: cell_size_m.max(0.1),
            heights_m,
            water_depth_m: vec![0.0; n],
            suspended_sediment_m: vec![0.0; n],
            bedrock_hardness_01: vec![0.20; n],
            talus_repose_slope: 0.65,
        }
    }

    #[inline]
    #[must_use]
    pub fn idx(&self, x: usize, z: usize) -> usize {
        z * self.cols + x
    }

    pub fn set_hardness_disc(&mut self, cx: usize, cz: usize, radius_cells: usize, hardness: f32) {
        let h_clamped = hardness.clamp(0.05, 1.0);
        let r2 = (radius_cells * radius_cells) as isize;
        for z in 0..self.rows {
            for x in 0..self.cols {
                let dx = x as isize - cx as isize;
                let dz = z as isize - cz as isize;
                if dx * dx + dz * dz <= r2 {
                    let i = self.idx(x, z);
                    self.bedrock_hardness_01[i] = h_clamped;
                }
            }
        }
    }

    /// Steps rainfall accumulation, steepest-descent hydraulic stream-power erosion/deposition,
    /// and angle-of-repose talus slumping while conserving mass across interior cells.
    pub fn step_storm_erosion(&mut self, rainfall_rate_m_s: f32, dt_sec: f32) -> ErosionStepReport {
        let dt = dt_sec.clamp(0.001, 1.0);
        let n = self.cols * self.rows;
        for w in &mut self.water_depth_m {
            *w = (*w + rainfall_rate_m_s.max(0.0) * dt) * 0.96;
        }

        let mut next_water = self.water_depth_m.clone();
        let mut next_sed = self.suspended_sediment_m.clone();
        let mut delta_h = vec![0.0_f32; n];
        let mut eroded_vol = 0.0_f32;
        let mut deposited_vol = 0.0_f32;
        let cell_area = self.cell_size_m * self.cell_size_m;

        for z in 1..(self.rows - 1) {
            for x in 1..(self.cols - 1) {
                let i = self.idx(x, z);
                let surf_i = self.heights_m[i] + self.water_depth_m[i];
                let neighbors = [
                    self.idx(x - 1, z),
                    self.idx(x + 1, z),
                    self.idx(x, z - 1),
                    self.idx(x, z + 1),
                ];
                let mut steepest_j = None;
                let mut max_drop = 0.0_f32;
                for &j in &neighbors {
                    let drop = surf_i - (self.heights_m[j] + self.water_depth_m[j]);
                    if drop > max_drop {
                        max_drop = drop;
                        steepest_j = Some(j);
                    }
                }

                if let Some(j) = steepest_j {
                    let slope = max_drop / self.cell_size_m;
                    let flow = (self.water_depth_m[i] * (slope * 2.5).min(0.85))
                        .min(self.water_depth_m[i]);
                    next_water[i] -= flow;
                    next_water[j] += flow;

                    // Stream-power sediment transport capacity `C = K_c * flow * slope`:
                    let capacity = 0.85 * flow * slope;
                    let cur_sed = self.suspended_sediment_m[i];
                    if capacity > cur_sed {
                        let erodibility = (1.02 - self.bedrock_hardness_01[i]).clamp(0.02, 0.98);
                        let scour =
                            ((capacity - cur_sed) * erodibility * 0.45).min(max_drop * 0.35);
                        delta_h[i] -= scour;
                        next_sed[i] += scour;
                        eroded_vol += scour * cell_area;
                    } else {
                        let deposit = (cur_sed - capacity) * 0.40;
                        delta_h[i] += deposit;
                        next_sed[i] -= deposit;
                        deposited_vol += deposit * cell_area;
                    }

                    let advected_sed = (next_sed[i].max(0.0)) * 0.65;
                    next_sed[i] -= advected_sed;
                    next_sed[j] += advected_sed;
                } else if self.suspended_sediment_m[i] > 1.0e-5 {
                    // Topographic basin: settle suspended alluvial sediment!
                    let settle = self.suspended_sediment_m[i] * 0.55;
                    delta_h[i] += settle;
                    next_sed[i] -= settle;
                    deposited_vol += settle * cell_area;
                }
            }
        }

        for i in 0..n {
            self.heights_m[i] += delta_h[i];
            self.water_depth_m[i] = next_water[i].max(0.0);
            self.suspended_sediment_m[i] = next_sed[i].max(0.0);
        }

        // Angle-of-repose talus slumping (`|dh| / dx > talus_repose_slope` on unconsolidated material):
        let talus_events = self.step_talus_repose();
        let peak_water = self.water_depth_m.iter().copied().fold(0.0_f32, f32::max);

        ErosionStepReport {
            total_eroded_volume_m3: eroded_vol,
            total_deposited_volume_m3: deposited_vol,
            talus_slump_events: talus_events,
            peak_runoff_depth_m: peak_water,
            rumble_audio_gain_01: ((talus_events as f32) * 0.08 + eroded_vol * 0.2).clamp(0.0, 1.0),
        }
    }

    fn step_talus_repose(&mut self) -> u32 {
        let n = self.cols * self.rows;
        let max_dh = self.talus_repose_slope * self.cell_size_m;
        let mut talus_events = 0u32;
        let mut slump_dh = vec![0.0_f32; n];
        for z in 1..(self.rows - 1) {
            for x in 1..(self.cols - 1) {
                let i = self.idx(x, z);
                if self.bedrock_hardness_01[i] > 0.75 {
                    continue;
                }
                for j in [self.idx(x + 1, z), self.idx(x, z + 1)] {
                    if self.bedrock_hardness_01[j] > 0.75 {
                        continue;
                    }
                    let diff = self.heights_m[i] - self.heights_m[j];
                    if diff.abs() > max_dh {
                        let excess = (diff.abs() - max_dh) * 0.25;
                        let signed = excess.copysign(diff);
                        slump_dh[i] -= signed;
                        slump_dh[j] += signed;
                        talus_events += 1;
                    }
                }
            }
        }
        for i in 0..n {
            self.heights_m[i] += slump_dh[i];
        }
        talus_events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storm_erosion_carves_soft_silt_spares_hard_basalt_and_slumps_talus() {
        let cols = 16usize;
        let rows = 16usize;
        let mut h = vec![0.0_f32; cols * rows];
        for z in 0..rows {
            for x in 0..cols {
                // Tilted hillside sloping down along +Z, plus an over-steep silt cliff at (3, 3):
                h[z * cols + x] = (15 - z) as f32 * 0.45;
            }
        }
        h[3 * cols + 3] += 4.0; // Steep unconsolidated silt spike -> triggers talus slump!

        let mut field = GeomorphicErosionField::new(cols, rows, 1.0, h.clone());
        // Hard volcanic basalt cap at (10, 8), soft alluvial silt at (5, 8):
        field.set_hardness_disc(10, 8, 2, 0.97);
        field.set_hardness_disc(5, 8, 2, 0.10);

        let init_basalt = field.heights_m[field.idx(10, 8)];
        let init_silt = field.heights_m[field.idx(5, 8)];

        let mut total_eroded = 0.0_f32;
        let mut total_slumps = 0u32;
        for _ in 0..24 {
            let rep = field.step_storm_erosion(0.18, 0.1);
            total_eroded += rep.total_eroded_volume_m3;
            total_slumps += rep.talus_slump_events;
        }

        let loss_basalt = (init_basalt - field.heights_m[field.idx(10, 8)]).max(0.0);
        let loss_silt = (init_silt - field.heights_m[field.idx(5, 8)]).max(0.0);
        assert!(total_eroded > 0.2);
        assert!(total_slumps > 0);
        // Soft silt erodes > 5x more deeply than resistant basalt spire!
        assert!(
            loss_silt > loss_basalt * 5.0,
            "silt={loss_silt} basalt={loss_basalt}"
        );
    }
}
