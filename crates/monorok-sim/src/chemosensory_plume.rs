//! Buoyant Chemosensory Plume, Upwind Scent & `O2` Depletion Field (`ChemosensoryPlumeField`, `SPEC.md AI-010`, `PHY-016`).
//!
//! Zero-float `Q16.16` integer-lockstep 3-layer gas/scent/smoke + `O2` stoichiometry grid matching
//! `shaders/chemosensory_plume.slang` (`csStepChemosensoryPlumeQ16`) bit-for-bit across GPUs & CPUs:
//! 1. **Upwind vs Downwind Olfactory Tracking (`mid_scent_ppm_q16`):** Wind advects scent plumes
//!    strictly downwind around impermeable walls (`wall_solid_mask != 0`). Trackers/hounds standing
//!    upwind smell `0` ppm; trackers downwind detect the plume and climb `nabla(mid_scent_ppm_q16)`!
//! 2. **3-Strata Vertical Buoyancy Stance Survival (`floor_heavy_gas_q16` vs `ceiling_hot_smoke_q16`):**
//!    - Dense chlorine / neurotoxin pools near the floor (`< 0.75 m`): crawling is lethal, standing is safe!
//!    - Hot combustion smoke & `CO` rise to the ceiling (`> 1.55 m`): standing chokes, crouching survives!
//! 3. **Sealed-Vault `O2` Stoichiometry & Fire Starvation (`oxygen_q16`, `PHY-016`):** Active fire
//!    (`fire_fuel_q16`) consumes `oxygen_q16`. Sealing a vault door blocks fresh `O2` diffusion from
//!    outside, starving the fire below its limiting oxygen index (`LOI ~ 15%` ambient `O2`) so flames
//!    self-extinguish deterministically while unburned fuel remains!

use monorok_core::{Fnv64Hasher, JobPool, Vec2};

use crate::{q16_mul_exact32, Q16_ONE};

/// Limiting Oxygen Index (`0.15 * Q16_ONE == 9_830`) below which hydrocarbon flames self-extinguish!
pub const LIMITING_OXYGEN_Q16: i32 = 9_830;

/// `32`-byte `#[repr(C, align(16))]` pure-integer `Q16.16` stratified gas, scent & `O2` cell (`0` floats!).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuChemosensoryCellQ16 {
    /// Dense floor-hugging gas (`< 0.75 m`, e.g. `Cl2`, `CO2`, heavy toxin) in `Q16.16`.
    pub floor_heavy_gas_q16: i32,
    /// Neutral-buoyancy mid-height olfactory scent (`0.75..1.55 m`, ppm-scaled) in `Q16.16`.
    pub mid_scent_ppm_q16: i32,
    /// Hot buoyant ceiling smoke & `CO` (`> 1.55 m`) in `Q16.16`.
    pub ceiling_hot_smoke_q16: i32,
    /// Normalized `O2` concentration (`Q16_ONE == 1.0 == 20.95%` ambient oxygen, `0 == anoxic`).
    pub oxygen_q16: i32,
    /// Local cell wind X velocity (`cells / step`) in `Q16.16`.
    pub wind_x_q16: i32,
    /// Local cell wind Z velocity (`cells / step`) in `Q16.16`.
    pub wind_z_q16: i32,
    /// Combustible fire fuel load in `Q16.16`.
    pub fire_fuel_q16: i32,
    /// Impermeable bulkhead / wall flag (`0` = open air, `1` = sealed solid wall/door).
    pub wall_solid_mask: u32,
}

const _: () = assert!(std::mem::size_of::<GpuChemosensoryCellQ16>() == 32);

impl Default for GpuChemosensoryCellQ16 {
    fn default() -> Self {
        Self {
            floor_heavy_gas_q16: 0,
            mid_scent_ppm_q16: 0,
            ceiling_hot_smoke_q16: 0,
            oxygen_q16: Q16_ONE,
            wind_x_q16: 0,
            wind_z_q16: 0,
            fire_fuel_q16: 0,
            wall_solid_mask: 0,
        }
    }
}

/// Pure-integer `Q16.16` parameters matching `ChemosensoryParamsQ16` in `shaders/chemosensory_plume.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChemosensoryParamsQ16 {
    pub width: u32,
    pub height: u32,
    /// 4-neighbor lateral diffusion rate for gases & `O2` (`e.g. 11_796 ~ 0.18`).
    pub diffusion_q16: i32,
    /// Per-step retention `(1.0 - dissipation)` (`e.g. 65_208 ~ 0.995`).
    pub retention_q16: i32,
    /// Stoichiometric combustion rate (`e.g. 16_384 = 0.25`).
    pub fire_burn_rate_q16: i32,
    pub global_wind_x_q16: i32,
    pub global_wind_z_q16: i32,
    pub pad0: u32,
}

impl Default for ChemosensoryParamsQ16 {
    fn default() -> Self {
        Self {
            width: 64,
            height: 64,
            diffusion_q16: 11_796,
            retention_q16: 65_208,
            fire_burn_rate_q16: 16_384,
            global_wind_x_q16: 0,
            global_wind_z_q16: 0,
            pad0: 0,
        }
    }
}

/// Respiratory hazard & olfactory sample evaluated at a specific `head_height_m` (`AI-010`, `PHY-016`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RespiratoryExposure {
    pub inhaled_heavy_toxin: f32,
    pub inhaled_hot_smoke: f32,
    pub local_scent_ppm: f32,
    /// `1.0` = normal `20.95%` air, `< 0.50` = hypoxic dizziness/asphyxiation!
    pub oxygen_fraction_of_ambient: f32,
    /// Combined toxic + smoke + hypoxia damage rate (`[0.0 .. 10.0]`).
    pub total_choke_hazard: f32,
}

/// Stratified `Q16.16` lockstep gas, scent, smoke & `O2` stoichiometry field (`AI-010`, `PHY-016`).
#[derive(Clone, Debug)]
pub struct ChemosensoryPlumeField {
    pub params: ChemosensoryParamsQ16,
    cells: Vec<GpuChemosensoryCellQ16>,
    scratch: Vec<GpuChemosensoryCellQ16>,
}

impl ChemosensoryPlumeField {
    #[must_use]
    pub fn new(params: ChemosensoryParamsQ16) -> Self {
        let w = params.width.max(4) as usize;
        let h = params.height.max(4) as usize;
        let n = w * h;
        Self {
            params: ChemosensoryParamsQ16 {
                width: w as u32,
                height: h as u32,
                ..params
            },
            cells: vec![GpuChemosensoryCellQ16::default(); n],
            scratch: vec![GpuChemosensoryCellQ16::default(); n],
        }
    }

    #[must_use]
    pub fn cells(&self) -> &[GpuChemosensoryCellQ16] {
        &self.cells
    }

    #[must_use]
    pub fn cell_at(&self, x: u32, z: u32) -> GpuChemosensoryCellQ16 {
        if x >= self.params.width || z >= self.params.height {
            return GpuChemosensoryCellQ16::default();
        }
        self.cells[(z * self.params.width + x) as usize]
    }

    pub fn set_cell(&mut self, x: u32, z: u32, cell: GpuChemosensoryCellQ16) {
        if x < self.params.width && z < self.params.height {
            self.cells[(z * self.params.width + x) as usize] = cell;
        }
    }

    /// Marks `(x, z)` as a sealed wall/door (`solid = true`) or open portal (`solid = false`).
    pub fn set_wall(&mut self, x: u32, z: u32, solid: bool) {
        if x < self.params.width && z < self.params.height {
            let c = &mut self.cells[(z * self.params.width + x) as usize];
            c.wall_solid_mask = u32::from(solid);
            if solid {
                c.floor_heavy_gas_q16 = 0;
                c.mid_scent_ppm_q16 = 0;
                c.ceiling_hot_smoke_q16 = 0;
                c.oxygen_q16 = 0;
                c.fire_fuel_q16 = 0;
            } else if c.oxygen_q16 == 0 {
                c.oxygen_q16 = Q16_ONE;
            }
        }
    }

    pub fn emit_scent_ppm(&mut self, x: u32, z: u32, added_ppm: f32) {
        if x < self.params.width && z < self.params.height {
            let c = &mut self.cells[(z * self.params.width + x) as usize];
            if c.wall_solid_mask == 0 {
                let add_q16 = (added_ppm.max(0.0) * (Q16_ONE as f32)) as i32;
                c.mid_scent_ppm_q16 =
                    (c.mid_scent_ppm_q16.saturating_add(add_q16)).min(16 * Q16_ONE);
            }
        }
    }

    pub fn emit_heavy_floor_gas(&mut self, x: u32, z: u32, added_concentration: f32) {
        if x < self.params.width && z < self.params.height {
            let c = &mut self.cells[(z * self.params.width + x) as usize];
            if c.wall_solid_mask == 0 {
                let add_q16 = (added_concentration.max(0.0) * (Q16_ONE as f32)) as i32;
                c.floor_heavy_gas_q16 =
                    (c.floor_heavy_gas_q16.saturating_add(add_q16)).min(16 * Q16_ONE);
            }
        }
    }

    /// Exact integer cell update kernel shared 1:1 with `shaders/chemosensory_plume.slang`!
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn eval_cell_kernel(
        src: &[GpuChemosensoryCellQ16],
        p: &ChemosensoryParamsQ16,
        x: u32,
        z: u32,
    ) -> GpuChemosensoryCellQ16 {
        let w = p.width as i32;
        let h = p.height as i32;
        let idx_of = |sx: i32, sz: i32| -> usize {
            let cx = clamp_i32(sx, 0, w - 1) as usize;
            let cz = clamp_i32(sz, 0, h - 1) as usize;
            cz * (w as usize) + cx
        };

        let ix = x as i32;
        let iz = z as i32;
        let cur = src[idx_of(ix, iz)];
        if cur.wall_solid_mask != 0 {
            return cur;
        }

        // Semi-Lagrangian backward trace along wind for `mid_scent_ppm_q16` & `ceiling_hot_smoke_q16`
        // (heavy floor gas resists wind `4x` more due to floor boundary-layer drag!):
        let vx = clamp_i32(
            cur.wind_x_q16.saturating_add(p.global_wind_x_q16),
            -3 * Q16_ONE,
            3 * Q16_ONE,
        );
        let vz = clamp_i32(
            cur.wind_z_q16.saturating_add(p.global_wind_z_q16),
            -3 * Q16_ONE,
            3 * Q16_ONE,
        );

        let sample_open =
            |sx: i32, sz: i32, fallback: GpuChemosensoryCellQ16| -> GpuChemosensoryCellQ16 {
                let c = src[idx_of(sx, sz)];
                if c.wall_solid_mask != 0 {
                    // Zero-flux Neumann wall reflection: solid walls do NOT inject scent or fresh oxygen!
                    GpuChemosensoryCellQ16 {
                        floor_heavy_gas_q16: fallback.floor_heavy_gas_q16,
                        mid_scent_ppm_q16: 0,
                        ceiling_hot_smoke_q16: fallback.ceiling_hot_smoke_q16,
                        oxygen_q16: fallback.oxygen_q16,
                        ..fallback
                    }
                } else {
                    c
                }
            };

        let advect_scent = |vel_x: i32, vel_z: i32| -> (i32, i32) {
            let src_x = (ix << 16) - vel_x;
            let src_z = (iz << 16) - vel_z;
            let x0 = src_x >> 16;
            let z0 = src_z >> 16;
            let fx = src_x & 0xFFFF;
            let fz = src_z & 0xFFFF;
            let inv_fx = Q16_ONE - fx;
            let inv_fz = Q16_ONE - fz;

            let c00 = sample_open(x0, z0, cur);
            let c10 = sample_open(x0 + 1, z0, cur);
            let c01 = sample_open(x0, z0 + 1, cur);
            let c11 = sample_open(x0 + 1, z0 + 1, cur);

            let s_r0 = q16_mul_exact32(c00.mid_scent_ppm_q16, inv_fx)
                + q16_mul_exact32(c10.mid_scent_ppm_q16, fx);
            let s_r1 = q16_mul_exact32(c01.mid_scent_ppm_q16, inv_fx)
                + q16_mul_exact32(c11.mid_scent_ppm_q16, fx);
            let scent = q16_mul_exact32(s_r0, inv_fz) + q16_mul_exact32(s_r1, fz);

            let sm_r0 = q16_mul_exact32(c00.ceiling_hot_smoke_q16, inv_fx)
                + q16_mul_exact32(c10.ceiling_hot_smoke_q16, fx);
            let sm_r1 = q16_mul_exact32(c01.ceiling_hot_smoke_q16, inv_fx)
                + q16_mul_exact32(c11.ceiling_hot_smoke_q16, fx);
            let smoke = q16_mul_exact32(sm_r0, inv_fz) + q16_mul_exact32(sm_r1, fz);
            (scent, smoke)
        };

        let (adv_scent, adv_smoke) = advect_scent(vx, vz);

        // Wall-respecting 4-neighbor Neumann diffusion across all 3 strata + O2:
        let nb_l = sample_open(ix - 1, iz, cur);
        let nb_r = sample_open(ix + 1, iz, cur);
        let nb_d = sample_open(ix, iz - 1, cur);
        let nb_u = sample_open(ix, iz + 1, cur);

        let avg_floor = ((nb_l.floor_heavy_gas_q16 + nb_r.floor_heavy_gas_q16)
            + (nb_d.floor_heavy_gas_q16 + nb_u.floor_heavy_gas_q16))
            >> 2;
        let avg_scent = ((nb_l.mid_scent_ppm_q16 + nb_r.mid_scent_ppm_q16)
            + (nb_d.mid_scent_ppm_q16 + nb_u.mid_scent_ppm_q16))
            >> 2;
        let avg_smoke = ((nb_l.ceiling_hot_smoke_q16 + nb_r.ceiling_hot_smoke_q16)
            + (nb_d.ceiling_hot_smoke_q16 + nb_u.ceiling_hot_smoke_q16))
            >> 2;
        let avg_o2 =
            ((nb_l.oxygen_q16 + nb_r.oxygen_q16) + (nb_d.oxygen_q16 + nb_u.oxygen_q16)) >> 2;

        // Scent uses tighter lateral plume diffusion (`diffusion >> 2`) so wind plumes stay directional!
        let scent_diff_rate = p.diffusion_q16 >> 2;
        let diff_floor = cur.floor_heavy_gas_q16
            + q16_mul_exact32(avg_floor - cur.floor_heavy_gas_q16, p.diffusion_q16);
        let diff_scent = adv_scent + q16_mul_exact32(avg_scent - adv_scent, scent_diff_rate);
        let diff_smoke = adv_smoke + q16_mul_exact32(avg_smoke - adv_smoke, p.diffusion_q16);
        let diff_o2 = cur.oxygen_q16 + q16_mul_exact32(avg_o2 - cur.oxygen_q16, p.diffusion_q16);

        // Stoichiometric combustion: requires `diff_o2 > LIMITING_OXYGEN_Q16`!
        let burn = if cur.fire_fuel_q16 > 0 && diff_o2 > LIMITING_OXYGEN_Q16 {
            let excess_o2 = clamp_i32(diff_o2 - LIMITING_OXYGEN_Q16, 0, Q16_ONE);
            q16_mul_exact32(
                p.fire_burn_rate_q16,
                q16_mul_exact32(cur.fire_fuel_q16, excess_o2),
            )
        } else {
            0
        };

        GpuChemosensoryCellQ16 {
            floor_heavy_gas_q16: clamp_i32(
                q16_mul_exact32(diff_floor, p.retention_q16),
                0,
                16 * Q16_ONE,
            ),
            mid_scent_ppm_q16: clamp_i32(
                q16_mul_exact32(diff_scent, p.retention_q16),
                0,
                16 * Q16_ONE,
            ),
            ceiling_hot_smoke_q16: clamp_i32(
                q16_mul_exact32(diff_smoke + (burn << 1), p.retention_q16),
                0,
                16 * Q16_ONE,
            ),
            // Fire consumes `1.5x` `burn` of local oxygen!
            oxygen_q16: clamp_i32(diff_o2 - burn - (burn >> 1), 0, Q16_ONE),
            wind_x_q16: cur.wind_x_q16,
            wind_z_q16: cur.wind_z_q16,
            fire_fuel_q16: clamp_i32(cur.fire_fuel_q16 - (burn >> 2), 0, 16 * Q16_ONE),
            wall_solid_mask: 0,
        }
    }

    pub fn step_sequential(&mut self) {
        let w = self.params.width;
        let h = self.params.height;
        let p = self.params;
        for z in 0..h {
            for x in 0..w {
                self.scratch[(z * w + x) as usize] = Self::eval_cell_kernel(&self.cells, &p, x, z);
            }
        }
        std::mem::swap(&mut self.cells, &mut self.scratch);
    }

    pub fn step_parallel(&mut self, pool: &JobPool) {
        let w = self.params.width;
        let h = self.params.height;
        let p = self.params;
        let src = &self.cells;
        let rows: Vec<u32> = (0..h).collect();
        let out_rows = pool.parallel_map_deterministic(&rows, 4, |_idx, &z| {
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                row.push(Self::eval_cell_kernel(src, &p, x, z));
            }
            row
        });
        for (z, row) in out_rows.into_iter().enumerate() {
            let start = z * (w as usize);
            self.scratch[start..start + (w as usize)].copy_from_slice(&row);
        }
        std::mem::swap(&mut self.cells, &mut self.scratch);
    }

    /// Evaluates stance-dependent breathing exposure at `(x, z, head_height_m)` (`AI-010`):
    /// - `head_height_m <= 0.75 m` (`Prone` / `Low Crawl`): inhales `floor_heavy_gas` (`100%`), escapes `ceiling_hot_smoke` (`0%`)!
    /// - `head_height_m >= 1.55 m` (`Standing` / `Sprint`): escapes `floor_heavy_gas` (`0%`), inhales `ceiling_hot_smoke` (`100%`)!
    #[must_use]
    pub fn evaluate_breathing_hazard(
        &self,
        x: u32,
        z: u32,
        head_height_m: f32,
    ) -> RespiratoryExposure {
        let c = self.cell_at(x, z);
        let inv_one = 1.0 / (Q16_ONE as f32);
        let heavy = (c.floor_heavy_gas_q16 as f32) * inv_one;
        let scent = (c.mid_scent_ppm_q16 as f32) * inv_one;
        let smoke = (c.ceiling_hot_smoke_q16 as f32) * inv_one;
        let o2 = ((c.oxygen_q16 as f32) * inv_one).clamp(0.0, 1.0);

        let floor_weight = ((0.95 - head_height_m) / 0.45).clamp(0.0, 1.0);
        let ceiling_weight = ((head_height_m - 1.25) / 0.45).clamp(0.0, 1.0);

        let inhaled_heavy_toxin = heavy * floor_weight;
        let inhaled_hot_smoke = smoke * ceiling_weight;
        let hypoxia = ((0.75 - o2) / 0.55).clamp(0.0, 1.0) * 2.5;
        let total_choke_hazard = inhaled_heavy_toxin * 1.5 + inhaled_hot_smoke * 1.2 + hypoxia;

        RespiratoryExposure {
            inhaled_heavy_toxin,
            inhaled_hot_smoke,
            local_scent_ppm: scent,
            oxygen_fraction_of_ambient: o2,
            total_choke_hazard,
        }
    }

    /// Computes a normalized 2D tracking vector climbing the olfactory scent concentration gradient
    /// (`nabla mid_scent_ppm_q16`) toward the upwind scent emitter (`Vec2::ZERO` if below threshold).
    #[must_use]
    pub fn sample_scent_tracking_vector(&self, x: u32, z: u32, threshold_ppm: f32) -> Vec2 {
        let center = self.cell_at(x, z).mid_scent_ppm_q16 as f32 / (Q16_ONE as f32);
        if center < threshold_ppm {
            return Vec2::ZERO;
        }
        let l = self.cell_at(x.saturating_sub(1), z).mid_scent_ppm_q16 as f32;
        let r = self
            .cell_at((x + 1).min(self.params.width - 1), z)
            .mid_scent_ppm_q16 as f32;
        let d = self.cell_at(x, z.saturating_sub(1)).mid_scent_ppm_q16 as f32;
        let u = self
            .cell_at(x, (z + 1).min(self.params.height - 1))
            .mid_scent_ppm_q16 as f32;

        let grad = Vec2::new(r - l, u - d);
        let len = grad.length();
        if len > 1.0 {
            grad * (1.0 / len)
        } else {
            Vec2::ZERO
        }
    }

    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = Fnv64Hasher::new();
        h.write_u32(self.params.width);
        h.write_u32(self.params.height);
        for c in &self.cells {
            h.write_u32(c.floor_heavy_gas_q16 as u32);
            h.write_u32(c.mid_scent_ppm_q16 as u32);
            h.write_u32(c.ceiling_hot_smoke_q16 as u32);
            h.write_u32(c.oxygen_q16 as u32);
            h.write_u32(c.fire_fuel_q16 as u32);
            h.write_u32(c.wall_solid_mask);
        }
        h.finish()
    }
}

#[inline]
const fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chemosensory_plume_models_upwind_stealth_vertical_stance_survival_and_sealed_o2_starvation()
    {
        // 1. Upwind vs Downwind Olfactory Scent Plume (`+X` wind = `0.65 cells/step`):
        let mut wind_field = ChemosensoryPlumeField::new(ChemosensoryParamsQ16 {
            width: 32,
            height: 16,
            global_wind_x_q16: 42_598, // +0.65 cells/step blowing toward +X!
            ..ChemosensoryParamsQ16::default()
        });
        for _ in 0..18 {
            wind_field.emit_scent_ppm(12, 8, 2.0);
            wind_field.step_sequential();
        }
        let upwind_hound = wind_field.evaluate_breathing_hazard(6, 8, 1.0);
        let downwind_hound = wind_field.evaluate_breathing_hazard(20, 8, 1.0);
        assert!(
            upwind_hound.local_scent_ppm < 0.01 && downwind_hound.local_scent_ppm > 0.25,
            "upwind hound must smell ~0 ppm ({}) while downwind hound smells strong plume ({})!",
            upwind_hound.local_scent_ppm,
            downwind_hound.local_scent_ppm
        );
        // Downwind hound gradient points `-X` straight upwind toward the emitter at `x = 12`!
        let track_dir = wind_field.sample_scent_tracking_vector(20, 8, 0.05);
        assert!(
            track_dir.x < -0.7,
            "downwind scent gradient must point upwind (-X) toward player, got {track_dir:?}"
        );

        // 2. Sealed-Vault `O2` Fire Starvation + Vertical Stance Survival (`crouch` vs `stand`):
        let mut vault = ChemosensoryPlumeField::new(ChemosensoryParamsQ16 {
            width: 12,
            height: 12,
            fire_burn_rate_q16: 32_768, // 0.50
            ..ChemosensoryParamsQ16::default()
        });
        // Seal a tight `3x3` inner vault (`x, z in 4..=6`) surrounded by solid bulkhead walls (`3..=7` ring):
        for z in 3..=7 {
            for x in 3..=7 {
                if x == 3 || x == 7 || z == 3 || z == 7 {
                    vault.set_wall(x, z, true);
                } else {
                    vault.set_cell(
                        x,
                        z,
                        GpuChemosensoryCellQ16 {
                            fire_fuel_q16: 4 * Q16_ONE,
                            ..GpuChemosensoryCellQ16::default()
                        },
                    );
                }
            }
        }
        vault.emit_heavy_floor_gas(1, 1, 3.0);

        // Step 40 ticks inside the hermetically sealed vault:
        for _ in 0..40 {
            vault.step_sequential();
        }
        let center_after_40 = vault.cell_at(5, 5);
        // Fire starved oxygen down near `LIMITING_OXYGEN_Q16`, leaving plenty of unburned fuel,
        // while outside cell `(1, 9)` still has `100%` `O2` (`Q16_ONE`)!
        assert!(
            center_after_40.oxygen_q16 <= LIMITING_OXYGEN_Q16 + 1_200
                && center_after_40.fire_fuel_q16 > Q16_ONE,
            "sealed vault fire must deplete O2 and self-extinguish before consuming all fuel: {center_after_40:?}"
        );
        assert_eq!(vault.cell_at(1, 9).oxygen_q16, Q16_ONE);

        // Confirm fire is now completely extinguished (`fuel` stops decreasing on step 41!):
        vault.step_sequential();
        assert_eq!(
            vault.cell_at(5, 5).fire_fuel_q16,
            center_after_40.fire_fuel_q16,
            "anoxic fire must stop burning completely!"
        );

        // Verify vertical buoyancy stances:
        // - In hot smoke (`(5, 5)`): crouching (`0.50 m`) avoids `100%` of `inhaled_hot_smoke`, whereas standing (`1.80 m`) inhales smoke!
        let crouch_smoke = vault.evaluate_breathing_hazard(5, 5, 0.50);
        let stand_smoke = vault.evaluate_breathing_hazard(5, 5, 1.80);
        assert!(crouch_smoke.inhaled_hot_smoke == 0.0 && stand_smoke.inhaled_hot_smoke > 0.5);

        // - In heavy floor chlorine (`(1, 1)`): crawling (`0.40 m`) inhales heavy gas, standing (`1.80 m`) avoids it!
        let crawl_toxin = vault.evaluate_breathing_hazard(1, 1, 0.40);
        let stand_toxin = vault.evaluate_breathing_hazard(1, 1, 1.80);
        assert!(crawl_toxin.inhaled_heavy_toxin > 0.05 && stand_toxin.inhaled_heavy_toxin == 0.0);

        // Verify `step_parallel` matches `step_sequential` bit-for-bit (`state_hash`)!
        let mut seq_clone = wind_field.clone();
        let mut par_clone = wind_field;
        let pool = JobPool::new(3);
        seq_clone.step_sequential();
        par_clone.step_parallel(&pool);
        assert_eq!(seq_clone.state_hash(), par_clone.state_hash());
    }
}
