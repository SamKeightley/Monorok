//! Thermodynamic-Structural-Optical Continuum (`EntropySHARC`, `SPEC.md PHY-011`, `REN-H11`).
//!
//! Couples a `65,536`-cell World-Space Thermodynamic & Stress Hash Grid ([`EntropySharcGrid`],
//! co-addressed with Monorok's `SHARC` GI cache) directly into [`PhysicalSubstance`] SI laws:
//! 1. **Homologous Young's Modulus Softening:** Heating metal/stone toward `T_melt` continuously
//!    softens elastic modulus `E(T)` and lowers Kirchhoff modal impact pitch (`sqrt(E(T)/E_0)`).
//! 2. **Cryo-Embrittlement & Biaxial Thermal-Shock Fracture:** Rapid quenching (`Delta_T`) induces
//!    thermo-elastic tensile stress `sigma_shock = E(T) * alpha * |Delta_T| / (1 - nu)`, while
//!    sub-DBTT cryogenic cooling drops BCC metal `K_Ic` toughness—triggering spontaneous or
//!    low-impulse 3D Voronoï shatter without any scripted "breakable" booleans!
//! 3. **Draper-Point Planck Blackbody `SHARC` GI Injection:** Cells heated above `798 K` emit
//!    Stefan-Boltzmann/Planck HDR radiance directly into `SHARC` GI and material emissive channels.
//! 4. **Latent-Heat Quench & Steam Burst Synthesis:** Water contacting hot surfaces
//!    absorbs `2.26 MJ/kg` latent vaporization heat, delivers thermal shock, and spawns buoyant
//!    steam particle plumes.

use monorok_math::Vec3;

use monorok_core::{Fnv64Hasher, PhysicalSubstance};

use crate::ParticleBurst;

pub const ENTROPY_SHARC_CELL_COUNT: usize = 65_536;
pub const AMBIENT_KELVIN: f32 = 293.15;
pub const DRAPER_GLOW_KELVIN: f32 = 798.0;
const STEFAN_BOLTZMANN: f32 = 5.670_374_4e-8;

/// `16`-byte GPU/CPU `#[repr(C, align(16))]` thermodynamic & structural state cell co-indexed with
/// the `65,536`-cell `SHARC` world-space spatial hash (`PHY-011`, `REN-H11`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuEntropySharcCell {
    /// Local continuum temperature in Kelvin (`293.15 K` = `20 °C` ambient).
    pub temperature_k: f32,
    /// Accumulated internal fatigue / residual stress (`MPa`).
    pub accumulated_stress_mpa: f32,
    /// Surface/pore liquid or frost saturation in `[0.0, 1.0]`.
    pub moisture_fraction: f32,
    /// Packed world-cell verification tag (quantized coordinate checksum) or charge density.
    pub coord_tag: f32,
}

impl Default for GpuEntropySharcCell {
    fn default() -> Self {
        Self {
            temperature_k: AMBIENT_KELVIN,
            accumulated_stress_mpa: 0.0,
            moisture_fraction: 0.0,
            coord_tag: 0.0,
        }
    }
}

/// Derived SI thermo-physical thresholds for a [`PhysicalSubstance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubstanceThermoProfile {
    pub melting_or_pyrolysis_k: f32,
    /// Linear coefficient of thermal expansion `alpha` (`1 / K`).
    pub thermal_expansion_per_k: f32,
    /// Ductile-to-brittle transition temperature (`K`, `0.0` for intrinsically brittle materials).
    pub cryo_dbtt_k: f32,
    /// Thermal conductivity `k_th` (`W / (m * K)`).
    pub thermal_conductivity_w_mk: f32,
    /// Hemispherical infrared emissivity `epsilon` in `[0.05, 0.98]`.
    pub thermal_emissivity: f32,
}

/// Real-time coupled optical, mechanical, fracture, and acoustic state of a [`PhysicalSubstance`]
/// evaluated at a local [`GpuEntropySharcCell`] state (`PHY-011`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledSubstanceState {
    pub temperature_k: f32,
    pub effective_youngs_modulus_gpa: f32,
    pub effective_fracture_toughness_mpa_m05: f32,
    pub critical_fracture_stress_mpa: f32,
    pub thermal_shock_stress_mpa: f32,
    pub remaining_fracture_margin_mpa: f32,
    pub spontaneous_thermal_fracture: bool,
    /// Kirchhoff modal audio pitch multiplier `sqrt(E(T) / E_ambient)`.
    pub modal_pitch_scale: f32,
    /// Linear HDR blackbody radiance (`W/(m^2*sr)`-scaled RGB) injected into `SHARC` GI & emissive.
    pub blackbody_radiance_rgb: [f32; 3],
}

/// Thermo-elastic, cryogenic, and blackbody coupling of a [`PhysicalSubstance`] (`PHY-011`).
///
/// `PhysicalSubstance` lives in `monorok-core`, so these methods are a trait rather than an
/// inherent impl.
pub trait SubstanceEntropyCoupling {
    /// Derives SI melting/pyrolysis temperature, thermal expansion `alpha`, cryogenic DBTT, and
    /// thermal conductivity directly from [`PhysicalSubstance`] optical/mechanical invariants.
    #[must_use]
    fn thermo_profile(&self) -> SubstanceThermoProfile;

    /// Evaluates coupled thermo-elastic softening, cryogenic embrittlement, biaxial thermal-shock
    /// stress, modal pitch shift, and Draper-point Planck blackbody GI emission at `cell`.
    #[must_use]
    fn evaluate_coupled_entropy_state(
        &self,
        cell: &GpuEntropySharcCell,
        rapid_thermal_shock_dt_k: f32,
    ) -> CoupledSubstanceState;

    /// Computes effective critical impact impulse (`N·s`) under local `EntropySHARC` conditions—
    /// automatically accounting for cryogenic embrittlement, high-temp softening, and pre-existing
    /// thermal-shock stress!
    #[must_use]
    fn critical_fracture_impulse_under_entropy_ns(
        &self,
        cross_section_area_m2: f32,
        cell: &GpuEntropySharcCell,
        rapid_thermal_shock_dt_k: f32,
    ) -> f32;
}

impl SubstanceEntropyCoupling for PhysicalSubstance {
    /// Derives SI melting/pyrolysis temperature, thermal expansion `alpha`, cryogenic DBTT, and
    /// thermal conductivity directly from [`PhysicalSubstance`] optical/mechanical invariants.
    fn thermo_profile(&self) -> SubstanceThermoProfile {
        let mean_k = (self.extinction_k[0] + self.extinction_k[1] + self.extinction_k[2]) / 3.0;
        let is_conductor = mean_k > 0.8;
        if self.density_kg_m3 < 1_050.0 && self.poisson_ratio > 0.48 {
            // Liquid water / aqueous gel.
            SubstanceThermoProfile {
                melting_or_pyrolysis_k: 373.15,
                thermal_expansion_per_k: 69.0e-6,
                cryo_dbtt_k: 273.15,
                thermal_conductivity_w_mk: 0.60,
                thermal_emissivity: 0.96,
            }
        } else if self.density_kg_m3 < 350.0 {
            // Snow / ice.
            SubstanceThermoProfile {
                melting_or_pyrolysis_k: 273.15,
                thermal_expansion_per_k: 50.0e-6,
                cryo_dbtt_k: 0.0,
                thermal_conductivity_w_mk: 0.25,
                thermal_emissivity: 0.97,
            }
        } else if is_conductor {
            // Structural steel / metals: BCC cryo DBTT around `205 K` (`-68 °C`)!
            SubstanceThermoProfile {
                melting_or_pyrolysis_k: 1_780.0,
                thermal_expansion_per_k: 12.2e-6,
                cryo_dbtt_k: 205.0,
                thermal_conductivity_w_mk: 45.0,
                thermal_emissivity: 0.78,
            }
        } else if self.density_kg_m3 < 1_000.0 {
            // Organic timber (pyrolysis/char onset ~575 K).
            SubstanceThermoProfile {
                melting_or_pyrolysis_k: 575.0,
                thermal_expansion_per_k: 5.4e-6,
                cryo_dbtt_k: 150.0,
                thermal_conductivity_w_mk: 0.17,
                thermal_emissivity: 0.90,
            }
        } else {
            // Silicate glass, concrete, crystalline dielectrics.
            let melt = (1_450.0 + self.youngs_modulus_gpa * 2.2).clamp(1_450.0, 2_600.0);
            SubstanceThermoProfile {
                melting_or_pyrolysis_k: melt,
                thermal_expansion_per_k: 9.0e-6,
                cryo_dbtt_k: 0.0,
                thermal_conductivity_w_mk: 1.4,
                thermal_emissivity: 0.92,
            }
        }
    }

    /// Evaluates coupled thermo-elastic softening, cryogenic embrittlement, biaxial thermal-shock
    /// stress, modal pitch shift, and Draper-point Planck blackbody GI emission at `cell`.
    fn evaluate_coupled_entropy_state(
        &self,
        cell: &GpuEntropySharcCell,
        rapid_thermal_shock_dt_k: f32,
    ) -> CoupledSubstanceState {
        let prof = self.thermo_profile();
        let t = cell.temperature_k.clamp(4.0, 12_000.0);

        // 1. Homologous softening of Young's modulus `E(T)` toward `T_melt` (plus mild cryo stiffening).
        let t_hom = ((t - AMBIENT_KELVIN)
            / (prof.melting_or_pyrolysis_k - AMBIENT_KELVIN).max(40.0))
        .clamp(0.0, 0.985);
        let cryo_stiffen = if t < AMBIENT_KELVIN {
            1.0 + ((AMBIENT_KELVIN - t) / 1_500.0).clamp(0.0, 0.08)
        } else {
            1.0
        };
        let soften_factor = (1.0 - t_hom.powf(1.55)).clamp(0.03, 1.0) * cryo_stiffen;
        let e_eff_gpa = (self.youngs_modulus_gpa * soften_factor).max(0.001);

        // 2. Cryo DBTT embrittlement & high-temperature creep drop on `K_Ic`.
        let cryo_toughness_scale = if prof.cryo_dbtt_k > 10.0 && t < prof.cryo_dbtt_k {
            // Sigmoidal BCC ductile-to-brittle transition (`85%` toughness drop at liquid-N2 `77 K`!).
            let deficit = ((prof.cryo_dbtt_k - t) / 75.0).clamp(0.0, 1.0);
            1.0 - 0.86 * deficit * deficit
        } else {
            1.0
        };
        let high_temp_creep_scale = (1.0 - 0.65 * t_hom * t_hom).clamp(0.20, 1.0);
        let k_ic_eff =
            (self.fracture_toughness_mpa_m05 * cryo_toughness_scale * high_temp_creep_scale)
                .max(0.01);

        let flaw_m = 0.001_f32;
        let crit_stress_mpa = k_ic_eff / (std::f32::consts::PI * flaw_m).sqrt();

        // 3. Biaxial thermo-elastic shock stress `sigma_shock = E(T) * alpha * |Delta_T| / (1 - nu)`.
        let nu = self.poisson_ratio.clamp(0.0, 0.49);
        let shock_stress_mpa =
            (e_eff_gpa * 1.0e3 * prof.thermal_expansion_per_k * rapid_thermal_shock_dt_k.abs())
                / (1.0 - nu);

        let total_demand_mpa = cell.accumulated_stress_mpa.max(0.0) + shock_stress_mpa;
        let margin_mpa = (crit_stress_mpa - total_demand_mpa).max(0.0);
        let spontaneous_fracture = total_demand_mpa >= crit_stress_mpa;

        // 4. Kirchhoff modal pitch scale `f(T) / f(T_0) = sqrt(E(T) / E_0)`.
        let modal_pitch_scale = (e_eff_gpa / self.youngs_modulus_gpa.max(0.001))
            .sqrt()
            .clamp(0.25, 1.25);

        // 5. Draper-point (`798 K`) Stefan-Boltzmann + Planck blackbody radiance for `SHARC` GI!
        let blackbody_radiance_rgb = if t > DRAPER_GLOW_KELVIN {
            let chroma = PhysicalSubstance::blackbody_linear_rgb(t);
            let exitance_kw_m2 = prof.thermal_emissivity
                * STEFAN_BOLTZMANN
                * (t.powi(4) - AMBIENT_KELVIN.powi(4)).max(0.0)
                * 1.0e-3;
            // Perceptually calibrated scene HDR radiance (`1,200 K` forged steel ~ `4.5` HDR nit-units).
            let hdr_gain = (exitance_kw_m2 * 0.055).clamp(0.0, 64.0);
            [
                chroma[0] * hdr_gain,
                chroma[1] * hdr_gain,
                chroma[2] * hdr_gain,
            ]
        } else {
            [0.0; 3]
        };

        CoupledSubstanceState {
            temperature_k: t,
            effective_youngs_modulus_gpa: e_eff_gpa,
            effective_fracture_toughness_mpa_m05: k_ic_eff,
            critical_fracture_stress_mpa: crit_stress_mpa,
            thermal_shock_stress_mpa: shock_stress_mpa,
            remaining_fracture_margin_mpa: margin_mpa,
            spontaneous_thermal_fracture: spontaneous_fracture,
            modal_pitch_scale,
            blackbody_radiance_rgb,
        }
    }

    /// Computes effective critical impact impulse (`N·s`) under local `EntropySHARC` conditions—
    /// automatically accounting for cryogenic embrittlement, high-temp softening, and pre-existing
    /// thermal-shock stress!
    fn critical_fracture_impulse_under_entropy_ns(
        &self,
        cross_section_area_m2: f32,
        cell: &GpuEntropySharcCell,
        rapid_thermal_shock_dt_k: f32,
    ) -> f32 {
        let coupled = self.evaluate_coupled_entropy_state(cell, rapid_thermal_shock_dt_k);
        if coupled.spontaneous_thermal_fracture {
            return 0.0;
        }
        let a_hertz = cross_section_area_m2.max(1.0e-4) * 0.015;
        let tau_contact = (0.0025 * (200.0 / coupled.effective_youngs_modulus_gpa.max(1.0)).sqrt())
            .clamp(0.0004, 0.012);
        coupled.remaining_fracture_margin_mpa * 1.0e6 * a_hertz * tau_contact
    }
}

/// Event emitted when quenching/heating an [`EntropySharcGrid`] cell triggers phase change or shock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuenchInteractionResult {
    pub cell_index: u32,
    pub pre_quench_kelvin: f32,
    pub post_quench_kelvin: f32,
    pub thermal_shock_dt_k: f32,
    pub steam_burst: Option<ParticleBurst>,
}

/// Sparse-active `65,536`-cell World-Space Thermodynamic & Stress Continuum Grid (`PHY-011`, `REN-H11`).
#[derive(Clone, Debug)]
pub struct EntropySharcGrid {
    pub cell_size_m: f32,
    cells: Vec<GpuEntropySharcCell>,
    cell_coords: Vec<[i32; 3]>,
    active_mask: Vec<u64>,
    active_list: Vec<u32>,
    next_temp_scratch: Vec<f32>,
}

impl Default for EntropySharcGrid {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl EntropySharcGrid {
    #[must_use]
    pub fn new(cell_size_m: f32) -> Self {
        Self {
            cell_size_m: cell_size_m.max(0.05),
            cells: vec![GpuEntropySharcCell::default(); ENTROPY_SHARC_CELL_COUNT],
            cell_coords: vec![[i32::MIN; 3]; ENTROPY_SHARC_CELL_COUNT],
            active_mask: vec![0u64; ENTROPY_SHARC_CELL_COUNT / 64],
            active_list: Vec::with_capacity(256),
            next_temp_scratch: Vec::with_capacity(256),
        }
    }

    #[must_use]
    pub fn cells(&self) -> &[GpuEntropySharcCell] {
        &self.cells
    }

    #[must_use]
    pub fn active_cell_count(&self) -> usize {
        self.active_list.len()
    }

    /// Hashes a 3D world position onto `[0, 65_536)` matching `SHARC` spatial cell addressing.
    #[must_use]
    pub fn cell_index_for_pos(&self, world_pos: Vec3) -> (u32, [i32; 3]) {
        let inv = 1.0 / self.cell_size_m;
        let coord = [
            (world_pos.x * inv).floor() as i32,
            (world_pos.y * inv).floor() as i32,
            (world_pos.z * inv).floor() as i32,
        ];
        (Self::hash_coord(coord), coord)
    }

    #[must_use]
    pub fn hash_coord(coord: [i32; 3]) -> u32 {
        let mut h = Fnv64Hasher::new();
        h.write_u32(coord[0] as u32);
        h.write_u32(coord[1] as u32);
        h.write_u32(coord[2] as u32);
        (h.finish() as u32) & ((ENTROPY_SHARC_CELL_COUNT as u32) - 1)
    }

    #[must_use]
    pub fn sample_at(&self, world_pos: Vec3) -> GpuEntropySharcCell {
        let (idx, coord) = self.cell_index_for_pos(world_pos);
        if self.cell_coords[idx as usize] == coord {
            self.cells[idx as usize]
        } else {
            GpuEntropySharcCell::default()
        }
    }

    /// Deposits `energy_joules` (positive for laser/furnace/fire heating, negative for cryogenic
    /// heat extraction) into `world_pos` scaled by `substance` heat capacity.
    pub fn deposit_thermal_energy(
        &mut self,
        world_pos: Vec3,
        energy_joules: f32,
        substance: &PhysicalSubstance,
    ) -> GpuEntropySharcCell {
        let (idx, coord) = self.activate_cell(world_pos);
        // Effective surface thermal mass inside one cell (`~2 mm` thermal skin depth over `cell_size^2`).
        let skin_vol_m3 = self.cell_size_m * self.cell_size_m * 0.002;
        let thermal_cap_j_k =
            (substance.density_kg_m3.max(50.0) * skin_vol_m3 * substance.specific_heat_j_kg_k)
                .max(1.0);
        let cell = &mut self.cells[idx as usize];
        cell.temperature_k =
            (cell.temperature_k + energy_joules / thermal_cap_j_k).clamp(20.0, 8_000.0);
        cell.coord_tag = coord_checksum(coord);
        *cell
    }

    /// Accumulates mechanical fatigue stress (`MPa`) at `world_pos`.
    pub fn deposit_mechanical_stress(&mut self, world_pos: Vec3, stress_delta_mpa: f32) {
        let (idx, coord) = self.activate_cell(world_pos);
        let cell = &mut self.cells[idx as usize];
        cell.accumulated_stress_mpa =
            (cell.accumulated_stress_mpa + stress_delta_mpa.max(0.0)).min(10_000.0);
        cell.coord_tag = coord_checksum(coord);
    }

    /// Applies liquid water or cryogenic fluid quench at `world_pos`: computes latent vaporization
    /// (`2.26 MJ/kg`) rapid temperature drop `thermal_shock_dt_k`, updates moisture, and emits a
    /// buoyant steam [`ParticleBurst`] when `pre_quench_kelvin > 380 K`.
    pub fn apply_fluid_quench(
        &mut self,
        world_pos: Vec3,
        fluid_temp_k: f32,
        moisture_added: f32,
        substance: &PhysicalSubstance,
        vfx_pool_first: u32,
        seed: u32,
    ) -> QuenchInteractionResult {
        let (idx, coord) = self.activate_cell(world_pos);
        let pre_t = self.cells[idx as usize].temperature_k;
        let m_add = moisture_added.clamp(0.0, 1.0);

        let skin_vol_m3 = self.cell_size_m * self.cell_size_m * 0.002;
        let solid_cap_j_k =
            (substance.density_kg_m3.max(50.0) * skin_vol_m3 * substance.specific_heat_j_kg_k)
                .max(1.0);
        // `0.5 kg/m^2` water film mass at `moisture = 1.0`, latent heat of vaporization `2.26e6 J/kg`.
        let water_mass_kg = m_add * self.cell_size_m * self.cell_size_m * 0.5;

        let mut steam_burst = None;
        let post_t = if pre_t > 380.0 && water_mass_kg > 1.0e-5 {
            let latent_sink_j = water_mass_kg * 2.26e6 * 0.35;
            let sensible_sink_j = water_mass_kg * 4_184.0 * (373.15 - fluid_temp_k.min(373.15));
            let drop_k = (latent_sink_j + sensible_sink_j) / solid_cap_j_k;
            let cooled = (pre_t - drop_k).max(fluid_temp_k);
            let boil_intensity = ((pre_t - 373.15) / 400.0).clamp(0.25, 3.0);
            steam_burst = Some(ParticleBurst {
                origin: Vec3::new(world_pos.x, world_pos.y + 0.05, world_pos.z),
                spread_rad: 0.65,
                direction: Vec3::Y,
                speed_min: 0.8 * boil_intensity,
                gravity: Vec3::new(0.0, 2.4, 0.0),
                speed_max: 2.8 * boil_intensity,
                drag: 1.4,
                curl_strength: 1.2,
                curl_frequency: 0.9,
                restitution: 0.1,
                lifetime_sec: 1.35,
                start_size: 0.14,
                end_size: 0.48,
                floor_y: -1.0e9,
                tint_rgba: [0.88, 0.91, 0.95, 0.55],
                pool_first: vfx_pool_first,
                pool_capacity: 256,
                spawn_count: (18.0 * boil_intensity) as u32,
                velocity_stretch: 1.0,
                seed,
                blend_mode: 0,
                flags: 1,
            });
            self.cells[idx as usize].moisture_fraction =
                (self.cells[idx as usize].moisture_fraction + m_add * 0.2).clamp(0.0, 1.0);
            cooled
        } else {
            let fluid_cap = water_mass_kg * 4_184.0 + 250.0;
            let eq_t =
                (pre_t * solid_cap_j_k + fluid_temp_k * fluid_cap) / (solid_cap_j_k + fluid_cap);
            self.cells[idx as usize].moisture_fraction =
                (self.cells[idx as usize].moisture_fraction + m_add).clamp(0.0, 1.0);
            eq_t.clamp(20.0, 8_000.0)
        };

        self.cells[idx as usize].temperature_k = post_t;
        self.cells[idx as usize].coord_tag = coord_checksum(coord);

        // Biot-number (`Bi = h_quench * L_char / k_th`) surface-vs-core skin thermal shock:
        // Low-conductivity silicates/stone (`k_th ~ 1.4`, `Bi >> 1`) suffer severe skin shock,
        // whereas high-conductivity metals (`k_th ~ 45`, `Bi < 1`) equalize across thickness!
        let prof = substance.thermo_profile();
        let h_quench = if pre_t > 380.0 { 9_500.0 } else { 1_800.0 };
        let biot = (h_quench * 0.002) / prof.thermal_conductivity_w_mk.max(0.05);
        let skin_factor = (biot / (1.0 + biot)) * m_add.sqrt();
        let skin_shock_dt_k = (fluid_temp_k - pre_t) * skin_factor;

        QuenchInteractionResult {
            cell_index: idx,
            pre_quench_kelvin: pre_t,
            post_quench_kelvin: post_t,
            thermal_shock_dt_k: skin_shock_dt_k,
            steam_burst,
        }
    }

    /// Advances 6-neighbor 3D Fourier heat conduction, Stefan-Boltzmann `T^4` radiative cooling,
    /// Newton convection, and moisture evaporation across active cells in `O(active_cells)` (`0` heap allocs!).
    pub fn step_continuum(&mut self, dt: f32, diffusion_rate: f32) {
        let dt_clamped = dt.clamp(0.0, 0.1);
        if dt_clamped <= 0.0 || self.active_list.is_empty() {
            return;
        }
        let diff = (diffusion_rate.max(0.0) * dt_clamped).clamp(0.0, 0.14);
        let offsets = [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ];

        self.next_temp_scratch.clear();
        self.next_temp_scratch.reserve(self.active_list.len());

        for &idx in &self.active_list {
            let i = idx as usize;
            let t_cur = self.cells[i].temperature_k;
            let coord = self.cell_coords[i];
            let mut laplacian = 0.0f32;
            for off in offsets {
                let nc = [coord[0] + off[0], coord[1] + off[1], coord[2] + off[2]];
                let n_idx = Self::hash_coord(nc) as usize;
                let t_nb = if self.cell_coords[n_idx] == nc {
                    self.cells[n_idx].temperature_k
                } else {
                    AMBIENT_KELVIN
                };
                laplacian += t_nb - t_cur;
            }
            // Radiative `T^4` + convective Newton cooling toward `AMBIENT_KELVIN`.
            let rad_loss = 1.8e-11 * (t_cur.powi(4) - AMBIENT_KELVIN.powi(4)) * dt_clamped;
            let conv_loss = 0.08 * (t_cur - AMBIENT_KELVIN) * dt_clamped;
            let t_next = (t_cur + diff * laplacian - rad_loss - conv_loss).clamp(20.0, 8_000.0);
            self.next_temp_scratch.push(t_next);
        }

        for (&idx, &t_next) in self.active_list.iter().zip(self.next_temp_scratch.iter()) {
            let cell = &mut self.cells[idx as usize];
            cell.temperature_k = t_next;
            if t_next > 330.0 && cell.moisture_fraction > 0.0 {
                let evap = ((t_next - 330.0) * 0.008 * dt_clamped).min(cell.moisture_fraction);
                cell.moisture_fraction -= evap;
            }
            cell.accumulated_stress_mpa *= (1.0 - 0.02 * dt_clamped).max(0.0);
        }
    }

    /// Extracts glowing world-space blackbody light sources `(world_center, linear_hdr_rgb, radius_m)`
    /// from active cells exceeding [`DRAPER_GLOW_KELVIN`] (`798 K`) for `SHARC` GI & punctual lighting.
    #[must_use]
    pub fn extract_blackbody_gi_emitters(
        &self,
        reference_substance: &PhysicalSubstance,
        max_emitters: usize,
    ) -> Vec<(Vec3, [f32; 3], f32)> {
        let mut emitters = Vec::new();
        for &idx in &self.active_list {
            let cell = &self.cells[idx as usize];
            if cell.temperature_k <= DRAPER_GLOW_KELVIN {
                continue;
            }
            let coupled = reference_substance.evaluate_coupled_entropy_state(cell, 0.0);
            let lum = coupled.blackbody_radiance_rgb[0]
                + coupled.blackbody_radiance_rgb[1]
                + coupled.blackbody_radiance_rgb[2];
            if lum <= 0.01 {
                continue;
            }
            let c = self.cell_coords[idx as usize];
            let center = Vec3::new(
                (c[0] as f32 + 0.5) * self.cell_size_m,
                (c[1] as f32 + 0.5) * self.cell_size_m,
                (c[2] as f32 + 0.5) * self.cell_size_m,
            );
            emitters.push((
                center,
                coupled.blackbody_radiance_rgb,
                self.cell_size_m * 4.5,
            ));
            if emitters.len() >= max_emitters {
                break;
            }
        }
        emitters
    }

    fn activate_cell(&mut self, world_pos: Vec3) -> (u32, [i32; 3]) {
        let (idx, coord) = self.cell_index_for_pos(world_pos);
        let i = idx as usize;
        let word = i >> 6;
        let bit = 1u64 << (i & 63);
        if (self.active_mask[word] & bit) == 0 {
            self.active_mask[word] |= bit;
            self.active_list.push(idx);
            self.cell_coords[i] = coord;
            self.cells[i] = GpuEntropySharcCell::default();
        } else if self.cell_coords[i] != coord {
            self.cell_coords[i] = coord;
            self.cells[i] = GpuEntropySharcCell::default();
        }
        (idx, coord)
    }
}

fn coord_checksum(coord: [i32; 3]) -> f32 {
    let tag = ((coord[0].wrapping_mul(73_856_093))
        ^ (coord[1].wrapping_mul(19_349_663))
        ^ (coord[2].wrapping_mul(83_492_791)))
        & 0xFFFF;
    tag as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropy_sharc_couples_annealing_cryo_embrittlement_thermal_shock_blackbody_gi_and_steam() {
        let steel = PhysicalSubstance::STRUCTURAL_STEEL;
        let glass = PhysicalSubstance::TEMPERED_GLASS;
        let mut grid = EntropySharcGrid::new(0.5);

        let ambient_steel =
            steel.evaluate_coupled_entropy_state(&GpuEntropySharcCell::default(), 0.0);
        assert_eq!(ambient_steel.blackbody_radiance_rgb, [0.0; 3]);
        assert!((ambient_steel.modal_pitch_scale - 1.0).abs() < 0.01);

        // 1. Superheat steel lock at `(1.0, 1.0, 0.0)` to `~1,350 K` with concentrated laser energy!
        let lock_pos = Vec3::new(1.0, 1.0, 0.0);
        let hot_cell = grid.deposit_thermal_energy(lock_pos, 2_200_000.0, &steel);
        assert!(hot_cell.temperature_k > 1_200.0);
        let hot_steel = steel.evaluate_coupled_entropy_state(&hot_cell, 0.0);
        // Homologous softening drops steel Young's modulus by > 45% and shifts modal bell pitch down!
        assert!(hot_steel.effective_youngs_modulus_gpa < steel.youngs_modulus_gpa * 0.55);
        assert!(hot_steel.modal_pitch_scale < 0.78);
        // Above Draper point (`798 K`): emits intense orange-white Planck radiance into `SHARC` GI!
        assert!(hot_steel.blackbody_radiance_rgb[0] > 1.0);
        let gi_lights = grid.extract_blackbody_gi_emitters(&steel, 8);
        assert_eq!(gi_lights.len(), 1);

        // 2. Cryogenic liquid-nitrogen freeze (`77 K`) on carbon steel beam -> BCC DBTT embrittlement!
        let beam_pos = Vec3::new(-3.0, 1.0, 0.0);
        let cryo_cell = grid.deposit_thermal_energy(beam_pos, -500_000.0, &steel);
        assert!(cryo_cell.temperature_k < 140.0);
        let j_ambient = steel.critical_fracture_impulse_under_entropy_ns(
            0.02,
            &GpuEntropySharcCell::default(),
            0.0,
        );
        let j_cryo = steel.critical_fracture_impulse_under_entropy_ns(0.02, &cryo_cell, 0.0);
        assert!(
            j_cryo < j_ambient * 0.30,
            "cryogenic steel below 205 K DBTT must shatter at <30% of room-temperature impulse!"
        );

        // 3. Quenching `950 K` tempered glass with `285 K` water triggers spontaneous thermal-shock shatter + steam VFX!
        let pane_pos = Vec3::new(4.0, 2.0, -1.0);
        let hot_glass = grid.deposit_thermal_energy(pane_pos, 750_000.0, &glass);
        assert!(hot_glass.temperature_k > 850.0);
        let quench = grid.apply_fluid_quench(pane_pos, 285.0, 0.85, &glass, 0, 42);
        assert!(
            quench.steam_burst.is_some(),
            "expected boiling steam plume on hot quench!"
        );
        assert!(quench.thermal_shock_dt_k < -300.0);
        let shocked_glass = glass
            .evaluate_coupled_entropy_state(&grid.sample_at(pane_pos), quench.thermal_shock_dt_k);
        assert!(
            shocked_glass.spontaneous_thermal_fracture,
            "biaxial thermal shock ({} MPa vs {} MPa crit) must spontaneously shatter hot glass!",
            shocked_glass.thermal_shock_stress_mpa, shocked_glass.critical_fracture_stress_mpa
        );

        // 4. Step 3D Fourier conduction & radiative cooling (`0` heap allocations after warmup).
        grid.step_continuum(1.0 / 60.0, 1.5);
        assert!(grid.sample_at(lock_pos).temperature_k < hot_cell.temperature_k);
    }
}
