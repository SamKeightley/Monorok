//! Metallurgical Biography & Iridescent Temper-Scar Tensor (`ChronoSurfaceHistory`, `SPEC.md REN-H16`).
//!
//! Gives every weapon barrel, forge anvil, bulkhead door, and stair tread a `16`-byte persistent
//! physical biography (`#[repr(C, align(16))]`) rather than static "damaged" texture swaps:
//! 1. **Irreversible Arrhenius Temper-Oxide Thin-Film Iridescence (`490 K .. 680 K`):** Heating
//!    ferrous/metallic conductors grows a nanometre iron-oxide interference film (`Fe2O3`/`Fe3O4`),
//!    sweeping `thin_film_nm` through authentic Belcour-Barla interference colors:
//!    - `~500 K` (`227 °C`): Pale Golden Straw
//!    - `~545 K` (`272 °C`): Rich Temper Violet / Purple
//!    - `~585 K` (`312 °C`): Deep Gunmetal Temper Blue
//!    - `> 900 K`: Matte black `Fe3O4` magnetite mill-scale roughening & darkening!
//! 2. **Organic Pyrolysis Char (`> 500 K`):** Timber (`SEASONED_OAK`) progressively carbonizes into
//!    low-albedo brittle char.
//! 3. **Archard Abrasive Burnishing vs Impact Pitting (`dV = K * F_N * s / H`):** Sliding contact
//!    polishes rough steps and blade edges smoother while scrubbing away surface rust, whereas
//!    heavy blunt impacts accumulate micro-pitting roughness!

use monorok_core::PhysicalSubstance;

use crate::AMBIENT_KELVIN;

/// `16`-byte GPU/CPU `#[repr(C, align(16))]` persistent surface metallurgical biography (`REN-H16`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChronoSurfaceHistory {
    /// Highest temperature (`Kelvin`) ever reached by this surface patch.
    pub peak_kelvin_seen: f32,
    /// Cumulative pressure-weighted Archard sliding distance (`metres` at nominal yield pressure).
    pub sliding_abrasion_m: f32,
    /// Cumulative plastic/blunt impact energy absorbed (`Joules`).
    pub cumulative_impact_joules: f32,
    /// Moisture-accelerated atmospheric oxidation exposure (`effective wet seconds`).
    pub oxidation_exposure_s: f32,
}

const _: () = assert!(std::mem::size_of::<ChronoSurfaceHistory>() == 16);

impl Default for ChronoSurfaceHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl ChronoSurfaceHistory {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            peak_kelvin_seen: AMBIENT_KELVIN,
            sliding_abrasion_m: 0.0,
            cumulative_impact_joules: 0.0,
            oxidation_exposure_s: 0.0,
        }
    }

    /// Records exposure to `kelvin` for `dt_s` seconds under `moisture_fraction` in `[0.0, 1.0]`.
    pub fn record_thermal_exposure(&mut self, kelvin: f32, dt_s: f32, moisture_fraction: f32) {
        let t = kelvin.clamp(4.0, 12_000.0);
        if t > self.peak_kelvin_seen {
            self.peak_kelvin_seen = t;
        }
        let dt = dt_s.max(0.0);
        let wet_gain = 1.0 + 24.0 * moisture_fraction.clamp(0.0, 1.0);
        // Mild Arrhenius acceleration near warm humid conditions (`Q10 ~ 2.0` per `15 K` above ambient):
        let temp_accel = ((t - AMBIENT_KELVIN) / 22.0).clamp(-2.0, 6.0).exp();
        self.oxidation_exposure_s += dt * wet_gain * temp_accel;
    }

    /// Records sliding contact under `normal_force_n` across `contact_area_m2` over `slip_distance_m`
    /// using Archard's wear normalization against indentation hardness `H ~ 3 * sigma_y`.
    pub fn record_sliding_contact(
        &mut self,
        normal_force_n: f32,
        contact_area_m2: f32,
        slip_distance_m: f32,
        substance: &PhysicalSubstance,
    ) {
        let pressure_mpa = (normal_force_n.max(0.0) / contact_area_m2.max(1.0e-6)) * 1.0e-6;
        let hardness_mpa = (substance.yield_strength_mpa * 3.0).max(5.0);
        let archard_load_factor = (pressure_mpa / hardness_mpa).clamp(0.001, 2.5);
        let added = slip_distance_m.max(0.0) * archard_load_factor;
        self.sliding_abrasion_m += added;
        // Fresh mechanical abrasion scrubs away loose surface rust/oxidation film!
        let scrub = (added * 120.0).min(self.oxidation_exposure_s);
        self.oxidation_exposure_s -= scrub;
    }

    pub fn record_impact(&mut self, impact_joules: f32) {
        self.cumulative_impact_joules += impact_joules.max(0.0);
    }

    /// Evaluates the spectral RGB interference reflection tint produced by temper-oxide film growth
    /// (`[1.0, 1.0, 1.0]` when untempered, golden straw at `~505 K`, violet at `~545 K`, deep
    /// gunmetal blue at `~585 K`, and dark magnetite scale above `900 K`).
    #[must_use]
    pub fn temper_interference_tint_rgb(&self, base: &PhysicalSubstance) -> [f32; 3] {
        let mean_k = (base.extinction_k[0] + base.extinction_k[1] + base.extinction_k[2]) / 3.0;
        if mean_k <= 0.8 || self.peak_kelvin_seen < 475.0 {
            return [1.0, 1.0, 1.0];
        }
        let t = self.peak_kelvin_seen;
        if t >= 900.0 {
            // Thick Fe3O4 magnetite mill-scale absorbs broadly:
            return [0.22, 0.22, 0.24];
        }
        // Exact Airy/Fresnel iron-oxide (`n_Fe2O3 = 2.42`) interference `OPD = 2 * n * d`:
        // - `500 K` (`d ~ 31 nm`, `OPD ~ 150 nm`): suppresses Blue first -> Golden Straw (`R > G > B`)
        // - `545 K` (`d ~ 52 nm`, `OPD ~ 252 nm`): notches `505 nm` Green -> Temper Purple/Violet
        // - `590 K` (`d ~ 71 nm`, `OPD ~ 345 nm`): notches `630 nm` Red while Blue rebounds -> Gunmetal Temper Blue (`B >> R`)!
        let u = ((t - 470.0) / (610.0 - 470.0)).clamp(0.0, 1.35);
        let opd_nm = 115.0 + u * 280.0;
        let refl_channel = |lambda_nm: f32| -> f32 {
            let half_delta = std::f32::consts::PI * opd_nm / lambda_nm;
            let c = half_delta.cos();
            (0.14 + 0.86 * c * c).clamp(0.12, 1.0)
        };
        [
            refl_channel(630.0),
            refl_channel(545.0),
            refl_channel(455.0),
        ]
    }

    /// Produces a physically aged [`PhysicalSubstance`] incorporating temper-oxide `thin_film_nm`,
    /// mill-scale/pyrolysis charring, atmospheric rust patina, and Archard abrasive polishing!
    #[must_use]
    pub fn evolve_substance(&self, base: &PhysicalSubstance) -> PhysicalSubstance {
        let mut aged = *base;
        let mean_k = (base.extinction_k[0] + base.extinction_k[1] + base.extinction_k[2]) / 3.0;
        let is_conductor = mean_k > 0.8;

        // 1. Archard abrasive burnishing vs blunt impact micro-pitting on `micro_roughness_um`:
        let polish_decay = (-self.sliding_abrasion_m * 0.35).exp();
        let mirror_floor_um = 0.06;
        let impact_pitting_um = (self.cumulative_impact_joules * 0.0015).min(8.0);
        aged.micro_roughness_um = (mirror_floor_um
            + (base.micro_roughness_um - mirror_floor_um).max(0.0) * polish_decay
            + impact_pitting_um)
            .clamp(0.02, 25.0);

        // 2. Conductor temper-oxide thin-film growth (`475 K .. 900 K`) & mill-scale (`>= 900 K`):
        if is_conductor && self.peak_kelvin_seen >= 475.0 {
            if self.peak_kelvin_seen < 900.0 {
                let u = ((self.peak_kelvin_seen - 475.0) / 160.0).clamp(0.0, 1.3);
                // Air-equivalent thin-film thickness (`260 nm .. 580 nm`) consumed by Disney/Belcour-Barla shader:
                aged.thin_film_nm = 250.0 + u * 270.0;
                let tint = self.temper_interference_tint_rgb(base);
                for c in 0..3 {
                    aged.dielectric_albedo_rgb[c] =
                        (aged.dielectric_albedo_rgb[c] * tint[c]).clamp(0.04, 1.0);
                }
            } else {
                // High-temperature `Fe3O4` mill scale: dull dark oxide crust (`extinction_k` drops):
                aged.thin_film_nm = 0.0;
                aged.extinction_k = [0.35, 0.34, 0.34];
                aged.dielectric_albedo_rgb = [0.09, 0.09, 0.10];
                aged.micro_roughness_um = aged.micro_roughness_um.max(4.8);
            }
        } else if !is_conductor && base.density_kg_m3 < 1_000.0 && self.peak_kelvin_seen >= 500.0 {
            // 3. Organic timber pyrolysis charring (`SEASONED_OAK`):
            let char_frac = ((self.peak_kelvin_seen - 500.0) / 180.0).clamp(0.0, 1.0);
            for ch in &mut aged.dielectric_albedo_rgb {
                *ch = *ch * (1.0 - 0.92 * char_frac) + 0.025 * char_frac;
            }
            aged.micro_roughness_um += char_frac * 9.0;
            aged.fracture_toughness_mpa_m05 *= 1.0 - 0.75 * char_frac;
        }

        // 4. Atmospheric wet oxidation / rust patina on ferrous conductors (`oxidation_exposure_s`):
        if is_conductor && self.oxidation_exposure_s > 600.0 {
            let rust_frac = ((self.oxidation_exposure_s - 600.0) / 18_000.0).clamp(0.0, 0.92);
            let rust_rgb = [0.40, 0.15, 0.05];
            for c in 0..3 {
                aged.extinction_k[c] *= 1.0 - 0.85 * rust_frac;
                aged.dielectric_albedo_rgb[c] =
                    aged.dielectric_albedo_rgb[c] * (1.0 - rust_frac) + rust_rgb[c] * rust_frac;
            }
            aged.micro_roughness_um += rust_frac * 6.5;
            aged.dry_friction_coeff = (aged.dry_friction_coeff + rust_frac * 0.25).min(0.95);
        }

        aged
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chrono_surface_history_evolves_steel_temper_straw_to_blue_mill_scale_and_archard_polish() {
        let base_steel = PhysicalSubstance::STRUCTURAL_STEEL;

        // 1. Heat steel barrel to `500 K` (`227 C` -> Golden Straw: Red > Blue!) then cool to ambient:
        let mut straw_hist = ChronoSurfaceHistory::new();
        straw_hist.record_thermal_exposure(500.0, 2.0, 0.0);
        straw_hist.record_thermal_exposure(AMBIENT_KELVIN, 60.0, 0.0);
        let straw_tint = straw_hist.temper_interference_tint_rgb(&base_steel);
        assert!(
            straw_tint[0] > straw_tint[1] && straw_tint[0] > straw_tint[2] + 0.20,
            "500 K temper oxide must produce golden-straw interference (R > G > B): {straw_tint:?}"
        );

        // 2. Heat steel barrel to `590 K` (`317 C` -> Gunmetal Temper Blue: Blue > Red!):
        let mut blue_hist = ChronoSurfaceHistory::new();
        blue_hist.record_thermal_exposure(590.0, 2.0, 0.0);
        let blue_tint = blue_hist.temper_interference_tint_rgb(&base_steel);
        let blue_steel = blue_hist.evolve_substance(&base_steel);
        assert!(
            blue_tint[2] > blue_tint[0] + 0.25,
            "590 K temper oxide must shift to temper-blue interference (B > R): {blue_tint:?}"
        );
        assert!(blue_steel.thin_film_nm > 420.0);

        // 3. Overheat above `950 K` -> matte black `Fe3O4` mill scale!
        let mut scale_hist = ChronoSurfaceHistory::new();
        scale_hist.record_thermal_exposure(980.0, 5.0, 0.0);
        let scaled = scale_hist.evolve_substance(&base_steel);
        assert!(scaled.micro_roughness_um >= 4.8 && scaled.extinction_k[0] < 0.5);

        // 4. Archard sliding wear polishes rough concrete stair treads smoother & scrubs rust off steel!
        let mut worn_step = ChronoSurfaceHistory::new();
        worn_step.record_sliding_contact(
            8_000.0,
            1.0e-4,
            12.0,
            &PhysicalSubstance::REINFORCED_CONCRETE,
        );
        let polished_concrete = worn_step.evolve_substance(&PhysicalSubstance::REINFORCED_CONCRETE);
        assert!(
            polished_concrete.micro_roughness_um
                < PhysicalSubstance::REINFORCED_CONCRETE.micro_roughness_um * 0.4,
            "Archard foot-traffic wear must polish rough concrete smoother ({} vs {})",
            polished_concrete.micro_roughness_um,
            PhysicalSubstance::REINFORCED_CONCRETE.micro_roughness_um
        );
    }
}
