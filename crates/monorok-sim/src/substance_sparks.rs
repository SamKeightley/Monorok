//! Impact-spark [`GpuVfxEmitterCmd`] synthesis for a [`PhysicalSubstance`] (`PHY-010`).
//!
//! The material tensor stays in `monorok-core`. Building the GPU emitter packet lives here so
//! `monorok-core` does not depend on `monorok-rhi`.

use monorok_core::{PhysicalSubstance, Vec3};
use monorok_rhi::GpuVfxEmitterCmd;

/// Builds a blackbody impact-spark [`GpuVfxEmitterCmd`] from a [`PhysicalSubstance`].
pub trait SubstanceImpactSparks {
    /// Evaluates localized adiabatic shear-band flash heating from `impact_energy_joules`; if the
    /// flash temperature exceeds `self.spark_flash_kelvin`, synthesizes a physically colored
    /// [`GpuVfxEmitterCmd`] burst (`Some(cmd)`), otherwise returns `None` (e.g. wood, water, snow)!
    #[must_use]
    fn derive_impact_spark_emitter(
        &self,
        impact_origin: Vec3,
        impact_normal: Vec3,
        impact_energy_joules: f32,
        pool_first: u32,
        seed: u32,
    ) -> Option<GpuVfxEmitterCmd>;
}

impl SubstanceImpactSparks for PhysicalSubstance {
    fn derive_impact_spark_emitter(
        &self,
        impact_origin: Vec3,
        impact_normal: Vec3,
        impact_energy_joules: f32,
        pool_first: u32,
        seed: u32,
    ) -> Option<GpuVfxEmitterCmd> {
        if impact_energy_joules <= 0.05 {
            return None;
        }
        // Microscopic asperity shear volume `~ 0.25 mm^3 = 2.5e-10 m^3` absorbs ~15% of impact energy:
        let asperity_mass_kg = (self.density_kg_m3.max(100.0)) * 2.5e-10;
        let heat_cap = (asperity_mass_kg * self.specific_heat_j_kg_k.max(200.0)).max(1e-7);
        let delta_t_kelvin = (impact_energy_joules * 0.15) / heat_cap;
        let flash_kelvin = 293.15 + delta_t_kelvin.min(6_500.0);
        if flash_kelvin < self.spark_flash_kelvin {
            return None;
        }

        let bb = PhysicalSubstance::blackbody_linear_rgb(flash_kelvin);
        let emissive_gain = ((flash_kelvin - self.spark_flash_kelvin) / 600.0).clamp(1.5, 14.0);
        let n = impact_normal.normalize_or_zero();
        let dir = if n == Vec3::ZERO { Vec3::Y } else { n };
        let mech = self.derive_mechanical_props();
        let count = ((impact_energy_joules * 0.8) as u32).clamp(6, 96);
        let speed_max = (impact_energy_joules.sqrt() * 2.2).clamp(3.0, 22.0);

        Some(GpuVfxEmitterCmd {
            origin_spread: [impact_origin.x, impact_origin.y, impact_origin.z, 0.85],
            dir_speed_min: [dir.x, dir.y, dir.z, speed_max * 0.35],
            gravity_speed_max: [0.0, -9.81, 0.0, speed_max],
            physics_params: [0.45, 0.8, 1.6, mech.restitution],
            life_size_floor: [0.42, 0.035, 0.008, -1.0e9],
            tint_rgba: [
                bb[0] * emissive_gain,
                bb[1] * emissive_gain,
                bb[2] * emissive_gain,
                1.0,
            ],
            pool_range: [pool_first, 256, 0, count],
            stretch_seed_blend: [2.5_f32.to_bits(), seed, 1, 1],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steel_impact_strikes_blackbody_sparks_and_snow_does_not() {
        let steel = PhysicalSubstance::STRUCTURAL_STEEL;
        let snow = PhysicalSubstance::FRESH_SNOW;
        let spark = steel
            .derive_impact_spark_emitter(Vec3::ZERO, Vec3::Y, 25.0, 0, 7)
            .expect("expected pyrophoric steel sparks on 25 J impact");
        assert!(spark.tint_rgba[0] > 1.5);
        assert!(snow
            .derive_impact_spark_emitter(Vec3::ZERO, Vec3::Y, 25.0, 0, 7)
            .is_none());
    }
}
