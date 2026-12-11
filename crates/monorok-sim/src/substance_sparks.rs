//! Impact-spark bursts for a [`PhysicalSubstance`] (`PHY-010`).
//!
//! The material tensor stays in `monorok-core`. A burst is a physical particle description.
//! Packing it into a GPU emitter command happens at the scene boundary, so this crate does
//! not depend on `monorok-rhi`.

use monorok_core::{PhysicalSubstance, Vec3};

/// CPU-side particle burst produced by a simulator.
///
/// Fields match the renderer emitter layout one-to-one. `pool_first` is the caller's slot
/// in the particle pool, not a GPU handle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleBurst {
    pub origin: Vec3,
    pub spread_rad: f32,
    pub direction: Vec3,
    pub speed_min: f32,
    pub gravity: Vec3,
    pub speed_max: f32,
    pub drag: f32,
    pub curl_strength: f32,
    pub curl_frequency: f32,
    pub restitution: f32,
    pub lifetime_sec: f32,
    pub start_size: f32,
    pub end_size: f32,
    pub floor_y: f32,
    pub tint_rgba: [f32; 4],
    pub pool_first: u32,
    pub pool_capacity: u32,
    pub spawn_count: u32,
    pub velocity_stretch: f32,
    pub seed: u32,
    pub blend_mode: u32,
    pub flags: u32,
}

/// Builds a blackbody impact-spark [`ParticleBurst`] from a [`PhysicalSubstance`].
pub trait SubstanceImpactSparks {
    /// Evaluates localized adiabatic shear-band flash heating from `impact_energy_joules`.
    /// Returns a burst when the flash exceeds `self.spark_flash_kelvin`, and `None` otherwise
    /// (wood, water, snow).
    #[must_use]
    fn derive_impact_spark(
        &self,
        impact_origin: Vec3,
        impact_normal: Vec3,
        impact_energy_joules: f32,
        pool_first: u32,
        seed: u32,
    ) -> Option<ParticleBurst>;
}

impl SubstanceImpactSparks for PhysicalSubstance {
    fn derive_impact_spark(
        &self,
        impact_origin: Vec3,
        impact_normal: Vec3,
        impact_energy_joules: f32,
        pool_first: u32,
        seed: u32,
    ) -> Option<ParticleBurst> {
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

        Some(ParticleBurst {
            origin: impact_origin,
            spread_rad: 0.85,
            direction: dir,
            speed_min: speed_max * 0.35,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            speed_max,
            drag: 0.45,
            curl_strength: 0.8,
            curl_frequency: 1.6,
            restitution: mech.restitution,
            lifetime_sec: 0.42,
            start_size: 0.035,
            end_size: 0.008,
            floor_y: -1.0e9,
            tint_rgba: [
                bb[0] * emissive_gain,
                bb[1] * emissive_gain,
                bb[2] * emissive_gain,
                1.0,
            ],
            pool_first,
            pool_capacity: 256,
            spawn_count: count,
            velocity_stretch: 2.5,
            seed,
            blend_mode: 1,
            flags: 1,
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
            .derive_impact_spark(Vec3::ZERO, Vec3::Y, 25.0, 0, 7)
            .expect("expected pyrophoric steel sparks on 25 J impact");
        assert!(spark.tint_rgba[0] > 1.5);
        assert!(snow
            .derive_impact_spark(Vec3::ZERO, Vec3::Y, 25.0, 0, 7)
            .is_none());
    }
}
