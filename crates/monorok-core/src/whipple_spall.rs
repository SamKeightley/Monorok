//! Hypervelocity (`7–15 km/s`) Whipple-Shield Spallation & Kessler Debris Clouds (`SPEC.md ASTRO-008`, `PHY-032`).
//!
//! Contrasts **spaced Christiansen Whipple shields** (thin sacrificial outer bumper that shocks a
//! `10 km/s` orbital projectile into an expanding vapor/melt cloud caught by rear Kevlar/Al wall)
//! against **monolithic armor** (which suffers catastrophic interior spallation at equal areal mass!),
//! and computes **Gabbard Keplerian debris ring** antipodal pinch-point intersection times.

/// Outcome of a hypervelocity (`> 3 km/s`) orbital impact (`ASTRO-008`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HypervelocityImpactOutcome {
    pub impact_kinetic_energy_kj: f32,
    pub bumper_vaporized_projectile: bool,
    pub critical_projectile_diameter_cm: f32,
    pub rear_hull_perforated: bool,
    pub interior_spall_fragments: u32,
    pub debris_antipodal_return_s: f32,
}

/// Shield configuration (`Whipple` spaced bumper vs single monolithic plate, `ASTRO-008`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhippleHypervelocitySpall {
    /// Sacrificial outer bumper thickness (`cm`; `0.0` = unshielded monolithic hull!).
    pub bumper_thickness_cm: f32,
    /// Vacuum/Nextel standoff gap between bumper and pressure hull (`cm`).
    pub standoff_gap_cm: f32,
    /// Rear pressure-wall thickness (`cm`).
    pub rear_wall_thickness_cm: f32,
    pub rear_wall_yield_ksi: f32,
}

impl WhippleHypervelocitySpall {
    /// ISS-class lightweight stuffed Whipple shield (`0.20 cm` bumper + `15 cm` gap + `0.48 cm` wall).
    pub const STUFFED_WHIPPLE_SHIELD: Self = Self {
        bumper_thickness_cm: 0.20,
        standoff_gap_cm: 15.0,
        rear_wall_thickness_cm: 0.48,
        rear_wall_yield_ksi: 46.0,
    };

    /// Heavier single-plate monolithic hull (`1.00 cm` solid aluminum, `0` standoff).
    pub const MONOLITHIC_SOLID_PLATE: Self = Self {
        bumper_thickness_cm: 0.0,
        standoff_gap_cm: 0.0,
        rear_wall_thickness_cm: 1.00,
        rear_wall_yield_ksi: 46.0,
    };

    /// Evaluates Christiansen hypervelocity ballistic limit (`> 7 km/s` melt/vapor regime) vs
    /// Cour-Palais monolithic cratering, plus orbital half-period debris pinch return time.
    #[must_use]
    pub fn evaluate_impact(
        &self,
        projectile_diameter_cm: f32,
        projectile_density_g_cm3: f32,
        impact_speed_km_s: f32,
        orbit_semi_major_m: f64,
        planet_mu_m3_s2: f64,
    ) -> HypervelocityImpactOutcome {
        let d_cm = projectile_diameter_cm.max(0.01);
        let rho_p = projectile_density_g_cm3.max(0.5);
        let v_kms = impact_speed_km_s.max(0.1);

        let r_m = (d_cm * 0.01) * 0.5;
        let vol_m3 = (4.0 / 3.0) * std::f32::consts::PI * r_m.powi(3);
        let mass_kg = vol_m3 * (rho_p * 1_000.0);
        let v_mps = v_kms * 1_000.0;
        let ke_kj = 0.5 * mass_kg * v_mps * v_mps * 0.001;

        let vaporized =
            self.bumper_thickness_cm >= d_cm * 0.15 && v_kms >= 6.5 && self.standoff_gap_cm >= 4.0;
        let d_crit_cm = if vaporized {
            // Christiansen hypervelocity Whipple equation (`d_c` INCREASES with `v^(2/3)` as slug vaporizes!):
            3.918
                * self.rear_wall_thickness_cm.powf(2.0 / 3.0)
                * self.standoff_gap_cm.powf(1.0 / 3.0)
                * (self.rear_wall_yield_ksi / 40.0).powf(1.0 / 3.0)
                / (rho_p.powf(1.0 / 3.0) * (7.0 / v_kms).powf(2.0 / 3.0))
                * 0.32
        } else {
            // Monolithic plate: kinetic crater depth scales against thickness (`d_c` drops sharply at 10 km/s!):
            (self.rear_wall_thickness_cm / (1.85 * rho_p.powf(0.5) * v_kms.powf(2.0 / 3.0)))
                .max(0.02)
        };

        let perforated = d_cm > d_crit_cm;
        let spall = if perforated {
            if vaporized {
                6
            } else {
                38
            }
        } else {
            0
        };

        // Gabbard debris cloud re-converges at the antipodal orbital pinch node in `T_orbit / 2`:
        let half_orbit_s = (std::f64::consts::PI
            * (orbit_semi_major_m.max(1.0).powi(3) / planet_mu_m3_s2.max(1.0)).sqrt())
            as f32;

        HypervelocityImpactOutcome {
            impact_kinetic_energy_kj: ke_kj,
            bumper_vaporized_projectile: vaporized,
            critical_projectile_diameter_cm: d_crit_cm,
            rear_hull_perforated: perforated,
            interior_spall_fragments: spall,
            debris_antipodal_return_s: half_orbit_s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lighter_whipple_bumper_stops_10kms_orbital_slug_that_perforates_heavier_monolithic_armor() {
        let mu_earth = 3.986e14_f64;
        let r_leo = 6_771_000.0_f64;

        // 1.1 cm aluminum debris fragment at 10.5 km/s:
        let whipple = WhippleHypervelocitySpall::STUFFED_WHIPPLE_SHIELD
            .evaluate_impact(1.1, 2.7, 10.5, r_leo, mu_earth);
        let monolithic = WhippleHypervelocitySpall::MONOLITHIC_SOLID_PLATE
            .evaluate_impact(1.1, 2.7, 10.5, r_leo, mu_earth);

        // Whipple (`0.68 cm` total metal) vaporizes slug & holds pressure; monolithic (`1.00 cm`) perforates!
        assert!(whipple.bumper_vaporized_projectile);
        assert!(!whipple.rear_hull_perforated);
        assert_eq!(whipple.interior_spall_fragments, 0);

        assert!(monolithic.rear_hull_perforated);
        assert!(monolithic.interior_spall_fragments > 20);
        // Antipodal LEO debris pinch node occurs ~46 minutes (~2,775 s) later!
        assert!(
            monolithic.debris_antipodal_return_s > 2_650.0
                && monolithic.debris_antipodal_return_s < 2_900.0
        );
    }
}
