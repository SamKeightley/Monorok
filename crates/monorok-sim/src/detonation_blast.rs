//! `#69` `DetonationBlastWaveField` (`PHY-038 · AUD-022`) — First-Principles Detonation Continuum:
//! - Hopkinson–Cranz cube-root scaled distance `Z = R / W_TNT^(1/3)` + Kingery–Bulmash peak incident
//!   overpressure `P_so(Z)` and arrival time `t_a(Z)`,
//! - **Friedlander Blast Waveform** `P(t) = P_s (1 - τ) exp(-b τ)`:
//!   - `τ < 1`: supersonic **positive crush phase** pushing objects radially *away* from the charge,
//!   - `τ > 1`: rarefaction **negative suction phase** (`P(t) < 0`) pulling shattered window glass,
//!     dust, and light fragments **backward toward the blast center**!
//! - **Mach-Stem Ground Triple-Point Reflection:** Airbursts above a rigid ground plane coalesce below
//!   `~40°` incidence into a `1.7x–2.0x` horizontal Mach stem,
//! - **Gurney Casing Shrapnel Equation** (`V_frag = sqrt(2E) / sqrt(M/C + 1/2)` for cylindrical shells),
//! - **Enclosed-Room Quasi-Static Gas Pressure (`QSP`)** amplification inside confined bunker/room volumes.

use monorok_math::Vec3;

/// Instantaneous blast pressure & vector impulse sample at `(world_pos, elapsed_s)` (`PHY-038`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FriedlanderSample {
    /// Instantaneous gauge overpressure in Pascals (`+` = outward crush, `-` = inward rarefaction suction!).
    pub overpressure_pa: f32,
    /// Instantaneous force-per-unit-area vector (`Pa * normal`, flips inward during suction phase!).
    pub pressure_vector_pa: Vec3,
    pub shock_arrived: bool,
    pub in_negative_suction_phase: bool,
}

/// Summary physical report at a target point `R` from a detonation (`PHY-038`, `AUD-022`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlastEvaluationReport {
    pub distance_m: f32,
    pub hopkinson_scaled_z: f32,
    pub arrival_time_s: f32,
    pub positive_duration_s: f32,
    /// Peak positive shock overpressure including ground Mach-stem reflection (`Pa`).
    pub peak_overpressure_pa: f32,
    /// Peak negative rarefaction suction underpressure (`Pa`, positive magnitude).
    pub peak_negative_suction_pa: f32,
    /// Confined-room quasi-static gas overpressure (`Pa`, `0.0` outdoors).
    pub enclosed_room_qsp_pa: f32,
    /// Mach-stem ground reflection multiplier (`1.0` free-air, up to `1.95` inside triple-point stem).
    pub mach_stem_multiplier: f32,
    /// Gurney initial casing fragment velocity (`m/s`).
    pub gurney_fragment_speed_mps: f32,
    pub shatters_annealed_glass: bool,
    pub ruptures_eardrum_threshold: bool,
}

/// First-Principles High-Explosive Detonation, Friedlander Suction, Mach-Stem & Gurney Field (`#69`, `PHY-038`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetonationBlastWaveField {
    pub origin_m: Vec3,
    /// Equivalent TNT charge mass in kilograms (`W_TNT`).
    pub tnt_equivalent_kg: f32,
    /// Metal casing mass in kilograms (`M`, `0.0` for bare charge).
    pub casing_mass_kg: f32,
    /// Characteristic Gurney velocity `sqrt(2E)` in m/s (`~2440 m/s` TNT, `~2830 m/s` Comp-B / RDX).
    pub gurney_characteristic_mps: f32,
    /// Optional rigid ground elevation `y` (`Some(0.0)` enables airburst Mach-stem ground reflection).
    pub ground_plane_y: Option<f32>,
    /// Optional enclosed room interior air volume in `m³` (`None` = open-air outdoors).
    pub enclosed_room_volume_m3: Option<f32>,
    pub ambient_sound_speed_mps: f32,
}

impl DetonationBlastWaveField {
    /// Standard fragmentation hand grenade (`0.18 kg` Comp-B explosive inside `0.21 kg` serrated steel shell).
    #[must_use]
    pub const fn frag_grenade(origin_m: Vec3) -> Self {
        Self {
            origin_m,
            tnt_equivalent_kg: 0.24,
            casing_mass_kg: 0.21,
            gurney_characteristic_mps: 2_750.0,
            ground_plane_y: Some(0.0),
            enclosed_room_volume_m3: None,
            ambient_sound_speed_mps: 343.0,
        }
    }

    /// `155 mm` HE artillery shell airburst (`10.8 kg` TNT equivalent inside `32 kg` forged steel body).
    #[must_use]
    pub const fn artillery_155mm_he(origin_m: Vec3) -> Self {
        Self {
            origin_m,
            tnt_equivalent_kg: 10.8,
            casing_mass_kg: 32.0,
            gurney_characteristic_mps: 2_830.0,
            ground_plane_y: Some(0.0),
            enclosed_room_volume_m3: None,
            ambient_sound_speed_mps: 343.0,
        }
    }

    /// Gurney cylindrical casing initial fragment launch speed: `V = sqrt(2E) / sqrt(M / C + 0.5)`.
    #[must_use]
    pub fn gurney_fragment_velocity_mps(&self) -> f32 {
        if self.casing_mass_kg <= 1e-4 || self.tnt_equivalent_kg <= 1e-5 {
            return 0.0;
        }
        let m_over_c = self.casing_mass_kg / self.tnt_equivalent_kg;
        self.gurney_characteristic_mps / (m_over_c + 0.5).sqrt()
    }

    /// Evaluates peak shock, Mach-stem amplification, negative suction, and enclosed-room QSP at `target_m`.
    #[must_use]
    pub fn evaluate_at_point(&self, target_m: Vec3) -> BlastEvaluationReport {
        let w = self.tnt_equivalent_kg.max(1e-4);
        let w_cbrt = w.cbrt();
        let delta = target_m - self.origin_m;
        let r = delta.length().max(0.15);
        let z = r / w_cbrt;

        // Kinney & Graham (1985) analytical free-air incident overpressure `P_so / P_0`:
        let z2 = z * z;
        let num = 808.0 * (1.0 + (z / 4.5).powi(2));
        let den = (1.0 + (z / 0.048).powi(2)).sqrt()
            * (1.0 + (z / 0.32).powi(2)).sqrt()
            * (1.0 + (z / 1.35).powi(2)).sqrt();
        let free_air_pa = 101_325.0 * (num / den.max(1e-4));

        // Mach-stem ground reflection amplification:
        // Surface bursts double effective hemispherical yield (`~1.8x` pressure); low airbursts form a
        // coalesced Mach stem where incidence angle against ground `< 42 deg`!
        let mach_mult = if let Some(gy) = self.ground_plane_y {
            let hob = (self.origin_m.y - gy).max(0.0);
            let horiz_r = Vec3::new(delta.x, 0.0, delta.z).length().max(0.05);
            let target_h = (target_m.y - gy).max(0.0);
            if hob < 0.25 * w_cbrt {
                1.82
            } else {
                let incidence_deg = horiz_r.atan2(hob).to_degrees();
                // Mach stem forms when grazing incidence `>= 48 deg` from vertical (`> 48 deg` here) and target is inside stem height:
                let stem_height_m = 0.07 * (horiz_r - hob * 0.9).max(0.0) * w_cbrt.max(0.5);
                if incidence_deg >= 48.0 && target_h <= stem_height_m + 1.8 {
                    1.92
                } else {
                    1.18 + 0.22 / (1.0 + z2 * 0.1)
                }
            }
        } else {
            1.0
        };

        let peak_pa = free_air_pa * mach_mult;
        // Supersonic shock speed exceeds `c_0`: average shock Mach factor `M_avg`:
        let c0 = self.ambient_sound_speed_mps.max(100.0);
        let avg_shock_speed = c0 * (1.0 + (peak_pa / 240_000.0).min(4.5)).sqrt();
        let arrival_s = r / avg_shock_speed;
        let t_pos_s = (w_cbrt * 0.0018 * z.sqrt()).clamp(0.0008, 0.25);

        // Friedlander decay parameter `b` increases closer to charge; negative phase peak occurs at `τ = 1 + 1/b`:
        let b = (1.1 + 3.2 / (1.0 + z)).clamp(1.1, 4.3);
        let neg_peak_pa = peak_pa * (1.0 / b) * (-(1.0 + b)).exp() * 3.5;

        // UFC 3-340-02 confined-room Quasi-Static Gas Pressure (`QSP ≈ 2.2e6 * (W / V)^0.72` Pa):
        let qsp_pa = self.enclosed_room_volume_m3.map_or(0.0, |vol| {
            let loading = w / vol.max(1.0);
            2.25e6 * loading.powf(0.72)
        });

        BlastEvaluationReport {
            distance_m: r,
            hopkinson_scaled_z: z,
            arrival_time_s: arrival_s,
            positive_duration_s: t_pos_s,
            peak_overpressure_pa: peak_pa,
            peak_negative_suction_pa: neg_peak_pa,
            enclosed_room_qsp_pa: qsp_pa,
            mach_stem_multiplier: mach_mult,
            gurney_fragment_speed_mps: self.gurney_fragment_velocity_mps(),
            shatters_annealed_glass: (peak_pa + qsp_pa) >= 3_500.0, // ~0.5 psi window breakage
            ruptures_eardrum_threshold: (peak_pa + qsp_pa) >= 34_500.0, // ~5 psi tympanic threshold
        }
    }

    /// Samples the time-resolved **Friedlander Blast Wave** `P(t) = P_s (1 - τ) e^(-b τ)` at `elapsed_s`
    /// after detonation: returns outward `+normal` crush pressure for `0 <= τ < 1`, and **inward `-normal`
    /// suction pressure** for `1 < τ < 3.5`!
    #[must_use]
    pub fn sample_friedlander_wave(&self, target_m: Vec3, elapsed_s: f32) -> FriedlanderSample {
        let rep = self.evaluate_at_point(target_m);
        if elapsed_s < rep.arrival_time_s {
            return FriedlanderSample {
                overpressure_pa: 0.0,
                pressure_vector_pa: Vec3::ZERO,
                shock_arrived: false,
                in_negative_suction_phase: false,
            };
        }
        let tau = (elapsed_s - rep.arrival_time_s) / rep.positive_duration_s.max(1e-5);
        if tau > 4.0 {
            return FriedlanderSample {
                overpressure_pa: rep.enclosed_room_qsp_pa,
                pressure_vector_pa: Vec3::ZERO,
                shock_arrived: true,
                in_negative_suction_phase: false,
            };
        }
        let b = (1.1 + 3.2 / (1.0 + rep.hopkinson_scaled_z)).clamp(1.1, 4.3);
        let p_friedlander = rep.peak_overpressure_pa * (1.0 - tau) * (-b * tau).exp();
        let radial_out = (target_m - self.origin_m).normalize_or_zero();
        FriedlanderSample {
            overpressure_pa: p_friedlander + rep.enclosed_room_qsp_pa,
            pressure_vector_pa: radial_out * p_friedlander,
            shock_arrived: true,
            in_negative_suction_phase: p_friedlander < 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn friedlander_blast_exhibits_positive_crush_negative_inward_suction_mach_stem_gurney_and_bunker_qsp(
    ) {
        let airburst = DetonationBlastWaveField::artillery_155mm_he(Vec3::new(0.0, 3.5, 0.0));
        let target = Vec3::new(12.0, 1.0, 0.0);
        let rep = airburst.evaluate_at_point(target);

        // 1. Mach-stem ground reflection amplifies low-angle airburst over free-air (`> 1.8x`)!
        assert!(rep.mach_stem_multiplier > 1.8);
        assert!(rep.shatters_annealed_glass && rep.ruptures_eardrum_threshold);
        // 2. Gurney casing velocity for 155mm HE (`M/C ~ 2.96`) is ~1500 m/s!
        assert!((1_350.0..=1_700.0).contains(&rep.gurney_fragment_speed_mps));

        // 3. Positive crush phase (`tau = 0.2`) pushes +X AWAY from blast;
        //    Negative rarefaction suction (`tau = 1.6`) pulls -X BACKWARD toward blast!
        let t_pos = rep.arrival_time_s + 0.2 * rep.positive_duration_s;
        let t_neg = rep.arrival_time_s + 1.6 * rep.positive_duration_s;
        let crush = airburst.sample_friedlander_wave(target, t_pos);
        let suction = airburst.sample_friedlander_wave(target, t_neg);
        assert!(crush.overpressure_pa > 10_000.0 && crush.pressure_vector_pa.x > 0.0);
        assert!(
            suction.in_negative_suction_phase
                && suction.overpressure_pa < 0.0
                && suction.pressure_vector_pa.x < 0.0
        );

        // 4. Confined bunker (`24 m³`) amplifies a small frag grenade via Quasi-Static Gas Pressure!
        let mut bunker_grenade = DetonationBlastWaveField::frag_grenade(Vec3::ZERO);
        let open_rep = bunker_grenade.evaluate_at_point(Vec3::new(4.6, 1.0, 0.0));
        bunker_grenade.enclosed_room_volume_m3 = Some(24.0);
        let bunker_rep = bunker_grenade.evaluate_at_point(Vec3::new(4.6, 1.0, 0.0));
        assert!(bunker_rep.enclosed_room_qsp_pa > 45_000.0);
        assert!(!open_rep.ruptures_eardrum_threshold && bunker_rep.ruptures_eardrum_threshold);
    }
}
