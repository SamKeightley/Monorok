//! `#67` `SupersonicCrackBoomWavefront` (`PHY-036 · AUD-021`) — Ballistic Mach-Cone N-Wave Crack
//! & Acoustic Sniper Localization:
//! - A supersonic projectile (`v > c_s`, `Mach > 1`) sheds a conical shockwave (`sin μ = 1 / M`)
//!   whose normal wavefront detaches from the trajectory slightly upstream of the point of closest
//!   approach (`PCA`) and reaches an observer **before** the radial subsonic muzzle blast (`d / c_s`)!
//! - Computes Whitham N-wave peak overpressure (`ΔP_crack` in Pa & dB SPL), exact two-pulse arrival
//!   times `(t_crack_s, t_muzzle_thump_s)`, and **inverse acoustic rangefinding** from `Δt = t_thump - t_crack`.

use monorok_core::Vec3;

/// Two-wave acoustic arrival signature experienced by a listener or AI sensor (`PHY-036`, `AUD-021`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticShotArrival {
    /// Whether the projectile passed supersonically in a geometry that sheds a Mach cone onto the listener.
    pub heard_supersonic_crack: bool,
    /// Arrival time (seconds after trigger pull) of the ballistic N-wave crack (`None` if subsonic or behind muzzle).
    pub crack_arrival_s: Option<f32>,
    /// Arrival time (seconds after trigger pull) of the radial muzzle report (`distance_to_muzzle / c_s`).
    pub muzzle_thump_arrival_s: f32,
    /// Whitham N-wave shock overpressure in Pascals (`0.0` if subsonic).
    pub crack_overpressure_pa: f32,
    /// Characteristic N-wave pulse duration `T_n` in seconds (`~0.25–0.6 ms` for rifle bullets -> crisp `2–4 kHz` snap!).
    pub n_wave_duration_s: f32,
    /// Unit direction pointing FROM the listener TOWARD the apparent Mach-cone emission point (NOT the shooter!).
    pub crack_apparent_direction: Vec3,
    /// Closest perpendicular miss distance `b` (metres) between bullet path and listener.
    pub miss_distance_m: f32,
}

/// Acoustic counter-sniper fix derived from `(t_thump - t_crack)` and bullet trajectory/Mach cone (`PHY-036`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticShooterFix {
    pub estimated_range_m: f32,
    pub crack_to_thump_delay_s: f32,
}

/// First-Principles Supersonic Ballistic Crack & Muzzle-Thump Wavefront Solver (`#67`, `PHY-036 · AUD-021`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupersonicCrackBoomWavefront {
    pub speed_of_sound_mps: f32,
    pub ambient_pressure_pa: f32,
    pub projectile_caliber_m: f32,
    pub projectile_length_m: f32,
}

impl Default for SupersonicCrackBoomWavefront {
    fn default() -> Self {
        Self {
            speed_of_sound_mps: 340.3,
            ambient_pressure_pa: 101_325.0,
            projectile_caliber_m: 0.007_82,
            projectile_length_m: 0.031_5,
        }
    }
}

impl SupersonicCrackBoomWavefront {
    /// Evaluates the exact Mach-cone N-wave crack and subsonic muzzle-blast arrival at `listener_pos_m`
    /// for a shot fired from `muzzle_pos_m` with velocity `bullet_vel_mps` over segment length `max_flight_dist_m`.
    #[must_use]
    pub fn evaluate_shot_at_listener(
        &self,
        muzzle_pos_m: Vec3,
        bullet_vel_mps: Vec3,
        max_flight_dist_m: f32,
        listener_pos_m: Vec3,
    ) -> AcousticShotArrival {
        if !crate::vec3_is_finite(muzzle_pos_m)
            || !crate::vec3_is_finite(bullet_vel_mps)
            || !crate::vec3_is_finite(listener_pos_m)
            || !max_flight_dist_m.is_finite()
            || !self.speed_of_sound_mps.is_finite()
        {
            return AcousticShotArrival {
                heard_supersonic_crack: false,
                crack_arrival_s: None,
                muzzle_thump_arrival_s: 0.0,
                crack_overpressure_pa: 0.0,
                n_wave_duration_s: 0.0,
                crack_apparent_direction: Vec3::ZERO,
                miss_distance_m: 0.0,
            };
        }
        let c_s = self.speed_of_sound_mps.max(50.0);
        let to_listener = listener_pos_m - muzzle_pos_m;
        let muzzle_dist = to_listener.length();
        let muzzle_thump_arrival_s = muzzle_dist / c_s;

        let speed = bullet_vel_mps.length();
        if speed <= 1e-3 {
            return AcousticShotArrival {
                heard_supersonic_crack: false,
                crack_arrival_s: None,
                muzzle_thump_arrival_s,
                crack_overpressure_pa: 0.0,
                n_wave_duration_s: 0.0,
                crack_apparent_direction: Vec3::ZERO,
                miss_distance_m: muzzle_dist,
            };
        }

        let dir = bullet_vel_mps / speed;
        let along = to_listener.dot(dir);
        let closest_on_seg =
            muzzle_pos_m + dir * crate::safe_clamp(along, 0.0, max_flight_dist_m.max(0.0));
        let miss_vec = listener_pos_m - closest_on_seg;
        let miss_b = miss_vec.length();

        let mach = speed / c_s;
        if mach <= 1.01 {
            return AcousticShotArrival {
                heard_supersonic_crack: false,
                crack_arrival_s: None,
                muzzle_thump_arrival_s,
                crack_overpressure_pa: 0.0,
                n_wave_duration_s: 0.0,
                crack_apparent_direction: Vec3::ZERO,
                miss_distance_m: miss_b,
            };
        }

        // Exact Fermat minimum-time Mach-cone detachment station `s_emit` upstream of `along`:
        // `s_emit = along - b / sqrt(M² - 1)`!
        let beta = (mach * mach - 1.0).sqrt();
        let perp_vec = to_listener - dir * along;
        let b_perp = perp_vec.length().max(0.05);
        let s_emit = along - b_perp / beta;

        if !s_emit.is_finite() || s_emit < 0.0 || s_emit > max_flight_dist_m {
            return AcousticShotArrival {
                heard_supersonic_crack: false,
                crack_arrival_s: None,
                muzzle_thump_arrival_s,
                crack_overpressure_pa: 0.0,
                n_wave_duration_s: 0.0,
                crack_apparent_direction: Vec3::ZERO,
                miss_distance_m: miss_b,
            };
        }

        let emit_pt = muzzle_pos_m + dir * s_emit;
        let acoustic_leg_m = (listener_pos_m - emit_pt).length();
        let t_crack = (s_emit / speed) + (acoustic_leg_m / c_s);

        // Whitham (1952) supersonic projectile N-wave shock overpressure:
        // `ΔP / P_0 = 0.53 * (M² - 1)^(1/8) * (d / l^(1/4)) / b^(3/4)`
        let d = self.projectile_caliber_m.max(1e-3);
        let l = self.projectile_length_m.max(d);
        let dp_ratio =
            0.53 * (mach * mach - 1.0).powf(0.125) * d / (l.powf(0.25) * b_perp.powf(0.75));
        let crack_pa = self.ambient_pressure_pa * dp_ratio;
        let n_wave_dur = (1.82 * mach * d * b_perp.powf(0.25))
            / (c_s * (mach * mach - 1.0).powf(0.375) * l.powf(0.25));

        AcousticShotArrival {
            heard_supersonic_crack: true,
            crack_arrival_s: Some(t_crack),
            muzzle_thump_arrival_s,
            crack_overpressure_pa: crack_pa,
            n_wave_duration_s: n_wave_dur,
            crack_apparent_direction: (emit_pt - listener_pos_m).normalize_or_zero(),
            miss_distance_m: miss_b,
        }
    }

    /// Inverse acoustic rangefinder: estimates shooter distance `R` from the measured `t_thump - t_crack`
    /// time lag assuming nominal average supersonic projectile speed `avg_bullet_speed_mps` (`R ≈ Δt / (1/c_s - 1/v)`).
    #[must_use]
    pub fn estimate_shooter_range_from_lag(
        &self,
        t_crack_s: f32,
        t_muzzle_thump_s: f32,
        avg_bullet_speed_mps: f32,
    ) -> Option<AcousticShooterFix> {
        if !t_crack_s.is_finite()
            || !t_muzzle_thump_s.is_finite()
            || !avg_bullet_speed_mps.is_finite()
            || !self.speed_of_sound_mps.is_finite()
        {
            return None;
        }
        let dt = t_muzzle_thump_s - t_crack_s;
        let c_s = self.speed_of_sound_mps.max(50.0);
        if dt <= 0.0 || avg_bullet_speed_mps <= c_s * 1.02 {
            return None;
        }
        let slowness_diff = (1.0 / c_s) - (1.0 / avg_bullet_speed_mps);
        Some(AcousticShooterFix {
            estimated_range_m: dt / slowness_diff.max(1e-6),
            crack_to_thump_delay_s: dt,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supersonic_rifle_crack_arrives_before_muzzle_thump_and_localizes_sniper_range() {
        let wave = SupersonicCrackBoomWavefront::default();
        // Sniper at z = 0 fires at 820 m/s toward target near z = -400 m (1.5 m miss to the right):
        let arrival = wave.evaluate_shot_at_listener(
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -820.0),
            600.0,
            Vec3::new(1.5, 0.0, -400.0),
        );
        assert!(arrival.heard_supersonic_crack);
        let t_crack = arrival.crack_arrival_s.unwrap();
        // Bullet flight ~ 0.49 s; muzzle sound takes 400 / 340.3 ~ 1.175 s!
        assert!(t_crack < 0.52 && arrival.muzzle_thump_arrival_s > 1.15);
        assert!(arrival.crack_overpressure_pa > 80.0);
        // Apparent crack direction points sideways/back toward the Mach cone (`-X`), NOT straight at muzzle!
        assert!(arrival.crack_apparent_direction.x < -0.5);

        let fix = wave
            .estimate_shooter_range_from_lag(t_crack, arrival.muzzle_thump_arrival_s, 820.0)
            .unwrap();
        assert!((fix.estimated_range_m - 400.0).abs() < 8.0);

        // Subsonic 9mm (`300 m/s < 340.3 m/s`) produces NO supersonic crack!
        let subsonic = wave.evaluate_shot_at_listener(
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -300.0),
            200.0,
            Vec3::new(1.0, 0.0, -100.0),
        );
        assert!(!subsonic.heard_supersonic_crack && subsonic.crack_arrival_s.is_none());
    }
}
