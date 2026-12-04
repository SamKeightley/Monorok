//! `#68` `BallisticInterceptEnvelope` (`PHY-037 · AI-020`) — Atmosphere-Coupled Ballistic Fire Control,
//! High/Low-Arc Plunging Trajectories & `MRSI` (`Multiple Rounds Simultaneous Impact`) Salvo Solver:
//! - Iteratively solves 3D elevation + azimuth aim vectors through real Mach drag, crosswind, spin-drift,
//!   and moving-target lead using [`ExternalBallisticsSolver6Dof`],
//! - Supports both flat **Direct-Fire (`LowArc`, `< 45°`)** and steep **Plunging Mortar (`HighArc`, `> 45°`)**
//!   solutions over walls/terrain,
//! - Schedules **Time-On-Target (`MRSI`)** multi-elevation salvos from a single launcher so steep and flat
//!   shells arrive on the exact same millisecond, plus `CEP_50` dispersion radius estimation.

use monorok_core::Vec3;
use monorok_physics::{BallisticAtmosphere, BallisticProjectileSpec, ExternalBallisticsSolver6Dof};

/// Trajectory family branch (`PHY-037`, `AI-020`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FireControlArc {
    /// Flat direct-fire trajectory (`elevation < 45°`, minimum time of flight).
    LowArc,
    /// Steep plunging mortar/howitzer trajectory (`elevation > 45°`, clears tall cover).
    HighArc,
}

/// Converged 3D atmospheric ballistic firing solution (`PHY-037`, `AI-020`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FireControlSolution {
    pub arc: FireControlArc,
    pub launch_direction: Vec3,
    pub elevation_rad: f32,
    pub azimuth_rad: f32,
    pub time_of_flight_s: f32,
    pub predicted_intercept_m: Vec3,
    pub apex_altitude_m: f32,
    pub residual_miss_m: f32,
    /// Estimated 50% Circular Error Probable (`CEP_50`, metres) from velocity & wind uncertainty.
    pub cep_50_m: f32,
}

/// Single shot inside a synchronized `MRSI` (`Multiple Rounds Simultaneous Impact`) salvo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MrsiSalvoEntry {
    pub fire_delay_s: f32,
    pub muzzle_speed_mps: f32,
    pub solution: FireControlSolution,
}

/// Atmosphere-Coupled Ballistic Fire-Control & `MRSI` Envelope Solver (`#68`, `PHY-037 · AI-020`).
#[derive(Clone, Copy, Debug)]
pub struct BallisticInterceptEnvelope {
    pub solver: ExternalBallisticsSolver6Dof,
    pub integration_dt_s: f32,
    pub velocity_sd_mps: f32,
    pub wind_gust_sd_mps: f32,
}

impl Default for BallisticInterceptEnvelope {
    fn default() -> Self {
        Self {
            solver: ExternalBallisticsSolver6Dof {
                projectile: BallisticProjectileSpec {
                    mass_kg: 4.2,
                    caliber_m: 0.081,
                    length_m: 0.38,
                    form_factor: 1.05,
                    rifling_twist_m_per_turn: 0.0, // Fin-stabilized mortar bomb / artillery shell
                    ..BallisticProjectileSpec::RIFLE_762_MATCH
                },
                atmosphere: BallisticAtmosphere::default(),
            },
            integration_dt_s: 0.025,
            velocity_sd_mps: 1.2,
            wind_gust_sd_mps: 1.5,
        }
    }
}

impl BallisticInterceptEnvelope {
    /// Simulates a trial shot until its horizontal distance matches `target_horiz_dist` (for `LowArc`)
    /// or after passing apex descending through `target.y` (for `HighArc`), returning `(pos_at_plane, tof, apex_y)`.
    fn trace_trial(
        &self,
        muzzle_pos: Vec3,
        muzzle_speed: f32,
        az_rad: f32,
        el_rad: f32,
        arc: FireControlArc,
        target_pos: Vec3,
    ) -> (Vec3, f32, f32) {
        let ce = el_rad.cos();
        let dir = Vec3::new(az_rad.sin() * ce, el_rad.sin(), az_rad.cos() * ce).normalize_or_zero();
        let mut st = self.solver.launch(muzzle_pos, dir * muzzle_speed);
        let dt = self.integration_dt_s.clamp(0.005, 0.05);
        let target_h = Vec3::new(
            target_pos.x - muzzle_pos.x,
            0.0,
            target_pos.z - muzzle_pos.z,
        )
        .length()
        .max(0.1);
        let mut apex_y = muzzle_pos.y;
        let mut passed_apex = false;

        for _ in 0..1600 {
            let prev_pos = st.position_m;
            let prev_t = st.time_of_flight_s;
            self.solver.step_rk4(&mut st, dt);
            if st.position_m.y > apex_y {
                apex_y = st.position_m.y;
            } else if st.velocity_mps.y < 0.0 {
                passed_apex = true;
            }

            match arc {
                FireControlArc::LowArc => {
                    let h_prev =
                        Vec3::new(prev_pos.x - muzzle_pos.x, 0.0, prev_pos.z - muzzle_pos.z)
                            .length();
                    let h_now = Vec3::new(
                        st.position_m.x - muzzle_pos.x,
                        0.0,
                        st.position_m.z - muzzle_pos.z,
                    )
                    .length();
                    if h_now >= target_h && h_now > h_prev {
                        let frac = ((target_h - h_prev) / (h_now - h_prev)).clamp(0.0, 1.0);
                        return (
                            prev_pos.lerp(st.position_m, frac),
                            prev_t + frac * dt,
                            apex_y,
                        );
                    }
                    if passed_apex && st.position_m.y < target_pos.y - 25.0 {
                        break;
                    }
                }
                FireControlArc::HighArc => {
                    if passed_apex
                        && st.position_m.y <= target_pos.y
                        && prev_pos.y >= st.position_m.y
                    {
                        let denom = (prev_pos.y - st.position_m.y).max(1e-5);
                        let frac = ((prev_pos.y - target_pos.y) / denom).clamp(0.0, 1.0);
                        return (
                            prev_pos.lerp(st.position_m, frac),
                            prev_t + frac * dt,
                            apex_y,
                        );
                    }
                }
            }
        }
        (st.position_m, st.time_of_flight_s, apex_y)
    }

    /// Solves a 3D drag + wind + moving-target firing solution for either `LowArc` or `HighArc`.
    #[must_use]
    pub fn solve_intercept(
        &self,
        muzzle_pos_m: Vec3,
        muzzle_speed_mps: f32,
        target_pos_m: Vec3,
        target_vel_mps: Vec3,
        arc: FireControlArc,
    ) -> Option<FireControlSolution> {
        if muzzle_speed_mps <= 1.0 {
            return None;
        }
        let g = self.solver.atmosphere.gravity_mps2.length().max(0.1);
        let init_delta = target_pos_m - muzzle_pos_m;
        let init_h = Vec3::new(init_delta.x, 0.0, init_delta.z).length().max(0.5);
        let mut az = init_delta.x.atan2(init_delta.z);
        let mut est_tof = match arc {
            FireControlArc::LowArc => init_h / (muzzle_speed_mps * 0.85),
            FireControlArc::HighArc => (1.85 * muzzle_speed_mps) / g,
        };

        // Outer loop refines windage azimuth + moving-target TOF; inner bracketed bisection solves
        // exact elevation `el` with guaranteed monotone convergence through atmospheric drag!
        let mut el = match arc {
            FireControlArc::LowArc => 0.25_f32,
            FireControlArc::HighArc => 1.25_f32,
        };

        for _outer in 0..5 {
            let lead_target = target_pos_m + target_vel_mps * est_tof;
            let lead_delta = lead_target - muzzle_pos_m;
            let lead_h = Vec3::new(lead_delta.x, 0.0, lead_delta.z).length().max(0.5);
            let target_az = lead_delta.x.atan2(lead_delta.z);

            let (mut lo, mut hi) = match arc {
                FireControlArc::LowArc => (-0.70_f32, 0.76_f32),
                FireControlArc::HighArc => (0.76_f32, 1.565_f32),
            };
            for _ in 0..14 {
                let mid = f32::midpoint(lo, hi);
                let (hit_pos, _, _) =
                    self.trace_trial(muzzle_pos_m, muzzle_speed_mps, az, mid, arc, lead_target);
                match arc {
                    FireControlArc::LowArc => {
                        let reached_h =
                            Vec3::new(hit_pos.x - muzzle_pos_m.x, 0.0, hit_pos.z - muzzle_pos_m.z)
                                .length();
                        // Too low if fell short of horizontal range OR arrived below `lead_target.y`:
                        if reached_h < lead_h * 0.995 || hit_pos.y < lead_target.y {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    FireControlArc::HighArc => {
                        // Above ~43.5°, higher elevation -> SHORTER horizontal range!
                        let reached_h =
                            Vec3::new(hit_pos.x - muzzle_pos_m.x, 0.0, hit_pos.z - muzzle_pos_m.z)
                                .length();
                        if reached_h > lead_h {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                }
            }
            el = f32::midpoint(lo, hi);

            let (hit_pos, tof, _) =
                self.trace_trial(muzzle_pos_m, muzzle_speed_mps, az, el, arc, lead_target);
            est_tof = tof;
            let hit_delta = hit_pos - muzzle_pos_m;
            let hit_az = hit_delta.x.atan2(hit_delta.z);
            let mut az_err = target_az - hit_az;
            while az_err > std::f32::consts::PI {
                az_err -= std::f32::consts::TAU;
            }
            while az_err < -std::f32::consts::PI {
                az_err += std::f32::consts::TAU;
            }
            az += az_err;
        }

        let final_target = target_pos_m + target_vel_mps * est_tof;
        let (final_hit, final_tof, final_apex) =
            self.trace_trial(muzzle_pos_m, muzzle_speed_mps, az, el, arc, final_target);
        let miss = (final_hit - final_target).length();
        if miss > init_h * 0.10 + 3.0 {
            return None;
        }

        let ce = el.cos();
        let launch_dir = Vec3::new(az.sin() * ce, el.sin(), az.cos() * ce).normalize_or_zero();
        let cep_50 = 1.1774
            * ((self.velocity_sd_mps / muzzle_speed_mps) * init_h * 0.6
                + self.wind_gust_sd_mps * final_tof * 0.25);

        Some(FireControlSolution {
            arc,
            launch_direction: launch_dir,
            elevation_rad: el,
            azimuth_rad: az,
            time_of_flight_s: final_tof,
            predicted_intercept_m: final_target,
            apex_altitude_m: final_apex,
            residual_miss_m: miss,
            cep_50_m: cep_50,
        })
    }

    /// Computes a synchronized `MRSI` (`Multiple Rounds Simultaneous Impact`) salvo across multiple
    /// `(muzzle_speed_mps, arc)` charge/trajectory pairs, ordering shots by descending `time_of_flight_s`
    /// and assigning exact `fire_delay_s` offsets so all shells impact at `t = max_tof` simultaneously!
    #[must_use]
    pub fn plan_mrsi_salvo(
        &self,
        muzzle_pos_m: Vec3,
        target_pos_m: Vec3,
        charges: &[(f32, FireControlArc)],
    ) -> Vec<MrsiSalvoEntry> {
        let mut solved: Vec<(f32, FireControlSolution)> = charges
            .iter()
            .filter_map(|&(spd, arc)| {
                self.solve_intercept(muzzle_pos_m, spd, target_pos_m, Vec3::ZERO, arc)
                    .map(|sol| (spd, sol))
            })
            .collect();
        solved.sort_by(|a, b| b.1.time_of_flight_s.total_cmp(&a.1.time_of_flight_s));
        let max_tof = solved.first().map_or(0.0, |s| s.1.time_of_flight_s);
        solved
            .into_iter()
            .map(|(spd, sol)| MrsiSalvoEntry {
                fire_delay_s: (max_tof - sol.time_of_flight_s).max(0.0),
                muzzle_speed_mps: spd,
                solution: sol,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ballistic_fire_control_solves_wind_compensated_low_and_high_arcs_and_mrsi_salvo() {
        let mut env = BallisticInterceptEnvelope::default();
        env.solver.atmosphere.wind_velocity_mps = Vec3::new(8.0, 0.0, 0.0); // Strong +X crosswind!

        let target = Vec3::new(0.0, 0.0, -320.0);
        let low = env
            .solve_intercept(
                Vec3::ZERO,
                110.0,
                target,
                Vec3::ZERO,
                FireControlArc::LowArc,
            )
            .expect("LowArc should converge");
        let high = env
            .solve_intercept(
                Vec3::ZERO,
                110.0,
                target,
                Vec3::ZERO,
                FireControlArc::HighArc,
            )
            .expect("HighArc should converge");

        assert!(low.residual_miss_m < 1.5);
        assert!(high.residual_miss_m < 2.5);
        // HighArc flies much higher (`apex > 120 m`) and longer than LowArc (`tof_high > tof_low`)!
        assert!(high.apex_altitude_m > low.apex_altitude_m + 80.0);
        assert!(high.time_of_flight_s > low.time_of_flight_s + 4.0);
        // Gun aimed INTO the +X crosswind (`launch_direction.x < 0`), with HighArc hanging 6x longer in the wind!
        assert!(
            low.launch_direction.x < -0.001
                && high.launch_direction.x < low.launch_direction.x * 2.5
        );

        // MRSI salvo fires steep HighArc at `t = 0.0 s` and flat LowArc delayed so `fire_delay + tof` match!
        let salvo = env.plan_mrsi_salvo(
            Vec3::ZERO,
            target,
            &[
                (110.0, FireControlArc::LowArc),
                (110.0, FireControlArc::HighArc),
            ],
        );
        assert_eq!(salvo.len(), 2);
        let impact_t0 = salvo[0].fire_delay_s + salvo[0].solution.time_of_flight_s;
        let impact_t1 = salvo[1].fire_delay_s + salvo[1].solution.time_of_flight_s;
        assert!((impact_t0 - impact_t1).abs() < 1e-4);
    }
}
