//! `#66` `ExternalBallisticsSolver6Dof` (`PHY-035`) — First-Principles External & Terminal Ballistics:
//! - Moist-air barometric/psychrometric air density (`ρ(T, P, RH)` — humid air is *lighter* than dry air
//!   because `M_H2O = 18.015 g/mol < M_dry = 28.964 g/mol`),
//! - Piecewise Mach-number `G1` (flat-base) and `G7` (boat-tail) drag laws capturing the transonic
//!   Prandtl–Glauert wave-drag divergence peak (`0.90 <= M <= 1.25`),
//! - Gyroscopic Miller twist stability `S_g`, right/left rifling yaw-of-repose **spin drift**,
//!   **Magnus crosswind lift** (`ω × v_rel`), and planetary **Coriolis + Eötvös** acceleration (`-2 Ω × v`),
//! - Material-coupled **terminal impact**: critical obliquity ricochet, De Marre armor perforation with
//!   residual exit velocity, or brittle backface spall cone detachment (`PhysicalSubstance`).

use monorok_core::{PhysicalSubstance, Vec3};

/// Aerodynamic standard projectile drag table (`PHY-035`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DragLawModel {
    /// Flat-base / blunt-ogive standard projectile (`G1`).
    G1FlatBase,
    /// Long boat-tail match / sniper projectile (`G7`, lower supersonic wave drag).
    #[default]
    G7BoatTail,
}

impl DragLawModel {
    /// Dimensionless reference drag coefficient `C_d(Mach)` capturing subsonic skin friction,
    /// transonic wave-drag divergence around `Mach 1.05`, and supersonic Mach decay.
    #[must_use]
    pub fn drag_coefficient(self, mach: f32) -> f32 {
        let m = mach.max(0.0);
        match self {
            Self::G1FlatBase => {
                if m < 0.80 {
                    0.22 + 0.03 * m * m
                } else if m < 1.08 {
                    let t = (m - 0.80) / 0.28;
                    0.24 + 0.44 * t * t
                } else {
                    0.26 + 0.42 / m.powf(0.62)
                }
            }
            Self::G7BoatTail => {
                if m < 0.85 {
                    0.120 + 0.015 * m * m
                } else if m < 1.06 {
                    let t = (m - 0.85) / 0.21;
                    0.131 + 0.295 * t * t
                } else {
                    0.118 + 0.308 / m.powf(0.74)
                }
            }
        }
    }
}

/// Ambient atmospheric state for external ballistics (`PHY-035`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallisticAtmosphere {
    pub temperature_kelvin: f32,
    pub pressure_pa: f32,
    pub relative_humidity_0_1: f32,
    pub wind_velocity_mps: Vec3,
    pub gravity_mps2: Vec3,
    /// Local latitude in degrees (`+` North, `-` South) for Coriolis & Eötvös deflection.
    pub latitude_deg: f32,
    /// Planetary rotation rate in rad/s (`7.292115e-5` for Earth; `0.0` to disable Coriolis).
    pub planet_omega_rad_s: f32,
}

impl Default for BallisticAtmosphere {
    fn default() -> Self {
        Self {
            temperature_kelvin: 288.15, // 15 °C ICAO standard sea level
            pressure_pa: 101_325.0,
            relative_humidity_0_1: 0.50,
            wind_velocity_mps: Vec3::ZERO,
            gravity_mps2: Vec3::new(0.0, -9.806_65, 0.0),
            latitude_deg: 45.0,
            planet_omega_rad_s: 7.292_115e-5,
        }
    }
}

impl BallisticAtmosphere {
    /// Exact psychrometric moist-air density `ρ` (`kg/m³`) via Buck saturation vapor pressure and
    /// ideal gas mixture of dry air (`R_d = 287.058`) + water vapor (`R_v = 461.495`).
    #[must_use]
    pub fn air_density_kg_m3(&self) -> f32 {
        let t_k = self.temperature_kelvin.max(150.0);
        let t_c = t_k - 273.15;
        let e_sat_pa = 611.21 * ((18.678 - t_c / 234.5) * (t_c / (257.14 + t_c.max(-200.0)))).exp();
        let p_cap = (self.pressure_pa * 0.95).max(0.0);
        let pv = crate::safe_clamp(
            crate::safe_clamp(self.relative_humidity_0_1, 0.0, 1.0) * e_sat_pa,
            0.0,
            p_cap,
        );
        let pd = (self.pressure_pa - pv).max(0.0);
        (pd / (287.058 * t_k)) + (pv / (461.495 * t_k))
    }

    /// Adiabatic speed of sound `c_s = sqrt(γ R_specific T)` (`m/s`).
    #[must_use]
    pub fn speed_of_sound_mps(&self) -> f32 {
        let t_k = self.temperature_kelvin.max(150.0);
        (1.4 * 287.058 * t_k).sqrt()
    }
}

/// Physical projectile specification in SI units (`PHY-035`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallisticProjectileSpec {
    pub mass_kg: f32,
    pub caliber_m: f32,
    pub length_m: f32,
    /// Dimensionless form factor `i` scaling `DragLawModel::drag_coefficient` (`1.0` = standard reference).
    pub form_factor: f32,
    pub drag_model: DragLawModel,
    /// Barrel rifling twist distance in metres per full turn (`+` = right-hand twist, `-` = left-hand).
    pub rifling_twist_m_per_turn: f32,
    /// Projectile core yield/hardness strength in Pascals (e.g. `450 MPa` lead/copper FMJ, `1800 MPa` WC AP).
    pub penetrator_yield_pa: f32,
}

impl BallisticProjectileSpec {
    /// NATO `7.62×51mm` M118LR `175 gr` (`11.34 g`) boat-tail match rifle bullet.
    pub const RIFLE_762_MATCH: Self = Self {
        mass_kg: 0.011_34,
        caliber_m: 0.007_82,
        length_m: 0.031_5,
        form_factor: 0.96,
        drag_model: DragLawModel::G7BoatTail,
        rifling_twist_m_per_turn: 0.254, // 1:10 inch RH twist
        penetrator_yield_pa: 520.0e6,
    };

    /// Heavy `.338 Lapua` `250 gr` (`16.2 g`) tungsten-core armor-piercing round.
    pub const SNIPER_338_AP: Self = Self {
        mass_kg: 0.016_20,
        caliber_m: 0.008_59,
        length_m: 0.041_0,
        form_factor: 0.89,
        drag_model: DragLawModel::G7BoatTail,
        rifling_twist_m_per_turn: 0.254,
        penetrator_yield_pa: 1_750.0e6,
    };

    /// `9×19mm` subsonic/transonic `124 gr` (`8.04 g`) pistol projectile (`G1`).
    pub const PISTOL_9MM_FMJ: Self = Self {
        mass_kg: 0.008_04,
        caliber_m: 0.009_02,
        length_m: 0.015_5,
        form_factor: 1.15,
        drag_model: DragLawModel::G1FlatBase,
        rifling_twist_m_per_turn: 0.250,
        penetrator_yield_pa: 310.0e6,
    };

    #[must_use]
    pub fn cross_section_area_m2(&self) -> f32 {
        let r = 0.5 * self.caliber_m.max(1e-4);
        std::f32::consts::PI * r * r
    }

    /// Miller gyroscopic stability factor `S_g` (`S_g >= 1.4` is fully spin-stabilized; `< 1.0` tumbles).
    #[must_use]
    pub fn miller_stability_sg(&self, muzzle_speed_mps: f32, air_density_kg_m3: f32) -> f32 {
        let d_in = (self.caliber_m / 0.0254).max(0.05);
        let l_cal = (self.length_m / self.caliber_m.max(1e-4)).max(1.0);
        let twist_cal = (self.rifling_twist_m_per_turn.abs() / self.caliber_m.max(1e-4)).max(1.0);
        let m_grains = self.mass_kg * 15_432.358;
        let v_fps = muzzle_speed_mps * 3.280_84;
        let vel_corr = (v_fps / 2800.0).max(0.25).powf(1.0 / 3.0);
        let rho_corr = 1.225 / air_density_kg_m3.max(0.05);
        let denom = twist_cal * twist_cal * d_in.powi(3) * l_cal * (1.0 + l_cal * l_cal);
        ((30.0 * m_grains) / denom.max(1e-4)) * vel_corr * rho_corr
    }
}

/// Live 6-DOF point-mass + spin state of an in-flight projectile (`PHY-035`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallisticFlightState {
    pub position_m: Vec3,
    pub velocity_mps: Vec3,
    /// Axial spin rate in rad/s (`+` = right-hand spin around velocity vector).
    pub spin_rate_rad_s: f32,
    pub time_of_flight_s: f32,
    pub mach_number: f32,
    pub entered_transonic_zone: bool,
}

/// Terminal material-coupled impact classification (`PHY-035`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerminalImpactOutcome {
    /// Shallow obliquity or hard armor deflected the projectile along `ricochet_velocity_mps`.
    Ricochet {
        ricochet_velocity_mps: Vec3,
        transferred_impulse_ns: f32,
        spark_energy_j: f32,
    },
    /// Projectile embedded/stopped inside the target slab, optionally detaching backface spall shards.
    Stopped {
        penetration_depth_m: f32,
        transferred_impulse_ns: f32,
        backface_spall_energy_j: f32,
    },
    /// Projectile overmatched the slab thickness and exited the back face at `exit_velocity_mps`.
    Perforated {
        exit_velocity_mps: Vec3,
        transferred_impulse_ns: f32,
        spall_cone_half_angle_rad: f32,
    },
}

/// First-Principles 6-DOF External & Terminal Ballistics Solver (`#66`, `PHY-035`).
#[derive(Clone, Copy, Debug)]
pub struct ExternalBallisticsSolver6Dof {
    pub projectile: BallisticProjectileSpec,
    pub atmosphere: BallisticAtmosphere,
}

impl Default for ExternalBallisticsSolver6Dof {
    fn default() -> Self {
        Self {
            projectile: BallisticProjectileSpec::RIFLE_762_MATCH,
            atmosphere: BallisticAtmosphere::default(),
        }
    }
}

impl ExternalBallisticsSolver6Dof {
    /// Launches a projectile from `muzzle_pos_m` at `muzzle_vel_mps`, computing initial rifling spin `ω_0 = 2π v_0 / twist`.
    #[must_use]
    pub fn launch(&self, muzzle_pos_m: Vec3, muzzle_vel_mps: Vec3) -> BallisticFlightState {
        let speed = muzzle_vel_mps.length();
        let c_s = self.atmosphere.speed_of_sound_mps();
        let twist = self.projectile.rifling_twist_m_per_turn;
        let spin = if twist.abs() > 1e-4 {
            (std::f32::consts::TAU * speed) / twist
        } else {
            0.0
        };
        let mach = speed / c_s;
        BallisticFlightState {
            position_m: muzzle_pos_m,
            velocity_mps: muzzle_vel_mps,
            spin_rate_rad_s: spin,
            time_of_flight_s: 0.0,
            mach_number: mach,
            entered_transonic_zone: (0.90..=1.20).contains(&mach),
        }
    }

    /// Computes total acceleration `a(v, ω)` including Mach drag, gravity, Magnus crosswind lift,
    /// planetary Coriolis/Eötvös (`+X` East, `+Y` Up, `-Z` North), and gyroscopic spin-drift rate.
    #[must_use]
    pub fn compute_acceleration(&self, state: &BallisticFlightState) -> Vec3 {
        let rho = self.atmosphere.air_density_kg_m3();
        let c_s = self.atmosphere.speed_of_sound_mps();
        let v_rel = state.velocity_mps - self.atmosphere.wind_velocity_mps;
        let speed_rel = v_rel.length();
        let mut acc = self.atmosphere.gravity_mps2;
        if speed_rel <= 1e-4 {
            return acc;
        }

        let mach = speed_rel / c_s;
        let cd = self.projectile.drag_model.drag_coefficient(mach)
            * self.projectile.form_factor.max(0.1);
        let area = self.projectile.cross_section_area_m2();
        let inv_m = 1.0 / self.projectile.mass_kg.max(1e-5);

        // 1. Aerodynamic Mach-dependent drag opposing `v_rel`:
        let f_drag = -v_rel * (0.5 * rho * speed_rel * cd * area);
        acc += f_drag * inv_m;

        // 2. Magnus crosswind force: spinning bullet in a crosswind experiences `ω_vec × v_rel`!
        let fwd = state.velocity_mps.normalize_or_zero();
        let omega_vec = fwd * state.spin_rate_rad_s;
        // Crosswind component perpendicular to bullet axis:
        let v_cross = v_rel - fwd * v_rel.dot(fwd);
        if v_cross.length_sq() > 1e-6 {
            let r = 0.5 * self.projectile.caliber_m;
            let cl_magnus = 0.18;
            let f_magnus = omega_vec.cross(v_cross) * (0.5 * rho * area * r * cl_magnus);
            acc += f_magnus * inv_m;
        }

        // 3. Gyroscopic yaw-of-repose horizontal spin-drift (Litz / McCoy empirical-physical rate:
        //    `x_drift(t) = 0.0318 * (S_g + 1.2) * t^1.83` -> `a_drift = d²x/dt²` toward right for RH twist):
        let sg = self
            .projectile
            .miller_stability_sg(speed_rel, rho)
            .clamp(0.8, 4.0);
        let right_horiz = fwd.cross(Vec3::Y).normalize_or_zero();
        if right_horiz != Vec3::ZERO && state.spin_rate_rad_s.abs() > 1.0 {
            let twist_sign = state.spin_rate_rad_s.signum();
            let t_eff = state.time_of_flight_s.max(0.02);
            let a_spin = 0.0318 * (sg + 1.2) * 1.83 * 0.83 * t_eff.powf(-0.17);
            acc += right_horiz * (twist_sign * a_spin);
        }

        // 4. Planetary Coriolis + Eötvös (`-2 Ω × v`, right-handed `+X = East, +Y = Up, -Z = North`):
        if self.atmosphere.planet_omega_rad_s.abs() > 0.0 {
            let lat = self.atmosphere.latitude_deg.to_radians();
            let omega_planet = Vec3::new(
                0.0,
                self.atmosphere.planet_omega_rad_s * lat.sin(),
                -self.atmosphere.planet_omega_rad_s * lat.cos(),
            );
            acc += omega_planet.cross(state.velocity_mps) * (-2.0);
        }

        acc
    }

    /// Integrates the projectile trajectory forward by `dt` seconds via 4th-order Runge–Kutta (`RK4`).
    pub fn step_rk4(&self, state: &mut BallisticFlightState, dt: f32) {
        let h = dt.max(0.0);
        if h <= 0.0 {
            return;
        }
        let s0 = *state;
        let a1 = self.compute_acceleration(&s0);
        let v1 = s0.velocity_mps;

        let mut s2 = s0;
        s2.position_m = s0.position_m + v1 * (0.5 * h);
        s2.velocity_mps = s0.velocity_mps + a1 * (0.5 * h);
        s2.time_of_flight_s += 0.5 * h;
        let a2 = self.compute_acceleration(&s2);
        let v2 = s2.velocity_mps;

        let mut s3 = s0;
        s3.position_m = s0.position_m + v2 * (0.5 * h);
        s3.velocity_mps = s0.velocity_mps + a2 * (0.5 * h);
        s3.time_of_flight_s += 0.5 * h;
        let a3 = self.compute_acceleration(&s3);
        let v3 = s3.velocity_mps;

        let mut s4 = s0;
        s4.position_m = s0.position_m + v3 * h;
        s4.velocity_mps = s0.velocity_mps + a3 * h;
        s4.time_of_flight_s += h;
        let a4 = self.compute_acceleration(&s4);
        let v4 = s4.velocity_mps;

        state.position_m += (v1 + v2 * 2.0 + v3 * 2.0 + v4) * (h / 6.0);
        state.velocity_mps += (a1 + a2 * 2.0 + a3 * 2.0 + a4) * (h / 6.0);
        state.time_of_flight_s += h;
        // Axial spin decays much more slowly than forward speed (`~4%` per second skin-friction roll damping):
        let rho = self.atmosphere.air_density_kg_m3();
        state.spin_rate_rad_s *= (-0.035 * (rho / 1.225) * h).exp();
        let c_s = self.atmosphere.speed_of_sound_mps();
        state.mach_number = (state.velocity_mps - self.atmosphere.wind_velocity_mps).length() / c_s;
        if (0.90..=1.20).contains(&state.mach_number) {
            state.entered_transonic_zone = true;
        }
    }

    /// Evaluates terminal material-coupled impact of `state` striking a slab of `target` substance
    /// with outward surface `surface_normal` and thickness `thickness_m` (`PHY-035`, `PHY-010`).
    #[must_use]
    pub fn evaluate_terminal_impact(
        &self,
        state: &BallisticFlightState,
        surface_normal: Vec3,
        target: &PhysicalSubstance,
        thickness_m: f32,
    ) -> TerminalImpactOutcome {
        let n = surface_normal.normalize_or_zero();
        let speed = state.velocity_mps.length();
        if speed <= 1e-3 || n == Vec3::ZERO {
            return TerminalImpactOutcome::Stopped {
                penetration_depth_m: 0.0,
                transferred_impulse_ns: 0.0,
                backface_spall_energy_j: 0.0,
            };
        }
        let dir = state.velocity_mps / speed;
        // `cos_obliquity = 1.0` for dead-on perpendicular hit (`dir == -n`), `0.0` for grazing parallel hit.
        let cos_obliquity = (-dir.dot(n)).clamp(0.0, 1.0);
        let m = self.projectile.mass_kg.max(1e-5);
        let ke_j = 0.5 * m * speed * speed;

        let target_yield = (target.yield_strength_mpa * 1.0e6).max(1.0e5);
        let hardness_ratio: f32 =
            (target_yield / self.projectile.penetrator_yield_pa.max(1.0e6)).clamp(0.05, 4.0);
        // Critical cos(theta) below which projectile skips/ricochets off surface:
        let ricochet_cos_threshold = (0.22_f32 * hardness_ratio.sqrt()).clamp(0.08, 0.58);

        if cos_obliquity < ricochet_cos_threshold {
            let refl_dir = (dir - n * (2.0 * dir.dot(n))).normalize_or_zero();
            let retained = (0.78 - 0.85 * cos_obliquity).clamp(0.18, 0.82);
            let v_ric = refl_dir * (speed * retained);
            let impulse = m * (state.velocity_mps - v_ric).length();
            let lost_ke = (ke_j - 0.5 * m * v_ric.length_sq()).max(0.0);
            return TerminalImpactOutcome::Ricochet {
                ricochet_velocity_mps: v_ric,
                transferred_impulse_ns: impulse,
                spark_energy_j: lost_ke * (target_yield / 500.0e6).clamp(0.0, 0.35),
            };
        }

        // Poncelet / cavity-expansion penetration depth with soft-core mushrooming (`mushroom_factor`
        // widens effective cross-section when lead/copper FMJ strikes steel of comparable/higher yield):
        let v_n = speed * cos_obliquity;
        let mushroom_factor = 1.0 + 2.4 * hardness_ratio;
        let eff_area = self.projectile.cross_section_area_m2() * mushroom_factor;
        let r_cavity_pa =
            2.6 * target_yield + 0.5 * target.density_kg_m3.max(50.0) * v_n * v_n * 0.15;
        let pen_capacity_m = (0.5 * m * v_n * v_n) / (eff_area * r_cavity_pa).max(1.0);
        let line_of_sight_thickness = (thickness_m.max(0.001)) / cos_obliquity.max(0.1);

        if pen_capacity_m > line_of_sight_thickness {
            let energy_frac_rem =
                (1.0 - line_of_sight_thickness / pen_capacity_m.max(1e-5)).clamp(0.0, 0.98);
            let v_exit_mag = speed * energy_frac_rem.sqrt();
            // Slight refraction toward surface normal upon exiting dense plate:
            let exit_dir = (dir * 0.92 - n * 0.08).normalize_or_zero();
            let v_exit = exit_dir * v_exit_mag;
            let impulse = m * (state.velocity_mps - v_exit).length();
            let spall_angle = (0.18 + 0.35 * (1.0 - energy_frac_rem)).clamp(0.15, 0.65);
            TerminalImpactOutcome::Perforated {
                exit_velocity_mps: v_exit,
                transferred_impulse_ns: impulse,
                spall_cone_half_angle_rad: spall_angle,
            }
        } else {
            let fill_ratio = pen_capacity_m / line_of_sight_thickness;
            // High-hardness brittle armor (`yield > 250 MPa`, low viscoelastic loss tangent) detaches backface spall when `> 68%` penetrated!
            let spall_j = if fill_ratio > 0.68
                && target_yield > 250.0e6
                && target.internal_loss_tangent < 0.08
            {
                ke_j * (fill_ratio - 0.68) * 0.45
            } else {
                0.0
            };
            TerminalImpactOutcome::Stopped {
                penetration_depth_m: pen_capacity_m,
                transferred_impulse_ns: m * speed,
                backface_spall_energy_j: spall_j,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_ballistics_captures_humid_density_spin_drift_coriolis_and_terminal_ricochet_vs_perforation(
    ) {
        // 1. Humid air is LESS dense than dry air at identical T & P (`M_H2O < M_air`):
        let dry = BallisticAtmosphere {
            relative_humidity_0_1: 0.0,
            ..BallisticAtmosphere::default()
        };
        let humid = BallisticAtmosphere {
            relative_humidity_0_1: 1.0,
            ..BallisticAtmosphere::default()
        };
        assert!(humid.air_density_kg_m3() < dry.air_density_kg_m3());

        // 2. Transonic drag divergence: G7 Cd at Mach 1.05 > subsonic Mach 0.6 and > Mach 2.5!
        let cd_sub = DragLawModel::G7BoatTail.drag_coefficient(0.60);
        let cd_trans = DragLawModel::G7BoatTail.drag_coefficient(1.05);
        let cd_sup = DragLawModel::G7BoatTail.drag_coefficient(2.50);
        assert!(cd_trans > cd_sub && cd_trans > cd_sup);

        // 3. 800 m/s rifle shot along -Z (North) in Northern Hemisphere with RH twist drifts +X (right/East)!
        let solver = ExternalBallisticsSolver6Dof::default();
        let mut st = solver.launch(Vec3::ZERO, Vec3::new(0.0, 12.0, -800.0));
        for _ in 0..120 {
            solver.step_rk4(&mut st, 0.01);
        }
        assert!(st.position_m.z < -650.0);
        assert!(
            st.position_m.x > 0.02,
            "RH spin-drift + N-hemisphere Coriolis deflects +X: {}",
            st.position_m.x
        );

        // 4. Terminal impact: 7.62mm FMJ perforates 25mm pine wood, ricochets off steel at 82 deg grazing angle,
        //    and stops inside thick 30mm rolled steel armor!
        let hit_state = solver.launch(Vec3::ZERO, Vec3::new(0.0, 0.0, -780.0));
        let wood_hit = solver.evaluate_terminal_impact(
            &hit_state,
            Vec3::Z,
            &PhysicalSubstance::SEASONED_OAK,
            0.025,
        );
        assert!(matches!(wood_hit, TerminalImpactOutcome::Perforated { .. }));

        let mut grazing = hit_state;
        grazing.velocity_mps = Vec3::new(770.0, 0.0, -95.0);
        let steel_ricochet = solver.evaluate_terminal_impact(
            &grazing,
            Vec3::Z,
            &PhysicalSubstance::STRUCTURAL_STEEL,
            0.020,
        );
        assert!(matches!(
            steel_ricochet,
            TerminalImpactOutcome::Ricochet { .. }
        ));

        let steel_stop = solver.evaluate_terminal_impact(
            &hit_state,
            Vec3::Z,
            &PhysicalSubstance::STRUCTURAL_STEEL,
            0.035,
        );
        assert!(matches!(steel_stop, TerminalImpactOutcome::Stopped { .. }));
    }
}
