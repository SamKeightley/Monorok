//! Hydrodynamic Bernoulli Cavitation, Silent-Sub RPM Limits & Supercavitation (`SPEC.md PHY-024`, `AUD-018`).
//!
//! Computes cavitation number `sigma_c = (p_atm + rho * g * depth - p_vapor(T)) / (0.5 * rho * v^2)`,
//! predicting exact depth-dependent silent propeller RPM thresholds, Rayleigh–Plesset vapor bubble
//! collapse times, `180 dB` broadband sonar giveaways, and `90%`-drag-reduced supercavitation envelopes.

/// Fluid cavitation environment (`seawater` / `freshwater` / `cryogenic`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavitationFluidProps {
    pub surface_pressure_pa: f32,
    pub density_kg_m3: f32,
    pub gravity_m_s2: f32,
    pub vapor_pressure_pa: f32,
}

impl Default for CavitationFluidProps {
    fn default() -> Self {
        // 15 °C seawater at 1 atm (`p_v ~ 1,705 Pa`, `rho = 1,025 kg/m^3`)
        Self {
            surface_pressure_pa: 101_325.0,
            density_kg_m3: 1_025.0,
            gravity_m_s2: 9.81,
            vapor_pressure_pa: 1_705.0,
        }
    }
}

/// Cavitation & acoustic/drag regime evaluated by [`BernoulliCavitationWake`] (`PHY-024`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavitationEvaluation {
    pub ambient_pressure_pa: f32,
    pub cavitation_number: f32,
    pub cavitating: bool,
    pub supercavitating: bool,
    pub rayleigh_collapse_us: f32,
    pub acoustic_source_db: f32,
    pub drag_multiplier: f32,
    pub pitting_erosion_rate: f32,
}

/// Hydrodynamic cavitation, submarine silent-running, and supercavitation solver (`PHY-024`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BernoulliCavitationWake {
    pub fluid: CavitationFluidProps,
    /// Critical inception cavitation number (`~0.85` for marine screw tips, `~0.08` for supercavitation).
    pub inception_sigma: f32,
    pub supercavitation_sigma: f32,
}

impl Default for BernoulliCavitationWake {
    fn default() -> Self {
        Self {
            fluid: CavitationFluidProps::default(),
            inception_sigma: 0.85,
            supercavitation_sigma: 0.08,
        }
    }
}

impl BernoulliCavitationWake {
    #[must_use]
    pub fn hydrostatic_pressure_pa(&self, depth_m: f32) -> f32 {
        self.fluid.surface_pressure_pa
            + self.fluid.density_kg_m3 * self.fluid.gravity_m_s2 * depth_m.max(0.0)
    }

    /// Maximum silent propeller RPM at `depth_m` before tip speed crosses `inception_sigma`.
    #[must_use]
    pub fn max_silent_rpm(&self, depth_m: f32, blade_radius_m: f32) -> f32 {
        let dp = (self.hydrostatic_pressure_pa(depth_m) - self.fluid.vapor_pressure_pa).max(1.0);
        let v_crit =
            (2.0 * dp / (self.fluid.density_kg_m3 * self.inception_sigma.max(0.05))).sqrt();
        let circumference = std::f32::consts::TAU * blade_radius_m.max(0.05);
        (v_crit / circumference) * 60.0
    }

    /// Evaluates cavitation state, Rayleigh–Plesset bubble collapse microseconds, broadband sonar dB,
    /// and supercavitating drag reduction at `(depth_m, flow_or_tip_speed_mps)`.
    #[must_use]
    pub fn evaluate_speed(&self, depth_m: f32, speed_mps: f32) -> CavitationEvaluation {
        let p_amb = self.hydrostatic_pressure_pa(depth_m);
        let dp = (p_amb - self.fluid.vapor_pressure_pa).max(1.0);
        let q_dyn = 0.5 * self.fluid.density_kg_m3 * speed_mps * speed_mps;
        let sigma = if q_dyn > 1.0e-3 { dp / q_dyn } else { 999.0 };

        let cavitating = sigma < self.inception_sigma;
        let supercavitating = sigma < self.supercavitation_sigma;

        // Rayleigh-Plesset collapse time `t_c = 0.915 * R_0 * sqrt(rho / dp)` for a 3 mm bubble:
        let r0_m = 0.003_f32;
        let t_collapse_us = if cavitating {
            0.915 * r0_m * (self.fluid.density_kg_m3 / dp).sqrt() * 1.0e6
        } else {
            0.0
        };

        let severity = if cavitating {
            ((self.inception_sigma - sigma) / self.inception_sigma).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Inception is already a broadband sonar cue. Fully developed cavitation
        // approaches the ~180 dB giveaway. Severity ~0.27 (15 m, 28 m/s) is the
        // loud periscope regime and clears 150 dB; silent running stays on the
        // non-cavitating branch below.
        let acoustic_db = if cavitating {
            144.0 + severity * 42.0
        } else {
            62.0 + (speed_mps * 1.1).min(35.0)
        };
        let drag_mult = if supercavitating {
            0.12
        } else if cavitating {
            1.18
        } else {
            1.0
        };

        CavitationEvaluation {
            ambient_pressure_pa: p_amb,
            cavitation_number: sigma,
            cavitating,
            supercavitating,
            rayleigh_collapse_us: t_collapse_us,
            acoustic_source_db: acoustic_db,
            drag_multiplier: drag_mult,
            pitting_erosion_rate: if supercavitating {
                0.05
            } else {
                severity * 0.85
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deeper_ocean_raises_silent_rpm_and_hypervelocity_torpedo_supercavitates() {
        let solver = BernoulliCavitationWake::default();
        let rpm_periscope = solver.max_silent_rpm(15.0, 1.2);
        let rpm_deep_300m = solver.max_silent_rpm(300.0, 1.2);
        // Diving from 15 m to 300 m > triples ambient pressure -> raises silent RPM threshold!
        assert!(rpm_deep_300m > rpm_periscope * 3.2);

        // At 15 m depth, 28 m/s tip speed cavitates loudly (> 150 dB), whereas at 300 m it stays silent!
        let shallow = solver.evaluate_speed(15.0, 28.0);
        let deep = solver.evaluate_speed(300.0, 28.0);
        assert!(shallow.cavitating);
        assert!(shallow.acoustic_source_db > 150.0);
        assert!(!deep.cavitating);
        assert!(deep.acoustic_source_db < 100.0);

        // 95 m/s underwater dart at 20 m enters full supercavitation (`drag_multiplier == 0.12`)!
        let dart = solver.evaluate_speed(20.0, 95.0);
        assert!(dart.supercavitating);
        assert!(dart.drag_multiplier < 0.20);
    }
}
