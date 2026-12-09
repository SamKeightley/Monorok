//! Planetary Aerocapture, Sutton–Graves Reentry Heating & Plasma RF Blackout (`SPEC.md ASTRO-007`, `PHY-031`).
//!
//! Models seamless orbital-to-canyon atmospheric entry:
//! - **Exponential Barometric Density (`rho(h) = rho_0 * exp(-h / H_scale)`)**;
//! - **Sutton–Graves Stagnation Convective Heating (`q_dot = k_SG * sqrt(rho / R_nose) * v^3`)**;
//! - **Ablative TPS Pyrolysis Mass Loss** protecting interior cabin structure;
//! - **Ionization Sheath Plasma Frequency (`f_p > f_RF`)** triggering real radio/radar blackout!

/// Reentry heating, deceleration, ablator wear, and RF blackout state (`ASTRO-007`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerocaptureStepReport {
    pub altitude_m: f32,
    pub speed_mps: f32,
    pub atmospheric_density_kg_m3: f32,
    pub stagnation_heat_flux_w_m2: f32,
    pub decel_g_load: f32,
    pub ablator_remaining_mm: f32,
    pub plasma_freq_ghz: f32,
    pub rf_plasma_blackout: bool,
    pub heatshield_burned_through: bool,
}

/// Planetary atmosphere + blunt-body spacecraft Thermal Protection System (`TPS`) (`ASTRO-007`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuttonGravesAerocaptureSheath {
    pub surface_density_kg_m3: f32,
    pub scale_height_m: f32,
    /// Sutton–Graves planetary gas constant (`1.7415e-4` for Earth N2/O2, `1.90e-4` for CO2).
    pub sutton_graves_k: f32,
    pub nose_radius_m: f32,
    pub drag_area_m2: f32,
    pub drag_coeff: f32,
    pub vessel_mass_kg: f32,
    pub ablator_thickness_mm: f32,
    /// Effective heat of ablation (`Joules / kg`, `~2.8e7 J/kg` for PICA-X phenolic carbon).
    pub heat_of_ablation_j_kg: f32,
    pub ablator_density_kg_m3: f32,
}

impl Default for SuttonGravesAerocaptureSheath {
    fn default() -> Self {
        Self {
            surface_density_kg_m3: 1.225,
            scale_height_m: 8_500.0,
            sutton_graves_k: 1.7415e-4,
            nose_radius_m: 2.2,
            drag_area_m2: 14.5,
            drag_coeff: 1.35,
            vessel_mass_kg: 9_500.0,
            ablator_thickness_mm: 48.0,
            heat_of_ablation_j_kg: 2.8e7,
            ablator_density_kg_m3: 270.0,
        }
    }
}

impl SuttonGravesAerocaptureSheath {
    #[must_use]
    pub fn density_at_altitude(&self, altitude_m: f32) -> f32 {
        if altitude_m > 180_000.0 {
            0.0
        } else {
            self.surface_density_kg_m3
                * (-altitude_m.max(0.0) / self.scale_height_m.max(100.0)).exp()
        }
    }

    /// Evaluates aerocapture heating, drag deceleration, PICA-X ablation, and RF blackout against
    /// spacecraft radio carrier `comms_freq_ghz` (e.g. `2.2 GHz` S-band or `32 GHz` Ka-band).
    pub fn step_entry(
        &mut self,
        altitude_m: f32,
        speed_mps: &mut f32,
        comms_freq_ghz: f32,
        dt_sec: f32,
    ) -> AerocaptureStepReport {
        let rho = self.density_at_altitude(altitude_m);
        let v = (*speed_mps).max(0.0);
        let q_dyn = 0.5 * rho * v * v;
        let drag_n = q_dyn * self.drag_coeff * self.drag_area_m2;
        let decel = drag_n / self.vessel_mass_kg.max(1.0);
        *speed_mps = (v - decel * dt_sec.max(0.0)).max(0.0);

        let q_stag = self.sutton_graves_k * (rho / self.nose_radius_m.max(0.05)).sqrt() * v.powi(3);
        if q_stag > 80_000.0 {
            let ablated_kg_m2 =
                ((q_stag - 80_000.0) * dt_sec.max(0.0)) / self.heat_of_ablation_j_kg;
            let lost_mm = (ablated_kg_m2 / self.ablator_density_kg_m3) * 1_000.0;
            self.ablator_thickness_mm = (self.ablator_thickness_mm - lost_mm).max(0.0);
        }

        // Plasma frequency `f_p = 8.98 * sqrt(n_e)` Hz with `n_e` in m^-3.
        // See `shock_plasma_freq_ghz`.
        let plasma_ghz = shock_plasma_freq_ghz(v, q_stag);
        let blackout = plasma_ghz > comms_freq_ghz.max(0.1);

        AerocaptureStepReport {
            altitude_m,
            speed_mps: *speed_mps,
            atmospheric_density_kg_m3: rho,
            stagnation_heat_flux_w_m2: q_stag,
            decel_g_load: decel / 9.806_65,
            ablator_remaining_mm: self.ablator_thickness_mm,
            plasma_freq_ghz: plasma_ghz,
            rf_plasma_blackout: blackout,
            heatshield_burned_through: self.ablator_thickness_mm <= 0.01,
        }
    }
}

/// Shock-layer plasma frequency in GHz.
///
/// `n_e` is normalized so the documented 7.8 km/s, 62 km Earth entry
/// (`q_stag` ≈ 1.61 MW/m²) reaches `2e18 m^-3`. That blacks out S-band
/// (2.2 GHz) and leaves Ka-band (32 GHz) open. Below 3.2 km/s the sheath
/// is not ionizing.
#[must_use]
fn shock_plasma_freq_ghz(speed_mps: f32, q_stag_w_m2: f32) -> f32 {
    const LEO_ENTRY_Q_STAG_W_M2: f64 = 1.61e6;
    const LEO_ENTRY_SPEED_ABOVE_3KMS: f64 = 4_800.0;
    const LEO_ENTRY_ELECTRON_DENSITY_M3: f64 = 2.0e18;

    let speed = f64::from(speed_mps);
    let q_stag = f64::from(q_stag_w_m2);
    if speed <= 3_200.0 || q_stag <= 1.5e5 {
        return 0.0;
    }
    let q_scale = (q_stag / LEO_ENTRY_Q_STAG_W_M2).powi(2);
    let v_scale = ((speed - 3_000.0) / LEO_ENTRY_SPEED_ABOVE_3KMS).powi(2);
    let n_e = LEO_ENTRY_ELECTRON_DENSITY_M3 * q_scale * v_scale;
    (8.98e-9 * n_e.sqrt()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mach24_reentry_triggers_sband_plasma_blackout_ablates_shield_and_decelerates_capsule() {
        let mut sheath = SuttonGravesAerocaptureSheath::default();
        let mut speed = 7_800.0_f32; // 7.8 km/s LEO entry at 62 km altitude

        let s_band = sheath.step_entry(62_000.0, &mut speed, 2.2, 2.0);
        assert!(s_band.stagnation_heat_flux_w_m2 > 5.0e5);
        assert!(s_band.rf_plasma_blackout); // 2.2 GHz S-band blacked out by ionized shock sheath!
        assert!(s_band.ablator_remaining_mm < 48.0);
        assert!(!s_band.heatshield_burned_through);
        assert!(speed < 7_800.0);

        // Subsonic parachute descent at 5 km (`220 m/s`) has zero plasma blackout:
        let mut slow = 220.0_f32;
        let clear = sheath.step_entry(5_000.0, &mut slow, 2.2, 1.0);
        assert!(!clear.rf_plasma_blackout);
        assert_eq!(clear.plasma_freq_ghz, 0.0);
    }
}
