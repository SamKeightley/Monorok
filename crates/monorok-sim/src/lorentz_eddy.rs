//! Faraday–Lenz Magnetic Eddy Braking, Inductive Heating & Railgun Lorentz Field (`SPEC.md PHY-022`).
//!
//! Simulates moving conductors and ferromagnetic bodies inside 3D magnetic fields `B(x)`:
//! - **Contactless Lenz-Law Eddy Braking (`F_eddy = -k_g * sigma * B^2 * v_perp * V`)** on high-conductivity
//!   non-magnetic plates (`Copper`, `Aluminum`), converting kinetic energy directly into inductive Joule heat;
//! - **Ferromagnetic Kelvin Gradient Pull** yanking carbon-steel tools/weapons toward high-`|B|` poles;
//! - **Railgun Armature Lorentz Impulse (`F = 0.5 * L' * I^2`)**.

use monorok_math::Vec3;

/// Electromagnetic constitutive class of a conductor or structural body (`PHY-022`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagneticConductorProps {
    pub name: &'static str,
    /// Electrical conductivity `sigma` (`Siemens / metre`).
    pub conductivity_s_m: f32,
    /// Effective magnetic susceptibility `chi_m` (`0.0` for Cu/Al/Oak, `~200.0` for ferromagnetic steel).
    pub ferro_susceptibility: f32,
    pub density_kg_m3: f32,
    pub specific_heat_j_kg_k: f32,
}

impl MagneticConductorProps {
    pub const COPPER_PLATE: Self = Self {
        name: "CopperPlate",
        conductivity_s_m: 5.96e7,
        ferro_susceptibility: 0.0,
        density_kg_m3: 8_960.0,
        specific_heat_j_kg_k: 385.0,
    };
    pub const ALUMINUM_FIN: Self = Self {
        name: "AluminumFin",
        conductivity_s_m: 3.77e7,
        ferro_susceptibility: 0.0,
        density_kg_m3: 2_700.0,
        specific_heat_j_kg_k: 897.0,
    };
    pub const FERRO_CARBON_STEEL: Self = Self {
        name: "FerroCarbonSteel",
        conductivity_s_m: 6.99e6,
        ferro_susceptibility: 180.0,
        density_kg_m3: 7_850.0,
        specific_heat_j_kg_k: 486.0,
    };
    pub const CERAMIC_INSULATOR: Self = Self {
        name: "CeramicInsulator",
        conductivity_s_m: 1.0e-10,
        ferro_susceptibility: 0.0,
        density_kg_m3: 3_200.0,
        specific_heat_j_kg_k: 750.0,
    };
}

/// Evaluation of Lorentz eddy braking, ferromagnetic pull, and inductive heating (`PHY-022`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LorentzInteractionReport {
    pub local_b_tesla: Vec3,
    pub eddy_braking_force_n: Vec3,
    pub ferro_attraction_force_n: Vec3,
    pub inductive_heating_watts: f32,
    pub temperature_rise_k_s: f32,
    pub magnetic_hum_gain_01: f32,
}

/// 3D magnetic dipole + uniform field solver for eddy braking, ferro pull & railguns (`PHY-022`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LorentzEddyBrakeField {
    pub dipole_origin: Vec3,
    /// Peak magnetic flux density `B_0` (`Tesla`) at `reference_radius_m` from `dipole_origin`.
    pub reference_b_tesla: f32,
    pub reference_radius_m: f32,
    pub dipole_axis: Vec3,
    pub eddy_geometry_factor: f32,
}

impl Default for LorentzEddyBrakeField {
    fn default() -> Self {
        Self {
            dipole_origin: Vec3::ZERO,
            reference_b_tesla: 2.5,
            reference_radius_m: 1.0,
            // Horizontal yoke. A vertical drop then cuts flux lines. A Y-axis
            // dipole is parallel to that fall at the equatorial sample point,
            // so `v_perp` (and Lenz braking) would be identically zero.
            dipole_axis: Vec3::Z,
            eddy_geometry_factor: 0.12,
        }
    }
}

impl LorentzEddyBrakeField {
    /// Samples the 3D magnetic flux density `B(pos)` (`Tesla`) with inverse-cube dipole falloff.
    #[must_use]
    pub fn sample_b_tesla(&self, pos: Vec3) -> Vec3 {
        let r_vec = pos - self.dipole_origin;
        let r = r_vec.length().max(0.25);
        let r0 = self.reference_radius_m.max(0.1);
        let scale = self.reference_b_tesla * (r0 / r).powi(3);
        let m_hat = self.dipole_axis.normalize_or_zero();
        let r_hat = r_vec / r;
        (r_hat * (3.0 * m_hat.dot(r_hat)) - m_hat) * scale
    }

    /// Evaluates contactless Lenz eddy drag, inductive Joule heating, and ferromagnetic pull.
    #[must_use]
    pub fn evaluate_body_motion(
        &self,
        pos: Vec3,
        velocity_mps: Vec3,
        volume_m3: f32,
        props: &MagneticConductorProps,
    ) -> LorentzInteractionReport {
        let vol = volume_m3.max(1.0e-6);
        let b = self.sample_b_tesla(pos);
        let b_mag_sq = b.length_sq();
        let b_hat = if b_mag_sq > 1.0e-12 {
            b / b_mag_sq.sqrt()
        } else {
            Vec3::Y
        };

        // Velocity component perpendicular to `B` cuts magnetic flux lines -> induces eddy loops!
        let v_perp = velocity_mps - b_hat * velocity_mps.dot(b_hat);
        let damping_coeff =
            self.eddy_geometry_factor * props.conductivity_s_m * b_mag_sq * vol * 1.0e-5;
        let eddy_force = -v_perp * damping_coeff;
        let joule_watts = (-eddy_force.dot(velocity_mps)).max(0.0);
        let mass_kg = (props.density_kg_m3 * vol).max(1.0e-4);
        let dt_k_s = joule_watts / (mass_kg * props.specific_heat_j_kg_k.max(1.0));

        // Ferromagnetic gradient pull toward `dipole_origin` (`F ~ chi * V * |B|^2 / (mu_0 * r)`):
        let to_pole = self.dipole_origin - pos;
        let dist = to_pole.length().max(0.30);
        let ferro_mag = props.ferro_susceptibility * vol * b_mag_sq * 420.0 / dist;
        let ferro_force = to_pole.normalize_or_zero() * ferro_mag;

        LorentzInteractionReport {
            local_b_tesla: b,
            eddy_braking_force_n: eddy_force,
            ferro_attraction_force_n: ferro_force,
            inductive_heating_watts: joule_watts,
            temperature_rise_k_s: dt_k_s,
            magnetic_hum_gain_01: ((joule_watts * 0.002) + ferro_mag * 0.005).clamp(0.0, 1.0),
        }
    }

    /// Computes railgun armature Lorentz thrust (`Newtons`, `F = 0.5 * L_prime_h_m * I^2`).
    #[must_use]
    pub fn railgun_lorentz_force_n(inductance_per_m_henries: f32, current_amps: f32) -> f32 {
        0.5 * inductance_per_m_henries.max(0.0) * current_amps * current_amps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copper_eddy_brakes_and_heats_steel_yanks_to_magnet_and_ceramic_passes_free() {
        let field = LorentzEddyBrakeField::default();
        let pos = Vec3::new(0.8, 0.0, 0.0);
        let fall_vel = Vec3::new(0.0, -12.0, 0.0);

        let cu =
            field.evaluate_body_motion(pos, fall_vel, 0.004, &MagneticConductorProps::COPPER_PLATE);
        let fe = field.evaluate_body_motion(
            pos,
            Vec3::ZERO,
            0.004,
            &MagneticConductorProps::FERRO_CARBON_STEEL,
        );
        let cer = field.evaluate_body_motion(
            pos,
            fall_vel,
            0.004,
            &MagneticConductorProps::CERAMIC_INSULATOR,
        );

        // Falling copper experiences upward (+Y) contactless Lenz braking + inductive heating, zero ferro pull:
        assert!(cu.eddy_braking_force_n.y > 50.0);
        assert!(cu.inductive_heating_watts > 500.0);
        assert_eq!(cu.ferro_attraction_force_n.length(), 0.0);

        // Stationary steel wrench experiences strong pull toward magnet (`-X`), zero eddy drag:
        assert!(fe.ferro_attraction_force_n.x < -100.0);
        assert_eq!(fe.eddy_braking_force_n.length(), 0.0);

        // Ceramic insulator is completely unaffected:
        assert!(cer.eddy_braking_force_n.length() < 1.0e-4);
        assert_eq!(cer.ferro_attraction_force_n.length(), 0.0);

        // 50 kA railgun at L' = 0.5 uH/m produces 625 N Lorentz thrust:
        let f_rail = LorentzEddyBrakeField::railgun_lorentz_force_n(0.5e-6, 50_000.0);
        assert!((f_rail - 625.0).abs() < 0.1);
    }
}
