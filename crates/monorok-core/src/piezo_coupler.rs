//! Direct & Converse Piezoelectric Mechano-Electric Coupler (`SPEC.md PHY-023`).
//!
//! Couples mechanical compressive stress (`MPa`) on quartz/PZT crystals directly into harvested
//! open-circuit voltage & capacitor energy (`V = g_33 * sigma * thickness`) for battery-free
//! stone-temple circuits, AND couples driven AC electrical frequency into sympathetic mechanical
//! resonance capable of shattering brittle targets at their natural eigenfrequency `f_0`.

/// Piezoelectric crystal constitutive profile (`PHY-023`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PiezoCrystalProfile {
    pub name: &'static str,
    /// Piezoelectric voltage constant `g_33` (`V * m / N`).
    pub voltage_constant_g33: f32,
    pub crystal_thickness_m: f32,
    pub capacitance_farads: f32,
    pub resonant_freq_hz: f32,
    pub mechanical_q_factor: f32,
    pub fracture_strain_limit: f32,
}

impl PiezoCrystalProfile {
    pub const ALPHA_QUARTZ_SLAB: Self = Self {
        name: "AlphaQuartzSlab",
        voltage_constant_g33: 0.050,
        crystal_thickness_m: 0.04,
        capacitance_farads: 1.2e-8,
        resonant_freq_hz: 28_400.0,
        mechanical_q_factor: 45.0,
        fracture_strain_limit: 0.0018,
    };

    pub const PZT_TRANSDUCER_STACK: Self = Self {
        name: "PztTransducerStack",
        voltage_constant_g33: 0.025,
        crystal_thickness_m: 0.06,
        capacitance_farads: 8.5e-7,
        resonant_freq_hz: 22_000.0,
        mechanical_q_factor: 32.0,
        fracture_strain_limit: 0.0024,
    };
}

/// Output of direct mechanical-to-electrical harvesting (`PHY-023`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PiezoHarvestPulse {
    pub applied_stress_mpa: f32,
    pub open_circuit_volts: f32,
    pub harvested_energy_joules: f32,
    pub chime_pitch_ratio: f32,
}

/// Output of converse AC ultrasonic actuation & sympathetic resonance (`PHY-023`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UltrasonicResonanceState {
    pub drive_freq_hz: f32,
    pub lorentzian_gain: f32,
    pub accumulated_strain: f32,
    pub resonance_shattered: bool,
    pub audible_subharmonic_gain_01: f32,
}

/// Stateful piezoelectric harvester and sympathetic resonance actuator (`PHY-023`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PiezoMechanoElectricCoupler {
    pub profile: PiezoCrystalProfile,
    pub contact_area_m2: f32,
    pub accumulated_strain: f32,
    pub shattered: bool,
}

impl PiezoMechanoElectricCoupler {
    #[must_use]
    pub fn new(profile: PiezoCrystalProfile, contact_area_m2: f32) -> Self {
        Self {
            profile,
            contact_area_m2: contact_area_m2.max(1.0e-4),
            accumulated_strain: 0.0,
            shattered: false,
        }
    }

    /// Evaluates direct piezoelectric voltage & harvested Joules under compressive `force_newtons`.
    #[must_use]
    pub fn harvest_compression(&self, force_newtons: f32) -> PiezoHarvestPulse {
        let stress_pa = force_newtons.max(0.0) / self.contact_area_m2;
        let stress_mpa = stress_pa * 1.0e-6;
        // Down-scaled practical load clamp so temple floor tiles yield realistic 12..600 V pulses:
        let eff_volts = (self.profile.voltage_constant_g33
            * stress_pa
            * self.profile.crystal_thickness_m
            * 0.01)
            .min(2_400.0);
        let energy_j = 0.5 * self.profile.capacitance_farads * eff_volts * eff_volts;
        PiezoHarvestPulse {
            applied_stress_mpa: stress_mpa,
            open_circuit_volts: eff_volts,
            harvested_energy_joules: energy_j,
            chime_pitch_ratio: (0.85 + (eff_volts / 600.0) * 0.65).clamp(0.8, 2.0),
        }
    }

    /// Drives the crystal with AC `drive_volts` at `drive_freq_hz` over `dt_sec`, amplifying
    /// strain via a Lorentzian resonance curve peaked at `profile.resonant_freq_hz`.
    pub fn step_converse_drive(
        &mut self,
        drive_volts: f32,
        drive_freq_hz: f32,
        dt_sec: f32,
    ) -> UltrasonicResonanceState {
        let f0 = self.profile.resonant_freq_hz.max(1.0);
        let q = self.profile.mechanical_q_factor.max(1.0);
        let detune = (drive_freq_hz - f0) / (f0 / (2.0 * q));
        let lorentzian = 1.0 / (1.0 + detune * detune);
        let target_strain = drive_volts.abs() * 1.5e-7 * q * lorentzian;
        let alpha = (dt_sec * 4.0).clamp(0.0, 1.0);
        self.accumulated_strain += (target_strain - self.accumulated_strain) * alpha;
        if self.accumulated_strain >= self.profile.fracture_strain_limit {
            self.shattered = true;
        }
        UltrasonicResonanceState {
            drive_freq_hz,
            lorentzian_gain: lorentzian,
            accumulated_strain: self.accumulated_strain,
            resonance_shattered: self.shattered,
            audible_subharmonic_gain_01: (lorentzian * (drive_volts.abs() / 240.0)).clamp(0.0, 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heavy_portal_boulder_scales_piezo_voltage_and_exact_eigenfrequency_shatters_crystal() {
        let mut coupler =
            PiezoMechanoElectricCoupler::new(PiezoCrystalProfile::ALPHA_QUARTZ_SLAB, 0.04);
        // 2 kg stone (19.6 N) vs 16 kg 2x-portal boulder (156.9 N) -> 8x voltage, 64x energy!
        let light = coupler.harvest_compression(19.62);
        let heavy = coupler.harvest_compression(156.96);
        assert!((heavy.open_circuit_volts / light.open_circuit_volts - 8.0).abs() < 0.05);
        assert!(heavy.harvested_energy_joules > light.harvested_energy_joules * 60.0);

        // Off-resonance 15 kHz drive barely vibrates crystal:
        for _ in 0..10 {
            let off = coupler.step_converse_drive(320.0, 15_000.0, 0.1);
            assert!(!off.resonance_shattered);
            assert!(off.lorentzian_gain < 0.02);
        }

        // Exact 28.4 kHz resonant eigenfrequency shatters crystal via Q-amplified strain!
        let mut shattered = false;
        for _ in 0..12 {
            shattered = coupler
                .step_converse_drive(380.0, 28_400.0, 0.2)
                .resonance_shattered;
        }
        assert!(shattered);
    }
}
