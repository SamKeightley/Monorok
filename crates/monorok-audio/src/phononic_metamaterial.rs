//! Geometry-Only Phononic Bandgap Metamaterial & Acoustic Cloaking Lattice (`SPEC.md AUD-019`).
//!
//! Evaluates Bragg destructive-interference stop-bands (`f_Bragg = c / (2 * a)`) across periodic
//! stone/metal pillar arrays (`colonnades`, `carved grilles`, `seismic foundation piles`), creating
//! passive frequency-selective silence cloaks and acoustic lenses with zero active electronics.

/// Transmission & phase-focusing evaluation across a [`PhononicBandgapMetamaterial`] (`AUD-019`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhononicTransmission {
    pub bragg_center_freq_hz: f32,
    pub bandgap_min_hz: f32,
    pub bandgap_max_hz: f32,
    pub inside_stopband: bool,
    pub attenuation_db: f32,
    pub transmitted_amplitude_01: f32,
}

/// Periodic scatterer lattice for acoustic/seismic Bragg cloaking (`AUD-019`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhononicBandgapMetamaterial {
    /// Center-to-center column spacing `a` (`metres`).
    pub lattice_spacing_m: f32,
    /// Scatterer column radius `r` (`metres`, `filling_fraction = pi * r^2 / a^2`).
    pub column_radius_m: f32,
    /// Number of periodic column rows traversed along wave direction.
    pub lattice_rows: u32,
    pub wave_speed_mps: f32,
}

impl Default for PhononicBandgapMetamaterial {
    fn default() -> Self {
        // 0.50 m stone colonnade in 343 m/s air -> Bragg stop-band centered at 343 Hz!
        Self {
            lattice_spacing_m: 0.50,
            column_radius_m: 0.18,
            lattice_rows: 5,
            wave_speed_mps: 343.0,
        }
    }
}

impl PhononicBandgapMetamaterial {
    #[must_use]
    pub fn filling_fraction(&self) -> f32 {
        let a = self.lattice_spacing_m.max(0.05);
        let r = self.column_radius_m.clamp(0.01, a * 0.49);
        (std::f32::consts::PI * r * r / (a * a)).clamp(0.01, 0.75)
    }

    #[must_use]
    pub fn bragg_center_freq_hz(&self) -> f32 {
        self.wave_speed_mps.max(10.0) / (2.0 * self.lattice_spacing_m.max(0.05))
    }

    /// Evaluates Bragg stop-band attenuation (`dB`) and linear transmission at `freq_hz`.
    #[must_use]
    pub fn evaluate_frequency(&self, freq_hz: f32) -> PhononicTransmission {
        let f_c = self.bragg_center_freq_hz();
        let fill = self.filling_fraction();
        // Fractional bandgap width scales with `fill` (`~0.42 * fill` for high-impedance rigid cylinders):
        let half_bw = f_c * (0.55 * fill).clamp(0.04, 0.38);
        let f_min = f_c - half_bw;
        let f_max = f_c + half_bw;
        let inside = freq_hz >= f_min && freq_hz <= f_max;

        let atten_db = if inside {
            let norm_detune = ((freq_hz - f_c).abs() / half_bw.max(1.0)).clamp(0.0, 1.0);
            let evanescent_profile = (1.0 - norm_detune * norm_detune).sqrt();
            let db_per_row = 9.5 * fill.sqrt() * evanescent_profile;
            db_per_row * (self.lattice_rows.max(1) as f32)
        } else {
            // Passband insertion loss is minimal (< 1.5 dB):
            0.25 * (self.lattice_rows.max(1) as f32) * fill
        };

        let trans = 10.0_f32.powf(-atten_db / 20.0).clamp(0.0, 1.0);
        PhononicTransmission {
            bragg_center_freq_hz: f_c,
            bandgap_min_hz: f_min,
            bandgap_max_hz: f_max,
            inside_stopband: inside,
            attenuation_db: atten_db,
            transmitted_amplitude_01: trans,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_pillar_colonnade_cloaks_343hz_bragg_band_while_passing_low_voice_tones() {
        let lattice = PhononicBandgapMetamaterial {
            lattice_spacing_m: 0.50,
            column_radius_m: 0.20,
            lattice_rows: 6,
            wave_speed_mps: 343.0,
        };
        let stop = lattice.evaluate_frequency(343.0);
        let pass = lattice.evaluate_frequency(140.0);

        assert!(stop.inside_stopband);
        assert!(stop.attenuation_db > 24.0);
        assert!(stop.transmitted_amplitude_01 < 0.07);

        assert!(!pass.inside_stopband);
        assert!(pass.attenuation_db < 1.5);
        assert!(pass.transmitted_amplitude_01 > 0.85);
    }
}
