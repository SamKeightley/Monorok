//! Aeroacoustic Vortex-Shedding & Cavity-Resonance Synthesizer (`AeroAcousticSynth`, `SPEC.md AUD-014`).
//!
//! *Geometry Is the Musical Instrument:* replaces static `whoosh.wav` / `wind_loop.ogg` audio files
//! with **zero-allocation, first-principles fluid-structure DSP**:
//! 1. **Strouhal Aeolian Vortex Shedding (`AeroEdgeProfile`):** Every moving blade, hammer, cable,
//!    or projectile of thickness `diameter_m` (`D`) moving at relative airspeed `U` sheds von Kármán
//!    vortices at `f_St = St(Re) * U / D` (`St ~ 0.198 * (1 - 19.7 / Re)`) with dipole acoustic
//!    intensity governed by **Curle's `U^6` Aeroacoustic Law** (`I ~ rho * U^6 * L * D / c^3`)!
//!    - A thin `6 mm` katana swung at `30 m/s` whistles naturally at **`~990 Hz`**,
//!    - A broad `85 mm` warhammer swung at `18 m/s` rumbles at **`~42 Hz`**!
//! 2. **Slit Edge-Tone & Helmholtz Doorway Howl (`AeroApertureProfile`):** Cracking a vault door
//!    or `LiveProceduralBlas` wall breach open `2..6 cm` in high wind excites coupled Rossiter
//!    slit tones + room Helmholtz resonance—howling eerily until the door swings wide open!

use std::f32::consts::TAU;

use monorok_core::Vec3;

use crate::{flush_denormal_or_nan, DEFAULT_SAMPLE_RATE};

const KINEMATIC_VISCOSITY_AIR_M2_S: f32 = 1.51e-5;
const AIR_SPEED_OF_SOUND_MPS: f32 = 343.0;

/// Geometric cross-section of a moving rigid body, weapon blade, wire, or projectile (`AUD-014`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeroEdgeProfile {
    /// Characteristic bluff/blade thickness `D` perpendicular to airflow (`m`).
    pub characteristic_thickness_m: f32,
    /// Exposed span length `L` (`m`).
    pub span_length_m: f32,
    /// Bluffness / vortex coherence factor (`0.2` streamlined airfoil .. `1.0` cylinder/wire).
    pub vortex_coherence: f32,
}

impl AeroEdgeProfile {
    pub const KATANA_BLADE: Self = Self {
        characteristic_thickness_m: 0.006,
        span_length_m: 0.74,
        vortex_coherence: 0.82,
    };
    pub const HEAVY_MAUL: Self = Self {
        characteristic_thickness_m: 0.085,
        span_length_m: 0.32,
        vortex_coherence: 0.55,
    };
    pub const TAUT_CABLE: Self = Self {
        characteristic_thickness_m: 0.012,
        span_length_m: 3.0,
        vortex_coherence: 0.96,
    };
}

/// Narrow doorway crack or `LiveProceduralBlas` wall slit coupled to an interior room volume (`AUD-014`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeroApertureProfile {
    /// Current gap width `w` (`m`, e.g. `0.03 m` cracked door vs `0.90 m` wide-open doorway).
    pub gap_width_m: f32,
    pub gap_height_m: f32,
    pub wall_thickness_m: f32,
    pub backing_room_volume_m3: f32,
}

/// Instantaneous analytical aeroacoustic frequency & amplitude descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeroToneAnalysis {
    pub reynolds_number: f32,
    pub strouhal_freq_hz: f32,
    pub helmholtz_freq_hz: f32,
    pub linear_amplitude: f32,
    pub resonance_q: f32,
}

/// Zero-allocation stateful aeroacoustic vortex & cavity-howl PCM synthesizer (`AUD-014`).
#[derive(Clone, Copy, Debug)]
pub struct AeroAcousticSynth {
    sample_rate: f32,
    phase_primary: f32,
    phase_secondary: f32,
    bp_z1: f32,
    bp_z2: f32,
    rng_state: u32,
}

impl AeroAcousticSynth {
    #[must_use]
    pub fn new(sample_rate: f32, seed: u32) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.max(8_000.0)
        } else {
            DEFAULT_SAMPLE_RATE
        };
        Self {
            sample_rate: sr,
            phase_primary: 0.0,
            phase_secondary: 0.0,
            bp_z1: 0.0,
            bp_z2: 0.0,
            rng_state: seed | 1,
        }
    }

    /// Computes exact Reynolds number, von Kármán Strouhal shedding frequency `f_St`, and
    /// Curle `U^6`-scaled dipole amplitude for `edge` moving at `body_vel` in `wind_vel`.
    #[must_use]
    pub fn analyze_moving_edge(
        edge: &AeroEdgeProfile,
        body_vel: Vec3,
        wind_vel: Vec3,
    ) -> AeroToneAnalysis {
        let u = (body_vel - wind_vel).length();
        let d = edge.characteristic_thickness_m.max(0.001);
        let re = (u * d) / KINEMATIC_VISCOSITY_AIR_M2_S;
        if re < 48.0 || u < 0.8 {
            // Below laminar von Kármán vortex-street onset (`Re < 48`), flow separates silently!
            return AeroToneAnalysis {
                reynolds_number: re,
                strouhal_freq_hz: 0.0,
                helmholtz_freq_hz: 0.0,
                linear_amplitude: 0.0,
                resonance_q: 1.0,
            };
        }
        // Roshko empirical Strouhal curve `St(Re) = 0.198 * (1 - 19.7 / Re)`!
        let st = (0.198 * (1.0 - 19.7 / re)).clamp(0.12, 0.21);
        let freq_hz = (st * u / d).clamp(24.0, 14_000.0);

        // Curle's dipole acoustic pressure `p_rms ~ M^3 = (U / c)^3` (`I ~ U^6`) * sqrt(span * D):
        let mach = u / AIR_SPEED_OF_SOUND_MPS;
        let geom_scale = (edge.span_length_m.max(0.05) * d * 40.0).sqrt();
        let amp = (mach.powi(3) * 850.0 * geom_scale).clamp(0.0, 0.95);
        let q = 1.8 + edge.vortex_coherence.clamp(0.0, 1.0) * 14.0;

        AeroToneAnalysis {
            reynolds_number: re,
            strouhal_freq_hz: freq_hz,
            helmholtz_freq_hz: 0.0,
            linear_amplitude: amp,
            resonance_q: q,
        }
    }

    /// Computes Rossiter slit-jet whistling & backing-room Helmholtz resonance for `aperture`
    /// under `draft_speed_mps` pressure differential (`AUD-014`).
    #[must_use]
    pub fn analyze_aperture_howl(
        aperture: &AeroApertureProfile,
        draft_speed_mps: f32,
    ) -> AeroToneAnalysis {
        let u = draft_speed_mps.abs();
        let w = aperture.gap_width_m.max(0.001);
        if u < 0.6 || aperture.gap_width_m <= 0.0005 {
            return AeroToneAnalysis {
                reynolds_number: 0.0,
                strouhal_freq_hz: 0.0,
                helmholtz_freq_hz: 0.0,
                linear_amplitude: 0.0,
                resonance_q: 1.0,
            };
        }
        let re = (u * w) / KINEMATIC_VISCOSITY_AIR_M2_S;
        // Narrow cracks (`0.5 cm .. 8 cm`) lock into high-Q aeolian whistling; wide-open doors (`> 0.35 m`)
        // lose shear-layer feedback coherence and drop to soft low-Q broadband wind!
        let slit_bell = (-((w - 0.035) / 0.055).powi(2)).exp();
        let slit_freq_hz = (0.44 * u / w).clamp(45.0, 6_000.0);

        let area = w * aperture.gap_height_m.max(0.1);
        let r_eff = (area / std::f32::consts::PI).sqrt();
        let l_eff = aperture.wall_thickness_m.max(0.05) + 1.7 * r_eff;
        let vol = aperture.backing_room_volume_m3.max(1.0);
        let helmholtz_hz =
            ((AIR_SPEED_OF_SOUND_MPS / TAU) * (area / (vol * l_eff)).sqrt()).clamp(18.0, 800.0);

        let amp = ((u / 18.0).powi(2) * (0.08 + 0.85 * slit_bell)).clamp(0.0, 0.92);
        let q = 1.5 + 18.0 * slit_bell;

        AeroToneAnalysis {
            reynolds_number: re,
            strouhal_freq_hz: slit_freq_hz,
            helmholtz_freq_hz: helmholtz_hz,
            linear_amplitude: amp,
            resonance_q: q,
        }
    }

    /// Synthesizes `out_mono_pcm.len()` zero-allocation samples combining narrow-band resonant
    /// turbulent noise + coherent vortex-shedding & Helmholtz partials (`0` heap allocations!).
    pub fn render_into(&mut self, tone: &AeroToneAnalysis, out_mono_pcm: &mut [f32]) {
        if tone.linear_amplitude <= 1.0e-5 || tone.strouhal_freq_hz <= 1.0 {
            out_mono_pcm.fill(0.0);
            return;
        }

        let nyquist_guard = self.sample_rate * 0.45;
        let f0 = tone.strouhal_freq_hz.clamp(20.0, nyquist_guard);
        let q = tone.resonance_q.clamp(0.8, 30.0);

        // Constant-peak-gain 2-pole RBJ bandpass resonator centered on `f0`:
        let w0 = TAU * f0 / self.sample_rate;
        let sin_w0 = w0.sin();
        let cos_w0 = w0.cos();
        let alpha = sin_w0 / (2.0 * q);
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = alpha * inv_a0;
        let a1 = (-2.0 * cos_w0) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        let dphi_0 = TAU * f0 / self.sample_rate;
        let dphi_h = if tone.helmholtz_freq_hz > 10.0 {
            TAU * tone.helmholtz_freq_hz.min(nyquist_guard) / self.sample_rate
        } else {
            dphi_0 * 2.0
        };
        let tonal_mix = ((q - 1.5) / 20.0).clamp(0.05, 0.65);

        for sample in out_mono_pcm.iter_mut() {
            let white = self.next_white_noise();
            // Direct Form II Transposed RBJ bandpass (`b1 = 0`, `b2 = -b0`):
            // H(z) = b0 * (1 - z^-2) / (1 + a1*z^-1 + a2*z^-2), exact 0 dB peak at f0 and zeros at DC/Nyquist.
            let bp = flush_denormal_or_nan(b0 * white + self.bp_z1);
            self.bp_z1 = flush_denormal_or_nan(-a1 * bp + self.bp_z2);
            self.bp_z2 = flush_denormal_or_nan(-b0 * white - a2 * bp);

            self.phase_primary = (self.phase_primary + dphi_0) % TAU;
            self.phase_secondary = (self.phase_secondary + dphi_h) % TAU;
            let vortex_wave = self.phase_primary.sin() * 0.78 + self.phase_secondary.sin() * 0.22;

            *sample = flush_denormal_or_nan(
                tone.linear_amplitude * ((1.0 - tonal_mix) * bp * 2.4 + tonal_mix * vortex_wave),
            );
        }
    }

    #[inline]
    fn next_white_noise(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        ((x >> 8) as f32 / 8_388_608.0) - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aeroacoustic_synth_distinguishes_katana_whistle_maul_whoosh_and_cracked_door_howl() {
        // 1. Thin `6 mm` katana at `30 m/s` vs broad `85 mm` maul at `18 m/s`:
        let katana = AeroAcousticSynth::analyze_moving_edge(
            &AeroEdgeProfile::KATANA_BLADE,
            Vec3::new(30.0, 0.0, 0.0),
            Vec3::ZERO,
        );
        let maul = AeroAcousticSynth::analyze_moving_edge(
            &AeroEdgeProfile::HEAVY_MAUL,
            Vec3::new(18.0, 0.0, 0.0),
            Vec3::ZERO,
        );
        assert!(
            katana.strouhal_freq_hz > 900.0 && katana.strouhal_freq_hz < 1_100.0,
            "6 mm katana at 30 m/s must shed Strouhal vortices near ~990 Hz, got {}",
            katana.strouhal_freq_hz
        );
        assert!(
            maul.strouhal_freq_hz > 35.0 && maul.strouhal_freq_hz < 55.0,
            "85 mm maul at 18 m/s must shed sub-bass vortices near ~42 Hz, got {}",
            maul.strouhal_freq_hz
        );

        // 2. Cracked `3.5 cm` dungeon doorway in `14 m/s` storm draft howls loudly (`high Q`),
        //    then quiets dramatically when swung wide open (`0.95 m`)!
        let cracked = AeroAcousticSynth::analyze_aperture_howl(
            &AeroApertureProfile {
                gap_width_m: 0.035,
                gap_height_m: 2.1,
                wall_thickness_m: 0.35,
                backing_room_volume_m3: 48.0,
            },
            14.0,
        );
        let wide_open = AeroAcousticSynth::analyze_aperture_howl(
            &AeroApertureProfile {
                gap_width_m: 0.95,
                gap_height_m: 2.1,
                wall_thickness_m: 0.35,
                backing_room_volume_m3: 48.0,
            },
            14.0,
        );
        assert!(cracked.resonance_q > 15.0);
        assert!(cracked.linear_amplitude > wide_open.linear_amplitude * 4.0);

        // 3. Render 512 PCM samples with zero allocations and non-zero finite energy!
        let mut synth = AeroAcousticSynth::new(48_000.0, 0xAE20);
        let mut buf = [0.0f32; 512];
        synth.render_into(&katana, &mut buf);
        let rms = (buf.iter().map(|s| s * s).sum::<f32>() / 512.0).sqrt();
        assert!(rms > 0.01 && rms.is_finite());
    }

    #[test]
    fn aeroacoustic_bandpass_stays_finite_bounded_and_resonant_across_high_q_renders() {
        let mut synth = AeroAcousticSynth::new(48_000.0, 0x1337);
        let tone = AeroToneAnalysis {
            reynolds_number: 12_000.0,
            strouhal_freq_hz: 1_200.0,
            helmholtz_freq_hz: 0.0,
            linear_amplitude: 0.8,
            resonance_q: 26.0,
        };
        let mut buf = vec![0.0_f32; 4_096];
        synth.render_into(&tone, &mut buf);
        assert!(buf.iter().all(|s| s.is_finite()));

        let peak = buf.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        let mean = buf.iter().sum::<f32>() / (buf.len() as f32);
        let rms = (buf.iter().map(|s| s * s).sum::<f32>() / (buf.len() as f32)).sqrt();
        // Bandpass output must be finite, bounded (no runaway IIR blow-up), non-zero, and DC-free.
        assert!(rms > 0.05, "rms={rms}");
        assert!(peak < 4.0, "peak={peak}");
        assert!(mean.abs() < 0.05, "DC bias too large: mean={mean}");
    }
}
