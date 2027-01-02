//! Procedural modal impact, footstep, built-in SFX bank, and physical-substance synthesis (AUD-009, AUD-010).

use crate::AcousticMaterial;

/// Synthesizes a physical 4-mode resonant modal impact clip (`Stone`, `Metal`, `Glass`, `Wood`,
/// `Velvet`, `Water`, `Snow`) excited by a hardness-shaped contact transient (`AUD-010`).
#[must_use]
pub fn synthesize_modal_impact_pcm(
    sample_rate: f32,
    material: AcousticMaterial,
    hardness: f32,
) -> Vec<f32> {
    let sr = sample_rate.max(8_000.0);
    let dur = match material {
        AcousticMaterial::Metal | AcousticMaterial::Glass => 0.36,
        AcousticMaterial::Water => 0.28,
        _ => 0.20,
    };
    let len = (sr * dur) as usize;
    let modes = material.modal_modes();
    let hard = hardness.clamp(0.1, 1.5);
    let tau = std::f32::consts::TAU;
    let mut lfsr = 0x9E37_79B9_u32 ^ (material as u32 + 1).wrapping_mul(0x85EB_CA6B);
    let mut out = Vec::with_capacity(len);

    for i in 0..len {
        let t = (i as f32) / sr;
        lfsr = lfsr.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = ((lfsr >> 16) as f32 / 32768.0) - 1.0;

        let mut modal_sum = 0.0_f32;
        for &(freq, decay, amp) in &modes {
            let pitch_mod = if material == AcousticMaterial::Water {
                1.0 + 0.35 * (t * 18.0).min(1.0) // Rising bubble pitch chirp!
            } else {
                1.0
            };
            modal_sum += (tau * freq * pitch_mod * t).sin() * (-t * decay).exp() * amp;
        }

        let grit_decay = if material == AcousticMaterial::Snow {
            24.0
        } else {
            78.0 / hard
        };
        let contact_burst = noise * (-t * grit_decay).exp() * 0.28 * hard;
        out.push((modal_sum + contact_burst).clamp(-0.94, 0.94));
    }
    out
}

/// Synthesizes a surface-accurate player/AI footstep clip (`Stone` boot crunch/thud, `Metal` grate
/// clank, `Snow` crisp compression, `Water` puddle slosh) (`AUD-010`).
#[must_use]
pub fn synthesize_footstep_pcm(sample_rate: f32, material: AcousticMaterial) -> Vec<f32> {
    let sr = sample_rate.max(8_000.0);
    let len = (sr * 0.16) as usize;
    let tau = std::f32::consts::TAU;
    let modes = material.modal_modes();
    let mut lfsr = 0x517C_C1B7_u32 ^ (material as u32 + 3).wrapping_mul(0x27D4_EB2F);
    let mut lp = 0.0_f32;
    let mut out = Vec::with_capacity(len);

    for i in 0..len {
        let t = (i as f32) / sr;
        lfsr ^= lfsr << 13;
        lfsr ^= lfsr >> 17;
        lfsr ^= lfsr << 5;
        let white = ((lfsr & 0xFFFF) as f32 / 32768.0) - 1.0;
        lp = lp * 0.48 + white * 0.52;

        // Heel strike (`t = 0`) + subtle sole roll (`t = 38 ms`)!
        let heel = (-t * 48.0).exp();
        let sole = (-(t - 0.038).max(0.0) * 62.0).exp() * f32::from(u8::from(t >= 0.038)) * 0.55;
        let step_env = heel + sole;

        let body = (tau * modes[0].0 * 0.85 * t).sin() * (-t * 28.0).exp() * 0.45
            + (tau * modes[1].0 * t).sin() * step_env * 0.22;
        let texture = if material == AcousticMaterial::Snow {
            (white - lp * 0.4) * step_env * 0.52
        } else {
            lp * step_env * 0.42
        };
        out.push((body + texture).clamp(-0.90, 0.90));
    }
    out
}

/// Synthesizes 4 deterministic procedural mono PCM clips (`stone_impact`, `chime_ping`,
/// `warm_pad_loop`, `alert_pulse`) for immediate runtime/editor audio playback (`AUD-001`).
#[must_use]
pub fn synthesize_builtin_sfx_bank(sample_rate: f32) -> Vec<Vec<f32>> {
    let sr = sample_rate.max(8_000.0);
    let len_short = (sr * 0.18) as usize;
    let len_loop = (sr * 0.50) as usize;
    let tau = std::f32::consts::TAU;

    let mut stone_impact = Vec::with_capacity(len_short);
    let mut chime_ping = Vec::with_capacity(len_short);
    let mut alert_pulse = Vec::with_capacity(len_short);
    for i in 0..len_short {
        let t = (i as f32) / sr;
        let env = (-t * 24.0).exp();
        stone_impact.push(((tau * 95.0 * t).sin() * 0.7 + (tau * 182.0 * t).sin() * 0.3) * env);
        chime_ping.push(
            ((tau * 660.0 * t).sin() * 0.6 + (tau * 990.0 * t).sin() * 0.3) * (-t * 14.0).exp(),
        );
        alert_pulse.push((tau * 440.0 * t).sin() * (-t * 18.0).exp() * 0.65);
    }

    let mut warm_pad = Vec::with_capacity(len_loop);
    for i in 0..len_loop {
        let t = (i as f32) / sr;
        let s = (tau * 110.0 * t).sin() * 0.35
            + (tau * 165.0 * t).sin() * 0.22
            + (tau * 220.0 * t).sin() * 0.15;
        warm_pad.push(s);
    }

    vec![stone_impact, chime_ping, warm_pad, alert_pulse]
}

/// Synthesizes a 6-mode physical Euler-Bernoulli / Kirchhoff modal impact waveform (`AUD-009`, `PHY-010`)
/// directly from a [`monorok_core::PhysicalSubstance`]'s elastic wave speed `c_L = sqrt(E / rho)` and
/// viscoelastic internal loss tangent `tan(delta)`!
#[must_use]
pub fn synthesize_substance_impact_pcm(
    substance: &monorok_core::PhysicalSubstance,
    characteristic_length_m: f32,
    impact_energy_joules: f32,
    sample_rate: f32,
) -> Vec<f32> {
    let sr = sample_rate.max(8_000.0);
    let mech = substance.derive_mechanical_props();
    let len_m = characteristic_length_m.clamp(0.05, 6.0);
    // Fundamental flexural/longitudinal eigenfrequency scaled by wave speed & geometry thickness:
    let f0 = ((mech.longitudinal_wave_speed_mps * 0.085) / len_m).clamp(55.0, 5_200.0);
    let loss = substance.internal_loss_tangent.clamp(0.0002, 1.2);
    // Duration scales inversely with `f0 * tan(delta)` (`~0.9 s` crystal/steel bell ring vs `0.08 s` oak/snow thud):
    let duration_sec = (1.6 / (f0 * loss * std::f32::consts::PI).max(1.8)).clamp(0.08, 1.15);
    let samples = ((duration_sec * sr).round() as usize).max(64);

    // 6 physical Kirchhoff plate / Euler-Bernoulli beam overtone ratios & modal participation weights:
    let mode_ratios = [1.0_f32, 2.756, 5.404, 8.933, 13.344, 18.637];
    let mode_amps = [0.42_f32, 0.25, 0.15, 0.09, 0.055, 0.035];
    let gain = (impact_energy_joules.max(0.02).sqrt() * 0.28).clamp(0.05, 0.95);
    let tau = std::f32::consts::TAU;
    let nyquist = sr * 0.46;

    let mut pcm = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = (i as f32) / sr;
        // Sub-millisecond Hertzian contact transient click proportional to stiffness:
        let click = (-t * (1_800.0 + mech.longitudinal_wave_speed_mps * 0.8)).exp() * 0.30;
        let mut modal_sum = 0.0_f32;
        for m in 0..6 {
            let fm = f0 * mode_ratios[m];
            if fm >= nyquist {
                continue;
            }
            // Higher frequencies damp faster in viscoelastic solids: `decay_m = pi * fm * tan(delta) + rad_loss`
            let decay_rate = (std::f32::consts::PI * fm * loss + 3.2 + m as f32 * 2.5).min(450.0);
            modal_sum += (tau * fm * t).sin() * mode_amps[m] * (-decay_rate * t).exp();
        }
        pcm.push(((click + modal_sum) * gain).clamp(-0.98, 0.98));
    }
    pcm
}
