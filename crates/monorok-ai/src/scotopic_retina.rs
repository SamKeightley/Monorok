//! Biochemical Rhodopsin Dark-Adaptation, Red-Light Preservation & Flashblindness (`SPEC.md AI-015`, `REN-H22`).
//!
//! Models dual-photoreceptor human & NPC retinal chemistry:
//! - **Photopic Cones** bleach under bright light and regenerate quickly (`tau ~ 45 s`);
//! - **Scotopic Rod Rhodopsin** bleaches rapidly under white/blue light (`< 580 nm`), regenerates
//!   slowly (`tau ~ 360 s`), and is **spared (`98%` immune) under `>= 640 nm` deep-red tactical lanterns**!
//! - **Flash Scotoma** tracks transient afterimage blindness from flares or muzzle flashes.

/// Spectral composition of an illuminating source (`AI-015`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightSpectrumClass {
    ///Broadband daylight / white flashlight / magnesium flare (`strong 500 nm rod bleaching`).
    BroadbandWhite,
    /// Warm `1,400 K` torch / brazier (`moderate rod bleaching`).
    WarmFirelight,
    /// Deep-red `655 nm` tactical map lantern (`spares > 97% rod rhodopsin!`).
    DeepRedTactical655nm,
}

impl LightSpectrumClass {
    #[must_use]
    pub const fn scotopic_bleach_weight(self) -> f32 {
        match self {
            Self::BroadbandWhite => 1.0,
            Self::WarmFirelight => 0.55,
            Self::DeepRedTactical655nm => 0.000_7,
        }
    }
}

/// Instantaneous visual acuity & night-vision state of an observer (`AI-015`, `REN-H22`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetinalAcuityReport {
    pub unbleached_rhodopsin_01: f32,
    pub unbleached_cones_01: f32,
    pub flash_scotoma_01: f32,
    /// Effective low-light detection multiplier in `0.5..5.0 lux` twilight/darkness (`[0.02, 1.0]`).
    pub low_light_acuity_01: f32,
    /// Purkinje rod blue-desaturation factor (`0.0` = vivid photopic color, `1.0` = silver-blue rod vision).
    pub purkinje_shift_01: f32,
}

/// Stateful per-player / per-NPC biochemical dark-adaptation retina (`AI-015`, `REN-H22`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScotopicPhotopigmentRetina {
    pub unbleached_rhodopsin_01: f32,
    pub unbleached_cones_01: f32,
    pub flash_scotoma_01: f32,
    /// Rod regeneration time constant (`seconds`; playable default `90 s`, realism `420 s`).
    pub rod_regen_tau_s: f32,
    pub cone_regen_tau_s: f32,
}

impl Default for ScotopicPhotopigmentRetina {
    fn default() -> Self {
        Self {
            unbleached_rhodopsin_01: 0.95,
            unbleached_cones_01: 0.98,
            flash_scotoma_01: 0.0,
            rod_regen_tau_s: 90.0,
            cone_regen_tau_s: 18.0,
        }
    }
}

impl ScotopicPhotopigmentRetina {
    /// Steps photopigment bleaching & dark regeneration under `retinal_lux` of `spectrum`.
    pub fn step_exposure(
        &mut self,
        retinal_lux: f32,
        spectrum: LightSpectrumClass,
        dt_sec: f32,
    ) -> RetinalAcuityReport {
        let dt = dt_sec.clamp(0.0, 60.0);
        let lux = retinal_lux.max(0.0);

        let rod_bleach_rate = lux * spectrum.scotopic_bleach_weight() * 0.0045;
        let cone_bleach_rate = lux * 0.000_25;

        let rod_regen_rate = 1.0 / self.rod_regen_tau_s.max(1.0);
        let cone_regen_rate = 1.0 / self.cone_regen_tau_s.max(1.0);

        let d_rod = (1.0 - self.unbleached_rhodopsin_01) * rod_regen_rate
            - self.unbleached_rhodopsin_01 * rod_bleach_rate;
        let d_cone = (1.0 - self.unbleached_cones_01) * cone_regen_rate
            - self.unbleached_cones_01 * cone_bleach_rate;

        self.unbleached_rhodopsin_01 = (self.unbleached_rhodopsin_01 + d_rod * dt).clamp(0.01, 1.0);
        self.unbleached_cones_01 = (self.unbleached_cones_01 + d_cone * dt).clamp(0.05, 1.0);

        if lux > 4_000.0 {
            let flash = ((lux - 4_000.0) / 20_000.0).clamp(0.0, 1.0);
            self.flash_scotoma_01 = self.flash_scotoma_01.max(flash);
        } else {
            self.flash_scotoma_01 = (self.flash_scotoma_01 - dt * 0.22).max(0.0);
        }

        let scotoma_keep = (1.0 - self.flash_scotoma_01 * 0.92).clamp(0.05, 1.0);
        let low_light_acuity = (self.unbleached_rhodopsin_01 * scotoma_keep).clamp(0.02, 1.0);
        let purkinje = (1.0 - (lux / 12.0).clamp(0.0, 1.0)) * self.unbleached_rhodopsin_01;

        RetinalAcuityReport {
            unbleached_rhodopsin_01: self.unbleached_rhodopsin_01,
            unbleached_cones_01: self.unbleached_cones_01,
            flash_scotoma_01: self.flash_scotoma_01,
            low_light_acuity_01: low_light_acuity,
            purkinje_shift_01: purkinje.clamp(0.0, 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn campfire_bleaches_guard_night_vision_while_655nm_red_lantern_preserves_rhodopsin() {
        let mut campfire_guard = ScotopicPhotopigmentRetina::default();
        let mut red_lantern_scout = ScotopicPhotopigmentRetina::default();

        // Both spend 15 seconds reading maps at 350 lux — one by white/fire light, one by 655 nm red LED:
        for _ in 0..30 {
            let _ = campfire_guard.step_exposure(350.0, LightSpectrumClass::BroadbandWhite, 0.5);
            let _ = red_lantern_scout.step_exposure(
                350.0,
                LightSpectrumClass::DeepRedTactical655nm,
                0.5,
            );
        }

        // Lights suddenly go out (`1.0 lux` moonlit courtyard):
        let guard_dark = campfire_guard.step_exposure(1.0, LightSpectrumClass::BroadbandWhite, 0.5);
        let scout_dark =
            red_lantern_scout.step_exposure(1.0, LightSpectrumClass::BroadbandWhite, 0.5);

        assert!(guard_dark.low_light_acuity_01 < 0.15); // Night-blind!
        assert!(scout_dark.low_light_acuity_01 > 0.85); // Crisp scotopic vision preserved!

        // 25,000 lux magnesium flare inflicts immediate flashblind scotoma:
        let flashed =
            red_lantern_scout.step_exposure(25_000.0, LightSpectrumClass::BroadbandWhite, 0.1);
        assert!(flashed.flash_scotoma_01 > 0.90);
        assert!(flashed.low_light_acuity_01 < 0.15);
    }
}
