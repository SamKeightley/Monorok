//! Retinal Contrast, Motion-Energy & Specular Scope-Glint Cortex (`PerceptualSalienceCortex`, `SPEC.md AI-009`, `REN-H15`).
//!
//! Replaces binary "vision-cone + distance raycast" AI cheats with authentic human/creature
//! psychophysics coupled directly to [`PhysicalSubstance`] BSDF optics:
//! 1. **Weber-Fechner Luminance & Opponent-Chroma Contrast:** Evaluates target vs background
//!    [`PhysicalSubstance`] reflectance under local illuminance (`lux`) relative to the observer's
//!    photopic/scotopic retinal adaptation (`adaptation_luminance_nits`). True physical camouflage
//!    emerges naturally without scripted `"stealth_bonus"` tags!
//! 2. **Foveal Parvocellular Acuity vs Peripheral Magnocellular Motion Energy:** Static detail
//!    decays rapidly outside the `2.5°` fovea (`1 / (1 + e / 2.5°)`), whereas transverse angular
//!    motion (`omega_deg_s`) strongly excites peripheral magnocellular ganglion cells out to `85°`!
//! 3. **Cook-Torrance GGX Specular Scope & Visor Glint (`REN-H15`):** Evaluates microfacet
//!    `D_GGX(N·H, alpha) * F(V·H, F0)` against direct solar illuminance. A `70 mm`
//!    [`PhysicalSubstance::TEMPERED_GLASS`] sniper objective lens `300 m` away in deep shadow is
//!    invisible when shaded, yet produces a `> 15,000 nit` Ricco point-source solar flash the
//!    instant its normal bisects the sun-to-observer half-vector!

use monorok_core::{PhysicalSubstance, Vec3};

/// Retinal & lighting state of an observing AI agent or HUD glint detector (`AI-009`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObserverRetinaState {
    pub eye_pos: Vec3,
    /// Unit vector along the observer's foveal fixation axis.
    pub gaze_forward: Vec3,
    /// Current retinal adaptation luminance in `cd/m^2` (`nits`: `~0.05` night, `~150` indoor, `~2,500` noon).
    pub adaptation_luminance_nits: f32,
    /// Unit vector pointing from the scene toward the primary directional light / sun.
    pub sun_direction_to_sky: Vec3,
    /// Unoccluded direct normal solar illuminance in `lux` (`lm/m^2`, e.g. `95_000.0` clear sun).
    pub sun_illuminance_lux: f32,
}

impl Default for ObserverRetinaState {
    fn default() -> Self {
        Self {
            eye_pos: Vec3::new(0.0, 1.7, 0.0),
            gaze_forward: Vec3::new(0.0, 0.0, -1.0),
            adaptation_luminance_nits: 800.0,
            sun_direction_to_sky: Vec3::new(0.35, 0.86, 0.37).normalize_or_zero(),
            sun_illuminance_lux: 90_000.0,
        }
    }
}

/// Physical & kinematic description of a candidate visual target patch (`AI-009`, `REN-H15`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisualTargetSample {
    pub world_pos: Vec3,
    pub velocity_mps: Vec3,
    /// Effective silhouette or aperture radius (`m`, e.g. `0.40 m` torso, `0.035 m` rifle optic).
    pub apparent_radius_m: f32,
    /// Outward surface normal of the dominant visible facet or optic lens.
    pub surface_normal: Vec3,
    pub target_substance: PhysicalSubstance,
    pub background_substance: PhysicalSubstance,
    /// Diffuse ambient illuminance (`lux`) falling on the target & immediate backdrop.
    pub local_ambient_lux: f32,
    /// Fraction `[0.0, 1.0]` of direct sunlight reaching `surface_normal` (`0.0` = shaded / lens hood).
    pub direct_sun_visibility: f32,
}

/// Psychophysical breakdown of target visibility & specular glint radiance (`AI-009`, `REN-H15`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SalienceEvaluation {
    pub eccentricity_deg: f32,
    pub angular_diameter_deg: f32,
    pub transverse_angular_speed_deg_s: f32,
    pub weber_contrast: f32,
    pub static_form_salience: f32,
    pub peripheral_motion_salience: f32,
    /// Peak Cook-Torrance GGX specular luminance (`cd/m^2` = `nits`) reflected toward `eye_pos`.
    pub specular_glint_nits: f32,
    pub glint_salience: f32,
    /// Evidence accumulation rate (`1 / s`): integrate `suspicion += rate * dt` until `>= 1.0`.
    pub detection_rate_per_s: f32,
    /// `true` when an intense solar glint (`> 10,000 nits` effectiveflash) or high-salience stimulus
    /// triggers immediate saccadic capture!
    pub instant_saccade_trigger: bool,
}

/// Psychophysical visual perception & specular scope-glint evaluator (`AI-009`, `REN-H15`).
#[derive(Clone, Copy, Debug)]
pub struct PerceptualSalienceCortex {
    /// Half-angle (`deg`) of maximum monocular + binocular peripheral field (`default = 102°`).
    pub max_fov_half_angle_deg: f32,
    /// Cortical magnification half-acuity eccentricity `e_2` (`deg`, `default = 2.5°` human fovea).
    pub foveal_half_acuity_deg: f32,
    /// Minimum specular luminance (`nits`) categorized as a blinding scope/visor glint (`10,000 nits`).
    pub glint_flash_threshold_nits: f32,
}

impl Default for PerceptualSalienceCortex {
    fn default() -> Self {
        Self {
            max_fov_half_angle_deg: 102.0,
            foveal_half_acuity_deg: 2.5,
            glint_flash_threshold_nits: 10_000.0,
        }
    }
}

impl PerceptualSalienceCortex {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates retinal contrast, peripheral motion energy, and Cook-Torrance GGX solar glint for
    /// `sample` as viewed by `observer`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn evaluate_target(
        &self,
        observer: &ObserverRetinaState,
        sample: &VisualTargetSample,
    ) -> SalienceEvaluation {
        let to_target = sample.world_pos - observer.eye_pos;
        let dist_m = to_target.length().max(0.15);
        let dir_to_target = to_target * (1.0 / dist_m);
        let gaze = observer.gaze_forward.normalize_or_zero();

        let cos_ecc = dir_to_target.dot(gaze).clamp(-1.0, 1.0);
        let eccentricity_deg = cos_ecc.acos().to_degrees();
        if eccentricity_deg > self.max_fov_half_angle_deg {
            return SalienceEvaluation {
                eccentricity_deg,
                ..SalienceEvaluation::default()
            };
        }

        let radius = sample.apparent_radius_m.max(0.005);
        let angular_diameter_deg = (2.0 * (radius / dist_m).atan()).to_degrees();
        let solid_angle_sr = std::f32::consts::PI * (radius * radius) / (dist_m * dist_m);

        // 1. Weber-Fechner Luminance + Opponent-Chroma Contrast:
        let t_opt = sample.target_substance.derive_optical_props();
        let b_opt = sample.background_substance.derive_optical_props();
        let ambient_nits_scale = sample.local_ambient_lux.max(0.01) / std::f32::consts::PI;

        let t_rgb =
            effective_diffuse_reflectance(&t_opt.base_color_rgba, &t_opt.f0_rgb, t_opt.metallic);
        let b_rgb =
            effective_diffuse_reflectance(&b_opt.base_color_rgba, &b_opt.f0_rgb, b_opt.metallic);

        let y_target = photopic_luminance(t_rgb) * ambient_nits_scale
            + photopic_luminance(t_opt.emissive_rgb) * 250.0;
        let y_bg = photopic_luminance(b_rgb) * ambient_nits_scale;

        // DeVries-Rose / Weber-Fechner denominator incorporating observer dark/light adaptation:
        let denom_nits = y_bg
            .max(observer.adaptation_luminance_nits * 0.12)
            .max(0.05);
        let lum_contrast = (y_target - y_bg).abs() / denom_nits;
        let chroma_diff = ((t_rgb[0] - b_rgb[0]).powi(2)
            + (t_rgb[1] - b_rgb[1]).powi(2)
            + (t_rgb[2] - b_rgb[2]).powi(2))
        .sqrt();
        let weber_contrast = lum_contrast + chroma_diff * 0.65;

        // Parvocellular static form acuity: sharp in `2.5 deg` fovea, suppressed in periphery & tiny angles:
        let cortical_acuity = 1.0 / (1.0 + eccentricity_deg / self.foveal_half_acuity_deg.max(0.2));
        // Snellen minimum resolvable angular size scales inversely with `cortical_acuity`:
        let resolvable_size_factor =
            (angular_diameter_deg * cortical_acuity / 0.18).clamp(0.0, 1.5);
        let static_form_salience =
            (weber_contrast * cortical_acuity * resolvable_size_factor).clamp(0.0, 4.0);

        // 2. Peripheral Magnocellular (`M-pathway`) Motion Energy:
        let radial_v = dir_to_target * sample.velocity_mps.dot(dir_to_target);
        let v_perp_mps = (sample.velocity_mps - radial_v).length();
        let omega_deg_s = (v_perp_mps / dist_m).to_degrees();
        let periph_envelope =
            (1.0 - (eccentricity_deg / self.max_fov_half_angle_deg).powi(2)).clamp(0.0, 1.0);
        let motion_size_gate = (angular_diameter_deg / 0.25).clamp(0.08, 1.2);
        let peripheral_motion_salience = if omega_deg_s > 0.35 {
            ((omega_deg_s - 0.35) * 0.32 * periph_envelope * motion_size_gate).clamp(0.0, 4.0)
        } else {
            0.0
        };

        // 3. Cook-Torrance GGX Specular Solar Glint (`REN-H15`):
        let view_dir = -dir_to_target; //Target -> Observer Eye
        let light_dir = observer.sun_direction_to_sky.normalize_or_zero();
        let n = sample.surface_normal.normalize_or_zero();
        let n_dot_v = n.dot(view_dir);
        let n_dot_l = n.dot(light_dir);

        let specular_glint_nits =
            if sample.direct_sun_visibility > 0.001 && n_dot_v > 0.01 && n_dot_l > 0.01 {
                let h = (view_dir + light_dir).normalize_or_zero();
                let n_dot_h = n.dot(h).clamp(0.0, 1.0);
                let v_dot_h = view_dir.dot(h).clamp(0.0, 1.0);

                // Optical lenses (`TEMPERED_GLASS`) & polished metals retain razor-sharp GGX lobes:
                let alpha = (t_opt.roughness * t_opt.roughness).clamp(0.0012, 1.0);
                let alpha2 = alpha * alpha;
                let denom = n_dot_h * n_dot_h * (alpha2 - 1.0) + 1.0;
                let d_ggx = alpha2 / (std::f32::consts::PI * denom * denom).max(1.0e-9);

                let f0_mean = (t_opt.f0_rgb[0] + t_opt.f0_rgb[1] + t_opt.f0_rgb[2]) / 3.0;
                let fresnel = f0_mean + (1.0 - f0_mean) * (1.0 - v_dot_h).powi(5);
                let k_g = (alpha + 1.0).powi(2) * 0.125;
                let g1_v = n_dot_v / (n_dot_v * (1.0 - k_g) + k_g);
                let g1_l = n_dot_l / (n_dot_l * (1.0 - k_g) + k_g);
                let brdf_spec =
                    (d_ggx * fresnel * g1_v * g1_l) / (4.0 * n_dot_v * n_dot_l).max(1.0e-4);

                observer.sun_illuminance_lux
                    * sample.direct_sun_visibility.clamp(0.0, 1.0)
                    * n_dot_l
                    * brdf_spec
            } else {
                0.0
            };

        // Ricco's Law point-source retinal irradiance (`E_eye = L_glint * solid_angle_sr`):
        // Even a `70 mm` scope `300 m` away (`Omega ~ 4.3e-8 sr`) at `> 10^7 nits` GGX peak injects
        // unmistakable dazzling point-spread flux across photoreceptors!
        let point_flux_lux = specular_glint_nits * solid_angle_sr;
        let adapt_threshold_lux =
            (observer.adaptation_luminance_nits.max(1.0) * 1.0e-7).max(5.0e-6);
        let glint_salience = if specular_glint_nits >= self.glint_flash_threshold_nits {
            ((point_flux_lux / adapt_threshold_lux).ln_1p() * 0.55 * periph_envelope.max(0.25))
                .clamp(0.0, 5.0)
        } else {
            0.0
        };

        let detection_rate_per_s =
            static_form_salience * 0.85 + peripheral_motion_salience * 1.15 + glint_salience * 1.60;
        let instant_saccade_trigger = glint_salience >= 1.25 || detection_rate_per_s >= 3.2;

        SalienceEvaluation {
            eccentricity_deg,
            angular_diameter_deg,
            transverse_angular_speed_deg_s: omega_deg_s,
            weber_contrast,
            static_form_salience,
            peripheral_motion_salience,
            specular_glint_nits,
            glint_salience,
            detection_rate_per_s,
            instant_saccade_trigger,
        }
    }
}

#[inline]
fn effective_diffuse_reflectance(base_rgba: &[f32; 4], f0: &[f32; 3], metallic: f32) -> [f32; 3] {
    [
        base_rgba[0] * (1.0 - metallic) + f0[0] * metallic * 0.35,
        base_rgba[1] * (1.0 - metallic) + f0[1] * metallic * 0.35,
        base_rgba[2] * (1.0 - metallic) + f0[2] * metallic * 0.35,
    ]
}

#[inline]
fn photopic_luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn salience_cortex_captures_camouflage_peripheral_motion_and_300m_sniper_scope_glint() {
        let cortex = PerceptualSalienceCortex::new();
        let observer = ObserverRetinaState {
            eye_pos: Vec3::new(0.0, 1.7, 0.0),
            gaze_forward: Vec3::new(0.0, 0.0, -1.0),
            adaptation_luminance_nits: 1_200.0,
            sun_direction_to_sky: Vec3::new(0.0, 0.5, -0.866_025_4).normalize_or_zero(),
            sun_illuminance_lux: 95_000.0,
        };

        // 1. Snow-camouflaged stationary infiltrator at `55 deg` periphery (`25 m` away):
        let camo_still = VisualTargetSample {
            world_pos: Vec3::new(20.5, 1.7, -14.3),
            velocity_mps: Vec3::ZERO,
            apparent_radius_m: 0.42,
            surface_normal: Vec3::new(0.0, 0.0, 1.0),
            target_substance: PhysicalSubstance::FRESH_SNOW,
            background_substance: PhysicalSubstance::FRESH_SNOW,
            local_ambient_lux: 15_000.0,
            direct_sun_visibility: 0.0,
        };
        let eval_still = cortex.evaluate_target(&observer, &camo_still);
        assert!(
            eval_still.detection_rate_per_s < 0.05,
            "stationary snow-camouflaged peripheral target must remain undetected ({})",
            eval_still.detection_rate_per_s
        );

        // 2. Exact same snow-camouflaged infiltrator sprints laterally (`6.0 m/s`):
        //    Magnocellular motion pathway fires immediately despite `0` Weber albedo contrast!
        let mut camo_sprint = camo_still;
        camo_sprint.velocity_mps = Vec3::new(0.0, 0.0, -6.0);
        let eval_sprint = cortex.evaluate_target(&observer, &camo_sprint);
        assert!(
            eval_sprint.peripheral_motion_salience > 1.2 && eval_sprint.detection_rate_per_s > 1.3,
            "lateral peripheral sprint must excite magnocellular motion salience ({eval_sprint:?})"
        );

        // 3. `300 m` Sniper Scope (`35 mm` radius `TEMPERED_GLASS` objective lens in deep `12 lux` shadow):
        let sniper_pos = Vec3::new(0.0, 1.7, -300.0);
        let view_dir = (observer.eye_pos - sniper_pos).normalize_or_zero(); // `(0, 0, +1)`
        let half_vec = (view_dir + observer.sun_direction_to_sky).normalize_or_zero();

        // 3a. Scope tilted `12 deg` away from solar half-vector (or wearing killflash hood): invisible!
        let tilted_normal = (half_vec + Vec3::new(0.22, 0.0, 0.0)).normalize_or_zero();
        let shaded_scope = VisualTargetSample {
            world_pos: sniper_pos,
            velocity_mps: Vec3::ZERO,
            apparent_radius_m: 0.035,
            surface_normal: tilted_normal,
            target_substance: PhysicalSubstance::TEMPERED_GLASS,
            background_substance: PhysicalSubstance::REINFORCED_CONCRETE,
            local_ambient_lux: 12.0,
            direct_sun_visibility: 1.0,
        };
        let eval_off_axis = cortex.evaluate_target(&observer, &shaded_scope);
        assert!(
            eval_off_axis.specular_glint_nits < 1_000.0 && !eval_off_axis.instant_saccade_trigger,
            "off-axis 300m lens must not glint ({eval_off_axis:?})"
        );

        // 3b. Sniper sweeps lens across sun-eye bisector (`surface_normal == half_vec`):
        //     `> 10,000 nit` Cook-Torrance GGX solar flash triggers instant saccade at `300 m`!
        let mut glinting_scope = shaded_scope;
        glinting_scope.surface_normal = half_vec;
        let eval_glint = cortex.evaluate_target(&observer, &glinting_scope);
        assert!(
            eval_glint.specular_glint_nits > 50_000.0 && eval_glint.instant_saccade_trigger,
            "300m aligned TEMPERED_GLASS scope must emit blinding solar GGX glint ({eval_glint:?})"
        );
    }
}
