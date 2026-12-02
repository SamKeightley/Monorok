//! "One-Truth" [`PhysicalSubstance`] Material Tensor (`SPEC.md PHY-010`, `REN-H02`, `AUD-009`).
//!
//! Unifies rendering optics, 6-DOF rigid-body mechanics, Griffith brittle/ductile fracture,
//! modal Euler-Bernoulli/Kirchhoff impact acoustics, and triboluminescent Planck blackbody VFX
//! sparks under a **single real-units SI physical tensor**—eliminating ad-hoc duplicated material
//! tuning across subsystems:
//! - **Maxwell Complex-IOR Fresnel (`n + ik`)**: Computes exact spectral normal-incidence
//!   reflectance `F0_rgb = ((n - 1)^2 + k^2) / ((n + 1)^2 + k^2)` and metallic vs dielectric lobe
//!   classification directly from optical constants.
//! - **Viscoelastic Mechanics & Griffith Fracture (`E`, `nu`, `rho`, `tan_delta`, `K_Ic`)**:
//!   Derives longitudinal speed of sound `c_L = sqrt(E / rho)`, viscoelastic coefficient of
//!   restitution `e = exp(-pi * tan_delta * 0.5)`, Coulomb friction, and critical fracture
//!   impulse threshold from plane-strain fracture toughness `K_Ic` (`MPa·sqrt(m)`).
//! - **Thermodynamic Impact Heating & Planck Blackbody Sparks (`c_p`, `T_ignite`)**:
//!   Computes localized shear-band flash temperature from impact kinetic energy and synthesizes
//!   physically accurate Wien/Planck RGB emissive [`GpuVfxEmitterCmd`] spark bursts.

use monorok_math::Vec3;

use crate::GpuVfxEmitterCmd;

/// Derived optical BSDF parameters mapped onto `RuntimeMaterialDesc` / `GpuAaaaMaterial`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubstanceOpticalProps {
    pub base_color_rgba: [f32; 4],
    pub f0_rgb: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub subsurface: f32,
    pub emissive_rgb: [f32; 3],
}

/// Derived mechanical, acoustic, and fracture parameters mapped onto physics & modal audio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubstanceMechanicalProps {
    pub density_kg_m3: f32,
    pub longitudinal_wave_speed_mps: f32,
    pub shear_modulus_gpa: f32,
    pub restitution: f32,
    pub static_friction: f32,
    pub acoustic_absorption: f32,
    /// Critical Griffith tensile fracture stress (`MPa`) for a `1 mm` surface micro-flaw.
    pub critical_fracture_stress_mpa: f32,
}

/// Real-units SI physical material tensor coupling optics, physics, fracture, audio, and VFX (`PHY-010`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalSubstance {
    pub name: &'static str,
    /// Bulk mass density (`kg / m^3`).
    pub density_kg_m3: f32,
    /// Young's elastic modulus `E` (`GPa`).
    pub youngs_modulus_gpa: f32,
    /// Poisson's ratio `nu` in `[0.0, 0.499]`.
    pub poisson_ratio: f32,
    /// Yield strength `sigma_y` (`MPa`).
    pub yield_strength_mpa: f32,
    /// Mode-I plane-strain fracture toughness `K_Ic` (`MPa * sqrt(m)`).
    pub fracture_toughness_mpa_m05: f32,
    /// Real refractive index `n(lambda)` at `[650 nm, 550 nm, 450 nm]` (`R, G, B`).
    pub complex_ior_n: [f32; 3],
    /// Extinction coefficient `k(lambda)` at `[650 nm, 550 nm, 450 nm]` (`> 1.0` for conductors).
    pub extinction_k: [f32; 3],
    /// Diffuse subsurface / pigment albedo tint for dielectrics (`linear RGB`).
    pub dielectric_albedo_rgb: [f32; 3],
    /// Optical opacity (`1.0` = opaque, `< 1.0` = transmissive glass/water/gel).
    pub opacity: f32,
    /// Cauchy chromatic dispersion coefficient `B` (`um^2`).
    pub cauchy_dispersion_b: f32,
    /// RMS surface micro-roughness `sigma_h` (`um`).
    pub micro_roughness_um: f32,
    /// Oxide / thin-film interference layer thickness (`nm`, `0.0` = none).
    pub thin_film_nm: f32,
    /// Viscoelastic internal loss tangent `tan(delta)` governing both impact restitution & modal ring decay.
    pub internal_loss_tangent: f32,
    /// Dry sliding Coulomb friction coefficient `mu_k`.
    pub dry_friction_coeff: f32,
    /// Open-pore acoustic surface absorption `alpha` in `[0.01, 0.99]`.
    pub acoustic_porosity: f32,
    /// Specific heat capacity `c_p` (`J / (kg * K)`).
    pub specific_heat_j_kg_k: f32,
    /// Pyrophoric spark / ignition flash threshold (`Kelvin`, e.g. `1,150 K` for carbon steel sparks).
    pub spark_flash_kelvin: f32,
}

impl PhysicalSubstance {
    /// AISI 1045 Structural Carbon Steel (`7,850 kg/m^3`, `205 GPa`, bright pyrophoric iron sparks).
    pub const STRUCTURAL_STEEL: Self = Self {
        name: "StructuralSteel",
        density_kg_m3: 7_850.0,
        youngs_modulus_gpa: 205.0,
        poisson_ratio: 0.29,
        yield_strength_mpa: 530.0,
        fracture_toughness_mpa_m05: 55.0,
        complex_ior_n: [2.91, 2.95, 2.58],
        extinction_k: [3.08, 2.93, 2.76],
        dielectric_albedo_rgb: [0.56, 0.57, 0.58],
        opacity: 1.0,
        cauchy_dispersion_b: 0.0,
        micro_roughness_um: 0.85,
        thin_film_nm: 18.0,
        internal_loss_tangent: 0.0012,
        dry_friction_coeff: 0.42,
        acoustic_porosity: 0.03,
        specific_heat_j_kg_k: 486.0,
        spark_flash_kelvin: 1_120.0,
    };

    /// Soda-Lime Tempered Architectural Glass (`2,500 kg/m^3`, `72 GPa`, brittle `K_Ic = 0.75`).
    pub const TEMPERED_GLASS: Self = Self {
        name: "TemperedGlass",
        density_kg_m3: 2_500.0,
        youngs_modulus_gpa: 72.0,
        poisson_ratio: 0.22,
        yield_strength_mpa: 120.0,
        fracture_toughness_mpa_m05: 0.75,
        complex_ior_n: [1.514, 1.519, 1.526],
        extinction_k: [0.0, 0.0, 0.0],
        dielectric_albedo_rgb: [0.92, 0.97, 0.95],
        opacity: 0.22,
        cauchy_dispersion_b: 0.0042,
        micro_roughness_um: 0.03,
        thin_film_nm: 95.0,
        internal_loss_tangent: 0.0025,
        dry_friction_coeff: 0.25,
        acoustic_porosity: 0.04,
        specific_heat_j_kg_k: 840.0,
        spark_flash_kelvin: 3_500.0,
    };

    /// Kiln-Dried Seasoned White Oak (`720 kg/m^3`, `12.5 GPa`, warm orthotropic damping).
    pub const SEASONED_OAK: Self = Self {
        name: "SeasonedOak",
        density_kg_m3: 720.0,
        youngs_modulus_gpa: 12.5,
        poisson_ratio: 0.35,
        yield_strength_mpa: 48.0,
        fracture_toughness_mpa_m05: 3.8,
        complex_ior_n: [1.53, 1.53, 1.53],
        extinction_k: [0.0, 0.0, 0.0],
        dielectric_albedo_rgb: [0.42, 0.26, 0.13],
        opacity: 1.0,
        cauchy_dispersion_b: 0.0,
        micro_roughness_um: 6.5,
        thin_film_nm: 0.0,
        internal_loss_tangent: 0.028,
        dry_friction_coeff: 0.62,
        acoustic_porosity: 0.16,
        specific_heat_j_kg_k: 1_700.0,
        spark_flash_kelvin: 2_800.0,
    };

    /// Weathered Bunker Concrete (`2,400 kg/m^3`, `32 GPa`, brittle aggregate spalling).
    pub const REINFORCED_CONCRETE: Self = Self {
        name: "ReinforcedConcrete",
        density_kg_m3: 2_400.0,
        youngs_modulus_gpa: 32.0,
        poisson_ratio: 0.20,
        yield_strength_mpa: 35.0,
        fracture_toughness_mpa_m05: 1.35,
        complex_ior_n: [1.55, 1.55, 1.55],
        extinction_k: [0.0, 0.0, 0.0],
        dielectric_albedo_rgb: [0.47, 0.46, 0.44],
        opacity: 1.0,
        cauchy_dispersion_b: 0.0,
        micro_roughness_um: 14.0,
        thin_film_nm: 0.0,
        internal_loss_tangent: 0.036,
        dry_friction_coeff: 0.74,
        acoustic_porosity: 0.09,
        specific_heat_j_kg_k: 880.0,
        spark_flash_kelvin: 1_650.0,
    };

    /// Liquid Fresh Water at 20 °C (`998 kg/m^3`, bulk modulus `2.2 GPa`, `IOR = 1.333`).
    pub const WATER_20C: Self = Self {
        name: "Water20C",
        density_kg_m3: 998.0,
        youngs_modulus_gpa: 2.2,
        poisson_ratio: 0.495,
        yield_strength_mpa: 0.01,
        fracture_toughness_mpa_m05: 0.01,
        complex_ior_n: [1.331, 1.333, 1.337],
        extinction_k: [0.0, 0.0, 0.0],
        dielectric_albedo_rgb: [0.08, 0.28, 0.34],
        opacity: 0.35,
        cauchy_dispersion_b: 0.0031,
        micro_roughness_um: 0.08,
        thin_film_nm: 0.0,
        internal_loss_tangent: 0.45,
        dry_friction_coeff: 0.05,
        acoustic_porosity: 0.03,
        specific_heat_j_kg_k: 4_184.0,
        spark_flash_kelvin: 9_999.0,
    };

    /// High-Porosity Powder Snow (`180 kg/m^3`, strong acoustic muffling & subsurface scatter).
    pub const FRESH_SNOW: Self = Self {
        name: "FreshSnow",
        density_kg_m3: 180.0,
        youngs_modulus_gpa: 0.08,
        poisson_ratio: 0.25,
        yield_strength_mpa: 0.15,
        fracture_toughness_mpa_m05: 0.05,
        complex_ior_n: [1.309, 1.310, 1.313],
        extinction_k: [0.0, 0.0, 0.0],
        dielectric_albedo_rgb: [0.91, 0.94, 0.98],
        opacity: 1.0,
        cauchy_dispersion_b: 0.002,
        micro_roughness_um: 9.5,
        thin_film_nm: 0.0,
        internal_loss_tangent: 0.62,
        dry_friction_coeff: 0.14,
        acoustic_porosity: 0.82,
        specific_heat_j_kg_k: 2_090.0,
        spark_flash_kelvin: 9_999.0,
    };

    /// Piezo-Luminescent Zone Anomaly Crystal (`3,520 kg/m^3`, `410 GPa`, ultra-long bell ring & low-energy blue-violet discharge).
    pub const ANOMALY_CRYSTAL: Self = Self {
        name: "AnomalyCrystal",
        density_kg_m3: 3_520.0,
        youngs_modulus_gpa: 410.0,
        poisson_ratio: 0.18,
        yield_strength_mpa: 380.0,
        fracture_toughness_mpa_m05: 2.1,
        complex_ior_n: [2.408, 2.424, 2.448],
        extinction_k: [0.0, 0.0, 0.0],
        dielectric_albedo_rgb: [0.22, 0.78, 0.96],
        opacity: 0.55,
        cauchy_dispersion_b: 0.018,
        micro_roughness_um: 0.05,
        thin_film_nm: 320.0,
        internal_loss_tangent: 0.0004,
        dry_friction_coeff: 0.18,
        acoustic_porosity: 0.02,
        specific_heat_j_kg_k: 510.0,
        spark_flash_kelvin: 680.0,
    };

    /// Viscoelastic Ballistic Tissue Gel (`1,060 kg/m^3`, high subsurface scatter & heavy damping).
    pub const BALLISTIC_GEL: Self = Self {
        name: "BallisticGel",
        density_kg_m3: 1_060.0,
        youngs_modulus_gpa: 0.012,
        poisson_ratio: 0.48,
        yield_strength_mpa: 1.8,
        fracture_toughness_mpa_m05: 0.45,
        complex_ior_n: [1.39, 1.40, 1.41],
        extinction_k: [0.0, 0.0, 0.0],
        dielectric_albedo_rgb: [0.84, 0.58, 0.46],
        opacity: 0.72,
        cauchy_dispersion_b: 0.0025,
        micro_roughness_um: 1.4,
        thin_film_nm: 0.0,
        internal_loss_tangent: 0.38,
        dry_friction_coeff: 0.55,
        acoustic_porosity: 0.28,
        specific_heat_j_kg_k: 3_400.0,
        spark_flash_kelvin: 9_999.0,
    };

    pub const PRESETS: [Self; 8] = [
        Self::STRUCTURAL_STEEL,
        Self::TEMPERED_GLASS,
        Self::SEASONED_OAK,
        Self::REINFORCED_CONCRETE,
        Self::WATER_20C,
        Self::FRESH_SNOW,
        Self::ANOMALY_CRYSTAL,
        Self::BALLISTIC_GEL,
    ];

    /// Computes exact normal-incidence Maxwell Fresnel reflectance `F0` across `[R, G, B]`:
    /// `F0(lambda) = ((n - 1)^2 + k^2) / ((n + 1)^2 + k^2)`.
    #[must_use]
    pub fn maxwell_fresnel_f0(&self) -> [f32; 3] {
        let mut f0 = [0.04_f32; 3];
        for c in 0..3 {
            let n = self.complex_ior_n[c].max(1.0);
            let k = self.extinction_k[c].max(0.0);
            let num = (n - 1.0) * (n - 1.0) + k * k;
            let den = ((n + 1.0) * (n + 1.0) + k * k).max(1e-6);
            f0[c] = (num / den).clamp(0.0, 1.0);
        }
        f0
    }

    /// Derives physically consistent Disney/Maxwell PBR parameters (`SubstanceOpticalProps`).
    #[must_use]
    pub fn derive_optical_props(&self) -> SubstanceOpticalProps {
        let f0 = self.maxwell_fresnel_f0();
        let mean_k = (self.extinction_k[0] + self.extinction_k[1] + self.extinction_k[2]) / 3.0;
        // Conductors (`k > 0.5`) transition continuously to `metallic = 1.0` where `base_color = F0`.
        let metallic = ((mean_k - 0.15) / 1.25).clamp(0.0, 1.0);
        let base_rgb = [
            self.dielectric_albedo_rgb[0] * (1.0 - metallic) + f0[0] * metallic,
            self.dielectric_albedo_rgb[1] * (1.0 - metallic) + f0[1] * metallic,
            self.dielectric_albedo_rgb[2] * (1.0 - metallic) + f0[2] * metallic,
        ];
        // Map RMS micro-roughness `sigma_h` (0.02 um mirror .. 16 um rough stone) onto perceptual roughness `[0.04, 0.98]`.
        let roughness = ((self.micro_roughness_um.max(0.0) / 16.0).sqrt()).clamp(0.04, 0.98);
        let clearcoat = if self.thin_film_nm > 1.0 {
            (self.thin_film_nm / 250.0).clamp(0.15, 0.90)
        } else if self.opacity < 0.85 {
            0.65
        } else {
            0.0
        };
        let subsurface = if metallic < 0.1 && (self.density_kg_m3 < 500.0 || self.opacity < 0.9) {
            (1.0 - (self.density_kg_m3 / 2_600.0).clamp(0.0, 1.0)) * 0.65
        } else {
            0.0
        };
        let emissive_rgb = if self.spark_flash_kelvin < 800.0 {
            [base_rgb[0] * 0.25, base_rgb[1] * 0.35, base_rgb[2] * 0.45]
        } else {
            [0.0; 3]
        };

        SubstanceOpticalProps {
            base_color_rgba: [
                base_rgb[0].clamp(0.0, 1.0),
                base_rgb[1].clamp(0.0, 1.0),
                base_rgb[2].clamp(0.0, 1.0),
                self.opacity.clamp(0.05, 1.0),
            ],
            f0_rgb: f0,
            metallic,
            roughness,
            clearcoat,
            clearcoat_roughness: (roughness * 0.35).clamp(0.03, 0.45),
            subsurface,
            emissive_rgb,
        }
    }

    /// Derives mechanical stiffness, wave speed, viscoelastic restitution, friction, and Griffith
    /// critical fracture stress (`SubstanceMechanicalProps`).
    #[must_use]
    pub fn derive_mechanical_props(&self) -> SubstanceMechanicalProps {
        let rho = self.density_kg_m3.max(10.0);
        let e_pa = self.youngs_modulus_gpa.max(0.001) * 1.0e9;
        let nu = self.poisson_ratio.clamp(0.0, 0.495);
        // Longitudinal bar speed of sound `c_L = sqrt(E / rho)`.
        let c_l = (e_pa / rho).sqrt();
        let shear_gpa = self.youngs_modulus_gpa / (2.0 * (1.0 + nu));
        // Viscoelastic impact restitution `e = exp(-pi * tan(delta) * 0.85)` blended with plastic yield limit.
        let loss = self.internal_loss_tangent.clamp(0.0001, 2.0);
        let viscoelastic_e = (-std::f32::consts::PI * loss * 1.8).exp();
        let yield_factor = (self.yield_strength_mpa / 600.0).sqrt().clamp(0.18, 0.95);
        let restitution = (viscoelastic_e * (0.35 + 0.65 * yield_factor)).clamp(0.02, 0.94);

        // Griffith fracture stress `sigma_f = K_Ic / sqrt(pi * a_0)` for reference `a_0 = 1.0 mm` flaw:
        let flaw_m = 0.001_f32;
        let sigma_f_mpa =
            self.fracture_toughness_mpa_m05.max(0.01) / (std::f32::consts::PI * flaw_m).sqrt();

        SubstanceMechanicalProps {
            density_kg_m3: rho,
            longitudinal_wave_speed_mps: c_l,
            shear_modulus_gpa: shear_gpa,
            restitution,
            static_friction: self.dry_friction_coeff.clamp(0.01, 1.2),
            acoustic_absorption: self.acoustic_porosity.clamp(0.01, 0.98),
            critical_fracture_stress_mpa: sigma_f_mpa,
        }
    }

    /// Computes the critical impact impulse (`N·s`) required to initiate Griffith Voronoï fracture
    /// across an object of `cross_section_area_m2` and `contact_duration_sec` (`~1.5 ms` hard impact).
    #[must_use]
    pub fn critical_fracture_impulse_ns(&self, cross_section_area_m2: f32) -> f32 {
        let mech = self.derive_mechanical_props();
        // Peak dynamic contact stress `sigma ~ J / (A_eff * tau_contact)` where `A_eff` is local Hertzian contact patch (`~1.5%` of cross-section).
        let a_hertz = (cross_section_area_m2.max(1e-4)) * 0.015;
        let tau_contact =
            (0.0025 * (200.0 / self.youngs_modulus_gpa.max(1.0)).sqrt()).clamp(0.0004, 0.012);
        mech.critical_fracture_stress_mpa * 1.0e6 * a_hertz * tau_contact
    }

    /// Converts a Kelvin blackbody temperature (`800 K .. 12,000 K`) into linear HDR RGB chromaticity.
    #[must_use]
    pub fn blackbody_linear_rgb(kelvin: f32) -> [f32; 3] {
        let t = (kelvin.clamp(800.0, 15_000.0)) / 100.0;
        let r = if t <= 66.0 {
            1.0
        } else {
            (1.292_936_2 * (t - 60.0).powf(-0.133_204_76)).clamp(0.0, 1.0)
        };
        let g = if t <= 66.0 {
            (0.390_081_58 * t.ln() - 0.631_841_4).clamp(0.0, 1.0)
        } else {
            (1.129_890_9 * (t - 60.0).powf(-0.075_514_85)).clamp(0.0, 1.0)
        };
        let b = if t >= 66.0 {
            1.0
        } else if t <= 19.0 {
            0.0
        } else {
            (0.543_206_8 * (t - 10.0).ln() - 1.196_254_1).clamp(0.0, 1.0)
        };
        // Convert approximate sRGB transfer to linear radiometric RGB:
        [r.powf(2.2), g.powf(2.2), b.powf(2.2)]
    }

    /// Evaluates localized adiabatic shear-band flash heating from `impact_energy_joules`; if the
    /// flash temperature exceeds `self.spark_flash_kelvin`, synthesizes a physically colored
    /// [`GpuVfxEmitterCmd`] burst (`Some(cmd)`), otherwise returns `None` (e.g. wood, water, snow)!
    #[must_use]
    pub fn derive_impact_spark_emitter(
        &self,
        impact_origin: Vec3,
        impact_normal: Vec3,
        impact_energy_joules: f32,
        pool_first: u32,
        seed: u32,
    ) -> Option<GpuVfxEmitterCmd> {
        if impact_energy_joules <= 0.05 {
            return None;
        }
        // Microscopic asperity shear volume `~ 0.25 mm^3 = 2.5e-10 m^3` absorbs ~15% of impact energy:
        let asperity_mass_kg = (self.density_kg_m3.max(100.0)) * 2.5e-10;
        let heat_cap = (asperity_mass_kg * self.specific_heat_j_kg_k.max(200.0)).max(1e-7);
        let delta_t_kelvin = (impact_energy_joules * 0.15) / heat_cap;
        let flash_kelvin = 293.15 + delta_t_kelvin.min(6_500.0);
        if flash_kelvin < self.spark_flash_kelvin {
            return None;
        }

        let bb = Self::blackbody_linear_rgb(flash_kelvin);
        let emissive_gain = ((flash_kelvin - self.spark_flash_kelvin) / 600.0).clamp(1.5, 14.0);
        let n = impact_normal.normalize_or_zero();
        let dir = if n == Vec3::ZERO { Vec3::Y } else { n };
        let mech = self.derive_mechanical_props();
        let count = ((impact_energy_joules * 0.8) as u32).clamp(6, 96);
        let speed_max = (impact_energy_joules.sqrt() * 2.2).clamp(3.0, 22.0);

        Some(GpuVfxEmitterCmd {
            origin_spread: [impact_origin.x, impact_origin.y, impact_origin.z, 0.85],
            dir_speed_min: [dir.x, dir.y, dir.z, speed_max * 0.35],
            gravity_speed_max: [0.0, -9.81, 0.0, speed_max],
            physics_params: [0.45, 0.8, 1.6, mech.restitution],
            life_size_floor: [0.42, 0.035, 0.008, -1.0e9],
            tint_rgba: [
                bb[0] * emissive_gain,
                bb[1] * emissive_gain,
                bb[2] * emissive_gain,
                1.0,
            ],
            pool_range: [pool_first, 256, 0, count],
            stretch_seed_blend: [2.5_f32.to_bits(), seed, 1, 1],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_substance_couples_maxwell_fresnel_mechanics_fracture_and_blackbody_sparks() {
        let steel = PhysicalSubstance::STRUCTURAL_STEEL;
        let glass = PhysicalSubstance::TEMPERED_GLASS;
        let snow = PhysicalSubstance::FRESH_SNOW;

        let steel_opt = steel.derive_optical_props();
        let glass_opt = glass.derive_optical_props();
        assert!(steel_opt.metallic > 0.95);
        assert!(steel_opt.f0_rgb[0] > 0.50); // Real complex-IOR conductor reflectance!
        assert!(glass_opt.metallic < 0.01);
        assert!((glass_opt.f0_rgb[1] - 0.042).abs() < 0.01); // Dielectric `(1.52-1)^2/(1.52+1)^2 = 0.0425`!

        let steel_mech = steel.derive_mechanical_props();
        let snow_mech = snow.derive_mechanical_props();
        // Speed of sound in steel `~ 5,110 m/s`!
        assert!((steel_mech.longitudinal_wave_speed_mps - 5_110.0).abs() < 120.0);
        assert!(steel_mech.restitution > snow_mech.restitution + 0.45);

        // Tempered glass shatters at a vastly lower impulse than structural steel of identical cross-section!
        let j_glass = glass.critical_fracture_impulse_ns(0.04);
        let j_steel = steel.critical_fracture_impulse_ns(0.04);
        assert!(j_steel > j_glass * 20.0);

        // Hard impact (`25 J`) strikes pyrophoric orange-white sparks on steel, but `None` on snow/water!
        let spark = steel
            .derive_impact_spark_emitter(Vec3::ZERO, Vec3::Y, 25.0, 0, 7)
            .expect("expected pyrophoric steel sparks on 25 J impact");
        assert!(spark.tint_rgba[0] > 1.5);
        assert!(snow
            .derive_impact_spark_emitter(Vec3::ZERO, Vec3::Y, 25.0, 0, 7)
            .is_none());
    }
}
