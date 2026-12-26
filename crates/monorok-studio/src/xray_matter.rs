//! Physical-Reality X-Ray Viewport Lenses & SI-Matter First Authoring (`TOOL-013`).
//!
//! Because Monorok's single `TLAS` + `SHARC` + `PhysicalSubstance` + `AcousticPortalGraph`
//! drives light, heat, sound, fracture, and navigation, creators can:
//! - Inspect any multi-physics field live in the viewport via [`ViewportLensMode`].
//! - Paint real physical matter ([`SiMatterPreset`]) onto geometry and auto-derive optical BSDF,
//!   mass from mesh volume × SI density, restitution, Kirchhoff modal audio pitch/damping,
//!   thermal conductivity, and fracture toughness—with explicit per-property override indicators.

use monorok_core::{Color, PhysicalSubstance};

/// 11 real-time diagnostic viewport lenses spanning GPU rendering and unified multi-physics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewportLensMode {
    #[default]
    FinalAgx = 0,
    Albedo = 1,
    RoughnessMetallic = 2,
    Vis64Meshlets = 3,
    SharcRadianceCache = 4,
    HiZOcclusion = 5,
    ThermalEntropy = 6,
    StructuralStress = 7,
    AcousticPortals = 8,
    OrcaNavCrowd = 9,
    BallisticPenetration = 10,
}

impl ViewportLensMode {
    pub const ALL: [Self; 11] = [
        Self::FinalAgx,
        Self::Albedo,
        Self::RoughnessMetallic,
        Self::Vis64Meshlets,
        Self::SharcRadianceCache,
        Self::HiZOcclusion,
        Self::ThermalEntropy,
        Self::StructuralStress,
        Self::AcousticPortals,
        Self::OrcaNavCrowd,
        Self::BallisticPenetration,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FinalAgx => "Lit (AgX)",
            Self::Albedo => "Albedo",
            Self::RoughnessMetallic => "Rough / Metal",
            Self::Vis64Meshlets => "Vis64 Meshlets",
            Self::SharcRadianceCache => "SHARC GI Grid",
            Self::HiZOcclusion => "Hi-Z Depth",
            Self::ThermalEntropy => "X-Ray: Thermal",
            Self::StructuralStress => "X-Ray: Stress",
            Self::AcousticPortals => "X-Ray: Acoustics",
            Self::OrcaNavCrowd => "X-Ray: AI/Nav",
            Self::BallisticPenetration => "X-Ray: Ballistics",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        let idx = (self as usize + 1) % Self::ALL.len();
        Self::ALL[idx]
    }

    #[must_use]
    pub const fn is_physics_xray(self) -> bool {
        matches!(
            self,
            Self::ThermalEntropy
                | Self::StructuralStress
                | Self::AcousticPortals
                | Self::OrcaNavCrowd
                | Self::BallisticPenetration
        )
    }

    /// Maps a normalized `[0, 1]` diagnostic intensity (e.g. stress ratio or heat) to an Okabe-Ito /
    /// perceptually uniform corporate-blue -> amber -> hot-white heatmap color.
    #[must_use]
    pub fn heatmap_color(normalized: f32) -> Color {
        let t = normalized.clamp(0.0, 1.0);
        if t < 0.5 {
            let u = t * 2.0;
            Color::new(0.04 + u * 0.25, 0.30 + u * 0.36, 0.56 + u * 0.31, 1.0)
        } else {
            let u = (t - 0.5) * 2.0;
            Color::new(0.29 + u * 0.67, 0.66 - u * 0.16, 0.87 - u * 0.72, 1.0)
        }
    }
}

/// Real SI-unit physical matter preset unifying optical BSDF, rigid-body mass, modal acoustics, and fracture.
#[derive(Clone, Copy, Debug)]
pub struct SiMatterPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub albedo_rgb: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub clearcoat: f32,
    pub ior: f32,
    pub density_kg_m3: f32,
    pub restitution: f32,
    pub modal_base_hz: f32,
    pub modal_damping: f32,
    pub thermal_conductivity_w_mk: f32,
    pub fracture_toughness_mpa: f32,
}

impl SiMatterPreset {
    /// Derives realistic rigid-body mass in kilograms from `volume_m3` × SI `density_kg_m3`.
    #[must_use]
    pub fn derived_mass_kg(&self, volume_m3: f32) -> f32 {
        (volume_m3.max(0.001) * self.density_kg_m3).clamp(0.05, 250_000.0)
    }

    /// Converts this authoring preset into Monorok's canonical [`PhysicalSubstance`] SI tensor.
    #[must_use]
    pub fn to_physical_substance(&self) -> PhysicalSubstance {
        let mut s = PhysicalSubstance::ANOMALY_CRYSTAL;
        s.name = self.label;
        s.density_kg_m3 = self.density_kg_m3;
        s.fracture_toughness_mpa_m05 = self.fracture_toughness_mpa;
        s.dielectric_albedo_rgb = self.albedo_rgb;
        s.complex_ior_n = [self.ior, self.ior, self.ior];
        s
    }
}

pub const SI_MATTER_PRESETS: [SiMatterPreset; 8] = [
    SiMatterPreset {
        id: "tempered_steel",
        label: "Tempered Steel",
        albedo_rgb: [0.58, 0.64, 0.72],
        metallic: 0.94,
        roughness: 0.24,
        clearcoat: 0.25,
        ior: 2.50,
        density_kg_m3: 7850.0,
        restitution: 0.32,
        modal_base_hz: 1120.0,
        modal_damping: 0.14,
        thermal_conductivity_w_mk: 46.0,
        fracture_toughness_mpa: 65.0,
    },
    SiMatterPreset {
        id: "wet_basalt",
        label: "Wet Basalt",
        albedo_rgb: [0.16, 0.19, 0.24],
        metallic: 0.04,
        roughness: 0.22,
        clearcoat: 0.78,
        ior: 1.54,
        density_kg_m3: 2950.0,
        restitution: 0.12,
        modal_base_hz: 410.0,
        modal_damping: 0.42,
        thermal_conductivity_w_mk: 2.1,
        fracture_toughness_mpa: 2.6,
    },
    SiMatterPreset {
        id: "seasoned_oak",
        label: "Seasoned Oak",
        albedo_rgb: [0.46, 0.31, 0.19],
        metallic: 0.0,
        roughness: 0.68,
        clearcoat: 0.08,
        ior: 1.50,
        density_kg_m3: 720.0,
        restitution: 0.24,
        modal_base_hz: 290.0,
        modal_damping: 0.58,
        thermal_conductivity_w_mk: 0.17,
        fracture_toughness_mpa: 8.5,
    },
    SiMatterPreset {
        id: "reinforced_concrete",
        label: "Reinforced Concrete",
        albedo_rgb: [0.48, 0.50, 0.53],
        metallic: 0.02,
        roughness: 0.82,
        clearcoat: 0.0,
        ior: 1.52,
        density_kg_m3: 2400.0,
        restitution: 0.08,
        modal_base_hz: 240.0,
        modal_damping: 0.65,
        thermal_conductivity_w_mk: 1.7,
        fracture_toughness_mpa: 1.4,
    },
    SiMatterPreset {
        id: "borosilicate_glass",
        label: "Borosilicate Glass",
        albedo_rgb: [0.76, 0.89, 0.96],
        metallic: 0.0,
        roughness: 0.04,
        clearcoat: 1.0,
        ior: 1.47,
        density_kg_m3: 2230.0,
        restitution: 0.22,
        modal_base_hz: 1840.0,
        modal_damping: 0.09,
        thermal_conductivity_w_mk: 1.14,
        fracture_toughness_mpa: 0.77,
    },
    SiMatterPreset {
        id: "glacial_ice",
        label: "Glacial Ice",
        albedo_rgb: [0.52, 0.78, 0.94],
        metallic: 0.0,
        roughness: 0.10,
        clearcoat: 0.92,
        ior: 1.31,
        density_kg_m3: 917.0,
        restitution: 0.15,
        modal_base_hz: 960.0,
        modal_damping: 0.22,
        thermal_conductivity_w_mk: 2.22,
        fracture_toughness_mpa: 0.12,
    },
    SiMatterPreset {
        id: "anodized_aluminum",
        label: "Corporate Blue Alloy",
        albedo_rgb: [0.09, 0.53, 0.72],
        metallic: 0.88,
        roughness: 0.26,
        clearcoat: 0.42,
        ior: 1.44,
        density_kg_m3: 2700.0,
        restitution: 0.35,
        modal_base_hz: 1380.0,
        modal_damping: 0.12,
        thermal_conductivity_w_mk: 205.0,
        fracture_toughness_mpa: 34.0,
    },
    SiMatterPreset {
        id: "copper_busbar",
        label: "Copper Busbar",
        albedo_rgb: [0.85, 0.48, 0.34],
        metallic: 0.98,
        roughness: 0.20,
        clearcoat: 0.15,
        ior: 1.10,
        density_kg_m3: 8960.0,
        restitution: 0.20,
        modal_base_hz: 820.0,
        modal_damping: 0.18,
        thermal_conductivity_w_mk: 401.0,
        fracture_toughness_mpa: 52.0,
    },
];

/// Finds a built-in [`SiMatterPreset`] by canonical `id`.
#[must_use]
pub fn find_si_matter_preset(id: &str) -> Option<&'static SiMatterPreset> {
    SI_MATTER_PRESETS.iter().find(|p| p.id == id)
}

/// Entity binding pairing an SI matter preset with explicit artistic overrides (blue-dot resettable!).
#[derive(Clone, Debug, PartialEq)]
pub struct SiMatterBinding {
    pub preset_id: String,
    pub roughness_override: Option<f32>,
    pub mass_override_kg: Option<f32>,
    pub restitution_override: Option<f32>,
}

impl SiMatterBinding {
    #[must_use]
    pub fn from_preset(preset_id: impl Into<String>) -> Self {
        Self {
            preset_id: preset_id.into(),
            roughness_override: None,
            mass_override_kg: None,
            restitution_override: None,
        }
    }

    #[must_use]
    pub fn has_any_override(&self) -> bool {
        self.roughness_override.is_some()
            || self.mass_override_kg.is_some()
            || self.restitution_override.is_some()
    }

    pub fn reset_to_physical_truth(&mut self) {
        self.roughness_override = None;
        self.mass_override_kg = None;
        self.restitution_override = None;
    }

    #[must_use]
    pub fn effective_mass_kg(&self, volume_m3: f32) -> f32 {
        if let Some(m) = self.mass_override_kg {
            return m;
        }
        find_si_matter_preset(&self.preset_id).map_or(10.0, |p| p.derived_mass_kg(volume_m3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn si_matter_auto_derives_physical_mass_and_resets_overrides() {
        let steel = find_si_matter_preset("tempered_steel").expect("steel preset");
        assert!((steel.derived_mass_kg(0.5) - 3925.0).abs() < 1e-2);

        let mut binding = SiMatterBinding::from_preset("tempered_steel");
        assert!(!binding.has_any_override());
        binding.mass_override_kg = Some(42.0);
        assert!(binding.has_any_override());
        assert!((binding.effective_mass_kg(0.5) - 42.0).abs() < 1e-4);

        binding.reset_to_physical_truth();
        assert!(!binding.has_any_override());
        assert!((binding.effective_mass_kg(0.5) - 3925.0).abs() < 1e-2);
    }

    #[test]
    fn viewport_lens_cycle_covers_all_eleven_modes() {
        let mut mode = ViewportLensMode::FinalAgx;
        for _ in 0..ViewportLensMode::ALL.len() {
            mode = mode.next();
        }
        assert_eq!(mode, ViewportLensMode::FinalAgx);
        assert!(ViewportLensMode::ThermalEntropy.is_physics_xray());
        assert!(!ViewportLensMode::FinalAgx.is_physics_xray());
    }
}
