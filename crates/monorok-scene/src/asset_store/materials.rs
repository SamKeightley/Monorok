/// Multi-lobe Disney / glTF 2.0 + Dielectric Glass Refraction runtime PBR material descriptor (`SHD-006`, `REN-M03`, `REN-H06`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeMaterialDesc {
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub uv_scale: f32,
    pub alpha_cutoff: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub sheen_intensity: f32,
    pub sheen_roughness: f32,
    pub subsurface: f32,
    pub ior: f32,
    pub thin_film_iridescence: f32,
    pub thin_film_thickness_nm: f32,
    pub spectral_dispersion: f32,
    pub albedo_texture: Option<u32>,
    pub normal_texture: Option<u32>,
    pub metallic_roughness_texture: Option<u32>,
    /// Optional linear `RGBA8` channel-weight mask (`R, G, B, A`) for 4-layer terrain detail splatting.
    pub splat_mask_texture: Option<u32>,
    /// Optional 4 `RGBA8` detail albedo textures (`[R, G, B, A]`) blended across terrain via `splat_mask_texture`.
    pub splat_detail_textures: [Option<u32>; 4],
    /// UV repeat scale applied to terrain detail textures (default `60.0`).
    pub splat_detail_scale: f32,
    /// World-space metres-to-UV scale (`> 0.0` enables triplanar X/Y/Z detail projection on steep cliffs).
    pub splat_uv_per_metre: f32,
    /// Unlit volumetric sprite blend mode (`0` = standard PBR/glass/cutout, `1` = premultiplied
    /// alpha-blended sprite, `2` = pure additive sprite, `3` = alpha-weighted additive sprite).
    pub particle_blend_mode: u8,
}

impl Default for RuntimeMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [0.88, 0.85, 0.80, 1.0],
            emissive: [0.0, 0.0, 0.0],
            metallic: 0.05,
            roughness: 0.65,
            uv_scale: 1.0,
            alpha_cutoff: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.12,
            sheen_intensity: 0.0,
            sheen_roughness: 0.45,
            subsurface: 0.0,
            ior: 1.52,
            thin_film_iridescence: 0.0,
            thin_film_thickness_nm: 420.0,
            spectral_dispersion: 0.0,
            albedo_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            splat_mask_texture: None,
            splat_detail_textures: [None; 4],
            splat_detail_scale: 60.0,
            splat_uv_per_metre: 0.0,
            particle_blend_mode: 0,
        }
    }
}

impl RuntimeMaterialDesc {
    /// Derives a physically consistent multi-lobe Disney/Maxwell PBR material directly from a
    /// real-units SI [`monorok_core::PhysicalSubstance`] tensor (`PHY-010`, `REN-H02`).
    #[must_use]
    pub fn from_physical_substance(sub: &monorok_core::PhysicalSubstance) -> Self {
        let opt = sub.derive_optical_props();
        Self {
            base_color: opt.base_color_rgba,
            emissive: opt.emissive_rgb,
            metallic: opt.metallic,
            roughness: opt.roughness,
            clearcoat: opt.clearcoat,
            clearcoat_roughness: opt.clearcoat_roughness,
            subsurface: opt.subsurface,
            ior: sub.complex_ior_n[1].clamp(1.0, 3.2),
            thin_film_iridescence: if sub.thin_film_nm > 1.0 { 0.85 } else { 0.0 },
            thin_film_thickness_nm: if sub.thin_film_nm > 1.0 {
                sub.thin_film_nm
            } else {
                420.0
            },
            spectral_dispersion: (sub.cauchy_dispersion_b * 120.0).clamp(0.0, 1.0),
            ..Self::default()
        }
    }

    /// Derives an aged multi-lobe Disney + Belcour-Barla thin-film iridescent PBR material by
    /// evolving `base` through its persistent [`monorok_sim::ChronoSurfaceHistory`] biography (`REN-H16`).
    #[must_use]
    pub fn from_aged_substance(
        base: &monorok_core::PhysicalSubstance,
        history: &monorok_sim::ChronoSurfaceHistory,
    ) -> Self {
        let aged = history.evolve_substance(base);
        Self::from_physical_substance(&aged)
    }
}

impl RuntimeMaterialDesc {
    #[must_use]
    pub fn dielectric_glass(tint_rgb: [f32; 3], ior: f32, roughness: f32, opacity: f32) -> Self {
        Self {
            base_color: [
                tint_rgb[0],
                tint_rgb[1],
                tint_rgb[2],
                opacity.clamp(0.02, 0.90),
            ],
            metallic: 0.0,
            roughness: roughness.clamp(0.02, 0.65),
            alpha_cutoff: 0.0,
            clearcoat: 1.0,
            clearcoat_roughness: roughness.clamp(0.02, 0.35),
            ior: ior.clamp(1.01, 2.65),
            spectral_dispersion: 0.38,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn iridescent_metal(
        tint_rgb: [f32; 3],
        roughness: f32,
        iridescence: f32,
        thickness_nm: f32,
    ) -> Self {
        Self {
            base_color: [tint_rgb[0], tint_rgb[1], tint_rgb[2], 1.0],
            metallic: 0.92,
            roughness: roughness.clamp(0.03, 0.45),
            clearcoat: 0.85,
            clearcoat_roughness: 0.04,
            thin_film_iridescence: iridescence.clamp(0.0, 1.0),
            thin_film_thickness_nm: thickness_nm.clamp(200.0, 800.0),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn mirror_metal(tint_rgb: [f32; 3], roughness: f32) -> Self {
        Self {
            base_color: [tint_rgb[0], tint_rgb[1], tint_rgb[2], 1.0],
            metallic: 0.98,
            roughness: roughness.clamp(0.03, 0.40),
            clearcoat: 0.35,
            clearcoat_roughness: 0.04,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn subsurface_wax(color_rgb: [f32; 3], emissive_rgb: [f32; 3], subsurface: f32) -> Self {
        Self {
            base_color: [color_rgb[0], color_rgb[1], color_rgb[2], 1.0],
            emissive: emissive_rgb,
            metallic: 0.0,
            roughness: 0.38,
            subsurface: subsurface.clamp(0.0, 1.0),
            sheen_intensity: 0.18,
            sheen_roughness: 0.55,
            ..Self::default()
        }
    }

    /// Creates an unlit premultiplied alpha-blended volumetric particle sprite material
    /// (`particle_blend_mode = 1`, e.g. smoke, dust, steam, blood mist).
    #[must_use]
    pub fn particle_alpha(albedo_texture: Option<u32>, tint: [f32; 4], intensity: f32) -> Self {
        Self {
            base_color: tint,
            emissive: [intensity.max(0.05), 0.0, 0.0],
            metallic: 0.0,
            roughness: 1.0,
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: 1,
            ..Self::default()
        }
    }

    /// Creates an unlit additive volumetric particle sprite material (`particle_blend_mode = 2`
    /// when `!use_alpha`, or `3` when `use_alpha` weights glow by `tex.a * vert.a`).
    #[must_use]
    pub fn particle_additive(
        albedo_texture: Option<u32>,
        tint: [f32; 4],
        intensity: f32,
        use_alpha: bool,
    ) -> Self {
        Self {
            base_color: tint,
            emissive: [intensity.max(0.05), 0.0, 0.0],
            metallic: 0.0,
            roughness: 1.0,
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: if use_alpha { 3 } else { 2 },
            ..Self::default()
        }
    }

    /// Creates a soft multiplicative surface decal material (`particle_blend_mode = 4`, e.g. scorch marks, soot, bullet craters).
    #[must_use]
    pub fn decal_multiply(albedo_texture: Option<u32>, tint: [f32; 4]) -> Self {
        Self {
            base_color: tint,
            emissive: [1.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.95,
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: 4,
            ..Self::default()
        }
    }

    /// Creates a soft alpha-blended surface decal material lit by primary surface irradiance
    /// (`particle_blend_mode = 5`, with wet specular highlights when `roughness < 0.35`, e.g. fresh blood splatters).
    #[must_use]
    pub fn decal_lit_alpha(albedo_texture: Option<u32>, tint: [f32; 4], roughness: f32) -> Self {
        Self {
            base_color: tint,
            emissive: [1.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: roughness.clamp(0.04, 1.0),
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: 5,
            ..Self::default()
        }
    }
}
