//! Shared 16-byte-aligned `#[repr(C, align(16))]` POD structs for the renderer
//! (`shaders/pbr_gi_post.slang`, `SHD-004`, `REN-H02`..`REN-H06`).

use std::mem::size_of;

use monorok_core::Vec3;
pub use monorok_core::{ArtStyleMode, DisplayTonemap, WeatherMode};

/// 496-byte `#[repr(C, align(16))]` frame uniform block matching `GpuFrameUniforms` in
/// `shaders/pbr_gi_post.slang` (`SHD-004`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuFrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_eye_fov: [f32; 4],
    pub camera_forward_aspect: [f32; 4],
    pub camera_right_exposure: [f32; 4],
    pub camera_up_time: [f32; 4],
    pub sun_dir_lux: [f32; 4],
    pub sun_color_fog_density: [f32; 4],
    pub fog_params: [f32; 4],
    pub post_params0: [f32; 4],
    pub post_params1: [f32; 4],
    pub fog_color_start: [f32; 4],
    pub color_grade_params: [f32; 4],
    pub sky_params0: [f32; 4],
    pub sky_tint_clouds_rot: [f32; 4],
    pub clouds_color_alpha: [f32; 4],
    pub clouds_offset_pad: [f32; 4],
    pub ppe_color_base_gray: [f32; 4],
    pub ppe_color_gray_duality_h: [f32; 4],
    pub ppe_color_add_duality_v: [f32; 4],
    pub ppe_noise_blur: [f32; 4],
    pub counts_and_flags: [u32; 4],
    pub weather_sky_params0: [f32; 4],
    pub lightning_params: [f32; 4],
    pub emission_params: [f32; 4],
}

const _: () = assert!(size_of::<GpuFrameUniforms>() == 496);

impl Default for GpuFrameUniforms {
    fn default() -> Self {
        let id4 = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self {
            view_proj: id4,
            prev_view_proj: id4,
            camera_eye_fov: [0.0, 2.0, 5.0, 0.577_35],
            camera_forward_aspect: [0.0, 0.0, -1.0, 16.0 / 9.0],
            camera_right_exposure: [1.0, 0.0, 0.0, 0.0],
            camera_up_time: [0.0, 1.0, 0.0, 0.0],
            sun_dir_lux: [0.35, 0.80, 0.45, 3.0],
            sun_color_fog_density: [1.0, 0.95, 0.88, 0.002],
            fog_params: [0.08, 0.62, 0.80, 1.0],
            post_params0: [0.20, 0.0, 0.20, 0.0],
            post_params1: [6.0, 0.0, 0.0, 1.0],
            fog_color_start: [-1.0, 0.0, 0.0, 0.0],
            color_grade_params: [0.0, 1.0, 1.0, 0.0],
            sky_params0: [0.0; 4],
            sky_tint_clouds_rot: [1.0, 1.0, 1.0, 0.0],
            clouds_color_alpha: [1.0, 1.0, 1.0, 0.0],
            clouds_offset_pad: [0.0; 4],
            ppe_color_base_gray: [0.5, 0.5, 0.5, 0.0],
            ppe_color_gray_duality_h: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            ppe_color_add_duality_v: [0.0; 4],
            ppe_noise_blur: [0.0, 1.0, 30.0, 0.0],
            counts_and_flags: [0; 4],
            weather_sky_params0: [0.25, 0.55, 0.0, 0.0],
            lightning_params: [0.0; 4],
            emission_params: [0.0; 4],
        }
    }
}

impl GpuFrameUniforms {
    pub const FLAG_CAMERA_CUT_RESET: u32 = 1 << 0;
    pub const FLAG_BGRA_SWAPCHAIN_SWIZZLE: u32 = 1 << 1;
    pub const FLAG_ENABLE_RT_REFLECTIONS: u32 = 1 << 2;
    pub const FLAG_ENABLE_VOLUMETRIC_GOD_RAYS: u32 = 1 << 3;
    pub const FLAG_ENABLE_AUTO_EXPOSURE: u32 = 1 << 4;
    pub const FLAG_ENABLE_TAA_JITTER: u32 = 1 << 5;

    pub const SKY_FLAG_CUBEMAPS: u32 = 1 << 0;
    pub const SKY_FLAG_CLOUDS: u32 = 1 << 1;
    pub const SKY_FLAG_CAUSTICS: u32 = 1 << 2;
    pub const SKY_FLAG_PARTICLES: u32 = 1 << 3;
    pub const SKY_FLAG_HAS_RAIN_OVERRIDE: u32 = 1 << 4;
    pub const SKY_FLAG_HAS_PUDDLE_OVERRIDE: u32 = 1 << 12;
    pub const SKY_FLAG_SKY_LUT_ACTIVE: u32 = 1 << 20;
    pub const SKY_FLAG_FROXEL_HDR_ACTIVE: u32 = 1 << 21;
    pub const SKY_FLAG_BLOOM_PYRAMID_ACTIVE: u32 = 1 << 22;
    pub const SKY_FLAG_TEMPORAL_SPLIT_ACTIVE: u32 = 1 << 23;

    /// Packs optional `rain_wetness_override` (`[0, 1]`, `< 0` = auto) and `puddle_coverage_override`
    /// (`[0, 1]`, `< 0` = auto) into bits `4..=19` of the 24-bit integer-exact `sky_params0[3]` flag word.
    #[must_use]
    pub fn pack_surface_wetness_overrides(
        sky_flags: u32,
        rain_wetness_override: f32,
        puddle_coverage_override: f32,
    ) -> u32 {
        let mut bits = sky_flags & !(0xFFFF << 4);
        if rain_wetness_override >= 0.0 {
            let q = (rain_wetness_override.clamp(0.0, 1.0) * 127.0).round() as u32;
            bits |= Self::SKY_FLAG_HAS_RAIN_OVERRIDE | ((q & 0x7F) << 5);
        }
        if puddle_coverage_override >= 0.0 {
            let q = (puddle_coverage_override.clamp(0.0, 1.0) * 127.0).round() as u32;
            bits |= Self::SKY_FLAG_HAS_PUDDLE_OVERRIDE | ((q & 0x7F) << 13);
        }
        bits
    }

    /// Returns a copy of `self` with optional rain wetness and puddle coverage overrides encoded
    /// into `sky_params0[3]` while keeping the canonical 496-byte `GpuFrameUniforms` layout intact.
    #[must_use]
    pub fn with_wetness_overrides(
        mut self,
        rain_wetness_override: f32,
        puddle_coverage_override: f32,
    ) -> Self {
        let cur = self.sky_params0[3].max(0.0).round() as u32;
        let next = Self::pack_surface_wetness_overrides(
            cur,
            rain_wetness_override,
            puddle_coverage_override,
        );
        self.sky_params0[3] = next as f32;
        self
    }
}

/// Packs per-material highlight (`bit 0`), Belcour-Barla thin-film iridescence intensity (`bits 8..=15`),
/// film thickness `200..800 nm` (`bits 16..=23`), and Cauchy spectral dispersion (`bits 24..=31`)
/// into `GpuMaterial::tiles[3]` without increasing the 80-byte material footprint.
#[must_use]
pub fn pack_material_optical_flags(
    selected_highlight: bool,
    thin_film_iridescence: f32,
    thin_film_thickness_nm: f32,
    spectral_dispersion: f32,
) -> u32 {
    let sel = u32::from(selected_highlight);
    let irid = (thin_film_iridescence.clamp(0.0, 1.0) * 255.0).round() as u32;
    let thick_norm =
        ((thin_film_thickness_nm.clamp(200.0, 800.0) - 200.0) / 600.0 * 255.0).round() as u32;
    let disp = (spectral_dispersion.clamp(0.0, 1.0) * 255.0).round() as u32;
    sel | ((irid & 0xFF) << 8) | ((thick_norm & 0xFF) << 16) | ((disp & 0xFF) << 24)
}

/// 32-byte `#[repr(C, align(16))]` coupled `monorok-physics` -> GPU surface interaction stamp
/// driving live 3D water/puddle wave packets (with photon caustics!) and snow compression tracks.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuPhysicsSurfaceStamp {
    /// `xyz` = world-space contact position, `w` = outer influence radius in meters.
    pub pos_radius: [f32; 4],
    /// `x` = age in seconds, `y` = normalized impulse `[0, 1]`, `z` = kind (`0.0` = ripple, `1.0` = snow track), `w` = pad.
    pub age_strength_kind: [f32; 4],
}

const _: () = assert!(size_of::<GpuPhysicsSurfaceStamp>() == 32);

/// 112-byte `#[repr(C, align(16))]` multi-lobe Disney/glTF 2.0 + 4-channel terrain splat material
/// matching `GpuMaterial` in `shaders/pbr_gi_post.slang` (`SHD-004`, `REN-M03`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuMaterial {
    pub base_color: [f32; 4],
    pub emissive_metallic: [f32; 4],
    pub rough_uv_cutoff_coat: [f32; 4],
    pub coat_rough_sheen_subsurf: [f32; 4],
    pub tiles: [u32; 4],
    pub splat_detail_tiles: [u32; 4],
    pub splat_params: [f32; 4],
}

const _: () = assert!(size_of::<GpuMaterial>() == 112);

/// 64-byte `#[repr(C, align(16))]` GPU punctual/spot light matching `GpuPunctualLight` in
/// `shaders/pbr_gi_post.slang` (`SHD-004`, `REN-M04`, `REN-H04`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuPunctualLight {
    pub pos_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub dir_inner_cos: [f32; 4],
    pub outer_radius_shadow_vol: [f32; 4],
}

const _: () = assert!(size_of::<GpuPunctualLight>() == 64);

impl GpuPunctualLight {
    /// Builds an omnidirectional GPU point light (`dir_inner_cos[3] = -2.0`).
    #[must_use]
    pub fn point(
        position: Vec3,
        color: Vec3,
        luminous_power: f32,
        range_m: f32,
        source_radius_m: f32,
        cast_shadows: bool,
    ) -> Self {
        Self {
            pos_range: [position.x, position.y, position.z, range_m.max(0.1)],
            color_intensity: [color.x, color.y, color.z, luminous_power.max(0.0)],
            dir_inner_cos: [0.0, -1.0, 0.0, -2.0],
            outer_radius_shadow_vol: [
                -2.0,
                source_radius_m.max(0.0),
                if cast_shadows { 1.0 } else { 0.0 },
                1.0,
            ],
        }
    }

    /// Builds a directional cone GPU spotlight with smooth inner/outer angular falloff.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn spot(
        position: Vec3,
        direction: Vec3,
        color: Vec3,
        luminous_power: f32,
        range_m: f32,
        inner_cone_rad: f32,
        outer_cone_rad: f32,
        source_radius_m: f32,
        cast_shadows: bool,
    ) -> Self {
        let d = direction.normalize_or_zero();
        let outer = outer_cone_rad.clamp(0.02, 1.55);
        let inner = inner_cone_rad.clamp(0.01, outer - 0.005);
        Self {
            pos_range: [position.x, position.y, position.z, range_m.max(0.1)],
            color_intensity: [color.x, color.y, color.z, luminous_power.max(0.0)],
            dir_inner_cos: [d.x, d.y, d.z, inner.cos()],
            outer_radius_shadow_vol: [
                outer.cos(),
                source_radius_m.max(0.0),
                if cast_shadows { 1.0 } else { 0.0 },
                1.25,
            ],
        }
    }
}

/// Backend-agnostic triangle mesh asset (`POSITION`, smooth `NORMAL`, `TEXCOORD_0`, `INDICES`)
/// uploaded into Vulkan `VK_KHR_acceleration_structure` or DirectX 12 `DXR 1.1` `BLAS`es (`REN-H06`).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuRtMeshAsset {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// Backend-agnostic hardware `TLAS` instance binding a [`GpuRtMeshAsset`] and material (`REN-H06`),
/// carrying both current (`transform_3x4`) and previous-frame (`prev_transform_3x4`) world matrices
/// for exact dynamic rigid-body GPU motion vectors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuRtMeshInstance {
    pub mesh_index: u32,
    pub material_index: u32,
    pub custom_id: u32,
    pub cast_shadows: bool,
    pub force_opaque: bool,
    pub transform_3x4: [[f32; 4]; 3],
    pub prev_transform_3x4: [[f32; 4]; 3],
}

impl GpuRtMeshInstance {
    /// Creates a stationary, shadow-casting, opaque `TLAS` instance (`prev_transform_3x4 == transform_3x4`).
    #[must_use]
    pub const fn stationary(
        mesh_index: u32,
        material_index: u32,
        custom_id: u32,
        transform_3x4: [[f32; 4]; 3],
    ) -> Self {
        Self {
            mesh_index,
            material_index,
            custom_id,
            cast_shadows: true,
            force_opaque: true,
            transform_3x4,
            prev_transform_3x4: transform_3x4,
        }
    }
}

/// 64-byte `#[repr(C, align(16))]` bind-pose vertex for GPU compute linear-blend skinning
/// (`shaders/gpu_skinning.slang`, `ANIM-003`, `REN-008`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuBindSkinVertex {
    pub position: [f32; 3],
    pub u: f32,
    pub normal: [f32; 3],
    pub v: f32,
    pub bone_indices: [u32; 4],
    pub bone_weights: [f32; 4],
}

const _: () = assert!(size_of::<GpuBindSkinVertex>() == 64);

/// 48-byte `#[repr(C, align(16))]` bind-pose foliage/grass vertex for GPU compute wind deformation
/// (`shaders/gpu_skinning.slang::csDeformFoliageWind`, `SHD-004`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuFoliageBindVertex {
    pub position: [f32; 3],
    pub u: f32,
    pub normal: [f32; 3],
    pub v: f32,
    pub bend_weight: f32,
    pub branch_phase: f32,
    pub leaf_flutter: f32,
    pub packed_color: u32,
}

const _: () = assert!(size_of::<GpuFoliageBindVertex>() == 48);

/// 64-byte `#[repr(C, align(16))]` per-mesh GPU foliage wind job descriptor matching
/// `GpuFoliageWindJob` in `shaders/gpu_skinning.slang` (`SHD-004`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuFoliageWindJob {
    pub first_bind_vert: u32,
    pub vertex_count: u32,
    pub first_packed_vert: u32,
    pub first_deform_vert: u32,
    pub job_count: u32,
    pub gust_count: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub wind_dir_time: [f32; 4],
    pub gust_stiffness: [f32; 4],
}

const _: () = assert!(size_of::<GpuFoliageWindJob>() == 64);

/// 32-byte `#[repr(C, align(16))]` localized anomaly / vortex gust center affecting GPU foliage wind
/// (`shaders/gpu_skinning.slang::GpuAnomalyGust`, `SHD-004`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuAnomalyGust {
    pub pos_radius: [f32; 4],
    pub strength_phase_pad: [f32; 4],
}

const _: () = assert!(size_of::<GpuAnomalyGust>() == 32);

/// 64-bit Visibility Buffer sample packing `12`-bit `instance_id`, `20`-bit `primitive_id`,
/// and `2 × 16`-bit quantized barycentric `(u, v)` coordinates (`REN-002`, `REN-005`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Visibility64Sample(pub u64);

impl Visibility64Sample {
    pub const SKY_SENTINEL: Self = Self(u64::MAX);

    #[inline]
    #[must_use]
    pub fn pack(instance_id: u32, primitive_id: u32, bary_u: f32, bary_v: f32) -> Self {
        let inst = u64::from(instance_id & 0x0FFF);
        let prim = u64::from(primitive_id & 0x000F_FFFF);
        let bu = u64::from((bary_u.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
        let bv = u64::from((bary_v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
        Self((inst << 52) | (prim << 32) | (bu << 16) | bv)
    }

    #[inline]
    #[must_use]
    pub fn unpack(self) -> Option<(u32, u32, f32, f32)> {
        if self == Self::SKY_SENTINEL {
            return None;
        }
        let inst = ((self.0 >> 52) & 0x0FFF) as u32;
        let prim = ((self.0 >> 32) & 0x000F_FFFF) as u32;
        let bu = (((self.0 >> 16) & 0xFFFF) as f32) / 65535.0;
        let bv = ((self.0 & 0xFFFF) as f32) / 65535.0;
        Some((inst, prim, bu, bv))
    }
}
