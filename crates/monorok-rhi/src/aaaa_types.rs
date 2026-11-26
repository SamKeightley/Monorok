//! Shared 16-byte-aligned `#[repr(C, align(16))]` POD structs for the Monorok v5.0 AAAA GPU
//! rendering pipeline (`shaders/aaaa_pbr_gi_post.slang`, `SHD-004`, `REN-H02`..`REN-H06`).

use std::mem::size_of;

use monorok_core::Vec3;
pub use monorok_core::{
    ArtStyleMode, ArtStyleMode as AaaaArtStyleMode, DisplayTonemap, WeatherMode,
};

/// 320-byte `#[repr(C, align(16))]` frame uniform block matching `GpuAaaaFrameUniforms` in
/// `shaders/aaaa_pbr_gi_post.slang` (`SHD-004`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuAaaaFrameUniforms {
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
    pub counts_and_flags: [u32; 4],
}

const _: () = assert!(size_of::<GpuAaaaFrameUniforms>() == 320);

impl GpuAaaaFrameUniforms {
    pub const FLAG_CAMERA_CUT_RESET: u32 = 1 << 0;
    pub const FLAG_BGRA_SWAPCHAIN_SWIZZLE: u32 = 1 << 1;
    pub const FLAG_ENABLE_RT_REFLECTIONS: u32 = 1 << 2;
    pub const FLAG_ENABLE_VOLUMETRIC_GOD_RAYS: u32 = 1 << 3;
    pub const FLAG_ENABLE_AUTO_EXPOSURE: u32 = 1 << 4;
    pub const FLAG_ENABLE_TAA_JITTER: u32 = 1 << 5;
}

/// Packs per-material highlight (`bit 0`), Belcour-Barla thin-film iridescence intensity (`bits 8..=15`),
/// film thickness `200..800 nm` (`bits 16..=23`), and Cauchy spectral dispersion (`bits 24..=31`)
/// into `GpuAaaaMaterial::tiles[3]` without increasing the 80-byte material footprint.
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
/// matching `GpuAaaaMaterial` in `shaders/aaaa_pbr_gi_post.slang` (`SHD-004`, `REN-M03`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuAaaaMaterial {
    pub base_color: [f32; 4],
    pub emissive_metallic: [f32; 4],
    pub rough_uv_cutoff_coat: [f32; 4],
    pub coat_rough_sheen_subsurf: [f32; 4],
    pub tiles: [u32; 4],
    pub splat_detail_tiles: [u32; 4],
    pub splat_params: [f32; 4],
}

const _: () = assert!(size_of::<GpuAaaaMaterial>() == 112);

/// 64-byte `#[repr(C, align(16))]` GPU punctual/spot light matching `GpuAaaaPunctualLight` in
/// `shaders/aaaa_pbr_gi_post.slang` (`SHD-004`, `REN-M04`, `REN-H04`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuAaaaPunctualLight {
    pub pos_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub dir_inner_cos: [f32; 4],
    pub outer_radius_shadow_vol: [f32; 4],
}

const _: () = assert!(size_of::<GpuAaaaPunctualLight>() == 64);

impl GpuAaaaPunctualLight {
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
