//! Complete AAAA GPU Renderer settings, multi-lobe Disney/glTF 2.0 BSDF math, volumetric
//! atmosphere & god-ray configuration, and 16-byte-aligned `#[repr(C, align(16))]` GPU structs
//! matching `shaders/aaaa_pbr_gi_post.slang` (`SHD-004`, `REN-M03`, `REN-M07`, `REN-M08`, `REN-H02`..`REN-H06`).

use monorok_core::{Mat4, Vec3};
pub use monorok_rhi::{
    pack_material_optical_flags, AaaaArtStyleMode, GpuAaaaFrameUniforms, GpuAaaaMaterial,
    GpuAaaaPunctualLight, GpuPhysicsSurfaceStamp, WeatherMode,
};

/// Display tonemapping curve selected in [`AaaaPostProcessConfig`] (`REN-004`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AaaaTonemapMode {
    /// Troy Sobotka `AgX` neutral filmic curve (preserves highlight hue without clipping).
    #[default]
    AgxNeutral = 0,
    /// `AgX` Punchy look transform (`1.22` contrast power + `1.25×` chroma saturation).
    AgxPunchy = 1,
    /// Stephen Hill ACES-Fitted RRT + ODT curve.
    AcesFitted = 2,
}

/// Physical Rayleigh/Mie atmosphere, procedural GPU weather, & ray-marched volumetric fog configuration (`REN-M08`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricAtmosphereConfig {
    pub sun_color: Vec3,
    pub sky_intensity: f32,
    /// Base sea-level exponential fog extinction density (`0.0` disables ray-marched fog).
    pub fog_density: f32,
    /// Vertical exponential falloff rate (`1 / meters`).
    pub fog_height_falloff: f32,
    /// Henyey-Greenstein forward-scattering anisotropy `g` in `[-0.9, 0.9]`.
    pub anisotropy_g: f32,
    /// Crepuscular ray-traced sun shadow shaft ("god-ray") intensity multiplier.
    pub god_ray_intensity: f32,
    pub enable_volumetric_god_rays: bool,
    pub weather_mode: WeatherMode,
    pub weather_intensity: f32,
}

impl Default for VolumetricAtmosphereConfig {
    fn default() -> Self {
        Self {
            sun_color: Vec3::new(1.0, 0.95, 0.88),
            sky_intensity: 1.0,
            fog_density: 0.0045,
            fog_height_falloff: 0.08,
            anisotropy_g: 0.62,
            god_ray_intensity: 0.85,
            enable_volumetric_god_rays: true,
            weather_mode: WeatherMode::Clear,
            weather_intensity: 0.0,
        }
    }
}

/// Cinematic post-processing, temporal AA, and auto-exposure settings (`REN-M06`, `REN-M07`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct AaaaPostProcessConfig {
    pub manual_exposure_ev100: f32,
    pub auto_exposure: bool,
    pub enable_taa_jitter: bool,
    pub enable_ray_traced_reflections: bool,
    pub bloom_intensity: f32,
    pub chromatic_aberration: f32,
    pub vignette_intensity: f32,
    pub film_grain: f32,
    pub focus_distance_m: f32,
    /// Circle-of-confusion Depth of Field aperture scale (`0.0` = infinite pinhole sharp focus).
    pub aperture_coc_scale: f32,
    /// Camera/object motion-vector blur strength (`0.0` disables motion blur).
    pub motion_blur_strength: f32,
    pub tonemap_mode: AaaaTonemapMode,
}

impl Default for AaaaPostProcessConfig {
    fn default() -> Self {
        Self {
            manual_exposure_ev100: 0.35,
            auto_exposure: true,
            enable_taa_jitter: true,
            enable_ray_traced_reflections: true,
            bloom_intensity: 0.22,
            chromatic_aberration: 0.0018,
            vignette_intensity: 0.28,
            film_grain: 0.008,
            focus_distance_m: 8.0,
            aperture_coc_scale: 0.0,
            motion_blur_strength: 0.35,
            tonemap_mode: AaaaTonemapMode::AgxPunchy,
        }
    }
}

/// Builds a right-handed Reverse-Z `view_proj` (`clip_from_world`) matrix matching camera basis
/// `(eye, forward, right, up, fov_y_radians, aspect)` for GPU temporal reprojection (`REN-005`, `REN-008`).
#[must_use]
pub fn build_camera_view_proj_matrix(
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    fov_y_radians: f32,
    aspect: f32,
    z_near: f32,
) -> Mat4 {
    let f = forward.normalize_or_zero();
    let r = right.normalize_or_zero();
    let u = up.normalize_or_zero();
    let view = Mat4 {
        cols: [
            [r.x, u.x, -f.x, 0.0],
            [r.y, u.y, -f.y, 0.0],
            [r.z, u.z, -f.z, 0.0],
            [-r.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
        ],
    };
    let proj = Mat4::perspective_infinite_reverse_z_rh(fov_y_radians, aspect.max(1e-3), z_near);
    proj * view
}
