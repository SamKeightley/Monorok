//! Shared 16-byte-aligned `#[repr(C, align(16))]` POD structs for the Monorok v5.0 AAAA GPU
//! rendering pipeline (`shaders/aaaa_pbr_gi_post.slang`, `SHD-004`, `REN-H02`..`REN-H06`).

use std::mem::size_of;

use monorok_core::Vec3;

/// 288-byte `#[repr(C, align(16))]` frame uniform block matching `GpuAaaaFrameUniforms` in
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
    pub counts_and_flags: [u32; 4],
}

const _: () = assert!(size_of::<GpuAaaaFrameUniforms>() == 288);

impl GpuAaaaFrameUniforms {
    pub const FLAG_CAMERA_CUT_RESET: u32 = 1 << 0;
    pub const FLAG_BGRA_SWAPCHAIN_SWIZZLE: u32 = 1 << 1;
    pub const FLAG_ENABLE_RT_REFLECTIONS: u32 = 1 << 2;
    pub const FLAG_ENABLE_VOLUMETRIC_GOD_RAYS: u32 = 1 << 3;
    pub const FLAG_ENABLE_AUTO_EXPOSURE: u32 = 1 << 4;
    pub const FLAG_ENABLE_TAA_JITTER: u32 = 1 << 5;
}

/// Dynamic procedural GPU weather & atmospheric state packed into bits `6..=15` of
/// `GpuAaaaFrameUniforms::counts_and_flags[3]` (`shaders/aaaa_pbr_gi_post.slang`, `REN-M08`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeatherMode {
    #[default]
    Clear = 0,
    GoldenHour = 1,
    OvercastFog = 2,
    HeavyRain = 3,
    Thunderstorm = 4,
    SnowBlizzard = 5,
}

impl WeatherMode {
    pub const ALL: [Self; 6] = [
        Self::Clear,
        Self::GoldenHour,
        Self::OvercastFog,
        Self::HeavyRain,
        Self::Thunderstorm,
        Self::SnowBlizzard,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clear => "CLEAR SKY",
            Self::GoldenHour => "GOLDEN HOUR",
            Self::OvercastFog => "OVERCAST FOG",
            Self::HeavyRain => "HEAVY RAIN",
            Self::Thunderstorm => "THUNDERSTORM",
            Self::SnowBlizzard => "SNOW BLIZZARD",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Clear => Self::GoldenHour,
            Self::GoldenHour => Self::OvercastFog,
            Self::OvercastFog => Self::HeavyRain,
            Self::HeavyRain => Self::Thunderstorm,
            Self::Thunderstorm => Self::SnowBlizzard,
            Self::SnowBlizzard => Self::Clear,
        }
    }

    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Clear => Self::SnowBlizzard,
            Self::GoldenHour => Self::Clear,
            Self::OvercastFog => Self::GoldenHour,
            Self::HeavyRain => Self::OvercastFog,
            Self::Thunderstorm => Self::HeavyRain,
            Self::SnowBlizzard => Self::Thunderstorm,
        }
    }

    /// Packs `weatherMode` (`bits 6..=8`) and quantized `intensity` in `[0.0, 1.0]` (`bits 9..=15`).
    #[must_use]
    pub fn pack_flags(self, intensity: f32) -> u32 {
        let mode_bits = (self as u32) & 0x7;
        let int_7bit = ((intensity.clamp(0.0, 1.0) * 127.0).round() as u32) & 0x7F;
        (mode_bits << 6) | (int_7bit << 9)
    }
}

/// Signature Monorok artistic & photorealistic resolve modes applied atop full hardware ray-traced
/// GI, caustics, and specular reflections (`Pass 2` in `shaders/aaaa_pbr_gi_post.slang`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AaaaArtStyleMode {
    /// Crisp zero-smear photorealistic ray-traced resolve.
    #[default]
    Physical = 0,
    /// Anisotropic 4-sector Kuwahara painterly brushstroke resolve (*Kyprianidis et al. 2009*).
    PainterlyKuwahara = 1,
    /// Stylized cel-banded luminance + depth/normal ink outlines preserving real RT bounce & caustics.
    PhysicalCelInk = 2,
    /// 16-bit blue-noise ordered dither + dark-fantasy quantized palette (*Daggerfall* / *Signalis* aesthetic).
    RetroBlueNoiseDither = 3,
}

impl AaaaArtStyleMode {
    pub const ALL: [Self; 4] = [
        Self::Physical,
        Self::PainterlyKuwahara,
        Self::PhysicalCelInk,
        Self::RetroBlueNoiseDither,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Physical => "PHYSICAL AAAA",
            Self::PainterlyKuwahara => "PAINTERLY OIL",
            Self::PhysicalCelInk => "CEL + RT INK",
            Self::RetroBlueNoiseDither => "16BIT DITHER",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Physical => Self::PainterlyKuwahara,
            Self::PainterlyKuwahara => Self::PhysicalCelInk,
            Self::PhysicalCelInk => Self::RetroBlueNoiseDither,
            Self::RetroBlueNoiseDither => Self::Physical,
        }
    }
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

/// 80-byte `#[repr(C, align(16))]` multi-lobe Disney/glTF 2.0 material matching `GpuAaaaMaterial`
/// in `shaders/aaaa_pbr_gi_post.slang` (`SHD-004`, `REN-M03`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuAaaaMaterial {
    pub base_color: [f32; 4],
    pub emissive_metallic: [f32; 4],
    pub rough_uv_cutoff_coat: [f32; 4],
    pub coat_rough_sheen_subsurf: [f32; 4],
    pub tiles: [u32; 4],
}

const _: () = assert!(size_of::<GpuAaaaMaterial>() == 80);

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
