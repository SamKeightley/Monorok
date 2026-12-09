#![forbid(unsafe_code)]
//! `monorok-core`: Deterministic primitives, typed generational handles, per-frame allocators,
//! the job pool, structured logging, and 64-bit FNV-1a state hashing.
//!
//! Vectors, quaternions, and matrices live in `monorok-math` and are re-exported here.
//! The domain simulators in this crate (aerocapture, cavitation, orbital propagation, and
//! the rest) are gameplay models, not the foundation types.
//!
//! # Coordinate Convention (`MATH-002`, `REN-005`)
//! Monorok uses a **right-handed, +Y up, -Z forward** world and view coordinate system in
//! metres (matching glTF 2.0), paired with **reverse-Z (`[1.0, 0.0]`) infinite far-plane**
//! clip-space projection for uniform floating-point depth precision across large worlds.

pub mod aerocapture_sheath;
pub mod bernoulli_cavitation;
pub mod causal_wave;
pub mod chemosensory_plume;
pub mod detonation_blast;
pub mod electrodynamic_tether;
pub mod entropy_continuum;
pub mod feistel_star_field;
pub mod galvanic_corrosion;
pub mod granular_jamming;
pub mod hull_blowdown;
pub mod isomorphic_field;
pub mod jobs;
pub mod kirchhoff_grid;
pub mod lightcone_relativity;
pub mod lorentz_eddy;
pub mod mirage_refraction;
pub mod nested_frames;
pub mod orbital_propagator;
pub mod phase_change;
pub mod photoelastic_optics;
pub mod photon_sail;
pub mod piezo_coupler;
pub mod profiler;
pub mod radiation_belt;
pub mod rain_spectrum;
pub mod rcs_allocator;
pub mod space_radiators;
pub mod spectrum_field;
pub mod substance;
pub mod surface_history;
pub mod tof_lidar;
pub mod triboelectric_field;
pub mod wave_probes;
pub mod whipple_spall;

pub use aerocapture_sheath::{AerocaptureStepReport, SuttonGravesAerocaptureSheath};
pub use bernoulli_cavitation::{
    BernoulliCavitationWake, CavitationEvaluation, CavitationFluidProps,
};
pub use causal_wave::{
    CausalWaveBus, CausalWaveKind, WaveArrivalEvent, WaveMedium, WaveReceiverSample,
};
pub use chemosensory_plume::{
    ChemosensoryParamsQ16, ChemosensoryPlumeField, GpuChemosensoryCellQ16, RespiratoryExposure,
    LIMITING_OXYGEN_Q16,
};
pub use detonation_blast::{BlastEvaluationReport, DetonationBlastWaveField, FriedlanderSample};
pub use electrodynamic_tether::{ElectrodynamicTetherGravityGrad, TetherTidalReport};
pub use entropy_continuum::{
    CoupledSubstanceState, EntropySharcGrid, GpuEntropySharcCell, QuenchInteractionResult,
    SubstanceThermoProfile, AMBIENT_KELVIN, DRAPER_GLOW_KELVIN, ENTROPY_SHARC_CELL_COUNT,
};
pub use feistel_star_field::{FeistelStarField, OracleStarSystemState, StellarClass};
pub use galvanic_corrosion::{
    ElectrodeMetal, GalvanicCorrosionCell, GalvanicStepReport, FARADAY_CONSTANT_C_MOL,
    WATER_ELECTROLYSIS_THRESHOLD_V,
};
pub use granular_jamming::{DilatantFootstepState, GranularJammingVault};
pub use hull_blowdown::{ChokedBlowdownHullBreach, HullBlowdownReport};
pub use isomorphic_field::{
    q16_mul_exact32, GpuIsomorphicQ16Cell, IsomorphicComputeField, IsomorphicFieldParamsQ16,
    Q16_ONE,
};
pub use kirchhoff_grid::{
    CapacitorBank, DcSourceBranch, ExposedTerminalPair, KirchhoffGridSolver, KirchhoffStepReport,
    ResistiveBranch, ThermalMagneticBreaker,
};
pub use lightcone_relativity::{CausalLightconeRelativity, RetardedObservation, WorldlineEvent};
pub use lorentz_eddy::{LorentzEddyBrakeField, LorentzInteractionReport, MagneticConductorProps};
pub use mirage_refraction::{MirageRefractiveGradient, RefractedRayResult};
pub use nested_frames::{InteriorPseudoforceReport, NestedInertialFrameBridge};
pub use orbital_propagator::{
    HohmannTransferPlan, OrbitalBody64, SymplecticOrbitalPropagator, GRAVITATIONAL_CONSTANT_SI,
};
pub use phase_change::{
    PhaseCell, PhaseChangeContinuum, PhaseSignifiers, PhaseState, SubstancePhaseProfile,
    UNIVERSAL_GAS_CONSTANT_J_MOL_K,
};
pub use photoelastic_optics::{
    PhotoelasticEvaluation, PhotoelasticStressOptics, StressOpticProfile,
};
pub use photon_sail::{PhotonSailEvaluation, PhotonSailRadiationPressure};
pub use piezo_coupler::{
    PiezoCrystalProfile, PiezoHarvestPulse, PiezoMechanoElectricCoupler, UltrasonicResonanceState,
};
pub use radiation_belt::{
    MagnetosphericRadiationBelt, RadiationExposureReport, RadiationShieldLayer, TmrVoteOutcome,
};
pub use rain_spectrum::{
    MarshallPalmerRainSpectrum, RainSpectrumEvaluation, RainSurfaceAcousticProfile,
};
pub use rcs_allocator::{RcsAllocationSolution, RcsControlAllocationMatrix, RcsThrusterNozzle};
pub use space_radiators::{
    RadiatorThermalReport, StefanBoltzmannRadiatorLoop, COSMIC_BACKGROUND_KELVIN,
    SOLAR_CONSTANT_1AU_W_M2, STEFAN_BOLTZMANN_W_M2_K4,
};
pub use spectrum_field::{
    DiegeticSpectrumField, EmLinkEvaluation, EmSpectrumBand, SpectrumPartitionSlab,
};
pub use surface_history::ChronoSurfaceHistory;
pub use tof_lidar::{
    evaluate_tof_gated_radiance, ConfocalNlosScanner, NlosReconstructedPeak, NlosReflectorTarget,
    NlosRelayPatchHistogram, TofPulseGateConfig, VACUUM_LIGHT_SPEED_MPS,
};
pub use triboelectric_field::{
    paschen_breakdown_volts, CoronaSignifier, ElectrostaticNode, PaschenArcEvent, TriboAffinity,
    TriboelectricChargeField,
};
pub use whipple_spall::{HypervelocityImpactOutcome, WhippleHypervelocitySpall};

pub use jobs::{
    global_job_pool, ComponentAccess, JobPool, PersistentJobPool, TaskGraph, TaskGraphError, TaskId,
};
pub use monorok_math::{
    det_cos, det_sin, fixed_math, point_in_triangle_2d, segment_intersection_2d, simd4, simd8,
    spatial2d, world_pos, world_to_screen_px, Camera2D, CameraRig3D, CameraRigMode3D, Circle,
    Color, Ease, F32x4, F32x8, Fix32, FixVec2, Mat4, Quat, Quatx4, Rect, Vec2, Vec3, Vec3x4,
    Vec3x8, Vec4, ViewportRay, WorldPos64,
};
pub use profiler::{
    FrameTelemetrySummary, GpuFrameTimings, MemoryBudgetTracker, ProfileSpan, Profiler,
    SubsystemMemoryStats,
};
pub use substance::{PhysicalSubstance, SubstanceMechanicalProps, SubstanceOpticalProps};
pub use wave_probes::{
    evaluate_wave_probe_cpu, GpuWaveProbeQuery, GpuWaveProbeResult, WAVE_PROBE_MODE_ACOUSTIC_IR,
    WAVE_PROBE_MODE_ALL, WAVE_PROBE_MODE_PHOTOMETRIC, WAVE_PROBE_MODE_RADAR_CONE,
};

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

// ============================================================================
// Canonical Render & Atmospheric Mode Enums (`REN-004`, `REN-M08`, `REN-M09`)
// ============================================================================

/// Signature Monorok art-direction resolve mode applied atop hardware ray-traced lighting (`REN-M09`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArtStyleMode {
    /// Crisp zero-smear photorealistic ray-traced resolve.
    #[default]
    Physical = 0,
    /// Anisotropic 4-sector Kuwahara painterly brushstroke resolve (*Kyprianidis et al. 2009*).
    PainterlyKuwahara = 1,
    /// Stylized cel-banded luminance + depth/normal ink outlines preserving real RT bounce & caustics.
    PhysicalCelInk = 2,
    /// 16-bit blue-noise ordered dither + dark-fantasy quantized palette.
    RetroBlueNoiseDither = 3,
}

impl ArtStyleMode {
    pub const ALL: [Self; 4] = [
        Self::Physical,
        Self::PainterlyKuwahara,
        Self::PhysicalCelInk,
        Self::RetroBlueNoiseDither,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Physical => "PHYSICAL RT",
            Self::PainterlyKuwahara => "PAINTERLY OIL",
            Self::PhysicalCelInk => "PHYSICAL CEL+INK",
            Self::RetroBlueNoiseDither => "16-BIT DITHER",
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

    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Physical => Self::RetroBlueNoiseDither,
            Self::PainterlyKuwahara => Self::Physical,
            Self::PhysicalCelInk => Self::PainterlyKuwahara,
            Self::RetroBlueNoiseDither => Self::PhysicalCelInk,
        }
    }
}

/// Display tonemapping curve selected in post-processing and [`SceneEnvironment`](ArtStyleMode) (`REN-004`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DisplayTonemap {
    /// Troy Sobotka `AgX` neutral filmic curve (preserves highlight hue without clipping).
    AgxNeutral = 0,
    /// `AgX` Punchy look transform (`1.22` contrast power + `1.25×` chroma saturation).
    #[default]
    AgxPunchy = 1,
    /// Stephen Hill ACES-Fitted RRT + ODT curve.
    AcesFitted = 2,
}

impl DisplayTonemap {
    pub const ALL: [Self; 3] = [Self::AgxNeutral, Self::AgxPunchy, Self::AcesFitted];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AgxNeutral => "AGX NEUTRAL",
            Self::AgxPunchy => "AGX PUNCHY",
            Self::AcesFitted => "ACES FITTED",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::AgxNeutral => Self::AgxPunchy,
            Self::AgxPunchy => Self::AcesFitted,
            Self::AcesFitted => Self::AgxNeutral,
        }
    }
}

/// Dynamic procedural GPU weather & atmospheric preset packed into bits `6..=15` of
/// `GpuFrameUniforms::counts_and_flags[3]` (`REN-M08`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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

// ============================================================================
// Native Bindless Compressed Texture & GPU Particle Contracts (`AST-003`)
// ============================================================================

/// Hardware-sampled 2D texture pixel or block-compressed format (`BC1`–`BC7`, `RGBA8`, `BGRA8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompressedTextureFormat {
    Rgba8Unorm,
    Rgba8Srgb,
    Bgra8Unorm,
    Bgra8Srgb,
    Bc1RgbaUnorm,
    Bc1RgbaSrgb,
    Bc2Unorm,
    Bc2Srgb,
    Bc3Unorm,
    Bc3Srgb,
    Bc4Unorm,
    Bc5Unorm,
    Bc6hUfloat,
    Bc7Unorm,
    Bc7Srgb,
}

impl CompressedTextureFormat {
    #[must_use]
    pub const fn is_block_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1RgbaUnorm
                | Self::Bc1RgbaSrgb
                | Self::Bc2Unorm
                | Self::Bc2Srgb
                | Self::Bc3Unorm
                | Self::Bc3Srgb
                | Self::Bc4Unorm
                | Self::Bc5Unorm
                | Self::Bc6hUfloat
                | Self::Bc7Unorm
                | Self::Bc7Srgb
        )
    }

    #[must_use]
    pub const fn block_bytes(self) -> u32 {
        match self {
            Self::Rgba8Unorm | Self::Rgba8Srgb | Self::Bgra8Unorm | Self::Bgra8Srgb => 4,
            Self::Bc1RgbaUnorm | Self::Bc1RgbaSrgb | Self::Bc4Unorm => 8,
            Self::Bc2Unorm
            | Self::Bc2Srgb
            | Self::Bc3Unorm
            | Self::Bc3Srgb
            | Self::Bc5Unorm
            | Self::Bc6hUfloat
            | Self::Bc7Unorm
            | Self::Bc7Srgb => 16,
        }
    }

    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(
            self,
            Self::Rgba8Srgb
                | Self::Bgra8Srgb
                | Self::Bc1RgbaSrgb
                | Self::Bc2Srgb
                | Self::Bc3Srgb
                | Self::Bc7Srgb
        )
    }

    #[must_use]
    pub const fn expected_mip_bytes(self, width: u32, height: u32) -> usize {
        let w = if width == 0 { 1 } else { width };
        let h = if height == 0 { 1 } else { height };
        if self.is_block_compressed() {
            (w.div_ceil(4) as usize) * (h.div_ceil(4) as usize) * (self.block_bytes() as usize)
        } else {
            (w as usize) * (h as usize) * 4
        }
    }
}

/// Single mip level slice of a [`CompressedTextureAsset`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTextureMip {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// Variable-resolution (`up to 4096×4096`), multi-mip (`1..=13`) hardware block-compressed or
/// uncompressed 2D texture asset uploaded directly into `gBindlessTextures`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTextureAsset {
    pub format: CompressedTextureFormat,
    pub width: u32,
    pub height: u32,
    pub mips: Vec<CompressedTextureMip>,
}

impl CompressedTextureAsset {
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.mips.iter().map(|m| m.bytes.len()).sum()
    }
}

/// Immutable packed effect-definition, action, and Perlin noise lookup tables for GPU particle compute.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticleStaticTables {
    pub epoch: u64,
    pub actions_offset: u32,
    pub noise_perm_offset: u32,
    pub noise_grad_offset: u32,
    pub words: Vec<u32>,
}

/// Packed spatial grid collision regions, cells, and triangles for GPU particle ray-picks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticleCollisionTables {
    pub epoch: u64,
    pub cells_offset: u32,
    pub cell_tris_offset: u32,
    pub tris_offset: u32,
    pub words: Vec<u32>,
}

/// Maps simulated GPU particle `slot_first..slot_first + slot_count` into a deformable quad pool mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticleQuadSpan {
    pub mesh_id_or_slot: u32,
    pub quad_offset: u32,
    pub slot_first: u32,
    pub slot_count: u32,
    pub total_quads: u32,
}

/// Collapses unused tail quads `active_quads..total_quads` in a deformable quad pool mesh on GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticlePoolClear {
    pub mesh_id_or_slot: u32,
    pub active_quads: u32,
    pub total_quads: u32,
}

/// Complete single-frame GPU compute particle simulation + deformable `BLAS` quad-expansion command packet.
#[derive(Clone, Debug, Default)]
pub struct GpuXrayParticleDispatch {
    pub epoch: u64,
    pub reset_state: bool,
    pub emitter_capacity: u32,
    pub action_state_dwords: u32,
    pub particle_capacity: u32,
    pub player_capacity: u32,
    pub item_capacity: u32,
    pub pool_capacity: u32,
    pub static_tables: Option<GpuXrayParticleStaticTables>,
    pub collision_tables: Option<GpuXrayParticleCollisionTables>,
    pub write_count: u32,
    pub commands_offset: u32,
    pub command_count: u32,
    pub effects_offset: u32,
    pub effect_count: u32,
    pub children_offset: u32,
    pub child_count: u32,
    pub players_offset: u32,
    pub player_list_count: u32,
    pub force_render: u32,
    pub frame_input_words: Vec<u32>,
    pub cam_right_xray: [f32; 3],
    pub cam_up_xray: [f32; 3],
    pub cam_fwd_xray: [f32; 3],
    pub quad_spans: Vec<GpuXrayParticleQuadSpan>,
    pub pool_clears: Vec<GpuXrayParticlePoolClear>,
}

/// Persistent `DEVICE_LOCAL` GPU compute VFX particle pool capacity (`65,536` particles, `SHD-004`).
pub const GPU_VFX_POOL_CAPACITY: u32 = 65_536;

/// Maximum concurrent GPU compute VFX emitters dispatched per frame (`SHD-004`).
pub const MAX_GPU_VFX_EMITTERS: usize = 64;

/// 128-byte `#[repr(C, align(16))]` GPU compute VFX emitter command uploaded per frame (`0` per-particle CPU work).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuVfxEmitterCmd {
    /// `xyz = world_origin`, `w = spread_cone_rad`.
    pub origin_spread: [f32; 4],
    /// `xyz = emit_direction`, `w = initial_speed_min`.
    pub dir_speed_min: [f32; 4],
    /// `xyz = gravity`, `w = initial_speed_max`.
    pub gravity_speed_max: [f32; 4],
    /// `x = drag`, `y = curl_strength`, `z = curl_frequency`, `w = restitution`.
    pub physics_params: [f32; 4],
    /// `x = lifetime_sec`, `y = start_size`, `z = end_size`, `w = floor_y` (`< -1e8` disables plane floor).
    pub life_size_floor: [f32; 4],
    /// `xyz = linear_rgb_plus_emissive`, `w = opacity`.
    pub tint_rgba: [f32; 4],
    /// `[pool_first, pool_capacity, spawn_cursor, spawn_count]`.
    pub pool_range: [u32; 4],
    /// `[velocity_stretch_bits, seed, blend_mode, flags]`.
    pub stretch_seed_blend: [u32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuVfxEmitterCmd>() == 128);

/// Maximum GPU projected `DBuffer` decals active per frame (`REN-M09`).
pub const MAX_GPU_DECALS: usize = 512;

/// 96-byte `#[repr(C, align(16))]` oriented bounding-box (`OBB`) GPU projected `DBuffer` decal command.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuDecalCmd {
    /// Row 0 of world-to-unit-OBB (`[-0.5, 0.5]^3`) affine transform.
    pub inv_obb_row0: [f32; 4],
    /// Row 1 of world-to-unit-OBB (`[-0.5, 0.5]^3`) affine transform.
    pub inv_obb_row1: [f32; 4],
    /// Row 2 of world-to-unit-OBB (`[-0.5, 0.5]^3`) affine transform (`-Z` / `-Y` projection axis).
    pub inv_obb_row2: [f32; 4],
    /// `xyz = linear_albedo_tint`, `w = opacity` (`[0.0, 1.0]`).
    pub albedo_opacity: [f32; 4],
    /// `xyz = hdr_emissive`, `w = roughness_override` (`< 0.0` preserves underlying surface roughness).
    pub emissive_roughness: [f32; 4],
    /// `[albedo_atlas_tile (u32::MAX = procedural radial), normal_atlas_tile, blend_mode, normal_fade_cos_bits]`.
    pub atlas_and_fade: [u32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuDecalCmd>() == 96);

impl Default for GpuDecalCmd {
    fn default() -> Self {
        Self::from_box(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::splat(0.5),
            [0.1, 0.1, 0.1, 0.85],
            -1.0,
            u32::MAX,
            0,
        )
    }
}

impl GpuDecalCmd {
    /// Builds an OBB projected decal mapping world points around `center` into `[-0.5, 0.5]^3`.
    #[must_use]
    pub fn from_box(
        center: Vec3,
        rotation: Quat,
        half_extents: Vec3,
        albedo_opacity: [f32; 4],
        roughness_override: f32,
        albedo_tile: u32,
        blend_mode: u32,
    ) -> Self {
        let inv_rot = rotation.conjugate();
        let rx = inv_rot * Vec3::X;
        let ry = inv_rot * Vec3::Y;
        let rz = inv_rot * Vec3::Z;
        let sx = 0.5 / half_extents.x.abs().max(1e-3);
        let sy = 0.5 / half_extents.y.abs().max(1e-3);
        let sz = 0.5 / half_extents.z.abs().max(1e-3);
        let r0 = rx * sx;
        let r1 = ry * sy;
        let r2 = rz * sz;
        Self {
            inv_obb_row0: [r0.x, r0.y, r0.z, -r0.dot(center)],
            inv_obb_row1: [r1.x, r1.y, r1.z, -r1.dot(center)],
            inv_obb_row2: [r2.x, r2.y, r2.z, -r2.dot(center)],
            albedo_opacity,
            emissive_roughness: [0.0, 0.0, 0.0, roughness_override],
            atlas_and_fade: [albedo_tile, u32::MAX, blend_mode, (0.15_f32).to_bits()],
        }
    }
}

/// Maximum local volumetric fog / anomaly volumes injected into the 3D froxel grid per frame.
pub const MAX_GPU_FOG_VOLUMES: usize = 64;

/// 64-byte `#[repr(C, align(16))]` local volumetric fog or glowing anomaly volume (`REN-H07`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuFogVolume {
    /// `xyz = world_center`, `w = sphere_radius_or_edge_softness_m`.
    pub center_radius: [f32; 4],
    /// `xyz = box_half_extents`, `w = shape` (`0.0 = sphere`, `1.0 = axis-aligned box`).
    pub half_extents_shape: [f32; 4],
    /// `xyz = single_scattering_albedo`, `w = extinction_sigma_t`.
    pub albedo_density: [f32; 4],
    /// `xyz = volumetric_emissive_radiance`, `w = anisotropy_g` (`[-0.9, 0.9]`).
    pub emissive_anisotropy: [f32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuFogVolume>() == 64);

impl GpuFogVolume {
    /// Creates a soft spherical volumetric fog or glowing anomaly cloud.
    #[must_use]
    pub const fn sphere(
        center: Vec3,
        radius_m: f32,
        scattering_albedo: [f32; 3],
        density_sigma_t: f32,
        emissive_rgb: [f32; 3],
        anisotropy_g: f32,
    ) -> Self {
        Self {
            center_radius: [center.x, center.y, center.z, radius_m],
            half_extents_shape: [radius_m, radius_m, radius_m, 0.0],
            albedo_density: [
                scattering_albedo[0],
                scattering_albedo[1],
                scattering_albedo[2],
                density_sigma_t,
            ],
            emissive_anisotropy: [
                emissive_rgb[0],
                emissive_rgb[1],
                emissive_rgb[2],
                anisotropy_g,
            ],
        }
    }
}

/// Number of directional sun clipmap cascades in the Virtual Shadow Map (`VSM`) hierarchy.
pub const VSM_CLIPMAP_CASCADES: usize = 4;
/// Virtual page grid resolution per `VSM` cascade (`32 × 32 = 1,024` virtual pages/cascade).
pub const VSM_PAGE_GRID_DIM: u32 = 32;
/// Physical `R32_UINT` shadow texel resolution per allocated `VSM` page (`64 × 64` texels).
pub const VSM_PHYSICAL_PAGE_PX: u32 = 64;
/// Physical `VSM` page pool capacity (`256` pages × `64 × 64 × 4` B = `4.0 MiB` `DEVICE_LOCAL` VRAM).
pub const VSM_MAX_PHYSICAL_PAGES: u32 = 256;

/// 96-byte `#[repr(C, align(16))]` per-cascade directional Virtual Shadow Map (`VSM`) clipmap descriptor.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuVsmCascadeDesc {
    pub light_view_proj: [[f32; 4]; 4],
    /// `xyz = snapped_world_center`, `w = half_extent_m`.
    pub cascade_origin_scale: [f32; 4],
    /// `[virtual_page_base, cascade_index, depth_bias_bits, active_flag]`.
    pub page_offset_bias: [u32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuVsmCascadeDesc>() == 96);

// ============================================================================
// Fixed-Timestep Clock (`PLAT-005`, `PHY-003`)
// ============================================================================

/// Fixed-timestep simulation clock with sub-tick interpolation overstep `alpha`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedClock {
    pub tick: u64,
    pub dt_nanos: u64,
    accumulator_nanos: u64,
}

impl FixedClock {
    /// Standard 60 Hz fixed simulation step (`16,666,667` ns).
    pub const HZ_60_NANOS: u64 = 16_666_667;
    /// High-frequency 120 Hz fixed simulation step (`8,333,333` ns).
    pub const HZ_120_NANOS: u64 = 8_333_333;

    #[must_use]
    pub const fn new(dt_nanos: u64) -> Self {
        Self {
            tick: 0,
            dt_nanos: if dt_nanos == 0 { 1 } else { dt_nanos },
            accumulator_nanos: 0,
        }
    }

    /// Fixed delta time in seconds (`f32`).
    #[must_use]
    pub fn dt_seconds(&self) -> f32 {
        (self.dt_nanos as f64 / 1_000_000_000.0) as f32
    }

    /// Sub-frame interpolation factor in `[0.0, 1.0)` for decoupled variable-rate rendering (`PHY-003`).
    #[must_use]
    pub fn alpha(&self) -> f32 {
        ((self.accumulator_nanos as f64) / (self.dt_nanos as f64)).clamp(0.0, 0.999_999) as f32
    }

    /// Remaining unconsumed wall-clock nanoseconds in the accumulator.
    #[must_use]
    pub const fn remaining_nanos(&self) -> u64 {
        self.accumulator_nanos
    }

    /// Feeds elapsed wall-clock nanoseconds and returns how many deterministic fixed ticks to run.
    ///
    /// If `frame_nanos` exceeds `max_steps * dt_nanos` (spiral-of-death protection), excess
    /// remainder is clamped so simulation recovers cleanly without unbounded catch-up stalls.
    pub fn accumulate(&mut self, frame_nanos: u64, max_steps: u32) -> u32 {
        self.accumulator_nanos = self.accumulator_nanos.saturating_add(frame_nanos);
        let mut steps = 0;
        while self.accumulator_nanos >= self.dt_nanos && steps < max_steps {
            self.accumulator_nanos -= self.dt_nanos;
            self.tick += 1;
            steps += 1;
        }
        if steps == max_steps && self.accumulator_nanos >= self.dt_nanos {
            self.accumulator_nanos %= self.dt_nanos;
        }
        steps
    }

    pub const fn advance_single_tick(&mut self) {
        self.tick += 1;
    }
}

impl Default for FixedClock {
    fn default() -> Self {
        Self::new(Self::HZ_60_NANOS)
    }
}

// ============================================================================
// Generational Handles & Stable IDs (`HND-001`..`HND-004`)
// ============================================================================

/// Untyped 64-bit generational identifier (`index` + non-zero `generation`, `HND-001`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GenerationId {
    pub index: u32,
    pub generation: u32,
}

impl GenerationId {
    /// Packs `index` (low 32 bits) and `generation` (high 32 bits) into a single `u64` (`HND-001`).
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpacks a `u64` into a `GenerationId`, returning `None` if `generation == 0`.
    #[must_use]
    pub const fn from_u64(packed: u64) -> Option<Self> {
        let generation = (packed >> 32) as u32;
        if generation == 0 {
            return None;
        }
        let index = packed as u32;
        Some(Self { index, generation })
    }
}

impl fmt::Debug for GenerationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Id({}:g{})", self.index, self.generation)
    }
}

/// Strongly typed, zero-runtime-cost generational handle (`HND-003`).
///
/// Uses covariant `PhantomData<fn() -> T>` so `Handle<T>` implements `Copy`, `Eq`, `Ord`,
/// `Hash`, `Send`, and `Sync` unconditionally regardless of `T`'s bounds.
pub struct Handle<T> {
    id: GenerationId,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    #[must_use]
    pub const fn from_raw(id: GenerationId) -> Self {
        Self {
            id,
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub const fn id(self) -> GenerationId {
        self.id
    }

    #[must_use]
    pub const fn index(self) -> u32 {
        self.id.index
    }

    #[must_use]
    pub const fn generation(self) -> u32 {
        self.id.generation
    }

    /// Converts into a type-tagged `RawHandle` safe for crossing the script boundary (`HND-003`).
    #[must_use]
    pub const fn into_tagged_raw(self, type_tag: u32) -> RawHandle {
        RawHandle {
            packed: self.id.to_u64(),
            type_tag,
        }
    }
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Handle<T> {}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T> Eq for Handle<T> {}

impl<T> PartialOrd for Handle<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Handle<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.id.cmp(&other.id)
    }
}

impl<T> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({}:g{})", self.id.index, self.id.generation)
    }
}

/// Error returned when validating a boundary `RawHandle` (`GEN-010`, `HND-002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleError {
    NullGeneration,
    TypeTagMismatch { expected: u32, actual: u32 },
}

impl fmt::Display for HandleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullGeneration => write!(
                f,
                "invalid handle with generation 0 (uninitialized or cleared script handle)"
            ),
            Self::TypeTagMismatch { expected, actual } => write!(
                f,
                "handle type tag mismatch: expected 0x{expected:08X}, got 0x{actual:08X}"
            ),
        }
    }
}

impl Error for HandleError {}

/// Type-tagged 64-bit handle representation for scripting and FFI boundaries (`HND-003`, `SCR-003`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RawHandle {
    pub packed: u64,
    pub type_tag: u32,
}

impl RawHandle {
    /// Validates both the type tag and non-zero generation before rehydrating `Handle<T>`.
    ///
    /// # Errors
    /// Returns [`HandleError::TypeTagMismatch`] if `type_tag != expected_tag` or
    /// [`HandleError::NullGeneration`] if the packed generation is zero.
    pub const fn validate_into<T>(self, expected_tag: u32) -> Result<Handle<T>, HandleError> {
        if self.type_tag != expected_tag {
            return Err(HandleError::TypeTagMismatch {
                expected: expected_tag,
                actual: self.type_tag,
            });
        }
        match GenerationId::from_u64(self.packed) {
            Some(id) => Ok(Handle::from_raw(id)),
            None => Err(HandleError::NullGeneration),
        }
    }
}

/// Run-independent 128-bit persistent identifier for scenes, prefabs, save games, and assets (`HND-004`, `AST-004`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct StableId(pub u128);

impl StableId {
    #[must_use]
    pub const fn from_u128(raw: u128) -> Self {
        Self(raw)
    }

    /// Deterministically derives a 128-bit `StableId` from a canonical path or logical name.
    #[must_use]
    pub fn from_path(canonical_path: &str) -> Self {
        let mut hi = Fnv64Hasher::new();
        hi.write_str("monorok.stable_id.hi:");
        hi.write_str(canonical_path);

        let mut lo = Fnv64Hasher::new();
        lo.write_str("monorok.stable_id.lo:");
        lo.write_str(canonical_path);

        let packed = (u128::from(hi.finish()) << 64) | u128::from(lo.finish());
        Self(if packed == 0 { 1 } else { packed })
    }
}

impl fmt::Debug for StableId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StableId(0x{:032X})", self.0)
    }
}

impl fmt::Display for StableId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

// ============================================================================
// Generational Arenas (`Arena<T>`, `TypedArena<T>`)
// ============================================================================

#[derive(Clone, Debug)]
struct ArenaSlot<T> {
    generation: u32,
    value: Option<T>,
}

/// Deterministic generational arena using a min-heap (`O(log N)`) to recycle lowest free indices first.
#[derive(Clone, Debug)]
pub struct Arena<T> {
    slots: Vec<ArenaSlot<T>>,
    free_indices: BinaryHeap<Reverse<u32>>,
    len: usize,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Arena<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_indices: BinaryHeap::new(),
            len: 0,
        }
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_indices: BinaryHeap::new(),
            len: 0,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn insert(&mut self, value: T) -> GenerationId {
        self.len += 1;
        if let Some(Reverse(index)) = self.free_indices.pop() {
            let slot = &mut self.slots[index as usize];
            slot.value = Some(value);
            GenerationId {
                index,
                generation: slot.generation,
            }
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(ArenaSlot {
                generation: 1,
                value: Some(value),
            });
            GenerationId {
                index,
                generation: 1,
            }
        }
    }

    pub fn remove(&mut self, id: GenerationId) -> Option<T> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation || slot.value.is_none() {
            return None;
        }
        let removed = slot.value.take();
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.len -= 1;
        self.free_indices.push(Reverse(id.index));
        removed
    }

    #[must_use]
    pub fn contains(&self, id: GenerationId) -> bool {
        self.get(id).is_some()
    }

    #[must_use]
    pub fn get(&self, id: GenerationId) -> Option<&T> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    #[must_use]
    pub fn get_mut(&mut self, id: GenerationId) -> Option<&mut T> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_mut()
        } else {
            None
        }
    }

    /// Iterates live items in deterministic ascending slot index order.
    pub fn iter(&self) -> impl Iterator<Item = (GenerationId, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            slot.value.as_ref().map(|val| {
                (
                    GenerationId {
                        index: idx as u32,
                        generation: slot.generation,
                    },
                    val,
                )
            })
        })
    }

    /// Mutably iterates live items in deterministic ascending slot index order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (GenerationId, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(idx, slot)| {
            let generation = slot.generation;
            slot.value.as_mut().map(|val| {
                (
                    GenerationId {
                        index: idx as u32,
                        generation,
                    },
                    val,
                )
            })
        })
    }
}

/// Strongly typed generational arena returning [`Handle<R>`] (`HND-003`).
#[derive(Debug)]
pub struct TypedArena<T, R = T> {
    inner: Arena<T>,
    _marker: PhantomData<fn() -> R>,
}

impl<T: Clone, R> Clone for TypedArena<T, R> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _marker: PhantomData,
        }
    }
}

impl<T, R> Default for TypedArena<T, R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, R> TypedArena<T, R> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: Arena::new(),
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.inner.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn insert(&mut self, value: T) -> Handle<R> {
        Handle::from_raw(self.inner.insert(value))
    }

    pub fn remove(&mut self, handle: Handle<R>) -> Option<T> {
        self.inner.remove(handle.id())
    }

    #[must_use]
    pub fn get(&self, handle: Handle<R>) -> Option<&T> {
        self.inner.get(handle.id())
    }

    #[must_use]
    pub fn get_mut(&mut self, handle: Handle<R>) -> Option<&mut T> {
        self.inner.get_mut(handle.id())
    }

    pub fn iter(&self) -> impl Iterator<Item = (Handle<R>, &T)> {
        self.inner
            .iter()
            .map(|(id, value)| (Handle::from_raw(id), value))
    }
}

// ============================================================================
// Frame Arenas, Object Pools & Subsystem Memory Telemetry (`MEM-001`..`MEM-004`)
// ============================================================================

/// Subsystem allocation category reported in memory diagnostics (`MEM-003`, `MEM-004`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubsystemTag {
    Core,
    Ecs,
    Scene,
    Physics,
    Audio,
    Render,
    Assets,
    Script,
}

/// Safe linear per-frame byte arena reset in `O(1)` each frame with zero heap churn (`MEM-001`, `GEN-008`).
#[derive(Clone, Debug)]
pub struct FrameArena {
    tag: SubsystemTag,
    buffer: Vec<u8>,
    cursor: usize,
    high_water_bytes: usize,
    resets: u64,
}

impl FrameArena {
    #[must_use]
    pub fn with_capacity(tag: SubsystemTag, capacity_bytes: usize) -> Self {
        Self {
            tag,
            buffer: vec![0u8; capacity_bytes],
            cursor: 0,
            high_water_bytes: 0,
            resets: 0,
        }
    }

    #[must_use]
    pub const fn tag(&self) -> SubsystemTag {
        self.tag
    }

    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.buffer.len()
    }

    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.cursor
    }

    #[must_use]
    pub const fn high_water_bytes(&self) -> usize {
        self.high_water_bytes
    }

    #[must_use]
    pub const fn reset_count(&self) -> u64 {
        self.resets
    }

    /// Sub-allocates an aligned zeroed byte slice from the pre-allocated arena without touching the OS heap.
    pub fn alloc_aligned(&mut self, size: usize, align: usize) -> Option<&mut [u8]> {
        let effective_align = align.max(1).next_power_of_two();
        let mask = effective_align - 1;
        let aligned_start = self.cursor.checked_add(mask)? & !mask;
        let end = aligned_start.checked_add(size)?;
        if end > self.buffer.len() {
            return None;
        }
        self.cursor = end;
        if end > self.high_water_bytes {
            self.high_water_bytes = end;
        }
        let slice = &mut self.buffer[aligned_start..end];
        slice.fill(0);
        Some(slice)
    }

    /// Resets the bump cursor to zero in `O(1)` while retaining capacity for the next frame.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.resets += 1;
    }
}

/// Multi-frame ring of [`FrameArena`]s for data shared across `N` GPU frames in flight (`MEM-001`).
#[derive(Clone, Debug)]
pub struct MultiFrameArena {
    arenas: Vec<FrameArena>,
    current_slot: usize,
}

impl MultiFrameArena {
    #[must_use]
    pub fn new(tag: SubsystemTag, frames_in_flight: usize, bytes_per_frame: usize) -> Self {
        let count = frames_in_flight.max(2);
        let arenas = (0..count)
            .map(|_| FrameArena::with_capacity(tag, bytes_per_frame))
            .collect();
        Self {
            arenas,
            current_slot: 0,
        }
    }

    /// Advances to the next frame-in-flight slot and resets its linear cursor.
    pub fn begin_frame(&mut self) -> &mut FrameArena {
        self.current_slot = (self.current_slot + 1) % self.arenas.len();
        let arena = &mut self.arenas[self.current_slot];
        arena.reset();
        arena
    }

    #[must_use]
    pub fn current(&self) -> &FrameArena {
        &self.arenas[self.current_slot]
    }
}

/// Fixed-capacity pool allocator preventing steady-state heap allocations for fixed-size objects (`MEM-002`).
#[derive(Clone, Debug)]
pub struct FixedPool<T> {
    tag: SubsystemTag,
    slots: Vec<ArenaSlot<T>>,
    free_indices: BinaryHeap<Reverse<u32>>,
    len: usize,
}

impl<T> FixedPool<T> {
    #[must_use]
    pub fn with_capacity(tag: SubsystemTag, capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        let mut free_indices = BinaryHeap::with_capacity(capacity);
        for idx in 0..capacity {
            slots.push(ArenaSlot {
                generation: 1,
                value: None,
            });
            free_indices.push(Reverse(idx as u32));
        }
        Self {
            tag,
            slots,
            free_indices,
            len: 0,
        }
    }

    #[must_use]
    pub const fn tag(&self) -> SubsystemTag {
        self.tag
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Acquires a pooled slot without growing capacity; returns `None` if the pool is exhausted.
    pub fn acquire(&mut self, value: T) -> Option<Handle<T>> {
        let Reverse(index) = self.free_indices.pop()?;
        let slot = &mut self.slots[index as usize];
        slot.value = Some(value);
        self.len += 1;
        Some(Handle::from_raw(GenerationId {
            index,
            generation: slot.generation,
        }))
    }

    pub fn release(&mut self, handle: Handle<T>) -> Option<T> {
        let id = handle.id();
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation || slot.value.is_none() {
            return None;
        }
        let val = slot.value.take();
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.len -= 1;
        self.free_indices.push(Reverse(id.index));
        val
    }

    #[must_use]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        let id = handle.id();
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    #[must_use]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        let id = handle.id();
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_mut()
        } else {
            None
        }
    }
}

// ============================================================================
// Deterministic PRNG, FNV-1a State Hashing & Structured Logging (`GEN-011`, `GEN-012`)
// ============================================================================

/// Deterministic Xorshift32 PRNG for cross-platform reproducible procedural seeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u32,
}

impl DeterministicRng {
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x6D2B_79F5 } else { seed },
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Returns a deterministic float in `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
    }

    /// Returns a deterministic float in `[-1.0, 1.0)`.
    pub fn next_f32_signed(&mut self) -> f32 {
        self.next_f32_unit() * 2.0 - 1.0
    }
}

/// 64-bit FNV-1a deterministic state digest hasher for replay verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fnv64Hasher {
    state: u64,
}

impl Default for Fnv64Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv64Hasher {
    pub const OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
    pub const PRIME: u64 = 0x0000_0100_0000_01B3;

    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    pub fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Quantizes `f32` to `1/1024` fixed-point integer units before hashing, canonicalizing `NaN` and `-0.0`.
    pub fn write_quantized_f32(&mut self, v: f32) {
        if v.is_nan() {
            self.write_i32(i32::MIN);
        } else {
            let q = (v * 1024.0).round() as i32;
            self.write_i32(q);
        }
    }

    pub fn write_vec3(&mut self, v: Vec3) {
        self.write_quantized_f32(v.x);
        self.write_quantized_f32(v.y);
        self.write_quantized_f32(v.z);
    }

    pub fn write_quat(&mut self, q: Quat) {
        // Canonicalize quaternion hemisphere (`q` and `-q` represent the same 3D rotation).
        let sign = if q.w < 0.0 { -1.0 } else { 1.0 };
        self.write_quantized_f32(q.x * sign);
        self.write_quantized_f32(q.y * sign);
        self.write_quantized_f32(q.z * sign);
        self.write_quantized_f32(q.w * sign);
    }

    #[must_use]
    pub const fn finish(&self) -> u64 {
        self.state
    }
}

/// Structured log severity level (`GEN-011`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

/// Structured diagnostic entry carrying subsystem tag, level, and actionable context (`GEN-010`, `GEN-011`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogEntry {
    pub level: LogLevel,
    pub subsystem: SubsystemTag,
    pub message: String,
}

/// Ring-buffered structured logger filtering levels below `min_level` (`GEN-011`).
#[derive(Clone, Debug)]
pub struct StructuredLogger {
    pub min_level: LogLevel,
    max_entries: usize,
    entries: Vec<LogEntry>,
}

impl Default for StructuredLogger {
    fn default() -> Self {
        Self::new(LogLevel::Info, 256)
    }
}

impl StructuredLogger {
    #[must_use]
    pub fn new(min_level: LogLevel, max_entries: usize) -> Self {
        Self {
            min_level,
            max_entries: max_entries.max(1),
            entries: Vec::with_capacity(max_entries.min(64)),
        }
    }

    pub fn log(&mut self, level: LogLevel, subsystem: SubsystemTag, message: impl Into<String>) {
        if level < self.min_level {
            return;
        }
        if self.entries.len() >= self.max_entries {
            self.entries.remove(0);
        }
        self.entries.push(LogEntry {
            level,
            subsystem,
            message: message.into(),
        });
    }

    #[must_use]
    pub fn entries(&self) -> &[LogEntry] {
        &self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn arena_recycles_lowest_index_deterministically_with_incremented_generation() {
        let mut arena = Arena::new();
        let a = arena.insert("alpha");
        let b = arena.insert("beta");
        let c = arena.insert("gamma");
        assert_eq!((a.index, a.generation), (0, 1));
        assert_eq!((b.index, b.generation), (1, 1));
        assert_eq!((c.index, c.generation), (2, 1));

        // Remove out-of-order: index 2 then index 0; next insert must reuse index 0 first.
        assert_eq!(arena.remove(c), Some("gamma"));
        assert_eq!(arena.remove(a), Some("alpha"));
        assert_eq!(arena.get(a), None);

        let d = arena.insert("delta");
        assert_eq!((d.index, d.generation), (0, 2));
        assert_eq!(arena.get(d), Some(&"delta"));
    }

    #[test]
    fn typed_handle_roundtrips_through_tagged_raw_handle() {
        struct MeshMarker;
        const MESH_TAG: u32 = 0x4D45_5348;

        let handle: Handle<MeshMarker> = Handle::from_raw(GenerationId {
            index: 42,
            generation: 7,
        });
        let raw = handle.into_tagged_raw(MESH_TAG);
        assert_eq!(raw.validate_into::<MeshMarker>(MESH_TAG), Ok(handle));
        assert_eq!(
            raw.validate_into::<MeshMarker>(0xDEAD_BEEF),
            Err(HandleError::TypeTagMismatch {
                expected: 0xDEAD_BEEF,
                actual: MESH_TAG
            })
        );
    }

    #[test]
    fn frame_arena_allocates_aligned_slices_without_growing_heap() {
        let mut arena = FrameArena::with_capacity(SubsystemTag::Render, 1024);
        let initial_cap = arena.capacity_bytes();

        let a = arena.alloc_aligned(13, 16).unwrap();
        assert_eq!(a.len(), 13);
        let b = arena.alloc_aligned(64, 32).unwrap();
        assert_eq!(b.len(), 64);
        assert_eq!(arena.used_bytes(), 96);

        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.high_water_bytes(), 96);
        assert_eq!(arena.capacity_bytes(), initial_cap);
    }

    #[test]
    fn reverse_z_infinite_projection_maps_near_to_one_and_far_toward_zero() {
        let proj = Mat4::perspective_infinite_reverse_z_rh(FRAC_PI_2, 16.0 / 9.0, 0.1);

        let near_clip = proj.mul_vec4(Vec4::new(0.0, 0.0, -0.1, 1.0));
        let near_ndc_z = near_clip.z / near_clip.w;
        assert!((near_ndc_z - 1.0).abs() < 1e-5);

        let far_clip = proj.mul_vec4(Vec4::new(0.0, 0.0, -10_000.0, 1.0));
        let far_ndc_z = far_clip.z / far_clip.w;
        assert!(far_ndc_z > 0.0 && far_ndc_z < 1e-4);
    }

    #[test]
    fn quat_rotates_right_handed_vectors_and_slerps_smoothly() {
        let rot_y_90 = Quat::from_rotation_y(FRAC_PI_2);
        let rotated = rot_y_90 * Vec3::NEG_Z;
        // Rotating -Z by +90 deg around +Y in right-handed coordinates yields -X.
        assert!((rotated.x + 1.0).abs() < 1e-5);
        assert!(rotated.z.abs() < 1e-5);

        let mid = Quat::IDENTITY.slerp(rot_y_90, 0.5);
        let diag = mid * Vec3::NEG_Z;
        assert!((diag.x + std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
    }

    #[test]
    fn fnv64_and_rng_are_bit_exact() {
        let mut rng_a = DeterministicRng::new(0x4D4F_4E4F);
        let mut rng_b = DeterministicRng::new(0x4D4F_4E4F);
        let mut hash_a = Fnv64Hasher::new();
        let mut hash_b = Fnv64Hasher::new();

        for _ in 0..32 {
            hash_a.write_quantized_f32(rng_a.next_f32_unit());
            hash_b.write_quantized_f32(rng_b.next_f32_unit());
        }
        assert_eq!(hash_a.finish(), hash_b.finish());
    }

    #[test]
    fn job_pool_and_task_graph_execute_deterministically_and_catch_cycles() {
        let pool = JobPool::new(4);
        let inputs: Vec<u32> = (0..64).collect();
        let squares = pool.parallel_map_deterministic(&inputs, 8, |_idx, &v| v * v);
        assert_eq!(squares.len(), 64);
        assert_eq!(squares[9], 81);
        assert_eq!(squares[63], 63 * 63);

        let mut dag = TaskGraph::new();
        let t_input = dag.add_task("PollInput");
        let t_phys = dag.add_task("StepPhysics");
        let t_audio = dag.add_task("UpdateAudio");
        let t_render = dag.add_task("ExtractRender");
        dag.add_dependency(t_phys, t_input).unwrap();
        dag.add_dependency(t_audio, t_input).unwrap();
        dag.add_dependency(t_render, t_phys).unwrap();
        dag.add_dependency(t_render, t_audio).unwrap();

        let waves = dag.compile_waves().unwrap();
        assert_eq!(
            waves,
            vec![vec![t_input], vec![t_phys, t_audio], vec![t_render]]
        );

        dag.add_dependency(t_input, t_render).unwrap();
        assert!(matches!(
            dag.compile_waves(),
            Err(TaskGraphError::CycleDetected { .. })
        ));
    }

    #[test]
    fn world_pos64_preserves_millimetre_precision_at_million_metre_distances() {
        let camera = WorldPos64::from_f64(2_000_000.0, 0.0, -5_000_000.0);
        let mut player = camera;
        player.translate(Vec3::new(1.25, 0.5, -0.75));
        let rel = player.relative_to(camera);
        assert!((rel.x - 1.25).abs() < 1e-5);
        assert!((rel.z + 0.75).abs() < 1e-5);
        assert!((det_sin(FRAC_PI_2) - 1.0).abs() < 1e-5);
        assert!(det_cos(FRAC_PI_2).abs() < 1e-5);

        // Verify integer-only Q16.16 `Fix32` & `FixVec2` bit-exact RTS lockstep math (`DET-002`).
        let fv = FixVec2::new(Fix32::from_int(3), Fix32::from_int(4));
        assert_eq!(fv.length(), Fix32::from_int(5));
        let norm = fv.normalize_or_zero();
        assert!((norm.x.to_f32() - 0.6).abs() < 1e-3);
        assert!((norm.y.to_f32() - 0.8).abs() < 1e-3);
    }

    #[test]
    fn profiler_summarizes_frame_metrics_and_exports_chrome_trace() {
        let mut prof = Profiler::new(true, 16);
        prof.begin_frame();
        prof.record_span("PhysicsStep", SubsystemTag::Physics, 0, 1_000, 450_000);
        prof.end_frame(2_000_000);
        let summary = prof.summary();
        assert_eq!(summary.frame_count, 1);
        assert!((summary.avg_frame_ms - 2.0).abs() < 1e-3);
        assert!(prof.export_chrome_trace_json().contains("PhysicsStep"));
        prof.record_gpu_pass("VisibilityBufferRaster", 500_000, 310_000);
        assert!(prof.export_tracy_csv().contains("VisibilityBufferRaster"));

        // Verify per-subsystem MemoryBudgetTracker (`MEM-004`).
        let mut mem = MemoryBudgetTracker::new();
        mem.record_alloc(SubsystemTag::Render, 64 * 1024);
        mem.record_alloc(SubsystemTag::Render, 32 * 1024);
        mem.record_free(SubsystemTag::Render, 64 * 1024);
        let st = mem.stats(SubsystemTag::Render);
        assert_eq!(st.current_bytes, 32 * 1024);
        assert_eq!(st.high_water_bytes, 96 * 1024);

        // Verify read-shared vs write-exclusive component wave synthesis (`JOB-002`).
        let mut rw_dag = TaskGraph::new();
        let r1 = rw_dag.add_task_with_access("ReadTransformsA", &[ComponentAccess::read(1)]);
        let r2 = rw_dag.add_task_with_access("ReadTransformsB", &[ComponentAccess::read(1)]);
        let w1 = rw_dag.add_task_with_access("WriteTransforms", &[ComponentAccess::write(1)]);
        let r3 = rw_dag.add_task_with_access("ReadTransformsAfter", &[ComponentAccess::read(1)]);
        let waves = rw_dag.compile_waves().unwrap();
        assert_eq!(waves, vec![vec![r1, r2], vec![w1], vec![r3]]);
    }
}
