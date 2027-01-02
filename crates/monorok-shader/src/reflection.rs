//! Shared CPU/GPU #[repr(C)] constant-buffer layouts (SHD-004), PBR material descriptors
//! (SHD-005, SHD-006), shader target/stage enums, and compiled shader blob types.

use std::error::Error;
use std::fmt;
use std::mem::{align_of, size_of};
use std::path::{Path, PathBuf};

use monorok_core::{Mat4, StableId, Vec3, Vec4};

/// SPIR-V little-endian magic word (`0x0723_0203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Resolves Monorok's built-in `.slang` shader directory: prefers `./shaders` in the current
/// working directory when present, falling back to the engine's Cargo manifest checkout directory
/// so external games pulling `monorok` as a Git dependency locate all built-in shaders automatically.
#[must_use]
pub fn builtin_shaders_dir() -> PathBuf {
    let local = Path::new("shaders");
    if local.join("common.slang").is_file() {
        return local.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| local.to_path_buf(), |root| root.join("shaders"))
}

// ============================================================================
// Shared CPU/GPU `#[repr(C)]` Constant & Structured Buffer Layouts (`SHD-004`)
// ============================================================================

/// Matches `struct CameraUniforms` in `shaders/common.slang` (`144` bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraUniforms {
    pub clip_from_world: Mat4,
    pub prev_clip_from_world: Mat4,
    pub camera_world_pos: Vec3,
    pub exposure_ev100: f32,
}

/// Matches `struct GpuInstanceData` in `shaders/common.slang` (`144` bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuInstanceData {
    pub world_from_local: Mat4,
    pub prev_world_from_local: Mat4,
    pub meshlet_asset_id: u32,
    pub material_slot: u32,
    pub cast_shadows: u32,
    pub pad0: u32,
}

/// Matches `struct GpuMeshletBound` in `shaders/common.slang` (`32` bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuMeshletBound {
    pub center: Vec3,
    pub radius: f32,
    pub cone_axis: Vec3,
    pub cone_cutoff_cos: f32,
}

// Static compile-time layout assertions preventing CPU/GPU struct drift (`SHD-004`).
const _: () = {
    assert!(size_of::<CameraUniforms>() == 144);
    assert!(align_of::<CameraUniforms>() == 16);
    assert!(size_of::<GpuInstanceData>() == 144);
    assert!(align_of::<GpuInstanceData>() == 16);
    assert!(size_of::<GpuMeshletBound>() == 32);
    assert!(align_of::<GpuMeshletBound>() == 16);
};

// ============================================================================
// Data-Driven PBR Material & Specialization Constants (`SHD-005`, `SHD-006`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// Bindless metallic-roughness PBR material asset (`SHD-006`, `REN-M03`).
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialAsset {
    pub stable_id: StableId,
    pub name: String,
    pub base_color_factor: Vec4,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub emissive_lumens: Vec3,
    pub albedo_bindless_slot: u32,
    pub normal_bindless_slot: u32,
    pub orm_bindless_slot: u32,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
}

impl MaterialAsset {
    #[must_use]
    pub fn standard_opaque(name: impl Into<String>, base_color: Vec3, roughness: f32) -> Self {
        let mat_name = name.into();
        Self {
            stable_id: StableId::from_path(&format!("material:{mat_name}")),
            name: mat_name,
            base_color_factor: Vec4::from_vec3(base_color, 1.0),
            metallic_factor: 0.0,
            roughness_factor: roughness.clamp(0.04, 1.0),
            emissive_lumens: Vec3::ZERO,
            albedo_bindless_slot: 0,
            normal_bindless_slot: 1,
            orm_bindless_slot: 2,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
        }
    }

    /// Computes specialization constant bitmask so PSO permutations stay minimal (`SHD-005`).
    #[must_use]
    pub const fn specialization_key(&self) -> u32 {
        let alpha_bits = match self.alpha_mode {
            AlphaMode::Opaque => 0,
            AlphaMode::Mask { .. } => 1,
            AlphaMode::Blend => 2,
        };
        alpha_bits | ((self.double_sided as u32) << 2)
    }
}

// ============================================================================
// Slang Bytecode Compiler & Cache (`SHD-001`..`SHD-003`, `GPU-011`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderTarget {
    Spirv1_5,
    DxilSm6_6,
    MetalMsl,
}

impl ShaderTarget {
    #[must_use]
    pub const fn slang_target_flag(self) -> &'static str {
        match self {
            Self::Spirv1_5 => "spirv",
            Self::DxilSm6_6 => "dxil",
            Self::MetalMsl => "metal",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
    Mesh,
    RayGen,
}

impl ShaderStage {
    #[must_use]
    pub const fn slang_stage_flag(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
            Self::Mesh => "mesh",
            Self::RayGen => "raygeneration",
        }
    }
}

/// Actionable shader compilation error (`GEN-010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderError {
    CompilerNotFound,
    IoFailure {
        path: String,
        detail: String,
    },
    CompilationFailed {
        file: String,
        entry: String,
        stderr: String,
    },
    InvalidSpirvHeader {
        byte_len: usize,
    },
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CompilerNotFound => write!(
                f,
                "slangc compiler binary not found on PATH or VULKAN_SDK/Bin; install Slang or Vulkan SDK"
            ),
            Self::IoFailure { path, detail } => {
                write!(f, "shader file IO failed at '{path}': {detail}")
            }
            Self::CompilationFailed {
                file,
                entry,
                stderr,
            } => write!(
                f,
                "Slang compilation failed in '{file}' (entry '{entry}'):\n{stderr}"
            ),
            Self::InvalidSpirvHeader { byte_len } => write!(
                f,
                "compiled SPIR-V blob ({byte_len} bytes) lacks magic word 0x{SPIRV_MAGIC:08X}"
            ),
        }
    }
}

impl Error for ShaderError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledShaderBlob {
    pub entry_point: String,
    pub target: ShaderTarget,
    pub stage: ShaderStage,
    pub source_fnv64: u64,
    pub reload_generation: u32,
    pub bytecode: Vec<u8>,
}
