#![forbid(unsafe_code)]
//! monorok-shader: Slang shader compilation driver (SHD-001..SHD-003), persistent
//! bytecode cache (GPU-011), shared CPU/GPU #[repr(C)] constant-buffer layout contracts
//! (SHD-004), specialization flags (SHD-005), and data-driven PBR materials (SHD-006).

pub mod cache;
pub mod compiler;
pub mod material_graph;
pub mod reflection;

pub use cache::{sanitize_shader_entry_point, user_private_shader_cache_dir};
pub use compiler::{ShaderCompileRequest, SlangCompiler};
pub use material_graph::{MaterialGraph, MaterialGraphError, MaterialNode, MaterialNodeId};
pub use reflection::{
    builtin_shaders_dir, AlphaMode, CameraUniforms, CompiledShaderBlob, GpuInstanceData,
    GpuMeshletBound, MaterialAsset, ShaderError, ShaderStage, ShaderTarget, SPIRV_MAGIC,
};

#[cfg(test)]
mod tests;
