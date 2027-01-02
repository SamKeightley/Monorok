//! AAA Visual Upgrade GPU Pass Modules for [`super::VulkanRenderer`]:
//! - `RtFroxelFogState`: Hardware-ray-shadowed temporal `80×45×48` 3D Froxel Volumetric Fog
//!   feeding linear HDR pre-tonemap compositing in Pass 2B (`shaders/froxel_fog.slang`).
//! - `DualKawaseBloomState`: 5-Mip Physically Based Karis Downsample + Dual-Kawase Tent Upsample
//!   HDR Bloom Pyramid (`shaders/modules/svgf_post.slang`).
//! - `FoliageWindGpuState`: GPU Compute Foliage & Grass Wind Deformation (`csDeformFoliageWind`)
//!   with exact `currPos`/`prevPos` SVGF motion vectors and batched BLAS refit.

mod bloom;
mod foliage_wind;
mod froxel_fog;
#[cfg(test)]
mod tests;

pub(super) use bloom::DualKawaseBloomState;
pub(super) use foliage_wind::{FoliageWindGpuState, QueuedFoliageWindJob};
pub(super) use froxel_fog::RtFroxelFogState;
