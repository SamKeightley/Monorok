//! Compatibility facade re-exporting Vulkan 1.3 texture atlas (`vk_atlas`), compute PSO
//! compilation (`vk_pso_cache`), ray-tracing BLAS (`vk_blas`), and GPU UI/MSDF pass (`vk_ui_pass`)
//! infrastructure (`GPU-011`, `REN-H05`, `REN-H06`).

pub use crate::vk_atlas::{build_default_pbr_atlas_rgba8, PbrAtlasPacker};
#[allow(unused_imports)]
pub(crate) use crate::vk_atlas::{
    create_sparse_rgba8_2d_array, pack_mipmapped_array_layer_stage,
    pack_mipmapped_atlas_tile_stage, resample_rgba8_rect, resample_rgba8_to_tile,
    update_mipmapped_rgba8_atlas_tile, update_rgba8_2d_image_in_place,
    upload_bindless_2d_images_batch, upload_mipmapped_rgba8_sampled_atlas,
    upload_rgba8_sampled_atlas, upload_sparse_tiled_rgba8_atlas,
};
#[allow(unused_imports)]
pub(crate) use crate::vk_blas::{
    build_persistent_blas_ex, prepare_unbuilt_persistent_blas_ex, PersistentBlasEntry,
    UnbuiltBlasBuildDesc,
};
#[allow(unused_imports)]
pub(crate) use crate::vk_pso_cache::{compile_cached_pso, CachedComputePso};
#[allow(unused_imports)]
pub(crate) use crate::vk_ui_pass::execute_gpu_ui_msdf_pass_impl;
