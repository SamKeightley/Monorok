//! Compatibility facade re-exporting Vulkan 1.3 texture atlas (`vk_atlas`), compute PSO
//! compilation (`vk_pso_cache`), ray-tracing BLAS (`vk_blas`), GPU UI/MSDF pass (`vk_ui_pass`),
//! and small RAII handle cleanup guards for partial-init error paths (`GPU-011`, `REN-H05`, `REN-H06`).

use std::ptr::null;

use crate::vk_hal::imp::{VkBuffer, VkDeviceMemory, VkImage, VulkanHardwareRuntime};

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

/// RAII cleanup guard for a partially initialized `VkBuffer` handle.
#[allow(dead_code)]
pub(crate) struct VkBufferGuard<'a> {
    hw: &'a VulkanHardwareRuntime,
    handle: VkBuffer,
}

#[allow(dead_code)]
impl<'a> VkBufferGuard<'a> {
    pub(crate) const fn new(hw: &'a VulkanHardwareRuntime, handle: VkBuffer) -> Self {
        Self { hw, handle }
    }

    pub(crate) const fn handle(&self) -> VkBuffer {
        self.handle
    }

    pub(crate) fn disarm(mut self) -> VkBuffer {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for VkBufferGuard<'_> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: Guard owns this `VkBuffer` on early-error unwind; no GPU work references it.
            unsafe {
                (self.hw.dev_fns.destroy_buffer)(self.hw.device, self.handle, null());
            }
            self.handle = 0;
        }
    }
}

/// RAII cleanup guard for a partially initialized `VkImage` handle.
#[allow(dead_code)]
pub(crate) struct VkImageGuard<'a> {
    hw: &'a VulkanHardwareRuntime,
    handle: VkImage,
}

#[allow(dead_code)]
impl<'a> VkImageGuard<'a> {
    pub(crate) const fn new(hw: &'a VulkanHardwareRuntime, handle: VkImage) -> Self {
        Self { hw, handle }
    }

    pub(crate) const fn handle(&self) -> VkImage {
        self.handle
    }

    pub(crate) fn disarm(mut self) -> VkImage {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for VkImageGuard<'_> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: Guard owns this `VkImage` on early-error unwind; no GPU work references it.
            unsafe {
                (self.hw.dev_fns.destroy_image)(self.hw.device, self.handle, null());
            }
            self.handle = 0;
        }
    }
}

/// RAII cleanup guard for a partially initialized `VkDeviceMemory` allocation.
#[allow(dead_code)]
pub(crate) struct VkMemoryGuard<'a> {
    hw: &'a VulkanHardwareRuntime,
    handle: VkDeviceMemory,
}

#[allow(dead_code)]
impl<'a> VkMemoryGuard<'a> {
    pub(crate) const fn new(hw: &'a VulkanHardwareRuntime, handle: VkDeviceMemory) -> Self {
        Self { hw, handle }
    }

    pub(crate) const fn handle(&self) -> VkDeviceMemory {
        self.handle
    }

    pub(crate) fn disarm(mut self) -> VkDeviceMemory {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for VkMemoryGuard<'_> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: Guard owns this `VkDeviceMemory` on early-error unwind; unbound or destroyed first.
            unsafe {
                (self.hw.dev_fns.free_memory)(self.hw.device, self.handle, null());
            }
            self.handle = 0;
        }
    }
}
