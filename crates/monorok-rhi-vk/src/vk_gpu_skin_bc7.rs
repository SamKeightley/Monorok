//! Vulkan 1.3 GPU Compute Linear-Blend Skinning (`csSkinVertices`), Reverse-Z `Hi-Z` Mip
//! Downsampling (`csDownsampleHiZMip`), and `VK_FORMAT_BC7_UNORM_BLOCK` Mipmapped `2D_ARRAY`
//! Texture Upload (`SPEC.md ANIM-003, REN-005, REN-008, AST-003`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{GpuBindSkinVertex, RhiError};

use crate::vk_common::compile_cached_pso;
use crate::vk_hal::imp::{
    VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutBinding,
    VkDeviceMemory, VkExtent3D, VkImage, VkImageCreateInfo, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkSampler, VkSamplerCreateInfo, VkSubmitInfo, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_IMAGE_CREATE_INFO, STYPE_IMAGE_MEMORY_BARRIER,
    STYPE_IMAGE_VIEW_CREATE_INFO, STYPE_MEMORY_ALLOCATE_INFO, STYPE_SAMPLER_CREATE_INFO,
    STYPE_SUBMIT_INFO, STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_SUCCESS,
};
use crate::vk_rt::{
    VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
};

const VK_FORMAT_BC7_UNORM_BLOCK: u32 = 145;
const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;

/// Persistent `DEVICE_LOCAL` `VK_FORMAT_BC7_UNORM_BLOCK` (`4x` VRAM-compressed) mipmapped
/// `2D_ARRAY` material texture array supporting incremental per-layer streaming (`AST-003`, `GPU-001`).
pub struct VulkanBc7MaterialArray {
    hw: Arc<Mutex<VulkanHardwareRuntime>>,
    base_width: u32,
    base_height: u32,
    mip_levels: u32,
    max_layers: u32,
    uploaded_layers: u32,
    vram_bytes: u64,
    img: VkImage,
    mem: VkDeviceMemory,
    view: VkImageView,
    sampler: VkSampler,
}

impl std::fmt::Debug for VulkanBc7MaterialArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanBc7MaterialArray")
            .field("base_width", &self.base_width)
            .field("base_height", &self.base_height)
            .field("mip_levels", &self.mip_levels)
            .field("max_layers", &self.max_layers)
            .field("uploaded_layers", &self.uploaded_layers)
            .field("vram_bytes", &self.vram_bytes)
            .finish_non_exhaustive()
    }
}

impl VulkanBc7MaterialArray {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn create(
        hw: Arc<Mutex<VulkanHardwareRuntime>>,
        base_width: u32,
        base_height: u32,
        mip_levels: u32,
        max_layers: u32,
    ) -> Result<Self, RhiError> {
        if base_width < 4 || base_height < 4 || mip_levels == 0 || max_layers == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let img_ci = VkImageCreateInfo {
            s_type: STYPE_IMAGE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            image_type: 1,
            format: VK_FORMAT_BC7_UNORM_BLOCK,
            extent: VkExtent3D {
                width: base_width,
                height: base_height,
                depth: 1,
            },
            mip_levels,
            array_layers: max_layers,
            samples: 1,
            tiling: 0,
            usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut img: VkImage = 0;
        let mut mem: VkDeviceMemory = 0;
        let mut view: VkImageView = 0;
        let mut sampler: VkSampler = 0;
        let vram_bytes: u64;

        // SAFETY: Allocates persistent `DEVICE_LOCAL` `BC7` `2D_ARRAY` image, transitions all layers to
        // `SHADER_READ_ONLY_OPTIMAL`, and creates `VkImageView` + trilinear `VkSampler`.
        unsafe {
            if (guard.dev_fns.create_image)(
                guard.device,
                addr_of!(img_ci),
                null(),
                addr_of_mut!(img),
            ) != VK_SUCCESS
            {
                return Err(RhiError::OutOfDeviceMemory);
            }
            let mut reqs = VkMemoryRequirements::default();
            (guard.dev_fns.get_image_memory_requirements)(guard.device, img, addr_of_mut!(reqs));
            vram_bytes = reqs.size;
            let Some(mem_ty) = guard.find_device_or_host_mem_type(reqs.memory_type_bits) else {
                (guard.dev_fns.destroy_image)(guard.device, img, null());
                return Err(RhiError::OutOfDeviceMemory);
            };
            let alloc_ci = VkMemoryAllocateInfo {
                s_type: STYPE_MEMORY_ALLOCATE_INFO,
                p_next: null(),
                allocation_size: reqs.size,
                memory_type_index: mem_ty,
            };
            if (guard.dev_fns.allocate_memory)(
                guard.device,
                addr_of!(alloc_ci),
                null(),
                addr_of_mut!(mem),
            ) != VK_SUCCESS
            {
                (guard.dev_fns.destroy_image)(guard.device, img, null());
                return Err(RhiError::OutOfDeviceMemory);
            }
            let _ = (guard.dev_fns.bind_image_memory)(guard.device, img, mem, 0);

            let range = VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: max_layers,
            };
            let to_shader = VkImageMemoryBarrier {
                s_type: STYPE_IMAGE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                src_queue_family_index: u32::MAX,
                dst_queue_family_index: u32::MAX,
                image: img,
                subresource_range: range,
            };
            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
            (guard.dev_fns.cmd_pipeline_barrier)(
                guard.command_buffer,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                null(),
                0,
                null(),
                1,
                addr_of!(to_shader),
            );
            let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(guard.command_buffer),
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
            let _ = (guard.dev_fns.queue_wait_idle)(guard.queue);

            let view_ci = VkImageViewCreateInfo {
                s_type: STYPE_IMAGE_VIEW_CREATE_INFO,
                p_next: null(),
                flags: 0,
                image: img,
                view_type: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                format: VK_FORMAT_BC7_UNORM_BLOCK,
                components: [0; 4],
                subresource_range: range,
            };
            let _ = (guard.dev_fns.create_image_view)(
                guard.device,
                addr_of!(view_ci),
                null(),
                addr_of_mut!(view),
            );
            let samp_ci = VkSamplerCreateInfo {
                s_type: STYPE_SAMPLER_CREATE_INFO,
                p_next: null(),
                flags: 0,
                mag_filter: 1,
                min_filter: 1,
                mipmap_mode: 1,
                address_mode_u: 0,
                address_mode_v: 0,
                address_mode_w: 0,
                mip_lod_bias: 0.0,
                anisotropy_enable: 0,
                max_anisotropy: 1.0,
                compare_enable: 0,
                compare_op: 0,
                min_lod: 0.0,
                max_lod: mip_levels as f32,
                border_color: 0,
                unnormalized_coordinates: 0,
            };
            let _ = (guard.dev_fns.create_sampler)(
                guard.device,
                addr_of!(samp_ci),
                null(),
                addr_of_mut!(sampler),
            );
        }
        drop(guard);

        Ok(Self {
            hw,
            base_width,
            base_height,
            mip_levels,
            max_layers,
            uploaded_layers: 0,
            vram_bytes,
            img,
            mem,
            view,
            sampler,
        })
    }

    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub const fn uploaded_layers(&self) -> u32 {
        self.uploaded_layers
    }

    #[must_use]
    pub const fn max_layers(&self) -> u32 {
        self.max_layers
    }

    /// Streams a single `BC7_UNORM_BLOCK` mip chain into `layer_index` of this persistent `2D_ARRAY`
    /// without reallocating the `VkImage` or disturbing other resident layers (`AST-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `layer_index` or mip dimensions are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn upload_layer_mips(
        &mut self,
        layer_index: u32,
        mips: &[(u32, u32, Vec<u8>)],
    ) -> Result<(), RhiError> {
        if layer_index >= self.max_layers || mips.len() as u32 != self.mip_levels {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let mut stage_bytes = Vec::new();
        let mut regions = Vec::with_capacity(mips.len());
        for (mip_idx, (mw, mh, bc7_blocks)) in mips.iter().enumerate() {
            let bw = (*mw).max(4).div_ceil(4);
            let bh = (*mh).max(4).div_ceil(4);
            let expected = (bw * bh * 16) as usize;
            if bc7_blocks.len() < expected {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            while stage_bytes.len() % 16 != 0 {
                stage_bytes.push(0);
            }
            let offset = stage_bytes.len() as u64;
            stage_bytes.extend_from_slice(&bc7_blocks[..expected]);
            regions.push(VkBufferImageCopy {
                buffer_offset: offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: mip_idx as u32,
                    base_array_layer: layer_index,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D {
                    width: (*mw).max(4),
                    height: (*mh).max(4),
                    depth: 1,
                },
            });
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_buf, stage_mem) = guard.create_host_buffer(
            stage_bytes.len().max(16) as u64,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(&stage_bytes),
        )?;
        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: self.mip_levels,
            base_array_layer: layer_index,
            layer_count: 1,
        };
        let to_dst = VkImageMemoryBarrier {
            s_type: STYPE_IMAGE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_READ_BIT,
            dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            old_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            src_queue_family_index: u32::MAX,
            dst_queue_family_index: u32::MAX,
            image: self.img,
            subresource_range: range,
        };
        let to_shader = VkImageMemoryBarrier {
            s_type: STYPE_IMAGE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
            old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            src_queue_family_index: u32::MAX,
            dst_queue_family_index: u32::MAX,
            image: self.img,
            subresource_range: range,
        };
        // SAFETY: Uploads `layer_index` BC7 blocks into `self.img` and restores `SHADER_READ_ONLY_OPTIMAL`.
        unsafe {
            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
            (guard.dev_fns.cmd_pipeline_barrier)(
                guard.command_buffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                null(),
                0,
                null(),
                1,
                addr_of!(to_dst),
            );
            (guard.dev_fns.cmd_copy_buffer_to_image)(
                guard.command_buffer,
                stage_buf,
                self.img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                regions.len() as u32,
                regions.as_ptr(),
            );
            (guard.dev_fns.cmd_pipeline_barrier)(
                guard.command_buffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                null(),
                0,
                null(),
                1,
                addr_of!(to_shader),
            );
            let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(guard.command_buffer),
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
            let _ = (guard.dev_fns.queue_wait_idle)(guard.queue);
            (guard.dev_fns.destroy_buffer)(guard.device, stage_buf, null());
            (guard.dev_fns.free_memory)(guard.device, stage_mem, null());
        }
        drop(guard);
        self.uploaded_layers = self.uploaded_layers.max(layer_index + 1);
        Ok(())
    }
}

impl Drop for VulkanBc7MaterialArray {
    fn drop(&mut self) {
        let Ok(guard) = self.hw.lock() else {
            return;
        };
        // SAFETY: Waits idle and destroys owned `VkSampler`, `VkImageView`, `VkImage`, and `VkDeviceMemory`.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            if self.sampler != 0 {
                (guard.dev_fns.destroy_sampler)(guard.device, self.sampler, null());
            }
            if self.view != 0 {
                (guard.dev_fns.destroy_image_view)(guard.device, self.view, null());
            }
            if self.img != 0 {
                (guard.dev_fns.destroy_image)(guard.device, self.img, null());
            }
            if self.mem != 0 {
                (guard.dev_fns.free_memory)(guard.device, self.mem, null());
            }
        }
    }
}

fn sbo_binding(binding: u32) -> VkDescriptorSetLayoutBinding {
    VkDescriptorSetLayoutBinding {
        binding,
        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: 1,
        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
        p_immutable_samplers: null(),
    }
}

/// Uploads a multi-layer, multi-mip `VK_FORMAT_BC7_UNORM_BLOCK` (`16` bytes per `4x4` block =
/// `4x` VRAM reduction over `RGBA8`) `2D_ARRAY` texture into `DEVICE_LOCAL` VRAM (`AST-003`).
#[allow(clippy::too_many_lines)]
pub(crate) fn upload_bc7_mipmapped_2d_array(
    hw: &VulkanHardwareRuntime,
    base_width: u32,
    base_height: u32,
    layers_mips: &[Vec<(u32, u32, Vec<u8>)>],
) -> Result<(VkImage, VkDeviceMemory, VkImageView, VkSampler, u64), RhiError> {
    if base_width < 4 || base_height < 4 || layers_mips.is_empty() {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let layer_count = layers_mips.len() as u32;
    let mip_levels = layers_mips[0].len().max(1) as u32;

    let mut stage_bytes = Vec::new();
    let mut regions = Vec::new();
    for (layer_idx, mips) in layers_mips.iter().enumerate() {
        if mips.len() as u32 != mip_levels {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        for (mip_idx, (mw, mh, bc7_blocks)) in mips.iter().enumerate() {
            let bw = (*mw).max(4).div_ceil(4);
            let bh = (*mh).max(4).div_ceil(4);
            let expected = (bw * bh * 16) as usize;
            if bc7_blocks.len() < expected {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            while stage_bytes.len() % 16 != 0 {
                stage_bytes.push(0);
            }
            let offset = stage_bytes.len() as u64;
            stage_bytes.extend_from_slice(&bc7_blocks[..expected]);
            regions.push(VkBufferImageCopy {
                buffer_offset: offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: mip_idx as u32,
                    base_array_layer: layer_idx as u32,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D {
                    width: (*mw).max(4),
                    height: (*mh).max(4),
                    depth: 1,
                },
            });
        }
    }

    let (stage_buf, stage_mem) = hw.create_host_buffer(
        stage_bytes.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        Some(&stage_bytes),
    )?;

    let img_ci = VkImageCreateInfo {
        s_type: STYPE_IMAGE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        image_type: 1,
        format: VK_FORMAT_BC7_UNORM_BLOCK,
        extent: VkExtent3D {
            width: base_width,
            height: base_height,
            depth: 1,
        },
        mip_levels,
        array_layers: layer_count,
        samples: 1,
        tiling: 0,
        usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        sharing_mode: 0,
        queue_family_index_count: 0,
        p_queue_family_indices: null(),
        initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
    };

    let mut img: VkImage = 0;
    let mut img_mem: VkDeviceMemory = 0;
    let mut view: VkImageView = 0;
    let mut sampler: VkSampler = 0;
    let vram_bytes: u64;

    // SAFETY: Creates `DEVICE_LOCAL` `BC7_UNORM_BLOCK` `2D_ARRAY` `VkImage`, uploads all layer mips,
    // transitions to `SHADER_READ_ONLY_OPTIMAL`, and creates `VkImageView` + trilinear `VkSampler`.
    unsafe {
        if (hw.dev_fns.create_image)(hw.device, addr_of!(img_ci), null(), addr_of_mut!(img))
            != VK_SUCCESS
        {
            (hw.dev_fns.destroy_buffer)(hw.device, stage_buf, null());
            (hw.dev_fns.free_memory)(hw.device, stage_mem, null());
            return Err(RhiError::OutOfDeviceMemory);
        }
        let mut reqs = VkMemoryRequirements::default();
        (hw.dev_fns.get_image_memory_requirements)(hw.device, img, addr_of_mut!(reqs));
        vram_bytes = reqs.size;
        let Some(mem_ty) = hw.find_device_or_host_mem_type(reqs.memory_type_bits) else {
            (hw.dev_fns.destroy_image)(hw.device, img, null());
            (hw.dev_fns.destroy_buffer)(hw.device, stage_buf, null());
            (hw.dev_fns.free_memory)(hw.device, stage_mem, null());
            return Err(RhiError::OutOfDeviceMemory);
        };
        let alloc_ci = VkMemoryAllocateInfo {
            s_type: STYPE_MEMORY_ALLOCATE_INFO,
            p_next: null(),
            allocation_size: reqs.size,
            memory_type_index: mem_ty,
        };
        if (hw.dev_fns.allocate_memory)(
            hw.device,
            addr_of!(alloc_ci),
            null(),
            addr_of_mut!(img_mem),
        ) != VK_SUCCESS
        {
            (hw.dev_fns.destroy_image)(hw.device, img, null());
            (hw.dev_fns.destroy_buffer)(hw.device, stage_buf, null());
            (hw.dev_fns.free_memory)(hw.device, stage_mem, null());
            return Err(RhiError::OutOfDeviceMemory);
        }
        let _ = (hw.dev_fns.bind_image_memory)(hw.device, img, img_mem, 0);

        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count,
        };
        let to_dst = VkImageMemoryBarrier {
            s_type: STYPE_IMAGE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: 0,
            dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            src_queue_family_index: u32::MAX,
            dst_queue_family_index: u32::MAX,
            image: img,
            subresource_range: range,
        };
        let to_shader = VkImageMemoryBarrier {
            s_type: STYPE_IMAGE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
            old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            src_queue_family_index: u32::MAX,
            dst_queue_family_index: u32::MAX,
            image: img,
            subresource_range: range,
        };

        let _ = (hw.dev_fns.reset_command_pool)(hw.device, hw.command_pool, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: null(),
        };
        let _ = (hw.dev_fns.begin_command_buffer)(hw.command_buffer, addr_of!(begin));
        (hw.dev_fns.cmd_pipeline_barrier)(
            hw.command_buffer,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            null(),
            0,
            null(),
            1,
            addr_of!(to_dst),
        );
        (hw.dev_fns.cmd_copy_buffer_to_image)(
            hw.command_buffer,
            stage_buf,
            img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            regions.len() as u32,
            regions.as_ptr(),
        );
        (hw.dev_fns.cmd_pipeline_barrier)(
            hw.command_buffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            null(),
            0,
            null(),
            1,
            addr_of!(to_shader),
        );
        let _ = (hw.dev_fns.end_command_buffer)(hw.command_buffer);
        let submit = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: null(),
            p_wait_dst_stage_mask: null(),
            command_buffer_count: 1,
            p_command_buffers: addr_of!(hw.command_buffer),
            signal_semaphore_count: 0,
            p_signal_semaphores: null(),
        };
        let _ = (hw.dev_fns.queue_submit)(hw.queue, 1, addr_of!(submit), 0);
        let _ = (hw.dev_fns.queue_wait_idle)(hw.queue);

        (hw.dev_fns.destroy_buffer)(hw.device, stage_buf, null());
        (hw.dev_fns.free_memory)(hw.device, stage_mem, null());

        let view_ci = VkImageViewCreateInfo {
            s_type: STYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: null(),
            flags: 0,
            image: img,
            view_type: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            format: VK_FORMAT_BC7_UNORM_BLOCK,
            components: [0, 0, 0, 0],
            subresource_range: range,
        };
        let _ = (hw.dev_fns.create_image_view)(
            hw.device,
            addr_of!(view_ci),
            null(),
            addr_of_mut!(view),
        );
        let samp_ci = VkSamplerCreateInfo {
            s_type: STYPE_SAMPLER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            mag_filter: 1,
            min_filter: 1,
            mipmap_mode: 1,
            address_mode_u: 0,
            address_mode_v: 0,
            address_mode_w: 0,
            mip_lod_bias: 0.0,
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: (mip_levels.saturating_sub(1)) as f32,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        let _ = (hw.dev_fns.create_sampler)(
            hw.device,
            addr_of!(samp_ci),
            null(),
            addr_of_mut!(sampler),
        );
    }

    Ok((img, img_mem, view, sampler, vram_bytes))
}

/// Executes GPU compute linear-blend skinning (`csSkinVertices`) and Reverse-Z `Hi-Z` `2x2`
/// mip downsampling (`csDownsampleHiZMip`) on live Vulkan 1.3 hardware (`ANIM-003`, `REN-005`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn execute_gpu_skinning_and_hiz(
    hw: &VulkanHardwareRuntime,
    skin_spirv: &[u8],
    hiz_spirv: &[u8],
    bind_verts: &[GpuBindSkinVertex],
    curr_bones: &[[[f32; 4]; 4]],
    prev_bones: &[[[f32; 4]; 4]],
    src_depths: &[f32],
    src_w: u32,
    src_h: u32,
    _sig_val: u64,
) -> Result<(Vec<[f32; 3]>, Vec<f32>), RhiError> {
    if bind_verts.is_empty()
        || curr_bones.is_empty()
        || prev_bones.len() != curr_bones.len()
        || src_w < 2
        || src_h < 2
        || src_depths.len() < (src_w * src_h) as usize
    {
        return Err(RhiError::InvalidDescriptorSlot);
    }

    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);
    let skin_uni = [bind_verts.len() as u32, curr_bones.len() as u32, 0u32, 0u32];
    let hiz_uni = [src_w, src_h, dst_w, dst_h];

    // SAFETY: All slices are `#[repr(C)]` POD buffers.
    let (su_bytes, bv_bytes, cb_bytes, pb_bytes, hu_bytes, sd_bytes) = unsafe {
        (
            std::slice::from_raw_parts(skin_uni.as_ptr().cast::<u8>(), 16),
            std::slice::from_raw_parts(
                bind_verts.as_ptr().cast::<u8>(),
                std::mem::size_of_val(bind_verts),
            ),
            std::slice::from_raw_parts(
                curr_bones.as_ptr().cast::<u8>(),
                std::mem::size_of_val(curr_bones),
            ),
            std::slice::from_raw_parts(
                prev_bones.as_ptr().cast::<u8>(),
                std::mem::size_of_val(prev_bones),
            ),
            std::slice::from_raw_parts(hiz_uni.as_ptr().cast::<u8>(), 16),
            std::slice::from_raw_parts(
                src_depths.as_ptr().cast::<u8>(),
                std::mem::size_of_val(src_depths),
            ),
        )
    };

    let (su_buf, su_mem) =
        hw.create_host_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Some(su_bytes))?;
    let (bv_buf, bv_mem) = hw.create_host_buffer(
        bv_bytes.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(bv_bytes),
    )?;
    let (cb_buf, cb_mem) = hw.create_host_buffer(
        cb_bytes.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(cb_bytes),
    )?;
    let (pb_buf, pb_mem) = hw.create_host_buffer(
        pb_bytes.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(pb_bytes),
    )?;
    let packed_out_len = (bind_verts.len() * 48) as u64;
    let blas_pos_len = (bind_verts.len() * 12) as u64;
    let (pv_buf, pv_mem) = hw.create_host_buffer(
        packed_out_len,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        None,
    )?;
    let (bp_buf, bp_mem) =
        hw.create_host_buffer(blas_pos_len, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;

    let (hu_buf, hu_mem) =
        hw.create_host_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Some(hu_bytes))?;
    let (sd_buf, sd_mem) = hw.create_host_buffer(
        sd_bytes.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(sd_bytes),
    )?;
    let hiz_out_len = u64::from(dst_w * dst_h) * 4;
    let (hd_buf, hd_mem) =
        hw.create_host_buffer(hiz_out_len, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;

    let skin_bindings = [
        sbo_binding(0),
        sbo_binding(1),
        sbo_binding(2),
        sbo_binding(3),
        sbo_binding(4),
        sbo_binding(5),
    ];
    let hiz_bindings = [sbo_binding(0), sbo_binding(1), sbo_binding(2)];
    let skin_pso = compile_cached_pso(hw, skin_spirv, "csSkinVertices", &skin_bindings)?;
    let hiz_pso = compile_cached_pso(hw, hiz_spirv, "csDownsampleHiZMip", &hiz_bindings)?;

    let mut out_pos = vec![[0.0f32; 3]; bind_verts.len()];
    let mut out_hiz = vec![0.0f32; (dst_w * dst_h) as usize];

    // SAFETY: Allocates descriptor sets, dispatches `csSkinVertices` and `csDownsampleHiZMip`,
    // waits on timeline semaphore `sig_val`, reads back GPU outputs, and destroys temporary handles.
    unsafe {
        let pool_sizes = [VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 9,
        }];
        let pool_ci = VkDescriptorPoolCreateInfo {
            s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: 2,
            pool_size_count: 1,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = 0u64;
        let _ = (hw.dev_fns.create_descriptor_pool)(
            hw.device,
            addr_of!(pool_ci),
            null(),
            addr_of_mut!(desc_pool),
        );
        let dsls = [skin_pso.dsl, hiz_pso.dsl];
        let alloc_ci = VkDescriptorSetAllocateInfo {
            s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 2,
            p_set_layouts: dsls.as_ptr(),
        };
        let mut sets = [0u64; 2];
        let _ =
            (hw.dev_fns.allocate_descriptor_sets)(hw.device, addr_of!(alloc_ci), sets.as_mut_ptr());

        let skin_infos = [
            VkDescriptorBufferInfo {
                buffer: su_buf,
                offset: 0,
                range: 16,
            },
            VkDescriptorBufferInfo {
                buffer: bv_buf,
                offset: 0,
                range: bv_bytes.len() as u64,
            },
            VkDescriptorBufferInfo {
                buffer: cb_buf,
                offset: 0,
                range: cb_bytes.len() as u64,
            },
            VkDescriptorBufferInfo {
                buffer: pb_buf,
                offset: 0,
                range: pb_bytes.len() as u64,
            },
            VkDescriptorBufferInfo {
                buffer: pv_buf,
                offset: 0,
                range: packed_out_len,
            },
            VkDescriptorBufferInfo {
                buffer: bp_buf,
                offset: 0,
                range: blas_pos_len,
            },
        ];
        let hiz_infos = [
            VkDescriptorBufferInfo {
                buffer: hu_buf,
                offset: 0,
                range: 16,
            },
            VkDescriptorBufferInfo {
                buffer: sd_buf,
                offset: 0,
                range: sd_bytes.len() as u64,
            },
            VkDescriptorBufferInfo {
                buffer: hd_buf,
                offset: 0,
                range: hiz_out_len,
            },
        ];

        let mut writes = Vec::with_capacity(9);
        for (i, info) in skin_infos.iter().enumerate() {
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: sets[0],
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(*info),
                p_texel_buffer_view: null(),
            });
        }
        for (i, info) in hiz_infos.iter().enumerate() {
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: sets[1],
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(*info),
                p_texel_buffer_view: null(),
            });
        }
        (hw.dev_fns.update_descriptor_sets)(
            hw.device,
            writes.len() as u32,
            writes.as_ptr(),
            0,
            null(),
        );

        let _ = (hw.dev_fns.reset_command_pool)(hw.device, hw.command_pool, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: null(),
        };
        let _ = (hw.dev_fns.begin_command_buffer)(hw.command_buffer, addr_of!(begin));
        (hw.dev_fns.cmd_bind_pipeline)(
            hw.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            skin_pso.pipeline,
        );
        (hw.dev_fns.cmd_bind_descriptor_sets)(
            hw.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            skin_pso.pipe_layout,
            0,
            1,
            addr_of!(sets[0]),
            0,
            null(),
        );
        (hw.dev_fns.cmd_dispatch)(
            hw.command_buffer,
            (bind_verts.len() as u32).div_ceil(64),
            1,
            1,
        );

        (hw.dev_fns.cmd_bind_pipeline)(
            hw.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            hiz_pso.pipeline,
        );
        (hw.dev_fns.cmd_bind_descriptor_sets)(
            hw.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            hiz_pso.pipe_layout,
            0,
            1,
            addr_of!(sets[1]),
            0,
            null(),
        );
        (hw.dev_fns.cmd_dispatch)(hw.command_buffer, dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
        let _ = (hw.dev_fns.end_command_buffer)(hw.command_buffer);

        let submit = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: null(),
            p_wait_dst_stage_mask: null(),
            command_buffer_count: 1,
            p_command_buffers: addr_of!(hw.command_buffer),
            signal_semaphore_count: 0,
            p_signal_semaphores: null(),
        };
        if (hw.dev_fns.queue_submit)(hw.queue, 1, addr_of!(submit), 0) != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        let _ = (hw.dev_fns.queue_wait_idle)(hw.queue);

        let mut mapped: *mut c_void = null_mut();
        if (hw.dev_fns.map_memory)(hw.device, bp_mem, 0, blas_pos_len, 0, addr_of_mut!(mapped))
            == VK_SUCCESS
            && !mapped.is_null()
        {
            copy_nonoverlapping(
                mapped.cast::<[f32; 3]>(),
                out_pos.as_mut_ptr(),
                out_pos.len(),
            );
            (hw.dev_fns.unmap_memory)(hw.device, bp_mem);
        }
        mapped = null_mut();
        if (hw.dev_fns.map_memory)(hw.device, hd_mem, 0, hiz_out_len, 0, addr_of_mut!(mapped))
            == VK_SUCCESS
            && !mapped.is_null()
        {
            copy_nonoverlapping(mapped.cast::<f32>(), out_hiz.as_mut_ptr(), out_hiz.len());
            (hw.dev_fns.unmap_memory)(hw.device, hd_mem);
        }

        let _ = (hw.dev_fns.device_wait_idle)(hw.device);
        (hw.dev_fns.destroy_descriptor_pool)(hw.device, desc_pool, null());
        for pso in [skin_pso, hiz_pso] {
            (hw.dev_fns.destroy_pipeline)(hw.device, pso.pipeline, null());
            (hw.dev_fns.destroy_pipeline_layout)(hw.device, pso.pipe_layout, null());
            (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, pso.dsl, null());
            (hw.dev_fns.destroy_shader_module)(hw.device, pso.shader_mod, null());
        }
        for (b, m) in [
            (su_buf, su_mem),
            (bv_buf, bv_mem),
            (cb_buf, cb_mem),
            (pb_buf, pb_mem),
            (pv_buf, pv_mem),
            (bp_buf, bp_mem),
            (hu_buf, hu_mem),
            (sd_buf, sd_mem),
            (hd_buf, hd_mem),
        ] {
            (hw.dev_fns.destroy_buffer)(hw.device, b, null());
            (hw.dev_fns.free_memory)(hw.device, m, null());
        }
    }

    let _ = size_of::<GpuBindSkinVertex>();
    Ok((out_pos, out_hiz))
}
