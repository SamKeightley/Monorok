use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::{CompressedTextureAsset, CompressedTextureFormat, RhiError};

use crate::vk_hal::imp::{
    VkDeviceMemory, VkExtent3D, VkImage, VkImageCreateInfo, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkPooledAlloc, VulkanHardwareRuntime, STYPE_IMAGE_CREATE_INFO,
    STYPE_IMAGE_MEMORY_BARRIER, STYPE_IMAGE_VIEW_CREATE_INFO, STYPE_MEMORY_ALLOCATE_INFO,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
    VK_FORMAT_BC2_SRGB_BLOCK, VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK,
    VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK,
    VK_FORMAT_BC6H_UFLOAT_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK,
    VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUCCESS,
};
use crate::vk_rt::{VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D};

use super::{resample_rgba8_rect, resample_rgba8_to_tile};

/// Allocates a sparse/empty `VK_IMAGE_VIEW_TYPE_2D_ARRAY` (`VK_FORMAT_R8G8B8A8_UNORM`) of
/// `layer_count` layers (`layer_side × layer_side`, `mip_levels` mips) in `DEVICE_LOCAL` VRAM
/// and transitions all layers/mips to `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`.
#[allow(clippy::too_many_lines)]
pub(crate) fn create_sparse_rgba8_2d_array(
    hw: &VulkanHardwareRuntime,
    layer_side: u32,
    layer_count: u32,
    mip_levels: u32,
) -> Result<(VkImage, VkDeviceMemory, VkImageView), RhiError> {
    const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;
    let side = layer_side.max(4);
    let layers = layer_count.max(1);
    let mips = mip_levels.max(1);

    let img_ci = VkImageCreateInfo {
        s_type: STYPE_IMAGE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        image_type: 1,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: side,
            height: side,
            depth: 1,
        },
        mip_levels: mips,
        array_layers: layers,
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

    // SAFETY: Allocates `2D_ARRAY` `VkImage`, transitions to `SHADER_READ_ONLY_OPTIMAL`, and creates `VkImageView`.
    unsafe {
        if (hw.dev_fns.create_image)(hw.device, addr_of!(img_ci), null(), addr_of_mut!(img))
            != VK_SUCCESS
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        let mut reqs = VkMemoryRequirements::default();
        (hw.dev_fns.get_image_memory_requirements)(hw.device, img, addr_of_mut!(reqs));
        let Some(mem_ty) = hw.find_device_or_host_mem_type(reqs.memory_type_bits) else {
            (hw.dev_fns.destroy_image)(hw.device, img, null());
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
            return Err(RhiError::OutOfDeviceMemory);
        }
        let _ = (hw.dev_fns.bind_image_memory)(hw.device, img, img_mem, 0);

        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: mips,
            base_array_layer: 0,
            layer_count: layers,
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

        if let Err(err) = hw.submit_oneshot(|cmd| {
            (hw.dev_fns.cmd_pipeline_barrier)(
                cmd,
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
        }) {
            (hw.dev_fns.destroy_image)(hw.device, img, null());
            (hw.dev_fns.free_memory)(hw.device, img_mem, null());
            return Err(err);
        }

        let view_ci = VkImageViewCreateInfo {
            s_type: STYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: null(),
            flags: 0,
            image: img,
            view_type: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            components: [0, 0, 0, 0],
            subresource_range: range,
        };
        let _ = (hw.dev_fns.create_image_view)(
            hw.device,
            addr_of!(view_ci),
            null(),
            addr_of_mut!(view),
        );
    }
    Ok((img, img_mem, view))
}

/// Resamples `rgba8` into `layer_side × layer_side` and builds box-filtered mips + `VkBufferImageCopy`
/// regions targeting `layer_index` of a `2D_ARRAY` `VkImage`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_mipmapped_array_layer_stage(
    layer_side: u32,
    mip_levels: u32,
    layer_index: u32,
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
    base_buffer_offset: u64,
) -> (Vec<u8>, Vec<VkBufferImageCopy>) {
    let side = layer_side.max(4);
    let base_layer = resample_rgba8_to_tile(src_w, src_h, rgba8, side);
    let mut mip_chain: Vec<(u32, Vec<u8>)> = vec![(side, base_layer)];
    while (mip_chain.len() as u32) < mip_levels.max(1) {
        let (prev_dim, ref prev_bytes) = mip_chain[mip_chain.len() - 1];
        if prev_dim < 2 || prev_dim % 2 != 0 {
            break;
        }
        let next_dim = prev_dim / 2;
        let mut next = vec![0u8; (next_dim * next_dim * 4) as usize];
        for y in 0..next_dim {
            for x in 0..next_dim {
                let p00 = (((y * 2) * prev_dim + (x * 2)) * 4) as usize;
                let p10 = (((y * 2) * prev_dim + (x * 2 + 1)) * 4) as usize;
                let p01 = (((y * 2 + 1) * prev_dim + (x * 2)) * 4) as usize;
                let p11 = (((y * 2 + 1) * prev_dim + (x * 2 + 1)) * 4) as usize;
                let dst = ((y * next_dim + x) * 4) as usize;
                for c in 0..4usize {
                    let sum = u32::from(prev_bytes[p00 + c])
                        + u32::from(prev_bytes[p10 + c])
                        + u32::from(prev_bytes[p01 + c])
                        + u32::from(prev_bytes[p11 + c]);
                    next[dst + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        mip_chain.push((next_dim, next));
    }

    let total_bytes: usize = mip_chain.iter().map(|(_, b)| b.len()).sum();
    let mut packed_stage = Vec::with_capacity(total_bytes);
    let mut copy_regions = Vec::with_capacity(mip_chain.len());
    for (mip_idx, &(dim, ref bytes)) in mip_chain.iter().enumerate() {
        let offset = base_buffer_offset + packed_stage.len() as u64;
        packed_stage.extend_from_slice(bytes);
        copy_regions.push(VkBufferImageCopy {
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
                width: dim,
                height: dim,
                depth: 1,
            },
        });
    }
    (packed_stage, copy_regions)
}

/// Uploads a rectangular `dst_w × dst_h` `RGBA8` image in-place into an existing 1-mip `VkImage`.
#[allow(clippy::too_many_lines)]
pub(crate) fn update_rgba8_2d_image_in_place(
    hw: &VulkanHardwareRuntime,
    img: VkImage,
    dst_w: u32,
    dst_h: u32,
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
) -> Result<(), RhiError> {
    if img == 0 || dst_w == 0 || dst_h == 0 {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let stage = resample_rgba8_rect(src_w, src_h, rgba8, dst_w, dst_h);
    let range = VkImageSubresourceRange {
        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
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

    hw.stage_and_submit_oneshot(&stage, 16, |cmd, stage_buf, stage_off| {
        let copy_region = VkBufferImageCopy {
            buffer_offset: stage_off,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: VkImageSubresourceLayers {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
            image_extent: VkExtent3D {
                width: dst_w,
                height: dst_h,
                depth: 1,
            },
        };
        // SAFETY: Copies `stage` into `img` and transitions back to `SHADER_READ_ONLY_OPTIMAL`.
        unsafe {
            (hw.dev_fns.cmd_pipeline_barrier)(
                cmd,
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
            (hw.dev_fns.cmd_copy_buffer_to_image)(
                cmd,
                stage_buf,
                img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                addr_of!(copy_region),
            );
            (hw.dev_fns.cmd_pipeline_barrier)(
                cmd,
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
        }
    })
}

fn map_compressed_vk_format(fmt: CompressedTextureFormat) -> u32 {
    match fmt {
        CompressedTextureFormat::Rgba8Unorm => VK_FORMAT_R8G8B8A8_UNORM,
        CompressedTextureFormat::Rgba8Srgb => VK_FORMAT_R8G8B8A8_SRGB,
        CompressedTextureFormat::Bgra8Unorm => VK_FORMAT_B8G8R8A8_UNORM,
        CompressedTextureFormat::Bgra8Srgb => VK_FORMAT_B8G8R8A8_SRGB,
        CompressedTextureFormat::Bc1RgbaUnorm => VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        CompressedTextureFormat::Bc1RgbaSrgb => VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
        CompressedTextureFormat::Bc2Unorm => VK_FORMAT_BC2_UNORM_BLOCK,
        CompressedTextureFormat::Bc2Srgb => VK_FORMAT_BC2_SRGB_BLOCK,
        CompressedTextureFormat::Bc3Unorm => VK_FORMAT_BC3_UNORM_BLOCK,
        CompressedTextureFormat::Bc3Srgb => VK_FORMAT_BC3_SRGB_BLOCK,
        CompressedTextureFormat::Bc4Unorm => VK_FORMAT_BC4_UNORM_BLOCK,
        CompressedTextureFormat::Bc5Unorm => VK_FORMAT_BC5_UNORM_BLOCK,
        CompressedTextureFormat::Bc6hUfloat => VK_FORMAT_BC6H_UFLOAT_BLOCK,
        CompressedTextureFormat::Bc7Unorm => VK_FORMAT_BC7_UNORM_BLOCK,
        CompressedTextureFormat::Bc7Srgb => VK_FORMAT_BC7_SRGB_BLOCK,
    }
}

/// Uploaded bindless 2D texture handles `(VkImage, VkPooledAlloc, VkImageView)`.
pub(crate) type BindlessImageHandle = (VkImage, VkPooledAlloc, VkImageView);

/// Asynchronously uploads a slice of variable-resolution, multi-mip (`BC1`–`BC7`, `RGBA8`, `BGRA8`)
/// 2D bindless textures into `DEVICE_LOCAL` VRAM through the persistent 32 MiB [`crate::vk_common::VkStagingRing`]
/// on the dedicated DMA `transfer_queue` (falling back seamlessly to graphics queue when no separate
/// transfer family exists), returning `(handles, final_transfer_timeline_value)` with ZERO
/// `vkQueueWaitIdle` stalls.
#[allow(clippy::too_many_lines, clippy::if_not_else)]
pub(crate) fn upload_bindless_2d_images_batch_async(
    hw: &VulkanHardwareRuntime,
    assets: &[&CompressedTextureAsset],
) -> Result<(Vec<BindlessImageHandle>, u64), RhiError> {
    const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;
    if assets.is_empty() {
        return Ok((Vec::new(), 0));
    }

    let concurrent_families = [
        hw.queue_family_index,
        hw.transfer_queue_family.unwrap_or(hw.queue_family_index),
    ];
    let use_concurrent = hw.has_dedicated_transfer_family();
    let mut out: Vec<(VkImage, VkPooledAlloc, VkImageView)> = Vec::with_capacity(assets.len());
    let mut cursor = 0usize;
    let mut last_transfer_tl = 0u64;

    while cursor < assets.len() {
        let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
        let mut copy_cmds: Vec<(VkImage, u32, Vec<VkBufferImageCopy>)> = Vec::with_capacity(64);
        let mut batch_handles: Vec<(VkImage, VkPooledAlloc, VkImageView)> = Vec::with_capacity(64);

        while cursor < assets.len() {
            let asset = assets[cursor];
            let use_fallback = asset.mips.is_empty()
                || asset.width == 0
                || asset.height == 0
                || (asset.format.is_block_compressed() && !hw.texture_compression_bc);

            let (base_w, base_h, vk_fmt, valid_mips) = if use_fallback {
                (4u32, 4u32, VK_FORMAT_R8G8B8A8_UNORM, 0usize)
            } else {
                let bw = asset.width;
                let bh = asset.height;
                let mut count = 0usize;
                for (mi, mip) in asset.mips.iter().take(13).enumerate() {
                    let ew = (bw >> mi).max(1);
                    let eh = (bh >> mi).max(1);
                    let ebytes = asset.format.expected_mip_bytes(ew, eh);
                    if mip.width != ew || mip.height != eh || mip.bytes.len() < ebytes {
                        break;
                    }
                    count += 1;
                }
                if count == 0 {
                    (4u32, 4u32, VK_FORMAT_R8G8B8A8_UNORM, 0usize)
                } else {
                    (bw, bh, map_compressed_vk_format(asset.format), count)
                }
            };

            let mip_levels = (valid_mips as u32).max(1);
            let est_img_bytes: usize = if valid_mips == 0 {
                64
            } else {
                (0..valid_mips)
                    .map(|mi| {
                        let ew = (base_w >> mi).max(1);
                        let eh = (base_h >> mi).max(1);
                        asset.format.expected_mip_bytes(ew, eh) + 16
                    })
                    .sum()
            };
            if !copy_cmds.is_empty() && stage_bytes.len() + est_img_bytes > MAX_BATCH_BYTES {
                break;
            }

            let img_ci = VkImageCreateInfo {
                s_type: STYPE_IMAGE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                image_type: 1,
                format: vk_fmt,
                extent: VkExtent3D {
                    width: base_w,
                    height: base_h,
                    depth: 1,
                },
                mip_levels,
                array_layers: 1,
                samples: 1,
                tiling: 0,
                usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                sharing_mode: u32::from(use_concurrent),
                queue_family_index_count: if use_concurrent { 2 } else { 0 },
                p_queue_family_indices: if use_concurrent {
                    concurrent_families.as_ptr()
                } else {
                    null()
                },
                initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let mut img: VkImage = 0;
            let mut mem_alloc = VkPooledAlloc::default();
            let mut view: VkImageView = 0;

            // SAFETY: Allocates pooled `DEVICE_LOCAL` 2D `VkImage` + `VkImageView` for `asset`
            // from 64 MiB slabs so 2,000+ bindless textures never exhaust Vulkan's 4,096 allocation cap.
            let alloc_res: Result<(), RhiError> = unsafe {
                if (hw.dev_fns.create_image)(hw.device, addr_of!(img_ci), null(), addr_of_mut!(img))
                    != VK_SUCCESS
                {
                    Err(RhiError::OutOfDeviceMemory)
                } else {
                    let mut reqs = VkMemoryRequirements::default();
                    (hw.dev_fns.get_image_memory_requirements)(hw.device, img, addr_of_mut!(reqs));
                    if let Some(mem_ty) = hw.find_device_or_host_mem_type(reqs.memory_type_bits) {
                        if let Ok(pooled) = hw.alloc_pooled_memory(reqs, mem_ty, false, false, true)
                        {
                            if (hw.dev_fns.bind_image_memory)(
                                hw.device,
                                img,
                                pooled.memory,
                                pooled.offset,
                            ) == VK_SUCCESS
                            {
                                let view_ci = VkImageViewCreateInfo {
                                    s_type: STYPE_IMAGE_VIEW_CREATE_INFO,
                                    p_next: null(),
                                    flags: 0,
                                    image: img,
                                    view_type: 1,
                                    format: vk_fmt,
                                    components: [0, 0, 0, 0],
                                    subresource_range: VkImageSubresourceRange {
                                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                                        base_mip_level: 0,
                                        level_count: mip_levels,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    },
                                };
                                if (hw.dev_fns.create_image_view)(
                                    hw.device,
                                    addr_of!(view_ci),
                                    null(),
                                    addr_of_mut!(view),
                                ) == VK_SUCCESS
                                    && view != 0
                                {
                                    mem_alloc = pooled;
                                    Ok(())
                                } else {
                                    (hw.dev_fns.destroy_image)(hw.device, img, null());
                                    hw.free_pooled_memory(pooled);
                                    Err(RhiError::BackendInitFailed)
                                }
                            } else {
                                (hw.dev_fns.destroy_image)(hw.device, img, null());
                                hw.free_pooled_memory(pooled);
                                Err(RhiError::OutOfDeviceMemory)
                            }
                        } else {
                            (hw.dev_fns.destroy_image)(hw.device, img, null());
                            Err(RhiError::OutOfDeviceMemory)
                        }
                    } else {
                        (hw.dev_fns.destroy_image)(hw.device, img, null());
                        Err(RhiError::OutOfDeviceMemory)
                    }
                }
            };

            if let Err(err) = alloc_res {
                let _ = hw.wait_transfer_timeline(last_transfer_tl);
                // SAFETY: Cleans up any previously allocated images in the failed batch + `out`.
                unsafe {
                    for (i, m, v) in batch_handles.into_iter().chain(out) {
                        if v != 0 {
                            (hw.dev_fns.destroy_image_view)(hw.device, v, null());
                        }
                        if i != 0 {
                            (hw.dev_fns.destroy_image)(hw.device, i, null());
                        }
                        hw.free_pooled_memory(m);
                    }
                }
                return Err(err);
            }

            let mut regions = Vec::with_capacity(mip_levels as usize);
            if valid_mips == 0 {
                let aligned = (stage_bytes.len() + 15) & !15;
                stage_bytes.resize(aligned, 0);
                stage_bytes.extend_from_slice(&[255u8; 64]);
                regions.push(VkBufferImageCopy {
                    buffer_offset: aligned as u64,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: VkImageSubresourceLayers {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                    image_extent: VkExtent3D {
                        width: 4,
                        height: 4,
                        depth: 1,
                    },
                });
            } else {
                for mi in 0..valid_mips {
                    let ew = (base_w >> mi).max(1);
                    let eh = (base_h >> mi).max(1);
                    let ebytes = asset.format.expected_mip_bytes(ew, eh);
                    let aligned = (stage_bytes.len() + 15) & !15;
                    stage_bytes.resize(aligned, 0);
                    stage_bytes.extend_from_slice(&asset.mips[mi].bytes[..ebytes]);
                    regions.push(VkBufferImageCopy {
                        buffer_offset: aligned as u64,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            mip_level: mi as u32,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        image_extent: VkExtent3D {
                            width: ew,
                            height: eh,
                            depth: 1,
                        },
                    });
                }
            }

            copy_cmds.push((img, mip_levels, regions));
            batch_handles.push((img, mem_alloc, view));
            cursor += 1;
        }

        let to_dst_barriers: Vec<VkImageMemoryBarrier> = copy_cmds
            .iter()
            .map(|&(img, mips, _)| VkImageMemoryBarrier {
                s_type: STYPE_IMAGE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_queue_family_index: u32::MAX,
                dst_queue_family_index: u32::MAX,
                image: img,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: mips,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            })
            .collect();

        let tl_res =
            hw.stage_and_submit_transfer(&stage_bytes, 16, |cmd, stage_buf, stage_off, is_ded| {
                let (dst_stage, dst_access) = if is_ded {
                    (VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0)
                } else {
                    (
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_SHADER_READ_BIT,
                    )
                };
                let to_shader_barriers: Vec<VkImageMemoryBarrier> = copy_cmds
                    .iter()
                    .map(|&(img, mips, _)| VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        dst_access_mask: dst_access,
                        old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: img,
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: 0,
                            level_count: mips,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    })
                    .collect();
                // SAFETY: Records batched `UNDEFINED -> TRANSFER_DST`, `vkCmdCopyBufferToImage`
                // across all images in the batch, and `TRANSFER_DST -> SHADER_READ_ONLY_OPTIMAL`
                // on the dedicated DMA transfer queue (or graphics fallback) with zero `vkQueueWaitIdle`.
                unsafe {
                    (hw.dev_fns.cmd_pipeline_barrier)(
                        cmd,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0,
                        0,
                        null(),
                        0,
                        null(),
                        to_dst_barriers.len() as u32,
                        to_dst_barriers.as_ptr(),
                    );
                    for (img, _, regs) in &mut copy_cmds {
                        if stage_off != 0 {
                            for r in regs.iter_mut() {
                                r.buffer_offset += stage_off;
                            }
                        }
                        (hw.dev_fns.cmd_copy_buffer_to_image)(
                            cmd,
                            stage_buf,
                            *img,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            regs.len() as u32,
                            regs.as_ptr(),
                        );
                    }
                    (hw.dev_fns.cmd_pipeline_barrier)(
                        cmd,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        dst_stage,
                        0,
                        0,
                        null(),
                        0,
                        null(),
                        to_shader_barriers.len() as u32,
                        to_shader_barriers.as_ptr(),
                    );
                }
            });
        match tl_res {
            Ok(tl) => last_transfer_tl = tl,
            Err(err) => {
                let _ = hw.wait_transfer_timeline(last_transfer_tl);
                // SAFETY: Releases batch + previously uploaded images on staging/submit error.
                unsafe {
                    for (i, m, v) in batch_handles.into_iter().chain(out) {
                        if v != 0 {
                            (hw.dev_fns.destroy_image_view)(hw.device, v, null());
                        }
                        if i != 0 {
                            (hw.dev_fns.destroy_image)(hw.device, i, null());
                        }
                        hw.free_pooled_memory(m);
                    }
                }
                return Err(err);
            }
        }

        out.extend(batch_handles);
    }

    Ok((out, last_transfer_tl))
}

/// Uploads a slice of variable-resolution, multi-mip (`BC1`–`BC7`, `RGBA8`, `BGRA8`) 2D bindless
/// textures into `DEVICE_LOCAL` VRAM in bounded `<= 16 MiB` staging ring submissions on
/// `transfer_queue`, waiting only on `transfer_timeline_semaphore` (`0` graphics `vkQueueWaitIdle`!).
pub(crate) fn upload_bindless_2d_images_batch(
    hw: &VulkanHardwareRuntime,
    assets: &[&CompressedTextureAsset],
) -> Result<Vec<(VkImage, VkPooledAlloc, VkImageView)>, RhiError> {
    let (handles, last_tl) = upload_bindless_2d_images_batch_async(hw, assets)?;
    if last_tl > 0 {
        hw.wait_transfer_timeline(last_tl)?;
    }
    Ok(handles)
}
