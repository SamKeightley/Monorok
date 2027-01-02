use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    VkDeviceMemory, VkExtent3D, VkImage, VkImageCreateInfo, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkSampler, VkSamplerCreateInfo, VulkanHardwareRuntime,
    STYPE_IMAGE_CREATE_INFO, STYPE_IMAGE_MEMORY_BARRIER, STYPE_IMAGE_VIEW_CREATE_INFO,
    STYPE_MEMORY_ALLOCATE_INFO, STYPE_SAMPLER_CREATE_INFO, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUCCESS,
};
use crate::vk_rt::{VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D};

use super::resample_rgba8_to_tile;

#[allow(clippy::too_many_lines)]
pub(crate) fn upload_rgba8_sampled_atlas(
    hw: &VulkanHardwareRuntime,
    atlas_w: u32,
    atlas_h: u32,
    atlas_rgba8: &[u8],
) -> Result<(VkImage, VkDeviceMemory, VkImageView, VkSampler), RhiError> {
    let expected_bytes = (atlas_w as usize) * (atlas_h as usize) * 4;
    if atlas_w == 0 || atlas_h == 0 || atlas_rgba8.len() < expected_bytes {
        return Err(RhiError::InvalidDescriptorSlot);
    }

    let img_ci = VkImageCreateInfo {
        s_type: STYPE_IMAGE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        image_type: 1,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: atlas_w,
            height: atlas_h,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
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

    // SAFETY: Allocates optimal 2D `VkImage`, uploads staging texels via persistent staging ring,
    // transitions to `SHADER_READ_ONLY_OPTIMAL`, and creates `VkImageView` + bilinear `VkSampler`.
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
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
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

        if let Err(err) = hw.stage_and_submit_oneshot(
            &atlas_rgba8[..expected_bytes],
            16,
            |cmd, stage_buf, stage_off| {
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
                        width: atlas_w,
                        height: atlas_h,
                        depth: 1,
                    },
                };
                (hw.dev_fns.cmd_pipeline_barrier)(
                    cmd,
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
            },
        ) {
            (hw.dev_fns.destroy_image)(hw.device, img, null());
            (hw.dev_fns.free_memory)(hw.device, img_mem, null());
            return Err(err);
        }

        let view_ci = VkImageViewCreateInfo {
            s_type: STYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: null(),
            flags: 0,
            image: img,
            view_type: 1,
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
            max_lod: 0.0,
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

    Ok((img, img_mem, view, sampler))
}

/// Uploads a multi-mip (`2×2` box-filtered up to `5` mip levels without crossing power-of-two
/// `tile_px` tile boundaries!) `VkImage` + trilinear `VkSampler` for ray-cone mipmapped PBR sampling.
#[allow(clippy::too_many_lines)]
pub(crate) fn upload_mipmapped_rgba8_sampled_atlas(
    hw: &VulkanHardwareRuntime,
    atlas_w: u32,
    atlas_h: u32,
    tile_px: u32,
    atlas_rgba8: &[u8],
) -> Result<(VkImage, VkDeviceMemory, VkImageView, VkSampler, u32), RhiError> {
    let base_bytes = (atlas_w as usize) * (atlas_h as usize) * 4;
    if atlas_w == 0 || atlas_h == 0 || atlas_rgba8.len() < base_bytes {
        return Err(RhiError::InvalidDescriptorSlot);
    }

    let mut mip_blobs: Vec<(u32, u32, Vec<u8>)> =
        vec![(atlas_w, atlas_h, atlas_rgba8[..base_bytes].to_vec())];
    let mut cur_tile = tile_px.max(16);
    while mip_blobs.len() < 5 && cur_tile >= 32 {
        let (pw, ph, ref prev) = mip_blobs[mip_blobs.len() - 1];
        if pw < 2 || ph < 2 || pw % 2 != 0 || ph % 2 != 0 {
            break;
        }
        let nw = pw / 2;
        let nh = ph / 2;
        let mut next = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            for x in 0..nw {
                let p00 = (((y * 2) * pw + (x * 2)) * 4) as usize;
                let p10 = (((y * 2) * pw + (x * 2 + 1)) * 4) as usize;
                let p01 = (((y * 2 + 1) * pw + (x * 2)) * 4) as usize;
                let p11 = (((y * 2 + 1) * pw + (x * 2 + 1)) * 4) as usize;
                let dst = ((y * nw + x) * 4) as usize;
                for c in 0..4usize {
                    let sum = u32::from(prev[p00 + c])
                        + u32::from(prev[p10 + c])
                        + u32::from(prev[p01 + c])
                        + u32::from(prev[p11 + c]);
                    next[dst + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        mip_blobs.push((nw, nh, next));
        cur_tile /= 2;
    }

    let mip_levels = mip_blobs.len() as u32;
    let total_stage_bytes: usize = mip_blobs.iter().map(|(_, _, b)| b.len()).sum();
    let mut packed_stage = Vec::with_capacity(total_stage_bytes);
    let mut copy_regions = Vec::with_capacity(mip_blobs.len());
    for (mip_idx, &(mw, mh, ref bytes)) in mip_blobs.iter().enumerate() {
        let offset = packed_stage.len() as u64;
        packed_stage.extend_from_slice(bytes);
        copy_regions.push(VkBufferImageCopy {
            buffer_offset: offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: VkImageSubresourceLayers {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                mip_level: mip_idx as u32,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
            image_extent: VkExtent3D {
                width: mw,
                height: mh,
                depth: 1,
            },
        });
    }

    let img_ci = VkImageCreateInfo {
        s_type: STYPE_IMAGE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        image_type: 1,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: atlas_w,
            height: atlas_h,
            depth: 1,
        },
        mip_levels,
        array_layers: 1,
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

    // SAFETY: Creates multi-mip `DEVICE_LOCAL` 2D `VkImage`, uploads all mip levels via persistent
    // staging ring, transitions to `SHADER_READ_ONLY_OPTIMAL`, and creates trilinear `VkSampler`.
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
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 1,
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

        if let Err(err) =
            hw.stage_and_submit_oneshot(&packed_stage, 16, |cmd, stage_buf, stage_off| {
                if stage_off != 0 {
                    for reg in &mut copy_regions {
                        reg.buffer_offset += stage_off;
                    }
                }
                (hw.dev_fns.cmd_pipeline_barrier)(
                    cmd,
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
                    cmd,
                    stage_buf,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    copy_regions.len() as u32,
                    copy_regions.as_ptr(),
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
            })
        {
            (hw.dev_fns.destroy_image)(hw.device, img, null());
            (hw.dev_fns.free_memory)(hw.device, img_mem, null());
            return Err(err);
        }

        let view_ci = VkImageViewCreateInfo {
            s_type: STYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: null(),
            flags: 0,
            image: img,
            view_type: 1,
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
            anisotropy_enable: u32::from(hw.sampler_anisotropy),
            max_anisotropy: if hw.sampler_anisotropy { 16.0 } else { 1.0 },
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 14.0,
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

    Ok((img, img_mem, view, sampler, mip_levels))
}

/// Allocates a sparse `atlas_w × atlas_h` (`mip_levels`) `DEVICE_LOCAL` 2D `VkImage` and uploads
/// ONLY `initial_tiles` (`0..initial_tiles.len()`) in bounded `<= 32 MiB` staging batches without
/// ever allocating a full `268 MiB` `8192×8192` CPU `RGBA8` sheet!
#[allow(clippy::too_many_lines)]
pub(crate) fn upload_sparse_tiled_rgba8_atlas(
    hw: &VulkanHardwareRuntime,
    atlas_w: u32,
    atlas_h: u32,
    tile_px: u32,
    requested_mips: u32,
    initial_tiles: &[Vec<u8>],
) -> Result<(VkImage, VkDeviceMemory, VkImageView, VkSampler, u32), RhiError> {
    const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;
    if atlas_w == 0 || atlas_h == 0 {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let safe_tile = tile_px.max(16);
    let mut max_mips = 1u32;
    let mut cur_tile = safe_tile;
    let mut mw = atlas_w;
    let mut mh = atlas_h;
    while max_mips < requested_mips.clamp(1, 5)
        && cur_tile >= 32
        && mw >= 2
        && mh >= 2
        && mw % 2 == 0
        && mh % 2 == 0
    {
        max_mips += 1;
        cur_tile /= 2;
        mw /= 2;
        mh /= 2;
    }
    let mip_levels = max_mips;

    let concurrent_families = [
        hw.queue_family_index,
        hw.transfer_queue_family.unwrap_or(hw.queue_family_index),
    ];
    let use_concurrent = hw.has_dedicated_transfer_family();
    let img_ci = VkImageCreateInfo {
        s_type: STYPE_IMAGE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        image_type: 1,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: atlas_w,
            height: atlas_h,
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
    let mut img_mem: VkDeviceMemory = 0;
    let mut view: VkImageView = 0;
    let mut sampler: VkSampler = 0;

    // SAFETY: Allocates `DEVICE_LOCAL` 2D `VkImage`, transitions all mip levels to `TRANSFER_DST_OPTIMAL`,
    // uploads populated tiles in bounded staging chunks, transitions to `SHADER_READ_ONLY_OPTIMAL`,
    // and creates `VkImageView` + `VkSampler`.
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
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 1,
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

        let max_tiles = ((atlas_w / safe_tile) * (atlas_h / safe_tile)) as usize;
        let capped_tiles = &initial_tiles[..initial_tiles.len().min(max_tiles)];

        if capped_tiles.is_empty() {
            if let Err(err) = hw.submit_oneshot(|cmd| {
                (hw.dev_fns.cmd_pipeline_barrier)(
                    cmd,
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
            }) {
                (hw.dev_fns.destroy_image)(hw.device, img, null());
                (hw.dev_fns.free_memory)(hw.device, img_mem, null());
                return Err(err);
            }
        } else {
            let mut tile_cursor = 0usize;
            let mut first_batch = true;
            let mut last_transfer_tl = 0u64;
            while tile_cursor < capped_tiles.len() {
                let mut batch_stage: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
                let mut batch_regions: Vec<VkBufferImageCopy> = Vec::with_capacity(128);
                while tile_cursor < capped_tiles.len() {
                    let aligned_off = (batch_stage.len() + 15) & !15;
                    let tile_bytes = &capped_tiles[tile_cursor];
                    let Ok((packed, regions)) = pack_mipmapped_atlas_tile_stage(
                        atlas_w,
                        atlas_h,
                        safe_tile,
                        mip_levels,
                        tile_cursor as u32,
                        safe_tile,
                        safe_tile,
                        tile_bytes,
                        aligned_off as u64,
                    ) else {
                        tile_cursor += 1;
                        continue;
                    };
                    if !batch_regions.is_empty() && aligned_off + packed.len() > MAX_BATCH_BYTES {
                        break;
                    }
                    batch_stage.resize(aligned_off, 0);
                    batch_stage.extend_from_slice(&packed);
                    batch_regions.extend(regions);
                    tile_cursor += 1;
                }
                let is_last = tile_cursor >= capped_tiles.len();
                let do_first = first_batch;
                first_batch = false;
                let tl_res = hw.stage_and_submit_transfer(
                    &batch_stage,
                    16,
                    |cmd, stage_buf, stage_off, is_ded| {
                        if stage_off != 0 {
                            for reg in &mut batch_regions {
                                reg.buffer_offset += stage_off;
                            }
                        }
                        if do_first {
                            (hw.dev_fns.cmd_pipeline_barrier)(
                                cmd,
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
                        }
                        if !batch_regions.is_empty() {
                            (hw.dev_fns.cmd_copy_buffer_to_image)(
                                cmd,
                                stage_buf,
                                img,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                batch_regions.len() as u32,
                                batch_regions.as_ptr(),
                            );
                        }
                        if is_last {
                            let (dst_stage, dst_access) = if is_ded {
                                (VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0)
                            } else {
                                (
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_ACCESS_SHADER_READ_BIT,
                                )
                            };
                            let final_barrier = VkImageMemoryBarrier {
                                dst_access_mask: dst_access,
                                ..to_shader
                            };
                            (hw.dev_fns.cmd_pipeline_barrier)(
                                cmd,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                dst_stage,
                                0,
                                0,
                                null(),
                                0,
                                null(),
                                1,
                                addr_of!(final_barrier),
                            );
                        }
                    },
                );
                match tl_res {
                    Ok(tl) => last_transfer_tl = tl,
                    Err(err) => {
                        let _ = hw.wait_transfer_timeline(last_transfer_tl);
                        (hw.dev_fns.destroy_image)(hw.device, img, null());
                        (hw.dev_fns.free_memory)(hw.device, img_mem, null());
                        return Err(err);
                    }
                }
            }
            if let Err(err) = hw.wait_transfer_timeline(last_transfer_tl) {
                (hw.dev_fns.destroy_image)(hw.device, img, null());
                (hw.dev_fns.free_memory)(hw.device, img_mem, null());
                return Err(err);
            }
        }

        let view_ci = VkImageViewCreateInfo {
            s_type: STYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: null(),
            flags: 0,
            image: img,
            view_type: 1,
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
            anisotropy_enable: u32::from(hw.sampler_anisotropy),
            max_anisotropy: if hw.sampler_anisotropy { 16.0 } else { 1.0 },
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 14.0,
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

    Ok((img, img_mem, view, sampler, mip_levels))
}

/// Resamples `rgba8` into a `tile_px × tile_px` tile and generates its box-filtered mip chain
/// together with `VkBufferImageCopy` sub-regions starting at `base_buffer_offset`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_mipmapped_atlas_tile_stage(
    atlas_w: u32,
    atlas_h: u32,
    tile_px: u32,
    mip_levels: u32,
    tile_index: u32,
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
    base_buffer_offset: u64,
) -> Result<(Vec<u8>, Vec<VkBufferImageCopy>), RhiError> {
    let safe_tile = tile_px.max(16);
    let grid_dim = (atlas_w / safe_tile).max(1);
    let tx = tile_index % grid_dim;
    let ty = tile_index / grid_dim;
    if ty >= (atlas_h / safe_tile).max(1) {
        return Err(RhiError::InvalidDescriptorSlot);
    }

    let base_tile = resample_rgba8_to_tile(src_w, src_h, rgba8, safe_tile);
    let mut mip_tiles: Vec<(u32, Vec<u8>)> = vec![(safe_tile, base_tile)];
    while (mip_tiles.len() as u32) < mip_levels.max(1) {
        let (prev_dim, ref prev_bytes) = mip_tiles[mip_tiles.len() - 1];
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
        mip_tiles.push((next_dim, next));
    }

    let total_bytes: usize = mip_tiles.iter().map(|(_, b)| b.len()).sum();
    let mut packed_stage = Vec::with_capacity(total_bytes);
    let mut copy_regions = Vec::with_capacity(mip_tiles.len());
    for (mip_idx, &(dim, ref bytes)) in mip_tiles.iter().enumerate() {
        let offset = base_buffer_offset + packed_stage.len() as u64;
        packed_stage.extend_from_slice(bytes);
        copy_regions.push(VkBufferImageCopy {
            buffer_offset: offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: VkImageSubresourceLayers {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                mip_level: mip_idx as u32,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: VkOffset3D {
                x: (tx * dim) as i32,
                y: (ty * dim) as i32,
                z: 0,
            },
            image_extent: VkExtent3D {
                width: dim,
                height: dim,
                depth: 1,
            },
        });
    }
    Ok((packed_stage, copy_regions))
}

/// Updates a single `tile_index` inside an existing multi-mip `atlas_img` in place without
/// rebuilding `BLAS`es or resetting temporal GI history.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn update_mipmapped_rgba8_atlas_tile(
    hw: &VulkanHardwareRuntime,
    atlas_img: VkImage,
    atlas_w: u32,
    atlas_h: u32,
    tile_px: u32,
    mip_levels: u32,
    tile_index: u32,
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
) -> Result<(), RhiError> {
    if atlas_img == 0 {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let (packed_stage, mut copy_regions) = pack_mipmapped_atlas_tile_stage(
        atlas_w, atlas_h, tile_px, mip_levels, tile_index, src_w, src_h, rgba8, 0,
    )?;

    let range = VkImageSubresourceRange {
        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
        base_mip_level: 0,
        level_count: mip_levels.max(1),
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
        image: atlas_img,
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
        image: atlas_img,
        subresource_range: range,
    };

    hw.stage_and_submit_oneshot(&packed_stage, 16, |cmd, stage_buf, stage_off| {
        if stage_off != 0 {
            for reg in &mut copy_regions {
                reg.buffer_offset += stage_off;
            }
        }
        // SAFETY: Submits sub-rectangle mipmap transfer into `atlas_img` and restores `SHADER_READ_ONLY_OPTIMAL`.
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
                atlas_img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                copy_regions.len() as u32,
                copy_regions.as_ptr(),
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
