//! Vulkan 1.3 texture atlas packing (`PbrAtlasPacker`) and 2D/mipmapped/sparse/2D-array/bindless
//! texture upload & in-place tile update helpers (`REN-M03`, `REN-H06`, `AST-003`).

use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::{CompressedTextureAsset, CompressedTextureFormat, RhiError};

use crate::vk_hal::imp::{
    VkCommandBufferBeginInfo, VkDeviceMemory, VkExtent3D, VkImage, VkImageCreateInfo,
    VkImageMemoryBarrier, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkPooledAlloc, VkSampler, VkSamplerCreateInfo,
    VkSubmitInfo, VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_IMAGE_CREATE_INFO,
    STYPE_IMAGE_MEMORY_BARRIER, STYPE_IMAGE_VIEW_CREATE_INFO, STYPE_MEMORY_ALLOCATE_INFO,
    STYPE_SAMPLER_CREATE_INFO, STYPE_SUBMIT_INFO, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
    VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK, VK_FORMAT_BC2_UNORM_BLOCK,
    VK_FORMAT_BC3_SRGB_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC4_UNORM_BLOCK,
    VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC6H_UFLOAT_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK,
    VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUCCESS,
};
use crate::vk_rt::{
    VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
};

/// Synthesizes a `64x64` 4-quadrant procedural `RGBA8` PBR texture atlas:
/// - Tile `0` `(0,0)`: Warm beveled stone albedo
/// - Tile `1` `(1,0)`: Tangent-space normal map `(nx, ny, nz)`
/// - Tile `2` `(0,1)`: Metallic-roughness map `(G = roughness, B = metallic)`
/// - Tile `3` `(1,1)`: Brushed gold trim albedo
#[must_use]
pub fn build_default_pbr_atlas_rgba8() -> (u32, u32, Vec<u8>) {
    let (w, h) = (64u32, 64u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) as usize) * 4;
            let tx = x % 32;
            let ty = y % 32;
            let tile = (u32::from(y >= 32) << 1) | u32::from(x >= 32);
            match tile {
                0 => {
                    let mortar = tx <= 1 || ty <= 1 || ty == 16;
                    let c = if mortar {
                        [110, 108, 104]
                    } else {
                        [218, 206, 188]
                    };
                    rgba[idx..idx + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
                }
                1 => {
                    let nx = if tx == 2 {
                        92
                    } else if tx == 30 {
                        164
                    } else {
                        128
                    };
                    let ny = if ty == 2 {
                        92
                    } else if ty == 30 {
                        164
                    } else {
                        128
                    };
                    rgba[idx..idx + 4].copy_from_slice(&[nx, ny, 245, 255]);
                }
                2 => {
                    let rough = if (tx + ty) % 8 < 4 { 110 } else { 155 };
                    rgba[idx..idx + 4].copy_from_slice(&[255, rough, 128, 255]);
                }
                _ => {
                    let streak = ((tx * 5 + ty) % 16) as u8;
                    rgba[idx..idx + 4].copy_from_slice(&[240 - streak, 198 - streak / 2, 96, 255]);
                }
            }
        }
    }
    (w, h, rgba)
}

/// Dynamic `N×N` `RGBA8` PBR & 2D sprite texture atlas packer scaling automatically to `2x2`, `4x4`,
/// `8x8`, or `16x16` (`256` textures) at configurable `tile_px` resolution (`32x32` default or
/// `256x256` high-res via [`Self::new_high_res_256`]) for `VulkanRenderer`.
#[derive(Clone, Debug)]
pub struct PbrAtlasPacker {
    tile_px: u32,
    tiles: Vec<Vec<u8>>,
}

impl Default for PbrAtlasPacker {
    fn default() -> Self {
        Self::new_with_defaults()
    }
}

impl PbrAtlasPacker {
    pub const TILE_WHITE_ALBEDO: u32 = 4;
    pub const TILE_FLAT_NORMAL: u32 = 5;
    pub const TILE_NEUTRAL_MR: u32 = 6;

    #[must_use]
    pub fn new_with_defaults() -> Self {
        Self::with_tile_size(32)
    }

    /// Creates a crisp `256×256`-per-tile PBR & sprite texture atlas packer (`REN-M03`, `REN-H06`).
    #[must_use]
    pub fn new_high_res_256() -> Self {
        Self::with_tile_size(256)
    }

    /// Creates a dynamic atlas packer where every tile has `tile_px × tile_px` resolution (`16..=1024`).
    #[must_use]
    pub fn with_tile_size(tile_px: u32) -> Self {
        let tp = tile_px.clamp(16, 1024);
        let px_len = (tp as usize) * (tp as usize) * 4;
        let (_, _, base64) = build_default_pbr_atlas_rgba8();
        let mut tiles = Vec::with_capacity(8);

        for quadrant in 0..4usize {
            let ox = (quadrant & 1) * 32;
            let oy = (quadrant >> 1) * 32;
            let mut src32 = [0u8; 32 * 32 * 4];
            for y in 0..32usize {
                for x in 0..32usize {
                    let src = ((oy + y) * 64 + (ox + x)) * 4;
                    let dst = (y * 32 + x) * 4;
                    src32[dst..dst + 4].copy_from_slice(&base64[src..src + 4]);
                }
            }
            tiles.push(resample_rgba8_to_tile(32, 32, &src32, tp));
        }
        tiles.push(vec![255u8; px_len]);
        let mut flat_n = vec![0u8; px_len];
        let mut neut_mr = vec![0u8; px_len];
        for px in 0..((tp as usize) * (tp as usize)) {
            flat_n[px * 4..px * 4 + 4].copy_from_slice(&[128, 128, 255, 255]);
            neut_mr[px * 4..px * 4 + 4].copy_from_slice(&[255, 128, 128, 255]);
        }
        tiles.push(flat_n);
        tiles.push(neut_mr);
        Self { tile_px: tp, tiles }
    }

    #[must_use]
    pub const fn tile_px(&self) -> u32 {
        self.tile_px
    }

    #[must_use]
    pub fn tile_count(&self) -> u32 {
        self.tiles.len() as u32
    }

    #[must_use]
    pub fn tiles(&self) -> &[Vec<u8>] {
        &self.tiles
    }

    /// Bilinearly resamples an arbitrary `src_w × src_h` `RGBA8` image into a `tile_px × tile_px`
    /// atlas tile and returns its `tile_index`.
    pub fn add_rgba8_texture(&mut self, src_w: u32, src_h: u32, rgba8: &[u8]) -> u32 {
        let w = src_w.max(1) as usize;
        let h = src_h.max(1) as usize;
        if rgba8.len() < w * h * 4 {
            return Self::TILE_WHITE_ALBEDO;
        }
        let idx = self.tiles.len() as u32;
        self.tiles
            .push(resample_rgba8_to_tile(src_w, src_h, rgba8, self.tile_px));
        idx
    }

    /// Packs all registered tiles into a square `(grid_dim * tile_px) × (grid_dim * tile_px)` `RGBA8` atlas.
    #[must_use]
    pub fn build_atlas_rgba8(&self) -> (u32, u32, Vec<u8>) {
        let mut grid_dim = 2u32;
        while (grid_dim * grid_dim) < (self.tiles.len() as u32) {
            grid_dim *= 2;
        }
        let tp = self.tile_px as usize;
        let side = (grid_dim as usize) * tp;
        let mut out = vec![0u8; side * side * 4];
        for (i, tile) in self.tiles.iter().enumerate() {
            let tx = (i as u32) % grid_dim;
            let ty = (i as u32) / grid_dim;
            let ox = (tx as usize) * tp;
            let oy = (ty as usize) * tp;
            for y in 0..tp {
                let dst_row = ((oy + y) * side + ox) * 4;
                let src_row = y * tp * 4;
                out[dst_row..dst_row + tp * 4].copy_from_slice(&tile[src_row..src_row + tp * 4]);
            }
        }
        (side as u32, side as u32, out)
    }
}

pub(crate) fn resample_rgba8_to_tile(
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
    tile_px: u32,
) -> Vec<u8> {
    let w = src_w.max(1) as usize;
    let h = src_h.max(1) as usize;
    let tp = tile_px.max(1) as usize;
    if w == tp && h == tp && rgba8.len() >= tp * tp * 4 {
        return rgba8[..tp * tp * 4].to_vec();
    }
    let mut tile = vec![255u8; tp * tp * 4];
    let inv_tp = 1.0 / (tp as f32);
    for ty in 0..tp {
        let v = ((ty as f32) + 0.5) * inv_tp * (h as f32) - 0.5;
        let y0 = (v.floor().max(0.0) as usize).min(h - 1);
        let y1 = (y0 + 1).min(h - 1);
        let fy = (v - (y0 as f32)).clamp(0.0, 1.0);
        for tx in 0..tp {
            let u = ((tx as f32) + 0.5) * inv_tp * (w as f32) - 0.5;
            let x0 = (u.floor().max(0.0) as usize).min(w - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fx = (u - (x0 as f32)).clamp(0.0, 1.0);
            let dst = (ty * tp + tx) * 4;
            for c in 0..4usize {
                let c00 = f32::from(rgba8[(y0 * w + x0) * 4 + c]);
                let c10 = f32::from(rgba8[(y0 * w + x1) * 4 + c]);
                let c01 = f32::from(rgba8[(y1 * w + x0) * 4 + c]);
                let c11 = f32::from(rgba8[(y1 * w + x1) * 4 + c]);
                let top = c00 + (c10 - c00) * fx;
                let bot = c01 + (c11 - c01) * fx;
                tile[dst + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    tile
}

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

    let (stage_buf, stage_mem) = hw.create_host_buffer(
        expected_bytes as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        Some(&atlas_rgba8[..expected_bytes]),
    )?;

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

    // SAFETY: Allocates optimal 2D `VkImage`, uploads staging texels, transitions to `SHADER_READ_ONLY_OPTIMAL`,
    // and creates `VkImageView` + bilinear `VkSampler`.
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
        let copy_region = VkBufferImageCopy {
            buffer_offset: 0,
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
            1,
            addr_of!(copy_region),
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

    let (stage_buf, stage_mem) = hw.create_host_buffer(
        packed_stage.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        Some(&packed_stage),
    )?;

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

    // SAFETY: Creates multi-mip `DEVICE_LOCAL` 2D `VkImage`, uploads all mip levels in one transfer,
    // transitions to `SHADER_READ_ONLY_OPTIMAL`, and creates trilinear `VkSampler`.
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
            copy_regions.len() as u32,
            copy_regions.as_ptr(),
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
    const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;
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
        } else {
            let mut tile_cursor = 0usize;
            let mut first_batch = true;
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
                let Ok((stage_buf, stage_mem)) = hw.create_host_buffer(
                    batch_stage.len().max(16) as u64,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    Some(&batch_stage),
                ) else {
                    (hw.dev_fns.destroy_image)(hw.device, img, null());
                    (hw.dev_fns.free_memory)(hw.device, img_mem, null());
                    return Err(RhiError::OutOfDeviceMemory);
                };

                let _ = (hw.dev_fns.reset_command_pool)(hw.device, hw.command_pool, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ = (hw.dev_fns.begin_command_buffer)(hw.command_buffer, addr_of!(begin));
                if first_batch {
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
                    first_batch = false;
                }
                if !batch_regions.is_empty() {
                    (hw.dev_fns.cmd_copy_buffer_to_image)(
                        hw.command_buffer,
                        stage_buf,
                        img,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        batch_regions.len() as u32,
                        batch_regions.as_ptr(),
                    );
                }
                if is_last {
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
                }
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
    let (packed_stage, copy_regions) = pack_mipmapped_atlas_tile_stage(
        atlas_w, atlas_h, tile_px, mip_levels, tile_index, src_w, src_h, rgba8, 0,
    )?;

    let (stage_buf, stage_mem) = hw.create_host_buffer(
        packed_stage.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        Some(&packed_stage),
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

    // SAFETY: Submits sub-rectangle mipmap transfer into `atlas_img` and restores `SHADER_READ_ONLY_OPTIMAL`.
    unsafe {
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
            hw.command_buffer,
            stage_buf,
            atlas_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            copy_regions.len() as u32,
            copy_regions.as_ptr(),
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
    }
    Ok(())
}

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

/// Resamples a rectangular `src_w × src_h` `RGBA8` image into `dst_w × dst_h` (preserving `6×1`
/// cubemap strip face boundaries when `dst_w == dst_h * 6` and `src_w == src_h * 6`).
pub(crate) fn resample_rgba8_rect(
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    if sw == dw && sh == dh && rgba8.len() >= dw * dh * 4 {
        return rgba8[..dw * dh * 4].to_vec();
    }
    if rgba8.len() < sw * sh * 4 {
        return vec![255u8; dw * dh * 4];
    }
    let mut out = vec![255u8; dw * dh * 4];
    let is_cube_strip = dw == dh * 6 && sw == sh * 6;
    for dy in 0..dh {
        let v = ((dy as f32) + 0.5) / (dh as f32) * (sh as f32) - 0.5;
        let y0 = (v.floor().max(0.0) as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (v - (y0 as f32)).clamp(0.0, 1.0);
        for dx in 0..dw {
            let (x0, x1, fx) = if is_cube_strip {
                let face = dx / dh;
                let local_dx = dx % dh;
                let u = ((local_dx as f32) + 0.5) / (dh as f32) * (sh as f32) - 0.5;
                let lx0 = (u.floor().max(0.0) as usize).min(sh - 1);
                let lx1 = (lx0 + 1).min(sh - 1);
                (
                    face * sh + lx0,
                    face * sh + lx1,
                    (u - (lx0 as f32)).clamp(0.0, 1.0),
                )
            } else {
                let u = ((dx as f32) + 0.5) / (dw as f32) * (sw as f32) - 0.5;
                let gx0 = (u.floor().max(0.0) as usize).min(sw - 1);
                let gx1 = (gx0 + 1).min(sw - 1);
                (gx0, gx1, (u - (gx0 as f32)).clamp(0.0, 1.0))
            };
            let dst = (dy * dw + dx) * 4;
            for c in 0..4usize {
                let c00 = f32::from(rgba8[(y0 * sw + x0) * 4 + c]);
                let c10 = f32::from(rgba8[(y0 * sw + x1) * 4 + c]);
                let c01 = f32::from(rgba8[(y1 * sw + x0) * 4 + c]);
                let c11 = f32::from(rgba8[(y1 * sw + x1) * 4 + c]);
                let top = c00 + (c10 - c00) * fx;
                let bot = c01 + (c11 - c01) * fx;
                out[dst + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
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
    let (stage_buf, stage_mem) = hw.create_host_buffer(
        stage.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        Some(&stage),
    )?;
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
    let copy_region = VkBufferImageCopy {
        buffer_offset: 0,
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

    // SAFETY: Copies `stage` into `img` and transitions back to `SHADER_READ_ONLY_OPTIMAL`.
    unsafe {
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
            hw.command_buffer,
            stage_buf,
            img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            addr_of!(copy_region),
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
    }
    Ok(())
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

/// Uploads a slice of variable-resolution, multi-mip (`BC1`–`BC7`, `RGBA8`, `BGRA8`) 2D bindless
/// textures into `DEVICE_LOCAL` VRAM in bounded `<= 32 MiB` staging submissions.
#[allow(clippy::too_many_lines, clippy::if_not_else)]
pub(crate) fn upload_bindless_2d_images_batch(
    hw: &VulkanHardwareRuntime,
    assets: &[&CompressedTextureAsset],
) -> Result<Vec<(VkImage, VkPooledAlloc, VkImageView)>, RhiError> {
    const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;
    if assets.is_empty() {
        return Ok(Vec::new());
    }

    let mut out: Vec<(VkImage, VkPooledAlloc, VkImageView)> = Vec::with_capacity(assets.len());
    let mut cursor = 0usize;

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
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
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

        let Ok((stage_buf, stage_mem)) = hw.create_host_buffer(
            stage_bytes.len().max(16) as u64,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(&stage_bytes),
        ) else {
            // SAFETY: Releases batch + previously uploaded images on staging OOM.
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
            return Err(RhiError::OutOfDeviceMemory);
        };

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
        let to_shader_barriers: Vec<VkImageMemoryBarrier> = copy_cmds
            .iter()
            .map(|&(img, mips, _)| VkImageMemoryBarrier {
                s_type: STYPE_IMAGE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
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

        // SAFETY: Records batched `UNDEFINED -> TRANSFER_DST`, `vkCmdCopyBufferToImage` across all
        // images in the batch, and `TRANSFER_DST -> SHADER_READ_ONLY_OPTIMAL` in one DMA submission.
        unsafe {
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
                to_dst_barriers.len() as u32,
                to_dst_barriers.as_ptr(),
            );
            for (img, _, regs) in &copy_cmds {
                (hw.dev_fns.cmd_copy_buffer_to_image)(
                    hw.command_buffer,
                    stage_buf,
                    *img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    regs.len() as u32,
                    regs.as_ptr(),
                );
            }
            (hw.dev_fns.cmd_pipeline_barrier)(
                hw.command_buffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                null(),
                0,
                null(),
                to_shader_barriers.len() as u32,
                to_shader_barriers.as_ptr(),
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
        }

        out.extend(batch_handles);
    }

    Ok(out)
}
