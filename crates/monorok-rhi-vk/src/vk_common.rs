//! Shared Vulkan 1.3 ray-tracing (`BLAS` build/refit), compute PSO compilation, and mipmapped
//! `RGBA8` PBR/sprite texture atlas infrastructure used by `VulkanRenderer` (`GPU-011`, `REN-H05`, `REN-H06`).

use std::ffi::{c_void, CString};
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{CompressedTextureAsset, CompressedTextureFormat, RhiError};

use crate::vk_hal::imp::{
    VkBuffer, VkCommandBufferBeginInfo, VkComputePipelineCreateInfo, VkDescriptorBufferInfo,
    VkDescriptorImageInfo, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkDeviceMemory, VkExtent3D, VkImage, VkImageCreateInfo,
    VkImageMemoryBarrier, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkPipeline, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkSampler, VkSamplerCreateInfo,
    VkSemaphoreWaitInfo, VkShaderModule, VkShaderModuleCreateInfo, VkSubmitInfo,
    VkTimelineSemaphoreSubmitInfo, VkWriteDescriptorSet, VulkanHardwareRuntime,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_COMPUTE_PIPELINE_CREATE_INFO,
    STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, STYPE_IMAGE_CREATE_INFO, STYPE_IMAGE_MEMORY_BARRIER,
    STYPE_IMAGE_VIEW_CREATE_INFO, STYPE_MEMORY_ALLOCATE_INFO, STYPE_PIPELINE_LAYOUT_CREATE_INFO,
    STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, STYPE_SAMPLER_CREATE_INFO, STYPE_SEMAPHORE_WAIT_INFO,
    STYPE_SHADER_MODULE_CREATE_INFO, STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
    VK_FORMAT_BC2_SRGB_BLOCK, VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK,
    VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK,
    VK_FORMAT_BC6H_UFLOAT_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK,
    VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_SUCCESS,
};
use crate::vk_rt::{
    RtExtensionFns, VkAccelerationStructureKHR, VkAsBuildGeometryInfoKHR, VkAsBuildRangeInfoKHR,
    VkAsBuildSizesInfoKHR, VkAsCreateInfoKHR, VkAsDeviceAddressInfoKHR, VkAsGeometryDataKHR,
    VkAsGeometryKHR, VkAsGeometryTrianglesDataKHR, VkBufferImageCopy, VkImageSubresourceLayers,
    VkOffset3D, STYPE_AS_BUILD_GEOMETRY_INFO_KHR, STYPE_AS_BUILD_SIZES_INFO_KHR,
    STYPE_AS_CREATE_INFO_KHR, STYPE_AS_DEVICE_ADDRESS_INFO_KHR, STYPE_AS_GEOMETRY_KHR,
    STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR, VK_AS_BUILD_TYPE_DEVICE_KHR, VK_AS_TYPE_BOTTOM_LEVEL_KHR,
    VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR, VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR, VK_BUILD_AS_MODE_BUILD_KHR,
    VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR, VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR,
    VK_FORMAT_R32G32B32_SFLOAT, VK_GEOMETRY_OPAQUE_BIT_KHR, VK_GEOMETRY_TYPE_TRIANGLES_KHR,
    VK_INDEX_TYPE_UINT32,
};
use crate::GpuRtMeshAsset;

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

pub(crate) struct PersistentBlasEntry {
    pub(crate) blas: VkAccelerationStructureKHR,
    pub(crate) blas_buf: VkBuffer,
    pub(crate) blas_mem: VkDeviceMemory,
    pub(crate) blas_addr: u64,
    pub(crate) vtx_buf: VkBuffer,
    pub(crate) vtx_mem: VkDeviceMemory,
    pub(crate) vtx_addr: u64,
    pub(crate) idx_buf: VkBuffer,
    pub(crate) idx_mem: VkDeviceMemory,
    pub(crate) idx_addr: u64,
    pub(crate) build_scratch_size: u64,
    pub(crate) update_scratch_size: u64,
    pub(crate) first_vtx: u32,
    pub(crate) first_tri: u32,
    pub(crate) vertex_count: u32,
    pub(crate) prim_count: u32,
    pub(crate) deformable: bool,
    pub(crate) uvs: Vec<[f32; 2]>,
}

pub(crate) struct CachedComputePso {
    pub(crate) shader_mod: VkShaderModule,
    pub(crate) dsl: VkDescriptorSetLayout,
    pub(crate) pipe_layout: VkPipelineLayout,
    pub(crate) pipeline: VkPipeline,
}

pub(crate) fn compile_cached_pso(
    hw: &VulkanHardwareRuntime,
    spirv_bytes: &[u8],
    entry_point: &str,
    bindings: &[VkDescriptorSetLayoutBinding],
) -> Result<CachedComputePso, RhiError> {
    if spirv_bytes.is_empty() || spirv_bytes.len() % 4 != 0 {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let words: Vec<u32> = spirv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let entry_c = CString::new(entry_point).map_err(|_| RhiError::BackendInitFailed)?;

    let sm_ci = VkShaderModuleCreateInfo {
        s_type: STYPE_SHADER_MODULE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        code_size: words.len() * 4,
        p_code: words.as_ptr(),
    };
    let mut shader_mod: VkShaderModule = 0;
    let mut dsl: VkDescriptorSetLayout = 0;
    let mut pipe_layout: VkPipelineLayout = 0;
    let mut pipeline: VkPipeline = 0;

    // SAFETY: Compiles and caches persistent `VkShaderModule` + `VkComputePipeline` on `hw.device`.
    unsafe {
        if (hw.dev_fns.create_shader_module)(
            hw.device,
            addr_of!(sm_ci),
            null(),
            addr_of_mut!(shader_mod),
        ) != VK_SUCCESS
        {
            return Err(RhiError::BackendInitFailed);
        }
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        let _ = (hw.dev_fns.create_descriptor_set_layout)(
            hw.device,
            addr_of!(dsl_ci),
            null(),
            addr_of_mut!(dsl),
        );
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: STYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: addr_of!(dsl),
            push_constant_range_count: 0,
            p_push_constant_ranges: null(),
        };
        let _ = (hw.dev_fns.create_pipeline_layout)(
            hw.device,
            addr_of!(pl_ci),
            null(),
            addr_of_mut!(pipe_layout),
        );
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: STYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry_c.as_ptr(),
                p_specialization_info: null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        if (hw.dev_fns.create_compute_pipelines)(
            hw.device,
            0,
            1,
            addr_of!(cp_ci),
            null(),
            addr_of_mut!(pipeline),
        ) != VK_SUCCESS
            || pipeline == 0
        {
            if pipe_layout != 0 {
                (hw.dev_fns.destroy_pipeline_layout)(hw.device, pipe_layout, null());
            }
            if dsl != 0 {
                (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, dsl, null());
            }
            (hw.dev_fns.destroy_shader_module)(hw.device, shader_mod, null());
            return Err(RhiError::BackendInitFailed);
        }
    }

    Ok(CachedComputePso {
        shader_mod,
        dsl,
        pipe_layout,
        pipeline,
    })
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

pub(crate) struct UnbuiltBlasBuildDesc {
    pub(crate) blas: VkAccelerationStructureKHR,
    pub(crate) vtx_addr: u64,
    pub(crate) idx_addr: u64,
    pub(crate) vertex_count: u32,
    pub(crate) prim_count: u32,
    pub(crate) deformable: bool,
    pub(crate) opaque_geometry: bool,
    pub(crate) scratch_buf: VkBuffer,
    pub(crate) scratch_mem: VkDeviceMemory,
    pub(crate) scratch_aligned_addr: u64,
}

#[allow(clippy::too_many_lines)]
pub(crate) fn prepare_unbuilt_persistent_blas_ex(
    hw: &VulkanHardwareRuntime,
    rt: &RtExtensionFns,
    mesh: &GpuRtMeshAsset,
    deformable: bool,
    opaque_geometry: bool,
    first_vtx: u32,
    first_tri: u32,
) -> Result<(PersistentBlasEntry, UnbuiltBlasBuildDesc), RhiError> {
    if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    // SAFETY: `mesh.positions` and `mesh.indices` are contiguous `#[repr(C)]` POD slices.
    let (vtx_bytes, idx_bytes) = unsafe {
        (
            std::slice::from_raw_parts(
                mesh.positions.as_ptr().cast::<u8>(),
                std::mem::size_of_val(mesh.positions.as_slice()),
            ),
            std::slice::from_raw_parts(
                mesh.indices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(mesh.indices.as_slice()),
            ),
        )
    };
    let vtx_usage = if deformable {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    } else {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
    };
    let (vtx_buf, vtx_mem, vtx_addr) =
        hw.create_bda_buffer(rt, vtx_bytes.len() as u64, vtx_usage, Some(vtx_bytes))?;
    let (idx_buf, idx_mem, idx_addr) = hw.create_bda_buffer(
        rt,
        idx_bytes.len() as u64,
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
        Some(idx_bytes),
    )?;

    let prim_count = (mesh.indices.len() / 3) as u32;
    let geom = VkAsGeometryKHR {
        s_type: STYPE_AS_GEOMETRY_KHR,
        p_next: null(),
        geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        geometry: VkAsGeometryDataKHR {
            triangles: VkAsGeometryTrianglesDataKHR {
                s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                p_next: null(),
                vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                vertex_data: vtx_addr,
                vertex_stride: 12,
                max_vertex: (mesh.positions.len() - 1) as u32,
                index_type: VK_INDEX_TYPE_UINT32,
                index_data: idx_addr,
                transform_data: 0,
            },
        },
        flags: if opaque_geometry {
            VK_GEOMETRY_OPAQUE_BIT_KHR
        } else {
            0
        },
    };
    let build_flags = if deformable {
        VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
    } else {
        VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR
    };
    let build_info = VkAsBuildGeometryInfoKHR {
        s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
        p_next: null(),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        flags: build_flags,
        mode: VK_BUILD_AS_MODE_BUILD_KHR,
        src_as: 0,
        dst_as: 0,
        geometry_count: 1,
        p_geometries: addr_of!(geom),
        pp_geometries: null(),
        scratch_data: 0,
    };
    let mut sizes = VkAsBuildSizesInfoKHR {
        s_type: STYPE_AS_BUILD_SIZES_INFO_KHR,
        p_next: null_mut(),
        acceleration_structure_size: 0,
        update_scratch_size: 0,
        build_scratch_size: 0,
    };
    // SAFETY: Queries BLAS storage + build/update scratch sizes on `hw.device`.
    unsafe {
        (rt.get_build_sizes)(
            hw.device,
            VK_AS_BUILD_TYPE_DEVICE_KHR,
            addr_of!(build_info),
            addr_of!(prim_count),
            addr_of_mut!(sizes),
        );
    }

    let (blas_buf, blas_mem, _) = hw.create_bda_buffer(
        rt,
        sizes.acceleration_structure_size.max(256),
        VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
        None,
    )?;
    let as_ci = VkAsCreateInfoKHR {
        s_type: STYPE_AS_CREATE_INFO_KHR,
        p_next: null(),
        create_flags: 0,
        buffer: blas_buf,
        offset: 0,
        size: sizes.acceleration_structure_size.max(256),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        device_address: 0,
    };
    let mut blas: VkAccelerationStructureKHR = 0;
    // SAFETY: Creates `VkAccelerationStructureKHR` handle without submitting or stalling `hw.queue`.
    unsafe {
        if (rt.create_as)(hw.device, addr_of!(as_ci), null(), addr_of_mut!(blas)) != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
    }
    let (scratch_buf, scratch_mem, scratch_raw) = hw.create_bda_buffer(
        rt,
        sizes.build_scratch_size.max(256) + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        None,
    )?;
    let addr_info = VkAsDeviceAddressInfoKHR {
        s_type: STYPE_AS_DEVICE_ADDRESS_INFO_KHR,
        p_next: null(),
        acceleration_structure: blas,
    };
    // SAFETY: Queries GPU virtual address of newly created `BLAS` handle.
    let blas_addr = unsafe { (rt.get_as_addr)(hw.device, addr_of!(addr_info)) };
    let uvs: Vec<[f32; 2]> = (0..mesh.positions.len())
        .map(|i| mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]))
        .collect();

    Ok((
        PersistentBlasEntry {
            blas,
            blas_buf,
            blas_mem,
            blas_addr,
            vtx_buf,
            vtx_mem,
            vtx_addr,
            idx_buf,
            idx_mem,
            idx_addr,
            build_scratch_size: sizes.build_scratch_size.max(256),
            update_scratch_size: sizes.update_scratch_size.max(256),
            first_vtx,
            first_tri,
            vertex_count: mesh.positions.len() as u32,
            prim_count,
            deformable,
            uvs,
        },
        UnbuiltBlasBuildDesc {
            blas,
            vtx_addr,
            idx_addr,
            vertex_count: mesh.positions.len() as u32,
            prim_count,
            deformable,
            opaque_geometry,
            scratch_buf,
            scratch_mem,
            scratch_aligned_addr: (scratch_raw + 255) & !255,
        },
    ))
}

#[allow(dead_code, clippy::too_many_lines)]
pub(crate) fn build_persistent_blas_ex(
    hw: &VulkanHardwareRuntime,
    rt: &RtExtensionFns,
    mesh: &GpuRtMeshAsset,
    deformable: bool,
    opaque_geometry: bool,
    first_vtx: u32,
    first_tri: u32,
) -> Result<PersistentBlasEntry, RhiError> {
    if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    // SAFETY: `mesh.positions` and `mesh.indices` are contiguous `#[repr(C)]` POD slices.
    let (vtx_bytes, idx_bytes) = unsafe {
        (
            std::slice::from_raw_parts(
                mesh.positions.as_ptr().cast::<u8>(),
                std::mem::size_of_val(mesh.positions.as_slice()),
            ),
            std::slice::from_raw_parts(
                mesh.indices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(mesh.indices.as_slice()),
            ),
        )
    };
    let vtx_usage = if deformable {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    } else {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
    };
    let (vtx_buf, vtx_mem, vtx_addr) =
        hw.create_bda_buffer(rt, vtx_bytes.len() as u64, vtx_usage, Some(vtx_bytes))?;
    let (idx_buf, idx_mem, idx_addr) = hw.create_bda_buffer(
        rt,
        idx_bytes.len() as u64,
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
        Some(idx_bytes),
    )?;

    let prim_count = (mesh.indices.len() / 3) as u32;
    let geom = VkAsGeometryKHR {
        s_type: STYPE_AS_GEOMETRY_KHR,
        p_next: null(),
        geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        geometry: VkAsGeometryDataKHR {
            triangles: VkAsGeometryTrianglesDataKHR {
                s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                p_next: null(),
                vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                vertex_data: vtx_addr,
                vertex_stride: 12,
                max_vertex: (mesh.positions.len() - 1) as u32,
                index_type: VK_INDEX_TYPE_UINT32,
                index_data: idx_addr,
                transform_data: 0,
            },
        },
        flags: if opaque_geometry {
            VK_GEOMETRY_OPAQUE_BIT_KHR
        } else {
            0
        },
    };
    let build_flags = if deformable {
        VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
    } else {
        VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR
    };
    let mut build_info = VkAsBuildGeometryInfoKHR {
        s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
        p_next: null(),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        flags: build_flags,
        mode: VK_BUILD_AS_MODE_BUILD_KHR,
        src_as: 0,
        dst_as: 0,
        geometry_count: 1,
        p_geometries: addr_of!(geom),
        pp_geometries: null(),
        scratch_data: 0,
    };
    let mut sizes = VkAsBuildSizesInfoKHR {
        s_type: STYPE_AS_BUILD_SIZES_INFO_KHR,
        p_next: null_mut(),
        acceleration_structure_size: 0,
        update_scratch_size: 0,
        build_scratch_size: 0,
    };
    // SAFETY: Queries BLAS storage + build/update scratch sizes.
    unsafe {
        (rt.get_build_sizes)(
            hw.device,
            VK_AS_BUILD_TYPE_DEVICE_KHR,
            addr_of!(build_info),
            addr_of!(prim_count),
            addr_of_mut!(sizes),
        );
    }

    let (blas_buf, blas_mem, _) = hw.create_bda_buffer(
        rt,
        sizes.acceleration_structure_size.max(256),
        VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
        None,
    )?;
    let as_ci = VkAsCreateInfoKHR {
        s_type: STYPE_AS_CREATE_INFO_KHR,
        p_next: null(),
        create_flags: 0,
        buffer: blas_buf,
        offset: 0,
        size: sizes.acceleration_structure_size.max(256),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        device_address: 0,
    };
    let mut blas: VkAccelerationStructureKHR = 0;
    // SAFETY: Creates persistent `BLAS` and executes GPU BVH build.
    unsafe {
        if (rt.create_as)(hw.device, addr_of!(as_ci), null(), addr_of_mut!(blas)) != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        let (scratch_buf, scratch_mem, scratch_raw) = hw.create_bda_buffer(
            rt,
            sizes.build_scratch_size.max(256) + 256,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
        )?;
        build_info.dst_as = blas;
        build_info.scratch_data = (scratch_raw + 255) & !255;
        let range = VkAsBuildRangeInfoKHR {
            primitive_count: prim_count,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };
        let range_ptr: *const VkAsBuildRangeInfoKHR = addr_of!(range);

        let _ = (hw.dev_fns.reset_command_pool)(hw.device, hw.command_pool, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: null(),
        };
        let _ = (hw.dev_fns.begin_command_buffer)(hw.command_buffer, addr_of!(begin));
        (rt.cmd_build_as)(
            hw.command_buffer,
            1,
            addr_of!(build_info),
            addr_of!(range_ptr),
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
        (hw.dev_fns.destroy_buffer)(hw.device, scratch_buf, null());
        (hw.dev_fns.free_memory)(hw.device, scratch_mem, null());
    }

    let addr_info = VkAsDeviceAddressInfoKHR {
        s_type: STYPE_AS_DEVICE_ADDRESS_INFO_KHR,
        p_next: null(),
        acceleration_structure: blas,
    };
    // SAFETY: Queries GPU virtual address of built BLAS.
    let blas_addr = unsafe { (rt.get_as_addr)(hw.device, addr_of!(addr_info)) };

    let uvs: Vec<[f32; 2]> = (0..mesh.positions.len())
        .map(|i| mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]))
        .collect();

    Ok(PersistentBlasEntry {
        blas,
        blas_buf,
        blas_mem,
        blas_addr,
        vtx_buf,
        vtx_mem,
        vtx_addr,
        idx_buf,
        idx_mem,
        idx_addr,
        build_scratch_size: sizes.build_scratch_size.max(256),
        update_scratch_size: sizes.update_scratch_size.max(256),
        first_vtx,
        first_tri,
        vertex_count: mesh.positions.len() as u32,
        prim_count,
        deformable,
        uvs,
    })
}

/// Executes `shaders/ui_msdf_composite.slang` (`csCompositeUiAndMsdf`) on the live Vulkan 1.3 GPU,
/// compositing rounded/bordered UI quads and 3-channel MSDF vector glyphs onto `target_rgba8`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn execute_gpu_ui_msdf_pass_impl(
    hw_arc: &Arc<Mutex<VulkanHardwareRuntime>>,
    spirv_bytes: &[u8],
    entry_point: &str,
    width: u32,
    height: u32,
    atlas_w: u32,
    atlas_h: u32,
    atlas_rgba8: &[u8],
    uniforms_bytes: &[u8],
    quads_bytes: &[u8],
    glyphs_bytes: &[u8],
    target_rgba8: &mut [u8],
) -> Result<(), RhiError> {
    let pixel_count = width.saturating_mul(height);
    let target_len = (pixel_count as usize) * 4;
    if pixel_count == 0 || uniforms_bytes.len() < 16 || target_rgba8.len() < target_len {
        return Err(RhiError::InvalidDescriptorSlot);
    }

    let bindings = [
        VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 2,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 3,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 4,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 5,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
    ];

    let mut guard = hw_arc.lock().map_err(|_| RhiError::BackendInitFailed)?;
    let pso = compile_cached_pso(&guard, spirv_bytes, entry_point, &bindings)?;
    let (atlas_img, atlas_mem, atlas_view, atlas_sampler) =
        upload_rgba8_sampled_atlas(&guard, atlas_w, atlas_h, atlas_rgba8)?;

    let dummy64 = [0u8; 64];
    let q_slice = if quads_bytes.is_empty() {
        &dummy64[..]
    } else {
        quads_bytes
    };
    let g_slice = if glyphs_bytes.is_empty() {
        &dummy64[..]
    } else {
        glyphs_bytes
    };

    let (u_buf, u_mem) = guard.create_host_buffer(
        uniforms_bytes.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(uniforms_bytes),
    )?;
    let (q_buf, q_mem) = guard.create_host_buffer(
        q_slice.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(q_slice),
    )?;
    let (g_buf, g_mem) = guard.create_host_buffer(
        g_slice.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(g_slice),
    )?;
    let (t_buf, t_mem) = guard.create_host_buffer(
        target_len as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(&target_rgba8[..target_len]),
    )?;

    let sig_val = guard.last_signaled_timeline + 1;
    guard.last_signaled_timeline = sig_val;

    // SAFETY: Allocates descriptor set, binds storage buffers + MSDF atlas + sampler, dispatches
    // `csCompositeUiAndMsdf`, synchronizes via timeline semaphore, reads back `target_rgba8`, and cleans up.
    unsafe {
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 4,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
            },
        ];
        let pool_ci = VkDescriptorPoolCreateInfo {
            s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = 0u64;
        let _ = (guard.dev_fns.create_descriptor_pool)(
            guard.device,
            addr_of!(pool_ci),
            null(),
            addr_of_mut!(desc_pool),
        );
        let mut desc_set = 0u64;
        let alloc_ci = VkDescriptorSetAllocateInfo {
            s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: addr_of!(pso.dsl),
        };
        let _ = (guard.dev_fns.allocate_descriptor_sets)(
            guard.device,
            addr_of!(alloc_ci),
            addr_of_mut!(desc_set),
        );

        let b_u = VkDescriptorBufferInfo {
            buffer: u_buf,
            offset: 0,
            range: uniforms_bytes.len() as u64,
        };
        let b_q = VkDescriptorBufferInfo {
            buffer: q_buf,
            offset: 0,
            range: q_slice.len() as u64,
        };
        let b_g = VkDescriptorBufferInfo {
            buffer: g_buf,
            offset: 0,
            range: g_slice.len() as u64,
        };
        let b_t = VkDescriptorBufferInfo {
            buffer: t_buf,
            offset: 0,
            range: target_len as u64,
        };
        let img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_info = VkDescriptorImageInfo {
            sampler: atlas_sampler,
            image_view: 0,
            image_layout: 0,
        };

        let writes = [
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(b_u),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(b_q),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(b_g),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 4,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: addr_of!(samp_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 5,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(b_t),
                p_texel_buffer_view: null(),
            },
        ];
        (guard.dev_fns.update_descriptor_sets)(
            guard.device,
            writes.len() as u32,
            writes.as_ptr(),
            0,
            null(),
        );

        let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: null(),
        };
        let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
        (guard.dev_fns.cmd_bind_pipeline)(
            guard.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pso.pipeline,
        );
        (guard.dev_fns.cmd_bind_descriptor_sets)(
            guard.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pso.pipe_layout,
            0,
            1,
            addr_of!(desc_set),
            0,
            null(),
        );
        (guard.dev_fns.cmd_dispatch)(guard.command_buffer, pixel_count.div_ceil(64), 1, 1);
        let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);

        let tl_submit = VkTimelineSemaphoreSubmitInfo {
            s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_value_count: 0,
            p_wait_semaphore_values: null(),
            signal_semaphore_value_count: 1,
            p_signal_semaphore_values: addr_of!(sig_val),
        };
        let submit = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: addr_of!(tl_submit).cast::<c_void>(),
            wait_semaphore_count: 0,
            p_wait_semaphores: null(),
            p_wait_dst_stage_mask: null(),
            command_buffer_count: 1,
            p_command_buffers: addr_of!(guard.command_buffer),
            signal_semaphore_count: 1,
            p_signal_semaphores: addr_of!(guard.timeline_semaphore),
        };
        let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
        let wait = VkSemaphoreWaitInfo {
            s_type: STYPE_SEMAPHORE_WAIT_INFO,
            p_next: null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: addr_of!(guard.timeline_semaphore),
            p_values: addr_of!(sig_val),
        };
        let _ = (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 2_000_000_000);

        let mut mapped: *mut c_void = null_mut();
        if (guard.dev_fns.map_memory)(
            guard.device,
            t_mem,
            0,
            target_len as u64,
            0,
            addr_of_mut!(mapped),
        ) == VK_SUCCESS
            && !mapped.is_null()
        {
            copy_nonoverlapping(mapped.cast::<u8>(), target_rgba8.as_mut_ptr(), target_len);
            (guard.dev_fns.unmap_memory)(guard.device, t_mem);
        }

        let _ = (guard.dev_fns.device_wait_idle)(guard.device);
        (guard.dev_fns.destroy_descriptor_pool)(guard.device, desc_pool, null());
        (guard.dev_fns.destroy_pipeline)(guard.device, pso.pipeline, null());
        (guard.dev_fns.destroy_pipeline_layout)(guard.device, pso.pipe_layout, null());
        (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, pso.dsl, null());
        (guard.dev_fns.destroy_shader_module)(guard.device, pso.shader_mod, null());
        (guard.dev_fns.destroy_sampler)(guard.device, atlas_sampler, null());
        (guard.dev_fns.destroy_image_view)(guard.device, atlas_view, null());
        (guard.dev_fns.destroy_image)(guard.device, atlas_img, null());
        (guard.dev_fns.free_memory)(guard.device, atlas_mem, null());
        for (b, m) in [
            (u_buf, u_mem),
            (q_buf, q_mem),
            (g_buf, g_mem),
            (t_buf, t_mem),
        ] {
            (guard.dev_fns.destroy_buffer)(guard.device, b, null());
            (guard.dev_fns.free_memory)(guard.device, m, null());
        }
    }
    drop(guard);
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
) -> Result<Vec<(VkImage, VkDeviceMemory, VkImageView)>, RhiError> {
    const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;
    if assets.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(assets.len());
    let mut cursor = 0usize;

    while cursor < assets.len() {
        let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
        let mut copy_cmds: Vec<(VkImage, u32, Vec<VkBufferImageCopy>)> = Vec::with_capacity(64);
        let mut batch_handles: Vec<(VkImage, VkDeviceMemory, VkImageView)> = Vec::with_capacity(64);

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
            let mut mem: VkDeviceMemory = 0;
            let mut view: VkImageView = 0;

            // SAFETY: Allocates `DEVICE_LOCAL` 2D `VkImage` + `VkImageView` for `asset`.
            let alloc_res: Result<(), RhiError> = unsafe {
                if (hw.dev_fns.create_image)(hw.device, addr_of!(img_ci), null(), addr_of_mut!(img))
                    != VK_SUCCESS
                {
                    Err(RhiError::OutOfDeviceMemory)
                } else {
                    let mut reqs = VkMemoryRequirements::default();
                    (hw.dev_fns.get_image_memory_requirements)(hw.device, img, addr_of_mut!(reqs));
                    if let Some(mem_ty) = hw.find_device_or_host_mem_type(reqs.memory_type_bits) {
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
                            addr_of_mut!(mem),
                        ) == VK_SUCCESS
                        {
                            let _ = (hw.dev_fns.bind_image_memory)(hw.device, img, mem, 0);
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
                                Ok(())
                            } else {
                                (hw.dev_fns.destroy_image)(hw.device, img, null());
                                (hw.dev_fns.free_memory)(hw.device, mem, null());
                                Err(RhiError::BackendInitFailed)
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
                        if m != 0 {
                            (hw.dev_fns.free_memory)(hw.device, m, null());
                        }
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
            batch_handles.push((img, mem, view));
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
                    if m != 0 {
                        (hw.dev_fns.free_memory)(hw.device, m, null());
                    }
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
