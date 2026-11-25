//! Persistent GPU Ray-Tracing Scene (`VulkanPersistentRtScene`), GPU `VkImage` + `VkSampler`
//! PBR texture atlas binding, fast deformable `BLAS` refits (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`),
//! cached compute PSOs (`GPU-011`), and single-submission chained multi-pass GPU compute execution
//! (`Primary Textured PBR RT -> SVGF Spatial Denoise + Temporal YCoCg + Bloom + AgX`).

use std::ffi::{c_void, CString};
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    VkBuffer, VkCommandBufferBeginInfo, VkComputePipelineCreateInfo, VkDescriptorBufferInfo,
    VkDescriptorImageInfo, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkDeviceMemory, VkExtent3D, VkImage, VkImageCreateInfo,
    VkImageMemoryBarrier, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkMemoryAllocateInfo, VkMemoryBarrier, VkMemoryRequirements, VkPipeline, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkSampler, VkSamplerCreateInfo,
    VkSemaphoreWaitInfo, VkShaderModule, VkShaderModuleCreateInfo, VkSubmitInfo,
    VkTimelineSemaphoreSubmitInfo, VkWriteDescriptorSet, VulkanHardwareRuntime,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_COMPUTE_PIPELINE_CREATE_INFO,
    STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, STYPE_IMAGE_CREATE_INFO, STYPE_IMAGE_MEMORY_BARRIER,
    STYPE_IMAGE_VIEW_CREATE_INFO, STYPE_MEMORY_ALLOCATE_INFO, STYPE_MEMORY_BARRIER,
    STYPE_PIPELINE_LAYOUT_CREATE_INFO, STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    STYPE_SAMPLER_CREATE_INFO, STYPE_SEMAPHORE_WAIT_INFO, STYPE_SHADER_MODULE_CREATE_INFO,
    STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, STYPE_WRITE_DESCRIPTOR_SET,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_SUCCESS,
};
use crate::vk_rt::{
    inverse_transpose_3x3_rows, GpuRtInstanceMeta, GpuRtPackedVertex, RtExtensionFns,
    VkAccelerationStructureKHR, VkAsBuildGeometryInfoKHR, VkAsBuildRangeInfoKHR,
    VkAsBuildSizesInfoKHR, VkAsCreateInfoKHR, VkAsDeviceAddressInfoKHR, VkAsGeometryDataKHR,
    VkAsGeometryInstancesDataKHR, VkAsGeometryKHR, VkAsGeometryTrianglesDataKHR, VkAsInstanceKHR,
    VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D, VkWriteDescriptorSetAsKHR,
    STYPE_AS_BUILD_GEOMETRY_INFO_KHR, STYPE_AS_BUILD_SIZES_INFO_KHR, STYPE_AS_CREATE_INFO_KHR,
    STYPE_AS_DEVICE_ADDRESS_INFO_KHR, STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR, STYPE_AS_GEOMETRY_KHR,
    STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR, STYPE_WRITE_DESC_SET_AS_KHR, VK_AS_BUILD_TYPE_DEVICE_KHR,
    VK_AS_TYPE_BOTTOM_LEVEL_KHR, VK_AS_TYPE_TOP_LEVEL_KHR,
    VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR, VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR, VK_BUILD_AS_MODE_BUILD_KHR,
    VK_BUILD_AS_MODE_UPDATE_KHR, VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
    VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    VK_FORMAT_R32G32B32_SFLOAT, VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
    VK_GEOMETRY_OPAQUE_BIT_KHR, VK_GEOMETRY_TYPE_INSTANCES_KHR, VK_GEOMETRY_TYPE_TRIANGLES_KHR,
    VK_INDEX_TYPE_UINT32,
};
use crate::{GpuFullscreenRtView, GpuRtMeshAsset, GpuRtMeshInstance};

/// 64-byte `#[repr(C, align(16))]` textured metallic-roughness PBR material matching
/// `struct GpuRtTexturedMaterial` in `shaders/solari_pbr_post_chain.slang` (`SHD-004`, `REN-H06`).
/// Set `alpha_cutoff > 0.0` (e.g. `0.5`) to enable hardware `RayQuery` alpha-cutout primary/shadow/GI testing.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuRtTexturedMaterial {
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub uv_scale: f32,
    pub albedo_tile: u32,
    pub normal_tile: u32,
    pub mr_tile: u32,
    pub alpha_cutoff: f32,
    pub pad0: [u32; 2],
}

const _: () = assert!(size_of::<GpuRtTexturedMaterial>() == 64);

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
                    // Beveled stone tangent-space normal map centered around `(128, 128, 255)`.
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
/// `256x256` high-res via [`Self::new_high_res_256`]) for `VulkanPersistentRtScene` & `VulkanAaaaPipeline`.
///
/// Pre-seeds:
/// - Tiles `0..=3`: Procedural stone/normal/MR/gold tiles synthesized at `tile_px × tile_px`
/// - Tile `4`: Neutral pure-white `RGBA(255, 255, 255, 255)` albedo
/// - Tile `5`: Flat tangent-space normal `RGBA(128, 128, 255, 255)`
/// - Tile `6`: Neutral metallic-roughness `RGBA(255, 128, 128, 255)`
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

        // Resample the 4 built-in procedural quadrants cleanly to `tp × tp`.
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

fn resample_rgba8_to_tile(src_w: u32, src_h: u32, rgba8: &[u8], tile_px: u32) -> Vec<u8> {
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

/// Persistent GPU ray-tracing scene retaining `BLAS`es, `VkImage` + `VkSampler` PBR textures,
/// compiled `VkComputePipeline`s, and GPU temporal history across frames (`REN-H05`, `GPU-011`).
pub struct VulkanPersistentRtScene {
    hw: Arc<Mutex<VulkanHardwareRuntime>>,
    width: u32,
    height: u32,
    blas_entries: Vec<PersistentBlasEntry>,
    verts_buf: VkBuffer,
    verts_mem: VkDeviceMemory,
    verts_size: u64,
    tris_buf: VkBuffer,
    tris_mem: VkDeviceMemory,
    tris_size: u64,
    mats_buf: VkBuffer,
    mats_mem: VkDeviceMemory,
    mats_size: u64,
    noisy_hdr_buf: VkBuffer,
    noisy_hdr_mem: VkDeviceMemory,
    noisy_hdr_size: u64,
    history_hdr_buf: VkBuffer,
    history_hdr_mem: VkDeviceMemory,
    history_hdr_size: u64,
    final_rgba_buf: VkBuffer,
    final_rgba_mem: VkDeviceMemory,
    final_rgba_size: u64,
    atlas_img: VkImage,
    atlas_mem: VkDeviceMemory,
    atlas_view: VkImageView,
    atlas_sampler: VkSampler,
    rt_pso: CachedComputePso,
    post_pso: CachedComputePso,
    timeline_counter: u64,
    frames_rendered: u64,
    blas_refits_executed: u64,
}

impl std::fmt::Debug for VulkanPersistentRtScene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanPersistentRtScene")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("persistent_blas_count", &self.blas_entries.len())
            .field("frames_rendered", &self.frames_rendered)
            .field("blas_refits_executed", &self.blas_refits_executed)
            .finish_non_exhaustive()
    }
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
        image_type: 1, // VK_IMAGE_TYPE_2D
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: atlas_w,
            height: atlas_h,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: 1, // VK_SAMPLE_COUNT_1_BIT
        tiling: 0,  // VK_IMAGE_TILING_OPTIMAL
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
            view_type: 1, // VK_IMAGE_VIEW_TYPE_2D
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
            mag_filter: 1, // VK_FILTER_LINEAR
            min_filter: 1, // VK_FILTER_LINEAR
            mipmap_mode: 1,
            address_mode_u: 0, // VK_SAMPLER_ADDRESS_MODE_REPEAT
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

    // Generate `2×2` box-filtered mip chain stopping while per-tile size remains `>= 16 px`
    // so adjacent tiles never bleed across grid boundaries.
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
            mipmap_mode: 1, // VK_SAMPLER_MIPMAP_MODE_LINEAR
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

    Ok((img, img_mem, view, sampler, mip_levels))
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
    let safe_tile = tile_px.max(16);
    let grid_dim = (atlas_w / safe_tile).max(1);
    let tx = tile_index % grid_dim;
    let ty = tile_index / grid_dim;
    if atlas_img == 0 || ty >= (atlas_h / safe_tile).max(1) {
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

pub(crate) fn build_persistent_blas(
    hw: &VulkanHardwareRuntime,
    rt: &RtExtensionFns,
    mesh: &GpuRtMeshAsset,
    deformable: bool,
    first_vtx: u32,
    first_tri: u32,
) -> Result<PersistentBlasEntry, RhiError> {
    build_persistent_blas_ex(hw, rt, mesh, deformable, false, first_vtx, first_tri)
}

#[allow(clippy::too_many_lines)]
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
    let (vtx_buf, vtx_mem, vtx_addr) = hw.create_bda_buffer(
        rt,
        vtx_bytes.len() as u64,
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
        Some(vtx_bytes),
    )?;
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
        update_scratch_size: sizes.update_scratch_size.max(256),
        first_vtx,
        first_tri,
        vertex_count: mesh.positions.len() as u32,
        prim_count,
        deformable,
        uvs,
    })
}

impl VulkanPersistentRtScene {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn create(
        hw: Arc<Mutex<VulkanHardwareRuntime>>,
        rt_spirv: &[u8],
        rt_entry: &str,
        post_spirv: &[u8],
        post_entry: &str,
        width: u32,
        height: u32,
        meshes: &[GpuRtMeshAsset],
        deformable_flags: &[bool],
        materials: &[GpuRtTexturedMaterial],
        atlas_w: u32,
        atlas_h: u32,
        atlas_rgba8: &[u8],
    ) -> Result<Self, RhiError> {
        let pixel_count = width.saturating_mul(height);
        if pixel_count == 0 || meshes.is_empty() || materials.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        let mut packed_vertices: Vec<GpuRtPackedVertex> = Vec::new();
        let mut packed_triangles: Vec<[u32; 4]> = Vec::new();
        let mut blas_entries = Vec::with_capacity(meshes.len());

        for (mi, mesh) in meshes.iter().enumerate() {
            let first_vtx = packed_vertices.len() as u32;
            let first_tri = packed_triangles.len() as u32;
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                packed_vertices.push(GpuRtPackedVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                });
            }
            for tri in mesh.indices.chunks_exact(3) {
                packed_triangles.push([
                    first_vtx + tri[0],
                    first_vtx + tri[1],
                    first_vtx + tri[2],
                    0,
                ]);
            }
            let deformable = deformable_flags.get(mi).copied().unwrap_or(false);
            blas_entries.push(build_persistent_blas(
                &guard, &rt, mesh, deformable, first_vtx, first_tri,
            )?);
        }

        // SAFETY: Contiguous `#[repr(C, align(16))]` POD slices uploaded once to persistent SSBOs.
        let (verts_bytes, tris_bytes, mats_bytes) = unsafe {
            (
                std::slice::from_raw_parts(
                    packed_vertices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_vertices.as_slice()),
                ),
                std::slice::from_raw_parts(
                    packed_triangles.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_triangles.as_slice()),
                ),
                std::slice::from_raw_parts(
                    materials.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(materials),
                ),
            )
        };

        let verts_size = verts_bytes.len() as u64;
        let tris_size = tris_bytes.len() as u64;
        let mats_size = mats_bytes.len() as u64;
        let (verts_buf, verts_mem) = guard.create_host_buffer(
            verts_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(verts_bytes),
        )?;
        let (tris_buf, tris_mem) = guard.create_host_buffer(
            tris_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(tris_bytes),
        )?;
        let (mats_buf, mats_mem) = guard.create_host_buffer(
            mats_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(mats_bytes),
        )?;

        let noisy_hdr_size = u64::from(pixel_count) * 32;
        let history_hdr_size = u64::from(pixel_count) * 16;
        let final_rgba_size = u64::from(pixel_count) * 4;
        let zero_hist = vec![0u8; history_hdr_size as usize];
        let (noisy_hdr_buf, noisy_hdr_mem) =
            guard.create_host_buffer(noisy_hdr_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;
        let (history_hdr_buf, history_hdr_mem) = guard.create_host_buffer(
            history_hdr_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(&zero_hist),
        )?;
        let (final_rgba_buf, final_rgba_mem) =
            guard.create_host_buffer(final_rgba_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;

        let (atlas_img, atlas_mem, atlas_view, atlas_sampler) =
            upload_rgba8_sampled_atlas(&guard, atlas_w, atlas_h, atlas_rgba8)?;

        let rt_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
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
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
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
            VkDescriptorSetLayoutBinding {
                binding: 6,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 7,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 8,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];
        let post_bindings = [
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
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];

        let rt_pso = compile_cached_pso(&guard, rt_spirv, rt_entry, &rt_bindings)?;
        let post_pso = compile_cached_pso(&guard, post_spirv, post_entry, &post_bindings)?;
        drop(guard);

        Ok(Self {
            hw,
            width,
            height,
            blas_entries,
            verts_buf,
            verts_mem,
            verts_size,
            tris_buf,
            tris_mem,
            tris_size,
            mats_buf,
            mats_mem,
            mats_size,
            noisy_hdr_buf,
            noisy_hdr_mem,
            noisy_hdr_size,
            history_hdr_buf,
            history_hdr_mem,
            history_hdr_size,
            final_rgba_buf,
            final_rgba_mem,
            final_rgba_size,
            atlas_img,
            atlas_mem,
            atlas_view,
            atlas_sampler,
            rt_pso,
            post_pso,
            timeline_counter: 10_000,
            frames_rendered: 0,
            blas_refits_executed: 0,
        })
    }

    #[must_use]
    pub const fn frames_rendered(&self) -> u64 {
        self.frames_rendered
    }

    #[must_use]
    pub const fn blas_refits_executed(&self) -> u64 {
        self.blas_refits_executed
    }

    #[must_use]
    pub fn persistent_blas_count(&self) -> usize {
        self.blas_entries.len()
    }

    /// Executes an in-place hardware `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit on
    /// a deformable/skinned `BLAS` without reallocating BVH storage (`REN-H05`, `ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is out of bounds, not marked deformable, or vertex count differs.
    #[allow(clippy::too_many_lines)]
    pub fn refit_deformable_blas(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable || new_positions.len() != entry.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        let mut updated_packed = Vec::with_capacity(new_positions.len());
        for (i, &pos) in new_positions.iter().enumerate() {
            let nrm = new_normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            let uv = entry.uvs[i];
            updated_packed.push(GpuRtPackedVertex {
                position: pos,
                u: uv[0],
                normal: nrm,
                v: uv[1],
            });
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        // SAFETY: Updates persistent BDA vertex buffer + packed shading SSBO slice, then records
        // an in-place `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` BVH refit on `guard.queue`.
        unsafe {
            let vtx_byte_len = std::mem::size_of_val(new_positions);
            let mut mapped_vtx: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(
                guard.device,
                entry.vtx_mem,
                0,
                vtx_byte_len as u64,
                0,
                addr_of_mut!(mapped_vtx),
            ) == VK_SUCCESS
                && !mapped_vtx.is_null()
            {
                copy_nonoverlapping(
                    new_positions.as_ptr().cast::<u8>(),
                    mapped_vtx.cast::<u8>(),
                    vtx_byte_len,
                );
                (guard.dev_fns.unmap_memory)(guard.device, entry.vtx_mem);
            }

            let ssbo_offset = u64::from(entry.first_vtx) * (size_of::<GpuRtPackedVertex>() as u64);
            let ssbo_len = std::mem::size_of_val(updated_packed.as_slice());
            let mut mapped_ssbo: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(
                guard.device,
                self.verts_mem,
                ssbo_offset,
                ssbo_len as u64,
                0,
                addr_of_mut!(mapped_ssbo),
            ) == VK_SUCCESS
                && !mapped_ssbo.is_null()
            {
                copy_nonoverlapping(
                    updated_packed.as_ptr().cast::<u8>(),
                    mapped_ssbo.cast::<u8>(),
                    ssbo_len,
                );
                (guard.dev_fns.unmap_memory)(guard.device, self.verts_mem);
            }

            let (scratch_buf, scratch_mem, scratch_raw) = guard.create_bda_buffer(
                &rt,
                entry.update_scratch_size + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let geom = VkAsGeometryKHR {
                s_type: STYPE_AS_GEOMETRY_KHR,
                p_next: null(),
                geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                geometry: VkAsGeometryDataKHR {
                    triangles: VkAsGeometryTrianglesDataKHR {
                        s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                        p_next: null(),
                        vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                        vertex_data: entry.vtx_addr,
                        vertex_stride: 12,
                        max_vertex: entry.vertex_count - 1,
                        index_type: VK_INDEX_TYPE_UINT32,
                        index_data: entry.idx_addr,
                        transform_data: 0,
                    },
                },
                flags: 0,
            };
            let build_info = VkAsBuildGeometryInfoKHR {
                s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                p_next: null(),
                ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                flags: VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
                mode: VK_BUILD_AS_MODE_UPDATE_KHR,
                src_as: entry.blas,
                dst_as: entry.blas,
                geometry_count: 1,
                p_geometries: addr_of!(geom),
                pp_geometries: null(),
                scratch_data: (scratch_raw + 255) & !255,
            };
            let range = VkAsBuildRangeInfoKHR {
                primitive_count: entry.prim_count,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            };
            let range_ptr: *const VkAsBuildRangeInfoKHR = addr_of!(range);

            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
            (rt.cmd_build_as)(
                guard.command_buffer,
                1,
                addr_of!(build_info),
                addr_of!(range_ptr),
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
            (guard.dev_fns.destroy_buffer)(guard.device, scratch_buf, null());
            (guard.dev_fns.free_memory)(guard.device, scratch_mem, null());
        }
        drop(guard);

        self.blas_refits_executed += 1;
        Ok(self.blas_refits_executed)
    }

    /// Rebuilds ONLY the lightweight per-frame `TLAS` over persistent `BLAS`es and dispatches
    /// `Pass 1 (Textured PBR RT)` -> `VkMemoryBarrier` -> `Pass 2 (SVGF + Temporal YCoCg + Bloom + AgX)`
    /// in a single GPU submission without CPU intermediate readbacks (`REN-H05`, `GPU-011`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `view` dimensions mismatch or `instances` is empty/out-of-range.
    #[allow(clippy::too_many_lines)]
    pub fn render_chained_frame(
        &mut self,
        view: &GpuFullscreenRtView,
        instances: &[GpuRtMeshInstance],
    ) -> Result<Vec<u8>, RhiError> {
        if view.width != self.width || view.height != self.height || instances.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        for inst in instances {
            if (inst.mesh_index as usize) >= self.blas_entries.len() {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }

        let mut vk_instances = Vec::with_capacity(instances.len());
        let mut instance_metas = Vec::with_capacity(instances.len());
        for (slot, inst) in instances.iter().enumerate() {
            let blas_entry = &self.blas_entries[inst.mesh_index as usize];
            let (normal_row0, normal_row1, normal_row2) =
                inverse_transpose_3x3_rows(inst.transform_3x4);
            vk_instances.push(VkAsInstanceKHR {
                transform: inst.transform_3x4,
                instance_custom_index_and_mask: 0xFF00_0000 | ((slot as u32) & 0x00FF_FFFF),
                instance_sbt_offset_and_flags:
                    VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR << 24,
                acceleration_structure_reference: blas_entry.blas_addr,
            });
            instance_metas.push(GpuRtInstanceMeta {
                normal_row0,
                normal_row1,
                normal_row2,
                first_triangle: blas_entry.first_tri,
                material_index: inst.material_index,
                selection_id: inst.custom_id,
                pad0: 0,
            });
        }

        let mut guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        // SAFETY: `view`, `vk_instances`, and `instance_metas` are `#[repr(C)]` POD types.
        let (view_bytes, inst_bytes, meta_bytes) = unsafe {
            (
                std::slice::from_raw_parts(
                    addr_of!(*view).cast::<u8>(),
                    size_of::<GpuFullscreenRtView>(),
                ),
                std::slice::from_raw_parts(
                    vk_instances.as_ptr().cast::<u8>(),
                    vk_instances.len() * size_of::<VkAsInstanceKHR>(),
                ),
                std::slice::from_raw_parts(
                    instance_metas.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(instance_metas.as_slice()),
                ),
            )
        };

        let (inst_buf, inst_mem, inst_addr) = guard.create_bda_buffer(
            &rt,
            inst_bytes.len() as u64,
            VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
            Some(inst_bytes),
        )?;
        let tlas_geom = VkAsGeometryKHR {
            s_type: STYPE_AS_GEOMETRY_KHR,
            p_next: null(),
            geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
            geometry: VkAsGeometryDataKHR {
                instances: VkAsGeometryInstancesDataKHR {
                    s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                    p_next: null(),
                    array_of_pointers: 0,
                    data: inst_addr,
                },
            },
            flags: 0,
        };
        let (tlas, tlas_buf, tlas_mem, _) = guard.build_single_as(
            &rt,
            VK_AS_TYPE_TOP_LEVEL_KHR,
            &tlas_geom,
            vk_instances.len() as u32,
        )?;

        let view_size = view_bytes.len() as u64;
        let meta_size = meta_bytes.len() as u64;
        let (view_buf, view_mem) = guard.create_host_buffer(
            view_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(view_bytes),
        )?;
        let (meta_buf, meta_mem) = guard.create_host_buffer(
            meta_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(meta_bytes),
        )?;

        let pixel_count = self.width * self.height;
        self.timeline_counter = guard.last_signaled_timeline + 1;
        guard.last_signaled_timeline = self.timeline_counter;
        let sig_val = self.timeline_counter;
        let mut out_words = vec![0u32; pixel_count as usize];

        // SAFETY: Allocates per-frame descriptor sets for cached `rt_pso` + `post_pso`, records
        // Pass 1 -> `VkMemoryBarrier` -> Pass 2 in ONE command buffer, waits on timeline semaphore,
        // and maps `final_rgba_buf`.
        unsafe {
            let pool_sizes = [
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                    descriptor_count: 1,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 10,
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
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                max_sets: 2,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let mut desc_pool = 0u64;
            let _ = (guard.dev_fns.create_descriptor_pool)(
                guard.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            );
            let set_layouts = [self.rt_pso.dsl, self.post_pso.dsl];
            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 2,
                p_set_layouts: set_layouts.as_ptr(),
            };
            let mut desc_sets = [0u64; 2];
            let _ = (guard.dev_fns.allocate_descriptor_sets)(
                guard.device,
                addr_of!(ds_ai),
                desc_sets.as_mut_ptr(),
            );

            let as_ext = VkWriteDescriptorSetAsKHR {
                s_type: STYPE_WRITE_DESC_SET_AS_KHR,
                p_next: null(),
                acceleration_structure_count: 1,
                p_acceleration_structures: addr_of!(tlas),
            };
            let view_bi = VkDescriptorBufferInfo {
                buffer: view_buf,
                offset: 0,
                range: view_size,
            };
            let noisy_bi = VkDescriptorBufferInfo {
                buffer: self.noisy_hdr_buf,
                offset: 0,
                range: self.noisy_hdr_size,
            };
            let verts_bi = VkDescriptorBufferInfo {
                buffer: self.verts_buf,
                offset: 0,
                range: self.verts_size,
            };
            let tris_bi = VkDescriptorBufferInfo {
                buffer: self.tris_buf,
                offset: 0,
                range: self.tris_size,
            };
            let metas_bi = VkDescriptorBufferInfo {
                buffer: meta_buf,
                offset: 0,
                range: meta_size,
            };
            let mats_bi = VkDescriptorBufferInfo {
                buffer: self.mats_buf,
                offset: 0,
                range: self.mats_size,
            };
            let hist_bi = VkDescriptorBufferInfo {
                buffer: self.history_hdr_buf,
                offset: 0,
                range: self.history_hdr_size,
            };
            let final_bi = VkDescriptorBufferInfo {
                buffer: self.final_rgba_buf,
                offset: 0,
                range: self.final_rgba_size,
            };
            let img_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.atlas_view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let samp_ii = VkDescriptorImageInfo {
                sampler: self.atlas_sampler,
                image_view: 0,
                image_layout: 0,
            };

            let writes = [
                // Pass 1 (`desc_sets[0]`)
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: addr_of!(as_ext).cast::<c_void>(),
                    dst_set: desc_sets[0],
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                    p_image_info: null(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 1,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(view_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 2,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(noisy_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 3,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(verts_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 4,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(tris_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 5,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(metas_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 6,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(mats_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 7,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(img_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 8,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                    p_image_info: addr_of!(samp_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                // Pass 2 (`desc_sets[1]`)
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[1],
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(view_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[1],
                    dst_binding: 1,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(noisy_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[1],
                    dst_binding: 2,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(hist_bi),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[1],
                    dst_binding: 3,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(final_bi),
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

            let mem_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
            };
            let groups_x = pixel_count.div_ceil(64);

            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));

            // Pass 1: Textured PBR + Shadow + GI Ray Tracing (`rt_pso.pipeline`).
            (guard.dev_fns.cmd_bind_pipeline)(
                guard.command_buffer,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.rt_pso.pipeline,
            );
            (guard.dev_fns.cmd_bind_descriptor_sets)(
                guard.command_buffer,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.rt_pso.pipe_layout,
                0,
                1,
                addr_of!(desc_sets[0]),
                0,
                null(),
            );
            (guard.dev_fns.cmd_dispatch)(guard.command_buffer, groups_x, 1, 1);

            // GPU-only compute memory barrier (`SHADER_WRITE -> SHADER_READ`).
            (guard.dev_fns.cmd_pipeline_barrier)(
                guard.command_buffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(mem_barrier).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            // Pass 2: SVGF Edge-Stopping Denoise + Temporal YCoCg + Bloom + AgX (`post_pso.pipeline`).
            (guard.dev_fns.cmd_bind_pipeline)(
                guard.command_buffer,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.post_pso.pipeline,
            );
            (guard.dev_fns.cmd_bind_descriptor_sets)(
                guard.command_buffer,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.post_pso.pipe_layout,
                0,
                1,
                addr_of!(desc_sets[1]),
                0,
                null(),
            );
            (guard.dev_fns.cmd_dispatch)(guard.command_buffer, groups_x, 1, 1);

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
                self.final_rgba_mem,
                0,
                self.final_rgba_size,
                0,
                addr_of_mut!(mapped),
            ) == VK_SUCCESS
                && !mapped.is_null()
            {
                copy_nonoverlapping(
                    mapped.cast::<u32>(),
                    out_words.as_mut_ptr(),
                    pixel_count as usize,
                );
                (guard.dev_fns.unmap_memory)(guard.device, self.final_rgba_mem);
            }

            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            (guard.dev_fns.destroy_descriptor_pool)(guard.device, desc_pool, null());
            (rt.destroy_as)(guard.device, tlas, null());
            for (b, m) in [
                (tlas_buf, tlas_mem),
                (inst_buf, inst_mem),
                (view_buf, view_mem),
                (meta_buf, meta_mem),
            ] {
                (guard.dev_fns.destroy_buffer)(guard.device, b, null());
                (guard.dev_fns.free_memory)(guard.device, m, null());
            }
        }
        drop(guard);

        self.frames_rendered += 1;
        let mut rgba8 = Vec::with_capacity(out_words.len() * 4);
        for px in out_words {
            rgba8.extend_from_slice(&px.to_le_bytes());
        }
        Ok(rgba8)
    }
}

impl Drop for VulkanPersistentRtScene {
    fn drop(&mut self) {
        let Ok(guard) = self.hw.lock() else {
            return;
        };
        let rt_opt = guard.load_rt_fns();
        // SAFETY: Synchronizes GPU and destroys all persistent BLASes, textures, samplers, PSOs, and buffers.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            for pso in [&self.rt_pso, &self.post_pso] {
                if pso.pipeline != 0 {
                    (guard.dev_fns.destroy_pipeline)(guard.device, pso.pipeline, null());
                }
                if pso.pipe_layout != 0 {
                    (guard.dev_fns.destroy_pipeline_layout)(guard.device, pso.pipe_layout, null());
                }
                if pso.dsl != 0 {
                    (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, pso.dsl, null());
                }
                if pso.shader_mod != 0 {
                    (guard.dev_fns.destroy_shader_module)(guard.device, pso.shader_mod, null());
                }
            }
            if self.atlas_sampler != 0 {
                (guard.dev_fns.destroy_sampler)(guard.device, self.atlas_sampler, null());
            }
            if self.atlas_view != 0 {
                (guard.dev_fns.destroy_image_view)(guard.device, self.atlas_view, null());
            }
            if self.atlas_img != 0 {
                (guard.dev_fns.destroy_image)(guard.device, self.atlas_img, null());
                (guard.dev_fns.free_memory)(guard.device, self.atlas_mem, null());
            }
            for entry in &self.blas_entries {
                if let Some(ref rt) = rt_opt {
                    (rt.destroy_as)(guard.device, entry.blas, null());
                }
                for (b, m) in [
                    (entry.blas_buf, entry.blas_mem),
                    (entry.vtx_buf, entry.vtx_mem),
                    (entry.idx_buf, entry.idx_mem),
                ] {
                    (guard.dev_fns.destroy_buffer)(guard.device, b, null());
                    (guard.dev_fns.free_memory)(guard.device, m, null());
                }
            }
            for (b, m) in [
                (self.verts_buf, self.verts_mem),
                (self.tris_buf, self.tris_mem),
                (self.mats_buf, self.mats_mem),
                (self.noisy_hdr_buf, self.noisy_hdr_mem),
                (self.history_hdr_buf, self.history_hdr_mem),
                (self.final_rgba_buf, self.final_rgba_mem),
            ] {
                (guard.dev_fns.destroy_buffer)(guard.device, b, null());
                (guard.dev_fns.free_memory)(guard.device, m, null());
            }
        }
    }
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
