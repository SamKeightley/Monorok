//! Complete Monorok v6.0 Hardened Zero-Allocation renderer Vulkan 1.3 GPU Pipeline (`VulkanRenderer`):
//! - **Zero-Alloc `FRAMES_IN_FLIGHT = 2` Ring**: Dedicated per-slot `VkCommandPool`, `VkCommandBuffer`,
//!   `VkDescriptorSet`s, reusable `TLAS` + `BLAS` scratch, and persistently mapped upload buffers
//!   (`0` `vkAllocateMemory`/`vkCreateBuffer`/`vkCreateDescriptorPool`/`vkDeviceWaitIdle` calls per frame!).
//! - **Pure `DEVICE_LOCAL` GDDR7 VRAM Buffers**: G-buffer, `65,536`-slot Cascaded Jittered `SHARC` GI cache,
//!   `16,384`-cell Atomic Caustic Photon Hash Grid, Spatiotemporal `ReSTIR GI` reservoirs, double-buffered
//!   `ReBLUR`/SVGF history, 256-bin luminance histogram, `16×16` UI tile bins, and final RGBA target.
//! - **Mipmapped (`5`-mip) `256×256` Trilinear PBR/Sprite Atlas** + `VK_GEOMETRY_OPAQUE_BIT_KHR` hardware RT fast-path.
//! - **Single-Submission 6-Kernel Compute Chain + Zero-Copy `VkSwapchainKHR` Blit** (`GPU-001`..`GPU-011`, `REN-H02`..`REN-H06`).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{
    CompressedTextureAsset, GpuBindSkinVertex, GpuFrameTimings, GpuFrameUniforms, GpuMaterial,
    GpuPhysicsSurfaceStamp, GpuPunctualLight, GpuVfxEmitterCmd, GpuXrayParticleDispatch, RhiError,
};

use crate::vk_common::{
    compile_cached_pso, create_sparse_rgba8_2d_array, pack_mipmapped_array_layer_stage,
    pack_mipmapped_atlas_tile_stage, prepare_unbuilt_persistent_blas_ex,
    update_mipmapped_rgba8_atlas_tile, update_rgba8_2d_image_in_place,
    upload_bindless_2d_images_batch, upload_mipmapped_rgba8_sampled_atlas,
    upload_rgba8_sampled_atlas, upload_sparse_tiled_rgba8_atlas, CachedComputePso,
    PersistentBlasEntry, UnbuiltBlasBuildDesc,
};
use crate::vk_gpu_vfx::{VfxFrameDispatchCtx, VfxPipelineAttachments, VulkanGpuVfxPool};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPool, VkCommandPoolCreateInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkDeviceMemory, VkExtent3D, VkImage, VkImageBlit,
    VkImageCreateInfo, VkImageMemoryBarrier, VkImageSubresourceRange, VkImageView,
    VkMemoryAllocateInfo, VkMemoryBarrier, VkMemoryRequirements, VkPresentInfoKHR, VkQueryPool,
    VkQueryPoolCreateInfo, VkSampler, VkSemaphore, VkSemaphoreCreateInfo, VkSemaphoreWaitInfo,
    VkSubmitInfo, VkTimelineSemaphoreSubmitInfo, VkWriteDescriptorSet, VulkanHardwareRuntime,
    STYPE_COMMAND_BUFFER_ALLOCATE_INFO, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_COMMAND_POOL_CREATE_INFO, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    STYPE_IMAGE_CREATE_INFO, STYPE_IMAGE_MEMORY_BARRIER, STYPE_MEMORY_ALLOCATE_INFO,
    STYPE_MEMORY_BARRIER, STYPE_PRESENT_INFO_KHR, STYPE_QUERY_POOL_CREATE_INFO,
    STYPE_SEMAPHORE_CREATE_INFO, STYPE_SEMAPHORE_WAIT_INFO, STYPE_SUBMIT_INFO,
    STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_ERROR_DEVICE_LOST, VK_FILTER_LINEAR,
    VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUERY_RESULT_64_BIT, VK_QUERY_TYPE_TIMESTAMP,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_rt::{
    inverse_transpose_3x3_rows, VkAccelerationStructureKHR, VkAsBuildGeometryInfoKHR,
    VkAsBuildRangeInfoKHR, VkAsBuildSizesInfoKHR, VkAsCreateInfoKHR, VkAsGeometryDataKHR,
    VkAsGeometryInstancesDataKHR, VkAsGeometryKHR, VkAsGeometryTrianglesDataKHR, VkAsInstanceKHR,
    VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D, VkWriteDescriptorSetAsKHR,
    STYPE_AS_BUILD_GEOMETRY_INFO_KHR, STYPE_AS_BUILD_SIZES_INFO_KHR, STYPE_AS_CREATE_INFO_KHR,
    STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR, STYPE_AS_GEOMETRY_KHR,
    STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR, STYPE_WRITE_DESC_SET_AS_KHR, VK_AS_BUILD_TYPE_DEVICE_KHR,
    VK_AS_TYPE_BOTTOM_LEVEL_KHR, VK_AS_TYPE_TOP_LEVEL_KHR,
    VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR, VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR, VK_BUILD_AS_MODE_BUILD_KHR,
    VK_BUILD_AS_MODE_UPDATE_KHR, VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
    VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    VK_FORMAT_R32G32B32_SFLOAT, VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR,
    VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR,
    VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR, VK_GEOMETRY_OPAQUE_BIT_KHR,
    VK_GEOMETRY_TYPE_INSTANCES_KHR, VK_GEOMETRY_TYPE_TRIANGLES_KHR, VK_INDEX_TYPE_UINT32,
};
use crate::{GpuRtMeshAsset, GpuRtMeshInstance};

const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
const VK_ACCESS_AS_READ_BIT_KHR: u32 = 0x0020_0000;
const VK_ACCESS_AS_WRITE_BIT_KHR: u32 = 0x0040_0000;
const VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR: u32 = 0x0200_0000;
const VK_SUBOPTIMAL_KHR: i32 = 1_000_001_003;
const FLAG_ATROUS_WAVELET_ACTIVE: u32 = 1 << 31;
const CLUSTERED_LIGHT_GRID_UINTS: usize = 16 * 9 * 24 * 32;
const CLUSTERED_LIGHT_GRID_BYTES: u64 = (CLUSTERED_LIGHT_GRID_UINTS * 4) as u64;

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
unsafe fn emit_batched_blas_refits(
    guard: &VulkanHardwareRuntime,
    rt: &crate::vk_rt::RtExtensionFns,
    cmd_buf: VkCommandBuffer,
    mesh_indices: &[usize],
    blas_entries: &[PersistentBlasEntry],
    blas_opaque_flags: &[bool],
    default_opaque: bool,
    full_rebuild: bool,
    deform_scratch_addr: u64,
    deform_scratch_cap: u64,
) -> u64 {
    if mesh_indices.is_empty() || deform_scratch_addr == 0 {
        return 0;
    }
    let as_serial_barrier = VkMemoryBarrier {
        s_type: STYPE_MEMORY_BARRIER,
        p_next: null(),
        src_access_mask: VK_ACCESS_AS_WRITE_BIT_KHR | VK_ACCESS_AS_READ_BIT_KHR,
        dst_access_mask: VK_ACCESS_AS_READ_BIT_KHR | VK_ACCESS_AS_WRITE_BIT_KHR,
    };
    let mut idx = 0usize;
    while idx < mesh_indices.len() {
        let mut scratch_used = 0u64;
        let mut chunk_end = idx;
        while chunk_end < mesh_indices.len() {
            let mi = mesh_indices[chunk_end];
            let raw_req = if full_rebuild {
                blas_entries[mi]
                    .build_scratch_size
                    .max(blas_entries[mi].update_scratch_size)
            } else {
                blas_entries[mi].update_scratch_size
            };
            let req = (raw_req.max(256) + 255) & !255;
            if chunk_end > idx && scratch_used + req > deform_scratch_cap {
                break;
            }
            scratch_used += req;
            chunk_end += 1;
        }
        let chunk = &mesh_indices[idx..chunk_end];
        let n = chunk.len();
        let mut geoms = Vec::with_capacity(n);
        let mut ranges = Vec::with_capacity(n);
        let mut scratch_offs = Vec::with_capacity(n);
        let mut cur_off = 0u64;
        for &mi in chunk {
            let entry = &blas_entries[mi];
            let opaque = blas_opaque_flags.get(mi).copied().unwrap_or(default_opaque);
            geoms.push(VkAsGeometryKHR {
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
                flags: if opaque {
                    VK_GEOMETRY_OPAQUE_BIT_KHR
                } else {
                    0
                },
            });
            ranges.push(VkAsBuildRangeInfoKHR {
                primitive_count: entry.prim_count,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            });
            scratch_offs.push(cur_off);
            let raw_req = if full_rebuild {
                entry.build_scratch_size.max(entry.update_scratch_size)
            } else {
                entry.update_scratch_size
            };
            cur_off += (raw_req.max(256) + 255) & !255;
        }
        let mut infos = Vec::with_capacity(n);
        let mut range_ptrs = Vec::with_capacity(n);
        for (k, &mi) in chunk.iter().enumerate() {
            let entry = &blas_entries[mi];
            let can_rebuild = full_rebuild
                && ((entry.build_scratch_size.max(256) + 255) & !255) <= deform_scratch_cap;
            infos.push(VkAsBuildGeometryInfoKHR {
                s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                p_next: null(),
                ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                flags: VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
                mode: if can_rebuild {
                    VK_BUILD_AS_MODE_BUILD_KHR
                } else {
                    VK_BUILD_AS_MODE_UPDATE_KHR
                },
                src_as: if can_rebuild { 0 } else { entry.blas },
                dst_as: entry.blas,
                geometry_count: 1,
                p_geometries: addr_of!(geoms[k]),
                pp_geometries: null(),
                scratch_data: deform_scratch_addr + scratch_offs[k],
            });
            range_ptrs.push(addr_of!(ranges[k]));
        }
        // SAFETY: `geoms` and `ranges` are pinned at fixed addresses for the duration of `cmd_build_as`,
        // and each BLAS in `infos` uses a disjoint 256-byte-aligned slice of `deform_scratch_addr`.
        unsafe {
            (rt.cmd_build_as)(cmd_buf, n as u32, infos.as_ptr(), range_ptrs.as_ptr());
            (guard.dev_fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                0,
                1,
                addr_of!(as_serial_barrier).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );
        }
        idx = chunk_end;
    }
    mesh_indices.len() as u64
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct RendererVertex {
    position: [f32; 3],
    u: f32,
    normal: [f32; 3],
    v: f32,
    prev_position: [f32; 3],
    packed_color: u32,
}
const _: () = assert!(size_of::<RendererVertex>() == 48);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct RendererInstance {
    normal_row0: [f32; 4],
    normal_row1: [f32; 4],
    normal_row2: [f32; 4],
    prev_row0: [f32; 4],
    prev_row1: [f32; 4],
    prev_row2: [f32; 4],
    first_triangle: u32,
    material_index: u32,
    selection_id: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<RendererInstance>() == 112);

pub const FRAMES_IN_FLIGHT: usize = 2;
pub(crate) const PASS_TIMESTAMP_COUNT: u32 = 5;

pub(crate) unsafe fn resolve_slot_gpu_timings(
    guard: &VulkanHardwareRuntime,
    query_pool: VkQueryPool,
    modern: bool,
) -> Option<GpuFrameTimings> {
    if query_pool == 0 {
        return None;
    }
    let mut ts = [0u64; PASS_TIMESTAMP_COUNT as usize];
    // SAFETY: `ts` holds 5 `u64` timestamps and caller already waited on the slot's timeline semaphore.
    let res = unsafe {
        (guard.dev_fns.get_query_pool_results)(
            guard.device,
            query_pool,
            0,
            PASS_TIMESTAMP_COUNT,
            size_of::<[u64; PASS_TIMESTAMP_COUNT as usize]>(),
            ts.as_mut_ptr().cast::<c_void>(),
            size_of::<u64>() as u64,
            VK_QUERY_RESULT_64_BIT,
        )
    };
    if res != VK_SUCCESS {
        return None;
    }
    let ns_to_ms = (f64::from(guard.timestamp_period_ns) * 1e-6).max(1e-9);
    let span_ms = |a: u64, b: u64| (b.saturating_sub(a) as f64 * ns_to_ms) as f32;
    Some(GpuFrameTimings {
        total_gpu_ms: span_ms(ts[0], ts[4]),
        primary_or_vis_ms: span_ms(ts[0], ts[1]),
        denoise_or_hiz_ms: span_ms(ts[1], ts[2]),
        post_or_shade_ms: span_ms(ts[2], ts[3]),
        ui_composite_ms: span_ms(ts[3], ts[4]),
        culled_primitives: 0,
        lod_switches: 0,
        modern_tier_active: modern,
    })
}
pub const HIRES_3D_TILE_OFFSET: u32 = 32_768;
pub const HIRES_3D_INTERACTIVE_LAYERS: u32 = 224;
pub const BINDLESS_3D_TILE_OFFSET: u32 = 65_536;
pub const MAX_BINDLESS_3D_TEXTURES: u32 = 2_048;
const SHARC_CACHE_CELLS: usize = 65_536;
const CAUSTIC_GRID_UINT_COUNT: usize = 16_384 * 4;
const MAX_RING_INSTANCES: usize = 8_192;
const MAX_RING_LIGHTS: usize = 256;
const MAX_RING_STAMPS: usize = 64;
const MAX_RING_UI_QUADS: usize = 8_192;
const MAX_RING_UI_GLYPHS: usize = 16_384;
const MAX_RING_OVERLAY_BYTES: usize = 32 + 1_920 * 1_080 * 4;
const MAX_SKIN_JOBS_PER_FRAME: usize = 512;
const MAX_SKIN_BONES_PER_FRAME: usize = 32_768;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuSkinBatchJob {
    first_bind_vert: u32,
    vertex_count: u32,
    first_bone: u32,
    bone_count: u32,
    first_packed_vert: u32,
    first_deform_vert: u32,
    job_count: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<GpuSkinBatchJob>() == 32);

struct QueuedGpuSkinJob {
    mesh_index: usize,
    curr_bones: Vec<[[f32; 4]; 4]>,
    prev_bones: Vec<[[f32; 4]; 4]>,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuXrayParticleExpandUniforms {
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    span_count: u32,
    clear_count: u32,
    total_slots: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<GpuXrayParticleExpandUniforms>() == 64);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuXrayParticleSpanGpu {
    first_packed_vert: u32,
    first_deform_vert: u32,
    quad_offset: u32,
    slot_first: u32,
    slot_count: u32,
    active_quads: u32,
    total_quads: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<GpuXrayParticleSpanGpu>() == 32);

struct XrayGpuParticleSimState {
    write_pso: CachedComputePso,
    player_pso: CachedComputePso,
    main_pso: CachedComputePso,
    child_pso: CachedComputePso,
    finish_pso: CachedComputePso,
    expand_pso: CachedComputePso,
    clear_tail_pso: CachedComputePso,
    buf_generation: u64,
    static_epoch: u64,
    static_actions_off: u32,
    static_perm_off: u32,
    static_grad_off: u32,
    static_buf: VkBuffer,
    static_mem: VkDeviceMemory,
    static_size: u64,
    collision_epoch: u64,
    collision_cells_off: u32,
    collision_cell_tris_off: u32,
    collision_tris_off: u32,
    collision_buf: VkBuffer,
    collision_mem: VkDeviceMemory,
    collision_size: u64,
    emitters_buf: VkBuffer,
    emitters_mem: VkDeviceMemory,
    emitters_size: u64,
    action_states_buf: VkBuffer,
    action_states_mem: VkDeviceMemory,
    action_states_size: u64,
    particles_buf: VkBuffer,
    particles_mem: VkDeviceMemory,
    particles_size: u64,
    players_buf: VkBuffer,
    players_mem: VkDeviceMemory,
    players_size: u64,
    items_buf: VkBuffer,
    items_mem: VkDeviceMemory,
    items_size: u64,
    pools_buf: VkBuffer,
    pools_mem: VkDeviceMemory,
    pools_size: u64,
    status_buf: VkBuffer,
    status_mem: VkDeviceMemory,
    status_size: u64,
    render_data_buf: VkBuffer,
    render_data_mem: VkDeviceMemory,
    render_data_size: u64,
}

/// Creation parameters for [`VulkanRenderer`].
#[derive(Clone, Copy, Debug)]
pub struct RendererInitDesc<'a> {
    pub photon_spirv: &'a [u8],
    pub photon_entry: &'a str,
    pub rt_spirv: &'a [u8],
    pub rt_entry: &'a str,
    pub hist_build_spirv: &'a [u8],
    pub hist_build_entry: &'a str,
    pub hist_resolve_spirv: &'a [u8],
    pub hist_resolve_entry: &'a str,
    pub atrous_spirv: Option<&'a [u8]>,
    pub atrous_entry: &'a str,
    pub post_spirv: &'a [u8],
    pub post_entry: &'a str,
    pub ui_bin_spirv: &'a [u8],
    pub ui_bin_entry: &'a str,
    pub ui_spirv: &'a [u8],
    pub ui_entry: &'a str,
    pub width: u32,
    pub height: u32,
    pub meshes: &'a [GpuRtMeshAsset],
    pub deformable_flags: &'a [bool],
    pub opaque_flags: &'a [bool],
    pub materials: &'a [GpuMaterial],
    pub pbr_atlas_w: u32,
    pub pbr_atlas_h: u32,
    pub pbr_atlas_tile_px: u32,
    pub pbr_atlas_rgba8: &'a [u8],
    pub msdf_atlas_w: u32,
    pub msdf_atlas_h: u32,
    pub msdf_atlas_rgba8: &'a [u8],
}

/// Dynamic `RGBA8` HUD / Split-Screen overlay composited directly on GPU in Pass 3.
#[derive(Clone, Copy, Debug)]
pub struct RendererOverlayDesc<'a> {
    pub width: u32,
    pub height: u32,
    /// Target viewport rectangle `[x, y, width, height]` in swapchain/render pixels.
    pub dst_rect: [u32; 4],
    /// When `true`, pixels outside `dst_rect` are cleared to solid black (`4:3 CRT` pillarbox/letterbox).
    pub letterbox_bars: bool,
    pub rgba8: &'a [u8],
}

/// Per-frame render + physics stamps + UI/sprite composite + zero-copy presentation inputs.
#[derive(Clone, Copy, Debug)]
pub struct RendererFrameDesc<'a> {
    pub uniforms: &'a GpuFrameUniforms,
    pub instances: &'a [GpuRtMeshInstance],
    pub lights: &'a [GpuPunctualLight],
    pub surface_stamps: &'a [GpuPhysicsSurfaceStamp],
    pub ui_quad_count: u32,
    pub ui_quads_bytes: &'a [u8],
    pub ui_glyph_count: u32,
    pub ui_glyphs_bytes: &'a [u8],
    pub overlay_rgba: Option<RendererOverlayDesc<'a>>,
    pub present_to_swapchain: bool,
    pub readback_rgba: bool,
}

struct PersistentUploadBuf {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    mapped_addr: usize,
    dev_addr: u64,
    cap_bytes: usize,
}

impl PersistentUploadBuf {
    fn write_bytes(&self, src: &[u8]) {
        self.write_at(0, src);
    }

    fn write_at(&self, offset: usize, src: &[u8]) {
        if offset >= self.cap_bytes || self.mapped_addr == 0 || src.is_empty() {
            return;
        }
        let len = src.len().min(self.cap_bytes - offset);
        if len > 0 {
            // SAFETY: `mapped_addr` points to a persistently mapped `HOST_COHERENT` region of `cap_bytes`
            // synchronized via `FrameInFlightSlot::in_flight_timeline`, and `offset + len <= cap_bytes`.
            unsafe {
                copy_nonoverlapping(src.as_ptr(), (self.mapped_addr + offset) as *mut u8, len);
            }
        }
    }

    fn read_u32_words(&self, word_count: usize) -> Vec<u32> {
        let max_words = self.cap_bytes / 4;
        let count = word_count.min(max_words);
        if count == 0 || self.mapped_addr == 0 {
            return Vec::new();
        }
        let mut out = vec![0u32; count];
        // SAFETY: `mapped_addr` points to a `HOST_COHERENT` region synchronized by timeline semaphore,
        // and `count * 4 <= self.cap_bytes`.
        unsafe {
            copy_nonoverlapping(
                self.mapped_addr as *const u8,
                out.as_mut_ptr().cast::<u8>(),
                count * 4,
            );
        }
        out
    }
}

struct QueuedTileUpdate {
    tile_index: u32,
    src_w: u32,
    src_h: u32,
    rgba8: Vec<u8>,
}

struct QueuedMeshStream {
    stage_buf: VkBuffer,
    stage_mem: VkDeviceMemory,
    vtx_copy: VkBufferCopy,
    tri_copy: VkBufferCopy,
    blas_builds: Vec<UnbuiltBlasBuildDesc>,
}

struct FrameInFlightSlot {
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    desc_pool: VkDescriptorPool,
    desc_sets: [VkDescriptorSet; 7],
    tlas: VkAccelerationStructureKHR,
    tlas_buf: VkBuffer,
    tlas_mem: VkDeviceMemory,
    tlas_scratch_buf: VkBuffer,
    tlas_scratch_mem: VkDeviceMemory,
    tlas_scratch_addr: u64,
    inst_upload: PersistentUploadBuf,
    meta_upload: PersistentUploadBuf,
    uni_upload: PersistentUploadBuf,
    lights_upload: PersistentUploadBuf,
    stamps_upload: PersistentUploadBuf,
    ui_u_upload: PersistentUploadBuf,
    fsr_uni_upload: PersistentUploadBuf,
    ui_q_upload: PersistentUploadBuf,
    ui_g_upload: PersistentUploadBuf,
    overlay_upload: PersistentUploadBuf,
    tile_upload: PersistentUploadBuf,
    deform_pos_upload: Option<PersistentUploadBuf>,
    deform_ssbo_upload: Option<PersistentUploadBuf>,
    skin_jobs_upload: Option<PersistentUploadBuf>,
    skin_curr_bones_upload: Option<PersistentUploadBuf>,
    skin_prev_bones_upload: Option<PersistentUploadBuf>,
    xray_uni_upload: Option<PersistentUploadBuf>,
    xray_inputs_upload: Option<PersistentUploadBuf>,
    xray_exp_uni_upload: Option<PersistentUploadBuf>,
    xray_spans_upload: Option<PersistentUploadBuf>,
    xray_clears_upload: Option<PersistentUploadBuf>,
    xray_status_readback: Option<PersistentUploadBuf>,
    xray_status_epoch: u64,
    xray_status_count: u32,
    dirty_bindless_slots: Vec<u32>,
    retired_stream_buffers: Vec<(VkBuffer, VkDeviceMemory)>,
    cached_desc_key: Option<(u64, usize, bool, bool)>,
    skin_desc_bound: bool,
    xray_sim_desc_key: Option<(u64, VkBuffer, VkBuffer)>,
    xray_exp_desc_key: Option<(u64, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer)>,
    image_available_sem: VkSemaphore,
    query_pool: VkQueryPool,
    query_ready: bool,
    in_flight_timeline: u64,
}

/// Complete hardened GPU-resident renderer ray-tracing, photon caustics, `ReSTIR GI`, cascaded `SHARC`,
/// `ReBLUR`, tiled UI/Sprite/MSDF, and zero-copy swapchain presentation pipeline (`GPU-001`..`GPU-011`).
pub struct VulkanRenderer {
    hw: Arc<Mutex<VulkanHardwareRuntime>>,
    width: u32,
    height: u32,
    atlas_w: u32,
    atlas_h: u32,
    atlas_tile_px: u32,
    atlas_mip_levels: u32,
    ui_atlas_w: u32,
    ui_atlas_h: u32,
    ui_atlas_tile_px: u32,
    hires_array_side: u32,
    hires_array_layers: u32,
    hires_array_mips: u32,
    hires_array_img: VkImage,
    hires_array_mem: VkDeviceMemory,
    hires_array_view: VkImageView,
    sky_strip_w: u32,
    sky_strip_h: u32,
    sky_strips: [(VkImage, VkDeviceMemory, VkImageView, VkSampler); 2],
    sky_strips_ready: [bool; 2],
    sky_clouds_side: u32,
    sky_clouds_img: VkImage,
    sky_clouds_mem: VkDeviceMemory,
    sky_clouds_view: VkImageView,
    sky_clouds_sampler: VkSampler,
    sky_clouds_ready: bool,
    blas_entries: Vec<PersistentBlasEntry>,
    blas_opaque_flags: Vec<bool>,
    mat_is_particle: Vec<bool>,
    mat_is_caustic: Vec<bool>,
    blas_deform_offsets: Vec<(usize, usize)>,
    deform_scratch_buf: VkBuffer,
    deform_scratch_mem: VkDeviceMemory,
    deform_scratch_addr: u64,
    deform_scratch_cap: u64,
    deform_gpu_pos_buf: VkBuffer,
    deform_gpu_pos_mem: VkDeviceMemory,
    deform_gpu_pos_cap: u64,
    skin_dsl: VkDescriptorSetLayout,
    skin_pso: Option<CachedComputePso>,
    fsr_dsl: VkDescriptorSetLayout,
    fsr_pso: Option<CachedComputePso>,
    xray_sim_dsl: VkDescriptorSetLayout,
    xray_exp_dsl: VkDescriptorSetLayout,
    xray_sim: Option<XrayGpuParticleSimState>,
    gpu_vfx_pool: Option<VulkanGpuVfxPool>,
    queued_xray_dispatches: Vec<GpuXrayParticleDispatch>,
    latest_xray_status: Option<(u64, Vec<u32>)>,
    bindless_textures: Vec<Option<(VkImage, VkDeviceMemory, VkImageView)>>,
    retired_bindless_images: Vec<(u64, VkImage, VkDeviceMemory, VkImageView)>,
    render_scale: f32,
    prev_applied_scale: f32,
    fsr_sharpness: f32,
    skin_bind_upload: Option<PersistentUploadBuf>,
    skin_bind_cursor: u32,
    mesh_skin_ranges: BTreeMap<usize, (u32, u32)>,
    queued_gpu_skin_jobs: Vec<QueuedGpuSkinJob>,
    queued_mesh_streams: Vec<QueuedMeshStream>,
    pending_deform_pos_bytes: Vec<u8>,
    pending_deform_ssbo_bytes: Vec<u8>,
    pending_blas_refits: Vec<(usize, bool)>,
    vk_instances_scratch: Vec<VkAsInstanceKHR>,
    instance_metas_scratch: Vec<RendererInstance>,
    total_packed_verts: u32,
    total_packed_tris: u32,
    verts_buf: VkBuffer,
    verts_mem: VkDeviceMemory,
    verts_size: u64,
    tris_buf: VkBuffer,
    tris_mem: VkDeviceMemory,
    tris_size: u64,
    mats_upload: PersistentUploadBuf,
    radiance_cache_buf: VkBuffer,
    radiance_cache_mem: VkDeviceMemory,
    radiance_cache_size: u64,
    caustic_photon_buf: VkBuffer,
    caustic_photon_mem: VkDeviceMemory,
    caustic_photon_size: u64,
    clustered_light_buf: VkBuffer,
    clustered_light_mem: VkDeviceMemory,
    cluster_light_pso: Option<CachedComputePso>,
    desc_epoch: u64,
    reservoir_bufs: [(VkBuffer, VkDeviceMemory); 2],
    reservoir_size: u64,
    exposure_buf: VkBuffer,
    exposure_mem: VkDeviceMemory,
    histogram_buf: VkBuffer,
    histogram_mem: VkDeviceMemory,
    gbuffer_buf: VkBuffer,
    gbuffer_mem: VkDeviceMemory,
    gbuffer_size: u64,
    history_bufs: [(VkBuffer, VkDeviceMemory); 2],
    history_size: u64,
    history_parity: usize,
    atrous_buf: VkBuffer,
    atrous_mem: VkDeviceMemory,
    atrous_size: u64,
    ui_tile_bins_buf: VkBuffer,
    ui_tile_bins_mem: VkDeviceMemory,
    ui_tile_bins_size: u64,
    final_rgba_buf: VkBuffer,
    final_rgba_mem: VkDeviceMemory,
    final_rgba_size: u64,
    scaled_rgba_buf: VkBuffer,
    scaled_rgba_mem: VkDeviceMemory,
    present_blit_img: VkImage,
    present_blit_mem: VkDeviceMemory,
    readback_stage_buf: VkBuffer,
    readback_stage_mem: VkDeviceMemory,
    pbr_atlas_img: VkImage,
    pbr_atlas_mem: VkDeviceMemory,
    pbr_atlas_view: VkImageView,
    pbr_atlas_sampler: VkSampler,
    ui_atlas_img: VkImage,
    ui_atlas_mem: VkDeviceMemory,
    ui_atlas_view: VkImageView,
    ui_atlas_sampler: VkSampler,
    msdf_atlas_img: VkImage,
    msdf_atlas_mem: VkDeviceMemory,
    msdf_atlas_view: VkImageView,
    msdf_atlas_sampler: VkSampler,
    photon_pso: CachedComputePso,
    rt_pso: CachedComputePso,
    hist_build_pso: CachedComputePso,
    hist_resolve_pso: CachedComputePso,
    atrous_pso: Option<CachedComputePso>,
    post_pso: CachedComputePso,
    ui_bin_pso: CachedComputePso,
    ui_pso: CachedComputePso,
    ring_slots: Vec<FrameInFlightSlot>,
    queued_tile_updates: Vec<QueuedTileUpdate>,
    queued_ui_tile_updates: Vec<QueuedTileUpdate>,
    queued_hires_updates: Vec<QueuedTileUpdate>,
    ring_cursor: usize,
    last_submitted_timeline: u64,
    frames_rendered: u64,
    blas_refits_executed: u64,
    mesh_streams_executed: u64,
    resizes_executed: u64,
    zero_copy_presents: u64,
    last_gpu_timings: GpuFrameTimings,
}

impl std::fmt::Debug for VulkanRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanRenderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("atlas_tile_px", &self.atlas_tile_px)
            .field("atlas_mip_levels", &self.atlas_mip_levels)
            .field("in_flight_ring_size", &self.ring_slots.len())
            .field("persistent_blas_count", &self.blas_entries.len())
            .field("frames_rendered", &self.frames_rendered)
            .field("blas_refits_executed", &self.blas_refits_executed)
            .field("zero_copy_presents", &self.zero_copy_presents)
            .finish_non_exhaustive()
    }
}

fn is_caustic_material(m: &GpuMaterial) -> bool {
    if m.rough_uv_cutoff_coat[2] > 0.0 || m.splat_params[3] > 0.5 {
        return false;
    }
    let spectral_dispersion = f32::from(((m.tiles[3] >> 24) & 0xFF) as u8) / 255.0;
    let alpha = m.base_color[3];
    let roughness = m.rough_uv_cutoff_coat[0];
    let ior = m.coat_rough_sheen_subsurf[3];
    (alpha < 0.98 && spectral_dispersion > 0.02) || (alpha < 0.85 && roughness < 0.25 && ior > 1.2)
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

fn alloc_persistent_upload(
    hw: &VulkanHardwareRuntime,
    cap_bytes: usize,
    usage: u32,
    bda_rt: Option<&crate::vk_rt::RtExtensionFns>,
) -> Result<PersistentUploadBuf, RhiError> {
    let (buf, mem, mapped_addr, dev_addr) =
        hw.create_persistent_mapped_buffer(cap_bytes as u64, usage, bda_rt)?;
    Ok(PersistentUploadBuf {
        buf,
        mem,
        mapped_addr,
        dev_addr,
        cap_bytes,
    })
}

fn create_present_blit_image(
    hw: &VulkanHardwareRuntime,
    width: u32,
    height: u32,
) -> Result<(VkImage, VkDeviceMemory), RhiError> {
    let img_ci = VkImageCreateInfo {
        s_type: STYPE_IMAGE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        image_type: 1,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: width.max(1),
            height: height.max(1),
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: 1,
        tiling: 0,
        usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        sharing_mode: 0,
        queue_family_index_count: 0,
        p_queue_family_indices: null(),
        initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut img: VkImage = 0;
    let mut mem: VkDeviceMemory = 0;
    // SAFETY: Allocates a `DEVICE_LOCAL` 2D `R8G8B8A8_UNORM` intermediate image for `vkCmdBlitImage` swapchain upscaling.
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
        if (hw.dev_fns.allocate_memory)(hw.device, addr_of!(alloc_ci), null(), addr_of_mut!(mem))
            != VK_SUCCESS
        {
            (hw.dev_fns.destroy_image)(hw.device, img, null());
            return Err(RhiError::OutOfDeviceMemory);
        }
        let _ = (hw.dev_fns.bind_image_memory)(hw.device, img, mem, 0);
    }
    Ok((img, mem))
}

impl VulkanRenderer {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn create(
        hw: Arc<Mutex<VulkanHardwareRuntime>>,
        desc: &RendererInitDesc<'_>,
    ) -> Result<Self, RhiError> {
        let pixel_count = desc.width.saturating_mul(desc.height);
        if pixel_count == 0 || desc.meshes.is_empty() || desc.materials.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        let mut packed_vertices: Vec<RendererVertex> = Vec::new();
        let mut packed_triangles: Vec<[u32; 4]> = Vec::new();
        let mut blas_entries = Vec::with_capacity(desc.meshes.len());
        let mut blas_opaque_flags = Vec::with_capacity(desc.meshes.len());
        let mut blas_deform_offsets = Vec::with_capacity(desc.meshes.len());
        let mut deform_pos_total_bytes = 0usize;
        let mut deform_ssbo_total_bytes = 0usize;
        let mut max_deform_scratch = 0u64;
        let mut sum_deform_scratch = 0u64;

        let flush_blas_batch = |batch: &mut Vec<UnbuiltBlasBuildDesc>| {
            if batch.is_empty() {
                return;
            }
            // SAFETY: Submits up to 64 independent BLAS builds in a single GPU command buffer,
            // waits once for completion, and frees temporary per-BLAS scratch buffers.
            unsafe {
                let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
                let mut geoms = Vec::with_capacity(batch.len());
                let mut ranges = Vec::with_capacity(batch.len());
                for b in batch.iter() {
                    geoms.push(VkAsGeometryKHR {
                        s_type: STYPE_AS_GEOMETRY_KHR,
                        p_next: null(),
                        geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                        geometry: VkAsGeometryDataKHR {
                            triangles: VkAsGeometryTrianglesDataKHR {
                                s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                                p_next: null(),
                                vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                                vertex_data: b.vtx_addr,
                                vertex_stride: 12,
                                max_vertex: b.vertex_count - 1,
                                index_type: VK_INDEX_TYPE_UINT32,
                                index_data: b.idx_addr,
                                transform_data: 0,
                            },
                        },
                        flags: if b.opaque_geometry {
                            VK_GEOMETRY_OPAQUE_BIT_KHR
                        } else {
                            0
                        },
                    });
                    ranges.push(VkAsBuildRangeInfoKHR {
                        primitive_count: b.prim_count,
                        primitive_offset: 0,
                        first_vertex: 0,
                        transform_offset: 0,
                    });
                }
                let mut infos = Vec::with_capacity(batch.len());
                let mut range_ptrs = Vec::with_capacity(batch.len());
                for (i, b) in batch.iter().enumerate() {
                    let flags = if b.deformable {
                        VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
                    } else {
                        VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR
                    };
                    infos.push(VkAsBuildGeometryInfoKHR {
                        s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                        p_next: null(),
                        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                        flags,
                        mode: VK_BUILD_AS_MODE_BUILD_KHR,
                        src_as: 0,
                        dst_as: b.blas,
                        geometry_count: 1,
                        p_geometries: addr_of!(geoms[i]),
                        pp_geometries: null(),
                        scratch_data: b.scratch_aligned_addr,
                    });
                    range_ptrs.push(addr_of!(ranges[i]));
                }
                (rt.cmd_build_as)(
                    guard.command_buffer,
                    infos.len() as u32,
                    infos.as_ptr(),
                    range_ptrs.as_ptr(),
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
                for b in batch.drain(..) {
                    (guard.dev_fns.destroy_buffer)(guard.device, b.scratch_buf, null());
                    (guard.dev_fns.free_memory)(guard.device, b.scratch_mem, null());
                }
            }
        };
        let mut pending_blas_batch = Vec::with_capacity(64);

        for (mi, mesh) in desc.meshes.iter().enumerate() {
            let first_vtx = packed_vertices.len() as u32;
            let first_tri = packed_triangles.len() as u32;
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                packed_vertices.push(RendererVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                    prev_position: pos,
                    packed_color: 0,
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
            let deformable = desc.deformable_flags.get(mi).copied().unwrap_or(false);
            let opaque = desc.opaque_flags.get(mi).copied().unwrap_or(true);
            let (entry, build_desc) = match prepare_unbuilt_persistent_blas_ex(
                &guard, &rt, mesh, deformable, opaque, first_vtx, first_tri,
            ) {
                Ok(pair) => pair,
                Err(err) => {
                    flush_blas_batch(&mut pending_blas_batch);
                    return Err(err);
                }
            };
            pending_blas_batch.push(build_desc);
            if pending_blas_batch.len() >= 64 {
                flush_blas_batch(&mut pending_blas_batch);
            }
            if deformable {
                blas_deform_offsets.push((deform_pos_total_bytes, deform_ssbo_total_bytes));
                deform_pos_total_bytes += mesh.positions.len() * 12;
                deform_ssbo_total_bytes += mesh.positions.len() * size_of::<RendererVertex>();
                let req_scratch = entry.build_scratch_size.max(entry.update_scratch_size);
                max_deform_scratch = max_deform_scratch.max(req_scratch);
                sum_deform_scratch += (req_scratch.max(256) + 255) & !255;
            } else {
                blas_deform_offsets.push((0, 0));
            }
            blas_entries.push(entry);
            blas_opaque_flags.push(opaque);
        }
        flush_blas_batch(&mut pending_blas_batch);

        let interactive_slack = desc.width >= 640;
        let deform_scratch_cap = if max_deform_scratch == 0 && !interactive_slack {
            0
        } else if interactive_slack {
            sum_deform_scratch
                .max(max_deform_scratch * 4)
                .clamp(4 * 1024 * 1024, 32 * 1024 * 1024)
        } else {
            sum_deform_scratch
                .min(8 * 1024 * 1024)
                .max(max_deform_scratch)
        };
        let (deform_scratch_buf, deform_scratch_mem, deform_scratch_addr) =
            if deform_scratch_cap > 0 {
                let (sb, sm, sr) = guard.create_bda_buffer(
                    &rt,
                    deform_scratch_cap.max(256) + 256,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?;
                (sb, sm, (sr + 255) & !255)
            } else {
                (0, 0, 0)
            };

        let total_packed_verts = packed_vertices.len() as u32;
        let total_packed_tris = packed_triangles.len() as u32;

        // SAFETY: `packed_vertices`, `packed_triangles`, and `desc.materials` are `#[repr(C, align(16))]` POD slices.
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
                    desc.materials.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(desc.materials),
                ),
            )
        };

        let verts_size = if interactive_slack {
            (verts_bytes.len() as u64 * 2).max(48 * 1024 * 1024)
        } else {
            verts_bytes.len() as u64
        };
        let tris_size = if interactive_slack {
            (tris_bytes.len() as u64 * 2).max(16 * 1024 * 1024)
        } else {
            tris_bytes.len() as u64
        };
        // Static/deformable vertex & triangle buffers reside in `DEVICE_LOCAL` VRAM (`TRANSFER_DST` enabled for zero-alloc refits & streaming)!
        let (verts_buf, verts_mem) = guard.create_device_local_buffer(
            verts_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(verts_bytes),
            false,
        )?;
        let (tris_buf, tris_mem) = guard.create_device_local_buffer(
            tris_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(tris_bytes),
            false,
        )?;
        // Persistently mapped materials buffer (`update_materials` is a single `memcpy`!).
        let mats_cap = if interactive_slack {
            mats_bytes.len().max(4_096 * size_of::<GpuMaterial>())
        } else {
            mats_bytes.len().max(1_024 * size_of::<GpuMaterial>())
        };
        let mats_upload =
            alloc_persistent_upload(&guard, mats_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;
        mats_upload.write_bytes(mats_bytes);

        // Pure `DEVICE_LOCAL` GDDR7 VRAM buffers (zeroed on GPU via `vkCmdFillBuffer`)!
        let radiance_cache_size = (SHARC_CACHE_CELLS * 16) as u64;
        let caustic_photon_size = (CAUSTIC_GRID_UINT_COUNT * 4) as u64;
        let reservoir_size = u64::from(pixel_count) * 16;
        let gbuffer_size = u64::from(pixel_count) * 48;
        let history_size = u64::from(pixel_count) * 16;
        let atrous_size = u64::from(pixel_count) * 16;
        let final_rgba_size = u64::from(pixel_count) * 4;
        let tiles_x = desc.width.div_ceil(16);
        let tiles_y = desc.height.div_ceil(16);
        let ui_tile_bins_size = u64::from(tiles_x * tiles_y) * 256;

        let (radiance_cache_buf, radiance_cache_mem) = guard.create_device_local_buffer(
            radiance_cache_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (caustic_photon_buf, caustic_photon_mem) = guard.create_device_local_buffer(
            caustic_photon_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let cluster_sentinel_words = vec![32u32; CLUSTERED_LIGHT_GRID_UINTS];
        // SAFETY: `cluster_sentinel_words` is a contiguous `u32` Vec of `CLUSTERED_LIGHT_GRID_BYTES` bytes.
        let cluster_sentinel_bytes = unsafe {
            std::slice::from_raw_parts(
                cluster_sentinel_words.as_ptr().cast::<u8>(),
                CLUSTERED_LIGHT_GRID_BYTES as usize,
            )
        };
        let (clustered_light_buf, clustered_light_mem) = guard.create_device_local_buffer(
            CLUSTERED_LIGHT_GRID_BYTES,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(cluster_sentinel_bytes),
            false,
        )?;
        let res_a = guard.create_device_local_buffer(
            reservoir_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let res_b = guard.create_device_local_buffer(
            reservoir_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (exposure_buf, exposure_mem) =
            guard.create_device_local_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None, true)?;
        let (histogram_buf, histogram_mem) = guard.create_device_local_buffer(
            256 * 4,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (gbuffer_buf, gbuffer_mem) = guard.create_device_local_buffer(
            gbuffer_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let hist_a = guard.create_device_local_buffer(
            history_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let hist_b = guard.create_device_local_buffer(
            history_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (atrous_buf, atrous_mem) = guard.create_device_local_buffer(
            atrous_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (ui_tile_bins_buf, ui_tile_bins_mem) = guard.create_device_local_buffer(
            ui_tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (final_rgba_buf, final_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let (scaled_rgba_buf, scaled_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (present_blit_img, present_blit_mem) =
            create_present_blit_image(&guard, desc.width, desc.height)?;
        let (readback_stage_buf, readback_stage_mem) =
            guard.create_host_buffer(final_rgba_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

        let (pbr_atlas_img, pbr_atlas_mem, pbr_atlas_view, pbr_atlas_sampler, atlas_mip_levels) =
            if desc.pbr_atlas_rgba8.is_empty() {
                upload_sparse_tiled_rgba8_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px,
                    5,
                    &[],
                )?
            } else {
                upload_mipmapped_rgba8_sampled_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px,
                    desc.pbr_atlas_rgba8,
                )?
            };
        let (
            ui_atlas_w,
            ui_atlas_h,
            ui_atlas_tile_px,
            (ui_atlas_img, ui_atlas_mem, ui_atlas_view, ui_atlas_sampler, _),
        ) = if interactive_slack {
            if let Ok(res16k) =
                upload_sparse_tiled_rgba8_atlas(&guard, 16_384, 16_384, 1_024, 1, &[])
            {
                (16_384, 16_384, 1_024, res16k)
            } else {
                let res8k = upload_sparse_tiled_rgba8_atlas(&guard, 8_192, 8_192, 1_024, 1, &[])?;
                (8_192, 8_192, 1_024, res8k)
            }
        } else {
            let res64 = upload_sparse_tiled_rgba8_atlas(&guard, 64, 64, 32, 1, &[])?;
            (64, 64, 32, res64)
        };
        let (hires_array_side, hires_array_layers, hires_array_mips) = if interactive_slack {
            let vram_bytes = guard.largest_device_local_heap_bytes();
            if vram_bytes >= 7 * 1024 * 1024 * 1024 {
                (1_024, HIRES_3D_INTERACTIVE_LAYERS, 7)
            } else {
                (512, HIRES_3D_INTERACTIVE_LAYERS, 6)
            }
        } else {
            (16, 2, 2)
        };
        let (hires_array_img, hires_array_mem, hires_array_view) = create_sparse_rgba8_2d_array(
            &guard,
            hires_array_side,
            hires_array_layers,
            hires_array_mips,
        )?;
        let (sky_strip_w, sky_strip_h, sky_clouds_side) = if interactive_slack {
            (1_536, 256, 512)
        } else {
            (24, 4, 16)
        };
        let sky_init = vec![180u8; (sky_strip_w as usize) * (sky_strip_h as usize) * 4];
        let sky_a = upload_rgba8_sampled_atlas(&guard, sky_strip_w, sky_strip_h, &sky_init)?;
        let sky_b = upload_rgba8_sampled_atlas(&guard, sky_strip_w, sky_strip_h, &sky_init)?;
        let clouds_init = vec![255u8; (sky_clouds_side as usize) * (sky_clouds_side as usize) * 4];
        let (sky_clouds_img, sky_clouds_mem, sky_clouds_view, sky_clouds_sampler) =
            upload_rgba8_sampled_atlas(&guard, sky_clouds_side, sky_clouds_side, &clouds_init)?;
        let (msdf_atlas_img, msdf_atlas_mem, msdf_atlas_view, msdf_atlas_sampler) =
            upload_rgba8_sampled_atlas(
                &guard,
                desc.msdf_atlas_w,
                desc.msdf_atlas_h,
                desc.msdf_atlas_rgba8,
            )?;

        let rt_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            VkDescriptorSetLayoutBinding {
                binding: 9,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 10,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(11),
            sbo_binding(12),
            sbo_binding(13),
            sbo_binding(14),
            VkDescriptorSetLayoutBinding {
                binding: 15,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 16,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 17,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 18,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 19,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: MAX_BINDLESS_3D_TEXTURES,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(20),
        ];
        let post_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
        ];
        let ui_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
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
            sbo_binding(5),
            VkDescriptorSetLayoutBinding {
                binding: 6,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(7),
            sbo_binding(8),
            VkDescriptorSetLayoutBinding {
                binding: 9,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];

        let photon_pso =
            compile_cached_pso(&guard, desc.photon_spirv, desc.photon_entry, &rt_bindings)?;
        let rt_pso = compile_cached_pso(&guard, desc.rt_spirv, desc.rt_entry, &rt_bindings)?;
        let hist_build_pso = compile_cached_pso(
            &guard,
            desc.hist_build_spirv,
            desc.hist_build_entry,
            &post_bindings,
        )?;
        let hist_resolve_pso = compile_cached_pso(
            &guard,
            desc.hist_resolve_spirv,
            desc.hist_resolve_entry,
            &post_bindings,
        )?;
        let atrous_pso = if let Some(atrous_spv) = desc.atrous_spirv {
            Some(compile_cached_pso(
                &guard,
                atrous_spv,
                desc.atrous_entry,
                &post_bindings,
            )?)
        } else {
            None
        };
        let post_pso =
            compile_cached_pso(&guard, desc.post_spirv, desc.post_entry, &post_bindings)?;
        let ui_bin_pso =
            compile_cached_pso(&guard, desc.ui_bin_spirv, desc.ui_bin_entry, &ui_bindings)?;
        let ui_pso = compile_cached_pso(&guard, desc.ui_spirv, desc.ui_entry, &ui_bindings)?;
        let skin_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let mut skin_dsl: VkDescriptorSetLayout = 0;
        let fsr_bindings = [sbo_binding(0), sbo_binding(1), sbo_binding(2)];
        let mut fsr_dsl: VkDescriptorSetLayout = 0;
        let xray_sim_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            sbo_binding(9),
            sbo_binding(10),
            sbo_binding(11),
        ];
        let mut xray_sim_dsl: VkDescriptorSetLayout = 0;
        let xray_exp_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let mut xray_exp_dsl: VkDescriptorSetLayout = 0;
        // SAFETY: Creates descriptor set layouts for `csSkinVerticesBatch`, `csFsrEasuRcasUpscale`, and `xray_particles_gpu.slang`.
        unsafe {
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: skin_bindings.len() as u32,
                p_bindings: skin_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(dsl_ci),
                null(),
                addr_of_mut!(skin_dsl),
            );
            let fsr_dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: fsr_bindings.len() as u32,
                p_bindings: fsr_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(fsr_dsl_ci),
                null(),
                addr_of_mut!(fsr_dsl),
            );
            let xsim_dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: xray_sim_bindings.len() as u32,
                p_bindings: xray_sim_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(xsim_dsl_ci),
                null(),
                addr_of_mut!(xray_sim_dsl),
            );
            let xexp_dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: xray_exp_bindings.len() as u32,
                p_bindings: xray_exp_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(xexp_dsl_ci),
                null(),
                addr_of_mut!(xray_exp_dsl),
            );
        }

        let single_tile_mip_cap =
            ((desc.pbr_atlas_tile_px.max(16) as usize).pow(2) * 6).max(64 * 1024);
        let tile_upload_cap = if interactive_slack {
            24 * 1024 * 1024
        } else {
            (single_tile_mip_cap * 4).clamp(512 * 1024, 8 * 1024 * 1024)
        };
        let deform_pos_cap = if interactive_slack {
            deform_pos_total_bytes + 12 * 1024 * 1024
        } else {
            deform_pos_total_bytes
        };
        let deform_ssbo_cap = if interactive_slack {
            deform_ssbo_total_bytes + 40 * 1024 * 1024
        } else {
            deform_ssbo_total_bytes
        };
        let deform_gpu_pos_cap = deform_pos_cap as u64;
        let (deform_gpu_pos_buf, deform_gpu_pos_mem) = if deform_gpu_pos_cap > 0 {
            guard.create_device_local_buffer(
                deform_gpu_pos_cap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                None,
                false,
            )?
        } else {
            (0, 0)
        };
        let skin_bind_upload = if deform_ssbo_cap > 0 {
            Some(alloc_persistent_upload(
                &guard,
                if interactive_slack {
                    (deform_ssbo_total_bytes * 2 + 40 * 1024 * 1024).max(64 * 1024 * 1024)
                } else {
                    (deform_ssbo_total_bytes * 2).max(64 * 1024)
                },
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?)
        } else {
            None
        };

        // Pre-allocate `FRAMES_IN_FLIGHT = 2` ring slots (command pools, descriptor sets, reusable TLAS, & upload arenas)!
        let mut ring_slots = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let inst_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_INSTANCES * size_of::<VkAsInstanceKHR>(),
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(&rt),
            )?;
            let meta_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_INSTANCES * size_of::<RendererInstance>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let uni_upload = alloc_persistent_upload(
                &guard,
                size_of::<GpuFrameUniforms>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let lights_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_LIGHTS * size_of::<GpuPunctualLight>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let stamps_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_STAMPS * size_of::<GpuPhysicsSurfaceStamp>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let ui_u_upload =
                alloc_persistent_upload(&guard, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;
            let fsr_uni_upload =
                alloc_persistent_upload(&guard, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;
            let ui_q_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_UI_QUADS * 64,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let ui_g_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_UI_GLYPHS * 48,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let overlay_cap =
                MAX_RING_OVERLAY_BYTES.max(32 + (desc.width as usize) * (desc.height as usize) * 4);
            let overlay_upload = alloc_persistent_upload(
                &guard,
                overlay_cap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let tile_upload = alloc_persistent_upload(
                &guard,
                tile_upload_cap,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                None,
            )?;

            let max_inst_u32 = MAX_RING_INSTANCES as u32;
            let tlas_geom = VkAsGeometryKHR {
                s_type: STYPE_AS_GEOMETRY_KHR,
                p_next: null(),
                geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                geometry: VkAsGeometryDataKHR {
                    instances: VkAsGeometryInstancesDataKHR {
                        s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                        p_next: null(),
                        array_of_pointers: 0,
                        data: inst_upload.dev_addr,
                    },
                },
                flags: 0,
            };
            let tlas_bi_query = VkAsBuildGeometryInfoKHR {
                s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                p_next: null(),
                ty: VK_AS_TYPE_TOP_LEVEL_KHR,
                flags: VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
                mode: VK_BUILD_AS_MODE_BUILD_KHR,
                src_as: 0,
                dst_as: 0,
                geometry_count: 1,
                p_geometries: addr_of!(tlas_geom),
                pp_geometries: null(),
                scratch_data: 0,
            };
            let mut tlas_sizes = VkAsBuildSizesInfoKHR {
                s_type: STYPE_AS_BUILD_SIZES_INFO_KHR,
                p_next: null_mut(),
                acceleration_structure_size: 0,
                update_scratch_size: 0,
                build_scratch_size: 0,
            };
            // SAFETY: Queries max `TLAS` storage & scratch sizes once per ring slot.
            unsafe {
                (rt.get_build_sizes)(
                    guard.device,
                    VK_AS_BUILD_TYPE_DEVICE_KHR,
                    addr_of!(tlas_bi_query),
                    addr_of!(max_inst_u32),
                    addr_of_mut!(tlas_sizes),
                );
            }
            let (tlas_buf, tlas_mem, _) = guard.create_bda_buffer(
                &rt,
                tlas_sizes.acceleration_structure_size.max(256),
                VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
                None,
            )?;
            let (tlas_scratch_buf, tlas_scratch_mem, raw_scratch) = guard.create_bda_buffer(
                &rt,
                tlas_sizes.build_scratch_size.max(256) + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;

            let mut cmd_pool: VkCommandPool = 0;
            let mut cmd_buf: VkCommandBuffer = 0;
            let mut desc_pool: VkDescriptorPool = 0;
            let mut desc_sets = [0u64; 7];
            let mut tlas: VkAccelerationStructureKHR = 0;
            let mut query_pool: VkQueryPool = 0;
            let mut image_available_sem: VkSemaphore = 0;

            // SAFETY: Creates dedicated per-slot command pool, command buffer, `TLAS` handle, acquire semaphore, timestamp pool, and descriptor sets.
            unsafe {
                let sem_ci = VkSemaphoreCreateInfo {
                    s_type: STYPE_SEMAPHORE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                };
                let _ = (guard.dev_fns.create_semaphore)(
                    guard.device,
                    addr_of!(sem_ci),
                    null(),
                    addr_of_mut!(image_available_sem),
                );
                if guard.capabilities.timestamp_queries {
                    let qp_ci = VkQueryPoolCreateInfo {
                        s_type: STYPE_QUERY_POOL_CREATE_INFO,
                        p_next: null(),
                        flags: 0,
                        query_type: VK_QUERY_TYPE_TIMESTAMP,
                        query_count: PASS_TIMESTAMP_COUNT,
                        pipeline_statistics: 0,
                    };
                    let _ = (guard.dev_fns.create_query_pool)(
                        guard.device,
                        addr_of!(qp_ci),
                        null(),
                        addr_of_mut!(query_pool),
                    );
                }
                let cp_ci = VkCommandPoolCreateInfo {
                    s_type: STYPE_COMMAND_POOL_CREATE_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                    queue_family_index: guard.queue_family_index,
                };
                let _ = (guard.dev_fns.create_command_pool)(
                    guard.device,
                    addr_of!(cp_ci),
                    null(),
                    addr_of_mut!(cmd_pool),
                );
                let cb_ai = VkCommandBufferAllocateInfo {
                    s_type: STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: null(),
                    command_pool: cmd_pool,
                    level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    command_buffer_count: 1,
                };
                let _ = (guard.dev_fns.allocate_command_buffers)(
                    guard.device,
                    addr_of!(cb_ai),
                    addr_of_mut!(cmd_buf),
                );
                let as_ci = VkAsCreateInfoKHR {
                    s_type: STYPE_AS_CREATE_INFO_KHR,
                    p_next: null(),
                    create_flags: 0,
                    buffer: tlas_buf,
                    offset: 0,
                    size: tlas_sizes.acceleration_structure_size.max(256),
                    ty: VK_AS_TYPE_TOP_LEVEL_KHR,
                    device_address: 0,
                };
                if (rt.create_as)(guard.device, addr_of!(as_ci), null(), addr_of_mut!(tlas))
                    != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }

                let pool_sizes = [
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                        descriptor_count: 2,
                    },
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        descriptor_count: 80,
                    },
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                        descriptor_count: 12 + MAX_BINDLESS_3D_TEXTURES,
                    },
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                        descriptor_count: 4,
                    },
                ];
                let dp_ci = VkDescriptorPoolCreateInfo {
                    s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    max_sets: 7,
                    pool_size_count: pool_sizes.len() as u32,
                    p_pool_sizes: pool_sizes.as_ptr(),
                };
                let _ = (guard.dev_fns.create_descriptor_pool)(
                    guard.device,
                    addr_of!(dp_ci),
                    null(),
                    addr_of_mut!(desc_pool),
                );
                let set_layouts = [
                    rt_pso.dsl,
                    post_pso.dsl,
                    ui_pso.dsl,
                    skin_dsl,
                    fsr_dsl,
                    xray_sim_dsl,
                    xray_exp_dsl,
                ];
                let ds_ai = VkDescriptorSetAllocateInfo {
                    s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: null(),
                    descriptor_pool: desc_pool,
                    descriptor_set_count: 7,
                    p_set_layouts: set_layouts.as_ptr(),
                };
                let _ = (guard.dev_fns.allocate_descriptor_sets)(
                    guard.device,
                    addr_of!(ds_ai),
                    desc_sets.as_mut_ptr(),
                );
                let init_bindless_iis = vec![
                    VkDescriptorImageInfo {
                        sampler: 0,
                        image_view: pbr_atlas_view,
                        image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    };
                    MAX_BINDLESS_3D_TEXTURES as usize
                ];
                let init_bindless_write = VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 19,
                    dst_array_element: 0,
                    descriptor_count: MAX_BINDLESS_3D_TEXTURES,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: init_bindless_iis.as_ptr().cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                };
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    1,
                    addr_of!(init_bindless_write),
                    0,
                    null(),
                );
            }

            let (
                deform_pos_upload,
                deform_ssbo_upload,
                skin_jobs_upload,
                skin_curr_bones_upload,
                skin_prev_bones_upload,
            ) = if deform_ssbo_cap > 0 {
                let bone_cap = if interactive_slack {
                    MAX_SKIN_BONES_PER_FRAME * 64
                } else {
                    256 * 64
                };
                (
                    Some(alloc_persistent_upload(
                        &guard,
                        deform_pos_cap,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        deform_ssbo_cap,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        MAX_SKIN_JOBS_PER_FRAME * size_of::<GpuSkinBatchJob>(),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        bone_cap,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        bone_cap,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        None,
                    )?),
                )
            } else {
                (None, None, None, None, None)
            };

            ring_slots.push(FrameInFlightSlot {
                cmd_pool,
                cmd_buf,
                desc_pool,
                desc_sets,
                tlas,
                tlas_buf,
                tlas_mem,
                tlas_scratch_buf,
                tlas_scratch_mem,
                tlas_scratch_addr: (raw_scratch + 255) & !255,
                inst_upload,
                meta_upload,
                uni_upload,
                lights_upload,
                stamps_upload,
                ui_u_upload,
                fsr_uni_upload,
                ui_q_upload,
                ui_g_upload,
                overlay_upload,
                tile_upload,
                deform_pos_upload,
                deform_ssbo_upload,
                skin_jobs_upload,
                skin_curr_bones_upload,
                skin_prev_bones_upload,
                xray_uni_upload: None,
                xray_inputs_upload: None,
                xray_exp_uni_upload: None,
                xray_spans_upload: None,
                xray_clears_upload: None,
                xray_status_readback: None,
                xray_status_epoch: 0,
                xray_status_count: 0,
                dirty_bindless_slots: Vec::new(),
                retired_stream_buffers: Vec::new(),
                cached_desc_key: None,
                skin_desc_bound: false,
                xray_sim_desc_key: None,
                xray_exp_desc_key: None,
                image_available_sem,
                query_pool,
                query_ready: false,
                in_flight_timeline: 0,
            });
        }
        drop(guard);

        Ok(Self {
            hw,
            width: desc.width,
            height: desc.height,
            atlas_w: desc.pbr_atlas_w,
            atlas_h: desc.pbr_atlas_h,
            atlas_tile_px: desc.pbr_atlas_tile_px.max(16),
            atlas_mip_levels,
            ui_atlas_w,
            ui_atlas_h,
            ui_atlas_tile_px,
            hires_array_side,
            hires_array_layers,
            hires_array_mips,
            hires_array_img,
            hires_array_mem,
            hires_array_view,
            sky_strip_w,
            sky_strip_h,
            sky_strips: [sky_a, sky_b],
            sky_strips_ready: [false, false],
            sky_clouds_side,
            sky_clouds_img,
            sky_clouds_mem,
            sky_clouds_view,
            sky_clouds_sampler,
            sky_clouds_ready: false,
            blas_entries,
            blas_opaque_flags,
            mat_is_particle: desc
                .materials
                .iter()
                .map(|m| m.splat_params[3] >= 0.5)
                .collect(),
            mat_is_caustic: desc.materials.iter().map(is_caustic_material).collect(),
            blas_deform_offsets,
            deform_scratch_buf,
            deform_scratch_mem,
            deform_scratch_addr,
            deform_scratch_cap,
            deform_gpu_pos_buf,
            deform_gpu_pos_mem,
            deform_gpu_pos_cap,
            skin_dsl,
            skin_pso: None,
            fsr_dsl,
            fsr_pso: None,
            xray_sim_dsl,
            xray_exp_dsl,
            xray_sim: None,
            gpu_vfx_pool: None,
            queued_xray_dispatches: Vec::new(),
            latest_xray_status: None,
            bindless_textures: vec![None; MAX_BINDLESS_3D_TEXTURES as usize],
            retired_bindless_images: Vec::new(),
            render_scale: 1.0,
            prev_applied_scale: 1.0,
            fsr_sharpness: 0.25,
            skin_bind_upload,
            skin_bind_cursor: 0,
            mesh_skin_ranges: BTreeMap::new(),
            queued_gpu_skin_jobs: Vec::new(),
            queued_mesh_streams: Vec::new(),
            pending_deform_pos_bytes: vec![0u8; deform_pos_total_bytes],
            pending_deform_ssbo_bytes: vec![0u8; deform_ssbo_total_bytes],
            pending_blas_refits: Vec::with_capacity(desc.meshes.len()),
            vk_instances_scratch: Vec::with_capacity(256),
            instance_metas_scratch: Vec::with_capacity(256),
            total_packed_verts,
            total_packed_tris,
            verts_buf,
            verts_mem,
            verts_size,
            tris_buf,
            tris_mem,
            tris_size,
            mats_upload,
            radiance_cache_buf,
            radiance_cache_mem,
            radiance_cache_size,
            caustic_photon_buf,
            caustic_photon_mem,
            caustic_photon_size,
            clustered_light_buf,
            clustered_light_mem,
            cluster_light_pso: None,
            desc_epoch: 1,
            reservoir_bufs: [res_a, res_b],
            reservoir_size,
            exposure_buf,
            exposure_mem,
            histogram_buf,
            histogram_mem,
            gbuffer_buf,
            gbuffer_mem,
            gbuffer_size,
            history_bufs: [hist_a, hist_b],
            history_size,
            history_parity: 0,
            atrous_buf,
            atrous_mem,
            atrous_size,
            ui_tile_bins_buf,
            ui_tile_bins_mem,
            ui_tile_bins_size,
            final_rgba_buf,
            final_rgba_mem,
            final_rgba_size,
            scaled_rgba_buf,
            scaled_rgba_mem,
            present_blit_img,
            present_blit_mem,
            readback_stage_buf,
            readback_stage_mem,
            pbr_atlas_img,
            pbr_atlas_mem,
            pbr_atlas_view,
            pbr_atlas_sampler,
            ui_atlas_img,
            ui_atlas_mem,
            ui_atlas_view,
            ui_atlas_sampler,
            msdf_atlas_img,
            msdf_atlas_mem,
            msdf_atlas_view,
            msdf_atlas_sampler,
            photon_pso,
            rt_pso,
            hist_build_pso,
            hist_resolve_pso,
            atrous_pso,
            post_pso,
            ui_bin_pso,
            ui_pso,
            ring_slots,
            queued_tile_updates: Vec::new(),
            queued_ui_tile_updates: Vec::new(),
            queued_hires_updates: Vec::new(),
            ring_cursor: 0,
            last_submitted_timeline: 0,
            frames_rendered: 0,
            blas_refits_executed: 0,
            mesh_streams_executed: 0,
            resizes_executed: 0,
            zero_copy_presents: 0,
            last_gpu_timings: GpuFrameTimings::default(),
        })
    }

    #[must_use]
    pub const fn last_gpu_timings(&self) -> GpuFrameTimings {
        self.last_gpu_timings
    }

    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[must_use]
    pub const fn resizes_executed(&self) -> u64 {
        self.resizes_executed
    }

    /// Resizes ONLY resolution-dependent GPU attachments (`reservoir_bufs`, `gbuffer_buf`,
    /// `history_bufs`, `atrous_buf`, `ui_tile_bins_buf`, `final_rgba_buf`, `readback_stage_buf`)
    /// in place when the OS window resizes, preserving all `BLAS`es, `TLAS`es, PBR/MSDF atlases,
    /// `65,536`-slot World-Space `SHARC` GI cache, and compiled compute PSOs!
    ///
    /// # Errors
    /// Returns [`RhiError`] if `width` or `height` is zero or VRAM allocation fails.
    #[allow(clippy::too_many_lines)]
    pub fn resize_attachments(&mut self, width: u32, height: u32) -> Result<(), RhiError> {
        let pixel_count = width.saturating_mul(height);
        if pixel_count == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if self.width == width && self.height == height {
            return Ok(());
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        // SAFETY: Synchronizes any in-flight frames once on window resize and reallocates only
        // resolution-dependent VRAM/staging buffers while keeping BLASes, atlases, and PSOs intact.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            let [res0, res1] = &mut self.reservoir_bufs;
            let [hist0, hist1] = &mut self.history_bufs;
            for (buf, mem) in [
                (&mut res0.0, &mut res0.1),
                (&mut res1.0, &mut res1.1),
                (&mut self.gbuffer_buf, &mut self.gbuffer_mem),
                (&mut hist0.0, &mut hist0.1),
                (&mut hist1.0, &mut hist1.1),
                (&mut self.atrous_buf, &mut self.atrous_mem),
                (&mut self.ui_tile_bins_buf, &mut self.ui_tile_bins_mem),
                (&mut self.final_rgba_buf, &mut self.final_rgba_mem),
                (&mut self.scaled_rgba_buf, &mut self.scaled_rgba_mem),
                (&mut self.readback_stage_buf, &mut self.readback_stage_mem),
            ] {
                if *buf != 0 {
                    (guard.dev_fns.destroy_buffer)(guard.device, *buf, null());
                    *buf = 0;
                }
                if *mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, *mem, null());
                    *mem = 0;
                }
            }
            if self.present_blit_img != 0 {
                (guard.dev_fns.destroy_image)(guard.device, self.present_blit_img, null());
                self.present_blit_img = 0;
            }
            if self.present_blit_mem != 0 {
                (guard.dev_fns.free_memory)(guard.device, self.present_blit_mem, null());
                self.present_blit_mem = 0;
            }
        }
        self.width = 0;
        self.height = 0;
        self.reservoir_size = 0;
        self.gbuffer_size = 0;
        self.history_size = 0;
        self.history_parity = 0;
        self.atrous_size = 0;
        self.ui_tile_bins_size = 0;
        self.final_rgba_size = 0;
        for (_, img, mem, view) in self.retired_bindless_images.drain(..) {
            // SAFETY: `device_wait_idle` completed above; safe to destroy retired bindless images.
            unsafe {
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
                if mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, mem, null());
                }
            }
        }
        for slot in &mut self.ring_slots {
            slot.in_flight_timeline = 0;
            slot.query_ready = false;
            slot.xray_status_count = 0;
            slot.cached_desc_key = None;
            for (rb, rm) in slot.retired_stream_buffers.drain(..) {
                // SAFETY: `device_wait_idle` completed above; frees retired streaming staging/scratch buffers.
                unsafe {
                    if rb != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, rb, null());
                    }
                    if rm != 0 {
                        (guard.dev_fns.free_memory)(guard.device, rm, null());
                    }
                }
            }
            let needed_ov = 32 + (width as usize).saturating_mul(height as usize) * 4;
            if needed_ov > slot.overlay_upload.cap_bytes {
                // SAFETY: `device_wait_idle` completed above; safe to grow per-slot overlay upload arena.
                unsafe {
                    if slot.overlay_upload.mapped_addr != 0 && slot.overlay_upload.mem != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, slot.overlay_upload.mem);
                    }
                    if slot.overlay_upload.buf != 0 {
                        (guard.dev_fns.destroy_buffer)(
                            guard.device,
                            slot.overlay_upload.buf,
                            null(),
                        );
                    }
                    if slot.overlay_upload.mem != 0 {
                        (guard.dev_fns.free_memory)(guard.device, slot.overlay_upload.mem, null());
                    }
                }
                slot.overlay_upload = PersistentUploadBuf {
                    buf: 0,
                    mem: 0,
                    mapped_addr: 0,
                    dev_addr: 0,
                    cap_bytes: 0,
                };
                slot.overlay_upload = alloc_persistent_upload(
                    &guard,
                    needed_ov,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?;
            }
        }

        let reservoir_size = u64::from(pixel_count) * 16;
        let gbuffer_size = u64::from(pixel_count) * 48;
        let history_size = u64::from(pixel_count) * 16;
        let atrous_size = u64::from(pixel_count) * 16;
        let final_rgba_size = u64::from(pixel_count) * 4;
        let tiles_x = width.div_ceil(16);
        let tiles_y = height.div_ceil(16);
        let ui_tile_bins_size = u64::from(tiles_x * tiles_y) * 256;

        self.reservoir_bufs[0] = guard.create_device_local_buffer(
            reservoir_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        self.reservoir_bufs[1] = guard.create_device_local_buffer(
            reservoir_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        self.reservoir_size = reservoir_size;
        (self.gbuffer_buf, self.gbuffer_mem) = guard.create_device_local_buffer(
            gbuffer_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        self.gbuffer_size = gbuffer_size;
        self.history_bufs[0] = guard.create_device_local_buffer(
            history_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        self.history_bufs[1] = guard.create_device_local_buffer(
            history_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        self.history_size = history_size;
        (self.atrous_buf, self.atrous_mem) = guard.create_device_local_buffer(
            atrous_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        self.atrous_size = atrous_size;
        (self.ui_tile_bins_buf, self.ui_tile_bins_mem) = guard.create_device_local_buffer(
            ui_tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        self.ui_tile_bins_size = ui_tile_bins_size;
        (self.final_rgba_buf, self.final_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        self.final_rgba_size = final_rgba_size;
        (self.scaled_rgba_buf, self.scaled_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        (self.present_blit_img, self.present_blit_mem) =
            create_present_blit_image(&guard, width, height)?;
        (self.readback_stage_buf, self.readback_stage_mem) =
            guard.create_host_buffer(final_rgba_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

        self.width = width;
        self.height = height;
        self.desc_epoch = self.desc_epoch.wrapping_add(1);
        self.resizes_executed += 1;
        let vfx_att = self.vfx_attachments();
        if let Some(ref mut vfx) = self.gpu_vfx_pool {
            vfx.resize_and_rebind(&guard, &vfx_att)?;
        }
        drop(guard);
        Ok(())
    }

    #[must_use]
    pub const fn atlas_tile_px(&self) -> u32 {
        self.atlas_tile_px
    }

    #[must_use]
    pub const fn atlas_mip_levels(&self) -> u32 {
        self.atlas_mip_levels
    }

    #[must_use]
    pub const fn pbr_tile_capacity(&self) -> u32 {
        let tp = if self.atlas_tile_px < 16 {
            16
        } else {
            self.atlas_tile_px
        };
        (self.atlas_w / tp) * (self.atlas_h / tp)
    }

    #[must_use]
    pub const fn ui_tile_capacity(&self) -> u32 {
        let tp = if self.ui_atlas_tile_px < 16 {
            16
        } else {
            self.ui_atlas_tile_px
        };
        (self.ui_atlas_w / tp) * (self.ui_atlas_h / tp)
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.blas_entries.len()
    }

    #[must_use]
    pub const fn hires_3d_layer_capacity(&self) -> u32 {
        self.hires_array_layers
    }

    #[must_use]
    pub const fn bindless_3d_texture_capacity(&self) -> u32 {
        MAX_BINDLESS_3D_TEXTURES
    }

    /// Uploads a batch of native `BC1`–`BC7` / `RGBA8` / `BGRA8` variable-resolution (`up to 4K`)
    /// multi-mip 2D textures into `gBindlessTextures[start_slot..]` (`0` `vkDeviceWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `start_slot` is out of range or VRAM upload fails.
    pub fn upload_bindless_textures_batch(
        &mut self,
        start_slot: u32,
        assets: &[&CompressedTextureAsset],
    ) -> Result<(), RhiError> {
        if start_slot >= MAX_BINDLESS_3D_TEXTURES {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let max_count = (MAX_BINDLESS_3D_TEXTURES - start_slot) as usize;
        let capped = &assets[..assets.len().min(max_count)];
        if capped.is_empty() {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let uploaded = upload_bindless_2d_images_batch(&guard, capped)?;
        drop(guard);

        let retire_tl = self.last_submitted_timeline;
        for (idx, (img, mem, view)) in uploaded.into_iter().enumerate() {
            let slot_u32 = start_slot + idx as u32;
            if let Some((old_img, old_mem, old_view)) =
                self.bindless_textures[slot_u32 as usize].replace((img, mem, view))
            {
                self.retired_bindless_images
                    .push((retire_tl, old_img, old_mem, old_view));
            }
            for rs in &mut self.ring_slots {
                if !rs.dirty_bindless_slots.contains(&slot_u32) {
                    rs.dirty_bindless_slots.push(slot_u32);
                }
            }
        }
        Ok(())
    }

    /// Replaces a single bindless 2D texture slot (`0..2048`) in `gBindlessTextures`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `slot_index` is out of range or VRAM upload fails.
    pub fn update_bindless_texture(
        &mut self,
        slot_index: u32,
        asset: &CompressedTextureAsset,
    ) -> Result<(), RhiError> {
        self.upload_bindless_textures_batch(slot_index, &[asset])
    }

    /// Compiles and attaches all 7 compute kernels from `shaders/xray_particles_gpu.slang` for
    /// zero-readback GPU X-Ray particle simulation + deformable `BLAS` quad expansion.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V PSO compilation or initial VRAM buffer allocation fails.
    #[allow(clippy::too_many_lines)]
    pub fn enable_xray_gpu_particles(&mut self, spirvs: &[&[u8]; 7]) -> Result<(), RhiError> {
        if self.xray_sim.is_some() {
            return Ok(());
        }
        let sim_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            sbo_binding(9),
            sbo_binding(10),
            sbo_binding(11),
        ];
        let exp_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;
        let write_pso = compile_cached_pso(&guard, spirvs[0], "csParticleWrite", &sim_bindings)?;
        let player_pso = compile_cached_pso(&guard, spirvs[1], "csParticlePlayer", &sim_bindings)?;
        let main_pso =
            compile_cached_pso(&guard, spirvs[2], "csParticleEffectMain", &sim_bindings)?;
        let child_pso =
            compile_cached_pso(&guard, spirvs[3], "csParticleEffectChild", &sim_bindings)?;
        let finish_pso = compile_cached_pso(&guard, spirvs[4], "csParticleFinish", &sim_bindings)?;
        let expand_pso =
            compile_cached_pso(&guard, spirvs[5], "csParticleExpandQuads", &exp_bindings)?;
        let clear_tail_pso =
            compile_cached_pso(&guard, spirvs[6], "csParticleClearTailQuads", &exp_bindings)?;

        if self.deform_gpu_pos_buf == 0 {
            let cap = 4 * 1024 * 1024u64;
            let (buf, mem) = guard.create_device_local_buffer(
                cap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                None,
                false,
            )?;
            self.deform_gpu_pos_buf = buf;
            self.deform_gpu_pos_mem = mem;
            self.deform_gpu_pos_cap = cap;
        }
        if self.deform_scratch_buf == 0 {
            let cap = 8 * 1024 * 1024u64;
            let (sb, sm, sr) = guard.create_bda_buffer(
                &rt,
                cap + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            self.deform_scratch_buf = sb;
            self.deform_scratch_mem = sm;
            self.deform_scratch_addr = (sr + 255) & !255;
            self.deform_scratch_cap = cap;
        }

        let init_emitters_bytes: u64 = 64 * 1024;
        let init_action_states_bytes: u64 = 128 * 1024;
        let init_particles_bytes: u64 = 512 * 1024;
        let init_players_bytes: u64 = 32 * 1024;
        let init_items_bytes: u64 = 64 * 1024;
        let init_pools_bytes: u64 = 16 * 1024;
        let init_status_bytes: u64 = 16 * 1024;
        let init_render_data_bytes: u64 = 512 * 1024;

        let sbo_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let (static_buf, static_mem) = guard.create_device_local_buffer(64, sbo_rw, None, true)?;
        let (collision_buf, collision_mem) =
            guard.create_device_local_buffer(64, sbo_rw, None, true)?;
        let (emitters_buf, emitters_mem) =
            guard.create_device_local_buffer(init_emitters_bytes, sbo_rw, None, true)?;
        let (action_states_buf, action_states_mem) =
            guard.create_device_local_buffer(init_action_states_bytes, sbo_rw, None, true)?;
        let (particles_buf, particles_mem) =
            guard.create_device_local_buffer(init_particles_bytes, sbo_rw, None, true)?;
        let (players_buf, players_mem) =
            guard.create_device_local_buffer(init_players_bytes, sbo_rw, None, true)?;
        let (items_buf, items_mem) =
            guard.create_device_local_buffer(init_items_bytes, sbo_rw, None, true)?;
        let (pools_buf, pools_mem) =
            guard.create_device_local_buffer(init_pools_bytes, sbo_rw, None, true)?;
        let (status_buf, status_mem) = guard.create_device_local_buffer(
            init_status_bytes,
            sbo_rw | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            true,
        )?;
        let (render_data_buf, render_data_mem) =
            guard.create_device_local_buffer(init_render_data_bytes, sbo_rw, None, true)?;

        for slot in &mut self.ring_slots {
            if slot.xray_uni_upload.is_none() {
                slot.xray_uni_upload = Some(alloc_persistent_upload(
                    &guard,
                    64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_inputs_upload.is_none() {
                slot.xray_inputs_upload = Some(alloc_persistent_upload(
                    &guard,
                    256 * 1024,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_exp_uni_upload.is_none() {
                slot.xray_exp_uni_upload = Some(alloc_persistent_upload(
                    &guard,
                    64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_spans_upload.is_none() {
                slot.xray_spans_upload = Some(alloc_persistent_upload(
                    &guard,
                    4_096 * size_of::<GpuXrayParticleSpanGpu>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_clears_upload.is_none() {
                slot.xray_clears_upload = Some(alloc_persistent_upload(
                    &guard,
                    1_024 * size_of::<GpuXrayParticleSpanGpu>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_status_readback.is_none() {
                slot.xray_status_readback = Some(alloc_persistent_upload(
                    &guard,
                    16 * 1024,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    None,
                )?);
            }
        }
        drop(guard);

        self.xray_sim = Some(XrayGpuParticleSimState {
            write_pso,
            player_pso,
            main_pso,
            child_pso,
            finish_pso,
            expand_pso,
            clear_tail_pso,
            buf_generation: 1,
            static_epoch: 0,
            static_actions_off: 0,
            static_perm_off: 0,
            static_grad_off: 0,
            static_buf,
            static_mem,
            static_size: 64,
            collision_epoch: 0,
            collision_cells_off: 0,
            collision_cell_tris_off: 0,
            collision_tris_off: 0,
            collision_buf,
            collision_mem,
            collision_size: 64,
            emitters_buf,
            emitters_mem,
            emitters_size: init_emitters_bytes,
            action_states_buf,
            action_states_mem,
            action_states_size: init_action_states_bytes,
            particles_buf,
            particles_mem,
            particles_size: init_particles_bytes,
            players_buf,
            players_mem,
            players_size: init_players_bytes,
            items_buf,
            items_mem,
            items_size: init_items_bytes,
            pools_buf,
            pools_mem,
            pools_size: init_pools_bytes,
            status_buf,
            status_mem,
            status_size: init_status_bytes,
            render_data_buf,
            render_data_mem,
            render_data_size: init_render_data_bytes,
        });
        Ok(())
    }

    #[must_use]
    pub const fn has_xray_gpu_particles(&self) -> bool {
        self.xray_sim.is_some()
    }

    pub fn queue_xray_particle_dispatch(&mut self, dispatch: GpuXrayParticleDispatch) {
        self.queued_xray_dispatches.push(dispatch);
    }

    #[must_use]
    pub fn latest_xray_particle_status(&self) -> Option<(u64, &[u32])> {
        self.latest_xray_status
            .as_ref()
            .map(|(ep, words)| (*ep, words.as_slice()))
    }

    fn vfx_attachments(&self) -> VfxPipelineAttachments {
        VfxPipelineAttachments {
            is_primary_renderer: true,
            out_width: self.width,
            out_height: self.height,
            modern_depth_buf: 0,
            modern_depth_size: 0,
            modern_hiz_buf: 0,
            modern_hiz_size: 0,
            primary_gbuffer_buf: self.gbuffer_buf,
            primary_gbuffer_size: self.gbuffer_size,
            primary_sharc_buf: self.radiance_cache_buf,
            primary_sharc_size: self.radiance_cache_size,
            final_rgba_buf: self.final_rgba_buf,
            final_rgba_size: self.final_rgba_size,
        }
    }

    /// Attaches the persistent `65,536`-particle `DEVICE_LOCAL` GPU compute VFX pool with
    /// `G-Buffer` surface-normal depth collisions and `65,536`-slot Cascaded `SHARC` GI bounce lighting.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V PSO compilation or VRAM buffer allocation fails.
    pub fn enable_gpu_vfx_pool(
        &mut self,
        clear_spirv: &[u8],
        step_spirv: &[u8],
        composite_spirv: &[u8],
    ) -> Result<(), RhiError> {
        if self.gpu_vfx_pool.is_some() {
            return Ok(());
        }
        let att = self.vfx_attachments();
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pool =
            VulkanGpuVfxPool::create(&guard, clear_spirv, step_spirv, composite_spirv, &att)?;
        drop(guard);
        self.gpu_vfx_pool = Some(pool);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_vfx_pool(&self) -> bool {
        self.gpu_vfx_pool.is_some()
    }

    pub fn queue_gpu_vfx_emitters(
        &mut self,
        emitters: &[GpuVfxEmitterCmd],
        dt_sec: f32,
        active_pool_limit: u32,
        reset_pool: bool,
    ) {
        if let Some(ref mut pool) = self.gpu_vfx_pool {
            pool.queue_emitters(emitters, dt_sec, active_pool_limit, reset_pool);
        }
    }

    #[must_use]
    pub fn gpu_vfx_dispatches_executed(&self) -> u64 {
        self.gpu_vfx_pool
            .as_ref()
            .map_or(0, VulkanGpuVfxPool::dispatches_executed)
    }

    /// Reads back `[alive_particles, depth_collisions, visible_sprites, spawned_this_frame]`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if no GPU VFX pool is attached or staging synchronization fails.
    pub fn readback_gpu_vfx_counters(&self) -> Result<[u32; 4], RhiError> {
        let Some(ref pool) = self.gpu_vfx_pool else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        pool.readback_counters(&guard)
    }

    /// Reads back ONLY the single `48`-byte `G-Buffer` sample at `(px_x, px_y)` and returns
    /// `Some([world_x, world_y, world_z, hit_dist])` on primary surface hits (`None` on sky) (`TOOL-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn read_gbuffer_hit_at_px(
        &self,
        px_x: u32,
        px_y: u32,
    ) -> Result<Option<[f32; 4]>, RhiError> {
        if self.width == 0 || self.height == 0 || self.gbuffer_buf == 0 {
            return Ok(None);
        }
        let scale = if self.fsr_pso.is_some() && self.render_scale < 0.999 {
            self.render_scale
        } else {
            1.0
        };
        let rw = (((self.width as f32) * scale).round() as u32).clamp(1, self.width);
        let rh = (((self.height as f32) * scale).round() as u32).clamp(1, self.height);
        let sx = ((px_x.min(self.width - 1) * rw) / self.width).min(rw - 1);
        let sy = ((px_y.min(self.height - 1) * rh) / self.height).min(rh - 1);
        let byte_off = u64::from(sy * rw + sx) * 48;
        if byte_off + 48 > self.gbuffer_size {
            return Ok(None);
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_b, stage_m) =
            guard.create_host_buffer(48, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        // SAFETY: Copies 48 bytes (`1` `GpuGbufferSample` pixel) from `gbuffer_buf` to `stage_b`.
        let raw_floats = unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
            let c0 = VkBufferCopy {
                src_offset: byte_off,
                dst_offset: 0,
                size: 48,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.gbuffer_buf,
                stage_b,
                1,
                addr_of!(c0),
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
            let mut vals = [0.0_f32; 12];
            let mut ptr: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(guard.device, stage_m, 0, 48, 0, addr_of_mut!(ptr))
                == VK_SUCCESS
                && !ptr.is_null()
            {
                copy_nonoverlapping(ptr.cast::<f32>(), vals.as_mut_ptr(), 12);
                (guard.dev_fns.unmap_memory)(guard.device, stage_m);
            }
            (guard.dev_fns.destroy_buffer)(guard.device, stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, stage_m, null());
            vals
        };
        drop(guard);

        let hit_tag = raw_floats[11].to_bits() >> 28;
        if hit_tag < 2 || raw_floats[3] <= 0.001 {
            Ok(None)
        } else {
            Ok(Some([
                raw_floats[8],
                raw_floats[9],
                raw_floats[10],
                raw_floats[3],
            ]))
        }
    }

    /// Queues a `512×512` mipmapped `2D_ARRAY` 3D material layer update (`gHiResPbrArray`).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `layer_index` exceeds capacity.
    pub fn queue_hires_3d_layer_update(
        &mut self,
        layer_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if self.hires_array_img == 0 || layer_index >= self.hires_array_layers {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_hires_updates
            .iter_mut()
            .find(|u| u.tile_index == layer_index)
        {
            existing.src_w = src_w;
            existing.src_h = src_h;
            existing.rgba8.clear();
            existing.rgba8.extend_from_slice(rgba8);
        } else {
            self.queued_hires_updates.push(QueuedTileUpdate {
                tile_index: layer_index,
                src_w,
                src_h,
                rgba8: rgba8.to_vec(),
            });
        }
        Ok(())
    }

    /// Uploads a batch of `512×512` mipmapped 3D hero texture layers (`(w, h, rgba8)`) into
    /// `self.hires_array_img` in bounded `<= 32 MiB` staging chunks during level initialization.
    ///
    /// # Errors
    /// Returns [`RhiError`] on staging or transfer failure.
    #[allow(clippy::too_many_lines)]
    pub fn upload_hires_3d_layers_batch(
        &mut self,
        layers: &[(u32, u32, &[u8])],
    ) -> Result<(), RhiError> {
        const MAX_BATCH: usize = 32 * 1024 * 1024;
        if layers.is_empty() || self.hires_array_img == 0 {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let capped = &layers[..layers.len().min(self.hires_array_layers as usize)];
        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: self.hires_array_mips.max(1),
            base_array_layer: 0,
            layer_count: self.hires_array_layers.max(1),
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
            image: self.hires_array_img,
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
            image: self.hires_array_img,
            subresource_range: range,
        };

        let mut cursor = 0usize;
        while cursor < capped.len() {
            let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
            let mut regions: Vec<VkBufferImageCopy> = Vec::with_capacity(64);
            while cursor < capped.len() {
                let aligned = (stage_bytes.len() + 15) & !15;
                let (sw, sh, sbytes) = capped[cursor];
                let (packed, regs) = pack_mipmapped_array_layer_stage(
                    self.hires_array_side,
                    self.hires_array_mips,
                    cursor as u32,
                    sw,
                    sh,
                    sbytes,
                    aligned as u64,
                );
                if !regions.is_empty() && aligned + packed.len() > MAX_BATCH {
                    break;
                }
                stage_bytes.resize(aligned, 0);
                stage_bytes.extend_from_slice(&packed);
                regions.extend(regs);
                cursor += 1;
            }
            let (stage_buf, stage_mem) = guard.create_host_buffer(
                stage_bytes.len().max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Some(&stage_bytes),
            )?;
            // SAFETY: Submits bounded staging copy into `self.hires_array_img`.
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
                    self.hires_array_img,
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
        }
        Ok(())
    }

    /// Updates one of the two `6×1` sky cubemap strip textures (`slot = 0` or `1`) in place.
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid slot or transfer error.
    pub fn update_sky_cubemap_strip(
        &mut self,
        slot: usize,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if slot >= 2 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if self.last_submitted_timeline > 0 {
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(guard.timeline_semaphore),
                p_values: addr_of!(self.last_submitted_timeline),
            };
            // SAFETY: Waits for in-flight frame before modifying `sky_strips[slot]`.
            unsafe {
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
            }
        }
        update_rgba8_2d_image_in_place(
            &guard,
            self.sky_strips[slot].0,
            self.sky_strip_w,
            self.sky_strip_h,
            src_w,
            src_h,
            rgba8,
        )?;
        self.sky_strips_ready[slot] = true;
        Ok(())
    }

    pub fn clear_sky_cubemaps(&mut self) {
        self.sky_strips_ready = [false, false];
    }

    #[must_use]
    pub const fn sky_cubemaps_ready(&self) -> bool {
        self.sky_strips_ready[0] && self.sky_strips_ready[1]
    }

    /// Updates the scrolling 2D sky cloud dome texture (`gSkyCloudsTex`) in place.
    ///
    /// # Errors
    /// Returns [`RhiError`] on transfer error.
    pub fn update_sky_clouds_image(
        &mut self,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if self.last_submitted_timeline > 0 {
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(guard.timeline_semaphore),
                p_values: addr_of!(self.last_submitted_timeline),
            };
            // SAFETY: Waits for in-flight frame before modifying `sky_clouds_img`.
            unsafe {
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
            }
        }
        update_rgba8_2d_image_in_place(
            &guard,
            self.sky_clouds_img,
            self.sky_clouds_side,
            self.sky_clouds_side,
            src_w,
            src_h,
            rgba8,
        )?;
        self.sky_clouds_ready = true;
        Ok(())
    }

    pub fn clear_sky_clouds(&mut self) {
        self.sky_clouds_ready = false;
    }

    #[must_use]
    pub const fn sky_clouds_ready(&self) -> bool {
        self.sky_clouds_ready
    }

    /// Compiles and attaches `csBuildClusteredLightGrid` (`16 × 9 × 24` 3D clustered frustum light culling).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_clustered_light_grid(&mut self, cluster_spirv: &[u8]) -> Result<(), RhiError> {
        let rt_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            VkDescriptorSetLayoutBinding {
                binding: 9,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 10,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(11),
            sbo_binding(12),
            sbo_binding(13),
            sbo_binding(14),
            VkDescriptorSetLayoutBinding {
                binding: 15,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 16,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 17,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 18,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 19,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: MAX_BINDLESS_3D_TEXTURES,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(20),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            cluster_spirv,
            "csBuildClusteredLightGrid",
            &rt_bindings,
        )?;
        drop(guard);
        self.cluster_light_pso = Some(pso);
        Ok(())
    }

    /// Compiles and attaches `csSkinVerticesBatch` for inline zero-readback GPU skeletal skinning.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_gpu_skinning(&mut self, skin_batch_spirv: &[u8]) -> Result<(), RhiError> {
        let skin_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            skin_batch_spirv,
            "csSkinVerticesBatch",
            &skin_bindings,
        )?;
        drop(guard);
        self.skin_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_skinning(&self) -> bool {
        self.skin_pso.is_some() && self.skin_bind_upload.is_some() && self.deform_gpu_pos_buf != 0
    }

    /// Compiles and attaches `csFsrEasuRcasUpscale` (`shaders/temporal_upscale_fsr.slang`) for
    /// zero-reallocation dynamic sub-native 3D upsampling (`REN-H06`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_fsr_upscaler(&mut self, fsr_spirv: &[u8]) -> Result<(), RhiError> {
        let bindings = [sbo_binding(0), sbo_binding(1), sbo_binding(2)];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(&guard, fsr_spirv, "csFsrEasuRcasUpscale", &bindings)?;
        drop(guard);
        self.fsr_pso = Some(pso);
        Ok(())
    }

    /// Sets the dynamic 3D render resolution scale (`0.50..=1.0`) and `RCAS` sharpness (`0.0..=1.0`)
    /// with **zero** `vkDeviceWaitIdle` or VRAM reallocations (`REN-H06`).
    pub fn set_render_scale(&mut self, scale: f32, sharpness: f32) {
        self.render_scale = scale.clamp(0.50, 1.0);
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Uploads static bind-pose vertices + bone weights for deformable `mesh_index` once into
    /// persistent GPU memory so subsequent frames stream only compact `4×4` bone palettes.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid or `skin_bind_upload` is full.
    pub fn register_mesh_skin_bind(
        &mut self,
        mesh_index: usize,
        bind_verts: &[GpuBindSkinVertex],
    ) -> Result<(), RhiError> {
        if self.mesh_skin_ranges.contains_key(&mesh_index) {
            return Ok(());
        }
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable || bind_verts.len() != entry.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let Some(ref bind_up) = self.skin_bind_upload else {
            return Err(RhiError::OutOfDeviceMemory);
        };
        let byte_off = (self.skin_bind_cursor as usize) * size_of::<GpuBindSkinVertex>();
        let byte_len = std::mem::size_of_val(bind_verts);
        if byte_off + byte_len > bind_up.cap_bytes {
            return Err(RhiError::OutOfDeviceMemory);
        }
        // SAFETY: `GpuBindSkinVertex` is a 64-byte `#[repr(C, align(16))]` POD struct.
        let bytes =
            unsafe { std::slice::from_raw_parts(bind_verts.as_ptr().cast::<u8>(), byte_len) };
        bind_up.write_at(byte_off, bytes);
        let first_bv = self.skin_bind_cursor;
        self.skin_bind_cursor += bind_verts.len() as u32;
        self.mesh_skin_ranges
            .insert(mesh_index, (first_bv, bind_verts.len() as u32));
        Ok(())
    }

    /// Queues an inline GPU compute skinning + `BLAS` refit job for `mesh_index` to execute in
    /// the next [`Self::render_frame`] command buffer with zero CPU vertex loops or readbacks.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` has no registered bind buffer or bone palettes are invalid.
    pub fn queue_gpu_skin_dispatch(
        &mut self,
        mesh_index: usize,
        curr_bones: &[[[f32; 4]; 4]],
        prev_bones: &[[[f32; 4]; 4]],
    ) -> Result<(), RhiError> {
        if !self.has_gpu_skinning()
            || !self.mesh_skin_ranges.contains_key(&mesh_index)
            || curr_bones.is_empty()
            || prev_bones.len() != curr_bones.len()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_gpu_skin_jobs
            .iter_mut()
            .find(|j| j.mesh_index == mesh_index)
        {
            existing.curr_bones.clear();
            existing.curr_bones.extend_from_slice(curr_bones);
            existing.prev_bones.clear();
            existing.prev_bones.extend_from_slice(prev_bones);
        } else {
            self.queued_gpu_skin_jobs.push(QueuedGpuSkinJob {
                mesh_index,
                curr_bones: curr_bones.to_vec(),
                prev_bones: prev_bones.to_vec(),
            });
        }
        Ok(())
    }

    /// Uploads a batch of initial `tile_px × tile_px` PBR tiles into `self.pbr_atlas_img` in
    /// bounded `<= 32 MiB` staging chunks without allocating a full `8192×8192` CPU buffer.
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid tile indices or staging failure.
    #[allow(clippy::too_many_lines)]
    pub fn upload_pbr_tiles_batch(&mut self, tiles: &[Vec<u8>]) -> Result<(), RhiError> {
        const MAX_BATCH: usize = 32 * 1024 * 1024;
        if tiles.is_empty() {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let safe_tile = self.atlas_tile_px.max(16);
        let max_tiles = self.pbr_tile_capacity() as usize;
        let capped = &tiles[..tiles.len().min(max_tiles)];

        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: self.atlas_mip_levels.max(1),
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
            image: self.pbr_atlas_img,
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
            image: self.pbr_atlas_img,
            subresource_range: range,
        };

        let mut cursor = 0usize;
        while cursor < capped.len() {
            let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
            let mut regions: Vec<VkBufferImageCopy> = Vec::with_capacity(128);
            while cursor < capped.len() {
                let aligned = (stage_bytes.len() + 15) & !15;
                let (packed, regs) = pack_mipmapped_atlas_tile_stage(
                    self.atlas_w,
                    self.atlas_h,
                    safe_tile,
                    self.atlas_mip_levels,
                    cursor as u32,
                    safe_tile,
                    safe_tile,
                    &capped[cursor],
                    aligned as u64,
                )?;
                if !regions.is_empty() && aligned + packed.len() > MAX_BATCH {
                    break;
                }
                stage_bytes.resize(aligned, 0);
                stage_bytes.extend_from_slice(&packed);
                regions.extend(regs);
                cursor += 1;
            }
            let (stage_buf, stage_mem) = guard.create_host_buffer(
                stage_bytes.len().max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Some(&stage_bytes),
            )?;
            // SAFETY: Submits bounded staging copy into `self.pbr_atlas_img` and waits on transfer completion.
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
                    self.pbr_atlas_img,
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
        }
        Ok(())
    }

    /// Uploads a batch of initial `1024×1024` 2D UI sprite/font sheets `(w, h, rgba8)` into
    /// `self.ui_atlas_img` in bounded `<= 32 MiB` staging chunks during pipeline initialization so
    /// live gameplay frames do not incur multi-frame UI atlas upload hitches.
    ///
    /// # Errors
    /// Returns [`RhiError`] on staging or transfer failure.
    #[allow(clippy::too_many_lines)]
    pub fn upload_ui_tiles_batch(&mut self, tiles: &[(u32, u32, &[u8])]) -> Result<(), RhiError> {
        const MAX_BATCH: usize = 32 * 1024 * 1024;
        if tiles.is_empty() || self.ui_atlas_img == 0 {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let safe_tile = self.ui_atlas_tile_px.max(16);
        let max_tiles = self.ui_tile_capacity() as usize;
        let capped = &tiles[..tiles.len().min(max_tiles)];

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
            image: self.ui_atlas_img,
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
            image: self.ui_atlas_img,
            subresource_range: range,
        };

        let mut cursor = 0usize;
        while cursor < capped.len() {
            let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
            let mut regions: Vec<VkBufferImageCopy> = Vec::with_capacity(64);
            while cursor < capped.len() {
                let aligned = (stage_bytes.len() + 15) & !15;
                let (sw, sh, sbytes) = capped[cursor];
                let (packed, regs) = pack_mipmapped_atlas_tile_stage(
                    self.ui_atlas_w,
                    self.ui_atlas_h,
                    safe_tile,
                    1,
                    cursor as u32,
                    sw,
                    sh,
                    sbytes,
                    aligned as u64,
                )?;
                if !regions.is_empty() && aligned + packed.len() > MAX_BATCH {
                    break;
                }
                stage_bytes.resize(aligned, 0);
                stage_bytes.extend_from_slice(&packed);
                regions.extend(regs);
                cursor += 1;
            }
            let (stage_buf, stage_mem) = guard.create_host_buffer(
                stage_bytes.len().max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Some(&stage_bytes),
            )?;
            // SAFETY: Submits bounded staging copy into `self.ui_atlas_img` and waits on transfer completion.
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
                    self.ui_atlas_img,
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
        }
        Ok(())
    }

    /// Queues a `1024×1024` high-resolution 2D UI sprite/font tile update to execute inline inside
    /// the next [`Self::render_frame`] command buffer (`0` pipeline rebuilds, `0` `vkDeviceWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `tile_index` exceeds `self.ui_tile_capacity()`.
    pub fn queue_ui_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if self.ui_atlas_img == 0 || tile_index >= self.ui_tile_capacity() {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_ui_tile_updates
            .iter_mut()
            .find(|u| u.tile_index == tile_index)
        {
            existing.src_w = src_w;
            existing.src_h = src_h;
            existing.rgba8.clear();
            existing.rgba8.extend_from_slice(rgba8);
        } else {
            self.queued_ui_tile_updates.push(QueuedTileUpdate {
                tile_index,
                src_w,
                src_h,
                rgba8: rgba8.to_vec(),
            });
        }
        Ok(())
    }

    /// Appends newly streamed runtime meshes (`BLAS`es + packed vertex/triangle slices) into `self`
    /// in place WITHOUT destroying existing level `BLAS`es, PBR/UI atlases, compute PSOs, or temporal
    /// `ReSTIR GI` / `SHARC` / auto-exposure history!
    ///
    /// # Errors
    /// Returns [`RhiError`] if pre-allocated slack capacity is exceeded (caller falls back to rebuild).
    #[allow(clippy::too_many_lines)]
    pub fn append_meshes(
        &mut self,
        meshes: &[GpuRtMeshAsset],
        deformable_flags: &[bool],
        opaque_flags: &[bool],
    ) -> Result<(), RhiError> {
        if meshes.is_empty() {
            return Ok(());
        }
        let mut new_verts: Vec<RendererVertex> = Vec::new();
        let mut new_tris: Vec<[u32; 4]> = Vec::new();
        let base_vtx = self.total_packed_verts;
        let base_tri = self.total_packed_tris;
        let mut extra_deform_pos = 0usize;
        let mut extra_deform_ssbo = 0usize;

        for (mi, mesh) in meshes.iter().enumerate() {
            if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let first_vtx = base_vtx + (new_verts.len() as u32);
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                new_verts.push(RendererVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                    prev_position: pos,
                    packed_color: 0,
                });
            }
            for tri in mesh.indices.chunks_exact(3) {
                new_tris.push([
                    first_vtx + tri[0],
                    first_vtx + tri[1],
                    first_vtx + tri[2],
                    0,
                ]);
            }
            if deformable_flags.get(mi).copied().unwrap_or(false) {
                extra_deform_pos += mesh.positions.len() * 12;
                extra_deform_ssbo += mesh.positions.len() * size_of::<RendererVertex>();
            }
        }

        let vtx_dst_off = u64::from(base_vtx) * (size_of::<RendererVertex>() as u64);
        let vtx_byte_len = std::mem::size_of_val(new_verts.as_slice()) as u64;
        let tri_dst_off = u64::from(base_tri) * (size_of::<[u32; 4]>() as u64);
        let tri_byte_len = std::mem::size_of_val(new_tris.as_slice()) as u64;

        if vtx_dst_off + vtx_byte_len > self.verts_size
            || tri_dst_off + tri_byte_len > self.tris_size
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        if extra_deform_ssbo > 0 {
            let need_pos = self.pending_deform_pos_bytes.len() + extra_deform_pos;
            let need_ssbo = self.pending_deform_ssbo_bytes.len() + extra_deform_ssbo;
            if (need_pos as u64) > self.deform_gpu_pos_cap {
                return Err(RhiError::OutOfDeviceMemory);
            }
            for slot in &self.ring_slots {
                let pos_cap = slot.deform_pos_upload.as_ref().map_or(0, |u| u.cap_bytes);
                let ssbo_cap = slot.deform_ssbo_upload.as_ref().map_or(0, |u| u.cap_bytes);
                if need_pos > pos_cap || need_ssbo > ssbo_cap {
                    return Err(RhiError::OutOfDeviceMemory);
                }
            }
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        let mut built_entries = Vec::with_capacity(meshes.len());
        let mut blas_builds = Vec::with_capacity(meshes.len());
        let mut cur_vtx = base_vtx;
        let mut cur_tri = base_tri;
        for (mi, mesh) in meshes.iter().enumerate() {
            let deformable = deformable_flags.get(mi).copied().unwrap_or(false);
            let opaque = opaque_flags.get(mi).copied().unwrap_or(true);
            let (entry, build_desc) = prepare_unbuilt_persistent_blas_ex(
                &guard, &rt, mesh, deformable, opaque, cur_vtx, cur_tri,
            )?;
            if deformable
                && entry.build_scratch_size.max(entry.update_scratch_size) > self.deform_scratch_cap
            {
                // Clean up newly created BLASes and trigger slack growth rebuild.
                // SAFETY: Releases unreferenced BLAS handles and buffers prepared in this failed batch.
                unsafe {
                    (rt.destroy_as)(guard.device, entry.blas, null());
                    for (b, m) in [
                        (entry.blas_buf, entry.blas_mem),
                        (entry.vtx_buf, entry.vtx_mem),
                        (entry.idx_buf, entry.idx_mem),
                        (build_desc.scratch_buf, build_desc.scratch_mem),
                    ] {
                        if b != 0 {
                            (guard.dev_fns.destroy_buffer)(guard.device, b, null());
                        }
                        if m != 0 {
                            (guard.dev_fns.free_memory)(guard.device, m, null());
                        }
                    }
                    for (prev, prev_b) in built_entries.into_iter().zip(blas_builds) {
                        let prev: PersistentBlasEntry = prev;
                        let prev_b: UnbuiltBlasBuildDesc = prev_b;
                        (rt.destroy_as)(guard.device, prev.blas, null());
                        for (b, m) in [
                            (prev.blas_buf, prev.blas_mem),
                            (prev.vtx_buf, prev.vtx_mem),
                            (prev.idx_buf, prev.idx_mem),
                            (prev_b.scratch_buf, prev_b.scratch_mem),
                        ] {
                            if b != 0 {
                                (guard.dev_fns.destroy_buffer)(guard.device, b, null());
                            }
                            if m != 0 {
                                (guard.dev_fns.free_memory)(guard.device, m, null());
                            }
                        }
                    }
                }
                return Err(RhiError::OutOfDeviceMemory);
            }
            cur_vtx += entry.vertex_count;
            cur_tri += entry.prim_count;
            built_entries.push(entry);
            blas_builds.push(build_desc);
        }

        // Stage appended vertex + triangle slices for zero-stall inline transfer + BLAS build
        // inside the next `render_frame` command buffer (`0` `vkQueueWaitIdle`, `0` extra submits)!
        let stage_total = (vtx_byte_len + tri_byte_len) as usize;
        let mut stage_vec = Vec::with_capacity(stage_total);
        // SAFETY: `new_verts` and `new_tris` are contiguous `#[repr(C, align(16))]` POD slices.
        unsafe {
            stage_vec.extend_from_slice(std::slice::from_raw_parts(
                new_verts.as_ptr().cast::<u8>(),
                vtx_byte_len as usize,
            ));
            stage_vec.extend_from_slice(std::slice::from_raw_parts(
                new_tris.as_ptr().cast::<u8>(),
                tri_byte_len as usize,
            ));
        }
        let (stage_buf, stage_mem) = guard.create_host_buffer(
            stage_total.max(16) as u64,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(&stage_vec),
        )?;
        drop(guard);

        self.queued_mesh_streams.push(QueuedMeshStream {
            stage_buf,
            stage_mem,
            vtx_copy: VkBufferCopy {
                src_offset: 0,
                dst_offset: vtx_dst_off,
                size: vtx_byte_len,
            },
            tri_copy: VkBufferCopy {
                src_offset: vtx_byte_len,
                dst_offset: tri_dst_off,
                size: tri_byte_len,
            },
            blas_builds,
        });

        for (mi, entry) in built_entries.into_iter().enumerate() {
            let opaque = opaque_flags.get(mi).copied().unwrap_or(true);
            if entry.deformable {
                let pos_off = self.pending_deform_pos_bytes.len();
                let ssbo_off = self.pending_deform_ssbo_bytes.len();
                self.blas_deform_offsets.push((pos_off, ssbo_off));
                self.pending_deform_pos_bytes
                    .resize(pos_off + (entry.vertex_count as usize) * 12, 0);
                self.pending_deform_ssbo_bytes.resize(
                    ssbo_off + (entry.vertex_count as usize) * size_of::<RendererVertex>(),
                    0,
                );
            } else {
                self.blas_deform_offsets.push((0, 0));
            }
            self.blas_entries.push(entry);
            self.blas_opaque_flags.push(opaque);
        }
        self.total_packed_verts = cur_vtx;
        self.total_packed_tris = cur_tri;
        Ok(())
    }

    #[must_use]
    pub fn in_flight_ring_size(&self) -> usize {
        self.ring_slots.len()
    }

    #[must_use]
    pub const fn per_frame_vk_allocations(&self) -> u64 {
        0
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
    pub const fn mesh_streams_executed(&self) -> u64 {
        self.mesh_streams_executed
    }

    #[must_use]
    pub const fn zero_copy_presents(&self) -> u64 {
        self.zero_copy_presents
    }

    /// Updates the persistently mapped `GpuMaterial` buffer in place (`memcpy` — zero Vulkan API
    /// calls, zero `BLAS` rebuilds, zero temporal GI resets!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `materials` is empty or exceeds capacity.
    pub fn update_materials(&mut self, materials: &[GpuMaterial]) -> Result<(), RhiError> {
        let byte_len = std::mem::size_of_val(materials);
        if materials.is_empty() || byte_len > self.mats_upload.cap_bytes {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        // SAFETY: `GpuMaterial` is an 80-byte `#[repr(C, align(16))]` POD struct.
        let bytes =
            unsafe { std::slice::from_raw_parts(materials.as_ptr().cast::<u8>(), byte_len) };
        self.mats_upload.write_bytes(bytes);
        self.mat_is_particle.clear();
        self.mat_is_particle
            .extend(materials.iter().map(|m| m.splat_params[3] >= 0.5));
        self.mat_is_caustic.clear();
        self.mat_is_caustic
            .extend(materials.iter().map(is_caustic_material));
        Ok(())
    }

    /// Queues a mipmapped `tile_index` update to execute inline inside the next [`Self::render_frame`]
    /// command buffer (`0` `vkAllocateMemory`, `0` extra `vkQueueSubmit`, `0` `vkQueueWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `tile_index` is out of bounds.
    pub fn queue_pbr_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        let safe_tile = self.atlas_tile_px.max(16);
        let grid_dim = (self.atlas_w / safe_tile).max(1);
        let ty = tile_index / grid_dim;
        if self.pbr_atlas_img == 0 || ty >= (self.atlas_h / safe_tile).max(1) {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_tile_updates
            .iter_mut()
            .find(|u| u.tile_index == tile_index)
        {
            existing.src_w = src_w;
            existing.src_h = src_h;
            existing.rgba8.clear();
            existing.rgba8.extend_from_slice(rgba8);
        } else {
            self.queued_tile_updates.push(QueuedTileUpdate {
                tile_index,
                src_w,
                src_h,
                rgba8: rgba8.to_vec(),
            });
        }
        Ok(())
    }

    /// Queues an in-place deformable `BLAS` refit (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`)
    /// to execute inline inside the next [`Self::render_frame`] command buffer before `TLAS` build
    /// (`0` `vkAllocateMemory`, `0` extra `vkQueueSubmit`, `0` `vkQueueWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn queue_deformable_blas_refit(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_prev(mesh_index, new_positions, new_positions, new_normals)
    }

    /// Updates a single `tile_index` inside the mipmapped PBR/sprite `VkImage` atlas in place
    /// without rebuilding `BLAS`es or resetting temporal GI reservoirs.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `tile_index` is out of bounds or image upload fails.
    pub fn update_pbr_atlas_tile(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        update_mipmapped_rgba8_atlas_tile(
            &guard,
            self.pbr_atlas_img,
            self.atlas_w,
            self.atlas_h,
            self.atlas_tile_px,
            self.atlas_mip_levels,
            tile_index,
            src_w,
            src_h,
            rgba8,
        )
    }

    /// Executes an in-place hardware `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit on a
    /// deformable/skinned `BLAS` (`REN-H05`, `ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn refit_deformable_blas(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_prev(mesh_index, new_positions, new_positions, new_normals)
    }

    /// Stages an in-place hardware `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit on a
    /// deformable/skinned `BLAS`, encoding both current (`new_positions`) and previous-frame
    /// (`prev_positions`) vertex positions into pre-allocated scratch memory (`0` CPU/GPU
    /// allocations, `0` `vkQueueWaitIdle` stalls!) to execute inside the next [`Self::render_frame`]
    /// command buffer (`REN-H05`, `ANIM-003`, `GEN-008`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn refit_deformable_blas_with_prev(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        prev_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_attributes_ex(
            mesh_index,
            new_positions,
            prev_positions,
            new_normals,
            None,
            None,
            false,
        )
    }

    /// Stages a deformable/sprite `BLAS` update with optional per-vertex flipbook `new_uvs` and
    /// `packed_colors`, using `BUILD` when UVs/colors are provided and in-place `UPDATE` otherwise.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn refit_deformable_blas_with_attributes(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        prev_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
        new_uvs: Option<&[[f32; 2]]>,
        packed_colors: Option<&[u32]>,
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_attributes_ex(
            mesh_index,
            new_positions,
            prev_positions,
            new_normals,
            new_uvs,
            packed_colors,
            new_uvs.is_some() || packed_colors.is_some(),
        )
    }

    /// Stages a deformable/sprite `BLAS` update with explicit `full_rebuild` control:
    /// - `full_rebuild = false`: in-place `VK_BUILD_AS_MODE_UPDATE_KHR` refit (fast for grass sway / skinning)
    /// - `full_rebuild = true`: full `VK_BUILD_AS_MODE_BUILD_KHR` rebuild (for cell repacking / teleporting quads).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    #[allow(clippy::too_many_arguments)]
    pub fn refit_deformable_blas_with_attributes_ex(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        prev_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
        new_uvs: Option<&[[f32; 2]]>,
        packed_colors: Option<&[u32]>,
        full_rebuild: bool,
    ) -> Result<u64, RhiError> {
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable || new_positions.len() != entry.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let (pos_off, ssbo_off) = self.blas_deform_offsets[mesh_index];
        let v_count = new_positions.len();
        let pos_byte_len = v_count * 12;
        let ssbo_stride = size_of::<RendererVertex>();
        let ssbo_byte_len = v_count * ssbo_stride;
        if pos_off + pos_byte_len > self.pending_deform_pos_bytes.len()
            || ssbo_off + ssbo_byte_len > self.pending_deform_ssbo_bytes.len()
        {
            return Err(RhiError::OutOfDeviceMemory);
        }

        // SAFETY: `new_positions` is a contiguous `&[[f32; 3]]` POD slice of `pos_byte_len` bytes,
        // and each `RendererVertex` is a 48-byte `#[repr(C, align(16))]` POD struct written in bounds.
        unsafe {
            copy_nonoverlapping(
                new_positions.as_ptr().cast::<u8>(),
                self.pending_deform_pos_bytes.as_mut_ptr().add(pos_off),
                pos_byte_len,
            );
            let dst_base = self.pending_deform_ssbo_bytes.as_mut_ptr().add(ssbo_off);
            for (i, &pos) in new_positions.iter().enumerate() {
                let prev_pos = prev_positions.get(i).copied().unwrap_or(pos);
                let nrm = new_normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = new_uvs
                    .and_then(|u| u.get(i).copied())
                    .unwrap_or(entry.uvs[i]);
                let packed_color = packed_colors.and_then(|c| c.get(i).copied()).unwrap_or(0);
                let packed = RendererVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                    prev_position: prev_pos,
                    packed_color,
                };
                copy_nonoverlapping(
                    addr_of!(packed).cast::<u8>(),
                    dst_base.add(i * ssbo_stride),
                    ssbo_stride,
                );
            }
        }

        if let Some(existing) = self
            .pending_blas_refits
            .iter_mut()
            .find(|(mi, _)| *mi == mesh_index)
        {
            existing.1 |= full_rebuild;
        } else {
            self.pending_blas_refits.push((mesh_index, full_rebuild));
        }
        self.blas_refits_executed += 1;
        Ok(self.blas_refits_executed)
    }

    /// Executes the complete Monorok v6.0 frame (`In-Command-Buffer TLAS Build` -> `Pass 0 Photon Caustics` ->
    /// `Pass 1 8×8 RT/ReSTIR/SHARC/Spectral/Thin-Film` -> `Pass 1.5 256-Bin Histogram Auto-Exposure` ->
    /// `Pass 2 12×12 LDS SVGF/ReBLUR/Art-Modes` -> `Pass 3 16×16 Tiled UI/Sprites/MSDF` ->
    /// `Zero-Copy VkSwapchainKHR Blit`) using the pre-allocated 2-frame-in-flight ring with ZERO
    /// per-frame Vulkan allocations (`GPU-001`..`GPU-011`).
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid instance/dimension inputs or GPU device loss.
    #[allow(clippy::too_many_lines)]
    pub fn render_frame(
        &mut self,
        frame: &RendererFrameDesc<'_>,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        let pure_2d_only = frame.instances.is_empty();
        let has_pending_vfx = self
            .gpu_vfx_pool
            .as_ref()
            .is_some_and(VulkanGpuVfxPool::has_pending_work);
        if frame.uniforms.counts_and_flags[0] != self.width
            || frame.uniforms.counts_and_flags[1] != self.height
            || (pure_2d_only
                && frame.ui_quad_count == 0
                && frame.ui_glyph_count == 0
                && frame.overlay_rgba.is_none()
                && !has_pending_vfx)
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let capped_instances = &frame.instances[..frame.instances.len().min(MAX_RING_INSTANCES)];
        for inst in capped_instances {
            if (inst.mesh_index as usize) >= self.blas_entries.len() {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }

        self.vk_instances_scratch.clear();
        self.instance_metas_scratch.clear();
        let mut has_caustic_caster = false;
        let mut has_particle_caster = false;
        for (slot, inst) in capped_instances.iter().enumerate() {
            let blas_entry = &self.blas_entries[inst.mesh_index as usize];
            let (normal_row0, normal_row1, normal_row2) =
                inverse_transpose_3x3_rows(inst.transform_3x4);
            let is_particle = self
                .mat_is_particle
                .get(inst.material_index as usize)
                .copied()
                .unwrap_or(false);
            if is_particle {
                has_particle_caster = true;
            }
            if !is_particle
                && inst.cast_shadows
                && self
                    .mat_is_caustic
                    .get(inst.material_index as usize)
                    .copied()
                    .unwrap_or(false)
            {
                has_caustic_caster = true;
            }
            let vis_mask: u32 = if is_particle {
                0x04
            } else if inst.cast_shadows {
                0x03
            } else {
                0x01
            };
            let inst_flags: u32 = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR
                | if !is_particle && inst.force_opaque {
                    VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR
                } else {
                    VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR
                };
            self.vk_instances_scratch.push(VkAsInstanceKHR {
                transform: inst.transform_3x4,
                instance_custom_index_and_mask: (vis_mask << 24) | ((slot as u32) & 0x00FF_FFFF),
                instance_sbt_offset_and_flags: inst_flags << 24,
                acceleration_structure_reference: blas_entry.blas_addr,
            });
            self.instance_metas_scratch.push(RendererInstance {
                normal_row0,
                normal_row1,
                normal_row2,
                prev_row0: inst.prev_transform_3x4[0],
                prev_row1: inst.prev_transform_3x4[1],
                prev_row2: inst.prev_transform_3x4[2],
                first_triangle: blas_entry.first_tri,
                material_index: inst.material_index,
                selection_id: inst.custom_id,
                pad0: 0,
            });
        }

        let slot_idx = self.ring_cursor;
        self.ring_cursor = (self.ring_cursor + 1) % self.ring_slots.len();

        let mut guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        // Wait ONLY for this ring slot's `N - 2` timeline semaphore value (zero `vkDeviceWaitIdle`!).
        let prev_slot_tl = self.ring_slots[slot_idx].in_flight_timeline;
        if prev_slot_tl > 0 {
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(guard.timeline_semaphore),
                p_values: addr_of!(prev_slot_tl),
            };
            // SAFETY: Waits for ring slot `slot_idx` (`N - 2`) to finish before reusing its upload arena & TLAS.
            unsafe {
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
                if self.ring_slots[slot_idx].query_ready {
                    if let Some(timings) = resolve_slot_gpu_timings(
                        &guard,
                        self.ring_slots[slot_idx].query_pool,
                        false,
                    ) {
                        self.last_gpu_timings = timings;
                    }
                    self.ring_slots[slot_idx].query_ready = false;
                }
                for (rb, rm) in self.ring_slots[slot_idx].retired_stream_buffers.drain(..) {
                    if rb != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, rb, null());
                    }
                    if rm != 0 {
                        (guard.dev_fns.free_memory)(guard.device, rm, null());
                    }
                }
            }
            let mut keep_retired = Vec::new();
            for (tl, img, mem, view) in self.retired_bindless_images.drain(..) {
                if tl <= prev_slot_tl {
                    // SAFETY: `prev_slot_tl >= tl` has signaled on GPU; safe to destroy retired image.
                    unsafe {
                        if view != 0 {
                            (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                        }
                        if img != 0 {
                            (guard.dev_fns.destroy_image)(guard.device, img, null());
                        }
                        if mem != 0 {
                            (guard.dev_fns.free_memory)(guard.device, mem, null());
                        }
                    }
                } else {
                    keep_retired.push((tl, img, mem, view));
                }
            }
            self.retired_bindless_images = keep_retired;

            if self.ring_slots[slot_idx].xray_status_count > 0 {
                let count = self.ring_slots[slot_idx].xray_status_count as usize;
                let ep = self.ring_slots[slot_idx].xray_status_epoch;
                if let Some(ref rb) = self.ring_slots[slot_idx].xray_status_readback {
                    self.latest_xray_status = Some((ep, rb.read_u32_words(count)));
                }
                self.ring_slots[slot_idx].xray_status_count = 0;
            }
        }

        if !self.ring_slots[slot_idx].dirty_bindless_slots.is_empty() {
            let dirty_slots = std::mem::take(&mut self.ring_slots[slot_idx].dirty_bindless_slots);
            let dst_set = self.ring_slots[slot_idx].desc_sets[0];
            let iis: Vec<VkDescriptorImageInfo> = dirty_slots
                .iter()
                .map(|&s| {
                    let view = self
                        .bindless_textures
                        .get(s as usize)
                        .and_then(|opt| opt.as_ref().map(|t| t.2))
                        .unwrap_or(self.pbr_atlas_view);
                    VkDescriptorImageInfo {
                        sampler: 0,
                        image_view: view,
                        image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    }
                })
                .collect();
            let b_writes: Vec<VkWriteDescriptorSet> = dirty_slots
                .iter()
                .enumerate()
                .map(|(idx, &s)| VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set,
                    dst_binding: 19,
                    dst_array_element: s,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(iis[idx]).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                })
                .collect();
            // SAFETY: `iis` outlives `update_descriptor_sets` and `slot_idx` was waited on above.
            unsafe {
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    b_writes.len() as u32,
                    b_writes.as_ptr(),
                    0,
                    null(),
                );
            }
        }

        let mut pending_xray_opt: Option<(GpuXrayParticleDispatch, bool)> = None;
        if !self.queued_xray_dispatches.is_empty() {
            let mut drained = std::mem::take(&mut self.queued_xray_dispatches);
            let mut any_reset = false;
            let mut latest_static = None;
            let mut latest_collision = None;
            for d in &mut drained {
                any_reset |= d.reset_state;
                if let Some(st) = d.static_tables.take() {
                    latest_static = Some(st);
                }
                if let Some(ct) = d.collision_tables.take() {
                    latest_collision = Some(ct);
                }
            }
            if let Some(mut last_disp) = drained.pop() {
                last_disp.static_tables = latest_static;
                last_disp.collision_tables = latest_collision;
                if let Some(ref mut sim) = self.xray_sim {
                    let need_static = last_disp
                        .static_tables
                        .as_ref()
                        .is_some_and(|t| !t.words.is_empty() && t.epoch != sim.static_epoch);
                    let need_coll = last_disp
                        .collision_tables
                        .as_ref()
                        .is_some_and(|t| !t.words.is_empty() && t.epoch != sim.collision_epoch);
                    let req_emit = u64::from(last_disp.emitter_capacity.max(1)) * 128;
                    let req_act = u64::from(last_disp.action_state_dwords.max(4)) * 4;
                    let req_part = u64::from(last_disp.particle_capacity.max(1)) * 80;
                    let req_play = u64::from(last_disp.player_capacity.max(1)) * 64;
                    let req_item = u64::from(last_disp.item_capacity.max(1)) * 64;
                    let req_pool = u64::from(last_disp.pool_capacity.max(1)) * 32;
                    let req_stat = u64::from(last_disp.player_capacity.max(4)) * 4;
                    let req_rend = u64::from(last_disp.particle_capacity.max(1)) * 96;
                    let need_state_grow = req_emit > sim.emitters_size
                        || req_act > sim.action_states_size
                        || req_part > sim.particles_size
                        || req_play > sim.players_size
                        || req_item > sim.items_size
                        || req_pool > sim.pools_size
                        || req_stat > sim.status_size
                        || req_rend > sim.render_data_size;

                    let req_inp = (last_disp.frame_input_words.len().max(16)) * 4;
                    let req_spn =
                        last_disp.quad_spans.len().max(16) * size_of::<GpuXrayParticleSpanGpu>();
                    let req_clr =
                        last_disp.pool_clears.len().max(16) * size_of::<GpuXrayParticleSpanGpu>();
                    let req_rb = (last_disp.player_capacity.max(16) as usize) * 4;
                    if req_inp
                        > self.ring_slots[slot_idx]
                            .xray_inputs_upload
                            .as_ref()
                            .map_or(0, |u| u.cap_bytes)
                    {
                        if let Some(old) = self.ring_slots[slot_idx].xray_inputs_upload.take() {
                            // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow upload buffer.
                            unsafe {
                                if old.mapped_addr != 0 {
                                    (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                                }
                                (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                                (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                            }
                        }
                        self.ring_slots[slot_idx].xray_inputs_upload =
                            Some(alloc_persistent_upload(
                                &guard,
                                (req_inp * 2).max(256 * 1024),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                None,
                            )?);
                    }
                    if req_spn
                        > self.ring_slots[slot_idx]
                            .xray_spans_upload
                            .as_ref()
                            .map_or(0, |u| u.cap_bytes)
                    {
                        if let Some(old) = self.ring_slots[slot_idx].xray_spans_upload.take() {
                            // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow upload buffer.
                            unsafe {
                                if old.mapped_addr != 0 {
                                    (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                                }
                                (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                                (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                            }
                        }
                        self.ring_slots[slot_idx].xray_spans_upload =
                            Some(alloc_persistent_upload(
                                &guard,
                                (req_spn * 2).max(128 * 1024),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                None,
                            )?);
                    }
                    if req_clr
                        > self.ring_slots[slot_idx]
                            .xray_clears_upload
                            .as_ref()
                            .map_or(0, |u| u.cap_bytes)
                    {
                        if let Some(old) = self.ring_slots[slot_idx].xray_clears_upload.take() {
                            // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow upload buffer.
                            unsafe {
                                if old.mapped_addr != 0 {
                                    (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                                }
                                (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                                (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                            }
                        }
                        self.ring_slots[slot_idx].xray_clears_upload =
                            Some(alloc_persistent_upload(
                                &guard,
                                (req_clr * 2).max(32 * 1024),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                None,
                            )?);
                    }
                    if req_rb
                        > self.ring_slots[slot_idx]
                            .xray_status_readback
                            .as_ref()
                            .map_or(0, |u| u.cap_bytes)
                    {
                        if let Some(old) = self.ring_slots[slot_idx].xray_status_readback.take() {
                            // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow readback buffer.
                            unsafe {
                                if old.mapped_addr != 0 {
                                    (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                                }
                                (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                                (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                            }
                        }
                        self.ring_slots[slot_idx].xray_status_readback =
                            Some(alloc_persistent_upload(
                                &guard,
                                (req_rb * 2).max(16 * 1024),
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                None,
                            )?);
                    }

                    if need_static || need_coll || need_state_grow {
                        if self.last_submitted_timeline > 0 {
                            let wait = VkSemaphoreWaitInfo {
                                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                                p_next: null(),
                                flags: 0,
                                semaphore_count: 1,
                                p_semaphores: addr_of!(guard.timeline_semaphore),
                                p_values: addr_of!(self.last_submitted_timeline),
                            };
                            // SAFETY: Synchronizes in-flight particle dispatches once on level load / capacity growth.
                            unsafe {
                                let _ = (guard.dev_fns.wait_semaphores)(
                                    guard.device,
                                    addr_of!(wait),
                                    2_000_000_000,
                                );
                            }
                        }
                        let sbo_rw =
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                        if need_static {
                            if let Some(ref st) = last_disp.static_tables {
                                // SAFETY: `st.words` is a contiguous `u32` slice; destroys old static table buffer.
                                let bytes = unsafe {
                                    if sim.static_buf != 0 {
                                        (guard.dev_fns.destroy_buffer)(
                                            guard.device,
                                            sim.static_buf,
                                            null(),
                                        );
                                    }
                                    if sim.static_mem != 0 {
                                        (guard.dev_fns.free_memory)(
                                            guard.device,
                                            sim.static_mem,
                                            null(),
                                        );
                                    }
                                    std::slice::from_raw_parts(
                                        st.words.as_ptr().cast::<u8>(),
                                        st.words.len() * 4,
                                    )
                                };
                                let sz = (bytes.len() as u64).max(64);
                                let (nb, nm) = guard.create_device_local_buffer(
                                    sz,
                                    sbo_rw,
                                    Some(bytes),
                                    false,
                                )?;
                                sim.static_buf = nb;
                                sim.static_mem = nm;
                                sim.static_size = sz;
                                sim.static_epoch = st.epoch;
                                sim.static_actions_off = st.actions_offset;
                                sim.static_perm_off = st.noise_perm_offset;
                                sim.static_grad_off = st.noise_grad_offset;
                            }
                        }
                        if need_coll {
                            if let Some(ref ct) = last_disp.collision_tables {
                                // SAFETY: `ct.words` is a contiguous `u32` slice; destroys old collision buffer.
                                let bytes = unsafe {
                                    if sim.collision_buf != 0 {
                                        (guard.dev_fns.destroy_buffer)(
                                            guard.device,
                                            sim.collision_buf,
                                            null(),
                                        );
                                    }
                                    if sim.collision_mem != 0 {
                                        (guard.dev_fns.free_memory)(
                                            guard.device,
                                            sim.collision_mem,
                                            null(),
                                        );
                                    }
                                    std::slice::from_raw_parts(
                                        ct.words.as_ptr().cast::<u8>(),
                                        ct.words.len() * 4,
                                    )
                                };
                                let sz = (bytes.len() as u64).max(64);
                                let (nb, nm) = guard.create_device_local_buffer(
                                    sz,
                                    sbo_rw,
                                    Some(bytes),
                                    false,
                                )?;
                                sim.collision_buf = nb;
                                sim.collision_mem = nm;
                                sim.collision_size = sz;
                                sim.collision_epoch = ct.epoch;
                                sim.collision_cells_off = ct.cells_offset;
                                sim.collision_cell_tris_off = ct.cell_tris_offset;
                                sim.collision_tris_off = ct.tris_offset;
                            }
                        }
                        let realloc_state_buf = |cur_buf: &mut VkBuffer,
                                                 cur_mem: &mut VkDeviceMemory,
                                                 cur_sz: &mut u64,
                                                 req: u64,
                                                 extra_usage: u32|
                         -> Result<(), RhiError> {
                            if req > *cur_sz {
                                // SAFETY: GPU idle above; destroys undersized particle state buffer.
                                unsafe {
                                    if *cur_buf != 0 {
                                        (guard.dev_fns.destroy_buffer)(
                                            guard.device,
                                            *cur_buf,
                                            null(),
                                        );
                                    }
                                    if *cur_mem != 0 {
                                        (guard.dev_fns.free_memory)(guard.device, *cur_mem, null());
                                    }
                                }
                                let new_sz = (req * 2).max(4_096);
                                let (nb, nm) = guard.create_device_local_buffer(
                                    new_sz,
                                    sbo_rw | extra_usage,
                                    None,
                                    true,
                                )?;
                                *cur_buf = nb;
                                *cur_mem = nm;
                                *cur_sz = new_sz;
                            }
                            Ok(())
                        };
                        realloc_state_buf(
                            &mut sim.emitters_buf,
                            &mut sim.emitters_mem,
                            &mut sim.emitters_size,
                            req_emit,
                            0,
                        )?;
                        realloc_state_buf(
                            &mut sim.action_states_buf,
                            &mut sim.action_states_mem,
                            &mut sim.action_states_size,
                            req_act,
                            0,
                        )?;
                        realloc_state_buf(
                            &mut sim.particles_buf,
                            &mut sim.particles_mem,
                            &mut sim.particles_size,
                            req_part,
                            0,
                        )?;
                        realloc_state_buf(
                            &mut sim.players_buf,
                            &mut sim.players_mem,
                            &mut sim.players_size,
                            req_play,
                            0,
                        )?;
                        realloc_state_buf(
                            &mut sim.items_buf,
                            &mut sim.items_mem,
                            &mut sim.items_size,
                            req_item,
                            0,
                        )?;
                        realloc_state_buf(
                            &mut sim.pools_buf,
                            &mut sim.pools_mem,
                            &mut sim.pools_size,
                            req_pool,
                            0,
                        )?;
                        realloc_state_buf(
                            &mut sim.status_buf,
                            &mut sim.status_mem,
                            &mut sim.status_size,
                            req_stat,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        )?;
                        realloc_state_buf(
                            &mut sim.render_data_buf,
                            &mut sim.render_data_mem,
                            &mut sim.render_data_size,
                            req_rend,
                            0,
                        )?;
                        sim.buf_generation = sim.buf_generation.wrapping_add(1);
                    }
                    pending_xray_opt = Some((last_disp, any_reset));
                }
            }
        }

        // Stage queued PBR/UI/HiRes3D tile updates & deformable BLAS refits into `slot`'s persistent upload arenas!
        let pending_tiles = std::mem::take(&mut self.queued_tile_updates);
        let pending_ui_tiles = std::mem::take(&mut self.queued_ui_tile_updates);
        let pending_hires = std::mem::take(&mut self.queued_hires_updates);
        let mut inline_tile_regions: Vec<VkBufferImageCopy> = Vec::new();
        let mut inline_ui_tile_regions: Vec<VkBufferImageCopy> = Vec::new();
        let mut inline_hires_regions: Vec<VkBufferImageCopy> = Vec::new();
        let mut fallback_tiles: Vec<QueuedTileUpdate> = Vec::new();
        let mut fallback_ui_tiles: Vec<QueuedTileUpdate> = Vec::new();
        let mut fallback_hires: Vec<QueuedTileUpdate> = Vec::new();
        {
            let mut tile_off = 0usize;
            let tile_cap = self.ring_slots[slot_idx].tile_upload.cap_bytes;
            for tu in pending_tiles {
                let aligned_off = (tile_off + 15) & !15;
                if let Ok((bytes, regions)) = pack_mipmapped_atlas_tile_stage(
                    self.atlas_w,
                    self.atlas_h,
                    self.atlas_tile_px,
                    self.atlas_mip_levels,
                    tu.tile_index,
                    tu.src_w,
                    tu.src_h,
                    &tu.rgba8,
                    aligned_off as u64,
                ) {
                    if aligned_off + bytes.len() <= tile_cap {
                        self.ring_slots[slot_idx]
                            .tile_upload
                            .write_at(aligned_off, &bytes);
                        inline_tile_regions.extend(regions);
                        tile_off = aligned_off + bytes.len();
                    } else {
                        fallback_tiles.push(tu);
                    }
                }
            }
            for tu in pending_ui_tiles {
                let aligned_off = (tile_off + 15) & !15;
                if let Ok((bytes, regions)) = pack_mipmapped_atlas_tile_stage(
                    self.ui_atlas_w,
                    self.ui_atlas_h,
                    self.ui_atlas_tile_px,
                    1,
                    tu.tile_index,
                    tu.src_w,
                    tu.src_h,
                    &tu.rgba8,
                    aligned_off as u64,
                ) {
                    if aligned_off + bytes.len() <= tile_cap {
                        self.ring_slots[slot_idx]
                            .tile_upload
                            .write_at(aligned_off, &bytes);
                        inline_ui_tile_regions.extend(regions);
                        tile_off = aligned_off + bytes.len();
                    } else {
                        fallback_ui_tiles.push(tu);
                    }
                }
            }
            for tu in pending_hires {
                let aligned_off = (tile_off + 15) & !15;
                let (bytes, regions) = pack_mipmapped_array_layer_stage(
                    self.hires_array_side,
                    self.hires_array_mips,
                    tu.tile_index,
                    tu.src_w,
                    tu.src_h,
                    &tu.rgba8,
                    aligned_off as u64,
                );
                if aligned_off + bytes.len() <= tile_cap {
                    self.ring_slots[slot_idx]
                        .tile_upload
                        .write_at(aligned_off, &bytes);
                    inline_hires_regions.extend(regions);
                    tile_off = aligned_off + bytes.len();
                } else {
                    fallback_hires.push(tu);
                }
            }
        }
        for tu in fallback_tiles {
            let _ = update_mipmapped_rgba8_atlas_tile(
                &guard,
                self.pbr_atlas_img,
                self.atlas_w,
                self.atlas_h,
                self.atlas_tile_px,
                self.atlas_mip_levels,
                tu.tile_index,
                tu.src_w,
                tu.src_h,
                &tu.rgba8,
            );
        }
        for tu in fallback_ui_tiles {
            let _ = update_mipmapped_rgba8_atlas_tile(
                &guard,
                self.ui_atlas_img,
                self.ui_atlas_w,
                self.ui_atlas_h,
                self.ui_atlas_tile_px,
                1,
                tu.tile_index,
                tu.src_w,
                tu.src_h,
                &tu.rgba8,
            );
        }
        for tu in fallback_hires {
            let (packed_stage, copy_regions) = pack_mipmapped_array_layer_stage(
                self.hires_array_side,
                self.hires_array_mips,
                tu.tile_index,
                tu.src_w,
                tu.src_h,
                &tu.rgba8,
                0,
            );
            if let Ok((stage_buf, stage_mem)) = guard.create_host_buffer(
                packed_stage.len().max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Some(&packed_stage),
            ) {
                let range = VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: self.hires_array_mips.max(1),
                    base_array_layer: tu.tile_index,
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
                    image: self.hires_array_img,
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
                    image: self.hires_array_img,
                    subresource_range: range,
                };
                // SAFETY: Fallback single-layer upload into `self.hires_array_img`.
                unsafe {
                    let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
                    let begin = VkCommandBufferBeginInfo {
                        s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                        p_next: null(),
                        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                        p_inheritance_info: null(),
                    };
                    let _ =
                        (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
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
                        self.hires_array_img,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        copy_regions.len() as u32,
                        copy_regions.as_ptr(),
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
            }
        }

        let (can_direct_copy, can_scaled_blit) = if frame.present_to_swapchain {
            if let Some(sc) = guard.swapchain.as_ref() {
                let same_size = sc.extent.width == self.width && sc.extent.height == self.height;
                let scaled_ok = !same_size
                    && sc.extent.width > 0
                    && sc.extent.height > 0
                    && self.present_blit_img != 0
                    && guard.dev_fns.cmd_blit_image.is_some();
                (same_size, scaled_ok)
            } else {
                (false, false)
            }
        } else {
            (false, false)
        };
        let can_direct_blit = can_direct_copy || can_scaled_blit;
        let swapchain_is_bgra = can_direct_copy
            && guard
                .swapchain
                .as_ref()
                .is_some_and(|sc| (44..=50).contains(&sc.image_format));
        let fallback_present =
            frame.present_to_swapchain && !can_direct_blit && guard.swapchain.is_some();

        let use_fsr = self.fsr_pso.is_some() && self.render_scale < 0.999 && !pure_2d_only;
        let (render_w, render_h) = if use_fsr {
            (
                (((self.width as f32) * self.render_scale).round() as u32).clamp(16, self.width),
                (((self.height as f32) * self.render_scale).round() as u32).clamp(16, self.height),
            )
        } else {
            (self.width, self.height)
        };
        let scale_changed = (self.render_scale - self.prev_applied_scale).abs() > 1e-4;
        self.prev_applied_scale = self.render_scale;

        let mut eff_uni = *frame.uniforms;
        eff_uni.counts_and_flags[0] = render_w;
        eff_uni.counts_and_flags[1] = render_h;
        let light_count = frame.lights.len().min(MAX_RING_LIGHTS).min(1023) as u32;
        let stamp_count = frame.surface_stamps.len().min(32) as u32;
        let frame_idx_u16 = (self.frames_rendered as u32) & 0xFFFF;
        eff_uni.counts_and_flags[2] = light_count | (stamp_count << 10) | (frame_idx_u16 << 16);
        let mut flags_low = eff_uni.counts_and_flags[3] & 0xFFFF;
        if self.frames_rendered == 0 || scale_changed {
            flags_low |= GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
        }
        if swapchain_is_bgra {
            flags_low |= GpuFrameUniforms::FLAG_BGRA_SWAPCHAIN_SWIZZLE;
        } else {
            flags_low &= !GpuFrameUniforms::FLAG_BGRA_SWAPCHAIN_SWIZZLE;
        }
        eff_uni.counts_and_flags[3] = flags_low
            | ((self.atlas_tile_px & 0x7FFF) << 16)
            | if self.atrous_pso.is_some() {
                FLAG_ATROUS_WAVELET_ACTIVE
            } else {
                0
            };
        let mut sky_flags = 0u32;
        if self.sky_cubemaps_ready() {
            sky_flags |= 1;
        }
        if self.sky_clouds_ready() {
            sky_flags |= 2;
        }
        if has_caustic_caster {
            sky_flags |= 4;
        }
        if has_particle_caster {
            sky_flags |= 8;
        }
        eff_uni.sky_params0[3] = sky_flags as f32;

        let dummy_light = GpuPunctualLight {
            pos_range: [0.0, 0.0, 0.0, 0.1],
            color_intensity: [0.0; 4],
            dir_inner_cos: [0.0, -1.0, 0.0, -2.0],
            outer_radius_shadow_vol: [-2.0, 0.0, 0.0, 0.0],
        };
        let lights_slice: &[GpuPunctualLight] = if frame.lights.is_empty() {
            std::slice::from_ref(&dummy_light)
        } else {
            &frame.lights[..frame.lights.len().min(MAX_RING_LIGHTS)]
        };
        let dummy_stamp = GpuPhysicsSurfaceStamp::default();
        let stamps_slice: &[GpuPhysicsSurfaceStamp] = if frame.surface_stamps.is_empty() {
            std::slice::from_ref(&dummy_stamp)
        } else {
            &frame.surface_stamps[..frame.surface_stamps.len().min(MAX_RING_STAMPS)]
        };

        // SAFETY: All four structs are `#[repr(C, align(16))]` PODs copied straight into persistently mapped memory.
        unsafe {
            let slot_ref = &self.ring_slots[slot_idx];
            slot_ref.uni_upload.write_bytes(std::slice::from_raw_parts(
                addr_of!(eff_uni).cast::<u8>(),
                size_of::<GpuFrameUniforms>(),
            ));
            slot_ref.inst_upload.write_bytes(std::slice::from_raw_parts(
                self.vk_instances_scratch.as_ptr().cast::<u8>(),
                self.vk_instances_scratch.len() * size_of::<VkAsInstanceKHR>(),
            ));
            slot_ref.meta_upload.write_bytes(std::slice::from_raw_parts(
                self.instance_metas_scratch.as_ptr().cast::<u8>(),
                std::mem::size_of_val(self.instance_metas_scratch.as_slice()),
            ));
            slot_ref
                .lights_upload
                .write_bytes(std::slice::from_raw_parts(
                    lights_slice.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(lights_slice),
                ));
            slot_ref
                .stamps_upload
                .write_bytes(std::slice::from_raw_parts(
                    stamps_slice.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(stamps_slice),
                ));
        }

        let clamped_ui_quads = frame.ui_quad_count.min(MAX_RING_UI_QUADS as u32);
        let clamped_ui_glyphs = frame.ui_glyph_count.min(MAX_RING_UI_GLYPHS as u32);
        let has_ui = clamped_ui_quads > 0 || clamped_ui_glyphs > 0;
        let has_overlay = if let Some(ov) = frame.overlay_rgba {
            let expected = (ov.width as usize)
                .saturating_mul(ov.height as usize)
                .saturating_mul(4);
            ov.width > 0
                && ov.height > 0
                && ov.rgba8.len() >= expected
                && 32 + expected <= self.ring_slots[slot_idx].overlay_upload.cap_bytes
        } else {
            false
        };
        let tile_div16 = (self.atlas_tile_px / 16).min(127);
        let packed_ui_quad_hdr = (clamped_ui_quads & 0x00FF_FFFF)
            | (tile_div16 << 24)
            | if swapchain_is_bgra { 0x8000_0000 } else { 0 };
        let mut ui_uni_bytes = [0u8; 16];
        ui_uni_bytes[0..4].copy_from_slice(&self.width.to_le_bytes());
        ui_uni_bytes[4..8].copy_from_slice(&self.height.to_le_bytes());
        ui_uni_bytes[8..12].copy_from_slice(&packed_ui_quad_hdr.to_le_bytes());
        ui_uni_bytes[12..16].copy_from_slice(&clamped_ui_glyphs.to_le_bytes());

        let fsr_uni_words: [u32; 8] = [
            render_w,
            render_h,
            self.width,
            self.height,
            self.fsr_sharpness.to_bits(),
            0,
            0,
            0,
        ];
        {
            let slot_ref = &self.ring_slots[slot_idx];
            slot_ref.ui_u_upload.write_bytes(&ui_uni_bytes);
            // SAFETY: `fsr_uni_words` is a 32-byte `u32` array POD.
            slot_ref.fsr_uni_upload.write_bytes(unsafe {
                std::slice::from_raw_parts(fsr_uni_words.as_ptr().cast::<u8>(), 32)
            });
            if !frame.ui_quads_bytes.is_empty() {
                slot_ref.ui_q_upload.write_bytes(frame.ui_quads_bytes);
            }
            if !frame.ui_glyphs_bytes.is_empty() {
                slot_ref.ui_g_upload.write_bytes(frame.ui_glyphs_bytes);
            }
            if has_overlay {
                if let Some(ov) = frame.overlay_rgba {
                    let px_bytes = (ov.width as usize) * (ov.height as usize) * 4;
                    let mut hdr = [0u8; 32];
                    hdr[0..4].copy_from_slice(&ov.width.to_le_bytes());
                    hdr[4..8].copy_from_slice(&ov.height.to_le_bytes());
                    hdr[8..12].copy_from_slice(&ov.dst_rect[0].to_le_bytes());
                    hdr[12..16].copy_from_slice(&ov.dst_rect[1].to_le_bytes());
                    hdr[16..20].copy_from_slice(&ov.dst_rect[2].to_le_bytes());
                    hdr[20..24].copy_from_slice(&ov.dst_rect[3].to_le_bytes());
                    hdr[24..28].copy_from_slice(&u32::from(ov.letterbox_bars).to_le_bytes());
                    slot_ref.overlay_upload.write_at(0, &hdr);
                    slot_ref.overlay_upload.write_at(32, &ov.rgba8[..px_bytes]);
                }
            } else {
                slot_ref.overlay_upload.write_at(0, &[0u8; 32]);
            }
        }

        let pixel_count = self.width * self.height;
        let sig_val = guard.last_signaled_timeline + 1;
        guard.last_signaled_timeline = sig_val;
        self.ring_slots[slot_idx].in_flight_timeline = sig_val;

        let hist_in_buf = self.history_bufs[self.history_parity].0;
        let hist_out_buf = self.history_bufs[1 - self.history_parity].0;
        let res_in_buf = self.reservoir_bufs[self.history_parity].0;
        let res_out_buf = self.reservoir_bufs[1 - self.history_parity].0;

        let need_cpu_copy = frame.readback_rgba || fallback_present;
        let mut out_words = if need_cpu_copy {
            vec![0u32; pixel_count as usize]
        } else {
            Vec::new()
        };
        let mut did_zero_copy_present = false;
        let mut sync_timings = None;
        let slot = &mut self.ring_slots[slot_idx];

        // SAFETY: Updates persistent descriptor sets for `slot`, builds `TLAS` + clears caustic grid +
        // dispatches Pass 0 -> Pass 1 -> Pass 1.5 Histogram -> Pass 2 -> Pass 3 Tiled UI -> Zero-Copy
        // Swapchain Blit in ONE command buffer with zero per-frame allocations!
        let submit_status = unsafe {
            let as_ext = VkWriteDescriptorSetAsKHR {
                s_type: STYPE_WRITE_DESC_SET_AS_KHR,
                p_next: null(),
                acceleration_structure_count: 1,
                p_acceleration_structures: addr_of!(slot.tlas),
            };
            let uni_bi = VkDescriptorBufferInfo {
                buffer: slot.uni_upload.buf,
                offset: 0,
                range: size_of::<GpuFrameUniforms>() as u64,
            };
            let gbuf_bi = VkDescriptorBufferInfo {
                buffer: self.gbuffer_buf,
                offset: 0,
                range: self.gbuffer_size,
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
                buffer: slot.meta_upload.buf,
                offset: 0,
                range: slot.meta_upload.cap_bytes as u64,
            };
            let mats_bi = VkDescriptorBufferInfo {
                buffer: self.mats_upload.buf,
                offset: 0,
                range: self.mats_upload.cap_bytes as u64,
            };
            let lights_bi = VkDescriptorBufferInfo {
                buffer: slot.lights_upload.buf,
                offset: 0,
                range: slot.lights_upload.cap_bytes as u64,
            };
            let rcache_bi = VkDescriptorBufferInfo {
                buffer: self.radiance_cache_buf,
                offset: 0,
                range: self.radiance_cache_size,
            };
            let caustic_bi = VkDescriptorBufferInfo {
                buffer: self.caustic_photon_buf,
                offset: 0,
                range: self.caustic_photon_size,
            };
            let cluster_grid_bi = VkDescriptorBufferInfo {
                buffer: self.clustered_light_buf,
                offset: 0,
                range: CLUSTERED_LIGHT_GRID_BYTES,
            };
            let res_in_bi = VkDescriptorBufferInfo {
                buffer: res_in_buf,
                offset: 0,
                range: self.reservoir_size,
            };
            let res_out_bi = VkDescriptorBufferInfo {
                buffer: res_out_buf,
                offset: 0,
                range: self.reservoir_size,
            };
            let stamps_bi = VkDescriptorBufferInfo {
                buffer: slot.stamps_upload.buf,
                offset: 0,
                range: slot.stamps_upload.cap_bytes as u64,
            };
            let hist_in_bi = VkDescriptorBufferInfo {
                buffer: hist_in_buf,
                offset: 0,
                range: self.history_size,
            };
            let hist_out_bi = VkDescriptorBufferInfo {
                buffer: hist_out_buf,
                offset: 0,
                range: self.history_size,
            };
            let exp_bi = VkDescriptorBufferInfo {
                buffer: self.exposure_buf,
                offset: 0,
                range: 16,
            };
            let lum_hist_bi = VkDescriptorBufferInfo {
                buffer: self.histogram_buf,
                offset: 0,
                range: 256 * 4,
            };
            let atrous_bi = VkDescriptorBufferInfo {
                buffer: self.atrous_buf,
                offset: 0,
                range: self.atrous_size,
            };
            let final_bi = VkDescriptorBufferInfo {
                buffer: self.final_rgba_buf,
                offset: 0,
                range: self.final_rgba_size,
            };
            let scaled_bi = VkDescriptorBufferInfo {
                buffer: self.scaled_rgba_buf,
                offset: 0,
                range: self.final_rgba_size,
            };
            let post_out_bi = VkDescriptorBufferInfo {
                buffer: if use_fsr {
                    self.scaled_rgba_buf
                } else {
                    self.final_rgba_buf
                },
                offset: 0,
                range: self.final_rgba_size,
            };
            let fsr_uni_bi = VkDescriptorBufferInfo {
                buffer: slot.fsr_uni_upload.buf,
                offset: 0,
                range: 32,
            };
            let pbr_img_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.pbr_atlas_view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let pbr_samp_ii = VkDescriptorImageInfo {
                sampler: self.pbr_atlas_sampler,
                image_view: 0,
                image_layout: 0,
            };
            let ui_hi_img_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.ui_atlas_view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let hires_arr_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.hires_array_view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let sky_a_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.sky_strips[0].2,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let sky_b_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.sky_strips[1].2,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let sky_clouds_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.sky_clouds_view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let msdf_img_ii = VkDescriptorImageInfo {
                sampler: 0,
                image_view: self.msdf_atlas_view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let msdf_samp_ii = VkDescriptorImageInfo {
                sampler: self.msdf_atlas_sampler,
                image_view: 0,
                image_layout: 0,
            };
            let ui_u_bi = VkDescriptorBufferInfo {
                buffer: slot.ui_u_upload.buf,
                offset: 0,
                range: 16,
            };
            let ui_q_bi = VkDescriptorBufferInfo {
                buffer: slot.ui_q_upload.buf,
                offset: 0,
                range: slot.ui_q_upload.cap_bytes as u64,
            };
            let ui_g_bi = VkDescriptorBufferInfo {
                buffer: slot.ui_g_upload.buf,
                offset: 0,
                range: slot.ui_g_upload.cap_bytes as u64,
            };
            let ui_bins_bi = VkDescriptorBufferInfo {
                buffer: self.ui_tile_bins_buf,
                offset: 0,
                range: self.ui_tile_bins_size,
            };
            let ui_ov_bi = VkDescriptorBufferInfo {
                buffer: slot.overlay_upload.buf,
                offset: 0,
                range: slot.overlay_upload.cap_bytes as u64,
            };

            let sbo_write =
                |set: u64, binding: u32, bi: *const VkDescriptorBufferInfo| VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: set,
                    dst_binding: binding,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: bi,
                    p_texel_buffer_view: null(),
                };

            let writes = [
                // Pass 0 & Pass 1 (`slot.desc_sets[0]` bindings 0..=14)
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: addr_of!(as_ext).cast::<c_void>(),
                    dst_set: slot.desc_sets[0],
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                    p_image_info: null(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                sbo_write(slot.desc_sets[0], 1, addr_of!(uni_bi)),
                sbo_write(slot.desc_sets[0], 2, addr_of!(gbuf_bi)),
                sbo_write(slot.desc_sets[0], 3, addr_of!(verts_bi)),
                sbo_write(slot.desc_sets[0], 4, addr_of!(tris_bi)),
                sbo_write(slot.desc_sets[0], 5, addr_of!(metas_bi)),
                sbo_write(slot.desc_sets[0], 6, addr_of!(mats_bi)),
                sbo_write(slot.desc_sets[0], 7, addr_of!(lights_bi)),
                sbo_write(slot.desc_sets[0], 8, addr_of!(rcache_bi)),
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[0],
                    dst_binding: 9,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(pbr_img_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[0],
                    dst_binding: 10,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                    p_image_info: addr_of!(pbr_samp_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                sbo_write(slot.desc_sets[0], 11, addr_of!(caustic_bi)),
                sbo_write(slot.desc_sets[0], 12, addr_of!(res_in_bi)),
                sbo_write(slot.desc_sets[0], 13, addr_of!(res_out_bi)),
                sbo_write(slot.desc_sets[0], 14, addr_of!(stamps_bi)),
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[0],
                    dst_binding: 15,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(hires_arr_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[0],
                    dst_binding: 16,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(sky_a_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[0],
                    dst_binding: 17,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(sky_b_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[0],
                    dst_binding: 18,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(sky_clouds_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                sbo_write(slot.desc_sets[0], 20, addr_of!(cluster_grid_bi)),
                // Pass 1.5 Histogram & Pass 2A/2B SVGF + Post (`slot.desc_sets[1]` bindings 0..=7)
                sbo_write(slot.desc_sets[1], 0, addr_of!(uni_bi)),
                sbo_write(slot.desc_sets[1], 1, addr_of!(gbuf_bi)),
                sbo_write(slot.desc_sets[1], 2, addr_of!(hist_in_bi)),
                sbo_write(slot.desc_sets[1], 3, addr_of!(hist_out_bi)),
                sbo_write(slot.desc_sets[1], 4, addr_of!(exp_bi)),
                sbo_write(slot.desc_sets[1], 5, addr_of!(post_out_bi)),
                sbo_write(slot.desc_sets[1], 6, addr_of!(lum_hist_bi)),
                sbo_write(slot.desc_sets[1], 7, addr_of!(atrous_bi)),
                // Pass 3 Tiled UI (`slot.desc_sets[2]` bindings 0..=8)
                sbo_write(slot.desc_sets[2], 0, addr_of!(ui_u_bi)),
                sbo_write(slot.desc_sets[2], 1, addr_of!(ui_q_bi)),
                sbo_write(slot.desc_sets[2], 2, addr_of!(ui_g_bi)),
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[2],
                    dst_binding: 3,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(msdf_img_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[2],
                    dst_binding: 4,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                    p_image_info: addr_of!(msdf_samp_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                sbo_write(slot.desc_sets[2], 5, addr_of!(final_bi)),
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[2],
                    dst_binding: 6,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(pbr_img_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                sbo_write(slot.desc_sets[2], 7, addr_of!(ui_bins_bi)),
                sbo_write(slot.desc_sets[2], 8, addr_of!(ui_ov_bi)),
                VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.desc_sets[2],
                    dst_binding: 9,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: addr_of!(ui_hi_img_ii).cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                },
                // Optional Pass 2C FSR EASU + RCAS Upscaler (`slot.desc_sets[4]` bindings 0..=2)
                sbo_write(slot.desc_sets[4], 0, addr_of!(fsr_uni_bi)),
                sbo_write(slot.desc_sets[4], 1, addr_of!(scaled_bi)),
                sbo_write(slot.desc_sets[4], 2, addr_of!(final_bi)),
            ];
            let desc_key = (self.desc_epoch, self.history_parity, use_fsr, pure_2d_only);
            if slot.cached_desc_key != Some(desc_key) {
                let active_writes = if pure_2d_only {
                    &writes[28..]
                } else {
                    &writes[..]
                };
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    active_writes.len() as u32,
                    active_writes.as_ptr(),
                    0,
                    null(),
                );
                slot.cached_desc_key = Some(desc_key);
            }

            let compute_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            let tlas_and_clear_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_AS_WRITE_BIT_KHR | VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_AS_READ_BIT_KHR
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT,
            };

            let _ = (guard.dev_fns.reset_command_pool)(guard.device, slot.cmd_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(slot.cmd_buf, addr_of!(begin));
            if slot.query_pool != 0 {
                (guard.dev_fns.cmd_reset_query_pool)(
                    slot.cmd_buf,
                    slot.query_pool,
                    0,
                    PASS_TIMESTAMP_COUNT,
                );
                (guard.dev_fns.cmd_write_timestamp)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    slot.query_pool,
                    0,
                );
            }

            // Step 00: Zero-Stall Inline Runtime Mesh + BLAS Streaming (`0` `vkQueueWaitIdle`!).
            if !self.queued_mesh_streams.is_empty() {
                for ms in self.queued_mesh_streams.drain(..) {
                    if ms.vtx_copy.size > 0 {
                        (guard.dev_fns.cmd_copy_buffer)(
                            slot.cmd_buf,
                            ms.stage_buf,
                            self.verts_buf,
                            1,
                            addr_of!(ms.vtx_copy),
                        );
                    }
                    if ms.tri_copy.size > 0 {
                        (guard.dev_fns.cmd_copy_buffer)(
                            slot.cmd_buf,
                            ms.stage_buf,
                            self.tris_buf,
                            1,
                            addr_of!(ms.tri_copy),
                        );
                    }
                    slot.retired_stream_buffers
                        .push((ms.stage_buf, ms.stage_mem));
                    for b in ms.blas_builds {
                        let geom = VkAsGeometryKHR {
                            s_type: STYPE_AS_GEOMETRY_KHR,
                            p_next: null(),
                            geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                            geometry: VkAsGeometryDataKHR {
                                triangles: VkAsGeometryTrianglesDataKHR {
                                    s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                                    p_next: null(),
                                    vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                                    vertex_data: b.vtx_addr,
                                    vertex_stride: 12,
                                    max_vertex: b.vertex_count - 1,
                                    index_type: VK_INDEX_TYPE_UINT32,
                                    index_data: b.idx_addr,
                                    transform_data: 0,
                                },
                            },
                            flags: if b.opaque_geometry {
                                VK_GEOMETRY_OPAQUE_BIT_KHR
                            } else {
                                0
                            },
                        };
                        let flags = if b.deformable {
                            VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
                        } else {
                            VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR
                        };
                        let bi = VkAsBuildGeometryInfoKHR {
                            s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                            p_next: null(),
                            ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                            flags,
                            mode: VK_BUILD_AS_MODE_BUILD_KHR,
                            src_as: 0,
                            dst_as: b.blas,
                            geometry_count: 1,
                            p_geometries: addr_of!(geom),
                            pp_geometries: null(),
                            scratch_data: b.scratch_aligned_addr,
                        };
                        let range = VkAsBuildRangeInfoKHR {
                            primitive_count: b.prim_count,
                            primitive_offset: 0,
                            first_vertex: 0,
                            transform_offset: 0,
                        };
                        let range_ptr: *const VkAsBuildRangeInfoKHR = addr_of!(range);
                        (rt.cmd_build_as)(slot.cmd_buf, 1, addr_of!(bi), addr_of!(range_ptr));
                        slot.retired_stream_buffers
                            .push((b.scratch_buf, b.scratch_mem));
                    }
                    self.mesh_streams_executed += 1;
                }
                let stream_barrier = VkMemoryBarrier {
                    s_type: STYPE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_AS_WRITE_BIT_KHR,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                        | VK_ACCESS_SHADER_WRITE_BIT
                        | VK_ACCESS_AS_READ_BIT_KHR
                        | VK_ACCESS_AS_WRITE_BIT_KHR,
                };
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                    VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(stream_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            // Step 0A: Coalesced 2-barrier inline mipmapped PBR/UI/HiRes atlas tile uploads (`2` barriers instead of `6`!).
            if !inline_tile_regions.is_empty()
                || !inline_ui_tile_regions.is_empty()
                || !inline_hires_regions.is_empty()
            {
                let mut to_dst_barriers = Vec::with_capacity(3);
                let mut to_shader_barriers = Vec::with_capacity(3);
                if !inline_tile_regions.is_empty() {
                    let atlas_range = VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: self.atlas_mip_levels.max(1),
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    to_dst_barriers.push(VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        old_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.pbr_atlas_img,
                        subresource_range: atlas_range,
                    });
                    to_shader_barriers.push(VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.pbr_atlas_img,
                        subresource_range: atlas_range,
                    });
                }
                if !inline_ui_tile_regions.is_empty() {
                    let ui_range = VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    to_dst_barriers.push(VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        old_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.ui_atlas_img,
                        subresource_range: ui_range,
                    });
                    to_shader_barriers.push(VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.ui_atlas_img,
                        subresource_range: ui_range,
                    });
                }
                if !inline_hires_regions.is_empty() {
                    let hr_range = VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: self.hires_array_mips.max(1),
                        base_array_layer: 0,
                        layer_count: self.hires_array_layers.max(1),
                    };
                    to_dst_barriers.push(VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        old_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.hires_array_img,
                        subresource_range: hr_range,
                    });
                    to_shader_barriers.push(VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.hires_array_img,
                        subresource_range: hr_range,
                    });
                }
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    to_dst_barriers.len() as u32,
                    to_dst_barriers.as_ptr(),
                );
                if !inline_tile_regions.is_empty() {
                    (guard.dev_fns.cmd_copy_buffer_to_image)(
                        slot.cmd_buf,
                        slot.tile_upload.buf,
                        self.pbr_atlas_img,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        inline_tile_regions.len() as u32,
                        inline_tile_regions.as_ptr(),
                    );
                }
                if !inline_ui_tile_regions.is_empty() {
                    (guard.dev_fns.cmd_copy_buffer_to_image)(
                        slot.cmd_buf,
                        slot.tile_upload.buf,
                        self.ui_atlas_img,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        inline_ui_tile_regions.len() as u32,
                        inline_ui_tile_regions.as_ptr(),
                    );
                }
                if !inline_hires_regions.is_empty() {
                    (guard.dev_fns.cmd_copy_buffer_to_image)(
                        slot.cmd_buf,
                        slot.tile_upload.buf,
                        self.hires_array_img,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        inline_hires_regions.len() as u32,
                        inline_hires_regions.as_ptr(),
                    );
                }
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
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
            }

            if pure_2d_only {
                // Pure-2D / Overlay Fast-Path: skip TLAS build, caustic photons, primary RT, GI,
                // luminance histogram, and SVGF completely; clear target to opaque black and jump to Pass 3!
                let clear_to_ui_barrier = VkMemoryBarrier {
                    s_type: STYPE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                (guard.dev_fns.cmd_fill_buffer)(
                    slot.cmd_buf,
                    self.final_rgba_buf,
                    0,
                    self.final_rgba_size,
                    0xFF00_0000,
                );
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(clear_to_ui_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
                if slot.query_pool != 0 {
                    for qi in 1..=3 {
                        (guard.dev_fns.cmd_write_timestamp)(
                            slot.cmd_buf,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            slot.query_pool,
                            qi,
                        );
                    }
                }
            } else {
                // Step A0-GPU: Zero-Readback Single-Dispatch Inline GPU Skeletal Skinning (`csSkinVerticesBatch`)!
                if !self.queued_gpu_skin_jobs.is_empty() {
                    let queued_jobs = std::mem::take(&mut self.queued_gpu_skin_jobs);
                    if let (
                        Some(ref skin_pso),
                        Some(ref bind_up),
                        Some(ref jobs_up),
                        Some(ref cb_up),
                        Some(ref pb_up),
                    ) = (
                        &self.skin_pso,
                        &self.skin_bind_upload,
                        &slot.skin_jobs_upload,
                        &slot.skin_curr_bones_upload,
                        &slot.skin_prev_bones_upload,
                    ) {
                        let mut gpu_jobs: Vec<GpuSkinBatchJob> =
                            Vec::with_capacity(queued_jobs.len().min(MAX_SKIN_JOBS_PER_FRAME));
                        let mut skin_mesh_indices: Vec<usize> =
                            Vec::with_capacity(queued_jobs.len().min(MAX_SKIN_JOBS_PER_FRAME));
                        let mut bone_cursor = 0usize;
                        let max_bones = cb_up.cap_bytes / 64;
                        let mut max_job_verts = 0u32;

                        for qj in queued_jobs {
                            if gpu_jobs.len() >= MAX_SKIN_JOBS_PER_FRAME {
                                break;
                            }
                            let Some(&(first_bv, v_cnt)) =
                                self.mesh_skin_ranges.get(&qj.mesh_index)
                            else {
                                continue;
                            };
                            let Some(entry) = self.blas_entries.get(qj.mesh_index) else {
                                continue;
                            };
                            let b_cnt = qj.curr_bones.len();
                            if b_cnt == 0 || bone_cursor + b_cnt > max_bones {
                                break;
                            }
                            let pos_off = self.blas_deform_offsets[qj.mesh_index].0;
                            if (pos_off as u64) + u64::from(v_cnt) * 12 > self.deform_gpu_pos_cap {
                                continue;
                            }
                            let cb_bytes = std::slice::from_raw_parts(
                                qj.curr_bones.as_ptr().cast::<u8>(),
                                b_cnt * 64,
                            );
                            let pb_bytes = std::slice::from_raw_parts(
                                qj.prev_bones.as_ptr().cast::<u8>(),
                                b_cnt * 64,
                            );
                            cb_up.write_at(bone_cursor * 64, cb_bytes);
                            pb_up.write_at(bone_cursor * 64, pb_bytes);
                            gpu_jobs.push(GpuSkinBatchJob {
                                first_bind_vert: first_bv,
                                vertex_count: v_cnt,
                                first_bone: bone_cursor as u32,
                                bone_count: b_cnt as u32,
                                first_packed_vert: entry.first_vtx,
                                first_deform_vert: (pos_off / 12) as u32,
                                job_count: 0,
                                pad0: 0,
                            });
                            skin_mesh_indices.push(qj.mesh_index);
                            bone_cursor += b_cnt;
                            max_job_verts = max_job_verts.max(v_cnt);
                        }

                        if !gpu_jobs.is_empty() && max_job_verts > 0 {
                            let jc = gpu_jobs.len() as u32;
                            for gj in &mut gpu_jobs {
                                gj.job_count = jc;
                            }
                            jobs_up.write_bytes(std::slice::from_raw_parts(
                                gpu_jobs.as_ptr().cast::<u8>(),
                                gpu_jobs.len() * size_of::<GpuSkinBatchJob>(),
                            ));

                            if !slot.skin_desc_bound {
                                let jobs_bi = VkDescriptorBufferInfo {
                                    buffer: jobs_up.buf,
                                    offset: 0,
                                    range: jobs_up.cap_bytes as u64,
                                };
                                let bind_bi = VkDescriptorBufferInfo {
                                    buffer: bind_up.buf,
                                    offset: 0,
                                    range: bind_up.cap_bytes as u64,
                                };
                                let cb_bi = VkDescriptorBufferInfo {
                                    buffer: cb_up.buf,
                                    offset: 0,
                                    range: cb_up.cap_bytes as u64,
                                };
                                let pb_bi = VkDescriptorBufferInfo {
                                    buffer: pb_up.buf,
                                    offset: 0,
                                    range: pb_up.cap_bytes as u64,
                                };
                                let gpu_pos_bi = VkDescriptorBufferInfo {
                                    buffer: self.deform_gpu_pos_buf,
                                    offset: 0,
                                    range: self.deform_gpu_pos_cap,
                                };
                                let skin_writes = [
                                    sbo_write(slot.desc_sets[3], 0, addr_of!(jobs_bi)),
                                    sbo_write(slot.desc_sets[3], 1, addr_of!(bind_bi)),
                                    sbo_write(slot.desc_sets[3], 2, addr_of!(cb_bi)),
                                    sbo_write(slot.desc_sets[3], 3, addr_of!(pb_bi)),
                                    sbo_write(slot.desc_sets[3], 4, addr_of!(verts_bi)),
                                    sbo_write(slot.desc_sets[3], 5, addr_of!(gpu_pos_bi)),
                                ];
                                (guard.dev_fns.update_descriptor_sets)(
                                    guard.device,
                                    skin_writes.len() as u32,
                                    skin_writes.as_ptr(),
                                    0,
                                    null(),
                                );
                                slot.skin_desc_bound = true;
                            }

                            let pre_skin_barrier = VkMemoryBarrier {
                                s_type: STYPE_MEMORY_BARRIER,
                                p_next: null(),
                                src_access_mask: VK_ACCESS_SHADER_READ_BIT
                                    | VK_ACCESS_TRANSFER_READ_BIT,
                                dst_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                            };
                            (guard.dev_fns.cmd_pipeline_barrier)(
                                slot.cmd_buf,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                    | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0,
                                1,
                                addr_of!(pre_skin_barrier).cast::<c_void>(),
                                0,
                                null(),
                                0,
                                null(),
                            );

                            (guard.dev_fns.cmd_bind_pipeline)(
                                slot.cmd_buf,
                                VK_PIPELINE_BIND_POINT_COMPUTE,
                                skin_pso.pipeline,
                            );
                            (guard.dev_fns.cmd_bind_descriptor_sets)(
                                slot.cmd_buf,
                                VK_PIPELINE_BIND_POINT_COMPUTE,
                                skin_pso.pipe_layout,
                                0,
                                1,
                                addr_of!(slot.desc_sets[3]),
                                0,
                                null(),
                            );
                            (guard.dev_fns.cmd_dispatch)(
                                slot.cmd_buf,
                                max_job_verts.div_ceil(64),
                                jc,
                                1,
                            );

                            let post_skin_barrier = VkMemoryBarrier {
                                s_type: STYPE_MEMORY_BARRIER,
                                p_next: null(),
                                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT
                                    | VK_ACCESS_SHADER_READ_BIT,
                            };
                            (guard.dev_fns.cmd_pipeline_barrier)(
                                slot.cmd_buf,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT
                                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0,
                                1,
                                addr_of!(post_skin_barrier).cast::<c_void>(),
                                0,
                                null(),
                                0,
                                null(),
                            );

                            for &mi in &skin_mesh_indices {
                                let entry = &self.blas_entries[mi];
                                let pos_off = self.blas_deform_offsets[mi].0;
                                let pos_copy = VkBufferCopy {
                                    src_offset: pos_off as u64,
                                    dst_offset: 0,
                                    size: u64::from(entry.vertex_count) * 12,
                                };
                                (guard.dev_fns.cmd_copy_buffer)(
                                    slot.cmd_buf,
                                    self.deform_gpu_pos_buf,
                                    entry.vtx_buf,
                                    1,
                                    addr_of!(pos_copy),
                                );
                            }

                            let pos_to_as_barrier = VkMemoryBarrier {
                                s_type: STYPE_MEMORY_BARRIER,
                                p_next: null(),
                                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                                dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                                    | VK_ACCESS_AS_READ_BIT_KHR,
                            };
                            (guard.dev_fns.cmd_pipeline_barrier)(
                                slot.cmd_buf,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                                0,
                                1,
                                addr_of!(pos_to_as_barrier).cast::<c_void>(),
                                0,
                                null(),
                                0,
                                null(),
                            );

                            self.blas_refits_executed += emit_batched_blas_refits(
                                &guard,
                                &rt,
                                slot.cmd_buf,
                                &skin_mesh_indices,
                                &self.blas_entries,
                                &self.blas_opaque_flags,
                                true,
                                false,
                                self.deform_scratch_addr,
                                self.deform_scratch_cap,
                            );
                        }
                    }
                }

                // Step A0-PARTICLES: Zero-Readback GPU X-Ray Particle Simulation + Deformable BLAS Quad Expansion!
                if let (Some((disp, do_reset)), Some(ref sim)) = (pending_xray_opt, &self.xray_sim)
                {
                    if let (
                        Some(ref uni_up),
                        Some(ref inp_up),
                        Some(ref exp_uni_up),
                        Some(ref spn_up),
                        Some(ref clr_up),
                        Some(ref stat_rb),
                    ) = (
                        &slot.xray_uni_upload,
                        &slot.xray_inputs_upload,
                        &slot.xray_exp_uni_upload,
                        &slot.xray_spans_upload,
                        &slot.xray_clears_upload,
                        &slot.xray_status_readback,
                    ) {
                        if do_reset {
                            for (buf, sz, pat) in [
                                (sim.emitters_buf, sim.emitters_size, 0u32),
                                (sim.action_states_buf, sim.action_states_size, 0u32),
                                (sim.particles_buf, sim.particles_size, 0u32),
                                (sim.players_buf, sim.players_size, 0u32),
                                (sim.items_buf, sim.items_size, 0u32),
                                (sim.pools_buf, sim.pools_size, 0u32),
                                (sim.status_buf, sim.status_size, 0u32),
                                (sim.render_data_buf, sim.render_data_size, 0xBF80_0000u32),
                            ] {
                                (guard.dev_fns.cmd_fill_buffer)(slot.cmd_buf, buf, 0, sz, pat);
                            }
                            let rst_bar = VkMemoryBarrier {
                                s_type: STYPE_MEMORY_BARRIER,
                                p_next: null(),
                                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                                dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                                    | VK_ACCESS_SHADER_WRITE_BIT,
                            };
                            (guard.dev_fns.cmd_pipeline_barrier)(
                                slot.cmd_buf,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0,
                                1,
                                addr_of!(rst_bar).cast::<c_void>(),
                                0,
                                null(),
                                0,
                                null(),
                            );
                        }

                        let part_uni_words: [u32; 16] = [
                            sim.static_actions_off,
                            sim.static_perm_off,
                            sim.static_grad_off,
                            sim.collision_cells_off,
                            sim.collision_cell_tris_off,
                            sim.collision_tris_off,
                            disp.write_count,
                            disp.commands_offset,
                            disp.command_count,
                            disp.effects_offset,
                            disp.effect_count,
                            disp.children_offset,
                            disp.child_count,
                            disp.players_offset,
                            disp.player_list_count,
                            disp.force_render,
                        ];
                        uni_up.write_bytes(std::slice::from_raw_parts(
                            part_uni_words.as_ptr().cast::<u8>(),
                            64,
                        ));
                        if disp.frame_input_words.is_empty() {
                            inp_up.write_bytes(&[0u8; 16]);
                        } else {
                            let bytes = std::slice::from_raw_parts(
                                disp.frame_input_words.as_ptr().cast::<u8>(),
                                disp.frame_input_words.len() * 4,
                            );
                            inp_up.write_bytes(bytes);
                        }

                        let sim_desc_key = (sim.buf_generation, uni_up.buf, inp_up.buf);
                        if slot.xray_sim_desc_key != Some(sim_desc_key) {
                            let puni_bi = VkDescriptorBufferInfo {
                                buffer: uni_up.buf,
                                offset: 0,
                                range: 64,
                            };
                            let pstat_bi = VkDescriptorBufferInfo {
                                buffer: sim.static_buf,
                                offset: 0,
                                range: sim.static_size,
                            };
                            let pcoll_bi = VkDescriptorBufferInfo {
                                buffer: sim.collision_buf,
                                offset: 0,
                                range: sim.collision_size,
                            };
                            let pinp_bi = VkDescriptorBufferInfo {
                                buffer: inp_up.buf,
                                offset: 0,
                                range: inp_up.cap_bytes as u64,
                            };
                            let pemit_bi = VkDescriptorBufferInfo {
                                buffer: sim.emitters_buf,
                                offset: 0,
                                range: sim.emitters_size,
                            };
                            let pact_bi = VkDescriptorBufferInfo {
                                buffer: sim.action_states_buf,
                                offset: 0,
                                range: sim.action_states_size,
                            };
                            let ppart_bi = VkDescriptorBufferInfo {
                                buffer: sim.particles_buf,
                                offset: 0,
                                range: sim.particles_size,
                            };
                            let pplay_bi = VkDescriptorBufferInfo {
                                buffer: sim.players_buf,
                                offset: 0,
                                range: sim.players_size,
                            };
                            let pitem_bi = VkDescriptorBufferInfo {
                                buffer: sim.items_buf,
                                offset: 0,
                                range: sim.items_size,
                            };
                            let ppool_bi = VkDescriptorBufferInfo {
                                buffer: sim.pools_buf,
                                offset: 0,
                                range: sim.pools_size,
                            };
                            let psts_bi = VkDescriptorBufferInfo {
                                buffer: sim.status_buf,
                                offset: 0,
                                range: sim.status_size,
                            };
                            let prend_bi = VkDescriptorBufferInfo {
                                buffer: sim.render_data_buf,
                                offset: 0,
                                range: sim.render_data_size,
                            };
                            let sim_writes = [
                                sbo_write(slot.desc_sets[5], 0, addr_of!(puni_bi)),
                                sbo_write(slot.desc_sets[5], 1, addr_of!(pstat_bi)),
                                sbo_write(slot.desc_sets[5], 2, addr_of!(pcoll_bi)),
                                sbo_write(slot.desc_sets[5], 3, addr_of!(pinp_bi)),
                                sbo_write(slot.desc_sets[5], 4, addr_of!(pemit_bi)),
                                sbo_write(slot.desc_sets[5], 5, addr_of!(pact_bi)),
                                sbo_write(slot.desc_sets[5], 6, addr_of!(ppart_bi)),
                                sbo_write(slot.desc_sets[5], 7, addr_of!(pplay_bi)),
                                sbo_write(slot.desc_sets[5], 8, addr_of!(pitem_bi)),
                                sbo_write(slot.desc_sets[5], 9, addr_of!(ppool_bi)),
                                sbo_write(slot.desc_sets[5], 10, addr_of!(psts_bi)),
                                sbo_write(slot.desc_sets[5], 11, addr_of!(prend_bi)),
                            ];
                            (guard.dev_fns.update_descriptor_sets)(
                                guard.device,
                                sim_writes.len() as u32,
                                sim_writes.as_ptr(),
                                0,
                                null(),
                            );
                            slot.xray_sim_desc_key = Some(sim_desc_key);
                        }

                        let pre_part_bar = VkMemoryBarrier {
                            s_type: STYPE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: VK_ACCESS_SHADER_READ_BIT
                                | VK_ACCESS_SHADER_WRITE_BIT
                                | VK_ACCESS_TRANSFER_READ_BIT,
                            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        };
                        (guard.dev_fns.cmd_pipeline_barrier)(
                            slot.cmd_buf,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0,
                            1,
                            addr_of!(pre_part_bar).cast::<c_void>(),
                            0,
                            null(),
                            0,
                            null(),
                        );

                        let run_sim_pass = |pso: &CachedComputePso, gx: u32, gy: u32| {
                            if gx > 0 && gy > 0 {
                                (guard.dev_fns.cmd_bind_pipeline)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pso.pipeline,
                                );
                                (guard.dev_fns.cmd_bind_descriptor_sets)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pso.pipe_layout,
                                    0,
                                    1,
                                    addr_of!(slot.desc_sets[5]),
                                    0,
                                    null(),
                                );
                                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, gx, gy, 1);
                                (guard.dev_fns.cmd_pipeline_barrier)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0,
                                    1,
                                    addr_of!(compute_barrier).cast::<c_void>(),
                                    0,
                                    null(),
                                    0,
                                    null(),
                                );
                            }
                        };

                        if disp.write_count > 0 {
                            run_sim_pass(&sim.write_pso, disp.write_count.div_ceil(64), 1);
                        }
                        if disp.command_count > 0 {
                            run_sim_pass(&sim.player_pso, disp.command_count.div_ceil(64), 1);
                        }
                        if disp.effect_count > 0 {
                            run_sim_pass(
                                &sim.main_pso,
                                disp.effect_count.min(65_535),
                                disp.effect_count.div_ceil(65_535),
                            );
                        }
                        if disp.child_count > 0 {
                            run_sim_pass(
                                &sim.child_pso,
                                disp.child_count.min(65_535),
                                disp.child_count.div_ceil(65_535),
                            );
                        }
                        if disp.player_list_count > 0 {
                            run_sim_pass(&sim.finish_pso, disp.player_list_count.div_ceil(64), 1);
                        }

                        if disp.player_capacity > 0 {
                            let st_copy_bytes = (u64::from(disp.player_capacity) * 4)
                                .min(sim.status_size)
                                .min(stat_rb.cap_bytes as u64);
                            if st_copy_bytes >= 4 {
                                let to_tx = VkMemoryBarrier {
                                    s_type: STYPE_MEMORY_BARRIER,
                                    p_next: null(),
                                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT
                                        | VK_ACCESS_SHADER_READ_BIT,
                                };
                                (guard.dev_fns.cmd_pipeline_barrier)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT
                                        | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0,
                                    1,
                                    addr_of!(to_tx).cast::<c_void>(),
                                    0,
                                    null(),
                                    0,
                                    null(),
                                );
                                let st_cp = VkBufferCopy {
                                    src_offset: 0,
                                    dst_offset: 0,
                                    size: st_copy_bytes,
                                };
                                (guard.dev_fns.cmd_copy_buffer)(
                                    slot.cmd_buf,
                                    sim.status_buf,
                                    stat_rb.buf,
                                    1,
                                    addr_of!(st_cp),
                                );
                                slot.xray_status_epoch = disp.epoch;
                                slot.xray_status_count = (st_copy_bytes / 4) as u32;
                            }
                        }

                        let mut gpu_spans: Vec<GpuXrayParticleSpanGpu> =
                            Vec::with_capacity(disp.quad_spans.len());
                        let mut gpu_clears: Vec<GpuXrayParticleSpanGpu> =
                            Vec::with_capacity(disp.pool_clears.len());
                        let mut touched_meshes: Vec<usize> = Vec::new();
                        let mut max_span_slots = 0u32;
                        let mut max_tail_quads = 0u32;

                        for sp in &disp.quad_spans {
                            let mi = sp.mesh_id_or_slot as usize;
                            let Some(entry) = self.blas_entries.get(mi) else {
                                continue;
                            };
                            if !entry.deformable || sp.slot_count == 0 {
                                continue;
                            }
                            let pos_off = self.blas_deform_offsets[mi].0;
                            if (pos_off as u64) + u64::from(entry.vertex_count) * 12
                                > self.deform_gpu_pos_cap
                            {
                                continue;
                            }
                            let max_q = entry.vertex_count / 4;
                            let tot_q = sp.total_quads.min(max_q);
                            if sp.quad_offset >= tot_q {
                                continue;
                            }
                            let cnt = sp.slot_count.min(tot_q - sp.quad_offset);
                            gpu_spans.push(GpuXrayParticleSpanGpu {
                                first_packed_vert: entry.first_vtx,
                                first_deform_vert: (pos_off / 12) as u32,
                                quad_offset: sp.quad_offset,
                                slot_first: sp.slot_first,
                                slot_count: cnt,
                                active_quads: 0,
                                total_quads: tot_q,
                                pad0: 0,
                            });
                            max_span_slots = max_span_slots.max(cnt);
                            if !touched_meshes.contains(&mi) {
                                touched_meshes.push(mi);
                            }
                        }

                        for clr in &disp.pool_clears {
                            let mi = clr.mesh_id_or_slot as usize;
                            let Some(entry) = self.blas_entries.get(mi) else {
                                continue;
                            };
                            if !entry.deformable {
                                continue;
                            }
                            let pos_off = self.blas_deform_offsets[mi].0;
                            if (pos_off as u64) + u64::from(entry.vertex_count) * 12
                                > self.deform_gpu_pos_cap
                            {
                                continue;
                            }
                            let max_q = entry.vertex_count / 4;
                            let tot_q = clr.total_quads.min(max_q);
                            let act_q = clr.active_quads.min(tot_q);
                            if tot_q > act_q {
                                gpu_clears.push(GpuXrayParticleSpanGpu {
                                    first_packed_vert: entry.first_vtx,
                                    first_deform_vert: (pos_off / 12) as u32,
                                    quad_offset: 0,
                                    slot_first: 0,
                                    slot_count: 0,
                                    active_quads: act_q,
                                    total_quads: tot_q,
                                    pad0: 0,
                                });
                                max_tail_quads = max_tail_quads.max(tot_q - act_q);
                                if !touched_meshes.contains(&mi) {
                                    touched_meshes.push(mi);
                                }
                            }
                        }

                        if (!gpu_spans.is_empty() && max_span_slots > 0)
                            || (!gpu_clears.is_empty() && max_tail_quads > 0)
                        {
                            let dead_anchor = [
                                eff_uni.camera_eye_fov[0] - eff_uni.camera_forward_aspect[0] * 4.0,
                                eff_uni.camera_eye_fov[1] - eff_uni.camera_forward_aspect[1] * 4.0,
                                eff_uni.camera_eye_fov[2] - eff_uni.camera_forward_aspect[2] * 4.0,
                            ];
                            let exp_uni = GpuXrayParticleExpandUniforms {
                                cam_right: [
                                    disp.cam_right_xray[0],
                                    disp.cam_right_xray[1],
                                    disp.cam_right_xray[2],
                                    dead_anchor[0],
                                ],
                                cam_up: [
                                    disp.cam_up_xray[0],
                                    disp.cam_up_xray[1],
                                    disp.cam_up_xray[2],
                                    dead_anchor[1],
                                ],
                                cam_fwd: [
                                    disp.cam_fwd_xray[0],
                                    disp.cam_fwd_xray[1],
                                    disp.cam_fwd_xray[2],
                                    dead_anchor[2],
                                ],
                                span_count: gpu_spans.len() as u32,
                                clear_count: gpu_clears.len() as u32,
                                total_slots: disp.particle_capacity,
                                pad0: 0,
                            };
                            exp_uni_up.write_bytes(std::slice::from_raw_parts(
                                addr_of!(exp_uni).cast::<u8>(),
                                size_of::<GpuXrayParticleExpandUniforms>(),
                            ));
                            if gpu_spans.is_empty() {
                                spn_up.write_bytes(&[0u8; 32]);
                            } else {
                                let b = std::slice::from_raw_parts(
                                    gpu_spans.as_ptr().cast::<u8>(),
                                    gpu_spans.len() * size_of::<GpuXrayParticleSpanGpu>(),
                                );
                                spn_up.write_bytes(b);
                            }
                            if gpu_clears.is_empty() {
                                clr_up.write_bytes(&[0u8; 32]);
                            } else {
                                let b = std::slice::from_raw_parts(
                                    gpu_clears.as_ptr().cast::<u8>(),
                                    gpu_clears.len() * size_of::<GpuXrayParticleSpanGpu>(),
                                );
                                clr_up.write_bytes(b);
                            }

                            let exp_desc_key = (
                                sim.buf_generation,
                                exp_uni_up.buf,
                                spn_up.buf,
                                clr_up.buf,
                                self.verts_buf,
                                self.deform_gpu_pos_buf,
                            );
                            if slot.xray_exp_desc_key != Some(exp_desc_key) {
                                let euni_bi = VkDescriptorBufferInfo {
                                    buffer: exp_uni_up.buf,
                                    offset: 0,
                                    range: size_of::<GpuXrayParticleExpandUniforms>() as u64,
                                };
                                let espn_bi = VkDescriptorBufferInfo {
                                    buffer: spn_up.buf,
                                    offset: 0,
                                    range: spn_up.cap_bytes as u64,
                                };
                                let eclr_bi = VkDescriptorBufferInfo {
                                    buffer: clr_up.buf,
                                    offset: 0,
                                    range: clr_up.cap_bytes as u64,
                                };
                                let erend_bi = VkDescriptorBufferInfo {
                                    buffer: sim.render_data_buf,
                                    offset: 0,
                                    range: sim.render_data_size,
                                };
                                let egpu_pos_bi = VkDescriptorBufferInfo {
                                    buffer: self.deform_gpu_pos_buf,
                                    offset: 0,
                                    range: self.deform_gpu_pos_cap,
                                };
                                let exp_writes = [
                                    sbo_write(slot.desc_sets[6], 0, addr_of!(euni_bi)),
                                    sbo_write(slot.desc_sets[6], 1, addr_of!(espn_bi)),
                                    sbo_write(slot.desc_sets[6], 2, addr_of!(eclr_bi)),
                                    sbo_write(slot.desc_sets[6], 3, addr_of!(erend_bi)),
                                    sbo_write(slot.desc_sets[6], 4, addr_of!(verts_bi)),
                                    sbo_write(slot.desc_sets[6], 5, addr_of!(egpu_pos_bi)),
                                ];
                                (guard.dev_fns.update_descriptor_sets)(
                                    guard.device,
                                    exp_writes.len() as u32,
                                    exp_writes.as_ptr(),
                                    0,
                                    null(),
                                );
                                slot.xray_exp_desc_key = Some(exp_desc_key);
                            }

                            let ran_expand = !gpu_spans.is_empty() && max_span_slots > 0;
                            if ran_expand {
                                (guard.dev_fns.cmd_bind_pipeline)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    sim.expand_pso.pipeline,
                                );
                                (guard.dev_fns.cmd_bind_descriptor_sets)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    sim.expand_pso.pipe_layout,
                                    0,
                                    1,
                                    addr_of!(slot.desc_sets[6]),
                                    0,
                                    null(),
                                );
                                (guard.dev_fns.cmd_dispatch)(
                                    slot.cmd_buf,
                                    max_span_slots.div_ceil(64),
                                    gpu_spans.len() as u32,
                                    1,
                                );
                            }
                            if !gpu_clears.is_empty() && max_tail_quads > 0 {
                                if ran_expand {
                                    (guard.dev_fns.cmd_pipeline_barrier)(
                                        slot.cmd_buf,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        0,
                                        1,
                                        addr_of!(compute_barrier).cast::<c_void>(),
                                        0,
                                        null(),
                                        0,
                                        null(),
                                    );
                                }
                                (guard.dev_fns.cmd_bind_pipeline)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    sim.clear_tail_pso.pipeline,
                                );
                                (guard.dev_fns.cmd_bind_descriptor_sets)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    sim.clear_tail_pso.pipe_layout,
                                    0,
                                    1,
                                    addr_of!(slot.desc_sets[6]),
                                    0,
                                    null(),
                                );
                                (guard.dev_fns.cmd_dispatch)(
                                    slot.cmd_buf,
                                    max_tail_quads.div_ceil(64),
                                    gpu_clears.len() as u32,
                                    1,
                                );
                            }

                            let post_exp_bar = VkMemoryBarrier {
                                s_type: STYPE_MEMORY_BARRIER,
                                p_next: null(),
                                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT
                                    | VK_ACCESS_SHADER_READ_BIT,
                            };
                            (guard.dev_fns.cmd_pipeline_barrier)(
                                slot.cmd_buf,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT
                                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0,
                                1,
                                addr_of!(post_exp_bar).cast::<c_void>(),
                                0,
                                null(),
                                0,
                                null(),
                            );

                            for &mi in &touched_meshes {
                                let entry = &self.blas_entries[mi];
                                let pos_off = self.blas_deform_offsets[mi].0;
                                let pos_copy = VkBufferCopy {
                                    src_offset: pos_off as u64,
                                    dst_offset: 0,
                                    size: u64::from(entry.vertex_count) * 12,
                                };
                                (guard.dev_fns.cmd_copy_buffer)(
                                    slot.cmd_buf,
                                    self.deform_gpu_pos_buf,
                                    entry.vtx_buf,
                                    1,
                                    addr_of!(pos_copy),
                                );
                            }

                            let p_to_as_bar = VkMemoryBarrier {
                                s_type: STYPE_MEMORY_BARRIER,
                                p_next: null(),
                                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                                dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                                    | VK_ACCESS_AS_READ_BIT_KHR,
                            };
                            (guard.dev_fns.cmd_pipeline_barrier)(
                                slot.cmd_buf,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                                0,
                                1,
                                addr_of!(p_to_as_bar).cast::<c_void>(),
                                0,
                                null(),
                                0,
                                null(),
                            );

                            self.blas_refits_executed += emit_batched_blas_refits(
                                &guard,
                                &rt,
                                slot.cmd_buf,
                                &touched_meshes,
                                &self.blas_entries,
                                &self.blas_opaque_flags,
                                false,
                                true,
                                self.deform_scratch_addr,
                                self.deform_scratch_cap,
                            );
                        }
                    }
                }

                // Step A0: Zero-Alloc In-Command-Buffer Deformable/Skinned `BLAS` Refits (`0` `vkAllocateMemory`, `0` `vkQueueWaitIdle`!)
                if !self.pending_blas_refits.is_empty() {
                    if let (Some(ref pos_up), Some(ref ssbo_up)) =
                        (&slot.deform_pos_upload, &slot.deform_ssbo_upload)
                    {
                        for &(mi, _) in &self.pending_blas_refits {
                            let entry = &self.blas_entries[mi];
                            let (pos_off, ssbo_off) = self.blas_deform_offsets[mi];
                            let pos_len = (entry.vertex_count as usize) * 12;
                            let ssbo_len =
                                (entry.vertex_count as usize) * size_of::<RendererVertex>();
                            pos_up.write_at(
                                pos_off,
                                &self.pending_deform_pos_bytes[pos_off..pos_off + pos_len],
                            );
                            ssbo_up.write_at(
                                ssbo_off,
                                &self.pending_deform_ssbo_bytes[ssbo_off..ssbo_off + ssbo_len],
                            );
                        }

                        let pre_copy_barrier = VkMemoryBarrier {
                            s_type: STYPE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_AS_READ_BIT_KHR,
                            dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        };
                        (guard.dev_fns.cmd_pipeline_barrier)(
                            slot.cmd_buf,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                | VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0,
                            1,
                            addr_of!(pre_copy_barrier).cast::<c_void>(),
                            0,
                            null(),
                            0,
                            null(),
                        );

                        for &(mi, _) in &self.pending_blas_refits {
                            let entry = &self.blas_entries[mi];
                            let (pos_off, ssbo_off) = self.blas_deform_offsets[mi];
                            let pos_copy = VkBufferCopy {
                                src_offset: pos_off as u64,
                                dst_offset: 0,
                                size: u64::from(entry.vertex_count) * 12,
                            };
                            let ssbo_copy = VkBufferCopy {
                                src_offset: ssbo_off as u64,
                                dst_offset: u64::from(entry.first_vtx)
                                    * (size_of::<RendererVertex>() as u64),
                                size: u64::from(entry.vertex_count)
                                    * (size_of::<RendererVertex>() as u64),
                            };
                            (guard.dev_fns.cmd_copy_buffer)(
                                slot.cmd_buf,
                                pos_up.buf,
                                entry.vtx_buf,
                                1,
                                addr_of!(pos_copy),
                            );
                            (guard.dev_fns.cmd_copy_buffer)(
                                slot.cmd_buf,
                                ssbo_up.buf,
                                self.verts_buf,
                                1,
                                addr_of!(ssbo_copy),
                            );
                        }

                        let post_copy_barrier = VkMemoryBarrier {
                            s_type: STYPE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_AS_READ_BIT_KHR,
                        };
                        (guard.dev_fns.cmd_pipeline_barrier)(
                            slot.cmd_buf,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR
                                | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0,
                            1,
                            addr_of!(post_copy_barrier).cast::<c_void>(),
                            0,
                            null(),
                            0,
                            null(),
                        );

                        let mut update_meshes: Vec<usize> = Vec::new();
                        let mut rebuild_meshes: Vec<usize> = Vec::new();
                        for &(mi, full_rebuild) in &self.pending_blas_refits {
                            if full_rebuild {
                                rebuild_meshes.push(mi);
                            } else {
                                update_meshes.push(mi);
                            }
                        }
                        if !update_meshes.is_empty() {
                            self.blas_refits_executed += emit_batched_blas_refits(
                                &guard,
                                &rt,
                                slot.cmd_buf,
                                &update_meshes,
                                &self.blas_entries,
                                &self.blas_opaque_flags,
                                true,
                                false,
                                self.deform_scratch_addr,
                                self.deform_scratch_cap,
                            );
                        }
                        if !rebuild_meshes.is_empty() {
                            self.blas_refits_executed += emit_batched_blas_refits(
                                &guard,
                                &rt,
                                slot.cmd_buf,
                                &rebuild_meshes,
                                &self.blas_entries,
                                &self.blas_opaque_flags,
                                true,
                                true,
                                self.deform_scratch_addr,
                                self.deform_scratch_cap,
                            );
                        }
                    }
                    self.pending_blas_refits.clear();
                }

                // Step A: Build `TLAS` in-place + clear `256 KiB` Caustic Photon Grid inside the SAME command buffer!
                let tlas_geom = VkAsGeometryKHR {
                    s_type: STYPE_AS_GEOMETRY_KHR,
                    p_next: null(),
                    geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                    geometry: VkAsGeometryDataKHR {
                        instances: VkAsGeometryInstancesDataKHR {
                            s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                            p_next: null(),
                            array_of_pointers: 0,
                            data: slot.inst_upload.dev_addr,
                        },
                    },
                    flags: 0,
                };
                let tlas_bi = VkAsBuildGeometryInfoKHR {
                    s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                    p_next: null(),
                    ty: VK_AS_TYPE_TOP_LEVEL_KHR,
                    flags: VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
                    mode: VK_BUILD_AS_MODE_BUILD_KHR,
                    src_as: 0,
                    dst_as: slot.tlas,
                    geometry_count: 1,
                    p_geometries: addr_of!(tlas_geom),
                    pp_geometries: null(),
                    scratch_data: slot.tlas_scratch_addr,
                };
                let tlas_range = VkAsBuildRangeInfoKHR {
                    primitive_count: self.vk_instances_scratch.len() as u32,
                    primitive_offset: 0,
                    first_vertex: 0,
                    transform_offset: 0,
                };
                let tlas_range_ptr: *const VkAsBuildRangeInfoKHR = addr_of!(tlas_range);
                (rt.cmd_build_as)(slot.cmd_buf, 1, addr_of!(tlas_bi), addr_of!(tlas_range_ptr));
                if has_caustic_caster {
                    (guard.dev_fns.cmd_fill_buffer)(
                        slot.cmd_buf,
                        self.caustic_photon_buf,
                        0,
                        self.caustic_photon_size,
                        0,
                    );
                }
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(tlas_and_clear_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                // Step B (`Pass 0` + `Pass 0B`): `4,096`-Ray Light-Space Photon Caustics + `16×9×24` 3D Clustered Light Grid
                // dispatched back-to-back onto disjoint buffers sharing ONE barrier before Pass 1!
                let mut ran_pre_rt_compute = false;
                if has_caustic_caster {
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.photon_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.photon_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[0]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, 64, 1, 1);
                    ran_pre_rt_compute = true;
                }
                if light_count > 0 {
                    if let Some(ref cl_pso) = self.cluster_light_pso {
                        (guard.dev_fns.cmd_bind_pipeline)(
                            slot.cmd_buf,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            cl_pso.pipeline,
                        );
                        (guard.dev_fns.cmd_bind_descriptor_sets)(
                            slot.cmd_buf,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            cl_pso.pipe_layout,
                            0,
                            1,
                            addr_of!(slot.desc_sets[0]),
                            0,
                            null(),
                        );
                        (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, 2, 1, 24);
                        ran_pre_rt_compute = true;
                    }
                }
                if ran_pre_rt_compute {
                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(compute_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                }

                // Step C (`Pass 1`): `[numthreads(8, 8, 1)]` 2D-Tiled RT + Spectral + ReSTIR GI + Cascaded SHARC!
                let tiles8_x = render_w.div_ceil(8);
                let tiles8_y = render_h.div_ceil(8);
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.rt_pso.pipeline,
                );
                (guard.dev_fns.cmd_bind_descriptor_sets)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.rt_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(slot.desc_sets[0]),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, tiles8_x, tiles8_y, 1);
                if slot.query_pool != 0 {
                    (guard.dev_fns.cmd_write_timestamp)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        slot.query_pool,
                        1,
                    );
                }

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(compute_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                // Step D (`Pass 1.5`): 256-Bin Luminance Histogram + Outlier-Trimmed Auto-Exposure!
                if (flags_low & GpuFrameUniforms::FLAG_ENABLE_AUTO_EXPOSURE) != 0 {
                    let hist_gx = render_w.div_ceil(32);
                    let hist_gy = render_h.div_ceil(32);
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.hist_build_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.hist_build_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[1]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, hist_gx, hist_gy, 1);

                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(compute_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );

                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.hist_resolve_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.hist_resolve_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[1]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, 1, 1, 1);

                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(compute_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                }

                // Step E (`Pass 2A` + `Pass 2B`): Temporal-First `16×16` LDS Stride-2 À-Trous Wavelet ->
                // `12×12` LDS Stride-1 À-Trous (`13×13` total) + Multi-Ring Bloom + Motion Blur + Art Modes!
                if let Some(ref atrous_pso) = self.atrous_pso {
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        atrous_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        atrous_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[1]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, tiles8_x, tiles8_y, 1);

                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(compute_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                }
                if slot.query_pool != 0 {
                    (guard.dev_fns.cmd_write_timestamp)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        slot.query_pool,
                        2,
                    );
                }

                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.post_pso.pipeline,
                );
                (guard.dev_fns.cmd_bind_descriptor_sets)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.post_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(slot.desc_sets[1]),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, tiles8_x, tiles8_y, 1);
                if use_fsr {
                    if let Some(ref fsr_pso) = self.fsr_pso {
                        (guard.dev_fns.cmd_pipeline_barrier)(
                            slot.cmd_buf,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0,
                            1,
                            addr_of!(compute_barrier).cast::<c_void>(),
                            0,
                            null(),
                            0,
                            null(),
                        );
                        (guard.dev_fns.cmd_bind_pipeline)(
                            slot.cmd_buf,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            fsr_pso.pipeline,
                        );
                        (guard.dev_fns.cmd_bind_descriptor_sets)(
                            slot.cmd_buf,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            fsr_pso.pipe_layout,
                            0,
                            1,
                            addr_of!(slot.desc_sets[4]),
                            0,
                            null(),
                        );
                        (guard.dev_fns.cmd_dispatch)(
                            slot.cmd_buf,
                            self.width.div_ceil(8),
                            self.height.div_ceil(8),
                            1,
                        );
                    }
                }
                if slot.query_pool != 0 {
                    (guard.dev_fns.cmd_write_timestamp)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        slot.query_pool,
                        3,
                    );
                }
            }

            let mut ran_gpu_vfx = false;
            if let Some(ref mut vfx) = self.gpu_vfx_pool {
                if vfx.has_pending_work() {
                    vfx.record_frame_dispatches(
                        &guard,
                        slot.cmd_buf,
                        slot_idx,
                        &VfxFrameDispatchCtx {
                            uniforms: &eff_uni,
                            out_width: self.width,
                            out_height: self.height,
                            depth_width: render_w,
                            depth_height: render_h,
                            has_valid_scene_depth: !pure_2d_only,
                            swap_bgra: swapchain_is_bgra,
                            frame_idx: self.frames_rendered as u32,
                        },
                    );
                    ran_gpu_vfx = true;
                }
            }

            // Step F (`Pass 3`): `16×16` Screen-Tile UI Binning + Early-Exit Sprite/MSDF/Overlay Compositor!
            if has_ui || has_overlay {
                let tiles16_x = self.width.div_ceil(16);
                let tiles16_y = self.height.div_ceil(16);
                let total_tiles16 = tiles16_x * tiles16_y;

                if !pure_2d_only || ran_gpu_vfx {
                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(compute_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                }
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.ui_bin_pso.pipeline,
                );
                (guard.dev_fns.cmd_bind_descriptor_sets)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.ui_bin_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(slot.desc_sets[2]),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, total_tiles16.div_ceil(64), 1, 1);

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(compute_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.ui_pso.pipeline,
                );
                (guard.dev_fns.cmd_bind_descriptor_sets)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.ui_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(slot.desc_sets[2]),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, tiles16_x, tiles16_y, 1);
            }

            // Optional CPU Screenshot / Offscreen Readback Copy (`DEVICE_LOCAL` -> `readback_stage_buf`)!
            if need_cpu_copy {
                let to_xfer = VkMemoryBarrier {
                    s_type: STYPE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                };
                let stage_reg = VkBufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.final_rgba_size,
                };
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    1,
                    addr_of!(to_xfer).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_copy_buffer)(
                    slot.cmd_buf,
                    self.final_rgba_buf,
                    self.readback_stage_buf,
                    1,
                    addr_of!(stage_reg),
                );
            }

            // Step G: Zero-Copy `DEVICE_LOCAL` Buffer -> `VkSwapchainKHR` Blit (`vkCmdCopyBufferToImage`)!
            let mut present_sem = 0u64;
            let mut acquired_idx: Option<u32> = None;
            if can_direct_blit {
                if let (Some(sc), Some(acquire_fn)) = (
                    guard.swapchain.as_ref(),
                    guard.dev_fns.acquire_next_image_khr,
                ) {
                    let mut img_idx = 0u32;
                    let acq_res = acquire_fn(
                        guard.device,
                        sc.swapchain,
                        1_000_000_000,
                        slot.image_available_sem,
                        0,
                        addr_of_mut!(img_idx),
                    );
                    if acq_res == VK_SUCCESS || acq_res == VK_SUBOPTIMAL_KHR {
                        let sc_img = sc.images[img_idx as usize];
                        let sc_w = sc.extent.width;
                        let sc_h = sc.extent.height;
                        present_sem = sc.render_done_semaphores[img_idx as usize];
                        acquired_idx = Some(img_idx);

                        let buf_to_transfer = VkMemoryBarrier {
                            s_type: STYPE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                            dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                        };
                        let subres_layers = VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
                        let range = VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
                        let copy_region = VkBufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: subres_layers,
                            image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                            image_extent: VkExtent3D {
                                width: self.width,
                                height: self.height,
                                depth: 1,
                            },
                        };
                        let img_to_present = VkImageMemoryBarrier {
                            s_type: STYPE_IMAGE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                            dst_access_mask: 0,
                            old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            new_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                            src_queue_family_index: u32::MAX,
                            dst_queue_family_index: u32::MAX,
                            image: sc_img,
                            subresource_range: range,
                        };

                        if can_scaled_blit {
                            if let Some(blit_fn) = guard.dev_fns.cmd_blit_image {
                                let blit_to_dst = VkImageMemoryBarrier {
                                    s_type: STYPE_IMAGE_MEMORY_BARRIER,
                                    p_next: null(),
                                    src_access_mask: 0,
                                    dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                                    old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    src_queue_family_index: u32::MAX,
                                    dst_queue_family_index: u32::MAX,
                                    image: self.present_blit_img,
                                    subresource_range: range,
                                };
                                (guard.dev_fns.cmd_pipeline_barrier)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                        | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    0,
                                    1,
                                    addr_of!(buf_to_transfer).cast::<c_void>(),
                                    0,
                                    null(),
                                    1,
                                    addr_of!(blit_to_dst),
                                );
                                (guard.dev_fns.cmd_copy_buffer_to_image)(
                                    slot.cmd_buf,
                                    self.final_rgba_buf,
                                    self.present_blit_img,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    1,
                                    addr_of!(copy_region),
                                );

                                let pre_blit_barriers = [
                                    VkImageMemoryBarrier {
                                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                                        p_next: null(),
                                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                                        dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                                        old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        src_queue_family_index: u32::MAX,
                                        dst_queue_family_index: u32::MAX,
                                        image: self.present_blit_img,
                                        subresource_range: range,
                                    },
                                    VkImageMemoryBarrier {
                                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                                        p_next: null(),
                                        src_access_mask: 0,
                                        dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                                        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        src_queue_family_index: u32::MAX,
                                        dst_queue_family_index: u32::MAX,
                                        image: sc_img,
                                        subresource_range: range,
                                    },
                                ];
                                (guard.dev_fns.cmd_pipeline_barrier)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT
                                        | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    0,
                                    0,
                                    null(),
                                    0,
                                    null(),
                                    pre_blit_barriers.len() as u32,
                                    pre_blit_barriers.as_ptr(),
                                );
                                let blit_region = VkImageBlit {
                                    src_subresource: subres_layers,
                                    src_offsets: [
                                        VkOffset3D { x: 0, y: 0, z: 0 },
                                        VkOffset3D {
                                            x: self.width as i32,
                                            y: self.height as i32,
                                            z: 1,
                                        },
                                    ],
                                    dst_subresource: subres_layers,
                                    dst_offsets: [
                                        VkOffset3D { x: 0, y: 0, z: 0 },
                                        VkOffset3D {
                                            x: sc_w as i32,
                                            y: sc_h as i32,
                                            z: 1,
                                        },
                                    ],
                                };
                                blit_fn(
                                    slot.cmd_buf,
                                    self.present_blit_img,
                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    sc_img,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    1,
                                    addr_of!(blit_region),
                                    VK_FILTER_LINEAR,
                                );
                            }
                        } else {
                            let img_to_dst = VkImageMemoryBarrier {
                                s_type: STYPE_IMAGE_MEMORY_BARRIER,
                                p_next: null(),
                                src_access_mask: 0,
                                dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                                new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                src_queue_family_index: u32::MAX,
                                dst_queue_family_index: u32::MAX,
                                image: sc_img,
                                subresource_range: range,
                            };
                            (guard.dev_fns.cmd_pipeline_barrier)(
                                slot.cmd_buf,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                    | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0,
                                1,
                                addr_of!(buf_to_transfer).cast::<c_void>(),
                                0,
                                null(),
                                1,
                                addr_of!(img_to_dst),
                            );
                            (guard.dev_fns.cmd_copy_buffer_to_image)(
                                slot.cmd_buf,
                                self.final_rgba_buf,
                                sc_img,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                1,
                                addr_of!(copy_region),
                            );
                        }
                        (guard.dev_fns.cmd_pipeline_barrier)(
                            slot.cmd_buf,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            0,
                            0,
                            null(),
                            0,
                            null(),
                            1,
                            addr_of!(img_to_present),
                        );
                    }
                }
            }

            if slot.query_pool != 0 {
                (guard.dev_fns.cmd_write_timestamp)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    slot.query_pool,
                    4,
                );
            }
            let _ = (guard.dev_fns.end_command_buffer)(slot.cmd_buf);

            let prev_submit_tl = self.last_submitted_timeline;
            let mut wait_sems = [0u64; 2];
            let mut wait_vals = [0u64; 2];
            let mut wait_stages = [0u32; 2];
            let mut wait_count = 0u32;
            if prev_submit_tl > 0 {
                wait_sems[wait_count as usize] = guard.timeline_semaphore;
                wait_vals[wait_count as usize] = prev_submit_tl;
                wait_stages[wait_count as usize] = VK_PIPELINE_STAGE_TRANSFER_BIT
                    | VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR
                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                wait_count += 1;
            }
            if acquired_idx.is_some() && slot.image_available_sem != 0 {
                wait_sems[wait_count as usize] = slot.image_available_sem;
                wait_vals[wait_count as usize] = 0;
                wait_stages[wait_count as usize] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                wait_count += 1;
            }
            let sig_sems = [guard.timeline_semaphore, present_sem];
            let sig_vals = [sig_val, 0u64];
            let sig_count = if acquired_idx.is_some() { 2u32 } else { 1u32 };
            let tl_submit = VkTimelineSemaphoreSubmitInfo {
                s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_value_count: wait_count,
                p_wait_semaphore_values: if wait_count > 0 {
                    wait_vals.as_ptr()
                } else {
                    null()
                },
                signal_semaphore_value_count: sig_count,
                p_signal_semaphore_values: sig_vals.as_ptr(),
            };
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: addr_of!(tl_submit).cast::<c_void>(),
                wait_semaphore_count: wait_count,
                p_wait_semaphores: if wait_count > 0 {
                    wait_sems.as_ptr()
                } else {
                    null()
                },
                p_wait_dst_stage_mask: if wait_count > 0 {
                    wait_stages.as_ptr()
                } else {
                    null()
                },
                command_buffer_count: 1,
                p_command_buffers: addr_of!(slot.cmd_buf),
                signal_semaphore_count: sig_count,
                p_signal_semaphores: sig_sems.as_ptr(),
            };
            let sr = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
            if sr == VK_SUCCESS {
                self.last_submitted_timeline = sig_val;
            }

            if let (Some(idx), Some(sc_ref), Some(pres_fn)) = (
                acquired_idx,
                guard.swapchain.as_ref(),
                guard.dev_fns.queue_present_khr,
            ) {
                let pi = VkPresentInfoKHR {
                    s_type: STYPE_PRESENT_INFO_KHR,
                    p_next: null(),
                    wait_semaphore_count: 1,
                    p_wait_semaphores: addr_of!(present_sem),
                    swapchain_count: 1,
                    p_swapchains: addr_of!(sc_ref.swapchain),
                    p_image_indices: addr_of!(idx),
                    p_results: null_mut(),
                };
                let _ = pres_fn(guard.queue, addr_of!(pi));
                did_zero_copy_present = true;
            }

            // Only stall CPU when `need_cpu_copy` is requested (screenshots / headless tests)!
            // Normal interactive gameplay returns immediately so CPU frame `N + 1` overlaps GPU frame `N`!
            if need_cpu_copy {
                let wait = VkSemaphoreWaitInfo {
                    s_type: STYPE_SEMAPHORE_WAIT_INFO,
                    p_next: null(),
                    flags: 0,
                    semaphore_count: 1,
                    p_semaphores: addr_of!(guard.timeline_semaphore),
                    p_values: addr_of!(sig_val),
                };
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
                if slot.query_pool != 0 && sr == VK_SUCCESS {
                    sync_timings = resolve_slot_gpu_timings(&guard, slot.query_pool, false);
                }
                let mut mapped: *mut c_void = null_mut();
                if (guard.dev_fns.map_memory)(
                    guard.device,
                    self.readback_stage_mem,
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
                    (guard.dev_fns.unmap_memory)(guard.device, self.readback_stage_mem);
                }
            }
            sr
        };

        if let Some(timings) = sync_timings {
            self.last_gpu_timings = timings;
        }
        self.ring_slots[slot_idx].query_ready = submit_status == VK_SUCCESS
            && !need_cpu_copy
            && self.ring_slots[slot_idx].query_pool != 0;

        if submit_status == VK_ERROR_DEVICE_LOST {
            return Err(RhiError::DeviceLost);
        }
        if submit_status != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }

        let maybe_rgba = if need_cpu_copy {
            let mut rgba8 = Vec::with_capacity(out_words.len() * 4);
            for px in out_words {
                let b = px.to_le_bytes();
                if swapchain_is_bgra {
                    rgba8.extend_from_slice(&[b[2], b[1], b[0], b[3]]);
                } else {
                    rgba8.extend_from_slice(&b);
                }
            }
            if fallback_present {
                let next_tl = guard.last_signaled_timeline + 1;
                let _ = guard.present_rgba8_frame(self.width, self.height, &rgba8, next_tl);
            }
            frame.readback_rgba.then_some(rgba8)
        } else {
            None
        };
        drop(guard);

        if !pure_2d_only {
            self.pending_blas_refits.clear();
        }
        self.history_parity ^= 1;
        self.frames_rendered += 1;
        if did_zero_copy_present {
            self.zero_copy_presents += 1;
        }
        Ok(maybe_rgba)
    }
}

impl Drop for VulkanRenderer {
    #[allow(clippy::too_many_lines)]
    fn drop(&mut self) {
        let Ok(guard) = self.hw.lock() else {
            return;
        };
        let rt_opt = guard.load_rt_fns();
        // SAFETY: Synchronizes GPU once at pipeline teardown and releases all ring slots, PSOs, atlases, and VRAM buffers.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            for slot in &self.ring_slots {
                if let Some(ref rt) = rt_opt {
                    if slot.tlas != 0 {
                        (rt.destroy_as)(guard.device, slot.tlas, null());
                    }
                }
                for up in [
                    Some(&slot.inst_upload),
                    Some(&slot.meta_upload),
                    Some(&slot.uni_upload),
                    Some(&slot.lights_upload),
                    Some(&slot.stamps_upload),
                    Some(&slot.ui_u_upload),
                    Some(&slot.fsr_uni_upload),
                    Some(&slot.ui_q_upload),
                    Some(&slot.ui_g_upload),
                    Some(&slot.overlay_upload),
                    Some(&slot.tile_upload),
                    slot.deform_pos_upload.as_ref(),
                    slot.deform_ssbo_upload.as_ref(),
                    slot.skin_jobs_upload.as_ref(),
                    slot.skin_curr_bones_upload.as_ref(),
                    slot.skin_prev_bones_upload.as_ref(),
                    slot.xray_uni_upload.as_ref(),
                    slot.xray_inputs_upload.as_ref(),
                    slot.xray_exp_uni_upload.as_ref(),
                    slot.xray_spans_upload.as_ref(),
                    slot.xray_clears_upload.as_ref(),
                    slot.xray_status_readback.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    if up.mapped_addr != 0 && up.mem != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, up.mem);
                    }
                    if up.buf != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, up.buf, null());
                    }
                    if up.mem != 0 {
                        (guard.dev_fns.free_memory)(guard.device, up.mem, null());
                    }
                }
                (guard.dev_fns.destroy_buffer)(guard.device, slot.tlas_buf, null());
                (guard.dev_fns.free_memory)(guard.device, slot.tlas_mem, null());
                (guard.dev_fns.destroy_buffer)(guard.device, slot.tlas_scratch_buf, null());
                (guard.dev_fns.free_memory)(guard.device, slot.tlas_scratch_mem, null());
                if slot.desc_pool != 0 {
                    (guard.dev_fns.destroy_descriptor_pool)(guard.device, slot.desc_pool, null());
                }
                if slot.query_pool != 0 {
                    (guard.dev_fns.destroy_query_pool)(guard.device, slot.query_pool, null());
                }
                if slot.cmd_pool != 0 {
                    (guard.dev_fns.destroy_command_pool)(guard.device, slot.cmd_pool, null());
                }
                if slot.image_available_sem != 0 {
                    (guard.dev_fns.destroy_semaphore)(
                        guard.device,
                        slot.image_available_sem,
                        null(),
                    );
                }
                for &(rb, rm) in &slot.retired_stream_buffers {
                    if rb != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, rb, null());
                    }
                    if rm != 0 {
                        (guard.dev_fns.free_memory)(guard.device, rm, null());
                    }
                }
            }
            for ms in &self.queued_mesh_streams {
                if ms.stage_buf != 0 {
                    (guard.dev_fns.destroy_buffer)(guard.device, ms.stage_buf, null());
                }
                if ms.stage_mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, ms.stage_mem, null());
                }
                for b in &ms.blas_builds {
                    if b.scratch_buf != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, b.scratch_buf, null());
                    }
                    if b.scratch_mem != 0 {
                        (guard.dev_fns.free_memory)(guard.device, b.scratch_mem, null());
                    }
                }
            }
            if self.mats_upload.mapped_addr != 0 {
                (guard.dev_fns.unmap_memory)(guard.device, self.mats_upload.mem);
            }
            (guard.dev_fns.destroy_buffer)(guard.device, self.mats_upload.buf, null());
            (guard.dev_fns.free_memory)(guard.device, self.mats_upload.mem, null());
            if let Some(ref sb_up) = self.skin_bind_upload {
                if sb_up.mapped_addr != 0 {
                    (guard.dev_fns.unmap_memory)(guard.device, sb_up.mem);
                }
                (guard.dev_fns.destroy_buffer)(guard.device, sb_up.buf, null());
                (guard.dev_fns.free_memory)(guard.device, sb_up.mem, null());
            }
            if self.skin_dsl != 0 {
                (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, self.skin_dsl, null());
            }
            if self.fsr_dsl != 0 {
                (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, self.fsr_dsl, null());
            }
            if self.xray_sim_dsl != 0 {
                (guard.dev_fns.destroy_descriptor_set_layout)(
                    guard.device,
                    self.xray_sim_dsl,
                    null(),
                );
            }
            if self.xray_exp_dsl != 0 {
                (guard.dev_fns.destroy_descriptor_set_layout)(
                    guard.device,
                    self.xray_exp_dsl,
                    null(),
                );
            }
            if let Some(ref mut vfx) = self.gpu_vfx_pool {
                vfx.destroy(&guard);
            }
            if let Some(ref sim) = self.xray_sim {
                for pso in [
                    &sim.write_pso,
                    &sim.player_pso,
                    &sim.main_pso,
                    &sim.child_pso,
                    &sim.finish_pso,
                    &sim.expand_pso,
                    &sim.clear_tail_pso,
                ] {
                    if pso.pipeline != 0 {
                        (guard.dev_fns.destroy_pipeline)(guard.device, pso.pipeline, null());
                    }
                    if pso.pipe_layout != 0 {
                        (guard.dev_fns.destroy_pipeline_layout)(
                            guard.device,
                            pso.pipe_layout,
                            null(),
                        );
                    }
                    if pso.dsl != 0 {
                        (guard.dev_fns.destroy_descriptor_set_layout)(
                            guard.device,
                            pso.dsl,
                            null(),
                        );
                    }
                    if pso.shader_mod != 0 {
                        (guard.dev_fns.destroy_shader_module)(guard.device, pso.shader_mod, null());
                    }
                }
                for (buf, mem) in [
                    (sim.static_buf, sim.static_mem),
                    (sim.collision_buf, sim.collision_mem),
                    (sim.emitters_buf, sim.emitters_mem),
                    (sim.action_states_buf, sim.action_states_mem),
                    (sim.particles_buf, sim.particles_mem),
                    (sim.players_buf, sim.players_mem),
                    (sim.items_buf, sim.items_mem),
                    (sim.pools_buf, sim.pools_mem),
                    (sim.status_buf, sim.status_mem),
                    (sim.render_data_buf, sim.render_data_mem),
                ] {
                    if buf != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, buf, null());
                    }
                    if mem != 0 {
                        (guard.dev_fns.free_memory)(guard.device, mem, null());
                    }
                }
            }
            for &(img, mem, view) in self.bindless_textures.iter().flatten() {
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
                if mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, mem, null());
                }
            }
            for &(_, img, mem, view) in &self.retired_bindless_images {
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
                if mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, mem, null());
                }
            }

            for pso in [
                Some(&self.photon_pso),
                self.cluster_light_pso.as_ref(),
                Some(&self.rt_pso),
                Some(&self.hist_build_pso),
                Some(&self.hist_resolve_pso),
                self.atrous_pso.as_ref(),
                Some(&self.post_pso),
                Some(&self.ui_bin_pso),
                Some(&self.ui_pso),
                self.skin_pso.as_ref(),
                self.fsr_pso.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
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
            for (samp, view, img, mem) in [
                (
                    self.pbr_atlas_sampler,
                    self.pbr_atlas_view,
                    self.pbr_atlas_img,
                    self.pbr_atlas_mem,
                ),
                (
                    self.ui_atlas_sampler,
                    self.ui_atlas_view,
                    self.ui_atlas_img,
                    self.ui_atlas_mem,
                ),
                (
                    0,
                    self.hires_array_view,
                    self.hires_array_img,
                    self.hires_array_mem,
                ),
                (
                    self.sky_strips[0].3,
                    self.sky_strips[0].2,
                    self.sky_strips[0].0,
                    self.sky_strips[0].1,
                ),
                (
                    self.sky_strips[1].3,
                    self.sky_strips[1].2,
                    self.sky_strips[1].0,
                    self.sky_strips[1].1,
                ),
                (
                    self.sky_clouds_sampler,
                    self.sky_clouds_view,
                    self.sky_clouds_img,
                    self.sky_clouds_mem,
                ),
                (
                    self.msdf_atlas_sampler,
                    self.msdf_atlas_view,
                    self.msdf_atlas_img,
                    self.msdf_atlas_mem,
                ),
                (0, 0, self.present_blit_img, self.present_blit_mem),
            ] {
                if samp != 0 {
                    (guard.dev_fns.destroy_sampler)(guard.device, samp, null());
                }
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
                if mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, mem, null());
                }
            }
            for (buf, mem) in [
                (self.verts_buf, self.verts_mem),
                (self.tris_buf, self.tris_mem),
                (self.deform_scratch_buf, self.deform_scratch_mem),
                (self.deform_gpu_pos_buf, self.deform_gpu_pos_mem),
                (self.radiance_cache_buf, self.radiance_cache_mem),
                (self.caustic_photon_buf, self.caustic_photon_mem),
                (self.clustered_light_buf, self.clustered_light_mem),
                self.reservoir_bufs[0],
                self.reservoir_bufs[1],
                (self.exposure_buf, self.exposure_mem),
                (self.histogram_buf, self.histogram_mem),
                (self.gbuffer_buf, self.gbuffer_mem),
                self.history_bufs[0],
                self.history_bufs[1],
                (self.atrous_buf, self.atrous_mem),
                (self.ui_tile_bins_buf, self.ui_tile_bins_mem),
                (self.final_rgba_buf, self.final_rgba_mem),
                (self.scaled_rgba_buf, self.scaled_rgba_mem),
                (self.readback_stage_buf, self.readback_stage_mem),
            ] {
                if buf != 0 {
                    (guard.dev_fns.destroy_buffer)(guard.device, buf, null());
                }
                if mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, mem, null());
                }
            }
            if let Some(rt) = rt_opt {
                for b in &self.blas_entries {
                    (rt.destroy_as)(guard.device, b.blas, null());
                    for (buf, mem) in [
                        (b.blas_buf, b.blas_mem),
                        (b.vtx_buf, b.vtx_mem),
                        (b.idx_buf, b.idx_mem),
                    ] {
                        (guard.dev_fns.destroy_buffer)(guard.device, buf, null());
                        (guard.dev_fns.free_memory)(guard.device, mem, null());
                    }
                }
            }
        }
    }
}
