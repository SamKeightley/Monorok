//! Vulkan 1.3 Hardware `Modern`-Tier GPU Compute `Visibility64` + Reverse-Z `Hi-Z` + Clustered
//! Cook-Torrance GGX PBR + Tiled UI/Sprite/MSDF + Zero-Copy `VkSwapchainKHR` Pipeline
//! (`VulkanModernRasterPipeline`, `SPEC.md REN-001, REN-005, REN-M01..M05`).
//!
//! Requires **zero** ray-tracing extensions (`VK_KHR_acceleration_structure` / `VK_KHR_ray_query`
//! free), providing full GPU-accelerated `DEVICE_LOCAL` rendering on non-RT Vulkan 1.3 GPUs and
//! explicit `Modern` tier configurations.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{
    GpuBindSkinVertex, GpuDecalCmd, GpuFogVolume, GpuFrameTimings, GpuFrameUniforms, GpuMaterial,
    GpuPhysicsSurfaceStamp, GpuPunctualLight, GpuVfxEmitterCmd, RhiError,
};

use crate::vk_common::{
    compile_cached_pso, update_mipmapped_rgba8_atlas_tile, upload_mipmapped_rgba8_sampled_atlas,
    upload_rgba8_sampled_atlas, upload_sparse_tiled_rgba8_atlas, CachedComputePso,
};
use crate::vk_gpu_vfx::{VfxFrameDispatchCtx, VfxPipelineAttachments, VulkanGpuVfxPool};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPool, VkCommandPoolCreateInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkDeviceMemory, VkExtent3D, VkImage, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkImageView, VkMemoryBarrier, VkPresentInfoKHR, VkQueryPool,
    VkQueryPoolCreateInfo, VkSampler, VkSemaphore, VkSemaphoreCreateInfo, VkSemaphoreWaitInfo,
    VkSubmitInfo, VkTimelineSemaphoreSubmitInfo, VkWriteDescriptorSet, VulkanHardwareRuntime,
    STYPE_COMMAND_BUFFER_ALLOCATE_INFO, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_COMMAND_POOL_CREATE_INFO, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    STYPE_IMAGE_MEMORY_BARRIER, STYPE_MEMORY_BARRIER, STYPE_PRESENT_INFO_KHR,
    STYPE_QUERY_POOL_CREATE_INFO, STYPE_SEMAPHORE_CREATE_INFO, STYPE_SEMAPHORE_WAIT_INFO,
    STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, STYPE_WRITE_DESCRIPTOR_SET,
    VK_ACCESS_INDIRECT_COMMAND_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_ERROR_DEVICE_LOST,
    VK_ERROR_OUT_OF_DATE_KHR, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUERY_TYPE_TIMESTAMP, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_SUCCESS,
};
use crate::vk_renderer::{
    resolve_slot_gpu_timings, RendererFrameDesc, FRAMES_IN_FLIGHT, PASS_TIMESTAMP_COUNT,
};
use crate::vk_rt::{
    inverse_transpose_3x3_rows, VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
};
use crate::vk_vsm_decal_fog_bcn::VulkanModernDecalFogVsm;
use crate::GpuRtMeshAsset;

/// Creation parameters for [`VulkanModernRasterPipeline`].
#[derive(Clone, Copy, Debug)]
pub struct ModernRasterInitDesc<'a> {
    pub clear_spirv: &'a [u8],
    pub clear_entry: &'a str,
    pub depth_spirv: &'a [u8],
    pub depth_entry: &'a str,
    pub vis64_spirv: &'a [u8],
    pub vis64_entry: &'a str,
    pub hiz_spirv: &'a [u8],
    pub hiz_entry: &'a str,
    pub shade_spirv: &'a [u8],
    pub shade_entry: &'a str,
    pub ui_bin_spirv: &'a [u8],
    pub ui_bin_entry: &'a str,
    pub ui_spirv: &'a [u8],
    pub ui_entry: &'a str,
    pub width: u32,
    pub height: u32,
    pub meshes: &'a [GpuRtMeshAsset],
    pub deformable_flags: &'a [bool],
    pub materials: &'a [GpuMaterial],
    pub pbr_atlas_w: u32,
    pub pbr_atlas_h: u32,
    pub pbr_atlas_tile_px: u32,
    pub pbr_atlas_rgba8: &'a [u8],
    pub msdf_atlas_w: u32,
    pub msdf_atlas_h: u32,
    pub msdf_atlas_rgba8: &'a [u8],
}

/// Pure Vulkan 1.3 GPU Compute `Visibility64` + Reverse-Z `Hi-Z` + Clustered GGX PBR + Tiled UI
/// rasterizer pipeline for GPUs without hardware ray tracing (`REN-M01`..`REN-M05`).
pub struct VulkanModernRasterPipeline {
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
    total_packed_verts: u32,
    total_packed_indices: u32,
    total_packed_meshlets: u32,
    mesh_slices: Vec<ModernMeshSlice>,
    pending_deform_updates: Vec<(u32, Vec<u8>)>,
    queued_mesh_streams: Vec<QueuedModernMeshStream>,
    queued_tile_updates: Vec<QueuedTileUpdate>,
    queued_ui_tile_updates: Vec<QueuedTileUpdate>,
    meshlet_jobs_scratch: Vec<[u32; 2]>,
    gpu_instances_scratch: Vec<GpuModernInstance>,
    last_instance_custom_ids: Vec<u32>,
    verts_buf: VkBuffer,
    verts_mem: VkDeviceMemory,
    verts_size: u64,
    indices_buf: VkBuffer,
    indices_mem: VkDeviceMemory,
    indices_size: u64,
    meshlets_buf: VkBuffer,
    meshlets_mem: VkDeviceMemory,
    meshlets_size: u64,
    mats_size: u64,
    cached_materials: Vec<GpuMaterial>,
    materials_generation: u64,
    depth_buf: VkBuffer,
    depth_mem: VkDeviceMemory,
    depth_size: u64,
    vis64_buf: VkBuffer,
    vis64_mem: VkDeviceMemory,
    vis64_size: u64,
    hiz_buf: VkBuffer,
    hiz_mem: VkDeviceMemory,
    hiz_size: u64,
    proj_tris_buf: VkBuffer,
    proj_tris_mem: VkDeviceMemory,
    proj_tris_size: u64,
    modern_tile_bins_buf: VkBuffer,
    modern_tile_bins_mem: VkDeviceMemory,
    modern_tile_bins_size: u64,
    indirect_buf: VkBuffer,
    indirect_mem: VkDeviceMemory,
    indirect_size: u64,
    ui_bins_buf: VkBuffer,
    ui_bins_mem: VkDeviceMemory,
    ui_bins_size: u64,
    final_rgba_buf: VkBuffer,
    final_rgba_mem: VkDeviceMemory,
    final_rgba_size: u64,
    scaled_rgba_buf: VkBuffer,
    scaled_rgba_mem: VkDeviceMemory,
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
    clear_pso: CachedComputePso,
    depth_pso: CachedComputePso,
    vis64_pso: CachedComputePso,
    hiz_pso: CachedComputePso,
    shade_pso: CachedComputePso,
    ui_bin_pso: CachedComputePso,
    ui_pso: CachedComputePso,
    two_phase_psos: Option<[CachedComputePso; 5]>,
    skin_pso: Option<CachedComputePso>,
    gpu_vfx_pool: Option<VulkanGpuVfxPool>,
    decal_fog_vsm: Option<VulkanModernDecalFogVsm>,
    fsr_dsl: VkDescriptorSetLayout,
    fsr_pso: Option<CachedComputePso>,
    render_scale: f32,
    prev_applied_scale: f32,
    fsr_sharpness: f32,
    skin_bind_upload: PersistentUploadBuf,
    skin_bind_cursor: u32,
    mesh_skin_ranges: std::collections::BTreeMap<usize, (u32, u32)>,
    queued_skin_jobs: Vec<(usize, Vec<[[f32; 4]; 4]>)>,
    skin_jobs_scratch: Vec<GpuModernSkinBatchJob>,
    skin_bones_scratch: Vec<[[f32; 4]; 4]>,
    gpu_skin_dispatches_executed: u64,
    indirect_dispatches_executed: u64,
    prev_cam_eye_fov: [f32; 4],
    prev_cam_fwd_aspect: [f32; 4],
    prev_cam_right_pad: [f32; 4],
    prev_cam_up_pad: [f32; 4],
    prev_hiz_ready: bool,
    ring_slots: Vec<ModernRingSlot>,
    frames_rendered: u64,
    mesh_streams_executed: u64,
    resizes_executed: u64,
    last_submitted_timeline: u64,
    timeline_seq: u64,
    last_gpu_timings: GpuFrameTimings,
}

impl std::fmt::Debug for VulkanModernRasterPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanModernRasterPipeline")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("frames_rendered", &self.frames_rendered)
            .finish_non_exhaustive()
    }
}

const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
const VK_SUBOPTIMAL_KHR: i32 = 1_000_001_003;

const MAX_MODERN_INSTANCES: usize = 8_192;
const MAX_MODERN_MESHLET_JOBS: usize = 65_535;
const MODERN_INDIRECT_QUEUE_WORDS: u64 = 16 + 2 * 65_536;
const MAX_MODERN_PROJ_TRIS: u64 = 262_144;
const MAX_MODERN_LIGHTS: usize = 256;
const MAX_MODERN_STAMPS: usize = 64;
const MAX_MODERN_UI_QUADS: usize = 4_096;
const MAX_MODERN_UI_GLYPHS: usize = 16_384;
const MAX_MODERN_OVERLAY_BYTES: usize = 32 + 1_920 * 1_080 * 4;
const MODERN_MAX_TILE_TRIS: u64 = 512;
const MODERN_MAX_OVERFLOW_TRIS: u64 = 16_384;
const GPU_PROJECTED_TRI_BYTES: u64 = 80;
const MODERN_MESHLET_MAX_TRIS: usize = 64;

fn modern_tile_bins_byte_size(width: u32, height: u32) -> u64 {
    let num_tiles = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    ((num_tiles + 16) + num_tiles * MODERN_MAX_TILE_TRIS + MODERN_MAX_OVERFLOW_TRIS) * 4
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ModernGpuUniforms {
    frame: GpuFrameUniforms,
    prev_cam_eye_fov: [f32; 4],
    prev_cam_fwd_aspect: [f32; 4],
    prev_cam_right_pad: [f32; 4],
    prev_cam_up_pad: [f32; 4],
    modern_counts: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuModernSkinBatchJob {
    first_bind_vert: u32,
    vertex_count: u32,
    first_bone: u32,
    bone_count: u32,
    first_packed_vert: u32,
    first_deform_vert: u32,
    job_count: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<GpuModernSkinBatchJob>() == 32);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuModernVertex {
    position: [f32; 3],
    u: f32,
    normal: [f32; 3],
    v: f32,
}
const _: () = assert!(size_of::<GpuModernVertex>() == 32);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuModernMeshlet {
    bound_sphere: [f32; 4],
    first_index: u32,
    tri_count: u32,
    is_deformable: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<GpuModernMeshlet>() == 32);

fn build_meshlets_into(
    positions: &[[f32; 3]],
    indices: &[u32],
    first_vertex: u32,
    is_deformable: bool,
    out_indices: &mut Vec<u32>,
    out_meshlets: &mut Vec<GpuModernMeshlet>,
) -> (u32, u32) {
    let first_meshlet = out_meshlets.len() as u32;
    let total_tris = indices.len() / 3;
    if total_tris == 0 || positions.is_empty() {
        return (first_meshlet, 0);
    }
    let pos_len = positions.len();
    for tri_chunk in indices.chunks(MODERN_MESHLET_MAX_TRIS * 3) {
        let tri_cnt = (tri_chunk.len() / 3) as u32;
        if tri_cnt == 0 {
            continue;
        }
        let first_idx = out_indices.len() as u32;
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for &raw_vi in tri_chunk.iter().take((tri_cnt as usize) * 3) {
            let clamped_vi = (raw_vi as usize).min(pos_len - 1);
            let p = positions[clamped_vi];
            for k in 0..3 {
                min_p[k] = min_p[k].min(p[k]);
                max_p[k] = max_p[k].max(p[k]);
            }
            out_indices.push(first_vertex + (clamped_vi as u32));
        }
        let center = [
            f32::midpoint(min_p[0], max_p[0]),
            f32::midpoint(min_p[1], max_p[1]),
            f32::midpoint(min_p[2], max_p[2]),
        ];
        let mut max_r_sq = 0.0_f32;
        for &raw_vi in tri_chunk.iter().take((tri_cnt as usize) * 3) {
            let p = positions[(raw_vi as usize).min(pos_len - 1)];
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            let dz = p[2] - center[2];
            max_r_sq = max_r_sq.max(dx * dx + dy * dy + dz * dz);
        }
        let radius = max_r_sq.sqrt() + 1e-4;
        out_meshlets.push(GpuModernMeshlet {
            bound_sphere: [center[0], center[1], center[2], radius],
            first_index: first_idx,
            tri_count: tri_cnt,
            is_deformable: u32::from(is_deformable),
            pad0: 0,
        });
    }
    let count = (out_meshlets.len() as u32).saturating_sub(first_meshlet);
    (first_meshlet, count)
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuModernInstance {
    model_row0: [f32; 4],
    model_row1: [f32; 4],
    model_row2: [f32; 4],
    normal_row0: [f32; 4],
    normal_row1: [f32; 4],
    normal_row2: [f32; 4],
}
const _: () = assert!(size_of::<GpuModernInstance>() == 96);

#[derive(Clone)]
struct ModernMeshSlice {
    first_vertex: u32,
    vertex_count: u32,
    first_meshlet: u32,
    meshlet_count: u32,
    deformable: bool,
    uvs: Vec<[f32; 2]>,
}

struct PersistentUploadBuf {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    mapped_addr: usize,
    cap_bytes: usize,
}

impl PersistentUploadBuf {
    fn write_bytes(&self, src: &[u8]) {
        self.write_at(0, src);
    }

    fn write_at(&self, byte_offset: usize, src: &[u8]) {
        if self.mapped_addr == 0 || src.is_empty() || byte_offset >= self.cap_bytes {
            return;
        }
        let len = src.len().min(self.cap_bytes - byte_offset);
        if len > 0 {
            // SAFETY: `mapped_addr + byte_offset .. + len` lies inside the persistently mapped
            // `HOST_COHERENT` region of `cap_bytes` synchronized via `ModernRingSlot::in_flight_timeline`.
            unsafe {
                copy_nonoverlapping(
                    src.as_ptr(),
                    (self.mapped_addr + byte_offset) as *mut u8,
                    len,
                );
            }
        }
    }
}

struct ModernRingSlot {
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    desc_pool: VkDescriptorPool,
    modern_set: VkDescriptorSet,
    ui_set: VkDescriptorSet,
    skin_set: VkDescriptorSet,
    fsr_set: VkDescriptorSet,
    uni_upload: PersistentUploadBuf,
    jobs_upload: PersistentUploadBuf,
    inst_upload: PersistentUploadBuf,
    mats_upload: PersistentUploadBuf,
    mats_synced_gen: u64,
    lights_upload: PersistentUploadBuf,
    stamps_upload: PersistentUploadBuf,
    ui_u_upload: PersistentUploadBuf,
    fsr_uni_upload: PersistentUploadBuf,
    ui_q_upload: PersistentUploadBuf,
    ui_g_upload: PersistentUploadBuf,
    overlay_upload: PersistentUploadBuf,
    tile_upload: PersistentUploadBuf,
    skin_jobs_upload: PersistentUploadBuf,
    skin_bones_upload: PersistentUploadBuf,
    deform_vtx_upload: Option<PersistentUploadBuf>,
    retired_stream_buffers: Vec<(VkBuffer, VkDeviceMemory)>,
    image_available_sem: VkSemaphore,
    query_pool: VkQueryPool,
    query_ready: bool,
    in_flight_timeline: u64,
}

struct QueuedTileUpdate {
    tile_index: u32,
    src_w: u32,
    src_h: u32,
    rgba8: Vec<u8>,
}

struct QueuedModernMeshStream {
    stage_buf: VkBuffer,
    stage_mem: VkDeviceMemory,
    c_vtx: VkBufferCopy,
    c_idx: VkBufferCopy,
    c_ml: VkBufferCopy,
}

#[allow(clippy::struct_excessive_bools)]
struct ModernFramePrep {
    slot_idx: usize,
    sig_val: u64,
    acquired_idx: Option<u32>,
    present_sem: u64,
    swapchain_is_bgra: bool,
    fallback_present: bool,
    use_fsr: bool,
    render_w: u32,
    render_h: u32,
    need_cpu_copy: bool,
    frame_uni: GpuFrameUniforms,
    meshlet_job_count: u32,
    prev_hiz_coherent: bool,
    max_skin_verts: u32,
    has_ui_or_overlay: bool,
    raw_light_count: u32,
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

fn create_persistent_upload(
    hw: &VulkanHardwareRuntime,
    cap_bytes: usize,
    usage: u32,
) -> Result<PersistentUploadBuf, RhiError> {
    let safe_cap = cap_bytes.max(64);
    let (buf, mem) = hw.create_host_buffer(safe_cap as u64, usage, None)?;
    let mut ptr: *mut c_void = null_mut();
    // SAFETY: Persistently maps `mem` (`HOST_VISIBLE | HOST_COHERENT`) for the lifetime of the ring slot.
    let status = unsafe {
        (hw.dev_fns.map_memory)(hw.device, mem, 0, safe_cap as u64, 0, addr_of_mut!(ptr))
    };
    if status != VK_SUCCESS || ptr.is_null() {
        // SAFETY: Cleans up buffer and memory if mapping failed.
        unsafe {
            (hw.dev_fns.destroy_buffer)(hw.device, buf, null());
            (hw.dev_fns.free_memory)(hw.device, mem, null());
        }
        return Err(RhiError::OutOfDeviceMemory);
    }
    // SAFETY: Zero-initializes the newly mapped upload buffer.
    unsafe {
        std::ptr::write_bytes(ptr.cast::<u8>(), 0, safe_cap);
    }
    Ok(PersistentUploadBuf {
        buf,
        mem,
        mapped_addr: ptr as usize,
        cap_bytes: safe_cap,
    })
}

fn as_pod_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    if slice.is_empty() {
        return &[];
    }
    // SAFETY: `T` is a `#[repr(C, align(16))]` POD struct with explicit fields and no uninitialized padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

impl VulkanModernRasterPipeline {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn create(
        hw_arc: &Arc<Mutex<VulkanHardwareRuntime>>,
        desc: &ModernRasterInitDesc<'_>,
        base_timeline: u64,
    ) -> Result<Self, RhiError> {
        if desc.width == 0
            || desc.height == 0
            || desc.meshes.is_empty()
            || desc.materials.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let guard = hw_arc.lock().map_err(|_| RhiError::BackendInitFailed)?;

        let mut packed_verts = Vec::new();
        let mut packed_indices: Vec<u32> = Vec::new();
        let mut packed_meshlets: Vec<GpuModernMeshlet> = Vec::new();
        let mut mesh_slices = Vec::with_capacity(desc.meshes.len());
        let mut max_deform_verts = 0usize;
        for (mi, mesh) in desc.meshes.iter().enumerate() {
            let first_vertex = packed_verts.len() as u32;
            let v_cnt = mesh.positions.len();
            let is_def = desc.deformable_flags.get(mi).copied().unwrap_or(false);
            if is_def {
                max_deform_verts = max_deform_verts.max(v_cnt);
            }
            for vi in 0..v_cnt {
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                packed_verts.push(GpuModernVertex {
                    position: mesh.positions[vi],
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                });
            }
            let (first_meshlet, meshlet_count) = build_meshlets_into(
                &mesh.positions,
                &mesh.indices,
                first_vertex,
                is_def,
                &mut packed_indices,
                &mut packed_meshlets,
            );
            mesh_slices.push(ModernMeshSlice {
                first_vertex,
                vertex_count: v_cnt as u32,
                first_meshlet,
                meshlet_count,
                deformable: is_def,
                uvs: mesh.uvs.clone(),
            });
        }
        let interactive_slack = desc.width >= 640 || desc.pbr_atlas_rgba8.is_empty();
        let total_packed_verts = packed_verts.len() as u32;
        let total_packed_indices = packed_indices.len() as u32;
        let total_packed_meshlets = packed_meshlets.len() as u32;
        if packed_verts.is_empty() {
            packed_verts.push(GpuModernVertex {
                position: [0.0; 3],
                u: 0.0,
                normal: [0.0, 1.0, 0.0],
                v: 0.0,
            });
        }
        if packed_indices.is_empty() {
            packed_indices.extend_from_slice(&[0, 0, 0]);
        }
        if packed_meshlets.is_empty() {
            packed_meshlets.push(GpuModernMeshlet {
                bound_sphere: [0.0, 0.0, 0.0, 0.01],
                first_index: 0,
                tri_count: 0,
                is_deformable: 0,
                pad0: 0,
            });
        }

        let verts_bytes = as_pod_bytes(&packed_verts);
        let verts_size = if interactive_slack {
            (verts_bytes.len() as u64 * 2).max(16 * 1024 * 1024)
        } else {
            (verts_bytes.len() as u64 + 131_072).max(131_072)
        };
        let (verts_buf, verts_mem) = guard.create_device_local_buffer(
            verts_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(verts_bytes),
            false,
        )?;
        let indices_bytes = as_pod_bytes(&packed_indices);
        let indices_size = if interactive_slack {
            (indices_bytes.len() as u64 * 2).max(16 * 1024 * 1024)
        } else {
            (indices_bytes.len() as u64 + 131_072).max(131_072)
        };
        let (indices_buf, indices_mem) = guard.create_device_local_buffer(
            indices_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(indices_bytes),
            false,
        )?;
        let meshlets_bytes = as_pod_bytes(&packed_meshlets);
        let meshlets_size = if interactive_slack {
            (meshlets_bytes.len() as u64 * 2).max(2 * 1024 * 1024)
        } else {
            (meshlets_bytes.len() as u64 + 65_536).max(65_536)
        };
        let (meshlets_buf, meshlets_mem) = guard.create_device_local_buffer(
            meshlets_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(meshlets_bytes),
            false,
        )?;

        let mats_bytes = as_pod_bytes(desc.materials);
        let mats_cap = if interactive_slack {
            mats_bytes.len().max(size_of::<GpuMaterial>() * 4_096)
        } else {
            mats_bytes.len().max(size_of::<GpuMaterial>() * 256)
        };

        let pixel_count = u64::from(desc.width) * u64::from(desc.height);
        let half_count = u64::from(desc.width.max(2) >> 1) * u64::from(desc.height.max(2) >> 1);
        let depth_size = (pixel_count * 4).max(16);
        let vis64_size = (pixel_count * 8).max(16);
        let hiz_size = (half_count * 4).max(16);
        let proj_tris_cap = if interactive_slack {
            MAX_MODERN_PROJ_TRIS
        } else {
            32_768
        };
        let proj_tris_size = proj_tris_cap * GPU_PROJECTED_TRI_BYTES;
        let modern_tile_bins_size = modern_tile_bins_byte_size(desc.width, desc.height);
        let tiles_x = u64::from(desc.width.div_ceil(16));
        let tiles_y = u64::from(desc.height.div_ceil(16));
        let ui_bins_size = (tiles_x * tiles_y * 64 * 4).max(256);
        let final_rgba_size = (pixel_count * 4).max(16);

        let dev_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let (depth_buf, depth_mem) =
            guard.create_device_local_buffer(depth_size, dev_rw, None, false)?;
        let (vis64_buf, vis64_mem) =
            guard.create_device_local_buffer(vis64_size, dev_rw, None, false)?;
        let (hiz_buf, hiz_mem) = guard.create_device_local_buffer(hiz_size, dev_rw, None, false)?;
        let (proj_tris_buf, proj_tris_mem) = guard.create_device_local_buffer(
            proj_tris_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (modern_tile_bins_buf, modern_tile_bins_mem) = guard.create_device_local_buffer(
            modern_tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let indirect_size = MODERN_INDIRECT_QUEUE_WORDS * 4;
        let (indirect_buf, indirect_mem) = guard.create_device_local_buffer(
            indirect_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let (ui_bins_buf, ui_bins_mem) = guard.create_device_local_buffer(
            ui_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (final_rgba_buf, final_rgba_mem) =
            guard.create_device_local_buffer(final_rgba_size, dev_rw, None, false)?;
        let (scaled_rgba_buf, scaled_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (readback_stage_buf, readback_stage_mem) =
            guard.create_host_buffer(final_rgba_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

        let (pbr_atlas_img, pbr_atlas_mem, pbr_atlas_view, pbr_atlas_sampler, atlas_mip_levels) =
            if desc.pbr_atlas_rgba8.is_empty() {
                upload_sparse_tiled_rgba8_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px.max(16),
                    5,
                    &[],
                )?
            } else {
                upload_mipmapped_rgba8_sampled_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px.max(16),
                    desc.pbr_atlas_rgba8,
                )?
            };
        let (ui_atlas_w, ui_atlas_h, ui_atlas_tile_px) = if interactive_slack {
            (8_192, 8_192, 1_024)
        } else {
            (64, 64, 32)
        };
        let (ui_atlas_img, ui_atlas_mem, ui_atlas_view, ui_atlas_sampler, _) =
            upload_sparse_tiled_rgba8_atlas(
                &guard,
                ui_atlas_w,
                ui_atlas_h,
                ui_atlas_tile_px,
                1,
                &[],
            )?;
        let (msdf_atlas_img, msdf_atlas_mem, msdf_atlas_view, msdf_atlas_sampler) =
            upload_rgba8_sampled_atlas(
                &guard,
                desc.msdf_atlas_w,
                desc.msdf_atlas_h,
                desc.msdf_atlas_rgba8,
            )?;

        let modern_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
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
            sbo_binding(9),
            sbo_binding(10),
            sbo_binding(11),
            sbo_binding(12),
            sbo_binding(13),
            sbo_binding(14),
            sbo_binding(15),
            sbo_binding(16),
            sbo_binding(17),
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

        let clear_pso =
            compile_cached_pso(&guard, desc.clear_spirv, desc.clear_entry, &modern_bindings)?;
        let depth_pso =
            compile_cached_pso(&guard, desc.depth_spirv, desc.depth_entry, &modern_bindings)?;
        let vis64_pso =
            compile_cached_pso(&guard, desc.vis64_spirv, desc.vis64_entry, &modern_bindings)?;
        let hiz_pso = compile_cached_pso(&guard, desc.hiz_spirv, desc.hiz_entry, &modern_bindings)?;
        let shade_pso =
            compile_cached_pso(&guard, desc.shade_spirv, desc.shade_entry, &modern_bindings)?;
        let ui_bin_pso =
            compile_cached_pso(&guard, desc.ui_bin_spirv, desc.ui_bin_entry, &ui_bindings)?;
        let ui_pso = compile_cached_pso(&guard, desc.ui_spirv, desc.ui_entry, &ui_bindings)?;
        let fsr_bindings = [sbo_binding(0), sbo_binding(1), sbo_binding(2)];
        let mut fsr_dsl: VkDescriptorSetLayout = 0;
        // SAFETY: Creates 3-SBO descriptor set layout for `csFsrEasuRcasUpscale`.
        unsafe {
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
        }

        let skin_bind_cap = max_deform_verts.max(if interactive_slack { 32_768 } else { 1_024 })
            * size_of::<GpuBindSkinVertex>();
        let skin_bind_upload =
            create_persistent_upload(&guard, skin_bind_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;

        let tile_stage_cap = (desc.pbr_atlas_tile_px.max(16) as usize)
            * (desc.pbr_atlas_tile_px.max(16) as usize)
            * 8;
        let mut ring_slots = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let mut cmd_pool: VkCommandPool = 0;
            let mut cmd_buf: VkCommandBuffer = 0;
            let mut desc_pool: VkDescriptorPool = 0;
            let modern_set: VkDescriptorSet;
            let ui_set: VkDescriptorSet;
            let fsr_set: VkDescriptorSet;

            let pool_sizes = [
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 52,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    descriptor_count: 8,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                    descriptor_count: 6,
                },
            ];
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                max_sets: 6,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let cp_ci = VkCommandPoolCreateInfo {
                s_type: STYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: guard.queue_family_index,
            };

            let mut query_pool: VkQueryPool = 0;

            // SAFETY: Allocates per-frame command pool, primary command buffer, timestamp pool, descriptor pool, and sets.
            unsafe {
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
                if (guard.dev_fns.create_command_pool)(
                    guard.device,
                    addr_of!(cp_ci),
                    null(),
                    addr_of_mut!(cmd_pool),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                let cb_ai = VkCommandBufferAllocateInfo {
                    s_type: STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: null(),
                    command_pool: cmd_pool,
                    level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    command_buffer_count: 1,
                };
                if (guard.dev_fns.allocate_command_buffers)(
                    guard.device,
                    addr_of!(cb_ai),
                    addr_of_mut!(cmd_buf),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                if (guard.dev_fns.create_descriptor_pool)(
                    guard.device,
                    addr_of!(dp_ci),
                    null(),
                    addr_of_mut!(desc_pool),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                let dsls = [shade_pso.dsl, ui_pso.dsl, fsr_dsl];
                let mut sets = [0u64; 3];
                let ds_ai = VkDescriptorSetAllocateInfo {
                    s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: null(),
                    descriptor_pool: desc_pool,
                    descriptor_set_count: 3,
                    p_set_layouts: dsls.as_ptr(),
                };
                if (guard.dev_fns.allocate_descriptor_sets)(
                    guard.device,
                    addr_of!(ds_ai),
                    sets.as_mut_ptr(),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                modern_set = sets[0];
                ui_set = sets[1];
                fsr_set = sets[2];
            }

            let deform_cap_verts =
                max_deform_verts.max(if interactive_slack { 16_384 } else { 1_024 });
            let deform_vtx_upload = Some(create_persistent_upload(
                &guard,
                deform_cap_verts * size_of::<GpuModernVertex>(),
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            )?);
            let slot_mats_upload =
                create_persistent_upload(&guard, mats_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;
            slot_mats_upload.write_bytes(mats_bytes);
            let init_overlay_cap = MAX_MODERN_OVERLAY_BYTES
                .max(32usize.saturating_add((desc.width as usize) * (desc.height as usize) * 4));
            let mut image_available_sem: VkSemaphore = 0;
            // SAFETY: Creates per-slot binary acquire semaphore for GPU-side swapchain wait.
            unsafe {
                let sem_ci = VkSemaphoreCreateInfo {
                    s_type: STYPE_SEMAPHORE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                };
                if (guard.dev_fns.create_semaphore)(
                    guard.device,
                    addr_of!(sem_ci),
                    null(),
                    addr_of_mut!(image_available_sem),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
            }

            ring_slots.push(ModernRingSlot {
                cmd_pool,
                cmd_buf,
                desc_pool,
                modern_set,
                ui_set,
                skin_set: 0,
                fsr_set,
                uni_upload: create_persistent_upload(
                    &guard,
                    size_of::<ModernGpuUniforms>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                jobs_upload: create_persistent_upload(
                    &guard,
                    (if interactive_slack {
                        MAX_MODERN_MESHLET_JOBS
                    } else {
                        4_096
                    }) * size_of::<[u32; 2]>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                inst_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_INSTANCES * size_of::<GpuModernInstance>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                mats_upload: slot_mats_upload,
                mats_synced_gen: 1,
                lights_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_LIGHTS * size_of::<GpuPunctualLight>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                stamps_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_STAMPS * size_of::<GpuPhysicsSurfaceStamp>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                ui_u_upload: create_persistent_upload(
                    &guard,
                    64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                fsr_uni_upload: create_persistent_upload(
                    &guard,
                    32,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                ui_q_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_UI_QUADS * 64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                ui_g_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_UI_GLYPHS * 48,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                overlay_upload: create_persistent_upload(
                    &guard,
                    init_overlay_cap,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                tile_upload: create_persistent_upload(
                    &guard,
                    tile_stage_cap,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                )?,
                skin_jobs_upload: create_persistent_upload(
                    &guard,
                    64 * size_of::<GpuModernSkinBatchJob>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                skin_bones_upload: create_persistent_upload(
                    &guard,
                    1_024 * 64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                deform_vtx_upload,
                retired_stream_buffers: Vec::new(),
                image_available_sem,
                query_pool,
                query_ready: false,
                in_flight_timeline: 0,
            });
        }
        drop(guard);

        let pipe = Self {
            hw: Arc::clone(hw_arc),
            width: desc.width,
            height: desc.height,
            atlas_w: desc.pbr_atlas_w,
            atlas_h: desc.pbr_atlas_h,
            atlas_tile_px: desc.pbr_atlas_tile_px.max(16),
            atlas_mip_levels,
            ui_atlas_w,
            ui_atlas_h,
            ui_atlas_tile_px,
            total_packed_verts,
            total_packed_indices,
            total_packed_meshlets,
            mesh_slices,
            pending_deform_updates: Vec::new(),
            queued_mesh_streams: Vec::new(),
            queued_tile_updates: Vec::new(),
            queued_ui_tile_updates: Vec::new(),
            meshlet_jobs_scratch: Vec::with_capacity(512),
            gpu_instances_scratch: Vec::with_capacity(256),
            last_instance_custom_ids: Vec::with_capacity(256),
            verts_buf,
            verts_mem,
            verts_size,
            indices_buf,
            indices_mem,
            indices_size,
            meshlets_buf,
            meshlets_mem,
            meshlets_size,
            mats_size: mats_cap as u64,
            cached_materials: desc.materials.to_vec(),
            materials_generation: 1,
            depth_buf,
            depth_mem,
            depth_size,
            vis64_buf,
            vis64_mem,
            vis64_size,
            hiz_buf,
            hiz_mem,
            hiz_size,
            proj_tris_buf,
            proj_tris_mem,
            proj_tris_size,
            modern_tile_bins_buf,
            modern_tile_bins_mem,
            modern_tile_bins_size,
            indirect_buf,
            indirect_mem,
            indirect_size,
            ui_bins_buf,
            ui_bins_mem,
            ui_bins_size,
            final_rgba_buf,
            final_rgba_mem,
            final_rgba_size,
            scaled_rgba_buf,
            scaled_rgba_mem,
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
            clear_pso,
            depth_pso,
            vis64_pso,
            hiz_pso,
            shade_pso,
            ui_bin_pso,
            ui_pso,
            two_phase_psos: None,
            skin_pso: None,
            gpu_vfx_pool: None,
            decal_fog_vsm: None,
            fsr_dsl,
            fsr_pso: None,
            render_scale: 1.0,
            prev_applied_scale: 1.0,
            fsr_sharpness: 0.25,
            skin_bind_upload,
            skin_bind_cursor: 0,
            mesh_skin_ranges: std::collections::BTreeMap::new(),
            queued_skin_jobs: Vec::new(),
            skin_jobs_scratch: Vec::with_capacity(16),
            skin_bones_scratch: Vec::with_capacity(256),
            gpu_skin_dispatches_executed: 0,
            indirect_dispatches_executed: 0,
            prev_cam_eye_fov: [0.0; 4],
            prev_cam_fwd_aspect: [0.0, 0.0, -1.0, 1.0],
            prev_cam_right_pad: [1.0, 0.0, 0.0, 0.0],
            prev_cam_up_pad: [0.0, 1.0, 0.0, 0.0],
            prev_hiz_ready: false,
            ring_slots,
            frames_rendered: 0,
            mesh_streams_executed: 0,
            resizes_executed: 0,
            last_submitted_timeline: 0,
            timeline_seq: base_timeline,
            last_gpu_timings: GpuFrameTimings {
                modern_tier_active: true,
                ..GpuFrameTimings::default()
            },
        };
        pipe.write_all_ring_descriptors()?;
        Ok(pipe)
    }

    #[allow(clippy::too_many_lines)]
    fn write_all_ring_descriptors(&self) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pbr_img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: self.pbr_atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let pbr_samp_info = VkDescriptorImageInfo {
            sampler: self.pbr_atlas_sampler,
            image_view: 0,
            image_layout: 0,
        };
        let msdf_img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: self.msdf_atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let msdf_samp_info = VkDescriptorImageInfo {
            sampler: self.msdf_atlas_sampler,
            image_view: 0,
            image_layout: 0,
        };
        let ui_hi_img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: self.ui_atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };

        for slot in &self.ring_slots {
            let m_bufs = [
                VkDescriptorBufferInfo {
                    buffer: slot.uni_upload.buf,
                    offset: 0,
                    range: slot.uni_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.verts_buf,
                    offset: 0,
                    range: self.verts_size,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.jobs_upload.buf,
                    offset: 0,
                    range: slot.jobs_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.inst_upload.buf,
                    offset: 0,
                    range: slot.inst_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.mats_upload.buf,
                    offset: 0,
                    range: slot.mats_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.lights_upload.buf,
                    offset: 0,
                    range: slot.lights_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.stamps_upload.buf,
                    offset: 0,
                    range: slot.stamps_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.depth_buf,
                    offset: 0,
                    range: self.depth_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.vis64_buf,
                    offset: 0,
                    range: self.vis64_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.hiz_buf,
                    offset: 0,
                    range: self.hiz_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.final_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.proj_tris_buf,
                    offset: 0,
                    range: self.proj_tris_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.modern_tile_bins_buf,
                    offset: 0,
                    range: self.modern_tile_bins_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.indices_buf,
                    offset: 0,
                    range: self.indices_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.meshlets_buf,
                    offset: 0,
                    range: self.meshlets_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.indirect_buf,
                    offset: 0,
                    range: self.indirect_size,
                },
            ];

            let sbo_bindings_idx = [0u32, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17];
            let mut writes = Vec::with_capacity(32);
            for (bi, &binding) in sbo_bindings_idx.iter().enumerate() {
                writes.push(VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.modern_set,
                    dst_binding: binding,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(m_bufs[bi]),
                    p_texel_buffer_view: null(),
                });
            }
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.modern_set,
                dst_binding: 7,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(pbr_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.modern_set,
                dst_binding: 8,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: addr_of!(pbr_samp_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });

            let ui_bufs = [
                VkDescriptorBufferInfo {
                    buffer: slot.ui_u_upload.buf,
                    offset: 0,
                    range: slot.ui_u_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.ui_q_upload.buf,
                    offset: 0,
                    range: slot.ui_q_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.ui_g_upload.buf,
                    offset: 0,
                    range: slot.ui_g_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.final_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.ui_bins_buf,
                    offset: 0,
                    range: self.ui_bins_size,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.overlay_upload.buf,
                    offset: 0,
                    range: slot.overlay_upload.cap_bytes as u64,
                },
            ];
            let ui_sbo_bindings = [0u32, 1, 2, 5, 7, 8];
            for (bi, &binding) in ui_sbo_bindings.iter().enumerate() {
                writes.push(VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.ui_set,
                    dst_binding: binding,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(ui_bufs[bi]),
                    p_texel_buffer_view: null(),
                });
            }
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(msdf_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 4,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: addr_of!(msdf_samp_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 6,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(pbr_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 9,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(ui_hi_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });

            let fsr_bufs = [
                VkDescriptorBufferInfo {
                    buffer: slot.fsr_uni_upload.buf,
                    offset: 0,
                    range: 32,
                },
                VkDescriptorBufferInfo {
                    buffer: self.scaled_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.final_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
            ];
            for (bi, buf_info) in fsr_bufs.iter().enumerate() {
                writes.push(VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.fsr_set,
                    dst_binding: bi as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(*buf_info),
                    p_texel_buffer_view: null(),
                });
            }

            // SAFETY: All buffer and image infos outlive the synchronous `vkUpdateDescriptorSets` call.
            unsafe {
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    null(),
                );
            }
        }
        Ok(())
    }

    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[must_use]
    pub const fn frames_rendered(&self) -> u64 {
        self.frames_rendered
    }

    #[must_use]
    pub const fn resizes_executed(&self) -> u64 {
        self.resizes_executed
    }

    #[must_use]
    pub const fn mesh_streams_executed(&self) -> u64 {
        self.mesh_streams_executed
    }

    #[must_use]
    pub const fn last_gpu_timings(&self) -> GpuFrameTimings {
        self.last_gpu_timings
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.mesh_slices.len()
    }

    #[must_use]
    pub const fn meshlet_count(&self) -> usize {
        self.total_packed_meshlets as usize
    }

    /// Compiles and attaches `csFsrEasuRcasUpscale` (`shaders/temporal_upscale_fsr.slang`) for
    /// zero-reallocation dynamic sub-native 3D upsampling (`REN-M05`).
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

    /// Compiles and attaches the 5-kernel GPU `vkCmdDispatchIndirect` compaction + Two-Phase
    /// disocclusion-free `Hi-Z` culling pipeline (`REN-M01`, `D-033`):
    /// 1. `csClassifyMeshletsPhase1`
    /// 2. `csBinCompactedPhase1` (`vkCmdDispatchIndirect` @ offset `0`)
    /// 3. `csClearPhase2TileBins`
    /// 4. `csRetestAndBinPhase2` (`vkCmdDispatchIndirect` @ offset `16`)
    /// 5. `csRasterVis64MergePhase2`
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_two_phase_indirect_culling(
        &mut self,
        classify_spv: &[u8],
        bin_p1_spv: &[u8],
        clear_p2_spv: &[u8],
        retest_p2_spv: &[u8],
        merge_p2_spv: &[u8],
    ) -> Result<(), RhiError> {
        if self.two_phase_psos.is_some() {
            return Ok(());
        }
        let modern_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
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
            sbo_binding(9),
            sbo_binding(10),
            sbo_binding(11),
            sbo_binding(12),
            sbo_binding(13),
            sbo_binding(14),
            sbo_binding(15),
            sbo_binding(16),
            sbo_binding(17),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let p0 = compile_cached_pso(
            &guard,
            classify_spv,
            "csClassifyMeshletsPhase1",
            &modern_bindings,
        )?;
        let p1 = compile_cached_pso(&guard, bin_p1_spv, "csBinCompactedPhase1", &modern_bindings)?;
        let p2 = compile_cached_pso(
            &guard,
            clear_p2_spv,
            "csClearPhase2TileBins",
            &modern_bindings,
        )?;
        let p3 = compile_cached_pso(
            &guard,
            retest_p2_spv,
            "csRetestAndBinPhase2",
            &modern_bindings,
        )?;
        let p4 = compile_cached_pso(
            &guard,
            merge_p2_spv,
            "csRasterVis64MergePhase2",
            &modern_bindings,
        )?;
        drop(guard);
        self.two_phase_psos = Some([p0, p1, p2, p3, p4]);
        Ok(())
    }

    #[must_use]
    pub const fn has_two_phase_indirect_culling(&self) -> bool {
        self.two_phase_psos.is_some()
    }

    #[must_use]
    pub const fn indirect_dispatches_executed(&self) -> u64 {
        self.indirect_dispatches_executed
    }

    /// Reads back the number of Phase 2 temporal-occluded meshlets rescued in the same frame after
    /// re-testing against current-frame `Hi-Z` (`REN-M01`, `D-033`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn readback_disoccluded_meshlets(&self) -> Result<u32, RhiError> {
        self.readback_tile_bin_header_word(4)
    }

    /// Sets the dynamic 3D render resolution scale (`0.50..=1.0`) and `RCAS` sharpness (`0.0..=1.0`)
    /// with **zero** `vkDeviceWaitIdle` or VRAM reallocations (`REN-M05`).
    pub fn set_render_scale(&mut self, scale: f32, sharpness: f32) {
        self.render_scale = scale.clamp(0.50, 1.0);
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.render_scale
    }

    #[must_use]
    pub const fn pbr_tile_capacity(&self) -> u32 {
        let g = self.atlas_w / self.atlas_tile_px;
        if g > 1 {
            g * g
        } else {
            1
        }
    }

    #[must_use]
    pub const fn ui_tile_capacity(&self) -> u32 {
        let g = self.ui_atlas_w / self.ui_atlas_tile_px;
        if g > 1 {
            g * g
        } else {
            1
        }
    }

    #[must_use]
    pub const fn material_capacity(&self) -> usize {
        (self.mats_size as usize) / size_of::<GpuMaterial>()
    }

    /// Stages updated materials in CPU memory for race-free per-slot upload on each idle
    /// `ModernRingSlot` without rebuilding meshes, atlases, or PSOs.
    pub fn update_materials(&mut self, materials: &[GpuMaterial]) {
        if materials.is_empty() {
            return;
        }
        let max_mats = self.material_capacity();
        let capped = &materials[..materials.len().min(max_mats)];
        self.cached_materials.clear();
        self.cached_materials.extend_from_slice(capped);
        self.materials_generation = self.materials_generation.wrapping_add(1).max(1);
    }

    /// Queues a batch of initial `tile_px × tile_px` `RGBA8` PBR/sprite tiles for upload.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if any tile slice is invalid.
    pub fn upload_pbr_tiles_batch(&mut self, tiles: &[Vec<u8>]) -> Result<(), RhiError> {
        let tp = self.atlas_tile_px;
        let cap = self.pbr_tile_capacity() as usize;
        for (idx, tile) in tiles.iter().enumerate().take(cap) {
            self.queue_pbr_atlas_tile_update(idx as u32, tp, tp, tile)?;
        }
        Ok(())
    }

    /// Queues a dynamic `RGBA8` PBR/sprite tile update for GPU mip-chain upload on the next frame.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if dimensions or buffer length are invalid.
    pub fn queue_pbr_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if src_w == 0
            || src_h == 0
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
            || tile_index >= self.pbr_tile_capacity()
        {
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

    /// Queues a crisp `1024×1024` (or `ui_atlas_tile_px`) UI sprite/bitmap-font sheet tile upload.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if dimensions, buffer length, or `tile_index` are invalid.
    pub fn queue_ui_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if src_w == 0
            || src_h == 0
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
            || tile_index >= self.ui_tile_capacity()
        {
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

    /// Appends newly streamed runtime meshes into `verts_buf` in place without rebuilding existing
    /// meshes, atlases, or compute PSOs.
    ///
    /// # Errors
    /// Returns [`RhiError`] if pre-allocated slack capacity in `verts_buf` is exceeded.
    #[allow(clippy::too_many_lines)]
    pub fn append_meshes(
        &mut self,
        meshes: &[GpuRtMeshAsset],
        deformable_flags: &[bool],
    ) -> Result<(), RhiError> {
        if meshes.is_empty() {
            return Ok(());
        }
        let base_vtx = self.total_packed_verts;
        let base_idx = self.total_packed_indices;
        let base_ml = self.total_packed_meshlets;
        let mut new_verts: Vec<GpuModernVertex> = Vec::new();
        let mut new_indices: Vec<u32> = Vec::new();
        let mut new_meshlets: Vec<GpuModernMeshlet> = Vec::new();
        let mut new_slices: Vec<ModernMeshSlice> = Vec::with_capacity(meshes.len());
        let mut max_new_deform = 0usize;

        for (mi, mesh) in meshes.iter().enumerate() {
            if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let is_def = deformable_flags.get(mi).copied().unwrap_or(false);
            if is_def {
                max_new_deform = max_new_deform.max(mesh.positions.len());
            }
            let first_vertex = base_vtx + (new_verts.len() as u32);
            let v_cnt = mesh.positions.len();
            for vi in 0..v_cnt {
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                new_verts.push(GpuModernVertex {
                    position: mesh.positions[vi],
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                });
            }
            let (rel_first_ml, ml_cnt) = build_meshlets_into(
                &mesh.positions,
                &mesh.indices,
                first_vertex,
                is_def,
                &mut new_indices,
                &mut new_meshlets,
            );
            new_slices.push(ModernMeshSlice {
                first_vertex,
                vertex_count: v_cnt as u32,
                first_meshlet: base_ml + rel_first_ml,
                meshlet_count: ml_cnt,
                deformable: is_def,
                uvs: mesh.uvs.clone(),
            });
        }
        for ml in &mut new_meshlets {
            ml.first_index += base_idx;
        }

        let vtx_dst_off = u64::from(base_vtx) * (size_of::<GpuModernVertex>() as u64);
        let idx_dst_off = u64::from(base_idx) * 4;
        let ml_dst_off = u64::from(base_ml) * (size_of::<GpuModernMeshlet>() as u64);
        let vtx_bytes = as_pod_bytes(&new_verts);
        let idx_bytes = as_pod_bytes(&new_indices);
        let ml_bytes = as_pod_bytes(&new_meshlets);
        let vtx_byte_len = vtx_bytes.len() as u64;
        let idx_byte_len = idx_bytes.len() as u64;
        let ml_byte_len = ml_bytes.len() as u64;
        if vtx_dst_off + vtx_byte_len > self.verts_size
            || idx_dst_off + idx_byte_len > self.indices_size
            || ml_dst_off + ml_byte_len > self.meshlets_size
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        if max_new_deform > 0 {
            let req_bytes = max_new_deform * size_of::<GpuModernVertex>();
            for slot in &self.ring_slots {
                if slot
                    .deform_vtx_upload
                    .as_ref()
                    .is_none_or(|u| u.cap_bytes < req_bytes)
                {
                    return Err(RhiError::OutOfDeviceMemory);
                }
            }
        }

        let mut combined_stage =
            Vec::with_capacity(vtx_bytes.len() + idx_bytes.len() + ml_bytes.len());
        combined_stage.extend_from_slice(vtx_bytes);
        let idx_src_off = combined_stage.len() as u64;
        combined_stage.extend_from_slice(idx_bytes);
        let ml_src_off = combined_stage.len() as u64;
        combined_stage.extend_from_slice(ml_bytes);

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_buf, stage_mem) = guard.create_host_buffer(
            (combined_stage.len() as u64).max(16),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(&combined_stage),
        )?;
        drop(guard);

        self.queued_mesh_streams.push(QueuedModernMeshStream {
            stage_buf,
            stage_mem,
            c_vtx: VkBufferCopy {
                src_offset: 0,
                dst_offset: vtx_dst_off,
                size: vtx_byte_len,
            },
            c_idx: VkBufferCopy {
                src_offset: idx_src_off,
                dst_offset: idx_dst_off,
                size: idx_byte_len,
            },
            c_ml: VkBufferCopy {
                src_offset: ml_src_off,
                dst_offset: ml_dst_off,
                size: ml_byte_len,
            },
        });

        self.total_packed_verts = base_vtx + (new_verts.len() as u32);
        self.total_packed_indices = base_idx + (new_indices.len() as u32);
        self.total_packed_meshlets = base_ml + (new_meshlets.len() as u32);
        self.mesh_slices.extend(new_slices);
        Ok(())
    }

    /// Queues deformed / GPU-skinned mesh positions + normals for upload into `verts_buf`.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `mesh_index` or vertex count mismatches.
    pub fn update_deformable_mesh(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<(), RhiError> {
        let Some(slice) = self.mesh_slices.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if new_positions.len() != slice.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let mut packed = Vec::with_capacity(new_positions.len());
        for (vi, &pos) in new_positions.iter().enumerate() {
            let uv = slice.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
            let nrm = new_normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
            packed.push(GpuModernVertex {
                position: pos,
                u: uv[0],
                normal: nrm,
                v: uv[1],
            });
        }
        self.pending_deform_updates
            .push((slice.first_vertex, as_pod_bytes(&packed).to_vec()));
        Ok(())
    }

    /// Compiles and attaches `csSkinModernVerticesBatch` (`shaders/gpu_skinning.slang`) for
    /// zero-readback inline GPU skeletal skinning directly into `verts_buf` (`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or descriptor allocation fails.
    pub fn enable_gpu_skinning(&mut self, modern_skin_spirv: &[u8]) -> Result<(), RhiError> {
        if self.skin_pso.is_some() {
            return Ok(());
        }
        let skin_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            modern_skin_spirv,
            "csSkinModernVerticesBatch",
            &skin_bindings,
        )?;
        for slot in &mut self.ring_slots {
            let mut set: VkDescriptorSet = 0;
            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: slot.desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: addr_of!(pso.dsl),
            };
            // SAFETY: Allocates `skin_set` from `slot.desc_pool` (`max_sets = 4`) and binds the 4 SBOs.
            unsafe {
                if (guard.dev_fns.allocate_descriptor_sets)(
                    guard.device,
                    addr_of!(ds_ai),
                    addr_of_mut!(set),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                let bufs = [
                    VkDescriptorBufferInfo {
                        buffer: slot.skin_jobs_upload.buf,
                        offset: 0,
                        range: slot.skin_jobs_upload.cap_bytes as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: self.skin_bind_upload.buf,
                        offset: 0,
                        range: self.skin_bind_upload.cap_bytes as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: slot.skin_bones_upload.buf,
                        offset: 0,
                        range: slot.skin_bones_upload.cap_bytes as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: self.verts_buf,
                        offset: 0,
                        range: self.verts_size,
                    },
                ];
                let mut writes = Vec::with_capacity(4);
                for (bi, b_info) in bufs.iter().enumerate() {
                    writes.push(VkWriteDescriptorSet {
                        s_type: STYPE_WRITE_DESCRIPTOR_SET,
                        p_next: null(),
                        dst_set: set,
                        dst_binding: bi as u32,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: null(),
                        p_buffer_info: addr_of!(*b_info),
                        p_texel_buffer_view: null(),
                    });
                }
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    null(),
                );
            }
            slot.skin_set = set;
        }
        drop(guard);
        self.skin_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_skinning(&self) -> bool {
        self.skin_pso.is_some()
    }

    #[must_use]
    pub const fn gpu_skin_dispatches_executed(&self) -> u64 {
        self.gpu_skin_dispatches_executed
    }

    fn vfx_attachments(&self) -> VfxPipelineAttachments {
        VfxPipelineAttachments {
            is_primary_renderer: false,
            out_width: self.width,
            out_height: self.height,
            modern_depth_buf: self.depth_buf,
            modern_depth_size: self.depth_size,
            modern_hiz_buf: self.hiz_buf,
            modern_hiz_size: self.hiz_size,
            primary_gbuffer_buf: 0,
            primary_gbuffer_size: 0,
            primary_sharc_buf: 0,
            primary_sharc_size: 0,
            final_rgba_buf: self.final_rgba_buf,
            final_rgba_size: self.final_rgba_size,
        }
    }

    /// Attaches the 4-cascade `VSM` shadow, `DBuffer` OBB decal, and temporal `80×45×48` 3D froxel
    /// volumetric fog compute stack (`REN-M06`, `REN-M09`, `REN-H07`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if PSO compilation or VRAM buffer allocation fails.
    pub fn enable_vsm_decal_fog_stack(
        &mut self,
        decal_spirv: Option<&[u8]>,
        froxel_spirvs: Option<&[Vec<u8>; 3]>,
        vsm_spirvs: Option<&[Vec<u8>; 5]>,
    ) -> Result<(), RhiError> {
        if self.decal_fog_vsm.is_some() {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let stack = VulkanModernDecalFogVsm::create(
            &guard,
            self.width,
            self.height,
            decal_spirv,
            froxel_spirvs,
            vsm_spirvs,
            self.depth_buf,
            self.depth_size,
            self.ring_slots[0].lights_upload.buf,
            self.ring_slots[1].lights_upload.buf,
            self.ring_slots[0].lights_upload.cap_bytes as u64,
            self.pbr_atlas_view,
            self.pbr_atlas_sampler,
            self.final_rgba_buf,
            self.final_rgba_size,
        )?;
        drop(guard);
        self.decal_fog_vsm = Some(stack);
        Ok(())
    }

    pub fn set_projected_decals(&mut self, decals: &[GpuDecalCmd]) {
        if let Some(ref mut st) = self.decal_fog_vsm {
            st.queued_decals.clear();
            st.queued_decals
                .extend_from_slice(&decals[..decals.len().min(monorok_rhi::MAX_GPU_DECALS)]);
        }
    }

    pub fn set_fog_volumes(&mut self, volumes: &[GpuFogVolume]) {
        if let Some(ref mut st) = self.decal_fog_vsm {
            st.queued_fog_volumes.clear();
            st.queued_fog_volumes
                .extend_from_slice(&volumes[..volumes.len().min(monorok_rhi::MAX_GPU_FOG_VOLUMES)]);
        }
    }

    pub fn set_vsm_enabled(&mut self, enabled: bool) {
        if let Some(ref mut st) = self.decal_fog_vsm {
            st.vsm_enabled = enabled;
        }
    }

    /// Attaches the persistent `65,536`-particle `DEVICE_LOCAL` GPU compute VFX pool (`SHD-004`).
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

    /// Uploads static bind-pose vertices + bone weights for deformable `mesh_index` once into
    /// persistent GPU memory (`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or `skin_bind_upload` is full.
    pub fn register_mesh_skin_bind(
        &mut self,
        mesh_index: usize,
        bind_verts: &[GpuBindSkinVertex],
    ) -> Result<(), RhiError> {
        if self.mesh_skin_ranges.contains_key(&mesh_index) {
            return Ok(());
        }
        let Some(slice) = self.mesh_slices.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !slice.deformable || bind_verts.len() != slice.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let byte_off = (self.skin_bind_cursor as usize) * size_of::<GpuBindSkinVertex>();
        let bytes = as_pod_bytes(bind_verts);
        if byte_off + bytes.len() > self.skin_bind_upload.cap_bytes {
            return Err(RhiError::OutOfDeviceMemory);
        }
        self.skin_bind_upload.write_at(byte_off, bytes);
        let first_bv = self.skin_bind_cursor;
        self.skin_bind_cursor += bind_verts.len() as u32;
        self.mesh_skin_ranges
            .insert(mesh_index, (first_bv, bind_verts.len() as u32));
        Ok(())
    }

    /// Queues a zero-readback inline GPU skinning dispatch for `mesh_index` to run before Pass 0
    /// inside the next [`Self::render_frame`] command buffer (`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is unregistered or `curr_bones` is empty.
    pub fn queue_gpu_skin_dispatch(
        &mut self,
        mesh_index: usize,
        curr_bones: &[[[f32; 4]; 4]],
    ) -> Result<(), RhiError> {
        if !self.has_gpu_skinning()
            || !self.mesh_skin_ranges.contains_key(&mesh_index)
            || curr_bones.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_skin_jobs
            .iter_mut()
            .find(|(idx, _)| *idx == mesh_index)
        {
            existing.1.clear();
            existing.1.extend_from_slice(curr_bones);
        } else {
            self.queued_skin_jobs
                .push((mesh_index, curr_bones.to_vec()));
        }
        Ok(())
    }

    /// Reads back the number of triangles conservatively rejected by temporal `Hi-Z` occlusion
    /// culling during the most recent frame (`REN-M01`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn readback_occluded_tris(&self) -> Result<u32, RhiError> {
        self.readback_tile_bin_header_word(1)
    }

    /// Reads back the number of `64`-triangle meshlet clusters rejected by GPU frustum + temporal
    /// `Hi-Z` bounding-sphere culling during the most recent frame (`REN-M01`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn readback_culled_meshlets(&self) -> Result<u32, RhiError> {
        self.readback_tile_bin_header_word(2)
    }

    fn readback_tile_bin_header_word(&self, word_after_num_tiles: u64) -> Result<u32, RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let num_tiles = u64::from(self.width.div_ceil(16)) * u64::from(self.height.div_ceil(16));
        let counter_off = (num_tiles + word_after_num_tiles) * 4;
        let (stage_b, stage_m) =
            guard.create_host_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        // SAFETY: Copies the 4-byte `gModernTileBins[numTiles + 1]` counter to host staging and reads it.
        unsafe {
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
                src_offset: counter_off,
                dst_offset: 0,
                size: 4,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.modern_tile_bins_buf,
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

            let mut val = 0u32;
            let mut ptr: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(guard.device, stage_m, 0, 4, 0, addr_of_mut!(ptr))
                == VK_SUCCESS
                && !ptr.is_null()
            {
                val = *ptr.cast::<u32>();
                (guard.dev_fns.unmap_memory)(guard.device, stage_m);
            }
            (guard.dev_fns.destroy_buffer)(guard.device, stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, stage_m, null());
            Ok(val)
        }
    }

    /// Resizes resolution-dependent `Visibility64`, `Depth`, `Hi-Z`, `UI Bins`, and `Final RGBA`
    /// VRAM buffers in-place without rebuilding meshes, atlases, or compute PSOs.
    ///
    /// # Errors
    /// Returns [`RhiError`] if dimensions are zero or VRAM reallocation fails.
    #[allow(clippy::too_many_lines)]
    pub fn resize_attachments(&mut self, new_width: u32, new_height: u32) -> Result<(), RhiError> {
        if new_width == 0 || new_height == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if (self.width, self.height) == (new_width, new_height) {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        // SAFETY: Waits for in-flight submissions once on resize before replacing resolution-dependent buffers.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            for (buf, mem) in [
                (&mut self.depth_buf, &mut self.depth_mem),
                (&mut self.vis64_buf, &mut self.vis64_mem),
                (&mut self.hiz_buf, &mut self.hiz_mem),
                (
                    &mut self.modern_tile_bins_buf,
                    &mut self.modern_tile_bins_mem,
                ),
                (&mut self.ui_bins_buf, &mut self.ui_bins_mem),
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
        }
        self.width = 0;
        self.height = 0;
        self.prev_hiz_ready = false;
        let pixel_count = u64::from(new_width) * u64::from(new_height);
        let half_count = u64::from(new_width.max(2) >> 1) * u64::from(new_height.max(2) >> 1);
        self.depth_size = (pixel_count * 4).max(16);
        self.vis64_size = (pixel_count * 8).max(16);
        self.hiz_size = (half_count * 4).max(16);
        self.modern_tile_bins_size = modern_tile_bins_byte_size(new_width, new_height);
        let tiles_x = u64::from(new_width.div_ceil(16));
        let tiles_y = u64::from(new_height.div_ceil(16));
        self.ui_bins_size = (tiles_x * tiles_y * 64 * 4).max(256);
        self.final_rgba_size = (pixel_count * 4).max(16);

        let dev_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        (self.depth_buf, self.depth_mem) =
            guard.create_device_local_buffer(self.depth_size, dev_rw, None, false)?;
        (self.vis64_buf, self.vis64_mem) =
            guard.create_device_local_buffer(self.vis64_size, dev_rw, None, false)?;
        (self.hiz_buf, self.hiz_mem) =
            guard.create_device_local_buffer(self.hiz_size, dev_rw, None, false)?;
        (self.modern_tile_bins_buf, self.modern_tile_bins_mem) = guard.create_device_local_buffer(
            self.modern_tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        (self.ui_bins_buf, self.ui_bins_mem) = guard.create_device_local_buffer(
            self.ui_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        (self.final_rgba_buf, self.final_rgba_mem) =
            guard.create_device_local_buffer(self.final_rgba_size, dev_rw, None, false)?;
        (self.scaled_rgba_buf, self.scaled_rgba_mem) = guard.create_device_local_buffer(
            self.final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        (self.readback_stage_buf, self.readback_stage_mem) = guard.create_host_buffer(
            self.final_rgba_size,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            None,
        )?;
        let needed_overlay_cap = MAX_MODERN_OVERLAY_BYTES
            .max(32usize.saturating_add((new_width as usize) * (new_height as usize) * 4));
        for slot in &mut self.ring_slots {
            slot.in_flight_timeline = 0;
            slot.query_ready = false;
            if needed_overlay_cap > slot.overlay_upload.cap_bytes {
                let new_ov = create_persistent_upload(
                    &guard,
                    needed_overlay_cap,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?;
                let old_ov = std::mem::replace(&mut slot.overlay_upload, new_ov);
                // SAFETY: `device_wait_idle` completed above; safe to unmap & free old overlay buffer.
                unsafe {
                    if old_ov.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, old_ov.mem);
                    }
                    if old_ov.buf != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, old_ov.buf, null());
                    }
                    if old_ov.mem != 0 {
                        (guard.dev_fns.free_memory)(guard.device, old_ov.mem, null());
                    }
                }
            }
            for (rb, rm) in slot.retired_stream_buffers.drain(..) {
                // SAFETY: `device_wait_idle` completed above; frees retired streaming staging buffers.
                unsafe {
                    if rb != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, rb, null());
                    }
                    if rm != 0 {
                        (guard.dev_fns.free_memory)(guard.device, rm, null());
                    }
                }
            }
        }
        self.width = new_width;
        self.height = new_height;
        self.resizes_executed += 1;
        let vfx_att = self.vfx_attachments();
        if let Some(ref mut vfx) = self.gpu_vfx_pool {
            vfx.resize_and_rebind(&guard, &vfx_att)?;
        }
        if let Some(ref mut dfv) = self.decal_fog_vsm {
            dfv.rebind_attachments(
                &guard,
                self.width,
                self.height,
                self.depth_buf,
                self.depth_size,
                [
                    self.ring_slots[0].lights_upload.buf,
                    self.ring_slots[1].lights_upload.buf,
                ],
                self.ring_slots[0].lights_upload.cap_bytes as u64,
                self.pbr_atlas_view,
                self.pbr_atlas_sampler,
                self.final_rgba_buf,
                self.final_rgba_size,
            );
        }
        drop(guard);
        self.write_all_ring_descriptors()
    }

    /// Reads back ONLY the single `8`-byte `Visibility64` sample at `(px_x, px_y)` and resolves
    /// its exact instance `selection_id` (`custom_id`, or `0` on sky/miss) (`TOOL-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn pick_selection_id_at_px(&self, px_x: u32, px_y: u32) -> Result<u32, RhiError> {
        if self.width == 0 || self.height == 0 {
            return Ok(0);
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
        let byte_off = u64::from(sy * rw + sx) * 8;
        if byte_off + 8 > self.vis64_size {
            return Ok(0);
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_b, stage_m) =
            guard.create_host_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        // SAFETY: Copies 8 bytes (`1` `Visibility64` pixel) from `vis64_buf` to `stage_b` and reads `draw_tri_plus1`.
        let tri_plus1 = unsafe {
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
                size: 8,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.vis64_buf,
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
            let mut word0 = 0u32;
            let mut ptr: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(guard.device, stage_m, 0, 8, 0, addr_of_mut!(ptr))
                == VK_SUCCESS
                && !ptr.is_null()
            {
                word0 = *ptr.cast::<u32>();
                (guard.dev_fns.unmap_memory)(guard.device, stage_m);
            }
            (guard.dev_fns.destroy_buffer)(guard.device, stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, stage_m, null());
            word0
        };
        drop(guard);

        if tri_plus1 == 0 {
            return Ok(0);
        }
        let job_idx = ((tri_plus1 - 1) >> 6) as usize;
        let Some(&[inst_idx, _]) = self.meshlet_jobs_scratch.get(job_idx) else {
            return Ok(0);
        };
        Ok(self
            .last_instance_custom_ids
            .get(inst_idx as usize)
            .copied()
            .unwrap_or(0))
    }

    /// Reads back `(vis64_nonzero_pixels, hiz_mip1_floats)` from the most recent rendered frame.
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or readback synchronization fails.
    pub fn readback_vis64_and_hiz(&self) -> Result<(usize, Vec<f32>), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (vis_stage_b, vis_stage_m) =
            guard.create_host_buffer(self.vis64_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        let (hiz_stage_b, hiz_stage_m) =
            guard.create_host_buffer(self.hiz_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

        // SAFETY: Copies `vis64_buf` and `hiz_buf` to temporary host buffers, waits idle, reads, and frees them.
        unsafe {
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
                src_offset: 0,
                dst_offset: 0,
                size: self.vis64_size,
            };
            let c1 = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: self.hiz_size,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.vis64_buf,
                vis_stage_b,
                1,
                addr_of!(c0),
            );
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.hiz_buf,
                hiz_stage_b,
                1,
                addr_of!(c1),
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

            let vis_px = (self.vis64_size / 8) as usize;
            let mut vis_words = vec![[0u32; 2]; vis_px];
            let mut p0: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(
                guard.device,
                vis_stage_m,
                0,
                self.vis64_size,
                0,
                addr_of_mut!(p0),
            ) == VK_SUCCESS
                && !p0.is_null()
            {
                copy_nonoverlapping(p0.cast::<[u32; 2]>(), vis_words.as_mut_ptr(), vis_px);
                (guard.dev_fns.unmap_memory)(guard.device, vis_stage_m);
            }

            let hiz_cnt = (self.hiz_size / 4) as usize;
            let mut hiz_vals = vec![0.0f32; hiz_cnt];
            let mut p1: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(
                guard.device,
                hiz_stage_m,
                0,
                self.hiz_size,
                0,
                addr_of_mut!(p1),
            ) == VK_SUCCESS
                && !p1.is_null()
            {
                copy_nonoverlapping(p1.cast::<f32>(), hiz_vals.as_mut_ptr(), hiz_cnt);
                (guard.dev_fns.unmap_memory)(guard.device, hiz_stage_m);
            }

            (guard.dev_fns.destroy_buffer)(guard.device, vis_stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, vis_stage_m, null());
            (guard.dev_fns.destroy_buffer)(guard.device, hiz_stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, hiz_stage_m, null());

            let nonzero = vis_words.iter().filter(|w| w[0] != 0).count();
            Ok((nonzero, hiz_vals))
        }
    }

    /// Executes the full GPU `Visibility64` + Reverse-Z `Hi-Z` + Clustered PBR + Tiled UI/MSDF
    /// pipeline and optionally blits directly to `VkSwapchainKHR` or reads back `RGBA8`.
    ///
    /// # Errors
    /// Returns [`RhiError`] on device loss or command submission failure.
    pub fn render_frame(
        &mut self,
        frame: &RendererFrameDesc<'_>,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        let slot_idx = (self.frames_rendered as usize) % FRAMES_IN_FLIGHT;
        let hw_arc = Arc::clone(&self.hw);
        let mut guard = hw_arc.lock().map_err(|_| RhiError::BackendInitFailed)?;

        let prep = self.prepare_modern_frame_uploads(&mut guard, slot_idx, frame);
        self.record_visibility_and_cull_passes(&guard, &prep);
        self.record_lighting_post_and_ui_passes(&guard, &prep);
        let maybe_rgba =
            self.submit_and_present_modern_frame(&mut guard, &prep, frame.readback_rgba)?;
        drop(guard);

        self.prev_cam_eye_fov = prep.frame_uni.camera_eye_fov;
        self.prev_cam_fwd_aspect = prep.frame_uni.camera_forward_aspect;
        self.prev_cam_right_pad = [
            prep.frame_uni.camera_right_exposure[0],
            prep.frame_uni.camera_right_exposure[1],
            prep.frame_uni.camera_right_exposure[2],
            0.0,
        ];
        self.prev_cam_up_pad = [
            prep.frame_uni.camera_up_time[0],
            prep.frame_uni.camera_up_time[1],
            prep.frame_uni.camera_up_time[2],
            0.0,
        ];
        self.prev_hiz_ready = prep.meshlet_job_count > 0;
        self.frames_rendered += 1;
        Ok(maybe_rgba)
    }

    #[allow(clippy::too_many_lines)]
    fn prepare_modern_frame_uploads(
        &mut self,
        guard: &mut VulkanHardwareRuntime,
        slot_idx: usize,
        frame: &RendererFrameDesc<'_>,
    ) -> ModernFramePrep {
        if self.ring_slots[slot_idx].in_flight_timeline > 0 {
            let wait_val = self.ring_slots[slot_idx].in_flight_timeline;
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(guard.timeline_semaphore),
                p_values: addr_of!(wait_val),
            };
            // SAFETY: Waits for the previous frame that used `slot_idx` (`N - 2`) to finish before writing its upload buffers.
            unsafe {
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
                if self.ring_slots[slot_idx].query_ready {
                    if let Some(timings) =
                        resolve_slot_gpu_timings(guard, self.ring_slots[slot_idx].query_pool, true)
                    {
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
        }

        let max_meshlet_jobs = (self.ring_slots[slot_idx].jobs_upload.cap_bytes
            / size_of::<[u32; 2]>())
        .min(MAX_MODERN_MESHLET_JOBS);
        let max_proj_tris =
            ((self.proj_tris_size / GPU_PROJECTED_TRI_BYTES) as u32).clamp(1_024, 0x00FF_FFFF);
        self.gpu_instances_scratch.clear();
        self.last_instance_custom_ids.clear();
        self.meshlet_jobs_scratch.clear();
        let mut any_dynamic_moved =
            !self.pending_deform_updates.is_empty() || !self.queued_skin_jobs.is_empty();
        for inst in frame.instances.iter().take(MAX_MODERN_INSTANCES) {
            let Some(slice) = self.mesh_slices.get(inst.mesh_index as usize) else {
                continue;
            };
            if slice.meshlet_count == 0 {
                continue;
            }
            if inst.transform_3x4 != inst.prev_transform_3x4 {
                any_dynamic_moved = true;
            }
            let inst_idx = self.gpu_instances_scratch.len() as u32;
            self.last_instance_custom_ids.push(inst.custom_id);
            let n_rows = inverse_transpose_3x3_rows(inst.transform_3x4);
            self.gpu_instances_scratch.push(GpuModernInstance {
                model_row0: inst.transform_3x4[0],
                model_row1: inst.transform_3x4[1],
                model_row2: inst.transform_3x4[2],
                normal_row0: [
                    n_rows.0[0],
                    n_rows.0[1],
                    n_rows.0[2],
                    inst.material_index as f32,
                ],
                normal_row1: [n_rows.1[0], n_rows.1[1], n_rows.1[2], inst.custom_id as f32],
                normal_row2: [
                    n_rows.2[0],
                    n_rows.2[1],
                    n_rows.2[2],
                    if inst.force_opaque { 0.0 } else { 1.0 },
                ],
            });
            for mli in 0..slice.meshlet_count {
                if self.meshlet_jobs_scratch.len() >= max_meshlet_jobs {
                    break;
                }
                self.meshlet_jobs_scratch
                    .push([inst_idx, slice.first_meshlet + mli]);
            }
        }

        for tu in std::mem::take(&mut self.queued_tile_updates) {
            let _ = update_mipmapped_rgba8_atlas_tile(
                guard,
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
        for tu in std::mem::take(&mut self.queued_ui_tile_updates) {
            let _ = update_mipmapped_rgba8_atlas_tile(
                guard,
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

        // Sync updated `GpuMaterial` table into THIS idle slot (never races frame N-1).
        if self.ring_slots[slot_idx].mats_synced_gen != self.materials_generation
            && !self.cached_materials.is_empty()
        {
            self.ring_slots[slot_idx]
                .mats_upload
                .write_bytes(as_pod_bytes(&self.cached_materials));
            self.ring_slots[slot_idx].mats_synced_gen = self.materials_generation;
        }

        // Grow idle slot's deformable upload staging buffer if all queued deform updates exceed it.
        if !self.pending_deform_updates.is_empty() {
            let total_deform_bytes: usize = self
                .pending_deform_updates
                .iter()
                .map(|(_, b)| (b.len() + 15) & !15)
                .sum();
            let cur_cap = self.ring_slots[slot_idx]
                .deform_vtx_upload
                .as_ref()
                .map_or(0, |u| u.cap_bytes);
            if total_deform_bytes > cur_cap {
                let new_cap = total_deform_bytes.next_power_of_two().max(65_536);
                if let Ok(new_up) =
                    create_persistent_upload(guard, new_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
                {
                    if let Some(old_up) =
                        self.ring_slots[slot_idx].deform_vtx_upload.replace(new_up)
                    {
                        // SAFETY: Slot timeline wait completed above; old deform upload is idle.
                        unsafe {
                            if old_up.mapped_addr != 0 {
                                (guard.dev_fns.unmap_memory)(guard.device, old_up.mem);
                            }
                            if old_up.buf != 0 {
                                (guard.dev_fns.destroy_buffer)(guard.device, old_up.buf, null());
                            }
                            if old_up.mem != 0 {
                                (guard.dev_fns.free_memory)(guard.device, old_up.mem, null());
                            }
                        }
                    }
                }
            }
        }

        let (acquired_idx, present_sem, swapchain_is_bgra, fallback_present) =
            self.acquire_modern_swapchain_image(guard, slot_idx, frame.present_to_swapchain);

        let use_fsr = self.fsr_pso.is_some() && self.render_scale < 0.999;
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

        let need_cpu_copy = frame.readback_rgba || fallback_present;
        let mut frame_uni = *frame.uniforms;
        let light_cnt = frame.lights.len().min(MAX_MODERN_LIGHTS) as u32;
        let stamp_cnt = frame.surface_stamps.len().min(MAX_MODERN_STAMPS) as u32;
        let frame_low16 = (self.frames_rendered as u32) & 0xFFFF;
        frame_uni.counts_and_flags[0] = render_w;
        frame_uni.counts_and_flags[1] = render_h;
        frame_uni.counts_and_flags[2] =
            (light_cnt & 0x3FF) | ((stamp_cnt & 0x3F) << 10) | (frame_low16 << 16);
        frame_uni.counts_and_flags[3] =
            (frame_uni.counts_and_flags[3] & 0xFFFF) | ((self.atlas_tile_px & 0x7FFF) << 16);

        let meshlet_job_count = self.meshlet_jobs_scratch.len() as u32;
        let dx = frame_uni.camera_eye_fov[0] - self.prev_cam_eye_fov[0];
        let dy = frame_uni.camera_eye_fov[1] - self.prev_cam_eye_fov[1];
        let dz = frame_uni.camera_eye_fov[2] - self.prev_cam_eye_fov[2];
        let cam_same_eye = (dx * dx + dy * dy + dz * dz) <= 1e-6;
        let prev_hiz_coherent = self.prev_hiz_ready
            && !scale_changed
            && (self.two_phase_psos.is_some() || (!any_dynamic_moved && cam_same_eye))
            && (frame_uni.counts_and_flags[3] & GpuFrameUniforms::FLAG_CAMERA_CUT_RESET) == 0;
        let packed_inst_and_hiz = (self.gpu_instances_scratch.len() as u32 & 0x7FFF_FFFF)
            | if prev_hiz_coherent { 0x8000_0000 } else { 0 };
        let modern_uni = ModernGpuUniforms {
            frame: frame_uni,
            prev_cam_eye_fov: self.prev_cam_eye_fov,
            prev_cam_fwd_aspect: self.prev_cam_fwd_aspect,
            prev_cam_right_pad: self.prev_cam_right_pad,
            prev_cam_up_pad: self.prev_cam_up_pad,
            modern_counts: [
                meshlet_job_count,
                packed_inst_and_hiz,
                u32::from(swapchain_is_bgra && acquired_idx.is_some()),
                (self.atlas_mip_levels & 0xFF) | (max_proj_tris << 8),
            ],
        };

        let max_skin_verts = self.pack_modern_skin_jobs();

        let slot = &mut self.ring_slots[slot_idx];
        if !self.skin_jobs_scratch.is_empty() {
            slot.skin_jobs_upload
                .write_bytes(as_pod_bytes(&self.skin_jobs_scratch));
            slot.skin_bones_upload
                .write_bytes(as_pod_bytes(&self.skin_bones_scratch));
            self.gpu_skin_dispatches_executed += self.skin_jobs_scratch.len() as u64;
        }
        slot.uni_upload.write_bytes(as_pod_bytes(&[modern_uni]));
        slot.jobs_upload
            .write_bytes(as_pod_bytes(&self.meshlet_jobs_scratch));
        slot.inst_upload
            .write_bytes(as_pod_bytes(&self.gpu_instances_scratch));
        slot.lights_upload.write_bytes(as_pod_bytes(
            &frame.lights[..frame.lights.len().min(MAX_MODERN_LIGHTS)],
        ));
        slot.stamps_upload.write_bytes(as_pod_bytes(
            &frame.surface_stamps[..frame.surface_stamps.len().min(MAX_MODERN_STAMPS)],
        ));

        let q_cnt = frame.ui_quad_count.min(MAX_MODERN_UI_QUADS as u32);
        let g_cnt = frame.ui_glyph_count.min(MAX_MODERN_UI_GLYPHS as u32);
        let sprite_tile_div16 = (self.atlas_tile_px / 16).clamp(1, 64);
        let mut packed_quad_word = (q_cnt & 0x00FF_FFFF) | ((sprite_tile_div16 & 0x7F) << 24);
        if swapchain_is_bgra && acquired_idx.is_some() {
            packed_quad_word |= 0x8000_0000;
        }
        let ui_uni_words = [self.width, self.height, packed_quad_word, g_cnt];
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
        slot.ui_u_upload.write_bytes(as_pod_bytes(&ui_uni_words));
        slot.fsr_uni_upload
            .write_bytes(as_pod_bytes(&fsr_uni_words));
        slot.ui_q_upload.write_bytes(frame.ui_quads_bytes);
        slot.ui_g_upload.write_bytes(frame.ui_glyphs_bytes);

        if let Some(ref ov) = frame.overlay_rgba {
            let required_px_bytes = (ov.width as usize)
                .saturating_mul(ov.height as usize)
                .saturating_mul(4);
            let max_px_bytes = slot.overlay_upload.cap_bytes.saturating_sub(32);
            let mut hdr = [
                ov.width,
                ov.height,
                ov.dst_rect[0],
                ov.dst_rect[1],
                ov.dst_rect[2],
                ov.dst_rect[3],
                u32::from(ov.letterbox_bars),
                0u32,
            ];
            let copy_len = ov.rgba8.len().min(max_px_bytes);
            if required_px_bytes == 0 || copy_len < required_px_bytes {
                hdr[0] = 0;
                hdr[6] = 0;
            }
            let hdr_bytes = as_pod_bytes(&hdr);
            slot.overlay_upload.write_bytes(hdr_bytes);
            if hdr[0] > 0 && copy_len > 0 && slot.overlay_upload.mapped_addr != 0 {
                // SAFETY: Writes overlay pixel payload at byte offset 32 within `slot.overlay_upload.cap_bytes`.
                unsafe {
                    copy_nonoverlapping(
                        ov.rgba8.as_ptr(),
                        (slot.overlay_upload.mapped_addr + 32) as *mut u8,
                        copy_len,
                    );
                }
            }
        } else {
            slot.overlay_upload.write_bytes(&[0u8; 32]);
        }

        let has_ui_or_overlay = q_cnt > 0 || g_cnt > 0 || frame.overlay_rgba.is_some();
        self.timeline_seq = self
            .timeline_seq
            .max(guard.last_signaled_timeline)
            .saturating_add(1);
        let sig_val = self.timeline_seq;
        guard.last_signaled_timeline = sig_val;
        slot.in_flight_timeline = sig_val;

        ModernFramePrep {
            slot_idx,
            sig_val,
            acquired_idx,
            present_sem,
            swapchain_is_bgra,
            fallback_present,
            use_fsr,
            render_w,
            render_h,
            need_cpu_copy,
            frame_uni,
            meshlet_job_count,
            prev_hiz_coherent,
            max_skin_verts,
            has_ui_or_overlay,
            raw_light_count: frame.lights.len() as u32,
        }
    }

    fn acquire_modern_swapchain_image(
        &self,
        guard: &VulkanHardwareRuntime,
        slot_idx: usize,
        present_to_swapchain: bool,
    ) -> (Option<u32>, u64, bool, bool) {
        let mut acquired_idx: Option<u32> = None;
        let mut present_sem = 0u64;
        let mut swapchain_is_bgra = false;
        let mut fallback_present = false;
        if present_to_swapchain {
            if let (Some(sc), Some(acq_fn)) = (
                guard.swapchain.as_ref(),
                guard.dev_fns.acquire_next_image_khr,
            ) {
                swapchain_is_bgra = (44..=50).contains(&sc.image_format);
                if sc.extent.width == self.width && sc.extent.height == self.height {
                    let mut img_idx = 0u32;
                    let acquire_sem = self.ring_slots[slot_idx].image_available_sem;
                    // SAFETY: Acquires next swapchain image signaling per-slot GPU binary semaphore
                    // `acquire_sem` instead of stalling CPU via `vkWaitForFences`.
                    let ar = unsafe {
                        acq_fn(
                            guard.device,
                            sc.swapchain,
                            1_000_000_000,
                            acquire_sem,
                            0,
                            addr_of_mut!(img_idx),
                        )
                    };
                    if ar == VK_SUCCESS || ar == VK_SUBOPTIMAL_KHR {
                        if ar == VK_SUBOPTIMAL_KHR {
                            sc.mark_out_of_date();
                        }
                        acquired_idx = Some(img_idx);
                        present_sem = sc.next_present_semaphore();
                    } else if ar == VK_ERROR_OUT_OF_DATE_KHR {
                        sc.mark_out_of_date();
                    }
                } else {
                    fallback_present = true;
                }
            }
        }
        (
            acquired_idx,
            present_sem,
            swapchain_is_bgra,
            fallback_present,
        )
    }

    fn pack_modern_skin_jobs(&mut self) -> u32 {
        self.skin_jobs_scratch.clear();
        self.skin_bones_scratch.clear();
        let mut max_skin_verts = 0u32;
        if self.skin_pso.is_some() && !self.queued_skin_jobs.is_empty() {
            let max_jobs = 64usize;
            let max_bones = 1_024usize;
            for (mesh_idx, bones) in std::mem::take(&mut self.queued_skin_jobs) {
                if self.skin_jobs_scratch.len() >= max_jobs
                    || self.skin_bones_scratch.len() + bones.len() > max_bones
                {
                    break;
                }
                if let (Some(&(first_bv, v_cnt)), Some(slice)) = (
                    self.mesh_skin_ranges.get(&mesh_idx),
                    self.mesh_slices.get(mesh_idx),
                ) {
                    let first_bone = self.skin_bones_scratch.len() as u32;
                    self.skin_bones_scratch.extend_from_slice(&bones);
                    max_skin_verts = max_skin_verts.max(v_cnt);
                    self.skin_jobs_scratch.push(GpuModernSkinBatchJob {
                        first_bind_vert: first_bv,
                        vertex_count: v_cnt,
                        first_bone,
                        bone_count: bones.len() as u32,
                        first_packed_vert: slice.first_vertex,
                        first_deform_vert: 0,
                        job_count: 0,
                        pad0: 0,
                    });
                }
            }
            let jc = self.skin_jobs_scratch.len() as u32;
            for j in &mut self.skin_jobs_scratch {
                j.job_count = jc;
            }
        }
        max_skin_verts
    }

    #[allow(clippy::too_many_lines)]
    fn record_visibility_and_cull_passes(
        &mut self,
        guard: &VulkanHardwareRuntime,
        prep: &ModernFramePrep,
    ) {
        let slot = &mut self.ring_slots[prep.slot_idx];
        let rw_barrier = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };

        // SAFETY: Begins command buffer for `slot`, updates output descriptor, records geometry
        // streaming/skinning transfers, and dispatches tile-clear + visibility/Hi-Z culling passes.
        unsafe {
            let shade_out_bi = VkDescriptorBufferInfo {
                buffer: if prep.use_fsr {
                    self.scaled_rgba_buf
                } else {
                    self.final_rgba_buf
                },
                offset: 0,
                range: self.final_rgba_size,
            };
            let shade_out_write = VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.modern_set,
                dst_binding: 12,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(shade_out_bi),
                p_texel_buffer_view: null(),
            };
            (guard.dev_fns.update_descriptor_sets)(
                guard.device,
                1,
                addr_of!(shade_out_write),
                0,
                null(),
            );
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

            if !self.queued_mesh_streams.is_empty() {
                for ms in self.queued_mesh_streams.drain(..) {
                    if ms.c_vtx.size > 0 {
                        (guard.dev_fns.cmd_copy_buffer)(
                            slot.cmd_buf,
                            ms.stage_buf,
                            self.verts_buf,
                            1,
                            addr_of!(ms.c_vtx),
                        );
                    }
                    if ms.c_idx.size > 0 {
                        (guard.dev_fns.cmd_copy_buffer)(
                            slot.cmd_buf,
                            ms.stage_buf,
                            self.indices_buf,
                            1,
                            addr_of!(ms.c_idx),
                        );
                    }
                    if ms.c_ml.size > 0 {
                        (guard.dev_fns.cmd_copy_buffer)(
                            slot.cmd_buf,
                            ms.stage_buf,
                            self.meshlets_buf,
                            1,
                            addr_of!(ms.c_ml),
                        );
                    }
                    slot.retired_stream_buffers
                        .push((ms.stage_buf, ms.stage_mem));
                    self.mesh_streams_executed += 1;
                }
                let stream_b = VkMemoryBarrier {
                    s_type: STYPE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(stream_b).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            if !self.pending_deform_updates.is_empty() {
                if let Some(ref def_up) = slot.deform_vtx_upload {
                    let mut copy_regions = Vec::with_capacity(self.pending_deform_updates.len());
                    let mut cursor = 0usize;
                    for (first_v, bytes) in self.pending_deform_updates.drain(..) {
                        let aligned_off = (cursor + 15) & !15;
                        if aligned_off >= def_up.cap_bytes {
                            break;
                        }
                        let copy_sz = bytes.len().min(def_up.cap_bytes - aligned_off);
                        if copy_sz == 0 {
                            continue;
                        }
                        def_up.write_at(aligned_off, &bytes[..copy_sz]);
                        copy_regions.push(VkBufferCopy {
                            src_offset: aligned_off as u64,
                            dst_offset: u64::from(first_v) * (size_of::<GpuModernVertex>() as u64),
                            size: copy_sz as u64,
                        });
                        cursor = aligned_off + copy_sz;
                    }
                    if !copy_regions.is_empty() {
                        (guard.dev_fns.cmd_copy_buffer)(
                            slot.cmd_buf,
                            def_up.buf,
                            self.verts_buf,
                            copy_regions.len() as u32,
                            copy_regions.as_ptr(),
                        );
                        let mem_b = VkMemoryBarrier {
                            s_type: STYPE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        };
                        (guard.dev_fns.cmd_pipeline_barrier)(
                            slot.cmd_buf,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0,
                            1,
                            addr_of!(mem_b).cast::<c_void>(),
                            0,
                            null(),
                            0,
                            null(),
                        );
                    }
                } else {
                    self.pending_deform_updates.clear();
                }
            }

            if !self.skin_jobs_scratch.is_empty() && prep.max_skin_verts > 0 && slot.skin_set != 0 {
                if let Some(ref skin_pso) = self.skin_pso {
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
                        addr_of!(slot.skin_set),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(
                        slot.cmd_buf,
                        prep.max_skin_verts.div_ceil(64),
                        self.skin_jobs_scratch.len() as u32,
                        1,
                    );
                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(rw_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                }
            }

            let tiles_x = prep.render_w.div_ceil(16);
            let tiles_y = prep.render_h.div_ceil(16);
            let num_tiles = tiles_x * tiles_y;

            // Pass 0: Clear `16x16` per-tile triangle bin & `Hi-Z` occlusion counters (`O(tiles)`)
            (guard.dev_fns.cmd_bind_pipeline)(
                slot.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.clear_pso.pipeline,
            );
            (guard.dev_fns.cmd_bind_descriptor_sets)(
                slot.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.clear_pso.pipe_layout,
                0,
                1,
                addr_of!(slot.modern_set),
                0,
                null(),
            );
            (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, (num_tiles + 5).div_ceil(256), 1, 1);

            (guard.dev_fns.cmd_pipeline_barrier)(
                slot.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(rw_barrier).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );
        }

        let tiles_x = prep.render_w.div_ceil(16);
        let tiles_y = prep.render_h.div_ceil(16);
        let num_tiles = tiles_x * tiles_y;
        let hiz_gx = (prep.render_w.max(2) >> 1).div_ceil(8);
        let hiz_gy = (prep.render_h.max(2) >> 1).div_ceil(8);
        if self.two_phase_psos.is_some() {
            self.record_two_phase_visibility_passes(
                guard,
                prep,
                (tiles_x, tiles_y, num_tiles),
                (hiz_gx, hiz_gy),
                &rw_barrier,
            );
        } else {
            self.record_single_phase_visibility_passes(
                guard,
                prep,
                (tiles_x, tiles_y),
                (hiz_gx, hiz_gy),
                &rw_barrier,
            );
        }

        let slot = &self.ring_slots[prep.slot_idx];
        // SAFETY: Records post-Hi-Z timestamp and compute barrier before shading pass.
        unsafe {
            if slot.query_pool != 0 {
                (guard.dev_fns.cmd_write_timestamp)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    slot.query_pool,
                    2,
                );
            }
            (guard.dev_fns.cmd_pipeline_barrier)(
                slot.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(rw_barrier).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn record_two_phase_visibility_passes(
        &mut self,
        guard: &VulkanHardwareRuntime,
        prep: &ModernFramePrep,
        tile_grid: (u32, u32, u32),
        hiz_grid: (u32, u32),
        rw_barrier: &VkMemoryBarrier,
    ) {
        let Some(ref tp) = self.two_phase_psos else {
            return;
        };
        let (tiles_x, tiles_y, num_tiles) = tile_grid;
        let (hiz_gx, hiz_gy) = hiz_grid;
        let slot = &self.ring_slots[prep.slot_idx];
        let indirect_barrier = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_INDIRECT_COMMAND_READ_BIT
                | VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT,
        };

        // SAFETY: Records Two-Phase occlusion culling, indirect meshlet binning, Visibility64
        // rasterization, and Hi-Z mip construction on `slot.cmd_buf` with `modern_set` bound.
        unsafe {
            if prep.meshlet_job_count > 0 {
                // Stage 1A: Classify meshlets into Phase 1 visible (@0) & Phase 2 candidate (@16) queues
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    tp[0].pipeline,
                );
                (guard.dev_fns.cmd_dispatch)(
                    slot.cmd_buf,
                    prep.meshlet_job_count.div_ceil(64),
                    1,
                    1,
                );
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(indirect_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                // Stage 1B: Hardware `vkCmdDispatchIndirect` bins ONLY Phase 1 surviving meshlets
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    tp[1].pipeline,
                );
                (guard.dev_fns.cmd_dispatch_indirect)(slot.cmd_buf, self.indirect_buf, 0);
                self.indirect_dispatches_executed += 1;
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(*rw_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            // Stage 1C: Rasterize Phase 1 `Visibility64` + Reverse-Z depth
            (guard.dev_fns.cmd_bind_pipeline)(
                slot.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.vis64_pso.pipeline,
            );
            (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, tiles_x, tiles_y, 1);
            let run_phase2 = prep.meshlet_job_count > 0 && prep.prev_hiz_coherent;
            if slot.query_pool != 0 && !run_phase2 {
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
                addr_of!(*rw_barrier).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            // Stage 1D: Build current-frame `gHiZMip1` from Phase 1 occluders
            (guard.dev_fns.cmd_bind_pipeline)(
                slot.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.hiz_pso.pipeline,
            );
            (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, hiz_gx, hiz_gy, 1);

            if run_phase2 {
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(*rw_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
                // Stage 2A: Reset per-tile counts while preserving telemetry & `subTriId` cursor
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    tp[2].pipeline,
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, (num_tiles + 1).div_ceil(256), 1, 1);
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(indirect_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                // Stage 2B: `vkCmdDispatchIndirect` re-tests temporal-occluded candidates against current `gHiZMip1`
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    tp[3].pipeline,
                );
                (guard.dev_fns.cmd_dispatch_indirect)(slot.cmd_buf, self.indirect_buf, 16);
                self.indirect_dispatches_executed += 1;
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(*rw_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                // Stage 2C: Merge disoccluded Phase 2 triangles into `gBestDepthBits` + `gVis64Buffer`
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    tp[4].pipeline,
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, tiles_x, tiles_y, 1);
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
                    addr_of!(*rw_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                // Stage 2D: Refresh `gHiZMip1` with disoccluded geometry
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.hiz_pso.pipeline,
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, hiz_gx, hiz_gy, 1);
            }
        }
    }

    fn record_single_phase_visibility_passes(
        &self,
        guard: &VulkanHardwareRuntime,
        prep: &ModernFramePrep,
        tile_grid: (u32, u32),
        hiz_grid: (u32, u32),
        rw_barrier: &VkMemoryBarrier,
    ) {
        let (tiles_x, tiles_y) = tile_grid;
        let (hiz_gx, hiz_gy) = hiz_grid;
        let slot = &self.ring_slots[prep.slot_idx];
        // SAFETY: Records single-phase meshlet culling, Visibility64 rasterization, and Hi-Z mip
        // build on `slot.cmd_buf` with `modern_set` already bound.
        unsafe {
            if prep.meshlet_job_count > 0 {
                // Pass 1: GPU 64-tri Meshlet Frustum/Hi-Z Culling + Near-Plane Clip + `16x16` Tile Binning
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.depth_pso.pipeline,
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, prep.meshlet_job_count, 1, 1);

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(*rw_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            // Pass 2: `[numthreads(16, 16, 1)]` LDS SIMT tile `Visibility64` + Reverse-Z rasterizer (`0` global depth atomics!)
            (guard.dev_fns.cmd_bind_pipeline)(
                slot.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.vis64_pso.pipeline,
            );
            (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, tiles_x, tiles_y, 1);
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
                addr_of!(*rw_barrier).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            // Pass 3: Reverse-Z `Hi-Z` mip builder
            (guard.dev_fns.cmd_bind_pipeline)(
                slot.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.hiz_pso.pipeline,
            );
            (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, hiz_gx, hiz_gy, 1);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn record_lighting_post_and_ui_passes(
        &mut self,
        guard: &VulkanHardwareRuntime,
        prep: &ModernFramePrep,
    ) {
        let slot = &self.ring_slots[prep.slot_idx];
        let rw_barrier = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        let buf_to_transfer = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
        };

        // SAFETY: Records PBR shade, optional FSR upscaler, decals/fog/VSM, GPU VFX, tiled UI/MSDF,
        // optional readback copy, swapchain blit, final timestamp, and closes `slot.cmd_buf`.
        unsafe {
            // Pass 4: Full `Visibility64` PBR + Contact Shadows + Fog + AgX shade pass
            (guard.dev_fns.cmd_bind_pipeline)(
                slot.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.shade_pso.pipeline,
            );
            (guard.dev_fns.cmd_dispatch)(
                slot.cmd_buf,
                prep.render_w.div_ceil(8),
                prep.render_h.div_ceil(8),
                1,
            );
            if prep.use_fsr {
                if let Some(ref fsr_pso) = self.fsr_pso {
                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot.cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(rw_barrier).cast::<c_void>(),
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
                        addr_of!(slot.fsr_set),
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

            if let Some(ref mut dfv) = self.decal_fog_vsm {
                dfv.record_post_shade_passes(
                    guard,
                    slot.cmd_buf,
                    prep.slot_idx,
                    &prep.frame_uni,
                    prep.raw_light_count,
                    self.atlas_tile_px,
                    prep.swapchain_is_bgra && prep.acquired_idx.is_some(),
                    self.frames_rendered as u32,
                );
            }

            if let Some(ref mut vfx) = self.gpu_vfx_pool {
                vfx.record_frame_dispatches(
                    guard,
                    slot.cmd_buf,
                    prep.slot_idx,
                    &VfxFrameDispatchCtx {
                        uniforms: &prep.frame_uni,
                        out_width: self.width,
                        out_height: self.height,
                        depth_width: prep.render_w,
                        depth_height: prep.render_h,
                        has_valid_scene_depth: prep.meshlet_job_count > 0,
                        swap_bgra: prep.swapchain_is_bgra && prep.acquired_idx.is_some(),
                        frame_idx: self.frames_rendered as u32,
                    },
                );
            }

            if prep.has_ui_or_overlay {
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(rw_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                let ui_gx = self.width.div_ceil(16);
                let ui_gy = self.height.div_ceil(16);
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
                    addr_of!(slot.ui_set),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, (ui_gx * ui_gy).div_ceil(64), 1, 1);

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(rw_barrier).cast::<c_void>(),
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
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, ui_gx, ui_gy, 1);
            }

            if prep.need_cpu_copy {
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    1,
                    addr_of!(buf_to_transfer).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
                let copy = VkBufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.final_rgba_size,
                };
                (guard.dev_fns.cmd_copy_buffer)(
                    slot.cmd_buf,
                    self.final_rgba_buf,
                    self.readback_stage_buf,
                    1,
                    addr_of!(copy),
                );
            }

            if let Some(img_idx) = prep.acquired_idx {
                if let Some(sc) = guard.swapchain.as_ref() {
                    if let Some(&sc_img) = sc.images.get(img_idx as usize) {
                        let range = VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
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
        }
    }

    #[allow(clippy::too_many_lines)]
    fn submit_and_present_modern_frame(
        &mut self,
        guard: &mut VulkanHardwareRuntime,
        prep: &ModernFramePrep,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        let pixel_count = self.width * self.height;
        let mut out_words = if prep.need_cpu_copy {
            vec![0u32; pixel_count as usize]
        } else {
            Vec::new()
        };
        let mut sync_timings = None;
        let slot = &self.ring_slots[prep.slot_idx];

        // SAFETY: Submits the recorded command buffer with timeline synchronization, presents
        // swapchain image when acquired, and optionally reads back `readback_stage_mem`.
        let submit_status = unsafe {
            let prev_tl = self.last_submitted_timeline;
            let mut wait_sems = [0u64; 2];
            let mut wait_vals = [0u64; 2];
            let mut wait_stages = [0u32; 2];
            let mut wait_cnt = 0usize;
            if prev_tl > 0 {
                wait_sems[wait_cnt] = guard.timeline_semaphore;
                wait_vals[wait_cnt] = prev_tl;
                wait_stages[wait_cnt] =
                    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                wait_cnt += 1;
            }
            if prep.acquired_idx.is_some() && slot.image_available_sem != 0 {
                wait_sems[wait_cnt] = slot.image_available_sem;
                wait_vals[wait_cnt] = 0;
                wait_stages[wait_cnt] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                wait_cnt += 1;
            }
            let sig_sems = [guard.timeline_semaphore, prep.present_sem];
            let sig_vals = [prep.sig_val, 0u64];
            let sig_cnt = if prep.acquired_idx.is_some() {
                2u32
            } else {
                1u32
            };
            let tl_submit = VkTimelineSemaphoreSubmitInfo {
                s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_value_count: wait_cnt as u32,
                p_wait_semaphore_values: if wait_cnt > 0 {
                    wait_vals.as_ptr()
                } else {
                    null()
                },
                signal_semaphore_value_count: sig_cnt,
                p_signal_semaphore_values: sig_vals.as_ptr(),
            };
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: addr_of!(tl_submit).cast::<c_void>(),
                wait_semaphore_count: wait_cnt as u32,
                p_wait_semaphores: if wait_cnt > 0 {
                    wait_sems.as_ptr()
                } else {
                    null()
                },
                p_wait_dst_stage_mask: if wait_cnt > 0 {
                    wait_stages.as_ptr()
                } else {
                    null()
                },
                command_buffer_count: 1,
                p_command_buffers: addr_of!(slot.cmd_buf),
                signal_semaphore_count: sig_cnt,
                p_signal_semaphores: sig_sems.as_ptr(),
            };
            let sr = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
            if sr == VK_SUCCESS {
                self.last_submitted_timeline = prep.sig_val;
            }

            if let (Some(idx), Some(sc_ref), Some(pres_fn)) = (
                prep.acquired_idx,
                guard.swapchain.as_ref(),
                guard.dev_fns.queue_present_khr,
            ) {
                let pi = VkPresentInfoKHR {
                    s_type: STYPE_PRESENT_INFO_KHR,
                    p_next: null(),
                    wait_semaphore_count: 1,
                    p_wait_semaphores: addr_of!(prep.present_sem),
                    swapchain_count: 1,
                    p_swapchains: addr_of!(sc_ref.swapchain),
                    p_image_indices: addr_of!(idx),
                    p_results: null_mut(),
                };
                let pr = pres_fn(guard.queue, addr_of!(pi));
                if pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR {
                    sc_ref.mark_out_of_date();
                } else if pr == VK_ERROR_DEVICE_LOST {
                    return Err(RhiError::DeviceLost);
                }
            }

            if prep.need_cpu_copy {
                let wait = VkSemaphoreWaitInfo {
                    s_type: STYPE_SEMAPHORE_WAIT_INFO,
                    p_next: null(),
                    flags: 0,
                    semaphore_count: 1,
                    p_semaphores: addr_of!(guard.timeline_semaphore),
                    p_values: addr_of!(prep.sig_val),
                };
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
                if slot.query_pool != 0 && sr == VK_SUCCESS {
                    sync_timings = resolve_slot_gpu_timings(guard, slot.query_pool, true);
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
        self.ring_slots[prep.slot_idx].query_ready = submit_status == VK_SUCCESS
            && !prep.need_cpu_copy
            && self.ring_slots[prep.slot_idx].query_pool != 0;

        if submit_status == VK_ERROR_DEVICE_LOST {
            return Err(RhiError::DeviceLost);
        }
        if submit_status != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }

        let maybe_rgba = if prep.need_cpu_copy {
            let mut rgba8 = Vec::with_capacity(out_words.len() * 4);
            for px in out_words {
                let b = px.to_le_bytes();
                if prep.swapchain_is_bgra && prep.acquired_idx.is_some() {
                    rgba8.extend_from_slice(&[b[2], b[1], b[0], b[3]]);
                } else {
                    rgba8.extend_from_slice(&b);
                }
            }
            if prep.fallback_present {
                let next_tl = guard.last_signaled_timeline + 1;
                let _ = guard.present_rgba8_frame(self.width, self.height, &rgba8, next_tl);
            }
            readback_rgba.then_some(rgba8)
        } else {
            None
        };
        Ok(maybe_rgba)
    }
}

impl Drop for VulkanModernRasterPipeline {
    #[allow(clippy::too_many_lines)]
    fn drop(&mut self) {
        let Ok(guard) = self.hw.lock() else {
            return;
        };
        // SAFETY: Synchronizes GPU once at teardown and frees all ring slots, PSOs, atlases, and VRAM buffers.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            for slot in &self.ring_slots {
                for up in [
                    Some(&slot.uni_upload),
                    Some(&slot.jobs_upload),
                    Some(&slot.inst_upload),
                    Some(&slot.mats_upload),
                    Some(&slot.lights_upload),
                    Some(&slot.stamps_upload),
                    Some(&slot.ui_u_upload),
                    Some(&slot.fsr_uni_upload),
                    Some(&slot.ui_q_upload),
                    Some(&slot.ui_g_upload),
                    Some(&slot.overlay_upload),
                    Some(&slot.tile_upload),
                    Some(&slot.skin_jobs_upload),
                    Some(&slot.skin_bones_upload),
                    slot.deform_vtx_upload.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    if up.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, up.mem);
                    }
                    (guard.dev_fns.destroy_buffer)(guard.device, up.buf, null());
                    (guard.dev_fns.free_memory)(guard.device, up.mem, null());
                }
                if slot.image_available_sem != 0 {
                    (guard.dev_fns.destroy_semaphore)(
                        guard.device,
                        slot.image_available_sem,
                        null(),
                    );
                }
                if slot.desc_pool != 0 {
                    (guard.dev_fns.destroy_descriptor_pool)(guard.device, slot.desc_pool, null());
                }
                if slot.query_pool != 0 {
                    (guard.dev_fns.destroy_query_pool)(guard.device, slot.query_pool, null());
                }
                if slot.cmd_pool != 0 {
                    (guard.dev_fns.destroy_command_pool)(guard.device, slot.cmd_pool, null());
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
            }
            {
                let up = &self.skin_bind_upload;
                if up.mapped_addr != 0 {
                    (guard.dev_fns.unmap_memory)(guard.device, up.mem);
                }
                (guard.dev_fns.destroy_buffer)(guard.device, up.buf, null());
                (guard.dev_fns.free_memory)(guard.device, up.mem, null());
            }

            if self.fsr_dsl != 0 {
                (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, self.fsr_dsl, null());
            }

            if let Some(ref mut vfx) = self.gpu_vfx_pool {
                vfx.destroy(&guard);
            }
            if let Some(ref mut dfv) = self.decal_fog_vsm {
                dfv.destroy(&guard);
            }
            if let Some(ref tp) = self.two_phase_psos {
                for pso in tp {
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
            }
            for opt_pso in [self.skin_pso.as_ref(), self.fsr_pso.as_ref()]
                .into_iter()
                .flatten()
            {
                if opt_pso.pipeline != 0 {
                    (guard.dev_fns.destroy_pipeline)(guard.device, opt_pso.pipeline, null());
                }
                if opt_pso.pipe_layout != 0 {
                    (guard.dev_fns.destroy_pipeline_layout)(
                        guard.device,
                        opt_pso.pipe_layout,
                        null(),
                    );
                }
                if opt_pso.dsl != 0 {
                    (guard.dev_fns.destroy_descriptor_set_layout)(
                        guard.device,
                        opt_pso.dsl,
                        null(),
                    );
                }
                if opt_pso.shader_mod != 0 {
                    (guard.dev_fns.destroy_shader_module)(guard.device, opt_pso.shader_mod, null());
                }
            }

            for pso in [
                &self.clear_pso,
                &self.depth_pso,
                &self.vis64_pso,
                &self.hiz_pso,
                &self.shade_pso,
                &self.ui_bin_pso,
                &self.ui_pso,
            ] {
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
                    self.msdf_atlas_sampler,
                    self.msdf_atlas_view,
                    self.msdf_atlas_img,
                    self.msdf_atlas_mem,
                ),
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
                (self.indices_buf, self.indices_mem),
                (self.meshlets_buf, self.meshlets_mem),
                (self.depth_buf, self.depth_mem),
                (self.vis64_buf, self.vis64_mem),
                (self.hiz_buf, self.hiz_mem),
                (self.proj_tris_buf, self.proj_tris_mem),
                (self.modern_tile_bins_buf, self.modern_tile_bins_mem),
                (self.indirect_buf, self.indirect_mem),
                (self.ui_bins_buf, self.ui_bins_mem),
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
        }
    }
}
