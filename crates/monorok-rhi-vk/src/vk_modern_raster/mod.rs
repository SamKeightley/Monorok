//! Vulkan 1.3 Hardware `Modern`-Tier GPU Compute `Visibility64` + Reverse-Z `Hi-Z` + Clustered
//! Cook-Torrance GGX PBR + Tiled UI/Sprite/MSDF + Zero-Copy `VkSwapchainKHR` Pipeline
//! (`VulkanModernRasterPipeline`, `SPEC.md REN-001, REN-005, REN-M01..M05`).
//!
//! Requires **zero** ray-tracing extensions (`VK_KHR_acceleration_structure` / `VK_KHR_ray_query`
//! free), providing full GPU-accelerated `DEVICE_LOCAL` rendering on non-RT Vulkan 1.3 GPUs and
//! explicit `Modern` tier configurations.

use std::ffi::c_void;

mod frame;
mod pipelines;
mod post;
mod resources;

use std::mem::size_of;
use std::ptr::{addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{GpuFrameTimings, GpuFrameUniforms, GpuMaterial, RhiError};

use crate::vk_common::CachedComputePso;
use crate::vk_gpu_vfx::VulkanGpuVfxPool;
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkCommandPool, VkDescriptorPool, VkDescriptorSet,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDeviceMemory, VkImage, VkImageView,
    VkQueryPool, VkSampler, VkSemaphore, VulkanHardwareRuntime, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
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

pub(super) const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
pub(super) const VK_SUBOPTIMAL_KHR: i32 = 1_000_001_003;

pub(super) const MAX_MODERN_INSTANCES: usize = 8_192;
pub(super) const MAX_MODERN_MESHLET_JOBS: usize = 65_535;
pub(super) const MODERN_INDIRECT_QUEUE_WORDS: u64 = 16 + 2 * 65_536;
pub(super) const MAX_MODERN_PROJ_TRIS: u64 = 262_144;
pub(super) const MAX_MODERN_LIGHTS: usize = 256;
pub(super) const MAX_MODERN_STAMPS: usize = 64;
pub(super) const MAX_MODERN_UI_QUADS: usize = 4_096;
pub(super) const MAX_MODERN_UI_GLYPHS: usize = 16_384;
pub(super) const MAX_MODERN_OVERLAY_BYTES: usize = 32 + 1_920 * 1_080 * 4;
pub(super) const MODERN_MAX_TILE_TRIS: u64 = 512;
pub(super) const MODERN_MAX_OVERFLOW_TRIS: u64 = 16_384;
pub(super) const GPU_PROJECTED_TRI_BYTES: u64 = 80;
pub(super) const MODERN_MESHLET_MAX_TRIS: usize = 64;

pub(super) fn modern_tile_bins_byte_size(width: u32, height: u32) -> u64 {
    let num_tiles = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    ((num_tiles + 16) + num_tiles * MODERN_MAX_TILE_TRIS + MODERN_MAX_OVERFLOW_TRIS) * 4
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct ModernGpuUniforms {
    pub(super) frame: GpuFrameUniforms,
    pub(super) prev_cam_eye_fov: [f32; 4],
    pub(super) prev_cam_fwd_aspect: [f32; 4],
    pub(super) prev_cam_right_pad: [f32; 4],
    pub(super) prev_cam_up_pad: [f32; 4],
    pub(super) modern_counts: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct GpuModernSkinBatchJob {
    pub(super) first_bind_vert: u32,
    pub(super) vertex_count: u32,
    pub(super) first_bone: u32,
    pub(super) bone_count: u32,
    pub(super) first_packed_vert: u32,
    pub(super) first_deform_vert: u32,
    pub(super) job_count: u32,
    pub(super) pad0: u32,
}
const _: () = assert!(size_of::<GpuModernSkinBatchJob>() == 32);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct GpuModernVertex {
    pub(super) position: [f32; 3],
    pub(super) u: f32,
    pub(super) normal: [f32; 3],
    pub(super) v: f32,
}
const _: () = assert!(size_of::<GpuModernVertex>() == 32);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct GpuModernMeshlet {
    pub(super) bound_sphere: [f32; 4],
    pub(super) first_index: u32,
    pub(super) tri_count: u32,
    pub(super) is_deformable: u32,
    pub(super) pad0: u32,
}
const _: () = assert!(size_of::<GpuModernMeshlet>() == 32);

pub(super) fn build_meshlets_into(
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
pub(super) struct GpuModernInstance {
    pub(super) model_row0: [f32; 4],
    pub(super) model_row1: [f32; 4],
    pub(super) model_row2: [f32; 4],
    pub(super) normal_row0: [f32; 4],
    pub(super) normal_row1: [f32; 4],
    pub(super) normal_row2: [f32; 4],
}
const _: () = assert!(size_of::<GpuModernInstance>() == 96);

#[derive(Clone)]
pub(super) struct ModernMeshSlice {
    pub(super) first_vertex: u32,
    pub(super) vertex_count: u32,
    pub(super) first_meshlet: u32,
    pub(super) meshlet_count: u32,
    pub(super) deformable: bool,
    pub(super) uvs: Vec<[f32; 2]>,
}

pub(super) struct PersistentUploadBuf {
    pub(super) buf: VkBuffer,
    pub(super) mem: VkDeviceMemory,
    pub(super) mapped_addr: usize,
    pub(super) cap_bytes: usize,
}

impl PersistentUploadBuf {
    pub(super) fn write_bytes(&self, src: &[u8]) {
        self.write_at(0, src);
    }

    pub(super) fn write_at(&self, byte_offset: usize, src: &[u8]) {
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

pub(super) struct ModernRingSlot {
    pub(super) cmd_pool: VkCommandPool,
    pub(super) cmd_buf: VkCommandBuffer,
    pub(super) desc_pool: VkDescriptorPool,
    pub(super) modern_set: VkDescriptorSet,
    pub(super) ui_set: VkDescriptorSet,
    pub(super) skin_set: VkDescriptorSet,
    pub(super) fsr_set: VkDescriptorSet,
    pub(super) uni_upload: PersistentUploadBuf,
    pub(super) jobs_upload: PersistentUploadBuf,
    pub(super) inst_upload: PersistentUploadBuf,
    pub(super) mats_upload: PersistentUploadBuf,
    pub(super) mats_synced_gen: u64,
    pub(super) lights_upload: PersistentUploadBuf,
    pub(super) stamps_upload: PersistentUploadBuf,
    pub(super) ui_u_upload: PersistentUploadBuf,
    pub(super) fsr_uni_upload: PersistentUploadBuf,
    pub(super) ui_q_upload: PersistentUploadBuf,
    pub(super) ui_g_upload: PersistentUploadBuf,
    pub(super) overlay_upload: PersistentUploadBuf,
    pub(super) tile_upload: PersistentUploadBuf,
    pub(super) skin_jobs_upload: PersistentUploadBuf,
    pub(super) skin_bones_upload: PersistentUploadBuf,
    pub(super) deform_vtx_upload: Option<PersistentUploadBuf>,
    pub(super) retired_stream_buffers: Vec<(VkBuffer, VkDeviceMemory)>,
    pub(super) image_available_sem: VkSemaphore,
    pub(super) query_pool: VkQueryPool,
    pub(super) query_ready: bool,
    pub(super) in_flight_timeline: u64,
}

pub(super) struct QueuedTileUpdate {
    pub(super) tile_index: u32,
    pub(super) src_w: u32,
    pub(super) src_h: u32,
    pub(super) rgba8: Vec<u8>,
}

pub(super) struct QueuedModernMeshStream {
    pub(super) stage_buf: VkBuffer,
    pub(super) stage_mem: VkDeviceMemory,
    pub(super) c_vtx: VkBufferCopy,
    pub(super) c_idx: VkBufferCopy,
    pub(super) c_ml: VkBufferCopy,
}

#[allow(clippy::struct_excessive_bools)]
pub(super) struct ModernFramePrep {
    pub(super) slot_idx: usize,
    pub(super) sig_val: u64,
    pub(super) acquired_idx: Option<u32>,
    pub(super) present_sem: u64,
    pub(super) swapchain_is_bgra: bool,
    pub(super) fallback_present: bool,
    pub(super) use_fsr: bool,
    pub(super) render_w: u32,
    pub(super) render_h: u32,
    pub(super) need_cpu_copy: bool,
    pub(super) frame_uni: GpuFrameUniforms,
    pub(super) meshlet_job_count: u32,
    pub(super) prev_hiz_coherent: bool,
    pub(super) max_skin_verts: u32,
    pub(super) has_ui_or_overlay: bool,
    pub(super) raw_light_count: u32,
}

pub(super) fn sbo_binding(binding: u32) -> VkDescriptorSetLayoutBinding {
    VkDescriptorSetLayoutBinding {
        binding,
        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: 1,
        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
        p_immutable_samplers: null(),
    }
}

pub(super) fn create_persistent_upload(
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

pub(super) fn as_pod_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    if slice.is_empty() {
        return &[];
    }
    // SAFETY: `T` is a `#[repr(C, align(16))]` POD struct with explicit fields and no uninitialized padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}
