//! Internal GPU ABI structures, ring-slot state, and helper routines for [`super::VulkanRenderer`].

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null};

use monorok_rhi::{
    GpuFrameTimings, GpuFrameUniforms, GpuMaterial, GpuXrayParticleDispatch, RhiError,
};

use crate::vk_common::{CachedComputePso, PersistentBlasEntry, UnbuiltBlasBuildDesc};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkCommandPool, VkDescriptorBufferInfo,
    VkDescriptorPool, VkDescriptorSet, VkDescriptorSetLayoutBinding, VkDeviceMemory, VkExtent3D,
    VkImage, VkImageCreateInfo, VkMemoryAllocateInfo, VkMemoryBarrier, VkMemoryRequirements,
    VkQueryPool, VkSemaphore, VkWriteDescriptorSet, VulkanHardwareRuntime, STYPE_IMAGE_CREATE_INFO,
    STYPE_MEMORY_ALLOCATE_INFO, STYPE_MEMORY_BARRIER, STYPE_WRITE_DESCRIPTOR_SET,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_QUERY_RESULT_64_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_rt::{
    VkAccelerationStructureKHR, VkAsBuildGeometryInfoKHR, VkAsBuildRangeInfoKHR,
    VkAsGeometryDataKHR, VkAsGeometryKHR, VkAsGeometryTrianglesDataKHR, VkBufferImageCopy,
    STYPE_AS_BUILD_GEOMETRY_INFO_KHR, STYPE_AS_GEOMETRY_KHR, STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
    VK_AS_TYPE_BOTTOM_LEVEL_KHR, VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR, VK_BUILD_AS_MODE_BUILD_KHR,
    VK_BUILD_AS_MODE_UPDATE_KHR, VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR, VK_FORMAT_R32G32B32_SFLOAT,
    VK_GEOMETRY_OPAQUE_BIT_KHR, VK_GEOMETRY_TYPE_TRIANGLES_KHR, VK_INDEX_TYPE_UINT32,
};
pub(super) const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
pub(super) const VK_ACCESS_AS_READ_BIT_KHR: u32 = 0x0020_0000;
pub(super) const VK_ACCESS_AS_WRITE_BIT_KHR: u32 = 0x0040_0000;
pub(super) const VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR: u32 = 0x0200_0000;
pub(super) const VK_SUBOPTIMAL_KHR: i32 = 1_000_001_003;
pub(super) const FLAG_ATROUS_WAVELET_ACTIVE: u32 = 1 << 31;
pub(super) const CLUSTERED_LIGHT_GRID_UINTS: usize = 16 * 9 * 24 * 32;
pub(super) const CLUSTERED_LIGHT_GRID_BYTES: u64 = (CLUSTERED_LIGHT_GRID_UINTS * 4) as u64;
pub(super) const SKY_LUT_BYTES: u64 = 64 * 32 * 16;

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) unsafe fn emit_batched_blas_refits(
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
pub(super) struct RendererVertex {
    pub(super) position: [f32; 3],
    pub(super) u: f32,
    pub(super) normal: [f32; 3],
    pub(super) v: f32,
    pub(super) prev_position: [f32; 3],
    pub(super) packed_color: u32,
}
const _: () = assert!(size_of::<RendererVertex>() == 48);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct RendererInstance {
    pub(super) normal_row0: [f32; 4],
    pub(super) normal_row1: [f32; 4],
    pub(super) normal_row2: [f32; 4],
    pub(super) prev_row0: [f32; 4],
    pub(super) prev_row1: [f32; 4],
    pub(super) prev_row2: [f32; 4],
    pub(super) first_triangle: u32,
    pub(super) material_index: u32,
    pub(super) selection_id: u32,
    pub(super) pad0: u32,
}
const _: () = assert!(size_of::<RendererInstance>() == 112);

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
pub(super) const SHARC_CACHE_CELLS: usize = 65_536;
pub(super) const CAUSTIC_GRID_UINT_COUNT: usize = 16_384 * 4;
pub(super) const MAX_RING_INSTANCES: usize = 8_192;
pub(super) const MAX_RING_LIGHTS: usize = 256;
pub(super) const MAX_RING_STAMPS: usize = 64;
pub(super) const MAX_RING_UI_QUADS: usize = 8_192;
pub(super) const MAX_RING_UI_GLYPHS: usize = 16_384;
pub(super) const MAX_RING_OVERLAY_BYTES: usize = 32 + 1_920 * 1_080 * 4;
pub(super) const MAX_SKIN_JOBS_PER_FRAME: usize = 512;
pub(super) const MAX_SKIN_BONES_PER_FRAME: usize = 32_768;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct GpuSkinBatchJob {
    pub(super) first_bind_vert: u32,
    pub(super) vertex_count: u32,
    pub(super) first_bone: u32,
    pub(super) bone_count: u32,
    pub(super) first_packed_vert: u32,
    pub(super) first_deform_vert: u32,
    pub(super) job_count: u32,
    pub(super) pad0: u32,
}
const _: () = assert!(size_of::<GpuSkinBatchJob>() == 32);

pub(super) struct QueuedGpuSkinJob {
    pub(super) mesh_index: usize,
    pub(super) curr_bones: Vec<[[f32; 4]; 4]>,
    pub(super) prev_bones: Vec<[[f32; 4]; 4]>,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct GpuXrayParticleExpandUniforms {
    pub(super) cam_right: [f32; 4],
    pub(super) cam_up: [f32; 4],
    pub(super) cam_fwd: [f32; 4],
    pub(super) span_count: u32,
    pub(super) clear_count: u32,
    pub(super) total_slots: u32,
    pub(super) pad0: u32,
}
const _: () = assert!(size_of::<GpuXrayParticleExpandUniforms>() == 64);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct GpuXrayParticleSpanGpu {
    pub(super) first_packed_vert: u32,
    pub(super) first_deform_vert: u32,
    pub(super) quad_offset: u32,
    pub(super) slot_first: u32,
    pub(super) slot_count: u32,
    pub(super) active_quads: u32,
    pub(super) total_quads: u32,
    pub(super) pad0: u32,
}
const _: () = assert!(size_of::<GpuXrayParticleSpanGpu>() == 32);

pub(super) struct XrayGpuParticleSimState {
    pub(super) write_pso: CachedComputePso,
    pub(super) player_pso: CachedComputePso,
    pub(super) main_pso: CachedComputePso,
    pub(super) child_pso: CachedComputePso,
    pub(super) finish_pso: CachedComputePso,
    pub(super) expand_pso: CachedComputePso,
    pub(super) clear_tail_pso: CachedComputePso,
    pub(super) buf_generation: u64,
    pub(super) static_epoch: u64,
    pub(super) static_actions_off: u32,
    pub(super) static_perm_off: u32,
    pub(super) static_grad_off: u32,
    pub(super) static_buf: VkBuffer,
    pub(super) static_mem: VkDeviceMemory,
    pub(super) static_size: u64,
    pub(super) collision_epoch: u64,
    pub(super) collision_cells_off: u32,
    pub(super) collision_cell_tris_off: u32,
    pub(super) collision_tris_off: u32,
    pub(super) collision_buf: VkBuffer,
    pub(super) collision_mem: VkDeviceMemory,
    pub(super) collision_size: u64,
    pub(super) emitters_buf: VkBuffer,
    pub(super) emitters_mem: VkDeviceMemory,
    pub(super) emitters_size: u64,
    pub(super) action_states_buf: VkBuffer,
    pub(super) action_states_mem: VkDeviceMemory,
    pub(super) action_states_size: u64,
    pub(super) particles_buf: VkBuffer,
    pub(super) particles_mem: VkDeviceMemory,
    pub(super) particles_size: u64,
    pub(super) players_buf: VkBuffer,
    pub(super) players_mem: VkDeviceMemory,
    pub(super) players_size: u64,
    pub(super) items_buf: VkBuffer,
    pub(super) items_mem: VkDeviceMemory,
    pub(super) items_size: u64,
    pub(super) pools_buf: VkBuffer,
    pub(super) pools_mem: VkDeviceMemory,
    pub(super) pools_size: u64,
    pub(super) status_buf: VkBuffer,
    pub(super) status_mem: VkDeviceMemory,
    pub(super) status_size: u64,
    pub(super) render_data_buf: VkBuffer,
    pub(super) render_data_mem: VkDeviceMemory,
    pub(super) render_data_size: u64,
}

pub(super) struct PersistentUploadBuf {
    pub(super) buf: VkBuffer,
    pub(super) mem: VkDeviceMemory,
    pub(super) mapped_addr: usize,
    pub(super) dev_addr: u64,
    pub(super) cap_bytes: usize,
}

impl PersistentUploadBuf {
    pub(super) fn write_bytes(&self, src: &[u8]) {
        self.write_at(0, src);
    }

    pub(super) fn write_at(&self, offset: usize, src: &[u8]) {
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

    pub(super) fn read_u32_words(&self, word_count: usize) -> Vec<u32> {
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

pub(super) struct QueuedTileUpdate {
    pub(super) tile_index: u32,
    pub(super) src_w: u32,
    pub(super) src_h: u32,
    pub(super) rgba8: Vec<u8>,
}

pub(super) struct QueuedMeshStream {
    pub(super) stage_buf: VkBuffer,
    pub(super) stage_mem: VkDeviceMemory,
    pub(super) vtx_copy: VkBufferCopy,
    pub(super) tri_copy: VkBufferCopy,
    pub(super) blas_builds: Vec<UnbuiltBlasBuildDesc>,
    pub(super) scratch_buf: VkBuffer,
    pub(super) scratch_mem: VkDeviceMemory,
    pub(super) scratch_addr: u64,
    pub(super) scratch_cap: u64,
}

pub(super) struct FrameInFlightSlot {
    pub(super) cmd_pool: VkCommandPool,
    pub(super) cmd_buf: VkCommandBuffer,
    pub(super) desc_pool: VkDescriptorPool,
    pub(super) desc_sets: [VkDescriptorSet; 7],
    pub(super) tlas: VkAccelerationStructureKHR,
    pub(super) tlas_buf: VkBuffer,
    pub(super) tlas_mem: VkDeviceMemory,
    pub(super) tlas_scratch_buf: VkBuffer,
    pub(super) tlas_scratch_mem: VkDeviceMemory,
    pub(super) tlas_scratch_addr: u64,
    pub(super) inst_upload: PersistentUploadBuf,
    pub(super) meta_upload: PersistentUploadBuf,
    pub(super) mats_upload: PersistentUploadBuf,
    pub(super) mats_synced_gen: u64,
    pub(super) uni_upload: PersistentUploadBuf,
    pub(super) lights_upload: PersistentUploadBuf,
    pub(super) stamps_upload: PersistentUploadBuf,
    pub(super) ui_u_upload: PersistentUploadBuf,
    pub(super) fsr_uni_upload: PersistentUploadBuf,
    pub(super) ui_q_upload: PersistentUploadBuf,
    pub(super) ui_g_upload: PersistentUploadBuf,
    pub(super) overlay_upload: PersistentUploadBuf,
    pub(super) tile_upload: PersistentUploadBuf,
    pub(super) deform_pos_upload: Option<PersistentUploadBuf>,
    pub(super) deform_ssbo_upload: Option<PersistentUploadBuf>,
    pub(super) skin_jobs_upload: Option<PersistentUploadBuf>,
    pub(super) skin_curr_bones_upload: Option<PersistentUploadBuf>,
    pub(super) skin_prev_bones_upload: Option<PersistentUploadBuf>,
    pub(super) xray_uni_upload: Option<PersistentUploadBuf>,
    pub(super) xray_inputs_upload: Option<PersistentUploadBuf>,
    pub(super) xray_exp_uni_upload: Option<PersistentUploadBuf>,
    pub(super) xray_spans_upload: Option<PersistentUploadBuf>,
    pub(super) xray_clears_upload: Option<PersistentUploadBuf>,
    pub(super) xray_status_readback: Option<PersistentUploadBuf>,
    pub(super) xray_status_epoch: u64,
    pub(super) xray_status_count: u32,
    pub(super) dirty_bindless_slots: Vec<u32>,
    pub(super) retired_stream_buffers: Vec<(VkBuffer, VkDeviceMemory)>,
    pub(super) cached_desc_key: Option<(u64, usize, bool, bool)>,
    pub(super) skin_desc_bound: bool,
    pub(super) xray_sim_desc_key: Option<(u64, VkBuffer, VkBuffer)>,
    pub(super) xray_exp_desc_key: Option<(u64, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer)>,
    pub(super) image_available_sem: VkSemaphore,
    pub(super) query_pool: VkQueryPool,
    pub(super) query_ready: bool,
    pub(super) in_flight_timeline: u64,
}

#[allow(clippy::struct_excessive_bools)]
pub(super) struct RendererFramePrep {
    pub(super) slot_idx: usize,
    pub(super) sig_val: u64,
    pub(super) pure_2d_only: bool,
    pub(super) has_caustic_caster: bool,
    pub(super) can_direct_blit: bool,
    pub(super) can_scaled_blit: bool,
    pub(super) swapchain_is_bgra: bool,
    pub(super) fallback_present: bool,
    pub(super) use_fsr: bool,
    pub(super) render_w: u32,
    pub(super) render_h: u32,
    pub(super) eff_uni: GpuFrameUniforms,
    pub(super) light_count: u32,
    pub(super) flags_low: u32,
    pub(super) has_ui: bool,
    pub(super) has_overlay: bool,
    pub(super) need_cpu_copy: bool,
    pub(super) use_sky_lut: bool,
    pub(super) use_froxel_fog: bool,
    pub(super) use_bloom_pyramid: bool,
    pub(super) use_temporal_split: bool,
    pub(super) pending_xray_opt: Option<(GpuXrayParticleDispatch, bool)>,
    pub(super) inline_tile_regions: Vec<VkBufferImageCopy>,
    pub(super) inline_ui_tile_regions: Vec<VkBufferImageCopy>,
    pub(super) inline_hires_regions: Vec<VkBufferImageCopy>,
}

pub(super) fn sbo_write(
    set: u64,
    binding: u32,
    bi: *const VkDescriptorBufferInfo,
) -> VkWriteDescriptorSet {
    VkWriteDescriptorSet {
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
    }
}

pub(super) fn is_caustic_material(m: &GpuMaterial) -> bool {
    if m.rough_uv_cutoff_coat[2] > 0.0 || m.splat_params[3] > 0.5 {
        return false;
    }
    let spectral_dispersion = f32::from(((m.tiles[3] >> 24) & 0xFF) as u8) / 255.0;
    let alpha = m.base_color[3];
    let roughness = m.rough_uv_cutoff_coat[0];
    let ior = m.coat_rough_sheen_subsurf[3];
    (alpha < 0.98 && spectral_dispersion > 0.02) || (alpha < 0.85 && roughness < 0.25 && ior > 1.2)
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

pub(super) fn alloc_persistent_upload(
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

pub(super) fn create_present_blit_image(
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
