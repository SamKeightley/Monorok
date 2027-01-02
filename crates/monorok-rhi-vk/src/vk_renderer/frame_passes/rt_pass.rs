use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, null};

use monorok_rhi::GpuFrameUniforms;

use crate::vk_hal::imp::{
    VkBufferCopy, VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkMemoryBarrier, VulkanHardwareRuntime,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_IMAGE_MEMORY_BARRIER, STYPE_MEMORY_BARRIER,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT,
};
use crate::vk_rt::{
    VkAsBuildGeometryInfoKHR, VkAsBuildRangeInfoKHR, VkAsGeometryDataKHR,
    VkAsGeometryInstancesDataKHR, VkAsGeometryKHR, VkAsGeometryTrianglesDataKHR,
    STYPE_AS_BUILD_GEOMETRY_INFO_KHR, STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR, STYPE_AS_GEOMETRY_KHR,
    STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR, VK_AS_TYPE_BOTTOM_LEVEL_KHR, VK_AS_TYPE_TOP_LEVEL_KHR,
    VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR, VK_BUILD_AS_MODE_BUILD_KHR,
    VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR, VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR,
    VK_FORMAT_R32G32B32_SFLOAT, VK_GEOMETRY_OPAQUE_BIT_KHR, VK_GEOMETRY_TYPE_INSTANCES_KHR,
    VK_GEOMETRY_TYPE_TRIANGLES_KHR, VK_INDEX_TYPE_UINT32,
};

use super::super::types::{
    emit_batched_blas_refits, sbo_write, GpuSkinBatchJob, RendererFramePrep, RendererVertex,
    MAX_SKIN_JOBS_PER_FRAME, PASS_TIMESTAMP_COUNT, VK_ACCESS_AS_READ_BIT_KHR,
    VK_ACCESS_AS_WRITE_BIT_KHR, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
};
use super::super::VulkanRenderer;

impl VulkanRenderer {
    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn record_inline_atlas_uploads(
        &self,
        guard: &VulkanHardwareRuntime,
        prep: &RendererFramePrep,
    ) {
        if prep.inline_tile_regions.is_empty()
            && prep.inline_ui_tile_regions.is_empty()
            && prep.inline_hires_regions.is_empty()
        {
            return;
        }
        let slot = &self.ring_slots[prep.slot_idx];
        let mut to_dst_barriers = Vec::with_capacity(3);
        let mut to_shader_barriers = Vec::with_capacity(3);
        if !prep.inline_tile_regions.is_empty() {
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
        if !prep.inline_ui_tile_regions.is_empty() {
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
        if !prep.inline_hires_regions.is_empty() {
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

        // SAFETY: Records coalesced 2-barrier inline mipmapped PBR/UI/HiRes atlas tile copies on `slot.cmd_buf`.
        unsafe {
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
            if !prep.inline_tile_regions.is_empty() {
                (guard.dev_fns.cmd_copy_buffer_to_image)(
                    slot.cmd_buf,
                    slot.tile_upload.buf,
                    self.pbr_atlas_img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    prep.inline_tile_regions.len() as u32,
                    prep.inline_tile_regions.as_ptr(),
                );
            }
            if !prep.inline_ui_tile_regions.is_empty() {
                (guard.dev_fns.cmd_copy_buffer_to_image)(
                    slot.cmd_buf,
                    slot.tile_upload.buf,
                    self.ui_atlas_img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    prep.inline_ui_tile_regions.len() as u32,
                    prep.inline_ui_tile_regions.as_ptr(),
                );
            }
            if !prep.inline_hires_regions.is_empty() {
                (guard.dev_fns.cmd_copy_buffer_to_image)(
                    slot.cmd_buf,
                    slot.tile_upload.buf,
                    self.hires_array_img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    prep.inline_hires_regions.len() as u32,
                    prep.inline_hires_regions.as_ptr(),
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
    }

    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn record_gpu_skinning_and_refit(
        &mut self,
        guard: &VulkanHardwareRuntime,
        rt: &crate::vk_rt::RtExtensionFns,
        slot_idx: usize,
    ) {
        if self.queued_gpu_skin_jobs.is_empty() {
            return;
        }
        let queued_jobs = std::mem::take(&mut self.queued_gpu_skin_jobs);
        let slot = &mut self.ring_slots[slot_idx];
        let (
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
        )
        else {
            return;
        };

        let mut gpu_jobs: Vec<GpuSkinBatchJob> =
            Vec::with_capacity(queued_jobs.len().min(MAX_SKIN_JOBS_PER_FRAME));
        let mut skin_mesh_indices: Vec<usize> =
            Vec::with_capacity(queued_jobs.len().min(MAX_SKIN_JOBS_PER_FRAME));
        let mut bone_cursor = 0usize;
        let max_bones = cb_up.cap_bytes / 64;
        let mut max_job_verts = 0u32;

        // SAFETY: Stages `[[f32; 4]; 4]` bone matrices and `GpuSkinBatchJob` descriptors into
        // `slot`'s persistently mapped arenas, dispatches `csSkinVerticesBatch`, copies skinned
        // positions into each BLAS vertex buffer, and emits batched BLAS refits on `slot.cmd_buf`.
        unsafe {
            for qj in queued_jobs {
                if gpu_jobs.len() >= MAX_SKIN_JOBS_PER_FRAME {
                    break;
                }
                let Some(&(first_bv, v_cnt)) = self.mesh_skin_ranges.get(&qj.mesh_index) else {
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
                let cb_bytes =
                    std::slice::from_raw_parts(qj.curr_bones.as_ptr().cast::<u8>(), b_cnt * 64);
                let pb_bytes =
                    std::slice::from_raw_parts(qj.prev_bones.as_ptr().cast::<u8>(), b_cnt * 64);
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
                    let verts_bi = VkDescriptorBufferInfo {
                        buffer: self.verts_buf,
                        offset: 0,
                        range: self.verts_size,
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
                    src_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                };
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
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
                (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, max_job_verts.div_ceil(64), jc, 1);

                let post_skin_barrier = VkMemoryBarrier {
                    s_type: STYPE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                };
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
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
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_AS_READ_BIT_KHR,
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
                    guard,
                    rt,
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

    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn record_pending_blas_refits(
        &mut self,
        guard: &VulkanHardwareRuntime,
        rt: &crate::vk_rt::RtExtensionFns,
        slot_idx: usize,
    ) {
        if self.pending_blas_refits.is_empty() {
            return;
        }
        let slot = &self.ring_slots[slot_idx];
        if let (Some(ref pos_up), Some(ref ssbo_up)) =
            (&slot.deform_pos_upload, &slot.deform_ssbo_upload)
        {
            for &(mi, _) in &self.pending_blas_refits {
                let entry = &self.blas_entries[mi];
                let (pos_off, ssbo_off) = self.blas_deform_offsets[mi];
                let pos_len = (entry.vertex_count as usize) * 12;
                let ssbo_len = (entry.vertex_count as usize) * size_of::<RendererVertex>();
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
            let post_copy_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_AS_READ_BIT_KHR,
            };
            let mut update_meshes: Vec<usize> = Vec::new();
            let mut rebuild_meshes: Vec<usize> = Vec::new();
            for &(mi, full_rebuild) in &self.pending_blas_refits {
                if full_rebuild {
                    rebuild_meshes.push(mi);
                } else {
                    update_meshes.push(mi);
                }
            }

            // SAFETY: Copies deformable vertex positions & SSBO vertices from `slot` staging arenas
            // into GPU buffers and emits batched in-command-buffer BLAS updates/rebuilds.
            unsafe {
                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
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
                        size: u64::from(entry.vertex_count) * (size_of::<RendererVertex>() as u64),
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

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(post_copy_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                if !update_meshes.is_empty() {
                    self.blas_refits_executed += emit_batched_blas_refits(
                        guard,
                        rt,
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
                        guard,
                        rt,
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
        }
        self.pending_blas_refits.clear();
    }

    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn record_acceleration_and_skinning_passes(
        &mut self,
        guard: &VulkanHardwareRuntime,
        rt: &crate::vk_rt::RtExtensionFns,
        prep: &mut RendererFramePrep,
    ) {
        self.update_frame_descriptor_sets(guard, prep);

        {
            let slot = &mut self.ring_slots[prep.slot_idx];
            // SAFETY: Resets `slot.cmd_pool`, begins recording `slot.cmd_buf`, writes initial
            // timestamp, and executes inline mesh + BLAS streaming builds.
            unsafe {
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
                        let mut b_idx = 0usize;
                        let as_chunk_bar = VkMemoryBarrier {
                            s_type: STYPE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: VK_ACCESS_AS_WRITE_BIT_KHR,
                            dst_access_mask: VK_ACCESS_AS_WRITE_BIT_KHR | VK_ACCESS_AS_READ_BIT_KHR,
                        };
                        while b_idx < ms.blas_builds.len() {
                            let mut used = 0u64;
                            let mut end = b_idx;
                            while end < ms.blas_builds.len() {
                                let req =
                                    (ms.blas_builds[end].build_scratch_size.max(256) + 255) & !255;
                                if end > b_idx && used + req > ms.scratch_cap {
                                    break;
                                }
                                used += req;
                                end += 1;
                            }
                            let chunk = &ms.blas_builds[b_idx..end];
                            let mut geoms = Vec::with_capacity(chunk.len());
                            let mut ranges = Vec::with_capacity(chunk.len());
                            let mut offs = Vec::with_capacity(chunk.len());
                            let mut off = 0u64;
                            for b in chunk {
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
                                offs.push(off);
                                off += (b.build_scratch_size.max(256) + 255) & !255;
                            }
                            let mut infos = Vec::with_capacity(chunk.len());
                            let mut range_ptrs = Vec::with_capacity(chunk.len());
                            for (k, b) in chunk.iter().enumerate() {
                                let flags = if b.deformable {
                                    VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR
                                        | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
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
                                    p_geometries: addr_of!(geoms[k]),
                                    pp_geometries: null(),
                                    scratch_data: ms.scratch_addr + offs[k],
                                });
                                range_ptrs.push(addr_of!(ranges[k]));
                            }
                            (rt.cmd_build_as)(
                                slot.cmd_buf,
                                infos.len() as u32,
                                infos.as_ptr(),
                                range_ptrs.as_ptr(),
                            );
                            if end < ms.blas_builds.len() {
                                (guard.dev_fns.cmd_pipeline_barrier)(
                                    slot.cmd_buf,
                                    VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                                    VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                                    0,
                                    1,
                                    addr_of!(as_chunk_bar).cast::<c_void>(),
                                    0,
                                    null(),
                                    0,
                                    null(),
                                );
                            }
                            b_idx = end;
                        }
                        if ms.scratch_buf != 0 || ms.scratch_mem != 0 {
                            slot.retired_stream_buffers
                                .push((ms.scratch_buf, ms.scratch_mem));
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
            }
        }

        // Step 0A: Coalesced 2-barrier inline mipmapped PBR/UI/HiRes atlas tile uploads (`2` barriers instead of `6`!).
        self.record_inline_atlas_uploads(guard, prep);

        if prep.pure_2d_only {
            let slot = &self.ring_slots[prep.slot_idx];
            // Pure-2D / Overlay Fast-Path: skip TLAS build, caustic photons, primary RT, GI,
            // luminance histogram, and SVGF completely; clear target to opaque black and jump to Pass 3!
            let clear_to_ui_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            // SAFETY: Clears `final_rgba_buf` to opaque black and records barrier + placeholder timestamps.
            unsafe {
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
            }
            return;
        }

        // Step A0-GPU: Zero-Readback Single-Dispatch Inline GPU Skeletal Skinning (`csSkinVerticesBatch`)!
        self.record_gpu_skinning_and_refit(guard, rt, prep.slot_idx);

        // Step A0-FOLIAGE: GPU Compute Foliage & Grass Wind Deformation (`csDeformFoliageWind`) + Batched BLAS Refit!
        if let Some(ref mut fw) = self.foliage_wind {
            let slot_cmd = self.ring_slots[prep.slot_idx].cmd_buf;
            // SAFETY: `slot_cmd` is open in recording state and `prep.slot_idx` finished its N-2 fence wait.
            let refit_cnt = unsafe {
                fw.record_dispatches_and_refit(
                    guard,
                    rt,
                    slot_cmd,
                    prep.slot_idx,
                    &self.blas_entries,
                    &self.blas_opaque_flags,
                    &self.blas_deform_offsets,
                    self.deform_gpu_pos_buf,
                    self.deform_gpu_pos_cap,
                    self.deform_scratch_addr,
                    self.deform_scratch_cap,
                )
            };
            self.blas_refits_executed += refit_cnt;
        }

        // Step A0-PARTICLES: Zero-Readback GPU X-Ray Particle Simulation + Deformable BLAS Quad Expansion!
        if let Some((disp, do_reset)) = prep.pending_xray_opt.take() {
            self.record_xray_particle_sim_and_expand(guard, rt, prep, &disp, do_reset);
        }

        // Step A0: Zero-Alloc In-Command-Buffer Deformable/Skinned `BLAS` Refits (`0` `vkAllocateMemory`, `0` `vkQueueWaitIdle`!)
        self.record_pending_blas_refits(guard, rt, prep.slot_idx);

        // Step A: Build `TLAS` in-place + clear `256 KiB` Caustic Photon Grid inside the SAME command buffer!
        let slot = &self.ring_slots[prep.slot_idx];
        let tlas_and_clear_barrier = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_AS_WRITE_BIT_KHR | VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_AS_READ_BIT_KHR
                | VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT,
        };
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
        // SAFETY: `tlas_geom` and `tlas_range` outlive `cmd_build_as`; builds `slot.tlas`,
        // optionally clears `caustic_photon_buf`, and synchronizes before compute ray queries.
        unsafe {
            (rt.cmd_build_as)(slot.cmd_buf, 1, addr_of!(tlas_bi), addr_of!(tlas_range_ptr));
            if prep.has_caustic_caster {
                (guard.dev_fns.cmd_fill_buffer)(
                    slot.cmd_buf,
                    self.caustic_photon_buf,
                    0,
                    self.caustic_photon_size,
                    0,
                );
            }
            if (prep.flags_low & GpuFrameUniforms::FLAG_CAMERA_CUT_RESET) != 0 {
                (guard.dev_fns.cmd_fill_buffer)(
                    slot.cmd_buf,
                    self.radiance_cache_buf,
                    0,
                    self.radiance_cache_size,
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
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn record_primary_rt_and_restir_passes(
        &self,
        guard: &VulkanHardwareRuntime,
        prep: &RendererFramePrep,
    ) {
        if prep.pure_2d_only {
            return;
        }
        let slot = &self.ring_slots[prep.slot_idx];
        let compute_barrier = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };

        // SAFETY: Records Pass 0 (photon caustics), Pass 0B (clustered light grid), and Pass 1
        // (primary RT + spectral + ReSTIR GI + SHARC) with compute barriers on `slot.cmd_buf`.
        unsafe {
            // Step B (`Pass 0` + `Pass 0B`): `4,096`-Ray Light-Space Photon Caustics + `16×9×24` 3D Clustered Light Grid
            // dispatched back-to-back onto disjoint buffers sharing ONE barrier before Pass 1!
            let mut ran_pre_rt_compute = false;
            if prep.has_caustic_caster {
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
            if prep.light_count > 0 {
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
            if prep.use_sky_lut {
                if let Some(ref lut_pso) = self.sky_lut_pso {
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        lut_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        lut_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[0]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, 8, 4, 1);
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
            let tiles8_x = prep.render_w.div_ceil(8);
            let tiles8_y = prep.render_h.div_ceil(8);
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
        }
    }
}
