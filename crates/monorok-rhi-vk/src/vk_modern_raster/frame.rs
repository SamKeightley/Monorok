use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null};
use std::sync::Arc;

use monorok_rhi::{GpuFrameUniforms, RhiError};

use crate::vk_common::update_mipmapped_rgba8_atlas_tile;

use crate::vk_hal::imp::{
    VkBufferCopy, VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkMemoryBarrier,
    VkSemaphoreWaitInfo, VkWriteDescriptorSet, VulkanHardwareRuntime,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_MEMORY_BARRIER, STYPE_SEMAPHORE_WAIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_INDIRECT_COMMAND_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_ERROR_OUT_OF_DATE_KHR, VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUCCESS,
};
use crate::vk_renderer::{
    resolve_slot_gpu_timings, RendererFrameDesc, FRAMES_IN_FLIGHT, PASS_TIMESTAMP_COUNT,
};
use crate::vk_rt::{inverse_transpose_3x3_rows, VK_BUFFER_USAGE_TRANSFER_SRC_BIT};

/// Creation parameters for [`VulkanModernRasterPipeline`].
#[allow(clippy::wildcard_imports)]
use super::*;

impl VulkanModernRasterPipeline {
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
}
