use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::RhiError;

use crate::vk_gpu_vfx::VfxFrameDispatchCtx;
use crate::vk_hal::imp::{
    VkBufferCopy, VkExtent3D, VkImageMemoryBarrier, VkImageSubresourceRange, VkMemoryBarrier,
    VkPresentInfoKHR, VkSemaphoreWaitInfo, VkSubmitInfo, VkTimelineSemaphoreSubmitInfo,
    VulkanHardwareRuntime, STYPE_IMAGE_MEMORY_BARRIER, STYPE_MEMORY_BARRIER,
    STYPE_PRESENT_INFO_KHR, STYPE_SEMAPHORE_WAIT_INFO, STYPE_SUBMIT_INFO,
    STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ERROR_DEVICE_LOST, VK_ERROR_OUT_OF_DATE_KHR,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUCCESS,
};
use crate::vk_renderer::resolve_slot_gpu_timings;
use crate::vk_rt::{VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D};

/// Creation parameters for [`VulkanModernRasterPipeline`].
#[allow(clippy::wildcard_imports)]
use super::*;

impl VulkanModernRasterPipeline {
    #[allow(clippy::too_many_lines)]
    pub(super) fn record_lighting_post_and_ui_passes(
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
    pub(super) fn submit_and_present_modern_frame(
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
