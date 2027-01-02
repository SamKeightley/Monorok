use std::ffi::c_void;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{GpuFrameUniforms, RhiError};

use crate::vk_gpu_vfx::VfxFrameDispatchCtx;
use crate::vk_hal::imp::{
    VkBufferCopy, VkExtent3D, VkImageBlit, VkImageMemoryBarrier, VkImageSubresourceRange,
    VkMemoryBarrier, VkPresentInfoKHR, VkSemaphoreWaitInfo, VkSubmitInfo,
    VkTimelineSemaphoreSubmitInfo, VulkanHardwareRuntime, STYPE_IMAGE_MEMORY_BARRIER,
    STYPE_MEMORY_BARRIER, STYPE_PRESENT_INFO_KHR, STYPE_SEMAPHORE_WAIT_INFO, STYPE_SUBMIT_INFO,
    STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ERROR_DEVICE_LOST, VK_FILTER_LINEAR,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUCCESS,
};
use crate::vk_rt::{VkBufferImageCopy, VkImageSubresourceLayers, VkOffset3D};

use super::super::types::{
    resolve_slot_gpu_timings, RendererFramePrep, VK_ACCESS_TRANSFER_READ_BIT,
    VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR, VK_SUBOPTIMAL_KHR,
};
use super::super::VulkanRenderer;

impl VulkanRenderer {
    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn record_histogram_and_denoise_post(
        &mut self,
        guard: &VulkanHardwareRuntime,
        prep: &RendererFramePrep,
        compute_barrier: &VkMemoryBarrier,
    ) {
        let slot_cmd = self.ring_slots[prep.slot_idx].cmd_buf;
        let slot_desc1 = self.ring_slots[prep.slot_idx].desc_sets[1];
        let slot_desc4 = self.ring_slots[prep.slot_idx].desc_sets[4];
        let slot_query = self.ring_slots[prep.slot_idx].query_pool;
        let tiles8_x = prep.render_w.div_ceil(8);
        let tiles8_y = prep.render_h.div_ceil(8);

        // SAFETY: Records auto-exposure luminance histogram, split temporal reprojection,
        // À-Trous wavelet denoiser, RT froxel volumetric fog, 5-mip Dual-Kawase bloom,
        // post compositing, optional FSR upscaler, and timestamps 2 & 3 on `slot_cmd`.
        unsafe {
            // Step D (`Pass 1.5`): 256-Bin Luminance Histogram + Outlier-Trimmed Auto-Exposure!
            if (prep.flags_low & GpuFrameUniforms::FLAG_ENABLE_AUTO_EXPOSURE) != 0 {
                let hist_gx = prep.render_w.div_ceil(32);
                let hist_gy = prep.render_h.div_ceil(32);
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.hist_build_pso.pipeline,
                );
                (guard.dev_fns.cmd_bind_descriptor_sets)(
                    slot_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.hist_build_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(slot_desc1),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot_cmd, hist_gx, hist_gy, 1);

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot_cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(*compute_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                (guard.dev_fns.cmd_bind_pipeline)(
                    slot_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.hist_resolve_pso.pipeline,
                );
                (guard.dev_fns.cmd_bind_descriptor_sets)(
                    slot_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.hist_resolve_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(slot_desc1),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot_cmd, 1, 1, 1);

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot_cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(*compute_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            // Step E0 (`Pass 2A-Temporal`): Split 1-sample/thread temporal reprojection pass!
            if prep.use_temporal_split {
                if let Some(ref temp_pso) = self.temporal_reproject_pso {
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot_cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        temp_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot_cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        temp_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot_desc1),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(slot_cmd, tiles8_x, tiles8_y, 1);

                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot_cmd,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(*compute_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                }
            }

            // Step E (`Pass 2A` + `Pass 2B`): Stride-2 À-Trous Wavelet -> Stride-1 À-Trous +
            // Shadowed RT Froxel Volumetric Fog + 5-Mip Dual-Kawase Bloom + AgX Tonemap + Post!
            if let Some(ref atrous_pso) = self.atrous_pso {
                (guard.dev_fns.cmd_bind_pipeline)(
                    slot_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    atrous_pso.pipeline,
                );
                (guard.dev_fns.cmd_bind_descriptor_sets)(
                    slot_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    atrous_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(slot_desc1),
                    0,
                    null(),
                );
                (guard.dev_fns.cmd_dispatch)(slot_cmd, tiles8_x, tiles8_y, 1);

                (guard.dev_fns.cmd_pipeline_barrier)(
                    slot_cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(*compute_barrier).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            // Step E1 (`Pass 2-Froxel`): Shadowed 3D Froxel Volumetric Fog (linear HDR pre-tonemap)!
            if prep.use_froxel_fog {
                if let Some(ref mut fog) = self.rt_froxel_fog {
                    fog.record_dispatches(
                        guard,
                        slot_cmd,
                        prep.slot_idx,
                        &prep.eff_uni,
                        prep.render_w,
                        prep.render_h,
                        prep.light_count,
                        self.frames_rendered as u32,
                        (prep.flags_low & GpuFrameUniforms::FLAG_CAMERA_CUT_RESET) != 0,
                    );
                }
            }

            // Step E2 (`Pass 2-Bloom`): 5-Mip Karis Downsample + Dual-Kawase Tent Upsample HDR Bloom!
            if prep.use_bloom_pyramid {
                if let Some(ref bloom) = self.dual_kawase_bloom {
                    bloom.record_dispatches(
                        guard,
                        slot_cmd,
                        prep.slot_idx,
                        prep.render_w,
                        prep.render_h,
                        self.atrous_pso.is_some(),
                    );
                }
            }

            if slot_query != 0 {
                (guard.dev_fns.cmd_write_timestamp)(
                    slot_cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    slot_query,
                    2,
                );
            }

            (guard.dev_fns.cmd_bind_pipeline)(
                slot_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.post_pso.pipeline,
            );
            (guard.dev_fns.cmd_bind_descriptor_sets)(
                slot_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.post_pso.pipe_layout,
                0,
                1,
                addr_of!(slot_desc1),
                0,
                null(),
            );
            (guard.dev_fns.cmd_dispatch)(slot_cmd, tiles8_x, tiles8_y, 1);
            if prep.use_fsr {
                if let Some(ref fsr_pso) = self.fsr_pso {
                    (guard.dev_fns.cmd_pipeline_barrier)(
                        slot_cmd,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        addr_of!(*compute_barrier).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot_cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        fsr_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot_cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        fsr_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot_desc4),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(
                        slot_cmd,
                        self.width.div_ceil(8),
                        self.height.div_ceil(8),
                        1,
                    );
                }
            }
            if slot_query != 0 {
                (guard.dev_fns.cmd_write_timestamp)(
                    slot_cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    slot_query,
                    3,
                );
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn record_denoiser_post_and_ui_passes(
        &mut self,
        guard: &VulkanHardwareRuntime,
        prep: &RendererFramePrep,
    ) {
        let compute_barrier = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        if !prep.pure_2d_only {
            self.record_histogram_and_denoise_post(guard, prep, &compute_barrier);
        }

        let slot = &self.ring_slots[prep.slot_idx];
        let mut ran_gpu_vfx = false;
        if let Some(ref mut vfx) = self.gpu_vfx_pool {
            if vfx.has_pending_work() {
                // SAFETY: `slot.cmd_buf` is open in recording state on `guard`, and `prep.slot_idx`
                // has completed its `N - 2` fence wait before VFX dispatches are recorded.
                unsafe {
                    vfx.record_frame_dispatches(
                        guard,
                        slot.cmd_buf,
                        prep.slot_idx,
                        &VfxFrameDispatchCtx {
                            uniforms: &prep.eff_uni,
                            out_width: self.width,
                            out_height: self.height,
                            depth_width: prep.render_w,
                            depth_height: prep.render_h,
                            has_valid_scene_depth: !prep.pure_2d_only,
                            swap_bgra: prep.swapchain_is_bgra,
                            frame_idx: self.frames_rendered as u32,
                        },
                    );
                }
                ran_gpu_vfx = true;
            }
        }

        // SAFETY: Records tiled UI binning + sprite/MSDF/overlay composite and optional CPU
        // readback buffer copy on `slot.cmd_buf`.
        unsafe {
            // Step F (`Pass 3`): `16×16` Screen-Tile UI Binning + Early-Exit Sprite/MSDF/Overlay Compositor!
            if prep.has_ui || prep.has_overlay {
                let tiles16_x = self.width.div_ceil(16);
                let tiles16_y = self.height.div_ceil(16);
                let total_tiles16 = tiles16_x * tiles16_y;

                if !prep.pure_2d_only || ran_gpu_vfx {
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
            if prep.need_cpu_copy {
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
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn submit_and_present_swapchain(
        &mut self,
        guard: &mut VulkanHardwareRuntime,
        prep: &RendererFramePrep,
        readback_rgba: bool,
    ) -> Result<(Option<Vec<u8>>, bool), RhiError> {
        let pixel_count = self.width * self.height;
        let mut out_words = if prep.need_cpu_copy {
            vec![0u32; pixel_count as usize]
        } else {
            Vec::new()
        };
        let mut did_zero_copy_present = false;
        let mut sync_timings = None;
        let slot = &self.ring_slots[prep.slot_idx];

        // SAFETY: Acquires swapchain image when zero-copy blit is enabled, records swapchain copy/blit
        // and final timestamp, closes & submits `slot.cmd_buf`, presents swapchain, and optionally reads back.
        let submit_status = unsafe {
            // Step G: Zero-Copy `DEVICE_LOCAL` Buffer -> `VkSwapchainKHR` Blit (`vkCmdCopyBufferToImage`)!
            let mut present_sem = 0u64;
            let mut acquired_idx: Option<u32> = None;
            if prep.can_direct_blit {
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
                        if acq_res == VK_SUBOPTIMAL_KHR {
                            sc.mark_out_of_date();
                        }
                        let sc_img = sc.images[img_idx as usize];
                        let sc_w = sc.extent.width;
                        let sc_h = sc.extent.height;
                        present_sem = sc.next_present_semaphore();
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

                        if prep.can_scaled_blit {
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
            let sig_vals = [prep.sig_val, 0u64];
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
                self.last_submitted_timeline = prep.sig_val;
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
                let pr = pres_fn(guard.queue, addr_of!(pi));
                if pr == crate::vk_hal::imp::VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR {
                    sc_ref.mark_out_of_date();
                } else if pr == VK_ERROR_DEVICE_LOST {
                    return Err(RhiError::DeviceLost);
                }
                did_zero_copy_present = true;
            }

            // Only stall CPU when `need_cpu_copy` is requested (screenshots / headless tests)!
            // Normal interactive gameplay returns immediately so CPU frame `N + 1` overlaps GPU frame `N`!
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
                    sync_timings = resolve_slot_gpu_timings(guard, slot.query_pool, false);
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
                if prep.swapchain_is_bgra {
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
        Ok((maybe_rgba, did_zero_copy_present))
    }
}
