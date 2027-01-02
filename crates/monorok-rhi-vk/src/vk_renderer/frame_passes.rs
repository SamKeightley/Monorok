//! Per-frame instance packing, ring-slot sync, descriptor binding, compute/RT pass recording,
//! and swapchain presentation helpers for [`VulkanRenderer`].

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{GpuFrameUniforms, GpuPhysicsSurfaceStamp, GpuPunctualLight, RhiError};

use crate::vk_common::{
    pack_mipmapped_array_layer_stage, pack_mipmapped_atlas_tile_stage,
    update_mipmapped_rgba8_atlas_tile,
};
use crate::vk_gpu_vfx::{VfxFrameDispatchCtx, VulkanGpuVfxPool};
use crate::vk_hal::imp::{
    VkBufferCopy, VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkExtent3D, VkImageBlit, VkImageMemoryBarrier, VkImageSubresourceRange, VkMemoryBarrier,
    VkPresentInfoKHR, VkSemaphoreWaitInfo, VkSubmitInfo, VkTimelineSemaphoreSubmitInfo,
    VkWriteDescriptorSet, VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_IMAGE_MEMORY_BARRIER, STYPE_MEMORY_BARRIER, STYPE_PRESENT_INFO_KHR,
    STYPE_SEMAPHORE_WAIT_INFO, STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER, VK_ERROR_DEVICE_LOST,
    VK_FILTER_LINEAR, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUCCESS,
};
use crate::vk_rt::{
    inverse_transpose_3x3_rows, VkAsBuildGeometryInfoKHR, VkAsBuildRangeInfoKHR,
    VkAsGeometryDataKHR, VkAsGeometryInstancesDataKHR, VkAsGeometryKHR,
    VkAsGeometryTrianglesDataKHR, VkAsInstanceKHR, VkBufferImageCopy, VkImageSubresourceLayers,
    VkOffset3D, VkWriteDescriptorSetAsKHR, STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
    STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR, STYPE_AS_GEOMETRY_KHR,
    STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR, STYPE_WRITE_DESC_SET_AS_KHR, VK_AS_TYPE_BOTTOM_LEVEL_KHR,
    VK_AS_TYPE_TOP_LEVEL_KHR, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR,
    VK_BUILD_AS_MODE_BUILD_KHR, VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
    VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    VK_FORMAT_R32G32B32_SFLOAT, VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR,
    VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR,
    VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR, VK_GEOMETRY_OPAQUE_BIT_KHR,
    VK_GEOMETRY_TYPE_INSTANCES_KHR, VK_GEOMETRY_TYPE_TRIANGLES_KHR, VK_INDEX_TYPE_UINT32,
};

use super::aaa_passes::{DualKawaseBloomState, RtFroxelFogState};
use super::types::{
    emit_batched_blas_refits, resolve_slot_gpu_timings, sbo_write, GpuSkinBatchJob,
    QueuedTileUpdate, RendererFramePrep, RendererInstance, RendererVertex,
    CLUSTERED_LIGHT_GRID_BYTES, FLAG_ATROUS_WAVELET_ACTIVE, MAX_RING_INSTANCES, MAX_RING_LIGHTS,
    MAX_RING_STAMPS, MAX_RING_UI_GLYPHS, MAX_RING_UI_QUADS, MAX_SKIN_JOBS_PER_FRAME,
    PASS_TIMESTAMP_COUNT, SKY_LUT_BYTES, VK_ACCESS_AS_READ_BIT_KHR, VK_ACCESS_AS_WRITE_BIT_KHR,
    VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR, VK_SUBOPTIMAL_KHR,
};
use super::{RendererFrameDesc, VulkanRenderer};

impl VulkanRenderer {
    pub(super) fn validate_and_pack_frame_instances(
        &mut self,
        frame: &RendererFrameDesc<'_>,
    ) -> Result<(bool, bool, bool), RhiError> {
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
        Ok((pure_2d_only, has_caustic_caster, has_particle_caster))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn sync_frame_slot_and_scene_uploads(
        &mut self,
        guard: &mut VulkanHardwareRuntime,
        slot_idx: usize,
        frame: &RendererFrameDesc<'_>,
        scene_flags: (bool, bool, bool),
    ) -> Result<RendererFramePrep, RhiError> {
        let (pure_2d_only, has_caustic_caster, has_particle_caster) = scene_flags;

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
                    if let Some(timings) =
                        resolve_slot_gpu_timings(guard, self.ring_slots[slot_idx].query_pool, false)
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
                    }
                    guard.free_pooled_memory(mem);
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

        // Sync updated `GpuMaterial` table into THIS idle ring slot only (never races frame N-1).
        if self.ring_slots[slot_idx].mats_synced_gen != self.materials_generation
            && !self.cached_materials.is_empty()
        {
            let byte_len = std::mem::size_of_val(self.cached_materials.as_slice());
            // SAFETY: `GpuMaterial` is an 80-byte `#[repr(C, align(16))]` POD struct.
            let mat_bytes = unsafe {
                std::slice::from_raw_parts(self.cached_materials.as_ptr().cast::<u8>(), byte_len)
            };
            self.ring_slots[slot_idx].mats_upload.write_bytes(mat_bytes);
            self.ring_slots[slot_idx].mats_synced_gen = self.materials_generation;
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

        let pending_xray_opt = self.prepare_xray_particle_dispatch(guard, slot_idx)?;
        let (inline_tile_regions, inline_ui_tile_regions, inline_hires_regions) =
            self.stage_queued_atlas_updates(guard, slot_idx);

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
        let use_sky_lut = self.sky_lut_pso.is_some() && !pure_2d_only;
        let use_froxel_fog = !pure_2d_only
            && self
                .rt_froxel_fog
                .as_ref()
                .is_some_and(|f| f.should_run(&eff_uni));
        let use_bloom_pyramid =
            !pure_2d_only && self.dual_kawase_bloom.is_some() && eff_uni.post_params0[0] > 0.0005;
        let use_temporal_split =
            !pure_2d_only && self.temporal_reproject_pso.is_some() && self.atrous_pso.is_some();

        let incoming_sky_bits =
            if eff_uni.sky_params0[3].is_finite() && eff_uni.sky_params0[3] >= 0.0 {
                (eff_uni.sky_params0[3].round() as u32) & 0x000F_FFF0
            } else {
                0
            };
        let wetness_bits =
            if self.rain_wetness_override >= 0.0 || self.puddle_coverage_override >= 0.0 {
                let cur_rain = incoming_sky_bits & 0x0000_0FF0;
                let cur_puddle = incoming_sky_bits & 0x000F_F000;
                let new_bits = GpuFrameUniforms::pack_surface_wetness_overrides(
                    0,
                    self.rain_wetness_override,
                    self.puddle_coverage_override,
                );
                let r_bits = if self.rain_wetness_override >= 0.0 {
                    new_bits & 0x0000_0FF0
                } else {
                    cur_rain
                };
                let p_bits = if self.puddle_coverage_override >= 0.0 {
                    new_bits & 0x000F_F000
                } else {
                    cur_puddle
                };
                r_bits | p_bits
            } else {
                incoming_sky_bits
            };
        let mut sky_flags = wetness_bits;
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
        if use_sky_lut {
            sky_flags |= GpuFrameUniforms::SKY_FLAG_SKY_LUT_ACTIVE;
        }
        if use_froxel_fog {
            sky_flags |= GpuFrameUniforms::SKY_FLAG_FROXEL_HDR_ACTIVE;
        }
        if use_bloom_pyramid {
            sky_flags |= GpuFrameUniforms::SKY_FLAG_BLOOM_PYRAMID_ACTIVE;
        }
        if use_temporal_split {
            sky_flags |= GpuFrameUniforms::SKY_FLAG_TEMPORAL_SPLIT_ACTIVE;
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

        let sig_val = guard.last_signaled_timeline + 1;
        guard.last_signaled_timeline = sig_val;
        self.ring_slots[slot_idx].in_flight_timeline = sig_val;

        Ok(RendererFramePrep {
            slot_idx,
            sig_val,
            pure_2d_only,
            has_caustic_caster,
            can_direct_blit,
            can_scaled_blit,
            swapchain_is_bgra,
            fallback_present,
            use_fsr,
            use_sky_lut,
            use_froxel_fog,
            use_bloom_pyramid,
            use_temporal_split,
            render_w,
            render_h,
            eff_uni,
            light_count,
            flags_low,
            has_ui,
            has_overlay,
            need_cpu_copy: frame.readback_rgba || fallback_present,
            pending_xray_opt,
            inline_tile_regions,
            inline_ui_tile_regions,
            inline_hires_regions,
        })
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn stage_queued_atlas_updates(
        &mut self,
        guard: &VulkanHardwareRuntime,
        slot_idx: usize,
    ) -> (
        Vec<VkBufferImageCopy>,
        Vec<VkBufferImageCopy>,
        Vec<VkBufferImageCopy>,
    ) {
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
        for tu in fallback_ui_tiles {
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
        (
            inline_tile_regions,
            inline_ui_tile_regions,
            inline_hires_regions,
        )
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn update_frame_descriptor_sets(
        &mut self,
        guard: &VulkanHardwareRuntime,
        prep: &RendererFramePrep,
    ) {
        let desc_key = (
            self.desc_epoch,
            self.history_parity,
            prep.use_fsr,
            prep.pure_2d_only,
        );
        let slot = &mut self.ring_slots[prep.slot_idx];
        if slot.cached_desc_key == Some(desc_key) {
            return;
        }
        let hist_in_buf = self.history_bufs[self.history_parity].0;
        let hist_out_buf = self.history_bufs[1 - self.history_parity].0;
        let res_in_buf = self.reservoir_bufs[self.history_parity].0;
        let res_out_buf = self.reservoir_bufs[1 - self.history_parity].0;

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
            buffer: slot.mats_upload.buf,
            offset: 0,
            range: slot.mats_upload.cap_bytes as u64,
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
        let sky_lut_bi = VkDescriptorBufferInfo {
            buffer: self.sky_lut_buf,
            offset: 0,
            range: SKY_LUT_BYTES,
        };
        let (froxel_buf, froxel_range) = self.rt_froxel_fog.as_ref().map_or(
            (self.dummy_post_f4_buf, 64),
            RtFroxelFogState::integrated_buffer,
        );
        let froxel_post_bi = VkDescriptorBufferInfo {
            buffer: froxel_buf,
            offset: 0,
            range: froxel_range,
        };
        let (bloom_buf, bloom_range) = self.dual_kawase_bloom.as_ref().map_or(
            (self.dummy_post_f4_buf, 64),
            DualKawaseBloomState::mip0_buffer,
        );
        let bloom_post_bi = VkDescriptorBufferInfo {
            buffer: bloom_buf,
            offset: 0,
            range: bloom_range,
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
            buffer: if prep.use_fsr {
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

        let writes = [
            // Pass 0 & Pass 1 (`slot.desc_sets[0]` bindings 0..=20)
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
            sbo_write(slot.desc_sets[0], 21, addr_of!(sky_lut_bi)),
            // Pass 1.5 Histogram & Pass 2A/2B SVGF + Post (`slot.desc_sets[1]` bindings 0..=9)
            sbo_write(slot.desc_sets[1], 0, addr_of!(uni_bi)),
            sbo_write(slot.desc_sets[1], 1, addr_of!(gbuf_bi)),
            sbo_write(slot.desc_sets[1], 2, addr_of!(hist_in_bi)),
            sbo_write(slot.desc_sets[1], 3, addr_of!(hist_out_bi)),
            sbo_write(slot.desc_sets[1], 4, addr_of!(exp_bi)),
            sbo_write(slot.desc_sets[1], 5, addr_of!(post_out_bi)),
            sbo_write(slot.desc_sets[1], 6, addr_of!(lum_hist_bi)),
            sbo_write(slot.desc_sets[1], 7, addr_of!(atrous_bi)),
            sbo_write(slot.desc_sets[1], 8, addr_of!(froxel_post_bi)),
            sbo_write(slot.desc_sets[1], 9, addr_of!(bloom_post_bi)),
            // Pass 3 Tiled UI (`slot.desc_sets[2]` bindings 0..=9; starts at index 31)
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
        let active_writes = if prep.pure_2d_only {
            &writes[31..]
        } else {
            &writes[..]
        };
        // SAFETY: All `VkDescriptorBufferInfo`/`VkDescriptorImageInfo`/`VkWriteDescriptorSetAsKHR`
        // stack descriptors outlive `update_descriptor_sets` and `slot` finished on GPU above.
        unsafe {
            (guard.dev_fns.update_descriptor_sets)(
                guard.device,
                active_writes.len() as u32,
                active_writes.as_ptr(),
                0,
                null(),
            );
        }
        slot.cached_desc_key = Some(desc_key);
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn record_inline_atlas_uploads(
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
    pub(super) fn record_gpu_skinning_and_refit(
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
    pub(super) fn record_pending_blas_refits(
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
    pub(super) fn record_acceleration_and_skinning_passes(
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
    pub(super) fn record_primary_rt_and_restir_passes(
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

    #[allow(clippy::too_many_lines)]
    pub(super) fn record_histogram_and_denoise_post(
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
    pub(super) fn record_denoiser_post_and_ui_passes(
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
    pub(super) fn submit_and_present_swapchain(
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
