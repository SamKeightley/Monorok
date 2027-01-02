use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, null};

use monorok_rhi::{GpuFrameUniforms, GpuPhysicsSurfaceStamp, GpuPunctualLight, RhiError};

use crate::vk_common::{
    pack_mipmapped_array_layer_stage, pack_mipmapped_atlas_tile_stage,
    update_mipmapped_rgba8_atlas_tile,
};
use crate::vk_gpu_vfx::VulkanGpuVfxPool;
use crate::vk_hal::imp::{
    VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkSemaphoreWaitInfo, VkSubmitInfo, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_IMAGE_MEMORY_BARRIER,
    STYPE_SEMAPHORE_WAIT_INFO, STYPE_SUBMIT_INFO, STYPE_WRITE_DESCRIPTOR_SET,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
};
use crate::vk_rt::{
    inverse_transpose_3x3_rows, VkAsInstanceKHR, VkBufferImageCopy, VkWriteDescriptorSetAsKHR,
    STYPE_WRITE_DESC_SET_AS_KHR, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR,
    VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR,
    VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
};

use super::super::aaa_passes::{DualKawaseBloomState, RtFroxelFogState};
use super::super::types::{
    resolve_slot_gpu_timings, sbo_write, QueuedTileUpdate, RendererFramePrep, RendererInstance,
    CLUSTERED_LIGHT_GRID_BYTES, FLAG_ATROUS_WAVELET_ACTIVE, MAX_RING_INSTANCES, MAX_RING_LIGHTS,
    MAX_RING_STAMPS, MAX_RING_UI_GLYPHS, MAX_RING_UI_QUADS, SKY_LUT_BYTES,
};
use super::super::{RendererFrameDesc, VulkanRenderer};

impl VulkanRenderer {
    pub(in crate::vk_renderer) fn validate_and_pack_frame_instances(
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
    pub(in crate::vk_renderer) fn sync_frame_slot_and_scene_uploads(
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
    pub(in crate::vk_renderer) fn stage_queued_atlas_updates(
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
    pub(in crate::vk_renderer) fn update_frame_descriptor_sets(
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
}
