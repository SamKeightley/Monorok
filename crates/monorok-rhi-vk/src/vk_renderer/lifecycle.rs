use std::ptr::null;

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT};
use crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

use super::types::{alloc_persistent_upload, create_present_blit_image, PersistentUploadBuf};
use super::VulkanRenderer;

impl VulkanRenderer {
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
        for (_, img, alloc, view) in self.retired_bindless_images.drain(..) {
            // SAFETY: `device_wait_idle` completed above; safe to destroy retired bindless images.
            unsafe {
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
            }
            guard.free_pooled_memory(alloc);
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

        let reservoir_size = u64::from(pixel_count) * 32;
        let gbuffer_size = u64::from(pixel_count) * 48;
        let history_size = u64::from(pixel_count) * 32;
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
        if let Some(ref mut bloom) = self.dual_kawase_bloom {
            bloom.resize_and_rebind(
                &guard,
                width,
                height,
                self.gbuffer_buf,
                self.gbuffer_size,
                self.atrous_buf,
                self.atrous_size,
            )?;
        }
        drop(guard);
        Ok(())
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
                    Some(&slot.mats_upload),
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
                if ms.scratch_buf != 0 {
                    (guard.dev_fns.destroy_buffer)(guard.device, ms.scratch_buf, null());
                }
                if ms.scratch_mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, ms.scratch_mem, null());
                }
            }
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
            if let Some(ref mut fog) = self.rt_froxel_fog {
                fog.destroy(&guard);
            }
            if let Some(ref mut bloom) = self.dual_kawase_bloom {
                bloom.destroy(&guard);
            }
            if let Some(ref mut wind) = self.foliage_wind {
                wind.destroy(&guard);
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
            for &(img, alloc, view) in self.bindless_textures.iter().flatten() {
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
                guard.free_pooled_memory(alloc);
            }
            for &(_, img, alloc, view) in &self.retired_bindless_images {
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
                guard.free_pooled_memory(alloc);
            }

            for pso in [
                Some(&self.photon_pso),
                self.cluster_light_pso.as_ref(),
                self.sky_lut_pso.as_ref(),
                Some(&self.rt_pso),
                Some(&self.hist_build_pso),
                Some(&self.hist_resolve_pso),
                self.temporal_reproject_pso.as_ref(),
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
                (self.sky_lut_buf, self.sky_lut_mem),
                (self.dummy_post_f4_buf, self.dummy_post_f4_mem),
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
                    for (buf, alloc) in [
                        (b.blas_buf, b.blas_alloc),
                        (b.vtx_buf, b.vtx_alloc),
                        (b.idx_buf, b.idx_alloc),
                    ] {
                        (guard.dev_fns.destroy_buffer)(guard.device, buf, null());
                        guard.free_pooled_memory(alloc);
                    }
                }
            }
        }
    }
}
