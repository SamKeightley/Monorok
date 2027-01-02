//! Resource upload, atlas streaming, pipeline toggle, skinning registration, and deformable BLAS
//! methods for [`VulkanRenderer`].

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{
    CompressedTextureAsset, GpuAnomalyGust, GpuBindSkinVertex, GpuFogVolume, GpuFoliageBindVertex,
    GpuMaterial, RhiError, MAX_GPU_FOG_VOLUMES,
};

use crate::vk_common::{
    compile_cached_pso, pack_mipmapped_array_layer_stage, pack_mipmapped_atlas_tile_stage,
    prepare_unbuilt_persistent_blas_ex, update_mipmapped_rgba8_atlas_tile,
    update_rgba8_2d_image_in_place, upload_bindless_2d_images_batch, PersistentBlasEntry,
};
use crate::vk_hal::imp::{
    VkBufferCopy, VkCommandBufferBeginInfo, VkDescriptorSetLayoutBinding, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkSemaphoreWaitInfo, VkSubmitInfo, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_IMAGE_MEMORY_BARRIER, STYPE_SEMAPHORE_WAIT_INFO, STYPE_SUBMIT_INFO,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_rt::{
    VkBufferImageCopy, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
};
use crate::GpuRtMeshAsset;

use super::aaa_passes::{
    DualKawaseBloomState, FoliageWindGpuState, QueuedFoliageWindJob, RtFroxelFogState,
};
use super::types::{
    is_caustic_material, sbo_binding, QueuedGpuSkinJob, QueuedMeshStream, QueuedTileUpdate,
    RendererVertex,
};
use super::{VulkanRenderer, MAX_BINDLESS_3D_TEXTURES};

fn rt_descriptor_bindings() -> [VkDescriptorSetLayoutBinding; 22] {
    [
        VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        sbo_binding(1),
        sbo_binding(2),
        sbo_binding(3),
        sbo_binding(4),
        sbo_binding(5),
        sbo_binding(6),
        sbo_binding(7),
        sbo_binding(8),
        VkDescriptorSetLayoutBinding {
            binding: 9,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 10,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        sbo_binding(11),
        sbo_binding(12),
        sbo_binding(13),
        sbo_binding(14),
        VkDescriptorSetLayoutBinding {
            binding: 15,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 16,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 17,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 18,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 19,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: MAX_BINDLESS_3D_TEXTURES,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
        sbo_binding(20),
        sbo_binding(21),
    ]
}

impl VulkanRenderer {
    #[must_use]
    pub const fn atlas_tile_px(&self) -> u32 {
        self.atlas_tile_px
    }

    #[must_use]
    pub const fn atlas_mip_levels(&self) -> u32 {
        self.atlas_mip_levels
    }

    #[must_use]
    pub const fn pbr_tile_capacity(&self) -> u32 {
        let tp = if self.atlas_tile_px < 16 {
            16
        } else {
            self.atlas_tile_px
        };
        (self.atlas_w / tp) * (self.atlas_h / tp)
    }

    #[must_use]
    pub const fn ui_tile_capacity(&self) -> u32 {
        let tp = if self.ui_atlas_tile_px < 16 {
            16
        } else {
            self.ui_atlas_tile_px
        };
        (self.ui_atlas_w / tp) * (self.ui_atlas_h / tp)
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.blas_entries.len()
    }

    #[must_use]
    pub const fn hires_3d_layer_capacity(&self) -> u32 {
        self.hires_array_layers
    }

    #[must_use]
    pub const fn bindless_3d_texture_capacity(&self) -> u32 {
        MAX_BINDLESS_3D_TEXTURES
    }

    /// Uploads a batch of native `BC1`–`BC7` / `RGBA8` / `BGRA8` variable-resolution (`up to 4K`)
    /// multi-mip 2D textures into `gBindlessTextures[start_slot..]` (`0` `vkDeviceWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `start_slot` is out of range or VRAM upload fails.
    pub fn upload_bindless_textures_batch(
        &mut self,
        start_slot: u32,
        assets: &[&CompressedTextureAsset],
    ) -> Result<(), RhiError> {
        if start_slot >= MAX_BINDLESS_3D_TEXTURES {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let max_count = (MAX_BINDLESS_3D_TEXTURES - start_slot) as usize;
        let capped = &assets[..assets.len().min(max_count)];
        if capped.is_empty() {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let uploaded = upload_bindless_2d_images_batch(&guard, capped)?;
        drop(guard);

        let retire_tl = self.last_submitted_timeline;
        for (idx, (img, mem, view)) in uploaded.into_iter().enumerate() {
            let slot_u32 = start_slot + idx as u32;
            if let Some((old_img, old_mem, old_view)) =
                self.bindless_textures[slot_u32 as usize].replace((img, mem, view))
            {
                self.retired_bindless_images
                    .push((retire_tl, old_img, old_mem, old_view));
            }
            for rs in &mut self.ring_slots {
                if !rs.dirty_bindless_slots.contains(&slot_u32) {
                    rs.dirty_bindless_slots.push(slot_u32);
                }
            }
        }
        Ok(())
    }

    /// Replaces a single bindless 2D texture slot (`0..2048`) in `gBindlessTextures`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `slot_index` is out of range or VRAM upload fails.
    pub fn update_bindless_texture(
        &mut self,
        slot_index: u32,
        asset: &CompressedTextureAsset,
    ) -> Result<(), RhiError> {
        self.upload_bindless_textures_batch(slot_index, &[asset])
    }

    /// Reads back ONLY the single `48`-byte `G-Buffer` sample at `(px_x, px_y)` and returns
    /// `Some([world_x, world_y, world_z, hit_dist])` on primary surface hits (`None` on sky) (`TOOL-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn read_gbuffer_hit_at_px(
        &self,
        px_x: u32,
        px_y: u32,
    ) -> Result<Option<[f32; 4]>, RhiError> {
        if self.width == 0 || self.height == 0 || self.gbuffer_buf == 0 {
            return Ok(None);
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
        let byte_off = u64::from(sy * rw + sx) * 48;
        if byte_off + 48 > self.gbuffer_size {
            return Ok(None);
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_b, stage_m) =
            guard.create_host_buffer(48, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        // SAFETY: Copies 48 bytes (`1` `GpuGbufferSample` pixel) from `gbuffer_buf` to `stage_b`.
        let raw_floats = unsafe {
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
                size: 48,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.gbuffer_buf,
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
            let mut vals = [0.0_f32; 12];
            let mut ptr: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(guard.device, stage_m, 0, 48, 0, addr_of_mut!(ptr))
                == VK_SUCCESS
                && !ptr.is_null()
            {
                copy_nonoverlapping(ptr.cast::<f32>(), vals.as_mut_ptr(), 12);
                (guard.dev_fns.unmap_memory)(guard.device, stage_m);
            }
            (guard.dev_fns.destroy_buffer)(guard.device, stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, stage_m, null());
            vals
        };
        drop(guard);

        let hit_tag = raw_floats[11].to_bits() >> 28;
        if hit_tag < 2 || raw_floats[3] <= 0.001 {
            Ok(None)
        } else {
            Ok(Some([
                raw_floats[8],
                raw_floats[9],
                raw_floats[10],
                raw_floats[3],
            ]))
        }
    }

    /// Queues a `512×512` mipmapped `2D_ARRAY` 3D material layer update (`gHiResPbrArray`).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `layer_index` exceeds capacity.
    pub fn queue_hires_3d_layer_update(
        &mut self,
        layer_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if self.hires_array_img == 0 || layer_index >= self.hires_array_layers {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_hires_updates
            .iter_mut()
            .find(|u| u.tile_index == layer_index)
        {
            existing.src_w = src_w;
            existing.src_h = src_h;
            existing.rgba8.clear();
            existing.rgba8.extend_from_slice(rgba8);
        } else {
            self.queued_hires_updates.push(QueuedTileUpdate {
                tile_index: layer_index,
                src_w,
                src_h,
                rgba8: rgba8.to_vec(),
            });
        }
        Ok(())
    }

    /// Uploads a batch of `512×512` mipmapped 3D hero texture layers (`(w, h, rgba8)`) into
    /// `self.hires_array_img` in bounded `<= 32 MiB` staging chunks during level initialization.
    ///
    /// # Errors
    /// Returns [`RhiError`] on staging or transfer failure.
    #[allow(clippy::too_many_lines)]
    pub fn upload_hires_3d_layers_batch(
        &mut self,
        layers: &[(u32, u32, &[u8])],
    ) -> Result<(), RhiError> {
        const MAX_BATCH: usize = 32 * 1024 * 1024;
        if layers.is_empty() || self.hires_array_img == 0 {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let capped = &layers[..layers.len().min(self.hires_array_layers as usize)];
        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: self.hires_array_mips.max(1),
            base_array_layer: 0,
            layer_count: self.hires_array_layers.max(1),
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

        let mut cursor = 0usize;
        while cursor < capped.len() {
            let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
            let mut regions: Vec<VkBufferImageCopy> = Vec::with_capacity(64);
            while cursor < capped.len() {
                let aligned = (stage_bytes.len() + 15) & !15;
                let (sw, sh, sbytes) = capped[cursor];
                let (packed, regs) = pack_mipmapped_array_layer_stage(
                    self.hires_array_side,
                    self.hires_array_mips,
                    cursor as u32,
                    sw,
                    sh,
                    sbytes,
                    aligned as u64,
                );
                if !regions.is_empty() && aligned + packed.len() > MAX_BATCH {
                    break;
                }
                stage_bytes.resize(aligned, 0);
                stage_bytes.extend_from_slice(&packed);
                regions.extend(regs);
                cursor += 1;
            }
            let (stage_buf, stage_mem) = guard.create_host_buffer(
                stage_bytes.len().max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Some(&stage_bytes),
            )?;
            // SAFETY: Submits bounded staging copy into `self.hires_array_img`.
            unsafe {
                let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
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
                    regions.len() as u32,
                    regions.as_ptr(),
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
        Ok(())
    }

    /// Updates one of the two `6×1` sky cubemap strip textures (`slot = 0` or `1`) in place.
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid slot or transfer error.
    pub fn update_sky_cubemap_strip(
        &mut self,
        slot: usize,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if slot >= 2 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if self.last_submitted_timeline > 0 {
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(guard.timeline_semaphore),
                p_values: addr_of!(self.last_submitted_timeline),
            };
            // SAFETY: Waits for in-flight frame before modifying `sky_strips[slot]`.
            unsafe {
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
            }
        }
        update_rgba8_2d_image_in_place(
            &guard,
            self.sky_strips[slot].0,
            self.sky_strip_w,
            self.sky_strip_h,
            src_w,
            src_h,
            rgba8,
        )?;
        self.sky_strips_ready[slot] = true;
        Ok(())
    }

    pub fn clear_sky_cubemaps(&mut self) {
        self.sky_strips_ready = [false, false];
    }

    #[must_use]
    pub const fn sky_cubemaps_ready(&self) -> bool {
        self.sky_strips_ready[0] && self.sky_strips_ready[1]
    }

    /// Updates the scrolling 2D sky cloud dome texture (`gSkyCloudsTex`) in place.
    ///
    /// # Errors
    /// Returns [`RhiError`] on transfer error.
    pub fn update_sky_clouds_image(
        &mut self,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if self.last_submitted_timeline > 0 {
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(guard.timeline_semaphore),
                p_values: addr_of!(self.last_submitted_timeline),
            };
            // SAFETY: Waits for in-flight frame before modifying `sky_clouds_img`.
            unsafe {
                let _ =
                    (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 15_000_000_000);
            }
        }
        update_rgba8_2d_image_in_place(
            &guard,
            self.sky_clouds_img,
            self.sky_clouds_side,
            self.sky_clouds_side,
            src_w,
            src_h,
            rgba8,
        )?;
        self.sky_clouds_ready = true;
        Ok(())
    }

    pub fn clear_sky_clouds(&mut self) {
        self.sky_clouds_ready = false;
    }

    #[must_use]
    pub const fn sky_clouds_ready(&self) -> bool {
        self.sky_clouds_ready
    }

    /// Compiles and attaches `csBuildClusteredLightGrid` (`16 × 9 × 24` 3D clustered frustum light culling).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_clustered_light_grid(&mut self, cluster_spirv: &[u8]) -> Result<(), RhiError> {
        let rt_bindings = rt_descriptor_bindings();
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            cluster_spirv,
            "csBuildClusteredLightGrid",
            &rt_bindings,
        )?;
        drop(guard);
        self.cluster_light_pso = Some(pso);
        Ok(())
    }

    /// Compiles and attaches `csGenerateSkyLut` (unified `64×32` per-frame equirectangular Sky LUT).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_sky_lut(&mut self, sky_lut_spirv: &[u8]) -> Result<(), RhiError> {
        let rt_bindings = rt_descriptor_bindings();
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(&guard, sky_lut_spirv, "csGenerateSkyLut", &rt_bindings)?;
        drop(guard);
        self.sky_lut_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_sky_lut(&self) -> bool {
        self.sky_lut_pso.is_some()
    }

    /// Compiles and attaches `csSvgfTemporalReproject` (1-sample/thread split temporal pass
    /// eliminating the 4× redundant temporal work inside the `16×16` LDS À-Trous halo).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_temporal_reproject(&mut self, temporal_spirv: &[u8]) -> Result<(), RhiError> {
        let post_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            sbo_binding(9),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            temporal_spirv,
            "csSvgfTemporalReproject",
            &post_bindings,
        )?;
        drop(guard);
        self.temporal_reproject_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_temporal_reproject(&self) -> bool {
        self.temporal_reproject_pso.is_some()
    }

    /// Compiles and attaches hardware-ray-shadowed temporal `80×45×48` 3D Froxel Volumetric Fog
    /// (`csInjectAndTemporalFroxelFogRt` + `csMarchFroxelRayTransmittance`) composited in linear
    /// HDR pre-tonemap inside Pass 2B.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or VRAM allocation fails.
    pub fn enable_rt_froxel_fog(
        &mut self,
        inject_rt_spirv: &[u8],
        march_spirv: &[u8],
    ) -> Result<(), RhiError> {
        if self.ring_slots.len() < 2 {
            return Err(RhiError::BackendInitFailed);
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if let Some(mut old) = self.rt_froxel_fog.take() {
            // SAFETY: Waits for GPU idle before destroying a replaced froxel fog state.
            unsafe {
                let _ = (guard.dev_fns.device_wait_idle)(guard.device);
                old.destroy(&guard);
            }
        }
        let tlas_slots = [self.ring_slots[0].tlas, self.ring_slots[1].tlas];
        let lights_bufs = [
            self.ring_slots[0].lights_upload.buf,
            self.ring_slots[1].lights_upload.buf,
        ];
        let lights_cap = self.ring_slots[0].lights_upload.cap_bytes as u64;
        let state = RtFroxelFogState::create(
            &guard,
            inject_rt_spirv,
            march_spirv,
            tlas_slots,
            lights_bufs,
            lights_cap,
        )?;
        drop(guard);
        self.rt_froxel_fog = Some(state);
        self.desc_epoch = self.desc_epoch.wrapping_add(1);
        Ok(())
    }

    #[must_use]
    pub const fn has_rt_froxel_fog(&self) -> bool {
        self.rt_froxel_fog.is_some()
    }

    /// Updates active localized volumetric fog volumes (`GpuFogVolume`) for RT Froxel Fog.
    pub fn set_fog_volumes(&mut self, volumes: &[GpuFogVolume]) {
        if let Some(ref mut fog) = self.rt_froxel_fog {
            fog.fog_volumes.clear();
            let capped = volumes.len().min(MAX_GPU_FOG_VOLUMES);
            fog.fog_volumes.extend_from_slice(&volumes[..capped]);
        }
    }

    #[must_use]
    pub fn fog_volumes(&self) -> &[GpuFogVolume] {
        self.rt_froxel_fog
            .as_ref()
            .map_or(&[], |f| f.fog_volumes.as_slice())
    }

    /// Compiles and attaches the 5-Mip Physically Based Karis + Dual-Kawase HDR Bloom Pyramid
    /// (`csBloomDownsampleKaris` + `csBloomUpsampleDualKawase`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or VRAM allocation fails.
    pub fn enable_dual_kawase_bloom(
        &mut self,
        down_spirv: &[u8],
        up_spirv: &[u8],
    ) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if let Some(mut old) = self.dual_kawase_bloom.take() {
            // SAFETY: Waits for GPU idle before destroying a replaced bloom pyramid.
            unsafe {
                let _ = (guard.dev_fns.device_wait_idle)(guard.device);
                old.destroy(&guard);
            }
        }
        let state = DualKawaseBloomState::create(
            &guard,
            down_spirv,
            up_spirv,
            self.width,
            self.height,
            self.gbuffer_buf,
            self.gbuffer_size,
            self.atrous_buf,
            self.atrous_size,
        )?;
        drop(guard);
        self.dual_kawase_bloom = Some(state);
        self.desc_epoch = self.desc_epoch.wrapping_add(1);
        Ok(())
    }

    #[must_use]
    pub const fn has_dual_kawase_bloom(&self) -> bool {
        self.dual_kawase_bloom.is_some()
    }

    /// Compiles and attaches `csDeformFoliageWind` for GPU-compute foliage & grass wind
    /// deformation with exact `currPos`/`prevPos` SVGF motion vectors and batched BLAS refit.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or buffer allocation fails.
    pub fn enable_foliage_wind(&mut self, wind_spirv: &[u8]) -> Result<(), RhiError> {
        if self.deform_gpu_pos_buf == 0 || self.deform_gpu_pos_cap == 0 {
            return Err(RhiError::OutOfDeviceMemory);
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if let Some(mut old) = self.foliage_wind.take() {
            // SAFETY: Waits for GPU idle before destroying a replaced foliage wind state.
            unsafe {
                let _ = (guard.dev_fns.device_wait_idle)(guard.device);
                old.destroy(&guard);
            }
        }
        let bind_cap = (self.deform_gpu_pos_cap as usize / 12)
            .saturating_mul(size_of::<GpuFoliageBindVertex>())
            .max(64 * 1024);
        let state = FoliageWindGpuState::create(
            &guard,
            wind_spirv,
            self.verts_buf,
            self.verts_size,
            self.deform_gpu_pos_buf,
            self.deform_gpu_pos_cap,
            bind_cap,
        )?;
        drop(guard);
        self.foliage_wind = Some(state);
        Ok(())
    }

    #[must_use]
    pub const fn has_foliage_wind(&self) -> bool {
        self.foliage_wind.is_some() && self.deform_gpu_pos_buf != 0
    }

    /// Uploads bind-pose foliage vertices (`position`, `normal`, `uv`, `bend_weight`, `packed_color`)
    /// once into GPU memory for deformable `mesh_index`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or bind buffer is full.
    pub fn register_foliage_wind_mesh(
        &mut self,
        mesh_index: usize,
        bind_verts: &[GpuFoliageBindVertex],
    ) -> Result<(), RhiError> {
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let v_count = entry.vertex_count;
        let Some(ref mut fw) = self.foliage_wind else {
            return Err(RhiError::OutOfDeviceMemory);
        };
        fw.register_mesh(mesh_index, v_count, bind_verts)
    }

    /// Sets active localized anomaly/vortex wind gust centers (up to 16) for `csDeformFoliageWind`.
    pub fn set_anomaly_gusts(&mut self, gusts: &[GpuAnomalyGust]) {
        if let Some(ref mut fw) = self.foliage_wind {
            fw.anomaly_gusts.clear();
            fw.anomaly_gusts
                .extend_from_slice(&gusts[..gusts.len().min(16)]);
        }
    }

    /// Queues an inline GPU compute foliage wind + batched BLAS refit dispatch for `mesh_index`.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if foliage wind is not enabled or `mesh_index` is unregistered.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_foliage_wind_dispatch(
        &mut self,
        mesh_index: usize,
        wind_vel: [f32; 2],
        curr_time: f32,
        prev_time: f32,
        gust_strength: f32,
        stiffness: f32,
        mesh_phase: f32,
        bend_scale: f32,
    ) -> Result<(), RhiError> {
        let Some(ref mut fw) = self.foliage_wind else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !fw.has_mesh(mesh_index) {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = fw
            .queued_jobs
            .iter_mut()
            .find(|j| j.mesh_index == mesh_index)
        {
            existing.wind_vel = wind_vel;
            existing.curr_time = curr_time;
            existing.prev_time = prev_time;
            existing.gust_strength = gust_strength;
            existing.stiffness = stiffness;
            existing.mesh_phase = mesh_phase;
            existing.bend_scale = bend_scale;
        } else {
            fw.queued_jobs.push(QueuedFoliageWindJob {
                mesh_index,
                wind_vel,
                curr_time,
                prev_time,
                gust_strength,
                stiffness,
                mesh_phase,
                bend_scale,
            });
        }
        Ok(())
    }

    /// Overrides surface rain wetness (`0.0..=1.0`, or `< 0.0` for auto from `weather_mode`)
    /// and puddle coverage (`0.0..=1.0`, or `< 0.0` for auto).
    pub fn set_rain_wetness_overrides(&mut self, rain_wetness: f32, puddle_coverage: f32) {
        self.rain_wetness_override = rain_wetness;
        self.puddle_coverage_override = puddle_coverage;
    }

    /// Compiles and attaches `csSkinVerticesBatch` for inline zero-readback GPU skeletal skinning.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_gpu_skinning(&mut self, skin_batch_spirv: &[u8]) -> Result<(), RhiError> {
        let skin_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            skin_batch_spirv,
            "csSkinVerticesBatch",
            &skin_bindings,
        )?;
        drop(guard);
        self.skin_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_skinning(&self) -> bool {
        self.skin_pso.is_some() && self.skin_bind_upload.is_some() && self.deform_gpu_pos_buf != 0
    }

    /// Compiles and attaches `csFsrEasuRcasUpscale` (`shaders/temporal_upscale_fsr.slang`) for
    /// zero-reallocation dynamic sub-native 3D upsampling (`REN-H06`).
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

    /// Sets the dynamic 3D render resolution scale (`0.50..=1.0`) and `RCAS` sharpness (`0.0..=1.0`)
    /// with **zero** `vkDeviceWaitIdle` or VRAM reallocations (`REN-H06`).
    pub fn set_render_scale(&mut self, scale: f32, sharpness: f32) {
        self.render_scale = scale.clamp(0.50, 1.0);
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Uploads static bind-pose vertices + bone weights for deformable `mesh_index` once into
    /// persistent GPU memory so subsequent frames stream only compact `4×4` bone palettes.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid or `skin_bind_upload` is full.
    pub fn register_mesh_skin_bind(
        &mut self,
        mesh_index: usize,
        bind_verts: &[GpuBindSkinVertex],
    ) -> Result<(), RhiError> {
        if self.mesh_skin_ranges.contains_key(&mesh_index) {
            return Ok(());
        }
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable || bind_verts.len() != entry.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let Some(ref bind_up) = self.skin_bind_upload else {
            return Err(RhiError::OutOfDeviceMemory);
        };
        let byte_off = (self.skin_bind_cursor as usize) * size_of::<GpuBindSkinVertex>();
        let byte_len = std::mem::size_of_val(bind_verts);
        if byte_off + byte_len > bind_up.cap_bytes {
            return Err(RhiError::OutOfDeviceMemory);
        }
        // SAFETY: `GpuBindSkinVertex` is a 64-byte `#[repr(C, align(16))]` POD struct.
        let bytes =
            unsafe { std::slice::from_raw_parts(bind_verts.as_ptr().cast::<u8>(), byte_len) };
        bind_up.write_at(byte_off, bytes);
        let first_bv = self.skin_bind_cursor;
        self.skin_bind_cursor += bind_verts.len() as u32;
        self.mesh_skin_ranges
            .insert(mesh_index, (first_bv, bind_verts.len() as u32));
        Ok(())
    }

    /// Queues an inline GPU compute skinning + `BLAS` refit job for `mesh_index` to execute in
    /// the next [`Self::render_frame`] command buffer with zero CPU vertex loops or readbacks.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` has no registered bind buffer or bone palettes are invalid.
    pub fn queue_gpu_skin_dispatch(
        &mut self,
        mesh_index: usize,
        curr_bones: &[[[f32; 4]; 4]],
        prev_bones: &[[[f32; 4]; 4]],
    ) -> Result<(), RhiError> {
        if !self.has_gpu_skinning()
            || !self.mesh_skin_ranges.contains_key(&mesh_index)
            || curr_bones.is_empty()
            || prev_bones.len() != curr_bones.len()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_gpu_skin_jobs
            .iter_mut()
            .find(|j| j.mesh_index == mesh_index)
        {
            existing.curr_bones.clear();
            existing.curr_bones.extend_from_slice(curr_bones);
            existing.prev_bones.clear();
            existing.prev_bones.extend_from_slice(prev_bones);
        } else {
            self.queued_gpu_skin_jobs.push(QueuedGpuSkinJob {
                mesh_index,
                curr_bones: curr_bones.to_vec(),
                prev_bones: prev_bones.to_vec(),
            });
        }
        Ok(())
    }

    /// Uploads a batch of initial `tile_px × tile_px` PBR tiles into `self.pbr_atlas_img` in
    /// bounded `<= 32 MiB` staging chunks without allocating a full `8192×8192` CPU buffer.
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid tile indices or staging failure.
    #[allow(clippy::too_many_lines)]
    pub fn upload_pbr_tiles_batch(&mut self, tiles: &[Vec<u8>]) -> Result<(), RhiError> {
        const MAX_BATCH: usize = 32 * 1024 * 1024;
        if tiles.is_empty() {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let safe_tile = self.atlas_tile_px.max(16);
        let max_tiles = self.pbr_tile_capacity() as usize;
        let capped = &tiles[..tiles.len().min(max_tiles)];

        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: self.atlas_mip_levels.max(1),
            base_array_layer: 0,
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
            image: self.pbr_atlas_img,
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
            image: self.pbr_atlas_img,
            subresource_range: range,
        };

        let mut cursor = 0usize;
        while cursor < capped.len() {
            let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
            let mut regions: Vec<VkBufferImageCopy> = Vec::with_capacity(128);
            while cursor < capped.len() {
                let aligned = (stage_bytes.len() + 15) & !15;
                let (packed, regs) = pack_mipmapped_atlas_tile_stage(
                    self.atlas_w,
                    self.atlas_h,
                    safe_tile,
                    self.atlas_mip_levels,
                    cursor as u32,
                    safe_tile,
                    safe_tile,
                    &capped[cursor],
                    aligned as u64,
                )?;
                if !regions.is_empty() && aligned + packed.len() > MAX_BATCH {
                    break;
                }
                stage_bytes.resize(aligned, 0);
                stage_bytes.extend_from_slice(&packed);
                regions.extend(regs);
                cursor += 1;
            }
            let (stage_buf, stage_mem) = guard.create_host_buffer(
                stage_bytes.len().max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Some(&stage_bytes),
            )?;
            // SAFETY: Submits bounded staging copy into `self.pbr_atlas_img` and waits on transfer completion.
            unsafe {
                let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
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
                    self.pbr_atlas_img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    regions.len() as u32,
                    regions.as_ptr(),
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
        Ok(())
    }

    /// Uploads a batch of initial `1024×1024` 2D UI sprite/font sheets `(w, h, rgba8)` into
    /// `self.ui_atlas_img` in bounded `<= 32 MiB` staging chunks during pipeline initialization so
    /// live gameplay frames do not incur multi-frame UI atlas upload hitches.
    ///
    /// # Errors
    /// Returns [`RhiError`] on staging or transfer failure.
    #[allow(clippy::too_many_lines)]
    pub fn upload_ui_tiles_batch(&mut self, tiles: &[(u32, u32, &[u8])]) -> Result<(), RhiError> {
        const MAX_BATCH: usize = 32 * 1024 * 1024;
        if tiles.is_empty() || self.ui_atlas_img == 0 {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let safe_tile = self.ui_atlas_tile_px.max(16);
        let max_tiles = self.ui_tile_capacity() as usize;
        let capped = &tiles[..tiles.len().min(max_tiles)];

        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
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
            image: self.ui_atlas_img,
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
            image: self.ui_atlas_img,
            subresource_range: range,
        };

        let mut cursor = 0usize;
        while cursor < capped.len() {
            let mut stage_bytes: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
            let mut regions: Vec<VkBufferImageCopy> = Vec::with_capacity(64);
            while cursor < capped.len() {
                let aligned = (stage_bytes.len() + 15) & !15;
                let (sw, sh, sbytes) = capped[cursor];
                let (packed, regs) = pack_mipmapped_atlas_tile_stage(
                    self.ui_atlas_w,
                    self.ui_atlas_h,
                    safe_tile,
                    1,
                    cursor as u32,
                    sw,
                    sh,
                    sbytes,
                    aligned as u64,
                )?;
                if !regions.is_empty() && aligned + packed.len() > MAX_BATCH {
                    break;
                }
                stage_bytes.resize(aligned, 0);
                stage_bytes.extend_from_slice(&packed);
                regions.extend(regs);
                cursor += 1;
            }
            let (stage_buf, stage_mem) = guard.create_host_buffer(
                stage_bytes.len().max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Some(&stage_bytes),
            )?;
            // SAFETY: Submits bounded staging copy into `self.ui_atlas_img` and waits on transfer completion.
            unsafe {
                let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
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
                    self.ui_atlas_img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    regions.len() as u32,
                    regions.as_ptr(),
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
        Ok(())
    }

    /// Queues a `1024×1024` high-resolution 2D UI sprite/font tile update to execute inline inside
    /// the next [`Self::render_frame`] command buffer (`0` pipeline rebuilds, `0` `vkDeviceWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `tile_index` exceeds `self.ui_tile_capacity()`.
    pub fn queue_ui_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if self.ui_atlas_img == 0 || tile_index >= self.ui_tile_capacity() {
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

    /// Appends newly streamed runtime meshes (`BLAS`es + packed vertex/triangle slices) into `self`
    /// in place WITHOUT destroying existing level `BLAS`es, PBR/UI atlases, compute PSOs, or temporal
    /// `ReSTIR GI` / `SHARC` / auto-exposure history!
    ///
    /// # Errors
    /// Returns [`RhiError`] if pre-allocated slack capacity is exceeded (caller falls back to rebuild).
    #[allow(clippy::too_many_lines)]
    pub fn append_meshes(
        &mut self,
        meshes: &[GpuRtMeshAsset],
        deformable_flags: &[bool],
        opaque_flags: &[bool],
    ) -> Result<(), RhiError> {
        if meshes.is_empty() {
            return Ok(());
        }
        let mut new_verts: Vec<RendererVertex> = Vec::new();
        let mut new_tris: Vec<[u32; 4]> = Vec::new();
        let base_vtx = self.total_packed_verts;
        let base_tri = self.total_packed_tris;
        let mut extra_deform_pos = 0usize;
        let mut extra_deform_ssbo = 0usize;

        for (mi, mesh) in meshes.iter().enumerate() {
            if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let first_vtx = base_vtx + (new_verts.len() as u32);
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                new_verts.push(RendererVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                    prev_position: pos,
                    packed_color: 0,
                });
            }
            for tri in mesh.indices.chunks_exact(3) {
                new_tris.push([
                    first_vtx + tri[0],
                    first_vtx + tri[1],
                    first_vtx + tri[2],
                    0,
                ]);
            }
            if deformable_flags.get(mi).copied().unwrap_or(false) {
                extra_deform_pos += mesh.positions.len() * 12;
                extra_deform_ssbo += mesh.positions.len() * size_of::<RendererVertex>();
            }
        }

        let vtx_dst_off = u64::from(base_vtx) * (size_of::<RendererVertex>() as u64);
        let vtx_byte_len = std::mem::size_of_val(new_verts.as_slice()) as u64;
        let tri_dst_off = u64::from(base_tri) * (size_of::<[u32; 4]>() as u64);
        let tri_byte_len = std::mem::size_of_val(new_tris.as_slice()) as u64;

        if vtx_dst_off + vtx_byte_len > self.verts_size
            || tri_dst_off + tri_byte_len > self.tris_size
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        if extra_deform_ssbo > 0 {
            let need_pos = self.pending_deform_pos_bytes.len() + extra_deform_pos;
            let need_ssbo = self.pending_deform_ssbo_bytes.len() + extra_deform_ssbo;
            if (need_pos as u64) > self.deform_gpu_pos_cap {
                return Err(RhiError::OutOfDeviceMemory);
            }
            for slot in &self.ring_slots {
                let pos_cap = slot.deform_pos_upload.as_ref().map_or(0, |u| u.cap_bytes);
                let ssbo_cap = slot.deform_ssbo_upload.as_ref().map_or(0, |u| u.cap_bytes);
                if need_pos > pos_cap || need_ssbo > ssbo_cap {
                    return Err(RhiError::OutOfDeviceMemory);
                }
            }
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        let mut built_entries = Vec::with_capacity(meshes.len());
        let mut blas_builds = Vec::with_capacity(meshes.len());
        let mut cur_vtx = base_vtx;
        let mut cur_tri = base_tri;
        for (mi, mesh) in meshes.iter().enumerate() {
            let deformable = deformable_flags.get(mi).copied().unwrap_or(false);
            let opaque = opaque_flags.get(mi).copied().unwrap_or(true);
            let (entry, build_desc) = prepare_unbuilt_persistent_blas_ex(
                &guard, &rt, mesh, deformable, opaque, cur_vtx, cur_tri,
            )?;
            if deformable
                && entry.build_scratch_size.max(entry.update_scratch_size) > self.deform_scratch_cap
            {
                // Clean up newly created BLASes and trigger slack growth rebuild.
                // SAFETY: Releases unreferenced BLAS handles and pooled buffers prepared in this failed batch.
                unsafe {
                    (rt.destroy_as)(guard.device, entry.blas, null());
                    for (b, alloc) in [
                        (entry.blas_buf, entry.blas_alloc),
                        (entry.vtx_buf, entry.vtx_alloc),
                        (entry.idx_buf, entry.idx_alloc),
                    ] {
                        if b != 0 {
                            (guard.dev_fns.destroy_buffer)(guard.device, b, null());
                        }
                        guard.free_pooled_memory(alloc);
                    }
                    for prev in built_entries {
                        let prev: PersistentBlasEntry = prev;
                        (rt.destroy_as)(guard.device, prev.blas, null());
                        for (b, alloc) in [
                            (prev.blas_buf, prev.blas_alloc),
                            (prev.vtx_buf, prev.vtx_alloc),
                            (prev.idx_buf, prev.idx_alloc),
                        ] {
                            if b != 0 {
                                (guard.dev_fns.destroy_buffer)(guard.device, b, null());
                            }
                            guard.free_pooled_memory(alloc);
                        }
                    }
                }
                return Err(RhiError::OutOfDeviceMemory);
            }
            cur_vtx += entry.vertex_count;
            cur_tri += entry.prim_count;
            built_entries.push(entry);
            blas_builds.push(build_desc);
        }

        // Allocate ONE shared batch scratch buffer for all newly streamed BLAS builds.
        let sum_scratch: u64 = blas_builds
            .iter()
            .map(|b| (b.build_scratch_size.max(256) + 255) & !255)
            .sum();
        let max_scratch: u64 = blas_builds
            .iter()
            .map(|b| (b.build_scratch_size.max(256) + 255) & !255)
            .max()
            .unwrap_or(256);
        let scratch_cap = sum_scratch.min(8 * 1024 * 1024).max(max_scratch);
        let (scratch_buf, scratch_mem, scratch_raw) = guard.create_bda_buffer(
            &rt,
            scratch_cap + 256,
            crate::vk_hal::imp::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
        )?;
        let scratch_addr = (scratch_raw + 255) & !255;

        // Stage appended vertex + triangle slices for zero-stall inline transfer + BLAS build
        // inside the next `render_frame` command buffer (`0` `vkQueueWaitIdle`, `0` extra submits)!
        let stage_total = (vtx_byte_len + tri_byte_len) as usize;
        let mut stage_vec = Vec::with_capacity(stage_total);
        // SAFETY: `new_verts` and `new_tris` are contiguous `#[repr(C, align(16))]` POD slices.
        unsafe {
            stage_vec.extend_from_slice(std::slice::from_raw_parts(
                new_verts.as_ptr().cast::<u8>(),
                vtx_byte_len as usize,
            ));
            stage_vec.extend_from_slice(std::slice::from_raw_parts(
                new_tris.as_ptr().cast::<u8>(),
                tri_byte_len as usize,
            ));
        }
        let (stage_buf, stage_mem) = guard.create_host_buffer(
            stage_total.max(16) as u64,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(&stage_vec),
        )?;
        drop(guard);

        self.queued_mesh_streams.push(QueuedMeshStream {
            stage_buf,
            stage_mem,
            vtx_copy: VkBufferCopy {
                src_offset: 0,
                dst_offset: vtx_dst_off,
                size: vtx_byte_len,
            },
            tri_copy: VkBufferCopy {
                src_offset: vtx_byte_len,
                dst_offset: tri_dst_off,
                size: tri_byte_len,
            },
            blas_builds,
            scratch_buf,
            scratch_mem,
            scratch_addr,
            scratch_cap,
        });

        for (mi, entry) in built_entries.into_iter().enumerate() {
            let opaque = opaque_flags.get(mi).copied().unwrap_or(true);
            if entry.deformable {
                let pos_off = self.pending_deform_pos_bytes.len();
                let ssbo_off = self.pending_deform_ssbo_bytes.len();
                self.blas_deform_offsets.push((pos_off, ssbo_off));
                self.pending_deform_pos_bytes
                    .resize(pos_off + (entry.vertex_count as usize) * 12, 0);
                self.pending_deform_ssbo_bytes.resize(
                    ssbo_off + (entry.vertex_count as usize) * size_of::<RendererVertex>(),
                    0,
                );
            } else {
                self.blas_deform_offsets.push((0, 0));
            }
            self.blas_entries.push(entry);
            self.blas_opaque_flags.push(opaque);
        }
        self.total_packed_verts = cur_vtx;
        self.total_packed_tris = cur_tri;
        Ok(())
    }

    #[must_use]
    pub fn in_flight_ring_size(&self) -> usize {
        self.ring_slots.len()
    }

    #[must_use]
    pub const fn per_frame_vk_allocations(&self) -> u64 {
        0
    }

    #[must_use]
    pub const fn frames_rendered(&self) -> u64 {
        self.frames_rendered
    }

    #[must_use]
    pub const fn blas_refits_executed(&self) -> u64 {
        self.blas_refits_executed
    }

    #[must_use]
    pub const fn mesh_streams_executed(&self) -> u64 {
        self.mesh_streams_executed
    }

    #[must_use]
    pub const fn zero_copy_presents(&self) -> u64 {
        self.zero_copy_presents
    }

    /// Stages an updated `GpuMaterial` table in CPU memory for race-free per-slot upload on each
    /// idle `FrameInFlightSlot` (zero CPU/GPU data race against frame `N-1`'s live material reads,
    /// zero `BLAS` rebuilds, zero temporal GI resets!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `materials` is empty or exceeds capacity.
    pub fn update_materials(&mut self, materials: &[GpuMaterial]) -> Result<(), RhiError> {
        let byte_len = std::mem::size_of_val(materials);
        if materials.is_empty() || byte_len > self.mats_cap_bytes {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        self.cached_materials.clear();
        self.cached_materials.extend_from_slice(materials);
        self.materials_generation = self.materials_generation.wrapping_add(1).max(1);
        self.mat_is_particle.clear();
        self.mat_is_particle
            .extend(materials.iter().map(|m| m.splat_params[3] >= 0.5));
        self.mat_is_caustic.clear();
        self.mat_is_caustic
            .extend(materials.iter().map(is_caustic_material));
        Ok(())
    }

    /// Queues a mipmapped `tile_index` update to execute inline inside the next [`Self::render_frame`]
    /// command buffer (`0` `vkAllocateMemory`, `0` extra `vkQueueSubmit`, `0` `vkQueueWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `tile_index` is out of bounds.
    pub fn queue_pbr_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        let safe_tile = self.atlas_tile_px.max(16);
        let grid_dim = (self.atlas_w / safe_tile).max(1);
        let ty = tile_index / grid_dim;
        if self.pbr_atlas_img == 0 || ty >= (self.atlas_h / safe_tile).max(1) {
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

    /// Queues an in-place deformable `BLAS` refit (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`)
    /// to execute inline inside the next [`Self::render_frame`] command buffer before `TLAS` build
    /// (`0` `vkAllocateMemory`, `0` extra `vkQueueSubmit`, `0` `vkQueueWaitIdle`!).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn queue_deformable_blas_refit(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_prev(mesh_index, new_positions, new_positions, new_normals)
    }

    /// Updates a single `tile_index` inside the mipmapped PBR/sprite `VkImage` atlas in place
    /// without rebuilding `BLAS`es or resetting temporal GI reservoirs.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `tile_index` is out of bounds or image upload fails.
    pub fn update_pbr_atlas_tile(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        update_mipmapped_rgba8_atlas_tile(
            &guard,
            self.pbr_atlas_img,
            self.atlas_w,
            self.atlas_h,
            self.atlas_tile_px,
            self.atlas_mip_levels,
            tile_index,
            src_w,
            src_h,
            rgba8,
        )
    }

    /// Executes an in-place hardware `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit on a
    /// deformable/skinned `BLAS` (`REN-H05`, `ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn refit_deformable_blas(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_prev(mesh_index, new_positions, new_positions, new_normals)
    }

    /// Stages an in-place hardware `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refit on a
    /// deformable/skinned `BLAS`, encoding both current (`new_positions`) and previous-frame
    /// (`prev_positions`) vertex positions into pre-allocated scratch memory (`0` CPU/GPU
    /// allocations, `0` `vkQueueWaitIdle` stalls!) to execute inside the next [`Self::render_frame`]
    /// command buffer (`REN-H05`, `ANIM-003`, `GEN-008`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn refit_deformable_blas_with_prev(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        prev_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_attributes_ex(
            mesh_index,
            new_positions,
            prev_positions,
            new_normals,
            None,
            None,
            false,
        )
    }

    /// Stages a deformable/sprite `BLAS` update with optional per-vertex flipbook `new_uvs` and
    /// `packed_colors`, using `BUILD` when UVs/colors are provided and in-place `UPDATE` otherwise.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    pub fn refit_deformable_blas_with_attributes(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        prev_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
        new_uvs: Option<&[[f32; 2]]>,
        packed_colors: Option<&[u32]>,
    ) -> Result<u64, RhiError> {
        self.refit_deformable_blas_with_attributes_ex(
            mesh_index,
            new_positions,
            prev_positions,
            new_normals,
            new_uvs,
            packed_colors,
            new_uvs.is_some() || packed_colors.is_some(),
        )
    }

    /// Stages a deformable/sprite `BLAS` update with explicit `full_rebuild` control:
    /// - `full_rebuild = false`: in-place `VK_BUILD_AS_MODE_UPDATE_KHR` refit (fast for grass sway / skinning)
    /// - `full_rebuild = true`: full `VK_BUILD_AS_MODE_BUILD_KHR` rebuild (for cell repacking / teleporting quads).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or vertex count mismatches.
    #[allow(clippy::too_many_arguments)]
    pub fn refit_deformable_blas_with_attributes_ex(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        prev_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
        new_uvs: Option<&[[f32; 2]]>,
        packed_colors: Option<&[u32]>,
        full_rebuild: bool,
    ) -> Result<u64, RhiError> {
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable || new_positions.len() != entry.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let (pos_off, ssbo_off) = self.blas_deform_offsets[mesh_index];
        let v_count = new_positions.len();
        let pos_byte_len = v_count * 12;
        let ssbo_stride = size_of::<RendererVertex>();
        let ssbo_byte_len = v_count * ssbo_stride;
        if pos_off + pos_byte_len > self.pending_deform_pos_bytes.len()
            || ssbo_off + ssbo_byte_len > self.pending_deform_ssbo_bytes.len()
        {
            return Err(RhiError::OutOfDeviceMemory);
        }

        // SAFETY: `new_positions` is a contiguous `&[[f32; 3]]` POD slice of `pos_byte_len` bytes,
        // and each `RendererVertex` is a 48-byte `#[repr(C, align(16))]` POD struct written in bounds.
        unsafe {
            copy_nonoverlapping(
                new_positions.as_ptr().cast::<u8>(),
                self.pending_deform_pos_bytes.as_mut_ptr().add(pos_off),
                pos_byte_len,
            );
            let dst_base = self.pending_deform_ssbo_bytes.as_mut_ptr().add(ssbo_off);
            for (i, &pos) in new_positions.iter().enumerate() {
                let prev_pos = prev_positions.get(i).copied().unwrap_or(pos);
                let nrm = new_normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = new_uvs
                    .and_then(|u| u.get(i).copied())
                    .unwrap_or(entry.uvs[i]);
                let packed_color = packed_colors.and_then(|c| c.get(i).copied()).unwrap_or(0);
                let packed = RendererVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                    prev_position: prev_pos,
                    packed_color,
                };
                copy_nonoverlapping(
                    addr_of!(packed).cast::<u8>(),
                    dst_base.add(i * ssbo_stride),
                    ssbo_stride,
                );
            }
        }

        if let Some(existing) = self
            .pending_blas_refits
            .iter_mut()
            .find(|(mi, _)| *mi == mesh_index)
        {
            existing.1 |= full_rebuild;
        } else {
            self.pending_blas_refits.push((mesh_index, full_rebuild));
        }
        self.blas_refits_executed += 1;
        Ok(self.blas_refits_executed)
    }
}
