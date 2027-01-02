//! Resource upload, atlas streaming, pipeline toggle, skinning registration, and deformable BLAS
//! methods for [`VulkanRenderer`].

use std::ffi::c_void;

mod features;
mod uploads;

use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{CompressedTextureAsset, RhiError};

use crate::vk_common::{
    pack_mipmapped_array_layer_stage, update_rgba8_2d_image_in_place,
    upload_bindless_2d_images_batch,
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

use super::types::{sbo_binding, QueuedTileUpdate};
use super::{VulkanRenderer, MAX_BINDLESS_3D_TEXTURES};

pub(super) fn rt_descriptor_bindings() -> [VkDescriptorSetLayoutBinding; 22] {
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
}
