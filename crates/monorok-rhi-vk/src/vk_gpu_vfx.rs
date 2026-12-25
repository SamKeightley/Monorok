//! Shared 65,536-Particle Persistent `DEVICE_LOCAL` GPU Compute VFX Pool (`VulkanGpuVfxPool`)
//! for `VulkanModernRasterPipeline` (`Hi-Z` / Reverse-Z depth collisions) and `VulkanRenderer`
//! (`G-Buffer` surface-normal collisions + `65,536`-slot Cascaded `SHARC` GI bounce lighting)
//! (`SPEC.md SHD-004`, `DESIGN.md D-033`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{
    GpuFrameUniforms, GpuVfxEmitterCmd, RhiError, GPU_VFX_POOL_CAPACITY, MAX_GPU_VFX_EMITTERS,
};

use crate::vk_common::{compile_cached_pso, CachedComputePso};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkCommandBufferBeginInfo, VkDescriptorBufferInfo,
    VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutBinding, VkDeviceMemory, VkMemoryBarrier,
    VkSubmitInfo, VkWriteDescriptorSet, VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_MEMORY_BARRIER,
    STYPE_SUBMIT_INFO, STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_renderer::FRAMES_IN_FLIGHT;
use crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

const VFX_PARTICLE_STRIDE: u64 = 48;
const VFX_SPRITE_STRIDE: u64 = 48;
const VFX_MAX_PER_TILE: u64 = 64;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuVfxPoolUniforms {
    cam_eye_fov: [f32; 4],
    cam_forward_aspect: [f32; 4],
    cam_right_dt: [f32; 4],
    cam_up_time: [f32; 4],
    sun_dir_lux: [f32; 4],
    sun_color_sky_int: [f32; 4],
    viewport_and_counts: [u32; 4],
    pool_config: [u32; 4],
}
const _: () = assert!(size_of::<GpuVfxPoolUniforms>() == 128);

struct MappedSlotBuf {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    mapped_addr: usize,
    cap_bytes: usize,
}

impl MappedSlotBuf {
    fn create(hw: &VulkanHardwareRuntime, cap_bytes: usize) -> Result<Self, RhiError> {
        let (buf, mem, mapped_addr, _) = hw.create_persistent_mapped_buffer(
            cap_bytes.max(64) as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
        )?;
        Ok(Self {
            buf,
            mem,
            mapped_addr,
            cap_bytes: cap_bytes.max(64),
        })
    }

    fn write_bytes(&self, src: &[u8]) {
        if self.mapped_addr == 0 || src.is_empty() {
            return;
        }
        let n = src.len().min(self.cap_bytes);
        // SAFETY: `mapped_addr .. + n` lies within the persistently mapped `HOST_COHERENT` buffer
        // synchronized via the parent pipeline's `FRAMES_IN_FLIGHT` timeline semaphore slot.
        unsafe {
            copy_nonoverlapping(src.as_ptr(), self.mapped_addr as *mut u8, n);
        }
    }
}

/// External pipeline VRAM buffer attachments bound into [`VulkanGpuVfxPool`].
#[derive(Clone, Copy)]
pub(crate) struct VfxPipelineAttachments {
    pub is_primary_renderer: bool,
    pub out_width: u32,
    pub out_height: u32,
    pub modern_depth_buf: VkBuffer,
    pub modern_depth_size: u64,
    pub modern_hiz_buf: VkBuffer,
    pub modern_hiz_size: u64,
    pub primary_gbuffer_buf: VkBuffer,
    pub primary_gbuffer_size: u64,
    pub primary_sharc_buf: VkBuffer,
    pub primary_sharc_size: u64,
    pub final_rgba_buf: VkBuffer,
    pub final_rgba_size: u64,
}

/// Per-frame dispatch parameters passed from `VulkanModernRasterPipeline` or `VulkanRenderer`.
pub(crate) struct VfxFrameDispatchCtx<'a> {
    pub uniforms: &'a GpuFrameUniforms,
    pub out_width: u32,
    pub out_height: u32,
    pub depth_width: u32,
    pub depth_height: u32,
    pub has_valid_scene_depth: bool,
    pub swap_bgra: bool,
    pub frame_idx: u32,
}

/// Persistent `65,536`-slot `DEVICE_LOCAL` GPU compute VFX simulation, collision, lighting, and
/// `16x16` screen-tile soft-particle compositor shared across `Modern` and `renderer` tiers.
pub(crate) struct VulkanGpuVfxPool {
    is_primary_renderer: bool,
    clear_pso: CachedComputePso,
    step_pso: CachedComputePso,
    composite_pso: CachedComputePso,
    desc_pool: VkDescriptorPool,
    desc_sets: [VkDescriptorSet; FRAMES_IN_FLIGHT],
    uni_uploads: Vec<MappedSlotBuf>,
    emitter_uploads: Vec<MappedSlotBuf>,
    pool_buf: VkBuffer,
    pool_mem: VkDeviceMemory,
    pool_size: u64,
    sprites_buf: VkBuffer,
    sprites_mem: VkDeviceMemory,
    sprites_size: u64,
    tile_bins_buf: VkBuffer,
    tile_bins_mem: VkDeviceMemory,
    tile_bins_size: u64,
    counters_buf: VkBuffer,
    counters_mem: VkDeviceMemory,
    dummy_buf: VkBuffer,
    dummy_mem: VkDeviceMemory,
    queued_emitters: Vec<GpuVfxEmitterCmd>,
    queued_dt_sec: f32,
    queued_pool_limit: u32,
    queued_reset: bool,
    has_live_particles: bool,
    last_active_limit: u32,
    dispatches_executed: u64,
}

fn vfx_tile_bins_bytes(width: u32, height: u32) -> u64 {
    let tiles = u64::from(width.max(1).div_ceil(16)) * u64::from(height.max(1).div_ceil(16));
    ((tiles + 8) + tiles * VFX_MAX_PER_TILE) * 4
}

fn vfx_sbo_binding(binding: u32) -> VkDescriptorSetLayoutBinding {
    VkDescriptorSetLayoutBinding {
        binding,
        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: 1,
        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
        p_immutable_samplers: null(),
    }
}

impl VulkanGpuVfxPool {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn create(
        hw: &VulkanHardwareRuntime,
        clear_spirv: &[u8],
        step_spirv: &[u8],
        composite_spirv: &[u8],
        att: &VfxPipelineAttachments,
    ) -> Result<Self, RhiError> {
        let bindings = [
            vfx_sbo_binding(3),
            vfx_sbo_binding(4),
            vfx_sbo_binding(5),
            vfx_sbo_binding(6),
            vfx_sbo_binding(7),
            vfx_sbo_binding(8),
            vfx_sbo_binding(9),
            vfx_sbo_binding(10),
            vfx_sbo_binding(11),
            vfx_sbo_binding(12),
            vfx_sbo_binding(13),
        ];
        let clear_pso = compile_cached_pso(hw, clear_spirv, "csClearGpuVfxBins", &bindings)?;
        let step_pso = compile_cached_pso(hw, step_spirv, "csStepAndCollideGpuVfxPool", &bindings)?;
        let composite_pso =
            compile_cached_pso(hw, composite_spirv, "csCompositeGpuVfxTiled", &bindings)?;

        let sbo_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let pool_size = u64::from(GPU_VFX_POOL_CAPACITY) * VFX_PARTICLE_STRIDE;
        let sprites_size = u64::from(GPU_VFX_POOL_CAPACITY) * VFX_SPRITE_STRIDE;
        let tile_bins_size = vfx_tile_bins_bytes(att.out_width, att.out_height);

        let (pool_buf, pool_mem) = hw.create_device_local_buffer(pool_size, sbo_rw, None, true)?;
        let (sprites_buf, sprites_mem) = hw.create_device_local_buffer(
            sprites_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (tile_bins_buf, tile_bins_mem) = hw.create_device_local_buffer(
            tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (counters_buf, counters_mem) = hw.create_device_local_buffer(
            64,
            sbo_rw | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            true,
        )?;
        let (dummy_buf, dummy_mem) = hw.create_device_local_buffer(64, sbo_rw, None, true)?;

        let mut uni_uploads = Vec::with_capacity(FRAMES_IN_FLIGHT);
        let mut emitter_uploads = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            uni_uploads.push(MappedSlotBuf::create(hw, size_of::<GpuVfxPoolUniforms>())?);
            emitter_uploads.push(MappedSlotBuf::create(
                hw,
                MAX_GPU_VFX_EMITTERS * size_of::<GpuVfxEmitterCmd>(),
            )?);
        }

        let pool_sizes = [VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: (FRAMES_IN_FLIGHT as u32) * 12,
        }];
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: FRAMES_IN_FLIGHT as u32,
            pool_size_count: 1,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool: VkDescriptorPool = 0;
        let mut desc_sets = [0u64; FRAMES_IN_FLIGHT];
        // SAFETY: Creates dedicated descriptor pool and allocates `FRAMES_IN_FLIGHT` VFX descriptor sets.
        unsafe {
            if (hw.dev_fns.create_descriptor_pool)(
                hw.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            ) != VK_SUCCESS
            {
                return Err(RhiError::BackendInitFailed);
            }
            let dsls = [clear_pso.dsl; FRAMES_IN_FLIGHT];
            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: FRAMES_IN_FLIGHT as u32,
                p_set_layouts: dsls.as_ptr(),
            };
            if (hw.dev_fns.allocate_descriptor_sets)(
                hw.device,
                addr_of!(ds_ai),
                desc_sets.as_mut_ptr(),
            ) != VK_SUCCESS
            {
                (hw.dev_fns.destroy_descriptor_pool)(hw.device, desc_pool, null());
                return Err(RhiError::BackendInitFailed);
            }
        }

        let created = Self {
            is_primary_renderer: att.is_primary_renderer,
            clear_pso,
            step_pso,
            composite_pso,
            desc_pool,
            desc_sets,
            uni_uploads,
            emitter_uploads,
            pool_buf,
            pool_mem,
            pool_size,
            sprites_buf,
            sprites_mem,
            sprites_size,
            tile_bins_buf,
            tile_bins_mem,
            tile_bins_size,
            counters_buf,
            counters_mem,
            dummy_buf,
            dummy_mem,
            queued_emitters: Vec::new(),
            queued_dt_sec: 0.0,
            queued_pool_limit: 0,
            queued_reset: true,
            has_live_particles: false,
            last_active_limit: 0,
            dispatches_executed: 0,
        };
        created.write_descriptors(hw, att);
        Ok(created)
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn write_descriptors(
        &self,
        hw: &VulkanHardwareRuntime,
        att: &VfxPipelineAttachments,
    ) {
        let mod_depth_bi = if !att.is_primary_renderer && att.modern_depth_buf != 0 {
            (att.modern_depth_buf, att.modern_depth_size.max(16))
        } else {
            (self.dummy_buf, 64)
        };
        let mod_hiz_bi = if !att.is_primary_renderer && att.modern_hiz_buf != 0 {
            (att.modern_hiz_buf, att.modern_hiz_size.max(16))
        } else {
            (self.dummy_buf, 64)
        };
        let primary_gb_bi = if att.is_primary_renderer && att.primary_gbuffer_buf != 0 {
            (att.primary_gbuffer_buf, att.primary_gbuffer_size.max(48))
        } else {
            (self.dummy_buf, 64)
        };
        let primary_sh_bi = if att.is_primary_renderer && att.primary_sharc_buf != 0 {
            (att.primary_sharc_buf, att.primary_sharc_size.max(16))
        } else {
            (self.dummy_buf, 64)
        };

        for slot_i in 0..FRAMES_IN_FLIGHT {
            let set = self.desc_sets[slot_i];
            let bis = [
                VkDescriptorBufferInfo {
                    buffer: self.uni_uploads[slot_i].buf,
                    offset: 0,
                    range: size_of::<GpuVfxPoolUniforms>() as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.emitter_uploads[slot_i].buf,
                    offset: 0,
                    range: self.emitter_uploads[slot_i].cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.pool_buf,
                    offset: 0,
                    range: self.pool_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.sprites_buf,
                    offset: 0,
                    range: self.sprites_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.tile_bins_buf,
                    offset: 0,
                    range: self.tile_bins_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.counters_buf,
                    offset: 0,
                    range: 64,
                },
                VkDescriptorBufferInfo {
                    buffer: mod_depth_bi.0,
                    offset: 0,
                    range: mod_depth_bi.1,
                },
                VkDescriptorBufferInfo {
                    buffer: mod_hiz_bi.0,
                    offset: 0,
                    range: mod_hiz_bi.1,
                },
                VkDescriptorBufferInfo {
                    buffer: primary_gb_bi.0,
                    offset: 0,
                    range: primary_gb_bi.1,
                },
                VkDescriptorBufferInfo {
                    buffer: primary_sh_bi.0,
                    offset: 0,
                    range: primary_sh_bi.1,
                },
                VkDescriptorBufferInfo {
                    buffer: att.final_rgba_buf,
                    offset: 0,
                    range: att.final_rgba_size.max(16),
                },
            ];
            let writes: Vec<VkWriteDescriptorSet> = bis
                .iter()
                .enumerate()
                .map(|(i, bi)| VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: set,
                    dst_binding: (3 + i) as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(*bi),
                    p_texel_buffer_view: null(),
                })
                .collect();
            // SAFETY: `bis` outlives `update_descriptor_sets` and caller guarantees `set` is idle.
            unsafe {
                (hw.dev_fns.update_descriptor_sets)(
                    hw.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    null(),
                );
            }
        }
    }

    pub(crate) fn resize_and_rebind(
        &mut self,
        hw: &VulkanHardwareRuntime,
        att: &VfxPipelineAttachments,
    ) -> Result<(), RhiError> {
        let needed_bins = vfx_tile_bins_bytes(att.out_width, att.out_height);
        if needed_bins != self.tile_bins_size || self.tile_bins_buf == 0 {
            // SAFETY: Caller invoked `device_wait_idle` prior to resizing resolution-dependent buffers.
            unsafe {
                if self.tile_bins_buf != 0 {
                    (hw.dev_fns.destroy_buffer)(hw.device, self.tile_bins_buf, null());
                    self.tile_bins_buf = 0;
                }
                if self.tile_bins_mem != 0 {
                    (hw.dev_fns.free_memory)(hw.device, self.tile_bins_mem, null());
                    self.tile_bins_mem = 0;
                }
            }
            self.tile_bins_size = 0;
            let (tb, tm) = hw.create_device_local_buffer(
                needed_bins,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
                true,
            )?;
            self.tile_bins_buf = tb;
            self.tile_bins_mem = tm;
            self.tile_bins_size = needed_bins;
        }
        self.write_descriptors(hw, att);
        Ok(())
    }

    pub(crate) fn queue_emitters(
        &mut self,
        emitters: &[GpuVfxEmitterCmd],
        dt_sec: f32,
        active_pool_limit: u32,
        reset_pool: bool,
    ) {
        self.queued_emitters.clear();
        self.queued_emitters
            .extend_from_slice(&emitters[..emitters.len().min(MAX_GPU_VFX_EMITTERS)]);
        self.queued_dt_sec = dt_sec.clamp(0.0, 0.25);
        self.queued_pool_limit = active_pool_limit.min(GPU_VFX_POOL_CAPACITY);
        self.queued_reset |= reset_pool;
        if reset_pool && emitters.is_empty() {
            self.has_live_particles = false;
            self.last_active_limit = 0;
        } else if !self.queued_emitters.is_empty() && self.queued_pool_limit > 0 {
            self.has_live_particles = true;
            self.last_active_limit = self.last_active_limit.max(self.queued_pool_limit);
        }
    }

    #[must_use]
    pub(crate) fn has_pending_work(&self) -> bool {
        (!self.queued_emitters.is_empty() && self.queued_pool_limit > 0)
            || (self.has_live_particles && self.last_active_limit > 0)
    }

    #[must_use]
    pub(crate) const fn dispatches_executed(&self) -> u64 {
        self.dispatches_executed
    }

    /// Records `csClearGpuVfxBins` -> `csStepAndCollideGpuVfxPool` -> `csCompositeGpuVfxTiled`
    /// inline into `cmd_buf` right after 3D shading / `FSR` upscaling (`0` CPU readbacks!).
    #[allow(clippy::too_many_lines)]
    pub(crate) unsafe fn record_frame_dispatches(
        &mut self,
        hw: &VulkanHardwareRuntime,
        cmd_buf: VkCommandBuffer,
        slot_idx: usize,
        ctx: &VfxFrameDispatchCtx<'_>,
    ) {
        if !self.has_pending_work() {
            self.queued_reset = false;
            return;
        }
        let active_limit = if self.queued_pool_limit > 0 {
            self.queued_pool_limit
        } else {
            self.last_active_limit
        }
        .clamp(1, GPU_VFX_POOL_CAPACITY);
        self.last_active_limit = active_limit;

        let em_cnt = self.queued_emitters.len().min(MAX_GPU_VFX_EMITTERS);
        if em_cnt > 0 {
            // SAFETY: `GpuVfxEmitterCmd` is a 128-byte `#[repr(C, align(16))]` POD struct.
            let em_bytes = unsafe {
                std::slice::from_raw_parts(
                    self.queued_emitters.as_ptr().cast::<u8>(),
                    em_cnt * size_of::<GpuVfxEmitterCmd>(),
                )
            };
            self.emitter_uploads[slot_idx].write_bytes(em_bytes);
        }

        let mut mode_flags = 0u32;
        if self.is_primary_renderer {
            mode_flags |= 1;
            mode_flags |= 4; // SHARC GI cache available
        }
        if ctx.has_valid_scene_depth {
            mode_flags |= 2;
        }
        if ctx.swap_bgra {
            mode_flags |= 8;
        }
        if self.queued_reset {
            mode_flags |= 16;
        }

        let u = ctx.uniforms;
        let vfx_uni = GpuVfxPoolUniforms {
            cam_eye_fov: u.camera_eye_fov,
            cam_forward_aspect: u.camera_forward_aspect,
            cam_right_dt: [
                u.camera_right_exposure[0],
                u.camera_right_exposure[1],
                u.camera_right_exposure[2],
                self.queued_dt_sec,
            ],
            cam_up_time: u.camera_up_time,
            sun_dir_lux: u.sun_dir_lux,
            sun_color_sky_int: [
                u.sun_color_fog_density[0],
                u.sun_color_fog_density[1],
                u.sun_color_fog_density[2],
                u.fog_params[3],
            ],
            viewport_and_counts: [
                ctx.out_width.max(1),
                ctx.out_height.max(1),
                ctx.depth_width.max(1),
                ctx.depth_height.max(1),
            ],
            pool_config: [active_limit, em_cnt as u32, mode_flags, ctx.frame_idx],
        };
        // SAFETY: `GpuVfxPoolUniforms` is a 128-byte `#[repr(C, align(16))]` POD struct.
        let uni_bytes = unsafe { std::slice::from_raw_parts(addr_of!(vfx_uni).cast::<u8>(), 128) };
        self.uni_uploads[slot_idx].write_bytes(uni_bytes);

        self.queued_dt_sec = 0.0;
        self.queued_reset = false;

        let rw_bar = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        let set = self.desc_sets[slot_idx];
        let tiles_x = ctx.out_width.max(1).div_ceil(16);
        let tiles_y = ctx.out_height.max(1).div_ceil(16);
        let num_tiles = tiles_x * tiles_y;

        // SAFETY: Records 3-pass compute VFX simulation + depth collision + tiled compositing into `cmd_buf`.
        unsafe {
            (hw.dev_fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(rw_bar).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            // Pass V0: Clear VFX tile bins & telemetry counters
            (hw.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.clear_pso.pipeline,
            );
            (hw.dev_fns.cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.clear_pso.pipe_layout,
                0,
                1,
                addr_of!(set),
                0,
                null(),
            );
            (hw.dev_fns.cmd_dispatch)(cmd_buf, num_tiles.max(8).div_ceil(256), 1, 1);

            (hw.dev_fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(rw_bar).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            // Pass V1: Step persistent `65K` VRAM particles, collide against `Hi-Z`/`G-Buffer`, light via `SHARC` GI, bin to `16x16` tiles
            (hw.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.step_pso.pipeline,
            );
            (hw.dev_fns.cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.step_pso.pipe_layout,
                0,
                1,
                addr_of!(set),
                0,
                null(),
            );
            (hw.dev_fns.cmd_dispatch)(cmd_buf, active_limit.div_ceil(64), 1, 1);

            (hw.dev_fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(rw_bar).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            // Pass V2: Early-exit `16x16` tiled soft-particle compositor into `final_rgba_buf`
            (hw.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.composite_pso.pipeline,
            );
            (hw.dev_fns.cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.composite_pso.pipe_layout,
                0,
                1,
                addr_of!(set),
                0,
                null(),
            );
            (hw.dev_fns.cmd_dispatch)(cmd_buf, tiles_x, tiles_y, 1);
        }
        self.dispatches_executed += 1;
    }

    /// Reads back `[alive_particles, depth_collisions, visible_sprites, spawned_this_frame]` for diagnostics/tests.
    pub(crate) fn readback_counters(
        &self,
        hw: &VulkanHardwareRuntime,
    ) -> Result<[u32; 4], RhiError> {
        let (stage_b, stage_m) =
            hw.create_host_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        // SAFETY: Synchronizes GPU, copies 16 bytes from `counters_buf` to `stage_b`, maps, and frees `stage_b`.
        unsafe {
            let _ = (hw.dev_fns.device_wait_idle)(hw.device);
            let _ = (hw.dev_fns.reset_command_pool)(hw.device, hw.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (hw.dev_fns.begin_command_buffer)(hw.command_buffer, addr_of!(begin));
            let c0 = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 16,
            };
            (hw.dev_fns.cmd_copy_buffer)(
                hw.command_buffer,
                self.counters_buf,
                stage_b,
                1,
                addr_of!(c0),
            );
            let _ = (hw.dev_fns.end_command_buffer)(hw.command_buffer);
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(hw.command_buffer),
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let _ = (hw.dev_fns.queue_submit)(hw.queue, 1, addr_of!(submit), 0);
            let _ = (hw.dev_fns.queue_wait_idle)(hw.queue);

            let mut out = [0u32; 4];
            let mut ptr: *mut c_void = null_mut();
            if (hw.dev_fns.map_memory)(hw.device, stage_m, 0, 16, 0, addr_of_mut!(ptr))
                == VK_SUCCESS
                && !ptr.is_null()
            {
                copy_nonoverlapping(ptr.cast::<u32>(), out.as_mut_ptr(), 4);
                (hw.dev_fns.unmap_memory)(hw.device, stage_m);
            }
            (hw.dev_fns.destroy_buffer)(hw.device, stage_b, null());
            (hw.dev_fns.free_memory)(hw.device, stage_m, null());
            Ok(out)
        }
    }

    pub(crate) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
        // SAFETY: Caller invoked `device_wait_idle` during pipeline teardown.
        unsafe {
            for up in self.uni_uploads.iter().chain(self.emitter_uploads.iter()) {
                if up.mapped_addr != 0 {
                    (hw.dev_fns.unmap_memory)(hw.device, up.mem);
                }
                if up.buf != 0 {
                    (hw.dev_fns.destroy_buffer)(hw.device, up.buf, null());
                }
                if up.mem != 0 {
                    (hw.dev_fns.free_memory)(hw.device, up.mem, null());
                }
            }
            if self.desc_pool != 0 {
                (hw.dev_fns.destroy_descriptor_pool)(hw.device, self.desc_pool, null());
                self.desc_pool = 0;
            }
            for pso in [&self.clear_pso, &self.step_pso, &self.composite_pso] {
                if pso.pipeline != 0 {
                    (hw.dev_fns.destroy_pipeline)(hw.device, pso.pipeline, null());
                }
                if pso.pipe_layout != 0 {
                    (hw.dev_fns.destroy_pipeline_layout)(hw.device, pso.pipe_layout, null());
                }
                if pso.dsl != 0 {
                    (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, pso.dsl, null());
                }
                if pso.shader_mod != 0 {
                    (hw.dev_fns.destroy_shader_module)(hw.device, pso.shader_mod, null());
                }
            }
            for (buf, mem) in [
                (&mut self.pool_buf, &mut self.pool_mem),
                (&mut self.sprites_buf, &mut self.sprites_mem),
                (&mut self.tile_bins_buf, &mut self.tile_bins_mem),
                (&mut self.counters_buf, &mut self.counters_mem),
                (&mut self.dummy_buf, &mut self.dummy_mem),
            ] {
                if *buf != 0 {
                    (hw.dev_fns.destroy_buffer)(hw.device, *buf, null());
                    *buf = 0;
                }
                if *mem != 0 {
                    (hw.dev_fns.free_memory)(hw.device, *mem, null());
                    *mem = 0;
                }
            }
        }
    }
}
