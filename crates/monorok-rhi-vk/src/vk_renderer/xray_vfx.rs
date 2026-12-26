//! X-Ray GPU particle simulation and GPU VFX pool methods for [`VulkanRenderer`].

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, null};

use monorok_rhi::{GpuVfxEmitterCmd, GpuXrayParticleDispatch, RhiError};

use crate::vk_common::{compile_cached_pso, CachedComputePso};
use crate::vk_gpu_vfx::{VfxPipelineAttachments, VulkanGpuVfxPool};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkDescriptorBufferInfo, VkDeviceMemory, VkMemoryBarrier,
    VkSemaphoreWaitInfo, VulkanHardwareRuntime, STYPE_MEMORY_BARRIER, STYPE_SEMAPHORE_WAIT_INFO,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT,
};
use crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

use super::types::{
    alloc_persistent_upload, emit_batched_blas_refits, sbo_binding, sbo_write,
    GpuXrayParticleExpandUniforms, GpuXrayParticleSpanGpu, RendererFramePrep,
    XrayGpuParticleSimState, VK_ACCESS_AS_READ_BIT_KHR, VK_ACCESS_TRANSFER_READ_BIT,
    VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
};
use super::VulkanRenderer;

impl VulkanRenderer {
    /// Compiles and attaches all 7 compute kernels from `shaders/xray_particles_gpu.slang` for
    /// zero-readback GPU X-Ray particle simulation + deformable `BLAS` quad expansion.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V PSO compilation or initial VRAM buffer allocation fails.
    #[allow(clippy::too_many_lines)]
    pub fn enable_xray_gpu_particles(&mut self, spirvs: &[&[u8]; 7]) -> Result<(), RhiError> {
        if self.xray_sim.is_some() {
            return Ok(());
        }
        let sim_bindings = [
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
            sbo_binding(10),
            sbo_binding(11),
        ];
        let exp_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;
        let write_pso = compile_cached_pso(&guard, spirvs[0], "csParticleWrite", &sim_bindings)?;
        let player_pso = compile_cached_pso(&guard, spirvs[1], "csParticlePlayer", &sim_bindings)?;
        let main_pso =
            compile_cached_pso(&guard, spirvs[2], "csParticleEffectMain", &sim_bindings)?;
        let child_pso =
            compile_cached_pso(&guard, spirvs[3], "csParticleEffectChild", &sim_bindings)?;
        let finish_pso = compile_cached_pso(&guard, spirvs[4], "csParticleFinish", &sim_bindings)?;
        let expand_pso =
            compile_cached_pso(&guard, spirvs[5], "csParticleExpandQuads", &exp_bindings)?;
        let clear_tail_pso =
            compile_cached_pso(&guard, spirvs[6], "csParticleClearTailQuads", &exp_bindings)?;

        if self.deform_gpu_pos_buf == 0 {
            let cap = 4 * 1024 * 1024u64;
            let (buf, mem) = guard.create_device_local_buffer(
                cap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                None,
                false,
            )?;
            self.deform_gpu_pos_buf = buf;
            self.deform_gpu_pos_mem = mem;
            self.deform_gpu_pos_cap = cap;
        }
        if self.deform_scratch_buf == 0 {
            let cap = 8 * 1024 * 1024u64;
            let (sb, sm, sr) = guard.create_bda_buffer(
                &rt,
                cap + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            self.deform_scratch_buf = sb;
            self.deform_scratch_mem = sm;
            self.deform_scratch_addr = (sr + 255) & !255;
            self.deform_scratch_cap = cap;
        }

        let init_emitters_bytes: u64 = 64 * 1024;
        let init_action_states_bytes: u64 = 128 * 1024;
        let init_particles_bytes: u64 = 512 * 1024;
        let init_players_bytes: u64 = 32 * 1024;
        let init_items_bytes: u64 = 64 * 1024;
        let init_pools_bytes: u64 = 16 * 1024;
        let init_status_bytes: u64 = 16 * 1024;
        let init_render_data_bytes: u64 = 512 * 1024;

        let sbo_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let (static_buf, static_mem) = guard.create_device_local_buffer(64, sbo_rw, None, true)?;
        let (collision_buf, collision_mem) =
            guard.create_device_local_buffer(64, sbo_rw, None, true)?;
        let (emitters_buf, emitters_mem) =
            guard.create_device_local_buffer(init_emitters_bytes, sbo_rw, None, true)?;
        let (action_states_buf, action_states_mem) =
            guard.create_device_local_buffer(init_action_states_bytes, sbo_rw, None, true)?;
        let (particles_buf, particles_mem) =
            guard.create_device_local_buffer(init_particles_bytes, sbo_rw, None, true)?;
        let (players_buf, players_mem) =
            guard.create_device_local_buffer(init_players_bytes, sbo_rw, None, true)?;
        let (items_buf, items_mem) =
            guard.create_device_local_buffer(init_items_bytes, sbo_rw, None, true)?;
        let (pools_buf, pools_mem) =
            guard.create_device_local_buffer(init_pools_bytes, sbo_rw, None, true)?;
        let (status_buf, status_mem) = guard.create_device_local_buffer(
            init_status_bytes,
            sbo_rw | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            true,
        )?;
        let (render_data_buf, render_data_mem) =
            guard.create_device_local_buffer(init_render_data_bytes, sbo_rw, None, true)?;

        for slot in &mut self.ring_slots {
            if slot.xray_uni_upload.is_none() {
                slot.xray_uni_upload = Some(alloc_persistent_upload(
                    &guard,
                    64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_inputs_upload.is_none() {
                slot.xray_inputs_upload = Some(alloc_persistent_upload(
                    &guard,
                    256 * 1024,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_exp_uni_upload.is_none() {
                slot.xray_exp_uni_upload = Some(alloc_persistent_upload(
                    &guard,
                    64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_spans_upload.is_none() {
                slot.xray_spans_upload = Some(alloc_persistent_upload(
                    &guard,
                    4_096 * size_of::<GpuXrayParticleSpanGpu>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_clears_upload.is_none() {
                slot.xray_clears_upload = Some(alloc_persistent_upload(
                    &guard,
                    1_024 * size_of::<GpuXrayParticleSpanGpu>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?);
            }
            if slot.xray_status_readback.is_none() {
                slot.xray_status_readback = Some(alloc_persistent_upload(
                    &guard,
                    16 * 1024,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    None,
                )?);
            }
        }
        drop(guard);

        self.xray_sim = Some(XrayGpuParticleSimState {
            write_pso,
            player_pso,
            main_pso,
            child_pso,
            finish_pso,
            expand_pso,
            clear_tail_pso,
            buf_generation: 1,
            static_epoch: 0,
            static_actions_off: 0,
            static_perm_off: 0,
            static_grad_off: 0,
            static_buf,
            static_mem,
            static_size: 64,
            collision_epoch: 0,
            collision_cells_off: 0,
            collision_cell_tris_off: 0,
            collision_tris_off: 0,
            collision_buf,
            collision_mem,
            collision_size: 64,
            emitters_buf,
            emitters_mem,
            emitters_size: init_emitters_bytes,
            action_states_buf,
            action_states_mem,
            action_states_size: init_action_states_bytes,
            particles_buf,
            particles_mem,
            particles_size: init_particles_bytes,
            players_buf,
            players_mem,
            players_size: init_players_bytes,
            items_buf,
            items_mem,
            items_size: init_items_bytes,
            pools_buf,
            pools_mem,
            pools_size: init_pools_bytes,
            status_buf,
            status_mem,
            status_size: init_status_bytes,
            render_data_buf,
            render_data_mem,
            render_data_size: init_render_data_bytes,
        });
        Ok(())
    }

    #[must_use]
    pub const fn has_xray_gpu_particles(&self) -> bool {
        self.xray_sim.is_some()
    }

    pub fn queue_xray_particle_dispatch(&mut self, dispatch: GpuXrayParticleDispatch) {
        self.queued_xray_dispatches.push(dispatch);
    }

    #[must_use]
    pub fn latest_xray_particle_status(&self) -> Option<(u64, &[u32])> {
        self.latest_xray_status
            .as_ref()
            .map(|(ep, words)| (*ep, words.as_slice()))
    }

    pub(super) fn vfx_attachments(&self) -> VfxPipelineAttachments {
        VfxPipelineAttachments {
            is_primary_renderer: true,
            out_width: self.width,
            out_height: self.height,
            modern_depth_buf: 0,
            modern_depth_size: 0,
            modern_hiz_buf: 0,
            modern_hiz_size: 0,
            primary_gbuffer_buf: self.gbuffer_buf,
            primary_gbuffer_size: self.gbuffer_size,
            primary_sharc_buf: self.radiance_cache_buf,
            primary_sharc_size: self.radiance_cache_size,
            final_rgba_buf: self.final_rgba_buf,
            final_rgba_size: self.final_rgba_size,
        }
    }

    /// Attaches the persistent `65,536`-particle `DEVICE_LOCAL` GPU compute VFX pool with
    /// `G-Buffer` surface-normal depth collisions and `65,536`-slot Cascaded `SHARC` GI bounce lighting.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V PSO compilation or VRAM buffer allocation fails.
    pub fn enable_gpu_vfx_pool(
        &mut self,
        clear_spirv: &[u8],
        step_spirv: &[u8],
        composite_spirv: &[u8],
    ) -> Result<(), RhiError> {
        if self.gpu_vfx_pool.is_some() {
            return Ok(());
        }
        let att = self.vfx_attachments();
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pool =
            VulkanGpuVfxPool::create(&guard, clear_spirv, step_spirv, composite_spirv, &att)?;
        drop(guard);
        self.gpu_vfx_pool = Some(pool);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_vfx_pool(&self) -> bool {
        self.gpu_vfx_pool.is_some()
    }

    pub fn queue_gpu_vfx_emitters(
        &mut self,
        emitters: &[GpuVfxEmitterCmd],
        dt_sec: f32,
        active_pool_limit: u32,
        reset_pool: bool,
    ) {
        if let Some(ref mut pool) = self.gpu_vfx_pool {
            pool.queue_emitters(emitters, dt_sec, active_pool_limit, reset_pool);
        }
    }

    #[must_use]
    pub fn gpu_vfx_dispatches_executed(&self) -> u64 {
        self.gpu_vfx_pool
            .as_ref()
            .map_or(0, VulkanGpuVfxPool::dispatches_executed)
    }

    /// Reads back `[alive_particles, depth_collisions, visible_sprites, spawned_this_frame]`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if no GPU VFX pool is attached or staging synchronization fails.
    pub fn readback_gpu_vfx_counters(&self) -> Result<[u32; 4], RhiError> {
        let Some(ref pool) = self.gpu_vfx_pool else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        pool.readback_counters(&guard)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn prepare_xray_particle_dispatch(
        &mut self,
        guard: &VulkanHardwareRuntime,
        slot_idx: usize,
    ) -> Result<Option<(GpuXrayParticleDispatch, bool)>, RhiError> {
        if self.queued_xray_dispatches.is_empty() {
            return Ok(None);
        }
        let mut drained = std::mem::take(&mut self.queued_xray_dispatches);
        let mut any_reset = false;
        let mut latest_static = None;
        let mut latest_collision = None;
        for d in &mut drained {
            any_reset |= d.reset_state;
            if let Some(st) = d.static_tables.take() {
                latest_static = Some(st);
            }
            if let Some(ct) = d.collision_tables.take() {
                latest_collision = Some(ct);
            }
        }
        let Some(mut last_disp) = drained.pop() else {
            return Ok(None);
        };
        last_disp.static_tables = latest_static;
        last_disp.collision_tables = latest_collision;
        let Some(ref mut sim) = self.xray_sim else {
            return Ok(None);
        };

        let need_static = last_disp
            .static_tables
            .as_ref()
            .is_some_and(|t| !t.words.is_empty() && t.epoch != sim.static_epoch);
        let need_coll = last_disp
            .collision_tables
            .as_ref()
            .is_some_and(|t| !t.words.is_empty() && t.epoch != sim.collision_epoch);
        let req_emit = u64::from(last_disp.emitter_capacity.max(1)) * 128;
        let req_act = u64::from(last_disp.action_state_dwords.max(4)) * 4;
        let req_part = u64::from(last_disp.particle_capacity.max(1)) * 80;
        let req_play = u64::from(last_disp.player_capacity.max(1)) * 64;
        let req_item = u64::from(last_disp.item_capacity.max(1)) * 64;
        let req_pool = u64::from(last_disp.pool_capacity.max(1)) * 32;
        let req_stat = u64::from(last_disp.player_capacity.max(4)) * 4;
        let req_rend = u64::from(last_disp.particle_capacity.max(1)) * 96;
        let need_state_grow = req_emit > sim.emitters_size
            || req_act > sim.action_states_size
            || req_part > sim.particles_size
            || req_play > sim.players_size
            || req_item > sim.items_size
            || req_pool > sim.pools_size
            || req_stat > sim.status_size
            || req_rend > sim.render_data_size;

        let req_inp = (last_disp.frame_input_words.len().max(16)) * 4;
        let req_spn = last_disp.quad_spans.len().max(16) * size_of::<GpuXrayParticleSpanGpu>();
        let req_clr = last_disp.pool_clears.len().max(16) * size_of::<GpuXrayParticleSpanGpu>();
        let req_rb = (last_disp.player_capacity.max(16) as usize) * 4;
        if req_inp
            > self.ring_slots[slot_idx]
                .xray_inputs_upload
                .as_ref()
                .map_or(0, |u| u.cap_bytes)
        {
            if let Some(old) = self.ring_slots[slot_idx].xray_inputs_upload.take() {
                // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow upload buffer.
                unsafe {
                    if old.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                    }
                    (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                    (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                }
            }
            self.ring_slots[slot_idx].xray_inputs_upload = Some(alloc_persistent_upload(
                guard,
                (req_inp * 2).max(256 * 1024),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?);
        }
        if req_spn
            > self.ring_slots[slot_idx]
                .xray_spans_upload
                .as_ref()
                .map_or(0, |u| u.cap_bytes)
        {
            if let Some(old) = self.ring_slots[slot_idx].xray_spans_upload.take() {
                // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow upload buffer.
                unsafe {
                    if old.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                    }
                    (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                    (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                }
            }
            self.ring_slots[slot_idx].xray_spans_upload = Some(alloc_persistent_upload(
                guard,
                (req_spn * 2).max(128 * 1024),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?);
        }
        if req_clr
            > self.ring_slots[slot_idx]
                .xray_clears_upload
                .as_ref()
                .map_or(0, |u| u.cap_bytes)
        {
            if let Some(old) = self.ring_slots[slot_idx].xray_clears_upload.take() {
                // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow upload buffer.
                unsafe {
                    if old.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                    }
                    (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                    (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                }
            }
            self.ring_slots[slot_idx].xray_clears_upload = Some(alloc_persistent_upload(
                guard,
                (req_clr * 2).max(32 * 1024),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?);
        }
        if req_rb
            > self.ring_slots[slot_idx]
                .xray_status_readback
                .as_ref()
                .map_or(0, |u| u.cap_bytes)
        {
            if let Some(old) = self.ring_slots[slot_idx].xray_status_readback.take() {
                // SAFETY: `slot_idx` finished on GPU above; safe to unmap & grow readback buffer.
                unsafe {
                    if old.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, old.mem);
                    }
                    (guard.dev_fns.destroy_buffer)(guard.device, old.buf, null());
                    (guard.dev_fns.free_memory)(guard.device, old.mem, null());
                }
            }
            self.ring_slots[slot_idx].xray_status_readback = Some(alloc_persistent_upload(
                guard,
                (req_rb * 2).max(16 * 1024),
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                None,
            )?);
        }

        if need_static || need_coll || need_state_grow {
            if self.last_submitted_timeline > 0 {
                let wait = VkSemaphoreWaitInfo {
                    s_type: STYPE_SEMAPHORE_WAIT_INFO,
                    p_next: null(),
                    flags: 0,
                    semaphore_count: 1,
                    p_semaphores: addr_of!(guard.timeline_semaphore),
                    p_values: addr_of!(self.last_submitted_timeline),
                };
                // SAFETY: Synchronizes in-flight particle dispatches once on level load / capacity growth.
                unsafe {
                    let _ = (guard.dev_fns.wait_semaphores)(
                        guard.device,
                        addr_of!(wait),
                        2_000_000_000,
                    );
                }
            }
            let sbo_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if need_static {
                if let Some(ref st) = last_disp.static_tables {
                    // SAFETY: `st.words` is a contiguous `u32` slice; destroys old static table buffer.
                    let bytes = unsafe {
                        if sim.static_buf != 0 {
                            (guard.dev_fns.destroy_buffer)(guard.device, sim.static_buf, null());
                        }
                        if sim.static_mem != 0 {
                            (guard.dev_fns.free_memory)(guard.device, sim.static_mem, null());
                        }
                        std::slice::from_raw_parts(
                            st.words.as_ptr().cast::<u8>(),
                            st.words.len() * 4,
                        )
                    };
                    let sz = (bytes.len() as u64).max(64);
                    let (nb, nm) =
                        guard.create_device_local_buffer(sz, sbo_rw, Some(bytes), false)?;
                    sim.static_buf = nb;
                    sim.static_mem = nm;
                    sim.static_size = sz;
                    sim.static_epoch = st.epoch;
                    sim.static_actions_off = st.actions_offset;
                    sim.static_perm_off = st.noise_perm_offset;
                    sim.static_grad_off = st.noise_grad_offset;
                }
            }
            if need_coll {
                if let Some(ref ct) = last_disp.collision_tables {
                    // SAFETY: `ct.words` is a contiguous `u32` slice; destroys old collision buffer.
                    let bytes = unsafe {
                        if sim.collision_buf != 0 {
                            (guard.dev_fns.destroy_buffer)(guard.device, sim.collision_buf, null());
                        }
                        if sim.collision_mem != 0 {
                            (guard.dev_fns.free_memory)(guard.device, sim.collision_mem, null());
                        }
                        std::slice::from_raw_parts(
                            ct.words.as_ptr().cast::<u8>(),
                            ct.words.len() * 4,
                        )
                    };
                    let sz = (bytes.len() as u64).max(64);
                    let (nb, nm) =
                        guard.create_device_local_buffer(sz, sbo_rw, Some(bytes), false)?;
                    sim.collision_buf = nb;
                    sim.collision_mem = nm;
                    sim.collision_size = sz;
                    sim.collision_epoch = ct.epoch;
                    sim.collision_cells_off = ct.cells_offset;
                    sim.collision_cell_tris_off = ct.cell_tris_offset;
                    sim.collision_tris_off = ct.tris_offset;
                }
            }
            let realloc_state_buf = |cur_buf: &mut VkBuffer,
                                     cur_mem: &mut VkDeviceMemory,
                                     cur_sz: &mut u64,
                                     req: u64,
                                     extra_usage: u32|
             -> Result<(), RhiError> {
                if req > *cur_sz {
                    // SAFETY: GPU idle above; destroys undersized particle state buffer.
                    unsafe {
                        if *cur_buf != 0 {
                            (guard.dev_fns.destroy_buffer)(guard.device, *cur_buf, null());
                        }
                        if *cur_mem != 0 {
                            (guard.dev_fns.free_memory)(guard.device, *cur_mem, null());
                        }
                    }
                    let new_sz = (req * 2).max(4_096);
                    let (nb, nm) = guard.create_device_local_buffer(
                        new_sz,
                        sbo_rw | extra_usage,
                        None,
                        true,
                    )?;
                    *cur_buf = nb;
                    *cur_mem = nm;
                    *cur_sz = new_sz;
                }
                Ok(())
            };
            realloc_state_buf(
                &mut sim.emitters_buf,
                &mut sim.emitters_mem,
                &mut sim.emitters_size,
                req_emit,
                0,
            )?;
            realloc_state_buf(
                &mut sim.action_states_buf,
                &mut sim.action_states_mem,
                &mut sim.action_states_size,
                req_act,
                0,
            )?;
            realloc_state_buf(
                &mut sim.particles_buf,
                &mut sim.particles_mem,
                &mut sim.particles_size,
                req_part,
                0,
            )?;
            realloc_state_buf(
                &mut sim.players_buf,
                &mut sim.players_mem,
                &mut sim.players_size,
                req_play,
                0,
            )?;
            realloc_state_buf(
                &mut sim.items_buf,
                &mut sim.items_mem,
                &mut sim.items_size,
                req_item,
                0,
            )?;
            realloc_state_buf(
                &mut sim.pools_buf,
                &mut sim.pools_mem,
                &mut sim.pools_size,
                req_pool,
                0,
            )?;
            realloc_state_buf(
                &mut sim.status_buf,
                &mut sim.status_mem,
                &mut sim.status_size,
                req_stat,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            )?;
            realloc_state_buf(
                &mut sim.render_data_buf,
                &mut sim.render_data_mem,
                &mut sim.render_data_size,
                req_rend,
                0,
            )?;
            sim.buf_generation = sim.buf_generation.wrapping_add(1);
        }
        Ok(Some((last_disp, any_reset)))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn record_xray_particle_sim_and_expand(
        &mut self,
        guard: &VulkanHardwareRuntime,
        rt: &crate::vk_rt::RtExtensionFns,
        prep: &RendererFramePrep,
        disp: &GpuXrayParticleDispatch,
        do_reset: bool,
    ) {
        let Some(ref sim) = self.xray_sim else {
            return;
        };
        let slot = &mut self.ring_slots[prep.slot_idx];
        let (
            Some(ref uni_up),
            Some(ref inp_up),
            Some(ref exp_uni_up),
            Some(ref spn_up),
            Some(ref clr_up),
            Some(ref stat_rb),
        ) = (
            &slot.xray_uni_upload,
            &slot.xray_inputs_upload,
            &slot.xray_exp_uni_upload,
            &slot.xray_spans_upload,
            &slot.xray_clears_upload,
            &slot.xray_status_readback,
        )
        else {
            return;
        };

        let compute_barrier = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };

        // SAFETY: Records X-Ray GPU particle simulation kernels, status readback copy, quad
        // expansion/tail clear dispatches, BLAS vertex copies, and batched BLAS rebuilds on `slot.cmd_buf`.
        unsafe {
            if do_reset {
                for (buf, sz, pat) in [
                    (sim.emitters_buf, sim.emitters_size, 0u32),
                    (sim.action_states_buf, sim.action_states_size, 0u32),
                    (sim.particles_buf, sim.particles_size, 0u32),
                    (sim.players_buf, sim.players_size, 0u32),
                    (sim.items_buf, sim.items_size, 0u32),
                    (sim.pools_buf, sim.pools_size, 0u32),
                    (sim.status_buf, sim.status_size, 0u32),
                    (sim.render_data_buf, sim.render_data_size, 0xBF80_0000u32),
                ] {
                    (guard.dev_fns.cmd_fill_buffer)(slot.cmd_buf, buf, 0, sz, pat);
                }
                let rst_bar = VkMemoryBarrier {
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
                    addr_of!(rst_bar).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            let part_uni_words: [u32; 16] = [
                sim.static_actions_off,
                sim.static_perm_off,
                sim.static_grad_off,
                sim.collision_cells_off,
                sim.collision_cell_tris_off,
                sim.collision_tris_off,
                disp.write_count,
                disp.commands_offset,
                disp.command_count,
                disp.effects_offset,
                disp.effect_count,
                disp.children_offset,
                disp.child_count,
                disp.players_offset,
                disp.player_list_count,
                disp.force_render,
            ];
            uni_up.write_bytes(std::slice::from_raw_parts(
                part_uni_words.as_ptr().cast::<u8>(),
                64,
            ));
            if disp.frame_input_words.is_empty() {
                inp_up.write_bytes(&[0u8; 16]);
            } else {
                let bytes = std::slice::from_raw_parts(
                    disp.frame_input_words.as_ptr().cast::<u8>(),
                    disp.frame_input_words.len() * 4,
                );
                inp_up.write_bytes(bytes);
            }

            let sim_desc_key = (sim.buf_generation, uni_up.buf, inp_up.buf);
            if slot.xray_sim_desc_key != Some(sim_desc_key) {
                let puni_bi = VkDescriptorBufferInfo {
                    buffer: uni_up.buf,
                    offset: 0,
                    range: 64,
                };
                let pstat_bi = VkDescriptorBufferInfo {
                    buffer: sim.static_buf,
                    offset: 0,
                    range: sim.static_size,
                };
                let pcoll_bi = VkDescriptorBufferInfo {
                    buffer: sim.collision_buf,
                    offset: 0,
                    range: sim.collision_size,
                };
                let pinp_bi = VkDescriptorBufferInfo {
                    buffer: inp_up.buf,
                    offset: 0,
                    range: inp_up.cap_bytes as u64,
                };
                let pemit_bi = VkDescriptorBufferInfo {
                    buffer: sim.emitters_buf,
                    offset: 0,
                    range: sim.emitters_size,
                };
                let pact_bi = VkDescriptorBufferInfo {
                    buffer: sim.action_states_buf,
                    offset: 0,
                    range: sim.action_states_size,
                };
                let ppart_bi = VkDescriptorBufferInfo {
                    buffer: sim.particles_buf,
                    offset: 0,
                    range: sim.particles_size,
                };
                let pplay_bi = VkDescriptorBufferInfo {
                    buffer: sim.players_buf,
                    offset: 0,
                    range: sim.players_size,
                };
                let pitem_bi = VkDescriptorBufferInfo {
                    buffer: sim.items_buf,
                    offset: 0,
                    range: sim.items_size,
                };
                let ppool_bi = VkDescriptorBufferInfo {
                    buffer: sim.pools_buf,
                    offset: 0,
                    range: sim.pools_size,
                };
                let psts_bi = VkDescriptorBufferInfo {
                    buffer: sim.status_buf,
                    offset: 0,
                    range: sim.status_size,
                };
                let prend_bi = VkDescriptorBufferInfo {
                    buffer: sim.render_data_buf,
                    offset: 0,
                    range: sim.render_data_size,
                };
                let sim_writes = [
                    sbo_write(slot.desc_sets[5], 0, addr_of!(puni_bi)),
                    sbo_write(slot.desc_sets[5], 1, addr_of!(pstat_bi)),
                    sbo_write(slot.desc_sets[5], 2, addr_of!(pcoll_bi)),
                    sbo_write(slot.desc_sets[5], 3, addr_of!(pinp_bi)),
                    sbo_write(slot.desc_sets[5], 4, addr_of!(pemit_bi)),
                    sbo_write(slot.desc_sets[5], 5, addr_of!(pact_bi)),
                    sbo_write(slot.desc_sets[5], 6, addr_of!(ppart_bi)),
                    sbo_write(slot.desc_sets[5], 7, addr_of!(pplay_bi)),
                    sbo_write(slot.desc_sets[5], 8, addr_of!(pitem_bi)),
                    sbo_write(slot.desc_sets[5], 9, addr_of!(ppool_bi)),
                    sbo_write(slot.desc_sets[5], 10, addr_of!(psts_bi)),
                    sbo_write(slot.desc_sets[5], 11, addr_of!(prend_bi)),
                ];
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    sim_writes.len() as u32,
                    sim_writes.as_ptr(),
                    0,
                    null(),
                );
                slot.xray_sim_desc_key = Some(sim_desc_key);
            }

            let pre_part_bar = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            (guard.dev_fns.cmd_pipeline_barrier)(
                slot.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(pre_part_bar).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            let run_sim_pass = |pso: &CachedComputePso, gx: u32, gy: u32| {
                if gx > 0 && gy > 0 {
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[5]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(slot.cmd_buf, gx, gy, 1);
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
            };

            if disp.write_count > 0 {
                run_sim_pass(&sim.write_pso, disp.write_count.div_ceil(64), 1);
            }
            if disp.command_count > 0 {
                run_sim_pass(&sim.player_pso, disp.command_count.div_ceil(64), 1);
            }
            if disp.effect_count > 0 {
                run_sim_pass(
                    &sim.main_pso,
                    disp.effect_count.min(65_535),
                    disp.effect_count.div_ceil(65_535),
                );
            }
            if disp.child_count > 0 {
                run_sim_pass(
                    &sim.child_pso,
                    disp.child_count.min(65_535),
                    disp.child_count.div_ceil(65_535),
                );
            }
            if disp.player_list_count > 0 {
                run_sim_pass(&sim.finish_pso, disp.player_list_count.div_ceil(64), 1);
            }

            if disp.player_capacity > 0 {
                let st_copy_bytes = (u64::from(disp.player_capacity) * 4)
                    .min(sim.status_size)
                    .min(stat_rb.cap_bytes as u64);
                if st_copy_bytes >= 4 {
                    let to_tx = VkMemoryBarrier {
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
                        addr_of!(to_tx).cast::<c_void>(),
                        0,
                        null(),
                        0,
                        null(),
                    );
                    let st_cp = VkBufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: st_copy_bytes,
                    };
                    (guard.dev_fns.cmd_copy_buffer)(
                        slot.cmd_buf,
                        sim.status_buf,
                        stat_rb.buf,
                        1,
                        addr_of!(st_cp),
                    );
                    slot.xray_status_epoch = disp.epoch;
                    slot.xray_status_count = (st_copy_bytes / 4) as u32;
                }
            }

            let mut gpu_spans: Vec<GpuXrayParticleSpanGpu> =
                Vec::with_capacity(disp.quad_spans.len());
            let mut gpu_clears: Vec<GpuXrayParticleSpanGpu> =
                Vec::with_capacity(disp.pool_clears.len());
            let mut touched_meshes: Vec<usize> = Vec::new();
            let mut max_span_slots = 0u32;
            let mut max_tail_quads = 0u32;

            for sp in &disp.quad_spans {
                let mi = sp.mesh_id_or_slot as usize;
                let Some(entry) = self.blas_entries.get(mi) else {
                    continue;
                };
                if !entry.deformable || sp.slot_count == 0 {
                    continue;
                }
                let pos_off = self.blas_deform_offsets[mi].0;
                if (pos_off as u64) + u64::from(entry.vertex_count) * 12 > self.deform_gpu_pos_cap {
                    continue;
                }
                let max_q = entry.vertex_count / 4;
                let tot_q = sp.total_quads.min(max_q);
                if sp.quad_offset >= tot_q {
                    continue;
                }
                let cnt = sp.slot_count.min(tot_q - sp.quad_offset);
                gpu_spans.push(GpuXrayParticleSpanGpu {
                    first_packed_vert: entry.first_vtx,
                    first_deform_vert: (pos_off / 12) as u32,
                    quad_offset: sp.quad_offset,
                    slot_first: sp.slot_first,
                    slot_count: cnt,
                    active_quads: 0,
                    total_quads: tot_q,
                    pad0: 0,
                });
                max_span_slots = max_span_slots.max(cnt);
                if !touched_meshes.contains(&mi) {
                    touched_meshes.push(mi);
                }
            }

            for clr in &disp.pool_clears {
                let mi = clr.mesh_id_or_slot as usize;
                let Some(entry) = self.blas_entries.get(mi) else {
                    continue;
                };
                if !entry.deformable {
                    continue;
                }
                let pos_off = self.blas_deform_offsets[mi].0;
                if (pos_off as u64) + u64::from(entry.vertex_count) * 12 > self.deform_gpu_pos_cap {
                    continue;
                }
                let max_q = entry.vertex_count / 4;
                let tot_q = clr.total_quads.min(max_q);
                let act_q = clr.active_quads.min(tot_q);
                if tot_q > act_q {
                    gpu_clears.push(GpuXrayParticleSpanGpu {
                        first_packed_vert: entry.first_vtx,
                        first_deform_vert: (pos_off / 12) as u32,
                        quad_offset: 0,
                        slot_first: 0,
                        slot_count: 0,
                        active_quads: act_q,
                        total_quads: tot_q,
                        pad0: 0,
                    });
                    max_tail_quads = max_tail_quads.max(tot_q - act_q);
                    if !touched_meshes.contains(&mi) {
                        touched_meshes.push(mi);
                    }
                }
            }

            if (!gpu_spans.is_empty() && max_span_slots > 0)
                || (!gpu_clears.is_empty() && max_tail_quads > 0)
            {
                let dead_anchor = [
                    prep.eff_uni.camera_eye_fov[0] - prep.eff_uni.camera_forward_aspect[0] * 4.0,
                    prep.eff_uni.camera_eye_fov[1] - prep.eff_uni.camera_forward_aspect[1] * 4.0,
                    prep.eff_uni.camera_eye_fov[2] - prep.eff_uni.camera_forward_aspect[2] * 4.0,
                ];
                let exp_uni = GpuXrayParticleExpandUniforms {
                    cam_right: [
                        disp.cam_right_xray[0],
                        disp.cam_right_xray[1],
                        disp.cam_right_xray[2],
                        dead_anchor[0],
                    ],
                    cam_up: [
                        disp.cam_up_xray[0],
                        disp.cam_up_xray[1],
                        disp.cam_up_xray[2],
                        dead_anchor[1],
                    ],
                    cam_fwd: [
                        disp.cam_fwd_xray[0],
                        disp.cam_fwd_xray[1],
                        disp.cam_fwd_xray[2],
                        dead_anchor[2],
                    ],
                    span_count: gpu_spans.len() as u32,
                    clear_count: gpu_clears.len() as u32,
                    total_slots: disp.particle_capacity,
                    pad0: 0,
                };
                exp_uni_up.write_bytes(std::slice::from_raw_parts(
                    addr_of!(exp_uni).cast::<u8>(),
                    size_of::<GpuXrayParticleExpandUniforms>(),
                ));
                if gpu_spans.is_empty() {
                    spn_up.write_bytes(&[0u8; 32]);
                } else {
                    let b = std::slice::from_raw_parts(
                        gpu_spans.as_ptr().cast::<u8>(),
                        gpu_spans.len() * size_of::<GpuXrayParticleSpanGpu>(),
                    );
                    spn_up.write_bytes(b);
                }
                if gpu_clears.is_empty() {
                    clr_up.write_bytes(&[0u8; 32]);
                } else {
                    let b = std::slice::from_raw_parts(
                        gpu_clears.as_ptr().cast::<u8>(),
                        gpu_clears.len() * size_of::<GpuXrayParticleSpanGpu>(),
                    );
                    clr_up.write_bytes(b);
                }

                let exp_desc_key = (
                    sim.buf_generation,
                    exp_uni_up.buf,
                    spn_up.buf,
                    clr_up.buf,
                    self.verts_buf,
                    self.deform_gpu_pos_buf,
                );
                if slot.xray_exp_desc_key != Some(exp_desc_key) {
                    let euni_bi = VkDescriptorBufferInfo {
                        buffer: exp_uni_up.buf,
                        offset: 0,
                        range: size_of::<GpuXrayParticleExpandUniforms>() as u64,
                    };
                    let espn_bi = VkDescriptorBufferInfo {
                        buffer: spn_up.buf,
                        offset: 0,
                        range: spn_up.cap_bytes as u64,
                    };
                    let eclr_bi = VkDescriptorBufferInfo {
                        buffer: clr_up.buf,
                        offset: 0,
                        range: clr_up.cap_bytes as u64,
                    };
                    let erend_bi = VkDescriptorBufferInfo {
                        buffer: sim.render_data_buf,
                        offset: 0,
                        range: sim.render_data_size,
                    };
                    let verts_bi = VkDescriptorBufferInfo {
                        buffer: self.verts_buf,
                        offset: 0,
                        range: self.verts_size,
                    };
                    let egpu_pos_bi = VkDescriptorBufferInfo {
                        buffer: self.deform_gpu_pos_buf,
                        offset: 0,
                        range: self.deform_gpu_pos_cap,
                    };
                    let exp_writes = [
                        sbo_write(slot.desc_sets[6], 0, addr_of!(euni_bi)),
                        sbo_write(slot.desc_sets[6], 1, addr_of!(espn_bi)),
                        sbo_write(slot.desc_sets[6], 2, addr_of!(eclr_bi)),
                        sbo_write(slot.desc_sets[6], 3, addr_of!(erend_bi)),
                        sbo_write(slot.desc_sets[6], 4, addr_of!(verts_bi)),
                        sbo_write(slot.desc_sets[6], 5, addr_of!(egpu_pos_bi)),
                    ];
                    (guard.dev_fns.update_descriptor_sets)(
                        guard.device,
                        exp_writes.len() as u32,
                        exp_writes.as_ptr(),
                        0,
                        null(),
                    );
                    slot.xray_exp_desc_key = Some(exp_desc_key);
                }

                let ran_expand = !gpu_spans.is_empty() && max_span_slots > 0;
                if ran_expand {
                    (guard.dev_fns.cmd_bind_pipeline)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        sim.expand_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        sim.expand_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[6]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(
                        slot.cmd_buf,
                        max_span_slots.div_ceil(64),
                        gpu_spans.len() as u32,
                        1,
                    );
                }
                if !gpu_clears.is_empty() && max_tail_quads > 0 {
                    if ran_expand {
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
                        sim.clear_tail_pso.pipeline,
                    );
                    (guard.dev_fns.cmd_bind_descriptor_sets)(
                        slot.cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        sim.clear_tail_pso.pipe_layout,
                        0,
                        1,
                        addr_of!(slot.desc_sets[6]),
                        0,
                        null(),
                    );
                    (guard.dev_fns.cmd_dispatch)(
                        slot.cmd_buf,
                        max_tail_quads.div_ceil(64),
                        gpu_clears.len() as u32,
                        1,
                    );
                }

                let post_exp_bar = VkMemoryBarrier {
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
                    addr_of!(post_exp_bar).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                for &mi in &touched_meshes {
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

                let p_to_as_bar = VkMemoryBarrier {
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
                    addr_of!(p_to_as_bar).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );

                self.blas_refits_executed += emit_batched_blas_refits(
                    guard,
                    rt,
                    slot.cmd_buf,
                    &touched_meshes,
                    &self.blas_entries,
                    &self.blas_opaque_flags,
                    false,
                    true,
                    self.deform_scratch_addr,
                    self.deform_scratch_cap,
                );
            }
        }
    }
}
