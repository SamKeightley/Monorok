use std::ffi::{c_void, CString};
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::RhiError;

#[allow(clippy::wildcard_imports)]
use super::types::*;
use super::{VkAsyncQueueState, VulkanHardwareRuntime, ASYNC_QUEUE_SLOTS};

impl VulkanHardwareRuntime {
    /// Centralized init/sync one-shot command buffer helper on `self.queue` synchronized with
    /// `self.oneshot_fence` (avoiding repeated command-pool boilerplate and `vkQueueWaitIdle` stalls).
    pub(crate) fn submit_oneshot<F>(&self, record: F) -> Result<(), RhiError>
    where
        F: FnOnce(VkCommandBuffer),
    {
        // SAFETY: Resets `self.command_pool`, records `record`, submits to `self.queue`, and waits on `self.oneshot_fence`.
        unsafe {
            let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            if (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin))
                != VK_SUCCESS
            {
                return Err(RhiError::BackendInitFailed);
            }
            record(self.command_buffer);
            if (self.dev_fns.end_command_buffer)(self.command_buffer) != VK_SUCCESS {
                return Err(RhiError::BackendInitFailed);
            }
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(self.command_buffer),
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let sub_res =
                (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit), self.oneshot_fence);
            if sub_res == VK_ERROR_DEVICE_LOST {
                return Err(RhiError::DeviceLost);
            }
            if sub_res != VK_SUCCESS {
                return Err(RhiError::BackendInitFailed);
            }
            if self.oneshot_fence != 0 {
                let wait_res = (self.dev_fns.wait_for_fences)(
                    self.device,
                    1,
                    addr_of!(self.oneshot_fence),
                    1,
                    15_000_000_000,
                );
                let _ = (self.dev_fns.reset_fences)(self.device, 1, addr_of!(self.oneshot_fence));
                if wait_res == VK_ERROR_DEVICE_LOST {
                    return Err(RhiError::DeviceLost);
                }
                if wait_res != VK_SUCCESS {
                    return Err(RhiError::BackendInitFailed);
                }
            } else {
                let _ = (self.dev_fns.queue_wait_idle)(self.queue);
            }
        }
        Ok(())
    }

    fn submit_async_queue_timeline<F>(
        &self,
        queue_state: &std::sync::Mutex<VkAsyncQueueState>,
        wait_sem: Option<(VkSemaphore, u64, u32)>,
        record: F,
    ) -> Result<(u64, bool), RhiError>
    where
        F: FnOnce(VkCommandBuffer, bool),
    {
        let mut state = queue_state
            .lock()
            .map_err(|_| RhiError::BackendInitFailed)?;
        let slot = state.next_slot;
        let prev_tl = state.slot_timelines[slot];
        if prev_tl > 0 {
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(state.timeline_semaphore),
                p_values: addr_of!(prev_tl),
            };
            // SAFETY: Waits only for the recycled slot's prior submission (zero `vkQueueWaitIdle`).
            let wres = unsafe {
                (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait), 15_000_000_000)
            };
            if wres == VK_ERROR_DEVICE_LOST {
                return Err(RhiError::DeviceLost);
            }
            if wres != VK_SUCCESS {
                return Err(RhiError::BackendInitFailed);
            }
        }

        let pool = state.command_pools[slot];
        let cmd = state.command_buffers[slot];
        let is_dedicated = state.is_dedicated;
        // SAFETY: Resets recycled slot command pool, records caller commands, and submits with timeline semaphore.
        unsafe {
            let _ = (self.dev_fns.reset_command_pool)(self.device, pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            if (self.dev_fns.begin_command_buffer)(cmd, addr_of!(begin)) != VK_SUCCESS {
                return Err(RhiError::BackendInitFailed);
            }
            record(cmd, is_dedicated);
            if (self.dev_fns.end_command_buffer)(cmd) != VK_SUCCESS {
                return Err(RhiError::BackendInitFailed);
            }
        }

        let sig_val = state.last_signaled + 1;
        let (wait_sem_handle, wait_val, wait_stage) = wait_sem.unwrap_or((0, 0, 0));
        let has_wait = wait_sem_handle != 0;
        let tl_submit = VkTimelineSemaphoreSubmitInfo {
            s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_value_count: u32::from(has_wait),
            p_wait_semaphore_values: if has_wait { addr_of!(wait_val) } else { null() },
            signal_semaphore_value_count: 1,
            p_signal_semaphore_values: addr_of!(sig_val),
        };
        let submit = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: addr_of!(tl_submit).cast::<c_void>(),
            wait_semaphore_count: u32::from(has_wait),
            p_wait_semaphores: if has_wait {
                addr_of!(wait_sem_handle)
            } else {
                null()
            },
            p_wait_dst_stage_mask: if has_wait {
                addr_of!(wait_stage)
            } else {
                null()
            },
            command_buffer_count: 1,
            p_command_buffers: addr_of!(cmd),
            signal_semaphore_count: 1,
            p_signal_semaphores: addr_of!(state.timeline_semaphore),
        };
        // SAFETY: Submits recorded async transfer/compute command buffer signaling timeline semaphore.
        let sub_res = unsafe { (self.dev_fns.queue_submit)(state.queue, 1, addr_of!(submit), 0) };
        if sub_res == VK_ERROR_DEVICE_LOST {
            return Err(RhiError::DeviceLost);
        }
        if sub_res != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        state.last_signaled = sig_val;
        state.slot_timelines[slot] = sig_val;
        state.next_slot = (slot + 1) % ASYNC_QUEUE_SLOTS;
        Ok((sig_val, is_dedicated))
    }

    fn wait_timeline_semaphore(&self, sem: VkSemaphore, value: u64) -> Result<(), RhiError> {
        if value == 0 || sem == 0 {
            return Ok(());
        }
        let wait = VkSemaphoreWaitInfo {
            s_type: STYPE_SEMAPHORE_WAIT_INFO,
            p_next: null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: addr_of!(sem),
            p_values: addr_of!(value),
        };
        // SAFETY: Thread-safe hardware `vkWaitSemaphores` on immutable timeline semaphore handle.
        let res =
            unsafe { (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait), 15_000_000_000) };
        if res == VK_ERROR_DEVICE_LOST {
            return Err(RhiError::DeviceLost);
        }
        if res != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        Ok(())
    }

    /// Records and asynchronously submits transfer work on the dedicated DMA `transfer_queue`
    /// (falling back seamlessly to `self.queue` when no separate transfer family exists),
    /// signaling `transfer_timeline_semaphore` with zero `vkQueueWaitIdle` stalls.
    ///
    /// Returns `(signaled_timeline_value, used_dedicated_transfer_queue)`.
    pub(crate) fn submit_transfer_timeline<F>(
        &self,
        wait_sem: Option<(VkSemaphore, u64, u32)>,
        record: F,
    ) -> Result<(u64, bool), RhiError>
    where
        F: FnOnce(VkCommandBuffer, bool),
    {
        self.submit_async_queue_timeline(&self.transfer_state, wait_sem, record)
    }

    /// Waits strictly on `transfer_timeline_semaphore >= value` without stalling the graphics queue.
    pub(crate) fn wait_transfer_timeline(&self, value: u64) -> Result<(), RhiError> {
        self.wait_timeline_semaphore(self.transfer_timeline_sem, value)
    }

    /// Records and asynchronously submits compute work on the dedicated `async_compute_queue`
    /// (falling back seamlessly to `self.queue` when no separate compute family exists),
    /// signaling `async_compute_timeline_semaphore` with zero `vkQueueWaitIdle` stalls.
    #[allow(dead_code)]
    pub(crate) fn submit_async_compute_timeline<F>(
        &self,
        wait_sem: Option<(VkSemaphore, u64, u32)>,
        record: F,
    ) -> Result<(u64, bool), RhiError>
    where
        F: FnOnce(VkCommandBuffer, bool),
    {
        self.submit_async_queue_timeline(&self.async_compute_state, wait_sem, record)
    }

    /// Waits strictly on `async_compute_timeline_semaphore >= value` without stalling the graphics queue.
    #[allow(dead_code)]
    pub(crate) fn wait_async_compute_timeline(&self, value: u64) -> Result<(), RhiError> {
        self.wait_timeline_semaphore(self.async_compute_timeline_sem, value)
    }

    /// Sub-allocates an aligned slice from the lazily initialized 32 MiB persistent
    /// [`crate::vk_common::VkStagingRing`] and copies `data` into mapped `HOST_COHERENT` memory.
    pub(crate) fn stage_upload_bytes(
        &self,
        data: &[u8],
        align: usize,
    ) -> Result<Option<crate::vk_common::VkStagingSlice>, RhiError> {
        let mut guard = self
            .staging_ring
            .lock()
            .map_err(|_| RhiError::BackendInitFailed)?;
        if guard.is_none() {
            *guard = Some(crate::vk_common::VkStagingRing::new_default(self)?);
        }
        if let Some(ring) = guard.as_mut() {
            ring.stage_bytes(self, data, align)
        } else {
            Ok(None)
        }
    }

    /// Marks a [`crate::vk_common::VkStagingRing`] slot as referenced by `timeline_val` on the
    /// transfer timeline so wraparound recycles it only after DMA completion.
    pub(crate) fn mark_staging_slot_submitted(&self, slot_idx: usize, timeline_val: u64) {
        if let Ok(mut guard) = self.staging_ring.lock() {
            if let Some(ring) = guard.as_mut() {
                ring.mark_submitted(slot_idx, timeline_val);
            }
        }
    }

    /// Stages `data` via the persistent 32 MiB [`crate::vk_common::VkStagingRing`] (falling
    /// back to a temporary staging buffer only for `> 16 MiB` payloads) and asynchronously
    /// submits on `transfer_queue` via [`Self::submit_transfer_timeline`].
    pub(crate) fn stage_and_submit_transfer<F>(
        &self,
        data: &[u8],
        align: usize,
        record: F,
    ) -> Result<u64, RhiError>
    where
        F: FnOnce(VkCommandBuffer, VkBuffer, u64, bool),
    {
        if let Some(slice) = self.stage_upload_bytes(data, align)? {
            let (tl_val, _) = self.submit_transfer_timeline(None, |cmd, is_ded| {
                record(cmd, slice.buffer, slice.offset, is_ded);
            })?;
            self.mark_staging_slot_submitted(slice.slot_idx, tl_val);
            return Ok(tl_val);
        }

        let (stage_buf, stage_mem) = self.create_host_buffer(
            data.len().max(16) as u64,
            crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(data),
        )?;
        let submit_res = self.submit_transfer_timeline(None, |cmd, is_ded| {
            record(cmd, stage_buf, 0, is_ded);
        });
        match submit_res {
            Ok((tl_val, _)) => {
                let wait_res = self.wait_transfer_timeline(tl_val);
                // SAFETY: Oversized one-shot staging buffer completed on transfer timeline.
                unsafe {
                    (self.dev_fns.destroy_buffer)(self.device, stage_buf, null());
                    (self.dev_fns.free_memory)(self.device, stage_mem, null());
                }
                wait_res?;
                Ok(tl_val)
            }
            Err(err) => {
                // SAFETY: Cleans up temporary staging buffer on submit failure.
                unsafe {
                    (self.dev_fns.destroy_buffer)(self.device, stage_buf, null());
                    (self.dev_fns.free_memory)(self.device, stage_mem, null());
                }
                Err(err)
            }
        }
    }

    /// Stages `data` via the persistent [`crate::vk_common::VkStagingRing`] (or temporary buffer
    /// if `> 16 MiB`) and executes `record` via [`Self::submit_oneshot`] on `self.queue`.
    pub(crate) fn stage_and_submit_oneshot<F>(
        &self,
        data: &[u8],
        align: usize,
        record: F,
    ) -> Result<(), RhiError>
    where
        F: FnOnce(VkCommandBuffer, VkBuffer, u64),
    {
        if let Some(slice) = self.stage_upload_bytes(data, align)? {
            return self.submit_oneshot(|cmd| {
                record(cmd, slice.buffer, slice.offset);
            });
        }

        let (stage_buf, stage_mem) = self.create_host_buffer(
            data.len().max(16) as u64,
            crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(data),
        )?;
        let res = self.submit_oneshot(|cmd| {
            record(cmd, stage_buf, 0);
        });
        // SAFETY: `submit_oneshot` waited on `self.oneshot_fence` before returning.
        unsafe {
            (self.dev_fns.destroy_buffer)(self.device, stage_buf, null());
            (self.dev_fns.free_memory)(self.device, stage_mem, null());
        }
        res
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn execute_spirv_cull_pass(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        camera_bytes: &[u8],
        meshlet_bounds_bytes: &[u8],
        cluster_count: u32,
        requested_timeline: u64,
    ) -> Result<Vec<u32>, RhiError> {
        let next_timeline_value = requested_timeline.max(self.last_signaled_timeline + 1);
        self.last_signaled_timeline = next_timeline_value;
        if spirv_bytes.is_empty() || spirv_bytes.len() % 4 != 0 || cluster_count == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let spirv_words: Vec<u32> = spirv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let entry_c = CString::new(entry_point).map_err(|_| RhiError::BackendInitFailed)?;

        let out_bytes_len = u64::from(cluster_count) * 4;
        let (cam_buf, cam_mem) = self.create_host_buffer(
            camera_bytes.len() as u64,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            Some(camera_bytes),
        )?;
        let (bounds_buf, bounds_mem) = self.create_host_buffer(
            meshlet_bounds_bytes.len() as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(meshlet_bounds_bytes),
        )?;
        let zero_out = vec![0xFFu8; out_bytes_len as usize];
        let (out_buf, out_mem) = self.create_host_buffer(
            out_bytes_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(&zero_out),
        )?;

        let sm_ci = VkShaderModuleCreateInfo {
            s_type: STYPE_SHADER_MODULE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            code_size: spirv_words.len() * 4,
            p_code: spirv_words.as_ptr(),
        };
        let mut shader_mod: VkShaderModule = 0;
        // SAFETY: `spirv_words` is `u32`-aligned SPIR-V bytecode.
        if unsafe {
            (self.dev_fns.create_shader_module)(
                self.device,
                addr_of!(sm_ci),
                null(),
                addr_of_mut!(shader_mod),
            )
        } != VK_SUCCESS
        {
            return Err(RhiError::BackendInitFailed);
        }

        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            binding_count: 3,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl: VkDescriptorSetLayout = 0;
        // SAFETY: Creates 3-binding compute descriptor set layout.
        let _ = unsafe {
            (self.dev_fns.create_descriptor_set_layout)(
                self.device,
                addr_of!(dsl_ci),
                null(),
                addr_of_mut!(dsl),
            )
        };

        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: STYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: addr_of!(dsl),
            push_constant_range_count: 0,
            p_push_constant_ranges: null(),
        };
        let mut pipe_layout: VkPipelineLayout = 0;
        // SAFETY: Creates pipeline layout.
        let _ = unsafe {
            (self.dev_fns.create_pipeline_layout)(
                self.device,
                addr_of!(pl_ci),
                null(),
                addr_of_mut!(pipe_layout),
            )
        };

        let cp_ci = VkComputePipelineCreateInfo {
            s_type: STYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry_c.as_ptr(),
                p_specialization_info: null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        // SAFETY: Compiles SPIR-V compute pipeline on GPU driver.
        let cp_res = unsafe {
            (self.dev_fns.create_compute_pipelines)(
                self.device,
                0,
                1,
                addr_of!(cp_ci),
                null(),
                addr_of_mut!(pipeline),
            )
        };

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 2,
            },
        ];
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 2,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool: VkDescriptorPool = 0;
        // SAFETY: Creates descriptor pool.
        let _ = unsafe {
            (self.dev_fns.create_descriptor_pool)(
                self.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            )
        };

        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: addr_of!(dsl),
        };
        let mut desc_set: VkDescriptorSet = 0;
        // SAFETY: Allocates descriptor set.
        let _ = unsafe {
            (self.dev_fns.allocate_descriptor_sets)(
                self.device,
                addr_of!(ds_ai),
                addr_of_mut!(desc_set),
            )
        };

        let cam_info = VkDescriptorBufferInfo {
            buffer: cam_buf,
            offset: 0,
            range: camera_bytes.len() as u64,
        };
        let bounds_info = VkDescriptorBufferInfo {
            buffer: bounds_buf,
            offset: 0,
            range: meshlet_bounds_bytes.len() as u64,
        };
        let out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: out_bytes_len,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(cam_info),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(bounds_info),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(out_info),
                p_texel_buffer_view: null(),
            },
        ];
        // SAFETY: Updates bindings 0, 1, 2 on `desc_set`.
        unsafe {
            (self.dev_fns.update_descriptor_sets)(self.device, 3, writes.as_ptr(), 0, null());
        }

        let mut results = vec![0u32; cluster_count as usize];
        if cp_res == VK_SUCCESS && pipeline != 0 {
            // SAFETY: Records compute dispatch, submits with timeline semaphore, waits, and maps VRAM output.
            unsafe {
                let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
                let begin_info = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ =
                    (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin_info));
                if self.timestamp_pool != 0 {
                    (self.dev_fns.cmd_reset_query_pool)(
                        self.command_buffer,
                        self.timestamp_pool,
                        0,
                        2,
                    );
                    (self.dev_fns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        self.timestamp_pool,
                        0,
                    );
                }
                (self.dev_fns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline,
                );
                (self.dev_fns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe_layout,
                    0,
                    1,
                    addr_of!(desc_set),
                    0,
                    null(),
                );
                (self.dev_fns.cmd_dispatch)(self.command_buffer, cluster_count.div_ceil(64), 1, 1);
                if self.timestamp_pool != 0 {
                    (self.dev_fns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        self.timestamp_pool,
                        1,
                    );
                }
                let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);

                let timeline_submit = VkTimelineSemaphoreSubmitInfo {
                    s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                    p_next: null(),
                    wait_semaphore_value_count: 0,
                    p_wait_semaphore_values: null(),
                    signal_semaphore_value_count: 1,
                    p_signal_semaphore_values: addr_of!(next_timeline_value),
                };
                let submit_info = VkSubmitInfo {
                    s_type: STYPE_SUBMIT_INFO,
                    p_next: addr_of!(timeline_submit).cast::<c_void>(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: null(),
                    p_wait_dst_stage_mask: null(),
                    command_buffer_count: 1,
                    p_command_buffers: addr_of!(self.command_buffer),
                    signal_semaphore_count: 1,
                    p_signal_semaphores: addr_of!(self.timeline_semaphore),
                };
                let _ = (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit_info), 0);

                let wait_info = VkSemaphoreWaitInfo {
                    s_type: STYPE_SEMAPHORE_WAIT_INFO,
                    p_next: null(),
                    flags: 0,
                    semaphore_count: 1,
                    p_semaphores: addr_of!(self.timeline_semaphore),
                    p_values: addr_of!(next_timeline_value),
                };
                let _ =
                    (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait_info), 2_000_000_000);

                if self.timestamp_pool != 0 {
                    let mut ts = [0u64; 2];
                    if (self.dev_fns.get_query_pool_results)(
                        self.device,
                        self.timestamp_pool,
                        0,
                        2,
                        size_of::<[u64; 2]>(),
                        ts.as_mut_ptr().cast::<c_void>(),
                        size_of::<u64>() as u64,
                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                    ) == VK_SUCCESS
                    {
                        self.last_gpu_timestamp_ticks = ts[1].saturating_sub(ts[0]);
                    }
                }

                let mut mapped: *mut c_void = null_mut();
                if (self.dev_fns.map_memory)(
                    self.device,
                    out_mem,
                    0,
                    out_bytes_len,
                    0,
                    addr_of_mut!(mapped),
                ) == VK_SUCCESS
                    && !mapped.is_null()
                {
                    copy_nonoverlapping(
                        mapped.cast::<u32>(),
                        results.as_mut_ptr(),
                        cluster_count as usize,
                    );
                    (self.dev_fns.unmap_memory)(self.device, out_mem);
                }
            }
        }

        // SAFETY: Destroys temporary compute pipeline, descriptor objects, shader module, and buffers.
        unsafe {
            let _ = (self.dev_fns.device_wait_idle)(self.device);
            if desc_pool != 0 {
                (self.dev_fns.destroy_descriptor_pool)(self.device, desc_pool, null());
            }
            if pipeline != 0 {
                (self.dev_fns.destroy_pipeline)(self.device, pipeline, null());
            }
            if pipe_layout != 0 {
                (self.dev_fns.destroy_pipeline_layout)(self.device, pipe_layout, null());
            }
            if dsl != 0 {
                (self.dev_fns.destroy_descriptor_set_layout)(self.device, dsl, null());
            }
            if shader_mod != 0 {
                (self.dev_fns.destroy_shader_module)(self.device, shader_mod, null());
            }
            for (b, m) in [
                (cam_buf, cam_mem),
                (bounds_buf, bounds_mem),
                (out_buf, out_mem),
            ] {
                (self.dev_fns.destroy_buffer)(self.device, b, null());
                (self.dev_fns.free_memory)(self.device, m, null());
            }
        }

        if cp_res != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        Ok(results)
    }
}
