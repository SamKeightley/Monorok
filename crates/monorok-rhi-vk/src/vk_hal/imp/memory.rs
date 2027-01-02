use std::ffi::c_void;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::RhiError;

#[allow(clippy::wildcard_imports)]
use super::types::*;
use super::{
    VkMemorySlab, VkPooledAlloc, VulkanHardwareRuntime, VK_SLAB_BLOCK_BYTES,
    VK_SLAB_MAX_SUBALLOC_BYTES,
};

impl VulkanHardwareRuntime {
    pub(crate) fn find_host_visible_mem_type(&self, type_bits: u32) -> Option<u32> {
        let required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        (0..self.mem_props.memory_type_count).find(|&idx| {
            (type_bits & (1 << idx)) != 0
                && (self.mem_props.memory_types[idx as usize].property_flags & required) == required
        })
    }

    pub(crate) fn find_device_or_host_mem_type(&self, type_bits: u32) -> Option<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&idx| {
                (type_bits & (1 << idx)) != 0
                    && (self.mem_props.memory_types[idx as usize].property_flags
                        & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                        != 0
            })
            .or_else(|| self.find_host_visible_mem_type(type_bits))
    }

    /// Sub-allocates `reqs` from a pooled 64 MiB `VkDeviceMemory` slab (backed by
    /// [`monorok_rhi::GpuHeapSubAllocator`]) so scenes with 2,000+ meshes and bindless
    /// textures never hit Vulkan's `4,096` `vkAllocateMemory` limit (`GPU-005`).
    ///
    /// Allocations larger than `32 MiB` fall back cleanly to a dedicated `vkAllocateMemory`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn alloc_pooled_memory(
        &self,
        reqs: VkMemoryRequirements,
        mem_type: u32,
        bda: bool,
        host_visible: bool,
        is_image: bool,
    ) -> Result<VkPooledAlloc, RhiError> {
        let size = reqs.size.max(16);
        let align = reqs.alignment.max(if is_image { 4096 } else { 256 });
        if size > VK_SLAB_MAX_SUBALLOC_BYTES || align > 65_536 {
            let flags_info = crate::vk_rt::VkMemoryAllocateFlagsInfo {
                s_type: crate::vk_rt::STYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                p_next: null(),
                flags: crate::vk_rt::VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
                device_mask: 0,
            };
            let alloc_info = VkMemoryAllocateInfo {
                s_type: STYPE_MEMORY_ALLOCATE_INFO,
                p_next: if bda {
                    addr_of!(flags_info).cast::<c_void>()
                } else {
                    null()
                },
                allocation_size: size,
                memory_type_index: mem_type,
            };
            let mut mem: VkDeviceMemory = 0;
            // SAFETY: Allocates dedicated `VkDeviceMemory` for large `> 32 MiB` resource.
            if unsafe {
                (self.dev_fns.allocate_memory)(
                    self.device,
                    addr_of!(alloc_info),
                    null(),
                    addr_of_mut!(mem),
                )
            } != VK_SUCCESS
                || mem == 0
            {
                return Err(RhiError::OutOfDeviceMemory);
            }
            return Ok(VkPooledAlloc {
                memory: mem,
                offset: 0,
                aligned_size: size,
                slab_idx: None,
                host_ptr: 0,
            });
        }

        let mut pool = self
            .slab_pool
            .lock()
            .map_err(|_| RhiError::BackendInitFailed)?;
        for (idx, slab) in pool.slabs.iter_mut().enumerate() {
            if slab.memory != 0
                && slab.memory_type_index == mem_type
                && slab.bda == bda
                && slab.host_visible == host_visible
                && slab.is_image == is_image
            {
                if let Some(sub) = slab.allocator.allocate_aligned(size, align) {
                    slab.live_allocs += 1;
                    let host_ptr = if slab.host_mapped != 0 {
                        slab.host_mapped + (sub.offset_bytes as usize)
                    } else {
                        0
                    };
                    return Ok(VkPooledAlloc {
                        memory: slab.memory,
                        offset: sub.offset_bytes,
                        aligned_size: sub.aligned_size_bytes,
                        slab_idx: Some(idx),
                        host_ptr,
                    });
                }
            }
        }

        // Allocate a fresh 64 MiB device slab for this `(mem_type, bda, host_visible, is_image)` bucket.
        let slab_size = VK_SLAB_BLOCK_BYTES;
        let flags_info = crate::vk_rt::VkMemoryAllocateFlagsInfo {
            s_type: crate::vk_rt::STYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: null(),
            flags: crate::vk_rt::VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: STYPE_MEMORY_ALLOCATE_INFO,
            p_next: if bda {
                addr_of!(flags_info).cast::<c_void>()
            } else {
                null()
            },
            allocation_size: slab_size,
            memory_type_index: mem_type,
        };
        let mut mem: VkDeviceMemory = 0;
        // SAFETY: Allocates a pooled 64 MiB `VkDeviceMemory` block.
        if unsafe {
            (self.dev_fns.allocate_memory)(
                self.device,
                addr_of!(alloc_info),
                null(),
                addr_of_mut!(mem),
            )
        } != VK_SUCCESS
            || mem == 0
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        let mut host_mapped = 0usize;
        if host_visible {
            let mut mapped: *mut c_void = null_mut();
            // SAFETY: Persistently maps host-visible coherent slab once for zero-syscall sub-uploads.
            let map_res = unsafe {
                (self.dev_fns.map_memory)(self.device, mem, 0, slab_size, 0, addr_of_mut!(mapped))
            };
            if map_res != VK_SUCCESS || mapped.is_null() {
                // SAFETY: Frees slab on map failure.
                unsafe {
                    (self.dev_fns.free_memory)(self.device, mem, null());
                }
                return Err(RhiError::OutOfDeviceMemory);
            }
            host_mapped = mapped as usize;
        }
        let base_align = if is_image { 4096 } else { 256 };
        let mut allocator =
            monorok_rhi::GpuHeapSubAllocator::with_alignment(slab_size, slab_size, base_align);
        let Some(sub) = allocator.allocate_aligned(size, align) else {
            // SAFETY: Unmaps & frees unused slab if sub-allocation unexpectedly fails.
            unsafe {
                if host_mapped != 0 {
                    (self.dev_fns.unmap_memory)(self.device, mem);
                }
                (self.dev_fns.free_memory)(self.device, mem, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        };
        let slab_idx = pool.slabs.len();
        pool.slabs.push(VkMemorySlab {
            memory: mem,
            memory_type_index: mem_type,
            bda,
            host_visible,
            is_image,
            host_mapped,
            allocator,
            live_allocs: 1,
        });
        let host_ptr = if host_mapped != 0 {
            host_mapped + (sub.offset_bytes as usize)
        } else {
            0
        };
        Ok(VkPooledAlloc {
            memory: mem,
            offset: sub.offset_bytes,
            aligned_size: sub.aligned_size_bytes,
            slab_idx: Some(slab_idx),
            host_ptr,
        })
    }

    /// Returns a pooled sub-allocation to its slab (coalescing free spans) or frees dedicated
    /// `VkDeviceMemory` directly.
    pub(crate) fn free_pooled_memory(&self, alloc: VkPooledAlloc) {
        if alloc.memory == 0 {
            return;
        }
        if let Some(idx) = alloc.slab_idx {
            if let Ok(mut pool) = self.slab_pool.lock() {
                if let Some(slab) = pool.slabs.get_mut(idx) {
                    slab.allocator.free(monorok_rhi::GpuSubAllocation {
                        offset_bytes: alloc.offset,
                        aligned_size_bytes: alloc.aligned_size,
                    });
                    slab.live_allocs = slab.live_allocs.saturating_sub(1);
                }
            }
        } else {
            // SAFETY: Dedicated `VkDeviceMemory` allocation not backed by any slab.
            unsafe {
                (self.dev_fns.free_memory)(self.device, alloc.memory, null());
            }
        }
    }

    pub(crate) fn create_host_buffer(
        &self,
        size_bytes: u64,
        usage: u32,
        init_data: Option<&[u8]>,
    ) -> Result<(VkBuffer, VkDeviceMemory), RhiError> {
        let buf_ci = VkBufferCreateInfo {
            s_type: STYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: size_bytes.max(16),
            usage,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        let mut buf: VkBuffer = 0;
        // SAFETY: `buf_ci` is valid stack struct.
        if unsafe {
            (self.dev_fns.create_buffer)(self.device, addr_of!(buf_ci), null(), addr_of_mut!(buf))
        } != VK_SUCCESS
        {
            return Err(RhiError::OutOfDeviceMemory);
        }

        let mut reqs = VkMemoryRequirements::default();
        // SAFETY: Queries memory requirements for `buf`.
        unsafe {
            (self.dev_fns.get_buffer_memory_requirements)(self.device, buf, addr_of_mut!(reqs));
        }
        let Some(mem_type) = self.find_host_visible_mem_type(reqs.memory_type_bits) else {
            // SAFETY: Destroys `buf` on allocation failure.
            unsafe {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        };

        let alloc_info = VkMemoryAllocateInfo {
            s_type: STYPE_MEMORY_ALLOCATE_INFO,
            p_next: null(),
            allocation_size: reqs.size,
            memory_type_index: mem_type,
        };
        let mut mem: VkDeviceMemory = 0;
        // SAFETY: Allocates host-visible coherent GPU memory.
        if unsafe {
            (self.dev_fns.allocate_memory)(
                self.device,
                addr_of!(alloc_info),
                null(),
                addr_of_mut!(mem),
            )
        } != VK_SUCCESS
        {
            // SAFETY: Cleans up `buf` if memory allocation fails.
            unsafe {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        }

        // SAFETY: Binds `mem` at byte offset 0 to `buf`.
        if unsafe { (self.dev_fns.bind_buffer_memory)(self.device, buf, mem, 0) } != VK_SUCCESS {
            // SAFETY: Cleans up `buf` and `mem` on bind failure.
            unsafe {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
                (self.dev_fns.free_memory)(self.device, mem, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        }

        if let Some(bytes) = init_data {
            let mut mapped: *mut c_void = null_mut();
            // SAFETY: Maps host-visible coherent memory, copies `bytes`, and unmaps.
            unsafe {
                if (self.dev_fns.map_memory)(
                    self.device,
                    mem,
                    0,
                    reqs.size,
                    0,
                    addr_of_mut!(mapped),
                ) == VK_SUCCESS
                    && !mapped.is_null()
                {
                    copy_nonoverlapping(bytes.as_ptr(), mapped.cast::<u8>(), bytes.len());
                    (self.dev_fns.unmap_memory)(self.device, mem);
                }
            }
        }
        Ok((buf, mem))
    }

    pub(crate) fn largest_device_local_heap_bytes(&self) -> u64 {
        let count =
            (self.mem_props.memory_heap_count as usize).min(self.mem_props.memory_heaps.len());
        self.mem_props.memory_heaps[..count]
            .iter()
            .filter(|h| (h.flags & 1) != 0)
            .map(|h| h.size)
            .max()
            .unwrap_or(0)
    }

    /// Allocates a pure `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` VRAM buffer (falling back to
    /// host-visible on unified-memory iGPUs), uploading `init_data` via staging `vkCmdCopyBuffer`
    /// or zeroing on GPU via `vkCmdFillBuffer` (`GPU-005`).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn create_device_local_buffer(
        &self,
        size_bytes: u64,
        usage: u32,
        init_data: Option<&[u8]>,
        zero_fill_if_none: bool,
    ) -> Result<(VkBuffer, VkDeviceMemory), RhiError> {
        let aligned_size = (size_bytes.max(16) + 15) & !15;
        let buf_ci = VkBufferCreateInfo {
            s_type: STYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: aligned_size,
            usage: usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        let mut buf: VkBuffer = 0;
        // SAFETY: Creates `DEVICE_LOCAL` buffer on `self.device`.
        if unsafe {
            (self.dev_fns.create_buffer)(self.device, addr_of!(buf_ci), null(), addr_of_mut!(buf))
        } != VK_SUCCESS
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        let mut reqs = VkMemoryRequirements::default();
        // SAFETY: Queries VRAM memory requirements for `buf`.
        unsafe {
            (self.dev_fns.get_buffer_memory_requirements)(self.device, buf, addr_of_mut!(reqs));
        }
        let Some(mem_type) = self.find_device_or_host_mem_type(reqs.memory_type_bits) else {
            // SAFETY: Cleans up `buf` if no suitable memory heap exists.
            unsafe {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: STYPE_MEMORY_ALLOCATE_INFO,
            p_next: null(),
            allocation_size: reqs.size,
            memory_type_index: mem_type,
        };
        let mut mem: VkDeviceMemory = 0;
        // SAFETY: Allocates `DEVICE_LOCAL` memory and binds at offset 0.
        unsafe {
            if (self.dev_fns.allocate_memory)(
                self.device,
                addr_of!(alloc_info),
                null(),
                addr_of_mut!(mem),
            ) != VK_SUCCESS
            {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
                return Err(RhiError::OutOfDeviceMemory);
            }
            if (self.dev_fns.bind_buffer_memory)(self.device, buf, mem, 0) != VK_SUCCESS {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
                (self.dev_fns.free_memory)(self.device, mem, null());
                return Err(RhiError::OutOfDeviceMemory);
            }
        }

        if let Some(bytes) = init_data {
            if !bytes.is_empty() {
                let copy_len = (bytes.len() as u64).min(aligned_size);
                self.stage_and_submit_oneshot(
                    &bytes[..copy_len as usize],
                    16,
                    |cmd, src_buf, src_off| {
                        let region = VkBufferCopy {
                            src_offset: src_off,
                            dst_offset: 0,
                            size: copy_len,
                        };
                        // SAFETY: Uploads staged bytes into `DEVICE_LOCAL` VRAM buffer via `vkCmdCopyBuffer`.
                        unsafe {
                            (self.dev_fns.cmd_copy_buffer)(cmd, src_buf, buf, 1, addr_of!(region));
                        }
                    },
                )?;
            }
        } else if zero_fill_if_none {
            self.submit_oneshot(|cmd| {
                // SAFETY: Zeroes `DEVICE_LOCAL` VRAM buffer via `vkCmdFillBuffer` with zero CPU heap allocation.
                unsafe {
                    (self.dev_fns.cmd_fill_buffer)(cmd, buf, 0, aligned_size, 0);
                }
            })?;
        }
        Ok((buf, mem))
    }

    /// Returns `true` when the GPU exposes a dedicated DMA transfer queue family distinct from
    /// the primary graphics/compute family.
    #[must_use]
    pub(crate) const fn has_dedicated_transfer_family(&self) -> bool {
        self.transfer_queue.is_some() && self.transfer_queue_family.is_some()
    }

    /// Hardware timeline semaphore signaled by [`Self::submit_transfer_timeline`].
    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn transfer_timeline_semaphore(&self) -> VkSemaphore {
        self.transfer_timeline_sem
    }

    /// Hardware timeline semaphore signaled by [`Self::submit_async_compute_timeline`].
    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn async_compute_timeline_semaphore(&self) -> VkSemaphore {
        self.async_compute_timeline_sem
    }

    /// Allocates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` ring upload buffer (optionally
    /// BDA-enabled) so hot-path uploads perform a single `memcpy` with zero
    /// `vkMapMemory`/`vkAllocateMemory` calls (`GPU-005`).
    pub(crate) fn create_persistent_mapped_buffer(
        &self,
        size_bytes: u64,
        usage: u32,
        bda_rt: Option<&crate::vk_rt::RtExtensionFns>,
    ) -> Result<(VkBuffer, VkDeviceMemory, usize, u64), RhiError> {
        let cap = size_bytes.max(64);
        let eff_usage = if bda_rt.is_some() {
            usage | crate::vk_rt::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
        } else {
            usage
        };
        let buf_ci = VkBufferCreateInfo {
            s_type: STYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: cap,
            usage: eff_usage,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        let mut buf: VkBuffer = 0;
        // SAFETY: Creates host-visible upload buffer.
        if unsafe {
            (self.dev_fns.create_buffer)(self.device, addr_of!(buf_ci), null(), addr_of_mut!(buf))
        } != VK_SUCCESS
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        let mut reqs = VkMemoryRequirements::default();
        // SAFETY: Queries buffer memory requirements.
        unsafe {
            (self.dev_fns.get_buffer_memory_requirements)(self.device, buf, addr_of_mut!(reqs));
        }
        let Some(mem_type) = self.find_host_visible_mem_type(reqs.memory_type_bits) else {
            // SAFETY: Cleans up `buf` if host-visible memory is unavailable.
            unsafe {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        };
        let flags_info = crate::vk_rt::VkMemoryAllocateFlagsInfo {
            s_type: crate::vk_rt::STYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: null(),
            flags: crate::vk_rt::VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: STYPE_MEMORY_ALLOCATE_INFO,
            p_next: if bda_rt.is_some() {
                addr_of!(flags_info).cast::<c_void>()
            } else {
                null()
            },
            allocation_size: reqs.size,
            memory_type_index: mem_type,
        };
        let mut mem: VkDeviceMemory = 0;
        let mut mapped: *mut c_void = null_mut();
        // SAFETY: Allocates, binds, persistently maps, and zeroes host-coherent upload buffer.
        unsafe {
            if (self.dev_fns.allocate_memory)(
                self.device,
                addr_of!(alloc_info),
                null(),
                addr_of_mut!(mem),
            ) != VK_SUCCESS
            {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
                return Err(RhiError::OutOfDeviceMemory);
            }
            if (self.dev_fns.bind_buffer_memory)(self.device, buf, mem, 0) != VK_SUCCESS {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
                (self.dev_fns.free_memory)(self.device, mem, null());
                return Err(RhiError::OutOfDeviceMemory);
            }
            if (self.dev_fns.map_memory)(self.device, mem, 0, cap, 0, addr_of_mut!(mapped))
                != VK_SUCCESS
                || mapped.is_null()
            {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
                (self.dev_fns.free_memory)(self.device, mem, null());
                return Err(RhiError::BackendInitFailed);
            }
            std::ptr::write_bytes(mapped.cast::<u8>(), 0, cap as usize);
        }
        let dev_addr = if let Some(rt) = bda_rt {
            let bda_info = crate::vk_rt::VkBufferDeviceAddressInfo {
                s_type: crate::vk_rt::STYPE_BUFFER_DEVICE_ADDRESS_INFO,
                p_next: null(),
                buffer: buf,
            };
            // SAFETY: Queries BDA virtual address for `buf`.
            unsafe { (rt.get_buf_addr)(self.device, addr_of!(bda_info)) }
        } else {
            0
        };
        Ok((buf, mem, mapped as usize, dev_addr))
    }
}
