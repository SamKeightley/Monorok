mod commands;
mod device;
mod loader;
mod memory;
mod swapchain;
mod types;

use std::ffi::c_void;
use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::DeviceCapabilities;

use loader::close_vulkan_library;
pub(crate) use loader::{load_dev_fn, VkDeviceFns, VkInstanceFns};
use types::{
    Hmodule, VkInstance, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties,
    VkSemaphoreTypeCreateInfo, STYPE_SEMAPHORE_TYPE_CREATE_INFO, VK_SEMAPHORE_TYPE_TIMELINE,
};
pub(crate) use types::{
    VkBuffer, VkBufferCopy, VkBufferCreateInfo, VkCommandBuffer, VkCommandBufferAllocateInfo,
    VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo, VkComputePipelineCreateInfo,
    VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDevice, VkDeviceMemory,
    VkExtent2D, VkExtent3D, VkFence, VkImage, VkImageBlit, VkImageCreateInfo, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkMemoryAllocateInfo,
    VkMemoryBarrier, VkMemoryRequirements, VkPipeline, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkPresentInfoKHR, VkQueryPool,
    VkQueryPoolCreateInfo, VkQueue, VkSampler, VkSamplerCreateInfo, VkSemaphore,
    VkSemaphoreCreateInfo, VkSemaphoreWaitInfo, VkShaderModule, VkShaderModuleCreateInfo,
    VkSubmitInfo, VkSurfaceKHR, VkSwapchainKHR, VkTimelineSemaphoreSubmitInfo,
    VkWriteDescriptorSet, STYPE_BUFFER_CREATE_INFO, STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_COMMAND_POOL_CREATE_INFO,
    STYPE_COMPUTE_PIPELINE_CREATE_INFO, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    STYPE_IMAGE_CREATE_INFO, STYPE_IMAGE_MEMORY_BARRIER, STYPE_IMAGE_VIEW_CREATE_INFO,
    STYPE_MEMORY_ALLOCATE_INFO, STYPE_MEMORY_BARRIER, STYPE_PIPELINE_LAYOUT_CREATE_INFO,
    STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, STYPE_PRESENT_INFO_KHR, STYPE_QUERY_POOL_CREATE_INFO,
    STYPE_SAMPLER_CREATE_INFO, STYPE_SEMAPHORE_CREATE_INFO, STYPE_SEMAPHORE_WAIT_INFO,
    STYPE_SHADER_MODULE_CREATE_INFO, STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_INDIRECT_COMMAND_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_ERROR_DEVICE_LOST,
    VK_ERROR_OUT_OF_DATE_KHR, VK_FILTER_LINEAR, VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_UNORM,
    VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK,
    VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK,
    VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC6H_UFLOAT_BLOCK,
    VK_FORMAT_BC7_SRGB_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_R8G8B8A8_SRGB,
    VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUERY_RESULT_64_BIT,
    VK_QUERY_TYPE_TIMESTAMP, VK_SHADER_STAGE_COMPUTE_BIT, VK_SUBOPTIMAL_KHR, VK_SUCCESS,
};

pub(crate) struct SwapchainState {
    pub(super) surface: VkSurfaceKHR,
    pub(crate) swapchain: VkSwapchainKHR,
    pub(crate) images: Vec<VkImage>,
    pub(crate) image_format: u32,
    pub(crate) extent: VkExtent2D,
    pub(crate) acquire_fence: VkFence,
    pub(crate) render_done_semaphores: Vec<VkSemaphore>,
    pub(super) present_sem_cursor: std::sync::atomic::AtomicUsize,
    pub(crate) needs_recreate: std::sync::atomic::AtomicBool,
    pub(crate) present_stage_buf: VkBuffer,
    pub(crate) present_stage_mem: VkDeviceMemory,
    pub(crate) present_stage_mapped: usize,
    pub(crate) present_stage_cap: usize,
}

impl SwapchainState {
    /// Returns the next binary presentation semaphore in a submission-paced ring larger than
    /// `images.len() + FRAMES_IN_FLIGHT`, avoiding unsafe reuse of `render_done_semaphores[img_idx]`
    /// when WSI returns the same image index back-to-back in MAILBOX/IMMEDIATE modes.
    pub(crate) fn next_present_semaphore(&self) -> VkSemaphore {
        if self.render_done_semaphores.is_empty() {
            return 0;
        }
        let idx = self
            .present_sem_cursor
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % self.render_done_semaphores.len();
        self.render_done_semaphores[idx]
    }

    pub(crate) fn mark_out_of_date(&self) {
        self.needs_recreate
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

pub(super) const VK_SLAB_BLOCK_BYTES: u64 = 64 * 1024 * 1024;
pub(super) const VK_SLAB_MAX_SUBALLOC_BYTES: u64 = 32 * 1024 * 1024;

/// Pooled or dedicated Vulkan `VkDeviceMemory` allocation handle returned by
/// [`VulkanHardwareRuntime::alloc_pooled_memory`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VkPooledAlloc {
    pub(crate) memory: VkDeviceMemory,
    pub(crate) offset: u64,
    pub(crate) aligned_size: u64,
    pub(crate) slab_idx: Option<usize>,
    pub(crate) host_ptr: usize,
}

pub(super) struct VkMemorySlab {
    pub(super) memory: VkDeviceMemory,
    pub(super) memory_type_index: u32,
    pub(super) bda: bool,
    pub(super) host_visible: bool,
    pub(super) is_image: bool,
    pub(super) host_mapped: usize,
    pub(super) allocator: monorok_rhi::GpuHeapSubAllocator,
    pub(super) live_allocs: usize,
}

#[derive(Default)]
pub(super) struct VkSlabPool {
    pub(super) slabs: Vec<VkMemorySlab>,
}

pub(crate) const ASYNC_QUEUE_SLOTS: usize = 2;

pub(super) struct VkAsyncQueueState {
    pub(super) queue: VkQueue,
    #[allow(dead_code)]
    pub(super) queue_family_index: u32,
    pub(super) is_dedicated: bool,
    pub(super) command_pools: [VkCommandPool; ASYNC_QUEUE_SLOTS],
    pub(super) command_buffers: [VkCommandBuffer; ASYNC_QUEUE_SLOTS],
    pub(super) slot_timelines: [u64; ASYNC_QUEUE_SLOTS],
    pub(super) next_slot: usize,
    pub(super) timeline_semaphore: VkSemaphore,
    pub(super) last_signaled: u64,
}

pub(super) unsafe fn create_async_queue_state(
    device: VkDevice,
    dev_fns: &VkDeviceFns,
    queue: VkQueue,
    queue_family_index: u32,
    is_dedicated: bool,
) -> Option<VkAsyncQueueState> {
    let sem_type = VkSemaphoreTypeCreateInfo {
        s_type: STYPE_SEMAPHORE_TYPE_CREATE_INFO,
        p_next: null(),
        semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
        initial_value: 0,
    };
    let sem_ci = VkSemaphoreCreateInfo {
        s_type: STYPE_SEMAPHORE_CREATE_INFO,
        p_next: addr_of!(sem_type).cast::<c_void>(),
        flags: 0,
    };
    let mut timeline_semaphore: VkSemaphore = 0;
    // SAFETY: Creates dedicated hardware timeline semaphore for async queue pipelining.
    if unsafe {
        (dev_fns.create_semaphore)(
            device,
            addr_of!(sem_ci),
            null(),
            addr_of_mut!(timeline_semaphore),
        )
    } != VK_SUCCESS
        || timeline_semaphore == 0
    {
        return None;
    }

    let mut command_pools = [0u64; ASYNC_QUEUE_SLOTS];
    let mut command_buffers = [0usize; ASYNC_QUEUE_SLOTS];
    let pool_ci = VkCommandPoolCreateInfo {
        s_type: STYPE_COMMAND_POOL_CREATE_INFO,
        p_next: null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queue_family_index,
    };
    for slot in 0..ASYNC_QUEUE_SLOTS {
        // SAFETY: Allocates one resettable command pool + primary command buffer per in-flight slot.
        let pool_ok = unsafe {
            (dev_fns.create_command_pool)(
                device,
                addr_of!(pool_ci),
                null(),
                addr_of_mut!(command_pools[slot]),
            )
        } == VK_SUCCESS
            && command_pools[slot] != 0;
        if !pool_ok {
            // SAFETY: Cleans up partially created pools and timeline semaphore on error.
            unsafe {
                for &p in &command_pools[..slot] {
                    if p != 0 {
                        (dev_fns.destroy_command_pool)(device, p, null());
                    }
                }
                (dev_fns.destroy_semaphore)(device, timeline_semaphore, null());
            }
            return None;
        }
        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: null(),
            command_pool: command_pools[slot],
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        // SAFETY: Allocates primary command buffer from `command_pools[slot]`.
        let cb_ok = unsafe {
            (dev_fns.allocate_command_buffers)(
                device,
                addr_of!(cb_ai),
                addr_of_mut!(command_buffers[slot]),
            )
        } == VK_SUCCESS
            && command_buffers[slot] != 0;
        if !cb_ok {
            // SAFETY: Cleans up created pools and timeline semaphore on error.
            unsafe {
                for &p in &command_pools[..=slot] {
                    if p != 0 {
                        (dev_fns.destroy_command_pool)(device, p, null());
                    }
                }
                (dev_fns.destroy_semaphore)(device, timeline_semaphore, null());
            }
            return None;
        }
    }

    Some(VkAsyncQueueState {
        queue,
        queue_family_index,
        is_dedicated,
        command_pools,
        command_buffers,
        slot_timelines: [0; ASYNC_QUEUE_SLOTS],
        next_slot: 0,
        timeline_semaphore,
        last_signaled: 0,
    })
}

pub(super) unsafe fn destroy_async_queue_state(
    device: VkDevice,
    dev_fns: &VkDeviceFns,
    state: &mut VkAsyncQueueState,
) {
    // SAFETY: Called during `Drop` after `vkDeviceWaitIdle`.
    unsafe {
        for p in &mut state.command_pools {
            if *p != 0 {
                (dev_fns.destroy_command_pool)(device, *p, null());
                *p = 0;
            }
        }
        if state.timeline_semaphore != 0 {
            (dev_fns.destroy_semaphore)(device, state.timeline_semaphore, null());
            state.timeline_semaphore = 0;
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
pub(crate) struct VulkanHardwareRuntime {
    module: Hmodule,
    instance: VkInstance,
    physical_device: VkPhysicalDevice,
    pub(crate) device: VkDevice,
    pub(crate) queue: VkQueue,
    pub(crate) queue_family_index: u32,
    pub(crate) async_compute_queue: Option<VkQueue>,
    pub(crate) async_compute_queue_family: Option<u32>,
    pub(crate) transfer_queue: Option<VkQueue>,
    pub(crate) transfer_queue_family: Option<u32>,
    mem_props: VkPhysicalDeviceMemoryProperties,
    slab_pool: std::sync::Mutex<VkSlabPool>,
    pub(crate) command_pool: VkCommandPool,
    pub(crate) command_buffer: VkCommandBuffer,
    oneshot_fence: VkFence,
    pub(crate) timeline_semaphore: VkSemaphore,
    pub(crate) last_signaled_timeline: u64,
    transfer_timeline_sem: VkSemaphore,
    async_compute_timeline_sem: VkSemaphore,
    transfer_state: std::sync::Mutex<VkAsyncQueueState>,
    async_compute_state: std::sync::Mutex<VkAsyncQueueState>,
    staging_ring: std::sync::Mutex<Option<crate::vk_common::VkStagingRing>>,
    timestamp_pool: VkQueryPool,
    pub(crate) swapchain: Option<SwapchainState>,
    pub(crate) inst_fns: VkInstanceFns,
    pub(crate) dev_fns: VkDeviceFns,
    pub(crate) hw_rt_enabled: bool,
    pub(crate) sampler_anisotropy: bool,
    pub(crate) texture_compression_bc: bool,
    pub(crate) nonuniform_sampled_indexing: bool,
    pub(crate) adapter_name: String,
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) driver_version: u32,
    pub(crate) timestamp_period_ns: f32,
    pub(crate) last_gpu_timestamp_ticks: u64,
    pub(crate) capabilities: DeviceCapabilities,
    pub(crate) validation_enabled: bool,
}

impl Drop for VulkanHardwareRuntime {
    fn drop(&mut self) {
        self.destroy_swapchain_state();
        // SAFETY: Waits for GPU idle and destroys Vulkan resources in strict reverse creation order.
        unsafe {
            let _ = (self.dev_fns.device_wait_idle)(self.device);
            if let Ok(mut ring_guard) = self.staging_ring.lock() {
                if let Some(mut ring) = ring_guard.take() {
                    ring.destroy(self);
                }
            }
            if let Ok(mut tx_state) = self.transfer_state.lock() {
                destroy_async_queue_state(self.device, &self.dev_fns, &mut tx_state);
            }
            if let Ok(mut ac_state) = self.async_compute_state.lock() {
                destroy_async_queue_state(self.device, &self.dev_fns, &mut ac_state);
            }
            if let Ok(mut pool) = self.slab_pool.lock() {
                for slab in pool.slabs.drain(..) {
                    if slab.host_mapped != 0 && slab.memory != 0 {
                        (self.dev_fns.unmap_memory)(self.device, slab.memory);
                    }
                    if slab.memory != 0 {
                        (self.dev_fns.free_memory)(self.device, slab.memory, null());
                    }
                }
            }
            if self.oneshot_fence != 0 {
                (self.dev_fns.destroy_fence)(self.device, self.oneshot_fence, null());
            }
            if self.timestamp_pool != 0 {
                (self.dev_fns.destroy_query_pool)(self.device, self.timestamp_pool, null());
            }
            if self.command_pool != 0 {
                (self.dev_fns.destroy_command_pool)(self.device, self.command_pool, null());
            }
            if self.timeline_semaphore != 0 {
                (self.dev_fns.destroy_semaphore)(self.device, self.timeline_semaphore, null());
            }
            if self.device != 0 {
                (self.dev_fns.destroy_device)(self.device, null());
            }
            if self.instance != 0 {
                (self.inst_fns.destroy_instance)(self.instance, null());
            }
        }
        close_vulkan_library(self.module);
    }
}
