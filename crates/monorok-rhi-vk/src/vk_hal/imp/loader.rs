use std::ffi::{c_char, c_void, CStr};
use std::mem::{size_of, transmute_copy};

#[allow(clippy::wildcard_imports)]
use super::types::*;
use super::VulkanHardwareRuntime;

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
    fn FreeLibrary(h_lib_module: Hmodule) -> i32;
    fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

pub(super) fn open_vulkan_library() -> Hmodule {
    #[cfg(target_os = "windows")]
    {
        let dll_wide: Vec<u16> = "vulkan-1.dll\0".encode_utf16().collect();
        // SAFETY: `dll_wide` is NUL-terminated UTF-16.
        unsafe { LoadLibraryW(dll_wide.as_ptr()) }
    }
    #[cfg(target_os = "linux")]
    {
        const RTLD_NOW: i32 = 2;
        // SAFETY: Loads `libvulkan.so.1` (or `libvulkan.so`) dynamically on Linux.
        unsafe {
            let h = dlopen(c"libvulkan.so.1".as_ptr(), RTLD_NOW);
            let h = if h.is_null() {
                dlopen(c"libvulkan.so".as_ptr(), RTLD_NOW)
            } else {
                h
            };
            h as isize
        }
    }
}

pub(super) fn lookup_vulkan_entry(module: Hmodule) -> *mut c_void {
    #[cfg(target_os = "windows")]
    {
        // SAFETY: Queries `vkGetInstanceProcAddr` from loaded `vulkan-1.dll`.
        unsafe { GetProcAddress(module, c"vkGetInstanceProcAddr".as_ptr()) }
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: Queries `vkGetInstanceProcAddr` from loaded `libvulkan.so.1`.
        unsafe { dlsym(module as *mut c_void, c"vkGetInstanceProcAddr".as_ptr()) }
    }
}

pub(super) fn close_vulkan_library(module: Hmodule) {
    if module == 0 {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        // SAFETY: Frees valid `vulkan-1.dll` module handle.
        unsafe {
            let _ = FreeLibrary(module);
        }
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: Closes valid `libvulkan.so.1` `dlopen` handle.
        unsafe {
            let _ = dlclose(module as *mut c_void);
        }
    }
}

pub(crate) struct VkInstanceFns {
    pub(crate) destroy_instance: unsafe extern "system" fn(VkInstance, *const c_void),
    pub(super) enumerate_physical_devices:
        unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    pub(super) get_physical_device_properties:
        unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceHeader),
    pub(super) get_physical_device_features:
        Option<unsafe extern "system" fn(VkPhysicalDevice, *mut [u32; 55])>,
    pub(super) get_physical_device_features2:
        Option<unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2)>,
    pub(super) get_physical_device_memory_properties:
        unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    pub(super) get_physical_device_queue_family_properties:
        unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    pub(super) enumerate_device_extension_properties: unsafe extern "system" fn(
        VkPhysicalDevice,
        *const c_char,
        *mut u32,
        *mut VkExtensionProperties,
    ) -> VkResult,
    pub(super) create_device: unsafe extern "system" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> VkResult,
    pub(crate) get_device_proc_addr: FnGetDeviceProcAddr,
    #[cfg(target_os = "windows")]
    pub(super) create_win32_surface_khr: Option<
        unsafe extern "system" fn(
            VkInstance,
            *const VkWin32SurfaceCreateInfoKHR,
            *const c_void,
            *mut VkSurfaceKHR,
        ) -> VkResult,
    >,
    #[cfg(target_os = "linux")]
    pub(super) create_xlib_surface_khr: Option<
        unsafe extern "system" fn(
            VkInstance,
            *const VkXlibSurfaceCreateInfoKHR,
            *const c_void,
            *mut VkSurfaceKHR,
        ) -> VkResult,
    >,
    pub(super) destroy_surface_khr:
        Option<unsafe extern "system" fn(VkInstance, VkSurfaceKHR, *const c_void)>,
    pub(super) get_surface_support_khr: Option<
        unsafe extern "system" fn(VkPhysicalDevice, u32, VkSurfaceKHR, *mut u32) -> VkResult,
    >,
    pub(super) get_surface_capabilities_khr: Option<
        unsafe extern "system" fn(
            VkPhysicalDevice,
            VkSurfaceKHR,
            *mut VkSurfaceCapabilitiesKHR,
        ) -> VkResult,
    >,
    pub(super) get_surface_formats_khr: Option<
        unsafe extern "system" fn(
            VkPhysicalDevice,
            VkSurfaceKHR,
            *mut u32,
            *mut VkSurfaceFormatKHR,
        ) -> VkResult,
    >,
    pub(super) get_surface_present_modes_khr: Option<
        unsafe extern "system" fn(VkPhysicalDevice, VkSurfaceKHR, *mut u32, *mut u32) -> VkResult,
    >,
}

pub(crate) struct VkDeviceFns {
    pub(crate) destroy_device: unsafe extern "system" fn(VkDevice, *const c_void),
    pub(super) get_device_queue: unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue),
    pub(crate) device_wait_idle: unsafe extern "system" fn(VkDevice) -> VkResult,
    pub(crate) create_semaphore: unsafe extern "system" fn(
        VkDevice,
        *const VkSemaphoreCreateInfo,
        *const c_void,
        *mut VkSemaphore,
    ) -> VkResult,
    pub(crate) destroy_semaphore: unsafe extern "system" fn(VkDevice, VkSemaphore, *const c_void),
    pub(crate) wait_semaphores:
        unsafe extern "system" fn(VkDevice, *const VkSemaphoreWaitInfo, u64) -> VkResult,
    pub(super) create_fence: unsafe extern "system" fn(
        VkDevice,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkFence,
    ) -> VkResult,
    pub(super) destroy_fence: unsafe extern "system" fn(VkDevice, VkFence, *const c_void),
    pub(crate) wait_for_fences:
        unsafe extern "system" fn(VkDevice, u32, *const VkFence, u32, u64) -> VkResult,
    pub(crate) reset_fences: unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult,
    pub(crate) create_command_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult,
    pub(crate) destroy_command_pool:
        unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void),
    pub(crate) reset_command_pool:
        unsafe extern "system" fn(VkDevice, VkCommandPool, u32) -> VkResult,
    pub(crate) allocate_command_buffers: unsafe extern "system" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> VkResult,
    pub(crate) begin_command_buffer:
        unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    pub(crate) end_command_buffer: unsafe extern "system" fn(VkCommandBuffer) -> VkResult,
    pub(crate) queue_submit:
        unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    pub(crate) queue_wait_idle: unsafe extern "system" fn(VkQueue) -> VkResult,
    pub(crate) create_buffer: unsafe extern "system" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> VkResult,
    pub(crate) destroy_buffer: unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void),
    pub(crate) get_buffer_memory_requirements:
        unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    pub(crate) allocate_memory: unsafe extern "system" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult,
    pub(crate) free_memory: unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void),
    pub(crate) bind_buffer_memory:
        unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> VkResult,
    pub(crate) create_image: unsafe extern "system" fn(
        VkDevice,
        *const VkImageCreateInfo,
        *const c_void,
        *mut VkImage,
    ) -> VkResult,
    pub(crate) destroy_image: unsafe extern "system" fn(VkDevice, VkImage, *const c_void),
    pub(crate) get_image_memory_requirements:
        unsafe extern "system" fn(VkDevice, VkImage, *mut VkMemoryRequirements),
    pub(crate) bind_image_memory:
        unsafe extern "system" fn(VkDevice, VkImage, VkDeviceMemory, u64) -> VkResult,
    pub(crate) create_image_view: unsafe extern "system" fn(
        VkDevice,
        *const VkImageViewCreateInfo,
        *const c_void,
        *mut VkImageView,
    ) -> VkResult,
    pub(crate) destroy_image_view: unsafe extern "system" fn(VkDevice, VkImageView, *const c_void),
    pub(crate) create_sampler: unsafe extern "system" fn(
        VkDevice,
        *const VkSamplerCreateInfo,
        *const c_void,
        *mut VkSampler,
    ) -> VkResult,
    pub(crate) destroy_sampler: unsafe extern "system" fn(VkDevice, VkSampler, *const c_void),
    pub(crate) map_memory: unsafe extern "system" fn(
        VkDevice,
        VkDeviceMemory,
        u64,
        u64,
        u32,
        *mut *mut c_void,
    ) -> VkResult,
    pub(crate) unmap_memory: unsafe extern "system" fn(VkDevice, VkDeviceMemory),
    pub(crate) create_shader_module: unsafe extern "system" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult,
    pub(crate) destroy_shader_module:
        unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void),
    pub(crate) create_descriptor_set_layout: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult,
    pub(crate) destroy_descriptor_set_layout:
        unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    pub(crate) create_pipeline_layout: unsafe extern "system" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult,
    pub(crate) destroy_pipeline_layout:
        unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void),
    pub(crate) create_compute_pipelines: unsafe extern "system" fn(
        VkDevice,
        u64,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    pub(crate) destroy_pipeline: unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void),
    pub(crate) create_descriptor_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult,
    pub(crate) destroy_descriptor_pool:
        unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void),
    pub(crate) allocate_descriptor_sets: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorSetAllocateInfo,
        *mut VkDescriptorSet,
    ) -> VkResult,
    pub(crate) update_descriptor_sets:
        unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    pub(crate) cmd_bind_pipeline: unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline),
    pub(crate) cmd_bind_descriptor_sets: unsafe extern "system" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    pub(crate) cmd_dispatch: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32),
    pub(crate) cmd_dispatch_indirect: unsafe extern "system" fn(VkCommandBuffer, VkBuffer, u64),
    pub(crate) cmd_pipeline_barrier: unsafe extern "system" fn(
        VkCommandBuffer,
        u32,
        u32,
        u32,
        u32,
        *const c_void,
        u32,
        *const c_void,
        u32,
        *const VkImageMemoryBarrier,
    ),
    pub(super) cmd_clear_color_image: unsafe extern "system" fn(
        VkCommandBuffer,
        VkImage,
        u32,
        *const VkClearColorValue,
        u32,
        *const VkImageSubresourceRange,
    ),
    pub(crate) cmd_copy_buffer:
        unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy),
    pub(crate) cmd_fill_buffer: unsafe extern "system" fn(VkCommandBuffer, VkBuffer, u64, u64, u32),
    pub(crate) cmd_copy_buffer_to_image: unsafe extern "system" fn(
        VkCommandBuffer,
        VkBuffer,
        VkImage,
        u32,
        u32,
        *const crate::vk_rt::VkBufferImageCopy,
    ),
    pub(crate) cmd_blit_image: Option<
        unsafe extern "system" fn(
            VkCommandBuffer,
            VkImage,
            u32,
            VkImage,
            u32,
            u32,
            *const VkImageBlit,
            u32,
        ),
    >,
    pub(crate) create_query_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkQueryPoolCreateInfo,
        *const c_void,
        *mut VkQueryPool,
    ) -> VkResult,
    pub(crate) destroy_query_pool: unsafe extern "system" fn(VkDevice, VkQueryPool, *const c_void),
    pub(crate) get_query_pool_results: unsafe extern "system" fn(
        VkDevice,
        VkQueryPool,
        u32,
        u32,
        usize,
        *mut c_void,
        u64,
        u32,
    ) -> VkResult,
    pub(crate) cmd_reset_query_pool:
        unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32),
    pub(crate) cmd_write_timestamp:
        unsafe extern "system" fn(VkCommandBuffer, u32, VkQueryPool, u32),
    pub(super) create_swapchain_khr: Option<
        unsafe extern "system" fn(
            VkDevice,
            *const VkSwapchainCreateInfoKHR,
            *const c_void,
            *mut VkSwapchainKHR,
        ) -> VkResult,
    >,
    pub(super) destroy_swapchain_khr:
        Option<unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const c_void)>,
    pub(super) get_swapchain_images_khr: Option<
        unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *mut u32, *mut VkImage) -> VkResult,
    >,
    pub(crate) acquire_next_image_khr: Option<
        unsafe extern "system" fn(
            VkDevice,
            VkSwapchainKHR,
            u64,
            VkSemaphore,
            VkFence,
            *mut u32,
        ) -> VkResult,
    >,
    pub(crate) queue_present_khr:
        Option<unsafe extern "system" fn(VkQueue, *const VkPresentInfoKHR) -> VkResult>,
    pub(crate) cmd_draw_mesh_tasks_ext:
        Option<unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32)>,
}

pub(super) fn cstr_from_bytes(buf: &[u8]) -> String {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..nul_pos]).into_owned()
}

pub(super) unsafe fn load_inst_fn<F: Copy>(
    gipa: FnGetInstanceProcAddr,
    inst: VkInstance,
    name: &CStr,
) -> Option<F> {
    debug_assert_eq!(size_of::<*mut c_void>(), size_of::<F>());
    // SAFETY: `name` is a static NUL-terminated Vulkan symbol and `F` is a pointer-sized C `"system"` fn.
    unsafe {
        let p = gipa(inst, name.as_ptr());
        if p.is_null() {
            None
        } else {
            Some(transmute_copy::<*mut c_void, F>(&p))
        }
    }
}

pub(crate) unsafe fn load_dev_fn<F: Copy>(
    gdpa: FnGetDeviceProcAddr,
    dev: VkDevice,
    name: &CStr,
) -> Option<F> {
    debug_assert_eq!(size_of::<*mut c_void>(), size_of::<F>());
    // SAFETY: `name` is a static NUL-terminated Vulkan symbol and `F` is a pointer-sized C `"system"` fn.
    unsafe {
        let p = gdpa(dev, name.as_ptr());
        if p.is_null() {
            None
        } else {
            Some(transmute_copy::<*mut c_void, F>(&p))
        }
    }
}

impl VulkanHardwareRuntime {
    pub(super) unsafe fn load_instance_fns(
        gipa: FnGetInstanceProcAddr,
        inst: VkInstance,
        has_any_surface: bool,
        has_win32_surface: bool,
        has_xlib_surface: bool,
    ) -> Option<VkInstanceFns> {
        let _ = (has_win32_surface, has_xlib_surface);
        // SAFETY: Loads standard Vulkan 1.0–1.3 instance-level function pointers.
        unsafe {
            Some(VkInstanceFns {
                destroy_instance: load_inst_fn(gipa, inst, c"vkDestroyInstance")?,
                enumerate_physical_devices: load_inst_fn(
                    gipa,
                    inst,
                    c"vkEnumeratePhysicalDevices",
                )?,
                get_physical_device_properties: load_inst_fn(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceProperties",
                )?,
                get_physical_device_features: load_inst_fn(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceFeatures",
                ),
                get_physical_device_features2: load_inst_fn(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceFeatures2",
                ),
                get_physical_device_memory_properties: load_inst_fn(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceMemoryProperties",
                )?,
                get_physical_device_queue_family_properties: load_inst_fn(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceQueueFamilyProperties",
                )?,
                enumerate_device_extension_properties: load_inst_fn(
                    gipa,
                    inst,
                    c"vkEnumerateDeviceExtensionProperties",
                )?,
                create_device: load_inst_fn(gipa, inst, c"vkCreateDevice")?,
                get_device_proc_addr: load_inst_fn(gipa, inst, c"vkGetDeviceProcAddr")?,
                #[cfg(target_os = "windows")]
                create_win32_surface_khr: has_win32_surface
                    .then(|| load_inst_fn(gipa, inst, c"vkCreateWin32SurfaceKHR"))
                    .flatten(),
                #[cfg(target_os = "linux")]
                create_xlib_surface_khr: has_xlib_surface
                    .then(|| load_inst_fn(gipa, inst, c"vkCreateXlibSurfaceKHR"))
                    .flatten(),
                destroy_surface_khr: has_any_surface
                    .then(|| load_inst_fn(gipa, inst, c"vkDestroySurfaceKHR"))
                    .flatten(),
                get_surface_support_khr: has_any_surface
                    .then(|| load_inst_fn(gipa, inst, c"vkGetPhysicalDeviceSurfaceSupportKHR"))
                    .flatten(),
                get_surface_capabilities_khr: has_any_surface
                    .then(|| load_inst_fn(gipa, inst, c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))
                    .flatten(),
                get_surface_formats_khr: has_any_surface
                    .then(|| load_inst_fn(gipa, inst, c"vkGetPhysicalDeviceSurfaceFormatsKHR"))
                    .flatten(),
                get_surface_present_modes_khr: has_any_surface
                    .then(|| load_inst_fn(gipa, inst, c"vkGetPhysicalDeviceSurfacePresentModesKHR"))
                    .flatten(),
            })
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) unsafe fn load_device_fns(
        gdpa: FnGetDeviceProcAddr,
        dev: VkDevice,
        has_swapchain: bool,
        has_mesh_shader: bool,
    ) -> Option<VkDeviceFns> {
        // SAFETY: Resolves device-specific Vulkan function pointers via `vkGetDeviceProcAddr`.
        unsafe {
            Some(VkDeviceFns {
                destroy_device: load_dev_fn(gdpa, dev, c"vkDestroyDevice")?,
                get_device_queue: load_dev_fn(gdpa, dev, c"vkGetDeviceQueue")?,
                device_wait_idle: load_dev_fn(gdpa, dev, c"vkDeviceWaitIdle")?,
                create_semaphore: load_dev_fn(gdpa, dev, c"vkCreateSemaphore")?,
                destroy_semaphore: load_dev_fn(gdpa, dev, c"vkDestroySemaphore")?,
                wait_semaphores: load_dev_fn(gdpa, dev, c"vkWaitSemaphores")?,
                create_fence: load_dev_fn(gdpa, dev, c"vkCreateFence")?,
                destroy_fence: load_dev_fn(gdpa, dev, c"vkDestroyFence")?,
                wait_for_fences: load_dev_fn(gdpa, dev, c"vkWaitForFences")?,
                reset_fences: load_dev_fn(gdpa, dev, c"vkResetFences")?,
                create_command_pool: load_dev_fn(gdpa, dev, c"vkCreateCommandPool")?,
                destroy_command_pool: load_dev_fn(gdpa, dev, c"vkDestroyCommandPool")?,
                reset_command_pool: load_dev_fn(gdpa, dev, c"vkResetCommandPool")?,
                allocate_command_buffers: load_dev_fn(gdpa, dev, c"vkAllocateCommandBuffers")?,
                begin_command_buffer: load_dev_fn(gdpa, dev, c"vkBeginCommandBuffer")?,
                end_command_buffer: load_dev_fn(gdpa, dev, c"vkEndCommandBuffer")?,
                queue_submit: load_dev_fn(gdpa, dev, c"vkQueueSubmit")?,
                queue_wait_idle: load_dev_fn(gdpa, dev, c"vkQueueWaitIdle")?,
                create_buffer: load_dev_fn(gdpa, dev, c"vkCreateBuffer")?,
                destroy_buffer: load_dev_fn(gdpa, dev, c"vkDestroyBuffer")?,
                get_buffer_memory_requirements: load_dev_fn(
                    gdpa,
                    dev,
                    c"vkGetBufferMemoryRequirements",
                )?,
                allocate_memory: load_dev_fn(gdpa, dev, c"vkAllocateMemory")?,
                free_memory: load_dev_fn(gdpa, dev, c"vkFreeMemory")?,
                bind_buffer_memory: load_dev_fn(gdpa, dev, c"vkBindBufferMemory")?,
                create_image: load_dev_fn(gdpa, dev, c"vkCreateImage")?,
                destroy_image: load_dev_fn(gdpa, dev, c"vkDestroyImage")?,
                get_image_memory_requirements: load_dev_fn(
                    gdpa,
                    dev,
                    c"vkGetImageMemoryRequirements",
                )?,
                bind_image_memory: load_dev_fn(gdpa, dev, c"vkBindImageMemory")?,
                create_image_view: load_dev_fn(gdpa, dev, c"vkCreateImageView")?,
                destroy_image_view: load_dev_fn(gdpa, dev, c"vkDestroyImageView")?,
                create_sampler: load_dev_fn(gdpa, dev, c"vkCreateSampler")?,
                destroy_sampler: load_dev_fn(gdpa, dev, c"vkDestroySampler")?,
                map_memory: load_dev_fn(gdpa, dev, c"vkMapMemory")?,
                unmap_memory: load_dev_fn(gdpa, dev, c"vkUnmapMemory")?,
                create_shader_module: load_dev_fn(gdpa, dev, c"vkCreateShaderModule")?,
                destroy_shader_module: load_dev_fn(gdpa, dev, c"vkDestroyShaderModule")?,
                create_descriptor_set_layout: load_dev_fn(
                    gdpa,
                    dev,
                    c"vkCreateDescriptorSetLayout",
                )?,
                destroy_descriptor_set_layout: load_dev_fn(
                    gdpa,
                    dev,
                    c"vkDestroyDescriptorSetLayout",
                )?,
                create_pipeline_layout: load_dev_fn(gdpa, dev, c"vkCreatePipelineLayout")?,
                destroy_pipeline_layout: load_dev_fn(gdpa, dev, c"vkDestroyPipelineLayout")?,
                create_compute_pipelines: load_dev_fn(gdpa, dev, c"vkCreateComputePipelines")?,
                destroy_pipeline: load_dev_fn(gdpa, dev, c"vkDestroyPipeline")?,
                create_descriptor_pool: load_dev_fn(gdpa, dev, c"vkCreateDescriptorPool")?,
                destroy_descriptor_pool: load_dev_fn(gdpa, dev, c"vkDestroyDescriptorPool")?,
                allocate_descriptor_sets: load_dev_fn(gdpa, dev, c"vkAllocateDescriptorSets")?,
                update_descriptor_sets: load_dev_fn(gdpa, dev, c"vkUpdateDescriptorSets")?,
                cmd_bind_pipeline: load_dev_fn(gdpa, dev, c"vkCmdBindPipeline")?,
                cmd_bind_descriptor_sets: load_dev_fn(gdpa, dev, c"vkCmdBindDescriptorSets")?,
                cmd_dispatch: load_dev_fn(gdpa, dev, c"vkCmdDispatch")?,
                cmd_dispatch_indirect: load_dev_fn(gdpa, dev, c"vkCmdDispatchIndirect")?,
                cmd_pipeline_barrier: load_dev_fn(gdpa, dev, c"vkCmdPipelineBarrier")?,
                cmd_clear_color_image: load_dev_fn(gdpa, dev, c"vkCmdClearColorImage")?,
                cmd_copy_buffer: load_dev_fn(gdpa, dev, c"vkCmdCopyBuffer")?,
                cmd_fill_buffer: load_dev_fn(gdpa, dev, c"vkCmdFillBuffer")?,
                cmd_copy_buffer_to_image: load_dev_fn(gdpa, dev, c"vkCmdCopyBufferToImage")?,
                cmd_blit_image: load_dev_fn(gdpa, dev, c"vkCmdBlitImage"),
                create_query_pool: load_dev_fn(gdpa, dev, c"vkCreateQueryPool")?,
                destroy_query_pool: load_dev_fn(gdpa, dev, c"vkDestroyQueryPool")?,
                get_query_pool_results: load_dev_fn(gdpa, dev, c"vkGetQueryPoolResults")?,
                cmd_reset_query_pool: load_dev_fn(gdpa, dev, c"vkCmdResetQueryPool")?,
                cmd_write_timestamp: load_dev_fn(gdpa, dev, c"vkCmdWriteTimestamp")?,
                create_swapchain_khr: has_swapchain
                    .then(|| load_dev_fn(gdpa, dev, c"vkCreateSwapchainKHR"))
                    .flatten(),
                destroy_swapchain_khr: has_swapchain
                    .then(|| load_dev_fn(gdpa, dev, c"vkDestroySwapchainKHR"))
                    .flatten(),
                get_swapchain_images_khr: has_swapchain
                    .then(|| load_dev_fn(gdpa, dev, c"vkGetSwapchainImagesKHR"))
                    .flatten(),
                acquire_next_image_khr: has_swapchain
                    .then(|| load_dev_fn(gdpa, dev, c"vkAcquireNextImageKHR"))
                    .flatten(),
                queue_present_khr: has_swapchain
                    .then(|| load_dev_fn(gdpa, dev, c"vkQueuePresentKHR"))
                    .flatten(),
                cmd_draw_mesh_tasks_ext: has_mesh_shader
                    .then(|| load_dev_fn(gdpa, dev, c"vkCmdDrawMeshTasksEXT"))
                    .flatten(),
            })
        }
    }
}
